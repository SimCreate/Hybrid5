// Hybrid coordinator-only dense prefill. Extracted from opt-20261215 kernels/prefill.cu.
// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
#include <algorithm>
#include <cuda_fp16.h>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace dsk {
int dense_tile=-1,dense_swz=0,dense_woa=5,dense_order=0,dense_gate=2;


namespace {
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 / 8 bytes global -> shared, zero-filled when !pred (the source is then not read).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Fetch the 128-byte line holding p into L2 (no registers held).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// L2 eviction priority per access (MoE): 0 normal (the default), 1 evict_first for weights that
// stream once, 2 evict_last for data that later CTAs of the same launch read again.
__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// With H the access carries the policy; without, it is the plain instruction (no cache-hint operand).
template <bool H>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 16 : 0), "l"(pol)
                 : "memory");
  else
    cp_async16(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async4_p(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if (!pred) { *reinterpret_cast<uint32_t*>(__cvta_shared_to_generic(dst)) = 0; return; }
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "l"(pol) : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
template <bool H>
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 8 : 0), "l"(pol)
                 : "memory");
  else
    cp_async8(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream128(p);
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream32(p);
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
// ldg32 of a when flags & mask, else of b (common.cuh's ldg_stream32_sel), with the policy.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_sel(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t pol) {
  if constexpr (!H) return ldg_stream32_sel(flags, mask, a, b);
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ void stg128(void* p, uint4 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint4*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg_f8(float* p, const float (&s)[8], uint64_t pol) {
  stg128<H>(p, make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])),
            pol);
  stg128<H>(p + 4,
            make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])), pol);
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// 8 e4m3 bytes (k = 0..7) times 2^(s-127) -> 4 bf16x2 words (k pairs 01, 23, 45, 67), exact for s <= 134.
__device__ __forceinline__ __nv_bfloat162 widen_scale(uint32_t s) {
  return __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
}
__device__ __forceinline__ void widen8_f(uint2 u, __nv_bfloat162 f, uint32_t (&o)[4]) {
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = __byte_perm(v[j], 0, 0x4140), hi = __byte_perm(v[j], 0, 0x4342);
    lo = ((lo << 8) & 0x80008000u) | ((lo << 4) & 0x07F007F0u);
    hi = ((hi << 8) & 0x80008000u) | ((hi << 4) & 0x07F007F0u);
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// The reference's SwiGLU on bf16 gate/up values: up clamped to +-10, gate to <= 10, silu in fp32.
__device__ __forceinline__ float swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// act_quant of 8 consecutive values per lane, 4 lanes per 32-block (lanes 4j..4j+3, all 32 lanes of
// the warp present): the e4m3 bytes, and the block's ue8m0 byte in e.
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  uint32_t b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) b[i] = quant_e4m3(v[i], e);
  return make_uint2(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24, b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24);
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}

template <class K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// =============================================================================================
// FP8 x FP8 GEMM. CTA tile BM x BN, K in stages of 64 (one L1 block). Shared memory per stage: A
// [BM][64] and B [BN][64], 16-byte chunk c of row r stored at chunk c ^ ((r >> 1) & 3), which keeps
// both the cp.async writes and the ldmatrix reads free of bank conflicts.
enum { kEpiBf16 = 0, kEpiSwiglu = 1 };

struct GemmArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][K], ue8m0 [M][K/32]
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];     // SwiGLU: seg[0] = w1, seg[1] = w3
  int tile0[kMaxSegs + 1];  // first n-tile of each segment
  uint8_t *hq, *hs;         // SwiGLU out: e4m3 [M][n_inter], ue8m0 [M][n_inter / 32]
  int n_inter;
  // L2-aware 2D CTA swizzle & output L2 eviction policy (used by k_gemm_fp8_opt; zero-init for baseline)
  int ntiles;
  int mtiles;
  int swz_mode;    // 0: N-along-x, 1: X-stationary horiz strips (snake n), 2: W-stationary vert strips (snake m)
  int swz_grp;     // strip size in tiles (>= 1)
  uint8_t pri_c;   // bf16 Y store L2 policy: 0 normal, 1 evict_first
};

// Block-scaled FP8 MMA with compile-time byte selector BID (0..3) in sfa/sfb (eliminates >>8 shifts & duplicate regs).
template <int BID>
__device__ __forceinline__ void mma_e4m3_e4m3_b(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)BID), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)BID), "h"((uint16_t)0));
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  // n-tiles along x: the CTAs that read the same activation rows run together
  const int m0 = blockIdx.y * BM, nt = blockIdx.x;
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  // weight row of tile row r (SwiGLU: rows [0, BN/2) of w1, then the same rows of w3)
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  // scale bytes of both 32-blocks of a stage in one 16-bit load (KB is even), a stage ahead
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + ni * 8, sg);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[kb][mi],
                        sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // bf16 C tile through shared memory: coalesced stores, and the SwiGLU pairs gate with up
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else {
    constexpr int NB = BN / 64;  // 32-wide blocks of h per row; 8 blocks per warp and pass
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void launch_gemm_fp8(const GemmArgs& a, int ntiles, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;
  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, dim3(ntiles, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, a);
}

// Optimized 0-bit-exact FP8 GEMM: 2D L2-aware serpentine CTA swizzle, evict_first on large bf16 Y,
// deduplicated uniform sfb loads (WN/32 instead of WN/8), hardware byte_id scale selection,
// ring-buffered SMEM pointers (no % STAGES), collapsed cp.async/ldsm offsets, and software-pipelined
// ldsm4/load_sf overlapped with QMMAs.
// Note: cp_async16 stays without L2::cache_hint (ptxas 13.0 on sm_121a misallocates desc[UR1] on
// cp.async.L2::cache_hint -> illegal instruction, as in prefill_mhc.cu); stg128<true> allocates even UR.
template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 2>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm_fp8_opt(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int NSFB = WN >= 32 ? WN / 32 : 1;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && MI >= 2 && MI % 2 == 0 && STAGES >= 3, "opt tile shape");
  static_assert(ACH * NTH == BM * 4 && BCH * NTH == BN * 4 && (NTH % 32) == 0, "opt cp.async shape");
  static_assert((WN % 32 == 0) || (WN == 16 && BN == 32), "sfb 32-row alignment");
  static_assert(EPI != kEpiSwiglu || (BCH % 2 == 0 && (BCH / 2) * (NTH / 4) == BN / 2 && (NTH / 4) <= BN / 2),
                "swiglu bch");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;

  int mt, nt;
  if (a.swz_mode == 1) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.ntiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int m_start = strip * G;
    const int gm = min(G, a.mtiles - m_start);
    const int n_idx = rem / gm;
    const int m_off = rem - n_idx * gm;
    mt = m_start + m_off;
    nt = (strip & 1) ? (a.ntiles - 1 - n_idx) : n_idx;
  } else if (a.swz_mode == 2) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int n_start = strip * G;
    const int gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn;
    const int n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else {
    nt = blockIdx.x;
    mt = blockIdx.y;
  }
  const int m0 = mt * BM;
  int si = 0;
  if constexpr (EPI == kEpiBf16) {
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  }
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if constexpr (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    } else {
      sg = &a.seg[si];
      return n_base + r;
    }
  };

  // Collapsed cp.async SMEM base offset: ((r0 + j*(NTH/4)) >> 1) & 3 == (r0 >> 1) & 3 for NTH % 32 == 0.
  const int r0 = tid >> 2, c0 = tid & 3;
  const uint32_t ab_off = (uint32_t)(r0 * 64 + 16 * (c0 ^ ((r0 >> 1) & 3)));

  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0 + r0 + j * (NTH >> 2);
    const bool ok = row < M;
    if (ok) aok_mask |= (1u << j);
    asrc[j] = a.xq + (size_t)(ok ? row : 0) * K + 16 * c0;
  }

  // Collapsed B pointers: 1 base ptr + uniform stride for Bf16, 2 base ptrs (w1, w3) for SwiGLU.
  const size_t b_stride = (size_t)(NTH >> 5) * KT * 512;
  const size_t b_tile_off = (size_t)((n_base + r0) >> 3) * KT * 512 + ((n_base + r0) & 7) * 64 + 16 * c0;
  const uint8_t* bsrc0 = (EPI == kEpiSwiglu ? a.seg[0].W : a.seg[si].W) + b_tile_off;
  const uint8_t* bsrc1 = (EPI == kEpiSwiglu ? a.seg[1].W : a.seg[si].W) + b_tile_off;

  // Deduplicated scale pointers: sfa per 16 rows (MI), sfb per 32 rows (NSFB, uniform across warp).
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int sb = 0; sb < NSFB; ++sb) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + sb * 32, sg);
    sfb_p[sb] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_n[sb] = __ldg(sfb_p[sb] + kt);
  };

  // Precomputed ldsm4 relative offsets (constant across K-loop; kb=1 toggles bit 5 via ^ 32u).
  const int ra0 = wm * WM + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int ca0 = lane >> 4;
  const uint32_t la_off0 = (uint32_t)(ra0 * 64 + 16 * (ca0 ^ ((ra0 >> 1) & 3)));
  const uint32_t la_off1 = la_off0 ^ 32u;
  const int rb0 = wn * WN + (lane & 7) + 8 * (lane >> 4);
  const int cb0 = (lane >> 3) & 1;
  const uint32_t lb_off0 = (uint32_t)(SA + rb0 * 64 + 16 * (cb0 ^ ((rb0 >> 1) & 3)));
  const uint32_t lb_off1 = lb_off0 ^ 32u;

  const uint32_t s_base = smem_addr(smem);
  const uint32_t s_end = s_base + STAGES * STG;
  auto load_stage = [&](int kt, uint32_t s0) {
    const size_t ak_off = (size_t)kt * 64;
    const size_t bk_off = (size_t)kt * 512;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      cp_async16(s0 + ab_off + (uint32_t)(j * NTH * 16), asrc[j] + ak_off, (aok_mask >> j) & 1u);
    if constexpr (EPI == kEpiSwiglu) {
      constexpr int BH = BCH / 2;
      const uint8_t* p0 = bsrc0 + bk_off;
      const uint8_t* p1 = bsrc1 + bk_off;
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(s0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(s0 + ab_off + SA + (uint32_t)((BH + j) * NTH * 16), p1 + (size_t)j * b_stride, true);
    } else {
      const uint8_t* p0 = bsrc0 + bk_off;
#pragma unroll
      for (int j = 0; j < BCH; ++j)
        cp_async16(s0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }
  load_sf(0);

  uint32_t s_rd = s_base;
  uint32_t s_wr = s_base + (uint32_t)((STAGES - 1) * STG);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa_c[MI], sfb_c[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_c[sb] = sfb_n[sb];

    cp_async_wait<STAGES - 2>();
    __syncthreads();

    // Launch kb=0 ldsm4 immediately so LDSM latency overlaps with load_stage cp.async issue.
    const uint32_t pa0 = s_rd + la_off0, pb0 = s_rd + lb_off0;
    const uint32_t pa1 = s_rd + la_off1, pb1 = s_rd + lb_off1;
    uint32_t af[2][4], bfr[NI][2];
    ldsm4(pa0, af[0][0], af[0][1], af[0][2], af[0][3]);
#pragma unroll
    for (int nj = 0; nj < NI / 2; ++nj)
      ldsm4(pb0 + (uint32_t)(nj * 1024), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);

    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, s_wr);
      cp_async_commit();
    }

    // kb = 0: double-buffer af[2][4]; on last mi prefetch kb=1 af[0], bfr pairs, and kt+1 scales.
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int cur = mi & 1, nxt = cur ^ 1;
      if (mi + 1 < MI) {
        ldsm4(pa0 + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
      } else {
        ldsm4(pa1, af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        if (kt + 1 < KT) load_sf(kt + 1);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        mma_e4m3_e4m3_b<0>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[ni][0], bfr[ni][1],
                           sfa_c[mi], sfb_c[ni >> 2]);
        if (mi == MI - 1 && (ni & 1) == 1) {
          const int nj = ni >> 1;
          ldsm4(pb1 + (uint32_t)(nj * 1024), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
        }
      }
    }

    // kb = 1: af[0] and bfr[0..NI-1] already prefetched above.
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int cur = mi & 1, nxt = cur ^ 1;
      if (mi + 1 < MI) {
        ldsm4(pa1 + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
        mma_e4m3_e4m3_b<1>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[ni][0], bfr[ni][1],
                           sfa_c[mi], sfb_c[ni >> 2]);
    }

    s_rd += STG;
    if (s_rd == s_end) s_rd = s_base;
    s_wr += STG;
    if (s_wr == s_end) s_wr = s_base;
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    const int ld = sg.ld ? sg.ld : sg.N;
    const uint64_t pol_c = l2_policy(a.pri_c);
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        stg128<true>(sg.y + (size_t)row * ld + n_base + 8 * c8,
                     *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), pol_c);
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

void configure_fp8_swz(GemmArgs& a, int BM, int BN, int ntiles, int epi, int swz_cfg) {
  const int mtiles = (a.M + BM - 1) / BM;
  a.ntiles = ntiles;
  a.mtiles = mtiles;
  a.swz_mode = 0;
  a.swz_grp = 1;
  a.pri_c = 0;
  if (swz_cfg <= 0 || swz_cfg == 6) return;

  const size_t n_total = (epi == kEpiSwiglu) ? (size_t)2 * a.n_inter : (size_t)ntiles * BN;
  const size_t x_bytes = (size_t)a.M * a.K;
  const size_t w_bytes = n_total * a.K;
  const size_t y_bytes = (epi == kEpiBf16) ? (size_t)a.M * n_total * 2 : 0;
  const bool use_y_hint = (swz_cfg == 1 || swz_cfg == 3 || swz_cfg == 4 || swz_cfg == 5 || swz_cfg == 7);

  if (use_y_hint && y_bytes >= (16ull << 20)) a.pri_c = 1;  // evict_first on large bf16 Y (>= 16 MiB)
  if (swz_cfg == 7) return;                                 // Y-hint only (no swizzle)
  if (mtiles <= 1 || ntiles <= 1) return;

  size_t b_l2 = 12ull << 20;  // 12 MiB stationary budget (50% of GB10 24 MiB L2)
  if (swz_cfg == 3) b_l2 = 8ull << 20;
  else if (swz_cfg == 5) b_l2 = 6ull << 20;

  const bool force_w = (swz_cfg == 4 || swz_cfg == 5);
  if (!force_w && x_bytes <= w_bytes) {
    const size_t tile_x = (size_t)BM * a.K;
    const int gm_max = std::max(1, (int)(b_l2 / std::max<size_t>(tile_x, 1)));
    const int nstrips = (mtiles + gm_max - 1) / gm_max;
    const int gm = (mtiles + nstrips - 1) / nstrips;
    a.swz_mode = 1;
    a.swz_grp = gm;
  } else {
    const size_t tile_w = (size_t)BN * a.K;
    const int gn_max = std::max(1, (int)(b_l2 / std::max<size_t>(tile_w, 1)));
    const int nstrips = (ntiles + gn_max - 1) / gn_max;
    const int gn = (ntiles + nstrips - 1) / nstrips;
    a.swz_mode = 2;
    a.swz_grp = gn;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 2>
void launch_gemm_fp8_opt(GemmArgs a, int ntiles, int swz_cfg, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) {
    set_smem(k_gemm_fp8_opt<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, smem);
    if constexpr (MIN_CTA >= 3 || (size_t)STAGES * (BM + BN) * 64 > 64 * 1024) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemm_fp8_opt<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>,
                                      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    }
    attr = true;
  }
  configure_fp8_swz(a, BM, BN, ntiles, EPI, swz_cfg);
  const dim3 grid = a.swz_mode ? dim3(ntiles * a.mtiles) : dim3(ntiles, a.mtiles);
  launch_pdl(k_gemm_fp8_opt<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}

// Half-barrier deep-pipeline K_STAGE=128 FP8 GEMM (DSGB10_PF_FP8_TILE=11 / 14):
// - BM=128, BN=128, K_STAGE=128 (2x K=64 sub-tiles), STAGES=3 -> 98,304 B (96 KiB, 1 CTA/SM, <=255 regs, STACK:0)
// - Cuts BAR.SYNC count in HALF (64 QMMAs/BAR vs 32) -> directly crushes 17.35% stalled_barrier!
// - 2x wider K burst in flight (256 K-elements ahead) -> directly crushes 23.83% stalled_long_scoreboard!
// - 1x LDG.E.U32 loads all 4 k32 scales (kb=0..3) at once via hardware byte_id<0..3> (half scale loads!)
// - Double-buffered af[2][4] AND bfr[2][NI][2] -> ldsm4 100% hidden behind QMMAs (crushes 15.25% stalled_wait!)
// - Plain cp_async16 (0 odd desc[UR]), exact K-order accumulation -> 100% 0-bit exact!
template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 1>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm_fp8_k128(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int NSFB = WN >= 32 ? WN / 32 : 1;
  constexpr int SA = BM * 64, SB = BN * 64, SUB = SA + SB, STG = 2 * SUB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && MI >= 2 && MI % 2 == 0 && STAGES >= 3, "k128 tile shape");
  static_assert(ACH * NTH == BM * 4 && BCH * NTH == BN * 4 && (NTH % 32) == 0, "k128 cp.async shape");
  static_assert(WN % 32 == 0, "k128 sfb 32-row alignment");
  static_assert(EPI != kEpiSwiglu || (BCH % 2 == 0 && (BCH / 2) * (NTH / 4) == BN / 2 && (NTH / 4) <= BN / 2),
                "k128 swiglu bch");
  static_assert(STAGES * STG <= 101376, "fits GB10 99 KiB dynamic SMEM");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT64 = K / 64, KT128 = K / 128, KB = K / 32;

  int mt, nt;
  if (a.swz_mode == 1) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.ntiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int m_start = strip * G;
    const int gm = min(G, a.mtiles - m_start);
    const int n_idx = rem / gm;
    const int m_off = rem - n_idx * gm;
    mt = m_start + m_off;
    nt = (strip & 1) ? (a.ntiles - 1 - n_idx) : n_idx;
  } else if (a.swz_mode == 2) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int n_start = strip * G;
    const int gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn;
    const int n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else {
    nt = blockIdx.x;
    mt = blockIdx.y;
  }
  const int m0 = mt * BM;
  int si = 0;
  if constexpr (EPI == kEpiBf16) {
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  }
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if constexpr (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    } else {
      sg = &a.seg[si];
      return n_base + r;
    }
  };

  const int r0 = tid >> 2, c0 = tid & 3;
  const uint32_t ab_off = (uint32_t)(r0 * 64 + 16 * (c0 ^ ((r0 >> 1) & 3)));

  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0 + r0 + j * (NTH >> 2);
    const bool ok = row < M;
    if (ok) aok_mask |= (1u << j);
    asrc[j] = a.xq + (size_t)(ok ? row : 0) * K + 16 * c0;
  }

  const size_t b_stride = (size_t)(NTH >> 5) * KT64 * 512;
  const size_t b_tile_off = (size_t)((n_base + r0) >> 3) * KT64 * 512 + ((n_base + r0) & 7) * 64 + 16 * c0;
  const uint8_t* bsrc0 = (EPI == kEpiSwiglu ? a.seg[0].W : a.seg[si].W) + b_tile_off;
  const uint8_t* bsrc1 = (EPI == kEpiSwiglu ? a.seg[1].W : a.seg[si].W) + b_tile_off;

  // 4-byte aligned uint32_t scale pointers (loads all 4 k32 scales for K_STAGE=128 in 1 LDG.E.U32!)
  const uint32_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint32_t*>(a.xs + (size_t)row * KB);
  }
  const uint32_t* sfb_p[NSFB];
#pragma unroll
  for (int sb = 0; sb < NSFB; ++sb) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + sb * 32, sg);
    sfb_p[sb] = reinterpret_cast<const uint32_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt128) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt128);
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_n[sb] = __ldg(sfb_p[sb] + kt128);
  };

  const int ra0 = wm * WM + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int ca0 = lane >> 4;
  const uint32_t la_off0 = (uint32_t)(ra0 * 64 + 16 * (ca0 ^ ((ra0 >> 1) & 3)));
  const uint32_t la_off1 = la_off0 ^ 32u;
  const int rb0 = wn * WN + (lane & 7) + 8 * (lane >> 4);
  const int cb0 = (lane >> 3) & 1;
  const uint32_t lb_off0 = (uint32_t)(SA + rb0 * 64 + 16 * (cb0 ^ ((rb0 >> 1) & 3)));
  const uint32_t lb_off1 = lb_off0 ^ 32u;

  const uint32_t s_base = smem_addr(smem);
  const uint32_t s_end = s_base + STAGES * STG;
  auto load_sub = [&](int kt64, uint32_t sub0) {
    const size_t ak_off = (size_t)kt64 * 64;
    const size_t bk_off = (size_t)kt64 * 512;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      cp_async16(sub0 + ab_off + (uint32_t)(j * NTH * 16), asrc[j] + ak_off, (aok_mask >> j) & 1u);
    if constexpr (EPI == kEpiSwiglu) {
      constexpr int BH = BCH / 2;
      const uint8_t* p0 = bsrc0 + bk_off;
      const uint8_t* p1 = bsrc1 + bk_off;
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(sub0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(sub0 + ab_off + SA + (uint32_t)((BH + j) * NTH * 16), p1 + (size_t)j * b_stride, true);
    } else {
      const uint8_t* p0 = bsrc0 + bk_off;
#pragma unroll
      for (int j = 0; j < BCH; ++j)
        cp_async16(sub0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
    }
  };
  auto load_stage = [&](int kt128, uint32_t s0) {
    load_sub(2 * kt128, s0);
    load_sub(2 * kt128 + 1, s0 + SUB);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT128) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }
  load_sf(0);

  uint32_t s_rd = s_base;
  uint32_t s_wr = s_base + (uint32_t)((STAGES - 1) * STG);
  for (int kt = 0; kt < KT128; ++kt) {
    uint32_t sfa_c[MI], sfb_c[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_c[sb] = sfb_n[sb];

    cp_async_wait<STAGES - 2>();
    __syncthreads();

    const uint32_t pa[4] = {s_rd + la_off0, s_rd + la_off1, s_rd + SUB + la_off0, s_rd + SUB + la_off1};
    const uint32_t pb[4] = {s_rd + lb_off0, s_rd + lb_off1, s_rd + SUB + lb_off0, s_rd + SUB + lb_off1};
    uint32_t af[2][4], bfr[2][NI][2];

    // Launch kb=0 ldsm4 immediately so LDSM latency overlaps with K=128 cp.async stage issue!
    ldsm4(pa[0], af[0][0], af[0][1], af[0][2], af[0][3]);
#pragma unroll
    for (int nj = 0; nj < NI / 2; ++nj)
      ldsm4(pb[0] + (uint32_t)(nj * 1024), bfr[0][2 * nj][0], bfr[0][2 * nj][1], bfr[0][2 * nj + 1][0],
            bfr[0][2 * nj + 1][1]);

    {
      const int nk = kt + STAGES - 1;
      if (nk < KT128) load_stage(nk, s_wr);
      cp_async_commit();
    }

    auto run_kb = [&](auto kb_ic) {
      constexpr int KB_I = kb_ic.value;
      constexpr int BC = KB_I & 1;
      constexpr int BN_I = BC ^ 1;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int cur = mi & 1, nxt = cur ^ 1;
        if (mi == 0 && KB_I + 1 < 4) {
#pragma unroll
          for (int nj = 0; nj < NI / 2; ++nj)
            ldsm4(pb[KB_I + 1] + (uint32_t)(nj * 1024), bfr[BN_I][2 * nj][0], bfr[BN_I][2 * nj][1],
                  bfr[BN_I][2 * nj + 1][0], bfr[BN_I][2 * nj + 1][1]);
        }
        if (mi + 1 < MI) {
          ldsm4(pa[KB_I] + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        } else if (KB_I + 1 < 4) {
          ldsm4(pa[KB_I + 1], af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        }
        if constexpr (KB_I == 2) {
          if (mi == 0 && kt + 1 < KT128) load_sf(kt + 1);
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3_b<KB_I>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[BC][ni][0],
                                bfr[BC][ni][1], sfa_c[mi], sfb_c[ni >> 2]);
      }
    };

    run_kb(std::integral_constant<int, 0>{});
    run_kb(std::integral_constant<int, 1>{});
    run_kb(std::integral_constant<int, 2>{});
    run_kb(std::integral_constant<int, 3>{});

    s_rd += STG;
    if (s_rd == s_end) s_rd = s_base;
    s_wr += STG;
    if (s_wr == s_end) s_wr = s_base;
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    const int ld = sg.ld ? sg.ld : sg.N;
    const uint64_t pol_c = l2_policy(a.pri_c);
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        stg128<true>(sg.y + (size_t)row * ld + n_base + 8 * c8,
                     *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), pol_c);
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "k128 epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 1>
void launch_gemm_fp8_k128(GemmArgs a, int ntiles, int swz_cfg, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 128, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) {
    set_smem(k_gemm_fp8_k128<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, smem);
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_fp8_k128<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  configure_fp8_swz(a, BM, BN, ntiles, EPI, swz_cfg);
  const dim3 grid = a.swz_mode ? dim3(ntiles * a.mtiles) : dim3(ntiles, a.mtiles);
  launch_pdl(k_gemm_fp8_k128<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}


// =============================================================================================
// bf16 GEMM: A bf16 [M][lda] (block-diagonal: the CTA's rows' group selects a K-wide slice), B bf16
// (L2 layout) or FP8 widened to bf16 (L1 layout, [N/32][K/32] scales). Stages of 64 k. Each lane
// owns k = 8t..8t+7 of every 32 (lds.128 of A, of bf16 B, lds.64 of FP8 B); the k order inside the
// two MMAs that cover them is permuted alike for A and B.
struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;  // K: per group
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;          // fp32 out [M][N], or
  __nv_bfloat16* yb;  // bf16 out [M][N] and/or
  uint8_t *q, *qs;    // act_quant(bf16 out)
  // gemm_bf16_rows_p: row-major bf16 weights, rows n < N0 of W (row stride ldw elements) into yf [M][N0],
  // the rest from W1 into yf1 [M][N - N0]; rnd rounds the fp32 outputs to bf16 values
  int ldw = 0, N0 = 0;
  const uint8_t* W1 = nullptr;
  float* yf1 = nullptr;
  bool rnd = false;
  int split_q = 0, split_off = 0, split_h = 0, M_total = 0;
  int ntiles = 0, mtiles = 0, swz_mode = 0, swz_grp = 0;
};

__device__ __forceinline__ void g16_tile_coords(const G16Args& a, int& mt, int& nt) {
  if (a.swz_mode == 1) {
    // Group-first serpentine N within each group: finishes group 0 (4 MiB W) before group 1
    const int bid = blockIdx.x, G = a.swz_grp;
    const int grp_ctas = G * a.mtiles;
    const int grp = bid / grp_ctas, rem = bid - grp * grp_ctas;
    mt = rem / G;
    const int c = rem - mt * G;
    nt = grp * G + ((mt & 1) ? (G - 1 - c) : c);
  } else if (a.swz_mode == 2) {
    // Group-first 2D horizontal strip (GM=4 M-tiles x ng N-tiles) with serpentine N across strips
    const int bid = blockIdx.x, ng = a.swz_grp;
    const int grp_ctas = ng * a.mtiles;
    const int grp = bid / grp_ctas, grem = bid - grp * grp_ctas;
    constexpr int GM = 4;
    const int strip_ctas = GM * ng;
    const int strip = grem / strip_ctas, srem = grem - strip * strip_ctas;
    const int m_start = strip * GM, gm = min(GM, a.mtiles - m_start);
    const int n_idx = srem / gm, m_off = srem - n_idx * gm;
    mt = m_start + m_off;
    nt = grp * ng + ((strip & 1) ? (ng - 1 - n_idx) : n_idx);
  } else if (a.swz_mode == 3) {
    // W-stationary vertical strips of G N-tiles (G=4 inside each group) with serpentine M across strips
    const int bid = blockIdx.x, G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas, rem = bid - strip * strip_ctas;
    const int n_start = strip * G, gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn, n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else if (a.swz_mode == 4) {
    // Group-first A-stationary horizontal strip (GM=8 M-tiles x ng N-tiles), nt inner, serpentine N across strips
    const int bid = blockIdx.x, ng = a.swz_grp;
    const int grp_ctas = ng * a.mtiles;
    const int grp = bid / grp_ctas, grem = bid - grp * grp_ctas;
    constexpr int GM = 8;
    const int strip_ctas = GM * ng;
    const int strip = grem / strip_ctas, srem = grem - strip * strip_ctas;
    const int m_start = strip * GM;
    const int m_off = srem / ng, n_idx = srem - m_off * ng;
    mt = m_start + m_off;
    nt = grp * ng + ((strip & 1) ? (ng - 1 - n_idx) : n_idx);
  } else {
    nt = blockIdx.x;
    mt = blockIdx.y;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN, int MIN_CTA = 1>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm16(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int NSB = (NI + 3) / 4;  // 1 ue8m0 scale covers 32 N-rows = 4 consecutive ni values
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  static_assert(!WIDEN || (BN % 32 == 0 && (WN % 32 == 0 || WN == 16)), "scale block alignment");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  int m0_s, n0_s;
  {
    int mt, nt;
    g16_tile_coords(a, mt, nt);
    m0_s = mt * BM;
    n0_s = nt * BN;
  }
  const int xoff = (n0_s / a.group_rows) * K;

  // NTH/8 is a multiple of 4 (even) -> (r & 1) is invariant across j, so adst[j] = adst0 + j * (NTH * 16).
  const int ar0 = tid >> 3, ac0 = tid & 7;
  const uint32_t adst0 = ar0 * 128 + 16 * (ac0 ^ ((ar0 & 1) << 2));
  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0_s + ar0 + j * (NTH >> 3);
    const int srow = a.split_q > 0 ? ((row / a.split_h) * a.split_q + a.split_off + (row % a.split_h)) : row;
    const bool ok = row < M && (a.split_q == 0 || srow < a.M_total);
    if (ok) aok_mask |= (1u << j);
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(ok ? srow : 0) * a.lda + xoff + 8 * ac0);
  }

  // For WIDEN, NTH/4 is a multiple of 8 -> ((r>>1)&1) and (n&7) are invariant across j (1 ptr + 1 dst reg!).
  const uint8_t* bsrc_w = nullptr;
  uint32_t bdst_w0 = 0;
  const size_t b_jstep = WIDEN ? (size_t)(NTH >> 5) * KT * 512 : 0;
  const uint8_t* bsrc[WIDEN ? 1 : BCH];
  uint32_t bdst[WIDEN ? 1 : BCH];
  if constexpr (WIDEN) {
    const int br0 = tid >> 2, bc0 = tid & 3, n = n0_s + br0;
    bsrc_w = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * bc0;
    bdst_w0 = SA + br0 * 64 + 32 * ((bc0 >> 1) ^ ((br0 >> 1) & 1)) + 16 * (bc0 & 1);
  } else {
#pragma unroll
    for (int j = 0; j < BCH; ++j) {
      const int i = tid + j * NTH;
      const int r = i >> 3, c = i & 7, n = n0_s + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0_s < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }

  const uint16_t* sfb_p[NSB];
  uint32_t sb_n[NSB];  // both scale bytes of the next stage (K / 32 is even), deduplicated 4x (1 per 32 N-rows)
  if constexpr (WIDEN) {
#pragma unroll
    for (int ns = 0; ns < NSB; ++ns) {
      sfb_p[ns] = reinterpret_cast<const uint16_t*>(a.S + (size_t)((n0_s + wn * WN + ns * 32) >> 5) * (K / 32));
      sb_n[ns] = __ldg(sfb_p[ns]);
    }
  }
  const uint32_t s_base = smem_addr(smem);
  constexpr uint32_t kRingBytes = (uint32_t)(STAGES * STG);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_stage = [&](int kt, uint32_t s0) {
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst0 + j * (NTH * 16), asrc[j] + kt * 128, (aok_mask >> j) & 1u);
    if constexpr (WIDEN) {
#pragma unroll
      for (int j = 0; j < BCH; ++j)
        cp_async16(s0 + bdst_w0 + j * (NTH * 16), bsrc_w + (size_t)j * b_jstep + (size_t)kt * 512, true);
    } else {
#pragma unroll
      for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }
  uint32_t rd_off = 0, wr_off = (uint32_t)((STAGES - 1) * STG);
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const uint8_t* sa0 = smem + rd_off;
    const uint8_t* sb0 = sa0 + SA;
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, s_base + wr_off);
      cp_async_commit();
    }
    uint32_t sb_cur[NSB];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ns = 0; ns < NSB; ++ns) sb_cur[ns] = sb_n[ns];
      if (kt + 1 < KT)
#pragma unroll
        for (int ns = 0; ns < NSB; ++ns) sb_n[ns] = __ldg(sfb_p[ns] + kt + 1);
    }
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[PART ? MI : 1][PART ? NI : 1][4];
    if constexpr (PART) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
    }
    // Pick whichever fragment-holding order uses fewer registers (4*NI+8 vs 8*MI+4) — 0-bit identical.
    constexpr bool B_OUTER = (4 * NI + 8 < 8 * MI + 4);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      __nv_bfloat162 fb[NSB];
      if constexpr (WIDEN) {
#pragma unroll
        for (int ns = 0; ns < NSB; ++ns) fb[ns] = widen_scale(q == 0 ? (sb_cur[ns] & 0xFFu) : (sb_cur[ns] >> 8));
      }
      if constexpr (B_OUTER) {
        uint32_t w[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int r = wn * WN + ni * 8 + g;
          if constexpr (WIDEN) {
            const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
            widen8_f(u, fb[ni >> 2], w[ni]);
          } else {
            const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
            w[ni][0] = v.x, w[ni][1] = v.y, w[ni][2] = v.z, w[ni][3] = v.w;
          }
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + g;
          const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
          const uint4 xa = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
          const uint4 xb = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if constexpr (PART) {
              mma_bf16(part[mi][ni], xa.x, xb.x, xa.y, xb.y, w[ni][0], w[ni][1]);
              mma_bf16(part[mi][ni], xa.z, xb.z, xa.w, xb.w, w[ni][2], w[ni][3]);
            } else {
              mma_bf16(acc[mi][ni], xa.x, xb.x, xa.y, xb.y, w[ni][0], w[ni][1]);
              mma_bf16(acc[mi][ni], xa.z, xb.z, xa.w, xb.w, w[ni][2], w[ni][3]);
            }
          }
        }
      } else {
        uint4 xa[MI], xb[MI];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + g;
          const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
          xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
          xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int r = wn * WN + ni * 8 + g;
          uint32_t w[4];
          if constexpr (WIDEN) {
            const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
            widen8_f(u, fb[ni >> 2], w);
          } else {
            const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
            w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
          }
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            if constexpr (PART) {
              mma_bf16(part[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
              mma_bf16(part[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
            } else {
              mma_bf16(acc[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
              mma_bf16(acc[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
            }
          }
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
    rd_off += (uint32_t)STG;
    if (rd_off == kRingBytes) rd_off = 0;
    wr_off += (uint32_t)STG;
    if (wr_off == kRingBytes) wr_off = 0;
  }
  cp_async_wait<0>();
  int mt_e, nt_e;
  g16_tile_coords(a, mt_e, nt_e);
  const int m0 = mt_e * BM, n0 = nt_e * BN;

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

static int woa_swz_env() { return dense_order; }
static void configure_woa_swz(G16Args& a, int BM, int BN, bool widen) {
  const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM;
  const int req_swz = a.swz_mode;
  a.ntiles = ntiles;
  a.mtiles = mtiles;
  a.swz_mode = 0;
  a.swz_grp = 1;
  if (!widen) {
    if (req_swz == 4 && a.group_rows % BN == 0 && mtiles > 1 && ntiles > 1) {
      a.swz_mode = 4;
      a.swz_grp = a.group_rows / BN;
    }
    return;
  }
  const int swz = woa_swz_env();
  if ((swz >= 1 && swz <= 4) && a.group_rows % BN == 0 && mtiles > 1 && ntiles > 1) {
    const int gg = a.group_rows / BN;
    a.swz_mode = swz;
    a.swz_grp = (swz == 3 && gg >= 4 && gg % 4 == 0) ? 4 : gg;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN, int MIN_CTA = 1>
void launch_gemm16(G16Args a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN, MIN_CTA>, smem), attr = true;
  configure_woa_swz(a, BM, BN, WIDEN);
  const dim3 grid = a.swz_mode ? dim3(a.ntiles * a.mtiles) : dim3(a.ntiles, a.mtiles);
  launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}

// K_STAGE=32 high-pipeline wo_a kernel (WIDEN=true): 12 KiB/stage for 128x128 -> STAGES=4 fits 48 KiB
// (2 CTAs/SM, 3 cp.async stages in flight to hide DRAM/L2 long_scoreboard latency!). Zero-bank-conflict
// unswizzled 64B-row A (LDS.128) and 32B-row B (LDS.64), 0-bit exact with k_gemm16.
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA = 2>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm16_k32(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8, NSB = (NI + 3) / 4;
  constexpr int SA = BM * 64, SB = BN * 32, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 2 / NTH;
  static_assert(ACH * NTH == BM * 4 && BCH * NTH == BN * 2 && BN % 32 == 0 && (WN % 32 == 0 || WN == 16) && STAGES >= 3,
                "k32 tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT64 = K / 64, KT32 = K / 32;
  int mt, nt;
  g16_tile_coords(a, mt, nt);
  const int m0 = mt * BM, n0 = nt * BN;
  const int xoff = (n0 / a.group_rows) * K;

  // A: 64 B/row (32 bf16), 4 x 16B chunks/row -> zero bank conflicts on cp.async.16 and LDS.128 with no swizzle!
  const int ar0 = tid >> 2, ac0 = tid & 3;
  const uint32_t adst0 = (uint32_t)(ar0 * 64 + ac0 * 16);
  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0 + ar0 + j * (NTH >> 2);
    const int srow = a.split_q > 0 ? ((row / a.split_h) * a.split_q + a.split_off + (row % a.split_h)) : row;
    const bool ok = row < M && (a.split_q == 0 || srow < a.M_total);
    if (ok) aok_mask |= (1u << j);
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(ok ? srow : 0) * a.lda + xoff + 8 * ac0);
  }

  // B: 32 B/row (32 e4m3), 2 x 16B chunks/row -> zero bank conflicts on cp.async.16 and LDS.64 with no swizzle!
  const int br0 = tid >> 1, bc0 = tid & 1, bn_init = n0 + br0;
  const uint32_t bdst0 = (uint32_t)(SA + br0 * 32 + bc0 * 16);
  const uint8_t* bsrc_w = a.W + (size_t)(bn_init >> 3) * KT64 * 512 + (bn_init & 7) * 64 + 16 * bc0;
  const size_t b_jstep = (size_t)(NTH >> 4) * KT64 * 512;

  const uint16_t* sfb_p[NSB];
  uint32_t sb_n[NSB];
#pragma unroll
  for (int ns = 0; ns < NSB; ++ns) {
    sfb_p[ns] = reinterpret_cast<const uint16_t*>(a.S + (size_t)((n0 + wn * WN + ns * 32) >> 5) * KT32);
    sb_n[ns] = __ldg(sfb_p[ns]);
  }

  const uint32_t s_base = smem_addr(smem);
  const uint32_t s_end = s_base + (uint32_t)(STAGES * STG);
  auto load_stage = [&](int kt32, uint32_t s0) {
    const size_t ak_off = (size_t)kt32 * 64;
    const size_t bk_off = (size_t)(kt32 >> 1) * 512 + (size_t)(kt32 & 1) * 32;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      cp_async16(s0 + adst0 + (uint32_t)(j * NTH * 16), asrc[j] + ak_off, (aok_mask >> j) & 1u);
#pragma unroll
    for (int j = 0; j < BCH; ++j)
      cp_async16(s0 + bdst0 + (uint32_t)(j * NTH * 16), bsrc_w + (size_t)j * b_jstep + bk_off, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT32) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }

  uint32_t s_rd = s_base;
  uint32_t s_wr = s_base + (uint32_t)((STAGES - 1) * STG);
  const uint32_t ra_off = (uint32_t)((wm * WM + g) * 64 + 16 * t);
  const uint32_t rb_off = (uint32_t)(SA + (wn * WN + g) * 32 + 8 * t);
  constexpr bool B_OUTER = (4 * NI + 8 < 8 * MI + 4);

  for (int kt32 = 0; kt32 < KT32; ++kt32) {
    __nv_bfloat162 fb[NSB];
#pragma unroll
    for (int ns = 0; ns < NSB; ++ns)
      fb[ns] = widen_scale((kt32 & 1) ? (sb_n[ns] >> 8) : (sb_n[ns] & 0xFFu));
    if ((kt32 & 1) == 1 && kt32 + 1 < KT32) {
#pragma unroll
      for (int ns = 0; ns < NSB; ++ns) sb_n[ns] = __ldg(sfb_p[ns] + (kt32 >> 1) + 1);
    }

    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt32 + STAGES - 1;
      if (nk < KT32) load_stage(nk, s_wr);
      cp_async_commit();
    }

    const uint8_t* sa_p = smem + (s_rd - s_base) + ra_off;
    const uint8_t* sb_p = smem + (s_rd - s_base) + rb_off;
    if constexpr (B_OUTER) {
      uint32_t w[NI][4];
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const uint2 u = *reinterpret_cast<const uint2*>(sb_p + ni * 256);
        widen8_f(u, fb[ni >> 2], w[ni]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const uint4 xa = *reinterpret_cast<const uint4*>(sa_p + mi * 1024);
        const uint4 xb = *reinterpret_cast<const uint4*>(sa_p + mi * 1024 + 512);
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          mma_bf16(acc[mi][ni], xa.x, xb.x, xa.y, xb.y, w[ni][0], w[ni][1]);
          mma_bf16(acc[mi][ni], xa.z, xb.z, xa.w, xb.w, w[ni][2], w[ni][3]);
        }
      }
    } else {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        xa[mi] = *reinterpret_cast<const uint4*>(sa_p + mi * 1024);
        xb[mi] = *reinterpret_cast<const uint4*>(sa_p + mi * 1024 + 512);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        uint32_t w[4];
        const uint2 u = *reinterpret_cast<const uint2*>(sb_p + ni * 256);
        widen8_f(u, fb[ni >> 2], w);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma_bf16(acc[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(acc[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }

    s_rd += (uint32_t)STG;
    if (s_rd == s_end) s_rd = s_base;
    s_wr += (uint32_t)STG;
    if (s_wr == s_end) s_wr = s_base;
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if (a.q) {
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA = 2>
void launch_gemm16_k32(G16Args a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM * 64 + BN * 32), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm16_k32<BM, BN, WM, WN, STAGES, MIN_CTA>, smem), attr = true;
  configure_woa_swz(a, BM, BN, true);
  const dim3 grid = a.swz_mode ? dim3(a.ntiles * a.mtiles) : dim3(a.ntiles, a.mtiles);
  launch_pdl(k_gemm16_k32<BM, BN, WM, WN, STAGES, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}
PrefillTuning g_tune;
void gemm_fp8_any(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, int epi,
                  uint8_t* hq, uint8_t* hs, int n_inter, cudaStream_t st) {
  if (M < 1 || K % 64 || nseg < 1 || nseg > kMaxSegs) die("gemm_fp8_p: M=%d K=%d nseg=%d", M, K, nseg);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = nseg, a.hq = hq, a.hs = hs, a.n_inter = n_inter;
  bool all128 = true;
  for (int i = 0; i < nseg; ++i) {
    a.seg[i] = segs[i];
    if (segs[i].N % 64) die("gemm_fp8_p: segment %d N=%d not a multiple of 64", i, segs[i].N);
    all128 &= segs[i].N % 128 == 0;
  }
  // Tiles (measured at M = 2048 / 4096, docs in README): 128x128 with 4 warps of 64x64 and 3 stages
  // (48 KB, two CTAs per SM) beats 8-warp and 128x256 / 256x128 tiles by 5-25 %.
  // Env-var gated optimizations (0-bit exact):
  //   DSGB10_PF_FP8_SWZ:  0=off (baseline), 1=adaptive 2D swz (12MiB)+Y evict_first, 2=adaptive 2D swz (no hints),
  //                       3=adaptive 2D swz (8MiB)+Y hint, 4=W-stationary (12MiB)+Y hint, 5=W-stationary (6MiB)+Y hint,
  //                       6=opt K-loop only (no swz/hints), 7=opt K-loop+Y evict_first only (no swz)
  //   DSGB10_PF_FP8_TILE: 0=default (128x128 4w / 128x64), 1=auto 64x128 4w4s on <256 CTAs,
  //                       2=128x128 8w3s (256th, 2 CTA/SM), 3=auto 64x128 4w4s + 128x128 8w3s,
  //                       4=auto 128x64 4w4s on <256 CTAs, 5=auto 64x128 8w4s (256th) on <256 CTAs,
  //                       6=wave-eff adaptive (<0.78 -> 64x128 4w4s, else 128x128 8w3s),
  //                       7=wave-eff adaptive (64x64 3-CTA/SM on grid=108-like / 64x128 4w4s / 128x128 8w3s),
  //                       8=wave-eff adaptive (64x64 3-CTA/SM / 64x128 8w4s + 128x128 4w3s on K>=4096 else 8w3s),
  //                       9=wave-eff adaptive (64x64 3-CTA/SM / 64x128 8w4s / 128x128 8w3s),
  //                       10=wave-eff adaptive (64x64 3-CTA/SM / 64x128 8w4s / 128x128 8w4s 64KiB STAGES=4),
  //                       11=wave-eff adaptive + 128x128 K_STAGE=128 STAGES=3 (96KiB, half barriers, 1 CTA/SM),
  //                       12=wave-eff adaptive + 128x256 STAGES=4 (96KiB, 2x AI, 3 loads in flight, 1 CTA/SM),
  //                       13=wave-eff adaptive + 64x128 8w4s (48KiB, 2 CTAs/SM = 16w/SM, 3 loads in flight),
  //                       14=hybrid 128x256 STAGES=4 (all256, >=96 CTAs) + 128x128 K_STAGE=128 STAGES=3
  // Select complete K chains on the 5090. Values >= 0 are used only
  // by bench/dense.cu, which compares every output byte to the legacy GEMM.
  int swz_cfg=dense_swz,tile_cfg=dense_tile;
  if(tile_cfg<0) {
    tile_cfg=12;
    swz_cfg=3;
    if(K==1280)tile_cfg=1,swz_cfg=0;
    else if(K==6144)tile_cfg=14,swz_cfg=5;
    else if(K==2304)tile_cfg=14,swz_cfg=1;
    else if(epi==kEpiSwiglu)tile_cfg=14,swz_cfg=7;
    if(M<512) {
      if(K==8192)tile_cfg=1;
      else if(K==1280)tile_cfg=1,swz_cfg=7;
      else if(epi==kEpiSwiglu)tile_cfg=13,swz_cfg=3;
      else if(K==2304)tile_cfg=11,swz_cfg=3;
    }
  }
  auto wave_eff = [](int ctas, int slots) -> float {
    if (ctas <= 0) return 1.f;
    const int waves = (ctas + slots - 1) / slots;
    return (float)ctas / (float)(waves * slots);
  };
  const int v = g_tune.fp8;
  const bool use_opt = (swz_cfg > 0 || tile_cfg > 0) && v == 0;
  if (epi == kEpiSwiglu) {
    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);
    if (g_tune.small || M <= g_tune.sh_m) {  // 32 columns of w1 and w3 a tile: one act_quant group
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      return;
    }
    if (use_opt) {
      const int nt128 = n_inter / 64;
      const int ctas128 = nt128 * ((M + 127) / 128);
      if (tile_cfg >= 6 && tile_cfg <= 14) {
        const float eff128 = wave_eff(ctas128, 96);
        const int ctas64x128 = nt128 * ((M + 63) / 64);
        const float eff64x128 = wave_eff(ctas64x128, 96);
        const int nt64 = n_inter / 32;
        const int ctas64x64 = nt64 * ((M + 63) / 64);
        const float eff64x64 = wave_eff(ctas64x64, 144);  // 3 CTAs/SM (32 KiB) on 48 SMs
        if (M >= 64 && eff128 < 0.78f) {
          if (tile_cfg >= 7 && eff64x64 > eff64x128 + 0.12f)
            return launch_gemm_fp8_opt<64, 64, 32, 32, 4, kEpiSwiglu, 3>(a, nt64, swz_cfg, st);
          if (eff64x128 > eff128 + 0.08f) {
            if (tile_cfg >= 8) return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
            return launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
          }
        }
        if (tile_cfg == 13) return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
        if ((tile_cfg == 12 || tile_cfg == 14) && (n_inter % 128 == 0)) {
          const int nt256 = n_inter / 128;
          if (nt256 * ((M + 127) / 128) >= 96)
            return launch_gemm_fp8_opt<128, 256, 64, 64, 4, kEpiSwiglu, 1>(a, nt256, swz_cfg, st);
        }
        if ((tile_cfg == 11 || tile_cfg == 14) && (K % 128 == 0))
          return launch_gemm_fp8_k128<128, 128, 64, 32, 3, kEpiSwiglu, 1>(a, nt128, swz_cfg, st);
        if (tile_cfg == 10) return launch_gemm_fp8_opt<128, 128, 64, 32, 4, kEpiSwiglu, 1>(a, nt128, swz_cfg, st);
        if (tile_cfg == 8 && K >= 4096)
          return launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
        return launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
      }
      const bool small_grid = (M >= 128 && ctas128 < 256);
      if (small_grid && (tile_cfg == 1 || tile_cfg == 3))
        launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiSwiglu>(a, nt128, swz_cfg, st);
      else if (small_grid && tile_cfg == 5)
        launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiSwiglu>(a, nt128, swz_cfg, st);
      else if (small_grid && tile_cfg == 4)
        launch_gemm_fp8_opt<128, 64, 64, 32, 4, kEpiSwiglu>(a, n_inter / 32, swz_cfg, st);
      else if (tile_cfg == 2 || tile_cfg == 3)
        launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiSwiglu>(a, nt128, swz_cfg, st);
      else
        launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiSwiglu>(a, nt128, swz_cfg, st);
      return;
    }
    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);
    return;
  }
  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged
    const int sb = g_tune.small == 1 ? 64 : 32;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);
      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
    }
    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (use_opt) {
    int nt128 = 0, nt64 = 0;
    for (int i = 0; i < nseg; ++i) nt64 += segs[i].N / 64;
    if (all128)
      for (int i = 0; i < nseg; ++i) nt128 += segs[i].N / 128;
    if (tile_cfg >= 6 && tile_cfg <= 14) {
      if (!all128) {
        a.tile0[0] = 0;
        for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
        const int ctas128x64 = nt64 * ((M + 127) / 128);
        const int ctas64x64 = nt64 * ((M + 63) / 64);
        if (tile_cfg >= 7 && M >= 64 && wave_eff(ctas128x64, 96) < 0.78f &&
            wave_eff(ctas64x64, 144) > wave_eff(ctas128x64, 96) + 0.10f)
          return launch_gemm_fp8_opt<64, 64, 32, 32, 4, kEpiBf16, 3>(a, nt64, swz_cfg, st);
        return launch_gemm_fp8_opt<128, 64, 64, 32, 4, kEpiBf16, 2>(a, nt64, swz_cfg, st);
      }
      const int ctas128 = nt128 * ((M + 127) / 128);
      const float eff128 = wave_eff(ctas128, 96);
      const int ctas64x128 = nt128 * ((M + 63) / 64);
      const float eff64x128 = wave_eff(ctas64x128, 96);
      const int ctas64x64 = nt64 * ((M + 63) / 64);
      const float eff64x64 = wave_eff(ctas64x64, 144);
      if (M >= 64 && eff128 < 0.78f) {
        if (tile_cfg >= 7 && eff64x64 > eff64x128 + 0.12f) {
          a.tile0[0] = 0;
          for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
          return launch_gemm_fp8_opt<64, 64, 32, 32, 4, kEpiBf16, 3>(a, nt64, swz_cfg, st);
        }
        if (eff64x128 > eff128 + 0.08f) {
          a.tile0[0] = 0;
          for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 128;
          if (tile_cfg >= 8) return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiBf16, 2>(a, nt128, swz_cfg, st);
          return launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiBf16, 2>(a, nt128, swz_cfg, st);
        }
      }
      if (tile_cfg == 13) {
        a.tile0[0] = 0;
        for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 128;
        return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiBf16, 2>(a, nt128, swz_cfg, st);
      }
      if (tile_cfg == 12 || tile_cfg == 14) {
        bool all256 = true;
        int nt256 = 0;
        for (int i = 0; i < nseg; ++i) {
          all256 &= (segs[i].N % 256 == 0);
          nt256 += segs[i].N / 256;
        }
        if (all256 && nt256 * ((M + 127) / 128) >= 96) {
          a.tile0[0] = 0;
          for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 256;
          return launch_gemm_fp8_opt<128, 256, 64, 64, 4, kEpiBf16, 1>(a, nt256, swz_cfg, st);
        }
      }
      a.tile0[0] = 0;
      for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 128;
      if ((tile_cfg == 11 || tile_cfg == 14) && (K % 128 == 0))
        return launch_gemm_fp8_k128<128, 128, 64, 32, 3, kEpiBf16, 1>(a, nt128, swz_cfg, st);
      if (tile_cfg == 10) return launch_gemm_fp8_opt<128, 128, 64, 32, 4, kEpiBf16, 1>(a, nt128, swz_cfg, st);
      if (tile_cfg == 8 && K >= 4096)
        return launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiBf16, 2>(a, nt128, swz_cfg, st);
      return launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiBf16, 2>(a, nt128, swz_cfg, st);
    }
    const bool small_grid = all128 && M >= 128 && (nt128 * ((M + 127) / 128) < 256);
    const int bn = (!all128 || (small_grid && tile_cfg == 4)) ? 64 : 128;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
    const int nt = a.tile0[nseg];
    if (bn == 64)
      launch_gemm_fp8_opt<128, 64, 64, 32, 4, kEpiBf16>(a, nt, swz_cfg, st);
    else if (small_grid && (tile_cfg == 1 || tile_cfg == 3))
      launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiBf16>(a, nt, swz_cfg, st);
    else if (small_grid && tile_cfg == 5)
      launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiBf16>(a, nt, swz_cfg, st);
    else if (tile_cfg == 2 || tile_cfg == 3)
      launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiBf16>(a, nt, swz_cfg, st);
    else
      launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiBf16>(a, nt, swz_cfg, st);
    return;
  }
  int bn = v == 2 || v == 5 ? 256 : 128;
  for (int i = 0; i < nseg; ++i)
    if (segs[i].N % bn) bn = all128 ? 128 : 64;
  a.tile0[0] = 0;
  for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
  const int nt = a.tile0[nseg];
  if (bn == 64) launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256 && v == 5) launch_gemm_fp8<128, 256, 64, 64, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256) launch_gemm_fp8<128, 256, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 1) launch_gemm_fp8<128, 128, 64, 32, 3, kEpiBf16>(a, nt, st);
  else if (v == 3) launch_gemm_fp8<256, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiBf16>(a, nt, st);
  else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
}

}  // namespace

void hybrid_gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st);
}

void hybrid_gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

static int bf16_opt_env() {return dense_gate;}
void hybrid_gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  // small-M tiles (the router gate: N = 384 in 12 or 24 CTAs per M tile instead of 3)
  if ((g_tune.small == 1 || (N == 384 && M <= (dense_tile<0?480:g_tune.gate_m))) && N % 32 == 0) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
  if (g_tune.small == 2 && N % 16 == 0) return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
  const int bopt = bf16_opt_env();
  if (bopt >= 1 && N % 128 == 0 && M >= 512) {
    if (bopt == 1) {
      a.swz_mode = 4;  // GM=8 horizontal M-strip serpentine: 13.75 MiB << 24 MiB L2 (cuts 3x p.y DRAM read -> 1x!)
      launch_gemm16<64, 128, 32, 32, 3, false, 1>(a, st);
      return;
    }
    if (bopt == 2) {
      a.swz_mode = 4;  // 48 KiB 2 CTAs/SM + GM=8 strip: 13.75 MiB << 24 MiB L2!
      launch_gemm16<64, 64, 32, 32, 3, false, 2>(a, st);
      return;
    }
    if (bopt == 3) {
      launch_gemm16<64, 128, 32, 32, 3, false, 1>(a, st);
      return;
    }
  }
  if (N % 128 == 0) launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else if (N % 64 == 0) launch_gemm16<128, 64, 64, 32, 3, false>(a, st);
  else launch_gemm16<128, 32, 32, 32, 3, false>(a, st);
}
static int woa_var_env() { return dense_woa; }
static bool launch_woa_var(const G16Args& a, cudaStream_t st, int wv) {
  if (wv == 1) return launch_gemm16<128, 128, 64, 32, 2, true, 2>(a, st), true;
  if (wv == 2) return launch_gemm16<64, 128, 32, 32, 3, true, 2>(a, st), true;
  if (wv == 3) return launch_gemm16<128, 128, 64, 32, 3, true, 1>(a, st), true;
  if (wv == 4) return launch_gemm16<64, 128, 64, 32, 3, true, 2>(a, st), true;
  if (wv == 5) return launch_gemm16<128, 128, 64, 64, 2, true, 2>(a, st), true;
  if (wv == 6) return launch_gemm16_k32<128, 128, 64, 32, 4, 2>(a, st), true;
  if (wv == 7) return launch_gemm16_k32<128, 128, 64, 64, 4, 2>(a, st), true;
  if (wv == 8) return launch_gemm16_k32<128, 128, 64, 32, 3, 2>(a, st), true;
  if (wv == 9) return launch_gemm16<64, 64, 64, 32, 4, true, 2>(a, st), true;
  if (wv == 10) return launch_gemm16<64, 64, 32, 32, 4, true, 2>(a, st), true;
  if (wv == 11) return launch_gemm16<64, 128, 64, 16, 3, true, 2>(a, st), true;
  if (wv == 12) return launch_gemm16_k32<64, 128, 64, 16, 6, 2>(a, st), true;
  return false;
}

void hybrid_gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, y, q, qs};
  // 128x256 tiles while they make two waves or more; smaller tiles for short chunks
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);
  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  if (g_tune.w16 == 1 && t256) return launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  if (g_tune.w16 == 2) return launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  if (g_tune.w16 == 3) return launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
  if (launch_woa_var(a, st, dense_tile<0 && M<512 ? 9 : woa_var_env())) return;
  if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}


} // namespace dsk
