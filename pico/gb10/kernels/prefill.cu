// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
//  - moe_prefill: the routed experts as a grouped GEMM. Rows are bucketed by expert (count, scan,
//    scatter), 64-row tiles of one expert, experts by descending count. Up: gathered e4m3 rows x
//    MXFP4 w1/w3 streamed from global, SwiGLU, routing weight, bf16, act_quant fused. Down: x w2,
//    each expert's output rounded to bf16. A combine sums each row's experts in ascending id order
//    in fp32 and adds the shared expert (dense FP8 GEMMs) last, as the reference does. The routed
//    scales from their 1-bit code when the weights carry it (dsk.h, ScaleCode), as in the decode.
#include <algorithm>
#include <cuda_fp16.h>

#include "comm/ring_dev.cuh"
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

namespace {

constexpr int kDimP = 5120, kInterP = 576;
constexpr int kKB1P = kDimP / 32, kKB2P = kInterP / 32;  // 160, 18 scale blocks per row
constexpr int kP1P = kDimP / 64, kP2P = kInterP / 64;    // 80, 9 steps of 64
constexpr size_t kW13P = (size_t)kInterP * kDimP / 2, kS13P = (size_t)kInterP * kKB1P;
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2, kS2P = (size_t)kDimP * kKB2P;
constexpr int kTileRows = 64;  // rows (token, expert pairs) per grouped-GEMM tile
// the experts' scale code (scale_code): 16-row tiles a matrix, words of a tile's code block
constexpr int kT13P = kInterP / 16, kT2P = kDimP / 16, kB13P = code_block_words(kP1P), kB2P = code_block_words(kP2P);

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


// Fused 4-rank wo_b FP8 GEMM + rank-order bf16 sum4: M along grid.x, N along grid.y so all M-tiles for
// an N-tile run concurrently and share W[0..3] (1 MB/N-tile) in L2. Eliminates 168 MB/layer p.part DRAM.
struct GemmSum4Args {
  const uint8_t *xq0, *xs0;
  size_t xq_rk_stride, xs_rk_stride;
  const uint8_t *W0, *S0;
  size_t w_rk_stride, s_rk_stride;
  int M, N, K;
  __nv_bfloat16* out;
  int ntiles = 0, mtiles = 0, swz_mode = 0, swz_grp = 0;
};

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA = 1, bool SMEM_SUM = false>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm_fp8_sum4(GemmSum4Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8, NSB = NI / 4;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(ACH * NTH == BM * 4 && BCH * NTH == BN * 4 && MI >= 2 && MI % 2 == 0 && NI % 4 == 0 &&
                    BN % 32 == 0 && WN % 32 == 0,
                "sum4 tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, N = a.N, K = a.K, KT = K / 64, KB = K / 32;

  int mt, nt;
  if (a.swz_mode == 1) {
    // W-stationary vertical strips of G N-tiles with serpentine M across strips
    const int bid = blockIdx.x, G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas, rem = bid - strip * strip_ctas;
    const int n_start = strip * G, gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn, n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else if (a.swz_mode == 2) {
    // X-stationary horizontal strips of G M-tiles with serpentine N across strips
    const int bid = blockIdx.x, G = a.swz_grp;
    const int strip_ctas = G * a.ntiles;
    const int strip = bid / strip_ctas, rem = bid - strip * strip_ctas;
    const int m_start = strip * G, gm = min(G, a.mtiles - m_start);
    const int n_idx = rem / gm, m_off = rem - n_idx * gm;
    mt = m_start + m_off;
    nt = (strip & 1) ? (a.ntiles - 1 - n_idx) : n_idx;
  } else {
    // Default: snake M order across N-tiles keeps most recent xq rows hot in L2
    nt = (int)blockIdx.y;
    mt = (nt & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
  }
  const int m0 = mt * BM, n0 = nt * BN;

  // NTH/4 is a multiple of 8 (NTH >= 32) -> ((r >> 1) & 3) and (n & 7) are invariant across j.
  const int r0 = tid >> 2, c0 = tid & 3;
  const uint32_t adst0 = r0 * 64 + 16 * (c0 ^ ((r0 >> 1) & 3));
  const uint32_t bdst0 = SA + adst0;
  constexpr uint32_t kRowStepBytes = (NTH >> 2) * 64;

  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0 + r0 + j * (NTH >> 2);
    const bool ok = row < M;
    if (ok) aok_mask |= (1u << j);
    asrc[j] = a.xq0 + (size_t)(ok ? row : 0) * K + 16 * c0;
  }
  const int n_init = n0 + r0;
  const uint8_t* p_W = a.W0 + (size_t)(n_init >> 3) * KT * 512 + (n_init & 7) * 64 + 16 * c0;
  const size_t b_jstep = (size_t)(NTH >> 5) * KT * 512;

  const uint8_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = a.xs0 + (size_t)row * KB;
  }
  const uint8_t* sfb_p[NSB];
#pragma unroll
  for (int ns = 0; ns < NSB; ++ns) {
    const int srow = (n0 + wn * WN + ns * 32) >> 5;
    sfb_p[ns] = a.S0 + (size_t)srow * KB;
  }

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
  const uint32_t s_end = s_base + (uint32_t)(STAGES * STG);
  const int total_steps = 4 * KT;
  int prk = 0, pkt = 0;
  size_t p_xq_off = 0;
  auto load_stage_cur = [&](uint32_t s0) {
    const size_t ak_off = p_xq_off + (size_t)pkt * 64;
    const uint8_t* pW_cur = p_W + (size_t)pkt * 512;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      cp_async16(s0 + adst0 + j * kRowStepBytes, asrc[j] + ak_off, (aok_mask >> j) & 1u);
#pragma unroll
    for (int j = 0; j < BCH; ++j)
      cp_async16(s0 + bdst0 + j * kRowStepBytes, pW_cur + (size_t)j * b_jstep, true);
  };
  auto adv_p = [&]() {
    if (++pkt == KT) {
      pkt = 0;
      ++prk;
      p_xq_off += a.xq_rk_stride;
      p_W += a.w_rk_stride;
    }
  };

  int srk = 0, skt = 0;
  size_t s_xs_off = 0, s_S_off = 0;
  uint32_t sfa_n[MI], sfb_n[NSB];
  auto load_sf_cur = [&]() {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
      sfa_n[mi] = __ldg(reinterpret_cast<const uint16_t*>(sfa_p[mi] + s_xs_off) + skt);
#pragma unroll
    for (int ns = 0; ns < NSB; ++ns)
      sfb_n[ns] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ns] + s_S_off) + skt);
  };
  auto adv_s = [&]() {
    if (++skt == KT) {
      skt = 0;
      ++srk;
      s_xs_off += a.xs_rk_stride;
      s_S_off += a.s_rk_stride;
    }
  };

  float sum[SMEM_SUM ? 1 : MI][SMEM_SUM ? 1 : NI][4];
  if constexpr (!SMEM_SUM) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sum[mi][ni][0] = sum[mi][ni][1] = sum[mi][ni][2] = sum[mi][ni][3] = 0.f;
  }
  float2* sSum = SMEM_SUM ? reinterpret_cast<float2*>(smem + STAGES * STG) : nullptr;

  pdl_launch_dependents();
  pdl_wait();

  // Seamless cross-rank prologue: preloads across rk boundaries without draining between ranks.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < total_steps) {
      load_stage_cur(s_base + (uint32_t)(s * STG));
      adv_p();
    }
    cp_async_commit();
  }
  load_sf_cur();
  adv_s();

  uint32_t s_rd = s_base;
  uint32_t s_wr = s_base + (uint32_t)((STAGES - 1) * STG);
#pragma unroll 1
  for (int rk = 0; rk < 4; ++rk) {
    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

    for (int kt = 0; kt < KT; ++kt) {
      uint32_t sfa_c[MI], sfb_c[NSB];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
      for (int ns = 0; ns < NSB; ++ns) sfb_c[ns] = sfb_n[ns];

      cp_async_wait<STAGES - 2>();
      __syncthreads();

      // Launch kb=0 ldsm4 before cp.async issue to overlap LDSM latency with cp.async.
      const uint32_t pa0 = s_rd + la_off0, pb0 = s_rd + lb_off0;
      const uint32_t pa1 = s_rd + la_off1, pb1 = s_rd + lb_off1;
      uint32_t af[2][4], bfr[NI][2];
      ldsm4(pa0, af[0][0], af[0][1], af[0][2], af[0][3]);
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj)
        ldsm4(pb0 + (uint32_t)(nj * 1024), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);

      if (prk < 4) {
        load_stage_cur(s_wr);
        adv_p();
      }
      cp_async_commit();

      // kb = 0: native QMMA.SF byte_id=0 + double-buffered af[2][4] + prefetch kb=1 fragments & next scales.
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int cur = mi & 1, nxt = cur ^ 1;
        if (mi + 1 < MI) {
          ldsm4(pa0 + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        } else {
          ldsm4(pa1, af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
          if (srk < 4) {
            load_sf_cur();
            adv_s();
          }
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          mma_e4m3_e4m3_b<0>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[ni][0], bfr[ni][1],
                             sfa_c[mi], sfb_c[ni >> 2]);
          if (mi == MI - 1 && (ni & 1) == 1) {
            const int nj = ni >> 1;
            ldsm4(pb1 + (uint32_t)(nj * 1024), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
                  bfr[2 * nj + 1][1]);
          }
        }
      }

      // kb = 1: native QMMA.SF byte_id=1 (af[0] and bfr already prefetched above).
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

      s_rd += (uint32_t)STG;
      if (s_rd == s_end) s_rd = s_base;
      s_wr += (uint32_t)STG;
      if (s_wr == s_end) s_wr = s_base;
    }

    if constexpr (!SMEM_SUM) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float bv = __bfloat162float(__float2bfloat16_rn(acc[mi][ni][j]));
            sum[mi][ni][j] = (rk == 0) ? bv : (sum[mi][ni][j] + bv);
          }
    } else {
      int slot = 0;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const float b0 = __bfloat162float(__float2bfloat16_rn(acc[mi][ni][0]));
          const float b1 = __bfloat162float(__float2bfloat16_rn(acc[mi][ni][1]));
          const float b2 = __bfloat162float(__float2bfloat16_rn(acc[mi][ni][2]));
          const float b3 = __bfloat162float(__float2bfloat16_rn(acc[mi][ni][3]));
          if (rk == 0) {
            sSum[slot * NTH + tid] = make_float2(b0, b1);
            sSum[(slot + 1) * NTH + tid] = make_float2(b2, b3);
          } else if (rk < 3) {
            const float2 v01 = sSum[slot * NTH + tid];
            const float2 v23 = sSum[(slot + 1) * NTH + tid];
            sSum[slot * NTH + tid] = make_float2(v01.x + b0, v01.y + b1);
            sSum[(slot + 1) * NTH + tid] = make_float2(v23.x + b2, v23.y + b3);
          } else {
            const float2 v01 = sSum[slot * NTH + tid];
            const float2 v23 = sSum[(slot + 1) * NTH + tid];
            acc[mi][ni][0] = v01.x + b0;
            acc[mi][ni][1] = v01.y + b1;
            acc[mi][ni][2] = v23.x + b2;
            acc[mi][ni][3] = v23.y + b3;
          }
          slot += 2;
        }
      if (rk == 3) {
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
        for (int i = tid; i < BM * (BN / 8); i += NTH) {
          const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
          if (row < M)
            *reinterpret_cast<uint4*>(a.out + (size_t)row * N + n0 + 8 * c8) =
                *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
        }
        return;
      }
    }
  }

  if constexpr (!SMEM_SUM) {
    cp_async_wait<0>();
    __syncthreads();
    constexpr int LDC = BN + 8;
    __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(sum[mi][ni][0], sum[mi][ni][1]);
        *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(sum[mi][ni][2], sum[mi][ni][3]);
      }
    __syncthreads();
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.out + (size_t)row * N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  }
}

static int sum4_swz_env() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_SUM4_SWZ");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA = 1, bool SMEM_SUM = false>
void launch_gemm_fp8_sum4(GemmSum4Args a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t ring_bytes = (size_t)STAGES * (BM + BN) * 64;
  const size_t smem = SMEM_SUM ? (ring_bytes + (size_t)BM * BN * 4)
                               : std::max<size_t>(ring_bytes, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8_sum4<BM, BN, WM, WN, STAGES, MIN_CTA, SMEM_SUM>, smem), attr = true;
  const int mtiles = (a.M + BM - 1) / BM, ntiles = a.N / BN;
  a.mtiles = mtiles;
  a.ntiles = ntiles;
  const int swz = sum4_swz_env();
  if ((swz >= 1 && swz <= 4) && mtiles > 1 && ntiles > 1) {
    a.swz_mode = (swz == 3) ? 1 : ((swz == 4) ? 2 : swz);
    a.swz_grp = (swz >= 3) ? 4 : 8;
  } else {
    a.swz_mode = 0;
    a.swz_grp = 1;
  }
  const dim3 grid = a.swz_mode ? dim3(mtiles * ntiles) : dim3(mtiles, ntiles);
  launch_pdl(k_gemm_fp8_sum4<BM, BN, WM, WN, STAGES, MIN_CTA, SMEM_SUM>, grid, dim3(NTH), smem, st, true, a);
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

static int woa_swz_env() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_WOA_SWZ");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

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

// Four bf16 partials summed in fp32 in order, rounded once (comm's sum8_bf16 and reduce16).
__global__ void k_sum4_bf16(const uint4* __restrict__ part, size_t slot16, size_t n16, uint4* __restrict__ out) {
  pdl_launch_dependents();
  pdl_wait();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    float s[8], f[8];
    bf16x8(part[i], s);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      bf16x8(part[k * slot16 + i], f);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += f[j];
    }
    out[i] = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                        pack_bf16x2(s[6], s[7]));
  }
}

// =============================================================================================
// Routed experts.
struct MoePArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][5120], ue8m0 [M][160]
  const int* idx;          // [M][6] expert ids
  const float* wts;        // [M][6] routing weights
  int M, E;
  MoeWeights w;
  int *cnt, *off, *cursor, *ntiles;
  int4* tiles;     // per 64-row tile: expert, first bucket position, rows, the expert's picks (k_moe_bucket)
  int* perm_tok;   // [P] token of each bucketed pair
  float* perm_w;   // [P] its routing weight
  int* pos_of;     // [M][6] bucket position of each pick
  uint8_t *hq, *hs;           // [P][576], [P][18]: the re-quantised SwiGLU output
  __nv_bfloat16* dout;        // [P][5120]: each pick's expert output, bf16
  const __nv_bfloat16* shout; // [M][5120]: the shared expert's output, bf16
  float* y;                   // [M][5120]
  int* done;                  // [40][ceil(M / 64)] picks finished per (column block, row group): fused combine
  int cb0, ncb;               // down and combine: column blocks [cb0, cb0 + ncb) of 128
  int l2;  // L2 priorities, bits: 1 up's weights evict_first for experts with one tile, 2 down's
           // likewise (and the combine's single-use traffic evict_first), 4 x (up), h and the fused
           // down's outputs evict_last;
           // 8 alone: the hinted instructions with evict_normal everywhere; 0: no hints at all
  int gcb;  // k_moe_down_g: column blocks per CTA
  int upf;  // k_moe_up_p: weights prefetched into L2 this many chunks past the registers' (0: none)
};

constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;

// Where the i-th of nt tiles in descending order runs when k > 0: the order takes one tile from the
// front (the experts with most picks, whose later tiles find the weights in L2 and compute) and then k
// from the back (one-tile experts, which stream their weights), so that DRAM and the tensor cores work
// side by side.
__device__ __forceinline__ int tile_pos(int i, int nt, int k) {
  if (k <= 0) return i;
  const int f = (nt + k) / (k + 1);  // front tiles
  if (i < f) return i * (k + 1);
  const int j = nt - 1 - i;
  return j / k * (k + 1) + 1 + j % k;
}

// One CTA of 1024 threads, E <= 1024: the picks per expert (shared-memory atomics, one per group
// of lanes with the same expert), offsets by expert id, cursors reset, and the tile list: experts by
// descending count, ties by id (the longest-running tiles first), then reordered by tile_pos(ord).
__global__ void __launch_bounds__(1024) k_moe_bucket(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                                                     int* __restrict__ off, int* __restrict__ cursor,
                                                     int* __restrict__ ntiles, int4* __restrict__ tiles,
                                                     int* __restrict__ done, int ndone, int ord, int tile_rows) {
  __shared__ int sc[1024], snt[1024], wsum[32], stot;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  pdl_launch_dependents();
  pdl_wait();
  for (int i = e; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();
  for (int i = e; i < P; i += 1024) {
    const int x = idx[i];
    const unsigned peers = __match_any_sync(__activemask(), x);
    if (lane == __ffs(peers) - 1) atomicAdd(&sc[x], __popc(peers));
  }
  __syncthreads();
  const int c = sc[e];
  // block-wide exclusive scan of v (the same pattern twice)
  auto scan = [&](int v) {
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int w = wsum[lane], wi = w;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, wi, o);
        if (lane >= o) wi += u;
      }
      wsum[lane] = wi - w;
    }
    __syncthreads();
    const int ex = incl - v + wsum[warp];
    __syncthreads();
    return ex;
  };
  const int ex = scan(c);
  if (e < E) {
    cnt[e] = c, off[e] = ex, cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  int rank = e;
  if (e < E) {
    rank = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      rank += cj > c || (cj == c && j < e);
    }
  }
  const int nt = (c + tile_rows - 1) / tile_rows;
  snt[rank] = nt;
  __syncthreads();
  const int mine = snt[e];  // tiles of the expert ranked e
  const int start = scan(mine);
  snt[e] = start;
  if (e == 1023) *ntiles = stot = start + mine;
  __syncthreads();
  if (e < E)
    for (int j = 0; j < nt; ++j)
      tiles[tile_pos(snt[rank] + j, stot, ord)] = make_int4(e, ex + j * tile_rows, min(tile_rows, c - j * tile_rows), c);
}

__global__ void k_moe_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int n,
                              const int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ perm_tok,
                              float* __restrict__ perm_w, int* __restrict__ pos_of) {
  pdl_launch_dependents();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  // one atomic per group of lanes with the same expert; a pick's place inside its bucket does not
  // change any result
  const int e = idx[i];
  const unsigned peers = __match_any_sync(__activemask(), e);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cursor[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

// Each row's six bucket positions in ascending expert id (the order the combine sums them in).
__global__ void k_moe_sortpos(const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
                              int* __restrict__ pos_srt) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], pos[k] = pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) pos_srt[m * kTopK + k] = pos[k];
}

// Up: CTA = (64 intermediate rows q, one 64-row tile of an expert), 4 warps; warp w streams w1 and w3
// rows q*64 + 16w .. +15 (L3 layout: each lane loads its own 16 bytes per 64 k) straight from global
// into registers, KU steps ahead, while the tile's gathered activation rows pass through shared
// memory in chunks of 64*KU k (double-buffered cp.async). Activation fragments follow L3's k order.
// CS: w1's and w3's scales from their 1-bit code (a.w.c1, c3): a step's word is its code word or, flagged
// raw, the raw one (the decode's k_moe_up), into the same MMAs in the same order. The tiles' flags are read
// first, in by the time the weights' loads go out (they wait for the tile's token ids).
template <int KU, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_up_p(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  __shared__ union {
    struct {
      __align__(16) uint8_t sA[2][kTileRows * KC];
      __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
    } k;
    __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  } smu;
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];  // (read beside the count: entries past it are stale, never used)
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;  // this warp's n16 group of w1 / w3
  const int mt = (rows + 15) / 16;              // m16 tiles with rows
  // CS: the tiles' code blocks (cbo: their word offset) and raw flags: sfl[warp][3 mat + j], steps 32j .. 32j + 31
  // of w1 (mat 0) or w3, read beside the token ids (in shared memory: in registers they spill)
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  // weights evict_first unless another tile of the expert reads them again
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&smu.k.sA[0][0]), sS0 = smem_addr(&smu.k.sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < kTileRows * (KC / 16) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16<H>(sA0 + buf * kTileRows * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < kTileRows) {
      if constexpr (KU == 4)
        cp_async8<H>(sS0 + buf * kTileRows * (KC / 32) + tid * (KC / 32),
                     a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
      else
        cp_async4_p<H>(sS0 + buf * kTileRows * (KC / 32) + tid * (KC / 32),
                       a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    }
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  // the L2 prefetch of a chunk: lanes 0-15 the 16 lines of this warp's w1 rows, 16-31 of w3's, lanes 0
  // and 1 the line of s1's and s3's
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  // CS: steps p0 .. p0 + KU - 1's raw flags of w1 (mat 0) or w3
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u,
                               pol_w);
        s[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u,
                               pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[4][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &smu.k.sA[buf][0];
    const uint8_t* S = &smu.k.sS[buf][0];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        sw[u][mat] = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;  // 32-k block within the chunk
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> sH
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&smu.sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(smu.sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// 128-row weight-sharing MoE up: 512 threads (4 M-warps x 4 N-warps = 16 warps/SM, 1 CTA/SM),
// 3-stage cp.async pipeline of KC = 128 (KU = 2): sA (48 KiB) + sS (1.5 KiB) + sW (24 KiB) + sfl (96 B)
// = 75,360 B <= 100 KiB SMEM. Each warp handles 32 rows (MI = 2) -> ~100 regs, 0 spills, 2x warp occupancy
// vs k_moe_up_p, and ~40% less w1+w3 DRAM traffic at M = 8192 while staying 100% bit-exact.

// Expand 8 packed e2m1 nibbles (4 bytes in v) into aligned uint2 {b0, b1}, each byte holding
// one 4-bit e2m1 value in bits 5:2. Bit-identical to e2m1x4_expand + e2m1x4_expand_hi in 6 SASS ops (-40% ALU).
__device__ __forceinline__ uint2 e2m1x8_expand(uint32_t v) {
  const uint32_t lo = (v << 2) & 0x3C3C3C3Cu;
  const uint32_t hi = (v >> 2) & 0x3C3C3C3Cu;
  return make_uint2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
}

// Block-scaled FP8xFP4 MMA with compile-time hardware scale selectors (BA/BB: byte 0..3; TA: 0..1; TB: 0..3).
template <uint16_t BA, uint16_t TA, uint16_t BB, uint16_t TB>
__device__ __forceinline__ void mma_e4m3_e2m1_sel(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint2 b, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y),
        "r"(sfa), "h"(BA), "h"(TA), "r"(sfb), "h"(BB), "h"(TB));
}

// L1-cached global loads carrying optional L2 cache policy (for weights/scales shared by M-warps on the same SM).
template <bool H>
__device__ __forceinline__ uint4 ldg128_l1(const void* p, uint64_t pol) {
  uint4 r;
  if constexpr (H)
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32_l1(const void* p, uint64_t pol) {
  uint32_t r;
  if constexpr (H)
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

// V2 high-occupancy 128-row weight-sharing MoE up (DSGB10_PF_UP_V2=1):
// - 256 threads = 2 M-warps (64 rows each, MI=4) x 4 N-warps (64 cols/CTA), 2 CTAs/SM = 16 warps/SM
// - 3-stage cp.async pipeline of KC=64: sA[3][128*64] (24 KiB) + sW[3][2*4*512] (12 KiB)
//   + sS[2][128*4] (1 KiB) + sxq[128] (512 B) + sxs[128] (512 B) + sfl (96 B) = 39,008 B <= 48 KiB
// - Hardware QMMA.SF scale selectors (BA=blk, TA=0..1, BB=2h+blk, TB=0..1): 2x fewer sS LDS, 2x fewer scale LDGs,
//   zero sfa/sfb shifts & masks, 6-op e2m1x8_expand, mi-outer zero-WARPSYNC inner loop,
//   hoisted CS flag word, ring-buffer slot counter (zero % 3), STACK:0, 100% bit-exact to k_moe_up_p.
constexpr int kUpV2Stages = 3;
constexpr int kUpV2Smem =
    kUpV2Stages * 128 * 64 + kUpV2Stages * 2 * 4 * 512 + 2 * 128 * 4 + 128 * 4 + 128 * 4 + 4 * 6 * 4;
static_assert(kUpV2Smem == 39008 && kUpV2Smem <= 49152 && 2 * kUpV2Smem <= 101376, "2 CTAs/SM on GB10");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v2(MoePArgs a) {
  constexpr int STG = kUpV2Stages;
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;                                               // 24,576 B: [3][128*64]
  uint8_t* sW = sA + STG * 128 * 64;                              // 12,288 B: [3][2][4][512]
  uint8_t* sS = sW + STG * 2 * 4 * 512;                           //  1,024 B: [2][128*4]
  uint32_t* sxq = reinterpret_cast<uint32_t*>(sS + 2 * 128 * 4);  //    512 B: [128] tok * kDimP
  uint32_t* sxs = sxq + 128;                                      //    512 B: [128] tok * kKB1P
  uint32_t* sfl = sxs + 128;                                      //     96 B: [4][6]
  uint16_t* sS16 = reinterpret_cast<uint16_t*>(sS);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  if (CS && wm == 0 && lane < 6)
    sfl[wn * 6 + lane] = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  if (tid < 128) {
    const int tok = (tid < rows) ? a.perm_tok[te.y + tid] : 0;
    sxq[tid] = (uint32_t)((size_t)tok * kDimP);
    sxs[tid] = (uint32_t)((size_t)tok * kKB1P);
  }
  __syncthreads();

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const uint32_t sA0 = smem_addr(sA), sW0 = smem_addr(sW), sS0 = smem_addr(sS);
  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);

  auto load_stage = [&](int p, int slot) {
    const int r0 = tid >> 2, c4 = tid & 3;
    const uint32_t sa_dst = sA0 + slot * 8192 + r0 * 64 + 32 * ((c4 >> 1) ^ ((r0 >> 1) & 1)) + 16 * (c4 & 1);
    const uint32_t k_off = (uint32_t)(p * 64 + 16 * c4);
    cp_async16<H>(sa_dst, a.xq + sxq[r0] + k_off, r0 < rows, pol_x);
    cp_async16<H>(sa_dst + 4096, a.xq + sxq[r0 + 64] + k_off, (r0 + 64) < rows, pol_x);
    const uint8_t* wsrc = (wm ? a.w.w3 : a.w.w1) + w_off;
    cp_async16<H>(sW0 + slot * 4096 + (wm * 4 + wn) * 512 + lane * 16, wsrc + (size_t)p * 512, true, pol_w);
    if ((p & 1) == 0 && tid < 128) {
      cp_async4_p<H>(sS0 + (((p >> 1) & 1) * 512) + tid * 4, a.xs + sxs[tid] + p * 2, tid < rows, pol_x);
    }
    cp_async_commit();
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2(wsrc + (size_t)(p + a.upf) * 512);
  };
  auto load_sc = [&](uint32_t& dst, int p, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p;
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? sfl[wn * 6 + 3 * (t & 1) + 0] : 0u;
  uint32_t sc_cur = 0;
  load_stage(0, 0);
  load_stage(1, 1);
  load_sc(sc_cur, 0, fl_cur);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  int rd_slot = 0;

  for (int p = 0; p < kP1P; ++p) {
    if (p + 1 < kP1P) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (p + 2 < kP1P) {
      const int wr_slot = (rd_slot == 0) ? 2 : (rd_slot - 1);
      load_stage(p + 2, wr_slot);
    }

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (p + 1 < kP1P) {
      if constexpr (CS) {
        fl_cur >>= 1;
        if (((p + 1) & 31) == 0) fl_cur = sfl[wn * 6 + 3 * (t & 1) + ((p + 1) >> 5)];
      }
      load_sc(sc_cur, p + 1, fl_cur);
    }

    const uint8_t* W_slot = sW + rd_slot * 4096 + wn * 512 + lane * 16;
    const uint4 w1v = *reinterpret_cast<const uint4*>(W_slot);
    const uint4 w3v = *reinterpret_cast<const uint4*>(W_slot + 2048);
    const uint16_t* S_slot = sS16 + (((p >> 1) & 1) * 256) + (p & 1);
    const int ss_row0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
    const uint32_t sfa01 = S_slot[ss_row0 * 2];
    const uint32_t sfa23 = S_slot[(ss_row0 + 64) * 2];
    const uint8_t* A_slot = sA + rd_slot * 8192 + (wm * 16 + g) * 64;

    auto do_blk = [&](auto blk_ic) {
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)BLK;
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      const uint2 bw0 = e2m1x8_expand(BLK ? w1v.y : w1v.x);
      const uint2 bw1 = e2m1x8_expand(BLK ? w1v.w : w1v.z);
      const uint2 bw2 = e2m1x8_expand(BLK ? w3v.y : w3v.x);
      const uint2 bw3 = e2m1x8_expand(BLK ? w3v.w : w3v.z);

      const uint8_t* Ap = A_slot + 32 * (BLK ^ ((g >> 1) & 1)) + 8 * t;
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 2048);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 2048 + 512);
        const uint32_t sfa = (MI < 2) ? sfa01 : sfa23;
        mma_e4m3_e2m1_sel<BA, TA, BB0, 0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, 0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, 1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, 1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
    };
    do_blk(std::integral_constant<int, 0>{});
    do_blk(std::integral_constant<int, 1>{});
    rd_slot = (rd_slot == 2) ? 0 : (rd_slot + 1);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  const int mt = (wm == 0) ? ((total_m16 + 1) >> 1) : (total_m16 >> 1);
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r_base = (2 * mi + wm) * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// V3 half-barrier KC=128 3-stage MoE up (DSGB10_PF_UP_V2=2):
// - 256 threads = 2 M-warps (MI=4) x 4 N-warps (64 cols/CTA), 2 CTAs/SM = 16 warps/SM
// - 3-stage cp.async pipeline of KC=128: sA[3][128*128] = 49,152 B (48 KiB -> 2 CTAs/SM!)
// - ONLY 40 __syncthreads() barriers (HALF of V2!), 2x deeper cp.async latency hiding (384 K)
// - w1/w3 streamed via L1-cached ldg128_l1 (dead across __syncthreads() & load_a -> STACK:0!)
// - xs direct via ldg32_l1 with TA=0..1, w-scales via TB=0..3 (1 LDG per 2 p-steps)
// - 6-op e2m1x8_expand, mi-outer zero-WARPSYNC inner loop, STACK:0, 100% bit-exact to k_moe_up_p.
constexpr int kUpV3Stages = 3;
constexpr int kUpV3Smem = kUpV3Stages * 128 * 128;
static_assert(kUpV3Smem == 49152 && 2 * kUpV3Smem <= 101376, "2 CTAs/SM on GB10 (48 KiB)");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v3(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 = (uint32_t)((size_t)(r0 < rows ? a.perm_tok[te.y + r0] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off1 = (uint32_t)((size_t)((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
  const uint32_t xs_off0 = (rs0 < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0] * kKB1P) : 0u;
  const uint32_t xs_off1 = ((rs0 + 64) < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 64] * kKB1P) : 0u;

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ (rr0 & 3)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint4 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg128_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg128_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((wm ? a.w.w3 : a.w.w1) + w_off + (size_t)(p + a.upf) * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    // Load u=0 weights and chunk xs scales right after load_a (0 weight/sfa regs live across load_a!)
    uint4 wv[2];
    load_w(wv, 2 * c);
    const int r_s0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
    const uint32_t sfa01 = (r_s0 < rows) ? ldg32_l1<H>(a.xs + xs_off0 + c * 4, pol_x) : 0x7F7F7F7Fu;
    const uint32_t sfa23 = ((r_s0 + 64) < rows) ? ldg32_l1<H>(a.xs + xs_off1 + c * 4, pol_x) : 0x7F7F7F7Fu;

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    const uint8_t* A_slot = sA + rd_off + (wm * 16 + g) * 128;
    const uint32_t sa_off0 = 32 * (g & 3) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, bool load_u1) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? wv[0].y : wv[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? wv[0].w : wv[0].z);
      const uint2 bw2 = e2m1x8_expand(BLK ? wv[1].y : wv[1].x);
      const uint2 bw3 = e2m1x8_expand(BLK ? wv[1].w : wv[1].z);

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 4096);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 4096 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : sfa23;
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      if (load_u1) load_w(wv, 2 * c + 1);
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, true);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, false);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  const int mt = (wm == 0) ? ((total_m16 + 1) >> 1) : (total_m16 >> 1);
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r_base = (2 * mi + wm) * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// Bit-reversed (r & 3) -> {0,2,1,3}: eliminates ALL LDGSTS.128 quarter-warp bank conflicts on KC=128
// while keeping LDS.64 half-warps 100% bank-conflict-free (0 conflicts on both writes and reads).
__device__ __forceinline__ uint32_t row_swz4(int r) {
  return (uint32_t)(((r & 1) << 1) | ((r >> 1) & 1));
}

// V4 (DSGB10_PF_UP_V2=3): PURE k_moe_up_v3 + row_swz4 ONLY (clean bisect of 11.9M SMEM bank conflict fix).
// Identical L2 policy, load_w schedule, register usage, and SASS shape to k_moe_up_v3; 0 bank conflicts, 0-bit exact.
constexpr int kUpV4Smem = kUpV3Smem;
static_assert(kUpV4Smem == 49152 && 2 * kUpV4Smem <= 101376, "2 CTAs/SM on GB10 (48 KiB)");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v4(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 = (uint32_t)((size_t)(r0 < rows ? a.perm_tok[te.y + r0] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off1 = (uint32_t)((size_t)((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
  const uint32_t xs_off0 = (rs0 < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0] * kKB1P) : 0u;
  const uint32_t xs_off1 = ((rs0 + 64) < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 64] * kKB1P) : 0u;

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ row_swz4(rr0)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint4 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg128_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg128_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((wm ? a.w.w3 : a.w.w1) + w_off + (size_t)(p + a.upf) * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    uint4 wv[2];
    load_w(wv, 2 * c);
    const int r_s0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
    const uint32_t sfa01 = (r_s0 < rows) ? ldg32_l1<H>(a.xs + xs_off0 + c * 4, pol_x) : 0x7F7F7F7Fu;
    const uint32_t sfa23 = ((r_s0 + 64) < rows) ? ldg32_l1<H>(a.xs + xs_off1 + c * 4, pol_x) : 0x7F7F7F7Fu;

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    const uint8_t* A_slot = sA + rd_off + (wm * 16 + g) * 128;
    const uint32_t sa_off0 = 32 * row_swz4(g) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, bool load_u1) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? wv[0].y : wv[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? wv[0].w : wv[0].z);
      const uint2 bw2 = e2m1x8_expand(BLK ? wv[1].y : wv[1].x);
      const uint2 bw3 = e2m1x8_expand(BLK ? wv[1].w : wv[1].z);

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 4096);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 4096 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : sfa23;
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      if (load_u1) load_w(wv, 2 * c + 1);
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, true);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, false);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  const int mt = (wm == 0) ? ((total_m16 + 1) >> 1) : (total_m16 >> 1);
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r_base = (2 * mi + wm) * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// V4p (DSGB10_PF_UP_V2=4): V4 (row_swz4, normal L2 policy — NO evict_last!) + lean load_w pipelining ONLY.
// Hides w1/w3 global LDG.128 latency across 16 QMMAs (u=0 blk=1 -> u=1) and 16 QMMAs + BAR.SYNC (u=1 blk=1 -> next c)
// without manual LDS ping-pong or sfa cross-loop bloat. STACK:0, <=128 regs, 0 odd desc[UR], 0-bit exact.
template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v4p(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  uint64_t pol_w = 0;
  if constexpr (H) pol_w = l2_policy((a.l2 & 1) && te.w <= 128);

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 = (uint32_t)((size_t)(r0 < rows ? a.perm_tok[te.y + r0] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off1 = (uint32_t)((size_t)((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
  const uint32_t xs_off0 = (rs0 < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0] * kKB1P) : 0u;
  const uint32_t xs_off1 = ((rs0 + 64) < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 64] * kKB1P) : 0u;

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ row_swz4(rr0)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint4 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg128_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg128_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((wm ? a.w.w3 : a.w.w1) + w_off + (size_t)(p + a.upf) * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint4 wv[2];
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_w(wv, 0);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    const int r_s0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
    const uint32_t sfa01 = (r_s0 < rows) ? ldg32_l1<false>(a.xs + xs_off0 + c * 4, 0ull) : 0x7F7F7F7Fu;
    const uint32_t sfa23 = ((r_s0 + 64) < rows) ? ldg32_l1<false>(a.xs + xs_off1 + c * 4, 0ull) : 0x7F7F7F7Fu;

    const uint8_t* A_slot = sA + rd_off + (wm * 16 + g) * 128;
    const uint32_t sa_off0 = 32 * row_swz4(g) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, int next_w_p, bool do_next_w) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? wv[0].y : wv[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? wv[0].w : wv[0].z);
      const uint2 bw2 = e2m1x8_expand(BLK ? wv[1].y : wv[1].x);
      const uint2 bw3 = e2m1x8_expand(BLK ? wv[1].w : wv[1].z);
      // On BLK==1, wv is dead -> immediately issue next w1/w3 LDG.128 BEFORE the 16 QMMAs!
      if (do_next_w) load_w(wv, next_w_p);

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 4096);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 4096 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : sfa23;
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, 0, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, 2 * c + 1, true);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, 0, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, 2 * (c + 1), c + 1 < NCH);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  const int mt = (wm == 0) ? ((total_m16 + 1) >> 1) : (total_m16 >> 1);
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r_base = (2 * mi + wm) * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// V5 (DSGB10_PF_UP_V2=5): High-ratio MI=8 (BM=128, BN=64, KC=128, STG=3, 128th = 1 M-warp x 4 N-warps, 2 CTAs/SM = 8 warps/SM).
// - HALVES e2m1x8_expand ALU ops per QMMA (0.75 vs 1.5 in V3 -> directly crushes 24.9% math_pipe_throttle!)
// - HALVES w1/w3 LDG.128 loads & scale loads per CTA (1 M-warp vs 2 M-warps; 2x less L1/L2 traffic!)
// - 128 QMMAs per BAR.SYNC (40 barriers total) + 32-QMMA load_w pipelining (crushes 22.9% long_scoreboard!)
// - 2 independent CTAs/SM (2 warps/SMSP like 161-TFLOPS k_gemm_fp8, PLUS inter-CTA barrier hiding & 255-reg budget -> STACK:0!)
// - Zero SMEM bank conflicts (row_swz4 on sA[3][128*128]), plain cp_async16 (0 odd desc[UR]), 0-bit exact!
constexpr int kUpV5Smem = kUpV3Smem;
static_assert(kUpV5Smem == 49152 && 2 * kUpV5Smem <= 101376, "2 CTAs/SM on GB10 (48 KiB)");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(128, 2) k_moe_up_v5(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wn = warp;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 = (uint32_t)((size_t)((r0 + 0)  < rows ? a.perm_tok[te.y + r0 + 0]  : 0) * kDimP + 16 * c4);
  const uint32_t xq_off1 = (uint32_t)((size_t)((r0 + 32) < rows ? a.perm_tok[te.y + r0 + 32] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off2 = (uint32_t)((size_t)((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off3 = (uint32_t)((size_t)((r0 + 96) < rows ? a.perm_tok[te.y + r0 + 96] : 0) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (t >> 1) * 16 + g + 8 * (t & 1);
  const uint32_t xs_off0 = ((rs0 + 0)  < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 0]  * kKB1P) : 0u;
  const uint32_t xs_off1 = ((rs0 + 32) < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 32] * kKB1P) : 0u;
  const uint32_t xs_off2 = ((rs0 + 64) < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 64] * kKB1P) : 0u;
  const uint32_t xs_off3 = ((rs0 + 96) < rows) ? (uint32_t)((size_t)a.perm_tok[te.y + rs0 + 96] * kKB1P) : 0u;

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ row_swz4(rr0)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0 + 0,             a.xq + xq_off0 + k_off,      (rr0 + 0)  < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 0,     a.xq + xq_off0 + k_off + 64, (rr0 + 0)  < rows);
    cp_async16(sa_wr + swz0 + 4096,          a.xq + xq_off1 + k_off,      (rr0 + 32) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 4096,  a.xq + xq_off1 + k_off + 64, (rr0 + 32) < rows);
    cp_async16(sa_wr + swz0 + 8192,          a.xq + xq_off2 + k_off,      (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192,  a.xq + xq_off2 + k_off + 64, (rr0 + 64) < rows);
    cp_async16(sa_wr + swz0 + 12288,         a.xq + xq_off3 + k_off,      (rr0 + 96) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 12288, a.xq + xq_off3 + k_off + 64, (rr0 + 96) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint4 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg128<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg128<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 6) == 0)
      prefetch_l2(((lane & 1) ? a.w.w3 : a.w.w1) + off + (size_t)a.upf * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint4 wv[2];
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384u);
  load_w(wv, 0);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[8][4][4];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    const uint32_t sfa01 = ((rs0 + 0)  < rows) ? ldg32_l1<H>(a.xs + xs_off0 + c * 4, pol_x) : 0x7F7F7F7Fu;
    const uint32_t sfa23 = ((rs0 + 32) < rows) ? ldg32_l1<H>(a.xs + xs_off1 + c * 4, pol_x) : 0x7F7F7F7Fu;
    const uint32_t sfa45 = ((rs0 + 64) < rows) ? ldg32_l1<H>(a.xs + xs_off2 + c * 4, pol_x) : 0x7F7F7F7Fu;
    const uint32_t sfa67 = ((rs0 + 96) < rows) ? ldg32_l1<H>(a.xs + xs_off3 + c * 4, pol_x) : 0x7F7F7F7Fu;

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    const uint8_t* A_slot = sA + rd_off + g * 128;
    const uint32_t sa_off0 = 32 * row_swz4(g) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, int next_w_p, bool do_next_w) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? wv[0].y : wv[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? wv[0].w : wv[0].z);
      const uint2 bw2 = e2m1x8_expand(BLK ? wv[1].y : wv[1].x);
      const uint2 bw3 = e2m1x8_expand(BLK ? wv[1].w : wv[1].z);
      // On BLK==1, wv is dead -> immediately issue next w1/w3 LDG.128 BEFORE all 32 QMMAs!
      if (do_next_w) load_w(wv, next_w_p);

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 2048);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 2048 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : (MI < 4) ? sfa23 : (MI < 6) ? sfa45 : sfa67;
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      do_mi(std::integral_constant<int, 4>{});
      do_mi(std::integral_constant<int, 5>{});
      do_mi(std::integral_constant<int, 6>{});
      do_mi(std::integral_constant<int, 7>{});
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, 0, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, 2 * c + 1, true);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, 0, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, 2 * (c + 1), c + 1 < NCH);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= total_m16) break;
    const int r_base = mi * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// L1-cached 64-bit global load with optional L2 cache policy (for 1x8 warp pairs sharing 128B w1/w3 lines in L1).
template <bool H>
__device__ __forceinline__ uint2 ldg64_l1(const void* p, uint64_t pol) {
  uint2 r;
  if constexpr (H)
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

// V6 (DSGB10_PF_UP_V2=6): 1x8 warps (BM=128, BN=64, MI=8, NI=1 (w1+w3), 256 threads = 2 CTAs/SM = 16 WARPS/SM!).
// Combines V5's 2x e2m1x8_expand ALU reuse (0.75 vs 1.5 ALU/QMMA) with V3's full 16 warps/SM DRAM MLP!
// - Exact same 64 acc regs as V3 (acc[8][2][4]), HALF the w/bw regs (4+4 vs 8+8), <=128 regs, STACK:0!
// - Warps 2k (nh=0) & 2k+1 (nh=1) split 16-col nq via L1-cached ldg64_l1 (zero redundant M-warp w1/w3 traffic)
// - if (nh) sw >>= 16 aligns scale bytes 2,3 -> 0,1 so compile-time BB=BLK works with zero branch/duplication
// - 48 KiB SMEM (KC=128, STG=3, 40 barriers), row_swz4 (0 SMEM bank conflicts), plain cp_async16 (0 odd desc[UR]), 0-bit exact!
constexpr int kUpV6Smem = kUpV3Smem;
static_assert(kUpV6Smem == 49152 && 2 * kUpV6Smem <= 101376, "2 CTAs/SM on GB10 (48 KiB)");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v6(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x, nq = q * 4 + (warp >> 1), nh = warp & 1;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 = (uint32_t)((size_t)(r0 < rows ? a.perm_tok[te.y + r0] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off1 = (uint32_t)((size_t)((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (t >> 1) * 16 + g + 8 * (t & 1);
  auto load_sfa = [&](int r_off, int c) -> uint32_t {
    const int r = rs0 + r_off;
    if (r >= rows) return 0x7F7F7F7Fu;
    const uint32_t off = (uint32_t)((size_t)__ldg(a.perm_tok + te.y + r) * kKB1P);
    return ldg32_l1<H>(a.xs + off + c * 4, pol_x);
  };

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16 + (size_t)nh * 8);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ row_swz4(rr0)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint2 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg64_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg64_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((nh ? a.w.w3 : a.w.w1) + off + (size_t)a.upf * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[8][2][4];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
    acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
  }

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    uint2 wv[2];
    load_w(wv, 2 * c);
    const uint32_t sfa01 = load_sfa(0, c);
    const uint32_t sfa23 = load_sfa(32, c);
    const uint32_t sfa45 = load_sfa(64, c);
    const uint32_t sfa67 = load_sfa(96, c);

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (nh) sw >>= 16;
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    const uint8_t* A_slot = sA + rd_off + g * 128;
    const uint32_t sa_off0 = 32 * row_swz4(g) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, bool load_u1) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB = (uint16_t)BLK;
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? wv[0].y : wv[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? wv[1].y : wv[1].x);

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 2048);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 2048 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : (MI < 4) ? sfa23 : (MI < 6) ? sfa45 : sfa67;
        mma_e4m3_e2m1_sel<BA, TA, BB, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB, TB1>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      do_mi(std::integral_constant<int, 4>{});
      do_mi(std::integral_constant<int, 5>{});
      do_mi(std::integral_constant<int, 6>{});
      do_mi(std::integral_constant<int, 7>{});
      if (load_u1) load_w(wv, 2 * c + 1);
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, true);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, false);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= total_m16) break;
    const int r_base = mi * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
        const int col = 8 * warp + 2 * t;
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][0][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][1][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// V7 (DSGB10_PF_UP_V2=7): 1x8 warps (16 warps/SM) + full load_w software pipelining (STACK:0 thanks to 4-reg wv!).
// Hides w1/w3 LDG.64 across 16 QMMAs (u=0 blk=1 -> u=1) AND 16 QMMAs + BAR.SYNC + load_a (u=1 blk=1 -> next c)
// while keeping 0.75 expand ALU/QMMA, <=128 regs, STACK:0, 48 KiB SMEM, 16 warps/SM, 0 odd desc[UR], 0-bit exact!
template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v7(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x, nq = q * 4 + (warp >> 1), nh = warp & 1;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 = (uint32_t)((size_t)(r0 < rows ? a.perm_tok[te.y + r0] : 0) * kDimP + 16 * c4);
  const uint32_t xq_off1 = (uint32_t)((size_t)((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (t >> 1) * 16 + g + 8 * (t & 1);
  auto load_sfa = [&](int r_off, int c) -> uint32_t {
    const int r = rs0 + r_off;
    if (r >= rows) return 0x7F7F7F7Fu;
    const uint32_t off = (uint32_t)((size_t)__ldg(a.perm_tok + te.y + r) * kKB1P);
    return ldg32_l1<H>(a.xs + off + c * 4, pol_x);
  };

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16 + (size_t)nh * 8);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ row_swz4(rr0)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint2 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg64_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg64_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((nh ? a.w.w3 : a.w.w1) + off + (size_t)a.upf * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint2 wv0[2];
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_w(wv0, 0);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[8][2][4];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
    acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
  }

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (nh) sw >>= 16;
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    // Issue u=1 weights into separate 4-reg wv1 NOW -> 32 FULL QMMAs of hiding before u=1!
    uint2 wv1[2];
    load_w(wv1, 2 * c + 1);

    const uint32_t sfa01 = load_sfa(0, c);
    const uint32_t sfa23 = load_sfa(32, c);
    const uint32_t sfa45 = load_sfa(64, c);
    const uint32_t sfa67 = load_sfa(96, c);

    const uint8_t* A_slot = sA + rd_off + g * 128;
    const uint32_t sa_off0 = 32 * row_swz4(g) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, uint2 (&w_use)[2], bool prefetch_next_c) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB = (uint16_t)BLK;
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? w_use[0].y : w_use[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? w_use[1].y : w_use[1].x);
      // On u=0 BLK=1, wv0 is 100% dead -> issue c+1 wv0 NOW -> 48 FULL QMMAs + BAR.SYNC + load_a of hiding!
      if (prefetch_next_c) load_w(wv0, 2 * (c + 1));

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 2048);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 2048 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : (MI < 4) ? sfa23 : (MI < 6) ? sfa45 : sfa67;
        mma_e4m3_e2m1_sel<BA, TA, BB, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB, TB1>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      do_mi(std::integral_constant<int, 4>{});
      do_mi(std::integral_constant<int, 5>{});
      do_mi(std::integral_constant<int, 6>{});
      do_mi(std::integral_constant<int, 7>{});
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, wv0, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, wv0, c + 1 < NCH);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, wv1, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, wv1, false);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= total_m16) break;
    const int r_base = mi * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
        const int col = 8 * warp + 2 * t;
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][0][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][1][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

constexpr int kTileRows128 = 128;
constexpr int kUp128Stages = 3;
constexpr int kUp128Smem =
    kUp128Stages * kTileRows128 * 128 + kUp128Stages * kTileRows128 * 4 + kUp128Stages * 2 * 4 * 2 * 512 + 4 * 6 * 4;
static_assert(kUp128Smem == 75360 && kUp128Smem <= 101376, "fits GB10 100 KiB SMEM");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(512, 1) k_moe_up_p128(MoePArgs a) {
  constexpr int KU = 2, KC = 64 * KU, NCH = kDimP / KC, STG = kUp128Stages;  // KC=128, NCH=40, STG=3
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;                                              // [3][128 * 128] = 49152
  uint8_t* sS = sA + STG * kTileRows128 * KC;                    // [3][128 * 4]   = 1536
  uint8_t* sW = sS + STG * kTileRows128 * (KC / 32);             // [3][2][4][2][512] = 24576
  uint32_t* sfl = reinterpret_cast<uint32_t*>(sW + STG * 2 * 4 * 2 * 512);  // [4][6] = 96

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;  // wm in 0..3 (32 rows each), wn in 0..3 (16 cols each)
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;
  const int wrows = max(0, min(32, rows - wm * 32));
  const int mt = (wrows + 15) / 16;  // 0..2

  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  if (CS && wm == 0 && lane < 6)
    sfl[wn * 6 + lane] = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);

  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows128);
  const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);

  // 512 threads load 128 * 128 / 16 = 1024 16B chunks -> exactly 2 chunks per thread!
  uint32_t xq_off[2];
  uint32_t rok_mask = 0;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = tid + 512 * j, r = i >> 3, c16 = i & 7;
    const bool ok = r < rows;
    if (ok) rok_mask |= (1u << j);
    const int tok = ok ? a.perm_tok[base + r] : 0;
    xq_off[j] = (uint32_t)((size_t)tok * kDimP + 16 * c16);
  }
  uint32_t xs_off = 0;
  const bool sok = tid < rows;
  if (tid < kTileRows128 && sok) xs_off = (uint32_t)((size_t)a.perm_tok[base + tid] * kKB1P);
  __syncthreads();

  const uint32_t sA0 = smem_addr(sA), sS0 = smem_addr(sS), sW0 = smem_addr(sW);
  const int w_mat = wm >> 1, w_u = wm & 1;  // each of the 4 M-warps loads 1 (mat, u) slice of sW!
  const uint8_t* w_src_base = (w_mat ? a.w.w3 : a.w.w1) + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;

  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[wn * 6 + 3 * mat + (p0 >> 5)] >> (p0 & 31)) & 3u;
  };
  auto load_stage = [&](int buf, int c) {
    const uint32_t a_base = sA0 + buf * kTileRows128 * KC;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + 512 * j, r = i >> 3, c16 = i & 7;
      cp_async16<H>(a_base + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                    a.xq + xq_off[j] + c * KC, (rok_mask >> j) & 1u, pol_x);
    }
    if (tid < kTileRows128)
      cp_async4_p<H>(sS0 + buf * kTileRows128 * 4 + tid * 4, a.xs + xs_off + c * 4, sok, pol_x);
    cp_async16<H>(sW0 + ((buf * 2 + w_mat) * 8 + wn * 2 + w_u) * 512 + lane * 16,
                  w_src_base + (size_t)(c * KU + w_u) * 512, true, pol_w);
    cp_async_commit();
  };
  auto load_sc = [&](uint32_t (&sc)[2][2], int p0) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if constexpr (CS) {
        sc[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u, pol_w);
        sc[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u, pol_w);
      } else {
        sc[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        sc[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  // Prime STG - 1 = 2 stages
  load_stage(0, 0);
  load_stage(1, 1);
  uint32_t sc_next[2][2];
  load_sc(sc_next, 0);

  for (int c = 0; c < NCH; ++c) {
    uint32_t sc[2][2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int m = 0; m < 2; ++m) sc[u][m] = sc_next[u][m];
    if (c + 1 < NCH) load_sc(sc_next, (c + 1) * KU);
    cp_async_wait<STG - 2>();
    __syncthreads();
    if (c + STG - 1 < NCH) load_stage((c + STG - 1) % STG, c + STG - 1);
    else cp_async_commit();

    if (mt > 0) {
      const int buf = c % STG, p0 = c * KU;
      const uint8_t* A = sA + buf * kTileRows128 * KC + wm * 32 * KC;
      const uint8_t* S = sS + buf * kTileRows128 * 4 + wm * 32 * 4;
      uint32_t sw[2][2];
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int mat = 0; mat < 2; ++mat) {
          sw[u][mat] = sc[u][mat];
          if constexpr (CS)
            if (!(chunk_flags(p0, mat) >> u & 1u))
              sw[u][mat] = ((sc[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
        }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint4 wv[2] = {
            *reinterpret_cast<const uint4*>(sW + ((buf * 2 + 0) * 8 + wn * 2 + u) * 512 + lane * 16),
            *reinterpret_cast<const uint4*>(sW + ((buf * 2 + 1) * 8 + wn * 2 + u) * 512 + lane * 16),
        };
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int unit = 2 * u + blk;
          uint32_t af[2][4], sfa[2];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            if (mi >= mt) break;
            const int r = mi * 16 + g;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
            af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
            sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * 4 + unit];
          }
#pragma unroll
          for (int mat = 0; mat < 2; ++mat)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (&wv[mat].x)[2 * h + blk];
              const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
              const uint32_t sfb = (sw[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
              for (int mi = 0; mi < 2; ++mi)
                if (mi < mt)
                  mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
            }
        }
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  __nv_bfloat16 (*sH)[64 + 8] = reinterpret_cast<__nv_bfloat16 (*)[64 + 8]>(sm);
  if (mt > 0) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (mi >= mt) break;
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = wm * 32 + mi * 16 + g + 8 * hr;
        const float rw = r < rows ? a.perm_w[base + r] : 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 16) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// The fused combine for one (column block, row group) whose picks are all done: per row, the outputs
// summed in ascending expert id in fp32, then the shared expert; 16 threads per row, 8 columns each.
// The dout lines are dead afterwards and leave L2 without a write-back.
template <bool H>
__device__ void combine_group(const MoePArgs& a, int cb, int grp) {
  const int sub = threadIdx.x & 15, c0 = cb * 128 + 8 * sub;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  const int m_end = min(a.M, (grp + 1) * kGroupRows);
  for (int m0 = grp * kGroupRows; m0 < m_end; m0 += 8) {
    const int m = m0 + (threadIdx.x >> 4);
    const bool ok = m < m_end;
    int ex[kTopK], pos[kTopK];
    if (ok) {
#pragma unroll
      for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
      for (int i = 1; i < kTopK; ++i)
#pragma unroll
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            const int te = ex[j], tp = pos[j];
            ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
          }
      float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + c0));
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      }
      const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + c0, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      stg_f8<H>(a.y + (size_t)m * kDimP + c0, s, pol_s);
    }
    __syncwarp();
    if (ok && (sub & 7) == 0)
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.dout + (size_t)pos[k] * kDimP + c0) : "memory");
  }
}

// Down: CTA = (128 output columns, one 64-row tile of an expert), 4 warps of 2 n16 groups each; the
// tile's h rows (all of K = 576) sit in shared memory, w2 streams from global into registers.
// FUSED: column-block-major order (one column block of all picks' outputs, P x 256 B, stays in L2),
// and each CTA counts its rows into their (column block, 64-row group); the CTA that completes a
// group runs its combine. Otherwise k_moe_combine runs afterwards over outputs that went to DRAM.
// CS: w2's scales from their 1-bit code (a.w.c2), as in k_moe_up_p; the flags read before the h rows.
template <bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128) k_moe_down_p(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP;  // 9 steps in 3 batches
  __shared__ __align__(16) uint8_t sA[kTileRows * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[kTileRows * kKB2P];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int ng = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x);  // output columns ng*128 .. +127
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t* cp[2] = {};  // CS: this warp's two tiles' code blocks and raw flags (bit p: step p)
  uint32_t fl[2] = {};
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cp[i] + kP2P);
    }
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS)
          s[u][i] = ldg32_sel<H>(fl[i] >> p0, 1u << u, sp[i] + (size_t)(p0 + u) * 32, cp[i] + p0 + u, pol_w);
        else
          s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[u][i] = s[u][i];
        if constexpr (CS)
          if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[u][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  cp_async_wait<0>();
  __syncthreads();
  compute(wa, sa, 0);
  load_w(wa, sa, 2 * KU);
  compute(wb, sb, KU);
  compute(wa, sa, 2 * KU);
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __shared__ int sgrp[kTileRows], nsgrp;
    if (tid == 0) nsgrp = 0;
    __syncthreads();  // every thread's stores precede the releases below
    const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
    if (tid < rows) {
      const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
      const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      __threadfence();
      if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
    __syncthreads();
    for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
  }
}

// Down, a CTA per (tile, a.gcb column blocks of 128): the tile's h rows go to shared memory once, w2
// streams from global into registers D steps of 64 k ahead with no break between column blocks, and
// each block's bf16 outputs leave through shared memory, 32 rows at a time, while the next block's
// first weights are in flight (46.7 KB of shared memory: 2 CTAs per SM, as k_moe_down_p). FUSED as in
// k_moe_down_p: the grid runs column group by column group, and the CTA that completes a (column
// block, 64-row group) runs its combine. Every output is k_moe_down_p's sum, in its order.
constexpr int kDownGSmem = kTileRows * kInterP + kTileRows * kKB2P + 32 * (128 + 8) * 2;

template <int D, bool FUSED, bool H>
__global__ void __launch_bounds__(128) k_moe_down_g(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (s[j][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
      // the slot's next step: D past this one, in this block or the next
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

template <bool H>
__global__ void __launch_bounds__(128) k_moe_combine(MoePArgs a) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  for (int c = a.cb0 * 16 + threadIdx.x; c < (a.cb0 + a.ncb) * 16; c += 128) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const uint4 v = ldg128<H>(a.dout + (size_t)pos[k] * kDimP + 8 * c, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    }
    const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + 8 * c, pol_s);
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    stg_f8<H>(a.y + (size_t)m * kDimP + 8 * c, s, pol_s);
  }
}

// The combine fused into the reduce-scatter of its output (moe_combine_rs). A quarter (rank k's rows
// [k rq, (k + 1) rq) of the column group) is one stream of rq * cols fp32, posted in pieces of up to
// cap / 4 bytes as comm's bulk reduce-scatter posts them, with its pipeline: piece i + 1 summed into
// its send buffer while i travels, then i reduced and i + 2 summed in. A send buffer's 16 bytes are
// four columns of a row: its six outputs in ascending expert id, then the shared expert, in fp32 from
// 0 as k_moe_combine adds them (zeros past M). This rank's quarter of the four contributions is summed
// in rank order (comm's sum4_f32) and rounded to bf16.
struct CombRsArgs {
  const __nv_bfloat16 *dout, *shout;
  const int* pos_srt;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

__global__ void __launch_bounds__(256) k_moe_combine_rs(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)a.rq * a.cols * 4, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto sums = [&](int m, int col) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint2 v[kTopK + 1];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint2*>(a.dout + (size_t)pos[k] * kDimP + col));
      v[kTopK] = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
#pragma unroll
      for (int k = 0; k <= kTopK; ++k)
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
    }
    return make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3]));
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 4;  // element of the quarter's stream
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; k++) sb[(size_t)k * pl + j] = sums(k * a.rq + r, col);
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
      const size_t e = (i * piece + (size_t)j * 16) / 4;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);  // s - 1's send buffer, as in comm's reduce_scatter_bulk_kernel
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}


__device__ __forceinline__ void red_add_v2_f32(float* p, float v0, float v1) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v0), "f"(v1) : "memory");
}
__device__ __forceinline__ uint2 ldg64_h(const void* p, uint64_t pol) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p), "l"(pol));
  return r;
}

struct L2DownArgs {
  const uint8_t *hq, *hs;
  const int4* tiles;
  const int *ntiles, *perm_tok;
  MoeWeights w;
  float* y_grp;  // [M][group_cols] fp32/fp16/bf16 pinned in persisting L2
  int M, cb0, ncb, gcb, group_cols;
  int sub_tiles = 1;
  int n16_0 = 0, n16_cnt = 0;  // 16-col tile units (supports gcols=320, 256, 512, 1024)
  const int *cnt = nullptr, *off = nullptr;  // Wave-7 persistent-expert scheduling
  int persist_per = 0;
};

constexpr int kDownL2Smem = kTileRows * kInterP + kTileRows * kKB2P + kTileRows * 4;

// L2-resident column-grouped MoE down: reuses sA (h rows) across gcb column blocks of 128, streams w2
// with optional 1-bit scale_code CS, rounds each expert output to exact bf16, and accumulates directly
// into persisting-L2 fp32 y_grp via Blackwell native REDG.E.ADD.F32x2 (zero dout DRAM traffic).
template <int D, bool CS>
__global__ void __launch_bounds__(128, 2) k_moe_down_l2(L2DownArgs a) {
  constexpr int LDA = kInterP, NS = kP2P;
  static_assert(NS % D == 0, "D must divide 9");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(sS + kTileRows * kKB2P);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + blockIdx.x * a.gcb;
  const int nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;

  // Multi-tile experts reuse w2 in the non-persisting L2 slice; single-tile weights & hq stream (evict_first)
  // so y_grp stays 100% resident inside GB10's persisting L2 partition.
  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint64_t pol_h = l2_policy(1);
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<true>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                     a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  if (tid < kTileRows) sTok[tid] = tid < rows ? a.perm_tok[base + tid] : -1;

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P : nullptr;

  uint4 w[D][2];
  uint32_t s[D][2];
  uint32_t fl[2] = {0, 0}, fl_next[2] = {0, 0};
  auto load_flags = [&](int b, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      dst[0] = ldg32<true>(c0 + (size_t)(8 * b + 0) * kB2P + kP2P, pol_w);
      dst[1] = ldg32<true>(c0 + (size_t)(8 * b + 1) * kB2P + kP2P, pol_w);
    }
  };
  auto load_step = [&](int j, int b, int p, const uint32_t (&f)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<true>(w0 + st * 512, pol_w);
      if constexpr (CS) {
        const uint32_t* cp = c0 + (size_t)(8 * b + i) * kB2P + p;
        s[j][i] = ldg32_sel<true>(f[i], 1u << p, s0 + st * 32, cp, pol_w);
      } else {
        s[j][i] = ldg32<true>(s0 + st * 32, pol_w);
      }
    }
  };

  load_flags(0, fl);
#pragma unroll
  for (int j = 0; j < D; ++j) load_step(j, 0, j, fl);
  cp_async_wait<0>();
  __syncthreads();

  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
    if constexpr (CS) {
      if (b + 1 < nb) load_flags(b + 1, fl_next);
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int j = p % D;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!(fl[i] >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
      const int np = p + D;
      const int nb_step = b + np / NS;
      if (nb_step < nb) load_step(j, nb_step, np % NS, nb_step == b ? fl : fl_next);
    }
    if constexpr (CS) {
      fl[0] = fl_next[0];
      fl[1] = fl_next[1];
    }

    const int col2 = (cb1 + b - a.cb0) * 128 + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
      if (m0 >= 0) {
        float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
          red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
        }
      }
      if (m1 >= 0) {
        float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
          red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
        }
      }
    }
  }
}

// 128-row weight-sharing L2-resident MoE down: 512 threads (4 M-warps x 4 N-warps = 16 warps/SM, 1 CTA/SM),
// sA (72 KiB) + sS (2.25 KiB) + sTok (512 B) + sW2[3][4][2][512] (12 KiB) = 88,832 B <= 100 KiB SMEM.
// MI = 2 (32 rows/warp) -> ~100 regs, 0 spills, 2x warp occupancy, ~40% less w2 DRAM traffic at M = 8192.

__device__ __forceinline__ void red_add_v2_f16(__half* p, float v0, float v1) {
  const __half2 h = __floats2half2_rn(v0, v1);
  const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
  asm volatile("red.global.add.noftz.f16x2 [%0], %1;" ::"l"(p), "r"(u) : "memory");
}
__device__ __forceinline__ void red_add_v2_bf16(__nv_bfloat16* p, uint32_t bf16x2) {
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" ::"l"(p), "r"(bf16x2) : "memory");
}

// V2 high-occupancy 256-col L2-resident MoE down:
// - 256 threads = 8 N-warps x 32 cols = 256 cols/CTA (all 8 warps share 64 rows, MI=4 -> zero math_pipe_throttle!)
// - sA[9][64][64] (36,864 B) with k_gemm_fp8 XOR swizzle -> zero-bank-conflict ldmatrix.x4 (1 instr vs 2x LDS.64)
// - sS[64][20] (1,280 B, 2-byte aligned pairs) + sTok[64] (256 B) -> total 38,400 B -> 2 CTAs/SM = 16 warps/SM!
// - D=2 double-buffered w2 loads (gstep parity) -> <=128 regs, 0 spills, 2x occupancy!
// - Templated on FP16_Y: false = exact FP32 y_grp, true = native FP16x2 L2 atomic (halves y_grp L2 footprint!)
constexpr int kDownL2V2Smem = 9 * 64 * 64 + 64 * 20 + 64 * 4;  // 38,400 B
static_assert(kDownL2V2Smem == 38400 && 2 * kDownL2V2Smem <= 101376, "2 CTAs/SM on GB10");

template <bool CS, int YMODE>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v2(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 36,864 B: [9][64][64]
  uint8_t* sS = sA + 9 * 64 * 64;                      // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:    [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int n16_0 = (a.n16_cnt > 0) ? a.n16_0 : (a.cb0 * 8);
  const int n16_cnt = (a.n16_cnt > 0) ? a.n16_cnt : (a.gcb * 8);
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int n16_base = (a.sub_tiles > 1) ? n16_0 : (n16_0 + (int)blockIdx.x * n16_cnt);
  const int nb2 = (n16_cnt > 2 * warp) ? ((n16_cnt - 2 * warp + 15) >> 4) : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) / 16;

  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint32_t sA0 = smem_addr(sA);
  // Load 64 x 576 B (2304 x 16B = 9 per thread) into 9 slabs of [64][64] with XOR swizzle (no L2 hint on cp.async -> 0 odd desc[UR]!)
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = tid + j * 256;
    const int r = i / 36, c16 = i % 36;
    const int p = c16 >> 2, c = c16 & 3;
    cp_async16(sA0 + p * 4096 + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 256) {
    const int r = i / kKB2P, k = i % kKB2P;
    sS[r * 20 + k] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + k] : 127;
  }
  if (tid < kTileRows) sTok[tid] = tid < rows ? a.perm_tok[base + tid] : -1;

  // Each of the 8 warps owns 2 adjacent n16 groups (= 32 cols); advancing b by 1 jumps 16 n16 groups (= 256 cols)
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(n16_base + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(n16_base + 2 * warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_base + 2 * warp) * kB2P : nullptr;

  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  uint32_t fl[2] = {0, 0}, fl_next[2] = {0, 0};
  auto load_flags = [&](int b, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      dst[0] = ldg32<true>(c0 + (size_t)(16 * b + 0) * kB2P + kP2P, pol_w);
      dst[1] = ldg32<true>(c0 + (size_t)(16 * b + 1) * kB2P + kP2P, pol_w);
    }
  };
  auto load_step = [&](uint4 (&wd)[2], uint32_t (&sd)[2], int b, int p, const uint32_t (&f)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(16 * b + i) * kP2P + p;
      wd[i] = ldg128<true>(w0 + st * 512, pol_w);
      if constexpr (CS) {
        const uint32_t* cp = c0 + (size_t)(16 * b + i) * kB2P + p;
        sd[i] = ldg32_sel<true>(f[i], 1u << p, s0 + st * 32, cp, pol_w);
      } else {
        sd[i] = ldg32<true>(s0 + st * 32, pol_w);
      }
    }
  };

  load_flags(0, fl);
  load_step(w_cur, s_cur, 0, 0, fl);
  load_step(w_nxt, s_nxt, 0, 1, fl);
  cp_async_wait<0>();
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);
  const int total_steps = nb2 * NS;

  float acc[4][4][4];
  for (int b = 0; b < nb2; ++b) {
    if constexpr (CS) {
      if (b + 1 < nb2) load_flags(b + 1, fl_next);
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int gstep = b * NS + p;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s_cur[i];
        if constexpr (CS)
          if (!(fl[i] >> p & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const uint8_t* slab = sA + p * 4096;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                           : (blk == 0 ? w_cur[i].z : w_cur[i].w);
            b0[2 * i + h] = e2m1x4_expand(word);
            b1[2 * i + h] = e2m1x4_expand_hi(word);
            sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
          }
        const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + r_ld_base;
          const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
          const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
          const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            mma_e4m3_e2m1(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sfb[jj]);
        }
      }
      w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
      s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
      const int ng = gstep + 2;
      if (ng < total_steps) {
        const int nb_step = (p + 2 >= NS) ? (b + 1) : b;
        const int np_step = (p + 2 >= NS) ? (p + 2 - NS) : (p + 2);
        load_step(w_nxt, s_nxt, nb_step, np_step, nb_step == b ? fl : fl_next);
      }
    }
    if constexpr (CS) {
      fl[0] = fl_next[0];
      fl[1] = fl_next[1];
    }

    const int col2 = (n16_base - n16_0) * 16 + 256 * b + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
      if constexpr (YMODE == 2) {
        __nv_bfloat16* yg_bf = reinterpret_cast<__nv_bfloat16*>(a.y_grp);
        if (m0 >= 0) {
          __nv_bfloat16* row0 = yg_bf + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_bf16(row0 + 8 * jj, p01);
          }
        }
        if (m1 >= 0) {
          __nv_bfloat16* row1 = yg_bf + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_bf16(row1 + 8 * jj, p23);
          }
        }
      } else if constexpr (YMODE == 1) {
        __half* yg_h = reinterpret_cast<__half*>(a.y_grp);
        if (m0 >= 0) {
          __half* row0 = yg_h + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f16(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          __half* row1 = yg_h + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f16(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      } else {
        if (m0 >= 0) {
          float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      }
    }
  }
}

// Wave-3 Target 5A helpers (0 odd desc[UR], L1-cached scales, evict-first hs)
__device__ __forceinline__ uint32_t ldg32_l1_sel(uint32_t flags, uint32_t mask, const void* a, const void* b,
                                                 uint64_t pol) {
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
__device__ __forceinline__ uint16_t ldg16_ef(const void* p, uint64_t pol) {
  uint16_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(r) : "l"(p), "l"(pol));
  return r;
}

// Wave-3 V3 BM=128 BN=256 L2-resident MoE down (DSGB10_PF_DOWN_V2=4, 100% 0-bit exact FP32):
// - 512 threads = 16 N-warps x 16 cols (1 n16/warp) x ALL 128 rows (MI=8) -> 1 CTA per 128-row tile (2x LESS w2 traffic!)
// - 3-stage streaming hq via LDG.E.NA.128.EF -> STS.128 (27,648 B SMEM, ~100 KiB L1 left, ZERO L2 pollution, 0 odd desc[UR]!)
// - Unserialized cycle-1 prologue (hq0, hq1, w2(0), w2(1), fl, hs, perm_tok ALL issued before BAR.SYNC!)
// - Multi-tile expert w2 pinned L2::evict_last (1-tile evict_first); L1-cached scales; coalesced u16 hs load
constexpr int kDownL2V3Smem = 3 * 128 * 64 + 128 * 20 + 128 * 4;  // 27,648 B
static_assert(kDownL2V3Smem == 27648 && kDownL2V3Smem <= 49152, "fits default 48 KiB SMEM");

template <bool CS>
__global__ void __launch_bounds__(512, 1) k_moe_down_l2_v3(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 24,576 B: [3][128][64]
  uint8_t* sS = sA + 3 * 128 * 64;                     // 2,560 B:  [128][20]
  int* sTok = reinterpret_cast<int*>(sS + 128 * 20);   // 512 B:    [128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int e = te.x;
  const int base = te.y;
  const int rows = te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) >> 4;
  const int n16 = a.n16_0 + warp;

  const uint64_t pol_ef = l2_policy(1);
  const uint64_t pol_w = l2_policy(te.w <= 128 ? 1 : 2);

  // Thread mapping for 128 x 64 B slab = 512 x 16 B (1 uint4/thread/slab, 0 bank conflicts on STS.128 & LDS.64!)
  const int r_ld = tid >> 2, c_ld = tid & 3;
  const bool hq_ok = (r_ld < rows);
  const uint8_t* hq_p = a.hq + (size_t)(base + (hq_ok ? r_ld : 0)) * kInterP + 16 * c_ld;
  const int sa_wr_off = r_ld * 64 + 32 * ((c_ld >> 1) ^ ((r_ld >> 1) & 1)) + 16 * (c_ld & 1);

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16 * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16 * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16) * kB2P : nullptr;

  auto load_hq = [&](int p) -> uint4 {
    return hq_ok ? ldg128<true>(hq_p + p * 64, pol_ef) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_w = [&](int p) -> uint4 { return ldg128<true>(w0 + (size_t)p * 512, pol_w); };
  auto load_s = [&](int p, uint32_t fl) -> uint32_t {
    if constexpr (CS)
      return ldg32_l1_sel(fl, 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
    else
      return ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
  };

  // Cycle-1 unserialized prologue: issue ALL independent DRAM loads BEFORE any wait/barrier!
  const uint4 hq0 = load_hq(0);
  uint4 hq1 = load_hq(1);
  uint4 w_cur = load_w(0);
  uint4 w_nxt = load_w(1);
  const uint32_t fl = CS ? ldg32_l1<true>(c0 + kP2P, pol_w) : 0u;

  if (tid < 128) sTok[tid] = (tid < rows) ? (int)ldg32<true>(a.perm_tok + base + tid, pol_ef) : -1;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + j * 512;
    if (i < 128 * 9) {
      const int r = i / 9, k2 = i % 9;
      const uint16_t v = (r < rows) ? ldg16_ef(a.hs + (size_t)(base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
      *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
    }
  }
  *reinterpret_cast<uint4*>(sA + sa_wr_off) = hq0;
  uint32_t s_cur = load_s(0, fl);
  uint32_t s_nxt = load_s(1, fl);
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);

  float acc[8][2][4];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
    acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
  }

#pragma unroll
  for (int p = 0; p < NS; ++p) {
    uint4 hq2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_nxt2 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_nxt2 = 0u;
    if (p + 2 < NS) {
      hq2 = load_hq(p + 2);
      w_nxt2 = load_w(p + 2);
      s_nxt2 = load_s(p + 2, fl);
    }

    uint32_t sw = s_cur;
    if constexpr (CS) {
      if (!((fl >> p) & 1u)) sw = ((s_cur >> g) & 0x01010101u) + a.w.c2.base4;
    }
    const uint8_t* slab = sA + (p % 3) * 8192;

#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const uint32_t word0 = (blk == 0) ? w_cur.x : w_cur.y;
      const uint32_t word1 = (blk == 0) ? w_cur.z : w_cur.w;
      const uint32_t b00 = e2m1x4_expand(word0), b10 = e2m1x4_expand_hi(word0);
      const uint32_t b01 = e2m1x4_expand(word1), b11 = e2m1x4_expand_hi(word1);
      const uint32_t sfb0 = (sw >> (8 * blk)) & 0xFFu;
      const uint32_t sfb1 = (sw >> (8 * (2 + blk))) & 0xFFu;
      const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        if (mi >= mt) break;
        const int r = mi * 16 + r_ld_base;
        const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
        const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
        const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
        mma_e4m3_e2m1(acc[mi][0], lo.x, hi.x, lo.y, hi.y, b00, b10, sfa, sfb0);
        mma_e4m3_e2m1(acc[mi][1], lo.x, hi.x, lo.y, hi.y, b01, b11, sfa, sfb1);
      }
    }

    w_cur = w_nxt;
    s_cur = s_nxt;
    if (p + 2 < NS) {
      w_nxt = w_nxt2;
      s_nxt = s_nxt2;
    }
    if (p + 1 < NS) {
      *reinterpret_cast<uint4*>(sA + ((p + 1) % 3) * 8192 + sa_wr_off) = hq1;
      hq1 = hq2;
      __syncthreads();
    }
  }

  // Exact FP32 reduction epilogue (0-bit identical to k_moe_down_l2_v2 & k_moe_down_p)
  const int col2 = 16 * warp + 2 * t;
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= mt) break;
    const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
    if (m0 >= 0) {
      float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
      const uint32_t p0 = pack_bf16x2(acc[mi][0][0], acc[mi][0][1]);
      const uint32_t p1 = pack_bf16x2(acc[mi][1][0], acc[mi][1][1]);
      red_add_v2_f32(row0 + 0, bf16_lo(p0), bf16_hi(p0));
      red_add_v2_f32(row0 + 8, bf16_lo(p1), bf16_hi(p1));
    }
    if (m1 >= 0) {
      float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
      const uint32_t p0 = pack_bf16x2(acc[mi][0][2], acc[mi][0][3]);
      const uint32_t p1 = pack_bf16x2(acc[mi][1][2], acc[mi][1][3]);
      red_add_v2_f32(row1 + 0, bf16_lo(p0), bf16_hi(p0));
      red_add_v2_f32(row1 + 8, bf16_lo(p1), bf16_hi(p1));
    }
  }
}

// Wave-3 V3_64 BM=64 BN=256 2-CTA/SM L2-resident MoE down (DSGB10_PF_DOWN_V2=5, 100% 0-bit exact FP32):
// - 256 threads = 8 N-warps x 32 cols x 64 rows, 2 CTAs/SM (16 warps/SM), 9,728 B SMEM
// - Replaces cp.async with 2-stage LDG.E.NA.128.EF -> STS.128 (eliminates hq L2 pollution, 0 odd desc[UR]!)
// - Multi-tile expert w2 pinned L2::evict_last; L1-cached scales; coalesced u16 hs; unserialized cycle-1 prologue
constexpr int kDownL2V3_64Smem = 2 * 64 * 64 + 64 * 20 + 64 * 4;  // 9,728 B
static_assert(kDownL2V3_64Smem == 9728 && 2 * kDownL2V3_64Smem <= 49152, "2 CTAs/SM in default SMEM");

template <bool CS>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v3_64(L2DownArgs a) {
  constexpr int NS = kP2P;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 8,192 B: [2][64][64]
  uint8_t* sS = sA + 2 * 64 * 64;                      // 1,280 B: [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:   [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) >> 4;
  const int n16_w = a.n16_0 + 2 * warp;

  const uint64_t pol_ef = l2_policy(1);
  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 2);

  const int r_ld = tid >> 2, c_ld = tid & 3;
  const uint8_t* hq_p = a.hq + (size_t)(base + (r_ld < rows ? r_ld : 0)) * kInterP + 16 * c_ld;
  const int sa_wr_off = r_ld * 64 + 32 * ((c_ld >> 1) ^ ((r_ld >> 1) & 1)) + 16 * (c_ld & 1);

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16_w * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16_w * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_w) * kB2P : nullptr;

  auto load_hq = [&](int p) -> uint4 {
    return (r_ld < rows) ? ldg128<true>(hq_p + p * 64, l2_policy(1)) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_w = [&](uint4 (&wd)[2], int p) {
    wd[0] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    wd[1] = ldg128<true>(w0 + (size_t)(kP2P + p) * 512, pol_w);
  };
  auto load_s = [&](uint32_t (&sd)[2], int p, const uint32_t (&fl)[2]) {
    if constexpr (CS) {
      sd[0] = ldg32_l1_sel(fl[0], 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
      sd[1] = ldg32_l1_sel(fl[1], 1u << p, s0 + (size_t)(kP2P + p) * 32, c0 + kB2P + p, pol_w);
    } else {
      sd[0] = ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
      sd[1] = ldg32_l1<true>(s0 + (size_t)(kP2P + p) * 32, pol_w);
    }
  };

  // Cycle-1 unserialized prologue
  const uint4 hq0 = load_hq(0);
  uint4 hq1 = load_hq(1);
  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  load_w(w_cur, 0);
  load_w(w_nxt, 1);
  const uint32_t fl[2] = {CS ? ldg32_l1<true>(c0 + kP2P, pol_w) : 0u,
                          CS ? ldg32_l1<true>(c0 + kB2P + kP2P, pol_w) : 0u};

  if (tid < 64) sTok[tid] = (tid < rows) ? (int)ldg32<true>(a.perm_tok + base + tid, pol_ef) : -1;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + j * 256;
    if (i < 64 * 9) {
      const int r = i / 9, k2 = i % 9;
      const uint16_t v = (r < rows) ? ldg16_ef(a.hs + (size_t)(base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
      *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
    }
  }
  *reinterpret_cast<uint4*>(sA + sa_wr_off) = hq0;
  load_s(s_cur, 0, fl);
  load_s(s_nxt, 1, fl);
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);
  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
  for (int p = 0; p < NS; ++p) {
    uint32_t sw[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      sw[i] = s_cur[i];
      if constexpr (CS)
        if (!((fl[i] >> p) & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
    }
    const uint8_t* slab = sA + (p & 1) * 4096;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t word0 = (blk == 0) ? w_cur[i].x : w_cur[i].y;
        const uint32_t word1 = (blk == 0) ? w_cur[i].z : w_cur[i].w;
        const uint32_t b00 = e2m1x4_expand(word0), b10 = e2m1x4_expand_hi(word0);
        const uint32_t b01 = e2m1x4_expand(word1), b11 = e2m1x4_expand_hi(word1);
        const uint32_t sfb0 = (sw[i] >> (8 * blk)) & 0xFFu;
        const uint32_t sfb1 = (sw[i] >> (8 * (2 + blk))) & 0xFFu;
        if (blk == 1 && i == 1) {
          w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
          s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
          if (p + 2 < NS) {
            load_w(w_nxt, p + 2);
            load_s(s_nxt, p + 2, fl);
          }
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + r_ld_base;
          const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
          const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
          const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
          mma_e4m3_e2m1(acc[mi][2 * i + 0], lo.x, hi.x, lo.y, hi.y, b00, b10, sfa, sfb0);
          mma_e4m3_e2m1(acc[mi][2 * i + 1], lo.x, hi.x, lo.y, hi.y, b01, b11, sfa, sfb1);
        }
      }
    }
    if (p + 1 < NS) {
      *reinterpret_cast<uint4*>(sA + ((p + 1) & 1) * 4096 + sa_wr_off) = hq1;
      if (p + 2 < NS) hq1 = load_hq(p + 2);
      __syncthreads();
    }
  }

  const int col2 = 32 * warp + 2 * t;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
    if (m0 >= 0) {
      float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
        red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
      }
    }
    if (m1 >= 0) {
      float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
        red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
      }
    }
  }
}

// Wave-4 surgical V4 BM=64 BN=256 2-CTA/SM L2-resident MoE down (DSGB10_PF_DOWN_V2=6, 100% 0-bit exact FP32):
// Starts DIRECTLY from winning DOWN_V2=1 (k_moe_down_l2_v2):
// - Keeps plain cp.async DMA for hq (0 odd desc[UR]), exact pol_w (NO evict_last!), 38,400 B SMEM, 2 CTAs/SM!
// - Eliminates i/36 & i%36 via 3-group cp.async (p={0,1}, {2..5}, {6..8}): 0 bank conflicts & 4.5x smaller startup wait!
// - Unserialized cycle-1 prologue: fl, w2(0), w2(1), s2(0), s2(1), u16 hs, perm_tok ALL issued BEFORE first wait/BAR.SYNC!
// - L1-cached scales (ldg32_l1 / ldg32_l1_sel -> 4x-32x fewer L2 scale reads), coalesced u16 hs (replaces 5x LDG.U8 loop)
// - Early in-place p+2 weight/scale prefetch right after blk==1 unpack (hidden under blk==1 QMMAs!)
template <bool CS>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v4(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 36,864 B: [9][64][64]
  uint8_t* sS = sA + 9 * 64 * 64;                      // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:    [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) >> 4;
  const int n16_w = a.n16_0 + 2 * warp;

  // Exact DOWN_V2=1 L2 policy: evict_first for 1-tile experts, normal for multi-tile (NEVER evict_last!)
  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint64_t pol_ef = l2_policy(1);

  // 3-group plain cp.async: 256 threads x 16B = 4096B = 1 full [64][64] slab (0 div/mod, 0 bank conflicts!)
  const int r_ld = tid >> 2, c_ld = tid & 3;
  const bool hq_ok = (r_ld < rows);
  const uint8_t* hq_p = a.hq + (size_t)(base + (hq_ok ? r_ld : 0)) * kInterP + 16 * c_ld;
  const uint32_t sA_wr = smem_addr(sA) + (uint32_t)(r_ld * 64 + 32 * ((c_ld >> 1) ^ ((r_ld >> 1) & 1)) + 16 * (c_ld & 1));
  // Group 0: slabs 0, 1 (8 KB) -> start p=0 after 4.5x smaller wait while slabs 2..8 stream in background!
  cp_async16(sA_wr + 0 * 4096u, hq_p + 0 * 64, hq_ok);
  cp_async16(sA_wr + 1 * 4096u, hq_p + 1 * 64, hq_ok);
  cp_async_commit();
  // Group 1: slabs 2, 3, 4, 5 (16 KB)
  cp_async16(sA_wr + 2 * 4096u, hq_p + 2 * 64, hq_ok);
  cp_async16(sA_wr + 3 * 4096u, hq_p + 3 * 64, hq_ok);
  cp_async16(sA_wr + 4 * 4096u, hq_p + 4 * 64, hq_ok);
  cp_async16(sA_wr + 5 * 4096u, hq_p + 5 * 64, hq_ok);
  cp_async_commit();
  // Group 2: slabs 6, 7, 8 (12 KB)
  cp_async16(sA_wr + 6 * 4096u, hq_p + 6 * 64, hq_ok);
  cp_async16(sA_wr + 7 * 4096u, hq_p + 7 * 64, hq_ok);
  cp_async16(sA_wr + 8 * 4096u, hq_p + 8 * 64, hq_ok);
  cp_async_commit();

  // Cycle-1 unserialized prologue: issue fl, w2(0), w2(1) IMMEDIATELY while cp.async runs!
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16_w * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16_w * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_w) * kB2P : nullptr;

  auto load_w = [&](uint4 (&wd)[2], int p) {
    wd[0] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    wd[1] = ldg128<true>(w0 + (size_t)(kP2P + p) * 512, pol_w);
  };
  auto load_s = [&](uint32_t (&sd)[2], int p, const uint32_t (&fl)[2]) {
    if constexpr (CS) {
      sd[0] = ldg32_l1_sel(fl[0], 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
      sd[1] = ldg32_l1_sel(fl[1], 1u << p, s0 + (size_t)(kP2P + p) * 32, c0 + kB2P + p, pol_w);
    } else {
      sd[0] = ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
      sd[1] = ldg32_l1<true>(s0 + (size_t)(kP2P + p) * 32, pol_w);
    }
  };

  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  const uint32_t fl[2] = {CS ? ldg32_l1<true>(c0 + kP2P, pol_w) : 0u,
                          CS ? ldg32_l1<true>(c0 + kB2P + kP2P, pol_w) : 0u};
  load_w(w_cur, 0);
  load_w(w_nxt, 1);

  // Coalesced u16 hs load (replaces 5x scalar LDG.U8 loop!) + sTok load
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + j * 256;
    if (i < 64 * 9) {
      const int r = i / 9, k2 = i % 9;
      const uint16_t v = (r < rows) ? ldg16_ef(a.hs + (size_t)(base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
      *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
    }
  }
  if (tid < kTileRows) sTok[tid] = (tid < rows) ? (int)ldg32<true>(a.perm_tok + base + tid, pol_ef) : -1;

  load_s(s_cur, 0, fl);
  load_s(s_nxt, 1, fl);
  cp_async_wait<2>();  // Only wait for slabs 0, 1 (8 KB)!
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);
  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
  for (int p = 0; p < NS; ++p) {
    if (p == 2) {
      cp_async_wait<1>();  // Slabs 2..5 ready
      __syncthreads();
    } else if (p == 6) {
      cp_async_wait<0>();  // Slabs 6..8 ready
      __syncthreads();
    }
    uint32_t sw[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      sw[i] = s_cur[i];
      if constexpr (CS)
        if (!((fl[i] >> p) & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
    }
    const uint8_t* slab = sA + p * 4096;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                         : (blk == 0 ? w_cur[i].z : w_cur[i].w);
          b0[2 * i + h] = e2m1x4_expand(word);
          b1[2 * i + h] = e2m1x4_expand_hi(word);
          sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
        }
      // Early in-place p+2 prefetch right after blk==1 unpack (hidden under blk==1 QMMAs!)
      if (blk == 1) {
        w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
        s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
        if (p + 2 < NS) {
          load_w(w_nxt, p + 2);
          load_s(s_nxt, p + 2, fl);
        }
      }
      const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r = mi * 16 + r_ld_base;
        const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
        const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
        const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
          mma_e4m3_e2m1(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sfb[jj]);
      }
    }
  }

  const int col2 = 32 * warp + 2 * t;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
    if (m0 >= 0) {
      float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
        red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
      }
    }
    if (m1 >= 0) {
      float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
        red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
      }
    }
  }
}

// Wave-5 V5 BM=64 BN=256 2-CTA/SM L2-resident MoE down (DSGB10_PF_DOWN_V2=7, 100% 0-bit exact FP32):
// Combines DOWN_V2=1 exact linear cp.async (288 128B-lines, 1 LDGDEPBAR, 1 BAR.SYNC, exact pol_w NO evict_last!)
// with 4160B slab stride (+64B/slab -> eliminates ALL 256/288 LDGSTS.128 bank conflicts, 0 LDS.64 conflicts!),
// unserialized cycle-1 prologue (fl/w2/s2 before DEPBAR/BAR.SYNC), L1-cached scales, u16 hs, early p+2 prefetch!
constexpr int kDownL2V5Slab = 4160;  // 4096 + 64: shifts odd slabs by 16 SMEM banks -> 0 LDGSTS & 0 LDS conflicts!
constexpr int kDownL2V5Smem = 9 * kDownL2V5Slab + 64 * 20 + 64 * 4;  // 38,976 B
static_assert(kDownL2V5Smem == 38976 && 2 * kDownL2V5Smem <= 101376, "2 CTAs/SM on GB10");

template <bool CS>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v5(L2DownArgs a) {
  constexpr int NS = kP2P;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 37,440 B: [9][4160]
  uint8_t* sS = sA + 9 * kDownL2V5Slab;                // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:    [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) >> 4;
  const int n16_w = a.n16_0 + 2 * warp;

  // Exact DOWN_V2=1 L2 policy: evict_first for 1-tile experts, normal for multi-tile (NEVER evict_last!)
  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint64_t pol_ef = l2_policy(1);

  // Exact DOWN_V2=1 linear 512B/warp coalesced cp.async (288 128B-lines, 1 group, 0 LDGSTS bank conflicts via 4160B stride!)
  const uint32_t sA0 = smem_addr(sA);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = tid + j * 256;
    const int r = i / 36, c16 = i % 36;
    const int p = c16 >> 2, c = c16 & 3;
    cp_async16(sA0 + p * kDownL2V5Slab + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows);
  }
  cp_async_commit();

  // Cycle-1 unserialized prologue: issue fl, w2(0), w2(1), s2(0), s2(1) BEFORE DEPBAR & BAR.SYNC!
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16_w * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16_w * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_w) * kB2P : nullptr;

  auto load_w = [&](uint4 (&wd)[2], int p) {
    wd[0] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    wd[1] = ldg128<true>(w0 + (size_t)(kP2P + p) * 512, pol_w);
  };
  auto load_s = [&](uint32_t (&sd)[2], int p, const uint32_t (&fl)[2]) {
    if constexpr (CS) {
      sd[0] = ldg32_l1_sel(fl[0], 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
      sd[1] = ldg32_l1_sel(fl[1], 1u << p, s0 + (size_t)(kP2P + p) * 32, c0 + kB2P + p, pol_w);
    } else {
      sd[0] = ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
      sd[1] = ldg32_l1<true>(s0 + (size_t)(kP2P + p) * 32, pol_w);
    }
  };

  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  const uint32_t fl[2] = {CS ? ldg32_l1<true>(c0 + kP2P, pol_w) : 0u,
                          CS ? ldg32_l1<true>(c0 + kB2P + kP2P, pol_w) : 0u};
  load_w(w_cur, 0);
  load_w(w_nxt, 1);

#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + j * 256;
    if (i < 64 * 9) {
      const int r = i / 9, k2 = i % 9;
      const uint16_t v = (r < rows) ? ldg16_ef(a.hs + (size_t)(base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
      *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
    }
  }
  if (tid < kTileRows) sTok[tid] = (tid < rows) ? (int)ldg32<true>(a.perm_tok + base + tid, pol_ef) : -1;

  load_s(s_cur, 0, fl);
  load_s(s_nxt, 1, fl);
  cp_async_wait<0>();
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);
  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
  for (int p = 0; p < NS; ++p) {
    uint32_t sw[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      sw[i] = s_cur[i];
      if constexpr (CS)
        if (!((fl[i] >> p) & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
    }
    const uint8_t* slab = sA + p * kDownL2V5Slab;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                         : (blk == 0 ? w_cur[i].z : w_cur[i].w);
          b0[2 * i + h] = e2m1x4_expand(word);
          b1[2 * i + h] = e2m1x4_expand_hi(word);
          sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
        }
      if (blk == 1) {
        w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
        s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
        if (p + 2 < NS) {
          load_w(w_nxt, p + 2);
          load_s(s_nxt, p + 2, fl);
        }
      }
      const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r = mi * 16 + r_ld_base;
        const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
        const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
        const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
          mma_e4m3_e2m1(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sfb[jj]);
      }
    }
  }

  const int col2 = 32 * warp + 2 * t;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
    if (m0 >= 0) {
      float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
        red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
      }
    }
    if (m1 >= 0) {
      float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
        red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
      }
    }
  }
}

// Wave-7 Persistent-Expert Multi-Subtile L2-resident MoE down (DSGB10_PF_DOWN_PERSIST=1|2|3|4, 100% exact FP32):
// - Eliminates tord=1 scatter: grid=(K, E) schedules up to per=4/6 consecutive 64-row sub-tiles of expert e on ONE CTA!
// - 256 threads, 2 CTAs/SM = 16 warps/SM, 39,232 B SMEM (4160B slab -> 0 LDGSTS & 0 LDS conflicts, double-buffered sTok, leaves ~178 KiB L1!)
// - L1-cached w2 (ldg128_l1) & scales (ldg32_l1): 2 x 78.3 KiB = 156.6 KiB fits 100% in SM L1 -> sub-tiles 1..N hit L1!
// - Exact pol_w = Normal (0) for multi-subtile experts, evict_first (1) for 1-subtile experts (NEVER evict_last!).
// - Overlaps sub-tile s+1 cp.async h_q (36.8 KiB) + hs/tok UNDER sub-tile s FP32 atomicAdd epilogue!
// - FAST_INNER=true (PERSIST=3/4): e2m1x8_expand + mma_e4m3_e2m1_sel (u16 sS, half LDS, zero sfb shift/mask)!
constexpr int kDownL2V8Smem = 9 * kDownL2V5Slab + 64 * 20 + 2 * 64 * 4;  // 39,232 B
static_assert(kDownL2V8Smem == 39232 && 2 * kDownL2V8Smem <= 101376, "2 CTAs/SM on GB10");

template <bool CS, bool FAST_INNER>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v8(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                    // 37,440 B: [9][4160]
  uint8_t* sS = sA + 9 * kDownL2V5Slab;                 // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);     // 512 B:    [2][64] double-buffered!

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();

  const int e = (int)blockIdx.y;
  const int c = a.cnt[e];
  if (c <= 0) return;
  const int nsubs = (c + kTileRows - 1) >> 6;
  const int K = (int)gridDim.x;
  const int per = max(a.persist_per, (nsubs + K - 1) / K);
  const int s_beg = (int)blockIdx.x * per;
  if (s_beg >= nsubs) return;
  const int s_end = min(nsubs, s_beg + per);

  int base = a.off[e] + s_beg * kTileRows;
  int rem = min(c - s_beg * kTileRows, (s_end - s_beg) * kTileRows);
  int tb = 0;

  const int n16_w = a.n16_0 + 2 * warp;
  // Normal L2 policy for multi-subtile experts (NEVER evict_last!), evict_first for 1-subtile experts
  const uint64_t pol_w = l2_policy(c <= kTileRows ? 1 : 0);

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16_w * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16_w * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_w) * kB2P : nullptr;

  // Non-unrolled cp.async/hs helpers keep live register count minimal (STACK:0!) while pipelining full DMA!
  auto issue_hq = [&](int s_base, int s_rows) {
    const uint32_t sA0 = smem_addr(sA);
#pragma unroll 1
    for (int j = 0; j < 9; ++j) {
      const int i = tid + j * 256;
      const int r = i / 36, c16 = i % 36;
      const int p = c16 >> 2, cc = c16 & 3;
      cp_async16(sA0 + p * kDownL2V5Slab + r * 64 + 32 * ((cc >> 1) ^ ((r >> 1) & 1)) + 16 * (cc & 1),
                 a.hq + (size_t)(s_base + (r < s_rows ? r : 0)) * kInterP + 16 * c16, r < s_rows);
    }
    cp_async_commit();
  };
  auto load_hs_tok = [&](int s_base, int s_rows, int tbuf) {
    const uint64_t pol_ef = l2_policy(1);
#pragma unroll 1
    for (int j = 0; j < 3; ++j) {
      const int i = tid + j * 256;
      if (i < 64 * 9) {
        const int r = i / 9, k2 = i % 9;
        const uint16_t v = (r < s_rows) ? ldg16_ef(a.hs + (size_t)(s_base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
        *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
      }
    }
    if (tid < kTileRows) sTok[tbuf * 64 + tid] = (tid < s_rows) ? (int)ldg32<true>(a.perm_tok + s_base + tid, pol_ef) : -1;
  };
  // L1-cached w2 & scales so sub-tiles 1..N hit SM L1 (~178 KiB L1 > 2 x 78.3 KiB)!
  auto load_w = [&](uint4 (&wd)[2], int p) {
    wd[0] = ldg128_l1<true>(w0 + (size_t)p * 512, pol_w);
    wd[1] = ldg128_l1<true>(w0 + (size_t)(kP2P + p) * 512, pol_w);
  };
  auto load_s = [&](uint32_t (&sd)[2], int p, const uint32_t (&fl)[2]) {
    if constexpr (CS) {
      sd[0] = ldg32_l1_sel(fl[0], 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
      sd[1] = ldg32_l1_sel(fl[1], 1u << p, s0 + (size_t)(kP2P + p) * 32, c0 + kB2P + p, pol_w);
    } else {
      sd[0] = ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
      sd[1] = ldg32_l1<true>(s0 + (size_t)(kP2P + p) * 32, pol_w);
    }
  };

  // Load expert flags ONCE across all sub-tiles of expert e!
  const uint32_t fl[2] = {CS ? ldg32_l1<true>(c0 + kP2P, pol_w) : 0u,
                          CS ? ldg32_l1<true>(c0 + kB2P + kP2P, pol_w) : 0u};

  // Cycle-1 unserialized prologue for sub-tile 0
  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  {
    const int rows0 = min(kTileRows, rem);
    issue_hq(base, rows0);
    load_w(w_cur, 0);
    load_w(w_nxt, 1);
    load_hs_tok(base, rows0, 0);
    load_s(s_cur, 0, fl);
    load_s(s_nxt, 1, fl);
    cp_async_wait<0>();
    __syncthreads();
  }

  while (rem > 0) {
    const int rows = min(kTileRows, rem);
    const int mt = (rows + 15) >> 4;

    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s_cur[i];
        if constexpr (CS)
          if (!((fl[i] >> p) & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const uint8_t* slab = sA + p * kDownL2V5Slab;
      if constexpr (FAST_INNER) {
        uint32_t sfa16[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
          sfa16[mi] = (mi < mt) ? (uint32_t)(*reinterpret_cast<const uint16_t*>(&sS[(mi * 16 + g + 8 * (lane & 1)) * 20 + 2 * p])) : 0u;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          uint2 bv[4];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            bv[2 * i + 0] = e2m1x8_expand(blk == 0 ? w_cur[i].x : w_cur[i].y);
            bv[2 * i + 1] = e2m1x8_expand(blk == 0 ? w_cur[i].z : w_cur[i].w);
          }
          if (blk == 1) {
            w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
            s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
            if (p + 2 < NS) {
              load_w(w_nxt, p + 2);
              load_s(s_nxt, p + 2, fl);
            }
          }
          const int off_swz = 32 * (blk ^ ((g >> 1) & 1)) + 8 * t;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const int r = mi * 16 + g;
            const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
            const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
            if (blk == 0) {
              mma_e4m3_e2m1_sel<0, 0, 0, 0>(acc[mi][0], lo.x, hi.x, lo.y, hi.y, bv[0], sfa16[mi], sw[0]);
              mma_e4m3_e2m1_sel<0, 0, 2, 0>(acc[mi][1], lo.x, hi.x, lo.y, hi.y, bv[1], sfa16[mi], sw[0]);
              mma_e4m3_e2m1_sel<0, 0, 0, 0>(acc[mi][2], lo.x, hi.x, lo.y, hi.y, bv[2], sfa16[mi], sw[1]);
              mma_e4m3_e2m1_sel<0, 0, 2, 0>(acc[mi][3], lo.x, hi.x, lo.y, hi.y, bv[3], sfa16[mi], sw[1]);
            } else {
              mma_e4m3_e2m1_sel<1, 0, 1, 0>(acc[mi][0], lo.x, hi.x, lo.y, hi.y, bv[0], sfa16[mi], sw[0]);
              mma_e4m3_e2m1_sel<1, 0, 3, 0>(acc[mi][1], lo.x, hi.x, lo.y, hi.y, bv[1], sfa16[mi], sw[0]);
              mma_e4m3_e2m1_sel<1, 0, 1, 0>(acc[mi][2], lo.x, hi.x, lo.y, hi.y, bv[2], sfa16[mi], sw[1]);
              mma_e4m3_e2m1_sel<1, 0, 3, 0>(acc[mi][3], lo.x, hi.x, lo.y, hi.y, bv[3], sfa16[mi], sw[1]);
            }
          }
        }
      } else {
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                             : (blk == 0 ? w_cur[i].z : w_cur[i].w);
              b0[2 * i + h] = e2m1x4_expand(word);
              b1[2 * i + h] = e2m1x4_expand_hi(word);
              sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
            }
          if (blk == 1) {
            w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
            s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
            if (p + 2 < NS) {
              load_w(w_nxt, p + 2);
              load_s(s_nxt, p + 2, fl);
            }
          }
          const int off_swz = 32 * (blk ^ ((g >> 1) & 1)) + 8 * t;
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const int r = mi * 16 + g;
            const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
            const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
            const uint32_t sfa = sS[(mi * 16 + g + 8 * (lane & 1)) * 20 + 2 * p + blk];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj)
              mma_e4m3_e2m1(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sfb[jj]);
          }
        }
      }
    }

    // Overlap sub-tile s+1 cp.async h_q (36.8 KiB) + hs/sTok[tb^1] UNDER sub-tile s atomicAdd epilogue!
    // sTok is double-buffered so zero extra m0_r/m1_r registers are needed!
    const bool has_next = (rem > kTileRows);
    if (has_next) {
      __syncthreads();  // All warps finished reading sA and sS for sub-tile s
      const int nbase = base + kTileRows;
      const int nrows = min(kTileRows, rem - kTileRows);
      issue_hq(nbase, nrows);
      load_hs_tok(nbase, nrows, tb ^ 1);
    }

    // 100% 0-bit exact FP32 atomicAdd epilogue reading sTok[tb] while s+1 cp.async runs!
    const int* cur_tok = sTok + tb * 64;
    const int col2 = 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = cur_tok[mi * 16 + g], m1 = cur_tok[mi * 16 + g + 8];
      if (m0 >= 0) {
        float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
          red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
        }
      }
      if (m1 >= 0) {
        float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
          red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
        }
      }
    }

    base += kTileRows;
    rem -= kTileRows;
    tb ^= 1;
    if (has_next) {
      load_w(w_cur, 0);
      load_w(w_nxt, 1);
      load_s(s_cur, 0, fl);
      load_s(s_nxt, 1, fl);
      cp_async_wait<0>();
      __syncthreads();
    }
  }
}

// Wave-7.5 Surgical FAST_INNER on exact winning k_moe_down_l2_v2 (DSGB10_PF_DOWN_PERSIST=5|6, 100% exact FP32):
// - Keeps k_moe_down_l2_v2 EXACT grid=(gx,maxt), tord=1, LDG.E.NA.128 (zero L1 thrash), pol_w, 2 CTAs/SM = 16w/SM!
// - Applies ONLY proven 0-bit-exact FAST_INNER: e2m1x8_expand + mma_e4m3_e2m1_sel + u16 sS (-50.7% LOP3, -50% sS LDS!).
// - PERSIST=5: SLAB_STRIDE=4096 (38,400 B, pure FAST_INNER); PERSIST=6: SLAB_STRIDE=4160 (38,976 B, 0/288 LDGSTS bank conflicts!).
template <bool CS, int SLAB_STRIDE>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v2_fi(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 9 * SLAB_STRIDE
  uint8_t* sS = sA + 9 * SLAB_STRIDE;                  // 1,280 B: [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:   [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int n16_0 = (a.n16_cnt > 0) ? a.n16_0 : (a.cb0 * 8);
  const int n16_cnt = (a.n16_cnt > 0) ? a.n16_cnt : (a.gcb * 8);
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int n16_base = (a.sub_tiles > 1) ? n16_0 : (n16_0 + (int)blockIdx.x * n16_cnt);
  const int nb2 = (n16_cnt > 2 * warp) ? ((n16_cnt - 2 * warp + 15) >> 4) : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) / 16;

  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint32_t sA0 = smem_addr(sA);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = tid + j * 256;
    const int r = i / 36, c16 = i % 36;
    const int p = c16 >> 2, c = c16 & 3;
    cp_async16(sA0 + p * SLAB_STRIDE + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 256) {
    const int r = i / kKB2P, k = i % kKB2P;
    sS[r * 20 + k] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + k] : 127;
  }
  if (tid < kTileRows) sTok[tid] = tid < rows ? a.perm_tok[base + tid] : -1;

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(n16_base + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(n16_base + 2 * warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_base + 2 * warp) * kB2P : nullptr;

  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  uint32_t fl[2] = {0, 0}, fl_next[2] = {0, 0};
  auto load_flags = [&](int b, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      dst[0] = ldg32<true>(c0 + (size_t)(16 * b + 0) * kB2P + kP2P, pol_w);
      dst[1] = ldg32<true>(c0 + (size_t)(16 * b + 1) * kB2P + kP2P, pol_w);
    }
  };
  auto load_step = [&](uint4 (&wd)[2], uint32_t (&sd)[2], int b, int p, const uint32_t (&f)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(16 * b + i) * kP2P + p;
      wd[i] = ldg128<true>(w0 + st * 512, pol_w);
      if constexpr (CS) {
        const uint32_t* cp = c0 + (size_t)(16 * b + i) * kB2P + p;
        sd[i] = ldg32_sel<true>(f[i], 1u << p, s0 + st * 32, cp, pol_w);
      } else {
        sd[i] = ldg32<true>(s0 + st * 32, pol_w);
      }
    }
  };

  load_flags(0, fl);
  load_step(w_cur, s_cur, 0, 0, fl);
  load_step(w_nxt, s_nxt, 0, 1, fl);
  cp_async_wait<0>();
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);
  const int total_steps = nb2 * NS;

  float acc[4][4][4];
  for (int b = 0; b < nb2; ++b) {
    if constexpr (CS) {
      if (b + 1 < nb2) load_flags(b + 1, fl_next);
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int gstep = b * NS + p;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s_cur[i];
        if constexpr (CS)
          if (!(fl[i] >> p & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const uint8_t* slab = sA + p * SLAB_STRIDE;
      uint32_t sfa16[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
        sfa16[mi] = (mi < mt) ? (uint32_t)(*reinterpret_cast<const uint16_t*>(&sS[(mi * 16 + s_row_base) * 20 + 2 * p])) : 0u;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        uint2 bv[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          bv[2 * i + 0] = e2m1x8_expand(blk == 0 ? w_cur[i].x : w_cur[i].y);
          bv[2 * i + 1] = e2m1x8_expand(blk == 0 ? w_cur[i].z : w_cur[i].w);
        }
        const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + r_ld_base;
          const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
          const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
          if (blk == 0) {
            mma_e4m3_e2m1_sel<0, 0, 0, 0>(acc[mi][0], lo.x, hi.x, lo.y, hi.y, bv[0], sfa16[mi], sw[0]);
            mma_e4m3_e2m1_sel<0, 0, 2, 0>(acc[mi][1], lo.x, hi.x, lo.y, hi.y, bv[1], sfa16[mi], sw[0]);
            mma_e4m3_e2m1_sel<0, 0, 0, 0>(acc[mi][2], lo.x, hi.x, lo.y, hi.y, bv[2], sfa16[mi], sw[1]);
            mma_e4m3_e2m1_sel<0, 0, 2, 0>(acc[mi][3], lo.x, hi.x, lo.y, hi.y, bv[3], sfa16[mi], sw[1]);
          } else {
            mma_e4m3_e2m1_sel<1, 0, 1, 0>(acc[mi][0], lo.x, hi.x, lo.y, hi.y, bv[0], sfa16[mi], sw[0]);
            mma_e4m3_e2m1_sel<1, 0, 3, 0>(acc[mi][1], lo.x, hi.x, lo.y, hi.y, bv[1], sfa16[mi], sw[0]);
            mma_e4m3_e2m1_sel<1, 0, 1, 0>(acc[mi][2], lo.x, hi.x, lo.y, hi.y, bv[2], sfa16[mi], sw[1]);
            mma_e4m3_e2m1_sel<1, 0, 3, 0>(acc[mi][3], lo.x, hi.x, lo.y, hi.y, bv[3], sfa16[mi], sw[1]);
          }
        }
      }
      w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
      s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
      const int ng = gstep + 2;
      if (ng < total_steps) {
        const int nb_step = (p + 2 >= NS) ? (b + 1) : b;
        const int np_step = (p + 2 >= NS) ? (p + 2 - NS) : (p + 2);
        load_step(w_nxt, s_nxt, nb_step, np_step, nb_step == b ? fl : fl_next);
      }
    }
    if constexpr (CS) {
      fl[0] = fl_next[0];
      fl[1] = fl_next[1];
    }

    const int col2 = (n16_base - n16_0) * 16 + 256 * b + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
      if (m0 >= 0) {
        float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
          red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
        }
      }
      if (m1 >= 0) {
        float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
          red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
        }
      }
    }
  }
}

constexpr int kDownL2_128D = 3;
constexpr int kDownL2_128Smem =
    kTileRows128 * kInterP + kTileRows128 * kKB2P + kTileRows128 * 4 + kDownL2_128D * 4 * 2 * 512;
static_assert(kDownL2_128Smem == 88832 && kDownL2_128Smem <= 101376, "fits GB10 100 KiB SMEM");

template <bool CS>
__global__ void __launch_bounds__(512, 1) k_moe_down_l2_128(L2DownArgs a) {
  constexpr int D = kDownL2_128D, LDA = kInterP, NS = kP2P;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                              // 73728
  uint8_t* sS = sA + kTileRows128 * LDA;                          // 2304
  int* sTok = reinterpret_cast<int*>(sS + kTileRows128 * kKB2P);  // 512
  uint8_t* sW2 = reinterpret_cast<uint8_t*>(sTok + kTileRows128); // D * 4096 = 12288

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;  // wm in 0..3 (32 rows each), wn in 0..3 (32 cols each)
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + blockIdx.x * a.gcb;
  const int nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int wrows = max(0, min(32, rows - wm * 32));
  const int mt = (wrows + 15) / 16;  // 0..2

  const uint64_t pol_w = l2_policy(te.w <= kTileRows128 ? 1 : 0);
  const uint64_t pol_h = l2_policy(1);
  const uint32_t sA0 = smem_addr(sA), sW0 = smem_addr(sW2);
  for (int i = tid; i < kTileRows128 * (LDA / 16); i += 512) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<true>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                     a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows128 * kKB2P; i += 512) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  if (tid < kTileRows128) sTok[tid] = tid < rows ? a.perm_tok[base + tid] : -1;

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * wn) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * wn) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * wn) * kB2P : nullptr;

  uint32_t fl[2] = {0, 0}, fl_next[2] = {0, 0};
  auto load_flags = [&](int b, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      dst[0] = ldg32<true>(c0 + (size_t)(8 * b + 0) * kB2P + kP2P, pol_w);
      dst[1] = ldg32<true>(c0 + (size_t)(8 * b + 1) * kB2P + kP2P, pol_w);
    }
  };
  auto load_w2_async = [&](int slot, int b, int p) {
    if (wm < 2) {
      const size_t st_my = (size_t)(8 * b + wm) * kP2P + p;
      cp_async16<true>(sW0 + (slot * 8 + wn * 2 + wm) * 512 + lane * 16, w0 + st_my * 512, true, pol_w);
    }
    cp_async_commit();
  };
  auto load_sc = [&](uint32_t (&dst)[2], int b, int p, const uint32_t (&f)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      if constexpr (CS) {
        const uint32_t* cp = c0 + (size_t)(8 * b + i) * kB2P + p;
        dst[i] = ldg32_sel<true>(f[i], 1u << p, s0 + st * 32, cp, pol_w);
      } else {
        dst[i] = ldg32<true>(s0 + st * 32, pol_w);
      }
    }
  };

  cp_async_wait<0>();
  __syncthreads();
  load_flags(0, fl);
  load_w2_async(0, 0, 0);
  load_w2_async(1, 0, 1);

  const uint8_t* A_my = sA + wm * 32 * LDA;
  const uint8_t* S_my = sS + wm * 32 * kKB2P;
  float acc[2][4][4];
  uint32_t sc_cur[2], sc_nxt[2];
  load_sc(sc_nxt, 0, 0, fl);

  for (int b = 0; b < nb; ++b) {
    if constexpr (CS) {
      if (b + 1 < nb) load_flags(b + 1, fl_next);
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int j = p % D;  // NS = 9 is a multiple of D = 3!
      sc_cur[0] = sc_nxt[0], sc_cur[1] = sc_nxt[1];
      const int np1 = p + 1;
      if (np1 < NS) load_sc(sc_nxt, b, np1, fl);
      else if (b + 1 < nb) load_sc(sc_nxt, b + 1, 0, fl_next);

      const int np = p + (D - 1);
      const int nb_step = b + np / NS;
      if (nb_step < nb) {
        load_w2_async((p + D - 1) % D, nb_step, np % NS);
        cp_async_wait<D - 1>();
      } else if (p + 1 < NS || b + 1 < nb) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      if (mt > 0) {
        uint32_t sw[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          sw[i] = sc_cur[i];
          if constexpr (CS)
            if (!(fl[i] >> p & 1u)) sw[i] = ((sc_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
        }
        const uint4 wv[2] = {
            *reinterpret_cast<const uint4*>(sW2 + (j * 8 + wn * 2 + 0) * 512 + lane * 16),
            *reinterpret_cast<const uint4*>(sW2 + (j * 8 + wn * 2 + 1) * 512 + lane * 16),
        };
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int unit = 2 * p + blk;
          uint32_t af[2][4], sfa[2];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            if (mi >= mt) break;
            const int r = mi * 16 + g;
            const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
            const uint2 lo = *reinterpret_cast<const uint2*>(A_my + r * LDA + off);
            const uint2 hi = *reinterpret_cast<const uint2*>(A_my + (r + 8) * LDA + off);
            af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
            sfa[mi] = S_my[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
          }
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (&wv[i].x)[2 * h + blk];
              const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
              const uint32_t sfb = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
              for (int mi = 0; mi < 2; ++mi)
                if (mi < mt)
                  mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
            }
        }
      }
      __syncthreads();
    }
    if constexpr (CS) {
      fl[0] = fl_next[0];
      fl[1] = fl_next[1];
    }
    if (mt > 0) {
      const int col2 = (cb1 + b - a.cb0) * 128 + 32 * wn + 2 * t;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        if (mi >= mt) break;
        const int rbase = wm * 32 + mi * 16;
        const int m0 = sTok[rbase + g], m1 = sTok[rbase + g + 8];
        if (m0 >= 0) {
          float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      }
    }
  }
}

struct L2CombRsArgs {
  float* y_grp;
  const __nv_bfloat16* shout;
  int M, rq, c0, cols;
  bool last_use;
  __nv_bfloat16* out;
  size_t ld_out;
};

// Mode 1: consume L2-resident y_grp[M][cols] + shout directly into comm::send_buf for ReduceScatter,
// zeroing y_grp in-place (or discarding its L2 lines on last_use so Attention/Decode get all 24 MiB L2).
__global__ void __launch_bounds__(256) k_moe_l2_combine_rs(comm::DevChannel ch, L2CombRsArgs a, uint32_t piece) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const int lane = threadIdx.x & 31;
  const size_t qbytes = (size_t)a.rq * a.cols * 4, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 4;
      const int r = (int)(e / a.cols), lc = (int)(e % a.cols), col = a.c0 + lc;
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        const int m = k * a.rq + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* yp = nullptr;
        if (m < a.M) {
          yp = reinterpret_cast<float4*>(a.y_grp + (size_t)m * a.cols + lc);
          v = *yp;
          if (!a.last_use) *yp = make_float4(0.f, 0.f, 0.f, 0.f);
          const uint2 sh = ldg64_h(a.shout + (size_t)m * kDimP + col, pol_s);
          v.x += bf16_lo(sh.x);
          v.y += bf16_hi(sh.x);
          v.z += bf16_lo(sh.y);
          v.w += bf16_hi(sh.y);
        }
        if (a.last_use) {
          __syncwarp(__activemask());
          if (yp && (lane & 7) == 0) asm volatile("discard.global.L2 [%0], 128;" ::"l"(yp));
        }
        stg128<true>(&sb[(size_t)k * pl + j],
                     make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)),
                     pol_s);
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
      const size_t e = (i * piece + (size_t)j * 16) / 4;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
          make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

// Mode 2 helpers: stage y_grp (L2) + shout -> y_stage (streaming evict_first), zeroing or discarding y_grp.
__global__ void __launch_bounds__(256) k_l2_stage_zero(float* __restrict__ y_grp, const __nv_bfloat16* __restrict__ shout,
                                                       float* __restrict__ y_stage, size_t ld_stage, int M, int c0,
                                                       int cols, bool last_use) {
  const uint64_t pol_s = l2_policy(1);
  const size_t n4 = (size_t)M * (cols / 4);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    const int m = (int)(i / (cols / 4));
    const int lc = (int)(i % (cols / 4)) * 4;
    float4* yp = reinterpret_cast<float4*>(y_grp) + i;
    float4 v = *yp;
    *yp = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint2 sh = ldg64_h(shout + (size_t)m * kDimP + c0 + lc, pol_s);
    v.x += bf16_lo(sh.x);
    v.y += bf16_hi(sh.x);
    v.z += bf16_lo(sh.y);
    v.w += bf16_hi(sh.y);
    float* dst = (ld_stage == (size_t)cols) ? (y_stage + i * 4) : (y_stage + (size_t)m * ld_stage + c0 + lc);
    stg128<true>(dst, make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)),
                 pol_s);
  }
}

struct StageRsArgs {
  const float* y_stage;
  size_t ld_stage;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

__global__ void __launch_bounds__(256) k_moe_stage_rs(comm::DevChannel ch, StageRsArgs a, uint32_t piece) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)a.rq * a.cols * 4, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 4;
      const int r = (int)(e / a.cols), lc = (int)(e % a.cols);
      const int sc = (a.ld_stage == (size_t)a.cols) ? lc : (a.c0 + lc);
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        const int m = k * a.rq + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < a.M) v = ldg128<true>(a.y_stage + (size_t)m * a.ld_stage + sc, pol_s);
        stg128<true>(&sb[(size_t)k * pl + j], v, pol_s);
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
      const size_t e = (i * piece + (size_t)j * 16) / 4;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
          make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}


// Mode 3: sum L2-hot fp32 y_grp + bf16 shout in exact fp32, zero y_grp in L2, round rank partial once to bf16
// into y_stage [M][ld_stage] (80 MB total, 16-byte stores = 8 bf16 cols per thread).
__global__ void __launch_bounds__(256) k_l2_stage_bf16(float* __restrict__ y_grp, const __nv_bfloat16* __restrict__ shout,
                                                       __nv_bfloat16* __restrict__ y_stage, size_t ld_stage, int M,
                                                       int c0, int cols, int stage_pol) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t pol_w = l2_policy(stage_pol);
  const size_t n8 = (size_t)M * (cols / 8);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    const int m = (int)(i / (cols / 8));
    const int lc = (int)(i % (cols / 8)) * 8;
    float4* yp = reinterpret_cast<float4*>(y_grp) + 2 * i;
    float4 a = yp[0], b = yp[1];
    yp[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    yp[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint4 sh = ldg128<true>(shout + (size_t)m * kDimP + c0 + lc, pol_s);
    a.x += bf16_lo(sh.x);
    a.y += bf16_hi(sh.x);
    a.z += bf16_lo(sh.y);
    a.w += bf16_hi(sh.y);
    b.x += bf16_lo(sh.z);
    b.y += bf16_hi(sh.z);
    b.z += bf16_lo(sh.w);
    b.w += bf16_hi(sh.w);
    const uint4 out = make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y),
                                 pack_bf16x2(b.z, b.w));
    stg128<true>(y_stage + (size_t)m * ld_stage + c0 + lc, out, pol_w);
  }
}


// Mode 3 FP16-y_grp variant: read 8 halves from persisting-L2 y_grp, zero in L2, add shout in fp32, pack bf16 to y_stage
__global__ void __launch_bounds__(256) k_l2_stage_bf16_f16(__half* __restrict__ y_grp, const __nv_bfloat16* __restrict__ shout,
                                                           __nv_bfloat16* __restrict__ y_stage, size_t ld_stage, int M,
                                                           int c0, int cols, int stage_pol) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t pol_w = l2_policy(stage_pol);
  const size_t n8 = (size_t)M * (cols / 8);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    const int m = (int)(i / (cols / 8));
    const int lc = (int)(i % (cols / 8)) * 8;
    uint4* yp = reinterpret_cast<uint4*>(y_grp) + i;
    const uint4 hv = *yp;
    *yp = z4;
    const uint4 sh = ldg128<true>(shout + (size_t)m * kDimP + c0 + lc, pol_s);
    const __half2* h2 = reinterpret_cast<const __half2*>(&hv);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(&sh);
    uint32_t ow[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      ow[j] = pack_bf16x2(f.x + bf16_lo(sw[j]), f.y + bf16_hi(sw[j]));
    }
    stg128<true>(y_stage + (size_t)m * ld_stage + c0 + lc, make_uint4(ow[0], ow[1], ow[2], ow[3]), pol_w);
  }
}

__global__ void __launch_bounds__(256) k_l2_stage_bf16_bf16(__nv_bfloat16* __restrict__ y_grp,
                                                            const __nv_bfloat16* __restrict__ shout,
                                                            __nv_bfloat16* __restrict__ y_stage, size_t ld_stage,
                                                            int M, int c0, int cols, int stage_pol) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t pol_w = l2_policy(stage_pol);
  const int cols8 = cols >> 3;
  const size_t tot8 = (size_t)M * cols8;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (size_t idx = t0; idx < tot8; idx += stride) {
    const int m = (int)(idx / cols8), lc = (int)(idx % cols8) * 8;
    uint4* yp = reinterpret_cast<uint4*>(y_grp) + idx;
    const uint4 bv = *yp;
    *yp = z4;
    const uint4 sh = ldg128<true>(shout + (size_t)m * kDimP + c0 + lc, pol_s);
    const uint32_t* yw = reinterpret_cast<const uint32_t*>(&bv);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(&sh);
    uint32_t ow[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ow[j] = pack_bf16x2(bf16_lo(yw[j]) + bf16_lo(sw[j]), bf16_hi(yw[j]) + bf16_hi(sw[j]));
    stg128<true>(y_stage + (size_t)m * ld_stage + c0 + lc, make_uint4(ow[0], ow[1], ow[2], ow[3]), pol_w);
  }
}

template <int YMODE>
__device__ __forceinline__ uint4 load_zero_add_shout(void* __restrict__ y_grp, const __nv_bfloat16* __restrict__ shout,
                                                     size_t idx8, int m, int c0, int lc, uint64_t pol_s) {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint4 sh = ldg128<true>(shout + (size_t)m * kDimP + c0 + lc, pol_s);
  if constexpr (YMODE == 2) {
    uint4* yp = reinterpret_cast<uint4*>(y_grp) + idx8;
    const uint4 bv = *yp;
    *yp = z4;
    const uint32_t* yw = reinterpret_cast<const uint32_t*>(&bv);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(&sh);
    uint32_t ow[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      ow[q] = pack_bf16x2(bf16_lo(yw[q]) + bf16_lo(sw[q]), bf16_hi(yw[q]) + bf16_hi(sw[q]));
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
  } else if constexpr (YMODE == 1) {
    uint4* yp = reinterpret_cast<uint4*>(y_grp) + idx8;
    const uint4 hv = *yp;
    *yp = z4;
    const __half2* h2 = reinterpret_cast<const __half2*>(&hv);
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(&sh);
    uint32_t ow[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __half22float2(h2[q]);
      ow[q] = pack_bf16x2(f.x + bf16_lo(sw[q]), f.y + bf16_hi(sw[q]));
    }
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
  } else {
    float4* yp = reinterpret_cast<float4*>(y_grp) + 2 * idx8;
    float4 a = yp[0], b = yp[1];
    yp[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    yp[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    a.x += bf16_lo(sh.x); a.y += bf16_hi(sh.x);
    a.z += bf16_lo(sh.y); a.w += bf16_hi(sh.y);
    b.x += bf16_lo(sh.z); b.y += bf16_hi(sh.z);
    b.z += bf16_lo(sh.w); b.w += bf16_hi(sh.w);
    return make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
  }
}

// Zero-copy direct L2 -> comm::send_buf BF16 packer + RDMA poster (supports YMODE=0/1/2 + sub-row [r_beg, r_beg+r_cnt)).
template <int YMODE>
__global__ void __launch_bounds__(256) k_l2_pack_post_bf16(comm::DevChannel ch, void* __restrict__ y_grp,
                                                           const __nv_bfloat16* __restrict__ shout,
                                                           int M, int rq, int c0, int cols, int r_beg, int r_cnt) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t s = comm::next_seq(ch);
  uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
  const int cols8 = cols >> 3;
  const bool pow2 = (cols8 & (cols8 - 1)) == 0;
  const int cshift = __ffs(cols8) - 1;
  const int cmask = cols8 - 1;
  const size_t q8 = (size_t)r_cnt * cols8;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (size_t j = t0; j < q8; j += stride) {
    const int r = r_beg + (pow2 ? (int)(j >> cshift) : (int)(j / cols8));
    const int lc = (pow2 ? (int)(j & cmask) : (int)(j % cols8)) * 8;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const int m = k * rq + r;
      uint4 out = z4;
      if (m < M) {
        const size_t idx8 = (size_t)m * cols8 + (lc >> 3);
        out = load_zero_add_shout<YMODE>(y_grp, shout, idx8, m, c0, lc, pol_s);
      }
      stg128<true>(&sb[(size_t)k * q8 + j], out, pol_s);
    }
  }
  comm::post_grid(ch, s, (uint32_t)(4 * q8 * 16), comm::kOpReduceScatter);
}

// Consumer half for zero-copy direct L2->RS: waits for arrival on p.cs, sums 4 ranks in exact fp32 rank order, writes out.
__global__ void __launch_bounds__(256) k_moe_rs_recv_bf16(comm::DevChannel ch, int rq, int c0, int cols,
                                                          __nv_bfloat16* __restrict__ out, size_t ld_out) {
  const uint64_t s = comm::next_seq(ch);
  comm::wait_all(ch, s);
  const int cols8 = cols >> 3;
  const size_t q8 = (size_t)rq * cols8;
  const size_t qoff = (size_t)ch.rank * q8 * 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (size_t j = t0; j < q8; j += stride) {
    float f[8];
    comm::sum8_bf16(ch, s, qoff + j * 16, f);
    const int r = (int)(j / cols8), col = c0 + (int)(j % cols8) * 8;
    *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) =
        make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                   pack_bf16x2(f[6], f[7]));
  }
  comm::finish_grid(ch, s);
}

// Decoupled depth-2 direct L2->RS kernels (DSGB10_PF_L2_DIRECT_RS=2, YMODE=0/1/2 + sub-row [r_beg, r_beg+r_cnt)).
template <int YMODE>
__global__ void __launch_bounds__(256) k_l2_pack_only_bf16(comm::DevChannel ch, void* __restrict__ y_grp,
                                                           const __nv_bfloat16* __restrict__ shout,
                                                           int M, int rq, int c0, int cols, uint32_t seq_off,
                                                           int r_beg, int r_cnt) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t s = comm::next_seq(ch) + seq_off;
  uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
  const int cols8 = cols >> 3;
  const bool pow2 = (cols8 & (cols8 - 1)) == 0;
  const int cshift = __ffs(cols8) - 1;
  const int cmask = cols8 - 1;
  const size_t q8 = (size_t)r_cnt * cols8;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (size_t j = t0; j < q8; j += stride) {
    const int r = r_beg + (pow2 ? (int)(j >> cshift) : (int)(j / cols8));
    const int lc = (pow2 ? (int)(j & cmask) : (int)(j % cols8)) * 8;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const int m = k * rq + r;
      uint4 out = z4;
      if (m < M) {
        const size_t idx8 = (size_t)m * cols8 + (lc >> 3);
        out = load_zero_add_shout<YMODE>(y_grp, shout, idx8, m, c0, lc, pol_s);
      }
      stg128<true>(&sb[(size_t)k * q8 + j], out, pol_s);
    }
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__global__ void __launch_bounds__(32) k_moe_rs_post_only_bf16(comm::DevChannel ch, uint32_t seq_off, uint32_t nbytes) {
  const uint64_t s = comm::next_seq(ch) + seq_off;
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  comm::Flag* f = ch.post[comm::slot(s)];
  comm::st_relaxed_sys_u32(&f->nbytes, nbytes);
  comm::st_relaxed_sys_u32(&f->op, comm::kOpReduceScatter);
  comm::st_release_sys(&f->seq, s);
}

__global__ void __launch_bounds__(32) k_moe_rs_wait_bf16(comm::DevChannel ch, uint32_t seq_off) {
  const uint64_t s = comm::next_seq(ch) + seq_off;
  comm::wait_all(ch, s);
}

__global__ void __launch_bounds__(256) k_moe_rs_reduce_bf16(comm::DevChannel ch, uint32_t seq_off, bool do_finish,
                                                            int r_beg, int r_cnt, int c0, int cols,
                                                            __nv_bfloat16* __restrict__ out, size_t ld_out) {
  const uint64_t s = comm::next_seq(ch) + seq_off;
  const int cols8 = cols >> 3;
  const bool pow2 = (cols8 & (cols8 - 1)) == 0;
  const int cshift = __ffs(cols8) - 1;
  const int cmask = cols8 - 1;
  const size_t q8 = (size_t)r_cnt * cols8;
  const size_t qoff = (size_t)ch.rank * q8 * 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (size_t j = t0; j < q8; j += stride) {
    float f[8];
    comm::sum8_bf16(ch, s, qoff + j * 16, f);
    const int r = r_beg + (pow2 ? (int)(j >> cshift) : (int)(j / cols8));
    const int col = c0 + (pow2 ? (int)(j & cmask) : (int)(j % cols8)) * 8;
    *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) =
        make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                   pack_bf16x2(f[6], f[7]));
  }
  if (do_finish) comm::finish_grid(ch, s);
}

// Wave-3 Target 5B: High-BW 0-bit-exact pack & RS reduce (DSGB10_PF_PACK_V2=1|2)
// Algebraic identity: for full rq (r_beg=0, r_cnt=rq), m = k*rq + r => idx8 = m*cols8 + c8 == k*q8 + j == idx!
// Eliminates the 40 MB strided k=0..3 loop, adds 4x ILP prefetch of shout (LDG.EF) + y_grp (L2) + sb (STG.EF).
template <bool DO_POST, bool POW2>
__global__ void __launch_bounds__(256) k_l2_pack_bf16_v2(comm::DevChannel ch, float* __restrict__ y_grp,
                                                         const __nv_bfloat16* __restrict__ shout,
                                                         int M, int rq, int c0, int cols, uint32_t seq_off) {
  const uint64_t pol_ef = l2_policy(1);
  const uint64_t s = comm::next_seq(ch) + seq_off;
  uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
  float4* yf4 = reinterpret_cast<float4*>(y_grp);
  const int cols8 = cols >> 3;
  const int cshift = __ffs(cols8) - 1;
  const int cmask = cols8 - 1;
  const size_t q8 = (size_t)rq * cols8;
  const size_t tot8 = 4 * q8;
  const size_t m8 = (size_t)M * cols8;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  const size_t t0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const float4 zf = make_float4(0.f, 0.f, 0.f, 0.f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  auto row_lc = [&](size_t idx, int& m, int& lc) {
    if constexpr (POW2) {
      m = (int)(idx >> cshift);
      lc = (int)(idx & cmask) * 8;
    } else {
      m = (int)(idx / cols8);
      lc = (int)(idx % cols8) * 8;
    }
  };

  size_t idx = t0;
  // 4x ILP fast loop: 4x shout LDG.EF + 8x y_grp L2 loads all issued BEFORE any FADD!
  for (; idx + 3 * stride < m8; idx += 4 * stride) {
    uint4 sh[4];
    float4 ya[4], yb[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const size_t i = idx + (size_t)u * stride;
      int m, lc;
      row_lc(i, m, lc);
      sh[u] = ldg128<true>(shout + (size_t)m * kDimP + c0 + lc, pol_ef);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const size_t i = idx + (size_t)u * stride;
      ya[u] = yf4[2 * i + 0];
      yb[u] = yf4[2 * i + 1];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const size_t i = idx + (size_t)u * stride;
      yf4[2 * i + 0] = zf;
      yf4[2 * i + 1] = zf;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      ya[u].x += bf16_lo(sh[u].x); ya[u].y += bf16_hi(sh[u].x);
      ya[u].z += bf16_lo(sh[u].y); ya[u].w += bf16_hi(sh[u].y);
      yb[u].x += bf16_lo(sh[u].z); yb[u].y += bf16_hi(sh[u].z);
      yb[u].z += bf16_lo(sh[u].w); yb[u].w += bf16_hi(sh[u].w);
      const uint4 out = make_uint4(pack_bf16x2(ya[u].x, ya[u].y), pack_bf16x2(ya[u].z, ya[u].w),
                                   pack_bf16x2(yb[u].x, yb[u].y), pack_bf16x2(yb[u].z, yb[u].w));
      stg128<true>(&sb[idx + (size_t)u * stride], out, pol_ef);
    }
  }
  for (; idx < tot8; idx += stride) {
    uint4 out = z4;
    if (idx < m8) {
      int m, lc;
      row_lc(idx, m, lc);
      const uint4 sh = ldg128<true>(shout + (size_t)m * kDimP + c0 + lc, pol_ef);
      float4 a = yf4[2 * idx + 0], b = yf4[2 * idx + 1];
      yf4[2 * idx + 0] = zf;
      yf4[2 * idx + 1] = zf;
      a.x += bf16_lo(sh.x); a.y += bf16_hi(sh.x);
      a.z += bf16_lo(sh.y); a.w += bf16_hi(sh.y);
      b.x += bf16_lo(sh.z); b.y += bf16_hi(sh.z);
      b.z += bf16_lo(sh.w); b.w += bf16_hi(sh.w);
      out = make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
    }
    stg128<true>(&sb[idx], out, pol_ef);
  }
  if constexpr (DO_POST) {
    comm::post_grid(ch, s, (uint32_t)(4 * q8 * 16), comm::kOpReduceScatter);
  } else {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }
}

// High-BW 0-bit-exact RS reduce: hoisted 4-rank pointers, 2x ILP (8x LDG.128.STRONG.SYS in flight/thread),
// exact ((c0+c1)+c2)+c3 FP32 summation order, STG.EF.128 output store (zero L2 pollution!), 96/48 blocks.
__device__ __forceinline__ uint4 sum4_bf16_exact_pack(uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
  float f[8];
  comm::bf16x8_to_f32(v0, f);
  {
    float t[8];
    comm::bf16x8_to_f32(v1, t);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] += t[i];
  }
  {
    float t[8];
    comm::bf16x8_to_f32(v2, t);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] += t[i];
  }
  {
    float t[8];
    comm::bf16x8_to_f32(v3, t);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] += t[i];
  }
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

template <bool POW2>
__global__ void __launch_bounds__(256) k_moe_rs_reduce_bf16_v2(comm::DevChannel ch, uint32_t seq_off, bool do_finish,
                                                               int r_beg, int r_cnt, int c0, int cols,
                                                               __nv_bfloat16* __restrict__ out, size_t ld_out) {
  const uint64_t pol_ef = l2_policy(1);
  const uint64_t s = comm::next_seq(ch) + seq_off;
  const int cols8 = cols >> 3;
  const int cshift = __ffs(cols8) - 1;
  const int cmask = cols8 - 1;
  const size_t q8 = (size_t)r_cnt * cols8;
  const size_t qoff = (size_t)ch.rank * q8 * 16;
  const uint8_t* p0 = comm::src(ch, s, 0) + qoff;
  const uint8_t* p1 = comm::src(ch, s, 1) + qoff;
  const uint8_t* p2 = comm::src(ch, s, 2) + qoff;
  const uint8_t* p3 = comm::src(ch, s, 3) + qoff;

  const size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  auto store_j = [&](size_t jj, uint4 packed) {
    int r, col;
    if constexpr (POW2) {
      r = r_beg + (int)(jj >> cshift);
      col = c0 + (int)(jj & cmask) * 8;
    } else {
      r = r_beg + (int)(jj / cols8);
      col = c0 + (int)(jj % cols8) * 8;
    }
    stg128<true>(out + (size_t)r * ld_out + col, packed, pol_ef);
  };

  for (; j + stride < q8; j += 2 * stride) {
    const size_t j1 = j + stride;
    const size_t o0 = j * 16, o1 = j1 * 16;
    const uint4 a0 = comm::ld_cv16(p0 + o0), a1 = comm::ld_cv16(p1 + o0),
                a2 = comm::ld_cv16(p2 + o0), a3 = comm::ld_cv16(p3 + o0);
    const uint4 b0 = comm::ld_cv16(p0 + o1), b1 = comm::ld_cv16(p1 + o1),
                b2 = comm::ld_cv16(p2 + o1), b3 = comm::ld_cv16(p3 + o1);
    store_j(j, sum4_bf16_exact_pack(a0, a1, a2, a3));
    store_j(j1, sum4_bf16_exact_pack(b0, b1, b2, b3));
  }
  for (; j < q8; j += stride) {
    const size_t o0 = j * 16;
    const uint4 a0 = comm::ld_cv16(p0 + o0), a1 = comm::ld_cv16(p1 + o0),
                a2 = comm::ld_cv16(p2 + o0), a3 = comm::ld_cv16(p3 + o0);
    store_j(j, sum4_bf16_exact_pack(a0, a1, a2, a3));
  }
  if (do_finish) comm::finish_grid(ch, s);
}

// Wave-5 PACK_V2=7: 48-block warp-per-row 2-consecutive-row BF16 packer (cols==256, 100% 0-bit exact):
// Each warp processes 2 consecutive rows (m, m+1): 100% contiguous 1 KB DRAM burst on sb (STG.EF.128),
// 100% DRAM page/TLB hit on shout (only 10 KB apart vs 40 MB in orig / 7.86 MB in v2), 48 blocks (0 SM preemption!).
template <bool DO_POST>
__global__ void __launch_bounds__(256) k_l2_pack_bf16_v3(comm::DevChannel ch, float* __restrict__ y_grp,
                                                         const __nv_bfloat16* __restrict__ shout,
                                                         int M, int rq, int c0, uint32_t seq_off) {
  const uint64_t pol_ef = l2_policy(1);
  const uint64_t s = comm::next_seq(ch) + seq_off;
  uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
  float4* yf4 = reinterpret_cast<float4*>(y_grp);
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  const int tot_rows = 4 * rq;
  const float4 zf = make_float4(0.f, 0.f, 0.f, 0.f);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int col_off = c0 + 8 * lane;

  int m = 2 * warp;
  for (; m + 1 < M; m += 2 * nwarps) {
    const uint4 sh0 = ldg128<true>(shout + (size_t)m * kDimP + col_off, pol_ef);
    const uint4 sh1 = ldg128<true>(shout + (size_t)(m + 1) * kDimP + col_off, pol_ef);
    const size_t i0 = (size_t)m * 32 + lane;
    const size_t i1 = i0 + 32;
    float4 a0 = yf4[2 * i0 + 0], b0 = yf4[2 * i0 + 1];
    float4 a1 = yf4[2 * i1 + 0], b1 = yf4[2 * i1 + 1];
    yf4[2 * i0 + 0] = zf;
    yf4[2 * i0 + 1] = zf;
    yf4[2 * i1 + 0] = zf;
    yf4[2 * i1 + 1] = zf;
    a0.x += bf16_lo(sh0.x); a0.y += bf16_hi(sh0.x);
    a0.z += bf16_lo(sh0.y); a0.w += bf16_hi(sh0.y);
    b0.x += bf16_lo(sh0.z); b0.y += bf16_hi(sh0.z);
    b0.z += bf16_lo(sh0.w); b0.w += bf16_hi(sh0.w);
    const uint4 o0 = make_uint4(pack_bf16x2(a0.x, a0.y), pack_bf16x2(a0.z, a0.w),
                                pack_bf16x2(b0.x, b0.y), pack_bf16x2(b0.z, b0.w));
    stg128<true>(&sb[i0], o0, pol_ef);
    a1.x += bf16_lo(sh1.x); a1.y += bf16_hi(sh1.x);
    a1.z += bf16_lo(sh1.y); a1.w += bf16_hi(sh1.y);
    b1.x += bf16_lo(sh1.z); b1.y += bf16_hi(sh1.z);
    b1.z += bf16_lo(sh1.w); b1.w += bf16_hi(sh1.w);
    const uint4 o1 = make_uint4(pack_bf16x2(a1.x, a1.y), pack_bf16x2(a1.z, a1.w),
                                pack_bf16x2(b1.x, b1.y), pack_bf16x2(b1.z, b1.w));
    stg128<true>(&sb[i1], o1, pol_ef);
  }
  for (; m < tot_rows; m += 2 * nwarps) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int rm = m + u;
      if (rm < tot_rows) {
        const size_t ii = (size_t)rm * 32 + lane;
        uint4 out = z4;
        if (rm < M) {
          const uint4 sh = ldg128<true>(shout + (size_t)rm * kDimP + col_off, pol_ef);
          float4 a = yf4[2 * ii + 0], b = yf4[2 * ii + 1];
          yf4[2 * ii + 0] = zf;
          yf4[2 * ii + 1] = zf;
          a.x += bf16_lo(sh.x); a.y += bf16_hi(sh.x);
          a.z += bf16_lo(sh.y); a.w += bf16_hi(sh.y);
          b.x += bf16_lo(sh.z); b.y += bf16_hi(sh.z);
          b.z += bf16_lo(sh.w); b.w += bf16_hi(sh.w);
          out = make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w),
                           pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
        }
        stg128<true>(&sb[ii], out, pol_ef);
      }
    }
  }
  if constexpr (DO_POST) {
    comm::post_grid(ch, s, (uint32_t)((size_t)tot_rows * 32 * 16), comm::kOpReduceScatter);
  } else {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }
}

struct StageRsBf16Args {
  const __nv_bfloat16* y_stage;
  size_t ld_stage;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

// Mode 3 RS: reduce-scatter bf16 rank partials (HALF the wire bytes: 83.9 MB vs 167.8 MB), summing the
// 4 ranks in exact fp32 in rank order via comm::sum8_bf16 and rounding once to bf16 into a.out (matching wo_b).
__global__ void __launch_bounds__(256) k_moe_stage_rs_bf16(comm::DevChannel ch, StageRsBf16Args a, uint32_t piece) {
  const uint64_t pol_s = l2_policy(1);
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)a.rq * a.cols * 2, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;  // 16 bytes = 8 bf16 elements
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 2;  // element index in quarter
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        const int m = k * a.rq + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < a.M) v = ldg128<true>(a.y_stage + (size_t)m * a.ld_stage + col, pol_s);
        stg128<true>(&sb[(size_t)k * pl + j], v, pol_s);
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      float f[8];
      comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
      const size_t e = (i * piece + (size_t)j * 16) / 2;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
          make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                     pack_bf16x2(f[6], f[7]));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

// Mode 4 ablation: stock k_moe_combine_rs with bf16 wire reduce-scatter (same 6 gathers in fp32 -> bf16 wire).
__global__ void __launch_bounds__(256) k_moe_combine_rs_bf16(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)a.rq * a.cols * 2, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto sums8 = [&](int m, int col) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint4 v[kTopK + 1];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + col));
      v[kTopK] = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
#pragma unroll
      for (int k = 0; k <= kTopK; ++k) {
        s[0] += bf16_lo(v[k].x); s[1] += bf16_hi(v[k].x);
        s[2] += bf16_lo(v[k].y); s[3] += bf16_hi(v[k].y);
        s[4] += bf16_lo(v[k].z); s[5] += bf16_hi(v[k].z);
        s[6] += bf16_lo(v[k].w); s[7] += bf16_hi(v[k].w);
      }
    }
    return make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                      pack_bf16x2(s[6], s[7]));
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / 2;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; ++k) sb[(size_t)k * pl + j] = sums8(k * a.rq + r, col);
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      float f[8];
      comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
      const size_t e = (i * piece + (size_t)j * 16) / 2;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
          make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                     pack_bf16x2(f[6], f[7]));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

// Workspace carve-up (shared by moe_prefill and its size query).
struct MoePWs {
  int *cnt, *off, *cursor, *ntiles, *done;
  int4* tiles;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs, *shq, *shs;
  __nv_bfloat16 *dout, *shout;
  size_t dout_bytes;
  size_t bytes;
};

struct LeanDoutCfg {
  bool lean;
  int l2mode;
  int direct_rs;
  int l2_gcols;
  size_t max_persist;
};

size_t dout_cap_bytes(int M) {
  static const LeanDoutCfg cfg = []() -> LeanDoutCfg {
    auto iflag = [](const char* n, int d) {
      const char* e = std::getenv(n);
      return (e && *e) ? std::atoi(e) : d;
    };
    const bool lean = iflag("DSGB10_PF_LEAN_MEM", 0) != 0;
    int l2m = iflag("DSGB10_PF_L2DOWN", 3);
    if (l2m < 0 || l2m > 4) l2m = 3;
    int dev = 0, max_p = 0;
    if (lean && cudaGetDevice(&dev) == cudaSuccess)
      cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev);
    return LeanDoutCfg{lean, l2m, iflag("DSGB10_PF_L2_DIRECT_RS", 0), iflag("DSGB10_PF_L2_GCOLS", 0),
                       max_p > 0 ? (size_t)max_p : 0u};
  }();
  const size_t full = (size_t)M * kTopK * kDimP * 2;
  if (!cfg.lean || cfg.l2mode < 1 || cfg.l2mode > 3 || cfg.max_persist < (8u << 20)) return full;
  const size_t nbuf = (cfg.l2mode == 1) ? 2u : 1u;
  const size_t persist_cap = std::min<size_t>(cfg.max_persist, 18u << 20);
  if (nbuf * (size_t)M * 128u * 4u > persist_cap) return full;  // moe_l2_group_cols would return 0
  const size_t max_gc = (size_t)std::max(512, cfg.l2_gcols);
  const size_t y_max = std::max<size_t>(32u << 20, (size_t)M * max_gc * 4u * nbuf);
  if (cfg.l2mode == 1 || (cfg.l2mode == 3 && cfg.direct_rs >= 2)) {
    // Direct L2->RS (or ping-pong L2): only y_l2 is used (no y_stage). At M=16384: 32 MiB vs 960 MiB (-928 MiB/rank).
    return std::min(full, y_max);
  }
  // Staged L2->DRAM RS fallback (l2mode==2 FP32 y_stage, or l2mode==3 direct_rs<2 BF16 y_stage).
  const size_t stage = (size_t)M * kDimP * (cfg.l2mode == 3 ? 2u : 4u);
  return std::min(full, y_max + stage);
}

MoePWs carve(void* base, int M, int E) {
  const size_t P = (size_t)M * kTopK, maxt = E + P / kTileRows + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePWs w;
  w.cnt = reinterpret_cast<int*>(take(E * 4));
  w.off = reinterpret_cast<int*>(take((E + 1) * 4));
  w.cursor = reinterpret_cast<int*>(take(E * 4));
  w.ntiles = reinterpret_cast<int*>(take(4));
  w.done = reinterpret_cast<int*>(take((size_t)kColBlocks * ((M + kGroupRows - 1) / kGroupRows) * 4));
  w.tiles = reinterpret_cast<int4*>(take(maxt * 16));
  w.perm_tok = reinterpret_cast<int*>(take(P * 4));
  w.pos_of = reinterpret_cast<int*>(take(P * 4));
  w.pos_srt = reinterpret_cast<int*>(take(P * 4));
  w.perm_w = reinterpret_cast<float*>(take(P * 4));
  w.hq = take(P * kInterP);
  w.hs = take(P * kKB2P);
  w.shq = take((size_t)M * kInterP);
  w.shs = take((size_t)M * kKB2P);
  w.shout = reinterpret_cast<__nv_bfloat16*>(take((size_t)M * kDimP * 2));
  w.dout_bytes = dout_cap_bytes(M);
  w.dout = reinterpret_cast<__nv_bfloat16*>(take(w.dout_bytes));
  w.bytes = o;
  return w;
}

PrefillTuning g_tune;
// k_moe_down_g's column blocks per CTA by default, for the separate and the fused combine (0: k_moe_down_p)
constexpr int kDownGroup = 0, kDownGroupF = 0;
constexpr int kTileOrder = 0;   // tile_pos's k by default (0: descending count)
constexpr int kUpPrefetch = 0;  // k_moe_up_p's L2 prefetch distance in chunks by default (0: none)

// k_moe_down_g by column groups of G blocks, with g_tune.dring (3 or 9) weight steps in flight
void launch_down_g(MoePArgs a, int G, int maxt, bool fused, bool h, cudaStream_t st) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2][2] = {{{k_moe_down_g<3, false, false>, k_moe_down_g<3, false, true>},
                                 {k_moe_down_g<3, true, false>, k_moe_down_g<3, true, true>}},
                                {{k_moe_down_g<9, false, false>, k_moe_down_g<9, false, true>},
                                 {k_moe_down_g<9, true, false>, k_moe_down_g<9, true, true>}}};
  a.gcb = G;
  const int ncg = (a.ncb + G - 1) / G;
  launch_pdl(ks[g_tune.dring == 9][fused][h], fused ? dim3(maxt, ncg) : dim3(ncg, maxt), dim3(128), kDownGSmem, st,
             true, a);
}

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
  static const int swz_cfg = []() { const char* e = std::getenv("DSGB10_PF_FP8_SWZ"); return (e && *e) ? std::atoi(e) : 0; }();
  static const int tile_cfg = []() { const char* e = std::getenv("DSGB10_PF_FP8_TILE"); return (e && *e) ? std::atoi(e) : 0; }();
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

void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st);
}

void gemm_fp8_sum4_p(const uint8_t* xq0, const uint8_t* xs0, size_t xq_rank_stride, size_t xs_rank_stride,
                     int M, const uint8_t* W0, const uint8_t* S0, size_t w_rank_stride, size_t s_rank_stride,
                     int N, int K, __nv_bfloat16* out, cudaStream_t st, int variant) {
  if (M < 1 || N % 128 || K % 64) die("gemm_fp8_sum4_p: M=%d N=%d K=%d", M, N, K);
  GemmSum4Args a{xq0, xs0, xq_rank_stride, xs_rank_stride, W0, S0, w_rank_stride, s_rank_stride, M, N, K, out};
  if (variant == 1) launch_gemm_fp8_sum4<128, 128, 32, 64, 4, 1, false>(a, st);
  else if (variant == 2) launch_gemm_fp8_sum4<64, 128, 32, 64, 4, 2, false>(a, st);
  else if (variant == 3) launch_gemm_fp8_sum4<128, 64, 64, 32, 4, 2, false>(a, st);
  else if (variant == 4) launch_gemm_fp8_sum4<64, 128, 32, 32, 4, 2, false>(a, st);
  else if (variant == 5) launch_gemm_fp8_sum4<128, 128, 64, 64, 2, 1, true>(a, st);
  else launch_gemm_fp8_sum4<64, 128, 32, 32, 3, 2, false>(a, st);
}

void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st) {
  if (n % 8 || slot % 8) die("sum4_bf16_p: n=%zu slot=%zu", n, slot);
  if (!n) return;
  const size_t n16 = n / 8;
  const int blocks = (int)std::min<size_t>((n16 + 255) / 256, 48 * 8);
  launch_pdl(k_sum4_bf16, dim3(blocks), dim3(256), 0, st, true, reinterpret_cast<const uint4*>(part), slot / 8, n16,
             reinterpret_cast<uint4*>(out));
}

void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

static int bf16_opt_env() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_BF16_OPT");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  // small-M tiles (the router gate: N = 384 in 12 or 24 CTAs per M tile instead of 3)
  if ((g_tune.small == 1 || (N == 384 && M <= g_tune.gate_m)) && N % 32 == 0) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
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

void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st) {
  if (M < 1 || K % 64 || N0 % 64 || N % 64 || N0 > N || (N > N0 && !W1))
    die("gemm_bf16_rows_p: M=%d N0=%d N=%d K=%d", M, N0, N, K);
  G16Args a{x, K, M, K, reinterpret_cast<const uint8_t*>(W0), nullptr, N, N, y0, nullptr, nullptr, nullptr};
  a.ldw = K, a.N0 = N0, a.W1 = reinterpret_cast<const uint8_t*>(W1), a.yf1 = y1, a.rnd = round_bf16;
  // 128x128 tiles while they make two waves, else 64x64 (both divide every segment)
  if (N0 % 128 == 0 && N % 128 == 0 && N / 128 * ((M + 127) / 128) >= 96)
    launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else
    launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
}

static int woa_var_env() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_WOA_VAR");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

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

void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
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
  if (launch_woa_var(a, st, woa_var_env())) return;
  if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_woa_split_p(const __nv_bfloat16* x, int split_q, int split_off, int split_h, int M_total,
                      const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                      uint8_t* q, uint8_t* qs, cudaStream_t st) {
  const int M = 4 * split_h;
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_split_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, nullptr, q, qs};
  a.split_q = split_q, a.split_off = split_off, a.split_h = split_h, a.M_total = M_total;
  if (launch_woa_var(a, st, woa_var_env())) return;
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st) {
  if (M < 1 || K % 64 || N % 64) die("gemm_fp8w_f32_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};
  // one M tile of 128 rows: W read once
  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);
}

void prefill_tuning(const PrefillTuning& t) { g_tune = t; }

namespace {
std::string g_pf_file, g_pf_text = "\x01";
long g_pf_stamp = -2;
int g_pf_rank = -1;
void pf_apply(const std::string& text) {
  if (text == g_pf_text) return;
  g_pf_text = text;
  int hc = 0, gate = 0, sh = 0, down = 0;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    std::string tok = text.substr(i, j - i);
    i = j + 1;
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    const std::string name = tok.substr(0, eq);
    const int v = eq == std::string::npos ? -1 : std::atoi(tok.c_str() + eq + 1);
    if (name == "hc") hc = v >= 0 ? v : 344;
    else if (name == "gate") gate = v >= 0 ? v : 256;
    else if (name == "sh") sh = v >= 0 ? v : 256;
    else if (name == "small") gate = sh = v >= 0 ? v : 256;
    else if (name == "down") down = v >= 0 ? v : 4096;
    else die("DSGB10_PF_TUNE: unknown item '%s' (hc, gate, sh, small, down)", tok.c_str());
  }
  if (hc > 512) die("DSGB10_PF_TUNE: hc=%d (at most 512 rows a rank)", hc);
  g_tune.gate_m = gate, g_tune.sh_m = sh, g_tune.down_m = down;
  hc_boundary_split(hc, 0);
  std::fprintf(stderr, "pf: rank %d: prefill tuning hc %d gate %d sh %d down %d\n", g_pf_rank, hc, gate, sh, down);
}
}  // namespace

void prefill_tune_env(int rank) {
  g_pf_rank = rank;
  const char* e = std::getenv("DSGB10_PF_TUNE");
  if (!e || !*e) return;
  if (*e == '@') {
    g_pf_file = e + 1;
    if (g_pf_file.rfind("~/", 0) == 0 && std::getenv("HOME")) g_pf_file = std::string(std::getenv("HOME")) + g_pf_file.substr(1);
    hc_boundary_split(344, 0), hc_boundary_split(0, 0);  // the split kernel's scratch, once, before the session store is sized
    prefill_tune_poll();
  } else {
    pf_apply(e);
  }
}

void prefill_tune_poll() {
  if (g_pf_file.empty()) return;
  struct stat sb;
  long stamp = -1;
  if (stat(g_pf_file.c_str(), &sb) == 0) stamp = (long)sb.st_mtim.tv_sec * 1000000L + sb.st_mtim.tv_nsec / 1000 + sb.st_size;
  if (stamp == g_pf_stamp) return;
  g_pf_stamp = stamp;
  std::string text;
  if (stamp >= 0)
    if (FILE* f = std::fopen(g_pf_file.c_str(), "r")) {
      char buf[256];
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      text.assign(buf, n);
      const size_t nl = text.find('\n');
      if (nl != std::string::npos) text.resize(nl);
    }
  pf_apply(text);
}

size_t moe_prefill_workspace_bytes(int M, int E) { return carve(nullptr, M, E).bytes; }

bool moe_prefill_fuses(int M) {
  const size_t P = (size_t)M * kTopK;
  return g_tune.down == 0 ? P * (256 + kInterP) <= (12u << 20) : g_tune.down == 2;
}

void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 4)
    die("moe_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  if (b.dout_bytes < (size_t)M * kTopK * kDimP * 2)
    die("moe_combine_rs: lean dout (%zu < %zu) requires L2DOWN path", b.dout_bytes, (size_t)M * kTopK * kDimP * 2);
  CombRsArgs a{b.dout, b.shout, b.pos_srt, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  k_moe_combine_rs<<<blocks, 256, 0, st>>>(ch, a, (ch.cap / 4) & ~63u);
  CUDA_CHECK(cudaGetLastError());
}

void moe_shared_rows(const uint8_t* xq, const uint8_t* xs, int row0, int nrows, int M, int E,
                     const MoeWeights& w, void* ws, cudaStream_t st) {
  if (nrows <= 0) return;
  const MoePWs b = carve(ws, M, E);
  gemm_fp8_swiglu_p(xq + (size_t)row0 * kDimP, xs + (size_t)row0 * kKB1P, nrows, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3,
                    kInterP, kDimP, b.shq + (size_t)row0 * kInterP, b.shs + (size_t)row0 * kKB2P, st);
  const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout + (size_t)row0 * kDimP, kDimP};
  gemm_fp8_p(b.shq + (size_t)row0 * kInterP, b.shs + (size_t)row0 * kKB2P, nrows, &sh2, 1, kInterP, st);
}

void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  if (M < 1 || E < kTopK || E > 1024) die("moe_prefill: M=%d E=%d", M, E);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  // L2 priorities (MoePArgs::l2): 7 = weights evict_first unless the expert has several tiles, the
  // combine's single-use traffic evict_first, re-read activations evict_last. At M = 8192 that is
  // 19.2 ms against 21.5 without hints (weights of multi-tile experts stay for their next tile).
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > kDimP) die("moe_prefill: columns %d +%d", cfg.col0, cfg.cols);
  const int cb0 = cfg.col0 / 128, ncb = cfg.cols ? cfg.cols / 128 : kColBlocks - cb0;
  static const int env_upf = []() { const char* e = std::getenv("DSGB10_PF_UPF"); return (e && *e) ? std::atoi(e) : -1; }();
  const int upf = env_upf >= 0 ? env_upf : (g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch);
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, cb0, ncb, l2, 0, upf};
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  // Fused combine while one column block of all picks' outputs plus the h rows it re-reads per column
  // block (P x (256 + 576) B) fit L2 comfortably: up to M ~ 2.5k (saves ~0.7 ms at M = 2048); beyond,
  // the re-read h rows thrash L2 and a separate combine over outputs in DRAM is faster.
  const bool fused = moe_prefill_fuses(M);
  if (!fused && !cfg.l2down && (cfg.phases & (8 | 16)) && b.dout_bytes < (size_t)M * kTopK * kDimP * 2)
    die("moe_prefill: non-L2 down requires full dout (unset DSGB10_PF_LEAN_MEM or set DSGB10_PF_L2DOWN=0)");
  // The shared expert (compute-bound) can run on a side stream while the routed experts stream
  // their weights; the combine joins both.
  static thread_local cudaEvent_t ev[2] = {nullptr, nullptr};
  const bool fork = cfg.side && (cfg.phases & 2);
  if (fork && !ev[0])
    for (auto& e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(cfg.side, ev[0], 0));
  }
  if (cfg.phases & 2) {
    const cudaStream_t s2 = fork ? cfg.side : st;
    gemm_fp8_swiglu_p(xq, xs, M, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, s2);
    const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout, kDimP};
    gemm_fp8_p(b.shq, b.shs, M, &sh2, 1, kInterP, s2);
    if (fork) CUDA_CHECK(cudaEventRecord(ev[1], cfg.side));
  }
  if (cfg.phases & 1) {
    static const int env_tord = []() { const char* e = std::getenv("DSGB10_PF_TORD"); return (e && *e) ? std::atoi(e) : -1; }();
    const int ord = env_tord >= 0 ? env_tord : (g_tune.tord >= 0 ? g_tune.tord : (g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder));
    const int upv2 = moe_up_v2_mode();
    const int up128 = moe_up128_mode();
    const int min_m128 = (up128 == 3) ? 2048 : 4096;
    const bool use_upv2 = (upv2 > 0) && cfg.l2down && !fused && M >= 2048;
    const bool use128 = !use_upv2 && (up128 > 0) && cfg.l2down && !fused && M >= min_m128;
    const int eff_ord = (use128 && up128 != 2) ? 0 : ord;
    const int trows = (use_upv2 || use128) ? kTileRows128 : kTileRows;
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, eff_ord, trows);
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
    if (!fused && !cfg.l2down)
      launch_pdl(k_moe_sortpos, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt);
  }
  const bool h = l2 != 0;
  // the routed scales from their code when the weights carry it (k_moe_down_g, a tuning, reads them raw)
  const bool cs13 = w.c1.code && w.c3.code, cs2 = w.c2.code != nullptr;
  if (cfg.phases & 4) {
    const int upv2 = moe_up_v2_mode();
    const int up128 = moe_up128_mode();
    const int min_m128 = (up128 == 3) ? 2048 : 4096;
    const bool use_upv2 = (upv2 > 0) && cfg.l2down && !fused && M >= 2048;
    const bool use128 = !use_upv2 && (up128 > 0) && cfg.l2down && !fused && M >= min_m128;
    if (use_upv2) {
      const int maxt128 = E + P / kTileRows128 + 1;
      if (upv2 == 7) {
        auto k = cs13 ? (h ? k_moe_up_v7<true, true> : k_moe_up_v7<false, true>)
                      : (h ? k_moe_up_v7<true, false> : k_moe_up_v7<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV6Smem, st, true, a);
      } else if (upv2 == 6) {
        auto k = cs13 ? (h ? k_moe_up_v6<true, true> : k_moe_up_v6<false, true>)
                      : (h ? k_moe_up_v6<true, false> : k_moe_up_v6<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV6Smem, st, true, a);
      } else if (upv2 == 5) {
        auto k = cs13 ? (h ? k_moe_up_v5<true, true> : k_moe_up_v5<false, true>)
                      : (h ? k_moe_up_v5<true, false> : k_moe_up_v5<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(128), kUpV5Smem, st, true, a);
      } else if (upv2 == 4) {
        auto k = cs13 ? (h ? k_moe_up_v4p<true, true> : k_moe_up_v4p<false, true>)
                      : (h ? k_moe_up_v4p<true, false> : k_moe_up_v4p<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV4Smem, st, true, a);
      } else if (upv2 == 3) {
        auto k = cs13 ? (h ? k_moe_up_v4<true, true> : k_moe_up_v4<false, true>)
                      : (h ? k_moe_up_v4<true, false> : k_moe_up_v4<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV4Smem, st, true, a);
      } else if (upv2 == 2) {
        auto k = cs13 ? (h ? k_moe_up_v3<true, true> : k_moe_up_v3<false, true>)
                      : (h ? k_moe_up_v3<true, false> : k_moe_up_v3<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV3Smem, st, true, a);
      } else {
        auto k = cs13 ? (h ? k_moe_up_v2<true, true> : k_moe_up_v2<false, true>)
                      : (h ? k_moe_up_v2<true, false> : k_moe_up_v2<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV2Smem, st, true, a);
      }
    } else if (use128) {
      const int maxt128 = E + P / kTileRows128 + 1;
      auto k = cs13 ? (h ? k_moe_up_p128<true, true> : k_moe_up_p128<false, true>)
                    : (h ? k_moe_up_p128<true, false> : k_moe_up_p128<false, false>);
      static bool attr128[4] = {};
      const int ai = (cs13 ? 2 : 0) | (h ? 1 : 0);
      if (!attr128[ai]) set_smem(k, kUp128Smem), attr128[ai] = true;
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(512), kUp128Smem, st, true, a);
    } else {
      static const int up_ku = []() {
        const char* e = std::getenv("DSGB10_PF_UPKU");
        return (e && *e) ? std::atoi(e) : 4;
      }();
      if (up_ku == 2 && M >= 2048)
        launch_pdl(cs13 ? (h ? k_moe_up_p<2, true, true> : k_moe_up_p<2, false, true>)
                        : (h ? k_moe_up_p<2, true> : k_moe_up_p<2, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true> : k_moe_up_p<4, false, true>)
                        : (h ? k_moe_up_p<4, true> : k_moe_up_p<4, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    }
  }
  if (fork) CUDA_CHECK(cudaStreamWaitEvent(st, ev[1], 0));
  if (cfg.phases & 8) {  // with the combine fused, after the shared expert (above)
    const int G = g_tune.dgrp >= 0 ? g_tune.dgrp : fused ? kDownGroupF : g_tune.down_m > 0 && M >= g_tune.down_m ? 10 : kDownGroup;
    if (G > 0)
      launch_down_g(a, G, maxt, fused, h, st);
    else if (fused)
      launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true> : k_moe_down_p<true, false, true>)
                     : (h ? k_moe_down_p<true, true> : k_moe_down_p<true, false>),
                 dim3(maxt, ncb), dim3(128), 0, st, true, a);
    else
      launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true> : k_moe_down_p<false, false, true>)
                     : (h ? k_moe_down_p<false, true> : k_moe_down_p<false, false>),
                 dim3(ncb, maxt), dim3(128), 0, st, true, a);
  }
  if (!fused && (cfg.phases & 16))
    launch_pdl(h ? k_moe_combine<true> : k_moe_combine<false>, dim3(M), dim3(128), 0, st, true, a);
}


int moe_l2_group_cols(int M, int mode, size_t max_persist_bytes) {
  if (M < 1 || mode <= 0 || max_persist_bytes < (4u << 20)) return 0;
  const size_t cap = std::min<size_t>(max_persist_bytes, 18u << 20);
  const size_t nbuf = (mode == 1) ? 2u : 1u;
  for (int gc : {512, 256, 128}) {
    if (kDimP % gc == 0 && nbuf * (size_t)M * (size_t)gc * 4u <= cap) return gc;
  }
  return 0;
}

float* moe_l2_accum_buf(void* ws, int M, int E) {
  return reinterpret_cast<float*>(carve(ws, M, E).dout);
}

int moe_up_v2_mode() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_UP_V2");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

void moe_prefill_upv2(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                      const MoeWeights& w, void* ws, cudaStream_t st, int phases, int tord) {
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt128 = E + P / kTileRows128 + 1;
  const int ndone = (kDimP / 128) * ((M + kGroupRows - 1) / kGroupRows);
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 5;
  const int ord = tord >= 0 ? tord : (g_tune.tord >= 0 ? g_tune.tord : 1);
  if (phases & 1) {
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, ord, kTileRows128);
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
  }
  if (phases & 4) {
    static const int env_upf = []() { const char* e = std::getenv("DSGB10_PF_UPF"); return (e && *e) ? std::atoi(e) : -1; }();
    const int upf = env_upf >= 0 ? env_upf : (g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch);
    MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, 0, kColBlocks, l2, 0, upf};
    const bool cs13 = w.c1.code && w.c3.code, h = l2 != 0;
    const int upm = moe_up_v2_mode();
    if (upm == 7) {
      auto k = cs13 ? (h ? k_moe_up_v7<true, true> : k_moe_up_v7<false, true>)
                    : (h ? k_moe_up_v7<true, false> : k_moe_up_v7<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV6Smem, st, true, a);
    } else if (upm == 6) {
      auto k = cs13 ? (h ? k_moe_up_v6<true, true> : k_moe_up_v6<false, true>)
                    : (h ? k_moe_up_v6<true, false> : k_moe_up_v6<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV6Smem, st, true, a);
    } else if (upm == 5) {
      auto k = cs13 ? (h ? k_moe_up_v5<true, true> : k_moe_up_v5<false, true>)
                    : (h ? k_moe_up_v5<true, false> : k_moe_up_v5<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(128), kUpV5Smem, st, true, a);
    } else if (upm == 4) {
      auto k = cs13 ? (h ? k_moe_up_v4p<true, true> : k_moe_up_v4p<false, true>)
                    : (h ? k_moe_up_v4p<true, false> : k_moe_up_v4p<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV4Smem, st, true, a);
    } else if (upm == 3) {
      auto k = cs13 ? (h ? k_moe_up_v4<true, true> : k_moe_up_v4<false, true>)
                    : (h ? k_moe_up_v4<true, false> : k_moe_up_v4<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV4Smem, st, true, a);
    } else if (upm == 2) {
      auto k = cs13 ? (h ? k_moe_up_v3<true, true> : k_moe_up_v3<false, true>)
                    : (h ? k_moe_up_v3<true, false> : k_moe_up_v3<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV3Smem, st, true, a);
    } else {
      auto k = cs13 ? (h ? k_moe_up_v2<true, true> : k_moe_up_v2<false, true>)
                    : (h ? k_moe_up_v2<true, false> : k_moe_up_v2<false, false>);
      launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV2Smem, st, true, a);
    }
  }
}

int moe_up128_mode() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_UP128");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

void moe_prefill_128(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                     const MoeWeights& w, void* ws, cudaStream_t st, int phases, int tord) {
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt128 = E + P / kTileRows128 + 1;
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, 0, kColBlocks, l2, 0, 0};
  if (phases & 1) {
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, tord, kTileRows128);
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
  }
  if (phases & 4) {
    const bool h = l2 != 0, cs13 = w.c1.code && w.c3.code;
    auto k = cs13 ? (h ? k_moe_up_p128<true, true> : k_moe_up_p128<false, true>)
                  : (h ? k_moe_up_p128<true, false> : k_moe_up_p128<false, false>);
    static bool attr128[4] = {};
    const int ai = (cs13 ? 2 : 0) | (h ? 1 : 0);
    if (!attr128[ai]) set_smem(k, kUp128Smem), attr128[ai] = true;
    launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(512), kUp128Smem, st, true, a);
  }
}

void moe_down_l2_128(const MoeWeights& w, void* ws, int M, int E, int col0, int cols, float* y_grp, cudaStream_t st) {
  if (M < 1 || E < kTopK || E > 1024 || col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP)
    die("moe_down_l2_128: M=%d E=%d col0=%d cols=%d", M, E, col0, cols);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt128 = E + P / kTileRows128 + 1;
  const int cb0 = col0 / 128, ncb = cols / 128, gcb = ncb;
  L2DownArgs a{b.hq, b.hs, b.tiles, b.ntiles, b.perm_tok, w, y_grp, M, cb0, ncb, gcb, cols};
  const bool cs2 = w.c2.code != nullptr;
  auto k = cs2 ? k_moe_down_l2_128<true> : k_moe_down_l2_128<false>;
  static bool attr[2] = {};
  if (!attr[cs2 ? 1 : 0]) set_smem(k, kDownL2_128Smem), attr[cs2 ? 1 : 0] = true;
  launch_pdl(k, dim3(1, maxt128), dim3(512), kDownL2_128Smem, st, true, a);
}

int moe_down_v2_mode() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_DOWN_V2");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

void moe_down_l2_v2_ym(const MoeWeights& w, void* ws, int M, int E, int col0, int cols, void* y_grp, int y_mode, cudaStream_t st) {
  if (M < 1 || E < kTopK || E > 1024 || col0 % 32 || cols % 32 || cols < 256 || col0 + cols > kDimP || y_mode < 0 || y_mode > 2)
    die("moe_down_l2_v2_ym: M=%d E=%d col0=%d cols=%d ym=%d", M, E, col0, cols, y_mode);
  const MoePWs b = carve(ws, M, E);
  const bool t128 = (moe_up_v2_mode() > 0 && M >= 2048);
  const int P = M * kTopK;
  const int maxt = t128 ? (E + P / kTileRows128 + 1) : (E + P / kTileRows + 1);
  const int gx = t128 ? 2 : 1;
  const int cb0 = col0 / 128, ncb = cols / 128, gcb = ncb;
  L2DownArgs a{b.hq, b.hs, b.tiles, b.ntiles, b.perm_tok, w, reinterpret_cast<float*>(y_grp), M, cb0, ncb, gcb, cols, gx,
               col0 / 16, cols / 16};
  const bool cs2 = w.c2.code != nullptr;
  static const int dp_m = []() {
    const char* e = std::getenv("DSGB10_PF_DOWN_PERSIST");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  if (dp_m == 5 && y_mode == 0) {
    if (cs2) launch_pdl(k_moe_down_l2_v2_fi<true, 4096>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v2_fi<false, 4096>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    return;
  }
  if (dp_m == 6 && y_mode == 0) {
    if (cs2) launch_pdl(k_moe_down_l2_v2_fi<true, kDownL2V5Slab>, dim3(gx, maxt), dim3(256), kDownL2V5Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v2_fi<false, kDownL2V5Slab>, dim3(gx, maxt), dim3(256), kDownL2V5Smem, st, true, a);
    return;
  }
  if (dp_m >= 1 && dp_m <= 4 && y_mode == 0 && cols == 256) {
    a.cnt = b.cnt;
    a.off = b.off;
    const bool big_per = (dp_m == 2 || dp_m == 4);
    const bool fast_in = (dp_m == 3 || dp_m == 4);
    const int K = big_per ? 3 : 4;
    a.persist_per = big_per ? 6 : 4;
    if (fast_in) {
      if (cs2) launch_pdl(k_moe_down_l2_v8<true, true>, dim3(K, E), dim3(256), kDownL2V8Smem, st, true, a);
      else launch_pdl(k_moe_down_l2_v8<false, true>, dim3(K, E), dim3(256), kDownL2V8Smem, st, true, a);
    } else {
      if (cs2) launch_pdl(k_moe_down_l2_v8<true, false>, dim3(K, E), dim3(256), kDownL2V8Smem, st, true, a);
      else launch_pdl(k_moe_down_l2_v8<false, false>, dim3(K, E), dim3(256), kDownL2V8Smem, st, true, a);
    }
    return;
  }
  const int dv2_m = moe_down_v2_mode();
  if (y_mode == 0 && cols == 256 && dv2_m == 4) {
    a.sub_tiles = 1;
    if (cs2) launch_pdl(k_moe_down_l2_v3<true>, dim3(1, maxt), dim3(512), kDownL2V3Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v3<false>, dim3(1, maxt), dim3(512), kDownL2V3Smem, st, true, a);
    return;
  }
  if (y_mode == 0 && cols == 256 && dv2_m == 5) {
    if (cs2) launch_pdl(k_moe_down_l2_v3_64<true>, dim3(gx, maxt), dim3(256), kDownL2V3_64Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v3_64<false>, dim3(gx, maxt), dim3(256), kDownL2V3_64Smem, st, true, a);
    return;
  }
  if (y_mode == 0 && cols == 256 && dv2_m == 6) {
    if (cs2) launch_pdl(k_moe_down_l2_v4<true>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v4<false>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    return;
  }
  if (y_mode == 0 && cols == 256 && dv2_m == 7) {
    if (cs2) launch_pdl(k_moe_down_l2_v5<true>, dim3(gx, maxt), dim3(256), kDownL2V5Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v5<false>, dim3(gx, maxt), dim3(256), kDownL2V5Smem, st, true, a);
    return;
  }
  if (y_mode == 2) {
    if (cs2) launch_pdl(k_moe_down_l2_v2<true, 2>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v2<false, 2>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
  } else if (y_mode == 1) {
    if (cs2) launch_pdl(k_moe_down_l2_v2<true, 1>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v2<false, 1>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
  } else {
    if (cs2) launch_pdl(k_moe_down_l2_v2<true, 0>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
    else launch_pdl(k_moe_down_l2_v2<false, 0>, dim3(gx, maxt), dim3(256), kDownL2V2Smem, st, true, a);
  }
}

void moe_down_l2_v2(const MoeWeights& w, void* ws, int M, int E, int col0, int cols, void* y_grp, bool fp16_y, cudaStream_t st) {
  moe_down_l2_v2_ym(w, ws, M, E, col0, cols, y_grp, fp16_y ? 1 : 0, st);
}

void moe_l2_stage_bf16_f16(void* ws, int M, int E, int col0, int cols, void* y_grp, __nv_bfloat16* y_stage,
                           size_t ld_stage, cudaStream_t st) {
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || ld_stage % 8)
    die("moe_l2_stage_bf16_f16: columns %d +%d ld=%zu", col0, cols, ld_stage);
  const MoePWs b = carve(ws, M, E);
  static const int stage_pol = []() {
    const char* e = std::getenv("DSGB10_PF_L2_BATCH10");
    return (e && *e && std::atoi(e) > 0) ? 0 : 1;
  }();
  k_l2_stage_bf16_f16<<<48, 256, 0, st>>>(reinterpret_cast<__half*>(y_grp), b.shout, y_stage, ld_stage, M, col0, cols, stage_pol);
  CUDA_CHECK(cudaGetLastError());
}

void moe_l2_stage_bf16_bf16(void* ws, int M, int E, int col0, int cols, void* y_grp, __nv_bfloat16* y_stage,
                            size_t ld_stage, cudaStream_t st) {
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || ld_stage % 8)
    die("moe_l2_stage_bf16_bf16: columns %d +%d ld=%zu", col0, cols, ld_stage);
  const MoePWs b = carve(ws, M, E);
  static const int stage_pol = []() {
    const char* e = std::getenv("DSGB10_PF_L2_BATCH10");
    return (e && *e && std::atoi(e) > 0) ? 0 : 1;
  }();
  k_l2_stage_bf16_bf16<<<48, 256, 0, st>>>(reinterpret_cast<__nv_bfloat16*>(y_grp), b.shout, y_stage, ld_stage, M, col0, cols, stage_pol);
  CUDA_CHECK(cudaGetLastError());
}

static int moe_pack_v2_mode() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_PACK_V2");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

void moe_l2_pack_post_bf16_ym(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                              void* y_grp, int y_mode, cudaStream_t st, int blocks, int r_beg, int r_cnt) {
  if (r_cnt <= 0) r_cnt = rq;
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || r_beg < 0 || r_beg + r_cnt > rq || y_mode < 0 || y_mode > 2)
    die("moe_l2_pack_post_bf16_ym: columns %d +%d rq=%d M=%d r=%d+%d ym=%d", col0, cols, rq, M, r_beg, r_cnt, y_mode);
  const MoePWs b = carve(ws, M, E);
  const int pv2 = moe_pack_v2_mode();
  if (pv2 == 7 && y_mode == 0 && cols == 256 && r_beg == 0 && r_cnt == rq) {
    k_l2_pack_bf16_v3<true><<<48, 256, 0, st>>>(ch, reinterpret_cast<float*>(y_grp), b.shout, M, rq, col0, 0u);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (pv2 >= 1 && pv2 <= 4 && y_mode == 0 && r_beg == 0 && r_cnt == rq) {
    const int nb = (pv2 >= 3) ? 48 : ((pv2 == 2) ? 96 : 192);
    const int c8 = cols >> 3;
    if ((c8 & (c8 - 1)) == 0) k_l2_pack_bf16_v2<true, true><<<nb, 256, 0, st>>>(ch, reinterpret_cast<float*>(y_grp), b.shout, M, rq, col0, cols, 0u);
    else k_l2_pack_bf16_v2<true, false><<<nb, 256, 0, st>>>(ch, reinterpret_cast<float*>(y_grp), b.shout, M, rq, col0, cols, 0u);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if (y_mode == 2) k_l2_pack_post_bf16<2><<<blocks, 256, 0, st>>>(ch, y_grp, b.shout, M, rq, col0, cols, r_beg, r_cnt);
  else if (y_mode == 1) k_l2_pack_post_bf16<1><<<blocks, 256, 0, st>>>(ch, y_grp, b.shout, M, rq, col0, cols, r_beg, r_cnt);
  else k_l2_pack_post_bf16<0><<<blocks, 256, 0, st>>>(ch, y_grp, b.shout, M, rq, col0, cols, r_beg, r_cnt);
  CUDA_CHECK(cudaGetLastError());
}

void moe_l2_pack_post_bf16(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                           void* y_grp, bool fp16_y, cudaStream_t st, int blocks) {
  moe_l2_pack_post_bf16_ym(ch, ws, M, E, rq, col0, cols, y_grp, fp16_y ? 1 : 0, st, blocks, 0, rq);
}

void moe_rs_recv_bf16(const comm::DevChannel& ch, int M, int rq, int col0, int cols,
                      __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_rs_recv_bf16: columns %d +%d rq=%d M=%d", col0, cols, rq, M);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  k_moe_rs_recv_bf16<<<blocks, 256, 0, st>>>(ch, rq, col0, cols, out, ld_out);
  CUDA_CHECK(cudaGetLastError());
}

void moe_l2_pack_only_bf16_ym(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                              void* y_grp, int y_mode, uint32_t seq_off, cudaStream_t st, int blocks,
                              int r_beg, int r_cnt) {
  if (r_cnt <= 0) r_cnt = rq;
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || r_beg < 0 || r_beg + r_cnt > rq || y_mode < 0 || y_mode > 2)
    die("moe_l2_pack_only_bf16_ym: columns %d +%d rq=%d M=%d r=%d+%d ym=%d", col0, cols, rq, M, r_beg, r_cnt, y_mode);
  const MoePWs b = carve(ws, M, E);
  const int pv2 = moe_pack_v2_mode();
  if (pv2 == 7 && y_mode == 0 && cols == 256 && r_beg == 0 && r_cnt == rq) {
    k_l2_pack_bf16_v3<false><<<48, 256, 0, st>>>(ch, reinterpret_cast<float*>(y_grp), b.shout, M, rq, col0, seq_off);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (pv2 >= 1 && pv2 <= 4 && y_mode == 0 && r_beg == 0 && r_cnt == rq) {
    const int nb = (pv2 >= 3) ? 48 : ((pv2 == 2) ? 96 : 192);
    const int c8 = cols >> 3;
    if ((c8 & (c8 - 1)) == 0) k_l2_pack_bf16_v2<false, true><<<nb, 256, 0, st>>>(ch, reinterpret_cast<float*>(y_grp), b.shout, M, rq, col0, cols, seq_off);
    else k_l2_pack_bf16_v2<false, false><<<nb, 256, 0, st>>>(ch, reinterpret_cast<float*>(y_grp), b.shout, M, rq, col0, cols, seq_off);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if (y_mode == 2) k_l2_pack_only_bf16<2><<<blocks, 256, 0, st>>>(ch, y_grp, b.shout, M, rq, col0, cols, seq_off, r_beg, r_cnt);
  else if (y_mode == 1) k_l2_pack_only_bf16<1><<<blocks, 256, 0, st>>>(ch, y_grp, b.shout, M, rq, col0, cols, seq_off, r_beg, r_cnt);
  else k_l2_pack_only_bf16<0><<<blocks, 256, 0, st>>>(ch, y_grp, b.shout, M, rq, col0, cols, seq_off, r_beg, r_cnt);
  CUDA_CHECK(cudaGetLastError());
}

void moe_l2_pack_only_bf16(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                           void* y_grp, bool fp16_y, uint32_t seq_off, cudaStream_t st, int blocks) {
  moe_l2_pack_only_bf16_ym(ch, ws, M, E, rq, col0, cols, y_grp, fp16_y ? 1 : 0, seq_off, st, blocks, 0, rq);
}

void moe_rs_post_only_bf16(const comm::DevChannel& ch, int rq, int cols, uint32_t seq_off, cudaStream_t st) {
  if (cols % 32 || cols < 64 || rq < 1) die("moe_rs_post_only_bf16: cols=%d rq=%d", cols, rq);
  const uint32_t nbytes = (uint32_t)((size_t)4 * rq * cols * 2);
  k_moe_rs_post_only_bf16<<<1, 1, 0, st>>>(ch, seq_off, nbytes);
  CUDA_CHECK(cudaGetLastError());
}

void moe_rs_wait_bf16(const comm::DevChannel& ch, uint32_t seq_off, cudaStream_t st) {
  k_moe_rs_wait_bf16<<<1, 32, 0, st>>>(ch, seq_off);
  CUDA_CHECK(cudaGetLastError());
}

void moe_rs_reduce_bf16_sub(const comm::DevChannel& ch, int M, int rq, int col0, int cols,
                            __nv_bfloat16* out, size_t ld_out, uint32_t seq_off, bool do_finish,
                            cudaStream_t st, int blocks, int r_beg, int r_cnt) {
  if (r_cnt <= 0) r_cnt = rq;
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || r_beg < 0 || r_beg + r_cnt > rq || ld_out % 8)
    die("moe_rs_reduce_bf16_sub: columns %d +%d rq=%d M=%d r=%d+%d", col0, cols, rq, M, r_beg, r_cnt);
  const int pv2 = moe_pack_v2_mode();
  if (pv2 >= 1) {
    static const int env_rsb = []() { const char* e = std::getenv("DSGB10_PF_L2RSB"); return (e && *e) ? std::atoi(e) : 0; }();
    int nb = (env_rsb > 0) ? env_rsb : ((pv2 == 6) ? 16 : ((pv2 == 4 || pv2 == 5 || pv2 >= 7) ? 24 : ((pv2 == 3) ? 32 : ((pv2 == 2) ? 48 : 96))));
    nb = nb < 1 ? 1 : nb > 192 ? 192 : nb;
    const int c8 = cols >> 3;
    if ((c8 & (c8 - 1)) == 0) k_moe_rs_reduce_bf16_v2<true><<<nb, 256, 0, st>>>(ch, seq_off, do_finish, r_beg, r_cnt, col0, cols, out, ld_out);
    else k_moe_rs_reduce_bf16_v2<false><<<nb, 256, 0, st>>>(ch, seq_off, do_finish, r_beg, r_cnt, col0, cols, out, ld_out);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  k_moe_rs_reduce_bf16<<<blocks, 256, 0, st>>>(ch, seq_off, do_finish, r_beg, r_cnt, col0, cols, out, ld_out);
  CUDA_CHECK(cudaGetLastError());
}

void moe_rs_reduce_bf16(const comm::DevChannel& ch, int M, int rq, int col0, int cols,
                        __nv_bfloat16* out, size_t ld_out, uint32_t seq_off, bool do_finish,
                        cudaStream_t st, int blocks) {
  moe_rs_reduce_bf16_sub(ch, M, rq, col0, cols, out, ld_out, seq_off, do_finish, st, blocks, 0, rq);
}

void moe_down_l2(const MoeWeights& w, void* ws, int M, int E, int col0, int cols, float* y_grp, cudaStream_t st) {
  if (moe_up_v2_mode() > 0 && M >= 2048 && cols % 256 == 0) {
    moe_down_l2_v2(w, ws, M, E, col0, cols, y_grp, false, st);
    return;
  }
  const int up128 = moe_up128_mode();
  const int min_m128 = (up128 == 3) ? 2048 : 4096;
  if (up128 > 0 && M >= min_m128) {
    moe_down_l2_128(w, ws, M, E, col0, cols, y_grp, st);
    return;
  }
  if (M < 1 || E < kTopK || E > 1024 || col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP)
    die("moe_down_l2: M=%d E=%d col0=%d cols=%d", M, E, col0, cols);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  const int cb0 = col0 / 128, ncb = cols / 128, gcb = ncb;
  L2DownArgs a{b.hq, b.hs, b.tiles, b.ntiles, b.perm_tok, w, y_grp, M, cb0, ncb, gcb, cols};
  const bool cs2 = w.c2.code != nullptr;
  launch_pdl(cs2 ? k_moe_down_l2<3, true> : k_moe_down_l2<3, false>, dim3(1, maxt), dim3(128), kDownL2Smem, st, true,
             a);
}

void moe_l2_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                       float* y_grp, bool last_use, __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 4)
    die("moe_l2_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  L2CombRsArgs a{y_grp, b.shout, M, rq, col0, cols, last_use, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~127u;
  k_moe_l2_combine_rs<<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}

void moe_l2_stage_zero(void* ws, int M, int E, int col0, int cols, float* y_grp, bool last_use, float* y_stage,
                       size_t ld_stage, cudaStream_t st) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || ld_stage % 4)
    die("moe_l2_stage_zero: columns %d +%d ld=%zu", col0, cols, ld_stage);
  const MoePWs b = carve(ws, M, E);
  k_l2_stage_zero<<<48, 256, 0, st>>>(y_grp, b.shout, y_stage, ld_stage, M, col0, cols, last_use);
  CUDA_CHECK(cudaGetLastError());
}

void moe_stage_rs(const comm::DevChannel& ch, const float* y_stage, size_t ld_stage, int M, int rq, int col0,
                  int cols, __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 4 || ld_stage % 4)
    die("moe_stage_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  StageRsArgs a{y_stage, ld_stage, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~127u;
  k_moe_stage_rs<<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}


void moe_l2_stage_bf16(void* ws, int M, int E, int col0, int cols, float* y_grp, __nv_bfloat16* y_stage,
                       size_t ld_stage, cudaStream_t st) {
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || ld_stage % 8)
    die("moe_l2_stage_bf16: columns %d +%d ld=%zu", col0, cols, ld_stage);
  const MoePWs b = carve(ws, M, E);
  static const int stage_pol = []() {
    const char* e = std::getenv("DSGB10_PF_L2_BATCH10");
    return (e && *e && std::atoi(e) > 0) ? 0 : 1;
  }();
  k_l2_stage_bf16<<<48, 256, 0, st>>>(y_grp, b.shout, y_stage, ld_stage, M, col0, cols, stage_pol);
  CUDA_CHECK(cudaGetLastError());
}

void moe_stage_rs_bf16(const comm::DevChannel& ch, const __nv_bfloat16* y_stage, size_t ld_stage, int M, int rq,
                       int col0, int cols, __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 32 || cols % 32 || cols < 64 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8 || ld_stage % 8)
    die("moe_stage_rs_bf16: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  StageRsBf16Args a{y_stage, ld_stage, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~127u;
  k_moe_stage_rs_bf16<<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}

void moe_combine_rs_bf16(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                         __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_combine_rs_bf16: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  CombRsArgs a{b.dout, b.shout, b.pos_srt, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~127u;
  k_moe_combine_rs_bf16<<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
