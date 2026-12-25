// Hybrid ordered MoE down projection. Tensor Core inner loop and layout
// adapted from opt-20261215 kernels/prefill.cu (k_moe_down_l2_v2).
// A scratch group stores one BF16 value per (route, column), followed by
// ordered FP32 reduction. No floating-point atomics decide the result.
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/common.cuh"

namespace dsk::ordered {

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
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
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
constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;
constexpr int kTileRows128 = 128;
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
constexpr int kDownL2V2Smem = 9 * 64 * 64 + 64 * 20 + 64 * 4;  // 38,400 B
static_assert(kDownL2V2Smem == 38400 && 2 * kDownL2V2Smem <= 101376, "2 CTAs/SM on GB10");

template <bool CS>
__global__ void __launch_bounds__(256, 2) tiles_down(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 36,864 B: [9][64][64]
  uint8_t* sS = sA + 9 * 64 * 64;                      // 1,280 B:  [64][20]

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

    auto* result=reinterpret_cast<uint4*>(a.y_grp);
    const int col=b*32+warp*4+t;
    // Subgroups of four lanes write contiguous 64-byte spans. Each lane
    // holds the pairs at offsets 2*t, 2*t+8, 2*t+16 and 2*t+24.
#pragma unroll
    for(int mi=0;mi<4;mi++) {
      if(mi>=mt)break;
#pragma unroll
      for(int h=0;h<2;h++) {
        const int row=mi*16+g+8*h;
        if(row<rows) {
          uint32_t v[4];
#pragma unroll
          for(int j=0;j<4;j++)v[j]=pack_bf16x2(acc[mi][j][2*h],acc[mi][j][2*h+1]);
          result[(base+row)*(a.group_cols/8)+col]=make_uint4(v[0],v[1],v[2],v[3]);
        }
      }
    }
  }
}

// In this pipeline the shared expert is separate. Clear the L2 buffer
// for reuse and emit each routed result exactly once. A leaf returns
// BF16 over RDMA. Relays still need full FP32 until their peer arrives.
template<bool Leaf>
__global__ void __launch_bounds__(256) stage(float* __restrict__ group, void* __restrict__ target,
                                             int m,int width,int start) {
  auto* cache=reinterpret_cast<float4*>(group);
  const int limit=m*(width/8);
  for(int i=blockIdx.x*256+threadIdx.x; i<limit; i+=gridDim.x*256) {
    const int row=i/(width/8), col=i%(width/8);
    float4 a=cache[2*i], b=cache[2*i+1];
    cache[2*i]=cache[2*i+1]=make_float4(0,0,0,0);
    const int at=row*(kDimP/8)+start/8+col;
    if constexpr(Leaf) {
      reinterpret_cast<uint4*>(target)[at]=make_uint4(pack_bf16x2(a.x,a.y),pack_bf16x2(a.z,a.w),
                                                     pack_bf16x2(b.x,b.y),pack_bf16x2(b.z,b.w));
    } else {
      reinterpret_cast<float4*>(target)[at*2]=a;
      reinterpret_cast<float4*>(target)[at*2+1]=b;
    }
  }
}

template<bool Leaf>
__global__ void combine(const uint4* __restrict__ partial,const int* __restrict__ pos,int m,int width,int start,
                        void* __restrict__ out) {
  int at=blockIdx.x*blockDim.x+threadIdx.x;
  int items=width/8;
  if(at>=m*items)return;
  int row=at/items,c=at%items;
  float2 acc[4]={};
  uint4 data[kTopK];
#pragma unroll
  for(int i=0;i<kTopK;i++)data[i]=partial[pos[row*kTopK+i]*items+c];
#pragma unroll
  for(int i=0;i<kTopK;i++) {
    uint32_t words[4]={data[i].x,data[i].y,data[i].z,data[i].w};
#pragma unroll
    for(int j=0;j<4;j++){
      acc[j].x=__fadd_rn(acc[j].x,bf16_lo(words[j]));
      acc[j].y=__fadd_rn(acc[j].y,bf16_hi(words[j]));
    }
  }
  const int dest=(row*kDimP+start)/2+(c/4)*16+c%4;
#pragma unroll
  for(int j=0;j<4;j++) {
    if constexpr (Leaf)
      reinterpret_cast<uint32_t*>(out)[dest+4*j]=pack_bf16x2(acc[j].x,acc[j].y);
    else reinterpret_cast<float2*>(out)[dest+4*j]=acc[j];
  }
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
  w.dout_bytes = 0;
  w.dout = reinterpret_cast<__nv_bfloat16*>(take(w.dout_bytes));
  w.bytes = o;
  return w;
}

template<bool Leaf>
void down(const MoeWeights& w,void* ws,int M,const int* ids,void* out,int cols,cudaStream_t st) {
  constexpr int E=384;
  const auto b=carve(ws,M,E);
  float* scratch=moe_l2_accum_buf(ws,M,E);
  if((void*)b.dout!=(void*)scratch || !moe_up_v2_mode() || M<3072 ||
     cols%256 || kDimP%cols)die("unsupported ordered prefill");
  launch_pdl(k_moe_sortpos,dim3((M+255)/256),dim3(256),0,st,true,ids,b.pos_of,M,b.pos_srt);
  const int tiles=E+(M*kTopK)/kTileRows128+1;
  for(int c=0;c<kDimP;c+=cols) {
    L2DownArgs a{b.hq,b.hs,b.tiles,b.ntiles,b.perm_tok,w,scratch,M,c/128,cols/128,cols/128,cols,2,c/16,cols/16};
    if(w.c2.code)launch_pdl(tiles_down<true>,dim3(2,tiles),dim3(256),kDownL2V2Smem,st,true,a);
    else launch_pdl(tiles_down<false>,dim3(2,tiles),dim3(256),kDownL2V2Smem,st,true,a);
    combine<Leaf><<<(M*(cols/8)+255)/256,256,0,st>>>(reinterpret_cast<const uint4*>(scratch),b.pos_srt,M,cols,c,out);
  }
}
} // namespace dsk::ordered
