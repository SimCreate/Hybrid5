// The indexer for prefill chunks (M5): attn::index_score's dense scores for thousands of rows, and the
// top-k selection in L2-sized batches of rows.
//
// The O(n^2) part of prefill: every row scores every compressed position before it (32 heads x 128 dims of
// e2m1 with ue8m0 per 32, the mxf4nvf4 MMA). attn's kernel stages 8 rows of q and reloads the keys for every
// 8 rows; here a CTA keeps 256 positions of keys in registers as the MMA's A operand (16 positions per
// tile, two tiles per warp) and streams q through shared memory for all of its rows, so keys are read once
// per CTA and q once per position block. The epilogue is attn's in the same order (bf16 rounding of each
// head's dot product, relu, times the head weight, rounded, fp32 sum over heads in head order, then over
// the lane quad), with the relu-multiply-round done two heads at a time in bf16x2: keys are bit-identical.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kIdxHeads;

constexpr int kSThreads = 256, kSWarps = kSThreads / 32, kSTiles = 2;
constexpr int kSPos = kSWarps * kSTiles * 16;  // positions per CTA
constexpr int kSRows = 8;                      // rows of q per shared-memory stage
static_assert(kSPos % attn::kScoreAlign == 0 || attn::kScoreAlign % kSPos == 0, "keys_stride padding");

struct SArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int rows, ratio, rows_per_cta;
  const uint8_t* k;
  const uint32_t* ksc;
  uint16_t* keys;
  int keys_stride;
  uint16_t* bkeys;
  int bkeys_stride;
};

__device__ __forceinline__ uint32_t key_from_bf16(uint32_t b) { return (b & 0x8000) ? (~b & 0xFFFF) : (b | 0x8000); }
// (lo, hi) -> bf16x2, round to nearest even
__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// bf16(max(x, 0) * w) for two bf16 pairs (the product of two bf16 values is exact before the rounding)
__device__ __forceinline__ uint32_t relu_mul_bf16x2(uint32_t x, uint32_t w) {
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}

struct SSmem {
  uint8_t q[2][kSRows][kIdxHeads][64];
  uint32_t sc[2][kSRows][kIdxHeads];
  float w[2][kSRows][kIdxHeads];
  int len[2][kSRows];
};

template <bool POOL>
__global__ void __launch_bounds__(kSThreads) score_p_kernel(SArgs a) {
  __shared__ __align__(16) SSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;  // the dense scan: the last row's length
  const int base = blockIdx.x * kSPos;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (base >= n || r0 >= r1) return;

  auto stage = [&](int rc, int st) {  // rows rc.. of q, scales, weights and lengths into stage st
    const int nr = min(kSRows, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += kSThreads) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
  };
  stage(r0, 0);
  pa::cp_commit();

  // this warp's keys: tile j holds positions i0 + g (MMA rows g) and i0 + 8 + g (rows g + 8)
  uint4 k0[kSTiles], k1[kSTiles];
  uint32_t sa[kSTiles];
#pragma unroll
  for (int j = 0; j < kSTiles; ++j) {
    const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p0 * 64) + t);
      s0 = __ldg(a.ksc + p0);
    }
    if (p1 < n) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p1 * 64) + t);
      s1 = __ldg(a.ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;  // a lane supplies the scales of MMA row g + 8(t&1)
  }
  // output words: lane L < 16 writes positions 2m, 2m+1 (m = L & 7) of tile L >> 3, gathered from the
  // lanes holding them (t = 0: positions g, t = 1: positions 8 + g)
  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;

  for (int rc = r0, it = 0; rc < r1; rc += kSRows, ++it) {
    const int st = it & 1, nr = min(kSRows, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + kSRows < r1) stage(rc + kSRows, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      uint32_t kv[kSTiles], bk0[kSTiles], bk1[kSTiles];
      if (base < len) {  // CTA-uniform: all tiles computed, positions past len masked
        float acc0[kSTiles], acc1[kSTiles];
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) acc0[j] = acc1[j] = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int h = nt * 8 + g;
          const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
          const uint32_t qs = sm.sc[st][rr][h];
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
          const uint32_t wpk = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
          float d[kSTiles][4];
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
            pa::mma_fp4(d[j], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
            pa::mma_fp4(d[j], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
          }
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][0], d[j][1]), wpk);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][2], d[j][3]), wpk);
            acc0[j] = __fadd_rn(acc0[j], __uint_as_float(u01 << 16));
            acc0[j] = __fadd_rn(acc0[j], __uint_as_float(u01 & 0xffff0000u));
            acc1[j] = __fadd_rn(acc1[j], __uint_as_float(u23 << 16));
            acc1[j] = __fadd_rn(acc1[j], __uint_as_float(u23 & 0xffff0000u));
          }
        }
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          const int i0 = base + (warp * kSTiles + j) * 16;
          const float x_me = (t & 1) ? acc1[j] : acc0[j];
          const float x_nb = __shfl_xor_sync(0xffffffffu, (t & 1) ? acc0[j] : acc1[j], 1);
          float sum = __fadd_rn(x_me, x_nb);
          sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
          if constexpr (POOL) {
            const float a0 = __shfl_sync(0xffffffffu, sum, (g << 2) | 0);
            const float a1 = __shfl_sync(0xffffffffu, sum, (g << 2) | 1);
            const uint32_t key0 = i0 + g < len ? key_from_bf16(attn::f2bf(a0)) : 0u;
            const uint32_t key1 = i0 + 8 + g < len ? key_from_bf16(attn::f2bf(a1)) : 0u;
            kv[j] = t == 0 ? key0 : key1;
            bk0[j] = key0;
            bk1[j] = key1;
          } else {
            const int p_mine = (t == 0) ? (i0 + g) : (i0 + 8 + g);
            kv[j] = (t < 2 && p_mine < len) ? key_from_bf16(attn::f2bf(sum)) : 0u;
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) kv[j] = bk0[j] = bk1[j] = 0;
      }
      const int r = rc + rr;
      uint32_t wd = 0;
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {
        const uint32_t lo = __shfl_sync(0xffffffffu, kv[j], src_lo), hi = __shfl_sync(0xffffffffu, kv[j], src_hi);
        if ((lane >> 3) == j) wd = lo | hi << 16;
      }
      if (lane < 8 * kSTiles)
        reinterpret_cast<uint32_t*>(a.keys + (size_t)r * a.keys_stride + base + warp * kSTiles * 16)[lane] = wd;
      if constexpr (POOL) {  // block maxima over g: blocks i0/8 and i0/8 + 1 of each tile
        const int pin = len > 0 ? (len - 1) >> 3 : -1;
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) {
            bk0[j] = max(bk0[j], __shfl_xor_sync(0xffffffffu, bk0[j], o));
            bk1[j] = max(bk1[j], __shfl_xor_sync(0xffffffffu, bk1[j], o));
          }
          if (lane == 0) {
            const int b = (base + (warp * kSTiles + j) * 16) >> 3;
            uint16_t* brow = a.bkeys + (size_t)r * a.bkeys_stride;
            brow[b] = b == pin ? 0xFFFF : (uint16_t)bk0[j];
            brow[b + 1] = b + 1 == pin ? 0xFFFF : (uint16_t)bk1[j];
          }
        }
      }
    }
  }
}


// ---- Fused Random-Block Score + DeepSelect (100% bit-exact Top-512, 0 extra VRAM) ------------------
// Partition blocks into geometric waves in coprime pseudo-random order; Wave 0 bootstraps per-row
// exact thresholds g_thresh[r] without atomics, and subsequent waves filter >98% of scores directly in
// registers before touching DRAM (1x ik read, ZERO keys DRAM write/read, bit-identical to index_topk_p).
constexpr int kDSKMax = 512;

struct DSWaveSmem {
  uint8_t q[2][kSRows][kIdxHeads][64];
  uint32_t sc[2][kSRows][kIdxHeads];
  float w[2][kSRows][kIdxHeads];
  int len[2][kSRows];
  uint64_t thresh[2][kSRows];
};

struct FusedDSArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int rows, ratio, rows_per_cta;
  const uint8_t* k;
  const uint32_t* ksc;
  int nblk_total, blk_start, blk_count, perm_stride;
  const uint64_t* g_thresh;
  uint16_t* cand_key;
  int* cand_idx;
  uint32_t* cand_cnt;
  int cand_cap;
  uint32_t* overflow;
};

__global__ void k_ds_fill_u32(uint32_t* p, int n, uint32_t v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

template <bool USE_THRESH>
__global__ void __launch_bounds__(kSThreads) k_score_deepselect_wave(FusedDSArgs a) {
  __shared__ __align__(16) DSWaveSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int w_idx = blockIdx.x;
  if (w_idx >= a.blk_count) return;
  const int s_step = a.blk_start + w_idx;
  const int blk = (int)(((uint64_t)s_step * (uint32_t)a.perm_stride) % (uint32_t)a.nblk_total);
  const int base = blk * kSPos;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (r0 >= r1) return;
  if (base >= n) {
    if constexpr (!USE_THRESH) {
      if (t < 2) {
        const int loc = t * 8 + g;
        for (int r = r0; r < r1; ++r) {
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * kSPos + warp * 32;
          ck[loc] = 0;
          ck[16 + loc] = 0;
        }
      }
    }
    return;
  }

  auto stage = [&](int rc, int st) {
    const int nr = min(kSRows, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += kSThreads) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) {
      sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
      sm.thresh[st][tid] = USE_THRESH ? __ldg(a.g_thresh + rc + tid) : 0ULL;
    }
  };
  stage(r0, 0);
  pa::cp_commit();

  uint4 k0[kSTiles], k1[kSTiles];
  uint32_t sa[kSTiles];
#pragma unroll
  for (int j = 0; j < kSTiles; ++j) {
    const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p0 * 64) + t);
      s0 = __ldg(a.ksc + p0);
    }
    if (p1 < n) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p1 * 64) + t);
      s1 = __ldg(a.ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }

  for (int rc = r0, it = 0; rc < r1; rc += kSRows, ++it) {
    const int st = it & 1, nr = min(kSRows, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + kSRows < r1) stage(rc + kSRows, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      if (base >= len) {
        if constexpr (!USE_THRESH) {
          if (t < 2) {
            const int r = rc + rr;
            uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * kSPos + warp * 32;
            const int loc = t * 8 + g;
            ck[loc] = 0;
            ck[16 + loc] = 0;
          }
        }
        continue;
      }
      float acc0[kSTiles], acc1[kSTiles];
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) acc0[j] = acc1[j] = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int h = nt * 8 + g;
        const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
        const uint32_t qs = sm.sc[st][rr][h];
        const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
        const uint32_t wpk = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
        float d[kSTiles][4];
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
          pa::mma_fp4(d[j], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
          pa::mma_fp4(d[j], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
        }
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {
          const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][0], d[j][1]), wpk);
          const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][2], d[j][3]), wpk);
          acc0[j] = __fadd_rn(acc0[j], __uint_as_float(u01 << 16));
          acc0[j] = __fadd_rn(acc0[j], __uint_as_float(u01 & 0xffff0000u));
          acc1[j] = __fadd_rn(acc1[j], __uint_as_float(u23 << 16));
          acc1[j] = __fadd_rn(acc1[j], __uint_as_float(u23 & 0xffff0000u));
        }
      }

      const uint64_t thr64 = USE_THRESH ? sm.thresh[st][rr] : 0ULL;
      const uint32_t thr_k = (uint32_t)(thr64 >> 32);
      const uint32_t thr_inv_id = (uint32_t)(thr64 & 0xffffffffu);
      uint32_t keep_k[kSTiles];
      int keep_p[kSTiles];
      uint32_t hit_mask = 0;
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {
        const float x_me = (t & 1) ? acc1[j] : acc0[j];
        const float x_nb = __shfl_xor_sync(0xffffffffu, (t & 1) ? acc0[j] : acc1[j], 1);
        float sum = __fadd_rn(x_me, x_nb);
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
        const int p_mine = base + (warp * kSTiles + j) * 16 + (t == 0 ? g : (8 + g));
        const uint32_t k_mine = (t < 2 && p_mine < len) ? key_from_bf16(attn::f2bf(sum)) : 0u;
        keep_k[j] = k_mine;
        keep_p[j] = p_mine;
        if constexpr (USE_THRESH) {
          if (k_mine > thr_k || (k_mine != 0u && k_mine == thr_k && (uint32_t)(~p_mine) > thr_inv_id))
            hit_mask |= (1u << j);
        }
      }

      if constexpr (!USE_THRESH) {
        if (t < 2) {
          const int r = rc + rr;
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * kSPos + warp * 32;
          int* ci = a.cand_idx + (size_t)r * a.cand_cap + w_idx * kSPos + warp * 32;
          const int loc = t * 8 + g;
          ck[loc] = (uint16_t)keep_k[0];
          ci[loc] = keep_p[0];
          ck[16 + loc] = (uint16_t)keep_k[1];
          ci[16 + loc] = keep_p[1];
        }
      } else if (__any_sync(0xffffffffu, hit_mask != 0)) {
        const uint32_t m0 = __ballot_sync(0xffffffffu, (hit_mask & 1u) != 0);
        const uint32_t m1 = __ballot_sync(0xffffffffu, (hit_mask & 2u) != 0);
        const uint32_t w_tot = __popc(m0) + __popc(m1);
        const int r = rc + rr;
        uint32_t w_base = 0;
        if (lane == 0) w_base = atomicAdd(&a.cand_cnt[r], w_tot);
        w_base = __shfl_sync(0xffffffffu, w_base, 0);
        if (w_base + w_tot > (uint32_t)a.cand_cap) {
          if (lane == 0) a.overflow[r] = 1u;
        } else {
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap;
          int* ci = a.cand_idx + (size_t)r * a.cand_cap;
          const uint32_t lmask = (1u << lane) - 1u;
          if (hit_mask & 1u) {
            const uint32_t o = w_base + __popc(m0 & lmask);
            __stcs(ck + o, (uint16_t)keep_k[0]);
            __stcs(ci + o, keep_p[0]);
          }
          if (hit_mask & 2u) {
            const uint32_t o = w_base + __popc(m0) + __popc(m1 & lmask);
            __stcs(ck + o, (uint16_t)keep_k[1]);
            __stcs(ci + o, keep_p[1]);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ uint32_t ds_scan256_excl(uint32_t v, uint32_t* wtmp, uint32_t* total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wtmp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    uint32_t s = lane < 8 ? wtmp[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      uint32_t y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    if (lane < 8) wtmp[8 + lane] = s;
  }
  __syncthreads();
  *total = wtmp[15];
  return (warp ? wtmp[8 + warp - 1] : 0u) + x - v;
}

template <bool FINAL>
__global__ void __launch_bounds__(256) k_deepselect_compact(
    uint16_t* cand_key, int* cand_idx, uint32_t* cand_cnt, int cand_cap,
    uint64_t* g_thresh, const uint32_t* overflow, int* out_pos, uint16_t* out_key) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (overflow[r]) return;
  const uint32_t n = cand_cnt[r];
  uint16_t* ck = cand_key + (size_t)r * cand_cap;
  int* ci = cand_idx + (size_t)r * cand_cap;

  __shared__ uint32_t h[256], wtmp[16], s_info[6];
  __shared__ uint16_t sk[kDSKMax];
  __shared__ int si[kDSKMax];

  h[tid] = 0;
  __syncthreads();
  for (uint32_t i = tid; i < n; i += 256) {
    uint32_t v = ck[i];
    if (v) atomicAdd(&h[v >> 8], 1u);
  }
  __syncthreads();
  uint32_t c_hi = h[255 - tid], tot_hi;
  uint32_t pre_hi = ds_scan256_excl(c_hi, wtmp, &tot_hi);
  const uint32_t K = min((uint32_t)kDSKMax, tot_hi);
  if (K == 0) {
    if constexpr (!FINAL) {
      if (tid == 0) { cand_cnt[r] = 0; g_thresh[r] = 0ULL; }
    } else {
      int* op = out_pos + (size_t)r * kDSKMax;
      uint16_t* ok = out_key + (size_t)r * kDSKMax;
      for (int i = tid; i < kDSKMax; i += 256) { op[i] = -1; ok[i] = 0; }
    }
    return;
  }

  if (tot_hi <= (uint32_t)kDSKMax) {
    if (tid == 0) s_info[0] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      uint32_t v = ck[i];
      if (v) {
        uint32_t o = atomicAdd(&s_info[0], 1u);
        if (o < kDSKMax) { sk[o] = (uint16_t)v; si[o] = ci[i]; }
      }
    }
    __syncthreads();
    if constexpr (!FINAL) {
      for (uint32_t i = tid; i < K; i += 256) { ck[i] = sk[i]; ci[i] = si[i]; }
      if (tid == 0) {
        cand_cnt[r] = K;
        if (K < (uint32_t)kDSKMax) {
          g_thresh[r] = 0ULL;
        } else {
          uint64_t mn = ~0ULL;
          for (int i = 0; i < kDSKMax; ++i) {
            uint64_t sc = ((uint64_t)sk[i] << 32) | (uint32_t)(~si[i]);
            if (sc < mn) mn = sc;
          }
          g_thresh[r] = mn;
        }
      }
      return;
    }
  } else {
    if (pre_hi < K && K <= pre_hi + c_hi) { s_info[0] = 255 - tid; s_info[1] = pre_hi; }
    __syncthreads();
    const uint32_t b_hi = s_info[0], above_hi = s_info[1];

    h[tid] = 0;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      uint32_t v = ck[i];
      if (v && (v >> 8) == b_hi) atomicAdd(&h[v & 255], 1u);
    }
    __syncthreads();
    uint32_t c_lo = h[255 - tid], tot_lo;
    uint32_t pre_lo = ds_scan256_excl(c_lo, wtmp, &tot_lo);
    if (above_hi + pre_lo < K && K <= above_hi + pre_lo + c_lo) {
      s_info[2] = (b_hi << 8) | (255 - tid);
      s_info[3] = K - (above_hi + pre_lo);
      s_info[4] = c_lo;
    }
    __syncthreads();
    const uint32_t theta = s_info[2], need = s_info[3], n_ties = s_info[4];
    uint32_t idx_thresh = 0x7fffffffu;

    if (n_ties > need) {
      uint32_t prefix = 0, rem = need;
      for (int sh = 16; sh >= 0; sh -= 8) {
        h[tid] = 0;
        __syncthreads();
        const uint32_t mask = (sh == 16) ? 0u : ~((1u << (sh + 8)) - 1u);
        for (uint32_t i = tid; i < n; i += 256) {
          if (ck[i] == theta) {
            uint32_t id = (uint32_t)ci[i];
            if ((id & mask) == prefix) atomicAdd(&h[(id >> sh) & 255u], 1u);
          }
        }
        __syncthreads();
        uint32_t c_id = h[tid], tot_id;
        uint32_t pre_id = ds_scan256_excl(c_id, wtmp, &tot_id);
        if (pre_id < rem && rem <= pre_id + c_id) {
          s_info[5] = tid;
          s_info[0] = pre_id;
        }
        __syncthreads();
        prefix |= (s_info[5] << sh);
        rem -= s_info[0];
      }
      idx_thresh = prefix;
    } else {
      if (tid == 0) s_info[5] = 0u;
      __syncthreads();
      uint32_t mx = 0u;
      for (uint32_t i = tid; i < n; i += 256)
        if (ck[i] == theta) mx = max(mx, (uint32_t)ci[i]);
      atomicMax(&s_info[5], mx);
      __syncthreads();
      idx_thresh = s_info[5];
    }

    if (tid == 0) s_info[0] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      uint32_t v = ck[i];
      int id = ci[i];
      if (v > theta || (v == theta && (uint32_t)id <= idx_thresh)) {
        uint32_t o = atomicAdd(&s_info[0], 1u);
        if (o < kDSKMax) { sk[o] = (uint16_t)v; si[o] = id; }
      }
    }
    __syncthreads();

    if constexpr (!FINAL) {
      for (uint32_t i = tid; i < K; i += 256) { ck[i] = sk[i]; ci[i] = si[i]; }
      if (tid == 0) {
        cand_cnt[r] = K;
        g_thresh[r] = ((uint64_t)theta << 32) | (uint32_t)(~idx_thresh);
      }
      return;
    }
  }

  if constexpr (FINAL) {
    for (uint32_t i = K + tid; i < kDSKMax; i += 256) { si[i] = 0x7fffffff; sk[i] = 0; }
    __syncthreads();
    for (int size = 2; size <= kDSKMax; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        const int pos = 2 * tid - (tid & (stride - 1));
        const int partner = pos ^ stride;
        const bool asc = ((pos & size) == 0);
        const int a_id = si[pos], b_id = si[partner];
        if ((a_id > b_id) == asc) {
          si[pos] = b_id;
          si[partner] = a_id;
          uint16_t tk = sk[pos];
          sk[pos] = sk[partner];
          sk[partner] = tk;
        }
        __syncthreads();
      }
    }
    int* op = out_pos + (size_t)r * kDSKMax;
    uint16_t* ok = out_key + (size_t)r * kDSKMax;
    for (int i = tid; i < kDSKMax; i += 256) {
      if (i < (int)K) { op[i] = si[i]; ok[i] = sk[i]; }
      else { op[i] = -1; ok[i] = 0; }
    }
  }
}

// GPU-only exact fallback for any pathological row that overflows cand_cap (zero host sync; <2 us when unused).
__global__ void __launch_bounds__(256) k_deepselect_fallback(
    const uint8_t* q, const uint32_t* qsc, const float* w, const int* pos, int ratio,
    const uint8_t* k_in, const uint32_t* ksc_in, const uint32_t* overflow,
    int* out_pos, uint16_t* out_key) {
  const int r = blockIdx.x;
  if (!overflow[r]) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int len = (__ldg(pos + r) + 1) / ratio;
  __shared__ __align__(16) uint8_t sq[kIdxHeads][64];
  __shared__ uint32_t ssc[kIdxHeads], wtmp[16], s_info[4];
  __shared__ float sw[kIdxHeads];
  __shared__ uint32_t h[256];
  __shared__ uint16_t sk[kDSKMax];
  __shared__ int si[kDSKMax];

  for (int i = tid; i < kIdxHeads * 4; i += 256)
    reinterpret_cast<uint4*>(sq)[i] = reinterpret_cast<const uint4*>(q + (size_t)r * kIdxHeads * 64)[i];
  if (tid < kIdxHeads) {
    ssc[tid] = qsc[(size_t)r * kIdxHeads + tid];
    sw[tid] = w[(size_t)r * kIdxHeads + tid];
  }
  __syncthreads();

  auto eval_block = [&](int base, uint32_t (&kk)[kSTiles], int (&pp)[kSTiles]) {
    uint4 k0[kSTiles], k1[kSTiles];
    uint32_t sa[kSTiles];
#pragma unroll
    for (int j = 0; j < kSTiles; ++j) {
      const int i0 = base + (warp * kSTiles + j) * 16, p0 = i0 + g, p1 = i0 + 8 + g;
      k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
      uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
      if (p0 < len) { k0[j] = __ldg(reinterpret_cast<const uint4*>(k_in + (size_t)p0 * 64) + t); s0 = __ldg(ksc_in + p0); }
      if (p1 < len) { k1[j] = __ldg(reinterpret_cast<const uint4*>(k_in + (size_t)p1 * 64) + t); s1 = __ldg(ksc_in + p1); }
      sa[j] = (t & 1) ? s1 : s0;
    }
    float d[kSTiles][4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int hd = nt * 8 + g;
      const uint4 qv = *reinterpret_cast<const uint4*>(&sq[hd][16 * t]);
      const uint32_t qs = ssc[hd];
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {
        d[j][nt][0] = d[j][nt][1] = d[j][nt][2] = d[j][nt][3] = 0.f;
        pa::mma_fp4(d[j][nt], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j] & 0xffff, qs & 0xffff);
        pa::mma_fp4(d[j][nt], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j] >> 16, qs >> 16);
      }
    }
    uint32_t wpk[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 ww = *reinterpret_cast<const float2*>(&sw[nt * 8 + 2 * t]);
      wpk[nt] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
    }
#pragma unroll
    for (int j = 0; j < kSTiles; ++j) {
      const int i0 = base + (warp * kSTiles + j) * 16;
      float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][0], d[j][nt][1]), wpk[nt]);
        const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][nt][2], d[j][nt][3]), wpk[nt]);
        acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
        acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
        acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
        acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
      }
      acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
      acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
      acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
      acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
      const int p_mine = (t == 0) ? (i0 + g) : (i0 + 8 + g);
      kk[j] = (t < 2 && p_mine < len) ? key_from_bf16(attn::f2bf(t == 0 ? acc0 : acc1)) : 0u;
      pp[j] = p_mine;
    }
  };

  // Pass 1: 256-bin histogram on key >> 8
  h[tid] = 0; __syncthreads();
  for (int base = 0; base < len; base += kSPos) {
    uint32_t kk[kSTiles]; int pp[kSTiles];
    eval_block(base, kk, pp);
    if (t < 2) { if (kk[0]) atomicAdd(&h[kk[0] >> 8], 1u); if (kk[1]) atomicAdd(&h[kk[1] >> 8], 1u); }
  }
  __syncthreads();
  uint32_t c_hi = h[255 - tid], tot_hi;
  uint32_t pre_hi = ds_scan256_excl(c_hi, wtmp, &tot_hi);
  const uint32_t K = min((uint32_t)kDSKMax, tot_hi);
  if (K == 0) {
    int* op = out_pos + (size_t)r * kDSKMax; uint16_t* ok = out_key + (size_t)r * kDSKMax;
    for (int i = tid; i < kDSKMax; i += 256) { op[i] = -1; ok[i] = 0; }
    return;
  }
  if (pre_hi < K && K <= pre_hi + c_hi) { s_info[0] = 255 - tid; s_info[1] = pre_hi; }
  __syncthreads();
  const uint32_t b_hi = s_info[0], above_hi = s_info[1];

  // Pass 2: 256-bin histogram on key & 255 inside b_hi
  h[tid] = 0; __syncthreads();
  for (int base = 0; base < len; base += kSPos) {
    uint32_t kk[kSTiles]; int pp[kSTiles];
    eval_block(base, kk, pp);
    if (t < 2) {
      if (kk[0] && (kk[0] >> 8) == b_hi) atomicAdd(&h[kk[0] & 255], 1u);
      if (kk[1] && (kk[1] >> 8) == b_hi) atomicAdd(&h[kk[1] & 255], 1u);
    }
  }
  __syncthreads();
  uint32_t c_lo = h[255 - tid], tot_lo;
  uint32_t pre_lo = ds_scan256_excl(c_lo, wtmp, &tot_lo);
  if (above_hi + pre_lo < K && K <= above_hi + pre_lo + c_lo) {
    s_info[2] = (b_hi << 8) | (255 - tid);
    s_info[3] = K - (above_hi + pre_lo);
  }
  __syncthreads();
  const uint32_t theta = s_info[2], need = s_info[3];

  // Pass 3: gather in ascending block order (strictly > theta, plus first `need` ties == theta)
  if (tid == 0) { s_info[0] = 0u; s_info[1] = 0u; }  // out_cnt, tie_cnt
  __syncthreads();
  for (int base = 0; base < len; base += kSPos) {
    uint32_t kk[kSTiles]; int pp[kSTiles];
    eval_block(base, kk, pp);
    for (int j = 0; j < kSTiles; ++j) {
      const bool is_gt = (t < 2 && kk[j] > theta);
      const bool is_eq = (t < 2 && kk[j] == theta);
      uint32_t tot_eq = 0;
      const uint32_t pre_eq = ds_scan256_excl(is_eq ? 1u : 0u, wtmp, &tot_eq);
      const bool take_eq = is_eq && (s_info[1] + pre_eq < need);
      const bool take = is_gt || take_eq;
      uint32_t tot_tk = 0;
      const uint32_t pre_tk = ds_scan256_excl(take ? 1u : 0u, wtmp, &tot_tk);
      if (take) {
        const uint32_t o = s_info[0] + pre_tk;
        if (o < kDSKMax) { sk[o] = (uint16_t)kk[j]; si[o] = pp[j]; }
      }
      __syncthreads();
      if (tid == 0) { s_info[0] += tot_tk; s_info[1] += tot_eq; }
      __syncthreads();
    }
  }
  for (uint32_t i = K + tid; i < kDSKMax; i += 256) { si[i] = 0x7fffffff; sk[i] = 0; }
  __syncthreads();
  for (int size = 2; size <= kDSKMax; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int p_i = 2 * tid - (tid & (stride - 1));
      const int partner = p_i ^ stride;
      const bool asc = ((p_i & size) == 0);
      const int a_id = si[p_i], b_id = si[partner];
      if ((a_id > b_id) == asc) {
        si[p_i] = b_id; si[partner] = a_id;
        uint16_t tk = sk[p_i]; sk[p_i] = sk[partner]; sk[partner] = tk;
      }
      __syncthreads();
    }
  }
  int* op = out_pos + (size_t)r * kDSKMax;
  uint16_t* ok = out_key + (size_t)r * kDSKMax;
  for (int i = tid; i < kDSKMax; i += 256) {
    if (i < (int)K) { op[i] = si[i]; ok[i] = sk[i]; }
    else { op[i] = -1; ok[i] = 0; }
  }
}

int ds_gcd(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }
int ds_coprime(int n) {
  if (n <= 2) return 1;
  int p = (int)(n * 0.6180339887498949);
  if (p < 1) p = 1;
  while (ds_gcd(p, n) != 1) ++p;
  return p;
}

// ---- V2 FP4 Indexer (env-gated DSGB10_PF_IDX_V2=1|2, 100% bit-exact) -------------------------------
// Key upgrades over stock score_p_kernel / k_score_deepselect_wave / k_deepselect_compact:
//   1) Native mxf4nvf4 scale_vec::2X byte_id ({0,0} and {2,0}): eliminates all LOP3/SHF scale
//      unpacking on both sa and qs, and halves live scale registers.
//   2) kSTiles=4 (64 positions/warp = 32 OMMAs/row): halves LDS/loop/epilogue overhead per OMMA,
//      breaks OMMA->OMMA RAW stalls across 4 independent tiles (4x k_lo then 4x k_hi), and turns
//      STG into a full-warp 128B coalesced store (all 32 lanes active, zero half-warp waste).
//   3) Zero spills, <=128 regs -> full occupancy (16 warps/SM):
//      - V2=1: WARPS=8 (256th), ROWS=8, kSPos=512 (2 CTAs/SM = 16 warps/SM, 2x less L2 q traffic)
//      - V2=2: WARPS=4 (128th), ROWS=4, kSPos=256 (4 CTAs/SM = 16 warps/SM, 18.5 KB SMEM)
//   4) DeepSelect V2: 3-wave geometric schedule (6x growth -> 3 waves at 256K vs 4), vectorized
//      uint32 pair loads, and intra-warp __syncwarp() bitonic sort (9 CTA barriers vs 45).
template <int BID>
__device__ __forceinline__ void mma_fp4_bid(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(BID));
}

template <int ROWS>
struct SSmemV2 {
  uint8_t q[2][ROWS][kIdxHeads][64];
  uint32_t sc[2][ROWS][kIdxHeads];
  float w[2][ROWS][kIdxHeads];
  int len[2][ROWS];
  uint64_t thresh[2][ROWS];
};

// Compute 4 tiles (64 positions) of a single row `rr` in registers using native byte_id OMMAs.
template <int ROWS>
__device__ __forceinline__ void eval_row_v2(const SSmemV2<ROWS>& sm, int st, int rr, int g, int t,
                                            const uint4 (&k0)[4], const uint4 (&k1)[4], const uint32_t (&sa)[4],
                                            float (&acc0)[4], float (&acc1)[4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) acc0[j] = acc1[j] = 0.f;

  const uint8_t* qp = &sm.q[st][rr][g][16 * t];
  const uint32_t* scp = &sm.sc[st][rr][g];
  const float* wp = &sm.w[st][rr][2 * t];
  uint4 qv = *reinterpret_cast<const uint4*>(qp);
  uint32_t qs = *scp;
#pragma unroll 1
  for (int nt = 0; nt < 4; ++nt) {
    const float2 ww = *reinterpret_cast<const float2*>(wp);
    const uint32_t wpk = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
    float d[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
      mma_fp4_bid<0>(d[j], k0[j].x, k1[j].x, k0[j].y, k1[j].y, qv.x, qv.y, sa[j], qs);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      mma_fp4_bid<2>(d[j], k0[j].z, k1[j].z, k0[j].w, k1[j].w, qv.z, qv.w, sa[j], qs);
    }
    qp += 8 * 64;
    scp += 8;
    wp += 8;
    if (nt < 3) {
      qv = *reinterpret_cast<const uint4*>(qp);
      qs = *scp;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[j][0], d[j][1]), wpk);
      const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[j][2], d[j][3]), wpk);
      acc0[j] = __fadd_rn(acc0[j], __uint_as_float(u01 << 16));
      acc0[j] = __fadd_rn(acc0[j], __uint_as_float(u01 & 0xffff0000u));
      acc1[j] = __fadd_rn(acc1[j], __uint_as_float(u23 << 16));
      acc1[j] = __fadd_rn(acc1[j], __uint_as_float(u23 & 0xffff0000u));
    }
  }
}

template <bool POOL, int WARPS, int ROWS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 2 : 4) score_p_kernel_v2(SArgs a) {
  constexpr int THREADS = WARPS * 32;
  constexpr int TILES = 4;
  constexpr int POS_PER_CTA = WARPS * TILES * 16;
  __shared__ __align__(16) SSmemV2<ROWS> sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int base = blockIdx.x * POS_PER_CTA;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (base >= n || r0 >= r1) return;

  auto stage = [&](int rc, int st) {
    const int nr = min(ROWS, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += THREADS) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += THREADS) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
  };
  stage(r0, 0);
  pa::cp_commit();

  uint4 k0[TILES], k1[TILES];
  uint32_t sa[TILES];
  const int warp_base = base + warp * (TILES * 16);
#pragma unroll
  for (int j = 0; j < TILES; ++j) {
    const int i0 = warp_base + j * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p0 * 64) + t);
      s0 = __ldg(a.ksc + p0);
    }
    if (p1 < n) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p1 * 64) + t);
      s1 = __ldg(a.ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }

  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;
  const bool warp_in_stride = warp_base < a.keys_stride;

  for (int rc = r0, it = 0; rc < r1; rc += ROWS, ++it) {
    const int st = it & 1, nr = min(ROWS, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + ROWS < r1) stage(rc + ROWS, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      const int r = rc + rr;
      uint32_t wd = 0;
      if (base < len) {
        float acc0[TILES], acc1[TILES];
        eval_row_v2<ROWS>(sm, st, rr, g, t, k0, k1, sa, acc0, acc1);
        const int pin = POOL ? (len > 0 ? (len - 1) >> 3 : -1) : -1;
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
          const int i0 = warp_base + j * 16;
          const float x_me = (t & 1) ? acc1[j] : acc0[j];
          const float x_nb = __shfl_xor_sync(0xffffffffu, (t & 1) ? acc0[j] : acc1[j], 1);
          float sum = __fadd_rn(x_me, x_nb);
          sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
          uint32_t kvj;
          if constexpr (POOL) {
            const float a0 = __shfl_sync(0xffffffffu, sum, (g << 2) | 0);
            const float a1 = __shfl_sync(0xffffffffu, sum, (g << 2) | 1);
            uint32_t key0 = i0 + g < len ? key_from_bf16(attn::f2bf(a0)) : 0u;
            uint32_t key1 = i0 + 8 + g < len ? key_from_bf16(attn::f2bf(a1)) : 0u;
            kvj = t == 0 ? key0 : key1;
            if (warp_in_stride) {
#pragma unroll
              for (int o = 4; o < 32; o <<= 1) {
                key0 = max(key0, __shfl_xor_sync(0xffffffffu, key0, o));
                key1 = max(key1, __shfl_xor_sync(0xffffffffu, key1, o));
              }
              if (lane == 0) {
                const int b = i0 >> 3;
                if (b + 1 < a.bkeys_stride) {
                  uint16_t* brow = a.bkeys + (size_t)r * a.bkeys_stride;
                  brow[b] = b == pin ? 0xFFFF : (uint16_t)key0;
                  brow[b + 1] = b + 1 == pin ? 0xFFFF : (uint16_t)key1;
                }
              }
            }
          } else {
            const int p_mine = (t == 0) ? (i0 + g) : (i0 + 8 + g);
            kvj = (t < 2 && p_mine < len) ? key_from_bf16(attn::f2bf(sum)) : 0u;
          }
          const uint32_t lo = __shfl_sync(0xffffffffu, kvj, src_lo);
          const uint32_t hi = __shfl_sync(0xffffffffu, kvj, src_hi);
          if ((lane >> 3) == j) wd = lo | (hi << 16);
        }
      } else if constexpr (POOL) {
        if (warp_in_stride && lane == 0) {
          const int pin = len > 0 ? (len - 1) >> 3 : -1;
          uint16_t* brow = a.bkeys + (size_t)r * a.bkeys_stride;
#pragma unroll
          for (int j = 0; j < TILES; ++j) {
            const int b = (warp_base + j * 16) >> 3;
            if (b + 1 < a.bkeys_stride) {
              brow[b] = b == pin ? 0xFFFF : 0;
              brow[b + 1] = b + 1 == pin ? 0xFFFF : 0;
            }
          }
        }
      }
      if (warp_in_stride)
        reinterpret_cast<uint32_t*>(a.keys + (size_t)r * a.keys_stride + warp_base)[lane] = wd;
    }
  }
}

template <bool USE_THRESH, int WARPS, int ROWS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 2 : 4) k_score_deepselect_wave_v2(FusedDSArgs a) {
  constexpr int THREADS = WARPS * 32;
  constexpr int TILES = 4;
  constexpr int POS_PER_CTA = WARPS * TILES * 16;
  __shared__ __align__(16) SSmemV2<ROWS> sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int w_idx = blockIdx.x;
  if (w_idx >= a.blk_count) return;
  const int s_step = a.blk_start + w_idx;
  const int blk = (int)(((uint64_t)s_step * (uint32_t)a.perm_stride) % (uint32_t)a.nblk_total);
  const int base = blk * POS_PER_CTA;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (r0 >= r1) return;
  if (base >= n) {
    if constexpr (!USE_THRESH) {
      if (t < 2) {
        const int loc = t * 8 + g;
        for (int r = r0; r < r1; ++r) {
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
#pragma unroll
          for (int j = 0; j < TILES; ++j) ck[j * 16 + loc] = 0;
        }
      }
    }
    return;
  }

  auto stage = [&](int rc, int st) {
    const int nr = min(ROWS, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += THREADS) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += THREADS) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) {
      sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
      if constexpr (USE_THRESH) sm.thresh[st][tid] = __ldg(a.g_thresh + rc + tid);
    }
  };
  stage(r0, 0);
  pa::cp_commit();

  uint4 k0[TILES], k1[TILES];
  uint32_t sa[TILES];
  const int warp_base = base + warp * (TILES * 16);
#pragma unroll
  for (int j = 0; j < TILES; ++j) {
    const int i0 = warp_base + j * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p0 * 64) + t);
      s0 = __ldg(a.ksc + p0);
    }
    if (p1 < n) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p1 * 64) + t);
      s1 = __ldg(a.ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }

  const int p_lane_base = warp_base + (t == 0 ? g : (8 + g));

  for (int rc = r0, it = 0; rc < r1; rc += ROWS, ++it) {
    const int st = it & 1, nr = min(ROWS, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + ROWS < r1) stage(rc + ROWS, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      if (base >= len) {
        if constexpr (!USE_THRESH) {
          if (t < 2) {
            const int r = rc + rr;
            uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
            const int loc = t * 8 + g;
#pragma unroll
            for (int j = 0; j < TILES; ++j) ck[j * 16 + loc] = 0;
          }
        }
        continue;
      }

      float acc0[TILES], acc1[TILES];
      eval_row_v2<ROWS>(sm, st, rr, g, t, k0, k1, sa, acc0, acc1);

      const uint64_t thr64 = USE_THRESH ? sm.thresh[st][rr] : 0ULL;
      const uint32_t thr_k = (uint32_t)(thr64 >> 32);
      const uint32_t thr_inv_id = (uint32_t)(thr64 & 0xffffffffu);
      uint32_t keep_k[TILES];
      uint32_t hit_mask = 0;
#pragma unroll
      for (int j = 0; j < TILES; ++j) {
        const float x_me = (t & 1) ? acc1[j] : acc0[j];
        const float x_nb = __shfl_xor_sync(0xffffffffu, (t & 1) ? acc0[j] : acc1[j], 1);
        float sum = __fadd_rn(x_me, x_nb);
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
        const int p_mine = p_lane_base + j * 16;
        const uint32_t k_mine = (t < 2 && p_mine < len) ? key_from_bf16(attn::f2bf(sum)) : 0u;
        keep_k[j] = k_mine;
        if constexpr (USE_THRESH) {
          if (k_mine > thr_k || (k_mine != 0u && k_mine == thr_k && (uint32_t)(~p_mine) > thr_inv_id))
            hit_mask |= (1u << j);
        }
      }

      if constexpr (!USE_THRESH) {
        if (t < 2) {
          const int r = rc + rr;
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
          int* ci = a.cand_idx + (size_t)r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
          const int loc = t * 8 + g;
#pragma unroll
          for (int j = 0; j < TILES; ++j) {
            ck[j * 16 + loc] = (uint16_t)keep_k[j];
            ci[j * 16 + loc] = p_lane_base + j * 16;
          }
        }
      } else if (__any_sync(0xffffffffu, hit_mask != 0)) {
        const uint32_t m0 = __ballot_sync(0xffffffffu, (hit_mask & 1u) != 0);
        const uint32_t m1 = __ballot_sync(0xffffffffu, (hit_mask & 2u) != 0);
        const uint32_t m2 = __ballot_sync(0xffffffffu, (hit_mask & 4u) != 0);
        const uint32_t m3 = __ballot_sync(0xffffffffu, (hit_mask & 8u) != 0);
        const uint32_t c0 = __popc(m0), c1 = __popc(m1), c2 = __popc(m2), c3 = __popc(m3);
        const uint32_t w_tot = c0 + c1 + c2 + c3;
        const int r = rc + rr;
        uint32_t w_base = 0;
        if (lane == 0) w_base = atomicAdd(&a.cand_cnt[r], w_tot);
        w_base = __shfl_sync(0xffffffffu, w_base, 0);
        if (w_base + w_tot > (uint32_t)a.cand_cap) {
          if (lane == 0) a.overflow[r] = 1u;
        } else {
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap;
          int* ci = a.cand_idx + (size_t)r * a.cand_cap;
          const uint32_t lmask = (1u << lane) - 1u;
          if (hit_mask & 1u) {
            const uint32_t o = w_base + __popc(m0 & lmask);
            __stcs(ck + o, (uint16_t)keep_k[0]);
            __stcs(ci + o, p_lane_base);
          }
          if (hit_mask & 2u) {
            const uint32_t o = w_base + c0 + __popc(m1 & lmask);
            __stcs(ck + o, (uint16_t)keep_k[1]);
            __stcs(ci + o, p_lane_base + 16);
          }
          if (hit_mask & 4u) {
            const uint32_t o = w_base + c0 + c1 + __popc(m2 & lmask);
            __stcs(ck + o, (uint16_t)keep_k[2]);
            __stcs(ci + o, p_lane_base + 32);
          }
          if (hit_mask & 8u) {
            const uint32_t o = w_base + c0 + c1 + c2 + __popc(m3 & lmask);
            __stcs(ck + o, (uint16_t)keep_k[3]);
            __stcs(ci + o, p_lane_base + 48);
          }
        }
      }
    }
  }
}

template <bool FINAL>
__global__ void __launch_bounds__(256) k_deepselect_compact_v2(
    uint16_t* cand_key, int* cand_idx, uint32_t* cand_cnt, int cand_cap,
    uint64_t* g_thresh, const uint32_t* overflow, int* out_pos, uint16_t* out_key) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (overflow[r]) return;
  const uint32_t n = cand_cnt[r];
  uint16_t* ck = cand_key + (size_t)r * cand_cap;
  int* ci = cand_idx + (size_t)r * cand_cap;
  const uint32_t* ck2 = reinterpret_cast<const uint32_t*>(ck);
  const uint32_t n2 = n >> 1;

  __shared__ uint32_t h[256], wtmp[16], s_info[6];
  __shared__ uint16_t sk[kDSKMax];
  __shared__ int si[kDSKMax];

  h[tid] = 0;
  __syncthreads();
  for (uint32_t i = tid; i < n2; i += 256) {
    const uint32_t pk = ck2[i];
    const uint32_t v0 = pk & 0xffffu, v1 = pk >> 16;
    if (v0) atomicAdd(&h[v0 >> 8], 1u);
    if (v1) atomicAdd(&h[v1 >> 8], 1u);
  }
  if ((n & 1u) && tid == 0) {
    const uint32_t v = ck[n - 1];
    if (v) atomicAdd(&h[v >> 8], 1u);
  }
  __syncthreads();
  uint32_t c_hi = h[255 - tid], tot_hi;
  uint32_t pre_hi = ds_scan256_excl(c_hi, wtmp, &tot_hi);
  const uint32_t K = min((uint32_t)kDSKMax, tot_hi);
  if (K == 0) {
    if constexpr (!FINAL) {
      if (tid == 0) { cand_cnt[r] = 0; g_thresh[r] = 0ULL; }
    } else {
      int* op = out_pos + (size_t)r * kDSKMax;
      uint16_t* ok = out_key + (size_t)r * kDSKMax;
      for (int i = tid; i < kDSKMax; i += 256) { op[i] = -1; ok[i] = 0; }
    }
    return;
  }

  if (tot_hi <= (uint32_t)kDSKMax) {
    if (tid == 0) s_info[0] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += 256) {
      uint32_t v = ck[i];
      if (v) {
        uint32_t o = atomicAdd(&s_info[0], 1u);
        if (o < kDSKMax) { sk[o] = (uint16_t)v; si[o] = ci[i]; }
      }
    }
    __syncthreads();
    if constexpr (!FINAL) {
      for (uint32_t i = tid; i < K; i += 256) { ck[i] = sk[i]; ci[i] = si[i]; }
      if (tid == 0) {
        cand_cnt[r] = K;
        if (K < (uint32_t)kDSKMax) {
          g_thresh[r] = 0ULL;
        } else {
          uint64_t mn = ~0ULL;
          for (int i = 0; i < kDSKMax; ++i) {
            uint64_t sc = ((uint64_t)sk[i] << 32) | (uint32_t)(~si[i]);
            if (sc < mn) mn = sc;
          }
          g_thresh[r] = mn;
        }
      }
      return;
    }
  } else {
    if (pre_hi < K && K <= pre_hi + c_hi) { s_info[0] = 255 - tid; s_info[1] = pre_hi; }
    __syncthreads();
    const uint32_t b_hi = s_info[0], above_hi = s_info[1];

    h[tid] = 0;
    __syncthreads();
    for (uint32_t i = tid; i < n2; i += 256) {
      const uint32_t pk = ck2[i];
      const uint32_t v0 = pk & 0xffffu, v1 = pk >> 16;
      if (v0 && (v0 >> 8) == b_hi) atomicAdd(&h[v0 & 255u], 1u);
      if (v1 && (v1 >> 8) == b_hi) atomicAdd(&h[v1 & 255u], 1u);
    }
    if ((n & 1u) && tid == 0) {
      const uint32_t v = ck[n - 1];
      if (v && (v >> 8) == b_hi) atomicAdd(&h[v & 255u], 1u);
    }
    __syncthreads();
    uint32_t c_lo = h[255 - tid], tot_lo;
    uint32_t pre_lo = ds_scan256_excl(c_lo, wtmp, &tot_lo);
    if (above_hi + pre_lo < K && K <= above_hi + pre_lo + c_lo) {
      s_info[2] = (b_hi << 8) | (255 - tid);
      s_info[3] = K - (above_hi + pre_lo);
      s_info[4] = c_lo;
    }
    __syncthreads();
    const uint32_t theta = s_info[2], need = s_info[3], n_ties = s_info[4];
    uint32_t idx_thresh = 0x7fffffffu;

    if (n_ties > need) {
      uint32_t prefix = 0, rem = need;
      for (int sh = 16; sh >= 0; sh -= 8) {
        h[tid] = 0;
        __syncthreads();
        const uint32_t mask = (sh == 16) ? 0u : ~((1u << (sh + 8)) - 1u);
        for (uint32_t i = tid; i < n; i += 256) {
          if (ck[i] == theta) {
            uint32_t id = (uint32_t)ci[i];
            if ((id & mask) == prefix) atomicAdd(&h[(id >> sh) & 255u], 1u);
          }
        }
        __syncthreads();
        uint32_t c_id = h[tid], tot_id;
        uint32_t pre_id = ds_scan256_excl(c_id, wtmp, &tot_id);
        if (pre_id < rem && rem <= pre_id + c_id) {
          s_info[5] = tid;
          s_info[0] = pre_id;
        }
        __syncthreads();
        prefix |= (s_info[5] << sh);
        rem -= s_info[0];
      }
      idx_thresh = prefix;
    } else {
      if (tid == 0) s_info[5] = 0u;
      __syncthreads();
      uint32_t mx = 0u;
      for (uint32_t i = tid; i < n; i += 256)
        if (ck[i] == theta) mx = max(mx, (uint32_t)ci[i]);
      atomicMax(&s_info[5], mx);
      __syncthreads();
      idx_thresh = s_info[5];
    }

    if (tid == 0) s_info[0] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n2; i += 256) {
      const uint32_t pk = ck2[i];
      const uint32_t v0 = pk & 0xffffu, v1 = pk >> 16;
      if (v0 >= theta) {
        const int id0 = ci[2 * i];
        if (v0 > theta || (uint32_t)id0 <= idx_thresh) {
          const uint32_t o = atomicAdd(&s_info[0], 1u);
          if (o < kDSKMax) { sk[o] = (uint16_t)v0; si[o] = id0; }
        }
      }
      if (v1 >= theta) {
        const int id1 = ci[2 * i + 1];
        if (v1 > theta || (uint32_t)id1 <= idx_thresh) {
          const uint32_t o = atomicAdd(&s_info[0], 1u);
          if (o < kDSKMax) { sk[o] = (uint16_t)v1; si[o] = id1; }
        }
      }
    }
    if ((n & 1u) && tid == 0) {
      const uint32_t v = ck[n - 1];
      if (v >= theta) {
        const int id = ci[n - 1];
        if (v > theta || (uint32_t)id <= idx_thresh) {
          const uint32_t o = atomicAdd(&s_info[0], 1u);
          if (o < kDSKMax) { sk[o] = (uint16_t)v; si[o] = id; }
        }
      }
    }
    __syncthreads();

    if constexpr (!FINAL) {
      for (uint32_t i = tid; i < K; i += 256) { ck[i] = sk[i]; ci[i] = si[i]; }
      if (tid == 0) {
        cand_cnt[r] = K;
        g_thresh[r] = ((uint64_t)theta << 32) | (uint32_t)(~idx_thresh);
      }
      return;
    }
  }

  if constexpr (FINAL) {
    for (uint32_t i = K + tid; i < kDSKMax; i += 256) { si[i] = 0x7fffffff; sk[i] = 0; }
    __syncthreads();
    // Sizes 2..64 are 100% intra-warp (each warp exclusively touches [64*w .. 64*w+63]).
    for (int size = 2; size <= kDSKMax; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        const int pos = 2 * tid - (tid & (stride - 1));
        const int partner = pos ^ stride;
        const bool asc = ((pos & size) == 0);
        const int a_id = si[pos], b_id = si[partner];
        if ((a_id > b_id) == asc) {
          si[pos] = b_id;
          si[partner] = a_id;
          uint16_t tk = sk[pos];
          sk[pos] = sk[partner];
          sk[partner] = tk;
        }
        if (stride >= 64) __syncthreads();
        else __syncwarp();
      }
      if (size >= 64 && size < kDSKMax) __syncthreads();
    }
    __syncthreads();
    int* op = out_pos + (size_t)r * kDSKMax;
    uint16_t* ok = out_key + (size_t)r * kDSKMax;
    for (int i = tid; i < kDSKMax; i += 256) {
      if (i < (int)K) { op[i] = si[i]; ok[i] = sk[i]; }
      else { op[i] = -1; ok[i] = 0; }
    }
  }
}


// ---- V3 FP4 Indexer (env-gated DSGB10_PF_IDX_V2=3, 100% bit-exact) ---------------------------------
// Upgrades over V2=1:
//   1) 2-pair ping-pong OMMA/ALU schedule inside eval_row_v3: overlaps Pair A (tiles 0,1) F2FP+ReLU+
//      HMUL2+FADD epilogue with Pair B (tiles 2,3) OMMAs, and Pair B epilogue with next nt Pair A
//      OMMAs -> eliminates inter-nt Tensor Core idle bubbles & OMMA->OMMA RAW stalls.
//   2) PRMT (__byte_perm) replaces IMAD.U32 for (u01 << 16) and LOP3+LEA.HI for wpk packing, removing
//      multiplier-pipe contention; branchless key_from_bf16_v3 saves 3 insns/tile.
//   3) Overlapped row epilogue: flushes row rr-1's reduction + STG (or DeepSelect threshold filter)
//      while row rr's nt=0 OMMAs are already in flight on Tensor Cores!
//   4) Exact FP32 threshold pre-filter (thr_lo_from_key) in DeepSelect V3: >80% of warps in Wave 2
//      skip f2bf/key_from_bf16/ballot/atomicAdd completely (100% bit-exact IEEE-754 monotonic bound).
//   5) SM-aligned 3-wave schedule ({8, 64, 256} -> Wave 2 = 192 CTAs = exact 2.00 full waves on 48 SMs),
//      ds_chunk=1024 (4 exact chunks at batch=128 vs 5 uneven chunks), and MaxShared carveout.
__device__ __forceinline__ uint32_t key_from_bf16_v3(uint32_t b) {
  const int32_t s = (int32_t)(b << 16) >> 31;
  return (b ^ ((uint32_t)(s & 0x7fff) | 0x8000u)) & 0xffffu;
}

__device__ __forceinline__ float thr_lo_from_key(uint32_t thr_k) {
  if (thr_k <= 0x0080u || thr_k >= 0xFF80u) return -__int_as_float(0x7f800000);
  const uint32_t k_lo = thr_k - 1u;
  const uint32_t b_lo = (k_lo & 0x8000u) ? (k_lo & 0x7fffu) : (~k_lo & 0xffffu);
  return __uint_as_float(b_lo << 16);
}

__device__ __forceinline__ void accum_pair_v3(const float (&d0)[4], const float (&d1)[4], uint32_t wpk,
                                              float& a0_0, float& a1_0, float& a0_1, float& a1_1) {
  const uint32_t u01_0 = relu_mul_bf16x2(bf16x2_rn(d0[0], d0[1]), wpk);
  const uint32_t u23_0 = relu_mul_bf16x2(bf16x2_rn(d0[2], d0[3]), wpk);
  const uint32_t u01_1 = relu_mul_bf16x2(bf16x2_rn(d1[0], d1[1]), wpk);
  const uint32_t u23_1 = relu_mul_bf16x2(bf16x2_rn(d1[2], d1[3]), wpk);
  a0_0 = __fadd_rn(a0_0, __uint_as_float(__byte_perm(u01_0, 0u, 0x1044u)));
  a0_0 = __fadd_rn(a0_0, __uint_as_float(u01_0 & 0xffff0000u));
  a1_0 = __fadd_rn(a1_0, __uint_as_float(__byte_perm(u23_0, 0u, 0x1044u)));
  a1_0 = __fadd_rn(a1_0, __uint_as_float(u23_0 & 0xffff0000u));
  a0_1 = __fadd_rn(a0_1, __uint_as_float(__byte_perm(u01_1, 0u, 0x1044u)));
  a0_1 = __fadd_rn(a0_1, __uint_as_float(u01_1 & 0xffff0000u));
  a1_1 = __fadd_rn(a1_1, __uint_as_float(__byte_perm(u23_1, 0u, 0x1044u)));
  a1_1 = __fadd_rn(a1_1, __uint_as_float(u23_1 & 0xffff0000u));
}

// Ping-pong FP4 evaluation of 4 tiles (64 positions) for row `rr`, optionally running `flush_prev()`
// overlapped right after launching nt=0's first 6 OMMAs so Tensor Cores stay 100% saturated across rows.
template <int ROWS, typename FlushFn>
__device__ __forceinline__ void eval_row_v3(const SSmemV2<ROWS>& sm, int st, int rr, int g, int t,
                                            const uint4 (&k0)[4], const uint4 (&k1)[4], const uint32_t (&sa)[4],
                                            float (&acc0)[4], float (&acc1)[4], FlushFn&& flush_prev) {
  const uint8_t* qp = &sm.q[st][rr][g][16 * t];
  const uint32_t* scp = &sm.sc[st][rr][g];
  const float* wp = &sm.w[st][rr][2 * t];
  uint4 qv = *reinterpret_cast<const uint4*>(qp);
  uint32_t qs = *scp;
  const float2 ww0 = *reinterpret_cast<const float2*>(wp);
  uint32_t wpk = __byte_perm(__float_as_uint(ww0.x), __float_as_uint(ww0.y), 0x7632u);

  float da0[4] = {0.f, 0.f, 0.f, 0.f}, da1[4] = {0.f, 0.f, 0.f, 0.f};
  float db0[4] = {0.f, 0.f, 0.f, 0.f}, db1[4] = {0.f, 0.f, 0.f, 0.f};
  // Launch nt=0 Pair A (k_lo + k_hi) and Pair B (k_lo) immediately!
  mma_fp4_bid<0>(da0, k0[0].x, k1[0].x, k0[0].y, k1[0].y, qv.x, qv.y, sa[0], qs);
  mma_fp4_bid<0>(da1, k0[1].x, k1[1].x, k0[1].y, k1[1].y, qv.x, qv.y, sa[1], qs);
  mma_fp4_bid<0>(db0, k0[2].x, k1[2].x, k0[2].y, k1[2].y, qv.x, qv.y, sa[2], qs);
  mma_fp4_bid<0>(db1, k0[3].x, k1[3].x, k0[3].y, k1[3].y, qv.x, qv.y, sa[3], qs);
  mma_fp4_bid<2>(da0, k0[0].z, k1[0].z, k0[0].w, k1[0].w, qv.z, qv.w, sa[0], qs);
  mma_fp4_bid<2>(da1, k0[1].z, k1[1].z, k0[1].w, k1[1].w, qv.z, qv.w, sa[1], qs);

  // Overlap previous row's epilogue with those 6 in-flight OMMAs!
  flush_prev();

#pragma unroll
  for (int j = 0; j < 4; ++j) acc0[j] = acc1[j] = 0.f;

#pragma unroll 1
  for (int nt = 0; nt < 3; ++nt) {
    // Issue Pair B k_hi while Pair A epilogue runs
    mma_fp4_bid<2>(db0, k0[2].z, k1[2].z, k0[2].w, k1[2].w, qv.z, qv.w, sa[2], qs);
    mma_fp4_bid<2>(db1, k0[3].z, k1[3].z, k0[3].w, k1[3].w, qv.z, qv.w, sa[3], qs);
    accum_pair_v3(da0, da1, wpk, acc0[0], acc1[0], acc0[1], acc1[1]);

    qp += 8 * 64;
    scp += 8;
    wp += 8;
    qv = *reinterpret_cast<const uint4*>(qp);
    qs = *scp;
    const float2 wwn = *reinterpret_cast<const float2*>(wp);
    const uint32_t wpk_next = __byte_perm(__float_as_uint(wwn.x), __float_as_uint(wwn.y), 0x7632u);
    da0[0] = da0[1] = da0[2] = da0[3] = 0.f;
    da1[0] = da1[1] = da1[2] = da1[3] = 0.f;
    mma_fp4_bid<0>(da0, k0[0].x, k1[0].x, k0[0].y, k1[0].y, qv.x, qv.y, sa[0], qs);
    mma_fp4_bid<0>(da1, k0[1].x, k1[1].x, k0[1].y, k1[1].y, qv.x, qv.y, sa[1], qs);

    // Run Pair B epilogue overlapped with next nt Pair A k_lo
    accum_pair_v3(db0, db1, wpk, acc0[2], acc1[2], acc0[3], acc1[3]);

    db0[0] = db0[1] = db0[2] = db0[3] = 0.f;
    db1[0] = db1[1] = db1[2] = db1[3] = 0.f;
    mma_fp4_bid<0>(db0, k0[2].x, k1[2].x, k0[2].y, k1[2].y, qv.x, qv.y, sa[2], qs);
    mma_fp4_bid<0>(db1, k0[3].x, k1[3].x, k0[3].y, k1[3].y, qv.x, qv.y, sa[3], qs);
    mma_fp4_bid<2>(da0, k0[0].z, k1[0].z, k0[0].w, k1[0].w, qv.z, qv.w, sa[0], qs);
    mma_fp4_bid<2>(da1, k0[1].z, k1[1].z, k0[1].w, k1[1].w, qv.z, qv.w, sa[1], qs);
    wpk = wpk_next;
  }
  // Final nt=3 Pair B k_hi + Pair A/B epilogues
  mma_fp4_bid<2>(db0, k0[2].z, k1[2].z, k0[2].w, k1[2].w, qv.z, qv.w, sa[2], qs);
  mma_fp4_bid<2>(db1, k0[3].z, k1[3].z, k0[3].w, k1[3].w, qv.z, qv.w, sa[3], qs);
  accum_pair_v3(da0, da1, wpk, acc0[0], acc1[0], acc0[1], acc1[1]);
  accum_pair_v3(db0, db1, wpk, acc0[2], acc1[2], acc0[3], acc1[3]);
}

template <bool POOL>
__global__ void __launch_bounds__(256, 2) score_p_kernel_v3(SArgs a) {
  constexpr int ROWS = 8, THREADS = 256, TILES = 4, POS_PER_CTA = 512;
  __shared__ __align__(16) SSmemV2<ROWS> sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int base = blockIdx.x * POS_PER_CTA;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (base >= n || r0 >= r1) return;

  auto stage = [&](int rc, int st) {
    const int nr = min(ROWS, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += THREADS) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += THREADS) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
  };
  stage(r0, 0);
  pa::cp_commit();

  uint4 k0[TILES], k1[TILES];
  uint32_t sa[TILES];
  const int warp_base = base + warp * (TILES * 16);
#pragma unroll
  for (int j = 0; j < TILES; ++j) {
    const int i0 = warp_base + j * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p0 * 64) + t);
      s0 = __ldg(a.ksc + p0);
    }
    if (p1 < n) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p1 * 64) + t);
      s1 = __ldg(a.ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }

  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;
  const bool warp_in_stride = warp_base < a.keys_stride;

  float p_acc0[TILES], p_acc1[TILES];
  int p_r = 0, p_len = 0;
  bool has_prev = false;

  auto flush_row = [&]() {
    if (!has_prev) return;
    has_prev = false;
    uint32_t wd = 0;
    const int pin = POOL ? (p_len > 0 ? (p_len - 1) >> 3 : -1) : -1;
#pragma unroll
    for (int j = 0; j < TILES; ++j) {
      const int i0 = warp_base + j * 16;
      const float x_me = (t & 1) ? p_acc1[j] : p_acc0[j];
      const float x_nb = __shfl_xor_sync(0xffffffffu, (t & 1) ? p_acc0[j] : p_acc1[j], 1);
      float sum = __fadd_rn(x_me, x_nb);
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
      uint32_t kvj;
      if constexpr (POOL) {
        const float a0 = __shfl_sync(0xffffffffu, sum, (g << 2) | 0);
        const float a1 = __shfl_sync(0xffffffffu, sum, (g << 2) | 1);
        uint32_t key0 = i0 + g < p_len ? key_from_bf16_v3(attn::f2bf(a0)) : 0u;
        uint32_t key1 = i0 + 8 + g < p_len ? key_from_bf16_v3(attn::f2bf(a1)) : 0u;
        kvj = t == 0 ? key0 : key1;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          key0 = max(key0, __shfl_xor_sync(0xffffffffu, key0, o));
          key1 = max(key1, __shfl_xor_sync(0xffffffffu, key1, o));
        }
        if (warp_in_stride && lane == 0) {
          const int b = i0 >> 3;
          if (b + 1 < a.bkeys_stride) {
            uint16_t* brow = a.bkeys + (size_t)p_r * a.bkeys_stride;
            brow[b] = b == pin ? 0xFFFF : (uint16_t)key0;
            brow[b + 1] = b + 1 == pin ? 0xFFFF : (uint16_t)key1;
          }
        }
      } else {
        const int p_mine = (t == 0) ? (i0 + g) : (i0 + 8 + g);
        kvj = (t < 2 && p_mine < p_len) ? key_from_bf16_v3(attn::f2bf(sum)) : 0u;
      }
      const uint32_t lo = __shfl_sync(0xffffffffu, kvj, src_lo);
      const uint32_t hi = __shfl_sync(0xffffffffu, kvj, src_hi);
      if ((lane >> 3) == j) wd = lo | (hi << 16);
    }
    if (warp_in_stride)
      reinterpret_cast<uint32_t*>(a.keys + (size_t)p_r * a.keys_stride + warp_base)[lane] = wd;
  };

  for (int rc = r0, it = 0; rc < r1; rc += ROWS, ++it) {
    const int st = it & 1, nr = min(ROWS, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + ROWS < r1) stage(rc + ROWS, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      const int r = rc + rr;
      if (base < len) {
        float acc0[TILES], acc1[TILES];
        if constexpr (!POOL) {
          eval_row_v3<ROWS>(sm, st, rr, g, t, k0, k1, sa, acc0, acc1, flush_row);
          #pragma unroll
          for (int j = 0; j < TILES; ++j) { p_acc0[j] = acc0[j]; p_acc1[j] = acc1[j]; }
          p_r = r;
          p_len = len;
          has_prev = true;
        } else {
          eval_row_v3<ROWS>(sm, st, rr, g, t, k0, k1, sa, acc0, acc1, []() {});
          #pragma unroll
          for (int j = 0; j < TILES; ++j) { p_acc0[j] = acc0[j]; p_acc1[j] = acc1[j]; }
          p_r = r;
          p_len = len;
          has_prev = true;
          flush_row();
        }
      } else {
        flush_row();
        if (warp_in_stride) {
          reinterpret_cast<uint32_t*>(a.keys + (size_t)r * a.keys_stride + warp_base)[lane] = 0u;
          if constexpr (POOL) {
            if (lane == 0) {
              const int pin = len > 0 ? (len - 1) >> 3 : -1;
              uint16_t* brow = a.bkeys + (size_t)r * a.bkeys_stride;
#pragma unroll
              for (int j = 0; j < TILES; ++j) {
                const int b = (warp_base + j * 16) >> 3;
                if (b + 1 < a.bkeys_stride) {
                  brow[b] = b == pin ? 0xFFFF : 0;
                  brow[b + 1] = b + 1 == pin ? 0xFFFF : 0;
                }
              }
            }
          }
        }
      }
    }
  }
  flush_row();
}

template <bool USE_THRESH>
__global__ void __launch_bounds__(256, 2) k_score_deepselect_wave_v3(FusedDSArgs a) {
  constexpr int ROWS = 8, THREADS = 256, TILES = 4, POS_PER_CTA = 512;
  __shared__ __align__(16) SSmemV2<ROWS> sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int w_idx = blockIdx.x;
  if (w_idx >= a.blk_count) return;
  const int s_step = a.blk_start + w_idx;
  const int blk = (int)(((uint64_t)s_step * (uint32_t)a.perm_stride) % (uint32_t)a.nblk_total);
  const int base = blk * POS_PER_CTA;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (r0 >= r1) return;
  if (base >= n) {
    if constexpr (!USE_THRESH) {
      if (t < 2) {
        const int loc = t * 8 + g;
        for (int r = r0; r < r1; ++r) {
          uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
#pragma unroll
          for (int j = 0; j < TILES; ++j) ck[j * 16 + loc] = 0;
        }
      }
    }
    return;
  }

  auto stage = [&](int rc, int st) {
    const int nr = min(ROWS, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += THREADS) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += THREADS) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) {
      sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
      if constexpr (USE_THRESH) sm.thresh[st][tid] = __ldg(a.g_thresh + rc + tid);
    }
  };
  stage(r0, 0);
  pa::cp_commit();

  uint4 k0[TILES], k1[TILES];
  uint32_t sa[TILES];
  const int warp_base = base + warp * (TILES * 16);
#pragma unroll
  for (int j = 0; j < TILES; ++j) {
    const int i0 = warp_base + j * 16, p0 = i0 + g, p1 = i0 + 8 + g;
    k0[j] = k1[j] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (p0 < n) {
      k0[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p0 * 64) + t);
      s0 = __ldg(a.ksc + p0);
    }
    if (p1 < n) {
      k1[j] = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)p1 * 64) + t);
      s1 = __ldg(a.ksc + p1);
    }
    sa[j] = (t & 1) ? s1 : s0;
  }

  const int p_lane_base = warp_base + (t == 0 ? g : (8 + g));

  float p_acc0[TILES], p_acc1[TILES];
  int p_r = 0, p_len = 0;
  uint64_t p_thr64 = 0ULL;
  bool has_prev = false;

  auto flush_ds_row = [&]() {
    if (!has_prev) return;
    has_prev = false;
    float sum[TILES];
#pragma unroll
    for (int j = 0; j < TILES; ++j) {
      const float x_me = (t & 1) ? p_acc1[j] : p_acc0[j];
      const float x_nb = __shfl_xor_sync(0xffffffffu, (t & 1) ? p_acc0[j] : p_acc1[j], 1);
      float sv = __fadd_rn(x_me, x_nb);
      sum[j] = __fadd_rn(sv, __shfl_xor_sync(0xffffffffu, sv, 2));
    }
    if constexpr (!USE_THRESH) {
      if (t < 2) {
        uint16_t* ck = a.cand_key + (size_t)p_r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
        int* ci = a.cand_idx + (size_t)p_r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
        const int loc = t * 8 + g;
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
          const int p_mine = p_lane_base + j * 16;
          ck[j * 16 + loc] = (uint16_t)(p_mine < p_len ? key_from_bf16_v3(attn::f2bf(sum[j])) : 0u);
          ci[j * 16 + loc] = p_mine;
        }
      }
    } else {
      const uint32_t thr_k = (uint32_t)(p_thr64 >> 32);
      const float thr_lo = thr_lo_from_key(thr_k);
      uint32_t pass_mask = 0;
      if (t < 2) {
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
          if (p_lane_base + j * 16 < p_len && !(sum[j] < thr_lo)) pass_mask |= (1u << j);
        }
      }
      // Fast reject: >80% of warps in Wave 2 exit right here with ZERO f2bf/key_from_bf16/ballot/atomics!
      if (__any_sync(0xffffffffu, pass_mask != 0)) {
        const uint32_t thr_inv_id = (uint32_t)(p_thr64 & 0xffffffffu);
        uint32_t keep_k[TILES];
        uint32_t hit_mask = 0;
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
          keep_k[j] = 0u;
          if (pass_mask & (1u << j)) {
            const int p_mine = p_lane_base + j * 16;
            const uint32_t k_mine = key_from_bf16_v3(attn::f2bf(sum[j]));
            keep_k[j] = k_mine;
            if (k_mine > thr_k || (k_mine != 0u && k_mine == thr_k && (uint32_t)(~p_mine) > thr_inv_id))
              hit_mask |= (1u << j);
          }
        }
        if (__any_sync(0xffffffffu, hit_mask != 0)) {
          const uint32_t m0 = __ballot_sync(0xffffffffu, (hit_mask & 1u) != 0);
          const uint32_t m1 = __ballot_sync(0xffffffffu, (hit_mask & 2u) != 0);
          const uint32_t m2 = __ballot_sync(0xffffffffu, (hit_mask & 4u) != 0);
          const uint32_t m3 = __ballot_sync(0xffffffffu, (hit_mask & 8u) != 0);
          const uint32_t c0 = __popc(m0), c1 = __popc(m1), c2 = __popc(m2), c3 = __popc(m3);
          const uint32_t w_tot = c0 + c1 + c2 + c3;
          uint32_t w_base = 0;
          if (lane == 0) w_base = atomicAdd(&a.cand_cnt[p_r], w_tot);
          w_base = __shfl_sync(0xffffffffu, w_base, 0);
          if (w_base + w_tot > (uint32_t)a.cand_cap) {
            if (lane == 0) a.overflow[p_r] = 1u;
          } else {
            uint16_t* ck = a.cand_key + (size_t)p_r * a.cand_cap;
            int* ci = a.cand_idx + (size_t)p_r * a.cand_cap;
            const uint32_t lmask = (1u << lane) - 1u;
            if (hit_mask & 1u) {
              const uint32_t o = w_base + __popc(m0 & lmask);
              __stcs(ck + o, (uint16_t)keep_k[0]);
              __stcs(ci + o, p_lane_base);
            }
            if (hit_mask & 2u) {
              const uint32_t o = w_base + c0 + __popc(m1 & lmask);
              __stcs(ck + o, (uint16_t)keep_k[1]);
              __stcs(ci + o, p_lane_base + 16);
            }
            if (hit_mask & 4u) {
              const uint32_t o = w_base + c0 + c1 + __popc(m2 & lmask);
              __stcs(ck + o, (uint16_t)keep_k[2]);
              __stcs(ci + o, p_lane_base + 32);
            }
            if (hit_mask & 8u) {
              const uint32_t o = w_base + c0 + c1 + c2 + __popc(m3 & lmask);
              __stcs(ck + o, (uint16_t)keep_k[3]);
              __stcs(ci + o, p_lane_base + 48);
            }
          }
        }
      }
    }
  };

  for (int rc = r0, it = 0; rc < r1; rc += ROWS, ++it) {
    const int st = it & 1, nr = min(ROWS, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + ROWS < r1) stage(rc + ROWS, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      const int r = rc + rr;
      if (base >= len) {
        flush_ds_row();
        if constexpr (!USE_THRESH) {
          if (t < 2) {
            uint16_t* ck = a.cand_key + (size_t)r * a.cand_cap + w_idx * POS_PER_CTA + warp * (TILES * 16);
            const int loc = t * 8 + g;
#pragma unroll
            for (int j = 0; j < TILES; ++j) ck[j * 16 + loc] = 0;
          }
        }
        continue;
      }

      float acc0[TILES], acc1[TILES];
      eval_row_v3<ROWS>(sm, st, rr, g, t, k0, k1, sa, acc0, acc1, flush_ds_row);
#pragma unroll
      for (int j = 0; j < TILES; ++j) { p_acc0[j] = acc0[j]; p_acc1[j] = acc1[j]; }
      p_r = r;
      p_len = len;
      if constexpr (USE_THRESH) p_thr64 = sm.thresh[st][rr];
      has_prev = true;
    }
  }
  flush_ds_row();
}

void set_max_smem_carveout_v3() {
  static const bool done = [] {
    cudaFuncSetAttribute(score_p_kernel_v3<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(score_p_kernel_v3<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_score_deepselect_wave_v3<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(k_score_deepselect_wave_v3<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    return true;
  }();
  (void)done;
}

int pf_idx_v2_mode() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_IDX_V2");
    v = (e && *e) ? std::atoi(e) : 0;
    if (v < 0 || v > 3) v = 0;
  }
  return v;
}

int pf_deepselect_mode() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_DEEPSELECT");
    v = (e && *e) ? std::atoi(e) : 1;
    if (v < 0 || v > 2) v = 1;
  }
  return v;
}

}  // namespace

void index_score_p(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n,
                   uint16_t* keys, int keys_stride, uint16_t* bkeys, int bkeys_stride, cudaStream_t s) {
  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  if (rows <= 0 || max_n <= 0) return;
  const int v2 = (rows >= 128) ? pf_idx_v2_mode() : 0;
  if (v2 > 0) {
    const int nblk_check = (max_n + kSPos - 1) / kSPos;
    if (keys_stride < nblk_check * kSPos || (bkeys && bkeys_stride < nblk_check * kSPos / 8))
      die("index_score_p: strides %d/%d for %d positions", keys_stride, bkeys_stride, max_n);
    if (v2 == 3) {
      set_max_smem_carveout_v3();
      constexpr int R = 8, POS = 512;
      const int nblk = (max_n + POS - 1) / POS;
      const int rchunks = (rows + R - 1) / R;
      const int ysplit = (nblk >= 2 * nsm) ? 1 : std::min(rchunks, std::max(1, (4 * nsm + nblk - 1) / nblk));
      const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * R;
      SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
              keys, keys_stride, bkeys, bkeys_stride};
      dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);
      if (bkeys) score_p_kernel_v3<true><<<grid, 256, 0, s>>>(a);
      else score_p_kernel_v3<false><<<grid, 256, 0, s>>>(a);
    } else if (v2 == 1) {
      constexpr int W = 8, R = 8, POS = W * 4 * 16;
      const int nblk = (max_n + POS - 1) / POS;
      const int rchunks = (rows + R - 1) / R;
      const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));
      const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * R;
      SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
              keys, keys_stride, bkeys, bkeys_stride};
      dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);
      if (bkeys) score_p_kernel_v2<true, W, R><<<grid, W * 32, 0, s>>>(a);
      else score_p_kernel_v2<false, W, R><<<grid, W * 32, 0, s>>>(a);
    } else {
      constexpr int W = 4, R = 4, POS = W * 4 * 16;
      const int nblk = (max_n + POS - 1) / POS;
      const int rchunks = (rows + R - 1) / R;
      const int ysplit = std::min(rchunks, std::max(1, (12 * nsm + nblk - 1) / nblk));
      const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * R;
      SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
              keys, keys_stride, bkeys, bkeys_stride};
      dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);
      if (bkeys) score_p_kernel_v2<true, W, R><<<grid, W * 32, 0, s>>>(a);
      else score_p_kernel_v2<false, W, R><<<grid, W * 32, 0, s>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int nblk = (max_n + kSPos - 1) / kSPos;
  if (keys_stride < nblk * kSPos || (bkeys && bkeys_stride < nblk * kSPos / 8))
    die("index_score_p: strides %d/%d for %d positions", keys_stride, bkeys_stride, max_n);
  // enough CTAs for ~8 per SM: split the rows when the positions alone give too few
  const int rchunks = (rows + kSRows - 1) / kSRows;
  const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));
  const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * kSRows;
  SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
          keys, keys_stride, bkeys, bkeys_stride};
  dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);
  if (bkeys)
    score_p_kernel<true><<<grid, kSThreads, 0, s>>>(a);
  else
    score_p_kernel<false><<<grid, kSThreads, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void index_topk_p(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n, int batch,
                  uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key, uint16_t* bkeys,
                  int pool_k, int* pool_pos, uint16_t* pool_key, cudaStream_t s) {
  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  const int dsm = pf_deepselect_mode();
  const bool want_ds = !bkeys && kmax == kDSKMax && rows > 0 && dsm > 0 && (dsm == 2 ? max_n >= 4096 : max_n >= 98304);
  if (want_ds) {
    // Reuse caller's `keys` buffer (at least batch * keys_stride * 2 bytes, 0 extra VRAM!).
    // If all rows fit with cand_cap >= 5120, run in a single ik pass; otherwise chunk rows (still far fewer passes than stock).
    const size_t avail = (size_t)batch * (size_t)keys_stride * sizeof(uint16_t);
    auto a256 = [](size_t b) { return (b + 255u) & ~(size_t)255u; };
    const int kMinCap = 5120;
    auto cap_for = [&](int nr) -> int {
      const size_t mb = a256((size_t)nr * 8u) + a256((size_t)nr * 4u) + a256((size_t)nr * 4u) + 512u;
      if (avail <= mb) return 0;
      return std::min<int>(16384, (int)((avail - mb) / ((size_t)nr * 6u)) & ~255);
    };
    const int v2 = (rows >= 128) ? pf_idx_v2_mode() : 0;
    int ds_chunk = rows;
    int cand_cap = cap_for(ds_chunk);
    if (cand_cap < kMinCap) {
      // V3's {8,64,256} schedule peaks at <=4096 candidates -> 5376 gives 4 exact 1024-row chunks at batch=128!
      const size_t target_cap = (v2 == 3) ? 5376u : 6144u;
      int max_nr = avail > 1024u ? (int)((avail - 1024u) / (target_cap * 6u + 32u)) : 0;
      ds_chunk = std::min(rows, (max_nr / kSRows) * kSRows);
      cand_cap = ds_chunk > 0 ? cap_for(ds_chunk) : 0;
    }
    if (ds_chunk >= 128 && cand_cap >= kMinCap) {
      const int ds_pos = (v2 == 1 || v2 == 3) ? 512 : kSPos;
      const int ds_rows = (v2 == 2) ? 4 : kSRows;
      const int nblk = (max_n + ds_pos - 1) / ds_pos;
      const int pstride = ds_coprime(nblk);
      std::vector<int> cuts;
      if (v2 == 3) {
        set_max_smem_carveout_v3();
        // 8 blocks = 4096 initial positions (fits cap>=5120); 8x growth -> {8, 64, 256} at 256K (Wave 2 = 192 = 2x96 exact!).
        const int w0 = 8;
        if (nblk <= w0 + 2) {
          cuts.push_back(nblk);
        } else {
          int w = w0;
          while (w * 8 < nblk) {
            cuts.push_back(w);
            w *= 8;
          }
          if (w < nblk) cuts.push_back(w);
          cuts.push_back(nblk);
        }
      } else if (v2 > 0) {
        const int w0 = (3072 + ds_pos - 1) / ds_pos;  // 6 for 512, 12 for 256 -> 3072 initial candidates
        if (nblk <= w0 + 2) {
          cuts.push_back(nblk);
        } else {
          int w = w0;
          while (w * 8 < nblk) {
            cuts.push_back(w);
            w *= 6;
          }
          if (w < nblk) cuts.push_back(w);
          cuts.push_back(nblk);
        }
      } else {
        if (nblk <= 16) {
          cuts.push_back(nblk);
        } else {
          for (int w = 8; w < nblk; w *= 4) cuts.push_back(w);
          cuts.push_back(nblk);
        }
      }

      for (int r0 = 0; r0 < rows; r0 += ds_chunk) {
        const int nr = std::min(ds_chunk, rows - r0);
        const int cap = cap_for(nr);
        uint8_t* base = reinterpret_cast<uint8_t*>(keys);
        size_t off = 0;
        auto take = [&](size_t b) { uint8_t* r = base + off; off += a256(b); return r; };
        uint64_t* g_thresh = reinterpret_cast<uint64_t*>(take((size_t)nr * 8u));
        uint32_t* cand_cnt = reinterpret_cast<uint32_t*>(take((size_t)nr * 4u));
        uint32_t* overflow = reinterpret_cast<uint32_t*>(take((size_t)nr * 4u));
        uint16_t* cand_key = reinterpret_cast<uint16_t*>(take((size_t)nr * (size_t)cap * 2u));
        int* cand_idx = reinterpret_cast<int*>(take((size_t)nr * (size_t)cap * 4u));

        const uint8_t* qb = q.q + (size_t)r0 * kIdxHeads * 64;
        const uint32_t* qscb = q.sc + (size_t)r0 * kIdxHeads;
        const float* wb = q.w + (size_t)r0 * kIdxHeads;
        const int* posb = pos + r0;
        int* opb = out_pos + (size_t)r0 * kmax;
        uint16_t* okb = out_key + (size_t)r0 * kmax;

        k_ds_fill_u32<<<(nr + 255) / 256, 256, 0, s>>>(cand_cnt, nr, (uint32_t)(cuts[0] * ds_pos));
        CUDA_CHECK(cudaMemsetAsync(overflow, 0, (size_t)nr * 4u, s));

        int start = 0;
        for (size_t wi = 0; wi < cuts.size(); ++wi) {
          const int end = cuts[wi], cnt = end - start;
          if (cnt <= 0) continue;
          const int rchunks = (nr + ds_rows - 1) / ds_rows;
          int ysplit;
          if (v2 == 3) {
            // 2 CTAs/SM -> 2*nsm=96 CTAs/wave. Avoid oversplitting large waves (e.g. cnt=192 -> ysplit=1, exact 2.00 waves!).
            ysplit = (cnt >= 2 * nsm) ? 1 : std::min(rchunks, std::max(1, (2 * nsm + cnt - 1) / cnt));
          } else {
            const int target_ctas = (v2 == 2 ? 12 : 8) * nsm;
            ysplit = std::min(rchunks, std::max(1, (target_ctas + cnt - 1) / cnt));
          }
          const int rpc = (rchunks + ysplit - 1) / ysplit * ds_rows;
          FusedDSArgs a{qb, qscb, wb, posb, nr, ratio, rpc, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
                        nblk, start, cnt, pstride, g_thresh, cand_key, cand_idx, cand_cnt, cap, overflow};
          dim3 grid(cnt, (nr + rpc - 1) / rpc);
          if (v2 == 3) {
            if (wi == 0) k_score_deepselect_wave_v3<false><<<grid, 256, 0, s>>>(a);
            else k_score_deepselect_wave_v3<true><<<grid, 256, 0, s>>>(a);
            if (wi + 1 == cuts.size())
              k_deepselect_compact_v2<true><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
            else
              k_deepselect_compact_v2<false><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
          } else if (v2 == 1) {
            if (wi == 0) k_score_deepselect_wave_v2<false, 8, 8><<<grid, 256, 0, s>>>(a);
            else k_score_deepselect_wave_v2<true, 8, 8><<<grid, 256, 0, s>>>(a);
            if (wi + 1 == cuts.size())
              k_deepselect_compact_v2<true><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
            else
              k_deepselect_compact_v2<false><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
          } else if (v2 == 2) {
            if (wi == 0) k_score_deepselect_wave_v2<false, 4, 4><<<grid, 128, 0, s>>>(a);
            else k_score_deepselect_wave_v2<true, 4, 4><<<grid, 128, 0, s>>>(a);
            if (wi + 1 == cuts.size())
              k_deepselect_compact_v2<true><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
            else
              k_deepselect_compact_v2<false><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
          } else {
            if (wi == 0) k_score_deepselect_wave<false><<<grid, kSThreads, 0, s>>>(a);
            else k_score_deepselect_wave<true><<<grid, kSThreads, 0, s>>>(a);
            if (wi + 1 == cuts.size())
              k_deepselect_compact<true><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
            else
              k_deepselect_compact<false><<<nr, 256, 0, s>>>(cand_key, cand_idx, cand_cnt, cap, g_thresh, overflow, opb, okb);
          }
          start = end;
        }
        k_deepselect_fallback<<<nr, 256, 0, s>>>(qb, qscb, wb, posb, ratio, ik.k,
                                                 reinterpret_cast<const uint32_t*>(ik.sc), overflow, opb, okb);
      }
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  for (int r0 = 0; r0 < rows; r0 += batch) {
    const int nr = std::min(batch, rows - r0);
    const attn::IndexQ qb{q.q + (size_t)r0 * kIdxHeads * 64, q.sc + (size_t)r0 * kIdxHeads, q.w + (size_t)r0 * kIdxHeads};
    index_score_p(qb, pos + r0, nr, ratio, ik, max_n, keys, keys_stride, bkeys, keys_stride / 8, s);
    attn::index_topk(keys, keys_stride, pos + r0, nr, ratio, attn::IndexScan{}, max_n, false, kmax,
                     out_pos + (size_t)r0 * kmax, out_key + (size_t)r0 * kmax, kmax, s);
    if (bkeys)
      attn::index_topk(bkeys, keys_stride / 8, pos + r0, nr, ratio, attn::IndexScan{}, max_n, true, pool_k,
                       pool_pos + (size_t)r0 * pool_k, pool_key + (size_t)r0 * pool_k, pool_k, s);
  }
}

}  // namespace dsk
