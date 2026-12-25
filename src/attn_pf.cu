// Sparse attention for prefill chunks (M5): attn::sparse_attn's math for thousands of rows.
//
// Each row is 16 heads (MMA M = 16) against its own 640 keys (2 window blocks of 64, fp8 + ue8m0/32,
// then kmax/64 blocks of selected entries, e2m1 + e4m3/16). With M = 16 the tensor cores starve on
// operand traffic if keys are widened to bf16 in shared memory (the decode kernel's 3 x 64 KB per block),
// so here a block's keys stay packed in shared memory (cp.async, two stages) and every warp widens just
// the operands it needs to f16 in registers (cvt e4m3x2 / e2m1x2 -> f16x2, times the scale in f16: exact
// for these formats; q and P are bf16 values, exact in f16 too). The 8 warps split a 64-key block twice:
//   QK  warp w = (kg = w>>1, dg = w&1): keys 16kg..+15 over dims 256dg..+255, q in registers (64 regs,
//       k-dims permuted so each lane reads 64 contiguous code bits per key); the two dim halves add their
//       partial scores through shared memory (a pair barrier, not the whole CTA).
//   PV  warp w: output dims 64w..+63 for all 64 keys, P (bf16-rounded) from shared memory.
// Online softmax as the reference (fp32 sums, P rounded to bf16, sink in the denominator) with a lazy
// running max: P is taken against the current reference max m and only when a block's max exceeds
// m + 8 does the CTA agree on a new max (one extra barrier), so most blocks need two CTA barriers.
// One CTA (99 KB of shared memory) per SM walks its rows; the next block's keys and the next row's q and
// topk are prefetched while the current block computes.
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

int hybrid_attn_mode=0;
namespace dsk {
namespace {

using attn::kHead;
using attn::kHeads;
// The coordinator addresses one 16-head group in a row of all 64 heads.
constexpr int kRowHeads = 4 * kHeads;
using attn::kRope;
using attn::kWindow;

constexpr int kThreads = 256;
constexpr int kBlk = 64;      // keys per block
constexpr int kMaxK = 512;    // compressed entries per row
constexpr float kLazy = 8.0f;  // P may reach e^8 before the reference max moves

constexpr int kCodeB = kBlk * 512;  // a block's packed keys, 512 B (fp8) or 256 B (fp4) per key row
constexpr int kSclB = kBlk * 32;    // scales, 16 B (fp8) or 32 B (fp4) per key
constexpr int kPS = kBlk + 8;       // P row stride (halves)
constexpr int kOffCode = 0;
constexpr int kOffScl = kOffCode + 2 * kCodeB;
constexpr int kOffValid = kOffScl + 2 * kSclB;
constexpr int kOffQ = kOffValid + 2 * kBlk;
constexpr int kOffTk = kOffQ + kHeads * kHead * 2;
constexpr int kOffSx = kOffTk + kMaxK * 4;
constexpr int kOffRed = kOffSx + 8 * 32 * 8 * 4;
constexpr int kOffP = kOffRed + 2 * 4 * kHeads * 4;
constexpr int kOffTab = kOffP + kHeads * kPS * 2;  // RoPE cos/sin of dims 448..511 at a row's pos, 2 slots
constexpr int kSmem = kOffTab + 2 * (kRope / 2) * 8;
static_assert(kSmem <= 101376, "shared memory");

// 16-byte chunk c of key row k: the low three chunk bits XORed with k and with bit 3 of c, so the QK reads
// (2 keys x 4 dim groups per phase) and the PV reads (4 keys x 2 chunks per phase) hit distinct banks.
__device__ __forceinline__ int swz(int k, int c) { return c ^ ((k ^ ((c >> 2) & 2)) & 7); }
// q staging: chunk c (of 64) of head h
__device__ __forceinline__ int qswz(int h, int c) { return c ^ (((c >> 3) ^ (h << 2)) & 7); }

struct PArgs {
  const uint16_t* q;
  const int* pos;
  int rows;
  const float2* table;
  attn::Window win;
  attn::Compressed ckv;
  const int* topk;
  int kmax, nb, win_lo;
  const float* sink;
  float scale;
  uint16_t* out;
};

// block b of row r into stage st: b < 2 the window (positions pos-127+64b+k from win_lo on), else topk
// entries 64(b-2)+k.
// Invalid keys are zero-filled (their scores are masked; zero codes keep P*V finite).
__device__ __forceinline__ void issue_block(const PArgs& a, uint8_t* sm, int p, int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode + st * kCodeB;
  uint8_t* scl = sm + kOffScl + st * kSclB;
  uint8_t* val = sm + kOffValid + st * kBlk;
  if (b < 2) {
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = p - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= a.win_lo;
      const size_t slot = ok ? (size_t)((kp - a.win.base) & a.win.mask) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + k * 32, a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.ckv.kv + (size_t)e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, a.ckv.sc + (size_t)e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}
// row r's q, and its RoPE table row (pos p) into table slot `slot`
__device__ __forceinline__ void issue_q(const PArgs& a, uint8_t* sm, int r, int p, int slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + (size_t)r * kRowHeads * kHead);
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(sm + kOffQ + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + kOffTab + slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}
__device__ __forceinline__ void issue_tk(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + kOffTk + i * 16, src + i * 4, true);
}

// q fragments of warp half dg: k-step s holds dims 256dg + 64t + 4s .. +3 (pairs at MMA k 2t / 2t+8) of
// heads g (a0, a2) and g+8 (a1, a3); RoPE at pos on dims 448..511, rounded to bf16, then f16 (exact).
__device__ __forceinline__ void load_q(const uint8_t* sm, const float2* tb, int dg, uint32_t (&qa)[16][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(sm + kOffQ + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

// partial scores of keys 16kg..+15 (n-tiles j: keys 16kg + 8j + g) over dims 256dg..+255
template <bool FP8>
__device__ __forceinline__ void qk_block(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                         const uint32_t (&qa)[16][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    if constexpr (FP8) {  // 64 bytes: dims 64t..+63 of the half; ue8m0 per 32
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      uint32_t h0 = pa::ue8m0_h(e2 & 0xff), h1 = pa::ue8m0_h(e2 >> 8);
      h0 |= h0 << 16;
      h1 |= h1 << 16;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 2], s & 3), hs = s < 8 ? h0 : h1;
        pa::mma_f16(acc[j], qa[s], pa::hmul2(pa::e4m3x2_h2(wd), hs), pa::hmul2(pa::e4m3x2_h2(wd >> 16), hs));
      }
    } else {  // 32 bytes: dims 64t..+63 of the half, low nibble first; e4m3 per 16
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xff;
        hs[q] = pa::e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        pa::mma_f16(acc[j], qa[s], pa::hmul2(pa::e2m1x2_h2(wd), hs[s >> 2]), pa::hmul2(pa::e2m1x2_h2(wd >> 8), hs[s >> 2]));
      }
    }
  }
}

// O[16 heads][dims 64w..+63] += P[16][64] V[64][...]: n-tile n, column c <-> dim 64w + 8c + n
template <bool FP8>
__device__ __forceinline__ void pv_block(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                         float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af[4];
    pa::ldsm_x4(af, ps + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {  // 8 bytes per key: dims 64w + 8g .. +7
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[ks[i] * 32 + 2 * w + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        pa::mma_f16(o[n], af, pa::hmul2(pa::e4m3x2_h2(x01), s01), pa::hmul2(pa::e4m3x2_h2(x23), s23));
      }
    } else {  // 4 bytes per key: dims 64w + 8g .. +7
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      // byte i of e: (nibble 2i of key a, nibble 2i of key b); of od: nibbles 2i+1
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        pa::mma_f16(o[n], af, pa::hmul2(pa::e2m1x2_h2(x01), s01), pa::hmul2(pa::e2m1x2_h2(x23), s23));
      }
    }
  }
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return (uint32_t)attn::f2bf(lo) | (uint32_t)attn::f2bf(hi) << 16;
}
// o (bf16) of dims (d, d+1), the inverse RoPE on dims 448..511 applied to the bf16 values (as decode)
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
  return pack_bf16(x0, x1);
}

__global__ void __launch_bounds__(kThreads, 1) attn_p_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + kOffSx);
  float* red_m = reinterpret_cast<float*>(sm + kOffRed);
  float* red_l = red_m + 4 * kHeads;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffP);
  const int G = gridDim.x;
  const int nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  const int nitems = nrows * a.nb;
  if (nitems == 0) return;
  // positions of this row and the next (read a row ahead: the window loads and the q / table prefetch
  // need them before their row starts)
  int p_cur = __ldg(a.pos + blockIdx.x), p_nxt = (int)blockIdx.x + G < a.rows ? __ldg(a.pos + blockIdx.x + G) : 0;
  issue_q(a, sm, blockIdx.x, p_cur, 0);
  issue_block(a, sm, p_cur, 0, 0);
  pa::cp_commit();

  uint32_t qa[16][4];
  float o[8][4];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g, g+8 (every warp keeps the same copy)
  for (int it = 0; it < nitems; ++it) {
    const int ri = it / a.nb, b = it - ri * a.nb, r = blockIdx.x + ri * G, st = it & 1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + (ri & 1) * kRope * 4);
    if (b == 0 && ri > 0) {
      p_cur = p_nxt;
      p_nxt = r + G < a.rows ? __ldg(a.pos + r + G) : 0;
    }
    pa::cp_wait_all();
    __syncthreads();
    if (b == 0) {
      load_q(sm, tb, dg, qa);
#pragma unroll
      for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
      m0 = m1 = -1e30f;
      l0 = l1 = 0.f;
    }
    // prefetch the next block; with block 0 this row's topk (first read by block 1's prefetch), with
    // block 1 the next row's q (this row's was read at block 0)
    if (it + 1 < nitems) issue_block(a, sm, b + 1 < a.nb ? p_cur : p_nxt, b + 1 < a.nb ? b + 1 : 0, st ^ 1);
    if (b == 0 && a.kmax > 0) issue_tk(a, sm, r);
    if (b == 1 && r + G < a.rows) issue_q(a, sm, r + G, p_nxt, (ri + 1) & 1);
    pa::cp_commit();

    const uint8_t* cod = sm + kOffCode + st * kCodeB;
    const uint8_t* scl = sm + kOffScl + st * kSclB;
    const uint8_t* val = sm + kOffValid + st * kBlk;
    float s[2][4];
    if (b < 2)
      qk_block<true>(cod, scl, kg, dg, qa, s);
    else
      qk_block<false>(cod, scl, kg, dg, qa, s);
    {  // the two dim halves of a key group add their partial scores
      float* mine = sx + (w * 32 + lane) * 8;
      *reinterpret_cast<float4*>(mine) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 o0 = *reinterpret_cast<const float4*>(oth), o1 = *reinterpret_cast<const float4*>(oth + 4);
      s[0][0] = __fadd_rn(s[0][0], o0.x);
      s[0][1] = __fadd_rn(s[0][1], o0.y);
      s[0][2] = __fadd_rn(s[0][2], o0.z);
      s[0][3] = __fadd_rn(s[0][3], o0.w);
      s[1][0] = __fadd_rn(s[1][0], o1.x);
      s[1][1] = __fadd_rn(s[1][1], o1.y);
      s[1][2] = __fadd_rn(s[1][2], o1.z);
      s[1][3] = __fadd_rn(s[1][3], o1.w);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
        s[j][e] = val[key] ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
        if (e < 2)
          mx0 = fmaxf(mx0, s[j][e]);
        else
          mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    if (dg == 0 && t == 0) {
      red_m[kg * kHeads + g] = mx0;
      red_m[kg * kHeads + g + 8] = mx1;
    }
    // P = exp(s - m) rounded to bf16 into ps (dim half 0 writes), block sums of the fp32 p into red_l
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], mm0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], mm1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        if (dg == 0) {
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pa::pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
        }
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (dg == 0 && t == 0) {
        red_l[kg * kHeads + g] = sum0;
        red_l[kg * kHeads + g + 8] = sum1;
      }
    };
    if (b > 0) make_p(m0, m1);
    if (__syncthreads_or(b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {  // rare after block 0: move the max
      float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
        bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
      }
      const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
      const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
      l0 = __fmul_rn(l0, al0);
      l1 = __fmul_rn(l1, al1);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        o[n][0] = __fmul_rn(o[n][0], al0);
        o[n][1] = __fmul_rn(o[n][1], al0);
        o[n][2] = __fmul_rn(o[n][2], al1);
        o[n][3] = __fmul_rn(o[n][3], al1);
      }
      m0 = mn0;
      m1 = mn1;
      make_p(m0, m1);
      __syncthreads();
    }
    l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHeads + g]), red_l[2 * kHeads + g]),
                                 red_l[3 * kHeads + g]));
    l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHeads + g + 8]), red_l[2 * kHeads + g + 8]),
                                 red_l[3 * kHeads + g + 8]));
    if (b < 2)
      pv_block<true>(cod, scl, ps, w, o);
    else
      pv_block<false>(cod, scl, ps, w, o);

    if (b == a.nb - 1) {  // finish the row: sink, normalise, bf16, inverse RoPE
      const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + g), m0)));
      const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + g + 8), m1)));
      const int dbase = 64 * w + 16 * t;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float dd = hh ? d1 : d0;
        uint32_t wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wv[i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh], dd), __fdiv_rn(o[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
          wv[4 + i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh + 1], dd), __fdiv_rn(o[2 * i + 1][2 * hh + 1], dd),
                                  dbase + 8 + 2 * i, tb);
        }
        uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
        dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
      }
    }
  }
}


// ===================================================================================================
// V2: 2-row, 512-thread (16 warps/SM) sparse attention kernel (attn_p_r2_kernel)
// - Window (FP8): 32 keys/block (16 KB/stage), 4 key-groups x 4 dim-quarters, 2 consecutive rows
//   share 127/128 keys (5 blocks: 4x32 + 1-key tail = ~1.9x fewer loads & ~2x fewer dequants).
// - TopK (FP4): 64 keys/block (16 KB/stage), in-CTA 1024-slot SMEM hash partition splits the 2 rows'
//   top-k into exact multiset (shared, priv0, priv1). Shared blocks (64 keys) reuse every key load &
//   dequant across both rows; private blocks pack 32 keys of row 0 + 32 keys of row 1 simultaneously
//   with zero wasted FLOPs even at 0% overlap.
// - Q stays in SMEM as RoPE'd f16 in 32-dim-strided 16x16 tiles for bank-conflict-free ldsm_x4.
// - All 16 warps own 32 output dims (4 n-tiles x 2 rows = 32 float accumulators -> <=128 regs, 0 spill).
// ===================================================================================================
constexpr int kThreads2 = 512;
constexpr int kCodeB2 = 16384;     // 32 FP8 keys (32*512) OR 64 FP4 keys (64*256)
constexpr int kSclB2 = 64 * 32;    // 2048 B
constexpr int kPS2 = kBlk + 8;     // 72 halves

constexpr int kOff2Cod = 0;                                    // 32768
constexpr int kOff2Scl = kOff2Cod + 2 * kCodeB2;               // 4096
constexpr int kOff2Q = kOff2Scl + 2 * kSclB2;                  // 32768 (2 rows * 16 heads * 512 halves * 2B)
constexpr int kOff2P = kOff2Q + 2 * kHeads * kHead * 2;        // 4608 (2 rows * 16 * 72 * 2B)
constexpr int kOff2Sx = kOff2P + 2 * kHeads * kPS2 * 2;        // 12288 (12 slots * 32 lanes * 8 floats * 4B)
constexpr int kOff2Sh = kOff2Sx + 12 * 32 * 8 * 4;             // 2048 (512 ints)
constexpr int kOff2P0 = kOff2Sh + kMaxK * 4;                   // 2048 (512 ints)
constexpr int kOff2P1 = kOff2P0 + kMaxK * 4;                   // 2048 (512 ints)
constexpr int kOff2RedM = kOff2P1 + kMaxK * 4;                 // 1024 (2 rows * 8 kg * 16 heads * 4B)
constexpr int kOff2RedL = kOff2RedM + 2 * 8 * kHeads * 4;      // 1024
constexpr int kOff2Tab = kOff2RedL + 2 * 8 * kHeads * 4;       // 512 (2 rows * 32 float2)
constexpr int kOff2Val = kOff2Tab + 2 * (kRope / 2) * 8;       // 128 (2 stages * 64 B)
constexpr int kOff2Meta = kOff2Val + 2 * kBlk;                 // 32 (cnt_sh, cnt_p0, cnt_p1, move_mask)
constexpr int kSmem2 = kOff2Meta + 32;
static_assert(kSmem2 <= 101376, "attn_p_r2 shared memory");

__device__ __forceinline__ int swz_fp4(int k, int c) { return c ^ (k & 7); }
__device__ __forceinline__ int qswz2(int h, int c) { return c ^ (h & 7); }

// Load both rows' Q from global bf16 -> apply RoPE + bfround -> store permuted f16 into sQ.
// Warp w (0..15) owns head h = w; lane (0..31) owns 16 contiguous dims d0 = 16*lane.
__device__ __forceinline__ void load_q_r2(const PArgs& a, uint8_t* sm, int r0, int r1, const float2* tb0,
                                          const float2* tb1) {
  const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int qtr = lane >> 3, t_idx = (lane >> 1) & 3, half = lane & 1;
  const int d0 = 16 * lane;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int row = rr ? r1 : r0;
    const float2* tb = rr ? tb1 : tb0;
    const uint16_t* src = a.q + ((size_t)row * kRowHeads + h) * kHead + d0;
    const uint4 v0 = *reinterpret_cast<const uint4*>(src);
    const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);
    float x[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w0 = pa::word_of(v0, j), w1 = pa::word_of(v1, j);
      x[2 * j] = __uint_as_float(w0 << 16);
      x[2 * j + 1] = __uint_as_float(w0 & 0xffff0000u);
      x[8 + 2 * j] = __uint_as_float(w1 << 16);
      x[8 + 2 * j + 1] = __uint_as_float(w1 & 0xffff0000u);
    }
    if (d0 >= kHead - kRope) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
        attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
        x[2 * j] = attn::bfround(x[2 * j]);
        x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
      }
    }
    uint16_t* dst_h = reinterpret_cast<uint16_t*>(sm + kOff2Q) + (rr * kHeads + h) * kHead;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int tile = 8 * qtr + 4 * half + k;
      *reinterpret_cast<uint32_t*>(dst_h + qswz2(h, 2 * tile + 0) * 8 + 2 * t_idx) =
          pa::pack_h2(x[4 * k + 0], x[4 * k + 1]);
      *reinterpret_cast<uint32_t*>(dst_h + qswz2(h, 2 * tile + 1) * 8 + 2 * t_idx) =
          pa::pack_h2(x[4 * k + 2], x[4 * k + 3]);
    }
  }
}

// Partition topk[r0] and topk[r1] into exact multiset (sSh, sP0, sP1) using sCod as temporary 1024-slot hash table.
__device__ __forceinline__ void partition_topk_r2(const PArgs& a, uint8_t* sm, int r0, int r1, bool has_r1) {
  const int tid = threadIdx.x;
  int* ht_key = reinterpret_cast<int*>(sm + kOff2Cod);          // 1024 ints = 4096 B
  int* ht_hit = ht_key + 1024;                                  // 1024 ints = 4096 B
  int* sSh = reinterpret_cast<int*>(sm + kOff2Sh);
  int* sP0 = reinterpret_cast<int*>(sm + kOff2P0);
  int* sP1 = reinterpret_cast<int*>(sm + kOff2P1);
  int* meta = reinterpret_cast<int*>(sm + kOff2Meta);

  ht_key[tid] = -1;
  ht_key[tid + 512] = -1;
  ht_hit[tid] = 0;
  ht_hit[tid + 512] = 0;
  if (tid < 3) meta[tid] = 0;
  __syncthreads();

  const int k0 = tid < a.kmax ? __ldg(a.topk + (size_t)r0 * a.kmax + tid) : -1;
  const int k1 = (tid < a.kmax && has_r1) ? __ldg(a.topk + (size_t)r1 * a.kmax + tid) : -1;
  int my_slot = -1;
  if (k0 >= 0) {
    uint32_t slot = ((uint32_t)k0 * 2654435761u) >> 22;
    while (true) {
      if (atomicCAS(&ht_key[slot], -1, k0) == -1) {
        my_slot = (int)slot;
        break;
      }
      slot = (slot + 1u) & 1023u;
    }
  }
  __syncthreads();

  if (k1 >= 0) {
    uint32_t slot = ((uint32_t)k1 * 2654435761u) >> 22;
    bool matched = false;
    while (true) {
      const int hk = ht_key[slot];
      if (hk == -1) break;
      if (hk == k1 && atomicCAS(&ht_hit[slot], 0, 1) == 0) {
        matched = true;
        break;
      }
      slot = (slot + 1u) & 1023u;
    }
    if (matched)
      sSh[atomicAdd(&meta[0], 1)] = k1;
    else
      sP1[atomicAdd(&meta[2], 1)] = k1;
  }
  __syncthreads();

  if (my_slot >= 0 && ht_hit[my_slot] == 0) sP0[atomicAdd(&meta[1], 1)] = k0;
  __syncthreads();
}

// Issue one block (type 0: 32 FP8 window keys; type 1: 64 shared FP4 keys; type 2: 32 priv0 + 32 priv1 FP4 keys).
__device__ __forceinline__ void issue_block_r2(const PArgs& a, uint8_t* sm, int p0, int p1, bool consec_win,
                                               bool has_r1, int n_win_blks, int n_sh_blk, int cnt_sh, int cnt_p0,
                                               int cnt_p1, int bi, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOff2Cod + st * kCodeB2;
  uint8_t* scl = sm + kOff2Scl + st * kSclB2;
  uint8_t* val = sm + kOff2Val + st * kBlk;

  if (bi < n_win_blks) {
    const int c = tid & 31;
    int kp_base, nkeys;
    bool allow0, allow1;
    if (consec_win) {
      kp_base = p0 - (kWindow - 1) + 32 * bi;
      nkeys = (bi < 4) ? 32 : 1;
      allow0 = true;
      allow1 = has_r1;
    } else {
      const bool for_r1 = (bi >= 4);
      kp_base = (for_r1 ? p1 : p0) - (kWindow - 1) + 32 * (bi & 3);
      nkeys = 32;
      allow0 = !for_r1;
      allow1 = for_r1 && has_r1;
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int k = (tid >> 5) + 16 * it;
      const int kp = kp_base + k;
      const bool in_blk = k < nkeys;
      const bool ok0 = in_blk && allow0 && kp >= a.win_lo && kp >= p0 - (kWindow - 1) && kp <= p0;
      const bool ok1 = in_blk && allow1 && kp >= a.win_lo && kp >= p1 - (kWindow - 1) && kp <= p1;
      const bool ok = ok0 || ok1;
      const size_t slot = ok ? (size_t)((kp - a.win.base) & a.win.mask) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + k * 32, a.win.sc + slot * 16, ok);
        val[k] = (uint8_t)((ok0 ? 1u : 0u) | (ok1 ? 2u : 0u));
      }
    }
  } else if (bi < n_win_blks + n_sh_blk) {
    const int sb = bi - n_win_blks;
    const int* sSh = reinterpret_cast<const int*>(sm + kOff2Sh);
    const int c = tid & 15;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int k = (tid >> 4) + 32 * it;
      const int idx = sb * 64 + k;
      const bool ok = idx < cnt_sh;
      const size_t e = ok ? (size_t)sSh[idx] : 0;
      pa::cp16(cod + k * 256 + swz_fp4(k, c) * 16, a.ckv.kv + e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, a.ckv.sc + e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok ? (has_r1 ? 3u : 1u) : 0u;
    }
  } else {
    const int pb = bi - n_win_blks - n_sh_blk;
    const int* sP0 = reinterpret_cast<const int*>(sm + kOff2P0);
    const int* sP1 = reinterpret_cast<const int*>(sm + kOff2P1);
    const int c = tid & 15;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int k = (tid >> 4) + 32 * it;
      const bool is_r1 = (k >= 32);
      const int idx = pb * 32 + (k & 31);
      const bool ok = is_r1 ? (has_r1 && idx < cnt_p1) : (idx < cnt_p0);
      const size_t e = ok ? (size_t)(is_r1 ? sP1[idx] : sP0[idx]) : 0;
      pa::cp16(cod + k * 256 + swz_fp4(k, c) * 16, a.ckv.kv + e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, a.ckv.sc + e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok ? (is_r1 ? 2u : 1u) : 0u;
    }
  }
}

__device__ __forceinline__ void qk_fp8_r2(const uint8_t* cod, const uint8_t* scl, const uint16_t* sQ, int kg, int dq,
                                          float (&s0)[4], float (&s1)[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int h_ld = lane & 15, hc_ld = lane >> 4;
  s0[0] = s0[1] = s0[2] = s0[3] = 0.f;
  s1[0] = s1[1] = s1[2] = s1[3] = 0.f;
  const int k = 8 * kg + g;
  const uint8_t* row = cod + k * 512;
  const uint4 c0 = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dq + 2 * t + 0) * 16);
  const uint4 c1 = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dq + 2 * t + 1) * 16);
  uint32_t hs = pa::ue8m0_h(scl[k * 32 + 4 * dq + t]);
  hs |= hs << 16;
  const uint16_t* q0_h = sQ + h_ld * kHead;
  const uint16_t* q1_h = sQ + (kHeads + h_ld) * kHead;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int tile = 8 * dq + s;
    const int qoff = qswz2(h_ld, 2 * tile + hc_ld) * 8;
    const uint32_t wd = pa::word_of(s < 4 ? c0 : c1, s & 3);
    const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(wd), hs);
    const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(wd >> 16), hs);
    uint32_t af0[4], af1[4];
    pa::ldsm_x4(af0, q0_h + qoff);
    pa::ldsm_x4(af1, q1_h + qoff);
    pa::mma_f16(s0, af0, b0, b1);
    pa::mma_f16(s1, af1, b0, b1);
  }
}

template <bool BOTH>
__device__ __forceinline__ void qk_fp4_r2(const uint8_t* cod, const uint8_t* scl, const uint16_t* sQ, int kbase, int dg,
                                          int rp_single, float (&s0)[4], float (&s1)[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int h_ld = lane & 15, hc_ld = lane >> 4;
  s0[0] = s0[1] = s0[2] = s0[3] = 0.f;
  if constexpr (BOTH) s1[0] = s1[1] = s1[2] = s1[3] = 0.f;
  const int k = kbase + g;
  const uint8_t* row = cod + k * 256;
  const uint16_t* q0_h = sQ + ((BOTH ? 0 : rp_single * kHeads) + h_ld) * kHead;
  const uint16_t* q1_h = sQ + (kHeads + h_ld) * kHead;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int qtr = 2 * dg + sub;
    const uint4 c = *reinterpret_cast<const uint4*>(row + swz_fp4(k, 4 * qtr + t) * 16);
    const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * qtr + 2 * t);
    const uint32_t b_lo = e2 & 0xffu, b_hi = (e2 >> 8) & 0xffu;
    const uint32_t hs0 = pa::e4m3x2_h2(b_lo | (b_lo << 8));
    const uint32_t hs1 = pa::e4m3x2_h2(b_hi | (b_hi << 8));
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int tile = 8 * qtr + s;
      const int qoff = qswz2(h_ld, 2 * tile + hc_ld) * 8;
      const uint32_t wd = pa::word_of(c, s >> 1) >> (16 * (s & 1));
      const uint32_t hs = s < 4 ? hs0 : hs1;
      const uint32_t b0 = pa::hmul2(pa::e2m1x2_h2(wd), hs);
      const uint32_t b1 = pa::hmul2(pa::e2m1x2_h2(wd >> 8), hs);
      uint32_t af0[4];
      pa::ldsm_x4(af0, q0_h + qoff);
      pa::mma_f16(s0, af0, b0, b1);
      if constexpr (BOTH) {
        uint32_t af1[4];
        pa::ldsm_x4(af1, q1_h + qoff);
        pa::mma_f16(s1, af1, b0, b1);
      }
    }
  }
}

// PV for 16 warps (32 dims/warp = 4 n-tiles). Mode 0: FP8 both rows (s_end steps);
// Mode 1: FP4 shared both rows (4 steps); Mode 2: FP4 paired-private (s=0..1 row 0, s=2..3 row 1).
template <int MODE>
__device__ __forceinline__ void pv_r2(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps0, const uint16_t* ps1,
                                      int w, int s_end, float (&o)[2][4][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  constexpr int kSLim = (MODE == 0) ? 2 : 4;
#pragma unroll
  for (int s = 0; s < kSLim; ++s) {
    if constexpr (MODE == 0) {
      if (s >= s_end) break;
    }
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (MODE == 0) {
      uint32_t af0[4], af1[4];
      pa::ldsm_x4(af0, ps0 + (lane & 15) * kPS2 + 16 * s + (lane >> 4) * 8);
      pa::ldsm_x4(af1, ps1 + (lane & 15) * kPS2 + 16 * s + (lane >> 4) * 8);
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[ks[i] * 32 + w]);
      }
      const uint32_t s01 = sc[0] | (sc[1] << 16), s23 = sc[2] | (sc[3] << 16);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
        const uint32_t x01 = __byte_perm(v[0], v[1], sel);
        const uint32_t x23 = __byte_perm(v[2], v[3], sel);
        const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(x23), s23);
        pa::mma_f16(o[0][n], af0, b0, b1);
        pa::mma_f16(o[1][n], af1, b0, b1);
      }
    } else {
      uint32_t af0[4], af1[4];
      if constexpr (MODE == 1) {
        pa::ldsm_x4(af0, ps0 + (lane & 15) * kPS2 + 16 * s + (lane >> 4) * 8);
        pa::ldsm_x4(af1, ps1 + (lane & 15) * kPS2 + 16 * s + (lane >> 4) * 8);
      } else {
        const uint16_t* ps = (s < 2) ? ps0 : ps1;
        pa::ldsm_x4(af0, ps + (lane & 15) * kPS2 + 16 * (s & 1) + (lane >> 4) * 8);
      }
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint16_t*>(cod + ks[i] * 256 + swz_fp4(ks[i], w) * 16 + g * 2);
        sb[i] = scl[ks[i] * 32 + 2 * w + (g >> 2)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | (sb[1] << 8));
      const uint32_t s23 = pa::e4m3x2_h2(sb[2] | (sb[3] << 8));
      const uint32_t e01 = (v[0] & 0x0F0Fu) | ((v[1] & 0x0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0Fu) | (v[1] & 0xF0F0u);
      const uint32_t e23 = (v[2] & 0x0F0Fu) | ((v[3] & 0x0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0Fu) | (v[3] & 0xF0F0u);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1));
        const uint32_t x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        const uint32_t b0 = pa::hmul2(pa::e2m1x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e2m1x2_h2(x23), s23);
        if constexpr (MODE == 1) {
          pa::mma_f16(o[0][n], af0, b0, b1);
          pa::mma_f16(o[1][n], af1, b0, b1);
        } else {
          if (s < 2)
            pa::mma_f16(o[0][n], af0, b0, b1);
          else
            pa::mma_f16(o[1][n], af0, b0, b1);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads2, 1) attn_p_r2_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  uint16_t* sQ = reinterpret_cast<uint16_t*>(sm + kOff2Q);
  uint16_t* ps0 = reinterpret_cast<uint16_t*>(sm + kOff2P);
  uint16_t* ps1 = ps0 + kHeads * kPS2;
  float* sx = reinterpret_cast<float*>(sm + kOff2Sx);
  float* red_m0 = reinterpret_cast<float*>(sm + kOff2RedM);
  float* red_m1 = red_m0 + 8 * kHeads;
  float* red_l0 = reinterpret_cast<float*>(sm + kOff2RedL);
  float* red_l1 = red_l0 + 8 * kHeads;
  float2* tb0 = reinterpret_cast<float2*>(sm + kOff2Tab);
  float2* tb1 = tb0 + (kRope / 2);
  int* meta = reinterpret_cast<int*>(sm + kOff2Meta);

  const int npairs = (a.rows + 1) / 2;
  const int G = gridDim.x;
  for (int pair = (int)blockIdx.x; pair < npairs; pair += G) {
    const int r0 = 2 * pair;
    const bool has_r1 = (r0 + 1 < a.rows);
    const int r1 = has_r1 ? (r0 + 1) : r0;
    const int p0 = __ldg(a.pos + r0);
    const int p1 = __ldg(a.pos + r1);
    const bool consec_win = has_r1 ? (p1 == p0 + 1) : true;
    const int n_win_blks = (!has_r1) ? 4 : (consec_win ? 5 : 8);

    // Load RoPE cos/sin tables for r0 and r1
    if (tid < kRope / 2) {
      tb0[tid] = __ldg(a.table + (size_t)p0 * (kRope / 2) + tid);
      tb1[tid] = __ldg(a.table + (size_t)p1 * (kRope / 2) + tid);
    }
    __syncthreads();

    // Load & RoPE both rows' Q into sQ
    load_q_r2(a, sm, r0, r1, tb0, tb1);

    // Partition topk into (shared, priv0, priv1)
    int cnt_sh = 0, cnt_p0 = 0, cnt_p1 = 0;
    if (a.kmax > 0) {
      partition_topk_r2(a, sm, r0, r1, has_r1);
      cnt_sh = meta[0];
      cnt_p0 = meta[1];
      cnt_p1 = meta[2];
    } else {
      __syncthreads();
    }
    const int n_sh_blk = (cnt_sh + 63) / 64;
    const int n_pr_blk = (max(cnt_p0, cnt_p1) + 31) / 32;
    const int total_blks = n_win_blks + n_sh_blk + n_pr_blk;

    // Prime block 0
    issue_block_r2(a, sm, p0, p1, consec_win, has_r1, n_win_blks, n_sh_blk, cnt_sh, cnt_p0, cnt_p1, 0, 0);
    pa::cp_commit();

    float o[2][4][4];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr)
#pragma unroll
      for (int n = 0; n < 4; ++n) o[rr][n][0] = o[rr][n][1] = o[rr][n][2] = o[rr][n][3] = 0.f;
    float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f};
    float l0[2] = {0.f, 0.f}, l1[2] = {0.f, 0.f};

    for (int bi = 0; bi < total_blks; ++bi) {
      const int st = bi & 1;
      pa::cp_wait_all();
      if (tid == 0) meta[3] = 0;  // reset move mask before CTA barrier
      __syncthreads();
      if (bi + 1 < total_blks) {
        issue_block_r2(a, sm, p0, p1, consec_win, has_r1, n_win_blks, n_sh_blk, cnt_sh, cnt_p0, cnt_p1, bi + 1, st ^ 1);
        pa::cp_commit();
      }
      const uint8_t* cod = sm + kOff2Cod + st * kCodeB2;
      const uint8_t* scl = sm + kOff2Scl + st * kSclB2;
      const uint8_t* val = sm + kOff2Val + st * kBlk;

      const int btype = (bi < n_win_blks) ? 0 : (bi < n_win_blks + n_sh_blk ? 1 : 2);
      const int nkg = (btype == 1) ? 8 : 4;  // active key-groups per row

      float sc0[4], sc1[4];
      bool writer0 = false, writer1 = false;
      int w_kg0 = 0, w_kg1 = 0;

      if (btype == 0) {
        const int kg = w >> 2, dq = w & 3;
        qk_fp8_r2(cod, scl, sQ, kg, dq, sc0, sc1);
        if (dq > 0) {
          float* dst = sx + ((kg * 3 + (dq - 1)) * 32 + lane) * 8;
          *reinterpret_cast<float4*>(dst) = make_float4(sc0[0], sc0[1], sc0[2], sc0[3]);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(sc1[0], sc1[1], sc1[2], sc1[3]);
        }
        if (kg == 0) asm volatile("bar.sync 1, 128;" ::: "memory"); else asm volatile("bar.sync 2, 128;" ::: "memory");
        if (dq == 0) {
          const float* p_q1 = sx + ((kg * 3 + 0) * 32 + lane) * 8;
          const float* p_q2 = sx + ((kg * 3 + 1) * 32 + lane) * 8;
          const float* p_q3 = sx + ((kg * 3 + 2) * 32 + lane) * 8;
          const float4 q1a = *reinterpret_cast<const float4*>(p_q1), q1b = *reinterpret_cast<const float4*>(p_q1 + 4);
          const float4 q2a = *reinterpret_cast<const float4*>(p_q2), q2b = *reinterpret_cast<const float4*>(p_q2 + 4);
          const float4 q3a = *reinterpret_cast<const float4*>(p_q3), q3b = *reinterpret_cast<const float4*>(p_q3 + 4);
          sc0[0] = __fadd_rn(__fadd_rn(sc0[0], q1a.x), __fadd_rn(q2a.x, q3a.x));
          sc0[1] = __fadd_rn(__fadd_rn(sc0[1], q1a.y), __fadd_rn(q2a.y, q3a.y));
          sc0[2] = __fadd_rn(__fadd_rn(sc0[2], q1a.z), __fadd_rn(q2a.z, q3a.z));
          sc0[3] = __fadd_rn(__fadd_rn(sc0[3], q1a.w), __fadd_rn(q2a.w, q3a.w));
          sc1[0] = __fadd_rn(__fadd_rn(sc1[0], q1b.x), __fadd_rn(q2b.x, q3b.x));
          sc1[1] = __fadd_rn(__fadd_rn(sc1[1], q1b.y), __fadd_rn(q2b.y, q3b.y));
          sc1[2] = __fadd_rn(__fadd_rn(sc1[2], q1b.z), __fadd_rn(q2b.z, q3b.z));
          sc1[3] = __fadd_rn(__fadd_rn(sc1[3], q1b.w), __fadd_rn(q2b.w, q3b.w));
          writer0 = writer1 = true;
          w_kg0 = w_kg1 = kg;
        }
      } else if (btype == 1) {
        const int kg = w >> 1, dg = w & 1;
        qk_fp4_r2<true>(cod, scl, sQ, 8 * kg, dg, 0, sc0, sc1);
        if (dg == 1) {
          float* dst = sx + (kg * 32 + lane) * 8;
          *reinterpret_cast<float4*>(dst) = make_float4(sc0[0], sc0[1], sc0[2], sc0[3]);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(sc1[0], sc1[1], sc1[2], sc1[3]);
        }
        pa::bar_sync(1 + kg, 64);
        if (dg == 0) {
          const float* oth = sx + (kg * 32 + lane) * 8;
          const float4 o0 = *reinterpret_cast<const float4*>(oth), o1 = *reinterpret_cast<const float4*>(oth + 4);
          sc0[0] = __fadd_rn(sc0[0], o0.x);
          sc0[1] = __fadd_rn(sc0[1], o0.y);
          sc0[2] = __fadd_rn(sc0[2], o0.z);
          sc0[3] = __fadd_rn(sc0[3], o0.w);
          sc1[0] = __fadd_rn(sc1[0], o1.x);
          sc1[1] = __fadd_rn(sc1[1], o1.y);
          sc1[2] = __fadd_rn(sc1[2], o1.z);
          sc1[3] = __fadd_rn(sc1[3], o1.w);
          writer0 = writer1 = true;
          w_kg0 = w_kg1 = kg;
        }
      } else {
        const int rp = w >> 3, kg4 = (w >> 1) & 3, dg = w & 1;
        float dummy[4];
        qk_fp4_r2<false>(cod, scl, sQ, 32 * rp + 8 * kg4, dg, rp, sc0, dummy);
        const int bar_id = 1 + (w >> 1);  // 8 pairs: 1..8
        if (dg == 1) {
          float* dst = sx + ((w >> 1) * 32 + lane) * 8;
          *reinterpret_cast<float4*>(dst) = make_float4(sc0[0], sc0[1], sc0[2], sc0[3]);
        }
        pa::bar_sync(bar_id, 64);
        if (dg == 0) {
          const float* oth = sx + ((w >> 1) * 32 + lane) * 8;
          const float4 o0 = *reinterpret_cast<const float4*>(oth);
          sc0[0] = __fadd_rn(sc0[0], o0.x);
          sc0[1] = __fadd_rn(sc0[1], o0.y);
          sc0[2] = __fadd_rn(sc0[2], o0.z);
          sc0[3] = __fadd_rn(sc0[3], o0.w);
          if (rp == 0) {
            writer0 = true;
            w_kg0 = kg4;
          } else {
            sc1[0] = sc0[0];
            sc1[1] = sc0[1];
            sc1[2] = sc0[2];
            sc1[3] = sc0[3];
            writer1 = true;
            w_kg1 = kg4;
          }
        }
      }

      bool need0 = false, need1 = false;

      auto prep_row = [&](int rr, bool is_w, int w_kg, float (&sc)[4], float* red_m, float* red_l, uint16_t* ps) {
        if (!is_w) return false;
        const int k_base_val = (btype == 2 && rr == 1) ? (32 + 8 * w_kg) : (8 * w_kg);
        const uint8_t vbit = rr ? 2u : 1u;
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = k_base_val + 2 * t + (e & 1);
          sc[e] = (val[key] & vbit) ? __fmul_rn(sc[e], a.scale) : -INFINITY;
          if (e < 2) mx0 = fmaxf(mx0, sc[e]);
          else mx1 = fmaxf(mx1, sc[e]);
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          red_m[w_kg * kHeads + g] = mx0;
          red_m[w_kg * kHeads + g + 8] = mx1;
        }
        const bool mv = (bi == 0) || __any_sync(0xffffffffu, (mx0 > m0[rr] + kLazy) || (mx1 > m1[rr] + kLazy));
        if (bi > 0 && !mv) {
          const float p0v = attn::bfround(expf(__fsub_rn(sc[0], m0[rr])));
          const float p1v = attn::bfround(expf(__fsub_rn(sc[1], m0[rr])));
          const float p2v = attn::bfround(expf(__fsub_rn(sc[2], m1[rr])));
          const float p3v = attn::bfround(expf(__fsub_rn(sc[3], m1[rr])));
          const int col = 8 * w_kg + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS2 + col) = pa::pack_h2(p0v, p1v);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS2 + col) = pa::pack_h2(p2v, p3v);
          float sum0 = __fadd_rn(p0v, p1v), sum1 = __fadd_rn(p2v, p3v);
#pragma unroll
          for (int x = 1; x < 4; x <<= 1) {
            sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
            sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
          }
          if (t == 0) {
            red_l[w_kg * kHeads + g] = sum0;
            red_l[w_kg * kHeads + g + 8] = sum1;
          }
        }
        return mv;
      };

      need0 = prep_row(0, writer0, w_kg0, sc0, red_m0, red_l0, ps0);
      need1 = prep_row(1, writer1, w_kg1, sc1, red_m1, red_l1, ps1);
      if (need0 && t == 0) atomicOr(&meta[3], 1);
      if (need1 && t == 0) atomicOr(&meta[3], 2);

      if (__syncthreads_or(need0 || need1)) {
        const int mv_mask = meta[3];
        auto do_move = [&](int rr, bool is_w, int w_kg, const float (&sc)[4], const float* red_m, float* red_l,
                           uint16_t* ps) {
          float bm0 = red_m[g], bm1 = red_m[g + 8];
          for (int q = 1; q < nkg; ++q) {
            bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
            bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
          }
          const float mn0 = fmaxf(m0[rr], bm0), mn1 = fmaxf(m1[rr], bm1);
          const float al0 = expf(__fsub_rn(m0[rr], mn0)), al1 = expf(__fsub_rn(m1[rr], mn1));
          l0[rr] = __fmul_rn(l0[rr], al0);
          l1[rr] = __fmul_rn(l1[rr], al1);
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            o[rr][n][0] = __fmul_rn(o[rr][n][0], al0);
            o[rr][n][1] = __fmul_rn(o[rr][n][1], al0);
            o[rr][n][2] = __fmul_rn(o[rr][n][2], al1);
            o[rr][n][3] = __fmul_rn(o[rr][n][3], al1);
          }
          m0[rr] = mn0;
          m1[rr] = mn1;
          if (is_w) {
            const float p0v = attn::bfround(expf(__fsub_rn(sc[0], mn0)));
            const float p1v = attn::bfround(expf(__fsub_rn(sc[1], mn0)));
            const float p2v = attn::bfround(expf(__fsub_rn(sc[2], mn1)));
            const float p3v = attn::bfround(expf(__fsub_rn(sc[3], mn1)));
            const int col = 8 * w_kg + 2 * t;
            *reinterpret_cast<uint32_t*>(ps + g * kPS2 + col) = pa::pack_h2(p0v, p1v);
            *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS2 + col) = pa::pack_h2(p2v, p3v);
            float sum0 = __fadd_rn(p0v, p1v), sum1 = __fadd_rn(p2v, p3v);
#pragma unroll
            for (int x = 1; x < 4; x <<= 1) {
              sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
              sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
            }
            if (t == 0) {
              red_l[w_kg * kHeads + g] = sum0;
              red_l[w_kg * kHeads + g + 8] = sum1;
            }
          }
        };
        if (mv_mask & 1) do_move(0, writer0, w_kg0, sc0, red_m0, red_l0, ps0);
        if (mv_mask & 2) do_move(1, writer1, w_kg1, sc1, red_m1, red_l1, ps1);
        __syncthreads();
      }

      // Accumulate l0, l1 for both rows
      {
        float sl0 = 0.f, sl1 = 0.f, sr0 = 0.f, sr1 = 0.f;
        for (int q = 0; q < nkg; ++q) {
          sl0 = __fadd_rn(sl0, red_l0[q * kHeads + g]);
          sl1 = __fadd_rn(sl1, red_l0[q * kHeads + g + 8]);
          sr0 = __fadd_rn(sr0, red_l1[q * kHeads + g]);
          sr1 = __fadd_rn(sr1, red_l1[q * kHeads + g + 8]);
        }
        l0[0] = __fadd_rn(l0[0], sl0);
        l1[0] = __fadd_rn(l1[0], sl1);
        l0[1] = __fadd_rn(l0[1], sr0);
        l1[1] = __fadd_rn(l1[1], sr1);
      }

      if (btype == 0) {
        const int s_end = (consec_win && bi == 4) ? 1 : 2;
        pv_r2<0>(cod, scl, ps0, ps1, w, s_end, o);
      } else if (btype == 1) {
        pv_r2<1>(cod, scl, ps0, ps1, w, 4, o);
      } else {
        pv_r2<2>(cod, scl, ps0, ps1, w, 4, o);
      }
    }

    // Epilogue: normalize, bf16, inverse RoPE, coalesced uint4 store (32 dims/warp = 8 dims/lane)
    const int dbase = 32 * w + 8 * t;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      if (rr == 1 && !has_r1) break;
      const int row = rr ? r1 : r0;
      const float2* tb = rr ? tb1 : tb0;
      const float d0 = __fadd_rn(l0[rr], expf(__fsub_rn(__ldg(a.sink + g), m0[rr])));
      const float d1 = __fadd_rn(l1[rr], expf(__fsub_rn(__ldg(a.sink + g + 8), m1[rr])));
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float dd = hh ? d1 : d0;
        const uint32_t wv0 = finish_pair(__fdiv_rn(o[rr][0][2 * hh], dd), __fdiv_rn(o[rr][1][2 * hh], dd), dbase + 0, tb);
        const uint32_t wv1 = finish_pair(__fdiv_rn(o[rr][2][2 * hh], dd), __fdiv_rn(o[rr][3][2 * hh], dd), dbase + 2, tb);
        const uint32_t wv2 =
            finish_pair(__fdiv_rn(o[rr][0][2 * hh + 1], dd), __fdiv_rn(o[rr][1][2 * hh + 1], dd), dbase + 4, tb);
        const uint32_t wv3 =
            finish_pair(__fdiv_rn(o[rr][2][2 * hh + 1], dd), __fdiv_rn(o[rr][3][2 * hh + 1], dd), dbase + 6, tb);
        *reinterpret_cast<uint4*>(a.out + ((size_t)row * kRowHeads + g + 8 * hh) * kHead + dbase) =
            make_uint4(wv0, wv1, wv2, wv3);
      }
    }
    __syncthreads();
  }
}


// ===================================================================================================
// V3.1: High-occupancy register-Q 2-CTA/SM (16 warps/SM) sparse attention kernel (attn_p_v3_kernel)
// - 4 dim-quarters (dg=0..3) x 2 key-groups (kg=0..1), static bar.sync 1/2 -> maxBlocksPerSM = 2!
// - Zero-bank-conflict swz4 for FP4 cod (both QK uint4 & PV uint32) + zero-byte scl XOR swizzle!
// - Parallel softmax/make_p across 4 warps (dg=0 for kh=0, dg=2 for kh=1) + 3-slot sx4 (1 bar_sync/kh)!
// - Total SMEM = 48,512 B (<= 50,176 B -> 2 CTAs/SM = 16 warps/SM!), s_my[2][4] = 8 regs -> STACK:0!
// ===================================================================================================
constexpr int kWinBlk3 = 32;
constexpr int kCodeB3 = 16384;          // 32*512 (FP8) or 64*256 (FP4)
constexpr int kSclB3 = kBlk * 32;       // 2,048 B
constexpr int kPS3 = kBlk + 8;          // 72 halves
constexpr int kOff3Code = 0;                                   // 32,768 B
constexpr int kOff3Scl = kOff3Code + 2 * kCodeB3;              //  4,096 B
constexpr int kOff3Valid = kOff3Scl + 2 * kSclB3;              //    128 B
constexpr int kOff3Tk = kOff3Valid + 2 * kBlk;                 //  2,048 B
constexpr int kOff3Sx = kOff3Tk + kMaxK * 4;                   //  6,144 B: float4[2 kg][3 slot][2 j][32 lane]
constexpr int kOff3Red = kOff3Sx + 2 * 3 * 2 * 32 * 16;        //    512 B: 2 (m,l) x 4 slots x 16 heads x 4
constexpr int kOff3P = kOff3Red + 2 * 4 * kHeads * 4;          //  2,304 B
constexpr int kOff3Tab = kOff3P + kHeads * kPS3 * 2;           //    512 B
constexpr int kSmem3 = kOff3Tab + 2 * (kRope / 2) * 8;         // 48,512 B
static_assert(kSmem3 == 48512 && 2 * kSmem3 <= 101376, "2 CTAs/SM on GB10");

// Zero-bank-conflict FP4 swizzle for BOTH QK (uint4: g=0..1, t=0..3) and PV (uint32: k=0,2,4,6, g=0..7)!
__device__ __forceinline__ int swz4(int k, int c) { return c ^ (((k << 2) ^ (k & 6)) & 7); }
// Zero-bank-conflict 16-byte chunk XOR for 32-byte FP4 scl rows (breaks k=0 vs k=4 bank collision at 0 extra bytes)
__device__ __forceinline__ int scl_off4(int k, int b_off) { return k * 32 + (b_off ^ (((k >> 2) & 1) << 4)); }

__device__ __forceinline__ void bar_kg(int kg) {
  if (kg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else asm volatile("bar.sync 2, 128;" ::: "memory");
}

__device__ __forceinline__ void issue_block3(const PArgs& a, uint8_t* sm, int p, int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOff3Code + st * kCodeB3;
  uint8_t* scl = sm + kOff3Scl + st * kSclB3;
  uint8_t* val = sm + kOff3Valid + st * kBlk;
  if (b < 4) {
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = p - (kWindow - 1) + kWinBlk3 * b + k;
      const bool ok = kp >= a.win_lo;
      const size_t slot = ok ? (size_t)((kp - a.win.base) & a.win.mask) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + scl_off4(k, 0), a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOff3Tk) + kBlk * (b - 4);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      pa::cp16(cod + k * 256 + swz4(k, c) * 16, a.ckv.kv + (size_t)e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + scl_off4(k, c * 16), a.ckv.sc + (size_t)e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}

__device__ __forceinline__ void issue_q3(const PArgs& a, uint8_t* sm, int r, int p, int cod_st, int tab_slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + (size_t)r * kRowHeads * kHead);
  uint8_t* qdst = sm + kOff3Code + cod_st * kCodeB3;
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(qdst + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + kOff3Tab + tab_slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}

__device__ __forceinline__ void issue_tk3(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + kOff3Tk + i * 16, src + i * 4, true);
}

__device__ __forceinline__ void load_q3(const uint8_t* qsrc, const float2* tb, int dg, uint32_t (&qa)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 16 * dg + 4 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsrc + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void qk_16keys(const uint8_t* cod, const uint8_t* scl, int key0, int dg,
                                          const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = key0 + 8 * j + g;
    if constexpr (FP8) {
      const uint8_t* row = cod + k * 512;
      uint32_t hs = pa::ue8m0_h(scl[scl_off4(k, 4 * dg + t)]);
      hs |= hs << 16;
      const uint4 c0 = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + 0) * 16);
      const uint4 c1 = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + 1) * 16);
      const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
      const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
        pa::mma_f16(acc[j], qa[q], pa::hmul2(pa::e4m3x2_h2(w0[q]), hs), pa::hmul2(pa::e4m3x2_h2(w0[q] >> 16), hs));
#pragma unroll
      for (int q = 0; q < 4; ++q)
        pa::mma_f16(acc[j], qa[4 + q], pa::hmul2(pa::e4m3x2_h2(w1[q]), hs), pa::hmul2(pa::e4m3x2_h2(w1[q] >> 16), hs));
    } else {
      const uint8_t* row = cod + k * 256;
      const uint4 c = *reinterpret_cast<const uint4*>(row + swz4(k, 4 * dg + t) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + scl_off4(k, 8 * dg + 2 * t));
      const uint32_t b0 = e2 & 0xff, b1 = e2 >> 8;
      const uint32_t hs0 = pa::e4m3x2_h2(b0 | (b0 << 8));
      const uint32_t hs1 = pa::e4m3x2_h2(b1 | (b1 << 8));
      const uint32_t ws[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t hs = q < 2 ? hs0 : hs1;
        const uint32_t wd0 = ws[q];
        pa::mma_f16(acc[j], qa[2 * q + 0], pa::hmul2(pa::e2m1x2_h2(wd0), hs),
                    pa::hmul2(pa::e2m1x2_h2(wd0 >> 8), hs));
        const uint32_t wd1 = wd0 >> 16;
        pa::mma_f16(acc[j], qa[2 * q + 1], pa::hmul2(pa::e2m1x2_h2(wd1), hs),
                    pa::hmul2(pa::e2m1x2_h2(wd1 >> 8), hs));
      }
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block3(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                          float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  constexpr int NS = FP8 ? (kWinBlk3 / 16) : (kBlk / 16);
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    uint32_t af[4];
    pa::ldsm_x4(af, ps + (lane & 15) * kPS3 + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[scl_off4(ks[i], 2 * w + (g >> 2))]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        pa::mma_f16(o[n], af, pa::hmul2(pa::e4m3x2_h2(x01), s01), pa::hmul2(pa::e4m3x2_h2(x23), s23));
      }
    } else {
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + swz4(ks[i], c) * 16 + off);
        sb[i] = scl[scl_off4(ks[i], 4 * w + (g >> 1))];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        pa::mma_f16(o[n], af, pa::hmul2(pa::e2m1x2_h2(x01), s01), pa::hmul2(pa::e2m1x2_h2(x23), s23));
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) attn_p_v3_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff3Sx);  // [2 kg][3 slot][2 j][32 lane]
  float* red_m = reinterpret_cast<float*>(sm + kOff3Red);
  float* red_l = red_m + 4 * kHeads;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff3P);
  const int G = gridDim.x;
  const int nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + blockIdx.x);
  int p_nxt = (int)blockIdx.x + G < a.rows ? __ldg(a.pos + blockIdx.x + G) : 0;
  issue_q3(a, sm, blockIdx.x, p_cur, 0, 0);
  issue_block3(a, sm, p_cur, 0, 1);
  if (a.kmax > 0) issue_tk3(a, sm, blockIdx.x);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q3(sm + kOff3Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff3Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = (int)blockIdx.x + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff3Tab + (ri & 1) * kRope * 4);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block3(a, sm, p_cur, b + 1, cur_st ^ 1);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q3(a, sm, r + G, p_nxt, cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk3(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff3Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff3Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff3Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      // Parallel softmax owners:
      // - is_win (32 keys): dg=0 owns keys 16*kg..+15 (2 active softmax warps: slot = kg*2+0)
      // - !is_win (64 keys): dg=0 owns kh=0 (keys 32*kg..+15, slot=kg*2+0), dg=2 owns kh=1 (keys 32*kg+16..+31, slot=kg*2+1)!
      float s_my[2][4];
      const bool is_owner = is_win ? (dg == 0) : ((dg & 1) == 0);
      const int my_slot = kg * 2 + (dg >> 1);
      const int my_kbase = is_win ? (16 * kg) : (32 * kg + 16 * (dg >> 1));

      if (is_win) {
        float s[2][4];
        qk_16keys<true>(cod, scl, 16 * kg, dg, qa, s);
        if (dg > 0) {
          sx4[((kg * 3 + (dg - 1)) * 2 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[((kg * 3 + (dg - 1)) * 2 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          bar_kg(kg);
        } else {
          bar_kg(kg);
#pragma unroll
          for (int d = 0; d < 3; ++d) {
            const float4 o0 = sx4[((kg * 3 + d) * 2 + 0) * 32 + lane];
            const float4 o1 = sx4[((kg * 3 + d) * 2 + 1) * 32 + lane];
            s[0][0] = __fadd_rn(s[0][0], o0.x); s[0][1] = __fadd_rn(s[0][1], o0.y);
            s[0][2] = __fadd_rn(s[0][2], o0.z); s[0][3] = __fadd_rn(s[0][3], o0.w);
            s[1][0] = __fadd_rn(s[1][0], o1.x); s[1][1] = __fadd_rn(s[1][1], o1.y);
            s[1][2] = __fadd_rn(s[1][2], o1.z); s[1][3] = __fadd_rn(s[1][3], o1.w);
          }
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s_my[j][e] = s[j][e];
        }
      } else {
        // kh = 0 -> dg=0 reduces; kh = 1 -> dg=2 reduces! Only 1 bar_sync per kh + 1 reuse sync!
        {
          float s[2][4];
          qk_16keys<false>(cod, scl, 32 * kg, dg, qa, s);
          if (dg != 0) {
            const int sl = dg - 1;
            sx4[((kg * 3 + sl) * 2 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[((kg * 3 + sl) * 2 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
            bar_kg(kg);
          } else {
            bar_kg(kg);
#pragma unroll
            for (int d = 0; d < 3; ++d) {
              const float4 o0 = sx4[((kg * 3 + d) * 2 + 0) * 32 + lane];
              const float4 o1 = sx4[((kg * 3 + d) * 2 + 1) * 32 + lane];
              s[0][0] = __fadd_rn(s[0][0], o0.x); s[0][1] = __fadd_rn(s[0][1], o0.y);
              s[0][2] = __fadd_rn(s[0][2], o0.z); s[0][3] = __fadd_rn(s[0][3], o0.w);
              s[1][0] = __fadd_rn(s[1][0], o1.x); s[1][1] = __fadd_rn(s[1][1], o1.y);
              s[1][2] = __fadd_rn(s[1][2], o1.z); s[1][3] = __fadd_rn(s[1][3], o1.w);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
              for (int e = 0; e < 4; ++e) s_my[j][e] = s[j][e];
          }
          bar_kg(kg);  // dg=0 finished reading sx4 before kh=1 writes sx4
        }
        {
          float s[2][4];
          qk_16keys<false>(cod, scl, 32 * kg + 16, dg, qa, s);
          if (dg != 2) {
            const int sl = (dg < 2) ? dg : 2;  // dg=0->0, dg=1->1, dg=3->2
            sx4[((kg * 3 + sl) * 2 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[((kg * 3 + sl) * 2 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
            bar_kg(kg);
          } else {
            bar_kg(kg);
#pragma unroll
            for (int d = 0; d < 3; ++d) {
              const float4 o0 = sx4[((kg * 3 + d) * 2 + 0) * 32 + lane];
              const float4 o1 = sx4[((kg * 3 + d) * 2 + 1) * 32 + lane];
              s[0][0] = __fadd_rn(s[0][0], o0.x); s[0][1] = __fadd_rn(s[0][1], o0.y);
              s[0][2] = __fadd_rn(s[0][2], o0.z); s[0][3] = __fadd_rn(s[0][3], o0.w);
              s[1][0] = __fadd_rn(s[1][0], o1.x); s[1][1] = __fadd_rn(s[1][1], o1.y);
              s[1][2] = __fadd_rn(s[1][2], o1.z); s[1][3] = __fadd_rn(s[1][3], o1.w);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
              for (int e = 0; e < 4; ++e) s_my[j][e] = s[j][e];
          }
        }
      }

      float mx0 = -INFINITY, mx1 = -INFINITY;
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float p0 = attn::bfround(expf(__fsub_rn(s_my[j][0], mm0))), p1 = attn::bfround(expf(__fsub_rn(s_my[j][1], mm0)));
          const float p2 = attn::bfround(expf(__fsub_rn(s_my[j][2], mm1))), p3 = attn::bfround(expf(__fsub_rn(s_my[j][3], mm1)));
          sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
          sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
          const int col = my_kbase + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          red_l[my_slot * kHeads + g] = sum0;
          red_l[my_slot * kHeads + g + 8] = sum1;
        }
      };

      if (is_owner) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = my_kbase + 8 * j + 2 * t + (e & 1);
            const float sv = val[key] ? __fmul_rn(s_my[j][e], a.scale) : -INFINITY;
            s_my[j][e] = sv;
            if (e < 2) mx0 = fmaxf(mx0, sv);
            else mx1 = fmaxf(mx1, sv);
          }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          red_m[my_slot * kHeads + g] = mx0;
          red_m[my_slot * kHeads + g + 8] = mx1;
        }
        if (b > 0) make_p(m0, m1);
      }

      const float lazy = is_win ? 0.0f : kLazy;
      if (__syncthreads_or(b == 0 || (is_owner && (mx0 > m0 + lazy || mx1 > m1 + lazy)))) {
        float bm0 = fmaxf(red_m[0 * kHeads + g], red_m[2 * kHeads + g]);
        float bm1 = fmaxf(red_m[0 * kHeads + g + 8], red_m[2 * kHeads + g + 8]);
        if (!is_win) {
          bm0 = fmaxf(bm0, fmaxf(red_m[1 * kHeads + g], red_m[3 * kHeads + g]));
          bm1 = fmaxf(bm1, fmaxf(red_m[1 * kHeads + g + 8], red_m[3 * kHeads + g + 8]));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
        l0 = __fmul_rn(l0, al0);
        l1 = __fmul_rn(l1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] = __fmul_rn(o[n][0], al0);
          o[n][1] = __fmul_rn(o[n][1], al0);
          o[n][2] = __fmul_rn(o[n][2], al1);
          o[n][3] = __fmul_rn(o[n][3], al1);
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        l0 = __fadd_rn(l0, __fadd_rn(red_l[0 * kHeads + g], red_l[2 * kHeads + g]));
        l1 = __fadd_rn(l1, __fadd_rn(red_l[0 * kHeads + g + 8], red_l[2 * kHeads + g + 8]));
        pv_block3<true>(cod, scl, ps, w, o);
      } else {
        l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[0 * kHeads + g], red_l[1 * kHeads + g]),
                                               red_l[2 * kHeads + g]), red_l[3 * kHeads + g]));
        l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[0 * kHeads + g + 8], red_l[1 * kHeads + g + 8]),
                                               red_l[2 * kHeads + g + 8]), red_l[3 * kHeads + g + 8]));
        pv_block3<false>(cod, scl, ps, w, o);
      }

      if (b == a.nb - 1) {
        const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + g), m0)));
        const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + g + 8), m1)));
        const int dbase = 64 * w + 16 * t;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh], dd), __fdiv_rn(o[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
            wv[4 + i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh + 1], dd), __fdiv_rn(o[2 * i + 1][2 * hh + 1], dd),
                                    dbase + 8 + 2 * i, tb);
          }
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
        }
      } else {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = p_nxt;
      p_nxt = (r + 2 * G < a.rows) ? __ldg(a.pos + r + 2 * G) : 0;
      issue_block3(a, sm, p_cur, 0, cur_st);
      pa::cp_commit();
      load_q3(sm + kOff3Code + (cur_st ^ 1) * kCodeB3, reinterpret_cast<const float2*>(sm + kOff3Tab + ((ri + 1) & 1) * kRope * 4), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}


// ===================================================================================================
// V3.2: Zero-extra-barrier all-8-warp softmax + pipelined QK/PV 2-CTA/SM sparse attention (attn_p_v32_kernel)
// - 8 single-float4 sx4 slots/kg (8,192 B) with zero-barrier kh=0->kh=1 slot reuse by dg=0,1!
// - red_m/red_l (256 B each) aliased into dead kh=0-only sx4 slots (sl=2, sl=5) -> kSmem32 = 50,048 B <= 50,176 B!
// - All 8 warps reduce & run softmax/make_p in parallel (4 warps for window, 8 warps for FP4) -> s_my[4] (4 regs)!
// - Fast sm_121a unpack: e2m1_b0/e2m1_b2 (.B2 zero-shift), hmul2_lo/hmul2_hi (.H0_H0/.H1_H1), lop3_sel_nibble!
// - Software-pipelined pv_block32 across s-steps (in-place v/sb prefetch) & 2-deep (b0,b1) double-buffering across n!
// - Strictly lossless (exact expf, bfround, __fdiv_rn, lazy = is_win ? 0.0f : kLazy), static bar.sync 1/2 (3 barriers).
// ===================================================================================================
constexpr int kOff32Code  = 0;                                   // 32,768 B
constexpr int kOff32Scl   = kOff32Code  + 2 * kCodeB3;           //  4,096 B
constexpr int kOff32Valid = kOff32Scl   + 2 * kSclB3;            //    128 B
constexpr int kOff32Tk    = kOff32Valid + 2 * kBlk;              //  2,048 B
constexpr int kOff32Tab   = kOff32Tk    + kMaxK * 4;             //    512 B
constexpr int kOff32P     = kOff32Tab   + 2 * (kRope / 2) * 8;   //  2,304 B
constexpr int kOff32Sx    = kOff32P     + kHeads * kPS3 * 2;     //  8,192 B: float4[2 kg][8 slot][32 lane]
constexpr int kSmem32     = kOff32Sx    + 2 * 8 * 32 * 16;       // 50,048 B
static_assert(kSmem32 == 50048 && kSmem32 <= 50176 && 2 * kSmem32 <= 101376, "2 CTAs/SM on GB10");
static_assert(kOff32Code == kOff3Code && kOff32Scl == kOff3Scl && kOff32Valid == kOff3Valid && kOff32Tk == kOff3Tk,
              "shared offsets with issue_block3/issue_tk3");

__device__ __forceinline__ uint32_t e2m1_b0(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; .reg .b8 b0; mov.b32 {h0, h1}, %1; cvt.u8.u16 b0, h0; cvt.rn.f16x2.e2m1x2 %0, b0;}"
      : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1_b2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; .reg .b8 b2; mov.b32 {h0, h1}, %1; cvt.u8.u16 b2, h1; cvt.rn.f16x2.e2m1x2 %0, b2;}"
      : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_h0(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; mov.b32 {h0, h1}, %1; cvt.rn.f16x2.e4m3x2 %0, h0;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_h1(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; mov.b32 {h0, h1}, %1; cvt.rn.f16x2.e4m3x2 %0, h1;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s01) {
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), __low2half2(*reinterpret_cast<const __half2*>(&s01)));
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s01) {
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), __high2half2(*reinterpret_cast<const __half2*>(&s01)));
  return *reinterpret_cast<uint32_t*>(&h);
}
// (a & 0x0F0F0F0F) | (b & 0xF0F0F0F0): 1-instruction LOP3 (truth table 0xE4 = (A & C) | (B & ~C))
__device__ __forceinline__ uint32_t lop3_sel_nibble(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, 0x0F0F0F0F, 0xE4;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ void issue_q32(const PArgs& a, uint8_t* sm, int r, int p, int cod_st, int tab_slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + (size_t)r * kRowHeads * kHead);
  uint8_t* qdst = sm + kOff32Code + cod_st * kCodeB3;
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(qdst + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + kOff32Tab + tab_slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}

template <bool FP8>
__device__ __forceinline__ void qk_16keys_v32(const uint8_t* cod, const uint8_t* scl, int key0, int dg,
                                              const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  if constexpr (FP8) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      const int k = key0 + 8 * j + g;
      const uint8_t* row = cod + k * 512;
      uint32_t hs = pa::ue8m0_h(scl[scl_off4(k, 4 * dg + t)]);
      hs |= hs << 16;
      const uint4 c0 = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + 0) * 16);
      const uint4 c1 = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + 1) * 16);
      const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
      const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
      for (int q = 0; q < 4; ++q)
        pa::mma_f16(acc[j], qa[q], pa::hmul2(e4m3_h0(w0[q]), hs), pa::hmul2(e4m3_h1(w0[q]), hs));
#pragma unroll
      for (int q = 0; q < 4; ++q)
        pa::mma_f16(acc[j], qa[4 + q], pa::hmul2(e4m3_h0(w1[q]), hs), pa::hmul2(e4m3_h1(w1[q]), hs));
    }
  } else {
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
    const int k0 = key0 + g, k1 = key0 + 8 + g;
    const uint4 c0 = *reinterpret_cast<const uint4*>(cod + k0 * 256 + swz4(k0, 4 * dg + t) * 16);
    const uint4 c1 = *reinterpret_cast<const uint4*>(cod + k1 * 256 + swz4(k1, 4 * dg + t) * 16);
    const uint32_t e20 = *reinterpret_cast<const uint16_t*>(scl + scl_off4(k0, 8 * dg + 2 * t));
    const uint32_t e21 = *reinterpret_cast<const uint16_t*>(scl + scl_off4(k1, 8 * dg + 2 * t));
    const uint32_t hs0 = pa::e4m3x2_h2(e20);
    const uint32_t hs1 = pa::e4m3x2_h2(e21);
    const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
    const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t v0 = w0[q], v0s = v0 >> 8;
      const uint32_t v1 = w1[q], v1s = v1 >> 8;
      const uint32_t a0 = (q < 2) ? hmul2_lo(e2m1_b0(v0), hs0)  : hmul2_hi(e2m1_b0(v0), hs0);
      const uint32_t a1 = (q < 2) ? hmul2_lo(e2m1_b0(v0s), hs0) : hmul2_hi(e2m1_b0(v0s), hs0);
      const uint32_t b0 = (q < 2) ? hmul2_lo(e2m1_b0(v1), hs1)  : hmul2_hi(e2m1_b0(v1), hs1);
      const uint32_t b1 = (q < 2) ? hmul2_lo(e2m1_b0(v1s), hs1) : hmul2_hi(e2m1_b0(v1s), hs1);
      pa::mma_f16(acc[0], qa[2 * q + 0], a0, a1);
      const uint32_t c0b = (q < 2) ? hmul2_lo(e2m1_b2(v0), hs0)  : hmul2_hi(e2m1_b2(v0), hs0);
      const uint32_t c1b = (q < 2) ? hmul2_lo(e2m1_b2(v0s), hs0) : hmul2_hi(e2m1_b2(v0s), hs0);
      pa::mma_f16(acc[1], qa[2 * q + 0], b0, b1);
      const uint32_t d0b = (q < 2) ? hmul2_lo(e2m1_b2(v1), hs1)  : hmul2_hi(e2m1_b2(v1), hs1);
      const uint32_t d1b = (q < 2) ? hmul2_lo(e2m1_b2(v1s), hs1) : hmul2_hi(e2m1_b2(v1s), hs1);
      pa::mma_f16(acc[0], qa[2 * q + 1], c0b, c1b);
      pa::mma_f16(acc[1], qa[2 * q + 1], d0b, d1b);
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block32(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                           float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kPS3 + (lane >> 4) * 8;
  if constexpr (FP8) {
    const int c = 4 * w + (g >> 1), off = (g & 1) * 8, sc_c = 2 * w + (g >> 2);
    auto load_fp8 = [&](int s, uint2 (&v)[4], uint32_t (&sc)[4]) {
      const int k0 = 16 * s + 2 * t;
      const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[scl_off4(ks[i], sc_c)]);
      }
    };
    uint32_t af[4];
    uint2 v[4];
    uint32_t sc[4];
    pa::ldsm_x4(af, ps_base);
    load_fp8(0, v, sc);
#pragma unroll
    for (int s = 0; s < kWinBlk3 / 16; ++s) {
      const uint32_t s01 = sc[0] | (sc[1] << 16), s23 = sc[2] | (sc[3] << 16);
      uint32_t b0a = pa::hmul2(pa::e4m3x2_h2(__byte_perm(v[0].x, v[1].x, 0x40)), s01);
      uint32_t b1a = pa::hmul2(pa::e4m3x2_h2(__byte_perm(v[2].x, v[3].x, 0x40)), s23);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t b0n = 0, b1n = 0;
        if (n + 1 < 8) {
          const int nn = n + 1;
          const uint32_t sel = (nn & 3) | ((4 + (nn & 3)) << 4);
          b0n = pa::hmul2(pa::e4m3x2_h2(__byte_perm(nn < 4 ? v[0].x : v[0].y, nn < 4 ? v[1].x : v[1].y, sel)), s01);
          b1n = pa::hmul2(pa::e4m3x2_h2(__byte_perm(nn < 4 ? v[2].x : v[2].y, nn < 4 ? v[3].x : v[3].y, sel)), s23);
        } else if (s + 1 < kWinBlk3 / 16) {
          load_fp8(s + 1, v, sc);
        }
        pa::mma_f16(o[n], af, b0a, b1a);
        b0a = b0n;
        b1a = b1n;
      }
      if (s + 1 < kWinBlk3 / 16) pa::ldsm_x4(af, ps_base + 16 * (s + 1));
    }
  } else {
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_c = 4 * w + (g >> 1);
    auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
      const int k0 = 16 * s + 2 * t;
      const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + swz4(ks[i], c) * 16 + off);
        sb[i] = scl[scl_off4(ks[i], sc_c)];
      }
    };
    uint32_t af[4];
    uint32_t v[4], sb[4];
    pa::ldsm_x4(af, ps_base);
    load_fp4(0, v, sb);
#pragma unroll
    for (int s = 0; s < kBlk / 16; ++s) {
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | (sb[1] << 8));
      const uint32_t s23 = pa::e4m3x2_h2(sb[2] | (sb[3] << 8));
      uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
      uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
      uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
      uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
      // v[0..3] and sb[0..3] are now dead: prefetch next s-step in-place at 0 extra regs!
      if (s + 1 < kBlk / 16) load_fp4(s + 1, v, sb);

      // 2-deep (b0,b1) pipelined MMA schedule over n = {0, 4, 2, 6, 1, 5, 3, 7} using .B0/.B2 + in-place >>= 8
      uint32_t b0a = pa::hmul2(e2m1_b0(e01), s01), b1a = pa::hmul2(e2m1_b0(e23), s23);
      uint32_t b0b = pa::hmul2(e2m1_b2(e01), s01), b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o[0], af, b0a, b1a);
      e01 >>= 8;
      e23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(e01), s01);
      b1a = pa::hmul2(e2m1_b0(e23), s23);
      pa::mma_f16(o[4], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(e01), s01);
      b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o[2], af, b0a, b1a);
      b0a = pa::hmul2(e2m1_b0(o01), s01);
      b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o[6], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01);
      b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o[1], af, b0a, b1a);
      o01 >>= 8;
      o23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(o01), s01);
      b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o[5], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01);
      b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o[3], af, b0a, b1a);
      uint32_t af_nxt[4];
      if (s + 1 < kBlk / 16) pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
      pa::mma_f16(o[7], af, b0b, b1b);
      if (s + 1 < kBlk / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) attn_p_v32_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff32Sx);  // [2 kg][8 slot][32 lane]
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff32P);
  auto red_m_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (dgi >> 1) * kHeads;
  };
  auto red_l_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (2 + (dgi >> 1)) * kHeads;
  };
  const int G = gridDim.x;
  const int nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + blockIdx.x);
  int p_nxt = (int)blockIdx.x + G < a.rows ? __ldg(a.pos + blockIdx.x + G) : 0;
  issue_q32(a, sm, blockIdx.x, p_cur, 0, 0);
  issue_block3(a, sm, p_cur, 0, 1);
  if (a.kmax > 0) issue_tk3(a, sm, blockIdx.x);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q3(sm + kOff32Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff32Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = (int)blockIdx.x + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff32Tab + (ri & 1) * kRope * 4);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block3(a, sm, p_cur, b + 1, cur_st ^ 1);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q32(a, sm, r + G, p_nxt, cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk3(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff32Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff32Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff32Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      const bool is_owner = is_win ? (dg < 2) : true;
      const int my_kbase = is_win ? (16 * kg + 8 * dg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = __fadd_rn(__fadd_rn(self[0], o0.x), __fadd_rn(o1.x, o2.x));
        dst[1] = __fadd_rn(__fadd_rn(self[1], o0.y), __fadd_rn(o1.y, o2.y));
        dst[2] = __fadd_rn(__fadd_rn(self[2], o0.z), __fadd_rn(o1.z, o2.z));
        dst[3] = __fadd_rn(__fadd_rn(self[3], o0.w), __fadd_rn(o1.w, o2.w));
      };

      if (is_win) {
        float s[2][4];
        qk_16keys_v32<true>(cod, scl, 16 * kg, dg, qa, s);
        if (dg == 0) {
          sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else if (dg == 1) {
          sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        } else if (dg == 2) {
          sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else {
          sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_kg(kg);
        if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
        else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
      } else {
        // kh = 0: dg=0 owns j=0 (sl 0,1,2), dg=1 owns j=1 (sl 3,4,5)
        {
          float s[2][4];
          qk_16keys_v32<false>(cod, scl, 32 * kg, dg, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        // kh = 1 (ZERO barrier before this!): dg=0 reuses sl 0,1; dg=1 reuses sl 3,4; dg=2->sl 6; dg=3->sl 7!
        {
          float s[2][4];
          qk_16keys_v32<false>(cod, scl, 32 * kg + 16, dg, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      float mx0 = -INFINITY, mx1 = -INFINITY;
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        const float p0 = attn::bfround(expf(__fsub_rn(s_my[0], mm0)));
        const float p1 = attn::bfround(expf(__fsub_rn(s_my[1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s_my[2], mm1)));
        const float p3 = attn::bfround(expf(__fsub_rn(s_my[3], mm1)));
        float sum0 = __fadd_rn(p0, p1), sum1 = __fadd_rn(p2, p3);
        const int col = my_kbase + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          float* rl = red_l_ptr(kg, dg);
          rl[g] = sum0;
          rl[g + 8] = sum1;
        }
      };

      if (is_owner) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = my_kbase + 2 * t + (e & 1);
          const float sv = val[key] ? __fmul_rn(s_my[e], a.scale) : -INFINITY;
          s_my[e] = sv;
          if (e < 2) mx0 = fmaxf(mx0, sv);
          else mx1 = fmaxf(mx1, sv);
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          float* rm = red_m_ptr(kg, dg);
          rm[g] = mx0;
          rm[g + 8] = mx1;
        }
        if (b > 0) make_p(m0, m1);
      }

      const float lazy = is_win ? 0.0f : kLazy;
      if (__syncthreads_or(b == 0 || (is_owner && (mx0 > m0 + lazy || mx1 > m1 + lazy)))) {
        float bm0 = fmaxf(fmaxf(red_m_ptr(0, 0)[g], red_m_ptr(0, 1)[g]),
                          fmaxf(red_m_ptr(1, 0)[g], red_m_ptr(1, 1)[g]));
        float bm1 = fmaxf(fmaxf(red_m_ptr(0, 0)[g + 8], red_m_ptr(0, 1)[g + 8]),
                          fmaxf(red_m_ptr(1, 0)[g + 8], red_m_ptr(1, 1)[g + 8]));
        if (!is_win) {
          bm0 = fmaxf(bm0, fmaxf(fmaxf(red_m_ptr(0, 2)[g], red_m_ptr(0, 3)[g]),
                                 fmaxf(red_m_ptr(1, 2)[g], red_m_ptr(1, 3)[g])));
          bm1 = fmaxf(bm1, fmaxf(fmaxf(red_m_ptr(0, 2)[g + 8], red_m_ptr(0, 3)[g + 8]),
                                 fmaxf(red_m_ptr(1, 2)[g + 8], red_m_ptr(1, 3)[g + 8])));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
        l0 = __fmul_rn(l0, al0);
        l1 = __fmul_rn(l1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] = __fmul_rn(o[n][0], al0);
          o[n][1] = __fmul_rn(o[n][1], al0);
          o[n][2] = __fmul_rn(o[n][2], al1);
          o[n][3] = __fmul_rn(o[n][3], al1);
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        const float s0 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                   __fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]));
        const float s1 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                   __fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]));
        l0 = __fadd_rn(l0, s0);
        l1 = __fadd_rn(l1, s1);
        pv_block32<true>(cod, scl, ps, w, o);
      } else {
        const float s0a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                    __fadd_rn(red_l_ptr(0, 2)[g], red_l_ptr(0, 3)[g]));
        const float s0b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]),
                                    __fadd_rn(red_l_ptr(1, 2)[g], red_l_ptr(1, 3)[g]));
        const float s1a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(0, 2)[g + 8], red_l_ptr(0, 3)[g + 8]));
        const float s1b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(1, 2)[g + 8], red_l_ptr(1, 3)[g + 8]));
        l0 = __fadd_rn(l0, __fadd_rn(s0a, s0b));
        l1 = __fadd_rn(l1, __fadd_rn(s1a, s1b));
        pv_block32<false>(cod, scl, ps, w, o);
      }

      if (b == a.nb - 1) {
        const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + g), m0)));
        const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + g + 8), m1)));
        const int dbase = 64 * w + 16 * t;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh], dd), __fdiv_rn(o[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
            wv[4 + i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh + 1], dd), __fdiv_rn(o[2 * i + 1][2 * hh + 1], dd),
                                    dbase + 8 + 2 * i, tb);
          }
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
        }
      } else {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = p_nxt;
      p_nxt = (r + 2 * G < a.rows) ? __ldg(a.pos + r + 2 * G) : 0;
      issue_block3(a, sm, p_cur, 0, cur_st);
      pa::cp_commit();
      load_q3(sm + kOff32Code + (cur_st ^ 1) * kCodeB3, reinterpret_cast<const float2*>(sm + kOff32Tab + ((ri + 1) & 1) * kRope * 4), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}


// ===================================================================================================
// V3.3: Zero-bank-conflict + ping-pong MMA-scheduled 2-CTA/SM sparse attention (attn_p_v33_kernel)
// Fixes ALL 4.04M ncu bank conflicts & 20.9% stalled_wait found in V3.2:
// 1. qswz33: XOR bit 1 by (h&1) -> 0 bank conflicts on load_q33 & issue_q33 (was 2-way on every load_q3!).
// 2. Padded tb (+16B gap after idx 15, 288B/slot) -> 0 bank conflicts in load_q33 & finish_pair33.
// 3. issue_block33: warp-shuffle val[k] -> single lane==0 uint16_t store (0 STS.U8 store conflicts!).
// 4. All scl & val loads promoted to 32-bit aligned exact-address LDS.32 broadcast + PRMT (0 sub-word conflicts!).
// 5. Strict 2-deep ping-pong (p0,p1)<->(q0,q1) with volatile mma_f16_v across ALL 16 QK MMAs & 32 PV MMAs:
//    breaks the HMUL2 st=7 -> HMMA st=8 dependency chain in qk_16keys & pv_block!
// 6. kSmem33 = 50,112 B <= 50,176 B (49 KiB), static bar.sync 1/2 (3 barriers), <= 128 regs, STACK:0 -> 2 CTAs/SM!
// ===================================================================================================
constexpr int kTabStride33 = 288;                                // 32*8B + 16B gap + 16B align
constexpr int kOff33Code  = 0;                                   // 32,768 B
constexpr int kOff33Scl   = kOff33Code  + 2 * kCodeB3;           //  4,096 B
constexpr int kOff33Valid = kOff33Scl   + 2 * kSclB3;            //    128 B
constexpr int kOff33Tk    = kOff33Valid + 2 * kBlk;              //  2,048 B
constexpr int kOff33Tab   = kOff33Tk    + kMaxK * 4;             //    576 B (2 * 288 B)
constexpr int kOff33P     = kOff33Tab   + 2 * kTabStride33;      //  2,304 B
constexpr int kOff33Sx    = kOff33P     + kHeads * kPS3 * 2;     //  8,192 B: float4[2 kg][8 slot][32 lane]
constexpr int kSmem33     = kOff33Sx    + 2 * 8 * 32 * 16;       // 50,112 B
static_assert(kSmem33 == 50112 && kSmem33 <= 50176 && 2 * kSmem33 <= 101376, "2 CTAs/SM on GB10");
static_assert(kOff33Code == kOff3Code && kOff33Scl == kOff3Scl && kOff33Valid == kOff3Valid && kOff33Tk == kOff3Tk,
              "shared offsets with issue_tk3");

__device__ __forceinline__ int qswz33(int h, int c) { return c ^ (((c >> 3) ^ ((h & 1) << 1)) & 7); }
__device__ __forceinline__ float2 tb_at33(const float2* tb, int idx) { return tb[idx + ((idx >> 4) << 1)]; }

// Paired MMA: forces ptxas to keep 2 independent accumulators & 2 pre-unpacked B pairs live simultaneously!
__device__ __forceinline__ void mma2_f16(float (&d0)[4], float (&d1)[4], const uint32_t (&a)[4],
                                         uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
      : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
        "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01), "r"(b10), "r"(b11));
}
__device__ __forceinline__ void mma_f16_v(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t finish_pair33(float x0, float x1, int d, const float2* tb) {
  if (d >= kHead - kRope) {
    const float2 cs = tb_at33(tb, (d - (kHead - kRope)) / 2);
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  return (__float_as_uint(x0) >> 16) | (__float_as_uint(x1) & 0xffff0000u);
}

__device__ __forceinline__ void issue_block33(const PArgs& a, uint8_t* sm, int p, int b, int st) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint8_t* cod = sm + kOff33Code + st * kCodeB3;
  uint8_t* scl = sm + kOff33Scl + st * kSclB3;
  uint8_t* val = sm + kOff33Valid + st * kBlk;
  if (b < 4) {
    const int c = lane;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = w + 8 * it, kp = p - (kWindow - 1) + kWinBlk3 * b + k;
      const bool ok = kp >= a.win_lo;
      const size_t slot = ok ? (size_t)((kp - a.win.base) & a.win.mask) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + scl_off4(k, 0), a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOff33Tk) + kBlk * (b - 4);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
    uint32_t ok_bits = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      pa::cp16(cod + k * 256 + swz4(k, c) * 16, a.ckv.kv + (size_t)e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + scl_off4(k, c * 16), a.ckv.sc + (size_t)e * 32 + c * 16, ok);
      if (ok) ok_bits |= (1u << it);
    }
    // Single-lane uint16_t write per warp -> 0 STS.U8 bank conflicts!
    const uint32_t ok_hi = __shfl_xor_sync(0xffffffffu, ok_bits, 16);
    if (lane == 0) {
      uint16_t* val16 = reinterpret_cast<uint16_t*>(val);
#pragma unroll
      for (int it = 0; it < 4; ++it)
        val16[w + 8 * it] = (uint16_t)(((ok_bits >> it) & 1u) | (((ok_hi >> it) & 1u) << 8));
    }
  }
}

__device__ __forceinline__ void issue_q33(const PArgs& a, uint8_t* sm, int r, int p, int cod_st, int tab_slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + (size_t)r * kRowHeads * kHead);
  uint8_t* qdst = sm + kOff33Code + cod_st * kCodeB3;
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(qdst + (i >> 6) * 1024 + qswz33(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4) {
    const int dst_c = threadIdx.x + (threadIdx.x >= 8 ? 1 : 0);
    pa::cp16(sm + kOff33Tab + tab_slot * kTabStride33 + dst_c * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
  }
}

__device__ __forceinline__ void load_q33(const uint8_t* qsrc, const float2* tb, int dg, uint32_t (&qa)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 16 * dg + 4 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsrc + h * 1024 + qswz33(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb_at33(tb, (d0 - (kHead - kRope)) / 2 + j);
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void qk_16keys_v33(const uint8_t* cod, const uint8_t* scl, int key0, int dg,
                                              const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  if constexpr (FP8) {
    // 4-way interleaved accumulators (j=0/1 x c0/c1) break 16-cycle HMMA RAW latency!
    float a0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float a1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int k0 = key0 + g, k1 = key0 + 8 + g;
    const uint8_t* r0 = cod + k0 * 512;
    const uint8_t* r1 = cod + k1 * 512;
    const uint32_t scw0 = *reinterpret_cast<const uint32_t*>(scl + scl_off4(k0, 4 * dg));
    const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(scl + scl_off4(k1, 4 * dg));
    uint32_t hs0 = pa::ue8m0_h((scw0 >> (t * 8)) & 0xFFu); hs0 |= hs0 << 16;
    uint32_t hs1 = pa::ue8m0_h((scw1 >> (t * 8)) & 0xFFu); hs1 |= hs1 << 16;
    const uint4 c00 = *reinterpret_cast<const uint4*>(r0 + swz(k0, 8 * dg + 2 * t + 0) * 16);
    const uint4 c10 = *reinterpret_cast<const uint4*>(r1 + swz(k1, 8 * dg + 2 * t + 0) * 16);
    const uint4 c01 = *reinterpret_cast<const uint4*>(r0 + swz(k0, 8 * dg + 2 * t + 1) * 16);
    const uint4 c11 = *reinterpret_cast<const uint4*>(r1 + swz(k1, 8 * dg + 2 * t + 1) * 16);
    const uint32_t w00[4] = {c00.x, c00.y, c00.z, c00.w};
    const uint32_t w10[4] = {c10.x, c10.y, c10.z, c10.w};
    const uint32_t w01[4] = {c01.x, c01.y, c01.z, c01.w};
    const uint32_t w11[4] = {c11.x, c11.y, c11.z, c11.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      mma2_f16(a0[0], a0[1], qa[q],
               pa::hmul2(e4m3_h0(w00[q]), hs0), pa::hmul2(e4m3_h1(w00[q]), hs0),
               pa::hmul2(e4m3_h0(w10[q]), hs1), pa::hmul2(e4m3_h1(w10[q]), hs1));
      mma2_f16(a1[0], a1[1], qa[4 + q],
               pa::hmul2(e4m3_h0(w01[q]), hs0), pa::hmul2(e4m3_h1(w01[q]), hs0),
               pa::hmul2(e4m3_h0(w11[q]), hs1), pa::hmul2(e4m3_h1(w11[q]), hs1));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = __fadd_rn(a0[j][e], a1[j][e]);
  } else {
    // 4-way interleaved accumulators (a0 = q=0..1, a1 = q=2..3) eliminate 16-cycle HMMA RAW stalls!
    float a0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float a1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int k0 = key0 + g, k1 = key0 + 8 + g;
    const uint4 c0 = *reinterpret_cast<const uint4*>(cod + k0 * 256 + swz4(k0, 4 * dg + t) * 16);
    const uint4 c1 = *reinterpret_cast<const uint4*>(cod + k1 * 256 + swz4(k1, 4 * dg + t) * 16);
    const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(scl + scl_off4(k0, 8 * dg + (t & 2) * 2));
    const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(scl + scl_off4(k1, 8 * dg + (t & 2) * 2));
    const uint32_t sh = (t & 1) << 4;
    const uint32_t hs0 = pa::e4m3x2_h2(sc0 >> sh);
    const uint32_t hs1 = pa::e4m3x2_h2(sc1 >> sh);
    const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
    const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t u0 = w0[q],     u0s = u0 >> 8;
      const uint32_t u1 = w1[q],     u1s = u1 >> 8;
      const uint32_t v0 = w0[q + 2], v0s = v0 >> 8;
      const uint32_t v1 = w1[q + 2], v1s = v1 >> 8;
      mma2_f16(a0[0], a0[1], qa[2 * q + 0],
               hmul2_lo(e2m1_b0(u0), hs0), hmul2_lo(e2m1_b0(u0s), hs0),
               hmul2_lo(e2m1_b0(u1), hs1), hmul2_lo(e2m1_b0(u1s), hs1));
      mma2_f16(a1[0], a1[1], qa[2 * q + 4],
               hmul2_hi(e2m1_b0(v0), hs0), hmul2_hi(e2m1_b0(v0s), hs0),
               hmul2_hi(e2m1_b0(v1), hs1), hmul2_hi(e2m1_b0(v1s), hs1));
      mma2_f16(a0[0], a0[1], qa[2 * q + 1],
               hmul2_lo(e2m1_b2(u0), hs0), hmul2_lo(e2m1_b2(u0s), hs0),
               hmul2_lo(e2m1_b2(u1), hs1), hmul2_lo(e2m1_b2(u1s), hs1));
      mma2_f16(a1[0], a1[1], qa[2 * q + 5],
               hmul2_hi(e2m1_b2(v0), hs0), hmul2_hi(e2m1_b2(v0s), hs0),
               hmul2_hi(e2m1_b2(v1), hs1), hmul2_hi(e2m1_b2(v1s), hs1));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = __fadd_rn(a0[j][e], a1[j][e]);
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block33(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                           float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kPS3 + (lane >> 4) * 8;
  if constexpr (FP8) {
    const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
    const int sc_w = 4 * (w >> 1), sc_sh = ((w & 1) * 2 + (g >> 2)) * 8;
    auto load_fp8 = [&](int s, uint2 (&v)[4], uint32_t (&sc)[4]) {
      const int k0 = 16 * s + 2 * t;
      const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        const uint32_t sw = *reinterpret_cast<const uint32_t*>(scl + scl_off4(ks[i], sc_w));
        sc[i] = pa::ue8m0_h((sw >> sc_sh) & 0xFFu);
      }
    };
    uint32_t af[4];
    uint2 v[4];
    uint32_t sc[4];
    pa::ldsm_x4(af, ps_base);
    load_fp8(0, v, sc);
#pragma unroll
    for (int s = 0; s < kWinBlk3 / 16; ++s) {
      const uint32_t s01 = sc[0] | (sc[1] << 16), s23 = sc[2] | (sc[3] << 16);
      uint32_t b0a = pa::hmul2(pa::e4m3x2_h2(__byte_perm(v[0].x, v[1].x, 0x40)), s01);
      uint32_t b1a = pa::hmul2(pa::e4m3x2_h2(__byte_perm(v[2].x, v[3].x, 0x40)), s23);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t b0n = 0, b1n = 0;
        if (n + 1 < 8) {
          const int nn = n + 1;
          const uint32_t sel = (nn & 3) | ((4 + (nn & 3)) << 4);
          b0n = pa::hmul2(pa::e4m3x2_h2(__byte_perm(nn < 4 ? v[0].x : v[0].y, nn < 4 ? v[1].x : v[1].y, sel)), s01);
          b1n = pa::hmul2(pa::e4m3x2_h2(__byte_perm(nn < 4 ? v[2].x : v[2].y, nn < 4 ? v[3].x : v[3].y, sel)), s23);
        } else if (s + 1 < kWinBlk3 / 16) {
          load_fp8(s + 1, v, sc);
        }
        mma_f16_v(o[n], af, b0a, b1a);
        b0a = b0n;
        b1a = b1n;
      }
      if (s + 1 < kWinBlk3 / 16) pa::ldsm_x4(af, ps_base + 16 * (s + 1));
    }
  } else {
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_w = 4 * w;
    const uint32_t sc_sel = (uint32_t)(g >> 1) | ((uint32_t)(4 + (g >> 1)) << 4);
    auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
      const int k0 = 16 * s + 2 * t;
      const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + swz4(ks[i], c) * 16 + off);
        // Exact 32-bit broadcast LDS.32 across all 8 g-lanes (0 sub-word bank conflicts!)
        sb[i] = *reinterpret_cast<const uint32_t*>(scl + scl_off4(ks[i], sc_w));
      }
    };
    uint32_t af[4];
    uint32_t v[4], sb[4];
    pa::ldsm_x4(af, ps_base);
    load_fp4(0, v, sb);
#pragma unroll
    for (int s = 0; s < kBlk / 16; ++s) {
      const uint32_t s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
      const uint32_t s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
      uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
      uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
      uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
      uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
      if (s + 1 < kBlk / 16) load_fp4(s + 1, v, sb);

      // Paired mma2_f16 across n = {0,4}, {2,6}, {1,5}, {3,7}: forces 2x unpack ILP before each MMA pair!
      mma2_f16(o[0], o[4], af,
               pa::hmul2(e2m1_b0(e01), s01), pa::hmul2(e2m1_b0(e23), s23),
               pa::hmul2(e2m1_b2(e01), s01), pa::hmul2(e2m1_b2(e23), s23));
      e01 >>= 8;
      e23 >>= 8;
      mma2_f16(o[2], o[6], af,
               pa::hmul2(e2m1_b0(e01), s01), pa::hmul2(e2m1_b0(e23), s23),
               pa::hmul2(e2m1_b2(e01), s01), pa::hmul2(e2m1_b2(e23), s23));
      mma2_f16(o[1], o[5], af,
               pa::hmul2(e2m1_b0(o01), s01), pa::hmul2(e2m1_b0(o23), s23),
               pa::hmul2(e2m1_b2(o01), s01), pa::hmul2(e2m1_b2(o23), s23));
      o01 >>= 8;
      o23 >>= 8;
      const uint32_t b30 = pa::hmul2(e2m1_b0(o01), s01), b31 = pa::hmul2(e2m1_b0(o23), s23);
      const uint32_t b70 = pa::hmul2(e2m1_b2(o01), s01), b71 = pa::hmul2(e2m1_b2(o23), s23);
      uint32_t af_nxt[4];
      if (s + 1 < kBlk / 16) pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
      mma2_f16(o[3], o[7], af, b30, b31, b70, b71);
      if (s + 1 < kBlk / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2) attn_p_v33_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff33Sx);  // [2 kg][8 slot][32 lane]
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff33P);
  auto red_m_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (dgi >> 1) * kHeads;
  };
  auto red_l_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (2 + (dgi >> 1)) * kHeads;
  };
  const int G = gridDim.x;
  const int nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + blockIdx.x);
  int p_nxt = (int)blockIdx.x + G < a.rows ? __ldg(a.pos + blockIdx.x + G) : 0;
  issue_q33(a, sm, blockIdx.x, p_cur, 0, 0);
  issue_block33(a, sm, p_cur, 0, 1);
  if (a.kmax > 0) issue_tk3(a, sm, blockIdx.x);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q33(sm + kOff33Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff33Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = (int)blockIdx.x + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff33Tab + (ri & 1) * kTabStride33);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block33(a, sm, p_cur, b + 1, cur_st ^ 1);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q33(a, sm, r + G, p_nxt, cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk3(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff33Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff33Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff33Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      const bool is_owner = is_win ? (dg < 2) : true;
      const int my_kbase = is_win ? (16 * kg + 8 * dg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = __fadd_rn(__fadd_rn(self[0], o0.x), __fadd_rn(o1.x, o2.x));
        dst[1] = __fadd_rn(__fadd_rn(self[1], o0.y), __fadd_rn(o1.y, o2.y));
        dst[2] = __fadd_rn(__fadd_rn(self[2], o0.z), __fadd_rn(o1.z, o2.z));
        dst[3] = __fadd_rn(__fadd_rn(self[3], o0.w), __fadd_rn(o1.w, o2.w));
      };

      if (is_win) {
        float s[2][4];
        qk_16keys_v33<true>(cod, scl, 16 * kg, dg, qa, s);
        if (dg == 0) {
          sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else if (dg == 1) {
          sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        } else if (dg == 2) {
          sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else {
          sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_kg(kg);
        if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
        else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
      } else {
        {
          float s[2][4];
          qk_16keys_v33<false>(cod, scl, 32 * kg, dg, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        {
          float s[2][4];
          qk_16keys_v33<false>(cod, scl, 32 * kg + 16, dg, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      float mx0 = -INFINITY, mx1 = -INFINITY;
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        const float p0 = attn::bfround(expf(__fsub_rn(s_my[0], mm0)));
        const float p1 = attn::bfround(expf(__fsub_rn(s_my[1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s_my[2], mm1)));
        const float p3 = attn::bfround(expf(__fsub_rn(s_my[3], mm1)));
        float sum0 = __fadd_rn(p0, p1), sum1 = __fadd_rn(p2, p3);
        const int col = my_kbase + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          float* rl = red_l_ptr(kg, dg);
          rl[g] = sum0;
          rl[g + 8] = sum1;
        }
      };

      if (is_owner) {
        // Exact 32-bit broadcast LDS.32 for val[my_kbase + 2*t .. +1] (0 sub-word bank conflicts!)
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(val + my_kbase + (t & 2) * 2);
        const uint32_t vsh = (t & 1) << 4;
        const bool ok0 = ((vw >> vsh) & 0xFFu) != 0;
        const bool ok1 = ((vw >> (vsh + 8)) & 0xFFu) != 0;
        s_my[0] = ok0 ? __fmul_rn(s_my[0], a.scale) : -INFINITY;
        s_my[1] = ok1 ? __fmul_rn(s_my[1], a.scale) : -INFINITY;
        s_my[2] = ok0 ? __fmul_rn(s_my[2], a.scale) : -INFINITY;
        s_my[3] = ok1 ? __fmul_rn(s_my[3], a.scale) : -INFINITY;
        mx0 = fmaxf(s_my[0], s_my[1]);
        mx1 = fmaxf(s_my[2], s_my[3]);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          float* rm = red_m_ptr(kg, dg);
          rm[g] = mx0;
          rm[g + 8] = mx1;
        }
        if (b > 0) make_p(m0, m1);
      }

      const float lazy = is_win ? 0.0f : kLazy;
      if (__syncthreads_or(b == 0 || (is_owner && (mx0 > m0 + lazy || mx1 > m1 + lazy)))) {
        float bm0 = fmaxf(fmaxf(red_m_ptr(0, 0)[g], red_m_ptr(0, 1)[g]),
                          fmaxf(red_m_ptr(1, 0)[g], red_m_ptr(1, 1)[g]));
        float bm1 = fmaxf(fmaxf(red_m_ptr(0, 0)[g + 8], red_m_ptr(0, 1)[g + 8]),
                          fmaxf(red_m_ptr(1, 0)[g + 8], red_m_ptr(1, 1)[g + 8]));
        if (!is_win) {
          bm0 = fmaxf(bm0, fmaxf(fmaxf(red_m_ptr(0, 2)[g], red_m_ptr(0, 3)[g]),
                                 fmaxf(red_m_ptr(1, 2)[g], red_m_ptr(1, 3)[g])));
          bm1 = fmaxf(bm1, fmaxf(fmaxf(red_m_ptr(0, 2)[g + 8], red_m_ptr(0, 3)[g + 8]),
                                 fmaxf(red_m_ptr(1, 2)[g + 8], red_m_ptr(1, 3)[g + 8])));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
        l0 = __fmul_rn(l0, al0);
        l1 = __fmul_rn(l1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] = __fmul_rn(o[n][0], al0);
          o[n][1] = __fmul_rn(o[n][1], al0);
          o[n][2] = __fmul_rn(o[n][2], al1);
          o[n][3] = __fmul_rn(o[n][3], al1);
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        const float s0 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                   __fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]));
        const float s1 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                   __fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]));
        l0 = __fadd_rn(l0, s0);
        l1 = __fadd_rn(l1, s1);
        pv_block33<true>(cod, scl, ps, w, o);
      } else {
        const float s0a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                    __fadd_rn(red_l_ptr(0, 2)[g], red_l_ptr(0, 3)[g]));
        const float s0b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]),
                                    __fadd_rn(red_l_ptr(1, 2)[g], red_l_ptr(1, 3)[g]));
        const float s1a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(0, 2)[g + 8], red_l_ptr(0, 3)[g + 8]));
        const float s1b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(1, 2)[g + 8], red_l_ptr(1, 3)[g + 8]));
        l0 = __fadd_rn(l0, __fadd_rn(s0a, s0b));
        l1 = __fadd_rn(l1, __fadd_rn(s1a, s1b));
        pv_block33<false>(cod, scl, ps, w, o);
      }

      if (b == a.nb - 1) {
        const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + g), m0)));
        const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + g + 8), m1)));
        const int dbase = 64 * w + 16 * t;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair33(__fdiv_rn(o[2 * i][2 * hh], dd), __fdiv_rn(o[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
            wv[4 + i] = finish_pair33(__fdiv_rn(o[2 * i][2 * hh + 1], dd), __fdiv_rn(o[2 * i + 1][2 * hh + 1], dd),
                                      dbase + 8 + 2 * i, tb);
          }
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
        }
      } else {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = p_nxt;
      p_nxt = (r + 2 * G < a.rows) ? __ldg(a.pos + r + 2 * G) : 0;
      issue_block33(a, sm, p_cur, 0, cur_st);
      pa::cp_commit();
      load_q33(sm + kOff33Code + (cur_st ^ 1) * kCodeB3,
               reinterpret_cast<const float2*>(sm + kOff33Tab + ((ri + 1) & 1) * kTabStride33), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}

// ===================================================================================================
// V3.4: Zero-bank-conflict + hoisted swizzle/issue/epilogue + fast ue8m0 + paired QK/PV8 (attn_p_v34_kernel)
// - FAST_SF=false (ATTN_V32=3): 100% 0-bit exact to V3.2 (exact 2-acc QK order, exact expf, exact
//   IEEE-754 2-FMA refined division via 2x __fdiv_rn(1.f, d), exact bfround->rope_pair order!).
// - FAST_SF=true  (ATTN_V32=4): Hardware MUFU.EX2 softmax (scale*log2e) + kLazy=8 on window blocks
//   + single FMUL normalization (exact bfround->rope_pair order, FP64-accurate!).
// - Precomputes thread-constant QK FP4 swz4/scl_off4 offsets once outside the row loop (+0x800/+0x1000/+0x1800
//   and +0x100/+0x200/+0x300 immediates -> zero swz4/scl_off4 ALU across all 8 FP4 blocks x 2 kh!).
// - Paired mma2_f16 on V3.2's exact 2 accumulators in QK FP4/FP8 & PV FP8 (0 extra FADDs, 0 reassociation);
//   2-deep (b0a,b1a)<->(b0b,b1b) pipeline + early LDSM.x4 prefetch (0 st>=12!) in PV FP4.
// - Fixes ALL real SMEM bank conflicts (qswz33, padded tb, warp-packed val16, 32-bit broadcast scl/val).
// - Hoists swz/swz4/scl_off4 invariants across it=0..3 & single if(c<2) in issue_block34.
// - Fast 2/3-insn bit-exact ue8m0x2_h2 (replaces 25-insn software ue8m0_h in QK/PV FP8).
// - Hoists if(w==7) epilogue with single-insn cvt.rn.bf16x2.f32 and skips b==0 rescale & wasted make_p.
// - kSmem33 = 50,112 B <= 50,176 B, <= 128 regs, STACK:0 -> 2 CTAs/SM (16 warps/SM) on GB10!
// ===================================================================================================
__device__ __forceinline__ uint32_t ue8m0_h2_splat34(uint32_t e) {
  const float f = __uint_as_float(e << 23);
  return pa::pack_h2(f, f);
}
__device__ __forceinline__ uint32_t ue8m0x2_h2_34(uint32_t e0, uint32_t e1) {
  return pa::pack_h2(__uint_as_float(e0 << 23), __uint_as_float(e1 << 23));
}
__device__ __forceinline__ uint32_t pack_bf16x2_34(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float ex2_approx_ftz34(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
template <bool FAST_SF>
__device__ __forceinline__ float div_norm34(float num, float dd, float inv_d) {
  if constexpr (FAST_SF) {
    return __fmul_rn(num, inv_d);
  } else {
    const float q = __fmul_rn(num, inv_d);
    return __fmaf_rn(inv_d, __fmaf_rn(-dd, q, num), q);
  }
}

template <bool FAST_SF>
__device__ __forceinline__ void issue_block34(const PArgs& a, uint8_t* sm, int p, int b, int st) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint8_t* cod = sm + kOff33Code + st * kCodeB3;
  uint8_t* scl = sm + kOff33Scl + st * kSclB3;
  uint8_t* val = sm + kOff33Valid + st * kBlk;
  if (b < 4) {
    const int c = lane;
    const int wb = FAST_SF ? (3 - b) : b;
    uint8_t* cod_base = cod + w * 512 + swz(w, c) * 16;
    const int kp0 = p - (kWindow - 1) + kWinBlk3 * wb + w;
    uint32_t sl[4];
    uint32_t ok_mask = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kp = kp0 + 8 * it;
      const bool ok = (kp >= a.win_lo);
      if (ok) ok_mask |= (1u << it);
      sl[it] = ok ? (uint32_t)((kp - a.win.base) & a.win.mask) : 0u;
      pa::cp16(cod_base + 4096 * it, a.win.kv + (size_t)sl[it] * kHead + c * 16, ok);
    }
    if (c == 0) {
      uint8_t* scl_base = scl + scl_off4(w, 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_mask >> it) & 1u) != 0;
        pa::cp16(scl_base + 256 * it, a.win.sc + (size_t)sl[it] * 16, ok);
        val[w + 8 * it] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOff33Tk) + kBlk * (b - 4);
    const int c = tid & 15, k0 = tid >> 4;
    uint8_t* cod_base = cod + k0 * 256 + swz4(k0, c) * 16;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[k0 + 16 * it];
    uint32_t ok_bits = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const bool ok = (kps[it] >= 0);
      const uint32_t e = ok ? (uint32_t)kps[it] : 0u;
      kps[it] = (int)e;
      if (ok) ok_bits |= (1u << it);
      pa::cp16(cod_base + 4096 * it, a.ckv.kv + (size_t)e * (kHead / 2) + c * 16, ok);
    }
    if (c < 2) {
      uint8_t* scl_base = scl + scl_off4(k0, c * 16);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_bits >> it) & 1u) != 0;
        pa::cp16(scl_base + 512 * it, a.ckv.sc + (size_t)(uint32_t)kps[it] * 32 + c * 16, ok);
      }
    }
    const uint32_t ok_hi = __shfl_xor_sync(0xffffffffu, ok_bits, 16);
    if (lane == 0) {
      uint16_t* val16 = reinterpret_cast<uint16_t*>(val);
#pragma unroll
      for (int it = 0; it < 4; ++it)
        val16[w + 8 * it] = (uint16_t)(((ok_bits >> it) & 1u) | (((ok_hi >> it) & 1u) << 8));
    }
  }
}

__device__ __forceinline__ void qk_fp8_v34(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const int k0 = 16 * kg + g;
  // swz(k0+8, c) == swz(k0, c) -> k1 is +4096 B; scl_off4(k0+8, 4*dg) == scl_off4(k0, 4*dg) + 256 B!
  const uint8_t* s_ptr = scl + scl_off4(k0, 4 * dg);
  const uint32_t scw0 = *reinterpret_cast<const uint32_t*>(s_ptr);
  const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(s_ptr + 256);
  const uint32_t sh = t * 8;
  const uint32_t hs0 = ue8m0_h2_splat34((scw0 >> sh) & 0xFFu);
  const uint32_t hs1 = ue8m0_h2_splat34((scw1 >> sh) & 0xFFu);
  const uint8_t* p0a = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 0) * 16;
  const uint8_t* p0b = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 1) * 16;
  uint4 c0 = *reinterpret_cast<const uint4*>(p0a);
  uint4 c1 = *reinterpret_cast<const uint4*>(p0a + 4096);
  const uint32_t w0a[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1a[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (q == 3) {
      c0 = *reinterpret_cast<const uint4*>(p0b);
      c1 = *reinterpret_cast<const uint4*>(p0b + 4096);
    }
    mma2_f16(acc[0], acc[1], qa[q],
             pa::hmul2(e4m3_h0(w0a[q]), hs0), pa::hmul2(e4m3_h1(w0a[q]), hs0),
             pa::hmul2(e4m3_h0(w1a[q]), hs1), pa::hmul2(e4m3_h1(w1a[q]), hs1));
  }
  const uint32_t w0b[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1b[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    mma2_f16(acc[0], acc[1], qa[4 + q],
             pa::hmul2(e4m3_h0(w0b[q]), hs0), pa::hmul2(e4m3_h1(w0b[q]), hs0),
             pa::hmul2(e4m3_h0(w1b[q]), hs1), pa::hmul2(e4m3_h1(w1b[q]), hs1));
  }
}

template <int KH>
__device__ __forceinline__ void qk_fp4_v34(const uint8_t* cod_k00, const uint8_t* scl_k00, uint32_t scl_sh,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  // Pure immediate offsets from precomputed thread-constant k00 = 32*kg + g!
  const uint4 c0 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096);
  const uint4 c1 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096 + 2048);
  const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512);
  const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512 + 256);
  const uint32_t hs0 = pa::e4m3x2_h2(sc0 >> scl_sh);
  const uint32_t hs1 = pa::e4m3x2_h2(sc1 >> scl_sh);
  const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t v0 = w0[q], v0s = v0 >> 8;
    const uint32_t v1 = w1[q], v1s = v1 >> 8;
    if (q < 2) {
      mma2_f16(acc[0], acc[1], qa[2 * q + 0],
               hmul2_lo(e2m1_b0(v0), hs0), hmul2_lo(e2m1_b0(v0s), hs0),
               hmul2_lo(e2m1_b0(v1), hs1), hmul2_lo(e2m1_b0(v1s), hs1));
      mma2_f16(acc[0], acc[1], qa[2 * q + 1],
               hmul2_lo(e2m1_b2(v0), hs0), hmul2_lo(e2m1_b2(v0s), hs0),
               hmul2_lo(e2m1_b2(v1), hs1), hmul2_lo(e2m1_b2(v1s), hs1));
    } else {
      mma2_f16(acc[0], acc[1], qa[2 * q + 0],
               hmul2_hi(e2m1_b0(v0), hs0), hmul2_hi(e2m1_b0(v0s), hs0),
               hmul2_hi(e2m1_b0(v1), hs1), hmul2_hi(e2m1_b0(v1s), hs1));
      mma2_f16(acc[0], acc[1], qa[2 * q + 1],
               hmul2_hi(e2m1_b2(v0), hs0), hmul2_hi(e2m1_b2(v0s), hs0),
               hmul2_hi(e2m1_b2(v1), hs1), hmul2_hi(e2m1_b2(v1s), hs1));
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block34(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                           float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kPS3 + (lane >> 4) * 8;
  if constexpr (FP8) {
    const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
    const int sc_w = 4 * (w >> 1), sc_sh = ((w & 1) * 2 + (g >> 2)) * 8;
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 512 + swz(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 512 + swz(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp8 = [&](int s, uint2 (&v)[4], uint32_t (&sw)[4]) {
      const int co = s * 8192, so = s * 512;
      v[0]  = *reinterpret_cast<const uint2*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint2*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint2*>(p_even + co + 4096);
      v[3]  = *reinterpret_cast<const uint2*>(p_odd  + co + 4096);
      sw[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sw[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sw[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sw[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4];
    uint2 v[4];
    uint32_t sw[4];
    pa::ldsm_x4(af, ps_base);
    load_fp8(0, v, sw);
#pragma unroll
    for (int s = 0; s < kWinBlk3 / 16; ++s) {
      const uint32_t s01 = ue8m0x2_h2_34((sw[0] >> sc_sh) & 0xFFu, (sw[1] >> sc_sh) & 0xFFu);
      const uint32_t s23 = ue8m0x2_h2_34((sw[2] >> sc_sh) & 0xFFu, (sw[3] >> sc_sh) & 0xFFu);
      uint32_t af_nxt[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int n0 = 2 * p, n1 = 2 * p + 1;
        const uint32_t sel0 = (n0 & 3) | ((4 + (n0 & 3)) << 4);
        const uint32_t sel1 = (n1 & 3) | ((4 + (n1 & 3)) << 4);
        const uint32_t b00 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[0].x : v[0].y, n0 < 4 ? v[1].x : v[1].y, sel0)), s01);
        const uint32_t b01 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[2].x : v[2].y, n0 < 4 ? v[3].x : v[3].y, sel0)), s23);
        const uint32_t b10 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[0].x : v[0].y, n1 < 4 ? v[1].x : v[1].y, sel1)), s01);
        const uint32_t b11 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[2].x : v[2].y, n1 < 4 ? v[3].x : v[3].y, sel1)), s23);
        if (p == 3 && s + 1 < kWinBlk3 / 16) {
          load_fp8(s + 1, v, sw);
          pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
        }
        mma2_f16(o[n0], o[n1], af, b00, b01, b10, b11);
      }
      if (s + 1 < kWinBlk3 / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  } else {
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_w = 4 * w;
    const uint32_t sc_sel = (uint32_t)(g >> 1) | ((uint32_t)(4 + (g >> 1)) << 4);
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 256 + swz4(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 256 + swz4(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
      const int co = s * 4096, so = s * 512;
      v[0]  = *reinterpret_cast<const uint32_t*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint32_t*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint32_t*>(p_even + co + 2048);
      v[3]  = *reinterpret_cast<const uint32_t*>(p_odd  + co + 2048);
      sb[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sb[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sb[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sb[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4];
    uint32_t v[4], sb[4];
    pa::ldsm_x4(af, ps_base);
    load_fp4(0, v, sb);
#pragma unroll
    for (int s = 0; s < kBlk / 16; ++s) {
      const uint32_t s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
      const uint32_t s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
      uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
      uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
      uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
      uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
      if (s + 1 < kBlk / 16) load_fp4(s + 1, v, sb);

      uint32_t b0a = pa::hmul2(e2m1_b0(e01), s01), b1a = pa::hmul2(e2m1_b0(e23), s23);
      uint32_t b0b = pa::hmul2(e2m1_b2(e01), s01), b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o[0], af, b0a, b1a);
      e01 >>= 8; e23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(e01), s01); b1a = pa::hmul2(e2m1_b0(e23), s23);
      pa::mma_f16(o[4], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(e01), s01); b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o[2], af, b0a, b1a);
      b0a = pa::hmul2(e2m1_b0(o01), s01); b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o[6], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01); b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o[1], af, b0a, b1a);
      o01 >>= 8; o23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(o01), s01); b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o[5], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01); b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o[3], af, b0a, b1a);
      uint32_t af_nxt[4];
      if (s + 1 < kBlk / 16) pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
      pa::mma_f16(o[7], af, b0b, b1b);
      if (s + 1 < kBlk / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  }
}

template <bool FAST_SF>
__global__ void __launch_bounds__(kThreads, 2) attn_p_v34_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_eff = FAST_SF ? (a.scale * kLog2E) : a.scale;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff33Sx);  // [2 kg][8 slot][32 lane]
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff33P);
  auto red_m_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (dgi >> 1) * kHeads;
  };
  auto red_l_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (2 + (dgi >> 1)) * kHeads;
  };
  auto exp_fn = [](float x) -> float {
    if constexpr (FAST_SF) return ex2_approx_ftz34(x);
    else return expf(x);
  };
  const int G = gridDim.x;
  const int nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + blockIdx.x);
  int p_nxt = (int)blockIdx.x + G < a.rows ? __ldg(a.pos + blockIdx.x + G) : 0;
  issue_q33(a, sm, blockIdx.x, p_cur, 0, 0);
  issue_block34<FAST_SF>(a, sm, p_cur, 0, 1);
  if (a.kmax > 0) issue_tk3(a, sm, blockIdx.x);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q33(sm + kOff33Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff33Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = (int)blockIdx.x + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff33Tab + (ri & 1) * kTabStride33);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block34<FAST_SF>(a, sm, p_cur, b + 1, cur_st ^ 1);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q33(a, sm, r + G, p_nxt, cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk3(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff33Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff33Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff33Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      const bool is_owner = is_win ? (dg < 2) : true;
      const int my_kbase = is_win ? (16 * kg + 8 * dg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = __fadd_rn(__fadd_rn(self[0], o0.x), __fadd_rn(o1.x, o2.x));
        dst[1] = __fadd_rn(__fadd_rn(self[1], o0.y), __fadd_rn(o1.y, o2.y));
        dst[2] = __fadd_rn(__fadd_rn(self[2], o0.z), __fadd_rn(o1.z, o2.z));
        dst[3] = __fadd_rn(__fadd_rn(self[3], o0.w), __fadd_rn(o1.w, o2.w));
      };

      if (is_win) {
        float s[2][4];
        qk_fp8_v34(cod, scl, kg, dg, qa, s);
        if (dg == 0) {
          sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else if (dg == 1) {
          sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        } else if (dg == 2) {
          sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else {
          sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_kg(kg);
        if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
        else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
      } else {
        const int qk4_k00 = 32 * kg + g;
        const uint8_t* cod_k00 = cod + qk4_k00 * 256 + swz4(qk4_k00, 4 * dg + t) * 16;
        const uint8_t* scl_k00 = scl + scl_off4(qk4_k00, 8 * dg + (t & 2) * 2);
        const uint32_t qk4_scl_sh = (uint32_t)((t & 1) << 4);
        {
          float s[2][4];
          qk_fp4_v34<0>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        {
          float s[2][4];
          qk_fp4_v34<1>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      const float lazy = FAST_SF ? (kLazy * kLog2E) : (is_win ? 0.0f : kLazy);
      float mx0 = -INFINITY, mx1 = -INFINITY;
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        const float p0 = attn::bfround(exp_fn(__fsub_rn(s_my[0], mm0)));
        const float p1 = attn::bfround(exp_fn(__fsub_rn(s_my[1], mm0)));
        const float p2 = attn::bfround(exp_fn(__fsub_rn(s_my[2], mm1)));
        const float p3 = attn::bfround(exp_fn(__fsub_rn(s_my[3], mm1)));
        float sum0 = __fadd_rn(p0, p1), sum1 = __fadd_rn(p2, p3);
        const int col = my_kbase + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          float* rl = red_l_ptr(kg, dg);
          rl[g] = sum0;
          rl[g + 8] = sum1;
        }
      };

      bool need_move = false;
      if (is_owner) {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(val + my_kbase + (t & 2) * 2);
        const uint32_t vsh = (t & 1) << 4;
        const bool ok0 = ((vw >> vsh) & 0xFFu) != 0;
        const bool ok1 = ((vw >> (vsh + 8)) & 0xFFu) != 0;
        s_my[0] = ok0 ? __fmul_rn(s_my[0], scale_eff) : -INFINITY;
        s_my[1] = ok1 ? __fmul_rn(s_my[1], scale_eff) : -INFINITY;
        s_my[2] = ok0 ? __fmul_rn(s_my[2], scale_eff) : -INFINITY;
        s_my[3] = ok1 ? __fmul_rn(s_my[3], scale_eff) : -INFINITY;
        mx0 = fmaxf(s_my[0], s_my[1]);
        mx1 = fmaxf(s_my[2], s_my[3]);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          float* rm = red_m_ptr(kg, dg);
          rm[g] = mx0;
          rm[g + 8] = mx1;
        }
        need_move = (mx0 > m0 + lazy || mx1 > m1 + lazy);
        if (b > 0 && !__any_sync(0xffffffffu, need_move)) make_p(m0, m1);
      }

      if (__syncthreads_or(b == 0 || need_move)) {
        float bm0 = fmaxf(fmaxf(red_m_ptr(0, 0)[g], red_m_ptr(0, 1)[g]),
                          fmaxf(red_m_ptr(1, 0)[g], red_m_ptr(1, 1)[g]));
        float bm1 = fmaxf(fmaxf(red_m_ptr(0, 0)[g + 8], red_m_ptr(0, 1)[g + 8]),
                          fmaxf(red_m_ptr(1, 0)[g + 8], red_m_ptr(1, 1)[g + 8]));
        if (!is_win) {
          bm0 = fmaxf(bm0, fmaxf(fmaxf(red_m_ptr(0, 2)[g], red_m_ptr(0, 3)[g]),
                                 fmaxf(red_m_ptr(1, 2)[g], red_m_ptr(1, 3)[g])));
          bm1 = fmaxf(bm1, fmaxf(fmaxf(red_m_ptr(0, 2)[g + 8], red_m_ptr(0, 3)[g + 8]),
                                 fmaxf(red_m_ptr(1, 2)[g + 8], red_m_ptr(1, 3)[g + 8])));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        if (b > 0) {
          const float al0 = exp_fn(__fsub_rn(m0, mn0)), al1 = exp_fn(__fsub_rn(m1, mn1));
          l0 = __fmul_rn(l0, al0);
          l1 = __fmul_rn(l1, al1);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            o[n][0] = __fmul_rn(o[n][0], al0);
            o[n][1] = __fmul_rn(o[n][1], al0);
            o[n][2] = __fmul_rn(o[n][2], al1);
            o[n][3] = __fmul_rn(o[n][3], al1);
          }
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        const float s0 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                   __fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]));
        const float s1 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                   __fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]));
        l0 = __fadd_rn(l0, s0);
        l1 = __fadd_rn(l1, s1);
        pv_block34<true>(cod, scl, ps, w, o);
      } else {
        const float s0a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                    __fadd_rn(red_l_ptr(0, 2)[g], red_l_ptr(0, 3)[g]));
        const float s0b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]),
                                    __fadd_rn(red_l_ptr(1, 2)[g], red_l_ptr(1, 3)[g]));
        const float s1a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(0, 2)[g + 8], red_l_ptr(0, 3)[g + 8]));
        const float s1b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(1, 2)[g + 8], red_l_ptr(1, 3)[g + 8]));
        l0 = __fadd_rn(l0, __fadd_rn(s0a, s0b));
        l1 = __fadd_rn(l1, __fadd_rn(s1a, s1b));
        pv_block34<false>(cod, scl, ps, w, o);
      }

      if (b == a.nb - 1) {
        const float sk0 = FAST_SF ? __fmul_rn(__ldg(a.sink + g), kLog2E) : __ldg(a.sink + g);
        const float sk1 = FAST_SF ? __fmul_rn(__ldg(a.sink + g + 8), kLog2E) : __ldg(a.sink + g + 8);
        const float d0 = __fadd_rn(l0, exp_fn(__fsub_rn(sk0, m0)));
        const float d1 = __fadd_rn(l1, exp_fn(__fsub_rn(sk1, m1)));
        const float inv_d0 = __fdiv_rn(1.0f, d0);
        const float inv_d1 = __fdiv_rn(1.0f, d1);
        const int dbase = 64 * w + 16 * t;
        if (w < 7) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float dd = hh ? d1 : d0;
            const float id = hh ? inv_d1 : inv_d0;
            uint32_t wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              wv[i] = pack_bf16x2_34(div_norm34<FAST_SF>(o[2 * i][2 * hh], dd, id),
                                     div_norm34<FAST_SF>(o[2 * i + 1][2 * hh], dd, id));
              wv[4 + i] = pack_bf16x2_34(div_norm34<FAST_SF>(o[2 * i][2 * hh + 1], dd, id),
                                         div_norm34<FAST_SF>(o[2 * i + 1][2 * hh + 1], dd, id));
            }
            uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
            dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
          }
        } else {
          // w == 7: dims 448..511 (inverse RoPE applied AFTER bfround, exact V3.2 / decode order!)
          const int tb_base = 8 * t;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float dd = hh ? d1 : d0;
            const float id = hh ? inv_d1 : inv_d0;
            uint32_t wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 c0 = tb_at33(tb, tb_base + i);
              float x0 = attn::bfround(div_norm34<FAST_SF>(o[2 * i][2 * hh], dd, id));
              float x1 = attn::bfround(div_norm34<FAST_SF>(o[2 * i + 1][2 * hh], dd, id));
              attn::rope_pair(x0, x1, c0.x, c0.y, true);
              wv[i] = pack_bf16x2_34(x0, x1);
              const float2 c1 = tb_at33(tb, tb_base + 4 + i);
              float y0 = attn::bfround(div_norm34<FAST_SF>(o[2 * i][2 * hh + 1], dd, id));
              float y1 = attn::bfround(div_norm34<FAST_SF>(o[2 * i + 1][2 * hh + 1], dd, id));
              attn::rope_pair(y0, y1, c1.x, c1.y, true);
              wv[4 + i] = pack_bf16x2_34(y0, y1);
            }
            uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
            dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
          }
        }
      } else {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = p_nxt;
      p_nxt = (r + 2 * G < a.rows) ? __ldg(a.pos + r + 2 * G) : 0;
      issue_block34<FAST_SF>(a, sm, p_cur, 0, cur_st);
      pa::cp_commit();
      load_q33(sm + kOff33Code + (cur_st ^ 1) * kCodeB3,
               reinterpret_cast<const float2*>(sm + kOff33Tab + ((ri + 1) & 1) * kTabStride33), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}

// ===================================================================================================
// V3.5: Lossless reverse-window + vectorized LDS.128 red_m/red_l + cross-s PV + lean 120-reg epilogue
// Targets ncu bottlenecks on attn_p_v34 (22.9% stalled_wait, 17.2% math_pipe_throttle, 12.8% barrier):
// 1. Lossless reverse window block order (wb = 3 - b, [p-31..p] FIRST) with lazy_win=0.0f & exact div_norm:
//    locks in global max on b=0 -> kills ~2.5 rescales + redundant make_p + full-CTA __syncthreads()/row.
// 2. Transposed bank-conflict-free LDS.128 red_m/red_l inside unused sx4 slots (rslot = is_win ? 6 : 2):
//    replaces 16x LDS.32 with 4x LDS.128 (FP4) / 4x LDS.64 (FP8), saving 96+ LDS/row/warp with 0 extra SMEM,
//    0 bank conflicts, 0 data races, and 100% bit-exact FP32 reduction tree!
// 3. Cross-s zero-bubble PV_FP4 (paired mma2_f16 + overlapped s+1 load/LOP3/PRMT/LDSM) & PV_FP8 (PRMT>>1 ue8m0).
// 4. Epilogue moved OUTSIDE b-loop (qa[8][4] dead -> drops 128 -> ~120 regs, STACK:0!), pre-SHFL need_move,
//    packed bf16x2 bfround (-4 insns/make_p), de-interleaved FP8 STS.U8/LDGSTS (-9 @!PT LDS RZ/block).
// FAST_EXP=false (DSGB10_PF_ATTN_V32=5): 100% pure IEEE expf + exact div_norm + lazy_win=0 (lossless).
// FAST_EXP=true  (DSGB10_PF_ATTN_V32=6): ex2.approx.ftz + exact div_norm + lazy_win=0 (A/B test).
// ===================================================================================================
__device__ __forceinline__ void mma_nv35(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ue8m0x2_prmt_h2_35(uint32_t w0, uint32_t w1, uint32_t prmt_sel) {
  // prmt_sel extracts target byte into byte 3 (bits 31..24) and zeros bytes 0..2; >>1 places it in bits 30..23!
  const uint32_t f0 = __byte_perm(w0, 0u, prmt_sel) >> 1;
  const uint32_t f1 = __byte_perm(w1, 0u, prmt_sel) >> 1;
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "r"(f0), "r"(f1));
  return r;
}

__device__ __forceinline__ void bfround_pair35(float& a, float& b) {
  const uint32_t pk = pack_bf16x2_34(a, b);
  a = __uint_as_float(pk << 16);
  b = __uint_as_float(pk & 0xffff0000u);
}

__device__ __forceinline__ void issue_block35(const PArgs& a, uint8_t* sm, int p, int b, int st) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint8_t* cod = sm + kOff33Code + st * kCodeB3;
  uint8_t* scl = sm + kOff33Scl + st * kSclB3;
  uint8_t* val = sm + kOff33Valid + st * kBlk;
  if (b < 4) {
    const int c = lane;
    const int wb = 3 - b;
    uint8_t* cod_base = cod + w * 512 + swz(w, c) * 16;
    const int kp0 = p - (kWindow - 1) + kWinBlk3 * wb + w;
    uint32_t sl[4];
    uint32_t ok_mask = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kp = kp0 + 8 * it;
      const bool ok = (kp >= a.win_lo);
      if (ok) ok_mask |= (1u << it);
      sl[it] = ok ? (uint32_t)((kp - a.win.base) & a.win.mask) : 0u;
      pa::cp16(cod_base + 4096 * it, a.win.kv + (size_t)sl[it] * kHead + c * 16, ok);
    }
    if (c == 0) {
      uint8_t* scl_base = scl + scl_off4(w, 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_mask >> it) & 1u) != 0;
        pa::cp16(scl_base + 256 * it, a.win.sc + (size_t)sl[it] * 16, ok);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) val[w + 8 * it] = (uint8_t)((ok_mask >> it) & 1u);
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOff33Tk) + kBlk * (b - 4);
    const int c = tid & 15, k0 = tid >> 4;
    uint8_t* cod_base = cod + k0 * 256 + swz4(k0, c) * 16;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[k0 + 16 * it];
    uint32_t ok_bits = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const bool ok = (kps[it] >= 0);
      const uint32_t e = ok ? (uint32_t)kps[it] : 0u;
      kps[it] = (int)e;
      if (ok) ok_bits |= (1u << it);
      pa::cp16(cod_base + 4096 * it, a.ckv.kv + (size_t)e * (kHead / 2) + c * 16, ok);
    }
    if (c < 2) {
      uint8_t* scl_base = scl + scl_off4(k0, c * 16);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_bits >> it) & 1u) != 0;
        pa::cp16(scl_base + 512 * it, a.ckv.sc + (size_t)(uint32_t)kps[it] * 32 + c * 16, ok);
      }
    }
    const uint32_t ok_hi = __shfl_xor_sync(0xffffffffu, ok_bits, 16);
    if (lane == 0) {
      uint16_t* val16 = reinterpret_cast<uint16_t*>(val);
#pragma unroll
      for (int it = 0; it < 4; ++it)
        val16[w + 8 * it] = (uint16_t)(((ok_bits >> it) & 1u) | (((ok_hi >> it) & 1u) << 8));
    }
  }
}

__device__ __forceinline__ void qk_fp8_v35(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const int k0 = 16 * kg + g;
  const uint8_t* s_ptr = scl + scl_off4(k0, 4 * dg);
  const uint32_t scw0 = *reinterpret_cast<const uint32_t*>(s_ptr);
  const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(s_ptr + 256);
  const uint32_t prmt_sel = 0x0444u | ((uint32_t)t << 12);
  const uint32_t hs0 = ue8m0x2_prmt_h2_35(scw0, scw0, prmt_sel);
  const uint32_t hs1 = ue8m0x2_prmt_h2_35(scw1, scw1, prmt_sel);
  const uint8_t* p0a = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 0) * 16;
  const uint8_t* p0b = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 1) * 16;
  uint4 c0 = *reinterpret_cast<const uint4*>(p0a);
  uint4 c1 = *reinterpret_cast<const uint4*>(p0a + 4096);
  const uint32_t w0a[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1a[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (q == 2) {
      c0 = *reinterpret_cast<const uint4*>(p0b);
      c1 = *reinterpret_cast<const uint4*>(p0b + 4096);
    }
    mma_nv35(acc[0], qa[q], pa::hmul2(e4m3_h0(w0a[q]), hs0), pa::hmul2(e4m3_h1(w0a[q]), hs0));
    mma_nv35(acc[1], qa[q], pa::hmul2(e4m3_h0(w1a[q]), hs1), pa::hmul2(e4m3_h1(w1a[q]), hs1));
  }
  const uint32_t w0b[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1b[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    mma_nv35(acc[0], qa[4 + q], pa::hmul2(e4m3_h0(w0b[q]), hs0), pa::hmul2(e4m3_h1(w0b[q]), hs0));
    mma_nv35(acc[1], qa[4 + q], pa::hmul2(e4m3_h0(w1b[q]), hs1), pa::hmul2(e4m3_h1(w1b[q]), hs1));
  }
}

template <int KH>
__device__ __forceinline__ void qk_fp4_v35(const uint8_t* cod_k00, const uint8_t* scl_k00, uint32_t scl_sh,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const uint4 c0 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096);
  const uint4 c1 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096 + 2048);
  const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512);
  const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512 + 256);
  const uint32_t hs0 = pa::e4m3x2_h2(sc0 >> scl_sh);
  const uint32_t hs1 = pa::e4m3x2_h2(sc1 >> scl_sh);
  const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t v0 = w0[q], v0s = v0 >> 8;
    const uint32_t v1 = w1[q], v1s = v1 >> 8;
    if (q < 2) {
      mma_nv35(acc[0], qa[2 * q + 0], hmul2_lo(e2m1_b0(v0), hs0), hmul2_lo(e2m1_b0(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 0], hmul2_lo(e2m1_b0(v1), hs1), hmul2_lo(e2m1_b0(v1s), hs1));
      mma_nv35(acc[0], qa[2 * q + 1], hmul2_lo(e2m1_b2(v0), hs0), hmul2_lo(e2m1_b2(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 1], hmul2_lo(e2m1_b2(v1), hs1), hmul2_lo(e2m1_b2(v1s), hs1));
    } else {
      mma_nv35(acc[0], qa[2 * q + 0], hmul2_hi(e2m1_b0(v0), hs0), hmul2_hi(e2m1_b0(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 0], hmul2_hi(e2m1_b0(v1), hs1), hmul2_hi(e2m1_b0(v1s), hs1));
      mma_nv35(acc[0], qa[2 * q + 1], hmul2_hi(e2m1_b2(v0), hs0), hmul2_hi(e2m1_b2(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 1], hmul2_hi(e2m1_b2(v1), hs1), hmul2_hi(e2m1_b2(v1s), hs1));
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block35(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                           float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kPS3 + (lane >> 4) * 8;
  if constexpr (FP8) {
    const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
    const int sc_w = 4 * (w >> 1);
    const uint32_t sc_prmt = 0x0444u | ((uint32_t)((w & 1) * 2 + (g >> 2)) << 12);
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 512 + swz(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 512 + swz(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp8 = [&](int s, uint2 (&v)[4], uint32_t (&sw)[4]) {
      const int co = s * 8192, so = s * 512;
      v[0]  = *reinterpret_cast<const uint2*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint2*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint2*>(p_even + co + 4096);
      v[3]  = *reinterpret_cast<const uint2*>(p_odd  + co + 4096);
      sw[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sw[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sw[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sw[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4], af_nxt[4];
    uint2 v[4], vn[4];
    uint32_t sw[4], swn[4];
    pa::ldsm_x4(af, ps_base);
    load_fp8(0, v, sw);
    uint32_t s01 = ue8m0x2_prmt_h2_35(sw[0], sw[1], sc_prmt);
    uint32_t s23 = ue8m0x2_prmt_h2_35(sw[2], sw[3], sc_prmt);
#pragma unroll
    for (int s = 0; s < kWinBlk3 / 16; ++s) {
      if (s + 1 < kWinBlk3 / 16) load_fp8(s + 1, vn, swn);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int n0 = 2 * p, n1 = 2 * p + 1;
        const uint32_t sel0 = (n0 & 3) | ((4 + (n0 & 3)) << 4);
        const uint32_t sel1 = (n1 & 3) | ((4 + (n1 & 3)) << 4);
        const uint32_t b00 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[0].x : v[0].y, n0 < 4 ? v[1].x : v[1].y, sel0)), s01);
        const uint32_t b01 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[2].x : v[2].y, n0 < 4 ? v[3].x : v[3].y, sel0)), s23);
        const uint32_t b10 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[0].x : v[0].y, n1 < 4 ? v[1].x : v[1].y, sel1)), s01);
        const uint32_t b11 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[2].x : v[2].y, n1 < 4 ? v[3].x : v[3].y, sel1)), s23);
        if (p == 2 && s + 1 < kWinBlk3 / 16) pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
        if (p == 3 && s + 1 < kWinBlk3 / 16) {
          s01 = ue8m0x2_prmt_h2_35(swn[0], swn[1], sc_prmt);
          s23 = ue8m0x2_prmt_h2_35(swn[2], swn[3], sc_prmt);
          v[0] = vn[0]; v[1] = vn[1]; v[2] = vn[2]; v[3] = vn[3];
        }
        mma2_f16(o[n0], o[n1], af, b00, b01, b10, b11);
      }
      if (s + 1 < kWinBlk3 / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  } else {
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_w = 4 * w;
    const uint32_t sc_sel = (uint32_t)(g >> 1) | ((uint32_t)(4 + (g >> 1)) << 4);
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 256 + swz4(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 256 + swz4(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
      const int co = s * 4096, so = s * 512;
      v[0]  = *reinterpret_cast<const uint32_t*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint32_t*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint32_t*>(p_even + co + 2048);
      v[3]  = *reinterpret_cast<const uint32_t*>(p_odd  + co + 2048);
      sb[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sb[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sb[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sb[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4], af_nxt[4];
    uint32_t v[4], sb[4];
    pa::ldsm_x4(af, ps_base);
    load_fp4(0, v, sb);
    uint32_t s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
    uint32_t s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
    uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
    uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
    uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
    uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
#pragma unroll
    for (int s = 0; s < kBlk / 16; ++s) {
      if (s + 1 < kBlk / 16) load_fp4(s + 1, v, sb);
      mma2_f16(o[0], o[4], af,
               pa::hmul2(e2m1_b0(e01), s01), pa::hmul2(e2m1_b0(e23), s23),
               pa::hmul2(e2m1_b2(e01), s01), pa::hmul2(e2m1_b2(e23), s23));
      e01 >>= 8; e23 >>= 8;
      mma2_f16(o[2], o[6], af,
               pa::hmul2(e2m1_b0(e01), s01), pa::hmul2(e2m1_b0(e23), s23),
               pa::hmul2(e2m1_b2(e01), s01), pa::hmul2(e2m1_b2(e23), s23));
      if (s + 1 < kBlk / 16) {
        e01 = lop3_sel_nibble(v[0], v[1] << 4);
        e23 = lop3_sel_nibble(v[2], v[3] << 4);
      }
      mma2_f16(o[1], o[5], af,
               pa::hmul2(e2m1_b0(o01), s01), pa::hmul2(e2m1_b0(o23), s23),
               pa::hmul2(e2m1_b2(o01), s01), pa::hmul2(e2m1_b2(o23), s23));
      o01 >>= 8; o23 >>= 8;
      const uint32_t b30 = pa::hmul2(e2m1_b0(o01), s01), b31 = pa::hmul2(e2m1_b0(o23), s23);
      const uint32_t b70 = pa::hmul2(e2m1_b2(o01), s01), b71 = pa::hmul2(e2m1_b2(o23), s23);
      if (s + 1 < kBlk / 16) {
        o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
        o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
        s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
        s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
        pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
      }
      mma2_f16(o[3], o[7], af, b30, b31, b70, b71);
      if (s + 1 < kBlk / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  }
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(kThreads, 2) attn_p_v35_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_eff = FAST_EXP ? (a.scale * kLog2E) : a.scale;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff33Sx);  // [2 kg][8 slot][32 lane]
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff33P);
  // Vectorized bank-conflict-free red_m/red_l inside unused sx4 slot (rslot = is_win ? 6 : 2):
  //   float4[8] at +0   = red_m[0..7][dg=0..3]   (128 B)
  //   float4[8] at +128 = red_m[8..15][dg=0..3]  (128 B)
  //   float4[8] at +256 = red_l[0..7][dg=0..3]   (128 B)
  //   float4[8] at +384 = red_l[8..15][dg=0..3]  (128 B)
  auto red_base = [&](int kgi, int rslot) -> float4* { return sx4 + (kgi * 8 + rslot) * 32; };
  auto exp_fn = [](float x) -> float {
    if constexpr (FAST_EXP) return ex2_approx_ftz34(x);
    else return expf(x);
  };
  const int G = gridDim.x;
  const int nrows = a.rows > (int)blockIdx.x ? (a.rows - 1 - (int)blockIdx.x) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + blockIdx.x);
  int p_nxt = (int)blockIdx.x + G < a.rows ? __ldg(a.pos + blockIdx.x + G) : 0;
  issue_q33(a, sm, blockIdx.x, p_cur, 0, 0);
  issue_block35(a, sm, p_cur, 0, 1);
  if (a.kmax > 0) issue_tk3(a, sm, blockIdx.x);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q33(sm + kOff33Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff33Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = (int)blockIdx.x + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff33Tab + (ri & 1) * kTabStride33);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block35(a, sm, p_cur, b + 1, cur_st ^ 1);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q33(a, sm, r + G, p_nxt, cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk3(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff33Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff33Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff33Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      const bool is_owner = is_win ? (dg < 2) : true;
      const int rslot = is_win ? 6 : 2;
      const int my_kbase = is_win ? (16 * kg + 8 * dg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = __fadd_rn(__fadd_rn(self[0], o0.x), __fadd_rn(o1.x, o2.x));
        dst[1] = __fadd_rn(__fadd_rn(self[1], o0.y), __fadd_rn(o1.y, o2.y));
        dst[2] = __fadd_rn(__fadd_rn(self[2], o0.z), __fadd_rn(o1.z, o2.z));
        dst[3] = __fadd_rn(__fadd_rn(self[3], o0.w), __fadd_rn(o1.w, o2.w));
      };

      if (is_win) {
        float s[2][4];
        qk_fp8_v35(cod, scl, kg, dg, qa, s);
        if (dg == 0) {
          sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else if (dg == 1) {
          sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        } else if (dg == 2) {
          sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else {
          sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_kg(kg);
        if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
        else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
      } else {
        const int qk4_k00 = 32 * kg + g;
        const uint8_t* cod_k00 = cod + qk4_k00 * 256 + swz4(qk4_k00, 4 * dg + t) * 16;
        const uint8_t* scl_k00 = scl + scl_off4(qk4_k00, 8 * dg + (t & 2) * 2);
        const uint32_t qk4_scl_sh = (uint32_t)((t & 1) << 4);
        {
          float s[2][4];
          qk_fp4_v35<0>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        {
          float s[2][4];
          qk_fp4_v35<1>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      const float lazy = is_win ? 0.0f : (FAST_EXP ? (kLazy * kLog2E) : kLazy);
      float* my_red = reinterpret_cast<float*>(red_base(kg, rslot));
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        float p0 = exp_fn(__fsub_rn(s_my[0], mm0));
        float p1 = exp_fn(__fsub_rn(s_my[1], mm0));
        float p2 = exp_fn(__fsub_rn(s_my[2], mm1));
        float p3 = exp_fn(__fsub_rn(s_my[3], mm1));
        bfround_pair35(p0, p1);
        bfround_pair35(p2, p3);
        float sum0 = __fadd_rn(p0, p1), sum1 = __fadd_rn(p2, p3);
        const int col = my_kbase + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          my_red[64 + 4 * g + dg] = sum0;
          my_red[96 + 4 * g + dg] = sum1;
        }
      };

      bool need_move = false;
      if (is_owner) {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(val + my_kbase + (t & 2) * 2);
        const uint32_t vsh = (t & 1) << 4;
        const bool ok0 = ((vw >> vsh) & 0xFFu) != 0;
        const bool ok1 = ((vw >> (vsh + 8)) & 0xFFu) != 0;
        s_my[0] = ok0 ? __fmul_rn(s_my[0], scale_eff) : -INFINITY;
        s_my[1] = ok1 ? __fmul_rn(s_my[1], scale_eff) : -INFINITY;
        s_my[2] = ok0 ? __fmul_rn(s_my[2], scale_eff) : -INFINITY;
        s_my[3] = ok1 ? __fmul_rn(s_my[3], scale_eff) : -INFINITY;
        float mx0 = fmaxf(s_my[0], s_my[1]);
        float mx1 = fmaxf(s_my[2], s_my[3]);
        need_move = (mx0 > m0 + lazy || mx1 > m1 + lazy);
        const bool warp_move = __any_sync(0xffffffffu, need_move);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          my_red[0 + 4 * g + dg] = mx0;
          my_red[32 + 4 * g + dg] = mx1;
        }
        if (b > 0 && !warp_move) make_p(m0, m1);
      }

      if (__syncthreads_or(b == 0 || need_move)) {
        const float4* rm0 = red_base(0, rslot);
        const float4* rm1 = red_base(1, rslot);
        float bm0, bm1;
        if (is_win) {
          const float2 a0 = *reinterpret_cast<const float2*>(rm0 + g);
          const float2 b0 = *reinterpret_cast<const float2*>(rm1 + g);
          const float2 a1 = *reinterpret_cast<const float2*>(rm0 + 8 + g);
          const float2 b1 = *reinterpret_cast<const float2*>(rm1 + 8 + g);
          bm0 = fmaxf(fmaxf(a0.x, a0.y), fmaxf(b0.x, b0.y));
          bm1 = fmaxf(fmaxf(a1.x, a1.y), fmaxf(b1.x, b1.y));
        } else {
          const float4 a0 = rm0[g], b0 = rm1[g];
          const float4 a1 = rm0[8 + g], b1 = rm1[8 + g];
          bm0 = fmaxf(fmaxf(fmaxf(a0.x, a0.y), fmaxf(b0.x, b0.y)),
                      fmaxf(fmaxf(a0.z, a0.w), fmaxf(b0.z, b0.w)));
          bm1 = fmaxf(fmaxf(fmaxf(a1.x, a1.y), fmaxf(b1.x, b1.y)),
                      fmaxf(fmaxf(a1.z, a1.w), fmaxf(b1.z, b1.w)));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        if (b > 0) {
          const float al0 = exp_fn(__fsub_rn(m0, mn0)), al1 = exp_fn(__fsub_rn(m1, mn1));
          l0 = __fmul_rn(l0, al0);
          l1 = __fmul_rn(l1, al1);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            o[n][0] = __fmul_rn(o[n][0], al0);
            o[n][1] = __fmul_rn(o[n][1], al0);
            o[n][2] = __fmul_rn(o[n][2], al1);
            o[n][3] = __fmul_rn(o[n][3], al1);
          }
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        const float4* rl0 = red_base(0, 6) + 16;
        const float4* rl1 = red_base(1, 6) + 16;
        const float2 a0 = *reinterpret_cast<const float2*>(rl0 + g);
        const float2 b0 = *reinterpret_cast<const float2*>(rl1 + g);
        const float2 a1 = *reinterpret_cast<const float2*>(rl0 + 8 + g);
        const float2 b1 = *reinterpret_cast<const float2*>(rl1 + 8 + g);
        l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(a0.x, a0.y), __fadd_rn(b0.x, b0.y)));
        l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(a1.x, a1.y), __fadd_rn(b1.x, b1.y)));
        pv_block35<true>(cod, scl, ps, w, o);
      } else {
        const float4* rl0 = red_base(0, 2) + 16;
        const float4* rl1 = red_base(1, 2) + 16;
        const float4 a0 = rl0[g], b0 = rl1[g];
        const float4 a1 = rl0[8 + g], b1 = rl1[8 + g];
        const float s0a = __fadd_rn(__fadd_rn(a0.x, a0.y), __fadd_rn(a0.z, a0.w));
        const float s0b = __fadd_rn(__fadd_rn(b0.x, b0.y), __fadd_rn(b0.z, b0.w));
        const float s1a = __fadd_rn(__fadd_rn(a1.x, a1.y), __fadd_rn(a1.z, a1.w));
        const float s1b = __fadd_rn(__fadd_rn(b1.x, b1.y), __fadd_rn(b1.z, b1.w));
        l0 = __fadd_rn(l0, __fadd_rn(s0a, s0b));
        l1 = __fadd_rn(l1, __fadd_rn(s1a, s1b));
        pv_block35<false>(cod, scl, ps, w, o);
      }

      if (b + 1 < a.nb) {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    // Epilogue OUTSIDE b-loop: qa[8][4] (32 regs) dead -> cuts peak regs 128 -> ~120!
    {
      const float sk0 = FAST_EXP ? __fmul_rn(__ldg(a.sink + g), kLog2E) : __ldg(a.sink + g);
      const float sk1 = FAST_EXP ? __fmul_rn(__ldg(a.sink + g + 8), kLog2E) : __ldg(a.sink + g + 8);
      const float d0 = __fadd_rn(l0, exp_fn(__fsub_rn(sk0, m0)));
      const float d1 = __fadd_rn(l1, exp_fn(__fsub_rn(sk1, m1)));
      const float inv_d0 = __fdiv_rn(1.0f, d0);
      const float inv_d1 = __fdiv_rn(1.0f, d1);
      const int dbase = 64 * w + 16 * t;
      if (w < 7) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          const float id = hh ? inv_d1 : inv_d0;
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
          uint32_t w0 = pack_bf16x2_34(div_norm34<false>(o[0][2 * hh], dd, id),
                                       div_norm34<false>(o[1][2 * hh], dd, id));
          uint32_t w1 = pack_bf16x2_34(div_norm34<false>(o[2][2 * hh], dd, id),
                                       div_norm34<false>(o[3][2 * hh], dd, id));
          uint32_t w2 = pack_bf16x2_34(div_norm34<false>(o[4][2 * hh], dd, id),
                                       div_norm34<false>(o[5][2 * hh], dd, id));
          uint32_t w3 = pack_bf16x2_34(div_norm34<false>(o[6][2 * hh], dd, id),
                                       div_norm34<false>(o[7][2 * hh], dd, id));
          dst[0] = make_uint4(w0, w1, w2, w3);
          w0 = pack_bf16x2_34(div_norm34<false>(o[0][2 * hh + 1], dd, id),
                              div_norm34<false>(o[1][2 * hh + 1], dd, id));
          w1 = pack_bf16x2_34(div_norm34<false>(o[2][2 * hh + 1], dd, id),
                              div_norm34<false>(o[3][2 * hh + 1], dd, id));
          w2 = pack_bf16x2_34(div_norm34<false>(o[4][2 * hh + 1], dd, id),
                              div_norm34<false>(o[5][2 * hh + 1], dd, id));
          w3 = pack_bf16x2_34(div_norm34<false>(o[6][2 * hh + 1], dd, id),
                              div_norm34<false>(o[7][2 * hh + 1], dd, id));
          dst[1] = make_uint4(w0, w1, w2, w3);
        }
      } else {
        const int tb_base = 8 * t;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          const float id = hh ? inv_d1 : inv_d0;
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kRowHeads + g + 8 * hh) * kHead + dbase);
          uint32_t wv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 c0 = tb_at33(tb, tb_base + i);
            float x0 = div_norm34<false>(o[2 * i][2 * hh], dd, id);
            float x1 = div_norm34<false>(o[2 * i + 1][2 * hh], dd, id);
            bfround_pair35(x0, x1);
            attn::rope_pair(x0, x1, c0.x, c0.y, true);
            wv[i] = pack_bf16x2_34(x0, x1);
          }
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 c1 = tb_at33(tb, tb_base + 4 + i);
            float y0 = div_norm34<false>(o[2 * i][2 * hh + 1], dd, id);
            float y1 = div_norm34<false>(o[2 * i + 1][2 * hh + 1], dd, id);
            bfround_pair35(y0, y1);
            attn::rope_pair(y0, y1, c1.x, c1.y, true);
            wv[i] = pack_bf16x2_34(y0, y1);
          }
          dst[1] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        }
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = p_nxt;
      p_nxt = (r + 2 * G < a.rows) ? __ldg(a.pos + r + 2 * G) : 0;
      issue_block35(a, sm, p_cur, 0, cur_st);
      pa::cp_commit();
      load_q33(sm + kOff33Code + (cur_st ^ 1) * kCodeB3,
               reinterpret_cast<const float2*>(sm + kOff33Tab + ((ri + 1) & 1) * kTabStride33), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}
}  // namespace

void sparse_attn_p_v2(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                      attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, cudaStream_t s,
                      int win_lo) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_r2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem2));
    return n;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_p_v2: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  const int npairs = (rows + 1) / 2;
  attn_p_r2_kernel<<<std::min(npairs, nsm), kThreads2, kSmem2, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void sparse_attn_p_v3(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                      attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, cudaStream_t s,
                      int win_lo) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem32));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v33_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v33_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    return n;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_p_v3: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 4 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  const int v3_ver = hybrid_attn_mode>=4 ? hybrid_attn_mode-3 : [] {
    const char* e32 = std::getenv("DSGB10_PF_ATTN_V32");
    if (e32 && *e32) return std::atoi(e32);
    const char* e3 = std::getenv("DSGB10_PF_ATTN_V3");
    if (e3 && *e3) {
      const int v = std::atoi(e3);
      if (v == 5) return 2;
      if (v == 4) return 1;
    }
    return 0;
  }();
  static bool logged_occ = false;
  if (!logged_occ) {
    int mb = 0, mb0 = 0;
    cudaFuncAttributes fa{};
    if (v3_ver >= 6) {
      cudaFuncGetAttributes(&fa, attn_p_v35_kernel<true>);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v35_kernel<true>, kThreads, kSmem33);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v35_kernel<true>, kThreads, 0);
      std::fprintf(stderr, "attn_p_v35f: kSmem33=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem33, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    } else if (v3_ver == 5) {
      cudaFuncGetAttributes(&fa, attn_p_v35_kernel<false>);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v35_kernel<false>, kThreads, kSmem33);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v35_kernel<false>, kThreads, 0);
      std::fprintf(stderr, "attn_p_v35: kSmem33=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem33, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    } else if (v3_ver == 4) {
      cudaFuncGetAttributes(&fa, attn_p_v34_kernel<true>);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v34_kernel<true>, kThreads, kSmem33);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v34_kernel<true>, kThreads, 0);
      std::fprintf(stderr, "attn_p_v34f: kSmem33=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem33, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    } else if (v3_ver == 3) {
      cudaFuncGetAttributes(&fa, attn_p_v34_kernel<false>);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v34_kernel<false>, kThreads, kSmem33);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v34_kernel<false>, kThreads, 0);
      std::fprintf(stderr, "attn_p_v34: kSmem33=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem33, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    } else if (v3_ver == 2) {
      cudaFuncGetAttributes(&fa, attn_p_v33_kernel);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v33_kernel, kThreads, kSmem33);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v33_kernel, kThreads, 0);
      std::fprintf(stderr, "attn_p_v33: kSmem33=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem33, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    } else if (v3_ver == 1) {
      cudaFuncGetAttributes(&fa, attn_p_v32_kernel);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v32_kernel, kThreads, kSmem32);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v32_kernel, kThreads, 0);
      std::fprintf(stderr, "attn_p_v32: kSmem32=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem32, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    } else {
      cudaFuncGetAttributes(&fa, attn_p_v3_kernel);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, attn_p_v3_kernel, kThreads, kSmem3);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb0, attn_p_v3_kernel, kThreads, 0);
      std::fprintf(stderr, "attn_p_v3: kSmem3=%d mb=%d mb0=%d staticSmem=%zu maxDynSmem=%d regs=%d local=%zu\n",
                   kSmem3, mb, mb0, fa.sharedSizeBytes, fa.maxDynamicSharedSizeBytes, fa.numRegs, fa.localSizeBytes);
    }
    logged_occ = true;
  }
  if (v3_ver >= 6) attn_p_v35_kernel<true><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
  else if (v3_ver == 5) attn_p_v35_kernel<false><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
  else if (v3_ver == 4) attn_p_v34_kernel<true><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
  else if (v3_ver == 3) attn_p_v34_kernel<false><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
  else if (v3_ver == 2) attn_p_v33_kernel<<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
  else if (v3_ver == 1) attn_p_v32_kernel<<<std::min(rows, 2 * nsm), kThreads, kSmem32, s>>>(a);
  else attn_p_v3_kernel<<<std::min(rows, 2 * nsm), kThreads, kSmem3, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void sparse_attn_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                   attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, cudaStream_t s,
                   int win_lo) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  const int attn_v3 = hybrid_attn_mode>=3 ? 1 : 0;
  if ((attn_v3 == 1) || (attn_v3 == 2 && kmax > 0) || (attn_v3 == 3 && kmax == 0) || (attn_v3 == 4) || (attn_v3 == 5)) {
    sparse_attn_p_v3(q_pre, pos, rows, table, win, ckv, topk, kmax, sink, out, s, win_lo);
    return;
  }
  const int attn_v2 = hybrid_attn_mode==2;
  if (attn_v2 > 0 && rows >= 2) {
    sparse_attn_p_v2(q_pre, pos, rows, table, win, ckv, topk, kmax, sink, out, s, win_lo);
    return;
  }
  attn_p_kernel<<<std::min(rows, nsm), kThreads, kSmem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
