// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/state.h"

namespace model {

using namespace detail;

static void pf_lean_flags(int rank, bool& lean_mem, bool& wobfuse, bool& qnorm_fuse, bool& ag_qq, bool& ag_kvq);

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  const int M = std::max(opt.prefill_rows, kReplay), Q = q_rows(M), M4 = 4 * Q;  // CED replays 128 rows
  p.cap = M, p.Q = Q;
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  while (mf > 1 && !dsk::moe_prefill_fuses(mf)) --mf;
  p.x = dalloc<bf16>((size_t)Q * kHcDim);
  p.mid = dalloc<bf16>((size_t)Q * kHcDim);
  p.y = dalloc<bf16>((size_t)Q * kDim);
  p.yraw = dalloc<bf16>((size_t)Q * kDim);
  p.sub = dalloc<bf16>((size_t)Q * kDim);
  p.a_pre = dalloc<float>((size_t)Q * kHc);
  p.a_post = dalloc<float>((size_t)Q * kHc);
  p.a_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.pm = dalloc<float>((size_t)Q * kHc);
  p.f_post = dalloc<float>((size_t)Q * kHc);
  p.f_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.gl = dalloc<float>((size_t)Q * kExperts);
  p.wpf = dalloc<float>((size_t)Q * kIdxHeads);
  p.iq = dalloc<bf16>((size_t)Q * kIdxQ);
  bool lean_mem = false, lf_wobfuse = false, lf_qnorm = false, lf_ag_qq = false, lf_ag_kvq = false;
  pf_lean_flags(rank, lean_mem, lf_wobfuse, lf_qnorm, lf_ag_qq, lf_ag_kvq);
  const size_t qa_rows = (lean_mem && lf_ag_qq) ? (size_t)Q : (size_t)M4;
  const size_t kvx_rows = (lean_mem && lf_ag_kvq) ? (size_t)std::max(Q, kReplay) : (size_t)M4;
  p.part = (lean_mem && lf_wobfuse) ? nullptr : dalloc<bf16>((size_t)M4 * kDim);
  p.qa = dalloc<bf16>(qa_rows * kQLora);
  p.kvx = dalloc<bf16>(kvx_rows * kHead);
  p.qr = (lean_mem && lf_qnorm) ? nullptr : dalloc<bf16>((size_t)M * kQLora);
  if (rank == 0 && lean_mem) {
    const size_t saved = ((lean_mem && lf_wobfuse) ? (size_t)M4 * kDim * 2 : 0) +
                         ((size_t)M4 - qa_rows) * kQLora * 2 +
                         ((size_t)M4 - kvx_rows) * kHead * 2 +
                         ((lean_mem && lf_qnorm) ? (size_t)M * kQLora * 2 : 0);
    std::fprintf(stderr, "pf: lean_mem reclaimed %.1f MiB (part=%d qr=%d qa_rows=%zu kvx_rows=%zu)\n",
                 saved / 1048576.0, (int)(p.part != nullptr), (int)(p.qr != nullptr), qa_rows, kvx_rows);
  }
  p.q = dalloc<bf16>((size_t)M * kQ);
  p.o = dalloc<bf16>((size_t)M * kQ);
  p.ckvf = dalloc<float>((size_t)M4 * kHead);
  p.cscf = dalloc<float>((size_t)M4 * kHead);
  p.rwts = dalloc<float>((size_t)M4 * kTopK);
  p.ymoe = dalloc<float>((size_t)4 * q_rows(mf) * kDim);
  p.yq = dalloc<uint8_t>((size_t)M4 * kDim);
  p.ys = dalloc<uint8_t>((size_t)M4 * kDim / 32);
  p.qq = dalloc<uint8_t>((size_t)M4 * kQLora);
  p.qs = dalloc<uint8_t>((size_t)M4 * kQLora / 32);
  p.oq = dalloc<uint8_t>((size_t)M4 * kOPart);
  p.os = dalloc<uint8_t>((size_t)M4 * kOPart / 32);
  p.oqa = dalloc<uint8_t>((size_t)M4 * kOPart);
  p.osa = dalloc<uint8_t>((size_t)M4 * kOPart / 32);
  p.gath = dalloc<uint8_t>((size_t)kRanks * kDim * 2);
  p.lin_kv = dalloc<uint8_t>((size_t)(M4 + 127) * kHead);
  p.lin_sc = dalloc<uint8_t>((size_t)(M4 + 127) * kHead / 32);
  p.tok = dalloc<int>(M);
  p.pos = dalloc<int>(M);
  p.ridx = dalloc<int>((size_t)M4 * kTopK);
  p.counters = dalloc<int>(Q);
  p.topk_mine = dalloc<int>((size_t)Q * kIdxTopk);
  for (auto& t : p.topk) t = dalloc<int>((size_t)M4 * kIdxTopk);
  p.pool = dalloc<int>((size_t)Q * kPoolBlocks);
  p.idx_batch = opt.max_ctx > 1048576 ? 32 : kIdxBatch;
  p.keys = dalloc<uint16_t>(std::max((size_t)p.idx_batch * kstride, (size_t)Q * kPoolBlocks * 8));
  p.bkeys = dalloc<uint16_t>((size_t)p.idx_batch * kstride / 8);
  p.iqf = dalloc<uint8_t>((size_t)Q * kIdxHeads * 64);
  p.iqsc = dalloc<uint32_t>((size_t)Q * kIdxHeads);
  p.iqw = dalloc<float>((size_t)Q * kIdxHeads);
  p.topkey = dalloc<uint16_t>((size_t)Q * kIdxTopk);
  p.poolkey = dalloc<uint16_t>((size_t)Q * kPoolBlocks);
  p.moe_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, kExperts));
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&p.l2s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.ps, cudaStreamNonBlocking, hi));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_l2_up, cudaEventDisableTiming));
    for (auto& e : p.ev_l2_d) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : p.ev_l2_r) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : p.ev_l2_p) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : p.ev_l2_a) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    int dev = 0, max_p = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev));
    p.l2_persist_max = max_p > 0 ? (size_t)max_p : 0;
  }
  p.tok_h = halloc<int32_t>(M);
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  const size_t seg = (size_t)M * kEngramCols * kEngramRow;  // one rank may own every cell
  for (int set = 0; set < 2; ++set)
    for (int e = 0; e < 2; ++e) {
      p.e_send[set][e] = halloc<uint8_t>(seg);
      p.e_off[set][e] = halloc<uint32_t>((size_t)M * kEngramCols);
    }
  p.e_done = halloc<uint64_t>(4);
  p.e_wait = halloc<uint64_t>(4);
  p.e_gath = dalloc<uint8_t>(kRanks * seg);
  p.e_xq = dalloc<uint8_t>((size_t)Q * kEngramK);
  p.e_xs = dalloc<uint8_t>((size_t)Q * kEngramK / 32);
  p.e_kv = dalloc<bf16>((size_t)kRanks * Q * kEngramN);
  p.e_part = dalloc<uint8_t>((size_t)kRanks * Q * kEngramPartBytes);
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h) {
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
      dsk::hc_fn_parts(w.hc_fn[h], w.p_hcfn[h], st);
    }
    g.wqa = dalloc<uint8_t>((size_t)kQLora * kDim);
    g.sqa = dalloc<uint8_t>((size_t)kQLora / 32 * (kDim / 32));
    g.wkv = dalloc<uint8_t>((size_t)kHead * kDim);
    g.skv = dalloc<uint8_t>((size_t)kHead / 32 * (kDim / 32));
    g.wob = dalloc<uint8_t>((size_t)kRanks * kDim * kOPart);
    g.sob = dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32));
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (engram_layer(L) && store) g.ewkv = dalloc<uint8_t>(kRanks * ewb), g.eskv = dalloc<uint8_t>(kRanks * esb);
  }
  if (ring) ring->barrier();
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, g.wob, (size_t)kDim * kOPart},
                               {w.sob, g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (kv_src(L)) {  // this rank's 128 rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free)\n", rank,
              M, (double)(free0 - free1) / 1073741824.0, free1 / 1073741824.0);
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : 3;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.Q * kFeatRow);
    g_feat_rows = p.Q;
  }
  for (int r = 0; r < p.n; r += dspark::kMaxHidden) {
    const int m = std::min(dspark::kMaxHidden, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

void Model::Impl::prefill_engram(int a, int M, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = a, p.e_n[set] = M;
  if (!store) return;
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  if ((int)hist.size() < a + M) die("prefill: Engram lookups for [%d, %d) with %zu tokens", a, a + M, hist.size());
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.ids[set].data());
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// This rank's rows: the lookups (every rank's cells, all-gathered), then every rank's quarter of the
// keys and the value with every rank's weights (one GEMM of four segments), the partial dots in the
// decode step's per-rank pieces, and the combine summing them in rank order.
void Model::Impl::engram_apply_p(int L, int M, int set) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  ops::wait_seq(&p.e_done[2 * set + e], &p.e_wait[2 * set + e], st);
  comm::allgather(ch, p.e_send[set][e], p.e_gath, p.e_seg[set][e], st);
  const int n = p.n;
  if (n == 0) return;
  ops::engram_pack(p.e_gath, p.e_off[set][e] + (size_t)p.r0 * kEngramCols, n, p.e_xq, p.e_xs, st);
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32);
  dsk::Fp8Seg seg[kRanks];
  for (int r = 0; r < kRanks; ++r) seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.e_kv + (size_t)r * p.Q * kEngramN, kEngramN};
  dsk::gemm_fp8_p(p.e_xq, p.e_xs, n, seg, kRanks, kEngramK, st);
  for (int r = 0; r < kRanks; ++r)
    ops::engram_partial(p.x, p.e_kv + (size_t)r * p.Q * kEngramN, w.e_w, r, n, p.e_part + (size_t)r * n * kEngramPartBytes,
                        st);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) {
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemset2DAsync(p.e_part + ((size_t)r * n + i0) * kEngramPartBytes + 32, kEngramPartBytes, 0,
                                     (size_t)kEngramSeg * 2, i1 - i0, st));
    });
  ops::engram_combine(p.x, p.e_part, n, p.x, st);
  (void)M;
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out, int row_off) {
  if (M <= 0) return;
  Prefill& p = *pf;
  const size_t ro = (size_t)row_off;
  dsk::HcBoundary b;
  b.sub = sub ? U(sub + ro * kDim) : nullptr;
  b.res = U(res + ro * kHcDim);
  b.post = post ? post + ro * kHc : nullptr;
  b.comb = comb ? comb + ro * kHc * kHc : nullptr;
  b.pre = pre ? pre + ro * kHc : nullptr;
  b.y = out ? U(out + ro * kHcDim) : nullptr;
  b.x_out = U(p.yraw + ro * kDim);
  b.write_x_out = (out == nullptr);  // nL < 0: yraw is only read after the final layer (out == nullptr)
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    b.x_out = U(p.y + ro * kDim);
    b.xq = p.yq + (size_t)(p.r0 + row_off) * kDim;
    b.xs = p.ys + (size_t)(p.r0 + row_off) * (kDim / 32);
    b.pre_out = pre_out ? pre_out + ro * kHc : nullptr;
    b.post_out = post_out ? post_out + ro * kHc : nullptr;
    b.comb_out = comb_out ? comb_out + ro * kHc * kHc : nullptr;
    // p.y (bf16 normed x) is only read by ffn_p gate (nh != 0), compressor/CED (kv_src), or index_p (idx_src).
    b.write_x_out = (nh != 0) || kv_src(nL) || idx_src(nL);
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot. On entry qq/qs hold every row's queries' act_quant and y this rank's normed input.
static int pf_ovl_mode(int rank) {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_OVL");
    v = (e && *e) ? std::atoi(e) : 3;
    if (rank == 0 && v) std::fprintf(stderr, "pf: collective overlap mode=%d (DSGB10_PF_OVL: 1=attn,2=ffn,3=both)\n", v);
  }
  return v;
}

struct PfOptFlags {
  bool qnorm_fuse = false;
  int ovl_qa = 0;   // 1 = single qa ag, 2 = 2-half qa ag overlapped with wqb
  bool ovl_ffn = false;
  int ovl_agy = 0;       // DSGB10_PF_OVL_AGY: 1=per-slice ag_y + zero-stall ffn_p, 2=2-slice early ag_y + zero-stall ffn_p
  bool wosplit = false;
  int wosplit_n = 2;     // DSGB10_PF_WOSPLIT_N=2|3|4
  int wo_split_pct = 0;  // DSGB10_PF_WO_SPLIT_PCT=25|33|50 (0=auto: 50 for N=2, 25 for N=3/4)
  int a2a_blocks = 0;    // DSGB10_PF_A2AB (default kRsBlocks)
  bool wobfuse = false;
  int sum4_var = 0;
  bool l2_skipzero = false;
  bool l2_batch10 = false;
  int l2_gcols = 0;
  int ag_blocks = 0;
  int down_v2 = 0;       // 1 = v2 fp32 y_l2, 2 = v2 fp16 y_l2
  int l2_direct_rs = 0;
  bool ag_qq = false;
  bool ag_kvq = false;
  bool ag_comp = false;
  bool gate_early = false;
  bool lean_mem = false;
};
static const PfOptFlags& pf_opt_flags(int rank) {
  static PfOptFlags f;
  static bool init = false;
  if (!init) {
    auto flag = [](const char* name, bool def) {
      const char* e = std::getenv(name);
      return (e && *e) ? (std::atoi(e) != 0) : def;
    };
    auto iflag = [](const char* name, int def) {
      const char* e = std::getenv(name);
      return (e && *e) ? std::atoi(e) : def;
    };
    const bool all = flag("DSGB10_PF_OPT", false);
    f.qnorm_fuse = flag("DSGB10_PF_QNORM_FUSE", all);
    f.ovl_qa = iflag("DSGB10_PF_OVL_QA", all ? 2 : 0);
    f.ovl_ffn = flag("DSGB10_PF_OVL_FFN", all);
    f.ovl_agy = iflag("DSGB10_PF_OVL_AGY", 0);
    f.wosplit = flag("DSGB10_PF_WOSPLIT", all);
    f.wosplit_n = std::clamp(iflag("DSGB10_PF_WOSPLIT_N", 2), 2, 4);
    f.wo_split_pct = iflag("DSGB10_PF_WO_SPLIT_PCT", 0);
    f.a2a_blocks = std::clamp(iflag("DSGB10_PF_A2AB", kRsBlocks), 1, 48);
    f.wobfuse = flag("DSGB10_PF_WOBFUSE", all);
    if (const char* e = std::getenv("DSGB10_PF_SUM4_TILE")) {
      const int v = std::atoi(e);
      f.sum4_var = (v == 128) ? 1 : v;
    }
    f.l2_skipzero = flag("DSGB10_PF_L2_SKIPZERO", all);
    f.l2_batch10 = flag("DSGB10_PF_L2_BATCH10", false);
    f.l2_gcols = iflag("DSGB10_PF_L2_GCOLS", 0);
    f.ag_blocks = iflag("DSGB10_PF_AGB", kRsBlocks);
    f.down_v2 = iflag("DSGB10_PF_DOWN_V2", 0);
    f.l2_direct_rs = iflag("DSGB10_PF_L2_DIRECT_RS", 0);
    f.ag_qq = flag("DSGB10_PF_AG_QQ", false);
    f.ag_kvq = flag("DSGB10_PF_AG_KVQ", false);
    f.ag_comp = flag("DSGB10_PF_AG_COMP", false);
    f.gate_early = flag("DSGB10_PF_GATE_EARLY", false);
    f.lean_mem = flag("DSGB10_PF_LEAN_MEM", false);
    if (rank == 0 && (f.qnorm_fuse || f.ovl_qa || f.ovl_ffn || f.ovl_agy || f.wosplit || f.wobfuse || f.l2_skipzero || f.l2_batch10 || f.l2_gcols || f.down_v2 || f.l2_direct_rs || f.ag_qq || f.ag_kvq || f.ag_comp || f.gate_early || f.lean_mem || f.a2a_blocks != kRsBlocks))
      std::fprintf(stderr, "pf: opts qnorm=%d ovl_qa=%d ovl_ffn=%d(agy%d) wosplit=%d(n%d,pct%d,a2ab=%d) wobfuse=%d(v%d) l2_skip0=%d l2_b10=%d l2_gc=%d agb=%d dv2=%d drs=%d agqq=%d agkvq=%d agcomp=%d gate_e=%d lean=%d\n",
                   (int)f.qnorm_fuse, f.ovl_qa, (int)f.ovl_ffn, f.ovl_agy, (int)f.wosplit, f.wosplit_n, f.wo_split_pct, f.a2a_blocks,
                   (int)f.wobfuse, f.sum4_var,
                   (int)f.l2_skipzero, (int)f.l2_batch10, f.l2_gcols, f.ag_blocks, f.down_v2, (int)f.l2_direct_rs,
                   (int)f.ag_qq, (int)f.ag_kvq, (int)f.ag_comp, (int)f.gate_early, (int)f.lean_mem);
    init = true;
  }
  return f;
}
static void pf_lean_flags(int rank, bool& lean_mem, bool& wobfuse, bool& qnorm_fuse, bool& ag_qq, bool& ag_kvq) {
  const PfOptFlags& f = pf_opt_flags(rank);
  lean_mem = f.lean_mem;
  wobfuse = f.wobfuse;
  qnorm_fuse = f.qnorm_fuse;
  ag_qq = f.ag_qq;
  ag_kvq = f.ag_kvq;
}

struct AgYState {
  int n_slices = 0;  // >0 when attention_p queued all ag_y slices onto p.cs for zero-stall ffn_p
  int qs[4] = {}, off[4] = {};
  cudaEvent_t ev_in[4] = {}, ev_out[4] = {};
  cudaEvent_t ev_r_in = nullptr, ev_r_out = nullptr;
  void ensure() {
    if (!ev_in[0]) {
      for (auto& e : ev_in) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      for (auto& e : ev_out) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_r_in, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_r_out, cudaEventDisableTiming));
    }
  }
};
static thread_local AgYState g_agy;

void Model::Impl::index_p(int L, int a, int M) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ratio = ratio_of(L), slot = idx_slot(L);
  if (n > 0) {
    const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
    dsk::gemm_fp8_p(p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * kQLora / 32, n, &qs, 1, kQLora, st);
    dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
    ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);  // a bf16 F.linear, as the decode step's
    const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
    if (reindex(L)) {  // layer 20's pool: a CTA per (2048 positions, row)
      attn::IndexScan sc;
      sc.blocks = p.pool;
      sc.nblocks = kPoolBlocks;
      const attn::IndexSel top{kIdxTopk, p.topk_mine, p.topkey, kIdxTopk};
      attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, sc, kPoolBlocks * 8, p.keys,
                        kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
    } else {  // every position so far: the prefill scan, a CTA per 256 positions and rows, in batches of rows
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf, p.pos + r0, rope_yarn, q, nullptr, n, st);
      dsk::index_topk_p(q, p.pos + r0, n, ratio, ik, max_scan, p.idx_batch, p.keys, kstride, kIdxTopk, p.topk_mine,
                        p.topkey, L == 20 ? p.bkeys : nullptr, kPoolBlocks, p.pool, p.poolkey, st);
    }
  }
  comm::allgather(ch, p.topk_mine, p.topk[slot], (size_t)Q * kIdxTopk * 4, st);
}

// ---- the window ------------------------------------------------------------------------------------

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin) {
  Prefill& p = *pf;
  constexpr size_t kv = kHead, sc = kHead / 32;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    uint8_t* rk = ring_kv[L] + slot * kv;
    uint8_t* rs = ring_sc[L] + slot * sc;
    uint8_t* lk = p.lin_kv + (size_t)(q - base) * kv;
    uint8_t* ls = p.lin_sc + (size_t)(q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, st));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters.
static void rs_join(Prefill& p, cudaStream_t st) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// ---- attention ---------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
namespace {
thread_local cudaEvent_t* phases = nullptr;
inline void hybrid_record_phase(int L,int j,cudaStream_t st){
  if(phases && L<20) CUDA_CHECK(cudaEventRecord(phases[8*L+j],st));
}
}
void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  NVTX_RANGE("attn L%02d", L);
  hybrid_record_phase(L,1,st);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const PfOptFlags& pfopt = pf_opt_flags(rank);
  const int ncomp = kv_src(L) && win_lo < 0 ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  const bool do_attn_ovl = (pf_ovl_mode(rank) & 1) && M >= 1024;
  const bool do_ag_qq = pfopt.ag_qq && (((size_t)Q * (kQLora / 32)) % 16 == 0);
  const bool do_ag_kvq = pfopt.ag_kvq && win_lo < 0;
  const bool lean_qa = pfopt.lean_mem && pfopt.ag_qq;
  const bool lean_kvx = pfopt.lean_mem && pfopt.ag_kvq;
  if (lean_qa && !do_ag_qq) die("attention_p: lean_mem+ag_qq requires do_ag_qq (Q=%d)", Q);
  if (lean_kvx && !do_ag_kvq && 4 * Q > std::max(p.Q, kReplay))
    die("attention_p: lean_mem+ag_kvq kvx overflow (Q=%d, cap=%d)", Q, std::max(p.Q, kReplay));
  auto qa_at = [&](int row) -> bf16* { return p.qa + (size_t)(lean_qa ? (row - r0) : row) * kQLora; };
  bf16* const my_kvx = (lean_kvx && do_ag_kvq) ? p.kvx : (p.kvx + (size_t)r0 * kHead);
  const int comp_ratio = ncomp ? ratio_of(L) : 0;
  const size_t comp_j0 = ncomp ? (size_t)(a / comp_ratio) : 0;
  const size_t comp_qe = ncomp ? (size_t)(Q / comp_ratio) : 0;
  bool do_ag_comp = false;
  if (ncomp && pfopt.ag_comp && M == 4 * Q && (a % (4 * comp_ratio) == 0) && (Q % (4 * comp_ratio) == 0)) {
    const KvSrc& k = kvs[kv_slot(L)];
    if ((k.cap % 4 == 0) && (comp_j0 + 4 * comp_qe <= (size_t)k.cap) &&
        ((((uintptr_t)(k.iksc + comp_j0 * 4)) & 15) == 0)) {
      do_ag_comp = true;
    }
  }
  auto run_qnorm_range = [&](int beg, int cnt) {
    if (cnt <= 0) return;
    if (pfopt.qnorm_fuse)
      attn::q_norm_act_quant(U(qa_at(beg)), U(w.q_norm), p.qq + (size_t)beg * kQLora,
                             p.qs + (size_t)beg * (kQLora / 32), cnt, st);
    else {
      attn::q_norm(U(qa_at(beg)), U(w.q_norm), U(p.qr + (size_t)beg * kQLora), cnt, st);
      dsk::act_quant(p.qr + (size_t)beg * kQLora, cnt, kQLora, p.qq + (size_t)beg * kQLora,
                     p.qs + (size_t)beg * (kQLora / 32), st);
    }
  };
  auto run_wqb_range = [&](int beg, int cnt) {
    if (cnt <= 0) return;
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q + (size_t)beg * kQ, kQ};
    dsk::gemm_fp8_p(p.qq + (size_t)beg * kQLora, p.qs + (size_t)beg * (kQLora / 32), cnt, &qseg, 1, kQLora, st);
  };
  auto run_qnorm_quant = [&]() { run_qnorm_range(0, M); };
  auto run_qnorm_wqb_range = [&](int beg, int cnt) {
    if (cnt <= 0) return;
    run_qnorm_range(beg, cnt);
    run_wqb_range(beg, cnt);
  };
  auto run_local_kv_comp = [&]() {
    if (n <= 0) return;
    if (do_ag_kvq) attn::kv_write(U(my_kvx), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);
    if (do_ag_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{comp_ratio, nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf + (size_t)r0 * kHead, ncomp > 1 ? p.cscf + (size_t)r0 * kHead : nullptr,
                            p.pos + r0, n, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                            k.compressed(), k.keys(), nullptr, 0, st);
    }
  };
  auto run_global_kv_comp = [&]() {
    if (!do_ag_kvq) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
    if (ncomp && !do_ag_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{comp_ratio, nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                            k.compressed(), k.keys(), nullptr, 0, st);
    }
  };
  auto fill_ag_kv = [&](comm::AgSeg* out) -> int {
    int cnt = 0;
    if (do_ag_kvq) {
      uint8_t* lkv0 = p.lin_kv + (size_t)(a - base) * kHead;
      uint8_t* lsc0 = p.lin_sc + (size_t)(a - base) * (kHead / 32);
      out[cnt++] = {lkv0 + (size_t)r0 * kHead, lkv0, (size_t)Q * kHead};
      out[cnt++] = {lsc0 + (size_t)r0 * (kHead / 32), lsc0, (size_t)Q * (kHead / 32)};
    } else {
      out[cnt++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
    }
    if (ncomp) {
      if (do_ag_comp) {
        const KvSrc& k = kvs[kv_slot(L)];
        const size_t my_j = comp_j0 + (size_t)rank * comp_qe;
        out[cnt++] = {k.ckv + my_j * 256, k.ckv + comp_j0 * 256, comp_qe * 256};
        out[cnt++] = {k.csc + my_j * 32, k.csc + comp_j0 * 32, comp_qe * 32};
        out[cnt++] = {k.ik + my_j * 64, k.ik + comp_j0 * 64, comp_qe * 64};
        out[cnt++] = {k.iksc + my_j * 4, k.iksc + comp_j0 * 4, comp_qe * 4};
      } else {
        out[cnt++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
        if (ncomp > 1) out[cnt++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
      }
    }
    return cnt;
  };
  if (do_attn_ovl && pfopt.ovl_qa >= 2 && Q >= 32 && (Q % 2 == 0)) {
    // 2-half qa (or quantized qq+qs) allgather overlapped with wkv/comp + own wqb + peers half0/half1 wqb!
    const int Q0 = Q / 2, Q1 = Q - Q0;
    const int n0 = std::min(n, Q0), n1 = std::max(0, n - Q0);
    const bool do_ag_qq_half =
        do_ag_qq && (((size_t)Q0 * (kQLora / 32)) % 16 == 0) && (((size_t)Q1 * (kQLora / 32)) % 16 == 0);
    if (lean_qa && !do_ag_qq_half) die("attention_p: lean_mem+ag_qq requires do_ag_qq_half (Q=%d)", Q);
    if (n0 > 0) {
      const dsk::Fp8Seg qa_seg0{g.wqa, g.sqa, qa_at(r0), kQLora};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n0, &qa_seg0, 1, kDim, st);
      if (do_ag_qq_half) run_qnorm_range(r0, n0);
    }
    cs_after(p, st, 0);
    if (do_ag_qq_half) {
      const comm::AgSeg ag_qq0[2] = {
          {p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q0 * kQLora, (size_t)Q * kQLora},
          {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q0 * (kQLora / 32), (size_t)Q * (kQLora / 32)}};
      comm::allgather_multi(ch, ag_qq0, 2, p.cs, pfopt.ag_blocks);
    } else {
      const comm::AgSeg ag_qa0{p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q0 * kQLora * 2, (size_t)Q * kQLora * 2};
      comm::allgather_multi(ch, &ag_qa0, 1, p.cs, pfopt.ag_blocks);
    }
    if (n1 > 0) {
      const dsk::Fp8Seg qa_seg1{g.wqa, g.sqa, qa_at(r0 + Q0), kQLora};
      dsk::gemm_fp8_p(p.yq + (size_t)(r0 + Q0) * kDim, p.ys + (size_t)(r0 + Q0) * (kDim / 32), n1, &qa_seg1, 1, kDim, st);
      if (do_ag_qq_half) run_qnorm_range(r0 + Q0, n1);
    }
    if (n > 0) {
      const dsk::Fp8Seg kv_seg{g.wkv, g.skv, my_kvx, kHead};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &kv_seg, 1, kDim, st);
      if (ncomp) {
        dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
        if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
        else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
      }
      run_local_kv_comp();
    }
    ring_copy(L, base, a, base, true);
    if (do_ag_qq_half) run_wqb_range(r0, n);
    else run_qnorm_wqb_range(r0, n);
    rs_join(p, st);
    cs_after(p, st, 1);
    if (do_ag_qq_half) {
      const comm::AgSeg ag_qq1[2] = {
          {p.qq + (size_t)(r0 + Q0) * kQLora, p.qq + (size_t)Q0 * kQLora, (size_t)Q1 * kQLora, (size_t)Q * kQLora},
          {p.qs + (size_t)(r0 + Q0) * (kQLora / 32), p.qs + (size_t)Q0 * (kQLora / 32), (size_t)Q1 * (kQLora / 32),
           (size_t)Q * (kQLora / 32)}};
      comm::allgather_multi(ch, ag_qq1, 2, p.cs, pfopt.ag_blocks);
    } else {
      const comm::AgSeg ag_qa1{p.qa + (size_t)(r0 + Q0) * kQLora, p.qa + (size_t)Q0 * kQLora, (size_t)Q1 * kQLora * 2,
                               (size_t)Q * kQLora * 2};
      comm::allgather_multi(ch, &ag_qa1, 1, p.cs, pfopt.ag_blocks);
    }
    for (int k = 0; k < kRanks; ++k) {
      if (k == rank) continue;
      const int beg = k * Q, cnt = std::min(Q0, std::max(0, M - beg));
      if (do_ag_qq_half) run_wqb_range(beg, cnt);
      else run_qnorm_wqb_range(beg, cnt);
    }
    rs_join(p, st);
    cs_after(p, st, 2);
    comm::AgSeg ag_kv[comm::kMaxAgSegs];
    const int n_ag_kv = fill_ag_kv(ag_kv);
    comm::allgather_multi(ch, ag_kv, n_ag_kv, p.cs, pfopt.ag_blocks);
    for (int k = 0; k < kRanks; ++k) {
      if (k == rank) continue;
      const int beg = k * Q + Q0, cnt = std::min(Q1, std::max(0, M - beg));
      if (do_ag_qq_half) run_wqb_range(beg, cnt);
      else run_qnorm_wqb_range(beg, cnt);
    }
    rs_join(p, st);
    run_global_kv_comp();
  } else if (do_attn_ovl && pfopt.ovl_qa == 1) {
    // Run wq_a first, immediately start allgather(qa or qq+qs) on p.cs while wkv + compressor + ring_copy run on st.
    if (n > 0) {
      const dsk::Fp8Seg qa_seg{g.wqa, g.sqa, qa_at(r0), kQLora};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &qa_seg, 1, kDim, st);
      if (do_ag_qq) run_qnorm_range(r0, n);
    }
    cs_after(p, st, 0);
    if (do_ag_qq) {
      const comm::AgSeg ag_qq[2] = {{p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q * kQLora},
                                    {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q * (kQLora / 32)}};
      comm::allgather_multi(ch, ag_qq, 2, p.cs, pfopt.ag_blocks);
    } else {
      const comm::AgSeg ag_qa{p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2};
      comm::allgather_multi(ch, &ag_qa, 1, p.cs, pfopt.ag_blocks);
    }
    if (n > 0) {
      const dsk::Fp8Seg kv_seg{g.wkv, g.skv, my_kvx, kHead};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &kv_seg, 1, kDim, st);
      if (ncomp) {
        dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
        if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
        else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
      }
      run_local_kv_comp();
    }
    ring_copy(L, base, a, base, true);
    rs_join(p, st);
    cs_after(p, st, 1);
    comm::AgSeg ag_kv[comm::kMaxAgSegs];
    const int n_ag_kv = fill_ag_kv(ag_kv);
    comm::allgather_multi(ch, ag_kv, n_ag_kv, p.cs, pfopt.ag_blocks);
    if (!do_ag_qq) run_qnorm_quant();
    run_wqb_range(0, M);
    rs_join(p, st);
    run_global_kv_comp();
  } else {
    // this rank's rows of wq_a, wkv and the compressor (all of each), then every row by all-gather
    if (n > 0) {
      const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, qa_at(r0), kQLora},
                                  {g.wkv, g.skv, my_kvx, kHead}};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
      if (do_ag_qq) run_qnorm_range(r0, n);
      if (ncomp) {
        dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
        if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
        else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);  // ratio 1: model.py projects in bf16
      }
      run_local_kv_comp();
    }
    if (do_attn_ovl) {
      if (do_ag_qq) {
        const comm::AgSeg ag_qq[2] = {{p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q * kQLora},
                                      {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q * (kQLora / 32)}};
        comm::allgather_multi(ch, ag_qq, 2, st);
      } else {
        comm::allgather(ch, p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2, st);
      }
      cs_after(p, st, 0);
      comm::AgSeg ag_kv[comm::kMaxAgSegs];
      const int n_ag_kv = fill_ag_kv(ag_kv);
      comm::allgather_multi(ch, ag_kv, n_ag_kv, p.cs, kRsBlocks);
      if (!do_ag_qq) run_qnorm_quant();
      run_wqb_range(0, M);
      ring_copy(L, base, a, base, true);
      rs_join(p, st);
      run_global_kv_comp();
    } else {
      comm::AgSeg ag_qa[2];
      int n_qa = 0;
      if (do_ag_qq) {
        ag_qa[n_qa++] = {p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q * kQLora};
        ag_qa[n_qa++] = {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q * (kQLora / 32)};
      } else {
        ag_qa[n_qa++] = {p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2};
      }
      comm::AgSeg ag_kv[comm::kMaxAgSegs];
      const int n_kv = fill_ag_kv(ag_kv);
      if (n_qa + n_kv <= comm::kMaxAgSegs) {
        comm::AgSeg ag[comm::kMaxAgSegs];
        for (int i = 0; i < n_qa; ++i) ag[i] = ag_qa[i];
        for (int i = 0; i < n_kv; ++i) ag[n_qa + i] = ag_kv[i];
        comm::allgather_multi(ch, ag, n_qa + n_kv, st);
      } else {
        comm::allgather_multi(ch, ag_qa, n_qa, st);
        comm::allgather_multi(ch, ag_kv, n_kv, st);
      }
      ring_copy(L, base, a, base, true);
      run_global_kv_comp();
      if (!do_ag_qq) run_qnorm_quant();
      run_wqb_range(0, M);
    }
  }
  if (idx_src(L)) index_p(L, a, M);
  hybrid_record_phase(L,2,st);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos, M, tab, win, ckv, tk, kmax, w.sink, U(p.o), st, std::max(win_lo, 0));
  // the window's last 256 positions back into the ring; snapshots of it inside the chunk
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
  }
  hybrid_record_phase(L,3,st);
  // output projections: wo_a on every row (this rank's heads); then wo_b on this rank's rows with every
  // rank's slice of it, whose inputs (every rank's wo_a outputs for these rows) an all-to-all brings on
  // the comm stream while this rank's own slice computes. The bf16 partials, added in rank order, are
  // the sums a reduce-scatter of every row's partials gives, for a fifth of its traffic. Then the
  // boundary on this rank's rows: mid and the FFN's input
  const bool do_wosplit = pfopt.wosplit && M >= 1024 && Q >= 16 && (Q % 2 == 0);
  const size_t wob_stride = (size_t)kDim * kOPart, sob_stride = (size_t)(kDim / 32) * (kOPart / 32);
  if (do_wosplit) {
    // S-way split (S = 2, 3, or 4) with per-chunk completion events ev_a2a[i]:
    // 1) Launch all S chunks of wo_a on st; each triggers alltoall_rows(i) on p.cs via ev_grp[i] and
    //    records ev_a2a[i], queueing all S alltoall_rows back-to-back without stalling st on earlier chunks.
    // 2) For each chunk i = 0..S-1, st waits only on ev_a2a[i], runs wo_b(i), and (when do_ffn_h0) runs
    //    hc_boundary(i) right away (overlapping later alltoall_rows!). After ag_last finishes hc_boundary,
    //    ag_y0 is queued on p.cs (starts immediately after alltoall(S-1) and overlaps remaining wo_b+hc).
    static thread_local cudaEvent_t ev_a2a[4] = {};
    static thread_local cudaEvent_t ev_ag = nullptr;
    if (!ev_a2a[0]) {
      for (auto& e : ev_a2a) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_ag, cudaEventDisableTiming));
    }
    int S = pfopt.wosplit_n;
    if (Q < S * 16) S = 2;
    const int align = (Q >= 512 && (Q % 64 == 0)) ? 64 : 8;
    auto ralign = [&](int v) {
      const int r = ((v + align / 2) / align) * align;
      return std::max(align, r);
    };
    int qs[4] = {}, off[4] = {};
    const int pct = pfopt.wo_split_pct > 0 ? std::clamp(pfopt.wo_split_pct, 10, 90) : (S == 2 ? 50 : 25);
    if (S == 2 && pct == 50) {
      qs[0] = Q / 2;
      qs[1] = Q - qs[0];
    } else {
      qs[0] = std::min(ralign((int)((int64_t)Q * pct / 100)), Q - (S - 1) * align);
      int rem = Q - qs[0];
      for (int i = 1; i < S - 1; ++i) {
        qs[i] = std::min(ralign(rem / (S - i)), rem - (S - 1 - i) * align);
        rem -= qs[i];
      }
      qs[S - 1] = rem;
    }
    for (int i = 0, o = 0; i < S; ++i) {
      off[i] = o;
      o += qs[i];
    }

    for (int i = 0; i < S; ++i) {
      const int oi = off[i], qi = qs[i];
      uint8_t* oqi = p.oq + (size_t)4 * oi * kOPart;
      uint8_t* osi = p.os + (size_t)4 * oi * (kOPart / 32);
      uint8_t* oqai = p.oqa + (size_t)4 * oi * kOPart;
      uint8_t* osai = p.osa + (size_t)4 * oi * (kOPart / 32);
      dsk::gemm_woa_split_p(p.o, Q, oi, qi, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, oqi, osi, st);
      cs_after(p, st, i);
      const comm::A2aSeg oai[2] = {{oqi, kOPart, oqai, kOPart, kOPart},
                                   {osi, kOPart / 32, osai, kOPart / 32, kOPart / 32}};
      comm::alltoall_rows(ch, oai, 2, qi, p.cs, pfopt.a2a_blocks);
      CUDA_CHECK(cudaEventRecord(ev_a2a[i], p.cs));
    }

    const bool do_ffn_h0 = pfopt.ovl_ffn && (pf_ovl_mode(rank) & 2) && !opt.wave_probe && M >= 2048;
    const int ovl_agy = do_ffn_h0 ? pfopt.ovl_agy : 0;
    if (ovl_agy) {
      g_agy.ensure();
      g_agy.n_slices = 0;
    }
    const int ag_last = (S == 2) ? 0 : 1;
    const int Q_ag0 = off[ag_last] + qs[ag_last];
    for (int i = 0; i < S; ++i) {
      const int oi = off[i], qi = qs[i];
      const int ni = std::max(0, std::min(n - oi, qi));
      uint8_t* oqai = p.oqa + (size_t)4 * oi * kOPart;
      uint8_t* osai = p.osa + (size_t)4 * oi * (kOPart / 32);
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_a2a[i], 0));
      if (ni > 0) {
        if (pfopt.wobfuse) {
          dsk::gemm_fp8_sum4_p(oqai, osai, (size_t)qi * kOPart, (size_t)qi * (kOPart / 32), ni, g.wob, g.sob,
                               wob_stride, sob_stride, kDim, kOPart, p.sub + (size_t)oi * kDim, st, pfopt.sum4_var);
        } else {
          for (int k = 0; k < kRanks; ++k) {
            const dsk::Fp8Seg seg{g.wob + k * wob_stride, g.sob + k * sob_stride,
                                  p.part + (size_t)k * qi * kDim, kDim};
            dsk::gemm_fp8_p(oqai + (size_t)k * qi * kOPart, osai + (size_t)k * qi * (kOPart / 32), ni, &seg, 1, kOPart,
                            st);
          }
          dsk::sum4_bf16_p(p.part, (size_t)qi * kDim, (size_t)ni * kDim, p.sub + (size_t)oi * kDim, st);
        }
        if (do_ffn_h0)
          boundary_p(ni, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb, oi);
      }
      if (ovl_agy == 1) {
        // Fire ag_y(i) immediately after hc_boundary(i) -> zero p.cs idle gap after alltoall(S-1)!
        const int si = g_agy.n_slices++;
        g_agy.off[si] = oi;
        g_agy.qs[si] = qi;
        CUDA_CHECK(cudaEventRecord(g_agy.ev_in[si], st));
        CUDA_CHECK(cudaStreamWaitEvent(p.cs, g_agy.ev_in[si], 0));
        const comm::AgSeg ag_yi[2] = {
            {p.yq + (size_t)(r0 + oi) * kDim, p.yq + (size_t)oi * kDim, (size_t)qi * kDim, (size_t)Q * kDim},
            {p.ys + (size_t)(r0 + oi) * (kDim / 32), p.ys + (size_t)oi * (kDim / 32), (size_t)qi * (kDim / 32),
             (size_t)Q * (kDim / 32)}};
        comm::allgather_multi(ch, ag_yi, 2, p.cs, pfopt.ag_blocks);
        CUDA_CHECK(cudaEventRecord(g_agy.ev_out[si], p.cs));
        p.yq_h0_inflight = true;
        p.yq_h0_q0 = Q;
      } else if (ovl_agy == 2 && (i == 0 || i == S - 1)) {
        // 2-slice early-start ag_y: slice 0 right after hc_boundary(0), slice 1 right after hc_boundary(S-1).
        const int si = g_agy.n_slices++;
        const int a_off = (i == 0) ? 0 : qs[0];
        const int a_len = (i == 0) ? qs[0] : (Q - qs[0]);
        g_agy.off[si] = a_off;
        g_agy.qs[si] = a_len;
        CUDA_CHECK(cudaEventRecord(g_agy.ev_in[si], st));
        CUDA_CHECK(cudaStreamWaitEvent(p.cs, g_agy.ev_in[si], 0));
        const comm::AgSeg ag_yi[2] = {
            {p.yq + (size_t)(r0 + a_off) * kDim, p.yq + (size_t)a_off * kDim, (size_t)a_len * kDim, (size_t)Q * kDim},
            {p.ys + (size_t)(r0 + a_off) * (kDim / 32), p.ys + (size_t)a_off * (kDim / 32),
             (size_t)a_len * (kDim / 32), (size_t)Q * (kDim / 32)}};
        comm::allgather_multi(ch, ag_yi, 2, p.cs, pfopt.ag_blocks);
        CUDA_CHECK(cudaEventRecord(g_agy.ev_out[si], p.cs));
        p.yq_h0_inflight = true;
        p.yq_h0_q0 = Q;
      } else if (do_ffn_h0 && !ovl_agy && i == ag_last) {
        CUDA_CHECK(cudaEventRecord(ev_ag, st));
        CUDA_CHECK(cudaStreamWaitEvent(p.cs, ev_ag, 0));
        const comm::AgSeg ag_y0[2] = {
            {p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q_ag0 * kDim, (size_t)Q * kDim},
            {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q_ag0 * (kDim / 32), (size_t)Q * (kDim / 32)}};
        comm::allgather_multi(ch, ag_y0, 2, p.cs, pfopt.ag_blocks);
        p.yq_h0_inflight = true;
        p.yq_h0_q0 = Q_ag0;
      }
    }
    if (!do_ffn_h0 && n > 0)
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb, 0);
  } else {
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    cs_after(p, st, 0);
    const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                                {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
    comm::alltoall_rows(ch, oa, 2, Q, p.cs, pfopt.a2a_blocks);
    if (pfopt.wobfuse) {
      rs_join(p, st);
      if (n > 0) {
        dsk::gemm_fp8_sum4_p(p.oqa, p.osa, (size_t)Q * kOPart, (size_t)Q * (kOPart / 32), n, g.wob, g.sob,
                             wob_stride, sob_stride, kDim, kOPart, p.sub, st, pfopt.sum4_var);
        boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
      }
    } else {
      auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
        const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                              p.part + (size_t)k * Q * kDim, kDim};
        dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
      };
      if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
      rs_join(p, st);
      if (n > 0) {
        for (int k = 0; k < kRanks; ++k)
          if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
        dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
        boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
      }
    }
  }
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
// DSGB10_PF_RSB=CB[,RB[,AB]] (unset: kCombRsBlocks, kRsBlocks, kRsBlocks)
static const int* pf_rsb() {
  static int b[4] = {0, kCombRsBlocks, kRsBlocks, kRsBlocks};
  if (!b[0]) {
    if (const char* e = std::getenv("DSGB10_PF_RSB")) {
      std::sscanf(e, "%d,%d,%d", &b[1], &b[2], &b[3]);
      for (int i = 1; i < 4; ++i) b[i] = b[i] < 1 ? 1 : b[i] > 48 ? 48 : b[i];
      std::fprintf(stderr, "pf: combine-rs blocks %d, reduce-scatter blocks %d, all-to-all blocks %d\n", b[1], b[2], b[3]);
    }
    b[0] = 1;
  }
  return b;
}


// DSGB10_PF_L2DOWN: 0 = stock down+combine_rs, 1 = ping-pong persisting-L2 atomic down+RS (default),
// 2 = single persisting-L2 c512 + staged DRAM RS. DSGB10_PF_L2RSB: CTAs for L2 RS (default 16).
static int pf_l2down_mode(int rank) {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_L2DOWN");
    v = (e && *e) ? std::atoi(e) : 3;
    if (v < 0 || v > 4) v = 3;
    if (rank == 0) std::fprintf(stderr, "pf: L2-resident MoE down+RS mode=%d (DSGB10_PF_L2DOWN)\n", v);
  }
  return v;
}
static int pf_l2rsb(int rank) {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_L2RSB");
    v = (e && *e) ? std::atoi(e) : 16;
    if (v < 1) v = 1;
    if (v > 48) v = 48;
    if (rank == 0 && e && *e) std::fprintf(stderr, "pf: L2-resident MoE RS blocks=%d (DSGB10_PF_L2RSB)\n", v);
  }
  return v;
}
static void set_l2_persist_window(cudaStream_t s, void* ptr, size_t bytes) {
  cudaStreamAttrValue attr{};
  if (bytes > 0) {
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  }
  CUDA_CHECK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr));
}

void Model::Impl::ffn_p(int L, int M) {
  NVTX_RANGE("ffn L%02d", L);
  hybrid_record_phase(L,4,st);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const PfOptFlags& pfopt_f = pf_opt_flags(rank);
  const bool do_ovl = (pf_ovl_mode(rank) & 2) && M >= 1024;
  const bool sh_ovl = do_ovl && Q >= 512 && (Q % 128 == 0) && (n == Q || r0 + n == M);
  const bool yq_h0_was = p.yq_h0_inflight;
  p.yq_h0_inflight = false;
  const int agy_ns = yq_h0_was ? g_agy.n_slices : 0;
  g_agy.n_slices = 0;
  if (agy_ns > 0) {
    // Zero-stall FFN entry: local p.y / p.yq[r0..r0+n) / p.ys[r0..r0+n) are already ready!
    // Run gate + router_topk + enqueue ag_r + local moe_shared_rows BEFORE waiting on any remote ag_y slice.
    if (n > 0) {
      dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
      dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                       kRouteScale, st);
      if (!img_span.empty() && w.gate_bias_vl)
        img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
          dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                           p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
        });
    }
    CUDA_CHECK(cudaEventRecord(g_agy.ev_r_in, st));
    CUDA_CHECK(cudaStreamWaitEvent(p.cs, g_agy.ev_r_in, 0));
    const comm::AgSeg ag_r[2] = {{p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                                 {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
    comm::allgather_multi(ch, ag_r, 2, p.cs, pfopt_f.ag_blocks);
    CUDA_CHECK(cudaEventRecord(g_agy.ev_r_out, p.cs));
    if (n > 0 && sh_ovl) dsk::moe_shared_rows(p.yq, p.ys, r0, n, M, kExperts, w.moe, p.moe_ws, st);
    if (sh_ovl) {
      for (int i = 0; i < agy_ns; ++i) {
        CUDA_CHECK(cudaStreamWaitEvent(st, g_agy.ev_out[i], 0));
        const int oi = g_agy.off[i], qi = g_agy.qs[i];
        for (int k = 0; k < kRanks; ++k) {
          if (k == rank) continue;
          const int beg = k * Q + oi, cnt = std::min(qi, std::max(0, M - beg));
          if (cnt > 0) dsk::moe_shared_rows(p.yq, p.ys, beg, cnt, M, kExperts, w.moe, p.moe_ws, st);
        }
      }
    }
    // Wait on ev_r_out (last collective on FIFO p.cs -> guarantees all ag_y slices AND ag_r are done!).
    CUDA_CHECK(cudaStreamWaitEvent(st, g_agy.ev_r_out, 0));
  } else if (yq_h0_was) {
    const int Q0 = p.yq_h0_q0, Q1 = Q - Q0;
    if (pfopt_f.gate_early) {
      // Zero-stall FFN entry (DSGB10_PF_GATE_EARLY=1): keep ONE clean ag_y1, ONE clean ag_r, and exact
      // same moe_shared_rows launches, while moving local gate + router_topk + own moe_shared_rows BEFORE
      // waiting on ag_y0 and chaining ag_y1 -> ag_r back-to-back on p.cs!
      static thread_local cudaEvent_t ev_y0_done = nullptr, ev_y1_done = nullptr;
      if (!ev_y0_done) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_y0_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_y1_done, cudaEventDisableTiming));
      }
      CUDA_CHECK(cudaEventRecord(ev_y0_done, p.cs));
      cs_after(p, st, 0);
      const comm::AgSeg ag_y1[2] = {
          {p.yq + (size_t)(r0 + Q0) * kDim, p.yq + (size_t)Q0 * kDim, (size_t)Q1 * kDim, (size_t)Q * kDim},
          {p.ys + (size_t)(r0 + Q0) * (kDim / 32), p.ys + (size_t)Q0 * (kDim / 32), (size_t)Q1 * (kDim / 32),
           (size_t)Q * (kDim / 32)}};
      comm::allgather_multi(ch, ag_y1, 2, p.cs, pfopt_f.ag_blocks);
      CUDA_CHECK(cudaEventRecord(ev_y1_done, p.cs));
      if (n > 0) {
        dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
        dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                         kRouteScale, st);
        if (!img_span.empty() && w.gate_bias_vl)
          img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
            dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                             p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
          });
      }
      cs_after(p, st, 1);
      const comm::AgSeg ag_r[2] = {{p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                                   {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
      comm::allgather_multi(ch, ag_r, 2, p.cs, pfopt_f.ag_blocks);
      if (n > 0 && sh_ovl) dsk::moe_shared_rows(p.yq, p.ys, r0, n, M, kExperts, w.moe, p.moe_ws, st);
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_y0_done, 0));
      if (sh_ovl) {
        for (int k = 0; k < kRanks; ++k) {
          if (k == rank) continue;
          const int beg = k * Q, cnt = std::min(Q0, std::max(0, M - beg));
          if (cnt > 0) dsk::moe_shared_rows(p.yq, p.ys, beg, cnt, M, kExperts, w.moe, p.moe_ws, st);
        }
      }
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_y1_done, 0));
      if (sh_ovl) {
        for (int k = 0; k < kRanks; ++k) {
          if (k == rank) continue;
          const int beg = k * Q + Q0, cnt = std::min(Q1, std::max(0, M - beg));
          if (cnt > 0) dsk::moe_shared_rows(p.yq, p.ys, beg, cnt, M, kExperts, w.moe, p.moe_ws, st);
        }
      }
      rs_join(p, st);
    } else {
      rs_join(p, st);  // Half 0 (yq, ys) is ready on all 4 ranks!
      cs_after(p, st, 0);
      const comm::AgSeg ag_y1[2] = {
          {p.yq + (size_t)(r0 + Q0) * kDim, p.yq + (size_t)Q0 * kDim, (size_t)Q1 * kDim, (size_t)Q * kDim},
          {p.ys + (size_t)(r0 + Q0) * (kDim / 32), p.ys + (size_t)Q0 * (kDim / 32), (size_t)Q1 * (kDim / 32),
           (size_t)Q * (kDim / 32)}};
      comm::allgather_multi(ch, ag_y1, 2, p.cs, pfopt_f.ag_blocks);
      if (n > 0) {
        dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
        dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                         kRouteScale, st);
        if (!img_span.empty() && w.gate_bias_vl)
          img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
            dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                             p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
          });
        if (sh_ovl) dsk::moe_shared_rows(p.yq, p.ys, r0, n, M, kExperts, w.moe, p.moe_ws, st);
      }
      if (sh_ovl) {
        for (int k = 0; k < kRanks; ++k) {
          if (k == rank) continue;
          const int beg = k * Q, cnt = std::min(Q0, std::max(0, M - beg));
          if (cnt > 0) dsk::moe_shared_rows(p.yq, p.ys, beg, cnt, M, kExperts, w.moe, p.moe_ws, st);
        }
      }
      rs_join(p, st);  // Half 1 (yq, ys) ready!
      cs_after(p, st, 1);
      const comm::AgSeg ag_r[2] = {{p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                                   {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
      comm::allgather_multi(ch, ag_r, 2, p.cs, pfopt_f.ag_blocks);
      if (sh_ovl) {
        for (int k = 0; k < kRanks; ++k) {
          if (k == rank) continue;
          const int beg = k * Q + Q0, cnt = std::min(Q1, std::max(0, M - beg));
          if (cnt > 0) dsk::moe_shared_rows(p.yq, p.ys, beg, cnt, M, kExperts, w.moe, p.moe_ws, st);
        }
      }
      rs_join(p, st);
    }
  } else if (do_ovl) {
    cs_after(p, st, 0);
    const comm::AgSeg ag_y[2] = {{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
                                 {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)}};
    comm::allgather_multi(ch, ag_y, 2, p.cs, pfopt_f.ag_blocks);
    if (n > 0) {
      dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
      dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                       kRouteScale, st);
      if (!img_span.empty() && w.gate_bias_vl)
        img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
          dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                           p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
        });
      if (sh_ovl) dsk::moe_shared_rows(p.yq, p.ys, r0, n, M, kExperts, w.moe, p.moe_ws, st);
    }
    rs_join(p, st);
    cs_after(p, st, 1);
    const comm::AgSeg ag_r[2] = {{p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                                 {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
    comm::allgather_multi(ch, ag_r, 2, p.cs, pfopt_f.ag_blocks);
    if (sh_ovl) {
      if (r0 > 0) dsk::moe_shared_rows(p.yq, p.ys, 0, r0, M, kExperts, w.moe, p.moe_ws, st);
      if (r0 + n < M) dsk::moe_shared_rows(p.yq, p.ys, r0 + n, M - (r0 + n), M, kExperts, w.moe, p.moe_ws, st);
    }
    rs_join(p, st);
  } else {
    if (n > 0) {
      dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
      dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                       kRouteScale, st);
      if (!img_span.empty() && w.gate_bias_vl)
        img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
          dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                           p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
        });
    }
    const comm::AgSeg ag[4] = {{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
                               {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)},
                               {p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                               {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
    comm::allgather_multi(ch, ag, 4, st);
  }
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  hybrid_record_phase(L,5,st);
  const bool fuses = dsk::moe_prefill_fuses(M);
  const int l2mode = (!fuses) ? pf_l2down_mode(rank) : 0;
  // y_mode: 0 = exact FP32, 1 = FP16 (DOWN_V2=2), 2 = native Blackwell BF16 atomic (DOWN_V2=3, 16 MiB @ gcols=512!)
  const int y_mode = (l2mode == 3 && dsk::moe_up128_mode() == 0)
                         ? (pfopt_f.down_v2 == 3 ? 2 : (pfopt_f.down_v2 == 2 ? 1 : 0))
                         : 0;
  const bool half_y = (y_mode >= 1);
  int l2_gcols = 0;
  if (l2mode >= 1 && l2mode <= 3 && p.l2_persist_max >= (8u << 20)) {
    if (half_y) {
      const size_t cap = std::min<size_t>(p.l2_persist_max, 18u << 20);
      for (int gc : {1024, 512, 256}) {
        if (kDim % gc == 0 && (size_t)M * (size_t)gc * 2u <= cap) { l2_gcols = gc; break; }
      }
    } else {
      l2_gcols = dsk::moe_l2_group_cols(M, l2mode == 1 ? 1 : 2, p.l2_persist_max);
    }
  }
  const bool allow_dv2_gc = (l2mode >= 2) && (pfopt_f.down_v2 >= 1) && (dsk::moe_up128_mode() == 0) &&
                            (pfopt_f.l2_gcols >= 256) && (pfopt_f.l2_gcols % 32 == 0);
  if (l2_gcols > 0 && pfopt_f.l2_gcols > 0 && (kDim % pfopt_f.l2_gcols == 0) &&
      ((pfopt_f.l2_gcols % 128 == 0) || allow_dv2_gc))
    l2_gcols = pfopt_f.l2_gcols;
  dsk::MoePCfg mc;
  mc.phases = sh_ovl ? (1 | 4) : (1 | 2 | 4);
  mc.l2down = (l2_gcols > 0);
  dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
  hybrid_record_phase(L,6,st);
  if (l2_gcols > 0) {
    static size_t cur_plimit = 0;
    const int ngrp = kDim / l2_gcols;
    const size_t ybytes = (size_t)M * (size_t)l2_gcols * (half_y ? 2u : 4u);
    const size_t pbytes = (l2mode == 1 ? 2u : 1u) * ybytes;
    float* y_l2 = dsk::moe_l2_accum_buf(p.moe_ws, M, kExperts);
    const int l2rsb = pf_l2rsb(rank);
    // Dedicated p.l2s stream holds the persisting window so st NEVER gets missProp=Streaming!
    // l2sync: 1 = full sync before+after (baseline), 2 = single hidden sync on p.l2s under p.cs rs_tail (default!)
    const size_t cap_pb = std::min(pbytes, std::min<size_t>(p.l2_persist_max, 18u << 20));
    static const int l2sync_m = [&]() {
      const char* e = std::getenv("DSGB10_PF_L2SYNC");
      return (e && *e) ? std::atoi(e) : 1;
    }();
    if (l2sync_m == 1) {
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap_pb));
      set_l2_persist_window(p.l2s, y_l2, cap_pb);
      p.l2_win_ptr = y_l2;
      p.l2_win_bytes = cap_pb;
    } else {
      if (cur_plimit < cap_pb) {
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap_pb));
        cur_plimit = cap_pb;
      }
      if (p.l2_win_ptr != y_l2 || p.l2_win_bytes != cap_pb) {
        set_l2_persist_window(p.l2s, y_l2, cap_pb);
        p.l2_win_ptr = y_l2;
        p.l2_win_bytes = cap_pb;
      }
    }
    const PfOptFlags& pfopt = pf_opt_flags(rank);
    CUDA_CHECK(cudaEventRecord(p.ev_l2_up, st));
    CUDA_CHECK(cudaStreamWaitEvent(p.l2s, p.ev_l2_up, 0));
    const bool already_zero = pfopt.l2_skipzero && l2mode != 1 && p.l2_zero_ptr == y_l2 && p.l2_zero_bytes == pbytes;
    if (!already_zero) CUDA_CHECK(cudaMemsetAsync(y_l2, 0, pbytes, p.l2s));
    p.l2_zero_ptr = (l2mode != 1) ? y_l2 : nullptr;
    p.l2_zero_bytes = (l2mode != 1) ? pbytes : 0;
    if (l2mode == 1) {
      for (int g = 0; g < ngrp; ++g) {
        const int c0 = g * l2_gcols;
        if (g >= 2) CUDA_CHECK(cudaStreamWaitEvent(p.l2s, p.ev_l2_r[g & 1], 0));
        float* yb = y_l2 + (size_t)(g & 1) * M * l2_gcols;
        dsk::moe_down_l2(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, yb, p.l2s);
        CUDA_CHECK(cudaEventRecord(p.ev_l2_d[g & 1], p.l2s));
        CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_l2_d[g & 1], 0));
        dsk::moe_l2_combine_rs(ch, p.moe_ws, M, kExperts, Q, c0, l2_gcols, yb, false, p.sub, kDim, p.cs, l2rsb);
        CUDA_CHECK(cudaEventRecord(p.ev_l2_r[g & 1], p.cs));
      }
    } else {
      // Mode 2 (FP32 wire) / Mode 3 (BF16 wire): single persisting-L2 y_l2 (16 MiB) + contiguous [M][kDim] y_stage.
      // For Mode 3 (BF16 wire ~5.25 ms vs down ~5.6 ms), use 6-batch [512, 1024, 1024, 1024, 1024, 512] so the
      // exposed tail is only 512 cols (~0.55 ms) while middle batches pipeline 4 RDMA pieces each!
      const bool use_dv2 = (pfopt.down_v2 >= 1) && (dsk::moe_up128_mode() == 0) && (l2_gcols >= 256) && (l2_gcols % 32 == 0);
      const size_t row_rs_bytes = (size_t)4 * (size_t)l2_gcols * 2u;
      const size_t grp_rs_bytes = (size_t)Q * row_rs_bytes;
      const int max_rcnt = std::max(1, (int)(ch.cap / row_rs_bytes));
      const int rs_np = (grp_rs_bytes <= ch.cap) ? 1 : ((Q + max_rcnt - 1) / max_rcnt);
      const int direct_rs_mode = (l2mode == 3 && ((pfopt.l2_direct_rs >= 2 && row_rs_bytes <= ch.cap) || grp_rs_bytes <= ch.cap))
                                     ? ((pfopt.l2_direct_rs >= 3 && comm::kSlots >= 4) ? 3 : std::min(pfopt.l2_direct_rs, 2))
                                     : 0;
      if (direct_rs_mode >= 2) {
        const int r_step = (Q + rs_np - 1) / rs_np;
        const int total_pieces = ngrp * rs_np;
        for (int g = 0; g < ngrp; ++g) {
          const int c0 = g * l2_gcols;
          if (use_dv2)
            dsk::moe_down_l2_v2_ym(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, y_mode, p.l2s);
          else
            dsk::moe_down_l2(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, p.l2s);
          for (int pi = 0; pi < rs_np; ++pi) {
            const int r_beg = pi * r_step;
            const int r_cnt = std::min(r_step, Q - r_beg);
            const int seq_idx = g * rs_np + pi;
            if (seq_idx == 0) {
              dsk::moe_l2_pack_post_bf16_ym(ch, p.moe_ws, M, kExperts, Q, c0, l2_gcols, y_l2, y_mode, p.l2s, 48, r_beg, r_cnt);
              CUDA_CHECK(cudaEventRecord(p.ev_l2_p[0], p.l2s));
            } else if (direct_rs_mode >= 3) {
              // Depth-2 pipelined direct L2->RS (kSlots >= 4, 2 RDMA collectives in flight concurrently):
              // - slot (seq_idx % 4) was last used by seq_idx - 4; waiting ev_l2_a[seq_idx - 2] on pack proves
              //   ALL 4 ranks posted seq_idx - 2 (which waits ev_l2_r[seq_idx - 4]), so slot (seq_idx - 4) is free on all ranks.
              // - post(1) waits ev_l2_p[0] (doorbell order) without ev_l2_a[0] -> collectives 0 & 1 travel concurrently!
              // - post(seq_idx >= 2) waits ev_l2_r[seq_idx - 2] so peers observing wait_all(seq_idx) know reduce(seq_idx-2) finished.
              if (seq_idx >= 4) CUDA_CHECK(cudaStreamWaitEvent(p.l2s, p.ev_l2_a[(seq_idx - 2) & 3], 0));
              dsk::moe_l2_pack_only_bf16_ym(ch, p.moe_ws, M, kExperts, Q, c0, l2_gcols, y_l2, y_mode, (uint32_t)seq_idx, p.l2s, 48, r_beg, r_cnt);
              CUDA_CHECK(cudaEventRecord(p.ev_l2_d[seq_idx & 3], p.l2s));
              CUDA_CHECK(cudaStreamWaitEvent(p.ps, p.ev_l2_d[seq_idx & 3], 0));
              if (seq_idx == 1)
                CUDA_CHECK(cudaStreamWaitEvent(p.ps, p.ev_l2_p[0], 0));
              else
                CUDA_CHECK(cudaStreamWaitEvent(p.ps, p.ev_l2_r[(seq_idx - 2) & 3], 0));
              dsk::moe_rs_post_only_bf16(ch, r_cnt, l2_gcols, (uint32_t)seq_idx, p.ps);
              CUDA_CHECK(cudaEventRecord(p.ev_l2_p[seq_idx & 3], p.ps));
            } else {
              if (seq_idx >= 2) CUDA_CHECK(cudaStreamWaitEvent(p.l2s, p.ev_l2_r[(seq_idx - 2) & 3], 0));
              dsk::moe_l2_pack_only_bf16_ym(ch, p.moe_ws, M, kExperts, Q, c0, l2_gcols, y_l2, y_mode, (uint32_t)seq_idx, p.l2s, 48, r_beg, r_cnt);
              CUDA_CHECK(cudaEventRecord(p.ev_l2_d[seq_idx & 3], p.l2s));
              CUDA_CHECK(cudaStreamWaitEvent(p.ps, p.ev_l2_d[seq_idx & 3], 0));
              CUDA_CHECK(cudaStreamWaitEvent(p.ps, p.ev_l2_a[(seq_idx - 1) & 3], 0));
              dsk::moe_rs_post_only_bf16(ch, r_cnt, l2_gcols, (uint32_t)seq_idx, p.ps);
              CUDA_CHECK(cudaEventRecord(p.ev_l2_p[seq_idx & 3], p.ps));
            }
            CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_l2_p[seq_idx & 3], 0));
            dsk::moe_rs_wait_bf16(ch, (uint32_t)seq_idx, p.cs);
            CUDA_CHECK(cudaEventRecord(p.ev_l2_a[seq_idx & 3], p.cs));
            dsk::moe_rs_reduce_bf16_sub(ch, M, Q, c0, l2_gcols, p.sub, kDim, (uint32_t)seq_idx, seq_idx == total_pieces - 1, p.cs, l2rsb, r_beg, r_cnt);
            CUDA_CHECK(cudaEventRecord(p.ev_l2_r[seq_idx & 3], p.cs));
          }
        }
      } else if (direct_rs_mode == 1) {
        for (int g = 0; g < ngrp; ++g) {
          const int c0 = g * l2_gcols;
          if (use_dv2)
            dsk::moe_down_l2_v2_ym(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, y_mode, p.l2s);
          else
            dsk::moe_down_l2(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, p.l2s);
          if (g > 0) CUDA_CHECK(cudaStreamWaitEvent(p.l2s, p.ev_l2_r[(g - 1) & 1], 0));
          dsk::moe_l2_pack_post_bf16_ym(ch, p.moe_ws, M, kExperts, Q, c0, l2_gcols, y_l2, y_mode, p.l2s, 48, 0, Q);
          CUDA_CHECK(cudaEventRecord(p.ev_l2_d[g & 1], p.l2s));
          CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_l2_d[g & 1], 0));
          dsk::moe_rs_recv_bf16(ch, M, Q, c0, l2_gcols, p.sub, kDim, p.cs, l2rsb);
          CUDA_CHECK(cudaEventRecord(p.ev_l2_r[g & 1], p.cs));
        }
      } else {
        float* y_stage = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(y_l2) + ybytes);
        bf16* y_stage_bf = reinterpret_cast<bf16*>(y_stage);
        static constexpr int kB4End[4] = {0, 2, 5, 9};
        static constexpr int kB4C0[4] = {0, 512, 1536, 3072};
        static constexpr int kB4Cols[4] = {512, 1024, 1536, 2048};
        static constexpr int kB6End[6] = {0, 2, 4, 6, 8, 9};
        static constexpr int kB6C0[6] = {0, 512, 1536, 2560, 3584, 4608};
        static constexpr int kB6Cols[6] = {512, 1024, 1024, 1024, 1024, 512};
        int bi = 0;
        for (int g = 0; g < ngrp; ++g) {
          const int c0 = g * l2_gcols;
          if (use_dv2)
            dsk::moe_down_l2_v2_ym(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, y_mode, p.l2s);
          else
            dsk::moe_down_l2(w.moe, p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, p.l2s);
          if (l2mode == 3) {
            if (y_mode == 2)
              dsk::moe_l2_stage_bf16_bf16(p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, y_stage_bf, kDim, p.l2s);
            else if (y_mode == 1)
              dsk::moe_l2_stage_bf16_f16(p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, y_stage_bf, kDim, p.l2s);
            else
              dsk::moe_l2_stage_bf16(p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, y_stage_bf, kDim, p.l2s);
          } else {
            dsk::moe_l2_stage_zero(p.moe_ws, M, kExperts, c0, l2_gcols, y_l2, false, y_stage, kDim, p.l2s);
          }
          if (ngrp == 10 && l2mode == 3 && !pfopt.l2_batch10) {
            if (g == kB6End[bi]) {
              CUDA_CHECK(cudaEventRecord(p.ev_l2_d[bi], p.l2s));
              CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_l2_d[bi], 0));
              dsk::moe_stage_rs_bf16(ch, y_stage_bf, kDim, M, Q, kB6C0[bi], kB6Cols[bi], p.sub, kDim, p.cs, l2rsb);
              ++bi;
            }
          } else if (ngrp == 10) {
            if (g == kB4End[bi]) {
              CUDA_CHECK(cudaEventRecord(p.ev_l2_d[bi], p.l2s));
              CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_l2_d[bi], 0));
              dsk::moe_stage_rs(ch, y_stage, kDim, M, Q, kB4C0[bi], kB4Cols[bi], p.sub, kDim, p.cs, l2rsb);
              ++bi;
            }
          } else {
            CUDA_CHECK(cudaEventRecord(p.ev_l2_d[g & 1], p.l2s));
            CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_l2_d[g & 1], 0));
            if (l2mode == 3)
              dsk::moe_stage_rs_bf16(ch, y_stage_bf, kDim, M, Q, c0, l2_gcols, p.sub, kDim, p.cs, l2rsb);
            else
              dsk::moe_stage_rs(ch, y_stage, kDim, M, Q, c0, l2_gcols, p.sub, kDim, p.cs, l2rsb);
          }
        }
      }
    }
    if (l2sync_m == 1 && l2mode != 1) {
      // p.l2s is done with y_l2 while p.cs is still running rs_tail: hide set_limit(0) under RDMA!
      CUDA_CHECK(cudaStreamSynchronize(p.l2s));
      set_l2_persist_window(p.l2s, nullptr, 0);
      p.l2_win_ptr = nullptr;
      p.l2_win_bytes = 0;
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }
    rs_join(p, st);
    if (l2sync_m == 1 && l2mode == 1) {
      CUDA_CHECK(cudaStreamSynchronize(st));
      set_l2_persist_window(p.l2s, nullptr, 0);
      p.l2_win_ptr = nullptr;
      p.l2_win_bytes = 0;
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }
  } else {
    for (int c = 0; c < kColGroups; ++c) {
      mc.phases = fuses ? 8 | 16 : 8, mc.col0 = c * kGroupCols, mc.cols = kGroupCols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
      cs_after(p, st, c);
      if (fuses)
        comm::reduce_scatter_rows_f32(ch, p.ymoe + mc.col0, kDim, p.ysum + mc.col0, kDim, Q, kGroupCols, p.cs,
                                      pf_rsb()[2]);
      else if (l2mode == 4)
        dsk::moe_combine_rs_bf16(ch, p.moe_ws, M, kExperts, Q, mc.col0, kGroupCols, p.sub, kDim, p.cs, pf_rsb()[1]);
      else
        dsk::moe_combine_rs(ch, p.moe_ws, M, kExperts, Q, mc.col0, kGroupCols, p.sub, kDim, p.cs, pf_rsb()[1]);
    }
    rs_join(p, st);
  }
  hybrid_record_phase(L,7,st);
  if (n == 0) return;
  if (fuses) ops::f32_to_bf16(p.ysum, p.sub, n * kDim, st);
  // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
  // layer only the head's collapse
  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;
  boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
             p.a_comb);
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
static void ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  const PfOptFlags& pfopt = pf_opt_flags(rank);
  if (p.n > 0) {
    dsk::gemm_bf16_p(p.y, p.n, p.pl[L].ckv, kHead, kDim, p.ckvf + (size_t)p.r0 * kHead, st);
    ops::round_bf16(p.ckvf + (size_t)p.r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
  }
  const KvSrc& k = kvs[kv_slot(L)];
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  const size_t j0 = (size_t)p.a_cur, qe = (size_t)p.rq;
  const bool do_ag_comp = pfopt.ag_comp && M == 4 * p.rq && (p.a_cur % 4 == 0) && (p.rq % 4 == 0) &&
                          (k.cap % 4 == 0) && (j0 + 4 * qe <= (size_t)k.cap) &&
                          ((((uintptr_t)(k.iksc + j0 * 4)) & 15) == 0);
  if (do_ag_comp) {
    attn::compressor_emit(p.ckvf + (size_t)p.r0 * kHead, p.cscf, p.pos + p.r0, p.n, cw,
                          attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(),
                          nullptr, 0, st);
    const size_t my_j = j0 + (size_t)rank * qe;
    const comm::AgSeg ag[4] = {{k.ckv + my_j * 256, k.ckv + j0 * 256, qe * 256},
                               {k.csc + my_j * 32, k.csc + j0 * 32, qe * 32},
                               {k.ik + my_j * 64, k.ik + j0 * 64, qe * 64},
                               {k.iksc + my_j * 4, k.iksc + j0 * 4, qe * 4}};
    comm::allgather_multi(ch, ag, 4, st);
  } else {
    const comm::AgSeg ag{p.ckvf + (size_t)p.r0 * kHead, p.ckvf, (size_t)p.rq * kHead * 4};
    comm::allgather_multi(ch, &ag, 1, st);
    attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                          k.compressed(), k.keys(), nullptr, 0, st);
  }
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  for (int q = lo; q < a + M; ++q) p.ced_pos[q % kReplay] = q, p.ced_src[q % kReplay] = (q - a) / p.rq;
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's 32 from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
void Model::Impl::ced_replay(int P, const std::vector<std::pair<int, uint8_t*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  Prefill& p = *pf;
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  for (int q = s; q < P; ++q)
    if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  comm::allgather(ch, p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
  for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
    const int slot = (s + p.r0 + i) % kReplay, src = p.ced_src[slot];
    int cnt = 1;
    while (i + cnt < p.n && slot + cnt < kReplay && p.ced_src[slot + cnt] == src) ++cnt;
    ced_copy(p, p.ced_gath + ((size_t)src * kReplay + slot) * kCedRow, i, cnt, false, st);
    i += cnt;
  }
  ops::iota(p.pos, s, M, st);
  for (int L = 20; L < kLayers; ++L) {
    NVTX_RANGE("rep L%02d", L);
    // here x holds this rank's replay rows' layer-L input (DSpark's hidden-state hook, a = s, M = 128)
    extern uint16_t* hybrid_hidden;
    if (L >= 37 && hybrid_hidden) {
      if (p.n != 32) die("bad CED partition");
      dspark::main_hidden(U(p.x),p.n,L-37,hybrid_hidden,false,st);
    }
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    attention_p(L, s, M, snaps, s);
    ffn_p(L, M);
  }
}

// ---- a chunk ---------------------------------------------------------------------------------------

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced, int next_rows) {
  NVTX_RANGE("chunk a=%d M=%d%s%s", a, M, ced ? " ced" : "", sp ? " sample" : "");
  if (!bound) die("model: prefill before bind");
  dsk::l2pf_tune_poll();  // DSGB10_L2PF=@FILE
  prefill_alloc();
  Prefill& p = *pf;
  if (M < 1 || M > p.cap || a < 0 || a + M > slot_ctx_[cur_slot]) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE
  // this chunk's Engram lookups, unless prefill_lookup() started them
  int set = -1;
  for (int k = 0; k < 2; ++k)
    if (p.e_pos0[k] == a && p.e_n[k] == M) set = k;
  if (set < 0) {  // after the drain either set is free on the device
    set = 1 - p.e_last;
    prefill_engram(a, M, set);
  }
  p.e_last = set;
  std::vector<std::pair<int, uint8_t*>> snaps;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    if (uint8_t* b = state_snap_buf(handle, s)) snaps.emplace_back(s, b);  // none: the store had no room
  }
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  const int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  std::memcpy(p.tok_h, hist.data() + a, (size_t)M * 4);
  p.a_cur = a;
  if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
    for (int i = 0; i < M; ++i)
      if (p.tok_h[i] < 0) p.tok_h[i] = 129264;
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  ops::iota(p.pos, a, M, st);
  if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
  if (!img_span.empty() && p.n > 0)
    img_runs(a + p.r0, p.n, [&](size_t k, int i0, int i1) {
      const size_t row = img_row0[k] + (size_t)(a + p.r0 + i0 - img_span[k].first);
      ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
    });
  if (ced && a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);  // a new run of positions
  p.ced_end = ced ? a + M : -1;
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  const bool time_enc = std::getenv("HYBRID5_PF_TRACE") && ced && a==0;
  cudaEvent_t marks[42], stages[20*8+1];
  if(time_enc) {
    phases=stages;
    for(auto& ev:stages) CUDA_CHECK(cudaEventCreate(&ev));
    for(auto& ev:marks) CUDA_CHECK(cudaEventCreate(&ev));
    CUDA_CHECK(cudaEventRecord(marks[0],st));
  }
  for (int L = 0; L < (ced ? 20 : kLayers); ++L) {
    NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
    hybrid_record_phase(L,0,st);
    bool fresh = L == 0;
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set);
      fresh = true;
    }
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (spec) spec_prefill_hidden(L, a, M, snap_pos);  // DSpark: main_hidden of the rows its windows take
    if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);  // drafter2: feature dump
    attention_p(L, a, M, snaps);
    if(time_enc) CUDA_CHECK(cudaEventRecord(marks[2*L+1],st));
    if (L == 2 && next_rows > 0 && (int)hist.size() >= a + M + next_rows) prefill_engram(a + M, next_rows, 1 - set);
    if ((opt.wave_probe >> L & 1) && a == opt.wave_probe_at) wave_probe(L, a, M);
    ffn_p(L, M);
    if(time_enc) CUDA_CHECK(cudaEventRecord(marks[2*L+2],st));
  }
  if(time_enc) { CUDA_CHECK(cudaEventRecord(stages[20*8],st)); phases=nullptr; }
  p.e_pos0[set] = -1;  // used
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + a, st);  // drafter2: feature dump
  if (ced) {
    ced_project(M);
    ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, uint8_t*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      ced_replay(a + M, at_end);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  if(time_enc) {
    CUDA_CHECK(cudaEventRecord(marks[41],st));
    CUDA_CHECK(cudaEventSynchronize(marks[41]));
    fprintf(stderr,"[pftrace] %d %d",rank,M);
    for(int j=0;j<41;j++) {
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms,marks[j],marks[j+1]));
      fprintf(stderr," %.3f",ms);
    }
    fprintf(stderr,"\n");
    for(auto& ev:marks) CUDA_CHECK(cudaEventDestroy(ev));
    fprintf(stderr,"[pfstages] %d %d",rank,M);
    for(int k=0;k<8;k++) {
      double total=0;
      for(int l=0;l<20;l++) {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,stages[l*8+k],stages[l*8+k+1]));
        total+=ms;
      }
      fprintf(stderr," %.3f",total);
    }
    fprintf(stderr,"\n");
    for(auto& ev:stages) CUDA_CHECK(cudaEventDestroy(ev));
  }
  const int Mh = ced ? kReplay : M;  // the rows of the pass the head reads
  uint64_t n = ~0ull;
  if (sp) {  // the last row through the head and the sampling, as a step of one row
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    comm::allgather(ch, p.yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];  // vision: -1 marks an image position
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, ced, sp);  // into the draft module's windows
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

// ---- Model -----------------------------------------------------------------------------------------

void Model::set_tokens(int pos0, int n, const int32_t* tokens) {
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  h.resize(pos0 + n);
  std::copy(tokens, tokens + n, h.begin() + pos0);
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

void Model::prefill_lookup(int a, int M) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  // not the set of the chunk in flight; the other one's chunk has finished (prefill() drains first)
  d_->prefill_engram(a, M, 1 - p.e_last);
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced, int next_rows) {
  return d_->prefill(a, M, sp, handle, snaps, ced, next_rows);
}

}  // namespace model
// The distributed prefill library owns the newer ABI and its workspace.
// Keep the legacy header out of this translation unit.
#include "ordered.inc"
extern "C" size_t hybrid_pf_bytes(int m){
  return dsk::moe_prefill_workspace_bytes(m,384);
}
extern "C" void hybrid_pf_init(int m,void* ws,cudaStream_t st) {
  if(dsk::moe_prefill_fuses(m) || m<2048)return;
  int cols=dsk::moe_l2_group_cols(m,2,18u<<20);
  float* group=dsk::moe_l2_accum_buf(ws,m,384);
  size_t len=size_t(cols)*m*4;
  CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,len));
  model::set_l2_persist_window(st,group,len);
  CUDA_CHECK(cudaMemsetAsync(group,0,len,st));
}
extern "C" void hybrid_pf_moe(const uint8_t* xq,const uint8_t* xs,int m,const int* ids,const float* weights,
    const dsk::MoeWeights& w,void* ws,float* out,cudaStream_t st,int ordered,void* leaf,bool fast) {
  dsk::MoePCfg cfg{};
  cfg.phases=29;
  cfg.l2down=ordered!=1 && !dsk::moe_prefill_fuses(m) && m>=2048;
  if(cfg.l2down)cfg.phases=1|4;
  static thread_local int counter=0;
  const bool measure=std::getenv("HYBRID5_PF_TRACE") && (++counter%10==0) && cfg.l2down;
  cudaEvent_t begin,middle,end;
  if(measure) {
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&middle));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin,st));
  }
  dsk::moe_prefill(xq,xs,m,ids,weights,384,w,ws,out,st,cfg);
  if(!cfg.l2down)return;
  if(measure) CUDA_CHECK(cudaEventRecord(middle,st));
  float* group=dsk::moe_l2_accum_buf(ws,m,384);
  int cols=dsk::moe_l2_group_cols(m,2,18u<<20);
  if(ordered>=2) {
    cols=256<<(ordered-2);
    if(leaf)dsk::ordered::down<true>(w,ws,m,ids,leaf,cols,st);
    else dsk::ordered::down<false>(w,ws,m,ids,out,cols,st);
  } else for(int c=0;c<5120;c+=cols) {
    dsk::moe_down_l2_v2_ym(w,ws,m,384,c,cols,group,0,st);
    if(leaf)dsk::ordered::stage<true><<<192,256,0,st>>>(group,leaf,m,cols,c);
    else if(fast)dsk::ordered::stage<false><<<192,256,0,st>>>(group,out,m,cols,c);
    else dsk::moe_l2_stage_zero(ws,m,384,c,cols,group,c+cols==5120,out,5120,st);
  }
  if(measure) {
    float a,b;
    CUDA_CHECK(cudaEventRecord(end,st));
    CUDA_CHECK(cudaEventSynchronize(end));
    CUDA_CHECK(cudaEventElapsedTime(&a,begin,middle));
    CUDA_CHECK(cudaEventElapsedTime(&b,middle,end));
    fprintf(stderr,"[leafff] %d %d %.4f %.4f\n",m,cols,a,b);
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(middle));
    CUDA_CHECK(cudaEventDestroy(end));
  }
}
