#include "network.hpp"
// hybrid5_daemon.cu:
// Production persistent 5-node hybrid inference daemon for DeepSeek-V4.1-Flash-1214 (763B):
//   - RTX 5090 (coord, x86_64 sm_120a):
//       * Full 40-layer Attention (64H) + CSA2 KV Cache + Indexer + Compressor + mHC + Router
//       * Overlapped Full Shared Experts + Engram WKV + Full LM Head (9.84 GiB)
//       * Local 5090 DSpark 14B Speculative Drafter (4 virtual ranks, MXFP4 head, FP8 Markov,
//         cfmlp_cml.bin learned gate, ZERO RDMA!) (~7.9 GiB)
//       * CUDA Graph captured per R in {1..6, 8}
//       * Persistent JSON-lines TCP streaming server on 127.0.0.1:19500
//   - 4x DGX Spark (r0..r3, aarch64 sm_121a):
//       * Real Routed Experts (67.24 GiB/node = 268.96 GiB total, 1-bit scale codes, skip_shared)
//       * Real NVMe Engram Store (47.2 GiB/node = 188.8 GiB total, 2 GiB hot-row cache)
//       * CUDA Graph captured per R in {1..6, 8}
//       * Persistent 5-node RoCEv2 RDMA tree worker

#include <arpa/inet.h>
#include <csignal>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(HYBRID5_COORD) && !defined(HYBRID5_SPARK)
#define HYBRID5_COORD 1
#define HYBRID5_SPARK 1
#endif

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#ifdef HYBRID5_COORD
#include "attn/launch.h"
#include "dspark/dspark.h"
#include "kernels/prefill_attn.h"
#include "dense.hpp"
#endif
#include "engram/engram.h"
#include "kernels/dsk.h"
#include "model/config.h"
#include "weights/loader.h"

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t _e = (x);                                                                     \
    if (_e != cudaSuccess) {                                                                  \
      fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));         \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

#define DIE(...)                  \
  do {                            \
    fprintf(stderr, __VA_ARGS__); \
    fprintf(stderr, "\n");        \
    exit(1);                      \
  } while (0)

using bf16 = __nv_bfloat16;
static inline uint16_t* U(bf16* p) { return reinterpret_cast<uint16_t*>(p); }
static inline const uint16_t* U(const bf16* p) { return reinterpret_cast<const uint16_t*>(p); }

static constexpr int kLayers = model::kLayers;        // 40
static constexpr int kDim = model::kDim;              // 5120
static constexpr int kHc = model::kHc;                // 4
static constexpr int kHcDim = model::kHcDim;          // 20480
static constexpr int kVocab = model::kVocab;          // 129280
static constexpr int kQLora = model::kQLora;          // 1280
static constexpr int kHead = model::kHead;            // 512
static constexpr int kFullHeads = 64;
static constexpr int kFullQ = kFullHeads * kHead;     // 32768
static constexpr int kFullO = 8192;
static constexpr int kWoaK = 4096;
static constexpr int kOGroupRows = 1024;
static constexpr int kIdxHeads = 32;
static constexpr int kIdxQ = 4096;
static constexpr int kIdxTopk = 512;
static constexpr int kPoolBlocks = 2048;
static constexpr int kExperts = 384;
static constexpr int kTopK = 6;
static constexpr float kRouteScale = 1.5f;
static constexpr int kFullInter = 2304;
static constexpr float kNormEps = 1e-20f;
static constexpr int kEngramCols = 24;
static constexpr int kEngramRow = 264;
static constexpr int kEngramK = 6144;
static constexpr int kFullEngramN = 5 * kDim;  // 25600
static constexpr int kMaxR = 64;  // Target graph and packet limits.
static constexpr int kDraftR = 8; // DSpark state update limit and reserved context.
static constexpr int kPrefillR = 8192;
static constexpr int kContext = 1 << 20;
static constexpr size_t kExportBytes = 912ull << 20;
static_assert(kExportBytes >= 890ull*kContext + (8ull<<20));
static constexpr int kMainRing = 16384;
static_assert(kMainRing >= attn::kWindow + kPrefillR && !(kMainRing & (kMainRing-1)));
static constexpr int kMoeSlots = 2;
static constexpr int kPipeSlots=6;
static constexpr size_t kPipeStride=81ull<<20;
static constexpr int kEncoder=20;
static constexpr size_t kPipeEdge=kPipeSlots*kPipeStride;
static constexpr size_t kBulk=900ull<<20;
// Per-link Engram payload [L1 leaf | L1 relay | L14 leaf | L14 relay].
// Each segment is dense in the order used by engram::Store. Its eight-byte
// trailer is the sequence number of the operation that owns the segment.
struct PipeRows {
  uint32_t cells[2][4];
  // The RoCE tree is left = 5090 -> r2 -> r1 and right = 5090 -> r3 -> r0.
  static int lane(int r) { return r<2?1-r:r-2; }
  size_t bytes(int e,int r) const {return size_t(cells[e][r])*kEngramRow+8;}
  size_t begin(int e,int r) const {
    int leaf=r<2?r:3-r;
    return (e?bytes(0,leaf)+bytes(0,3-leaf):0)+(r>=2?bytes(e,leaf):0);
  }
  size_t flag(int e,int r) const {return begin(e,r)+bytes(e,r)-8;}
  bool valid(int n) const {
    for(int e=0;e<2;e++) {
      size_t count=0;
      for(int r=0;r<4;r++)count+=cells[e][r];
      if(count!=size_t(n)*kEngramCols)return false;
    }
    return flag(1,2)+8<=kBulk-kPipeEdge && flag(1,3)+8<=kBulk-kPipeEdge;
  }
};
static_assert(kPipeStride>size_t(kPrefillR)*kDim*2+8);
static_assert(kPipeStride>size_t(kPrefillR)*((kDim+kFullInter)*33/32+kTopK*8)+24);
static_assert(kBulk<=kExportBytes);
static_assert(kBulk >= (8 + 48 * kEngramRow) * kPrefillR + 8);
static_assert(kBulk >= 2ull * kDim * kPrefillR + 8);
static constexpr size_t kSlotBytes = 1ull << 20;
static constexpr size_t kDirBytes = 2*kSlotBytes + kBulk;
static constexpr size_t kCrossStride=41ull<<20;
static constexpr size_t kCrossExtra=kCrossStride*kPipeSlots;
static_assert(kCrossStride>size_t(kDim)*kPrefillR+8);
static_assert(kCrossExtra<kBulk);
static_assert((8 + 48*kEngramRow)*kMaxR+8 <= kSlotBytes);
static_assert(kDim*2*kMaxR+8 <= kSlotBytes);
__host__ __device__ static inline size_t slot_off(int slot) {
  return slot == 0 ? 0ull : kSlotBytes + (slot == 1 ? 0 : kBulk);
}

// Coordinator NICs support on-demand paging. Spark uses conventional pinned MRs.
#ifdef HYBRID5_COORD
static constexpr int kMrFlags = IBV_ACCESS_ON_DEMAND;
#else
static constexpr int kMrFlags = 0;
#endif

// Engram packet layout (fixed header 16 bytes + ids[R*48], flag always at kEngramDownOff)
static constexpr bool kMoeUpBf16 = true;  // 2x smaller MoE-Up RDMA payload (bf16 vs fp32)
static constexpr size_t kEngramDownBytes = 16 + kMaxR * 48 * 4;
static inline size_t engram_up_bytes(int R) { return (size_t)R * (8 + 48 * kEngramRow); }  // 12,680 B/row
__host__ __device__ static inline size_t moe_down_bytes(int R) { return (size_t)R * (kDim + kDim / 32 + kTopK * 8); }
__host__ __device__ static inline size_t moe_up_bytes(int R) { return (size_t)R * kDim * (kMoeUpBf16 ? 2 : 4); }

enum : uint32_t { kOpStop = 0, kOpStep = 1, kOpPrefill = 2, kOpRing = 3, kOpPipe=4 };

// ---- RoCEv2 RC Link -----------------------------------------------------------------------------

struct QpInfo {
  uint32_t qpn, psn, rkey;
  uint64_t rx_addr;
  uint8_t gid[16];
};

static int tcp_connect(bool server, const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, 4);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  inet_pton(AF_INET, ip, &a.sin_addr);
  if (server) {
    if (bind(s, (sockaddr*)&a, sizeof a)) DIE("bind %s:%d failed: %s", ip, port, strerror(errno));
    listen(s, 4);
    int c = accept(s, nullptr, nullptr);
    close(s);
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, 4);
    return c;
  }
  for (int i = 0; i < 600; ++i) {
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, 4);
      return s;
    }
    usleep(50000);
  }
  DIE("connect %s:%d failed: %s", ip, port, strerror(errno));
}

static void tcp_xchg(int fd, const void* tx, void* rx, size_t n) {
  size_t s = 0;
  while (s < n) {
    ssize_t w = write(fd, (const char*)tx + s, n - s);
    if (w <= 0) DIE("tcp write failed");
    s += (size_t)w;
  }
  size_t r = 0;
  while (r < n) {
    ssize_t g = read(fd, (char*)rx + r, n - r);
    if (g <= 0) DIE("tcp read failed");
    r += (size_t)g;
  }
}

struct RdmaLink {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  ibv_mr* fwd_mr = nullptr;
  uint8_t* region = nullptr;
  uint8_t* tx_base = nullptr;
  uint8_t* rx_base = nullptr;
  uint8_t* d_tx_base = nullptr;
  uint8_t* d_rx_base = nullptr;
  uint64_t peer_rx_addr = 0;
  uint32_t peer_rkey = 0;
  int unsignaled = 0;
  int tcp_fd = -1;
  std::atomic_flag post_lock = ATOMIC_FLAG_INIT;

  void init(bool server, const char* tcp_ip, int port, const char* dev_name, int gid_idx) {
    int ndev = 0;
    ibv_device** list = ibv_get_device_list(&ndev);
    for (int i = 0; i < ndev; ++i) {
      if (!strcmp(ibv_get_device_name(list[i]), dev_name)) {
        ctx = ibv_open_device(list[i]);
        break;
      }
    }
    ibv_free_device_list(list);
    if (!ctx) DIE("ibv_open_device(%s) failed", dev_name);
    pd = ibv_alloc_pd(ctx);
    // Only rank 2 exports the full compressed context to the 5090.
    const size_t extra = port == 19301 ? kExportBytes-kBulk : 0;
    size_t dir=(port==19303||port==19304)?kDirBytes+kCrossExtra:kDirBytes;
    size_t total = 2 * dir + extra;
    CK(cudaHostAlloc((void**)&region, total, cudaHostAllocMapped));
    memset(region, 0, total);
    tx_base = region;
    rx_base = region + dir + (server ? extra : 0);
    CK(cudaHostGetDevicePointer((void**)&d_tx_base, tx_base, 0));
    CK(cudaHostGetDevicePointer((void**)&d_rx_base, rx_base, 0));

    mr = ibv_reg_mr(pd, region, total, kMrFlags | IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!mr) DIE("ibv_reg_mr(%s) failed: %s", dev_name, strerror(errno));
    cq = ibv_create_cq(ctx, 1024, nullptr, nullptr, 0);
    ibv_qp_init_attr qia{};
    qia.send_cq = cq;
    qia.recv_cq = cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 512;
    qia.cap.max_recv_wr = 16;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 256;
    qp = ibv_create_qp(pd, &qia);
    if (!qp) DIE("ibv_create_qp(%s) failed", dev_name);

    ibv_qp_attr at{};
    at.qp_state = IBV_QPS_INIT;
    at.pkey_index = 0;
    at.port_num = 1;
    at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
    if (ibv_modify_qp(qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
      DIE("QP INIT failed on %s", dev_name);

    QpInfo me{}, peer{};
    me.qpn = qp->qp_num;
    me.psn = 6262;
    me.rkey = mr->rkey;
    me.rx_addr = (uint64_t)rx_base;
    ibv_gid gid{};
    if (ibv_query_gid(ctx, 1, gid_idx, &gid)) DIE("query_gid(%s, %d) failed", dev_name, gid_idx);
    memcpy(me.gid, gid.raw, 16);

    tcp_fd = tcp_connect(server, tcp_ip, port);
    tcp_xchg(tcp_fd, &me, &peer, sizeof me);
    peer_rx_addr = peer.rx_addr;
    peer_rkey = peer.rkey;

    memset(&at, 0, sizeof at);
    at.qp_state = IBV_QPS_RTR;
    at.path_mtu = IBV_MTU_4096;
    at.dest_qp_num = peer.qpn;
    at.rq_psn = peer.psn;
    at.max_dest_rd_atomic = 1;
    at.min_rnr_timer = 12;
    at.ah_attr.is_global = 1;
    memcpy(at.ah_attr.grh.dgid.raw, peer.gid, 16);
    at.ah_attr.grh.sgid_index = gid_idx;
    at.ah_attr.grh.hop_limit = 1;
    at.ah_attr.port_num = 1;
    if (ibv_modify_qp(qp, &at,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
      DIE("QP RTR failed on %s", dev_name);

    memset(&at, 0, sizeof at);
    at.qp_state = IBV_QPS_RTS;
    at.timeout = 14;
    at.retry_cnt = 7;
    at.rnr_retry = 7;
    at.sq_psn = me.psn;
    at.max_rd_atomic = 1;
    if (ibv_modify_qp(qp, &at,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC))
      DIE("QP RTS failed on %s", dev_name);
    char ok = 1, peer_ok = 0;
    tcp_xchg(tcp_fd, &ok, &peer_ok, 1);
  }

  void barrier() {
    char a = 7, b = 0;
    tcp_xchg(tcp_fd, &a, &b, 1);
  }

  void register_fwd(void* buf, size_t len) {
    fwd_mr = ibv_reg_mr(pd, buf, len, kMrFlags | IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!fwd_mr) DIE("ibv_reg_mr(fwd) failed: %s", strerror(errno));
  }

  inline void post_write_lkey(int slot, const void* src, size_t nbytes, uint32_t lkey, size_t extra=0) {
    while (post_lock.test_and_set(std::memory_order_acquire)) {
    }
    ibv_sge sg{(uint64_t)src, (uint32_t)nbytes, lkey};
    ibv_send_wr wr{}, *bad = nullptr;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.sg_list = &sg;
    wr.num_sge = 1;
    wr.wr.rdma.remote_addr = peer_rx_addr + slot_off(slot)+extra;
    wr.wr.rdma.rkey = peer_rkey;
    wr.send_flags = (nbytes <= 256 ? IBV_SEND_INLINE : 0);
    if (++unsignaled >= 32) {
      wr.send_flags |= IBV_SEND_SIGNALED;
      unsignaled = 0;
    }
    if (ibv_post_send(qp, &wr, &bad)) DIE("ibv_post_send failed: %s", strerror(errno));
    ibv_wc wc;
    while (ibv_poll_cq(cq, 1, &wc) > 0) {
      if (wc.status != IBV_WC_SUCCESS) DIE("RDMA WC error: %d", wc.status);
    }
    post_lock.clear(std::memory_order_release);
  }

  inline void post_write(int slot, const void* src, size_t nbytes) {
    post_write_lkey(slot, src, nbytes, mr->lkey);
  }
};

static inline void cpu_relax() {
#if defined(__x86_64__)
  asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

static void await_pipe(uint8_t* addr,uint64_t want){
  auto start=std::chrono::steady_clock::now();
  for(unsigned i=0;*(volatile uint64_t*)addr!=want;i++) {
    if(!(i&65535u) && std::chrono::steady_clock::now()-start>std::chrono::seconds(45))
      DIE("pipeline timed out waiting for %llu, observed %llu",(unsigned long long)want,
          *(volatile unsigned long long*)addr);
    cpu_relax();
  }
  __sync_synchronize();
}

// Expert packets have a fixed stride within a wave. Padded rows have no
// attention, KV, history or generated positions. Populate valid expert IDs
// without perturbing the real rows or touching model state after the end.
// Fuse hc_post and the unnormalized hc_pre that consumes it. Round every
// channel to BF16 before the pre-mix and retain the model's multiply/add
// order. Independent 256-column blocks avoid a single-CTA decode tail.
#ifdef HYBRID5_COORD
__global__ void __launch_bounds__(256) k_post_pre(const bf16* __restrict__ sub,
    const bf16* __restrict__ res,const float* __restrict__ post,const float* __restrict__ comb,
    const float* __restrict__ pre,bf16* __restrict__ y,bf16* __restrict__ raw) {
  int row=blockIdx.y, col=blockIdx.x*256+threadIdx.x;
  const int i=row*kDim+col,t=row*kHcDim+col;
  float v=__bfloat162float(sub[i]);
  float x0=__bfloat162float(res[t]),x1=__bfloat162float(res[t+kDim]);
  float x2=__bfloat162float(res[t+2*kDim]),x3=__bfloat162float(res[t+3*kDim]);
  const float* c=comb+row*16;
  float parts[4];
#pragma unroll
  for(int k=0;k<4;k++) {
    float a=__fadd_rn(__fmul_rn(c[k],x0),__fmul_rn(c[k+4],x1));
    a=__fadd_rn(a,__fmul_rn(c[k+8],x2));
    a=__fadd_rn(a,__fmul_rn(c[k+12],x3));
    bf16 channel=__float2bfloat16_rn(__fadd_rn(__fmul_rn(post[row*4+k],v),a));
    y[t+k*kDim]=channel;
    parts[k]=__fmul_rn(pre[row*4+k],__bfloat162float(channel));
  }
  raw[i]=__float2bfloat16_rn(__fadd_rn(__fadd_rn(__fadd_rn(parts[0],parts[1]),parts[2]),parts[3]));
}
static void post_pre(const bf16* sub,const bf16* res,const float* post,const float* comb,
                     const float* pre,int rows,bf16* y,bf16* raw,cudaStream_t stream) {
  k_post_pre<<<dim3(kDim/256,rows),256,0,stream>>>(sub,res,post,comb,pre,y,raw);
}
#endif

__global__ void k_pipe_pad(int begin,int end,uint8_t* q,uint8_t* scales,int* idx,float* wts) {
  int r=begin+blockIdx.x;
  if(r>=end)return;
  for(int i=threadIdx.x;i<kDim;i+=blockDim.x)q[r*kDim+i]=0;
  if(threadIdx.x<kDim/32)scales[r*(kDim/32)+threadIdx.x]=127;
  if(threadIdx.x<kTopK){
    idx[r*kTopK+threadIdx.x]=threadIdx.x;
    wts[r*kTopK+threadIdx.x]=0;
  }
}

__global__ void k_pipe_engram(const uint8_t* left,const uint8_t* right,const uint32_t* sources,
                             uint8_t* xq,uint8_t* xs) {
  const int i=blockIdx.x*8+(threadIdx.x>>5);
  const int lane=threadIdx.x&31;
  const uint32_t entry=sources[i];
  const auto* src=reinterpret_cast<const uint2*>(((entry>>31)?right:left)+(entry&0x7fffffffu));
  reinterpret_cast<uint2*>(xq)[i*32+lane]=src[lane];
  if(!lane)reinterpret_cast<uint2*>(xs)[i]=src[32];
}

__global__ void k_pipe_wait(const uint64_t* ptr,uint64_t expected) {
  unsigned long long start,now;
  asm volatile("mov.u64 %0, %%globaltimer;":"=l"(start));
  while(*reinterpret_cast<const volatile uint64_t*>(ptr)!=expected) {
    asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));
    if(now-start>45000000000ull)asm volatile("trap;");
    __nanosleep(500);
  }
  __threadfence_system();
}

__global__ void k_pipe_positions(int32_t* dst,int pos,int n) {
  const int j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j<n)dst[j]=pos+j;
}

__global__ void k_wait_and_stage(const uint8_t* src,uint8_t* dst,size_t bytes,
                                const uint64_t* base,uint64_t delta) {
  if(!threadIdx.x) {
    uint64_t seq=*base+delta;
    while(*reinterpret_cast<const volatile uint64_t*>(src+bytes)!=seq){}
    __threadfence_system();
  }
  __syncthreads();
  for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<bytes/16;i+=gridDim.x*blockDim.x)
    reinterpret_cast<uint4*>(dst)[i]=reinterpret_cast<const uint4*>(src)[i];
}

// ---- CUDA-Graph-Friendly Helper Kernels ---------------------------------------------------------

__global__ void k_wait_flag_off(volatile uint64_t* flag, const uint64_t* seq_base, uint64_t delta) {
  if (threadIdx.x == 0) {
    const uint64_t target = *seq_base + delta;
    while (*flag < target) {
    }
    __threadfence_system();
  }
}

__global__ void k_wait_two_flags_off(volatile uint64_t* f0, volatile uint64_t* f1, const uint64_t* seq_base,
                                     uint64_t delta) {
  if (threadIdx.x == 0) {
    const uint64_t target = *seq_base + delta;
    while (*f0 < target || *f1 < target) {
    }
    __threadfence_system();
  }
}

__global__ void k_signal_flag_off(volatile uint64_t* flag, const uint64_t* seq_base, uint64_t delta) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    *flag = *seq_base + delta;
  }
}

__global__ void k_embed_R(const bf16* table, const int32_t* toks, bf16* x, float* pre_mix) {
  const int r = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)toks[r] * kDim);
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHcDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) {
    const uint4 v = src[i];
#pragma unroll
    for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + i] = v;
  }
  if (threadIdx.x < kHc) pre_mix[r * kHc + threadIdx.x] = threadIdx.x == 0 ? 1.f : 0.f;
}

// Scatter q [R][4][8192] -> qg [4][R][8192] for 4x16-head sparse_attn
__global__ void k_scatter_q4(const bf16* q, bf16* qg, int R) {
  const int r = blockIdx.y;
  const int g = blockIdx.z;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < 8192 / 8) {
    const uint4* src = reinterpret_cast<const uint4*>(q + ((size_t)r * 4 + g) * 8192);
    uint4* dst = reinterpret_cast<uint4*>(qg + ((size_t)g * R + r) * 8192);
    dst[idx] = src[idx];
  }
}

// Gather og [4][R][8192] -> o [R][4][8192] for gemv_woa
__global__ void k_gather_o4(const bf16* og, bf16* o, int R) {
  const int r = blockIdx.y;
  const int g = blockIdx.z;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < 8192 / 8) {
    const uint4* src = reinterpret_cast<const uint4*>(og + ((size_t)g * R + r) * 8192);
    uint4* dst = reinterpret_cast<uint4*>(o + ((size_t)r * 4 + g) * 8192);
    dst[idx] = src[idx];
  }
}

// Single-buffer 1-CTA fused MoE pack + system fence + flag signal (halves PCIe writes & cuts 80 kernels/step!)
__global__ void __launch_bounds__(1024)
k_pack_signal_moe_1cta(const uint8_t* yq, const uint8_t* ys, const int32_t* ridx, const float* rwts, uint8_t* dst,
                       size_t md_b, const uint64_t* seq_base, uint64_t delta, int R) {
  const size_t n_yq = (size_t)R * kDim;
  const size_t n_ys = (size_t)R * (kDim / 32);
  const size_t n_tk = (size_t)R * kTopK;
  const size_t off_ys = n_yq;
  const size_t off_id = off_ys + n_ys;
  const size_t off_wt = off_id + n_tk * 4;
  for (size_t i = (size_t)threadIdx.x * 16; i < n_yq; i += (size_t)blockDim.x * 16) {
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(yq + i);
  }
  for (size_t i = threadIdx.x; i < n_ys; i += blockDim.x) {
    dst[off_ys + i] = ys[i];
  }
  for (size_t i = threadIdx.x; i < n_tk; i += blockDim.x) {
    reinterpret_cast<int32_t*>(dst + off_id)[i] = ridx[i];
    reinterpret_cast<float*>(dst + off_wt)[i] = rwts[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(dst + md_b) = *seq_base + delta;
  }
}

// Single-buffer multi-CTA pack for batched prefill (M <= kPrefillR)
__global__ void k_pack_moe_single_R(const uint8_t* yq, const uint8_t* ys, const int32_t* ridx, const float* rwts,
                                    uint8_t* dst, int R) {
  const size_t n_yq = (size_t)R * kDim;
  const size_t n_ys = (size_t)R * (kDim / 32);
  const size_t n_tk = (size_t)R * kTopK;
  const size_t off_ys = n_yq;
  const size_t off_id = off_ys + n_ys;
  const size_t off_wt = off_id + n_tk * 4;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (size_t i = (size_t)tid * 16; i < n_yq; i += (size_t)stride * 16) {
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(yq + i);
  }
  for (size_t i = tid; i < n_ys; i += stride) {
    dst[off_ys + i] = ys[i];
  }
  for (size_t i = tid; i < n_tk; i += stride) {
    reinterpret_cast<int32_t*>(dst + off_id)[i] = ridx[i];
    reinterpret_cast<float*>(dst + off_wt)[i] = rwts[i];
  }
}

// Fused 1-CTA vectorized copy + optional L39 rx flag zero + system fence + signal for Leaf Sparks (-41 kernels/step!)
__global__ void __launch_bounds__(1024)
k_copy_signal_leaf(volatile uint64_t* mtx_flag, const uint64_t* seq_base, uint64_t delta, const float* local_y,
                   bf16* out_y, int n, bool zero_flags, uint8_t* up_rx) {
  const int n4 = n >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(local_y);
  uint2* dst4 = reinterpret_cast<uint2*>(out_y);
  for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < n4; i += blockDim.x*gridDim.x) {
    float4 f = src4[i];
    bf16 b[4] = {__float2bfloat16_rn(f.x), __float2bfloat16_rn(f.y), __float2bfloat16_rn(f.z),
                 __float2bfloat16_rn(f.w)};
    dst4[i] = *reinterpret_cast<const uint2*>(b);
  }
  if (zero_flags && !blockIdx.x && threadIdx.x < kMoeSlots * kMaxR) {
    const int msl = 1 + (threadIdx.x / kMaxR);
    const int r = 1 + (threadIdx.x % kMaxR);
    *reinterpret_cast<volatile uint64_t*>(up_rx + slot_off(msl) + moe_down_bytes(r)) = 0;
  }
  if(gridDim.x>1)return; // separate ordered publication for multi-block transfers
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *mtx_flag = *seq_base + delta;
  }
}

// Fused 1-CTA wait child + vectorized sum + optional L39 rx flag zero + signal for Relay Sparks (-81 kernels/step!)
__global__ void __launch_bounds__(1024)
k_wait_sum_signal_relay(volatile uint64_t* crx_flag, volatile uint64_t* mtx_flag, const uint64_t* seq_base,
                        uint64_t delta, const float* local_y, const bf16* child_y, bf16* out_y, int n, bool zero_flags,
                        uint8_t* up_rx, uint8_t* down_rx) {
  if (threadIdx.x == 0) {
    const uint64_t target = *seq_base + delta;
    while (*crx_flag < target) {
    }
    __threadfence_system();
  }
  __syncthreads();
  const int n4 = n >> 2;
  const float4* l4 = reinterpret_cast<const float4*>(local_y);
  const uint2* c4 = reinterpret_cast<const uint2*>(child_y);
  uint2* o4 = reinterpret_cast<uint2*>(out_y);
  for (int i = blockDim.x*blockIdx.x+threadIdx.x; i < n4; i += blockDim.x*gridDim.x) {
    float4 f = l4[i];
    uint2 cu = c4[i];
    const bf16* cb = reinterpret_cast<const bf16*>(&cu);
    bf16 ob[4] = {__float2bfloat16_rn(__fadd_rn(f.x, __bfloat162float(cb[0]))),
                  __float2bfloat16_rn(__fadd_rn(f.y, __bfloat162float(cb[1]))),
                  __float2bfloat16_rn(__fadd_rn(f.z, __bfloat162float(cb[2]))),
                  __float2bfloat16_rn(__fadd_rn(f.w, __bfloat162float(cb[3])))};
    o4[i] = *reinterpret_cast<const uint2*>(ob);
  }
  // In the single-CTA case, flags for *shorter* widths lie inside this
  // payload. Finish reading child_y in every warp before zeroing any flag.
  if(zero_flags)__syncthreads();
  if (zero_flags && !blockIdx.x && threadIdx.x < kMoeSlots * kMaxR) {
    const int msl = 1 + (threadIdx.x / kMaxR);
    const int r = 1 + (threadIdx.x % kMaxR);
    *reinterpret_cast<volatile uint64_t*>(up_rx + slot_off(msl) + moe_down_bytes(r)) = 0;
    *reinterpret_cast<volatile uint64_t*>(down_rx + slot_off(msl) + moe_up_bytes(r)) = 0;
  }
  if(gridDim.x>1)return; // separate ordered publication for multi-block transfers
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *mtx_flag = *seq_base + delta;
  }
}

// Fused 1-CTA wait both Spark flags + vectorized 8x bf16 sum with shared expert on 5090 (-40 kernels/step!)
__global__ void __launch_bounds__(1024)
k_wait_sum_coord_bf16_sh(volatile uint64_t* f0, volatile uint64_t* f1, const uint64_t* seq_base, uint64_t delta,
                         const bf16* left_y, const bf16* right_y, const bf16* sh_y, bf16* out, int n) {
  if (threadIdx.x == 0) {
    const uint64_t target = *seq_base + delta;
    while (*f0 < target || *f1 < target) {
    }
    __threadfence_system();
  }
  __syncthreads();
  const int n8 = n >> 3;
  const uint4* l8 = reinterpret_cast<const uint4*>(left_y);
  const uint4* r8 = reinterpret_cast<const uint4*>(right_y);
  const uint4* s8 = reinterpret_cast<const uint4*>(sh_y);
  uint4* o8 = reinterpret_cast<uint4*>(out);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
    uint4 lu = l8[i], ru = r8[i], su = s8[i];
    const bf16* lb = reinterpret_cast<const bf16*>(&lu);
    const bf16* rb = reinterpret_cast<const bf16*>(&ru);
    const bf16* sb = reinterpret_cast<const bf16*>(&su);
    bf16 ob[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = __fadd_rn(__fadd_rn(__bfloat162float(lb[k]), __bfloat162float(rb[k])), __bfloat162float(sb[k]));
      ob[k] = __float2bfloat16_rn(v);
    }
    o8[i] = *reinterpret_cast<const uint4*>(ob);
  }
}

__global__ void k_sum_pipe_final(const bf16* left_y, const bf16* right_y, const bf16* sh_y, bf16* out, int n) {
  const int n8 = n >> 3;
  const uint4* l8 = reinterpret_cast<const uint4*>(left_y);
  const uint4* r8 = reinterpret_cast<const uint4*>(right_y);
  const uint4* s8 = reinterpret_cast<const uint4*>(sh_y);
  uint4* o8 = reinterpret_cast<uint4*>(out);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
    uint4 lu = l8[i], ru = r8[i], su = s8[i];
    const bf16* lb = reinterpret_cast<const bf16*>(&lu);
    const bf16* rb = reinterpret_cast<const bf16*>(&ru);
    const bf16* sb = reinterpret_cast<const bf16*>(&su);
    bf16 ob[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = __fadd_rn(__fadd_rn(__bfloat162float(lb[k]), __bfloat162float(rb[k])), __bfloat162float(sb[k]));
      ob[k] = __float2bfloat16_rn(v);
    }
    o8[i] = *reinterpret_cast<const uint4*>(ob);
  }
}

__global__ void k_sum_pipe_pair(const float* local_y, const bf16* child_y, bf16* out_y, int n) {
  const int n4 = n >> 2;
  const float4* l4 = reinterpret_cast<const float4*>(local_y);
  const uint2* c4 = reinterpret_cast<const uint2*>(child_y);
  uint2* o4 = reinterpret_cast<uint2*>(out_y);
  for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n4; i += gridDim.x*blockDim.x) {
    float4 f = l4[i];
    uint2 cu = c4[i];
    const bf16* cb = reinterpret_cast<const bf16*>(&cu);
    bf16 ob[4] = {__float2bfloat16_rn(__fadd_rn(f.x, __bfloat162float(cb[0]))),
                  __float2bfloat16_rn(__fadd_rn(f.y, __bfloat162float(cb[1]))),
                  __float2bfloat16_rn(__fadd_rn(f.z, __bfloat162float(cb[2]))),
                  __float2bfloat16_rn(__fadd_rn(f.w, __bfloat162float(cb[3])))};
    o4[i] = *reinterpret_cast<const uint2*>(ob);
  }
}

__global__ void k_copy_f32_to_bf16(const float* src, bf16* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_sum_relay_f32_bf16(const float* local_y, const bf16* child_y, bf16* out_y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out_y[i] = __float2bfloat16_rn(__fadd_rn(local_y[i], __bfloat162float(child_y[i])));
}

__global__ void k_sum_coord_bf16_sh(const bf16* left_y, const bf16* right_y, const bf16* sh_y, bf16* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __fadd_rn(__fadd_rn(__bfloat162float(left_y[i]), __bfloat162float(right_y[i])), __bfloat162float(sh_y[i]));
    out[i] = __float2bfloat16_rn(v);
  }
}

__global__ void k_copy_f32(const float* src, float* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

__global__ void k_sum_relay_f32(const float* local_y, const float* child_y, float* out_y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out_y[i] = __fadd_rn(local_y[i], child_y[i]);
}

__global__ void k_sum_coord_f32_sh(const float* left_y, const float* right_y, const bf16* sh_y, bf16* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __fadd_rn(__fadd_rn(left_y[i], right_y[i]), __bfloat162float(sh_y[i]));
    out[i] = __float2bfloat16_rn(v);
  }
}

__global__ void k_swiglu_bf16(const bf16* w1, const bf16* w3, bf16* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gt = fminf(__bfloat162float(w1[i]), 10.0f);
    float up = fminf(fmaxf(__bfloat162float(w3[i]), -10.0f), 10.0f);
    out[i] = __float2bfloat16_rn((gt / (1.0f + expf(-gt))) * up);
  }
}

__global__ void k_mul_bf16_f32(const bf16* a, const bf16* b, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __fmul_rn(__bfloat162float(a[i]), __bfloat162float(b[i]));
}

// Pack R rows x 24 Engram records directly from mapped RDMA RX buffers (zero CPU memcpy!)
__global__ void k_engram_pack_from_rx_R(const uint8_t* erxL, const uint8_t* erxR, int ei, uint8_t* xq, uint8_t* xs) {
  constexpr size_t kRowStride = 8 + 48 * kEngramRow;
  const int r = blockIdx.x;
  const uint64_t mL = *reinterpret_cast<const uint64_t*>(erxL + (size_t)r * kRowStride);
  const uint8_t* baseL = erxL + (size_t)r * kRowStride + 8;
  const uint8_t* baseR = erxR + (size_t)r * kRowStride + 8;
  for (int i = threadIdx.x; i < kEngramCols * 33; i += blockDim.x) {
    const int c = i / 33, w = i % 33;
    const int gi = ei * kEngramCols + c;
    const uint8_t* src =
        ((mL >> gi) & 1ull) ? (baseL + (size_t)gi * kEngramRow) : (baseR + (size_t)gi * kEngramRow);
    const uint2 v = reinterpret_cast<const uint2*>(src)[w];
    if (w < 32)
      reinterpret_cast<uint2*>(xq + (size_t)r * kEngramK + c * 256)[w] = v;
    else
      reinterpret_cast<uint2*>(xs + (size_t)r * (kEngramK / 32) + c * 8)[0] = v;
  }
}

__global__ void k_zero_rx_flags_spark(uint8_t* up_rx, uint8_t* down_rx) {
  const int idx = threadIdx.x;
  if (idx < kMoeSlots * kMaxR) {
    const int msl = 1 + (idx / kMaxR);
    const int r = 1 + (idx % kMaxR);
    const size_t md_b = moe_down_bytes(r);
    *reinterpret_cast<volatile uint64_t*>(up_rx + slot_off(msl) + md_b) = 0;
    if (down_rx) {
      const size_t mu_b = moe_up_bytes(r);
      *reinterpret_cast<volatile uint64_t*>(down_rx + slot_off(msl) + mu_b) = 0;
    }
  }
}

__global__ void k_zero_rx_flags_5090(uint8_t* left_rx, uint8_t* right_rx) {
  const int idx = threadIdx.x;
  if (idx < kMoeSlots * kMaxR) {
    const int msl = 1 + (idx / kMaxR);
    const int r = 1 + (idx % kMaxR);
    const size_t mu_b = moe_up_bytes(r);
    *reinterpret_cast<volatile uint64_t*>(left_rx + slot_off(msl) + mu_b) = 0;
    *reinterpret_cast<volatile uint64_t*>(right_rx + slot_off(msl) + mu_b) = 0;
  }
}

#ifdef HYBRID5_COORD
// RTX 5090 96 MB L2 Idle Prefetch: fills L2 with Layer L+1 attention weights (~85 MB) via Blackwell TMA
// cp.async.bulk.prefetch.L2 while 5090 waits on 4x Spark MoE, aborting immediately once both flags arrive!
struct L2PfQueue {
  const uint8_t* p[6];
  uint32_t n[6];
  int count;
};

__global__ void __launch_bounds__(32)
k_l2pf_5090_idle(const __grid_constant__ L2PfQueue q, const volatile uint64_t* f0, const volatile uint64_t* f1,
                 const uint64_t* seq_base, uint64_t delta) {
  constexpr uint32_t kChunk = 8192;
  const int lane = threadIdx.x;
  const uint64_t target = *seq_base + delta;
  for (int i = 0; i < q.count; ++i) {
    const uint32_t nchunks = (q.n[i] + kChunk - 1) / kChunk;
    for (uint32_t base = 32 * blockIdx.x; base < nchunks; base += 32 * gridDim.x) {
      int quit = 0;
      if (lane == 0) quit = (*f0 >= target && *f1 >= target) ? 1 : 0;
      if (__shfl_sync(0xffffffffu, quit, 0)) return;
      const uint32_t c = base + lane;
      if (c < nchunks) {
        const uint32_t off = c * kChunk;
        const uint32_t sz = min(kChunk, q.n[i] - off);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(q.p[i] + off), "r"(sz) : "memory");
      }
      if (gridDim.x == 1) __nanosleep(140);
    }
  }
}

// Immutable first half of WO-B. The query weights have already been read
// and the sparse attention kernels are working on another stream.
__global__ void __launch_bounds__(32) k_prime_wob(const uint8_t* p) {
  constexpr uint32_t size=kFullO*kDim/2, chunk=8192;
  static_assert(size%chunk==0);
  for(uint32_t i=(blockIdx.x*32+threadIdx.x)*chunk;i<size;i+=32*gridDim.x*chunk)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p+i),"r"(chunk):"memory");
}

// Demand reads are an alternative to TMA hints. The global loads fill L2 and
// bypass L1. The queue fits in 96 MiB and is bounded, including for the head.
__global__ void k_fill_l2(const __grid_constant__ L2PfQueue q) {
  for (int i=0;i<q.count;i++) {
    const uint8_t* p=q.p[i];
    for (uint32_t off=32*(blockIdx.x*blockDim.x+threadIdx.x);off<q.n[i];off+=32*blockDim.x*gridDim.x) {
      asm volatile("{.reg .u32 r; ld.global.cg.u32 r,[%0];}"::"l"(p+off):"memory");
    }
  }
}

// GPU-side verification + DSpark input prep (fallback path when accept wasn't overlapped)
__global__ void k_verify_prep_dspark(const int32_t* sampled, const int32_t* drafts, int n_drafts, int pos0,
                                     int* out_acc, int* ds_count, int* ds_pos0, int* ds_tok) {
  if (threadIdx.x == 0) {
    int acc = 0;
    while (acc < n_drafts && sampled[acc] == drafts[acc]) ++acc;
    *out_acc = acc;
    *ds_count = acc + 1;
    *ds_pos0 = pos0;
    *ds_tok = sampled[acc];
  }
}

// GPU-side verification + direct anchor adjustment (when Single-GPU accept() already overlapped Layer 39!)
__global__ void k_verify_set_anchor(const int32_t* sampled, const int32_t* drafts, int n_drafts, int pos0,
                                    int* out_acc, int* d_start, int* ds_tok) {
  if (threadIdx.x == 0) {
    int acc = 0;
    while (acc < n_drafts && sampled[acc] == drafts[acc]) ++acc;
    *out_acc = acc;
    *d_start = pos0 + acc;
    *ds_tok = sampled[acc];
  }
}

// Restore a single CompressorCarry slot (512 floats kv + 512 floats score) after a wide copy-spec mismatch
__global__ void k_restore_carry_row(const float* src_kv, const float* src_sc, float* dst_kv, float* dst_sc, int src_r,
                                    int dst_slot) {
  const int i = threadIdx.x;
  if (i < kHead) {
    dst_kv[(size_t)dst_slot * kHead + i] = src_kv[(size_t)src_r * kHead + i];
    dst_sc[(size_t)dst_slot * kHead + i] = src_sc[(size_t)src_r * kHead + i];
  }
}
#endif

// Same seed, absolute input position and token id as the 1214 target sampler.
// The graph reads the current request parameters on device. This keeps the
// random draw independent of the number of proposed or rejected tokens.
struct Sampling { uint64_t seed; float inv_temp; float draft_inv_temp; };
__constant__ Sampling sampler;
// Each row of a packed graph follows its own target distribution. Solo
// kernels are separately instantiated to retain the scalar constant load.
__constant__ Sampling packed_sampler[kMaxR];
__device__ unsigned int route_frequency[kLayers][kExperts][2];
__global__ void count_routes(const int* ids, int R, int layer){
  int i=threadIdx.x;
  if (i>=R*kTopK) return;
  int e=ids[i];
  if (e<0 || e>=kExperts) return;
  atomicAdd(&route_frequency[layer][e][0],1);
  for (int j=0;j<i;++j) if(ids[j]==e)return;
  atomicAdd(&route_frequency[layer][e][1],1);
}
__device__ uint64_t profile_ticks[3072];
// Diagnostic digest of all output bits, only enabled during paired tests.
__device__ unsigned long long pipe_checks[kPipeSlots*kEncoder];
__global__ void pipe_check(const bf16* y,int n,int j) {
  int tid=blockIdx.x*blockDim.x+threadIdx.x;
  uint64_t sum=0;
  for(int i=tid;i<n/2;i+=blockDim.x*gridDim.x) {
    uint64_t v=reinterpret_cast<const uint32_t*>(y)[i]|(uint64_t(i)<<32);
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
    v=(v^(v>>27))*0x94d049bb133111ebull;
    sum+=v^(v>>31);
  }
  for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
  if(!(threadIdx.x&31))atomicAdd(pipe_checks+j,(unsigned long long)sum);
}
__global__ void profile_routes(const int* ids,const int16_t* placement,int R,int L) {
  __shared__ uint32_t active[kExperts/32],hot[kExperts/32];
  int i=threadIdx.x;
  if(i<kExperts/32)active[i]=hot[i]=0;
  __syncthreads();
  if(i<R*kTopK) {
    unsigned e=ids[i];
    if(e<kExperts) {
      atomicOr(active+e/32,1u<<(e%32));
      if(placement && placement[L*kExperts+e]>=0)atomicOr(hot+e/32,1u<<(e%32));
    }
  }
  __syncthreads();
  if(!i) {
    uint64_t n=0,h=0;
    for(int j=0;j<kExperts/32;j++){n+=__popc(active[j]);h+=__popc(hot[j]);}
    profile_ticks[kLayers*8+3+L]=(h<<32)+n;
  }
}
__global__ void profile_tick(int at) {
  uint64_t ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  profile_ticks[at]=ns;
}
__device__ __forceinline__ uint64_t sample_mix(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 32);
}
__device__ __forceinline__ float sample_noise(int pos, int id, uint64_t seed) {
  uint64_t base = sample_mix(seed) ^ (uint64_t(uint32_t(pos)) * 0x9E3779B97F4A7C15ull);
  uint64_t hash = sample_mix(base + uint64_t(id) * 0xD1B54A32D192ED03ull);
  float u = fminf(0x1.fffffep-1f,(float(hash >> 40) + 0.5f) * 0x1p-24f);
  return -logf(-logf(u));
}
__device__ __forceinline__ float target_score(float logit,int pos,int id,Sampling s) {
  if (!s.inv_temp) return logit;
  return logit*s.inv_temp + sample_noise(pos,id,s.seed);
}

// Use the same noise for both bounds and the final score.
template<bool Packed=false>
__global__ void __launch_bounds__(1024)
k_cert_prep_5090(const float* C, const bf16* x, const float* B, int R, float* logits, uint8_t* mask, const int32_t* pos,int base=0) {
  const Sampling draw=Packed?packed_sampler[base+blockIdx.x]:sampler;
  __shared__ float sv[1024];
  __shared__ float s_norm;
  __shared__ float s_thresh;
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  float s = 0.f;
  for (int i = t; i < kDim; i += 1024) {
    const float v = __bfloat162float(x[(size_t)b * kDim + i]);
    s = fmaf(v, v, s);
  }
  sv[t] = s;
  __syncthreads();
  if (t == 0) {
    float a = 0.f;
    for (int i = 0; i < 1024; ++i) a += sv[i];
    s_norm = sqrtf(a) * 1.001f;
  }
  __syncthreads();
  const float n = s_norm;
  const float* c = C + (size_t)b * kVocab;
  float m = -INFINITY;
  for (int i = t; i < kVocab; i += 1024) {
    const float lo = target_score(c[i] - n * B[i],pos[b],i,draw);
    if (lo > m) m = lo;
  }
  sv[t] = m;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i)
      if (sv[i] > m) m = sv[i];
    s_thresh = m - 1e-3f;
  }
  __syncthreads();
  const float T = s_thresh;
  const bool all = !isfinite(T) || !isfinite(n);
  float* l = logits + (size_t)b * kVocab;
  for (int i = t; i < kVocab; i += 1024) {
    l[i] = -INFINITY;
    float hi = c[i] + n * B[i] + 1e-3f;
    if (draw.inv_temp && hi * draw.inv_temp + 17.0f < T && !all) continue;
    if (all || !(target_score(hi,pos[b],i,draw) < T)) mask[i >> 4] = 1;
  }
}

// Full 5120-dim Engram gate + residual combine on RTX 5090 (grid (4 copies, R rows))
__global__ void k_engram_apply_5090_R(bf16* x, const bf16* e_kv, const float* w_qk) {
  __shared__ float r_dot[32], r_ks[32], r_hs[32];
  const int c = blockIdx.x;
  const int r = blockIdx.y;
  bf16* h = x + ((size_t)r * kHc + c) * kDim;
  const bf16* kv_k = e_kv + ((size_t)r * 5 + c) * kDim;
  const bf16* kv_v = e_kv + ((size_t)r * 5 + 4) * kDim;
  const float* wc = w_qk + (size_t)c * kDim;

  float dot = 0.f, ks = 0.f, hs = 0.f;
  for (int j = threadIdx.x; j < kDim; j += blockDim.x) {
    float hv = __bfloat162float(h[j]);
    float kv = __bfloat162float(kv_k[j]);
    dot = fmaf(__fmul_rn(hv, wc[j]), kv, dot);
    ks = fmaf(kv, kv, ks);
    hs = fmaf(hv, hv, hs);
  }
  for (int o = 16; o; o >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, o);
    ks += __shfl_xor_sync(0xffffffffu, ks, o);
    hs += __shfl_xor_sync(0xffffffffu, hs, o);
  }
  if ((threadIdx.x & 31) == 0) {
    int wid = threadIdx.x >> 5;
    r_dot[wid] = dot;
    r_ks[wid] = ks;
    r_hs[wid] = hs;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float td = 0.f, tk = 0.f, th = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) td += r_dot[i], tk += r_ks[i], th += r_hs[i];
    const float rstd = __fmul_rn(rsqrtf(__fadd_rn(__fdiv_rn(th, (float)kDim), kNormEps)),
                                 rsqrtf(__fadd_rn(__fdiv_rn(tk, (float)kDim), kNormEps)));
    const float d = __fmul_rn(__fmul_rn(td, rstd), 0.013975424859373685f);
    r_dot[0] = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
  }
  __syncthreads();
  const float g = r_dot[0];
  for (int j = threadIdx.x; j < kDim; j += blockDim.x) {
    h[j] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(h[j]), __fmul_rn(g, __bfloat162float(kv_v[j]))));
  }
}

template<bool Packed=false>
__global__ void k_argmax_vocab_R(const float* logits, int32_t* out_ids, float* out_vals, const int32_t* pos,int base=0) {
  const Sampling draw=Packed?packed_sampler[base+blockIdx.x]:sampler;
  __shared__ float sv[1024];
  __shared__ int si[1024];
  const int r = blockIdx.x;
  const float* row = logits + (size_t)r * kVocab;
  float best = -INFINITY;
  int idx = 0;
  for (int i = threadIdx.x; i < kVocab; i += blockDim.x) {
    float v = row[i];
    if (isfinite(v)) v = target_score(v,pos[r],i,draw);
    if (v > best) {
      best = v;
      idx = i;
    }
  }
  sv[threadIdx.x] = best;
  si[threadIdx.x] = idx;
  __syncthreads();
  if (threadIdx.x == 0) {
    float mb = -INFINITY;
    int mi = 0;
    for (int i = 0; i < blockDim.x; ++i) {
      if (sv[i] > mb || (sv[i] == mb && si[i] < mi)) {
        mb = sv[i];
        mi = si[i];
      }
    }
    out_ids[r] = mi;
    out_vals[r] = mb;
  }
}

#ifdef HYBRID5_COORD
// ---- Native Single-GPU DSpark 14B Drafter on RTX 5090 (ZERO 4-rank redundancy, ZERO collectives!) ----

__global__ void k_concat_fp8_k4(const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3,
                                uint8_t* dst, int N, int K_rank) {
  const uint8_t* src[4] = {w0, w1, w2, w3};
  const int P_r = K_rank / 64;
  const int P_all = P_r * 4;
  const int n8 = blockIdx.x;
  const int r = blockIdx.y;
  if (n8 >= N / 8) return;
  for (int p = 0; p < P_r; ++p) {
    const uint4* s = reinterpret_cast<const uint4*>(src[r] + ((size_t)n8 * P_r + p) * 512);
    uint4* d = reinterpret_cast<uint4*>(dst + ((size_t)n8 * P_all + r * P_r + p) * 512);
    if (threadIdx.x < 32) d[threadIdx.x] = s[threadIdx.x];
  }
}

__global__ void k_concat_scale_k4(const uint8_t* s0, const uint8_t* s1, const uint8_t* s2, const uint8_t* s3,
                                  uint8_t* dst, int N, int K_rank) {
  const uint8_t* src[4] = {s0, s1, s2, s3};
  const int KB_r = K_rank / 32;
  const int KB_all = KB_r * 4;
  const int n32 = blockIdx.x;
  const int r = blockIdx.y;
  if (n32 >= N / 32) return;
  for (int kb = threadIdx.x; kb < KB_r; kb += blockDim.x) {
    dst[(size_t)n32 * KB_all + r * KB_r + kb] = src[r][(size_t)n32 * KB_r + kb];
  }
}

__device__ __forceinline__ bool ds1_better(float v, int id, float bv, int bid) {
  return v > bv || (v == bv && id < bid);
}
__device__ __forceinline__ void ds1_warp_best(float& v, int& id) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (ds1_better(ov, oid, v, id)) v = ov, id = oid;
  }
}
__device__ void ds1_block_best(float& v, int& id, float* sv, int* si) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  ds1_warp_best(v, id);
  __syncthreads();
  if (lane == 0) sv[warp] = v, si[warp] = id;
  __syncthreads();
  v = lane < nw ? sv[lane] : -INFINITY;
  id = lane < nw ? si[lane] : (1 << 30);
  ds1_warp_best(v, id);
}
__device__ float ds1_block_sum(float v, float* sv) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  v = attn::warp_sum(v);
  __syncthreads();
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  return attn::warp_sum(lane < nw ? sv[lane] : 0.f);
}

__global__ void __launch_bounds__(256)
k_ds1_accept_prep(const uint16_t* mh, const int* count, const int* pos0, uint8_t* hq, uint8_t* hs, int* start) {
  attn::pdl_trigger();
  attn::pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count;
  if (r == 0 && c == 0) *start = *pos0 + n - 1;
  const float v = r < n ? attn::bf2f(mh[(size_t)r * dspark::kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * dspark::kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (dspark::kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// A group can shrink as requests finish. Use the stable session slot,
 // not the current group index, for each private draft KV window.
struct DraftSource {
  int slot,offset,count,pos,token;
};
constexpr int kDraftGroup=dspark::kWideEnts;
constexpr int kPackedDepth=dspark::kDraftModel;
constexpr int kPackedRows=kDraftGroup*kPackedDepth;

__global__ void k_accept_group(const uint16_t* states,const int4* rows,uint8_t* q,uint8_t* s,
                               int* slots,int* pos) {
  int r=blockIdx.y, c=blockIdx.x*256+threadIdx.x;
  int4 row=rows[r];
  float v=attn::bf2f(states[size_t(row.x)*dspark::kMainK+c]);
  float scale=attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  q[r*dspark::kMainK+c]=attn::fp8_code(v,scale);
  if((threadIdx.x&31)==0)s[r*(dspark::kMainK/32)+c/32]=attn::f_to_ue8m0(scale);
  if(c==0) {
    slots[r]=row.y;
    pos[r]=row.z;
  }
}

__global__ void __launch_bounds__(kDim / 8)
k_ds1_draft_prep(const int* token, const int* start, const uint16_t* embed, uint16_t* x, int* pos, int* lo, int* hi,
                 float* pre, int* ids, int nd,const int4* entries,int* slots) {
  attn::pdl_trigger();
  attn::pdl_wait();
  const int j=blockIdx.x, t=threadIdx.x, entry=blockIdx.y, r=entry*nd+j;
  const int id=j==0?(entries ? entries[entry].z : *token):dspark::kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = (t == 0) ? 1.f : 0.f;
  if (t == 0) {
    const int p=entries ? entries[entry].y : *start;
    if(entries)slots[r]=entries[entry].x;
    pos[r]=p+1+j;
    lo[r]=max(0,p-(attn::kWindow-1));
    hi[r]=p+nd;
    if(j==0)ids[entry*8]=id;
  }
}

__global__ void __launch_bounds__(32 * dspark::kDraft)
k_ds1_router3(const float* logits,const float* bias,int* idx,float* wts,bool per_pick) {
  attn::pdl_trigger();
  const int r = (blockDim.x*blockIdx.x+threadIdx.x) >> 5, lane = threadIdx.x & 31;
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  attn::pdl_wait();
  float sc[4], key[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float l = logits[r * dspark::kExperts + lane + 32 * j];
    sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    key[j] = sc[j] + b[j];
  }
  float picked[dspark::kTopK];
  int ids[dspark::kTopK];
#pragma unroll
  for (int k = 0; k < dspark::kTopK; ++k) {
    float bv = -INFINITY;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (key[j] > bv) bv = key[j], bj = j;
    int be = (bv == -INFINITY) ? (1 << 30) : (lane + 32 * bj);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ds1_better(ov, oe, bv, be)) bv = ov, be = oe;
    }
    ids[k] = be;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
    picked[k] = __shfl_sync(0xffffffffu, s, be & 31);
  }
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(picked[0], picked[2]), picked[1]), 1e-20f);
  if (lane < dsk::kTopK) {
    const int k = lane % dspark::kTopK;
    idx[r * dsk::kTopK + lane] = ids[k];
    // Grouped prefill reduces all six picks. Its three padding picks carry zero.
    wts[r * dsk::kTopK + lane] = (per_pick && lane>=dspark::kTopK) ? 0.f :
                                   __fmul_rn(__fdiv_rn(picked[k], sum), kRouteScale);
  }
}

// Single-GPU full-vocab (129,280 rows) FP8 Markov step + global argmax in ONE launch (ZERO collective!)
__global__ void __launch_bounds__(256)
k_ds1_markov_fp8(int j, const int* ids, dspark::Cand* gcand, const uint16_t* membed, const uint8_t* mhead,
                 const uint8_t* mscale, const float* logits, float* dl, uint16_t* emb, dspark::Cand* cta,
                 unsigned* counter, const int* positions) {
  const int client=blockIdx.y,off=client*kPackedDepth;
  ids+=8*client;
  gcand+=8*client;
  counter+=client;
  cta+=client*(kVocab/64);
  logits+=off*kVocab;
  dl+=off*kVocab;
  emb+=off*dspark::kMarkov;
  positions+=off;
  __shared__ float e[dspark::kMarkov];
  __shared__ dspark::Cand red[8];
  __shared__ bool last;
  attn::pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  attn::pdl_wait();
  const int tok = (j == 0) ? ids[0] : gcand[j - 1].id;
  if (threadIdx.x < dspark::kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * dspark::kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = attn::bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = attn::bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + j * dspark::kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  float v = __fadd_rn(logits[(size_t)j * kVocab + row], acc);
  if ((lane & 3) == 0) dl[(size_t)j * kVocab + row] = v;
  if (sampler.draft_inv_temp) v = v * sampler.draft_inv_temp + sample_noise(positions[j],row,sampler.seed);
  int id = row;
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (ds1_better(ov, oid, v, id)) v = ov, id = oid;
  }
  if (lane == 0) red[warp] = {v, id};
  __syncthreads();
  if (threadIdx.x == 0) {
    dspark::Cand b = red[0];
    for (int i = 1; i < 8; ++i)
      if (ds1_better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  dspark::Cand b{-INFINITY, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const float cv = __ldcg(&cta[i].v);
    const int ci = __ldcg(&cta[i].id);
    if (ds1_better(cv, ci, b.v, b.id)) b = {cv, ci};
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
    if (ds1_better(ov, oid, b.v, b.id)) b = {ov, oid};
  }
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i)
      if (ds1_better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    gcand[j] = b;
    *counter = 0;
  }
}

__global__ void __launch_bounds__(32 * dspark::kDraft)
k_ds1_conf(const uint16_t* hx, const uint16_t* emb, const uint16_t* w, const dspark::Cand* gcand, int* ids,
           float* conf, int nd) {
  hx+=blockIdx.x*nd*kDim;
  emb+=blockIdx.x*nd*dspark::kMarkov;
  ids+=blockIdx.x*8;
  gcand+=blockIdx.x*8;
  conf+=blockIdx.x*16;
  __shared__ float c[dspark::kDraft];
  attn::pdl_trigger();
  attn::pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(attn::bf2f(xs[i] & 0xFFFF), attn::bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(attn::bf2f(xs[i] >> 16), attn::bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)j * kDim + k, w + k);
  dot8(emb + j * dspark::kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    ids[1 + j] = gcand[j].id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    for (int i = 0; i < nd; ++i) {
      p *= 1.f / (1.f + expf(-c[i]));
      conf[8 + i] = p;
    }
    for (int i = nd; i < dspark::kDraft; ++i) conf[8 + i] = 0.f;
  }
}

__global__ void __launch_bounds__(1024) k_ds1_cf_scan(const float* dl, float* rec) {
  __shared__ float sv[32];
  __shared__ int si[32];
  attn::pdl_trigger();
  attn::pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocab;
  float m = -INFINITY;
  int mi = 1 << 30;
  for (int i = threadIdx.x; i < kVocab; i += blockDim.x) {
    const float v = x[i];
    if (ds1_better(v, i, m, mi)) m = v, mi = i;
  }
  ds1_block_best(m, mi, sv, si);
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocab; i += blockDim.x) s += expf(x[i] - m);
  s = ds1_block_sum(s, sv);
  float m2 = -INFINITY;
  int m2i = 1 << 30;
  for (int i = threadIdx.x; i < kVocab; i += blockDim.x) {
    const float v = x[i];
    if (i != mi && ds1_better(v, i, m2, m2i)) m2 = v, m2i = i;
  }
  ds1_block_best(m2, m2i, sv, si);
  if (threadIdx.x == 0) rec[4 * j] = m, rec[4 * j + 1] = m2, rec[4 * j + 2] = s, rec[4 * j + 3] = 0.f;
}

__global__ void k_ds1_cf_mlp(const float* rec, const float* w, float* conf, int nd) {
  attn::pdl_trigger();
  attn::pdl_wait();
  if (threadIdx.x) return;
  rec+=blockIdx.x*nd*4;
  conf+=blockIdx.x*16;
  float x[dspark::kCfIn], raw[dspark::kCfIn], c[dspark::kDraft];
  for (int j = dspark::kCfD; j < nd; ++j) c[j] = conf[j];
  for (int j = 0; j < dspark::kCfD; ++j) {
    const float M = rec[4 * j], S2 = rec[4 * j + 1], s = rec[4 * j + 2];
    c[j] = conf[j];
    raw[j] = c[j];
    raw[dspark::kCfD + j] = M - S2;
    raw[2 * dspark::kCfD + j] = -logf(s);
  }
  const float *mu = w, *sd = mu + dspark::kCfIn, *w1 = sd + dspark::kCfIn,
              *b1 = w1 + dspark::kCfHid * dspark::kCfIn, *w2 = b1 + dspark::kCfHid,
              *b2 = w2 + dspark::kCfD * dspark::kCfHid, *a = b2 + dspark::kCfD;
  for (int i = 0; i < dspark::kCfIn; ++i) x[i] = __fdiv_rn(__fsub_rn(raw[i], mu[i]), sd[i]);
  float out[dspark::kCfD];
  for (int j = 0; j < dspark::kCfD; ++j) out[j] = b2[j];
  for (int k = 0; k < dspark::kCfHid; ++k) {
    float h = b1[k];
    for (int i = 0; i < dspark::kCfIn; ++i) h = __fmaf_rn(w1[k * dspark::kCfIn + i], x[i], h);
    h = fmaxf(h, 0.f);
    for (int j = 0; j < dspark::kCfD; ++j) out[j] = __fmaf_rn(w2[j * dspark::kCfHid + k], h, out[j]);
  }
  float p = 1.f;
  for (int j = 0; j < dspark::kCfD; ++j) {
    float lg = __fmaf_rn(a[j], c[j], out[j]);
    p *= 1.f / (1.f + expf(-lg));
    conf[j] = lg;
    conf[8 + j] = p;
  }
  for (int j = dspark::kCfD; j < nd; ++j) {
    p *= 1.f / (1.f + expf(-c[j]));
    conf[j] = c[j];
    conf[8 + j] = p;
  }
  for (int j = nd; j < dspark::kDraft; ++j) conf[8 + j] = 0.f;
}

__global__ void k_ds_reduce4(const void* a, const void* b, const void* c, const void* d, bool f32, uint16_t* dst,
                             int n) {
  if ((n & 3) == 0) {
    const int n4 = n >> 2;
    if (f32) {
      const float4 *p0 = static_cast<const float4*>(a), *p1 = static_cast<const float4*>(b),
                   *p2 = static_cast<const float4*>(c), *p3 = static_cast<const float4*>(d);
      uint2* o = reinterpret_cast<uint2*>(dst);
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i];
        uint16_t ob[4] = {
            attn::f2bf(__fadd_rn(__fadd_rn(__fadd_rn(v0.x, v1.x), v2.x), v3.x)),
            attn::f2bf(__fadd_rn(__fadd_rn(__fadd_rn(v0.y, v1.y), v2.y), v3.y)),
            attn::f2bf(__fadd_rn(__fadd_rn(__fadd_rn(v0.z, v1.z), v2.z), v3.z)),
            attn::f2bf(__fadd_rn(__fadd_rn(__fadd_rn(v0.w, v1.w), v2.w), v3.w))};
        o[i] = *reinterpret_cast<const uint2*>(ob);
      }
    } else {
      const uint2 *p0 = static_cast<const uint2*>(a), *p1 = static_cast<const uint2*>(b),
                  *p2 = static_cast<const uint2*>(c), *p3 = static_cast<const uint2*>(d);
      uint2* o = reinterpret_cast<uint2*>(dst);
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        uint2 u0 = p0[i], u1 = p1[i], u2 = p2[i], u3 = p3[i];
        const uint16_t *b0 = reinterpret_cast<const uint16_t*>(&u0), *b1 = reinterpret_cast<const uint16_t*>(&u1),
                       *b2 = reinterpret_cast<const uint16_t*>(&u2), *b3 = reinterpret_cast<const uint16_t*>(&u3);
        uint16_t ob[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float s = __fadd_rn(__fadd_rn(__fadd_rn(attn::bf2f(b0[k]), attn::bf2f(b1[k])), attn::bf2f(b2[k])),
                              attn::bf2f(b3[k]));
          ob[k] = attn::f2bf(s);
        }
        o[i] = *reinterpret_cast<const uint2*>(ob);
      }
    }
    return;
  }
  const void* src[4] = {a, b, c, d};
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float s = 0.f;
    for (int q = 0; q < 4; ++q) {
      const float v = f32 ? static_cast<const float*>(src[q])[i] : attn::bf2f(static_cast<const uint16_t*>(src[q])[i]);
      s = q ? __fadd_rn(s, v) : v;
    }
    dst[i] = attn::f2bf(s);
  }
}

class LocalDspark5090 {
 public:
  int max_drafts() const { return nd_; }

  void init(const std::string& wdir, const dsw::WeightFile& coord_wf, const float2* rope_plain,
            const uint8_t* head8_all, const uint8_t* head8s_all, const uint16_t* table) {
    nd_ = dspark::draft_rows();
    rope_plain_ = rope_plain;
    embed_ = table;

    std::vector<float> cf_w;
    std::string cf_path = wdir + "/cfmlp_cml.bin";
    if (std::ifstream f(cf_path, std::ios::binary); f.good()) {
      cf_w.resize(dspark::kCfWords);
      f.read(reinterpret_cast<char*>(cf_w.data()), cf_w.size() * sizeof(float));
      if ((size_t)f.gcount() != cf_w.size() * sizeof(float)) cf_w.clear();
      else fprintf(stderr, "[5090 dspark-1gpu] loaded learned confidence MLP (%s)\n", cf_path.c_str());
    }

    cudaStream_t ist;
    CK(cudaStreamCreate(&ist));
    for (int r = 0; r < 4; ++r) {
      std::string p = wdir + "/mtp_r" + std::to_string(r) + ".dsw";
      mtp_wf_[r] = std::make_unique<dsw::WeightFile>(p, r, 4);
      auto ls = mtp_wf_[r]->load({.threads = 4, .select = [r](const auto& t) {
        return r==0 || t.name!="mtp.2.markov_head.embed.weight";
      }});
      fprintf(stderr, "[5090 dspark-1gpu r%d] loaded %.2f GiB in %.2f s\n", r, ls.bytes / double(1ull << 30),
              ls.seconds);
    }

    // De-shard main_proj ([5120][15360]) + 3 blocks' attention weights + 1-bit scale codes for MoE!
    auto concat_n = [&](uint8_t*& dst, size_t rank_bytes, auto get_src) {
      CK(cudaMalloc(&dst, 4 * rank_bytes));
      for (int r = 0; r < 4; ++r)
        CK(cudaMemcpyAsync(dst + r * rank_bytes, get_src(r), rank_bytes, cudaMemcpyDeviceToDevice, ist));
    };
    concat_n(main_proj_w_, 1280ull * dspark::kMainK,
             [&](int r) { return (*mtp_wf_[r])["mtp.0.main_proj.weight"].data; });
    concat_n(main_proj_s_, 40ull * 480, [&](int r) { return (*mtp_wf_[r])["mtp.0.main_proj.scale"].data; });
    main_norm_ = (const uint16_t*)(*mtp_wf_[0])["mtp.0.main_norm.weight"].data;
    norm_ = (const uint16_t*)(*mtp_wf_[0])["mtp.2.norm.weight"].data;
    markov_embed_ = (const uint16_t*)(*mtp_wf_[0])["mtp.2.markov_head.embed.weight"].data;
    conf_w_ = (const uint16_t*)(*mtp_wf_[0])["mtp.2.confidence_head.proj.weight"].data;

    for (int i = 0; i < dspark::kBlocks; ++i) {
      std::string bp = "mtp." + std::to_string(i) + ".";
      std::string a = bp + "attn.", e = bp + "ffn.experts.", sh = bp + "ffn.shared_experts.";
      auto& blk = b_[i];
      concat_n(blk.wq_a, 320ull * kDim, [&](int r) { return (*mtp_wf_[r])[a + "wq_a.weight"].data; });
      concat_n(blk.wq_a_s, 10ull * 160, [&](int r) { return (*mtp_wf_[r])[a + "wq_a.scale"].data; });
      concat_n(blk.wkv, 128ull * kDim, [&](int r) { return (*mtp_wf_[r])[a + "wkv.weight"].data; });
      concat_n(blk.wkv_s, 4ull * 160, [&](int r) { return (*mtp_wf_[r])[a + "wkv.scale"].data; });
      concat_n(blk.wq_b, 8192ull * kQLora, [&](int r) { return (*mtp_wf_[r])[a + "wq_b.weight"].data; });
      concat_n(blk.wq_b_s, 256ull * 40, [&](int r) { return (*mtp_wf_[r])[a + "wq_b.scale"].data; });
      concat_n(blk.wo_a, 2048ull * 4096, [&](int r) { return (*mtp_wf_[r])[a + "wo_a.weight"].data; });
      concat_n(blk.wo_a_s, 64ull * 128, [&](int r) { return (*mtp_wf_[r])[a + "wo_a.scale"].data; });
      CK(cudaMalloc(&blk.sink, 64 * sizeof(float)));
      for (int r = 0; r < 4; ++r)
        CK(cudaMemcpyAsync(blk.sink + r * 16, (*mtp_wf_[r])[a + "attn_sink"].data, 16 * sizeof(float),
                           cudaMemcpyDeviceToDevice, ist));
      // Concat wo_b along K (4 x [5120][2048] -> [5120][8192])!
      CK(cudaMalloc(&blk.wo_b, (size_t)kDim * kFullO));
      CK(cudaMalloc(&blk.wo_b_s, (size_t)(kDim / 32) * (kFullO / 32)));
      k_concat_fp8_k4<<<dim3(kDim / 8, 4), 32, 0, ist>>>(
          (const uint8_t*)(*mtp_wf_[0])[a + "wo_b.weight"].data,
          (const uint8_t*)(*mtp_wf_[1])[a + "wo_b.weight"].data,
          (const uint8_t*)(*mtp_wf_[2])[a + "wo_b.weight"].data,
          (const uint8_t*)(*mtp_wf_[3])[a + "wo_b.weight"].data, blk.wo_b, kDim, 2048);
      k_concat_scale_k4<<<dim3(kDim / 32, 4), 64, 0, ist>>>(
          (const uint8_t*)(*mtp_wf_[0])[a + "wo_b.scale"].data,
          (const uint8_t*)(*mtp_wf_[1])[a + "wo_b.scale"].data,
          (const uint8_t*)(*mtp_wf_[2])[a + "wo_b.scale"].data,
          (const uint8_t*)(*mtp_wf_[3])[a + "wo_b.scale"].data, blk.wo_b_s, kDim, 2048);

      auto& mf0 = *mtp_wf_[0];
      blk.q_norm = (const uint16_t*)mf0[a + "q_norm.weight"].data;
      blk.kv_norm = (const uint16_t*)mf0[a + "kv_norm.weight"].data;
      blk.attn_norm = (const uint16_t*)mf0[bp + "attn_norm.weight"].data;
      blk.ffn_norm = (const uint16_t*)mf0[bp + "ffn_norm.weight"].data;
      blk.attn_base = (const float*)mf0[bp + "hc_attn_base"].data;
      blk.attn_scale = (const float*)mf0[bp + "hc_attn_scale"].data;
      blk.ffn_base = (const float*)mf0[bp + "hc_ffn_base"].data;
      blk.ffn_scale = (const float*)mf0[bp + "hc_ffn_scale"].data;
      blk.gate_bias = (const float*)mf0[bp + "ffn.gate.bias"].data;
      blk.attn_fn_all = (const float*)coord_wf[bp + "hc_attn_fn"].data;
      blk.ffn_fn_all = (const float*)coord_wf[bp + "hc_ffn_fn"].data;
      blk.gate_all = (const uint8_t*)coord_wf[bp + "ffn.gate.weight"].data;

      // Zero-copy MoE pointers + 1-bit scale codes for 8x smaller scale bandwidth on DSpark MoE!
      const size_t nc13 = dsk::scale_code_words(dspark::kExperts, 576, kDim / 32);
      const size_t nc2 = dsk::scale_code_words(dspark::kExperts, kDim, 576 / 32);
      for (int r = 0; r < 4; ++r) {
        auto& mf = *mtp_wf_[r];
        auto& mw = blk.moe[r];
        mw = {(const uint8_t*)mf[e + "w1.weight"].data,  (const uint8_t*)mf[e + "w1.scale"].data,
              (const uint8_t*)mf[e + "w3.weight"].data,  (const uint8_t*)mf[e + "w3.scale"].data,
              (const uint8_t*)mf[e + "w2.weight"].data,  (const uint8_t*)mf[e + "w2.scale"].data,
              (const uint8_t*)mf[sh + "w1.weight"].data, (const uint8_t*)mf[sh + "w1.scale"].data,
              (const uint8_t*)mf[sh + "w3.weight"].data, (const uint8_t*)mf[sh + "w3.scale"].data,
              (const uint8_t*)mf[sh + "w2.weight"].data, (const uint8_t*)mf[sh + "w2.scale"].data};
        CK(cudaMalloc(&blk.c1[r], nc13 * 4));
        CK(cudaMalloc(&blk.c3[r], nc13 * 4));
        CK(cudaMalloc(&blk.c2[r], nc2 * 4));
        int b1 = 0, b3 = 0, b2 = 0;
        dsk::scale_code(mw.s1, dspark::kExperts, 576, kDim / 32, blk.c1[r], &b1, ist);
        dsk::scale_code(mw.s3, dspark::kExperts, 576, kDim / 32, blk.c3[r], &b3, ist);
        dsk::scale_code(mw.s2, dspark::kExperts, kDim, 576 / 32, blk.c2[r], &b2, ist);
        mw.c1 = {blk.c1[r], (uint32_t)b1 * 0x01010101u};
        mw.c3 = {blk.c3[r], (uint32_t)b3 * 0x01010101u};
        mw.c2 = {blk.c2[r], (uint32_t)b2 * 0x01010101u};
      }
    }

    // Contiguous full-vocab MXFP4 draft head [129280][5120]/2 + FP8 Markov head [129280][256]!
    const size_t h8_bytes = (size_t)dspark::kVocabRank * kDim;
    const size_t h8s_bytes = (size_t)dspark::kVocabRank * kDim / 1024;
    const size_t h4_bytes = (size_t)dspark::kVocabRank * kDim / 2;
    const size_t h4s_bytes = (size_t)dspark::kVocabRank * kDim / 32;
    const size_t mk8_bytes = (size_t)dspark::kVocabRank * dspark::kMarkov;
    const size_t mk8s_bytes = (size_t)dspark::kVocabRank * dspark::kMarkov / 1024;
    CK(cudaMalloc(&head4_all_, 4 * h4_bytes));
    CK(cudaMalloc(&head4s_all_, 4 * h4s_bytes));
    CK(cudaMalloc(&markov8_all_, 4 * mk8_bytes));
    CK(cudaMalloc(&markov8s_all_, 4 * mk8s_bytes));
    for (int r = 0; r < 4; ++r) {
      dspark::head_fp4(head8_all + r * h8_bytes, head8s_all + r * h8s_bytes, head4_all_ + r * h4_bytes,
                       head4s_all_ + r * h4s_bytes, ist);
      const uint8_t* mkh = (const uint8_t*)(*mtp_wf_[r])["mtp.2.markov_head.head.weight"].data;
      dspark::markov_fp8(mkh, markov8_all_ + r * mk8_bytes, markov8s_all_ + r * mk8s_bytes, ist);
    }

    if (!cf_w.empty()) {
      CK(cudaMalloc(&cf_w_, cf_w.size() * sizeof(float)));
      CK(cudaMemcpyAsync(cf_w_, cf_w.data(), cf_w.size() * sizeof(float), cudaMemcpyHostToDevice, ist));
    }

    // Single-GPU scratch arena (ONLY 1 set of 3 KV rings + 1 set of buffers!)
    constexpr size_t R = kPackedRows, A = kMaxR;
    packed_head_=head8_all;
    packed_scale_=head8s_all;
    CK(cudaMalloc(&packed_slots_,R*sizeof(int)));
    CK(cudaMalloc(&packed_meta_,kMetaSize));
    CK(cudaHostAlloc(&host_meta_,kMetaSize,cudaHostAllocDefault));
    CK(cudaHostAlloc(&host_ids_,8*kDraftGroup*4,cudaHostAllocDefault));
    CK(cudaHostAlloc(&host_conf_,16*kDraftGroup*4,cudaHostAllocDefault));
    CK(cudaMalloc(&hq_, A * dspark::kMainK));
    CK(cudaMalloc(&hs_, A * dspark::kMainK / 32));
    CK(cudaMalloc(&mp_, A * kDim * 2));
    CK(cudaMalloc(&mkv_, dspark::kBlocks * A * 512 * 2));
    for (int i = 0; i < dspark::kBlocks; ++i) {
      CK(cudaMalloc(&ring_[i].kv, (size_t)kDraftGroup * attn::kRing * 512));
      CK(cudaMalloc(&ring_[i].sc, (size_t)kDraftGroup * attn::kRing * 16));
      CK(cudaMemsetAsync(ring_[i].kv, 0, (size_t)kDraftGroup * attn::kRing * 512, ist));
      CK(cudaMemsetAsync(ring_[i].sc, 0, (size_t)kDraftGroup * attn::kRing * 16, ist));
    }
    CK(cudaMalloc(&pos_, R * 4));
    CK(cudaMalloc(&lo_, R * 4));
    CK(cudaMalloc(&hi_, R * 4));
    CK(cudaMalloc(&xa_, R * kHcDim * 2));
    CK(cudaMalloc(&xb_, R * kHcDim * 2));
    CK(cudaMalloc(&chunks_, (size_t)attn::hc_chunks(0, kHcDim) * R * 25 * 4));
    CK(cudaMalloc(&pre_, R * 4 * 4));
    CK(cudaMalloc(&post_, R * 4 * 4));
    CK(cudaMalloc(&comb_, R * 16 * 4));
    CK(cudaMalloc(&y_, R * kDim * 2));
    CK(cudaMalloc(&xq_, R * kDim));
    CK(cudaMalloc(&xs_, R * kDim / 32));
    CK(cudaMalloc(&qa_, R * kQLora * 2));
    CK(cudaMalloc(&kvp_, R * 512 * 2));
    CK(cudaMalloc(&qq_, R * kQLora));
    CK(cudaMalloc(&qs_, R * kQLora / 32));
    CK(cudaMalloc(&qb_, R * kFullQ * 2));
    CK(cudaMalloc(&qbg_, R * kFullQ * 2));
    CK(cudaMalloc(&o_, R * kFullQ * 2));
    CK(cudaMalloc(&og_, R * kFullQ * 2));
    CK(cudaMalloc(&so_, (size_t)4 * R * 3 * 16 * 512 * 4));
    CK(cudaMalloc(&sml_, (size_t)4 * R * 3 * 16 * 2 * 4));
    CK(cudaMalloc(&oq_, R * kFullO));
    CK(cudaMalloc(&os_, R * kFullO / 32));
    CK(cudaMalloc(&sub_, R * kDim * 2));
    CK(cudaMalloc(&lg_, R * dspark::kExperts * 4));
    CK(cudaMalloc(&idx_, R * dsk::kTopK * 4));
    CK(cudaMalloc(&wts_, R * dsk::kTopK * 4));
    for (int r = 0; r < 4; ++r) {
      CK(cudaMalloc(&ymoe_[r], R * kDim * 4));
      CK(cudaMalloc(&moe_ws_[r], dsk::moe_workspace_bytes()));
      size_t bytes=dsk::moe_prefill_workspace_bytes(R,dspark::kExperts);
      CK(cudaMalloc(&packed_moe_[r],bytes));
      CK(cudaMemsetAsync(packed_moe_[r],0,bytes,ist));
      CK(cudaMemsetAsync(moe_ws_[r], 0, dsk::moe_workspace_bytes(), ist));
      CK(cudaStreamCreate(&sg_[r]));
      CK(cudaEventCreateWithFlags(&ev_sg_out_[r], cudaEventDisableTiming));
    }
    CK(cudaEventCreateWithFlags(&ev_sg_in_, cudaEventDisableTiming));
    CK(cudaMalloc(&hx_, R * kDim * 2));
    CK(cudaMalloc(&hxn_, R * kDim * 2));
    CK(cudaMalloc(&logits_, R * kVocab * 4));
    CK(cudaMalloc(&dl_, R * kVocab * 4));
    CK(cudaMalloc(&emb_, R * dspark::kMarkov * 2));
    CK(cudaMalloc(&cta_, kDraftGroup * (kVocab / 64) * sizeof(dspark::Cand)));
    CK(cudaMalloc(&gcand_, kDraftGroup * 8 * sizeof(dspark::Cand)));
    CK(cudaMalloc(&counter_, kDraftGroup*4));
    CK(cudaMemsetAsync(counter_, 0, kDraftGroup*4, ist));
    CK(cudaMalloc(&ids_, kDraftGroup*8*4));
    CK(cudaMalloc(&conf_, kDraftGroup*16*4));
    CK(cudaMalloc(&cf_rec_, R * 16));
    CK(cudaMalloc(&d_start_, 4));
    CK(cudaMalloc(&d_count_, 4));
    CK(cudaMalloc(&d_pos0_, 4));
    CK(cudaMalloc(&d_tok_, 4));
    CK(cudaHostAlloc(&h_drafts_, 8 * sizeof(int32_t), cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_surv_, 8 * sizeof(float), cudaHostAllocDefault));

    CK(cudaStreamSynchronize(ist));
    CK(cudaStreamDestroy(ist));
    fprintf(stderr, "[5090 dspark-1gpu] NATIVE single-GPU MXFP4 drafter ready (draft_rows=%d, scale_code=ON, ZERO collectives!)\n",
            nd_);
  }

  void emit_accept(cudaStream_t st) {
    dsk::GemvCfg c8{1, 1, 16, true, true, 0};
    dsk::GemvCfg c8k{1, 1, 8, true, true, 0};
    attn::launch(k_ds1_accept_prep, dim3(dspark::kMainK / 256, dspark::kMaxAcc), dim3(256), 0, st, true, cur_mh_,
                 (const int*)d_count_, (const int*)d_pos0_, hq_, hs_, d_start_);
    dsk::gemv_fp8(hq_, hs_, dspark::kMaxAcc, main_proj_w_, main_proj_s_, kDim, dspark::kMainK,
                  reinterpret_cast<bf16*>(mp_), c8, st);
    dsk::Fp8Seg seg[dspark::kBlocks];
    attn::KvSets sets;
    sets.n = dspark::kBlocks;
    for (int i = 0; i < dspark::kBlocks; ++i) {
      uint16_t* full = mkv_ + (size_t)i * dspark::kMaxAcc * 512;
      seg[i] = {b_[i].wkv, b_[i].wkv_s, reinterpret_cast<bf16*>(full), 512};
      sets.s[i] = {full, b_[i].kv_norm, ring_[i]};
    }
    dsk::gemv_fp8_norm(reinterpret_cast<const bf16*>(mp_), reinterpret_cast<const bf16*>(main_norm_), kNormEps,
                       dspark::kMaxAcc, seg, dspark::kBlocks, kDim, c8k, st);
    attn::kv_write_sets(sets, dspark::kMaxAcc, d_count_, d_pos0_, rope_plain_, true, st);
  }

  void emit_draft(int nd, cudaStream_t st) {
    dsk::GemvCfg c8k{1, 1, 8, true, true, 0};
    dsk::GemvCfg cqb{2, 1, 8, true, true};
    dsk::GemvCfg cob{2, 1, 16, true, true};
    dsk::GemvCfg cw{1, 4, 4, true, true};
    dsk::GemvCfg cg{1, 1, 8, true, true};
    dsk::GemvCfg ch8{2, 1, 8, true, true};
    dsk::MoeCfg mc{};
    mc.down = 4;
    mc.pdl = true;
    const size_t so_stride = (size_t)dspark::kDraft * 3 * 16 * 512;
    const size_t sml_stride = (size_t)dspark::kDraft * 3 * 16 * 2;

    attn::launch(k_ds1_draft_prep, dim3(nd), dim3(kDim / 8), 0, st, true, (const int*)d_tok_, (const int*)d_start_,
                 embed_, xa_, pos_, lo_, hi_, pre_, ids_, nd, (const int4*)nullptr, (int*)nullptr);
    for (int i = 0; i < dspark::kBlocks; ++i) {
      const auto& w = b_[i];
      // ---- Attention sublayer (100% single-GPU, ZERO collectives!) ----
      attn::hc_project(xa_, nd, w.attn_fn_all, 0, kHcDim, chunks_, true, st, 0);
      attn::hc_mix(xa_, chunks_, 40, nd, w.attn_scale, w.attn_base, w.attn_norm, pre_, post_, comb_, y_, xq_, xs_,
                   true, st, pre_);
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, reinterpret_cast<bf16*>(qa_), kQLora},
                                  {w.wkv, w.wkv_s, reinterpret_cast<bf16*>(kvp_), 512}};
      dsk::gemv_fp8_multi(xq_, xs_, nd, seg, 2, kDim, c8k, st);
      attn::DecodePrep a{};
      a.pos = pos_, a.table = rope_plain_, a.qa = qa_, a.q_norm = w.q_norm, a.qq = qq_, a.qs = qs_;
      a.kv_pre = kvp_, a.kv_norm = w.kv_norm, a.win = ring_[i];
      attn::decode_prep(a, nd, true, st);
      dsk::gemv_fp8(qq_, qs_, nd, w.wq_b, w.wq_b_s, kFullQ, kQLora, reinterpret_cast<bf16*>(qb_), cqb, st);

      k_scatter_q4<<<dim3((1024 + 255) / 256, nd, 4), 256, 0, st>>>(reinterpret_cast<const bf16*>(qb_),
                                                                   reinterpret_cast<bf16*>(qbg_), nd);
      CK(cudaEventRecord(ev_sg_in_, st));
      for (int g = 0; g < 4; ++g) {
        CK(cudaStreamWaitEvent(sg_[g], ev_sg_in_, 0));
        attn::sparse_attn(qbg_ + (size_t)g * nd * 8192, pos_, {lo_, hi_}, nd, rope_plain_, ring_[i],
                          attn::Compressed{}, nullptr, 0, w.sink + g * 16, og_ + (size_t)g * nd * 8192, 3,
                          {so_ + g * so_stride, sml_ + g * sml_stride, 3}, sg_[g], true);
        CK(cudaEventRecord(ev_sg_out_[g], sg_[g]));
      }
      for (int g = 0; g < 4; ++g) CK(cudaStreamWaitEvent(st, ev_sg_out_[g], 0));
      k_gather_o4<<<dim3((1024 + 255) / 256, nd, 4), 256, 0, st>>>(reinterpret_cast<const bf16*>(og_),
                                                                   reinterpret_cast<bf16*>(o_), nd);

      dsk::gemv_woa(reinterpret_cast<const bf16*>(o_), nd, w.wo_a, w.wo_a_s, kFullO, kWoaK, kOGroupRows, nullptr, cw,
                    false, st, oq_, os_);
      dsk::gemv_fp8(oq_, os_, nd, w.wo_b, w.wo_b_s, kDim, kFullO, reinterpret_cast<bf16*>(sub_), cob, st);
      attn::hc_post(sub_, xa_, post_, comb_, nd, xb_, st, true);

      // ---- FFN sublayer (4-way parallel MoE with 1-bit scale_code + 1 single reduce!) ----
      attn::hc_project(xb_, nd, w.ffn_fn_all, 0, kHcDim, chunks_, true, st, 0);
      attn::hc_mix(xb_, chunks_, 40, nd, w.ffn_scale, w.ffn_base, w.ffn_norm, pre_, post_, comb_, y_, xq_, xs_, true,
                   st, pre_);
      dsk::gemv_bf16(reinterpret_cast<const bf16*>(y_), nd, w.gate_all, dspark::kExperts, kDim, lg_, nullptr, cg,
                     false, st);
      attn::launch(k_ds1_router3, dim3(1), dim3(32 * nd), 0, st, true, (const float*)lg_, w.gate_bias, idx_, wts_, false);

      CK(cudaEventRecord(ev_sg_in_, st));
      for (int r = 0; r < 4; ++r) {
        CK(cudaStreamWaitEvent(sg_[r], ev_sg_in_, 0));
        dsk::moe(xq_, xs_, nd, idx_, wts_, w.moe[r], moe_ws_[r], ymoe_[r], mc, sg_[r]);
        CK(cudaEventRecord(ev_sg_out_[r], sg_[r]));
      }
      for (int r = 0; r < 4; ++r) CK(cudaStreamWaitEvent(st, ev_sg_out_[r], 0));
      int n = nd * kDim;
      int grid = std::min(40, std::max(1, ((n >> 2) + 255) / 256));
      k_ds_reduce4<<<grid, 256, 0, st>>>(ymoe_[0], ymoe_[1], ymoe_[2], ymoe_[3], true, sub_, n);
      attn::hc_post(sub_, xb_, post_, comb_, nd, xa_, st, true);
    }

    // ---- Full-vocab MXFP4 Head + Single-Launch Markov Chain + Learned CF-MLP (ZERO collectives!) ----
    attn::hc_pre(xa_, pre_, nd, norm_, hxn_, hx_, st, true);
    dsk::gemv_fp4w_f32(reinterpret_cast<const bf16*>(hxn_), nd, head4_all_, head4s_all_, kVocab, kDim, logits_, ch8,
                       st);
    for (int j = 0; j < nd; ++j) {
      attn::launch(k_ds1_markov_fp8, dim3(kVocab / 64), dim3(256), 0, st, true, j, (const int*)ids_, gcand_,
                   markov_embed_, (const uint8_t*)markov8_all_, (const uint8_t*)markov8s_all_, (const float*)logits_,
                   dl_, emb_, cta_, counter_, (const int*)pos_);
    }
    attn::launch(k_ds1_conf, dim3(1), dim3(32 * nd), 0, st, true, (const uint16_t*)hx_, (const uint16_t*)emb_,
                 conf_w_, (const dspark::Cand*)gcand_, ids_, conf_, nd);
    if (cf_w_) {
      attn::launch(k_ds1_cf_scan, dim3(nd), dim3(1024), 0, st, true, (const float*)dl_, cf_rec_);
      attn::launch(k_ds1_cf_mlp, dim3(1), dim3(32), 0, st, true, (const float*)cf_rec_, (const float*)cf_w_, conf_,
                   nd);
    }
  }

  void capture_graphs(const uint16_t* d_mh, cudaStream_t main_st) {
    cur_mh_ = d_mh;
    int one = 1, zero = 0;
    CK(cudaMemcpyAsync(d_count_, &one, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaMemcpyAsync(d_pos0_, &zero, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaMemcpyAsync(d_tok_, &zero, 4, cudaMemcpyHostToDevice, main_st));
    // Warmup eager pass before capture
    emit_accept(main_st);
    emit_draft(5, main_st);
    if (nd_ > 5) emit_draft(nd_, main_st);
    CK(cudaStreamSynchronize(main_st));
    reset(main_st);

    auto cap = [&](auto fn, cudaGraphExec_t& exec) {
      cudaGraph_t g = nullptr;
      CK(cudaStreamBeginCapture(main_st, cudaStreamCaptureModeThreadLocal));
      fn();
      CK(cudaStreamEndCapture(main_st, &g));
      CK(cudaGraphInstantiate(&exec, g, 0));
      CK(cudaGraphDestroy(g));
    };
    cap([&] { emit_accept(main_st); }, graph_a_);
    cap([&] { emit_draft(5, main_st); }, graph_d5_);
    if (nd_ > 5) cap([&] { emit_draft(nd_, main_st); }, graph_d7_);
    cap([&] {
      emit_accept(main_st);
      emit_draft(5, main_st);
    }, graph_ad5_);
    if (nd_ > 5) {
      cap([&] {
        emit_accept(main_st);
        emit_draft(nd_, main_st);
      }, graph_ad7_);
    }
    fprintf(stderr, "[5090 dspark-1gpu] CUDA Graphs captured (accept, draft-only 5/%d, accept+draft 5/%d)!\n", nd_, nd_);
  }

  void record_accept_in_capture(cudaStream_t sd) { emit_accept(sd); }

#include "batch_draft.inc"
  // Queue all active clients on one stream without a host synchronization per client.
  // The caller supplies only accepted hidden states, never discarded proposals.
  void queue_batch(const uint16_t* source, int count, int pos0, int token, bool first,
                   uint8_t* kv, uint8_t* sc, int32_t* tokens, float* surv, cudaStream_t s) {
    if (!first) load_snapshot(kv,sc,s);
    for (int j=0;j<count;j+=dspark::kMaxAcc) {
      int r=std::min(dspark::kMaxAcc,count-j), p=pos0+j;
      CK(cudaMemcpyAsync(const_cast<uint16_t*>(cur_mh_),source+(size_t)j*dspark::kMainK,
                         (size_t)r*dspark::kMainK*2,cudaMemcpyDeviceToDevice,s));
      CK(cudaMemcpyAsync(d_count_,&r,4,cudaMemcpyHostToDevice,s));
      CK(cudaMemcpyAsync(d_pos0_,&p,4,cudaMemcpyHostToDevice,s));
      CK(cudaGraphLaunch(graph_a_,s));
    }
    save_snapshot(kv,sc,s);
    CK(cudaMemcpyAsync(d_tok_,&token,4,cudaMemcpyHostToDevice,s));
    CK(cudaGraphLaunch(graph_d5_,s));
    CK(cudaMemcpyAsync(tokens,ids_+1,5*4,cudaMemcpyDeviceToHost,s));
    CK(cudaMemcpyAsync(surv,conf_+8,5*4,cudaMemcpyDeviceToHost,s));
  }
  int* start_ptr() { return d_start_; }
  int* d_count_ptr() { return d_count_; }
  int* d_pos0_ptr() { return d_pos0_; }
  int* d_tok_ptr() { return d_tok_; }

  int launch_draft_only_chained(bool use_long, cudaStream_t main_st) {
    const int n = (use_long && nd_ > 5 && graph_d7_) ? nd_ : 5;
    CK(cudaGraphLaunch((n > 5) ? graph_d7_ : graph_d5_, main_st));
    CK(cudaMemcpyAsync(h_drafts_, ids_ + 1, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, main_st));
    CK(cudaMemcpyAsync(h_surv_, conf_ + 8, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, main_st));
    return n;
  }

  int launch_chained(bool use_long, bool accept_only, cudaStream_t main_st) {
    if (accept_only) {
      CK(cudaGraphLaunch(graph_a_, main_st));
      return 0;
    }
    const int n = (use_long && nd_ > 5 && graph_ad7_) ? nd_ : 5;
    CK(cudaGraphLaunch((n > 5) ? graph_ad7_ : graph_ad5_, main_st));
    CK(cudaMemcpyAsync(h_drafts_, ids_ + 1, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, main_st));
    CK(cudaMemcpyAsync(h_surv_, conf_ + 8, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, main_st));
    return n;
  }

  void read_chained(int n, int32_t out_drafts[7], float out_surv[7]) {
    if (n > 0) {
      memcpy(out_drafts, h_drafts_, (size_t)n * sizeof(int32_t));
      memcpy(out_surv, h_surv_, (size_t)n * sizeof(float));
    }
  }

  int draft_only(int32_t bonus_tok, cudaStream_t main_st, int32_t out_drafts[7], float out_surv[7]) {
    CK(cudaMemcpyAsync(d_tok_, &bonus_tok, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaGraphLaunch(graph_d5_, main_st));
    CK(cudaMemcpyAsync(h_drafts_, ids_ + 1, 5 * sizeof(int32_t), cudaMemcpyDeviceToHost, main_st));
    CK(cudaMemcpyAsync(h_surv_, conf_ + 8, 5 * sizeof(float), cudaMemcpyDeviceToHost, main_st));
    CK(cudaStreamSynchronize(main_st));
    memcpy(out_drafts, h_drafts_, 5 * sizeof(int32_t));
    memcpy(out_surv, h_surv_, 5 * sizeof(float));
    return 5;
  }

  // Save/restore DSpark's 1x3 sliding windows (~0.4 MB — 4x smaller than v4!)
  void alloc_snapshot(uint8_t*& kv_buf, uint8_t*& sc_buf) {
    CK(cudaMalloc(&kv_buf, (size_t)dspark::kBlocks * attn::kRing * kHead));
    CK(cudaMalloc(&sc_buf, (size_t)dspark::kBlocks * attn::kRing * (kHead / 32)));
  }
  void save_snapshot(uint8_t* kv_buf, uint8_t* sc_buf, cudaStream_t st,int lane=0) {
    const size_t kv_sz = (size_t)attn::kRing * kHead;
    const size_t sc_sz = (size_t)attn::kRing * (kHead / 32);
    for (int b = 0; b < dspark::kBlocks; ++b) {
      CK(cudaMemcpyAsync(kv_buf + b * kv_sz, ring_[b].kv+lane*kv_sz, kv_sz, cudaMemcpyDeviceToDevice, st));
      CK(cudaMemcpyAsync(sc_buf + b * sc_sz, ring_[b].sc+lane*sc_sz, sc_sz, cudaMemcpyDeviceToDevice, st));
    }
  }
  void load_snapshot(const uint8_t* kv_buf, const uint8_t* sc_buf, cudaStream_t st,int lane=0) {
    const size_t kv_sz = (size_t)attn::kRing * kHead;
    const size_t sc_sz = (size_t)attn::kRing * (kHead / 32);
    for (int b = 0; b < dspark::kBlocks; ++b) {
      CK(cudaMemcpyAsync(ring_[b].kv+lane*kv_sz, kv_buf + b * kv_sz, kv_sz, cudaMemcpyDeviceToDevice, st));
      CK(cudaMemcpyAsync(ring_[b].sc+lane*sc_sz, sc_buf + b * sc_sz, sc_sz, cudaMemcpyDeviceToDevice, st));
    }
  }

  void reset(cudaStream_t main_st) {
    for (int b = 0; b < dspark::kBlocks; ++b) {
      CK(cudaMemsetAsync(ring_[b].kv, 0, (size_t)attn::kRing * kHead, main_st));
      CK(cudaMemsetAsync(ring_[b].sc, 0, (size_t)attn::kRing * (kHead / 32), main_st));
    }
    CK(cudaStreamSynchronize(main_st));
  }

  void accept(const uint16_t* /*d_mh*/, int count, int pos0, cudaStream_t main_st) {
    CK(cudaMemcpyAsync(d_count_, &count, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaMemcpyAsync(d_pos0_, &pos0, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaGraphLaunch(graph_a_, main_st));
    CK(cudaStreamSynchronize(main_st));
  }

  int accept_and_draft(const uint16_t* /*d_mh*/, int count, int pos0, int32_t bonus_tok, bool use_long,
                       cudaStream_t main_st, int32_t out_drafts[7], float out_surv[7]) {
    const int n = (use_long && nd_ > 5 && graph_ad7_) ? nd_ : 5;
    CK(cudaMemcpyAsync(d_count_, &count, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaMemcpyAsync(d_pos0_, &pos0, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaMemcpyAsync(d_tok_, &bonus_tok, 4, cudaMemcpyHostToDevice, main_st));
    CK(cudaGraphLaunch((n > 5) ? graph_ad7_ : graph_ad5_, main_st));
    CK(cudaMemcpyAsync(h_drafts_, ids_ + 1, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, main_st));
    CK(cudaMemcpyAsync(h_surv_, conf_ + 8, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, main_st));
    CK(cudaStreamSynchronize(main_st));
    memcpy(out_drafts, h_drafts_, (size_t)n * sizeof(int32_t));
    memcpy(out_surv, h_surv_, (size_t)n * sizeof(float));
    return n;
  }

 private:
  struct Block1 {
    uint8_t *wq_a = nullptr, *wq_a_s = nullptr, *wkv = nullptr, *wkv_s = nullptr;
    uint8_t *wq_b = nullptr, *wq_b_s = nullptr, *wo_a = nullptr, *wo_a_s = nullptr;
    uint8_t *wo_b = nullptr, *wo_b_s = nullptr;
    float* sink = nullptr;
    const uint16_t *q_norm = nullptr, *kv_norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    const float *attn_fn_all = nullptr, *attn_base = nullptr, *attn_scale = nullptr;
    const float *ffn_fn_all = nullptr, *ffn_base = nullptr, *ffn_scale = nullptr;
    const uint8_t* gate_all = nullptr;
    const float* gate_bias = nullptr;
    dsk::MoeWeights moe[4]{};
    uint32_t *c1[4] = {}, *c3[4] = {}, *c2[4] = {};
  };

  int nd_ = 5;
  const float2* rope_plain_ = nullptr;
  const uint16_t *embed_ = nullptr, *main_norm_ = nullptr, *norm_ = nullptr, *markov_embed_ = nullptr,
                 *conf_w_ = nullptr;
  const uint16_t* cur_mh_ = nullptr;
  std::unique_ptr<dsw::WeightFile> mtp_wf_[4];
  Block1 b_[dspark::kBlocks];
  uint8_t *main_proj_w_ = nullptr, *main_proj_s_ = nullptr;
  uint8_t *head4_all_ = nullptr, *head4s_all_ = nullptr, *markov8_all_ = nullptr, *markov8s_all_ = nullptr;
  float* cf_w_ = nullptr;

  uint8_t *hq_ = nullptr, *hs_ = nullptr;
  uint16_t *mp_ = nullptr, *mkv_ = nullptr;
  attn::Window ring_[dspark::kBlocks]{};
  int *pos_ = nullptr, *lo_ = nullptr, *hi_ = nullptr;
  uint16_t *xa_ = nullptr, *xb_ = nullptr, *y_ = nullptr, *qa_ = nullptr, *kvp_ = nullptr;
  uint16_t *qb_ = nullptr, *qbg_ = nullptr, *o_ = nullptr, *og_ = nullptr, *sub_ = nullptr;
  uint16_t *hx_ = nullptr, *hxn_ = nullptr, *emb_ = nullptr;
  uint8_t *xq_ = nullptr, *xs_ = nullptr, *qq_ = nullptr, *qs_ = nullptr, *oq_ = nullptr, *os_ = nullptr;
  float *chunks_ = nullptr, *pre_ = nullptr, *post_ = nullptr, *comb_ = nullptr;
  float *so_ = nullptr, *sml_ = nullptr, *lg_ = nullptr, *wts_ = nullptr;
  float *ymoe_[4] = {}, *logits_ = nullptr, *dl_ = nullptr, *conf_ = nullptr, *cf_rec_ = nullptr;
  int *idx_ = nullptr, *ids_ = nullptr;
  void* moe_ws_[4] = {};
  dspark::Cand *cta_ = nullptr, *gcand_ = nullptr;
  unsigned* counter_ = nullptr;

  cudaStream_t sg_[4] = {};
  cudaEvent_t ev_sg_in_ = nullptr, ev_sg_out_[4] = {};
  cudaGraphExec_t graph_a_ = nullptr, graph_d5_ = nullptr, graph_d7_ = nullptr, graph_ad5_ = nullptr,
                  graph_ad7_ = nullptr;
  int *d_start_ = nullptr, *d_count_ = nullptr, *d_pos0_ = nullptr, *d_tok_ = nullptr;
  static constexpr int kMetaRows=kDraftGroup*attn::kWindow;
  static constexpr size_t kMetaSize=(kMetaRows+kDraftGroup)*sizeof(int4);
  int *packed_slots_=nullptr,*host_ids_=nullptr;
  float *host_conf_=nullptr;
  int4 *packed_meta_=nullptr,*host_meta_=nullptr;
  void* packed_moe_[4]{};
  const uint8_t *packed_head_=nullptr,*packed_scale_=nullptr;
  cudaGraphExec_t packed_graph_[kDraftGroup+1]{};
  int32_t* h_drafts_ = nullptr;
  float* h_surv_ = nullptr;
};
#endif  // HYBRID5_COORD

#ifdef HYBRID5_SPARK
// ---- Spark Persistent Worker (CUDA Graphs per R + Engram NVMe Store) ----------------------------

extern "C" size_t hybrid_pf_bytes(int);
extern "C" void hybrid_pf_init(int,void*,cudaStream_t);
extern "C" void hybrid_pf_up_variant(int);
extern "C" void hybrid_pf_moe(const uint8_t*,const uint8_t*,int,const int*,const float*,const dsk::MoeWeights&,void*,float*,cudaStream_t,int=0,void* = nullptr,bool = false);
extern "C" void hybrid_bridge_config(unsigned);
extern "C" void init7(int,dsw::WeightFile*,engram::HashMap*,engram::Store*);
extern "C" size_t run7(int,const int32_t*,int,uint8_t*,bool,int);
struct SparkLayerW {
  dsk::MoeWeights moe{};
  uint32_t *c1_buf = nullptr, *c3_buf = nullptr, *c2_buf = nullptr;
};

#include "hot.hpp"
#include "lookahead.hpp"
#include "cross.hpp"

static void load_spark_routed_weights(const std::string& dsw_path, int rank, std::vector<SparkLayerW>& layers,
                                      std::unique_ptr<dsw::WeightFile>& wf) {
  wf = std::make_unique<dsw::WeightFile>(dsw_path, rank, 4);
  dsw::LoadOptions opt{};
  opt.threads = 4;
  opt.select = [](const dsw::DeviceTensor& t) {
    return t.name.rfind("mtp.", 0) != 0;
  };
  auto st = wf->load(opt);
  fprintf(stderr, "[spark r%d] loaded %.2f GiB routed experts in %.2f s\n", rank, st.bytes / double(1ull << 30),
          st.seconds);

  layers.resize(kLayers);
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  for (int L = 0; L < kLayers; ++L) {
    std::string p = "layers." + std::to_string(L) + ".ffn.experts.";
    auto& w = layers[L].moe;
    w.w1 = (const uint8_t*)(*wf)[p + "w1.weight"].data;
    w.s1 = (const uint8_t*)(*wf)[p + "w1.scale"].data;
    w.w3 = (const uint8_t*)(*wf)[p + "w3.weight"].data;
    w.s3 = (const uint8_t*)(*wf)[p + "w3.scale"].data;
    w.w2 = (const uint8_t*)(*wf)[p + "w2.weight"].data;
    w.s2 = (const uint8_t*)(*wf)[p + "w2.scale"].data;
    w.sh_w1 = w.sh_s1 = w.sh_w3 = w.sh_s3 = w.sh_w2 = w.sh_s2 = nullptr;

    size_t n13 = dsk::scale_code_words(kExperts, 576, kDim / 32);
    size_t n2 = dsk::scale_code_words(kExperts, kDim, 576 / 32);
    CK(cudaMalloc(&layers[L].c1_buf, n13 * 4));
    CK(cudaMalloc(&layers[L].c3_buf, n13 * 4));
    CK(cudaMalloc(&layers[L].c2_buf, n2 * 4));
    int b1 = 0, b3 = 0, b2 = 0;
    dsk::scale_code(w.s1, kExperts, 576, kDim / 32, layers[L].c1_buf, &b1, s);
    dsk::scale_code(w.s3, kExperts, 576, kDim / 32, layers[L].c3_buf, &b3, s);
    dsk::scale_code(w.s2, kExperts, kDim, 576 / 32, layers[L].c2_buf, &b2, s);
    w.c1 = {layers[L].c1_buf, (uint32_t)b1 * 0x01010101u};
    w.c3 = {layers[L].c3_buf, (uint32_t)b3 * 0x01010101u};
    w.c2 = {layers[L].c2_buf, (uint32_t)b2 * 0x01010101u};
  }
  CK(cudaStreamSynchronize(s));
  CK(cudaStreamDestroy(s));
}

static void run_spark_worker(int rank, bool is_relay, const char* up_ip, int up_port, const char* up_dev,
                             const char* down_ip, int down_port, const char* down_dev, int gid_idx) {
  // The dedicated distributed variant omits the shared branch on all kernels.
  // The RTX computes it once for the whole batch.
  setenv("DSGB10_FUSED_MOE","12",0);
  std::string art = h5_config("HYBRID5_ARTIFACTS");
  std::string dsw_path = art + "/rank" + std::to_string(rank) + ".dsw";

  std::unique_ptr<dsw::WeightFile> wf;
  std::vector<SparkLayerW> layers;
  load_spark_routed_weights(dsw_path, rank, layers, wf);

  engram::HashMap emap = engram::HashMap::load(art + "/engram_hashmap.bin");
  engram::StoreConfig ecfg{};
  ecfg.rank = rank;
  ecfg.source = engram::Source::KitShard;
  ecfg.shard[0] = art + "/engram-l1-r" + std::to_string(rank) + "of4.bin";
  ecfg.shard[1] = art + "/engram-l14-r" + std::to_string(rank) + "of4.bin";
  ecfg.cache_bytes = 2ull << 30;
  engram::Store estore(ecfg, emap);

  init7(rank,wf.get(),&emap,&estore);
  RdmaLink up{}, down{};
  if (is_relay) {
    down.init(true, down_ip, down_port, down_dev, gid_idx);
    up.init(true, up_ip, up_port, up_dev, gid_idx);
    // Register up.region on down.pd for ZERO-COPY relay forwarding (no CPU memcpy!)
    down.register_fwd(up.rx_base, kDirBytes);
    up.register_fwd(down.rx_base, kDirBytes);
  } else {
    up.init(false, up_ip, up_port, up_dev, gid_idx);
  }

  void* moe_ws = nullptr;
  void* moe_pf_ws = nullptr;
  void* moe_wide_ws = nullptr;
  CK(cudaMalloc(&moe_wide_ws, dsk::moe_rows_workspace_bytes()));
  float* d_ymoe = nullptr;
  uint64_t* d_seq_base = nullptr;
  CK(cudaMalloc(&moe_ws, dsk::moe_workspace_bytes()));
  CK(cudaMemset(moe_ws, 0, dsk::moe_workspace_bytes()));
  size_t pf_ws_b = std::max(hybrid_pf_bytes(kPrefillR),dsk::moe_prefill_workspace_bytes(kPrefillR,kExperts));
  CK(cudaMalloc(&moe_pf_ws, pf_ws_b));
  int last_pf_rows = 0;
  uint8_t* pf_device_input=nullptr;
  CK(cudaMalloc(&pf_device_input,2*moe_down_bytes(kPrefillR)));
  cudaStream_t pipe_stage;
  CK(cudaStreamCreateWithFlags(&pipe_stage,cudaStreamNonBlocking));
  CK(cudaMalloc(&d_ymoe, 2ull * kPrefillR * kDim * sizeof(float)));
  cudaStream_t pipe_sum;
  CK(cudaStreamCreateWithFlags(&pipe_sum,cudaStreamNonBlocking));
  CK(cudaMalloc(&d_seq_base, sizeof(uint64_t)));

  uint8_t* eng_buf[2];
  CK(cudaHostAlloc(&eng_buf[0], kPrefillR * kEngramCols * kEngramRow + 64, cudaHostAllocDefault));
  CK(cudaHostAlloc(&eng_buf[1], kPrefillR * kEngramCols * kEngramRow + 64, cudaHostAllocDefault));
  std::atomic<uint64_t> eng_done[2] = {0, 0};
  uint64_t eng_seq = 0;

  cudaStream_t st;
  CK(cudaStreamCreate(&st));

  // Build CUDA Graphs for R = 1..kMaxR lazily (after 1 eager warmup per R so smem attrs are set!)
  std::unordered_map<int, cudaGraphExec_t> graphs;
  bool warmed[4*(kMaxR + 1)] = {};
  bool worker_hint=false;

  HotPlan hot;
  unsigned int worker_mode = 0, worker_tune=0;
  bool trace_moe=getenv("HYBRID5_MOE_TRACE")!=nullptr;
  auto emit_40_moe = [&](int R) {
    const size_t md_b = moe_down_bytes(R);
    const size_t mu_b = moe_up_bytes(R);
    const int transfer=(worker_tune>>28)&3;
    int reply_blocks=transfer && R>=5?std::min(32,1+R/2):1;
    // GB10 skip_shared autotuned per-R MoeCfg
    dsk::MoeCfg mc{};
    mc.up = 0;
    mc.down = (R == 2) ? 0 : (R <= 4) ? 2 : (R <= 6) ? 3 : 4;
    mc.pdl = true;
    if(worker_tune>>16) {
      mc.up=(worker_tune>>16)&1;
      int d=(worker_tune>>17)&7;
      if(d)mc.down=d-1;
      mc.up_grid=((worker_tune>>20)&255)*16;
    }
    for (int L = 0; L < kLayers; ++L) {
      int msl = 1 + (L % kMoeSlots);
      uint8_t* mrx_d = up.d_rx_base + slot_off(msl);
      if(worker_hint)
        read_hint<<<4,32,0,st>>>(reinterpret_cast<const ExpertHint*>(up.d_rx_base+hint_offset(msl)),
                            d_seq_base,L+1,(const volatile uint64_t*)(mrx_d+md_b),layers[L].moe);
      if(worker_mode) {
        const int blocks=worker_mode==2?std::min(8,1+(R-1)/4):1;
        k_wait_and_stage<<<blocks,512,0,st>>>(mrx_d,pf_device_input,md_b,d_seq_base,L+1);
      } else {
        k_wait_flag_off<<<1,32,0,st>>>((volatile uint64_t*)(mrx_d+md_b),d_seq_base,L+1);
      }

      if(trace_moe) profile_tick<<<1,1,0,st>>>(L*3);
      const uint8_t* yq = worker_mode?pf_device_input:mrx_d;
      const uint8_t* ys = yq + (size_t)R * kDim;
      const int32_t* ridx = reinterpret_cast<const int32_t*>(ys + (size_t)R * (kDim / 32));
      const float* rwts = reinterpret_cast<const float*>(ridx + (size_t)R * kTopK);
      if(hot.enabled) {
        uint8_t* h=up.d_rx_base+hot_offset(msl);
        hybrid_worker_moe(yq,ys,R,ridx,rwts,layers[L].moe,R<=8?moe_ws:moe_wide_ws,d_ymoe,st,
                          hot.map+L*kExperts,is_relay?2:1,(volatile uint64_t*)(h+hot_bytes(R)),
                          d_seq_base,L+1);
      } else if (R>=9)
        dsk::moe_rows(yq,ys,R,ridx,rwts,layers[L].moe,moe_wide_ws,d_ymoe,st,(worker_tune&65535)?worker_tune&65535:4);
      else
        dsk::moe(yq, ys, R, ridx, rwts, layers[L].moe, moe_ws, d_ymoe, mc, st);

      if(trace_moe) profile_tick<<<1,1,0,st>>>(L*3+1);
      uint8_t* mtx_d = up.d_tx_base + slot_off(msl);
      int n = R * kDim;
      const bool last_l = (L == kLayers - 1);
      if (is_relay) {
        uint8_t* crx_d = down.d_rx_base + slot_off(msl);
        if constexpr (kMoeUpBf16) {
          k_wait_sum_signal_relay<<<reply_blocks, 1024, 0, st>>>((volatile uint64_t*)(crx_d + mu_b),
                                                      (volatile uint64_t*)(mtx_d + mu_b), d_seq_base,
                                                      (uint64_t)(L + 1), d_ymoe, reinterpret_cast<const bf16*>(crx_d),
                                                      reinterpret_cast<bf16*>(mtx_d), n, last_l && reply_blocks==1, up.d_rx_base,
                                                      down.d_rx_base);
          // Every CTA waits on the same child flag. Block 0 cannot clear
          // the flag until all other CTAs have observed it. Use the stream
          // boundary, then publish the completion flag in the following op.
          if(last_l && reply_blocks>1)
            k_zero_rx_flags_spark<<<1,kMoeSlots*kMaxR,0,st>>>(up.d_rx_base,down.d_rx_base);
        } else {
          k_wait_flag_off<<<1, 32, 0, st>>>((volatile uint64_t*)(crx_d + mu_b), d_seq_base, (uint64_t)(L + 1));
          k_sum_relay_f32<<<(n + 255) / 256, 256, 0, st>>>(d_ymoe, reinterpret_cast<const float*>(crx_d),
                                                           reinterpret_cast<float*>(mtx_d), n);
          if (last_l) k_zero_rx_flags_spark<<<1, 2*kMaxR, 0, st>>>(up.d_rx_base, down.d_rx_base);
          k_signal_flag_off<<<1, 32, 0, st>>>((volatile uint64_t*)(mtx_d + mu_b), d_seq_base, (uint64_t)(L + 1));
        }
      } else {
        if constexpr (kMoeUpBf16) {
          k_copy_signal_leaf<<<reply_blocks, 1024, 0, st>>>((volatile uint64_t*)(mtx_d + mu_b), d_seq_base, (uint64_t)(L + 1),
                                                 d_ymoe, reinterpret_cast<bf16*>(mtx_d), n, last_l, up.d_rx_base);
        } else {
          k_copy_f32<<<(n + 255) / 256, 256, 0, st>>>(d_ymoe, reinterpret_cast<float*>(mtx_d), n);
          if (last_l) k_zero_rx_flags_spark<<<1, 2*kMaxR, 0, st>>>(up.d_rx_base, nullptr);
          k_signal_flag_off<<<1, 32, 0, st>>>((volatile uint64_t*)(mtx_d + mu_b), d_seq_base, (uint64_t)(L + 1));
        }
      }
      if(kMoeUpBf16 && reply_blocks>1)
        k_signal_flag_off<<<1,32,0,st>>>((volatile uint64_t*)(mtx_d+mu_b),d_seq_base,L+1);
      if(trace_moe) profile_tick<<<1,1,0,st>>>(L*3+2);
    }
  };

  // Dedicated zero-sleep busy-spin RDMA proxy thread for MoE layers (zero-copy relay forwarding!)
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> moe_base{0};
  std::atomic<int> moe_R{1};
  std::atomic<uint64_t> moe_done_base{0};
  std::thread proxy([&] {
    uint64_t cur_base = 0;
    int idle_spins = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      uint64_t b = moe_base.load(std::memory_order_acquire);
      if (b == cur_base) {
        if (++idle_spins > 2000000) usleep(50);
        else cpu_relax();
        continue;
      }
      idle_spins = 0;
      const int R = moe_R.load(std::memory_order_relaxed);
      const size_t md_b = moe_down_bytes(R);
      const size_t mu_b = moe_up_bytes(R);
      uint64_t fwd_seq = b, hint_seq=b;
      uint64_t up_seq = b;
      const uint64_t end_seq = b + kLayers;
      while (up_seq < end_seq) {
        if (is_relay && fwd_seq < end_seq && fwd_seq==up_seq) {
          uint64_t next = fwd_seq + 1;
          int msl = 1 + (int)((next - b - 1) % kMoeSlots);
          if(worker_hint && next!=hint_seq) {
            size_t off=hint_offset(msl);
            auto* msg=up.rx_base+off;
            await_pipe(msg+offsetof(ExpertHint,epoch),next^kHintTag);
            down.post_write_lkey(1,msg,sizeof(ExpertHint),down.fwd_mr->lkey,off-slot_off(1));
            hint_seq=next;
          }
          volatile uint64_t* rxf = (volatile uint64_t*)(up.rx_base + slot_off(msl) + md_b);
          if (*rxf >= next) {
            down.post_write_lkey(msl, up.rx_base + slot_off(msl), md_b + 8, down.fwd_mr->lkey);
            if(hot.enabled) {
              auto* h=up.rx_base+hot_offset(msl);
              size_t bytes=hot_payload(h+hot_bytes(R),R,next);
              // The leaf consumes the second half only. Keep its trailer
              // at the same address across every activation count.
              auto skip=hot_bytes(R)-bytes;
              down.post_write_lkey(1,h+skip,bytes+8,down.fwd_mr->lkey,hot_offset(msl)+skip-slot_off(1));
            }
            fwd_seq = next;
          }
        }
        {
          uint64_t next = up_seq + 1;
          int msl = 1 + (int)((next - b - 1) % kMoeSlots);
          volatile uint64_t* txf = (volatile uint64_t*)(up.tx_base + slot_off(msl) + mu_b);
          if (*txf >= next) {
            up.post_write(msl, up.tx_base + slot_off(msl), mu_b + 8);
            up_seq = next;
          }
        }
      }
      cur_base = b;
      moe_done_base.store(b, std::memory_order_release);
    }
  });

  // Dedicated async Engram thread: fetches NVMe + merges child + sends slot 0 IN PARALLEL WITH LAYER 0!
  std::atomic<uint64_t> eng_req_seq{0};
  std::atomic<uint64_t> eng_done_seq{0};
  int eng_req_R = 1;
  uint32_t eng_ids_shared[kMaxR * 48];
  std::thread engram_worker([&] {
    uint64_t cur = 0;
    int idle_spins = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      uint64_t s = eng_req_seq.load(std::memory_order_acquire);
      if (s == cur) {
        if (++idle_spins > 2000000) usleep(50);
        else cpu_relax();
        continue;
      }
      idle_spins = 0;
      const int R = eng_req_R;
      if(R<0) {
        const auto* cells=reinterpret_cast<const PipeRows*>(up.rx_base+slot_off(1)+kPipeEdge);
        const auto* ids=reinterpret_cast<const uint32_t*>(cells+1);
        if(!cells->valid(-R))DIE("bad Engram layout");
        ++eng_seq;
        engram::Request rq[2];
        for(int e=0;e<2;e++) {
          auto* out=up.tx_base+slot_off(1)+kPipeEdge+cells->begin(e,rank);
          rq[e]={e,ids,-R,out,&eng_done[e],eng_seq};
          estore.submit(rq[e]);
        }
        for(int e=0;e<2;e++) {
          engram::Store::wait(rq[e]);
          auto* base=up.tx_base+slot_off(1)+kPipeEdge;
          *(volatile uint64_t*)(base+cells->flag(e,rank))=s;
          __sync_synchronize();
          up.post_write_lkey(1,base+cells->begin(e,rank),cells->bytes(e,rank),
                             up.mr->lkey,kPipeEdge+cells->begin(e,rank));
          if(is_relay) {
            auto* child=down.rx_base+slot_off(1)+kPipeEdge;
            int peer=3-rank;
            await_pipe(child+cells->flag(e,peer),s);
            up.post_write_lkey(1,child+cells->begin(e,peer),cells->bytes(e,peer),
                               up.fwd_mr->lkey,kPipeEdge+cells->begin(e,peer));
          }
        }
        cur=s;
        eng_done_seq.store(s,std::memory_order_release);
        continue;
      }
      const size_t eu_b = engram_up_bytes(R);
      ++eng_seq;
      engram::Request rq0{0, eng_ids_shared, R, eng_buf[0], &eng_done[0], eng_seq};
      engram::Request rq1{1, eng_ids_shared, R, eng_buf[1], &eng_done[1], eng_seq};
      estore.submit(rq0);
      estore.submit(rq1);
      engram::Store::wait(rq0);
      engram::Store::wait(rq1);

      uint8_t* tx = up.tx_base;
      const size_t row_stride = 8 + 48 * kEngramRow;
      engram::CellMap cm[2];
      cm[0].build(estore.split(), 0, eng_ids_shared, R);
      cm[1].build(estore.split(), 1, eng_ids_shared, R);
      for (int r = 0; r < R; ++r) {
        uint64_t mask = 0;
        uint8_t* out_rows = tx + (size_t)r * row_stride + 8;
        for (int e = 0; e < 2; ++e) {
          for (int c = 0; c < kEngramCols; ++c) {
            int ci = r * kEngramCols + c;
            if (cm[e].owner[ci] == rank) {
              int gi = e * kEngramCols + c;
              mask |= (1ull << gi);
              memcpy(out_rows + gi * kEngramRow, eng_buf[e] + (size_t)cm[e].index[ci] * kEngramRow, kEngramRow);
            }
          }
        }
        memcpy(tx + (size_t)r * row_stride, &mask, 8);
      }
      if (is_relay) {
        uint8_t* crx = down.rx_base;
        volatile uint64_t* crxf = (volatile uint64_t*)(crx + eu_b);
        while (*crxf < s) {
          cpu_relax();
        }
        __sync_synchronize();
        for (int r = 0; r < R; ++r) {
          uint64_t mask = 0, cmask = 0;
          memcpy(&mask, tx + (size_t)r * row_stride, 8);
          memcpy(&cmask, crx + (size_t)r * row_stride, 8);
          uint8_t* out_rows = tx + (size_t)r * row_stride + 8;
          const uint8_t* crows = crx + (size_t)r * row_stride + 8;
          for (int gi = 0; gi < 48; ++gi) {
            if ((cmask >> gi) & 1ull) memcpy(out_rows + gi * kEngramRow, crows + gi * kEngramRow, kEngramRow);
          }
          mask |= cmask;
          memcpy(tx + (size_t)r * row_stride, &mask, 8);
        }
      }
      __sync_synchronize();
      *(volatile uint64_t*)(tx + eu_b) = s;
      up.post_write(0, tx, eu_b + 8);
      cur = s;
      eng_done_seq.store(s, std::memory_order_release);
    }
  });

  if (is_relay) {
    down.barrier();
    up.barrier();
  } else {
    up.barrier();
  }
  send_hot(hot,rank,up,down,is_relay,layers,st);
  CrossPipe cross_pipe;
  cross_pipe.init(rank,is_relay,gid_idx,up,down,st);
  if(cross_pipe.enabled) {
    k_zero_rx_flags_spark<<<1,2*kMaxR,0,st>>>(up.d_rx_base,is_relay?down.d_rx_base:nullptr);
    CK(cudaStreamSynchronize(st));
    if(is_relay)down.barrier();
    up.barrier();
  }
  fprintf(stderr, "[spark r%d] persistent v2 CUDA-graph RDMA daemon online (async Engram + zero-copy relay)!\n", rank);

  uint64_t seq = 0;
  uint64_t last_eng_s = 0;
  uint64_t resume_seq=0;
  int resume_rows=0, resume_layer=0;
  for (;;) {
    // ---- Phase 0: Step header (slot 0) -> kick async Engram + IMMEDIATELY start Layer 0! ----
    ++seq;
    uint8_t* rx = up.rx_base;
    volatile uint64_t* rxf = (volatile uint64_t*)(rx + kEngramDownBytes);
    int spins = 0;
    while (*rxf < seq) {
      if (++spins > 2000000) usleep(50);
      else cpu_relax();
    }
    __sync_synchronize();

    uint32_t hdr[4];
    memcpy(hdr, rx, 16);
    if (hdr[0] == kOpStop) {
      if (is_relay) {
        down.post_write_lkey(0, rx, kEngramDownBytes + 8, down.fwd_mr->lkey);
      }
      break;
    }
    const int R = (int)hdr[1];
    if (hdr[0] == kOpRing) {
      while (eng_done_seq.load(std::memory_order_acquire) != last_eng_s) cpu_relax();
      if (R<256 || R>kContext || R%2) DIE("bad ring length");
      auto* in = rx + slot_off(1);
      if (is_relay) {
        down.post_write_lkey(1,in,R*4,down.fwd_mr->lkey);
        down.post_write_lkey(0,rx,kEngramDownBytes+8,down.fwd_mr->lkey);
      }
      std::vector<int32_t> ids(R);
      memcpy(ids.data(),in,R*4);
      auto* out = up.tx_base + slot_off(1);
      hybrid_bridge_config(hdr[3]);
      size_t len = run7(rank,ids.data(),R,out,(hdr[2]&1)!=0,hdr[2]>>1);
      k_zero_rx_flags_spark<<<1, 2*kMaxR,0,st>>>(up.d_rx_base,is_relay?down.d_rx_base:nullptr);
      CK(cudaStreamSynchronize(st));
      if (is_relay) {
        *(volatile uint64_t*)(out+len)=seq;
        __sync_synchronize();
        up.post_write(1,out,len+8);
      }
      continue;
    }
    if (hdr[0] == kOpStep && (R<1 || R>kMaxR)) DIE("invalid target graph width %d",R);
#include "pipe_worker.inc"
    if (hdr[0] == kOpPrefill) {
      // ---- Batched Tensor-Core Prefill chunk (M <= kPrefillR) on slot 1 ----
      while (eng_done_seq.load(std::memory_order_acquire) != last_eng_s) cpu_relax();
      const int M = R;
      if (M < 1 || M > kPrefillR) DIE("invalid prefill length %d", M);
      const size_t eids_b = (size_t)M * 48 * 4;
      const size_t eu_b = engram_up_bytes(M);
      const size_t md_b = moe_down_bytes(M);
      const size_t mu_b = moe_up_bytes(M);

      if((hdr[3]&255)!=0) {
        // A resumed command must immediately follow the acknowledged prefix.
        // The prior packet flags refer to the exact same offsets and an older
        // epoch. Do not clear them here: new payloads may already be in flight.
        if(seq!=resume_seq || M!=resume_rows || int(hdr[3]&255)!=resume_layer)DIE("stale prefill prefix");
        if(is_relay)down.post_write_lkey(0,rx,kEngramDownBytes+8,down.fwd_mr->lkey);
      } else {
      std::vector<uint32_t> pf_buffer(M * 48);
      uint32_t* pf_ids=pf_buffer.data();
      memcpy(pf_ids, up.rx_base + slot_off(1), eids_b);

      if (is_relay) {
        *(volatile uint64_t*)(down.rx_base + slot_off(1) + eu_b) = 0;
        __sync_synchronize();
        down.post_write_lkey(1, up.rx_base + slot_off(1), eids_b, down.fwd_mr->lkey);
        down.post_write_lkey(0, rx, kEngramDownBytes + 8, down.fwd_mr->lkey);
      }

      // Fetch Engram for M rows
      ++eng_seq;
      engram::Request rq0{0, pf_ids, M, eng_buf[0], &eng_done[0], eng_seq};
      engram::Request rq1{1, pf_ids, M, eng_buf[1], &eng_done[1], eng_seq};
      estore.submit(rq0);
      estore.submit(rq1);
      engram::Store::wait(rq0);
      engram::Store::wait(rq1);

      uint8_t* tx1 = up.tx_base + slot_off(1);
      const size_t row_stride = 8 + 48 * kEngramRow;
      engram::CellMap cm[2];
      cm[0].build(estore.split(), 0, pf_ids, M);
      cm[1].build(estore.split(), 1, pf_ids, M);
      for (int r = 0; r < M; ++r) {
        uint64_t mask = 0;
        uint8_t* out_rows = tx1 + (size_t)r * row_stride + 8;
        for (int e = 0; e < 2; ++e) {
          for (int c = 0; c < kEngramCols; ++c) {
            int ci = r * kEngramCols + c;
            if (cm[e].owner[ci] == rank) {
              int gi = e * kEngramCols + c;
              mask |= (1ull << gi);
              memcpy(out_rows + gi * kEngramRow, eng_buf[e] + (size_t)cm[e].index[ci] * kEngramRow, kEngramRow);
            }
          }
        }
        memcpy(tx1 + (size_t)r * row_stride, &mask, 8);
      }
      if (is_relay) {
        uint8_t* crx1 = down.rx_base + slot_off(1);
        volatile uint64_t* crxf = (volatile uint64_t*)(crx1 + eu_b);
        while (*crxf < seq) cpu_relax();
        __sync_synchronize();
        for (int r = 0; r < M; ++r) {
          uint64_t mask = 0, cmask = 0;
          memcpy(&mask, tx1 + (size_t)r * row_stride, 8);
          memcpy(&cmask, crx1 + (size_t)r * row_stride, 8);
          uint8_t* out_rows = tx1 + (size_t)r * row_stride + 8;
          const uint8_t* crows = crx1 + (size_t)r * row_stride + 8;
          for (int gi = 0; gi < 48; ++gi) {
            if ((cmask >> gi) & 1ull) memcpy(out_rows + gi * kEngramRow, crows + gi * kEngramRow, kEngramRow);
          }
          mask |= cmask;
          memcpy(tx1 + (size_t)r * row_stride, &mask, 8);
        }
      }
      // Clear slot 1 MoE flags BEFORE releasing Engram barrier back to 5090!
      *(volatile uint64_t*)(up.rx_base + slot_off(1) + md_b) = 0;
      if (is_relay) *(volatile uint64_t*)(down.rx_base + slot_off(1) + mu_b) = 0;
      __sync_synchronize();
      *(volatile uint64_t*)(tx1 + eu_b) = seq;
      up.post_write(1, tx1, eu_b + 8);
      if(hdr[2]==1) continue;  // Engram only for the pipelined encoder
      }

      // Run 40 layers of grouped Tensor-Core MoE Prefill (dsk::moe_prefill, phases=29 -> skip shared!)
      // In kernels/prefill.cu carve(), shout is the last M x kDim bf16 buffer.
      // With phases=29 it is read but never written. Its offset changes with M.
      if (last_pf_rows != M) {
        size_t end = dsk::moe_prefill_workspace_bytes(M, kExperts);
        size_t bytes = (size_t)M * kDim * sizeof(bf16);
        if(M>1024) CK(cudaMemsetAsync(moe_pf_ws,0,hybrid_pf_bytes(M),st));
        else CK(cudaMemsetAsync(static_cast<uint8_t*>(moe_pf_ws) + end - bytes, 0, bytes, st));
        last_pf_rows = M;
      }
      if(M>1024)hybrid_pf_init(M,moe_pf_ws,st);
      double kernel_ms = 0;
      dsk::MoePCfg pcfg{};
      pcfg.phases = 29;  // 1(bucket) | 4(up) | 8(down) | 16(combine), skip 2(shared)
      uint8_t* mrx = up.rx_base + slot_off(1);
      uint8_t* mrx_d = up.d_rx_base + slot_off(1);
      uint8_t* mtx = up.tx_base + slot_off(1);
      uint8_t* mtx_d = up.d_tx_base + slot_off(1);
      uint8_t* crx = is_relay ? (down.rx_base + slot_off(1)) : nullptr;
      uint8_t* crx_d = is_relay ? (down.d_rx_base + slot_off(1)) : nullptr;
      const int n = M * kDim;
      // Optional early prefill ends at a layer boundary with the same
      // flag cleanup and acknowledgement as a full prefill. Only this pair
      // of tested binaries understands nonzero first/last on kOpPrefill.
      const int first=hdr[3]?int(hdr[3]&255):hdr[2]==2?kEncoder:0;
      const int end=hdr[3]?int(hdr[3]>>8):kLayers;
      if(hdr[3] && (hdr[2]!=0 || M<16 || M>1024 || first<0 || first>=end ||
           end>kLayers || (first?end!=kLayers || first>8:end>8))) DIE("invalid early span");
      resume_seq=end<kLayers?seq+end+1:0;
      resume_rows=M;
      resume_layer=end;
      for (int L=first; L<end; ++L) {
        const uint64_t want = ++seq;
        volatile uint64_t* rxf = (volatile uint64_t*)(mrx + md_b);
        while (*rxf < want) cpu_relax();
        __sync_synchronize();
        if (is_relay) {
          down.post_write_lkey(1, mrx, md_b + 8, down.fwd_mr->lkey);
        }
        auto kt = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(pf_device_input,mrx,md_b,cudaMemcpyHostToDevice,st));
        const uint8_t* yq=pf_device_input;
        const uint8_t* ys = yq + (size_t)M * kDim;
        const int32_t* ridx = reinterpret_cast<const int32_t*>(ys + (size_t)M * (kDim / 32));
        const float* rwts = reinterpret_cast<const float*>(ridx + (size_t)M * kTopK);
        if(M>1024) hybrid_pf_moe(yq,ys,M,ridx,rwts,layers[L].moe,moe_pf_ws,d_ymoe,st);
        else dsk::moe_prefill(yq, ys, M, ridx, rwts, kExperts, layers[L].moe, moe_pf_ws, d_ymoe, st, pcfg);
        if (is_relay) {
          volatile uint64_t* crxf = (volatile uint64_t*)(crx + mu_b);
          while (*crxf < want) cpu_relax();
          __sync_synchronize();
          if constexpr (kMoeUpBf16) {
            k_sum_relay_f32_bf16<<<(n + 255) / 256, 256, 0, st>>>(d_ymoe, reinterpret_cast<const bf16*>(crx_d),
                                                                  reinterpret_cast<bf16*>(mtx_d), n);
          } else {
            k_sum_relay_f32<<<(n + 255) / 256, 256, 0, st>>>(d_ymoe, reinterpret_cast<const float*>(crx_d),
                                                             reinterpret_cast<float*>(mtx_d), n);
          }
        } else {
          if constexpr (kMoeUpBf16) {
            k_copy_f32_to_bf16<<<(n + 255) / 256, 256, 0, st>>>(d_ymoe, reinterpret_cast<bf16*>(mtx_d), n);
          } else {
            k_copy_f32<<<(n + 255) / 256, 256, 0, st>>>(d_ymoe, reinterpret_cast<float*>(mtx_d), n);
          }
        }
        CK(cudaStreamSynchronize(st));
        kernel_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-kt).count();
        if (L == end - 1) {
          if (M >= 1024) fprintf(stderr,"[pf] M=%d worker incl. combine %.2f ms\n",M,kernel_ms);
          // Clear decode RX flags on slots 1..2 BEFORE sending L=39 up!
          k_zero_rx_flags_spark<<<1, 2*kMaxR, 0, st>>>(up.d_rx_base, is_relay ? down.d_rx_base : nullptr);
          CK(cudaStreamSynchronize(st));
        }
        *(volatile uint64_t*)(mtx + mu_b) = want;
        __sync_synchronize();
        up.post_write(1, mtx, mu_b + 8);
      }
      continue;
    }

    const size_t eu_b = engram_up_bytes(R);
    const size_t mu_b = moe_up_bytes(R);

    if (is_relay) {
      *(volatile uint64_t*)(down.rx_base + eu_b) = 0;
      __sync_synchronize();
      down.post_write_lkey(0, rx, kEngramDownBytes + 8, down.fwd_mr->lkey);
    }

    // Ensure previous step's engram_worker finished (already true since 5090 waited on Layer 1)
    while (eng_done_seq.load(std::memory_order_acquire) != last_eng_s) {
      cpu_relax();
    }
    memcpy(eng_ids_shared, rx + 16, (size_t)R * 48 * 4);
    eng_req_R = R;
    last_eng_s = seq;
    eng_req_seq.store(seq, std::memory_order_release);

    // Clear outgoing TX MoE flags for this R (safe: 5090 already received previous step L=39!)
    for (int msl = 1; msl <= kMoeSlots; ++msl) {
      *(volatile uint64_t*)(up.tx_base + slot_off(msl) + mu_b) = 0;
      // A fast next step can reach a worker before its host thread reads the
      // header. Never zero a valid inbound notification. Compare exact epochs.
    }
    __sync_synchronize();

    hot.enabled=bool(hdr[3]>>31);
    worker_hint=(hdr[3]>>30)&1;
    hdr[3]&=0x3fffffffu;
    if(hot.enabled && !hot.count)DIE("placement not provisioned");
    if(hdr[2]>2)DIE("invalid worker mode");
    if (hdr[2]!=worker_mode || hdr[3]!=worker_tune) {
      for(auto& g:graphs) CK(cudaGraphExecDestroy(g.second));
      graphs.clear();
      worker_mode=hdr[2];
      worker_tune=hdr[3];
      std::fill_n(warmed,4*(kMaxR+1),false);
    }
    // ---- Phases 1..40: IMMEDIATELY launch CUDA Graph for R rows in parallel with Engram! ----
    const uint64_t b = seq;
    seq += kLayers;
    CK(cudaMemcpyAsync(d_seq_base, &b, sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    moe_R.store(R, std::memory_order_relaxed);
    moe_base.store(b, std::memory_order_release);

    const int key=R+(int(hot.enabled)+2*int(worker_hint))*(kMaxR+1);
    if (auto it = graphs.find(key); it != graphs.end()) {
      CK(cudaGraphLaunch(it->second, st));
    } else if (!warmed[key]) {
      emit_40_moe(R);
      warmed[key] = true;
    } else {
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      emit_40_moe(R);
      CK(cudaStreamEndCapture(st, &g));
      cudaGraphExec_t exec;
      CK(cudaGraphInstantiate(&exec, g, 0));
      CK(cudaGraphDestroy(g));
      graphs[key] = exec;
      CK(cudaGraphLaunch(exec, st));
    }
    auto step_started=std::chrono::steady_clock::now();
    for(unsigned spins=0;moe_done_base.load(std::memory_order_acquire)!=b;spins++){
      if (!(spins & 65535) && std::chrono::steady_clock::now()-step_started>std::chrono::milliseconds(500)) {
        cudaError_t status=cudaStreamQuery(st);
        if(status!=cudaErrorNotReady && status!=cudaSuccess) CK(status);
        if(std::chrono::steady_clock::now()-step_started>std::chrono::seconds(10)) {
          for(int i=1;i<=2;i++)
            fprintf(stderr,"[stalled] rank %d slot %d in=%llu hot=%llu out=%llu child=%llu\n",rank,i,
              *(volatile unsigned long long*)(up.rx_base+slot_off(i)+moe_down_bytes(R)),
              *(volatile unsigned long long*)(up.rx_base+hot_offset(i)+hot_bytes(R)),
              *(volatile unsigned long long*)(up.tx_base+slot_off(i)+moe_up_bytes(R)),
              is_relay?*(volatile unsigned long long*)(down.rx_base+slot_off(i)+moe_up_bytes(R)):0ull);
          DIE("rank %d timed out waiting for a target graph, seq=%llu R=%d",rank,(unsigned long long)b,R);
        }
      }
      cpu_relax();
    }
    if(trace_moe) {
      uint64_t t[kLayers*3];
      CK(cudaMemcpyFromSymbol(t,profile_ticks,sizeof(t)));
      double moe=0,tail=0;
      for(int i=0;i<kLayers;i++){
        moe+=(t[i*3+1]-t[i*3])*1.e-6;
        tail+=(t[i*3+2]-t[i*3+1])*1.e-6;
      }
      fprintf(stderr,"[moe] %d %.4f %.4f %.4f\n",R,moe,tail,(t[3*kLayers-1]-t[0])*1.e-6);
    }
  }

  stop = true;
  proxy.join();
  engram_worker.join();
  if (is_relay) {
    up.barrier();
    down.barrier();
  } else {
    up.barrier();
  }
  fprintf(stderr, "[spark r%d] clean shutdown.\n", rank);
}
#endif  // HYBRID5_SPARK

#ifdef HYBRID5_COORD
// ---- RTX 5090 Persistent Speculative Coordinator ------------------------------------------------

struct CoordLayerW {
  const uint8_t *wqa, *sqa, *wkv, *skv, *wqb, *sqb, *woa, *soa, *wob, *sob;
  const bf16 *q_norm, *kv_norm, *attn_norm, *ffn_norm;
  const float* sink;
  const bf16 *c_wkv = nullptr, *c_wgate = nullptr, *c_norm = nullptr, *c_wk = nullptr, *c_knorm = nullptr;
  const uint8_t *ix_wqb = nullptr, *ix_sqb = nullptr;
  const bf16* ix_wproj = nullptr;
  const uint8_t* gate;
  const float* gate_bias;
  const float* vision_bias;
  const uint8_t *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;
  const float *hc_fn[2], *hc_base[2], *hc_scale[2];
  const uint8_t *e_wkv = nullptr, *e_skv = nullptr;
  float* e_w = nullptr;
};

#include "vision.hpp"
static_assert(kDim==h5vision::width);
struct Req {
  h5vision::Images images;
  std::vector<int32_t> prompt_ids;
  std::vector<int32_t> prediction_ids;
  int max_tokens = 256;
  bool spec = true;
  bool copy_spec = true;
  bool cache = true;
  float thresh = 0.32f;  // < 0: Cost-Ratio Optimal Gate; >= 0: fixed survival threshold
  float temperature = 0.0f;
  uint64_t seed = 0;
  int max_drafts = 7;
};

static void parse_int_array(const std::string& line, const std::string& key, std::vector<int32_t>& out,int limit=kVocab) {
  out.clear();
  std::string pat = "\"" + key + "\":[";
  auto p = line.find(pat);
  if (p == std::string::npos) return;
  auto p_end = line.find(']', p);
  if (p_end == std::string::npos) return;
  const char* s = line.c_str() + p + pat.size();
  const char* e = line.c_str() + p_end;
  while (s < e) {
    while (s < e && (*s == ' ' || *s == ',')) ++s;
    if (s >= e) break;
    char* nxt = nullptr;
    long v = strtol(s, &nxt, 10);
    if (nxt == s || v < 0 || v >= limit || nxt > e || out.size() >= kContext) {
      out.assign(1, -1);
      return;
    }
    out.push_back((int32_t)v);
    s = nxt;
  }
}

// Fast cursor-aware 4-gram/3-gram Copy & Prediction Drafter (handles repeated code blocks sequentially!)
#include "span_edits.hpp"
struct CopyDrafter {
  const std::vector<int32_t>* pred = nullptr;
  const std::vector<int32_t>* prompt = nullptr;
  std::unordered_map<uint64_t, std::vector<int>> pred4, pred3, prompt4;
  int pred_cursor = 0;
  int prompt_cursor = 0;
  std::unordered_map<uint64_t,int> recent;
  int indexed=0;
  std::unordered_map<uint64_t,std::vector<int>> generated;
  int last_end=0, last_begin=0;
  // Learn equal-length edits only within this request. These tokens remain
  // proposals and pass through the full model verifier just like raw copies.
  std::unordered_map<uint64_t,int32_t> edits;
  int anchor_src=-1, anchor_dst=-1;
  static uint64_t edit_key(const std::vector<int32_t>& v,int i) {
    return h4(v[i-3],v[i-2],v[i-1],v[i]);
  }
  bool reuse_generated=!getenv("HYBRID5_NO_HISTORY_COPY");

  static inline uint64_t h3(int32_t a, int32_t b, int32_t c) {
    return ((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ull) ^
           ((uint64_t)(uint32_t)c * 0x94D049BB133111EBull);
  }
  static inline uint64_t h4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return h3(a, b, c) ^ ((uint64_t)(uint32_t)d * 0xD1B54A32D192ED03ull);
  }

  void build(const std::vector<int32_t>& prompt_ids, const std::vector<int32_t>& pred_ids) {
    prompt = &prompt_ids;
    pred = &pred_ids;
    pred_cursor = 0;
    prompt_cursor = 0;
    recent.clear();
    generated.clear();
    last_end=last_begin=0;
    edits.clear();
    anchor_src=anchor_dst=-1;
    indexed=std::max(8,(int)prompt_ids.size()+1);
    pred4.clear();
    pred3.clear();
    prompt4.clear();
    if (pred_ids.size() >= 4) {
      pred4.reserve(pred_ids.size());
      pred3.reserve(pred_ids.size());
      for (int i = 0; i + 3 < (int)pred_ids.size(); ++i) {
        pred4[h4(pred_ids[i], pred_ids[i + 1], pred_ids[i + 2], pred_ids[i + 3])].push_back(i + 4);
      }
      for (int i = 0; i + 2 < (int)pred_ids.size(); ++i) {
        pred3[h3(pred_ids[i], pred_ids[i + 1], pred_ids[i + 2])].push_back(i + 3);
      }
    }
    if (prompt_ids.size() >= 8) {
      prompt4.reserve(prompt_ids.size());
      for (int i = 0; i + 3 < (int)prompt_ids.size(); ++i) {
        prompt4[h4(prompt_ids[i], prompt_ids[i + 1], prompt_ids[i + 2], prompt_ids[i + 3])].push_back(i + 4);
      }
    }
  }

  // Match the longest exact suffix within this request. Only positions
  // in this request are indexed. Time is bounded even for repetitive
  // million-token documents. Prefer continuations supported by the model.
  int suffix(const std::vector<int32_t>& hist,int32_t bonus,int minimum,int cap,
             const int32_t* draft,const float* survival,int avail,int32_t* result) {
    int n=hist.size();
    if(n<minimum || n<4 || cap<3)return 0;
    while(indexed+3<=n){
      int p=indexed++;
      generated[edit_key(hist,p-1)].push_back(p);
    }
    uint64_t key=h4(hist[n-3],hist[n-2],hist[n-1],bonus);
    int chosen=-1,best=0,depth=0;
    auto search=[&](const auto& table,int end) {
      auto it=table.find(key);
      if(it==table.end())return;
      int checked=0;
      for(auto pos=it->second.rbegin();pos!=it->second.rend() && checked<48;pos++,checked++) {
        int p=*pos;
        if(p+3>end || p<minimum || hist[p-1]!=bonus)continue;
        int d=1;
        while(d<p && d<=n && d<96 && hist[p-d-1]==hist[n-d])d++;
        if(d<minimum || d<4)continue;
        int common=0;
        while(common<avail && p+common<end && hist[p+common]==draft[common])common++;
        if(common==0 && avail && survival[0]>.55f && d<16)continue;
        if(common<2 && common<avail && survival[common]>.72f && d<12)continue;
        int score=d*2+common*3+int(last_end && last_begin+n+1-last_end==p)*8;
        if(score>best){chosen=p;best=score;depth=d;}
      }
    };
    search(generated,n);
    search(prompt4,prompt->size());
    if(chosen<0)return 0;
    int end=chosen<int(prompt->size())?int(prompt->size()):n;
    int k=std::min(cap,end-chosen);
    if(depth<8)k=std::min(k,5);
    else if(depth<16)k=std::min(k,7);
    else if(depth<32)k=std::min(k,15);
    else if(depth<64)k=std::min(k,31);
    if(k<3)return 0;
    std::copy_n(hist.begin()+chosen,k,result);
    last_end=n+1;
    last_begin=chosen;
    return k;
  }

  // Propose up to max_k copy draft tokens matching the tail of (hist + bonus_tok)
  int propose(const std::vector<int32_t>& hist, int32_t bonus_tok, int max_k, int32_t* out_toks) {
    const int n = (int)hist.size();
    if (n < 3 || max_k <= 0) return 0;
    const int32_t t1 = hist[n - 3], t2 = hist[n - 2], t3 = hist[n - 1], t4 = bonus_tok;

    auto match_in = [&](const std::vector<int32_t>& src, const std::unordered_map<uint64_t, std::vector<int>>& tab,
                        uint64_t key, int& cursor, bool verify4) -> int {
      auto it = tab.find(key);
      if (it == tab.end()) return 0;
      const auto& pos_list = it->second;
      int chosen = -1;
      for (int p : pos_list) {
        if (p < cursor) continue;
        if (verify4) {
          if (src[p - 4] != t1 || src[p - 3] != t2 || src[p - 2] != t3 || src[p - 1] != t4) continue;
        } else {
          if (src[p - 3] != t2 || src[p - 2] != t3 || src[p - 1] != t4) continue;
        }
        chosen = p;
        break;
      }
      if (chosen < 0) {
        // Fallback: latest occurrence before cursor (e.g. wrap or non-monotonic reference)
        for (int idx = (int)pos_list.size() - 1; idx >= 0; --idx) {
          int p = pos_list[idx];
          if (verify4) {
            if (src[p - 4] != t1 || src[p - 3] != t2 || src[p - 2] != t3 || src[p - 1] != t4) continue;
          } else {
            if (src[p - 3] != t2 || src[p - 2] != t3 || src[p - 1] != t4) continue;
          }
          chosen = p;
          break;
        }
      }
      if (chosen < 0 || chosen >= (int)src.size()) return 0;
      int cnt = std::min(max_k, (int)src.size() - chosen);
      for (int j = 0; j < cnt; ++j) out_toks[j] = src[chosen + j];
      if (&src==pred) {
        int span=chosen-anchor_src;
        if(anchor_src>=3 && span==n+1-anchor_dst && span>=5 && span<=96) {
          // A four-token re-sync bounds a previously verified edit.
          for(int j=0;j<span-4;j++) {
            int at=anchor_src+j;
            if(src[at]!=hist[anchor_dst+j]) edits[edit_key(src,at)]=hist[anchor_dst+j];
          }
        }
        anchor_src=chosen;
        anchor_dst=n+1;
        if(!edits.empty()) for(int j=0;j<cnt;j++) {
          auto correction=edits.find(edit_key(src,chosen+j));
          if(correction!=edits.end()) out_toks[j]=correction->second;
        }
      }
      cursor = chosen + 1;
      return cnt;
    };

    if (pred && !pred->empty()) {
      if (int k = match_in(*pred, pred4, h4(t1, t2, t3, t4), pred_cursor, true); k >= 3) return k;
      if (int k = match_in(*pred, pred3, h3(t2, t3, t4), pred_cursor, false); k >= 3) return k;
    }
    if (prompt && !prompt4.empty()) {
      if (int k = match_in(*prompt, prompt4, h4(t1, t2, t3, t4), prompt_cursor, true); k >= 4) return std::min(7,k);
    }
    // Latest generated 8-gram. Verify equality before proposing a short
    // continuation, then run the same target verifier as all other drafts.
    if(reuse_generated && pred->empty() && n>=10) {
      while(indexed+3<=n) {
        int p=indexed++;
        recent[h4(hist[p-4],hist[p-3],hist[p-2],hist[p-1])]=p;
      }
      auto it=recent.find(h4(t1,t2,t3,t4));
      if(it!=recent.end()) {
        int p=it->second;
        if(std::equal(hist.begin()+p-8,hist.begin()+p-1,hist.end()-7) && hist[p-1]==bonus_tok) {
          int k=std::min(7,std::min(max_k,n-p));
          std::copy_n(hist.begin()+p,k,out_toks);
          return k;
        }
      }
    }
    return 0;
  }
};

// Minimal JSON line parser for our local OpenAI bridge (no external JSON lib needed)
static bool parse_req_line(const std::string& line, Req& req) {
  auto find_num = [&](const std::string& key, double def) -> double {
    std::string pat = "\"" + key + "\":";
    auto p = line.find(pat);
    if (p == std::string::npos) return def;
    return atof(line.c_str() + p + pat.size());
  };
  const bool vision_request=line.find("\"image_spans\"")!=std::string::npos;
  parse_int_array(line, vision_request?"vision_prompt_ids":"prompt_ids", req.prompt_ids);
  parse_int_array(line, "prediction_ids", req.prediction_ids);
  if(vision_request){
    std::vector<int32_t> layout;
    parse_int_array(line,"image_spans",layout,kContext);
    if(layout.empty() || !req.images.init(req.prompt_ids,layout))return false;
  }
  req.max_tokens = (int)find_num("max_tokens", 256);
  req.thresh = (float)find_num("thresh", 0.32);
  req.temperature = (float)find_num("temperature", 0.0);
  auto where = line.find("\"seed\":");
  if (where!=std::string::npos) req.seed = strtoull(line.c_str() + where + 7,nullptr,10);
  if (req.temperature>0 && (req.temperature<1e-5f || req.temperature>100.0f || find_num("top_p",1.0)!=1.0)) return false;
  req.max_drafts = std::clamp((int)find_num("max_drafts", 7), 0, 7);
  req.spec = (line.find("\"spec\":false") == std::string::npos);
  req.cache = (line.find("\"cache\":false") == std::string::npos);
  req.copy_spec = (line.find("\"copy_spec\":false") == std::string::npos);
  return !req.prompt_ids.empty() && req.prompt_ids[0]>=0 &&
         (req.prediction_ids.empty() || req.prediction_ids[0]>=0) &&
         std::isfinite(req.thresh) && std::isfinite(req.temperature) && req.temperature>=0 &&
         req.max_tokens>=1 && req.prompt_ids.size() + kDraftR < kContext;
}

#include <poll.h>
#include <deque>
#include "batch.hpp"
#include "packed64.inc"
#include "route.hpp"
#include "speculate.hpp"
#include "hot.hpp"
#include "lookahead.hpp"
#include "cross.hpp"

static void run_coord_daemon(const std::string& wdir, int listen_port) {
  setenv("DSGB10_DRAFT_MAX", "7", 0);  // Enable up to 7-token speculative drafts (matches kMaxR=8!)
  const int max_ctx = kContext;
  dsw::WeightFile wf(wdir + "/coord_5090.dsw", 0, 1);
  const bool host_table=!getenv("HYBRID5_DEVICE_EMBED");
  auto ls = wf.load({.threads = 4, .select = [host_table](const auto& t){
    const auto& n=t.name;
    if(n=="head.weight" || (host_table && n=="embed.weight"))return false;
    if(n.starts_with("mtp."))return n.ends_with("hc_attn_fn") || n.ends_with("hc_ffn_fn") || n.ends_with("ffn.gate.weight");
    return true;
  }});
  fprintf(stderr, "[5090] loaded %.2f GiB coord_5090.dsw in %.2f s\n", ls.bytes / double(1ull << 30), ls.seconds);

  engram::HashMap emap = engram::HashMap::load(wdir + "/engram_hashmap.bin");

  cudaStream_t st;
  CK(cudaStreamCreate(&st));

  // The exact input embedding needs only one 10 KiB lookup per target token.
  // Map a pinned table instead of reserving 1.23 GiB of VRAM for rare lookups.
  const bf16* d_embed;
  if(host_table) {
    auto* t=wf.find("embed.weight");
    if(!t || t->bytes!=(size_t)kVocab*kDim*2) DIE("invalid input embedding");
    bf16 *host=nullptr,*device=nullptr;
    CK(cudaHostAlloc(&host,t->bytes,cudaHostAllocMapped));
    std::ifstream f(wdir+"/coord_5090.dsw",std::ios::binary);
    f.seekg(t->file_offset);
    if(!f.read(reinterpret_cast<char*>(host),t->bytes)) DIE("input embedding read failed");
    CK(cudaHostGetDevicePointer(&device,host,0));
    d_embed=device;
  } else d_embed=(const bf16*)wf["embed.weight"].data;
  const bf16* d_norm_w = (const bf16*)wf["norm.weight"].data;
  auto head_source=std::make_unique<dsw::WeightFile>(wdir+"/coord_5090.dsw",0,1);
  head_source->load({.threads=4,.select=[](const auto& t){return t.name=="head.weight";}});
  const uint8_t* d_head = (const uint8_t*)(*head_source)["head.weight"].data;

  std::vector<CoordLayerW> lw(kLayers);
  for (int L = 0; L < kLayers; ++L) {
    auto& w = lw[L];
    std::string p = "layers." + std::to_string(L) + ".";
    w.wqa = (const uint8_t*)wf[p + "attn.wq_a.weight"].data;
    w.sqa = (const uint8_t*)wf[p + "attn.wq_a.scale"].data;
    w.wkv = (const uint8_t*)wf[p + "attn.wkv.weight"].data;
    w.skv = (const uint8_t*)wf[p + "attn.wkv.scale"].data;
    w.wqb = (const uint8_t*)wf[p + "attn.wq_b.weight"].data;
    w.sqb = (const uint8_t*)wf[p + "attn.wq_b.scale"].data;
    w.woa = (const uint8_t*)wf[p + "attn.wo_a.weight"].data;
    w.soa = (const uint8_t*)wf[p + "attn.wo_a.scale"].data;
    w.wob = (const uint8_t*)wf[p + "attn.wo_b.weight"].data;
    w.sob = (const uint8_t*)wf[p + "attn.wo_b.scale"].data;
    w.q_norm = (const bf16*)wf[p + "attn.q_norm.weight"].data;
    w.kv_norm = (const bf16*)wf[p + "attn.kv_norm.weight"].data;
    w.attn_norm = (const bf16*)wf[p + "attn_norm.weight"].data;
    w.ffn_norm = (const bf16*)wf[p + "ffn_norm.weight"].data;
    w.sink = (const float*)wf[p + "attn.attn_sink"].data;
    if (model::kv_src(L)) {
      w.c_wkv = (const bf16*)wf[p + "attn.compressor.wkv.weight"].data;
      if (model::ratio_of(L) > 1) w.c_wgate = (const bf16*)wf[p + "attn.compressor.wgate.weight"].data;
      w.c_norm = (const bf16*)wf[p + "attn.compressor.norm.weight"].data;
      w.c_wk = (const bf16*)wf[p + "attn.indexer.wk.weight"].data;
      w.c_knorm = (const bf16*)wf[p + "attn.indexer.k_norm.weight"].data;
    }
    if (model::idx_src(L)) {
      w.ix_wqb = (const uint8_t*)wf[p + "attn.indexer.wq_b.weight"].data;
      w.ix_sqb = (const uint8_t*)wf[p + "attn.indexer.wq_b.scale"].data;
      w.ix_wproj = (const bf16*)wf[p + "attn.indexer.weights_proj.weight"].data;
    }
    w.gate = (const uint8_t*)wf[p + "ffn.gate.weight"].data;
    w.gate_bias = (const float*)wf[p + "ffn.gate.bias"].data;
    const auto* vl=wf.find(p + "ffn.gate.bias_vl");
    w.vision_bias=vl && vl->bytes==kExperts*sizeof(float)?(const float*)vl->data:nullptr;
    w.sh_w1 = (const uint8_t*)wf[p + "ffn.shared_experts.w1.weight"].data;
    w.sh_s1 = (const uint8_t*)wf[p + "ffn.shared_experts.w1.scale"].data;
    w.sh_w3 = (const uint8_t*)wf[p + "ffn.shared_experts.w3.weight"].data;
    w.sh_s3 = (const uint8_t*)wf[p + "ffn.shared_experts.w3.scale"].data;
    w.sh_w2 = (const uint8_t*)wf[p + "ffn.shared_experts.w2.weight"].data;
    w.sh_s2 = (const uint8_t*)wf[p + "ffn.shared_experts.w2.scale"].data;
    w.hc_fn[0] = (const float*)wf[p + "hc_attn_fn"].data;
    w.hc_base[0] = (const float*)wf[p + "hc_attn_base"].data;
    w.hc_scale[0] = (const float*)wf[p + "hc_attn_scale"].data;
    w.hc_fn[1] = (const float*)wf[p + "hc_ffn_fn"].data;
    w.hc_base[1] = (const float*)wf[p + "hc_ffn_base"].data;
    w.hc_scale[1] = (const float*)wf[p + "hc_ffn_scale"].data;
    if (model::engram_layer(L)) {
      const auto& ew_t = wf[p + "engram.wkv.weight"];
      uint8_t* ew_raw = (uint8_t*)ew_t.data;
      if (ew_t.layout == dsw::Layout::Natural) {
        uint8_t* ew_tiled = nullptr;
        CK(cudaMalloc(&ew_tiled, (size_t)kFullEngramN * kEngramK));
        dsk::tile_fp8(ew_raw, ew_tiled, kFullEngramN, kEngramK, st);
        w.e_wkv = ew_tiled;
      } else {
        w.e_wkv = ew_raw;
      }
      w.e_skv = (const uint8_t*)wf[p + "engram.wkv.scale"].data;
      const bf16* qw = (const bf16*)wf[p + "engram.q_weight"].data;
      const bf16* kw = (const bf16*)wf[p + "engram.k_weight"].data;
      CK(cudaMalloc(&w.e_w, (size_t)kHc * kDim * sizeof(float)));
      k_mul_bf16_f32<<<(kHc * kDim + 255) / 256, 256, 0, st>>>(qw, kw, w.e_w, kHc * kDim);
    }
  }

  float2 *rope_plain, *rope_yarn;
  CK(cudaMalloc(&rope_plain, (size_t)(max_ctx+8) * 32 * sizeof(float2)));
  CK(cudaMalloc(&rope_yarn, (size_t)max_ctx * 32 * sizeof(float2)));
  attn::rope_table_build(rope_plain, max_ctx+8, false, st);
  attn::rope_table_build(rope_yarn, max_ctx, true, st);
  CK(cudaStreamSynchronize(st));

  // Build lossless bf16x coded LM Head + FP8 Certified Head + Cauchy-Schwarz bounds B[129280]!
  size_t head_coded_bytes = 0;
  int head_raw_tiles = 0;
  uint8_t* d_head_coded = dsk::bf16x_encode(d_head, kVocab, kDim, &head_coded_bytes, &head_raw_tiles, st);
  if (uint64_t bad = dsk::bf16x_check(d_head_coded, d_head, kVocab, kDim, st))
    DIE("bf16x_check failed: %llu", (unsigned long long)bad);

  uint8_t *d_head8 = nullptr, *d_head8s = nullptr;
  CK(cudaMalloc(&d_head8, (size_t)kVocab * kDim));
  CK(cudaMalloc(&d_head8s, (size_t)kVocab * kDim / 1024));
  double* d_bacc = nullptr;
  CK(cudaMalloc(&d_bacc, (size_t)3 * kVocab * sizeof(double)));
  CK(cudaMemsetAsync(d_bacc, 0, (size_t)3 * kVocab * sizeof(double), st));
  const size_t hq_b = (size_t)dspark::kVocabRank * kDim * 2;
  const size_t h8_b = (size_t)dspark::kVocabRank * kDim;
  const size_t h8s_b = (size_t)dspark::kVocabRank * kDim / 1024;
  for (int r = 0; r < 4; ++r) {
    dspark::head_fp8(d_head + r * hq_b, d_head8 + r * h8_b, d_head8s + r * h8s_b, st);
    dspark::head_fp8_bound(d_head + r * hq_b, d_head8 + r * h8_b, d_head8s + r * h8s_b,
                           d_bacc + (size_t)r * 3 * dspark::kVocabRank, st);
  }
  CK(cudaStreamSynchronize(st));
  head_source.reset(); // BF16x checked losslessly, coarse FP8 and error bounds ready.
  std::vector<double> h_bacc((size_t)3 * kVocab);
  CK(cudaMemcpy(h_bacc.data(), d_bacc, h_bacc.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaFree(d_bacc));
  std::vector<float> h_B(kVocab);
  for (int v = 0; v < kVocab; ++v) {
    const double b =
        1.001 * (std::sqrt(h_bacc[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h_bacc[3 * v + 1]) + std::sqrt(h_bacc[3 * v + 2])));
    h_B[v] = std::nextafter((float)b, INFINITY);
  }
  float* d_cert_B = nullptr;
  float* d_cert_clog = nullptr;
  uint8_t* d_cert_mask = nullptr;
  bf16* d_hfin = nullptr;
  CK(cudaMalloc(&d_cert_B, (size_t)kVocab * sizeof(float)));
  CK(cudaMemcpy(d_cert_B, h_B.data(), (size_t)kVocab * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_cert_clog, (size_t)kMaxR * kVocab * sizeof(float)));
  CK(cudaMalloc(&d_cert_mask, kVocab / 16));
  CK(cudaMalloc(&d_hfin, (size_t)kMaxR * kDim * 2));
  fprintf(stderr, "[5090] Certified Head + bf16x coded LM Head ready (%.2f GiB, raw_tiles=%d, 100%% lossless)\n",
          head_coded_bytes / double(1ull << 30), head_raw_tiles);

  // Initialize local 5090 DSpark 14B Drafter (reusing d_head8 -> ZERO redundant FP8 quantization!)
  LocalDspark5090 dspark_local;
  dspark_local.init(wdir, wf, rope_plain, d_head8, d_head8s,U(d_embed));

  // KV Cache in 5090 VRAM
  constexpr int live_windows=std::max(kMainRing,kBatchWindow*kBatchSize);
  std::vector<attn::Window> wins(kLayers);
  for (int L = 0; L < kLayers; ++L) {
    wins[L].mask = kMainRing - 1;
    CK(cudaMalloc(&wins[L].kv, (size_t)live_windows * kHead));
    CK(cudaMalloc(&wins[L].sc, (size_t)live_windows * (kHead / 32)));
  }
  attn::Compressed ckv[4];
  attn::IndexKeys ik[4];
  attn::CompressorCarry carry[4];
  for (int k = 0; k < 4; ++k) {
    int cap = max_ctx / (k < 3 ? 2 : 1) + 64;
    ckv[k].cap = cap;
    ik[k].cap = cap;
    CK(cudaMalloc(&ckv[k].kv, (size_t)cap * 256));
    CK(cudaMalloc(&ckv[k].sc, (size_t)cap * 32));
    CK(cudaMalloc(&ik[k].k, (size_t)cap * 64));
    CK(cudaMalloc(&ik[k].sc, (size_t)cap * 4));
    CK(cudaMalloc(&carry[k].kv, kBatchSize * 16 * kHead * sizeof(float)));
    CK(cudaMalloc(&carry[k].score, kBatchSize * 16 * kHead * sizeof(float)));
  }

  // Activations & scratch sized for kPrefillR (reused seamlessly for Decode R=1..8 and Prefill M=1..64!)
  bf16 *d_x, *d_mid, *d_y, *d_yraw, *d_sub, *d_qa, *d_qr, *d_kvx, *d_q, *d_qg, *d_iqpre, *d_o, *d_og;
  bf16 *d_sh1, *d_sh3, *d_sh_mid, *d_sh_out, *d_ekv, *d_main_hidden, *d_pf_main_hidden;
  uint8_t *d_yq, *d_ys, *d_qq, *d_qs, *d_oq, *d_os, *d_shq, *d_shs, *d_exq, *d_exs, *d_pf_exq[2], *d_pf_exs[2];
  float *d_pm[2], *d_apre, *d_apost, *d_acomb, *d_fpost, *d_fcomb, *d_hc_chunks, *d_hc_part;
  float *d_ckvf, *d_cscf, *d_wproj, *d_gl, *d_rwts, *d_logits, *d_po, *d_pml, *d_out_vals;
  int32_t *d_toks, *d_pos, *d_ridx, *d_topk[8], *d_pool, *d_out_ids;
  uint16_t *d_keys, *d_bkeys, *d_topkey[8], *d_poolkey;
  uint32_t* d_dense_scratch;
  uint64_t* d_seq_base;

  const int kMaxSplits = 32;
  int kstride = std::max(max_ctx, kPoolBlocks * 8);
  kstride = (kstride + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;

  CK(cudaMalloc(&d_x, (size_t)kPrefillR * kHcDim * 2));
  CK(cudaMalloc(&d_mid, (size_t)kPrefillR * kHcDim * 2));
  CK(cudaMalloc(&d_y, (size_t)kPrefillR * kDim * 2));
  CK(cudaMalloc(&d_yraw, (size_t)kPrefillR * kDim * 2));
  CK(cudaMalloc(&d_sub, (size_t)kPrefillR * kDim * 2));
  CK(cudaMalloc(&d_qa, (size_t)kPrefillR * kQLora * 2));
  CK(cudaMalloc(&d_qr, (size_t)kPrefillR * kQLora * 2));
  CK(cudaMalloc(&d_kvx, (size_t)kPrefillR * kHead * 2));
  CK(cudaMalloc(&d_q, (size_t)kPrefillR * kFullQ * 2));
  CK(cudaMalloc(&d_qg, (size_t)kMaxR * kFullQ * 2));
  CK(cudaMalloc(&d_iqpre, (size_t)kPrefillR * kIdxQ * 2));
  CK(cudaMalloc(&d_o, (size_t)kPrefillR * kFullQ * 2));
  CK(cudaMalloc(&d_og, (size_t)kMaxR * kFullQ * 2));
  CK(cudaMalloc(&d_sh1, (size_t)kMaxR * kFullInter * 2));
  CK(cudaMalloc(&d_sh3, (size_t)kMaxR * kFullInter * 2));
  CK(cudaMalloc(&d_sh_mid, (size_t)kMaxR * kFullInter * 2));
  CK(cudaMalloc(&d_sh_out, (size_t)kPrefillR * kDim * 2));
  CK(cudaMalloc(&d_ekv, (size_t)kPrefillR * kFullEngramN * 2));
  CK(cudaMalloc(&d_main_hidden, (size_t)kMaxR * dspark::kMainK * 2));
  CK(cudaMalloc(&d_pf_main_hidden, (size_t)kPrefillR * dspark::kMainK * 2));
  CK(cudaMalloc(&d_yq, (size_t)kPrefillR * kDim));
  CK(cudaMalloc(&d_ys, (size_t)kPrefillR * (kDim / 32)));
  CK(cudaMalloc(&d_qq, (size_t)kPrefillR * kQLora));
  CK(cudaMalloc(&d_qs, (size_t)kPrefillR * (kQLora / 32)));
  CK(cudaMalloc(&d_oq, (size_t)kPrefillR * kFullO));
  CK(cudaMalloc(&d_os, (size_t)kPrefillR * (kFullO / 32)));
  CK(cudaMalloc(&d_shq, (size_t)kPrefillR * kFullInter));
  CK(cudaMalloc(&d_shs, (size_t)kPrefillR * (kFullInter / 32)));
  CK(cudaMalloc(&d_exq, (size_t)kMaxR * kEngramK));
  CK(cudaMalloc(&d_exs, (size_t)kMaxR * (kEngramK / 32)));
  for (int e = 0; e < 2; ++e) {
    CK(cudaMalloc(&d_pf_exq[e], (size_t)kPrefillR * kEngramK));
    CK(cudaMalloc(&d_pf_exs[e], (size_t)kPrefillR * (kEngramK / 32)));
  }
  CK(cudaMalloc(&d_pm[0], (size_t)kPrefillR * kHc * 4));
  CK(cudaMalloc(&d_pm[1], (size_t)kPrefillR * kHc * 4));
  CK(cudaMalloc(&d_apre, (size_t)kPrefillR * kHc * 4));
  CK(cudaMalloc(&d_apost, (size_t)kPrefillR * kHc * 4));
  CK(cudaMalloc(&d_acomb, (size_t)kPrefillR * kHc * kHc * 4));
  CK(cudaMalloc(&d_fpost, (size_t)kPrefillR * kHc * 4));
  CK(cudaMalloc(&d_fcomb, (size_t)kPrefillR * kHc * kHc * 4));
  CK(cudaMalloc(&d_hc_chunks, (size_t)attn::hc_chunks(0, kHcDim) * kPrefillR * 25 * 4));
  CK(cudaMalloc(&d_hc_part, (size_t)kPrefillR * 25 * 4));
  CK(cudaMalloc(&d_ckvf, (size_t)kPrefillR * kHead * 4));
  CK(cudaMalloc(&d_cscf, (size_t)kPrefillR * kHead * 4));
  CK(cudaMalloc(&d_wproj, (size_t)kPrefillR * kIdxHeads * 4));
  CK(cudaMalloc(&d_gl, (size_t)kPrefillR * kExperts * 4));
  CK(cudaMalloc(&d_rwts, (size_t)kPrefillR * kTopK * 4));
  CK(cudaMalloc(&d_logits, (size_t)kMaxR * kVocab * 4));
  CK(cudaMalloc(&d_po, (size_t)4 * kMaxR * kMaxSplits * 16 * kHead * 4));
  CK(cudaMalloc(&d_pml, (size_t)4 * kMaxR * kMaxSplits * 16 * 2 * 4));
  int* d_slots;
  CK(cudaMalloc(&d_slots, (size_t)kPrefillR * 4));
  CK(cudaMalloc(&d_toks, (size_t)kPrefillR * 4));
  CK(cudaMalloc(&d_pos, (size_t)kPrefillR * 4));
  CK(cudaMalloc(&d_ridx, (size_t)kPrefillR * kTopK * 4));
  constexpr int kIdxBatch = 128;
  attn::IndexQ pf_iq{};
  int* pf_counters = nullptr;
  CK(cudaMalloc(&pf_iq.q, (size_t)kPrefillR * kIdxHeads * 64));
  CK(cudaMalloc(&pf_iq.sc, (size_t)kPrefillR * kIdxHeads * sizeof(uint32_t)));
  CK(cudaMalloc(&pf_iq.w, (size_t)kPrefillR * kIdxHeads * sizeof(float)));
  CK(cudaMalloc(&pf_counters, kPrefillR * sizeof(int)));
  CK(cudaMemset(pf_counters, 0, kPrefillR * sizeof(int)));
  CK(cudaMalloc(&d_keys, std::max((size_t)kIdxBatch * kstride, (size_t)kPrefillR * kPoolBlocks * 8) * 2));
  CK(cudaMalloc(&d_bkeys, (size_t)kIdxBatch * (kstride / 8) * 2));
  for (int i = 0; i < 8; ++i) {
    CK(cudaMalloc(&d_topk[i], (size_t)kPrefillR * kIdxTopk * 4));
    CK(cudaMalloc(&d_topkey[i], (size_t)kPrefillR * kIdxTopk * 2));
  }
  CK(cudaMalloc(&d_pool, (size_t)kPrefillR * kPoolBlocks * 4));
  CK(cudaMalloc(&d_poolkey, (size_t)kPrefillR * kPoolBlocks * 2));
  CK(cudaMalloc(&d_dense_scratch, attn::index_dense_scratch()));
  CK(cudaMemset(d_dense_scratch, 0, attn::index_dense_scratch()));
  CK(cudaMalloc(&d_out_ids, (size_t)kMaxR * 4));
  CK(cudaMalloc(&d_out_vals, (size_t)kMaxR * 4));
  CK(cudaMalloc(&d_seq_base, sizeof(uint64_t)));

  // Capture 4-rank DSpark 14B CUDA Graphs once d_main_hidden is allocated!
  dspark_local.capture_graphs(U(d_main_hidden), st);

  // Side streams & events for 3-way overlapping + 4-way parallel sparse_attn + 96MB L2 prefetch + Layer-39 DSpark accept!
  cudaStream_t sa, sb, sp, sd, sg[4];
  CK(cudaStreamCreate(&sa));
  CK(cudaStreamCreate(&sb));
  CK(cudaStreamCreate(&sp));
  CK(cudaStreamCreate(&sd));
  for (int g = 0; g < 4; ++g) CK(cudaStreamCreate(&sg[g]));
  cudaEvent_t ev_sa_in, ev_sa_out, ev_sb_in, ev_sb_out, ev_sp_in, ev_sp_out, ev_ds_in, ev_ds_out, ev_ag_in,
      ev_ag_out[4];
  CK(cudaEventCreateWithFlags(&ev_sa_in, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_sa_out, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_sb_in, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_sb_out, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_sp_in, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_sp_out, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_ds_in, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_ds_out, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_ag_in, cudaEventDisableTiming));
  for (int g = 0; g < 4; ++g) CK(cudaEventCreateWithFlags(&ev_ag_out[g], cudaEventDisableTiming));

  // GPU-side verify + pinned host readback buffers + wide copy-spec carry backup (768 KB)
  int32_t *d_cur_drafts = nullptr, *h_out_ids = nullptr;
  int *d_acc_out = nullptr, *h_acc_out = nullptr;
  float *d_pf_carry_kv[3] = {}, *d_pf_carry_sc[3] = {};
  CK(cudaMalloc(&d_cur_drafts, kMaxR * sizeof(int32_t)));
  CK(cudaMalloc(&d_acc_out, sizeof(int)));
  CK(cudaHostAlloc(&h_out_ids, kMaxR * sizeof(int32_t), cudaHostAllocDefault));
  CK(cudaHostAlloc(&h_acc_out, sizeof(int), cudaHostAllocDefault));
  for (int ks = 0; ks < 3; ++ks) {
    CK(cudaMalloc(&d_pf_carry_kv[ks], (size_t)kMaxR * kHead * sizeof(float)));
    CK(cudaMalloc(&d_pf_carry_sc[ks], (size_t)kMaxR * kHead * sizeof(float)));
  }

  // Each saved prefix owns its compressed keys, indices and carry. Only the
  // last 128 window rows can be read at the first position after the prefix.
  h5vision::Images images, cached_images;
  struct Snapshot {
    h5vision::Images pictures;
    std::vector<int32_t> ids;
    uint8_t *data=nullptr, *ds_kv=nullptr, *ds_sc=nullptr;
    uint64_t used=0;
    bool spec=false;
  };
  Snapshot slots[8];
  uint64_t tick=0;
  for (auto& slot:slots) {
    // Reserve one full-length snapshot and seven 64K snapshots.
    size_t capacity=(&slot==&slots[0]) ? max_ctx : 65536;
    size_t bytes=128ull*kLayers*528 + capacity*5/2*356 + 4*2*16*kHead*sizeof(float);
    CK(cudaMalloc(&slot.data,bytes));
    dspark_local.alloc_snapshot(slot.ds_kv,slot.ds_sc);
  }
  auto transfer_snapshot = [&](Snapshot& slot,bool save,int lane=0,int window_base=0,int ring=kMainRing) {
    slot.used=++tick;
    size_t pos=slot.ids.size();
    auto* ptr=slot.data;
    auto copy=[&](void* live,size_t bytes) {
      if(save) { CK(cudaMemcpyAsync(ptr,live,bytes,cudaMemcpyDeviceToDevice,st)); }
      else { CK(cudaMemcpyAsync(live,ptr,bytes,cudaMemcpyDeviceToDevice,st)); }
      ptr+=bytes;
    };
    int rows=std::min(128,(int)pos);
    int begin=(pos-rows)%ring;
    int first=std::min(rows,ring-begin);
    auto window=[&](uint8_t* live,size_t stride) {
      live+=window_base*stride;
      copy(live+begin*stride,first*stride);
      if(first<rows) copy(live,(rows-first)*stride);
    };
    for(auto& w:wins){window(w.kv,512);window(w.sc,16);}
    for(int k=0;k<4;k++){
      size_t count=pos/(k==3?1:2);
      size_t off=size_t(lane)*kBatchContext/(k==3?1:2);
      copy(ckv[k].kv+off*256,count*256); copy(ckv[k].sc+off*32,count*32);
      copy(ik[k].k+off*64,count*64); copy(ik[k].sc+off*4,count*4);
      copy(carry[k].kv+lane*16*kHead,16*kHead*sizeof(float));
      copy(carry[k].score+lane*16*kHead,16*kHead*sizeof(float));
    }
    if(slot.spec) {
      if(save) dspark_local.save_snapshot(slot.ds_kv,slot.ds_sc,st,lane);
      else dspark_local.load_snapshot(slot.ds_kv,slot.ds_sc,st,lane);
    }
    CK(cudaStreamSynchronize(st));
  };
  auto save_kv_snapshot=[&](const std::vector<int32_t>& ids,bool spec,int lane=-1) {
    Snapshot* dst=ids.size()>65536 ? &slots[0] : &slots[1];
    if(ids.size()<=65536) for(auto& slot:slots) {
      if(&slot==&slots[0]) continue;
      if(slot.ids==ids) {dst=&slot;break;}
      if(slot.used<dst->used) dst=&slot;
    }
    // Keep at most one image snapshot. Never let a text-only batch
    // restore a prefix containing unresolved image placeholders.
    if(!images.empty())for(auto& slot:slots)if(!slot.pictures.empty()){
      slot.ids.clear();
      slot.pictures={};
    }
    dst->pictures=images;
    dst->ids=ids;
    dst->spec=spec;
    if(lane<0)transfer_snapshot(*dst,true);
    else transfer_snapshot(*dst,true,lane,lane*kBatchWindow,kBatchWindow);
  };

  size_t free_b = 0, tot_b = 0;
  CK(cudaMemGetInfo(&free_b, &tot_b));
  fprintf(stderr, "[5090] VRAM used: %.2f / %.2f GiB (free: %.2f GiB)\n", (tot_b - free_b) / double(1ull << 30),
          tot_b / double(1ull << 30), free_b / double(1ull << 30));

  // Connect RDMA to Spark branches + single-buffer TX forwarding (left.tx_base = 1.375 MB; total 6.875 MB < 8 MB ulimit -l!)
  RdmaLink left{}, right{};
  left.init(false, h5_config("HYBRID5_R2_UP"), 19301, h5_device("HYBRID5_LEFT_DEV", "mlx5_0"), h5_gid());
  right.init(false, h5_config("HYBRID5_R3_UP"), 19302, h5_device("HYBRID5_RIGHT_DEV", "mlx5_1"), h5_gid());
  right.register_fwd(left.tx_base, kDirBytes);
  left.barrier();
  right.barrier();
  fprintf(stderr, "[5090] RoCEv2 tree connected to all 4 DGX Sparks (single-buffer TX RDMA enabled)!\n");

  // State live between attention and the deferred expert reply. Everything
  // else is reusable per layer, including the much larger Q and O tensors.
  struct PfBuffer {
    bf16 *mid,*sh;
    float *pm[2],*post,*comb;
    uint8_t *eq[2],*es[2];
    int32_t* keys[8];
  };
  PfBuffer live_pf{d_mid,d_sh_out,{d_pm[0],d_pm[1]},d_fpost,d_fcomb,
                   {d_pf_exq[0],d_pf_exq[1]},{d_pf_exs[0],d_pf_exs[1]}};
  std::copy_n(d_topk,8,live_pf.keys);
  // The stream pipeline uses the same weights, attention kernels and
  // compressed KV as the ordinary single-request path. Additional residual
  // storage is needed only while the other chunks are in flight.
  const int pipe_min=getenv("HYBRID5_PIPE_MIN") ? std::max(0,atoi(getenv("HYBRID5_PIPE_MIN"))) : 0;
  PfBuffer pipe[kPipeSlots]{};
  constexpr int qsize=4;
  bf16* replies[qsize][2]{};
  cudaEvent_t replies_ready[qsize]{};
  cudaStream_t download{},upload{};
  cudaEvent_t routed{},input_ready[2]{},uploaded[2]{},consumed[qsize]{};
  uint8_t *routeq=nullptr,*routes=nullptr;
  int32_t* pipe_ids=nullptr;
  uint32_t* pipe_sources=nullptr;
  if(pipe_min) {
    pipe[0]=live_pf;
    for(int i=1;i<kPipeSlots;i++) {
      auto& b=pipe[i];
      CK(cudaMalloc(&b.mid,size_t(kPrefillR)*kHcDim*2));
      CK(cudaMalloc(&b.sh,size_t(kPrefillR)*kDim*2));
      CK(cudaMalloc(&b.post,size_t(kPrefillR)*kHc*4));
      CK(cudaMalloc(&b.comb,size_t(kPrefillR)*kHc*kHc*4));
      for(int j=0;j<2;j++){
        CK(cudaMalloc(&b.pm[j],size_t(kPrefillR)*kHc*4));
        CK(cudaMalloc(&b.eq[j],size_t(kPrefillR)*kEngramK));
        CK(cudaMalloc(&b.es[j],size_t(kPrefillR)*(kEngramK/32)));
      }
      // Only the most recent source's keys are consumed before layer 20.
      CK(cudaMalloc(&b.keys[0],size_t(kPrefillR)*kIdxTopk*4));
      for(int k=1;k<8;k++)b.keys[k]=b.keys[0];
    }
    CK(cudaStreamCreateWithFlags(&download,cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&upload,cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&routed,cudaEventDisableTiming));
    for(auto& e:input_ready)CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    for(auto& e:uploaded)CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    for(auto& e:consumed)CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    CK(cudaMalloc(&routeq,size_t(kPrefillR)*kDim));
    CK(cudaMalloc(&routes,size_t(kPrefillR)*(kDim/32)));
    CK(cudaMalloc(&pipe_ids,size_t(kPipeSlots)*kPrefillR*4));
    CK(cudaMalloc(&pipe_sources,size_t(kPipeSlots)*kPrefillR*48*4));
    for(int p=0;p<qsize;p++){
      for(auto& y:replies[p])CK(cudaMalloc(&y,moe_up_bytes(kPrefillR)));
      CK(cudaEventCreateWithFlags(&replies_ready[p],cudaEventDisableTiming));
    }
    size_t free,total;
    CK(cudaMemGetInfo(&free,&total));
    fprintf(stderr,"[pipe] %d slots, %.2f GiB free\n",kPipeSlots,free/double(1ull<<30));
  }
  HotPlan hot;
  if(getenv("HYBRID5_HOT")) {
    // Large caller-owned buffers use contiguous rows. Short prefill, decoder
    // replay and every graph remain within the first kBatchRows. Keys, KV,
    // snapshots, copies of generated tokens and softmax scratch stay private.
    static_assert(kBatchRows>=kMaxR && kBatchRows>=128);
    auto offer=[&](void* p,size_t stride) {
      hot.offer((uint8_t*)p+kBatchRows*stride,size_t(kPrefillR-kBatchRows)*stride);
    };
    for(auto* p:{d_x,d_mid})offer(p,kHcDim*2);
    for(auto* p:{d_y,d_yraw,d_sub,d_sh_out})offer(p,kDim*2);
    for(auto* p:{d_q,d_o})offer(p,kFullQ*2);
    for(auto* p:{d_qa,d_qr})offer(p,kQLora*2);
    offer(d_iqpre,kIdxQ*2);
    offer(d_ekv,kFullEngramN*2);
    offer(d_pf_main_hidden,dspark::kMainK*2);
    offer(d_yq,kDim);
    offer(d_oq,kFullO);
    offer(d_shq,kFullInter);
    for(auto* p:d_pf_exq)offer(p,kEngramK);
    for(auto* p:{d_ckvf,d_cscf})offer(p,kHead*4);
    if(pipe_min) {
      for(int i=1;i<kPipeSlots;i++) {
        auto& b=pipe[i];
        hot.offer(b.mid,size_t(kPrefillR)*kHcDim*2);
        hot.offer(b.sh,size_t(kPrefillR)*kDim*2);
        for(auto* p:b.eq)hot.offer(p,size_t(kPrefillR)*kEngramK);
        hot.offer(b.keys[0],size_t(kPrefillR)*kIdxTopk*4);
      }
      for(auto& pair:replies)for(auto* p:pair)hot.offer(p,moe_up_bytes(kPrefillR));
      hot.offer(routeq,size_t(kPrefillR)*kDim);
    }
  }
  receive_hot(hot,left,right,st);
  const bool have_cross=init_cross(left,right,lw,st);
  if(have_cross){left.barrier();right.barrier();}

  // 5090 zero-sleep busy-spin RDMA proxy thread (reads single left.tx_base for BOTH links!)
  bool hint_on=false;
  std::atomic<bool> stop_c{false};
  std::atomic<uint64_t> c_moe_base{0};
  std::atomic<int> c_moe_R{1};
  std::atomic<uint64_t> c_moe_done{0};
  std::thread c_proxy([&] {
    uint64_t cur_base = 0;
    int idle_spins = 0;
    while (!stop_c.load(std::memory_order_relaxed)) {
      uint64_t b = c_moe_base.load(std::memory_order_acquire);
      if (b == cur_base) {
        if (++idle_spins > 2000000) usleep(50);
        else cpu_relax();
        continue;
      }
      idle_spins = 0;
      const int R = c_moe_R.load(std::memory_order_relaxed);
      const size_t md_b = moe_down_bytes(R);
      for (int L = 0; L < kLayers; ++L) {
        uint64_t want = b + 1 + (uint64_t)L;
        int msl = 1 + (L % kMoeSlots);
        if(hint_on) {
          size_t off=hint_offset(msl);
          auto* msg=left.tx_base+off;
          await_pipe(msg+offsetof(ExpertHint,epoch),want^kHintTag);
          left.post_write_lkey(1,msg,sizeof(ExpertHint),left.mr->lkey,off-slot_off(1));
          right.post_write_lkey(1,msg,sizeof(ExpertHint),right.fwd_mr->lkey,off-slot_off(1));
        }
        volatile uint64_t* txf = (volatile uint64_t*)(left.tx_base + slot_off(msl) + md_b);
        while (*txf < want) {
          cpu_relax();
        }
        left.post_write(msl, left.tx_base + slot_off(msl), md_b + 8);
        right.post_write_lkey(msl, left.tx_base + slot_off(msl), md_b + 8, right.fwd_mr->lkey);
        if(hot.enabled){
          auto off=hot_offset(msl);
          size_t bytes=2*hot_payload(left.tx_base+off+hot_bytes(R),R,want);
          off+=hot_bytes(R)-bytes;
          left.post_write_lkey(1,left.tx_base+off,bytes+8,left.mr->lkey,off-slot_off(1));
          right.post_write_lkey(1,right.tx_base+off,bytes+8,right.mr->lkey,off-slot_off(1));
        }
      }
      cur_base = b;
      c_moe_done.store(b, std::memory_order_release);
    }
  });

  std::unordered_map<int, cudaGraphExec_t> graphs;
  std::unordered_map<int, cudaGraphExec_t> graphs_spec;
  bool warmed[32*(kMaxR + 1)] = {};
  const size_t po_stride = (size_t)kMaxR * kMaxSplits * 16 * kHead;
  const size_t pml_stride = (size_t)kMaxR * kMaxSplits * 16 * 2;

  const char* hist_file = getenv("HYBRID5_ROUTE_HIST");
  const bool profile_steps = getenv("HYBRID5_PROFILE_STEPS") != nullptr;
  auto stamp = [&](int slot) {
    if(profile_steps) profile_tick<<<1,1,0,st>>>(slot);
  };
  int tile_rows = getenv("HYBRID5_TARGET_TILE") ? std::clamp(atoi(getenv("HYBRID5_TARGET_TILE")),8,kMaxR) : kMaxR;
  int prefetch = getenv("HYBRID5_PREFETCH") ? std::clamp(atoi(getenv("HYBRID5_PREFETCH")),0,4) : 2;
  int moe_mode = 2;
  unsigned moe_tune=0;
  const unsigned transfer=getenv("HYBRID5_TRANSFER")?atoi(getenv("HYBRID5_TRANSFER"))&3:1;
  const bool adaptive_gemv=!getenv("HYBRID5_ORIGINAL_GEMV");
  float batch_accept=getenv("HYBRID5_BATCH_ACCEPT")?atof(getenv("HYBRID5_BATCH_ACCEPT")):0.5f;
  // An optional, local-only experiment file. No HTTP request can set these switches.
  auto tune_decode = [&]() {
    const char* path=getenv("HYBRID5_BENCH_PLAN");
    if(!path)return;
    std::ifstream f(path);
    int pf,tile,moe;
    float acceptance;
    if(!(f>>pf>>tile>>moe) || pf<0 || (pf>4 && pf!=32 && pf!=34) || (tile!=8 && tile!=16 && tile!=32 && tile!=kMaxR) || moe<0 || moe>2) return;
    if(f>>acceptance) batch_accept=acceptance;
    unsigned up=4,tiles=4,grid=0,small=0,down=0,sgrid=0;
    if(f>>up>>tiles>>grid>>small>>down>>sgrid) {
      if(up>31 || tiles>4 || grid>255 || small>1 || down>5 || sgrid>255)return;
      moe_tune=up+(tiles<<5)+(grid<<8)+(small<<16)+(down<<17)+(sgrid<<20);
    } else moe_tune=0;
    if(pf==prefetch && tile==tile_rows && moe==moe_mode) return;
    if(pf!=prefetch || tile!=tile_rows) {
      for(auto* cache:{&graphs,&graphs_spec}) {
        for(auto& g:*cache) CK(cudaGraphExecDestroy(g.second));
        cache->clear();
      }
    }
    prefetch=pf;
    tile_rows=tile;
    moe_mode=moe;
    fprintf(stderr,"[tune] prefetch=%d tile=%d moe=%d\n",pf,tile,moe);
  };
  int *d_prior_idx=nullptr,*d_shadow_ids=nullptr;
  float *d_prior_wt=nullptr,*d_shadow_logits=nullptr;
  if(getenv("HYBRID5_ROUTE_PLAN")) {
    CK(cudaMalloc(&d_prior_idx,kMaxR*kTopK*sizeof(int)));
    CK(cudaMalloc(&d_prior_wt,kMaxR*kTopK*sizeof(float)));
    CK(cudaMalloc(&d_shadow_ids,kMaxR*sizeof(int)));
    CK(cudaMalloc(&d_shadow_logits,size_t(kMaxR)*kVocab*sizeof(float)));
  }
  HintPolicy hints;
  int* d_hint_idx=nullptr;
  bf16 *d_hint_x=nullptr,*d_hint_next=nullptr,*d_hint_norm=nullptr;
  // Only the solo route has image spans. Keep the active object alive through decode
  // so the Engram look-back for the first generated tokens is also masked.
  float *d_hint_gate=nullptr,*d_hint_wt=nullptr;
  ExpertHint* d_hint_save=nullptr;
  if(getenv("HYBRID5_HINT_PLAN")) {
    CK(cudaMalloc(&d_hint_x,kMaxR*kDim*2));
    CK(cudaMalloc(&d_hint_next,kMaxR*kHcDim*2));
    CK(cudaMalloc(&d_hint_norm,kMaxR*kDim*2));
    CK(cudaMalloc(&d_hint_gate,kMaxR*kExperts*4));
    CK(cudaMalloc(&d_hint_idx,kMaxR*kTopK*4));
    CK(cudaMalloc(&d_hint_wt,kMaxR*kTopK*4));
    CK(cudaMalloc(&d_hint_save,sizeof(ExpertHint)));
  }
  auto configure_hint=[&](){
    auto next=HintPolicy::load();
    if(next==hints)return;
    for(auto* cache:{&graphs,&graphs_spec}) {
      for(auto it=cache->begin();it!=cache->end();) {
        if(it->first<16*(kMaxR+1)){++it;continue;}
        CK(cudaGraphExecDestroy(it->second));
        it=cache->erase(it);
      }
    }
    hints=next;
    fprintf(stderr,"[prefetch] slices=%d pace=%d mode=%d width=%d input=%d\n",
            hints.slices,hints.pace,hints.policy,hints.width,hints.source);
  };
  RoutePolicy route;
  bool bypass_route=false,solo_route=false,apply_route=false;
  auto configure_route=[&](){
    auto next=RoutePolicy::load();
    if(next==route)return;
    for(auto* cache:{&graphs,&graphs_spec}) {
      for(auto it=cache->begin();it!=cache->end();) {
        if(!(it->first/(kMaxR+1)&8)){++it;continue;}
        CK(cudaGraphExecDestroy(it->second));
        it=cache->erase(it);
      }
    }
    route=next;
    fprintf(stderr,"[route] core=%d pool=%d rows=%d layers=%d..%d gap=%d scope=%d audit=%d anchor=%d\n",
            route.core,route.pool,route.rows,route.first,route.last,route.gap,route.scope,route.audit,route.protect);
  };
  auto score_rows=[&](int rows,float* logits) {
    for(int i=0;i<rows;i+=kDraftR)
      dsk::gemv_bf16x_norm(d_yraw+i*kDim,d_norm_w,kNormEps,std::min(kDraftR,rows-i),
        d_head_coded,kVocab,kDim,logits+size_t(i)*kVocab,nullptr,dsk::GemvCfg{2,1,16,true,true},st);
  };
  auto begin_audit=[&]() {
      RouteTotals zero{};
      CK(cudaMemcpyToSymbol(route_totals,&zero,sizeof(zero)));
  };
  auto finish_audit=[&]() {
      RouteTotals t;
      CK(cudaStreamSynchronize(st));
      CK(cudaMemcpyFromSymbol(&t,route_totals,sizeof(t)));
      fprintf(stderr,"[audit] %d %d %d %d %d %d %d %d %d %.12g %.12g %.12g\n",
              t.slots,t.swaps,t.unique,t.candidate,t.evicted,t.shadow,t.changed,t.miss,t.invalid,t.kl,t.tv,t.regret);
  };
  auto save_candidate=[&](int R) {
    score_rows(R,d_shadow_logits);
    CK(cudaMemcpyAsync(d_shadow_ids,d_out_ids,R*4,cudaMemcpyDeviceToDevice,st));
    bypass_route=true;
  };
  auto check_reference=[&](int R) {
    bypass_route=false;
    score_rows(R,d_logits);
    route_divergence<<<R,256,0,st>>>(d_logits,d_shadow_logits,d_out_ids,d_shadow_ids);
  };
  auto emit_forward_R = [&](int R, bool with_ds_accept, bool batched, bool short_ctx) {
    const int total=R;
    const size_t eu_b = engram_up_bytes(R);
    const size_t md_b = moe_down_bytes(R);
    const size_t mu_b = moe_up_bytes(R);
    // Keep the split-K tree fixed. Wider row groups share the same weight loads.
    dsk::GemvCfg c8k{1, 1, 8, true, true, 0};
    dsk::GemvCfg c8{1, 1, 16, true, true, 0};
    dsk::GemvCfg cwoa{1, 4, 4, true, true};
    dsk::GemvCfg cgate{1, 1, 8, true, true};
    dsk::GemvCfg chead{2, 1, 16, true, true};

    if(adaptive_gemv && R>16)c8.mt=2;
    auto cob=c8;
    if(adaptive_gemv && R<=8){cob.ring=4;cob.ctas=340;}
    // One packet per layer, regardless of whether prediction starts during
    // the attention or from the previous layer's shared expert.
    const bool predict_next=hint_on && hints.source==5;
    auto issue_hint=[&](int layer,const bf16* raw) {
      const auto& pred=lw[layer];
      if(R<=8)dsk::gemv_bf16_norm(raw,pred.ffn_norm,kNormEps,R,pred.gate,kExperts,kDim,
                                  d_hint_gate,nullptr,cgate,sa);
      else {
        dsk::rmsnorm(raw,pred.ffn_norm,R,kDim,kNormEps,d_hint_norm,nullptr,nullptr,sa,32*cgate.wn*cgate.wk);
        dsk::gemv_bf16_rows(d_hint_norm,R,pred.gate,kExperts,kDim,d_hint_gate,cgate,sa);
      }
      dsk::router_topk(d_hint_gate,pred.gate_bias,R,kExperts,d_hint_idx,d_hint_wt,kRouteScale,sa);
      auto* packet=reinterpret_cast<ExpertHint*>(left.d_tx_base+hint_offset(1+layer%kMoeSlots));
      auto send=[&]<int Threads>(){
        route_hint<Threads><<<1,Threads,0,sa>>>(d_hint_idx,d_hint_wt,hot.enabled?hot.map+layer*kExperts:nullptr,
                                  R*kTopK,hints,packet,profile_steps?d_hint_save:nullptr,d_seq_base,layer+1);
      };
      static_assert(kMaxR*kTopK<=384 && 8*kTopK<=64);
      if(R<=8)send.template operator()<64>();
      else send.template operator()<384>();
    };
    k_embed_R<<<R, 256, 0, st>>>(d_embed, d_toks, d_x, d_pm[0]);

    for (int L = 0; L < kLayers; ++L) {
      stamp(L*8+0);
      const auto& w = lw[L];
      bool fresh = (L == 0);

      if (model::engram_layer(L)) {
        int ei = model::engram_index(L);
        if (ei == 0) {
          // Wait for async Engram (fetched in parallel during Layer 0!) right before Layer 1 Engram
          k_wait_two_flags_off<<<1, 32, 0, st>>>((volatile uint64_t*)(left.d_rx_base + eu_b),
                                                 (volatile uint64_t*)(right.d_rx_base + eu_b), d_seq_base,
                                                 (uint64_t)0);
        }
        k_engram_pack_from_rx_R<<<R, 256, 0, st>>>(left.d_rx_base, right.d_rx_base, ei, d_exq, d_exs);
      }
      for(int base=0;base<total;base+=tile_rows) {
        const int R=std::min(tile_rows,total-base);
        const int* slot_ids=batched?d_slots+base:nullptr;
        auto cqa=c8k,cqb=c8k,ceng=c8k;
        if(adaptive_gemv) {
          ceng.ring=-1;
          cqa.ring=-1;
          if(R>16) {
            ceng.mt=2;
            if(R>=32)ceng.wn=2;
          }
          if(R>32) {
            cqb.mt=2;
            if(R>48)cqb.wn=2;
          }
        }
        // Keep target GEMV reductions identical to the normal verifier. Across tiles
        // we retain row-ordered histories, router outputs and hidden states.
        if (model::engram_layer(L)) {
          dsk::Fp8Seg eproj{w.e_wkv,w.e_skv,d_ekv,kFullEngramN};
          dsk::gemv_fp8_rows(d_exq+base*kEngramK,d_exs+base*(kEngramK/32),R,&eproj,1,kEngramK,ceng,st);
          k_engram_apply_5090_R<<<dim3(4, R), 256, 0, st>>>((d_x+base*kHcDim), d_ekv, w.e_w);
          fresh = true;
        }

        if (L >= 37) {
          dspark::main_hidden(U((d_x+base*kHcDim)), R, L - 37, U((d_main_hidden+base*dspark::kMainK)), true, st);
        }

        if (fresh) attn::hc_pre(U((d_x+base*kHcDim)), (d_pm[L & 1]+base*kHc), R, nullptr, U((d_yraw+base*kDim)), nullptr, st, true);

        // Fork sa: mHC attn projection + sinkhorn runs IN PARALLEL with Attention projections!
        CK(cudaEventRecord(ev_sa_in, st));
        CK(cudaStreamWaitEvent(sa, ev_sa_in, 0));
        attn::hc_partial(U((d_x+base*kHcDim)), R, w.hc_fn[0], 0, kHcDim, d_hc_chunks, d_hc_part, sa);
        attn::hc_finish(d_hc_part, R, w.hc_scale[0], w.hc_base[0], d_apre, d_apost, d_acomb, sa);
        if(hint_on && (!predict_next || L==0)) {
          int source=predict_next?1:hints.source;
          if(source)guess_ffn<<<dim3(kDim/256,R),256,0,sa>>>(d_x,d_apre,d_acomb,d_hint_x,source);
          issue_hint(L,source?d_hint_x:d_yraw);
        }
        CK(cudaEventRecord(ev_sa_out, sa));

        if (base==0) stamp(L*8+1);
        dsk::Fp8Seg aseg[2] = {{w.wqa, w.sqa, d_qa, kQLora}, {w.wkv, w.skv, d_kvx, kHead}};
        // Preserve the reduction tree of the fused norm, including its
        // thread count. The default D/8 order changes some routing decisions.
        if(adaptive_gemv || R>8) {
          dsk::rmsnorm(d_yraw+base*kDim,w.attn_norm,R,kDim,kNormEps,d_y,d_yq+base*kDim,d_ys+base*(kDim/32),st,32*c8k.wn*c8k.wk);
          dsk::gemv_fp8_rows(d_yq+base*kDim,d_ys+base*(kDim/32),R,aseg,2,kDim,cqa,st);
        } else {
          dsk::gemv_fp8_norm(d_yraw+base*kDim,w.attn_norm,kNormEps,R,aseg,2,kDim,c8k,st,d_y);
        }

        const float2* tab = (L < 2) ? rope_plain : rope_yarn;
        if (model::kv_src(L)) {
          attn::CompressorWeights cw{model::ratio_of(L), U(w.c_wkv), U(w.c_wgate), U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
          attn::compressor_project(U(d_y), cw, d_ckvf, d_cscf, R, st);
        }

        // Fork sb: kv_write + compressor_emit + indexer wproj run IN PARALLEL with wq_b!
        CK(cudaEventRecord(ev_sb_in, st));
        CK(cudaStreamWaitEvent(sb, ev_sb_in, 0));
        attn::kv_write(U(d_kvx), U(w.kv_norm), (d_pos+base), tab, batch_window(wins[L],slot_ids), nullptr, R, sb);
        if (model::kv_src(L)) {
          int ks = model::kv_slot(L);
          attn::CompressorWeights cw{model::ratio_of(L), U(w.c_wkv), U(w.c_wgate), U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
          if (!batched && total>16 && ks<3) {
            CK(cudaMemcpyAsync(d_pf_carry_kv[ks]+base*kHead,d_ckvf,(size_t)R*kHead*4,cudaMemcpyDeviceToDevice,sb));
            CK(cudaMemcpyAsync(d_pf_carry_sc[ks]+base*kHead,d_cscf,(size_t)R*kHead*4,cudaMemcpyDeviceToDevice,sb));
          }
          for(int off=0;off<R;off+=8) {
            const int* sl=slot_ids?slot_ids+off:nullptr;
            attn::compressor_emit(d_ckvf+off*kHead,d_cscf+off*kHead,d_pos+base+off,std::min(R-off,8),cw,
                                  batch_carry(carry[ks],sl),rope_yarn,batch_kv(ckv[ks],sl,model::ratio_of(L)),
                                  batch_index(ik[ks],sl,model::ratio_of(L)),nullptr,0,sb);
          }
        }
        if (!short_ctx && model::idx_src(L)) {
          attn::gemv_bf16(U(d_y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, d_wproj, nullptr, true, sb);
        }
        CK(cudaEventRecord(ev_sb_out, sb));

        dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, d_q, kFullQ}, {w.ix_wqb, w.ix_sqb, d_iqpre, kIdxQ}};
        const int nq=(!short_ctx && model::idx_src(L)) ? 2 : 1;
        if(R>8) {
          dsk::rmsnorm(d_qa,w.q_norm,R,kQLora,kNormEps,d_qr,d_qq,d_qs,st,32*c8k.wn*c8k.wk);
          dsk::gemv_fp8_rows(d_qq,d_qs,R,qseg,nq,kQLora,cqb,st);
        } else {
          dsk::gemv_fp8_norm(d_qa,w.q_norm,kNormEps,R,qseg,nq,kQLora,cqb,st);
        }

        CK(cudaStreamWaitEvent(st, ev_sb_out, 0));

        const bool packed64=prefetch==34;
        const bool direct=packed64 && short_ctx;
        if (short_ctx && model::idx_src(L)) {
          if(!direct)all_live_positions<<<R,kIdxTopk,0,st>>>(d_pos+base,model::ratio_of(L),d_topk[model::idx_slot(L)]+base*kIdxTopk);
        } else if (model::idx_src(L)) {
          for(int off=0;off<R;off+=8) {
            int start=base+off,take=std::min(R-off,8);
            const int* islots=slot_ids?slot_ids+off:nullptr;
            int ratio = model::ratio_of(L);
            int islot = model::idx_slot(L);
            int kslot = model::kv_slot(model::kv_source(L));
            attn::IndexSel top{kIdxTopk, (d_topk[islot]+start*kIdxTopk), (d_topkey[islot]+start*kIdxTopk), kIdxTopk};
            if (model::reindex(L)) {
              attn::index_dense_blocks(U(d_iqpre+off*kIdxQ), d_wproj+off*kIdxHeads, (d_pos+start*1), rope_yarn, take, ratio, batch_index(ik[kslot],islots,ratio), (d_pool+start*kPoolBlocks), kPoolBlocks,
                                       d_keys, kstride, top, d_dense_scratch, true, st);
            } else {
              attn::IndexSel ps = (L == 20) ? attn::IndexSel{kPoolBlocks, (d_pool+start*kPoolBlocks), (d_poolkey+start*kPoolBlocks), kPoolBlocks} : attn::IndexSel{};
              attn::index_dense(U(d_iqpre+off*kIdxQ), d_wproj+off*kIdxHeads, (d_pos+start*1), rope_yarn, take, ratio, batch_index(ik[kslot],islots,ratio), max_ctx / ratio, d_keys,
                                kstride, d_bkeys, kstride / 8, top, ps, d_dense_scratch, true, st);
            }
          }
        }

        // Native [row,64,512] layout on the packed path. Keep the 4-stream fallback.
        if (base==0) stamp(L*8+2);
        const int kmax = (L < 2) ? 0 : kIdxTopk;
        const int* tk = (L < 2) ? nullptr : (d_topk[model::idx_slot(model::index_source(L))]+base*kIdxTopk);
        const attn::Compressed cur_ckv = (L < 2) ? attn::Compressed{nullptr, nullptr, 0}
                                                 : batch_kv(ckv[model::kv_slot(model::kv_source(L))],slot_ids,model::ratio_of(L));
        if (!packed64 && R > 1) k_scatter_q4<<<dim3((1024 + 255) / 256, R, 4), 256, 0, st>>>(d_q, d_qg, R);
        CK(cudaEventRecord(ev_ag_in, st));
        if(prefetch>=32 && total<=8) {
          CK(cudaStreamWaitEvent(sp,ev_ag_in,0));
          k_prime_wob<<<8,32,0,sp>>>(w.wob);
        }
        if(packed64) {
          attn::AttnScratch ascr{d_po,d_pml,kMaxSplits};
          attn::packed64::sparse_attn(U(d_q),d_pos+base,attn::WinBounds{},R,tab,
                         batch_window(wins[L],slot_ids),cur_ckv,tk,kmax,w.sink,U(d_o),
                         2+kmax/64,ascr,st,true,direct?model::ratio_of(L):0);
        } else {
          for (int g = 0; g < 4; ++g) {
            CK(cudaStreamWaitEvent(sg[g], ev_ag_in, 0));
            attn::AttnScratch ascr{d_po + (size_t)g * po_stride, d_pml + (size_t)g * pml_stride, kMaxSplits};
            const uint16_t* qptr = (R == 1) ? (U(d_q) + g * 8192) : (U(d_qg) + (size_t)g * R * 8192);
            uint16_t* optr = (R == 1) ? (U(d_o) + g * 8192) : (U(d_og) + (size_t)g * R * 8192);
            attn::sparse_attn(qptr, (d_pos+base*1), attn::WinBounds{}, R, tab, batch_window(wins[L],slot_ids), cur_ckv, tk, kmax, w.sink + g * 16, optr,
                              2 + kmax / 64, ascr, sg[g], true);
            CK(cudaEventRecord(ev_ag_out[g], sg[g]));
          }
          for (int g = 0; g < 4; ++g) CK(cudaStreamWaitEvent(st, ev_ag_out[g], 0));
          if (R > 1) k_gather_o4<<<dim3((1024 + 255) / 256, R, 4), 256, 0, st>>>(d_og, d_o, R);
        }

        if (base==0) stamp(L*8+3);
        dsk::gemv_woa_rows(d_o,R,w.woa,w.soa,kFullO,kWoaK,kOGroupRows,nullptr,cwoa,st,d_oq,d_os);
        dsk::Fp8Seg obproj{w.wob,w.sob,d_sub,kDim};
        dsk::gemv_fp8_rows(d_oq,d_os,R,&obproj,1,kFullO,cob,st);

        CK(cudaStreamWaitEvent(st, ev_sa_out, 0));
        post_pre(d_sub,d_x+base*kHcDim,d_apost,d_acomb,d_apre,R,d_mid+base*kHcDim,d_yraw+base*kDim,st);

        // Fork sa: mHC FFN projection + sinkhorn runs IN PARALLEL with Router + RDMA + Shared Expert!
        CK(cudaEventRecord(ev_sa_in, st));
        CK(cudaStreamWaitEvent(sa, ev_sa_in, 0));
        attn::hc_partial(U((d_mid+base*kHcDim)), R, w.hc_fn[1], 0, kHcDim, d_hc_chunks, d_hc_part, sa);
        attn::hc_finish(d_hc_part, R, w.hc_scale[1], w.hc_base[1], (d_pm[(L + 1) & 1]+base*kHc), (d_fpost+base*kHc), (d_fcomb+base*(kHc*kHc)), sa);
        CK(cudaEventRecord(ev_sa_out, sa));

        if (base==0) stamp(L*8+4);
        if(R>8) {
          dsk::rmsnorm(d_yraw+base*kDim,w.ffn_norm,R,kDim,kNormEps,d_y,d_yq+base*kDim,d_ys+base*(kDim/32),st,32*cgate.wn*cgate.wk);
          dsk::gemv_bf16_rows(d_y,R,w.gate,kExperts,kDim,d_gl,cgate,st);
        } else {
          dsk::gemv_bf16_norm(d_yraw+base*kDim,w.ffn_norm,kNormEps,R,w.gate,kExperts,kDim,d_gl,nullptr,cgate,st,
                              d_yq+base*kDim,d_ys+base*(kDim/32));
        }
        int* idx=d_ridx+base*kTopK;
        float* wt=d_rwts+base*kTopK;
        if(apply_route && route.core && L>=route.first && L<route.last) {
          const bool inspect=route.audit || route.gap>=0 || route.protect;
          if(inspect)dsk::router_topk(d_gl,w.gate_bias,R,kExperts,d_prior_idx,d_prior_wt,kRouteScale,st);
          dsk::router_topk_oea(d_gl,w.gate_bias,R,kExperts,idx,wt,kRouteScale,route.core,route.pool,st);
          if(inspect)route_filter<<<1,384,0,st>>>(idx,wt,d_prior_idx,d_prior_wt,d_gl,w.gate_bias,slot_ids,R,route);
        } else dsk::router_topk(d_gl,w.gate_bias,R,kExperts,idx,wt,kRouteScale,st);
        if (base+R<total) CK(cudaStreamWaitEvent(st,ev_sa_out,0));
      }
      // Single-buffer 1-CTA fused MoE pack + signal (writes left.d_tx_base only -> 2x less PCIe, -80 kernels/step!)
      int msl = 1 + (L % kMoeSlots);
      uint8_t* txL_d = left.d_tx_base + slot_off(msl);
      if(transfer && R>=9) {
        k_pack_moe_single_R<<<std::min(32,R),512,0,st>>>(d_yq,d_ys,d_ridx,d_rwts,txL_d,R);
        k_signal_flag_off<<<1,32,0,st>>>((volatile uint64_t*)(txL_d+md_b),d_seq_base,L+1);
      } else k_pack_signal_moe_1cta<<<1, 1024, 0, st>>>(d_yq, d_ys, d_ridx, d_rwts, txL_d, md_b, d_seq_base,
                                                 (uint64_t)(L + 1), R);

      // Shared Expert on 5090 in parallel with 4x Spark Routed Experts!
      if(hint_on && profile_steps)check_hint<<<1,32,0,st>>>(d_hint_save,d_ridx,R*kTopK,L);
      if(hist_file) count_routes<<<1,512,0,st>>>(d_ridx,R,L);
      if(profile_steps) profile_routes<<<1,384,0,st>>>(d_ridx,hot.enabled?hot.map:nullptr,R,L);
      stamp(L*8+5);
      if(hot.enabled) {
        hybrid_local_up(d_yq,d_ys,R,d_ridx,d_rwts,hot.pointers,hot.activations,st,hot.map+L*kExperts,hot.count);
        k_hot_send<<<1,512,0,st>>>(hot.activations,R,left.d_tx_base+hot_offset(msl),right.d_tx_base+hot_offset(msl),
                                    d_seq_base,(uint64_t)L+1,d_ridx,hot.map+L*kExperts);
      }
      dsk::Fp8Seg shseg[2] = {{w.sh_w1, w.sh_s1, d_sh1, kFullInter}, {w.sh_w3, w.sh_s3, d_sh3, kFullInter}};
      dsk::gemv_fp8_rows(d_yq,d_ys,R,shseg,2,kDim,c8,st);
      k_swiglu_bf16<<<(R*kFullInter+255)/256,256,0,st>>>(d_sh1,d_sh3,d_sh_mid,R*kFullInter);
      dsk::act_quant(d_sh_mid,R,kFullInter,d_shq,d_shs,st);
      dsk::Fp8Seg sh2{w.sh_w2,w.sh_s2,d_sh_out,kDim};
      dsk::gemv_fp8_rows(d_shq,d_shs,R,&sh2,1,kFullInter,c8,st);
      stamp(L*8+6);
      if(predict_next && L+1<kLayers) {
        // Scratch only. The previous FFN mix is ordered on sa, and the
        // shared result is ready on st. The real residual still uses d_sub
        // after both replies have arrived. Its existing join waits for sa.
        CK(cudaEventRecord(ev_sa_in,st));
        CK(cudaStreamWaitEvent(sa,ev_sa_in,0));
        const auto& next=lw[L+1];
        post_pre(d_sh_out,d_mid,d_fpost,d_fcomb,d_pm[(L+1)&1],R,d_hint_next,d_hint_x,sa);
        attn::hc_partial(U(d_hint_next),R,next.hc_fn[0],0,kHcDim,d_hc_chunks,d_hc_part,sa);
        attn::hc_finish(d_hc_part,R,next.hc_scale[0],next.hc_base[0],d_apre,d_apost,d_acomb,sa);
        guess_ffn<<<dim3(kDim/256,R),256,0,sa>>>(d_hint_next,d_apre,d_acomb,d_hint_x,1);
        issue_hint(L+1,d_hint_x);
        CK(cudaEventRecord(ev_sa_out,sa));
      }
      uint8_t* rxL_d = left.d_rx_base + slot_off(msl);
      uint8_t* rxR_d = right.d_rx_base + slot_off(msl);

      // Layer 39: OVERLAP 4-rank DSpark accept(R rows) behind Spark MoE wait + Certified Head (0.00ms net cost!)
      if (L == kLayers - 1 && with_ds_accept) {
        CK(cudaEventRecord(ev_ds_in, st));
        CK(cudaStreamWaitEvent(sd, ev_ds_in, 0));
        dspark_local.record_accept_in_capture(sd);
        CK(cudaEventRecord(ev_ds_out, sd));
      }

      // RTX 5090 96 MB L2 Idle Prefetch: preload Layer L+1 attention weights (~85 MB) while waiting on Sparks!
      L2PfQueue l2q{};
      if (L + 1 < kLayers) {
        const auto& nw = lw[L + 1];
        l2q.p[0] = nw.wqa;
        l2q.n[0] = (uint32_t)((size_t)kQLora * kDim);
        l2q.p[1] = nw.wkv;
        l2q.n[1] = (uint32_t)((size_t)kHead * kDim);
        l2q.p[2] = nw.wqb;
        l2q.n[2] = (uint32_t)((size_t)kFullQ * kQLora);
        l2q.count = 3;
        if (!short_ctx && model::idx_src(L + 1)) {
          l2q.p[l2q.count] = nw.ix_wqb;
          l2q.n[l2q.count] = (uint32_t)((size_t)kIdxQ * kQLora);
          l2q.count++;
        }
        l2q.p[l2q.count] = nw.woa;
        l2q.n[l2q.count] = (uint32_t)((size_t)kFullO * kWoaK);
        l2q.count++;
      } else {
        l2q.p[0] = d_head8;
        l2q.n[0] = 88u * 1024u * 1024u;  // preload first 88 MB of FP8 Certified Head into 96 MB L2!
        l2q.count = 1;
      }
      CK(cudaEventRecord(ev_sp_in, st));
      CK(cudaStreamWaitEvent(sp, ev_sp_in, 0));
      if (prefetch==3) k_fill_l2<<<510,256,0,sp>>>(l2q);
      else if(prefetch) k_l2pf_5090_idle<<<prefetch==1?1:prefetch==4?64:8, 32, 0, sp>>>(l2q, (const volatile uint64_t*)(rxL_d + mu_b),
                                         (const volatile uint64_t*)(rxR_d + mu_b), d_seq_base, (uint64_t)(L + 1));
      if (L == kLayers - 1) CK(cudaEventRecord(ev_sp_out, sp));

      // Fused 1-CTA wait both Spark flags + vectorized bf16 sum with shared expert (-40 kernels/step + zero sp stall!)
      int n = R * kDim;
      if constexpr (kMoeUpBf16) {
        k_wait_sum_coord_bf16_sh<<<std::min(16,(R+3)/4), 1024, 0, st>>>((volatile uint64_t*)(rxL_d + mu_b),
                                                     (volatile uint64_t*)(rxR_d + mu_b), d_seq_base, (uint64_t)(L + 1),
                                                     reinterpret_cast<const bf16*>(rxL_d),
                                                     reinterpret_cast<const bf16*>(rxR_d), d_sh_out, d_sub, n);
      } else {
        k_wait_two_flags_off<<<1, 32, 0, st>>>((volatile uint64_t*)(rxL_d + mu_b), (volatile uint64_t*)(rxR_d + mu_b),
                                               d_seq_base, (uint64_t)(L + 1));
        k_sum_coord_f32_sh<<<(n + 255) / 256, 256, 0, st>>>(reinterpret_cast<const float*>(rxL_d),
                                                            reinterpret_cast<const float*>(rxR_d), d_sh_out, d_sub, n);
      }
      stamp(L*8+7);
      if (L == kLayers - 1) {
        CK(cudaStreamWaitEvent(st, ev_sp_out, 0));
        k_zero_rx_flags_5090<<<1, 2*kMaxR, 0, st>>>(left.d_rx_base, right.d_rx_base);
      }

      CK(cudaStreamWaitEvent(st, ev_sa_out, 0));
      post_pre(d_sub,d_mid,d_fpost,d_fcomb,d_pm[(L+1)&1],R,d_x,d_yraw,st);
    }

    // Certified Head (100% mathematically lossless exact greedy via FP8 coarse + masked bf16x!)
    stamp(kLayers*8);
      for(int base=0;base<total;base+=16) {
        const int R=std::min(16,total-base);
      dsk::rmsnorm((d_yraw+base*kDim), d_norm_w, R, kDim, kNormEps, d_hfin, nullptr, nullptr, st);
      dsk::gemv_fp8w_f32(d_hfin, R, d_head8, d_head8s, kVocab, kDim, d_cert_clog, dsk::GemvCfg{2, 1, 8}, st);
      CK(cudaMemsetAsync(d_cert_mask, 0, kVocab / 16, st));
      if(batched)k_cert_prep_5090<true><<<R, 1024, 0, st>>>(d_cert_clog, d_hfin, d_cert_B, R, d_logits, d_cert_mask, (d_pos+base*1),base);
      else k_cert_prep_5090<false><<<R, 1024, 0, st>>>(d_cert_clog, d_hfin, d_cert_B, R, d_logits, d_cert_mask, (d_pos+base*1));
      // The BF16 verification kernel accepts up to eight rows per call.
      // The mask is a union across rows, so subsets can share the same mask.
      for (int r0=0;r0<R;r0+=kDraftR)
        dsk::gemv_bf16x_norm_masked((d_yraw+base*kDim)+(size_t)r0*kDim,d_norm_w,kNormEps,std::min(kDraftR,R-r0),
                                    d_head_coded,kVocab,kDim,d_logits+(size_t)r0*kVocab,chead,d_cert_mask,st);
      if(batched)k_argmax_vocab_R<true><<<R, 1024, 0, st>>>(d_logits, (d_out_ids+base*1), d_out_vals,(d_pos+base*1),base);
      else k_argmax_vocab_R<false><<<R, 1024, 0, st>>>(d_logits, (d_out_ids+base*1), d_out_vals,(d_pos+base*1));
      }
    if (with_ds_accept) CK(cudaStreamWaitEvent(st, ev_ds_out, 0));
    stamp(kLayers*8+1);
  };

  uint64_t seq = 0;
  // Live EMA of step latency per R (1..8) for Cost-Ratio Optimal Gate (DSGB10_BUDGET)
  double ema_step_ms[kMaxR + 1] = {0.0, 14.0, 17.0, 20.0, 23.0, 26.0, 29.0, 32.0, 35.0};
  double ema_dspark_ms = 1.0;
  double verify_ms[kDraftR+1]{};
  bool encoding_join=false;
  const bool log_spec=getenv("HYBRID5_SPEC_TRACE")!=nullptr;

  // Execute a step of R rows (1 <= R <= kMaxR) starting at pos0; optionally chains GPU-verify + DSpark with ZERO CPU sync!
  auto run_step_R = [&](const std::vector<int32_t>& hist_prefix, int pos0, const int32_t* toks, int R,
                        int32_t* out_toks, bool chain_dspark = false, const int32_t* drafts_in = nullptr,
                        int n_drafts_in = 0, bool ds_long = false, bool ds_accept_only = false,
                        int* out_acc = nullptr, int* out_ds_n = nullptr, int32_t out_ds_toks[7] = nullptr,
                        float out_ds_surv[7] = nullptr, const BatchRows* batch = nullptr) -> double {
    auto t0 = std::chrono::steady_clock::now();
    uint32_t eids[kMaxR * 48];
    if (batch) {
      memcpy(eids,batch->eids,R * 48 * sizeof(uint32_t));
      CK(cudaMemcpyAsync(d_slots,batch->slot,R*sizeof(int),cudaMemcpyHostToDevice,st));
    } else {
      // Engram only reads kMaxNgram-1 previous tokens, even at a million positions.
      int back = std::min(pos0, engram::kMaxNgram - 1);
      int32_t tail[kMaxR + engram::kMaxNgram - 1];
      if (back) std::copy_n(hist_prefix.end()-back,back,tail);
      std::copy_n(toks,R,tail+back);
      if(!images.empty())images.mask(tail,pos0-back,back+R);
      engram::hash_positions(emap, tail, nullptr, back, R, eids);
    }

    ++seq;
    const size_t eu_b = engram_up_bytes(R);
    const size_t md_b = moe_down_bytes(R);

    hot.enabled=!encoding_join && hot.ready(R,hints.split);
    // Tiled execution reuses the mHC scratch for the next tile.
    hint_on=hints.slices && R<=std::min(hints.width,tile_rows);
    // Clear engram-up flags + single outgoing TX MoE flag BEFORE kicking off Sparks & GPU!
    *(volatile uint64_t*)(left.rx_base + eu_b) = 0;
    *(volatile uint64_t*)(right.rx_base + eu_b) = 0;
    for (int msl = 1; msl <= kMoeSlots; ++msl) {
      *(volatile uint64_t*)(left.tx_base + slot_off(msl) + md_b) = 0;
      if(hot.enabled)*(volatile uint64_t*)(left.tx_base+hot_offset(msl)+hot_bytes(R))=0;
    }
    __sync_synchronize();

    // Send Step Header + Engram IDs from single left.tx_base -> IMMEDIATELY launch Layer 0!
    uint32_t hdr[4] = {kOpStep, (uint32_t)R, (uint32_t)moe_mode, moe_tune+(transfer<<28)+(uint32_t(hint_on)<<30)+(uint32_t(hot.enabled)<<31)};
    uint8_t* etxL = left.tx_base;
    memcpy(etxL, hdr, 16);
    memcpy(etxL + 16, eids, (size_t)R * 48 * 4);
    *(volatile uint64_t*)(etxL + kEngramDownBytes) = seq;
    left.post_write(0, etxL, kEngramDownBytes + 8);
    right.post_write_lkey(0, etxL, kEngramDownBytes + 8, right.fwd_mr->lkey);

    int32_t pos_arr[kMaxR];
    for (int r = 0; r < R; ++r) pos_arr[r] = batch ? batch->pos[r] : pos0 + r;
    bool short_ctx = *std::max_element(pos_arr,pos_arr+R) < kIdxTopk && !getenv("HYBRID5_FULL_INDEX");

    const uint64_t b = seq;
    seq += kLayers;
    CK(cudaMemcpyAsync(d_toks, toks, (size_t)R * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pos, pos_arr, (size_t)R * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_seq_base, &b, sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    if (chain_dspark) {
      if (n_drafts_in > 0) {
        CK(cudaMemcpyAsync(d_cur_drafts, drafts_in, (size_t)n_drafts_in * 4, cudaMemcpyHostToDevice, st));
      }
      int r_cnt = R;
      CK(cudaMemcpyAsync(dspark_local.d_count_ptr(), &r_cnt, 4, cudaMemcpyHostToDevice, st));
      CK(cudaMemcpyAsync(dspark_local.d_pos0_ptr(), &pos0, 4, cudaMemcpyHostToDevice, st));
    }

    c_moe_R.store(R, std::memory_order_relaxed);
    c_moe_base.store(b, std::memory_order_release);

    apply_route=!bypass_route && R>=route.rows && (route.core || route.audit==2) &&
                (batch ? (route.scope!=2 && batch->streams>1) : solo_route && route.scope!=0);
    const int key=R+(kMaxR+1)*((batch?2:0)+(short_ctx?1:0)+(hot.enabled?4:0)+(apply_route?8:0)+(hint_on?16:0));
    bool used_graph = false;
    bool overlapped_accept = false;
    if (chain_dspark && warmed[key]) {
      auto it = graphs_spec.find(key);
      if (it == graphs_spec.end()) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        emit_forward_R(R, true,batch!=nullptr,short_ctx);
        CK(cudaStreamEndCapture(st, &g));
        cudaGraphExec_t exec;
        CK(cudaGraphInstantiate(&exec, g, 0));
        CK(cudaGraphDestroy(g));
        graphs_spec[key] = exec;
        it = graphs_spec.find(key);
      }
      CK(cudaGraphLaunch(it->second, st));
      used_graph = true;
      overlapped_accept = true;
    } else if (auto it = graphs.find(key); it != graphs.end()) {
      CK(cudaGraphLaunch(it->second, st));
      used_graph = true;
    } else if (!warmed[key]) {
      emit_forward_R(R, false,batch!=nullptr,short_ctx);
      warmed[key] = true;
    } else {
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      emit_forward_R(R, false,batch!=nullptr,short_ctx);
      CK(cudaStreamEndCapture(st, &g));
      cudaGraphExec_t exec;
      CK(cudaGraphInstantiate(&exec, g, 0));
      CK(cudaGraphDestroy(g));
      graphs[key] = exec;
      CK(cudaGraphLaunch(exec, st));
    }

    int ds_n = 0;
    if (chain_dspark) {
      if (overlapped_accept) {
        // Layer 39 ALREADY overlapped single-GPU accept(R rows) behind Spark MoE wait! Just adjust start & draft-only!
        k_verify_set_anchor<<<1, 32, 0, st>>>(d_out_ids, d_cur_drafts, n_drafts_in, pos0, d_acc_out,
                                              dspark_local.start_ptr(), dspark_local.d_tok_ptr());
        if (!ds_accept_only) {
          ds_n = dspark_local.launch_draft_only_chained(ds_long, st);
        }
      } else {
        k_verify_prep_dspark<<<1, 32, 0, st>>>(d_out_ids, d_cur_drafts, n_drafts_in, pos0, d_acc_out,
                                               dspark_local.d_count_ptr(), dspark_local.d_pos0_ptr(),
                                               dspark_local.d_tok_ptr());
        ds_n = dspark_local.launch_chained(ds_long, ds_accept_only, st);
      }
      CK(cudaMemcpyAsync(h_acc_out, d_acc_out, sizeof(int), cudaMemcpyDeviceToHost, st));
    }
    uint64_t timing[kLayers*9+3],hint_t[kLayers];
    if (profile_steps) {
      stamp(kLayers*8+2);
      if(hint_on) CK(cudaMemcpyFromSymbolAsync(hint_t,hint_counts,sizeof(hint_t),0,cudaMemcpyDeviceToHost,st));
      CK(cudaMemcpyFromSymbolAsync(timing,profile_ticks,sizeof(timing),0,cudaMemcpyDeviceToHost,st));
    }
    CK(cudaMemcpyAsync(h_out_ids, d_out_ids, (size_t)R * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    while (c_moe_done.load(std::memory_order_acquire) != b) {
      cpu_relax();
    }
    memcpy(out_toks, h_out_ids, (size_t)R * 4);
    if (chain_dspark) {
      if (out_acc) *out_acc = *h_acc_out;
      if (out_ds_n) *out_ds_n = ds_n;
      if (ds_n > 0 && out_ds_toks && out_ds_surv) dspark_local.read_chained(ds_n, out_ds_toks, out_ds_surv);
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (profile_steps) {
      if(hint_on) {
        uint64_t acc=0;
        for(auto n:hint_t)acc+=n;
        fprintf(stderr,"[hits] %d %u %u\n",R,(unsigned)acc,(unsigned)(acc>>32));
      }
      double spans[10]={};
      for(int j=0;j<kLayers*8+2;j++) {
        int k=j<kLayers*8? j%8:j-kLayers*8+8;
        spans[k]+=(timing[j+1]-timing[j])*1.e-6;
      }
      uint64_t routes=0;
      for(int l=0;l<kLayers;l++)routes+=timing[kLayers*8+3+l];
      fprintf(stderr,"[routes] %d %u %u\n",R,(unsigned)routes,(unsigned)(routes>>32));
      fprintf(stderr,"[profile] %d %d %d %.4f",R,ds_n,pos0,ms);
      for(double span:spans) fprintf(stderr," %.4f",span);
      fprintf(stderr,"\n");
    }
    if (used_graph && !chain_dspark && !batch && ms > 3.0 && ms < 80.0) {
      ema_step_ms[R] = 0.85 * ema_step_ms[R] + 0.15 * ms;
    }
    return ms;
  };

  const char* env_chunk = getenv("HYBRID5_PF_ROWS");
  const int pf_rows = env_chunk ? std::clamp(atoi(env_chunk), 16, kPrefillR) : kPrefillR;
  using PfClock = std::chrono::steady_clock;
  extern int hybrid_attn_mode;
  auto fetch_engram=[&](const std::vector<int32_t>& hist_prefix,int pos0,const int32_t* toks,int M,
                        const BatchRows* batch,PfBuffer& b,int mode,uint32_t span=0) {
    if(span&255) {
      // No other GPU work touches the engram records, slot mapping or
      // residual buffers between the early pass and an unchanged group.
      ++seq;
      uint32_t hdr[4]={kOpPrefill,uint32_t(M),0,span};
      memcpy(left.tx_base,hdr,16);
      *(volatile uint64_t*)(left.tx_base+kEngramDownBytes)=seq;
      __sync_synchronize();
      left.post_write(0,left.tx_base,kEngramDownBytes+8);
      right.post_write_lkey(0,left.tx_base,kEngramDownBytes+8,right.fwd_mr->lkey);
      return;
    }
    std::vector<uint32_t> pf_buffer(M * 48);
    uint32_t* eids=pf_buffer.data();
    if (batch) {
      memcpy(eids,batch->eids,M * 48 * sizeof(uint32_t));
      CK(cudaMemcpyAsync(d_slots,batch->slot,M*sizeof(int),cudaMemcpyHostToDevice,st));
    } else {
      // Engram only reads kMaxNgram-1 previous tokens, even at a million positions.
      int back = std::min(pos0, engram::kMaxNgram - 1);
      int32_t tail[kPrefillR + engram::kMaxNgram - 1];
      if (back) std::copy_n(hist_prefix.end()-back,back,tail);
      std::copy_n(toks,M,tail+back);
      if(!images.empty())images.mask(tail,pos0-back,back+M);
      engram::hash_positions(emap, tail, nullptr, back, M, eids);
    }

    ++seq;
    const size_t eids_b = (size_t)M * 48 * 4;
    const size_t eu_b = engram_up_bytes(M);
    const size_t md_b = moe_down_bytes(M);
    const size_t mu_b = moe_up_bytes(M);

    // Clear slot 1 engram-up flags BEFORE sending eids + header
    *(volatile uint64_t*)(left.rx_base + slot_off(1) + eu_b) = 0;
    *(volatile uint64_t*)(right.rx_base + slot_off(1) + eu_b) = 0;
    __sync_synchronize();

    // Write eids to slot 1 once (single-buffer TX!), then header {kOpPrefill, M} + seq to slot 0
    memcpy(left.tx_base + slot_off(1), eids, eids_b);
    left.post_write(1, left.tx_base + slot_off(1), eids_b);
    right.post_write_lkey(1, left.tx_base + slot_off(1), eids_b, right.fwd_mr->lkey);

    uint32_t hdr[4] = {kOpPrefill, (uint32_t)M, uint32_t(mode), span};
    memcpy(left.tx_base, hdr, 16);
    *(volatile uint64_t*)(left.tx_base + kEngramDownBytes) = seq;
    left.post_write(0, left.tx_base, kEngramDownBytes + 8);
    right.post_write_lkey(0, left.tx_base, kEngramDownBytes + 8, right.fwd_mr->lkey);

    // Wait for Engram records on slot 1 from all 4 Sparks, then pack BOTH layers directly on GPU!
    volatile uint64_t* efL = (volatile uint64_t*)(left.rx_base + slot_off(1) + eu_b);
    volatile uint64_t* efR = (volatile uint64_t*)(right.rx_base + slot_off(1) + eu_b);
    while (*efL < seq || *efR < seq) cpu_relax();
    __sync_synchronize();

    k_engram_pack_from_rx_R<<<M, 256, 0, st>>>(left.d_rx_base + slot_off(1), right.d_rx_base + slot_off(1), 0,
                                               b.eq[0], b.es[0]);
    k_engram_pack_from_rx_R<<<M, 256, 0, st>>>(left.d_rx_base + slot_off(1), right.d_rx_base + slot_off(1), 1,
                                               b.eq[1], b.es[1]);

  };
  auto pf_attention=[&](int L,int M,int pos0,const BatchRows* batch,bool short_ctx,bool need_mh,
                        PfBuffer& buf,uint8_t* txL_d,int replay_floor,uint8_t* outq=nullptr,
                        uint8_t* outs=nullptr,cudaEvent_t reusable=nullptr) {
      stamp(16*L+0);
      const auto& w = lw[L];
      bool fresh = (L == 0);

      if (model::engram_layer(L)) {
        int ei = model::engram_index(L);
        dsk::Fp8Seg eseg{w.e_wkv, w.e_skv, d_ekv, kFullEngramN};
        dsk::hybrid_gemm_fp8_p(buf.eq[ei], buf.es[ei], M, &eseg, 1, kEngramK, st);
        // The checkpoint gates off the Engram residual over the entire image span.
        if(txL_d && !images.empty())images.runs(pos0,M,[&](int r,int count,const auto&,int){
          CK(cudaMemset2DAsync(d_ekv+(size_t(r)*5+4)*kDim,5*kDim*2,0,kDim*2,count,st));
        });
        k_engram_apply_5090_R<<<dim3(4, M), 256, 0, st>>>(d_x, d_ekv, w.e_w);
        fresh = true;
      }

      if (need_mh && L >= 37) {
        // Only the final 128 prompt rows feed the drafter. It accepts at most 64 per launch.
        for (int r = batch ? 0 : std::max(0, M - 128); r < M; r += dspark::kMaxHidden) {
          dspark::main_hidden(U(d_x) + (size_t)r * kHcDim, std::min(dspark::kMaxHidden, M-r),
                              L - 37, U(d_pf_main_hidden) + (size_t)r * dspark::kMainK, true, st);
        }
      }

      if (fresh) attn::hc_pre(U(d_x), buf.pm[L & 1], M, nullptr, U(d_yraw), nullptr, st);

      stamp(16*L+1);
      // Attention mHC on side stream sa
      CK(cudaEventRecord(ev_sa_in, st));
      CK(cudaStreamWaitEvent(sa, ev_sa_in, 0));
      attn::hc_partial(U(d_x), M, w.hc_fn[0], 0, kHcDim, d_hc_chunks, d_hc_part, sa);
      attn::hc_finish(d_hc_part, M, w.hc_scale[0], w.hc_base[0], d_apre, d_apost, d_acomb, sa);
      CK(cudaEventRecord(ev_sa_out, sa));

      // RMSNorm + act_quant + gemm_fp8_p(wq_a + wkv)
      dsk::rmsnorm(d_yraw, w.attn_norm, M, kDim, kNormEps, d_y, d_yq, d_ys, st);
      dsk::Fp8Seg aseg[2] = {{w.wqa, w.sqa, d_qa, kQLora}, {w.wkv, w.skv, d_kvx, kHead}};
      dsk::hybrid_gemm_fp8_p(d_yq, d_ys, M, aseg, 2, kDim, st);

      const float2* tab = (L < 2) ? rope_plain : rope_yarn;
      attn::kv_write(U(d_kvx), U(w.kv_norm), d_pos, tab, batch_window(wins[L],batch ? d_slots : nullptr), nullptr, M, st);
      if (model::kv_src(L) && !(replay_floor && L==kEncoder)) {
        int ks = model::kv_slot(L);
        attn::CompressorWeights cw{model::ratio_of(L), U(w.c_wkv), U(w.c_wgate), U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
        dsk::compressor_project_p(U(d_y), cw, d_ckvf, d_cscf, M, st);
        for (int s=0,off=0; s<(batch?batch->streams:1); s++) {
          int end=batch?batch->end[s]:M;
          auto c=ckv[ks];
          auto k=ik[ks];
          auto b=carry[ks];
          if (batch) {
            int slot=batch->slot[off];
            c.cap=k.cap=kBatchContext/model::ratio_of(L);
            c.kv+=slot*c.cap*256;
            c.sc+=slot*c.cap*32;
            k.k+=slot*k.cap*64;
            k.sc+=slot*k.cap*4;
            b.kv+=slot*16*kHead;
            b.score+=slot*16*kHead;
          }
          dsk::compressor_emit_p(d_ckvf+off*kHead, d_cscf+off*kHead, d_pos+off, end-off, cw, b, rope_yarn, c, k, st);
          off=end;
        }
      }

      stamp(16*L+2);
      // q_norm + act_quant + gemm_fp8_p(wq_b [+ ix_wqb])
      attn::q_norm(U(d_qa), U(w.q_norm), U(d_qr), M, st);
      dsk::act_quant(d_qr, M, kQLora, d_qq, d_qs, st);
      dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, d_q, kFullQ}, {w.ix_wqb, w.ix_sqb, d_iqpre, kIdxQ}};
      dsk::hybrid_gemm_fp8_p(d_qq, d_qs, M, qseg, (!short_ctx && model::idx_src(L)) ? 2 : 1, kQLora, st);

      stamp(16*L+3);
      if (short_ctx && model::idx_src(L)) {
        all_live_positions<<<M,kIdxTopk,0,st>>>(d_pos,model::ratio_of(L),buf.keys[model::idx_slot(L)]);
      } else if (model::idx_src(L)) {
        attn::gemv_bf16(U(d_y), M, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, d_wproj, nullptr, true, st);
        int ratio = model::ratio_of(L);
        int islot = model::idx_slot(L);
        int kslot = model::kv_slot(model::kv_source(L));
        if (M >= 128) {
          // Match model/prefill.cu: score dense queries in batches, then reuse layer 20's pool.
          if (model::reindex(L)) {
            attn::IndexScan scan{};
            scan.blocks = d_pool;
            scan.nblocks = kPoolBlocks;
            attn::IndexSel top{kIdxTopk, buf.keys[islot], d_topkey[islot], kIdxTopk};
            attn::index_fused(U(d_iqpre), d_wproj, d_pos, rope_yarn, M, ratio, ik[kslot], scan,
                              kPoolBlocks * 8, d_keys, kPoolBlocks * 8, nullptr, 0, top, {}, pf_counters, false, st);
          } else {
            int scan = std::min(kstride, ((pos0+M)/ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
            attn::index_q_prep(U(d_iqpre), d_wproj, d_pos, rope_yarn, pf_iq, nullptr, M, st);
            dsk::index_topk_p(pf_iq, d_pos, M, ratio, ik[kslot], scan, kIdxBatch, d_keys, kstride,
                              kIdxTopk, buf.keys[islot], d_topkey[islot], L == 20 ? d_bkeys : nullptr,
                              kPoolBlocks, d_pool, d_poolkey, st);
          }
        } else for (int r0 = 0; r0 < M; r0 += kDraftR) {
          int rm = std::min(kDraftR, M - r0);
          attn::IndexSel top{kIdxTopk, buf.keys[islot] + (size_t)r0 * kIdxTopk,
                             d_topkey[islot] + (size_t)r0 * kIdxTopk, kIdxTopk};
          if (model::reindex(L)) {
            attn::index_dense_blocks(U(d_iqpre) + (size_t)r0 * kIdxQ, d_wproj + (size_t)r0 * kIdxHeads, d_pos + r0,
                                     rope_yarn, rm, ratio, ik[kslot], d_pool + (size_t)r0 * kPoolBlocks, kPoolBlocks,
                                     d_keys, kstride, top, d_dense_scratch, true, st);
          } else {
            attn::IndexSel ps = (L == 20)
                                    ? attn::IndexSel{kPoolBlocks, d_pool + (size_t)r0 * kPoolBlocks,
                                                     d_poolkey + (size_t)r0 * kPoolBlocks, kPoolBlocks}
                                    : attn::IndexSel{};
            attn::index_dense(U(d_iqpre) + (size_t)r0 * kIdxQ, d_wproj + (size_t)r0 * kIdxHeads, d_pos + r0, rope_yarn,
                              rm, ratio, ik[kslot], max_ctx / ratio, d_keys, kstride, d_bkeys, kstride / 8, top, ps,
                              d_dense_scratch, true, st);
          }
        }
      }

      stamp(16*L+4);
      // 4-WAY PARALLEL Prefill Sparse Attention across all 64 heads!
      const int kmax = (L < 2) ? 0 : kIdxTopk;
      const int* tk = (L < 2) ? nullptr : buf.keys[model::idx_slot(model::index_source(L))];
      const attn::Compressed cur_ckv =
          (L < 2) ? attn::Compressed{nullptr, nullptr, 0} : ckv[model::kv_slot(model::kv_source(L))];

      CK(cudaEventRecord(ev_ag_in, st));
      for (int g = 0; g < 4; ++g) {
        CK(cudaStreamWaitEvent(sg[g], ev_ag_in, 0));
        for(int s=0,off=0; s<(batch?batch->streams:1); s++) {
          int end=batch?batch->end[s]:M;
          auto win=wins[L];
          auto cmp=cur_ckv;
          if(batch) {
            int slot=batch->slot[off];
            win.mask=kBatchWindow-1;
            win.kv+=slot*kBatchWindow*kHead;
            win.sc+=slot*kBatchWindow*(kHead/32);
            if (L>=2) {
              cmp.cap=kBatchContext/model::ratio_of(L);
              cmp.kv+=slot*cmp.cap*256;
              cmp.sc+=slot*cmp.cap*32;
            }
          }
          size_t start=((size_t)off*4+g)*8192;
          dsk::sparse_attn_p(U(d_q)+start, d_pos+off, end-off, tab, win, cmp, tk?tk+off*kIdxTopk:nullptr, kmax,
                             w.sink+g*16, U(d_o)+start, sg[g], L>=kEncoder ? replay_floor : 0);
          off=end;
        }
        CK(cudaEventRecord(ev_ag_out[g], sg[g]));
      }
      for (int g = 0; g < 4; ++g) CK(cudaStreamWaitEvent(st, ev_ag_out[g], 0));


      stamp(16*L+5);
      // Output projection GEMMs: gemm_woa_p + gemm_fp8_p(wo_b)
      dsk::hybrid_gemm_woa_p(d_o, M, w.woa, w.soa, kFullO, kWoaK, kOGroupRows, nullptr, d_oq, d_os, st);
      dsk::Fp8Seg bseg{w.wob, w.sob, d_sub, kDim};
      dsk::hybrid_gemm_fp8_p(d_oq, d_os, M, &bseg, 1, kFullO, st);

      CK(cudaStreamWaitEvent(st, ev_sa_out, 0));
      stamp(16*L+6);
      post_pre(d_sub,d_x,d_apost,d_acomb,d_apre,M,buf.mid,d_yraw,st);

      // FFN mHC on side stream sa
      CK(cudaEventRecord(ev_sa_in, st));
      CK(cudaStreamWaitEvent(sa, ev_sa_in, 0));
      attn::hc_partial(U(buf.mid), M, w.hc_fn[1], 0, kHcDim, d_hc_chunks, d_hc_part, sa);
      attn::hc_finish(d_hc_part, M, w.hc_scale[1], w.hc_base[1], buf.pm[(L + 1) & 1], buf.post, buf.comb, sa);
      CK(cudaEventRecord(ev_sa_out, sa));

      stamp(16*L+7);
      // Router GEMM + TopK + Single-Buffer Pack MoE Down for M rows
      if(reusable)CK(cudaStreamWaitEvent(st,reusable,0));
      dsk::rmsnorm(d_yraw,w.ffn_norm,M,kDim,kNormEps,d_y,outq?outq:d_yq,outs?outs:d_ys,st);
      dsk::hybrid_gemm_bf16_p(d_y, M, w.gate, kExperts, kDim, d_gl, st);
      dsk::router_topk(d_gl, w.gate_bias, M, kExperts, d_ridx, d_rwts, kRouteScale, st);
      if(txL_d && !images.empty())images.runs(pos0,M,[&](int r,int count,const auto&,int){
        dsk::router_topk(d_gl+r*kExperts,w.vision_bias,count,kExperts,
                         d_ridx+r*kTopK,d_rwts+r*kTopK,kRouteScale,st);
      });
      stamp(16*L+8);
      if(txL_d) k_pack_moe_single_R<<<32, 256, 0, st>>>(d_yq, d_ys, d_ridx, d_rwts, txL_d, M);
      stamp(16*L+9);
  };
  auto pf_shared=[&](int L,int M,PfBuffer& buf,uint8_t* q=nullptr,uint8_t* scales=nullptr) {
      const auto& w=lw[L];
      // Shared Expert Tensor-Core GEMM on 5090 in parallel with 4x Spark moe_prefill!
      dsk::hybrid_gemm_fp8_swiglu_p(q?q:d_yq,scales?scales:d_ys,M,w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kFullInter, kDim, d_shq, d_shs, st);
      dsk::Fp8Seg sh2{w.sh_w2, w.sh_s2, buf.sh, kDim};
      dsk::hybrid_gemm_fp8_p(d_shq, d_shs, M, &sh2, 1, kFullInter, st);

      stamp(16*L+10);
  };
  auto run_prefill_chunk = [&](const std::vector<int32_t>& hist_prefix, int pos0, const int32_t* toks, int M,
                               bool need_head, bool need_mh, int32_t* last_tok_out, const BatchRows* batch = nullptr, int replay_floor=0, int begin=0, int end=kLayers) {
    const auto pf_begin = PfClock::now();
    if(M>kBatchRows)hot.borrow();
    if(const char* f=getenv("HYBRID5_LOCAL_PLAN")){
      std::ifstream in(f);
      in>>hybrid_attn_mode;
    }
    double remote_ms = 0;
    if(replay_floor && (pos0!=replay_floor || M!=128 || batch))DIE("invalid CED replay");
    const bool early=(begin || end!=kLayers);
    if(early && (pos0 || replay_floor || M<16 || M>(batch?kBatchRows:63) || begin<0 || begin>=end ||
       end>kLayers || (begin?end!=kLayers || begin>8:end>8 || need_mh || need_head))) DIE("invalid early prefill");
    fetch_engram(hist_prefix,pos0,toks,M,batch,live_pf,replay_floor?2:0,early?uint32_t(begin+256*end):0);
    const auto pf_eng=PfClock::now();
    const size_t md_b=moe_down_bytes(M), mu_b=moe_up_bytes(M);
    int32_t pos_arr[kPrefillR];
    for (int r = 0; r < M; ++r) pos_arr[r] = batch ? batch->pos[r] : pos0 + r;
    bool short_ctx = *std::max_element(pos_arr,pos_arr+M) < kIdxTopk && !getenv("HYBRID5_FULL_INDEX");
    CK(cudaMemcpyAsync(d_toks, toks, (size_t)M * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pos, pos_arr, (size_t)M * 4, cudaMemcpyHostToDevice, st));
    if(!begin && !replay_floor)k_embed_R<<<M, 256, 0, st>>>(d_embed, d_toks, d_x, d_pm[0]);
    // d_y is scratch until the first layer. Copy each learned row just once
    // across PCIe, then replicate it into all four hyperconnections.
    if(!images.empty())images.runs(pos0,M,[&](int r,int count,const auto& span,int offset){
      CK(cudaMemcpyAsync(d_y,span.values.data()+size_t(offset)*kDim,
                         size_t(count)*kDim*2,cudaMemcpyHostToDevice,st));
      for(int c=0;c<kHc;c++)
        CK(cudaMemcpy2DAsync(d_x+(size_t(r)*kHc+c)*kDim,kHcDim*2,d_y,kDim*2,
                             kDim*2,count,cudaMemcpyDeviceToDevice,st));
    });

    uint8_t* txL = left.tx_base + slot_off(1);
    uint8_t* txR = right.tx_base + slot_off(1);
    uint8_t* txL_d = left.d_tx_base + slot_off(1);
    uint8_t* txR_d = right.d_tx_base + slot_off(1);
    uint8_t* rxL = left.rx_base + slot_off(1);
    uint8_t* rxR = right.rx_base + slot_off(1);
    uint8_t* rxL_d = left.d_rx_base + slot_off(1);
    uint8_t* rxR_d = right.d_rx_base + slot_off(1);

    for (int L=replay_floor?kEncoder:begin; L<end; ++L) {
      pf_attention(L,M,pos0,batch,short_ctx,need_mh,live_pf,txL_d,replay_floor);
      CK(cudaStreamSynchronize(st));

      const auto remote_begin = PfClock::now();
      // Clear RX flags BEFORE sending Layer L MoE down on slot 1 (single-buffer TX!)
      const uint64_t want = ++seq;
      *(volatile uint64_t*)(rxL + mu_b) = 0;
      *(volatile uint64_t*)(rxR + mu_b) = 0;
      *(volatile uint64_t*)(txL + md_b) = want;
      __sync_synchronize();
      left.post_write(1, txL, md_b + 8);
      right.post_write_lkey(1, txL, md_b + 8, right.fwd_mr->lkey);

      pf_shared(L,M,live_pf);
      // Wait for both Spark branches to return bf16 MoE sums on slot 1
      volatile uint64_t* mfL = (volatile uint64_t*)(rxL + mu_b);
      volatile uint64_t* mfR = (volatile uint64_t*)(rxR + mu_b);
      while (*mfL < want || *mfR < want) cpu_relax();
      __sync_synchronize();

      remote_ms += std::chrono::duration<double,std::milli>(PfClock::now()-remote_begin).count();
      stamp(16*L+11);
      int n = M * kDim;
      if constexpr (kMoeUpBf16) {
        k_sum_coord_bf16_sh<<<(n + 255) / 256, 256, 0, st>>>(reinterpret_cast<const bf16*>(rxL_d),
                                                             reinterpret_cast<const bf16*>(rxR_d), d_sh_out, d_sub, n);
      } else {
        k_sum_coord_f32_sh<<<(n + 255) / 256, 256, 0, st>>>(reinterpret_cast<const float*>(rxL_d),
                                                            reinterpret_cast<const float*>(rxR_d), d_sh_out, d_sub, n);
      }
      if (L == end - 1) {
        k_zero_rx_flags_5090<<<1, 2*kMaxR, 0, st>>>(left.d_rx_base, right.d_rx_base);
      }
      stamp(16*L+12);
      CK(cudaStreamWaitEvent(st, ev_sa_out, 0));
      post_pre(d_sub,d_mid,d_fpost,d_fcomb,d_pm[(L+1)&1],M,d_x,d_yraw,st);
      stamp(16*L+13);
    }

    if (need_head && last_tok_out) {
      // Only score the last row of each session. Sampling uses its absolute position.
      int rows=batch?batch->streams:1;
      if (batch) {
        for (int i=0;i<rows;i++) {
          int r=batch->end[i]-1;
          CK(cudaMemcpyAsync(d_y+i*kDim,d_yraw+r*kDim,kDim*sizeof(bf16),cudaMemcpyDeviceToDevice,st));
          CK(cudaMemcpyAsync(d_slots+i,d_pos+r,4,cudaMemcpyDeviceToDevice,st));
        }
      }
      dsk::GemvCfg chead{2,1,16,true,true};
      for(int base=0;base<rows;base+=kDraftR) {
        int n=std::min(kDraftR,rows-base);
        const bf16* yptr=batch?d_y+base*kDim:d_yraw+(size_t)(M-1)*kDim;
        const int* pos=batch?d_slots+base:d_pos+M-1;
        dsk::rmsnorm(yptr,d_norm_w,n,kDim,kNormEps,d_hfin,nullptr,nullptr,st);
        dsk::gemv_fp8w_f32(d_hfin,n,d_head8,d_head8s,kVocab,kDim,d_cert_clog,dsk::GemvCfg{2,1,8},st);
        CK(cudaMemsetAsync(d_cert_mask,0,kVocab/16,st));
        k_cert_prep_5090<false><<<n,1024,0,st>>>(d_cert_clog,d_hfin,d_cert_B,n,d_logits,d_cert_mask,pos);
        dsk::gemv_bf16x_norm_masked(yptr,d_norm_w,kNormEps,n,d_head_coded,kVocab,kDim,d_logits,chead,d_cert_mask,st);
        k_argmax_vocab_R<false><<<n,1024,0,st>>>(d_logits,d_out_ids+base,d_out_vals,pos);
      }
      CK(cudaMemcpyAsync(h_out_ids,d_out_ids,rows*4,cudaMemcpyDeviceToHost,st));
    }
    CK(cudaStreamSynchronize(st));
    if (M >= 64 && pos0 < 8192) {
      if(profile_steps) {
        uint64_t times[kLayers*16];
        CK(cudaMemcpyFromSymbol(times,profile_ticks,sizeof(times)));
        for(int a=0;a<kLayers;a+=20) {
          fprintf(stderr,"[pfparts] %d %d %d",M,pos0,a);
          for(int i=0;i<13;i++) {
            double ms=0;
            for(int l=a;l<a+20;l++)ms+=(times[l*16+i+1]-times[l*16+i])*1.e-6;
            fprintf(stderr," %.3f",ms);
          }
          fprintf(stderr,"\n");
        }
      }
      double total = std::chrono::duration<double,std::milli>(PfClock::now()-pf_begin).count();
      double eng = std::chrono::duration<double,std::milli>(pf_eng-pf_begin).count();
      fprintf(stderr,"[pf] pos=%d M=%d total=%.2f eng=%.2f remote=%.2f local=%.2f ms\n",pos0,M,total,eng,remote_ms,total-eng-remote_ms);
    }
    if (need_head && last_tok_out) std::copy_n(h_out_ids,batch?batch->streams:1,last_tok_out);
  };

#include "pipe_coord.inc"

  auto reset_kv = [&](bool batch=false) {
    int ring=batch?live_windows:kMainRing;
    int states=batch?kBatchSize:1;
    for (int L = 0; L < kLayers; ++L) {
      CK(cudaMemsetAsync(wins[L].kv, 0, (size_t)ring * kHead, st));
      CK(cudaMemsetAsync(wins[L].sc, 0, (size_t)ring * (kHead / 32), st));
    }
    for (int k = 0; k < 4; ++k) {
      CK(cudaMemsetAsync(carry[k].kv, 0, states * 16 * kHead * sizeof(float), st));
      CK(cudaMemsetAsync(carry[k].score, 0, states * 16 * kHead * sizeof(float), st));
    }
    CK(cudaStreamSynchronize(st));
  };

  // Start local JSON-lines TCP server
  int srv = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, 4);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(listen_port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (bind(srv, (sockaddr*)&addr, sizeof addr)) DIE("bind 127.0.0.1:%d failed", listen_port);
  listen(srv, 64);
  fprintf(stderr, "[5090] READY! Listening on 127.0.0.1:%d (CUDA Graph + DSpark 14B Speculative)\n", listen_port);
  fflush(stderr);

  std::vector<int32_t> cached_hist;
  int cache_floor=0;
  bool cached_spec=false;
  CopyDrafter copy_drafter;

#include "batch_loop.inc"

  while (true) {
    hot.quantum_mib=0;
    Client client;
    if(resuming.fd>=0){client=std::move(resuming);resuming=Client{};}
    else if(pending.empty())client=incoming.valid()?incoming.get():read_client(srv);
    else {client=std::move(pending.front());pending.pop_front();}
    if(client.fd==-2) break;
    if(client.fd<0) continue;
    if(client.disconnected()){close(client.fd);continue;}
    const bool resumed=client.generated!=0;
    tune_decode();
    configure_route();
    configure_hint();
    solo_route=false;
    int early_layers=0;
    double early_ms=0.;
    if(!resumed && batch_size>1 && client.eligible()) {
      std::vector<Client> group;
      int count=client.req.prompt_ids.size();
      group.push_back(std::move(client));
      auto admission=PfClock::now();
      auto deadline=admission+std::chrono::milliseconds(batch_wait_ms);
      const bool queue_log=getenv("HYBRID5_LOCAL_QUEUE_LOG")!=nullptr;
      int grace=0,budget=0,group_limit=0;
      if(const auto* path=getenv("HYBRID5_LOCAL_BATCH");path && pending.empty() && batch_wait_ms>=6) {
        std::ifstream in(path);
        if(!(in>>grace>>budget>>group_limit) || grace<0 || grace>3 ||
            budget<3 || budget>12 || grace+budget>batch_wait_ms ||
            group_limit<0 || group_limit>kBatchRows)budget=0;
      }
      // When probing, return at the first quiet interval and hand the
      // remainder of the unchanged admission window to a CPU collector.
      auto collect=[&](bool probe) {
        while((int)group.size()<batch_size && pending.empty()) {
          auto left=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-PfClock::now()).count();
          pollfd pfd{srv,POLLIN,0};
          int ready=poll(&pfd,1,std::max(0,probe?std::min(grace,(int)left):(int)left));
          if(ready<=0)return probe && !ready && left>grace;
          auto next=read_client(srv);
          if(queue_log)fprintf(stderr,"[additional] %zu %d %.4f\n",group.size(),next.eligible(),
              std::chrono::duration<double,std::milli>(PfClock::now()-admission).count());
          if(next.fd==-1)continue;
          if(!next.eligible() || next.req.prompt_ids.size()+count>kBatchRows) {
            pending.push_back(std::move(next));
            break;
          }
          count+=next.req.prompt_ids.size();
          group.push_back(std::move(next));
        }
        return false;
      };
      int prepared=0;
      if(collect(budget>0)) {
        const bool single=group.size()==1;
        auto& req=group.front().req;
        int common=count>=32?8:2;
        auto may_reuse=[&](const std::vector<int32_t>& ids){
          return req.cache && int(ids.size())>=common &&
                 std::equal(ids.begin(),ids.begin()+common,req.prompt_ids.begin());
        };
        bool warm=false;
        if(single){
          warm=may_reuse(cached_hist);
          for(auto& slot:slots)warm|=may_reuse(slot.ids);
        }
        int available=std::chrono::duration_cast<std::chrono::microseconds>(deadline-PfClock::now()).count();
        int layers=std::clamp(std::min(available,1000*budget)/(1490+25*count),0,8);
        const bool suitable=single?(count<64 && count<=pf_rows && !warm && !getenv("HYBRID5_KEEP_TINY_PREFIX"))
                                  :(count<=group_limit);
        if(layers && suitable) {
          // Copy the prefix and all slot metadata before letting the receiver
          // change the client vector. No CUDA calls run on the collector.
          BatchRows shape;
          int32_t input[kBatchRows];
          int rows=count;
          prepared=(int)group.size();
          for(int slot=0;slot<prepared;slot++){
            const auto& ids=group[slot].req.prompt_ids;
            std::copy(ids.begin(),ids.end(),input+shape.n);
            shape.add(slot,ids.data(),0,ids.size(),emap);
          }
          if(shape.n!=rows)DIE("wrong early admission size");
          std::thread receiver([&]{collect(false);});
          auto before=PfClock::now();
          reset_kv(!single);
          run_prefill_chunk({},0,input,rows,false,false,nullptr,single?nullptr:&shape,0,0,layers);
          early_ms=std::chrono::duration<double,std::milli>(PfClock::now()-before).count();
          receiver.join();
          if((int)group.size()==prepared)early_layers=layers;
          if(queue_log)fprintf(stderr,"[partial] %d %d %d %d %.4f\n",prepared,rows,layers,early_layers,early_ms);
        } else collect(false);
      }
      if(queue_log)fprintf(stderr,"[admission] %zu %zu %d %.4f %.4f\n",group.front().req.prompt_ids.size(),
          group.size(),early_layers,early_ms,std::chrono::duration<double,std::milli>(PfClock::now()-admission).count());
      // A changed group resets its KV state and computes the full prompt.
      if(group.size()>1) {run_batch(group,early_layers,early_layers?early_ms:0.);continue;}

      client=std::move(group.front());
    }
    int cfd=client.fd;
    Req& req=client.req;
    images=std::move(req.images);
    if(!images.empty()){
      bool ready=true;
      for(int l=0;l<kLayers;l++)ready &= lw[l].vision_bias!=nullptr;
      if(!ready){
        constexpr char error[]="{\"error\":\"missing vision routing weights\"}\n";
        client.send_all(error,sizeof(error)-1);
        close(cfd);
        images={};
        continue;
      }
      req.copy_spec=false;
    }

    int n_prompt = resumed?client.original:(int)req.prompt_ids.size();
    std::vector<int32_t> hist;
    if(resumed){
      hist=std::move(req.prompt_ids);
      hist.pop_back(); // the last token is still the next verifier input
      req.prompt_ids.assign(hist.begin(),hist.begin()+n_prompt);
    }
    req.max_tokens = std::min(req.max_tokens, max_ctx - n_prompt - kDraftR);
    const float inv = req.temperature > 0 ? 1.0f / req.temperature : 0.0f;
    const SpecPolicy policy=SpecPolicy::load();
    Sampling sample{req.seed, inv, inv / policy.temperature};
    CK(cudaMemcpyToSymbolAsync(sampler,&sample,sizeof(sample),0,cudaMemcpyHostToDevice,st));
    // Prefix KV cache lookup.
    auto calc_lcp = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
      int lim = std::min((int)a.size(), (int)b.size());
      int k = 0;
      while (k < lim && a[k] == b[k]) ++k;
      return k;
    };
    int pf_start = resumed?client.cached:0;
    int shared=pf_start;
    if(!resumed){
    int lcp_cur = images.shared(cached_images,calc_lcp(cached_hist, req.prompt_ids));
    int cur_tail = (int)cached_hist.size() - lcp_cur;
    if ((!req.spec || cached_spec) && lcp_cur>=2 && cur_tail<=120) {
      int raw=std::min(lcp_cur,n_prompt-1);
      // A continuation consumes the entire state, including an odd last row.
      // An edited suffix may need to regenerate the last compressor group.
      pf_start=(cur_tail==0 && raw==lcp_cur) ? raw : std::max(0,(raw-(cur_tail>14?2:0))&~1);
      if(pf_start<cache_floor) pf_start=0;
    }
    Snapshot* best=nullptr;
    for(auto& slot:slots) {
      int n=slot.ids.size();
      if(n>pf_start && n<n_prompt && (!req.spec || slot.spec) &&
         slot.pictures.shared(images,n)==n &&
         std::equal(slot.ids.begin(),slot.ids.end(),req.prompt_ids.begin())) {
        best=&slot;
        pf_start=n;
      }
    }
    // A tiny shared prefix must not force a long new suffix onto the serial tree.
    // Evaluate snapshots first. Keep real warm turns on the continuation path.
    shared = pf_start;
    if (!req.cache || (pf_start > 0 && !getenv("HYBRID5_KEEP_TINY_PREFIX") &&
         ((pf_start<8 && n_prompt>=32) || (n_prompt>=384 && pf_start<=n_prompt/8 && !getenv("HYBRID5_NO_RING"))))) {
      pf_start=0;
      best=nullptr;
    }
    if(early_layers && (best || pf_start || n_prompt<16 || n_prompt>=64))DIE("unexpected prefill resume");
    if(best) {
      transfer_snapshot(*best,false);
      cache_floor=pf_start;
    } else if(!pf_start) {
      if(!early_layers)reset_kv();
      if(req.spec) dspark_local.reset(st);
      cache_floor=0;
    }

    } else cache_floor=client.floor;
    hist.reserve(req.prompt_ids.size() + req.max_tokens + 8);
    if(!resumed)hist.assign(req.prompt_ids.begin(),req.prompt_ids.begin()+pf_start);
    int32_t sampled[kMaxR] = {};

    if (req.spec && req.copy_spec && (!req.prediction_ids.empty() || policy.suffix>=0)) {
      copy_drafter.build(req.prompt_ids, req.prediction_ids);
    }

    auto write_all = [&](const std::string& s) -> bool {
      const char* p = s.data();
      size_t rem = s.size();
      while (rem > 0) {
        ssize_t n = write(cfd, p, rem);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        rem -= (size_t)n;
      }
      return true;
    };

    auto t_pf0 = std::chrono::steady_clock::now();
    // Batched Tensor-Core Prefill (M <= kPrefillR) for long prompts + R <= 8 CUDA-Graph tail;
    // Save a prefix snapshot before the final assistant marker.
    int pf_start_ds = std::max(pf_start, n_prompt - 128);
    // Packed, ring and pipelined kernels handle text only. They may still
    // accelerate a long text prefix before the first screenshot.
    const int text_end=images.text_prefix(n_prompt);
    int snap_target = (req.cache && n_prompt >= 64) ? ((n_prompt - 2) & ~1) : -1;
    if(!images.empty() && snap_target>0){
      const auto& last_image=images.spans.back();
      if(snap_target<last_image.start+last_image.count)snap_target=-1;
    }
    bool snap_saved = false;
    int32_t first_tok = resumed?client.last:0;
    int32_t cur_drafts[7] = {};
    float cur_surv[7] = {};
    int cur_n_avail = 0;
    double dspark_ms = client.draft_ms;
    const int ds_max = std::min(req.max_drafts, dspark_local.max_drafts());

    int prefix=pf_start,pipe_prefix=0;
    bool track=getenv("HYBRID5_LOCAL_TIMELINE")!=nullptr;
    auto stamp_ms=[&]() {return std::chrono::duration<double,std::milli>(PfClock::now()-t_pf0).count();};
    double got=0,done=0,issued=0,last=0,cache_time=0;
    if(!resumed){
    if (!pf_start && pipe_min && text_end>=pipe_min && text_end>=4*3072+132 && !getenv("HYBRID5_FULL_PREFILL")) {
      if(const auto* path=getenv("HYBRID5_LOCAL_FAST")) {
        int small=0;
        std::ifstream in(path);
        if((in>>small) && small>=4 && small<=256)hot.quantum_mib=small;
      }
      hot.borrow();
      if(track)got=stamp_ms();
      prefix=pipe_prefix=encode_prefix(req.prompt_ids,hist,images.empty()?(snap_target>0?snap_target:n_prompt):(text_end&~1))-128;
      // d_x and d_yraw hold the final 128 encoder states. The loop below
      // only runs layers 20..39 and commits these 128 tokens to history once.
      hist.resize(prefix);
      cache_floor=prefix+128;
      if(track)done=stamp_ms();
      hot.upload();
      if(track)issued=stamp_ms();
    } else if (!pf_start && text_end>=384 && !getenv("HYBRID5_NO_RING")) {
      // CED exports the final decoder window and DSpark features. Full mode computes its own tail.
      bool ced=!getenv("HYBRID5_FULL_PREFILL");
      prefix=ced ? ((text_end-2)&~15) : ((text_end-128)&~255);
      cache_floor=prefix;
      ++seq;
      size_t bytes=(ced?128ull*15360*2:0)+40ull*128*528 + (size_t)prefix*5/2*356 + 4*2*16*512*4;
      if(bytes+8>kExportBytes) DIE("ring export exceeds transport capacity");
      auto* src=left.rx_base+slot_off(1);
      auto* ack=(volatile uint64_t*)(src+bytes);
      auto* done=(volatile uint64_t*)(right.rx_base+slot_off(1));
      *ack=0; *done=0;
      auto* payload=left.tx_base+slot_off(1);
      memcpy(payload,req.prompt_ids.data(),prefix*4);
      unsigned ax=0,rs=0,domain=0,chunk=128,rows=16384;
      if (const char* f=getenv("HYBRID5_BRIDGE_PLAN")) {
        std::ifstream input(f);
        unsigned a,b,d,k;
        if((input>>a>>b>>d>>k) && a<=50 && b<=50 && d<=1 && k>=64 && k<=512) {
          ax=a;rs=b;domain=d;chunk=k;
          unsigned m;
          if((input>>m) && m%256==0 && m>=1024 && m<=18432)rows=m;
        }
      }
      const uint32_t cfg=ax|(rs<<8)|(domain<<16)|(chunk<<20);
      uint32_t header[4]={kOpRing,(uint32_t)prefix,(uint32_t)ced|(rows<<1),cfg};
      memcpy(left.tx_base,header,16);
      *(volatile uint64_t*)(left.tx_base+kEngramDownBytes)=seq;
      __sync_synchronize();
      left.post_write(1,payload,prefix*4);
      right.post_write_lkey(1,payload,prefix*4,right.fwd_mr->lkey);
      left.post_write(0,left.tx_base,kEngramDownBytes+8);
      right.post_write_lkey(0,left.tx_base,kEngramDownBytes+8,right.fwd_mr->lkey);
      while(*ack!=seq || *done!=seq)cpu_relax();
      __sync_synchronize();
      size_t offset=0;
      auto take=[&](void* dst,size_t count){
        CK(cudaMemcpyAsync(dst,src+offset,count,cudaMemcpyHostToDevice,st));
        offset+=count;
      };
      int start=(prefix-128)&(kMainRing-1), first=std::min(128,kMainRing-start);
      auto window=[&](uint8_t* ptr,int stride){
        take(ptr+start*stride,first*stride);
        if(first<128)take(ptr,(128-first)*stride);
      };
      for(auto& w:wins){window(w.kv,512);window(w.sc,16);}
      for(int k=0;k<4;k++){
        int count=prefix/(k==3?1:2);
        take(ckv[k].kv,count*256);take(ckv[k].sc,count*32);
        take(ik[k].k,count*64);take(ik[k].sc,count*4);
        take(carry[k].kv,16*512*4);take(carry[k].score,16*512*4);
      }
      if(ced) {
        take(d_pf_main_hidden,128ull*dspark::kMainK*2);
        if(req.spec) for(int r=0;r<128;r+=kDraftR) {
          CK(cudaMemcpyAsync(d_main_hidden,d_pf_main_hidden+(size_t)r*dspark::kMainK,
                             (size_t)kDraftR*dspark::kMainK*2,cudaMemcpyDeviceToDevice,st));
          dspark_local.accept(U(d_main_hidden),kDraftR,prefix-128+r,st);
        }
      }
      if(offset!=bytes) DIE("ring cache size");
      k_zero_rx_flags_5090<<<1, 2*kMaxR,0,st>>>(left.d_rx_base,right.d_rx_base);
      CK(cudaStreamSynchronize(st));
      hist.assign(req.prompt_ids.begin(),req.prompt_ids.begin()+prefix);
      if (prefix==snap_target) {
        save_kv_snapshot(hist,req.spec);
        snap_saved=true;
      }
      fprintf(stderr,"[ring7] prefix=%d bytes=%zu time=%.2f ms\n",prefix,bytes,
              std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t_pf0).count());
    }
    for (int i = prefix; i < n_prompt;) {
      int next_stop = n_prompt;
      if (snap_target > i && snap_target < next_stop) next_stop = snap_target;
      int span = next_stop - i;

      bool image_tail=false;
      if(span<16)images.runs(i,span,[&](int,int,const auto&,int){image_tail=true;});
      if (span >= 16 || image_tail) {
        int M = (pipe_prefix && i==pipe_prefix)?128:std::min(pf_rows,span);
        // Avoid paying another 40 small MoE launches for a very short tail.
        if ((!pipe_prefix || i!=pipe_prefix) && span > pf_rows && span - pf_rows < 512 && pf_rows >= 1024)
          M = ((span / 2 + 63) / 64) * 64;
        if(!images.empty() && M>=32 && span>M && span-M<16)M-=16;
        bool is_final = (i + M == n_prompt);
        bool need_mh = (req.spec && i + M > pf_start_ds);
        run_prefill_chunk(hist, i, req.prompt_ids.data() + i, M, is_final, need_mh, &first_tok,nullptr,i==pipe_prefix?pipe_prefix:0,early_layers);
        for (int r = 0; r < M; ++r) hist.push_back(req.prompt_ids[i + r]);
        if (need_mh) {
          int r_lo = std::max(0, pf_start_ds - i);
          for (int r0 = r_lo; r0 < M;) {
            int cnt = std::min(kDraftR, M - r0);
            CK(cudaMemcpyAsync(d_main_hidden, d_pf_main_hidden + (size_t)r0 * dspark::kMainK,
                               (size_t)cnt * dspark::kMainK * 2, cudaMemcpyDeviceToDevice, st));
            auto td0 = std::chrono::steady_clock::now();
            if (is_final && r0 + cnt == M) {
              cur_n_avail =
                  dspark_local.accept_and_draft(U(d_main_hidden), cnt, i + r0, first_tok, false, st, cur_drafts,
                                                cur_surv);
            } else {
              dspark_local.accept(U(d_main_hidden), cnt, i + r0, st);
            }
            dspark_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            r0 += cnt;
          }
        }
        i += M;
        if(track)last=stamp_ms();
      } else {
        int R = std::min(kDraftR, span);
        if (req.spec && i < pf_start_ds && i + R > pf_start_ds) R = pf_start_ds - i;
        run_step_R(hist, i, req.prompt_ids.data() + i, R, sampled);
        for (int r = 0; r < R; ++r) hist.push_back(req.prompt_ids[i + r]);
        first_tok = sampled[R - 1];
        if (req.spec && i + R > pf_start_ds) {
          auto td0 = std::chrono::steady_clock::now();
          if (i + R == n_prompt) {
            cur_n_avail =
                dspark_local.accept_and_draft(U(d_main_hidden), R, i, first_tok, false, st, cur_drafts, cur_surv);
          } else {
            dspark_local.accept(U(d_main_hidden), R, i, st);
          }
          double dm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
          dspark_ms += dm;
          if (i + R == n_prompt && dm > 0.2 && dm < 20.0) ema_dspark_ms = 0.85 * ema_dspark_ms + 0.15 * dm;
        }
        i += R;
      }

      if (req.cache && !snap_saved && snap_target > 0 && i == snap_target) {
        auto saved=track?stamp_ms():0.;
        save_kv_snapshot(hist,req.spec);
        if(track)cache_time=stamp_ms()-saved;
        snap_saved = true;
      }
    }
    }
    double pf_ms = resumed?client.pf_ms:early_ms+std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

    if(track && pipe_prefix)fprintf(stderr,"[timeline] %d %d %d %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n",
           n_prompt,req.max_tokens,int(hot.quantum_mib>0),got,done-got,issued-done,last-issued,cache_time,
           pf_ms-last-cache_time,pf_ms);
    int n_gen = client.generated;
    int steps = client.steps;
    int total_drafted = client.proposed;
    int total_accepted = client.accepted;
    int copy_steps = client.copies;
    bool stopped = false;
    double row_ms_sum[kMaxR + 1] = {};
    int row_ms_cnt[kMaxR + 1] = {};

    // Emit first token (from prefill)
    if (!resumed && req.max_tokens > 0) {
      ++n_gen;
      if (!write_all("{\"token\":" + std::to_string(first_tok) + "}\n")) stopped = true;
      if (first_tok == 1) stopped = true;
    }

    solo_route=req.prediction_ids.empty() && req.spec && route.scope!=0 &&
               (route.audit!=2 || req.temperature==0);
    if(solo_route && route.audit)begin_audit();
    auto t_dec0 = resumed?client.decode:PfClock::now();
    int cur_pos = hist.size();
    int32_t bonus_tok = first_tok;
    int prev_acc = 0;
    int copy_wide_cap = 15;
    SpanEdits span_edits;
    const int max_copy = getenv("HYBRID5_COPY_ROWS") ? std::clamp(atoi(getenv("HYBRID5_COPY_ROWS")),8,kMaxR) : kMaxR;

    bool handed_off=false;
    const int reservation=h5cb::Pages::need(n_prompt,req.max_tokens);
    const bool poll_solo=images.empty() && continuous() && reservation<kBatchSize;
    while (!stopped && n_gen < req.max_tokens && cur_pos + kDraftR < max_ctx) {
      if(poll_solo && arrival() && fits_after(reservation)){
        // The bonus was sent exactly once. Its KV is produced on the next step.
        client.original=n_prompt;client.pages=reservation;client.cached=pf_start;
        client.pf_ms=pf_ms;client.decode=t_dec0;client.draft_ms=dspark_ms;
        client.last=bonus_tok;client.generated=n_gen;client.steps=steps;
        client.copies=copy_steps;client.proposed=total_drafted;client.accepted=total_accepted;
        client.floor=cache_floor;
        client.approximate|=solo_route && route.core;
        hist.push_back(bonus_tok);
        req.prompt_ids=std::move(hist);
        move_ring(cur_pos,0,kMainRing,0,kBatchWindow);
        std::vector<Client> live;
        live.emplace_back(std::move(client));
        run_continuous(live);
        handed_off=true;
        break;
      }
      int n_drafts = 0;
      bool used_copy = false;
      int32_t active_drafts[7] = {};

      // Verify copy proposals on the same graph family as ordinary decode.
      if (req.spec && req.copy_spec && (!req.prediction_ids.empty() || policy.suffix>=0)) {
        int cap = std::min(ds_max, std::max(0, req.max_tokens - n_gen - 1));
        int wcap = std::min(std::min(max_copy-1,copy_wide_cap),
                            std::min(kMaxR - 1, std::min(max_ctx - cur_pos - 2, std::max(0, req.max_tokens - n_gen - 1))));
        // Explicit predictions may fill the full target graph.
        const bool use_suffix=req.prediction_ids.empty() && policy.suffix>0;
        int ask_k = req.prediction_ids.empty() || getenv("HYBRID5_STRICT_COPY") ? cap : std::max(cap, wcap);
        if(use_suffix && cap>=3 && !getenv("HYBRID5_STRICT_COPY"))
          ask_k=std::max(cap,std::min(policy.max_copy,wcap));
        if (ask_k >= 3) {
          int32_t wide_drafts[kMaxR];
          // Explicit predictions and sampling keep their original paths.
          // The opt-in edit policy falls back to the neural draft on a miss.
          const bool edit_enabled=policy.edit && use_suffix && req.temperature==0.f;
          int k_copy=0;
          if(edit_enabled)
            k_copy=span_edits.draft(req.prompt_ids,copy_drafter.prompt4,hist,bonus_tok,ask_k,wide_drafts,
                                    cur_drafts,cur_surv,cur_n_avail,CopyDrafter::h4);
          else
            k_copy=use_suffix ?
                copy_drafter.suffix(hist,bonus_tok,policy.suffix,ask_k,cur_drafts,cur_surv,cur_n_avail,wide_drafts) :
                copy_drafter.propose(hist, bonus_tok, ask_k, wide_drafts);
          if (k_copy >= 15) {
            // Bound graph count for arbitrary prediction lengths.
            k_copy = (1+k_copy)/16*16 - 1;
            int M = 1 + k_copy;
            int32_t wide_in[kMaxR], wide_out[kMaxR];
            wide_in[0] = bonus_tok;
            for (int j = 0; j < k_copy; ++j) wide_in[1 + j] = wide_drafts[j];
            double sm = run_step_R(hist, cur_pos, wide_in, M, wide_out);
            row_ms_sum[M] += sm;
            row_ms_cnt[M]++;
            int acc = 0;
            while (acc < k_copy && wide_out[acc] == wide_drafts[acc]) ++acc;
            if(edit_enabled)span_edits.observe(n_gen,k_copy,acc);
            if (M>16 && acc<k_copy) {
              // A rejected suffix may have overwritten the last two live projections.
              for (int ks=0;ks<3;ks++) for(int r=std::max(0,acc-1);r<=acc;r++)
                k_restore_carry_row<<<1,kHead,0,st>>>(d_pf_carry_kv[ks],d_pf_carry_sc[ks],carry[ks].kv,
                                                       carry[ks].score,r,(cur_pos+r)&15);
            }
            copy_wide_cap = acc>=24?63:acc>=12?31:15;
            // Only the accepted rows belong in the draft cache.
            for (int r0 = 0; r0 <= acc; r0 += kDraftR) {
              int cnt = std::min(kDraftR, acc + 1 - r0);
              if (r0) CK(cudaMemcpyAsync(d_main_hidden, d_main_hidden + (size_t)r0 * dspark::kMainK,
                                          (size_t)cnt * dspark::kMainK * 2, cudaMemcpyDeviceToDevice, st));
              dspark_local.accept(U(d_main_hidden), cnt, cur_pos + r0, st);
            }
            cur_n_avail = 0;
            ++steps;
            ++copy_steps;
            total_drafted += k_copy;
            total_accepted += acc;
            for (int j = 0; j <= acc; ++j) {
              int32_t tok = wide_out[j];
              ++n_gen;
              if (!write_all("{\"token\":" + std::to_string(tok) + "}\n")) {
                stopped = true;
                break;
              }
              if (tok == 1 || n_gen >= req.max_tokens) {
                stopped = true;
                break;
              }
            }
            for (int j = 0; j <= acc; ++j) hist.push_back(wide_in[j]);
            cur_pos += acc + 1;
            bonus_tok = wide_out[acc];
            continue;
          } else if (k_copy >= 3 && cap >= 3) {
            n_drafts = std::min(k_copy, cap);
            for (int j = 0; j < n_drafts; ++j) active_drafts[j] = wide_drafts[j];
            used_copy = true;
            ++copy_steps;
          }
        }
      }

      if (req.spec) {
        int cap = std::min(ds_max, std::max(0, req.max_tokens - n_gen - 1));
        if (!used_copy) {
          // If previous step was copy-only (accept_only), draft fresh tokens from DSpark now
          if (cur_n_avail == 0) {
            auto td0 = std::chrono::steady_clock::now();
            cur_n_avail = dspark_local.draft_only(bonus_tok, st, cur_drafts, cur_surv);
            dspark_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
          }
          int dcap = std::min(cap, cur_n_avail);
          if(policy.gate && req.thresh==.32f) {
            n_drafts=policy.select(cur_surv,dcap,cur_pos,verify_ms);
          } else if (req.thresh < 0.0f) {
            double e = 1.0;
            double best = 1.0 / (ema_step_ms[1] + ema_dspark_ms);
            for (int k = 1; k <= dcap; ++k) {
              e += (double)cur_surv[k - 1];
              double rate = e / (ema_step_ms[1 + k] + ema_dspark_ms);
              if (rate > best) {
                best = rate;
                n_drafts = k;
              }
            }
          } else {
            while (n_drafts < dcap && cur_surv[n_drafts] >= req.thresh) ++n_drafts;
          }
          for (int j = 0; j < n_drafts; ++j) active_drafts[j] = cur_drafts[j];
        }
      }
      int32_t step_toks[kMaxR];
      step_toks[0] = bonus_tok;
      for (int j = 0; j < n_drafts; ++j) step_toks[1 + j] = active_drafts[j];
      const int R = 1 + n_drafts;

      int acc = 0;
      if (req.spec) {
        // ZERO-HOST-SYNC GPU-chained verify + DSpark!
        // On copy steps: chain accept-only (~0.15ms) instead of full draft (~1.35ms)!
        if(solo_route && route.audit==2 && R>=route.rows) {
          run_step_R(hist,cur_pos,step_toks,R,sampled);
          save_candidate(R);
        }
        bool ds_long = !used_copy && policy.longer(n_drafts,prev_acc,cur_surv,cur_n_avail);
        float prior_surv[7]{};
        int prior_n=cur_n_avail;
        if(log_spec)std::copy_n(cur_surv,prior_n,prior_surv);
        int next_ds_n = 0;
        double sm = run_step_R(hist, cur_pos, step_toks, R, sampled, /*chain_dspark=*/true, active_drafts, n_drafts,
                               ds_long, /*ds_accept_only=*/used_copy, &acc, &next_ds_n, cur_drafts, cur_surv);
        row_ms_sum[R] += sm;
        row_ms_cnt[R] += 1;
        if(bypass_route)check_reference(R);
        if(!used_copy && !route.audit && sm>5 && sm<45)
          verify_ms[R]=verify_ms[R]>0?.94*verify_ms[R]+.06*sm:sm;
        if(log_spec) {
          fprintf(stderr,"[verify] %d %d %d %d %d %d %.3f",cur_pos,int(used_copy),R,acc,prior_n,int(ds_long),sm);
          for(int i=0;i<prior_n;i++)fprintf(stderr," %.5f",prior_surv[i]);
          fprintf(stderr,"\n");
        }
        cur_n_avail = next_ds_n;
      } else {
        double sm = run_step_R(hist, cur_pos, step_toks, R, sampled);
        row_ms_sum[R] += sm;
        row_ms_cnt[R] += 1;
        acc = 0;
      }
      if(!used_copy) prev_acc = acc;
      ++steps;
      total_drafted += n_drafts;
      total_accepted += acc;

      // Emit acc+1 verified tokens (accepted drafts + bonus token)
      int n_emit = acc + 1;
      for (int j = 0; j < n_emit; ++j) {
        int32_t tok = sampled[j];
        ++n_gen;
        if (!write_all("{\"token\":" + std::to_string(tok) + "}\n")) {
          stopped = true;
          break;
        }
        if (tok == 1 || n_gen >= req.max_tokens) {
          stopped = true;
          break;
        }
      }

      // Commit accepted input positions [cur_pos .. cur_pos + acc] into history
      for (int j = 0; j <= acc; ++j) hist.push_back(step_toks[j]);
      cur_pos += acc + 1;
      bonus_tok = sampled[acc];
    }

    if(handed_off)continue;
    // The verifier caches its inputs. Its last prediction normally remains
    // outside the KV cache. Materialize the chat terminator on a completed turn
    // so the next request can actually reuse the entire input and response.
    if (req.cache && n_prompt>=64 && bonus_tok==1 && n_gen>0 &&
        cur_pos==n_prompt+n_gen-1 && cur_pos<max_ctx-kDraftR) {
      run_step_R(hist,cur_pos,&bonus_tok,1,sampled);
      if (req.spec) dspark_local.accept(U(d_main_hidden),1,cur_pos,st);
      hist.push_back(bonus_tok);
    }
    if(solo_route && route.audit)finish_audit();
    // Keep only unmodified prefill snapshots for an approximate request.
    if (req.cache && !client.approximate && !(solo_route && route.core && route.audit!=2)) cached_hist = std::move(hist);
    else cached_hist.clear();
    cached_images=std::move(images);
    images={};
    cached_spec=req.spec;

    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    int dec_toks = std::max(0, n_gen - 1);
    double tok_s = dec_ms > 0.0 ? (dec_toks * 1000.0 / dec_ms) : 0.0;
    double avg_step_toks = steps > 0 ? ((double)dec_toks / steps) : 0.0;
    double acc_rate = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;

    std::string rjson = "{";
    bool first_r = true;
    for (int r = 1; r <= kMaxR; ++r) {
      if (row_ms_cnt[r] > 0) {
        char rb[64];
        snprintf(rb, sizeof(rb), "%s\"%d\":{\"ms\":%.2f,\"n\":%d}", first_r ? "" : ",", r,
                 row_ms_sum[r] / row_ms_cnt[r], row_ms_cnt[r]);
        rjson += rb;
        first_r = false;
      }
    }
    rjson += "}";

    char summary[4096];
    snprintf(summary, sizeof(summary),
             "{\"done\":true,\"prompt_tokens\":%d,\"cached_tokens\":%d,\"gen_tokens\":%d,\"prefill_ms\":%.2f,"
             "\"decode_ms\":%.2f,\"dspark_ms\":%.2f,\"steps\":%d,\"copy_steps\":%d,\"tok_s\":%.2f,"
             "\"avg_tok_per_step\":%.2f,\"drafted\":%d,\"accepted\":%d,\"accept_pct\":%.1f,\"spec\":%s,"
             "\"shared_tokens\":%d,\"ring_tokens\":%d,\"pipeline_tokens\":%d,\"temperature\":%.8g,\"batch_size\":%d,\"packed_steps\":%d,\"gpu_ms_by_rows\":%s}\n",
             n_prompt, pf_start, n_gen, pf_ms, dec_ms, dspark_ms, steps, copy_steps, tok_s, avg_step_toks,
             total_drafted, total_accepted, acc_rate, req.spec ? "true" : "false", shared, prefix-pf_start-pipe_prefix, pipe_prefix?pipe_prefix+128:0, (double)req.temperature,client.peak,client.paired,rjson.c_str());
    if(hist_file){
      unsigned int freq[kLayers][kExperts][2];
      CK(cudaMemcpyFromSymbol(freq,route_frequency,sizeof(freq)));
      std::ofstream out(hist_file,std::ios::binary);
      out.write(reinterpret_cast<const char*>(freq),sizeof(freq));
    }
    (void)write_all(summary);
    if(client.peak>1)log_stream(client,n_gen,steps,tok_s);
    else fprintf(stderr,
            "[5090] req done: prompt=%d (cached=%d, %.1fms) gen=%d steps=%d (copy=%d) %.2f tok/s (%.2f tok/step) rows=%s\n",
            n_prompt, pf_start, pf_ms, n_gen, steps, copy_steps, tok_s, avg_step_toks, rjson.c_str());
    close(cfd);
  }

  // Send stop sentinel to Sparks
  ++seq;
  uint32_t stop_hdr[4] = {kOpStop, 0, 0, 0};
  memcpy(left.tx_base, stop_hdr, 16);
  memcpy(right.tx_base, stop_hdr, 16);
  *(volatile uint64_t*)(left.tx_base + kEngramDownBytes) = seq;
  *(volatile uint64_t*)(right.tx_base + kEngramDownBytes) = seq;
  left.post_write(0, left.tx_base, kEngramDownBytes + 8);
  right.post_write(0, right.tx_base, kEngramDownBytes + 8);
  stop_c = true;
  c_proxy.join();
  left.barrier();
  right.barrier();
  close(srv);
}
#endif  // HYBRID5_COORD

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  if (argc < 2) DIE("usage: %s <coord|r2|r1|r3|r0> [weights_dir] [port]", argv[0]);
  std::string role = argv[1];
#ifdef HYBRID5_COORD
  if (role == "coord") {
    std::string wdir = argc > 2 ? argv[2] : h5_config("HYBRID5_WEIGHTS_DIR");
    int port = argc > 3 ? atoi(argv[3]) : 19500;
    run_coord_daemon(wdir, port);
    return 0;
  }
#endif
#ifdef HYBRID5_SPARK
  int gid = h5_gid();
  if (role == "r2") {
    run_spark_worker(2, true, h5_config("HYBRID5_R2_UP"), 19301, h5_device("HYBRID5_DEV_ROCEP1S0F0", "rocep1s0f0"), h5_config("HYBRID5_R2_DOWN"), 19303, h5_device("HYBRID5_DEV_ROCEP1S0F1", "rocep1s0f1"), gid);
    return 0;
  } else if (role == "r1") {
    run_spark_worker(1, false, h5_config("HYBRID5_R2_DOWN"), 19303, h5_device("HYBRID5_DEV_ROCEP1S0F1", "rocep1s0f1"), nullptr, 0, nullptr, gid);
    return 0;
  } else if (role == "r3") {
    run_spark_worker(3, true, h5_config("HYBRID5_R3_UP"), 19302, h5_device("HYBRID5_DEV_ROCEP2P1S0F0", "roceP2p1s0f0"), h5_config("HYBRID5_R3_DOWN"), 19304, h5_device("HYBRID5_DEV_ROCEP1S0F1", "rocep1s0f1"), gid);
    return 0;
  } else if (role == "r0") {
    run_spark_worker(0, false, h5_config("HYBRID5_R3_DOWN"), 19304, h5_device("HYBRID5_DEV_ROCEP1S0F1", "rocep1s0f1"), nullptr, 0, nullptr, gid);
    return 0;
  }
#endif
  DIE("unknown role %s", role.c_str());
  return 0;
}
