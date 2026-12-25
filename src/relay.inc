// Collectives for the four-box ring: bootstrap, RDMA setup and the proxy thread (see ring.h).
#include "comm/ring.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "common/check.h"

#define CU_CHECK(x)                                                         \
  do {                                                                      \
    CUresult r_ = (x);                                                      \
    if (r_ != CUDA_SUCCESS) {                                               \
      const char* s_ = "?";                                                 \
      cuGetErrorString(r_, &s_);                                            \
      die("%s:%d: %s: %s", __FILE__, __LINE__, #x, s_);                     \
    }                                                                       \
  } while (0)

namespace comm {
namespace {

// Flags per buffer set, one cache line each. A/B: first and second half of a neighbour's direct write
// (A is the half this rank relays onward, so it is sent first).
constexpr int kMaxSlices = 32;  // max cut-through slices (private to CPU proxy)

enum FlagIdx {
  kFromPrevA,
  kFromPrevB,
  kFromNextA,
  kFromNextB,
  kOpp0a,
  kOpp0b,
  kOpp1a,
  kOpp1b,
  kFromPrevA0,                                   // kFromPrevA0 .. kFromPrevA0 + kMaxSlices - 2
  kFromNextA0 = kFromPrevA0 + (kMaxSlices - 1),  // kFromNextA0 .. kFromNextA0 + kMaxSlices - 2
  kPost = kFromNextA0 + (kMaxSlices - 1),
  kFlagsPerParity = kPost + 1
};

inline int slice_flag_idx(bool from_next, int s, int ns) {
  if (s + 1 == ns) return from_next ? kFromNextA : kFromPrevA;
  return (from_next ? kFromNextA0 : kFromPrevA0) + s;
}

// Byte offsets inside the region; identical on every rank, so remote address = peer base + offset.
struct Layout {
  size_t cap = 0, send[kSlots], from_prev[kSlots], from_next[kSlots], opp[kSlots], flags = 0, total = 0;
  size_t flag(int p, int k) const { return flags + (size_t)(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout make_layout(size_t cap) {
  Layout L;
  L.cap = (cap + 4095) & ~size_t(4095);
  for (int p = 0; p < kSlots; p++) {
    L.send[p] = (0 * kSlots + p) * L.cap;
    L.from_prev[p] = (1 * kSlots + p) * L.cap;
    L.from_next[p] = (2 * kSlots + p) * L.cap;
    L.opp[p] = (3 * kSlots + p) * L.cap;
  }
  L.flags = 4 * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}

// The relayed half of an n-byte contribution starts at h; [0, h) goes one way, [h, n) the other.
inline uint32_t split_at(uint32_t n) { return (n / 2) & ~63u; }

// Reduce-scatter: the opposite rank's quarter (q bytes) goes [0, h) through prev and [h, q) through
// next, slow_pct percent of it on the path that crosses the slow link.
inline uint32_t rs_split(int sender, uint32_t q, int slow_pct) {
  const uint32_t part = (uint32_t)((uint64_t)q * slow_pct / 100) & ~63u;
  // through next the path takes links sender and sender + 1 (link i joins ranks i and i + 1)
  const bool next_slow = sender == kSlowLink || (sender + 1) % kRanks == kSlowLink;
  return next_slow ? q - part : part;
}

// A byte range of a contribution; it lands at the same offset in the receiver's buffer.
struct Seg {
  uint32_t off, len;
};

// What `sender`'s post of kind op (n bytes) sends to one neighbour: A, the part that neighbour
// relays on to the sender's opposite rank (sent first, so the relay can start early), and B, the
// rest. All-exchange: the whole contribution; next relays [h, n), prev relays [0, h).
// Reduce-scatter: quarter k (q = n / 4 bytes) is for rank k; a neighbour gets its own quarter (B)
// and relays its share of the opposite rank's (A, rs_split).
void direct_segs(uint32_t op, int sender, bool to_next, uint32_t n, int slow_pct, Seg& a, Seg& b) {
  if (op == kOpReduceScatter) {
    const uint32_t q = n / 4, hq = rs_split(sender, q, slow_pct), opp = (sender + 2) % kRanks * q;
    if (to_next) {
      a = {opp + hq, q - hq};
      b = {(sender + 1) % kRanks * q, q};
    } else {
      a = {opp, hq};
      b = {(sender + kRanks - 1) % kRanks * q, q};
    }
  } else {
    const uint32_t h = split_at(n);
    if (to_next) {
      a = {h, n - h};
      b = {0, h};
    } else {
      a = {0, h};
      b = {h, n - h};
    }
  }
}

// The part of a neighbour's post that `rank` relays: to prev, what next sent it as A; to next,
// what prev sent it as A.
Seg relay_seg(uint32_t op, int rank, bool to_prev, uint32_t n, int slow_pct) {
  Seg a, b;
  if (to_prev)
    direct_segs(op, (rank + 1) % kRanks, false, n, slow_pct, a, b);
  else
    direct_segs(op, (rank + kRanks - 1) % kRanks, true, n, slow_pct, a, b);
  return a;
}

inline Seg cut_slice(Seg a, int s, int ns) {
  const uint32_t q = (a.len / (uint32_t)ns) & ~63u;
  return {a.off + (uint32_t)s * q, s + 1 < ns ? q : a.len - (uint32_t)(ns - 1) * q};
}

struct PeerInfo {
  uint32_t qpn, psn, rkey, data_rkey;
  uint32_t rqpn, rpsn;
  uint64_t base;
  uint8_t gid[16];
};

// RC queue pair(s) to one neighbour on one PCI domain, with strict (flag) and optional RO (data) MRs.
struct Link {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_qp* rqp = nullptr;  // dedicated relay QP (shared PD/CQ/MRs; avoids HoL blocking behind direct writes)
  ibv_mr* mr = nullptr;     // strict PCIe ordering MR (always used for flag writes; fallback for data)
  ibv_mr* mr_ro = nullptr;  // PCIe Relaxed Ordering MR for data reads/writes (equals mr if RO unsupported)
  ibv_mtu mtu = IBV_MTU_4096;
  PeerInfo me{}, peer{};
  uint32_t max_inline = 0;
  int gid_index = 3;
  int unsignaled = 0;
  int r_unsignaled = 0;
  int signaled_pending = 0;
};

enum WrKind : uint64_t {
  kWrDirect = 0,
  kWrRelayToPrev = 1,
  kWrRelayToNext = 2,
  kWrStat = 3,
  kWrRelayToPrevA = 4,
  kWrRelayToPrevB = 5,
  kWrRelayToNextA = 6,
  kWrRelayToNextB = 7
};
inline uint64_t wr_id(WrKind k, uint64_t seq) { return (uint64_t(k) << 56) | seq; }

// ---------------------------------------------------------------- TCP bootstrap

int tcp_listen(const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  if (bind(s, (sockaddr*)&a, sizeof a)) die("bind %s:%d: %s", ip, port, strerror(errno));
  if (listen(s, 4)) die("listen: %s", strerror(errno));
  return s;
}

int tcp_connect(const char* ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    close(s);
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s))
      die("connect %s:%d: %s", ip, port, strerror(errno));
    usleep(100 * 1000);
  }
}

int tcp_accept(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  int r = poll(&pf, 1, timeout_s * 1000);
  if (r == 0) die("comm: the previous rank did not connect within %d s", timeout_s);
  if (r < 0) die("poll: %s", strerror(errno));
  int c = accept(ls, nullptr, nullptr);
  if (c < 0) die("accept: %s", strerror(errno));
  int one = 1;
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  return c;
}

void send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = write(fd, c, n);
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void recv_all(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r <= 0) die("socket read: %s", r ? strerror(errno) : "peer closed");
    c += r;
    n -= r;
  }
}

// ---------------------------------------------------------------- RDMA setup

// The GID as text: a RoCE v2 GID of an IPv4 address (::ffff:a.b.c.d) as that address.
std::string gid_text(const uint8_t* g) {
  static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  char s[INET6_ADDRSTRLEN] = "?";
  if (!memcmp(g, v4, 12)) inet_ntop(AF_INET, g + 12, s, sizeof s);
  else inet_ntop(AF_INET6, g, s, sizeof s);
  return s;
}

// The link's device must carry the fleet's address for it (`key`=`ip`) at the fleet's GID index: a check
// that the fleet file describes this box, before anything waits on a neighbour.
void open_link(Link& L, const char* devname, int gid_index, const std::string& ip, const std::string& key,
               const std::string& fleet_file, void* region, size_t bytes, uint32_t psn) {
  setenv("MLX5_SINGLE_THREADED", "1", 0);
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  for (int i = 0; i < n && !L.ctx; i++)
    if (!strcmp(ibv_get_device_name(list[i]), devname)) L.ctx = ibv_open_device(list[i]);
  ibv_free_device_list(list);
  if (!L.ctx) die("RDMA device %s not found", devname);
  L.pd = ibv_alloc_pd(L.ctx);
  L.cq = ibv_create_cq(L.ctx, 1024, nullptr, nullptr, 0);
  if (!L.pd || !L.cq) die("%s: pd/cq", devname);
  ibv_qp_init_attr qia{};
  qia.send_cq = L.cq;
  qia.recv_cq = L.cq;
  qia.qp_type = IBV_QPT_RC;
  qia.sq_sig_all = 0;
  qia.cap.max_send_wr = 512;
  qia.cap.max_recv_wr = 256;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = 128;
  L.qp = ibv_create_qp(L.pd, &qia);
  if (!L.qp) die("%s: create_qp: %s", devname, strerror(errno));
  L.max_inline = qia.cap.max_inline_data;
  ibv_qp_init_attr rqia = qia;
  L.rqp = ibv_create_qp(L.pd, &rqia);
  if (!L.rqp) die("%s: create_rqp: %s", devname, strerror(errno));
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = 1;
  at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: qp init", devname);
  if (ibv_modify_qp(L.rqp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: rqp init", devname);
  // Strict MR (always used for flag writes so a flag never overtakes prior data writes).
  L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_ON_DEMAND | IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!L.mr) die("%s: ibv_reg_mr(%zu bytes): %s", devname, bytes, strerror(errno));
  // Optional PCIe Relaxed Ordering MR for data transfers (local DMA read bypass & optional remote data RO).
  L.mr_ro = L.mr;
  ibv_port_attr pa{};
  if (ibv_query_port(L.ctx, 1, &pa)) die("%s: query_port", devname);
  L.mtu = pa.active_mtu;
  uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  if (inet_pton(AF_INET, ip.c_str(), want + 12) != 1)
    die("comm: %s: %s=%s is not an IPv4 address", fleet_file.c_str(), key.c_str(), ip.c_str());
  int use_gid = gid_index;
  ibv_gid gid{};
  if (ibv_query_gid(L.ctx, 1, use_gid, &gid) || memcmp(gid.raw, want, 16) != 0) {
    int found = -1;
    for (int gi = 0; gi < 16; gi++) {
      ibv_gid cand{};
      if (ibv_query_gid(L.ctx, 1, gi, &cand) == 0 && memcmp(cand.raw, want, 16) == 0) {
        char tp[128];
        snprintf(tp, sizeof tp, "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", devname, gi);
        FILE* tf = fopen(tp, "r");
        char buf[32] = {0};
        if (tf) { if (!fgets(buf, sizeof buf, tf)) buf[0] = 0; fclose(tf); }
        if (strstr(buf, "RoCE v2")) { found = gi; gid = cand; break; }
      }
    }
    if (found >= 0) {
      fprintf(stderr, "comm: %s GID %d shifted -> auto-matched RoCE v2 GID %d (%s)\n", devname, gid_index, found, ip.c_str());
      use_gid = found;
    } else {
      char host[256] = {0};
      gethostname(host, sizeof host - 1);
      die("comm: on %s, %s's GID %d is %s, but the fleet file %s has %s=%s: this box's link is not addressed as "
          "the fleet file says, or this is not that rank's box",
          host, devname, gid_index, gid_text(gid.raw).c_str(), fleet_file.c_str(), key.c_str(), ip.c_str());
    }
  }
  L.gid_index = use_gid;
  L.me.qpn = L.qp->qp_num;
  L.me.psn = psn & 0xffffff;
  L.me.rqpn = L.rqp->qp_num;
  L.me.rpsn = (psn + 1) & 0xffffff;
  L.me.rkey = L.mr->rkey;
  L.me.data_rkey = L.mr_ro->rkey;
  L.me.base = (uint64_t)region;
  memcpy(L.me.gid, gid.raw, 16);
}

void connect_qp_pair(ibv_qp* qp, const Link& L, uint32_t dest_qpn, uint32_t rq_psn, uint32_t sq_psn,
                     const char* devname, const char* tag) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = L.mtu;
  at.dest_qp_num = dest_qpn;
  at.rq_psn = rq_psn;
  at.max_dest_rd_atomic = 1;
  at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1;
  memcpy(at.ah_attr.grh.dgid.raw, L.peer.gid, 16);
  at.ah_attr.grh.sgid_index = L.gid_index;
  at.ah_attr.grh.hop_limit = 1;
  at.ah_attr.port_num = 1;
  if (ibv_modify_qp(qp, &at,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    die("%s: %s rtr: %s", devname, tag, strerror(errno));
  memset(&at, 0, sizeof at);
  at.qp_state = IBV_QPS_RTS;
  at.timeout = 14;
  at.retry_cnt = 7;
  at.rnr_retry = 7;
  at.sq_psn = sq_psn;
  at.max_rd_atomic = 1;
  if (ibv_modify_qp(qp, &at,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                        IBV_QP_MAX_QP_RD_ATOMIC))
    die("%s: %s rts: %s", devname, tag, strerror(errno));
}

void connect_link(Link& L, const char* devname, int /*gid_index*/) {
  connect_qp_pair(L.qp, L, L.peer.qpn, L.peer.psn, L.me.psn, devname, "qp");
  if (L.rqp) connect_qp_pair(L.rqp, L, L.peer.rqpn, L.peer.rpsn, L.me.rpsn, devname, "rqp");
}


} }
