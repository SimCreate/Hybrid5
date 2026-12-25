// Tensor-parallel up/gate slices selected offline. No rank's down projection,
// routing choice, gate value or reduction order is changed. Both ends share
// the same compiled placement. Only the original workers store the full model.
#include "placement.inc"
constexpr size_t kHotW=(size_t)576*kDim/2, kHotS=(size_t)576*kDim/32;
constexpr size_t kHotOne=2*(kHotW+kHotS);
constexpr int kHotChunk=12;
constexpr size_t kHotPart=kHotChunk*kHotOne;
static_assert(2*kHotPart+8<kBulk);
__host__ __device__ static inline size_t hot_segment(int R) {
  return ((size_t)R*kTopK*(576+18)+15)&~size_t(15);
}
// The trailer sits at a fixed address even for an empty packet. Payloads
// grow backwards from it. Each row contains 576 values, 18 scales, and
// the original pick number. Low 16 bits of the trailer carry the count.
constexpr int kHotRow=608;
__host__ __device__ static inline size_t hot_bytes(int R) {return size_t(2)*R*kTopK*kHotRow;}
static size_t hot_payload(uint8_t* end,int R,uint64_t epoch) {
  uint64_t flag;
  while(((flag=*reinterpret_cast<volatile uint64_t*>(end))>>16)!=epoch)cpu_relax();
  __sync_synchronize();
  unsigned count=flag&65535;
  if(count>unsigned(R*kTopK))DIE("invalid local activation count");
  return count*kHotRow;
}
static inline size_t hot_offset(int s){return slot_off(1)+(2+s)*kSlotBytes;}
static_assert((size_t)kMaxR*kTopK*kHotRow*2+8<=kSlotBytes);

struct HotPlan {
  int count=0;
  int16_t* map=nullptr;
  bool enabled=false;
#ifdef HYBRID5_COORD
  // A decode runs only against complete weights. Large prefill borrows
  // these spans and the next cold step may use the original all-remote
  // graph while the immutable weights return on a separate stream.
  int max_width=kMaxR;
  struct Span {uint8_t* ptr; size_t slots;};
  std::vector<Span> spans;
  uint8_t* home=nullptr;
  const uint8_t** pointers=nullptr;
  cudaStream_t preload=nullptr;
  cudaEvent_t loaded=nullptr;
  bool dirty=false,loading=false;
  void offer(void* p,size_t bytes) {
    if(p && bytes>=kHotOne)spans.push_back({(uint8_t*)p,bytes/kHotOne});
  }
  void allocate() {
    const size_t wanted=4*count;
    size_t free,total;
    CK(cudaMemGetInfo(&free,&total));
    constexpr size_t guard=896ull<<20;
    size_t permanent=std::min(wanted,free>guard?(free-guard)/kHotOne:0);
    uint8_t* block=nullptr;
    if(permanent)CK(cudaMalloc(&block,permanent*kHotOne));
    std::vector<const uint8_t*> ptr;
    for(size_t i=0;i<permanent;++i)ptr.push_back(block+i*kHotOne);
    for(auto& s:spans) {
      s.slots=std::min(s.slots,wanted-ptr.size());
      for(size_t i=0;i<s.slots;++i)ptr.push_back(s.ptr+i*kHotOne);
    }
    if(ptr.size()<wanted)DIE("requested %d placements, %zu available",count,ptr.size()/4);
    CK(cudaMalloc(&pointers,ptr.size()*sizeof(*pointers)));
    CK(cudaMemcpy(pointers,ptr.data(),ptr.size()*sizeof(*pointers),cudaMemcpyHostToDevice));
    CK(cudaHostAlloc(&home,wanted*kHotOne,cudaHostAllocDefault));
    CK(cudaStreamCreateWithFlags(&preload,cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&loaded,cudaEventDisableTiming));
    if(const char* limit=getenv("HYBRID5_HOT_WIDTH"))max_width=std::clamp(atoi(limit),1,kMaxR);
    fprintf(stderr,"[hot] permanent=%zu borrowed=%zu width=%d\n",permanent,wanted-permanent,max_width);
  }
  // A single outstanding DMA bounds the time to hand workspace back to
  // a new prefill. Only the coordinator thread changes dirty/loading.
  // All borrowed slots remain invisible until the last copy has completed.
  int quantum_mib=0;
  std::thread refill;
  std::atomic<bool> cancel_refill{false}, refilled{false};
  void stop_refill() {
    if(!refill.joinable())return;
    cancel_refill.store(true,std::memory_order_release);
    refill.join();
  }
  ~HotPlan(){stop_refill();}
  void start_refill(size_t offset) {
    if(loading || refill.joinable() || !dirty)DIE("invalid hot refill epoch");
    int device=-1;
    CK(cudaGetDevice(&device));
    size_t limit=size_t(quantum_mib)<<20;
    cancel_refill.store(false,std::memory_order_relaxed);
    refilled.store(false,std::memory_order_relaxed);
    dirty=false;
    loading=true;
    refill=std::thread([this,offset,device,limit](){
      CK(cudaSetDevice(device));
      size_t bytes=0,source=offset*kHotOne;
      auto start=std::chrono::steady_clock::now();
      for(const auto& s:spans) {
        for(size_t i=0;i<s.slots*kHotOne;){
          if(cancel_refill.load(std::memory_order_acquire)) {
            if(getenv("HYBRID5_LOCAL_TIMELINE"))
              fprintf(stderr,"[reload] incomplete %zu %zu %.5f\n",limit,bytes,
                 std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
            return;
          }
          size_t n=std::min(limit,s.slots*kHotOne-i);
          CK(cudaMemcpyAsync(s.ptr+i,home+source+bytes,n,cudaMemcpyHostToDevice,preload));
          CK(cudaStreamSynchronize(preload));
          i+=n;
          bytes+=n;
        }
      }
      if(source+bytes!=size_t(count)*4*kHotOne)DIE("incomplete expert restore");
      if(getenv("HYBRID5_LOCAL_TIMELINE"))
        fprintf(stderr,"[reload] complete %zu %zu %.5f\n",limit,bytes,
          std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
      refilled.store(true,std::memory_order_release);
    });
  }
  void upload(bool initial=false) {
    if(!count || (!initial && !dirty))return;
    size_t offset=4*count;
    for(auto& s:spans)offset-=s.slots;
    if(!initial && quantum_mib>0){start_refill(offset);return;}
    if(initial && offset) {
      const uint8_t* ptr;
      CK(cudaMemcpy(&ptr,pointers,sizeof(ptr),cudaMemcpyDeviceToHost));
      CK(cudaMemcpyAsync(const_cast<uint8_t*>(ptr),home,offset*kHotOne,cudaMemcpyHostToDevice,preload));
    }
    for(auto& s:spans)if(s.slots) {
      CK(cudaMemcpyAsync(s.ptr,home+offset*kHotOne,s.slots*kHotOne,cudaMemcpyHostToDevice,preload));
      offset+=s.slots;
    }
    CK(cudaEventRecord(loaded,preload));
    dirty=false;
    loading=true;
    if(initial){CK(cudaEventSynchronize(loaded));loading=false;}
  }
  void borrow() {
    if(!count || dirty || spans.empty() || !spans[0].slots)return;
    if(refill.joinable())stop_refill();
    else if(loading)CK(cudaEventSynchronize(loaded));
    dirty=true;
    loading=false;
  }
  bool ready(int R,int split=0) {
    if(!count || R>(split?split:max_width))return false;
    upload();
    if(refill.joinable()){
      if(!refilled.load(std::memory_order_acquire))return false;
      refill.join();
      loading=false;
    }
    if(loading) {
      auto err=cudaEventQuery(loaded);
      if(err==cudaErrorNotReady)return false;
      CK(err);
      loading=false;
    }
    return true;
  }
#endif
  uint8_t* activations=nullptr;
  void select(int n) {
    if(n<0 || n>int(sizeof(kHotOrder)/sizeof(*kHotOrder))) DIE("invalid placement count");
    count=n;
    if(!n)return;
    int16_t h[kLayers*kExperts];
    std::fill_n(h,kLayers*kExperts,-1);
    for(int i=0;i<n;i++) h[kHotOrder[i]]=i;
    CK(cudaMalloc(&map,sizeof(h)));
    CK(cudaMemcpy(map,h,sizeof(h),cudaMemcpyHostToDevice));
  }
};
static void await_hot_chunk(uint8_t* src,size_t bytes,uint64_t seq){
  auto start=std::chrono::steady_clock::now();
  for(unsigned spins=0;*(volatile uint64_t*)(src+bytes)!=seq;spins++) {
    if(!(spins&65535) && std::chrono::steady_clock::now()-start>std::chrono::seconds(45))
      DIE("weight placement timeout");
    cpu_relax();
  }
  __sync_synchronize();
}
#ifdef HYBRID5_SPARK
extern "C" void hybrid_worker_moe(const uint8_t*,const uint8_t*,int,const int*,const float*,
                   const dsk::MoeWeights&,void*,float*,cudaStream_t,const int16_t*,int,
                   const volatile uint64_t*,const uint64_t*,uint64_t);
static void send_hot(HotPlan& hot,int rank,RdmaLink& up,RdmaLink& down,bool relay,
                     const std::vector<SparkLayerW>& layers,cudaStream_t st) {
  int count=0,child=0;
  tcp_xchg(up.tcp_fd,&rank,&count,4);
  if(relay)tcp_xchg(down.tcp_fd,&count,&child,4);
  hot.select(count);
  if(!count)return;
  auto* dst=up.tx_base+slot_off(1);
  for(int b=0;b<count;b+=kHotChunk) {
    if(relay){
      *(volatile uint64_t*)(down.rx_base+slot_off(1)+kHotPart)=0;
      down.barrier();
    }
    int n=std::min(kHotChunk,count-b);
    for(int j=0;j<n;j++){
      int p=kHotOrder[b+j], e=p%kExperts;
      auto& w=layers[p/kExperts].moe;
      uint8_t* q=dst;
      auto copy=[&](const uint8_t* from,size_t bytes){
        CK(cudaMemcpyAsync(q+j*bytes,from+e*bytes,bytes,cudaMemcpyDeviceToHost,st));
        q+=kHotChunk*bytes;
      };
      copy(w.w1,kHotW);copy(w.s1,kHotS);
      copy(w.w3,kHotW);copy(w.s3,kHotS);
    }
    if(relay){
      auto* src=down.rx_base+slot_off(1);
      await_hot_chunk(src,kHotPart,b+1);
      CK(cudaMemcpyAsync(dst+kHotPart,src,kHotPart,cudaMemcpyHostToHost,st));
    }
    CK(cudaStreamSynchronize(st));
    size_t bytes=relay?2*kHotPart:kHotPart;
    up.barrier();
    *(volatile uint64_t*)(dst+bytes)=b+1;
    __sync_synchronize();
    up.post_write(1,dst,bytes+8);
    // Do not overwrite a posted send until its receiver has consumed it.
    up.barrier();
    if(relay)down.barrier();
  }
  memset(dst,0,2*kHotPart+8);
  if(relay)memset(down.rx_base+slot_off(1),0,kHotPart+8);
}
#else
extern "C" void hybrid_local_up(const uint8_t*,const uint8_t*,int,const int*,const float*,
              const uint8_t* const*,uint8_t*,cudaStream_t,const int16_t*,int);
static void receive_hot(HotPlan& hot,RdmaLink& left,RdmaLink& right,cudaStream_t st) {
  int count=getenv("HYBRID5_HOT")?atoi(getenv("HYBRID5_HOT")):0;
  hot.select(count);
  int a=-1,b=-1;
  tcp_xchg(left.tcp_fd,&count,&a,4);
  tcp_xchg(right.tcp_fd,&count,&b,4);
  if(a!=2 || b!=3) DIE("bad placement peers %d,%d",a,b);
  if(!count)return;
  auto t0=std::chrono::steady_clock::now();
  size_t free=0,total=0;
  CK(cudaMemGetInfo(&free,&total));
  hot.allocate();
  CK(cudaMalloc(&hot.activations,4*hot_segment(kMaxR)));
  CK(cudaMemset(hot.activations,0,4*hot_segment(kMaxR)));
  uint8_t* p[2]={left.rx_base+slot_off(1),right.rx_base+slot_off(1)};
  for(int j=0;j<count;j+=kHotChunk) {
    int n=std::min(kHotChunk,count-j);
    for(auto* q:p)*(volatile uint64_t*)(q+2*kHotPart)=0;
    left.barrier();
    right.barrier();
    for(int d=0;d<2;d++){
      await_hot_chunk(p[d],2*kHotPart,j+1);
      for(int c=0;c<2;c++){
        int idx=(2*d+c)*count+j;
        auto* q=p[d]+c*kHotPart;
        for(int v=0;v<n;v++) {
          uint8_t* dst=hot.home+(idx+v)*kHotOne;
          size_t offset=0;
          for(size_t bytes:{kHotW,kHotS,kHotW,kHotS}) {
            memcpy(dst+offset,q+offset*kHotChunk+v*bytes,bytes);
            offset+=bytes;
          }
        }
      }
    }
    CK(cudaStreamSynchronize(st));
    left.barrier();
    right.barrier();
  }
  hot.upload(true);
  for(auto* q:p)memset(q,0,2*kHotPart+8);
  CK(cudaMemGetInfo(&free,&total));
  fprintf(stderr,"[hot] %d experts on 5090, %.2f GiB free, %.3f s staging\n",
       count,free/double(1ull<<30),std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
}

__global__ void k_hot_send(const uint8_t* act,int R,uint8_t* left,uint8_t* right,const uint64_t* seq,
                           uint64_t delta,const int* idx,const int16_t* map) {
  __shared__ int picks[kMaxR*kTopK],count;
  int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  if(!warp) {
    int n=0;
    for(int base=0;base<R*kTopK;base+=32) {
      int p=base+lane;
      bool hit=p<R*kTopK && map[idx[p]]>=0;
      unsigned mask=__ballot_sync(0xffffffffu,hit);
      if(hit)picks[n+__popc(mask&((1u<<lane)-1))]=p;
      n+=__popc(mask);
    }
    if(!lane)count=n;
  }
  __syncthreads();
  left+=hot_bytes(R);
  right+=hot_bytes(R);
  for(int item=warp;item<count*4;item+=blockDim.x/32) {
    int rank=item/count,i=item%count,p=picks[i];
    auto* out=(rank<2?left:right)-(2-(rank&1))*count*kHotRow+i*kHotRow;
    const auto* src=act+rank*hot_segment(R);
    for(int j=lane;j<36;j+=32)
      reinterpret_cast<uint4*>(out)[j]=reinterpret_cast<const uint4*>(src+p*576)[j];
    if(lane<18)out[576+lane]=src[R*kTopK*576+p*18+lane];
    if(!lane)*reinterpret_cast<uint16_t*>(out+594)=p;
  }
  __threadfence_system();
  __syncthreads();
  if(!threadIdx.x) {
    uint64_t flag=((*seq+delta)<<16)|count;
    *reinterpret_cast<volatile uint64_t*>(right)=flag;
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(left)=flag;
  }
}
#endif
