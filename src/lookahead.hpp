// The early route is a hint only. A worker reads the ordinary activation,
// chosen experts and weights after the actual post-attention router runs.
// No speculative result is used in a logit, cache or hidden-state update.
struct alignas(64) ExpertHint {
  int16_t slices[16];  // expert * 3 + matrix (0=w1, 1=w3, 2=w2)
  int n, pace, policy, reserved;
  uint64_t padding;
  uint64_t epoch;
};
static_assert(sizeof(ExpertHint)==64 && offsetof(ExpertHint,epoch)==56);
static size_t hint_offset(int s){return slot_off(1)+6*kSlotBytes+128*s;}
static constexpr uint64_t kHintTag=0x4c32484e00000000ULL;
#ifdef HYBRID5_SPARK
// A block owns a warp. Four warps interleave disjoint 32 x 8-KiB waves.
// The deadline is per global wave so the requested byte rate is per device.
__global__ void read_hint(const ExpertHint* h,const uint64_t* base,uint64_t delta,
                          const volatile uint64_t* actual,dsk::MoeWeights w) {
  int lane=threadIdx.x;
  uint64_t real=*base+delta;
  auto* m=reinterpret_cast<const volatile ExpertHint*>(h);
  if(!lane){
    while(m->epoch!=(real^kHintTag)){}
    __threadfence_system();
  }
  __syncwarp();
  const int n=m->n,pace=m->pace,policy=m->policy;
  constexpr uint32_t chunk=8192;
  constexpr int per=576*kDim/2/chunk;
  static_assert(per*chunk==576*kDim/2);
  if(n<1 || n>16 || pace<1)return;
  const int workers=(policy&128)?gridDim.x:1;
  if(blockIdx.x>=workers)return;
  __shared__ int tags[16];
  if(lane<n)tags[lane]=m->slices[lane];
  __syncwarp();
  uint64_t pol=0;
  if(policy&4)asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(pol));
  uint64_t start;
  asm volatile("mov.u64 %0, %%globaltimer;":"=l"(start));
  const int first=32*blockIdx.x;
  for(int b=first;b<n*per;b+=32*workers) {
    uint64_t interval=uint64_t(b-first)*chunk/pace;
    int off=b+lane;
    int s=off<n*per?tags[off/per]:-1;
    if(!lane) {
      uint64_t now;
      do {asm volatile("mov.u64 %0, %%globaltimer;":"=l"(now));}while(now-start<interval);
    }
    __syncwarp();
    if(__shfl_sync(~0u,lane?0:int(*actual==real),0))break;
    if(s>=0 && s<3*kExperts) {
      const uint8_t* p=(s%3==2?w.w2:s%3==1?w.w3:w.w1)+(size_t(s/3)*per+off%per)*chunk;
      if(policy&4)asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                  ::"l"(p),"r"(chunk),"l"(pol):"memory");
      else asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p),"r"(chunk):"memory");
    }
  }
}
#else
struct HintPolicy {
  // Policy bit 7 enables four parallel prefetch warps. Source 5 issues
  // layers 1..39 from the preceding shared path. The optional final field
  // selects the split width independently of the prefetch width.
  int slices=0,pace=220,policy=0,width=8,source=0,split=0;
  bool operator==(const HintPolicy&) const=default;
  static HintPolicy load() {
    const char* path=getenv("HYBRID5_HINT_PLAN");
    HintPolicy p;
    if(!path)return p;
    std::ifstream in(path);
    if(!(in>>p.slices>>p.pace>>p.policy>>p.width>>p.source) ||
        p.slices>16 || p.slices<0 || p.pace<80 || p.pace>1000 || p.policy<0 ||
        (p.policy&~135) || p.width<1 || p.width>kMaxR || p.source<0 || p.source>5)return {};
    in>>std::ws;
    if(!in.eof() && (!(in>>p.split) || p.split<0 || p.split>kMaxR))return {};
    return p;
  }
};
__device__ uint64_t hint_counts[kLayers];
__global__ void guess_ffn(const bf16* x,const float* pre,const float* comb,bf16* out,int source) {
  int r=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
  const float* w=pre+r*kHc;
  float y=0;
#pragma unroll
  for(int i=0;i<kHc;i++) {
    float v=__bfloat162float(x[r*kHcDim+i*kDim+c]);
    float p=0;
#pragma unroll
    for(int j=0;j<kHc;j++)p+=comb[(r*kHc+i)*kHc+j]*w[j];
    if(source==2)p=w[i];
    if(source==3)p=1.f;
    if(source==4)p=p*p;
    y+=v*p;
  }
  out[r*kDim+c]=__float2bfloat16_rn(y);
}
template<int Capacity>
__global__ void route_hint(const int* idx,const float* weights,const int16_t* hot,
                    int n,HintPolicy cfg,ExpertHint* h,ExpertHint* shadow,
                    const uint64_t* base,uint64_t delta) {
  // Up to 64 rows, six candidates each. Coalesce duplicates and rank the
  // predicted union by total gate weight. W2 is still on the worker for
  // every expert, including the ones with a resident local up projection.
  __shared__ int ids[Capacity];
  __shared__ float scores[Capacity];
  __shared__ int count[Capacity];
  int i=threadIdx.x,mode=cfg.policy&3;
  ids[i]=i<n?idx[i]:-1;
  scores[i]=i<n?weights[i]:0.f;
  __syncthreads();
  int e=ids[i],earliest=i;
  float importance=0;
  if(i<n)for(int j=0;j<n;j++)if(e==ids[j]){
    earliest=min(earliest,j);
    importance+=scores[j];
  }
  bool local=i<n && hot && hot[e]>=0;
  int k=mode==2?1:local?(mode==0?0:1):mode==1?3:2;
  if(i>=n || i!=earliest)k=0;
  __syncthreads();
  count[i]=k;
  scores[i]=importance;
  __syncthreads();
  int r=0;
  if(k)for(int j=0;j<n;j++)
    if(scores[j]>importance || (scores[j]==importance && j<i))r+=count[j];
  if(k && r<cfg.slices)for(int j=0;j<k && r+j<cfg.slices;j++) {
    int v=3*e+(k==1?2:j);
    h->slices[r+j]=v;
    if(shadow)shadow->slices[r+j]=v;
  }
  __syncthreads();
  if(!i) {
    int total=0;
    for(int j=0;j<n;j++)total+=count[j];
    h->n=min(cfg.slices,total);
    if(shadow)shadow->n=min(cfg.slices,total);
    h->pace=cfg.pace;
    h->policy=cfg.policy;
    __threadfence_system();
    reinterpret_cast<volatile ExpertHint*>(h)->epoch=(*base+delta)^kHintTag;
  }
}
__global__ void check_hint(const ExpertHint* h,const int* actual,int n,int L) {
  int i=threadIdx.x, count=h->n;
  bool used=false;
  if(i<count)for(int j=0;j<n;j++)used|=actual[j]==h->slices[i]/3;
  unsigned m=__ballot_sync(~0u,used);
  if(!i)hint_counts[L]=uint64_t(count)<<32|unsigned(__popc(m));
}
#endif
