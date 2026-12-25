// Decode experiments are opt-in and confined to the configured process.
// No HTTP field can change policy. Prefill and explicit copy remain exact.
struct RoutePolicy {
  int core=0, pool=6, rows=9, first=0, last=kLayers;
  int gap=-1, scope=0, audit=0, protect=0;
  bool operator==(const RoutePolicy&) const = default;
  static RoutePolicy load() {
    const char* path=getenv("HYBRID5_ROUTE_PLAN");
    if(!path)return {};
    std::ifstream in(path);
    RoutePolicy p;
    if(!(in>>p.core>>p.pool>>p.rows>>p.first>>p.last>>p.gap>>p.scope>>p.audit>>p.protect)
       || p.core<0 || p.core>=kTopK || p.pool<kTopK || p.pool>16 ||
       p.rows<1 || p.rows>kMaxR || p.first<0 || p.first>=p.last || p.last>kLayers ||
       p.gap< -1 || p.gap>10000 || p.scope<0 || p.scope>2 || p.audit<0 ||
       p.audit>2 || p.protect<0 || p.protect>1)
      return {};
    return p;
  }
};
struct RouteTotals {
  int slots,swaps,evicted,unique,candidate,exact,shadow,changed,miss,invalid;
  double kl,tv,regret;
};
__device__ RouteTotals route_totals;

// Compare the original and proposed sets on the same router input.
// Optionally reject a swap if it would not retire a weight load or if the
// router's bias-adjusted scores differ by more than gap / 10000.
__global__ void route_filter(int* idx,float* wt,const int* prior,const float* prior_wt,const float* logits,
                             const float* bias,const int* sessions,int R,RoutePolicy p) {
  constexpr int words=kExperts/32;
  __shared__ uint32_t keep[words],before[words],after[words];
  unsigned t=threadIdx.x;
  if(t<words)keep[t]=before[t]=after[t]=0;
  __syncthreads();
  if(t<R*kTopK){
    int a=prior[t],b=idx[t];
    if(unsigned(a)>=kExperts || unsigned(b)>=kExperts)asm volatile("trap;");
    atomicOr(keep+(b>>5),1u<<(b&31));
    atomicOr(before+(a>>5),1u<<(a&31));
  }
  __syncthreads();
  if(t<R) {
    int off=t*kTopK;
    bool reject=p.protect && (t==0 || (sessions && sessions[t-1]!=sessions[t]));
    int drop=0;
    float high=0.f,low=1.e20f;
    bool saved=false;
#pragma unroll
    for(int j=0;j<kTopK;j++) {
      int a=prior[off+j],b=idx[off+j];
      bool removed=true,added=true;
#pragma unroll
      for(int k=0;k<kTopK;k++) {
        removed&=a!=idx[off+k];
        added&=b!=prior[off+k];
      }
      if(removed) {
        ++drop;
        saved|=!(keep[a>>5]&(1u<<(a&31)));
        if(p.gap>=0) {
          float l=logits[t*kExperts+a];
          float v=sqrtf(l>20.f?l:log1pf(expf(l)))+bias[a];
          high=fmaxf(high,v);
        }
      }
      if(added && p.gap>=0) {
        float l=logits[t*kExperts+b];
        low=fminf(low,sqrtf(l>20.f?l:log1pf(expf(l)))+bias[b]);
      }
    }
    if(p.gap>=0 && (!saved || (high-low)*10000.f>p.gap*high))reject=true;
    if(reject) {
#pragma unroll
      for(int j=0;j<kTopK;j++){
        idx[off+j]=prior[off+j];
        wt[off+j]=prior_wt[off+j];
      }
      drop=0;
    }
    if(p.audit && drop)atomicAdd(&route_totals.swaps,drop);
  }
  if(!p.audit)return;
  __syncthreads();
  if(t<R*kTopK) {
    int e=idx[t];
    atomicOr(after+(e>>5),1u<<(e&31));
  }
  __syncthreads();
  if(t==0) {
    int old=0,now=0,newly=0;
#pragma unroll
    for(int i=0;i<words;i++) {
      old+=__popc(before[i]);
      now+=__popc(after[i]);
      newly+=__popc(after[i]&~before[i]);
    }
    route_totals.slots+=R*kTopK;
    route_totals.unique+=old;
    route_totals.candidate+=now;
    route_totals.evicted+=old-now;
    route_totals.invalid+=newly;
  }
}

// One block per row at identical, teacher-forced prefixes. Recompute the
// full BF16 head in audit mode only. The certified head elides vocabulary
// tiles and its masked logits must never be used to estimate KL.
__global__ void route_divergence(const float* reference,const float* candidate,
                                 const int* choices,const int* alternate) {
  int r=blockIdx.x,t=threadIdx.x;
  reference+=size_t(r)*kVocab;
  candidate+=size_t(r)*kVocab;
  __shared__ float s[3][256];
  float a=-INFINITY,b=-INFINITY;
  for(int j=t;j<kVocab;j+=256){
    a=fmaxf(a,reference[j]);
    b=fmaxf(b,candidate[j]);
  }
  s[0][t]=a;s[1][t]=b;
  __syncthreads();
  for(int n=128;n;n>>=1){
    if(t<n)for(int k=0;k<2;k++)s[k][t]=fmaxf(s[k][t],s[k][t+n]);
    __syncthreads();
  }
  a=s[0][0];b=s[1][0];
  __syncthreads();
  float u=0,v=0,h=0;
  for(int j=t;j<kVocab;j+=256) {
    float x=reference[j]-a,y=candidate[j]-b;
    float z=expf(x);
    u+=z;v+=expf(y);h+=z*(x-y);
  }
  s[0][t]=u;s[1][t]=v;s[2][t]=h;
  __syncthreads();
  for(int n=128;n;n>>=1){
    if(t<n)for(int k=0;k<3;k++)s[k][t]+=s[k][t+n];
    __syncthreads();
  }
  u=s[0][0];v=s[1][0];h=s[2][0];
  __syncthreads();
  float tv=0.f;
  for(int j=t;j<kVocab;j+=256)
    tv+=fabsf(expf(reference[j]-a)/u-expf(candidate[j]-b)/v);
  s[0][t]=tv;
  __syncthreads();
  for(int n=128;n;n>>=1){
    if(t<n)s[0][t]+=s[0][t+n];
    __syncthreads();
  }
  if(!t){
    int x=choices[r],y=alternate[r];
    atomicAdd(&route_totals.shadow,1);
    atomicAdd(&route_totals.changed,int(x!=y));
    if(unsigned(x)>=kVocab || unsigned(y)>=kVocab || !isfinite(u+v+h+s[0][0]) ||
         a!=reference[x] || b!=candidate[y])atomicAdd(&route_totals.invalid,1);
    else {
      float regret=a-reference[y];
      atomicAdd(&route_totals.miss,int(regret>.5f));
      atomicAdd(&route_totals.kl,fmax(0.,double(h)/u+log(double(v)/u)));
      atomicAdd(&route_totals.tv,.5*double(s[0][0]));
      atomicAdd(&route_totals.regret,double(regret));
    }
  }
}
