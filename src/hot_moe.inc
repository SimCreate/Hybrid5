// Both kernels use the original gate/up accumulation, including the four
// partial sums, BF16 SwiGLU and row-local FP8 activation quantization. The
// worker consumes cached activations *before* down, in original expert order.
#ifdef HYBRID5_MOE_COORD
extern "C" void hybrid_local_up(const uint8_t* xq,const uint8_t* xs,int M,const int* idx,const float* wts,
                const uint8_t* const* local,uint8_t* act,cudaStream_t st,const int16_t* hot,int count) {
  Params p{xq,xs,idx,wts,M,{},act,act+(size_t)M*kTopK*kInter,nullptr};
  p.hot=hot;
  p.stride=count;
  p.local=local;
  int blocks=std::min(180,std::max(36,M*kJB));
  launch_pdl(k_moe_up_rg<1,false,true>,dim3(blocks,4),dim3(256),0,st,false,p);
}
#else
__global__ void restore_hot(Params a,int part,const volatile uint64_t* flag,
                            const uint64_t* base,uint64_t delta){
  const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int np=a.M*kTopK;
  __shared__ unsigned count;
  if(!threadIdx.x){
    uint64_t seq=*base+delta,mark;
    while(((mark=*flag)>>16)!=seq){}
    __threadfence_system();
    count=unsigned(mark&65535);
  }
  __syncthreads();
  if(!count)return;
  constexpr int row_bytes=608;
  auto* end=reinterpret_cast<const uint8_t*>(const_cast<const uint64_t*>(flag));
  auto* src=end-part*count*row_bytes;
  // Small steps have one row slot per (sorted expert, row). The wide step
  // stores intermediate activations by pick. Both receive compact pick order.
  __shared__ uint32_t mask[12];
  if(a.M<=8) {
    if(threadIdx.x<12) mask[threadIdx.x]=0;
    __syncthreads();
    if(threadIdx.x<np) {
      int id=a.idx[threadIdx.x];
      atomicOr(mask+(id>>5),1u<<(id&31));
    }
    __syncthreads();
  }
  for(int p=warp+blockIdx.x*(blockDim.x>>5);p<int(count);p+=gridDim.x*(blockDim.x>>5)) {
    const auto* payload=src+p*row_bytes;
    int i=*reinterpret_cast<const uint16_t*>(payload+594);
    if(i>=np)asm volatile("trap;");
    int id=a.idx[i];
    int slot=i;
    if(a.M<=8) {
      int u=0;
      for(int j=0;j<(id>>5);j++)u+=__popc(mask[j]);
      u+=__popc(mask[id>>5]&((1u<<(id&31))-1u));
      slot=u*kLowRows+i/kTopK;
    }
    for(int j=lane;j<kInter/16;j+=32)
      reinterpret_cast<uint4*>(a.hq+slot*kInter)[j]=reinterpret_cast<const uint4*>(payload)[j];
    if(lane<kJB)a.hs[slot*kJB+lane]=payload[kInter+lane];
  }
}

extern "C" void hybrid_worker_moe(const uint8_t* xq,const uint8_t* xs,int M,const int* idx,const float* wts,
                 const MoeWeights& w,void* ws,float* y,cudaStream_t st,const int16_t* hot,
                 int part,const volatile uint64_t* flag,const uint64_t* seq,uint64_t delta) {
  bool wide=M>kLowRows;
  auto* hq=static_cast<uint8_t*>(ws);
  Params p{xq,xs,idx,wts,M,w,hq,hq+(wide?(kWPicks+kWRows)*kInter:moe_hs_offset(M)),y};
  p.hot=hot;
  MoeCfg cfg{};
  cfg.pdl=false;
  if(wide) {
    static const int blocks=resident_ctas(k_moe_up_rg<4,true>,256,0);
    if(w.c1.code && w.c3.code) launch_pdl(k_moe_up_rg<4,true>,dim3(blocks),dim3(256),0,st,false,p);
    else launch_pdl(k_moe_up_rg<4,false>,dim3(blocks),dim3(256),0,st,false,p);
  } else {
    if(!w.sh_w1 && !w.sh_w2 && hot && flag && seq) {
      p.incoming=flag;
      p.epoch=seq;
      p.layer=delta;
      p.part=part;
    }
    launch_up<1,4,4>(p,cfg,st);
  }
  if(!p.incoming)restore_hot<<<std::min(12,(M*kTopK+7)/8),256,0,st>>>(p,part,flag,seq,delta);
  // W1/W3 math, routing and the shared expert stay unchanged.
  // Only the all-routed split has six valid contributions per token.
  if(!w.sh_w2) {
    constexpr int T=2, W=8;
    const dim3 grid(kDim/16/T), threads(32*W);
    if(wide) {
      if(w.c2.code)launch_pdl(k_moe_down_rg<true,T,true>,grid,threads,0,st,false,p);
      else launch_pdl(k_moe_down_rg<false,T,true>,grid,threads,0,st,false,p);
    } else {
      const size_t bytes=size_t(kTopK)*M*16*T*sizeof(__nv_bfloat16);
      if(w.c2.code)launch_pdl(k_moe_down<W,T,true,true>,grid,threads,bytes,st,false,p);
      else launch_pdl(k_moe_down<W,T,false,true>,grid,threads,bytes,st,false,p);
    }
  } else if(wide) {
    if(w.c2.code)launch_pdl(k_moe_down_rg<true>,dim3(kDim/16/4),dim3(256),0,st,false,p);
    else launch_pdl(k_moe_down_rg<false>,dim3(kDim/16/4),dim3(256),0,st,false,p);
  } else {
    cfg.down=M==2?0:M<=4?2:M<=6?3:4;
    cfg.phases=2;
    run_moe(p,cfg,st);
  }
}
#endif
