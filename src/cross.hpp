// For long context, compute the original BF16 pair sums on both relays.
// r2 owns the first half of the rows, r3 the other half. Exchange each
// nonlocal part via r1<->r0. Each relay then adds the same full-width shared
// expert and returns just its half. No new rounding on the transport.
constexpr size_t kShMat=size_t(kDim)*kFullInter,kShScale=kShMat/1024;
constexpr size_t kShBlock=3*(kShMat+kShScale);
static_assert(kShBlock+8<kBulk);
#ifdef HYBRID5_SPARK
struct CrossPipe {
  bool enabled=false;
  RdmaLink peer;
  cudaStream_t final_st{};
  uint8_t *shared_w=nullptr,*hq=nullptr,*hs=nullptr;
  bf16* shared_out=nullptr;
  float* local=nullptr;
  void init(int rank,bool relay,int gid,RdmaLink& up,RdmaLink& down,cudaStream_t st) {
    int opt=0,child=0;
    tcp_xchg(up.tcp_fd,&rank,&opt,4);
    if(relay)tcp_xchg(down.tcp_fd,&opt,&child,4);
    enabled=opt!=0;
    if(!enabled)return;
    if(!relay) {
      peer.init(rank==1,h5_config("HYBRID5_CROSS"),19305,h5_device("HYBRID5_DEV_ROCEP1S0F0", "rocep1s0f0"),gid);
      peer.register_fwd(up.rx_base,kDirBytes+kCrossExtra);
      up.register_fwd(peer.rx_base,kDirBytes);
      peer.barrier();
      up.barrier();
      return;
    }
    down.barrier();
    CK(cudaStreamCreateWithFlags(&final_st,cudaStreamNonBlocking));
    CK(cudaMalloc(&shared_w,kEncoder*kShBlock));
    CK(cudaMalloc(&hq,size_t(kPrefillR/2)*kFullInter));
    CK(cudaMalloc(&hs,size_t(kPrefillR/2)*(kFullInter/32)));
    CK(cudaMalloc(&shared_out,size_t(kPipeSlots)*kPrefillR*kDim));
    CK(cudaMalloc(&local,size_t(kPipeSlots)*kPrefillR*kDim*4));
    auto* src=up.rx_base+slot_off(1);
    auto* flag=reinterpret_cast<volatile uint64_t*>(src+kShBlock);
    *flag=0;
    up.barrier();
    for(int L=0;L<kEncoder;L++) {
      await_pipe(src+kShBlock,L+1);
      CK(cudaMemcpyAsync(shared_w+L*kShBlock,src,kShBlock,cudaMemcpyHostToDevice,st));
      CK(cudaStreamSynchronize(st));
      up.barrier();
    }
  }

  void shared(int layer,int side,int m,const uint8_t* xq,const uint8_t* xs,
              bf16* result,cudaStream_t st,const uint8_t* from=nullptr) {
    const auto* a=shared_w+layer*kShBlock;
    const auto* c=a+kShMat+kShScale;
    const auto* b=c+kShMat+kShScale;
    const int start=side*m;
    if(!from)dsk::gemm_fp8_swiglu_p(xq+size_t(start)*kDim,xs+size_t(start)*(kDim/32),m,
                          a,a+kShMat,c,c+kShMat,kFullInter,kDim,hq,hs,st);
    else {
      size_t n=size_t(m)*kFullInter;
      CK(cudaMemcpyAsync(hq,from,n,cudaMemcpyHostToDevice,st));
      CK(cudaMemcpyAsync(hs,from+n,n/32,cudaMemcpyHostToDevice,st));
    }
    dsk::Fp8Seg out{b,b+kShMat,result,kDim};
    dsk::gemm_fp8_p(hq,hs,m,&out,1,kFullInter,st);
  }

  // Both directions make progress without waiting for a particular side.
  void pump(RdmaLink& up,int count,int slots,size_t bytes,uint64_t base) {
    for(int j=0;j<count;j++) {
      size_t lane=size_t(j%slots)*kCrossStride;
      auto* forward=up.rx_base+kDirBytes+lane;
      await_pipe(forward+bytes,base+j+1);
      peer.post_write_lkey(1,forward,bytes+8,peer.fwd_mr->lkey,lane);
    }
  }
  void return_peer(RdmaLink& up,int count,int slots,size_t bytes,uint64_t base) {
    for(int j=0;j<count;j++) {
      size_t lane=size_t(j%slots)*kCrossStride;
      auto* from=peer.rx_base+slot_off(1)+lane;
      await_pipe(from+bytes,base+j+1);
      up.post_write_lkey(1,from,bytes+8,up.fwd_mr->lkey,kDirBytes+lane-slot_off(1));
    }
  }
};
#else
static bool init_cross(RdmaLink& left,RdmaLink& right,const std::vector<CoordLayerW>& lw,cudaStream_t st) {
  int config=getenv("HYBRID5_PIPE_CROSS") && atoi(getenv("HYBRID5_PIPE_CROSS"))!=0;
  int rank;
  for(auto* link:{&left,&right})tcp_xchg(link->tcp_fd,&config,&rank,4);
  if(!config)return false;
  left.barrier();
  right.barrier();
  auto* dst=left.tx_base+slot_off(1);
  for(int L=0;L<kEncoder;L++){
    const auto& w=lw[L];
    size_t n=0;
    auto copy=[&](const uint8_t* p,size_t len){
      CK(cudaMemcpyAsync(dst+n,p,len,cudaMemcpyDeviceToHost,st));
      n+=len;
    };
    copy(w.sh_w1,kShMat);copy(w.sh_s1,kShScale);
    copy(w.sh_w3,kShMat);copy(w.sh_s3,kShScale);
    copy(w.sh_w2,kShMat);copy(w.sh_s2,kShScale);
    CK(cudaStreamSynchronize(st));
    *(volatile uint64_t*)(dst+kShBlock)=L+1;
    __sync_synchronize();
    left.post_write(1,dst,kShBlock+8);
    right.post_write_lkey(1,dst,kShBlock+8,right.fwd_mr->lkey);
    left.barrier();
    right.barrier();
  }
  fprintf(stderr,"[pipe] loaded %zu bytes of shared weights on both relays\n",kEncoder*kShBlock);
  return true;
}
#endif
