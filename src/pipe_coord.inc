  auto encode_wave=[&](const std::vector<int32_t>& input,std::vector<int32_t>& hist,int M,int S,int pad,bool final) {
    const int first=(int)hist.size();
    if(M<3072 || M>kPrefillR || M%16 || S<3 || S>kPipeSlots || pad<0 || pad>=16*S || first+S*M-pad>input.size())
      DIE("invalid encoder shape: %d + %d x %d",first,S,M);
    auto start=PfClock::now();
    CK(cudaMemcpyAsync(pipe_ids,input.data()+first,(size_t(M)*S-pad)*4,cudaMemcpyHostToDevice,st));
    const int rows=M*S;
    const size_t side=slot_off(1)+kPipeEdge;
    auto* map=reinterpret_cast<PipeRows*>(left.tx_base+side);
    auto* ids=reinterpret_cast<uint32_t*>(map+1);
    *map={};
    engram::hash_positions(emap,input.data(),nullptr,first,rows-pad,ids);
    for(int r=rows-pad;r<rows;r++)std::copy_n(ids,48,ids+r*48);
    auto split=engram::Split::of(emap);
    std::vector<uint32_t> src(size_t(rows)*48);
    for(int e=0;e<2;e++)for(int i=0;i<rows;i++)for(int c=0;c<24;c++) {
      int owner=split.owner(e,ids[i*48+e*24+c]);
      src[(e*rows+i)*24+c]=(uint32_t(owner)<<30)|map->cells[e][owner]++;
    }
    const bool compact=map->valid(rows) && !getenv("HYBRID5_LEGACY_ENGRAM");
    if(compact) {
      for(int e=0;e<2;e++) {
        uint32_t starts[4];
        for(int r=0;r<4;r++)starts[r]=uint32_t(map->begin(e,r))|(uint32_t(PipeRows::lane(r))<<31);
        for(int i=e*rows*24;i<(e+1)*rows*24;i++)
          src[i]=starts[src[i]>>30]+(src[i]&0x3fffffffu)*kEngramRow;
      }
      CK(cudaMemcpyAsync(pipe_sources,src.data(),src.size()*4,cudaMemcpyHostToDevice,st));
      hist.insert(hist.end(),input.begin()+first,input.begin()+first+rows-pad);
    } else {
      for(int i=0;i<S;i++){
        const int pos=first+i*M;
        int active=M-((i==S-1)?pad:0);
        fetch_engram(hist,pos,input.data()+pos,active,nullptr,pipe[i],1);
        hist.insert(hist.end(),input.begin()+pos,input.begin()+pos+active);
        CK(cudaStreamSynchronize(st));
      }
    }
    const int count=kEncoder*S;
    int style=have_cross?2:0;
    const bool digest=getenv("HYBRID5_PIPE_CHECK");
    if(digest) {
      unsigned long long empty[kPipeSlots*kEncoder]{};
      CK(cudaMemcpyToSymbol(pipe_checks,empty,sizeof(empty)));
    }
    int prev_mode=hybrid_attn_mode;
    hybrid_attn_mode=4;
    int ahead=2,up_kernel=0,overlap=249;
    if(const char* f=getenv("HYBRID5_PIPE_PLAN")) {
      std::ifstream in(f);
      int a,v,x;
      if((in>>a>>v) && a>=1 && a<qsize && v>=0 && v<=9) {
        ahead=a;
        hybrid_attn_mode=v;
        if((in>>x) && x>=0 && x<=18 && (x&3)!=3)style=x;
        int slots,u,o;
        if((in>>slots>>u) && u>=0 && u<=7)up_kernel=u;
        if((in>>o) && o>=0 && o<=255)overlap=o;
      }
    }
    ahead=std::min(ahead,S-2);
    const int ordered=style>>2;
    const bool cross=have_cross && (style&3),split_up=cross && (style&2);
    const size_t extra_q=size_t(M/2)*kFullInter*33/32;

    const size_t sent=moe_down_bytes(M), received=moe_up_bytes(M)/(cross?2:1);
    auto offset=[&](int j){return slot_off(1)+(j%S)*kPipeStride;};
    uint32_t cmd[4]={kOpPipe,(uint32_t)M,(uint32_t)S,uint32_t(compact)|(uint32_t(cross)<<1)|(uint32_t(ordered)<<4)|(uint32_t(split_up)<<3)|(uint32_t(up_kernel)<<8)|(uint32_t(overlap)<<12)};
    ++seq;
    for(auto* link:{&left,&right}){
      for(int i=0;i<S;i++)*(volatile uint64_t*)(link->rx_base+offset(i)+received)=0;
      if(compact) {
        for(int e=0;e<2;e++)for(int r=0;r<4;r++)if(PipeRows::lane(r)==(link==&right))
          *(volatile uint64_t*)(link->rx_base+side+map->flag(e,r))=0;
        __sync_synchronize();
        link->post_write_lkey(1,map,sizeof(*map)+size_t(rows)*48*4,
                              link==&left?link->mr->lkey:link->fwd_mr->lkey,kPipeEdge);
      }
      memcpy(link->tx_base,cmd,sizeof(cmd));
      *(volatile uint64_t*)(link->tx_base+kEngramDownBytes)=seq;
      __sync_synchronize();
      link->post_write(0,link->tx_base,kEngramDownBytes+8);
    }
    left.barrier();
    right.barrier();

    auto ready=PfClock::now();
    int variant=hybrid_attn_mode;
    double wait_ms=0;
    auto tick=[&](int j,int n,cudaStream_t stream) {
      if(profile_steps)profile_tick<<<1,1,0,stream>>>(768+j*16+n);
    };
    // Replies for layer L-1, chunk i only feed layer L of that same chunk.
    // Chunk order within a layer preserves the causal window and compressor.
    for(int j=0;j<count+S;j++){
      const int i=j%S,L=j/S,pos=first+i*M,p=j%qsize;
      int live=M-((i==S-1)?pad:0);
      tick(j,0,st);
      // Fetch the next input on a separate copy engine while the GPU works.
      if(j+ahead>=S && j+ahead<count+S) {
        const int job=j+ahead-S,q=(j+ahead)%qsize;
        uint64_t want=seq+job+1;
        int k=0;
        CK(cudaStreamWaitEvent(download,consumed[q],0));
        tick(j,8,download);
        for(auto* link:{&left,&right}){
          auto* ready_flag=reinterpret_cast<const uint64_t*>(link->d_rx_base+offset(job)+received);
          k_pipe_wait<<<1,1,0,download>>>(ready_flag,want);
          tick(j,9+k*2,download);
          auto* dst=cross?replies[q][0]+k*(received/2):replies[q][k];
          CK(cudaMemcpyAsync(dst,link->rx_base+offset(job),received,cudaMemcpyHostToDevice,download));
          k++;
          tick(j,8+k*2,download);
        }
        CK(cudaEventRecord(replies_ready[q],download));
      }
      auto& b=pipe[i];
      if(j)stamp(16*((j-1)/S)+11);
      k_pipe_positions<<<(M+255)/256,256,0,st>>>(d_pos,pos,live);
      if(!L) {
        k_embed_R<<<live,256,0,st>>>(d_embed,pipe_ids+i*M,d_x,b.pm[0]);
      } else {
        CK(cudaStreamWaitEvent(st,replies_ready[p],0));
        tick(j,1,st);
        stamp(16*((j-1)/S)+12);
        const int n=kDim*live;
        if(!cross)k_sum_coord_bf16_sh<<<(n+255)/256,256,0,st>>>(replies[p][0],replies[p][1],b.sh,d_sub,n);
        auto* y=cross?replies[p][0]:d_sub;
        if(digest)pipe_check<<<1024,256,0,st>>>(y,n,j-S);
        post_pre(y,b.mid,b.post,b.comb,b.pm[L&1],live,d_x,d_yraw,st);
        CK(cudaEventRecord(consumed[p],st));
      }
      if(j)stamp(16*((j-1)/S)+13);
      if(compact && model::engram_layer(L)) {
        const int e=model::engram_index(L);
        if(!i)for(int r=0;r<4;r++)
          await_pipe((PipeRows::lane(r)?right:left).rx_base+side+map->flag(e,r),seq);
        k_pipe_engram<<<M*3,256,0,st>>>(left.d_rx_base+side,right.d_rx_base+side,
                                     pipe_sources+(e*rows+i*M)*24,b.eq[e],b.es[e]);
      }
      if(L<kEncoder){
        tick(j,2,st);
        pf_attention(L,live,pos,nullptr,false,false,b,nullptr,0,routeq,routes,j?uploaded[(j-1)&1]:nullptr);
        if(live<M)k_pipe_pad<<<M-live,256,0,st>>>(live,M,routeq,routes,d_ridx,d_rwts);
        tick(j,3,st);
        CK(cudaEventRecord(routed,st));
        CK(cudaStreamWaitEvent(upload,routed,0));
        tick(j,5,upload);
        uint8_t* dst=left.tx_base+offset(j);
        auto send_part=[&](const void* src,size_t bytes){
          CK(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToHost,upload));
          dst+=bytes;
        };
        send_part(routeq,size_t(M)*kDim);
        send_part(routes,size_t(M)*(kDim/32));
        send_part(d_ridx,size_t(M)*kTopK*4);
        send_part(d_rwts,size_t(M)*kTopK*4);
        if(split_up) {
          if(overlap&1) CK(cudaEventRecord(input_ready[j&1],upload));
          const auto& w=lw[L];
          dsk::hybrid_gemm_fp8_swiglu_p(routeq,routes,M,w.sh_w1,w.sh_s1,w.sh_w3,w.sh_s3,kFullInter,kDim,d_shq,d_shs,st);
          CK(cudaEventRecord(routed,st));
          CK(cudaStreamWaitEvent(upload,routed,0));
          size_t part=size_t(M/2)*kFullInter;
          for(int a=0;a<2;a++) {
            dst+=8;
            send_part(d_shq+a*part,part);
            send_part(d_shs+a*part/32,part/32);
          }
        }
        tick(j,6,upload);
        CK(cudaEventRecord(uploaded[j&1],upload));
        if(!cross)pf_shared(L,M,b,routeq,routes);
        else stamp(16*L+10);
        tick(j,4,st);
        CK(cudaStreamWaitEvent(st,ev_sa_out,0));
      } else {
        // Only the final 128 encoder states feed decoder layers 20..39.
        // Project and compress each real position once, including that tail.
        const auto& w=lw[L];
        const int k=model::kv_slot(kEncoder);
        dsk::rmsnorm(d_yraw,w.attn_norm,live,kDim,kNormEps,d_y,nullptr,nullptr,st);
        attn::CompressorWeights cw{model::ratio_of(L),U(w.c_wkv),U(w.c_wgate),U(w.c_norm),U(w.c_wk),U(w.c_knorm)};
        dsk::compressor_project_p(U(d_y),cw,d_ckvf,d_cscf,live,st);
        dsk::compressor_emit_p(d_ckvf,d_cscf,d_pos,live,cw,carry[k],rope_yarn,ckv[k],ik[k],st);
        if(final && i==S-1) {
          for(auto v:{std::make_pair(d_x,kHcDim),std::make_pair(d_yraw,kDim)})
            CK(cudaMemcpyAsync(v.first,v.first+size_t(live-128)*v.second,128ull*v.second*sizeof(bf16),
                               cudaMemcpyDeviceToDevice,st));
        }
      }
      // Publish packet j-1 while the GPU is already processing j.
      // Only the router buffers are held until that packet's DMA completes.
      if(j>0 && j<=count) {
        const int job=j-1;
        auto t0=PfClock::now();
        // The route payload is independent of the shared expert.
        const bool early=split_up && (overlap&1);
        CK(cudaEventSynchronize(early?input_ready[job&1]:uploaded[job&1]));
        wait_ms+=std::chrono::duration<double,std::milli>(PfClock::now()-t0).count();
        auto* buf=left.tx_base+offset(job);
        *(volatile uint64_t*)(buf+sent)=seq+job+1;
        __sync_synchronize();
        left.post_write_lkey(1,buf,sent+8,left.mr->lkey,offset(job)-slot_off(1));
        right.post_write_lkey(1,buf,sent+8,right.fwd_mr->lkey,offset(job)-slot_off(1));
        if(split_up) {
          if(early) {
            auto t1=PfClock::now();
            CK(cudaEventSynchronize(uploaded[job&1]));
            wait_ms+=std::chrono::duration<double,std::milli>(PfClock::now()-t1).count();
          }
          auto* first=buf+sent+8;
          auto* other=first+extra_q+8;
          *(volatile uint64_t*)(first+extra_q)=seq+job+1;
          *(volatile uint64_t*)(other+extra_q)=seq+job+1;
          __sync_synchronize();
          const size_t dest=offset(job)-slot_off(1)+sent+8;
          left.post_write_lkey(1,first,extra_q+8,left.mr->lkey,dest);
          right.post_write_lkey(1,other,extra_q+8,right.fwd_mr->lkey,dest);
        }
      }
      if(L==kEncoder)CK(cudaStreamSynchronize(st));
    }
    seq+=count;
    hybrid_attn_mode=prev_mode;
    left.barrier();
    right.barrier();
    k_zero_rx_flags_5090<<<1,2*kMaxR,0,st>>>(left.d_rx_base,right.d_rx_base);
    CK(cudaStreamSynchronize(st));
    auto end=PfClock::now();
    if(digest) {
      unsigned long long sums[kPipeSlots*kEncoder];
      CK(cudaMemcpyFromSymbol(sums,pipe_checks,sizeof(sums)));
      fprintf(stderr,"[pipecheck] %d %d %d %d",first,M,S,style+up_kernel*100+overlap*1000);
      for(int j=0;j<count;j++)fprintf(stderr," %016llx",sums[j]);
      fprintf(stderr,"\n");
    }
    if(profile_steps) {
      uint64_t times[3072];
      CK(cudaMemcpyFromSymbol(times,profile_ticks,sizeof(times)));
      for(int j=S*8;j<S*10;j++) {
        fprintf(stderr,"[pipejob] %d",j);
        for(int i:{0,1,2,3,4,5,6,8,9,10,11,12})
          fprintf(stderr," %.3f",(int64_t(times[768+j*16+i])-int64_t(times[768+S*8*16]))*1.e-6);
        fprintf(stderr,"\n");
      }
      CK(cudaMemcpyFromSymbol(times,profile_ticks,sizeof(times)));
      fprintf(stderr,"[pipeparts] %d %d",M,first);
      for(int i=0;i<13;i++) {
        double elapsed=0;
        for(int l=0;l<kEncoder;l++)elapsed+=(times[l*16+i+1]-times[l*16+i])*1.e-6;
        fprintf(stderr," %.3f",elapsed);
      }
      fprintf(stderr,"\n");
    }
    double ms=std::chrono::duration<double,std::milli>(end-start).count();
    double setup=std::chrono::duration<double,std::milli>(ready-start).count();
    fprintf(stderr,"[pipe] pos=%d m=%d chunks=%d total=%.2f setup=%.2f wait=%.2f rate=%.2f ahead=%d attention=%d cross=%d up=%d overlap=%d\n",
            first,M,S,ms,setup,wait_ms,1000.*(M*S-pad)/ms,ahead,variant,style,up_kernel,overlap);
  };

  auto encode_prefix=[&](const std::vector<int32_t>& input,std::vector<int32_t>& hist,int tail_start) {
    constexpr int cap=kPipeSlots*kPrefillR;
    for(int waves=(tail_start+cap-1)/cap;waves>0;--waves) {
      int span=(tail_start-(int)hist.size())/waves;
      int desired=span<26200?5:6;
      if(const char* f=getenv("HYBRID5_PIPE_PLAN")) {
        std::ifstream in(f);
        int a,v,x,d;
        if((in>>a>>v>>x>>d) && d>=4 && d<=6)desired=d;
      }
      int chunks=std::clamp(std::min(desired,span/3072),4,kPipeSlots);
      chunks=std::max(chunks,(span+kPrefillR-1)/kPrefillR);
      int rows=(span+16*chunks-1)/(16*chunks)*16;
      encode_wave(input,hist,rows,chunks,waves==1?rows*chunks-span:0,waves==1);
    }
    return (int)hist.size();
  };
