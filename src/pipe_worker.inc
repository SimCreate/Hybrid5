    // Pipeline lane i serves chunk i of every encoder layer. The next use of
    // the same lane depends on the preceding reply, so an RDMA source lives
    // until its peer has read it. Do not issue speculative ring operations here.
    if(hdr[0]==kOpPipe) {
      while(eng_done_seq.load(std::memory_order_acquire)!=last_eng_s)cpu_relax();
      const int M=R,S=hdr[2];
      if(M<3072 || M>kPrefillR || M%16 || S<3 || S>kPipeSlots) DIE("bad pipeline size %d x %d",S,M);
      const size_t send=moe_up_bytes(M), recv=moe_down_bytes(M);
      const int count=kEncoder*S, n=M*kDim;
      auto off=[&](int j){return slot_off(1)+(j%S)*kPipeStride;};
      const bool cross=hdr[3]&2, split_up=hdr[3]&8;
      const int ordered=(hdr[3]>>4)&15;
      const int variant=(hdr[3]>>8)&7, overlap=hdr[3]>>12;
      hybrid_pf_up_variant(variant);
      if(ordered>4)DIE("bad prefill order");
      const size_t extra_q=size_t(M/2)*kFullInter*33/32;
      if(cross && !cross_pipe.enabled)DIE("missing cross link");
      if(hdr[3]&1) {
        if(is_relay) {
          const auto* rows=reinterpret_cast<const PipeRows*>(rx+slot_off(1)+kPipeEdge);
          if(!rows->valid(M*S))DIE("invalid pipe descriptor");
          for(int e=0;e<2;e++)
            *(volatile uint64_t*)(down.rx_base+slot_off(1)+kPipeEdge+rows->flag(e,3-rank))=0;
          __sync_synchronize();
          down.post_write_lkey(1,rows,sizeof(PipeRows)+size_t(M)*S*48*4,down.fwd_mr->lkey,kPipeEdge);
        }
        eng_req_R=-M*S;
        last_eng_s=seq;
        eng_req_seq.store(seq,std::memory_order_release);
      }
      if(is_relay)down.post_write_lkey(0,rx,kEngramDownBytes+8,down.fwd_mr->lkey);
      for(int j=0;j<S;j++) {
        *(volatile uint64_t*)(up.rx_base+off(j)+recv)=0;
        if(is_relay && split_up)*(volatile uint64_t*)(up.rx_base+off(j)+recv+8+extra_q)=0;
        if(is_relay)*(volatile uint64_t*)(down.rx_base+off(j)+send)=0;
      }
      const size_t half=send/2;
      auto edge=[&](int j){return kDirBytes+(j%S)*kCrossStride;};
      if(cross)for(int j=0;j<S;j++) {
        if(is_relay)*(volatile uint64_t*)(down.rx_base+edge(j)+half)=0;
        else {
          *(volatile uint64_t*)(up.rx_base+edge(j)+half)=0;
          *(volatile uint64_t*)(cross_pipe.peer.rx_base+slot_off(1)+j*kCrossStride+half)=0;
        }
      }
      __sync_synchronize();
      last_pf_rows=0;
      CK(cudaMemsetAsync(moe_pf_ws,0,hybrid_pf_bytes(M),st));
      if(ordered!=1)hybrid_pf_init(M,moe_pf_ws,st);
      CK(cudaStreamSynchronize(st));
      if(cross && !is_relay)cross_pipe.peer.barrier();
      if(is_relay)down.barrier();
      up.barrier();
      auto tstart=std::chrono::steady_clock::now();
      double waitin=0,waitchild=0;
      // Forward the routed activation to the leaf as soon as it arrives.
      // A separate stream can stage the next chunk while this one computes.
      const bool leaf_out=!is_relay && ordered!=1 && (overlap&16);
      const bool fast=overlap&32;
      const bool direct=overlap&4,stage=(overlap&8) && !direct;
      const bool early=(is_relay && (overlap&2)) || stage;
      std::atomic<int> available{0},released{0};
      std::thread producer;
      auto read_input=[&](int j) {
        auto* in=up.rx_base+off(j);
        await_pipe(in+recv,seq+j+1);
        if(is_relay)down.post_write_lkey(1,in,recv+8,down.fwd_mr->lkey,off(j)-slot_off(1));
        if(stage) {
          while(released.load(std::memory_order_acquire)<j-1)cpu_relax();
          CK(cudaMemcpyAsync(pf_device_input+(j&1)*recv,in,recv,cudaMemcpyHostToDevice,pipe_stage));
          CK(cudaStreamSynchronize(pipe_stage));
        }
      };
      if(early)producer=std::thread([&] {
        CK(cudaSetDevice(0));
        for(int j=0;j<count;j++) {
          read_input(j);
          available.store(j+1,std::memory_order_release);
        }
      });
      auto acquire=[&](int j)->const uint8_t* {
        const auto t0=std::chrono::steady_clock::now();
        if(early) {
          while(available.load(std::memory_order_acquire)<=j)cpu_relax();
        } else read_input(j);
        waitin+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        if(direct)return up.d_rx_base+off(j);
        if(stage)return pf_device_input+(j&1)*recv;
        CK(cudaMemcpyAsync(pf_device_input,up.rx_base+off(j),recv,cudaMemcpyHostToDevice,st));
        return pf_device_input;
      };
      if(cross && is_relay) {
        const int own=(rank-2)*n/2;
        auto& cp=cross_pipe;
        const bool vect=overlap&64,prioritize=overlap&128;
        std::atomic<int> ready{0},paired{0};
        cudaEvent_t local_done[kPipeSlots]{};
        if(prioritize)for(int p=0;p<S;p++)CK(cudaEventCreateWithFlags(local_done+p,cudaEventDisableTiming));
        std::thread collect([&]{
          CK(cudaSetDevice(0));
          for(int j=0;j<count;j++) {
            while(ready.load(std::memory_order_acquire)<=j)cpu_relax();
            auto t0=std::chrono::steady_clock::now();
            await_pipe(down.rx_base+off(j)+send,seq+j+1);
            waitchild+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
            const auto* child=reinterpret_cast<const bf16*>(down.d_rx_base+off(j));
            auto* parts=reinterpret_cast<bf16*>(down.d_tx_base+off(j));
            const auto* y=cp.local+size_t(j%S)*n;
            // The second half is sent to the peer. Release it first to
            // overlap the transfer with this relay's remaining reduction.
            auto pair=[&](int from,bf16* dst) {
              if(vect)k_sum_pipe_pair<<<768,256,0,pipe_sum>>>(y+from,child+from,dst,n/2);
              else k_sum_relay_f32_bf16<<<(n/2+255)/256,256,0,pipe_sum>>>(y+from,child+from,dst,n/2);
            };
            if(prioritize)CK(cudaStreamWaitEvent(pipe_sum,local_done[j%S],0));
            else pair(own,parts);
            pair(n/2-own,parts+n/2);
            CK(cudaStreamSynchronize(pipe_sum));
            uint8_t* dst=down.tx_base+off(j)+half;
            *(volatile uint64_t*)(dst+half)=seq+j+1;
            __sync_synchronize();
            down.post_write_lkey(1,dst,half+8,down.mr->lkey,edge(j)-slot_off(1));
            if(prioritize) {
              pair(own,parts);
              CK(cudaStreamSynchronize(pipe_sum));
            }
            paired.store(j+1,std::memory_order_release);
          }
        });
        std::thread finish([&]{
          CK(cudaSetDevice(0));
          for(int j=0;j<count;j++) {
            while(paired.load(std::memory_order_acquire)<=j)cpu_relax();
            await_pipe(down.rx_base+edge(j)+half,seq+j+1);
            const auto* a=reinterpret_cast<const bf16*>(down.d_tx_base+off(j));
            const auto* b=reinterpret_cast<const bf16*>(down.d_rx_base+edge(j));
            auto* target=reinterpret_cast<bf16*>(up.d_tx_base+off(j));
            if(prioritize)while(released.load(std::memory_order_acquire)<=j)cpu_relax();
            if(vect)k_sum_pipe_final<<<768,256,0,cp.final_st>>>(own?b:a,own?a:b,
                     cp.shared_out+size_t(j%S)*n/2,target,n/2);
            else k_sum_coord_bf16_sh<<<(n/2+255)/256,256,0,cp.final_st>>>(own?b:a,own?a:b,
                     cp.shared_out+size_t(j%S)*n/2,target,n/2);
            CK(cudaStreamSynchronize(cp.final_st));
            auto* out=up.tx_base+off(j);
            *(volatile uint64_t*)(out+half)=seq+j+1;
            __sync_synchronize();
            up.post_write_lkey(1,out,half+8,up.mr->lkey,off(j)-slot_off(1));
          }
        });
        for(int j=0;j<count;j++) {
          uint8_t* in=up.rx_base+off(j);
          const auto* xq=acquire(j);
          const auto* xs=xq+size_t(M)*kDim;
          const int* idx=reinterpret_cast<const int*>(xs+size_t(M)*(kDim/32));
          const float* rwts=reinterpret_cast<const float*>(idx+size_t(M)*kTopK);
          hybrid_pf_moe(xq,xs,M,idx,rwts,layers[j/S].moe,moe_pf_ws,cp.local+size_t(j%S)*n,st,ordered,nullptr,fast);
          if(prioritize) {
            CK(cudaEventRecord(local_done[j%S],st));
            ready.store(j+1,std::memory_order_release);
          }
          if(split_up)await_pipe(in+recv+8+extra_q,seq+j+1);
          cp.shared(j/S,rank-2,M/2,xq,xs,cp.shared_out+size_t(j%S)*n/2,st,split_up?in+recv+8:nullptr);
          CK(cudaStreamSynchronize(st));
          released.store(j+1,std::memory_order_release);
          if(!prioritize)ready.store(j+1,std::memory_order_release);
        }
        collect.join();
        finish.join();
        if(prioritize)for(int p=0;p<S;p++)CK(cudaEventDestroy(local_done[p]));
      } else {
      std::thread forward,send_back;
      if(cross) {
        forward=std::thread([&]{cross_pipe.pump(up,count,S,half,seq);});
        send_back=std::thread([&]{cross_pipe.return_peer(up,count,S,half,seq);});
      }
      for(int j=0;j<count+int(is_relay);j++) {
        auto* target=d_ymoe+(j&1)*size_t(n);
        if(j<count) {
          const auto* xq=acquire(j);
          const auto* xs=xq+size_t(M)*kDim;
          const int* idx=reinterpret_cast<const int*>(xs+size_t(M)*(kDim/32));
          const float* rwts=reinterpret_cast<const float*>(idx+size_t(M)*kTopK);
          hybrid_pf_moe(xq,xs,M,idx,rwts,layers[j/S].moe,moe_pf_ws,target,st,ordered,
                        leaf_out?up.d_tx_base+off(j):nullptr,fast);
          if(!is_relay && !leaf_out)k_copy_f32_to_bf16<<<(n+255)/256,256,0,st>>>(target,reinterpret_cast<bf16*>(up.d_tx_base+off(j)),n);
        }
        const int complete=j-int(is_relay);
        if(is_relay && complete>=0) {
          auto t0=std::chrono::steady_clock::now();
          await_pipe(down.rx_base+off(complete)+send,seq+complete+1);
          waitchild+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
          k_sum_relay_f32_bf16<<<(n+255)/256,256,0,pipe_sum>>>(
              d_ymoe+size_t(complete&1)*n,reinterpret_cast<const bf16*>(down.d_rx_base+off(complete)),
              reinterpret_cast<bf16*>(up.d_tx_base+off(complete)),n);
          CK(cudaStreamSynchronize(pipe_sum));
        }
        if(!is_relay)CK(cudaStreamSynchronize(st));
        if(complete>=0) {
          uint8_t* out=up.tx_base+off(complete);
          *(volatile uint64_t*)(out+send)=seq+complete+1;
          __sync_synchronize();
          up.post_write_lkey(1,out,send+8,up.mr->lkey,off(complete)-slot_off(1));
        }
        if(is_relay)CK(cudaStreamSynchronize(st));
        released.store(j+1,std::memory_order_release);
      }
      if(cross){forward.join();send_back.join();}
      }
      if(early)producer.join();
      hybrid_pf_up_variant(0);
      seq+=count;
      k_zero_rx_flags_spark<<<1,2*kMaxR,0,st>>>(up.d_rx_base,is_relay?down.d_rx_base:nullptr);
      CK(cudaStreamSynchronize(st));
      if(cross && !is_relay)cross_pipe.peer.barrier();
      if(is_relay)down.barrier();
      up.barrier();
      if(trace_moe)fprintf(stderr,"[pipeworker] %d %d %d %.2f %.2f %.2f\n",rank,M,S,
         std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tstart).count(),waitin,waitchild);
      continue;
    }
