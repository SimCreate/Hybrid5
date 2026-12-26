// Included by batch_loop.inc inside run_coord_daemon. The coordinator alone
// owns CUDA and RDMA. One reader may parse a partial request off-thread.
  const bool cb_enabled=batch_size>1 && !getenv("HYBRID5_SERIAL_DRAFT") &&
    (!getenv("HYBRID5_CONTINUOUS") || atoi(getenv("HYBRID5_CONTINUOUS"))!=0);
  auto continuous=[&]{return cb_enabled && !route.audit && !hist_file;};
  std::future<Client> incoming;
  Client resuming;
  auto arrival=[&] {
    if(pending.empty()){
      if(!incoming.valid()){
        pollfd p{srv,POLLIN,0};
        if(poll(&p,1,0)<=0 || !(p.revents&POLLIN))return false;
        incoming=std::async(std::launch::async,read_client,srv);
      }
      if(incoming.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return false;
      auto c=incoming.get();
      if(c.fd==-1)return false; // includes the empty health probe
      pending.push_back(std::move(c));
    }
    auto& c=pending.front();
    if(c.fd<0 || !c.req.images.empty())return false; // shutdown or solo vision request
    if(c.disconnected()){close(c.fd);pending.pop_front();return false;}
    c.original=int(c.req.prompt_ids.size());
    c.req.max_tokens=std::min(c.req.max_tokens,kContext-c.original-kDraftR);
    c.pages=h5cb::Pages::need(c.original,c.req.max_tokens);
    return c.pages<kBatchSize;
  };
  auto fits_after=[&](int pages){return pages+pending.front().pages<=kBatchSize;};

  auto move_ring=[&](int pos,int src,int from,int dst,int to) {
    h5cb::move_window(pos,src,from,dst,to,[&](int a,int b,int n){
      for(auto& w:wins){
        CK(cudaMemcpyAsync(w.kv+b*kHead,w.kv+a*kHead,size_t(n)*kHead,cudaMemcpyDeviceToDevice,st));
        CK(cudaMemcpyAsync(w.sc+b*16,w.sc+a*16,size_t(n)*16,cudaMemcpyDeviceToDevice,st));
      }
    });
  };
  // Slide the survivor back to the original base. Copy at most the distance
  // between bases in each DMA, including when source and target spans overlap.
  auto restore_solo=[&](int slot,Client& c) {
    const int pos=int(c.req.prompt_ids.size())-1;
    move_ring(pos,slot*kBatchWindow,kBatchWindow,0,kMainRing);
    if(slot){
      auto shift=[&](auto* p,size_t delta,size_t len) {
        for(size_t i=0;i<len;i+=delta)
          CK(cudaMemcpyAsync(p+i,p+i+delta,std::min(delta,len-i)*sizeof(*p),cudaMemcpyDeviceToDevice,st));
      };
      for(int k=0;k<4;k++){
        size_t ratio=k==3?1:2, off=size_t(slot)*kBatchContext/ratio, n=pos/ratio;
        shift(ckv[k].kv,off*256,n*256);shift(ckv[k].sc,off*32,n*32);
        shift(ik[k].k,off*64,n*64);shift(ik[k].sc,off*4,n*4);
        shift(carry[k].kv,slot*16*kHead,16*kHead);
        shift(carry[k].score,slot*16*kHead,16*kHead);
      }
    }
    if(c.req.spec)dspark_local.promote_slot(slot,pos,st);
    else CK(cudaStreamSynchronize(st));
    resuming=std::move(c);
  };
  // One numeric completion per request, including a survivor that finishes
  // in the solo loop. Do not count its tokens twice as an aggregate batch.
  auto log_stream=[](const Client& c,int gen,int steps,double rate){
    fprintf(stderr,"[continuous] done streams=%d prompt=%d cached=%d pf=%.2f ms generated=%d steps=%d packed=%d %.2f tok/s\n",
            c.peak,c.original,c.cached,c.pf_ms,gen,steps,c.paired,rate);
  };
  auto draw_for=[](const Client& c){
    return Sampling{c.req.seed,c.req.temperature>0?1.f/c.req.temperature:0.f,0.f};
  };

  // The packed windows occupy only the first half of the 16K solo ring.
  // Use the other half for one incremental prefill. Offset compressed arrays
  // and index keys together. Only uncaptured prefill sees these temporary views.
  constexpr int stage_base=kBatchWindow*kBatchSize, stage_ring=kMainRing-stage_base;
  static_assert(stage_ring>=kBatchRows+attn::kWindow && !(stage_ring&(stage_ring-1)));
  auto prefill_slice=[&](Client& c,int slot,int offset,int& first,std::vector<int32_t>& encoded) {
    auto& ids=c.req.prompt_ids;
    const bool pipeline=pipe_min && !c.cached && c.original>=3*3072 &&
                        !getenv("HYBRID5_FULL_PREFILL");
    const int remaining=c.original-offset;
    const auto wave=pipeline?h5cb::plan(remaining):h5cb::Wave{};
    const int n=pipeline?wave.length:h5cb::chunk(remaining,kBatchRows);
    const bool final=offset+n==c.original;
    const int lo=std::max(offset,c.original-attn::kWindow);
    const bool draft=c.req.spec && offset+n>lo;
    if(!offset){
      for(auto& b:carry){
        CK(cudaMemsetAsync(b.kv+slot*16*kHead,0,16*kHead*sizeof(float),st));
        CK(cudaMemsetAsync(b.score+slot*16*kHead,0,16*kHead*sizeof(float),st));
      }
    }
    if(n<16){
      // Short inputs can go straight into the permanent packed slot.
      int32_t out[kMaxR];
      BatchRows rows;
      rows.add(slot,ids.data(),offset,n,emap,c.pages);
      Sampling draws[kMaxR];
      std::fill_n(draws,n,draw_for(c));
      CK(cudaMemcpyToSymbolAsync(packed_sampler,draws,n*sizeof(Sampling),0,cudaMemcpyHostToDevice,st));
      run_step_R({},0,ids.data()+offset,n,out,false,nullptr,0,false,false,nullptr,nullptr,nullptr,nullptr,&rows);
      first=out[n-1];
      if(draft){
        DraftSource part{slot,0,n,offset,0};
        dspark_local.accept_slots(U(d_main_hidden),&part,1,st);
      }
      return n;
    }
    auto base_wins=wins;
    attn::Compressed cs[4];
    attn::IndexKeys ks[4];
    attn::CompressorCarry bs[4];
    for(auto& w:wins){
      w.kv+=stage_base*kHead; w.sc+=stage_base*16; w.mask=stage_ring-1;
    }
    for(int k=0;k<4;k++){
      cs[k]=ckv[k];ks[k]=ik[k];bs[k]=carry[k];
      const int stride=kBatchContext/(k==3?1:2), off=slot*stride;
      ckv[k].cap=ik[k].cap=c.pages*stride;
      ckv[k].kv+=off*256; ckv[k].sc+=off*32;
      ik[k].k+=off*64; ik[k].sc+=off*4;
      carry[k].kv+=slot*16*kHead; carry[k].score+=slot*16*kHead;
    }
    Sampling draw=draw_for(c);
    CK(cudaMemcpyToSymbolAsync(sampler,&draw,sizeof(draw),0,cudaMemcpyHostToDevice,st));
    if(pipeline){
      if(!offset){
        encoded.clear();encoded.reserve(c.original);
        hot.borrow();
        encoding_join=true;
      }
      encode_wave(ids,encoded,wave.rows,wave.chunks,wave.pad,final);
      if(final){
        const int replay=c.original-attn::kWindow;
        encoded.resize(replay);
        run_prefill_chunk(encoded,replay,ids.data()+replay,attn::kWindow,true,draft,&first,nullptr,replay);
        c.floor=c.original;
        encoding_join=false;
      }
    } else {
      const int back=std::min(offset,engram::kMaxNgram-1);
      std::vector<int32_t> tail(ids.begin()+offset-back,ids.begin()+offset);
      run_prefill_chunk(tail,offset,ids.data()+offset,n,final,draft,&first);
    }
    wins.swap(base_wins);
    for(int k=0;k<4;k++){ckv[k]=cs[k];ik[k]=ks[k];carry[k]=bs[k];}
    if(draft){
      DraftSource part{slot,pipeline?0:lo-offset,offset+n-lo,lo,0};
      dspark_local.accept_slots(U(d_pf_main_hidden),&part,1,st);
    }
    if(final)move_ring(c.original,stage_base,stage_ring,slot*kBatchWindow,kBatchWindow);
    return n;
  };

  // At entry every live request has an emitted anchor and a primed draft
  // window. A joining request is not decoder-visible until its last slice.
  auto run_continuous=[&](std::vector<Client>& initial) {
    cached_hist.clear();cache_floor=0;cached_spec=false;solo_route=false;
    Sampling neutral{};
    CK(cudaMemcpyToSymbolAsync(sampler,&neutral,sizeof(neutral),0,cudaMemcpyHostToDevice,st));
    h5cb::Pages pages;
    Client lanes[kBatchSize];
    std::vector<int32_t> encoded;
    int live=0, filling=-1,offset=0,rounds=0,joined=0,peak=0;
    for(int i=0;i<(int)initial.size();i++)if(initial[i].fd>=0){
      auto& c=initial[i];
      if(!pages.reserve(i,c.pages))DIE("invalid initial reservation");
      lanes[i]=std::move(c);live++;
    }
    peak=live;
    int guard=route.core?kBatchContext:0;
    if(auto path=getenv("HYBRID5_LOCAL_GUARD");path && route.core){
      int value;
      if((std::ifstream(path)>>value) && value>=0 && value<=4096)guard=value;
    }
    auto drop=[&](int slot){
      auto& c=lanes[slot];
      if(slot==filling){filling=-1;encoding_join=false;}
      pages.release(slot,c.pages);
      close(c.fd);c=Client{};--live;
    };
    auto emit=[&](int slot,int token) {
      auto& c=lanes[slot];
      if(!c.emit(token)){drop(slot);return;}
      c.req.prompt_ids.push_back(token);
      if(c.active)return;
      const double ms=std::chrono::duration<double,std::milli>(PfClock::now()-c.decode).count();
      char buf[1024];
      const int n=snprintf(buf,sizeof(buf),
        "{\"done\":true,\"prompt_tokens\":%d,\"cached_tokens\":%d,\"gen_tokens\":%d,"
        "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"batch_size\":%d,\"packed_steps\":%d,"
        "\"steps\":%d,\"copy_steps\":%d,\"temperature\":%.8g,\"spec\":%s,\"tok_s\":%.2f,"
        "\"drafted\":%d,\"accepted\":%d,\"dspark_ms\":%.2f}\n",
        c.original,c.cached,c.generated,c.pf_ms,ms,c.peak,c.paired,c.steps,c.copies,
        double(c.req.temperature),c.req.spec?"true":"false",(c.generated-1)*1000/std::max(ms,.001),
        c.proposed,c.accepted,c.draft_ms);
      if(n>0 && n<int(sizeof(buf)))c.send_all(buf,n);
      log_stream(c,c.generated,c.steps,(c.generated-1)*1000/std::max(ms,.001));
      drop(slot);
    };
    const bool draft=batch_accept>=0.f && batch_accept<1.f;
    while(live){
      for(int i=0;i<kBatchSize;i++)if(lanes[i].fd>=0 && lanes[i].disconnected())drop(i);
      if(!live)break;
      if(filling<0 && live<batch_size && arrival()){
        auto& next=pending.front();
        int slot=pages.find(next.pages);
        if(slot>=0 && pages.reserve(slot,next.pages)){
          filling=slot;offset=0;
          auto& c=lanes[slot];
          c=std::move(next);pending.pop_front();
          c.req.prompt_ids.reserve(c.original+c.req.max_tokens);
          c.decode=PfClock::now();
          // Only exact prefill prefixes can be shared between clients.
          // Never publish the approximate tail of a guard16 batch.
          Snapshot* best=nullptr;
          if(c.req.cache)for(auto& prefix:slots){
            int n=prefix.ids.size();
            if(prefix.pictures.empty() && n>offset && n<c.original && (!c.req.spec || prefix.spec) &&
               std::equal(prefix.ids.begin(),prefix.ids.end(),c.req.prompt_ids.begin())){
              offset=n;best=&prefix;
            }
          }
          if(best && c.original>=3*3072 && offset<c.original/8){best=nullptr;offset=0;}
          if(best){
            c.floor=c.cached=offset;
            bool tiny=c.original-offset<16;
            transfer_snapshot(*best,false,slot,tiny?slot*kBatchWindow:stage_base,tiny?kBatchWindow:stage_ring);
          }
          ++live;++joined;peak=std::max(peak,live);
          fprintf(stderr,"[continuous] join slot=%d pages=%d input=%d live=%d\n",slot,c.pages,c.original,live);
        }
      }
      if(filling>=0){
        int first=0,slot=filling;
        auto& c=lanes[slot];
        offset+=prefill_slice(c,slot,offset,first,encoded);
        if(offset==c.original){
          filling=-1;
          auto now=PfClock::now();
          c.pf_ms=std::chrono::duration<double,std::milli>(now-c.decode).count();
          c.decode=now;c.peak=live;
          if(c.req.cache && c.original>=64)save_kv_snapshot(c.req.prompt_ids,c.req.spec,slot);
          emit(slot,first);
        }
      }
      if(live==1 && filling<0){
        for(int i=0;i<kBatchSize;i++)if(lanes[i].fd>=0)restore_solo(i,lanes[i]);
        break;
      }
      int active=0, take[kBatchSize]{}, nd=0;
      DraftSource src[kBatchSize];
      for(int i=0;i<kBatchSize;i++){
        auto& c=lanes[i];
        if(c.fd<0 || i==filling)continue;
        active++;
        if(draft && c.req.spec && c.req.max_drafts && c.generated+1<c.req.max_tokens)
          src[nd++]={i,0,0,int(c.req.prompt_ids.size())-1,c.last};
      }
      if(!active)continue;
      auto t=PfClock::now();
      if(nd)dspark_local.propose_group(U(d_pf_main_hidden),src,nd,batch_drafts,batch_surv,st);
      const double dm=std::chrono::duration<double,std::milli>(PfClock::now()-t).count();
      for(int r=active;r<kMaxR && nd;r++){
        int next=-1;
        float best=batch_accept;
        for(int j=0;j<nd;j++){
          const int i=src[j].slot;
          auto& c=lanes[i];
          if(take[i]>=std::min(5,c.req.max_drafts) || take[i]+1>=c.req.max_tokens-c.generated)continue;
          const float v=batch_surv[8*i+take[i]];
          if(v>best){next=i;best=v;}
        }
        if(next<0)break;
        ++take[next];
      }
      BatchRows rows;
      int32_t tokens[kMaxR],out[kMaxR];
      Sampling draws[kMaxR];
      bypass_route=false;
      for(int i=0;i<kBatchSize;i++){
        auto& c=lanes[i];
        if(c.fd<0 || i==filling)continue;
        auto& ids=c.req.prompt_ids;
        const int pos=int(ids.size())-1;
        if(c.generated<guard || !c.req.prediction_ids.empty())bypass_route=true;
        c.hidden_offset=rows.n;
        c.hidden_pos=pos;
        c.peak=std::max(c.peak,active);
        c.steps++; c.paired+=active>1;c.proposed+=take[i];c.draft_ms+=dm;
        for(int j=0;j<take[i];j++)ids.push_back(batch_drafts[i*8+j]);
        std::copy_n(ids.data()+pos,1+take[i],tokens+rows.n);
        std::fill_n(draws+rows.n,1+take[i],draw_for(c));
        rows.add(i,ids.data(),pos,1+take[i],emap,c.pages);
        ids.resize(pos+1);
      }
      CK(cudaMemcpyToSymbolAsync(packed_sampler,draws,rows.n*sizeof(Sampling),0,cudaMemcpyHostToDevice,st));
      run_step_R({},0,tokens,rows.n,out,false,nullptr,0,false,false,nullptr,nullptr,nullptr,nullptr,&rows);
      bypass_route=false;
      rounds+=active>1;
      int keep=0;
      for(int i=0;i<kBatchSize;i++){
        auto& c=lanes[i];
        if(c.fd<0 || i==filling)continue;
        int base=c.hidden_offset,acc=0;
        while(acc<take[i] && out[base+acc]==tokens[base+acc+1])++acc;
        c.accepted+=acc;
        c.approximate|=apply_route;
        for(int j=0;j<=acc && c.fd>=0;j++)emit(i,out[base+j]);
        if(c.fd>=0 && c.req.spec)src[keep++]={i,base,acc+1,c.hidden_pos,c.last};
      }
      dspark_local.accept_slots(U(d_main_hidden),src,keep,st);
    }
    fprintf(stderr,"[continuous] peak=%d admitted=%d packed_steps=%d resume=%d\n",
            peak,joined,rounds,int(resuming.fd>=0));
  };
