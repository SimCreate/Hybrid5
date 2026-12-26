// Included inside run_coord_daemon to share the same state, streams and weights.
  static_assert(kBatchSize==kDraftGroup);
  std::deque<Client> pending;
  int batch_size=getenv("HYBRID5_BATCH")?std::clamp(atoi(getenv("HYBRID5_BATCH")),1,kBatchSize):kBatchSize;
  int batch_wait_ms=getenv("HYBRID5_BATCH_MS")?std::clamp(atoi(getenv("HYBRID5_BATCH_MS")),0,30):6;
  if(getenv("HYBRID5_FULL_INDEX"))batch_size=1;
  uint8_t* draft_kv[kBatchSize], *draft_sc[kBatchSize];
  int32_t* batch_drafts;
  float* batch_surv;
  CK(cudaHostAlloc(&batch_drafts,kBatchSize*8*sizeof(int32_t),cudaHostAllocDefault));
  CK(cudaHostAlloc(&batch_surv,kBatchSize*8*sizeof(float),cudaHostAllocDefault));
  for(int i=0;i<batch_size;i++) dspark_local.alloc_snapshot(draft_kv[i],draft_sc[i]);

#include "continuous.inc"

  auto run_batch = [&](std::vector<Client>& clients,int begin,double prefix_ms) {
    auto start=PfClock::now();
    const int count=(int)clients.size();
    const bool draft=batch_accept>=0.f && batch_accept<1.f;
    const bool packed=!getenv("HYBRID5_SERIAL_DRAFT");
    cached_hist.clear();
    cache_floor=0;
    cached_spec=false;
    if(!begin)reset_kv(true);
    Sampling sample{};
    Sampling zeros[kMaxR]{};
    CK(cudaMemcpyToSymbolAsync(packed_sampler,zeros,sizeof(zeros),0,cudaMemcpyHostToDevice,st));
    CK(cudaMemcpyToSymbolAsync(sampler,&sample,sizeof(sample),0,cudaMemcpyHostToDevice,st));
    BatchRows prompt;
    int32_t tokens[kBatchRows], out[kMaxR];
    int original[kBatchSize];
    for(int i=0;i<count;i++) {
      auto& c=clients[i];
      auto& hist=c.req.prompt_ids;
      original[i]=(int)hist.size();
      hist.reserve(hist.size()+c.req.max_tokens);
      std::copy(hist.begin(),hist.end(),tokens+prompt.n);
      c.hidden_pos=std::max(0,original[i]-attn::kWindow);
      c.hidden_offset=prompt.n+c.hidden_pos;
      c.hidden_count=original[i]-c.hidden_pos;
      prompt.add(i,hist.data(),0,original[i],emap);
    }
    run_prefill_chunk({},0,tokens,prompt.n,true,draft || continuous(),out,&prompt,0,begin);
    auto decode=PfClock::now();
    double pf=prefix_ms+std::chrono::duration<double,std::milli>(decode-start).count();
    int total=0,steps=0;
    int exact_open=route.core && !route.audit ? kBatchContext : 0;
    if(const char* path=getenv("HYBRID5_LOCAL_GUARD");path && route.core && !route.audit) {
      std::ifstream in(path);
      int trial=-1;
      // The whole batch stays on ordinary routing if the local plan is unreadable.
      exact_open=((in>>trial) && trial>=0 && trial<=4096)?trial:kBatchContext;
    }
    int exact_runs=0,mixed_runs=0;
    if(route.audit)begin_audit();
    double draft_ms=0;
    auto commit=[&](int slot,int token) {
      Client& c=clients[slot];
      if(c.emit(token)){
        ++total;
        c.req.prompt_ids.push_back(token);
        if(!c.active) {
          double ms=std::chrono::duration<double,std::milli>(PfClock::now()-decode).count();
          char buf[512];
          int len=snprintf(buf,sizeof(buf),
            "{\"done\":true,\"prompt_tokens\":%d,\"cached_tokens\":0,\"gen_tokens\":%d,"
            "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"batch_size\":%d,\"steps\":%d,"
            "\"spec\":%s,\"tok_s\":%.2f,\"temperature\":0,\"drafted\":%d,\"accepted\":%d,\"dspark_ms\":%.2f}\n",
            original[slot],c.generated,pf,ms,count,steps,draft?"true":"false",
            (c.generated-1)*1000.0/std::max(ms,.0001),c.proposed,c.accepted,draft_ms);
          c.send_all(buf,len);
        }
      }
      if(!c.active) {close(c.fd);c.fd=-1;}
    };
    for (int i=0;i<count;i++)commit(i,out[i]);
    if(continuous()){
      DraftSource src[kBatchSize];
      int n=0;
      for(int i=0;i<count;i++){
        auto& c=clients[i];
        if(c.fd<0)continue;
        c.original=original[i];c.pages=1;c.pf_ms=pf;c.peak=count;c.decode=decode;
        src[n++]={i,c.hidden_offset,c.hidden_count,c.hidden_pos,c.last};
      }
      dspark_local.accept_slots(U(d_pf_main_hidden),src,n,st);
      run_continuous(clients);
      return;
    }
    while (true) {
      int active=0;
      for (auto& c:clients)active+=c.active;
      if(!active)break;
      int take[kBatchSize]{};
      if(draft) {
        auto t0=PfClock::now();
        DraftSource source[kBatchSize];
        int live=0;
        for(int i=0;i<count;i++) {
          auto& c=clients[i];
          if(!c.active || !c.req.max_drafts || c.generated+1>=c.req.max_tokens)continue;
          if(packed) {
            source[live++]={i,c.hidden_offset,c.hidden_count,c.hidden_pos,c.last};
            continue;
          }
          dspark_local.queue_batch(U(d_pf_main_hidden)+(size_t)c.hidden_offset*dspark::kMainK,
            c.hidden_count,c.hidden_pos,c.last,steps==0,draft_kv[i],draft_sc[i],
            batch_drafts+8*i,batch_surv+8*i,st);
        }
        if(packed)dspark_local.propose_group(U(d_pf_main_hidden),source,live,batch_drafts,batch_surv,st);
        else CK(cudaStreamSynchronize(st));
        draft_ms+=std::chrono::duration<double,std::milli>(PfClock::now()-t0).count();
        // Choose the most reliable remaining prefix at each allocation. A proposal
        // only belongs to one session and cannot displace another session's anchor.
        for(int r=active;r<kMaxR;r++) {
          int next=-1;
          float best=batch_accept;
          for(int i=0;i<count;i++) {
            auto& c=clients[i];
            if(!c.active || take[i]>=std::min(5,c.req.max_drafts) ||
               take[i]+1>=c.req.max_tokens-c.generated)continue;
            float val=batch_surv[i*8+take[i]];
            if(val>best){next=i;best=val;}
          }
          if(next<0)break;
          take[next]++;
        }
      }
      BatchRows rows;
      for(int i=0;i<count;i++) {
        auto& c=clients[i];
        if(!c.active)continue;
        auto& hist=c.req.prompt_ids;
        int pos=(int)hist.size()-1;
        c.proposed+=take[i];
        tokens[rows.n]=hist.back();
        for(int j=0;j<take[i];j++){
          tokens[rows.n+1+j]=batch_drafts[i*8+j];
          hist.push_back(batch_drafts[i*8+j]);
        }
        c.hidden_pos=pos;
        c.hidden_offset=rows.n;
        rows.add(i,hist.data(),pos,take[i]+1,emap);
        hist.resize(pos+1);
      }
      ++steps;
      if(exact_open) {
        for(const Client& cl:clients)if(cl.active && cl.generated<exact_open){bypass_route=true;break;}
      }
      run_step_R({},0,tokens,rows.n,out,false,nullptr,0,false,false,nullptr,nullptr,nullptr,nullptr,&rows);
      bypass_route=false;
      if(apply_route)++mixed_runs; else ++exact_runs;
      if(route.audit==2 && apply_route) {
        // Audit only. Run the candidate on the exact prefix, then replay
        // the same rows in place. Only the exact pass advances each session.
        // A session writes <=6 consecutive rows into a 16-entry carry.
        save_candidate(rows.n);
        run_step_R({},0,tokens,rows.n,out,false,nullptr,0,false,false,nullptr,nullptr,nullptr,nullptr,&rows);
        check_reference(rows.n);
      }
      if(draft) CK(cudaMemcpyAsync(d_pf_main_hidden,d_main_hidden,(size_t)rows.n*dspark::kMainK*2,cudaMemcpyDeviceToDevice,st));
      for(int i=0;i<count;i++) {
        auto& c=clients[i];
        if(!c.active)continue;
        int base=c.hidden_offset, acc=0;
        while(acc<take[i] && out[base+acc]==tokens[base+acc+1])++acc;
        c.accepted+=acc;
        c.hidden_count=acc+1;
        for(int j=0;j<=acc && c.active;j++)commit(i,out[base+j]);
      }
    }
    if(route.audit)finish_audit();
    if(route.core && !route.audit)
      fprintf(stderr,"[protected] %d %d %d %d\n",count,exact_open,exact_runs,mixed_runs);
    fprintf(stderr,"[batch] streams=%d prompt=%d pf=%.1f ms generated=%d steps=%d draft=%.2f ms %.2f tok/s\n",
            count,prompt.n,pf,total,steps,draft_ms,total/std::chrono::duration<double>(PfClock::now()-start).count());
  };
