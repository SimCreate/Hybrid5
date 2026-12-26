  // Member functions of LocalDspark5090. Entries keep their KV slot when
  // earlier clients finish. A proposal occupies a future position that the
  // next acceptance or draft overwrites before it can be attended to.
  attn::Window draft_window(int layer,int base=0) {
    auto win=ring_[layer];
    win.slot=packed_slots_+base;
    win.kv_stride=attn::kRing*kHead;
    win.sc_stride=attn::kRing*(kHead/32);
    return win;
  }

  void accept_group(const uint16_t* source,int first,int m,cudaStream_t st) {
    k_accept_group<<<dim3(dspark::kMainK/256,m),256,0,st>>>(
      source,packed_meta_+kDraftGroup+first,hq_,hs_,packed_slots_,pos_);
    dsk::Fp8Seg proj{main_proj_w_,main_proj_s_,reinterpret_cast<bf16*>(mp_),kDim};
    dsk::hybrid_gemm_fp8_p(hq_,hs_,m,&proj,1,dspark::kMainK,st);
    dsk::rmsnorm(reinterpret_cast<const bf16*>(mp_),reinterpret_cast<const bf16*>(main_norm_),
                 m,kDim,kNormEps,reinterpret_cast<bf16*>(y_),xq_,xs_,st,256);
    dsk::Fp8Seg seg[dspark::kBlocks];
    for(int i=0;i<dspark::kBlocks;i++) {
      seg[i]={b_[i].wkv,b_[i].wkv_s,reinterpret_cast<bf16*>(mkv_+i*m*kHead),kHead};
    }
    dsk::hybrid_gemm_fp8_p(xq_,xs_,m,seg,dspark::kBlocks,kDim,st);
    for(int i=0;i<dspark::kBlocks;i++)
      attn::kv_write(mkv_+i*m*kHead,b_[i].kv_norm,pos_,rope_plain_,draft_window(i),nullptr,m,st);
  }

  void draft_group(int clients,cudaStream_t st) {
    constexpr int d=kPackedDepth;
    const int m=d*clients;
    const size_t so_stride=size_t(m)*3*16*kHead, sml_stride=size_t(m)*3*16*2;
    attn::launch(k_ds1_draft_prep,dim3(d,clients),dim3(kDim/8),0,st,true,
                 (const int*)nullptr,(const int*)nullptr,embed_,xa_,pos_,lo_,hi_,pre_,ids_,d,
                 (const int4*)packed_meta_,packed_slots_);
    for(int i=0;i<dspark::kBlocks;i++) {
      const auto& w=b_[i];
      attn::hc_project(xa_,m,w.attn_fn_all,0,kHcDim,chunks_,true,st,0);
      attn::hc_mix(xa_,chunks_,40,m,w.attn_scale,w.attn_base,w.attn_norm,pre_,post_,comb_,y_,
                   xq_,xs_,true,st,pre_);
      const dsk::Fp8Seg seg[2]={{w.wq_a,w.wq_a_s,reinterpret_cast<bf16*>(qa_),kQLora},
                                {w.wkv,w.wkv_s,reinterpret_cast<bf16*>(kvp_),kHead}};
      dsk::hybrid_gemm_fp8_p(xq_,xs_,m,seg,2,kDim,st);
      for(int j=0;j<m;j+=kDraftR) {
        attn::DecodePrep a{};
        a.pos=pos_+j;
        a.table=rope_plain_;
        a.qa=qa_+j*kQLora;
        a.q_norm=w.q_norm;
        a.qq=qq_+j*kQLora;
        a.qs=qs_+j*(kQLora/32);
        a.kv_pre=kvp_+j*kHead;
        a.kv_norm=w.kv_norm;
        a.win=draft_window(i,j);
        attn::decode_prep(a,std::min(kDraftR,m-j),true,st);
      }
      dsk::Fp8Seg qseg{w.wq_b,w.wq_b_s,reinterpret_cast<bf16*>(qb_),kFullQ};
      dsk::hybrid_gemm_fp8_p(qq_,qs_,m,&qseg,1,kQLora,st);
      k_scatter_q4<<<dim3(4,m,4),256,0,st>>>(reinterpret_cast<const bf16*>(qb_),
                                               reinterpret_cast<bf16*>(qbg_),m);
      CK(cudaEventRecord(ev_sg_in_,st));
      for(int g=0;g<4;g++) {
        CK(cudaStreamWaitEvent(sg_[g],ev_sg_in_,0));
        attn::sparse_attn(qbg_+g*m*8192,pos_,{lo_,hi_},m,rope_plain_,draft_window(i),
                          attn::Compressed{},nullptr,0,w.sink+g*16,og_+g*m*8192,3,
                          {so_+g*so_stride,sml_+g*sml_stride,3},sg_[g],true);
        CK(cudaEventRecord(ev_sg_out_[g],sg_[g]));
      }
      for(auto e:ev_sg_out_)CK(cudaStreamWaitEvent(st,e,0));
      k_gather_o4<<<dim3(4,m,4),256,0,st>>>(reinterpret_cast<const bf16*>(og_),
                                              reinterpret_cast<bf16*>(o_),m);
      dsk::hybrid_gemm_woa_p(reinterpret_cast<const bf16*>(o_),m,w.wo_a,w.wo_a_s,
                              kFullO,kWoaK,kOGroupRows,nullptr,oq_,os_,st);
      dsk::Fp8Seg ob{w.wo_b,w.wo_b_s,reinterpret_cast<bf16*>(sub_),kDim};
      dsk::hybrid_gemm_fp8_p(oq_,os_,m,&ob,1,kFullO,st);
      attn::hc_post(sub_,xa_,post_,comb_,m,xb_,st,true);
      attn::hc_project(xb_,m,w.ffn_fn_all,0,kHcDim,chunks_,true,st,0);
      attn::hc_mix(xb_,chunks_,40,m,w.ffn_scale,w.ffn_base,w.ffn_norm,pre_,post_,comb_,y_,
                   xq_,xs_,true,st,pre_);
      dsk::hybrid_gemm_bf16_p(reinterpret_cast<const bf16*>(y_),m,w.gate_all,dspark::kExperts,kDim,lg_,st);
      attn::launch(k_ds1_router3,dim3(clients),dim3(32*d),0,st,true,
                   (const float*)lg_,w.gate_bias,idx_,wts_,true);
      CK(cudaEventRecord(ev_sg_in_,st));
      for(int r=0;r<4;r++) {
        CK(cudaStreamWaitEvent(sg_[r],ev_sg_in_,0));
        dsk::moe_prefill(xq_,xs_,m,idx_,wts_,dspark::kExperts,w.moe[r],packed_moe_[r],ymoe_[r],sg_[r]);
        CK(cudaEventRecord(ev_sg_out_[r],sg_[r]));
      }
      for(auto e:ev_sg_out_)CK(cudaStreamWaitEvent(st,e,0));
      k_ds_reduce4<<<512,256,0,st>>>(ymoe_[0],ymoe_[1],ymoe_[2],ymoe_[3],true,sub_,m*kDim);
      attn::hc_post(sub_,xb_,post_,comb_,m,xa_,st,true);
    }
    attn::hc_pre(xa_,pre_,m,norm_,hxn_,hx_,st,true);
    // The verified main head is unchanged. Reuse its existing FP8 weights
    // for the draft matrix rather than reading the 4-bit draft head per user.
    dsk::gemm_fp8w_f32_p(reinterpret_cast<const bf16*>(hxn_),m,packed_head_,packed_scale_,kVocab,kDim,logits_,st);
    for(int j=0;j<d;j++) {
      attn::launch(k_ds1_markov_fp8,dim3(kVocab/64,clients),dim3(256),0,st,true,j,
                   (const int*)ids_,gcand_,markov_embed_,(const uint8_t*)markov8_all_,
                   (const uint8_t*)markov8s_all_,(const float*)logits_,dl_,emb_,cta_,counter_,(const int*)pos_);
    }
    attn::launch(k_ds1_conf,dim3(clients),dim3(d*32),0,st,true,(const uint16_t*)hx_,
                 (const uint16_t*)emb_,conf_w_,(const dspark::Cand*)gcand_,ids_,conf_,d);
    if(cf_w_) {
      attn::launch(k_ds1_cf_scan,dim3(m),dim3(1024),0,st,true,(const float*)dl_,cf_rec_);
      attn::launch(k_ds1_cf_mlp,dim3(clients),dim3(32),0,st,true,(const float*)cf_rec_,
                   (const float*)cf_w_,conf_,d);
    }
  }

  // Commit accepted target states before a new prompt reuses the prefill
  // scratch. A zero-count DraftSource can then propose directly from its ring.
  void accept_slots(const uint16_t* source,const DraftSource* input,int clients,cudaStream_t st) {
    int rows=0;
    for(int i=0;i<clients;i++){
      const auto& a=input[i];
      if(a.slot<0 || a.slot>=kDraftGroup || a.count<1 || a.count>attn::kWindow ||
         a.offset<0 || a.offset+a.count>kPrefillR || rows+a.count>kMetaRows)DIE("bad packed accept");
      for(int r=0;r<a.count;r++)host_meta_[kDraftGroup+rows++]=make_int4(a.offset+r,a.slot,a.pos+r,0);
    }
    if(!rows)return;
    CK(cudaMemcpyAsync(packed_meta_+kDraftGroup,host_meta_+kDraftGroup,rows*sizeof(int4),cudaMemcpyHostToDevice,st));
    for(int i=0;i<rows;i+=kMaxR)accept_group(source,i,std::min(kMaxR,rows-i),st);
    CK(cudaStreamSynchronize(st));
  }

  void promote_slot(int slot,int pos,cudaStream_t st){
    for(auto& w:ring_)if(slot){
      size_t bytes=size_t(attn::kRing)*kHead;
      CK(cudaMemcpyAsync(w.kv,w.kv+slot*bytes,bytes,cudaMemcpyDeviceToDevice,st));
      CK(cudaMemcpyAsync(w.sc,w.sc+slot*(bytes/32),bytes/32,cudaMemcpyDeviceToDevice,st));
    }
    int start=pos-1;
    CK(cudaMemcpyAsync(d_start_,&start,sizeof(int),cudaMemcpyHostToDevice,st));
    CK(cudaStreamSynchronize(st));
  }

  void propose_group(const uint16_t* source,const DraftSource* input,int clients,
                     int* proposed,float* confidence,cudaStream_t st) {
    if(!clients)return;
    if(clients<1 || clients>kDraftGroup)DIE("invalid draft width");
    int rows=0;
    for(int i=0;i<clients;i++) {
      const auto& s=input[i];
      if(s.slot<0 || s.slot>=kDraftGroup || s.count<0 || s.count>attn::kWindow ||
         s.offset<0 || s.offset+s.count>kPrefillR)DIE("invalid draft source");
      host_meta_[i]=make_int4(s.slot,s.pos+s.count-1,s.token,0);
      for(int r=0;r<s.count;r++)host_meta_[kDraftGroup+rows++]=make_int4(s.offset+r,s.slot,s.pos+r,0);
    }
    CK(cudaMemcpyAsync(packed_meta_,host_meta_,(kDraftGroup+rows)*sizeof(int4),cudaMemcpyHostToDevice,st));
    for(int i=0;i<rows;i+=kMaxR)accept_group(source,i,std::min(kMaxR,rows-i),st);
    auto& graph=packed_graph_[clients];
    if(!graph) {
      cudaGraph_t g=nullptr;
      CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
      draft_group(clients,st);
      CK(cudaStreamEndCapture(st,&g));
      CK(cudaGraphInstantiate(&graph,g,0));
      CK(cudaGraphDestroy(g));
    }
    CK(cudaGraphLaunch(graph,st));
    CK(cudaMemcpyAsync(host_ids_,ids_,clients*8*4,cudaMemcpyDeviceToHost,st));
    CK(cudaMemcpyAsync(host_conf_,conf_,clients*16*4,cudaMemcpyDeviceToHost,st));
    CK(cudaStreamSynchronize(st));
    for(int i=0;i<clients;i++) {
      std::copy_n(host_ids_+i*8+1,kPackedDepth,proposed+input[i].slot*8);
      std::copy_n(host_conf_+i*16+8,kPackedDepth,confidence+input[i].slot*8);
    }
  }
