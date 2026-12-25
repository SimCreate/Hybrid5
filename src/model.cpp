#include "model/impl.h"
#include <chrono>
#include <unistd.h>

namespace model { uint16_t *hybrid_hidden=nullptr; }
namespace {
uint16_t* gathered;
comm::Ring* ring7;
model::Model* model7;
constexpr int row_capacity=18432;
}
extern "C" void init7(int rank,dsw::WeightFile* wf,engram::HashMap* map,engram::Store* store){
  model::Options o;
  o.max_ctx=1048576;o.prefill_rows=row_capacity;o.graphs=false;
  model7=new model::Model(rank,o);
  model7->use_slot(0);
  comm::Options r;
  r.fleet=std::getenv("HYBRID5_FLEET") ? std::getenv("HYBRID5_FLEET") : "fleet.conf";r.port=18628;r.cap=8388608;r.rank=rank;r.bootstrap_timeout_s=120;
  ring7=new comm::Ring(r);
  CUDA_CHECK(cudaMalloc(&model::hybrid_hidden,32*15360*2));
  CUDA_CHECK(cudaMalloc(&gathered,128*15360*2));
  model7->bind(*wf,*ring7);
  model7->set_engram(map,store);
  size_t free=model7->prefill_init(*ring7);
  fprintf(stderr,"[ring7] rank %d online, %.1f GiB free\n",rank,free/1073741824.);
}
extern "C" size_t run7(int rank,const int32_t* ids,int n,uint8_t* out,bool ced,int rows){
  if(rows<1024 || rows>row_capacity || rows%256)die("bad chunksize");
  auto begin=std::chrono::steady_clock::now();
  model7->set_tokens(0,n,ids);
  for(int i=0;i<n;i+=rows)
    model7->prefill(i,std::min(n-i,rows),nullptr,-1,{},ced,std::clamp(n-i-rows,0,rows));
  auto& m=model7->hybrid_state();
  if(ced){
    m.ced_replay(n,{});
    comm::allgather(m.ch,model::hybrid_hidden,gathered,32*15360*2,m.st);
  }
  CUDA_CHECK(cudaStreamSynchronize(m.st));
  auto ready=std::chrono::steady_clock::now();
  size_t bytes=0;
  auto emit=[&](const void* p,size_t len){
    if(bytes+len+8>912ull*1024*1024)die("state overflow");
    CUDA_CHECK(cudaMemcpyAsync(out+bytes,p,len,cudaMemcpyDeviceToHost,m.st));
    bytes+=len;
  };
  if(rank==2){
    for(int l=0;l<40;l++){
      auto window=[&](const uint8_t* ptr,int stride){
        int start=(n-128)&255, first=std::min(128,256-start);
        emit(ptr+start*stride,first*stride);
        if(first<128)emit(ptr,(128-first)*stride);
      };
      window(m.ring_kv[l],512);
      window(m.ring_sc[l],16);
    }
    for(int k=0;k<4;k++){
      auto& v=m.kvs[k];
      int count=n/(k==3?1:2);
      emit(v.ckv,count*256);emit(v.csc,count*32);
      emit(v.ik,count*64);emit(v.iksc,count*4);
      emit(v.carry_kv,16*512*4);emit(v.carry_sc,16*512*4);
    }
    if(ced)emit(gathered,128*15360*2);
    CUDA_CHECK(cudaStreamSynchronize(m.st));
  }
  ring7->barrier();
  fprintf(stderr,"[ring7] %d rows %.2f ms, exported %zu bytes\n",n,std::chrono::duration<double,std::milli>(ready-begin).count(),bytes);
  return bytes;
}
