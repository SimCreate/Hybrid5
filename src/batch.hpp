// The single long sequence and the packed sequences time-share one working KV
// allocation. Saved prefix snapshots have a separate allocation and survive.
#include "continuous.hpp"
static constexpr int kBatchSize = 16;
static constexpr int kBatchWindow = 512;
static constexpr int kBatchContext = kContext / kBatchSize;
static constexpr int kBatchPrompt = kBatchWindow - attn::kWindow;
static_assert(kBatchWindow >= attn::kWindow + kMaxR);
static_assert(kBatchContext==h5cb::Pages::size && kBatchSize==h5cb::Pages::count);
static constexpr int kBatchRows = 1024;
static_assert(kBatchRows<=kPrefillR);
struct BatchRows {
  int slot[kBatchRows], pos[kBatchRows], end[kBatchSize];
  uint32_t eids[kBatchRows * 48];
  int n=0;
  int streams=0;
  void add(int id, const int32_t* tokens, int first, int size, const engram::HashMap& map, int pages=1) {
    if (id<0 || id>=kBatchSize || streams>=kBatchSize || size<=0 || n+size>kBatchRows ||
        !h5cb::Pages::mask(id,pages) || first<0 || first+size>pages*kBatchContext) DIE("invalid batch shape");
    for(int i=0;i<size;i++) {slot[n+i]=id;pos[n+i]=first+i;}
    engram::hash_positions(map,tokens,nullptr,first,size,eids+48*n);
    n+=size;
    end[streams++]=n;
  }
};
static attn::Window batch_window(attn::Window w,const int* slots){
  if(slots) {
    w.mask=kBatchWindow-1;
    w.slot=slots;
    w.kv_stride=kBatchWindow*kHead;
    w.sc_stride=kBatchWindow*(kHead/32);
  }
  return w;
}
static attn::Compressed batch_kv(attn::Compressed c,const int* slots,int ratio){
  if(slots) {
    c.cap=kBatchContext/ratio;
    c.slot=slots;
    c.kv_stride=c.cap*256;
    c.sc_stride=c.cap*32;
  }
  return c;
}
static attn::CompressorCarry batch_carry(attn::CompressorCarry c,const int* slots){
  if(slots) {c.slot=slots;c.stride=16*kHead;}
  return c;
}
static attn::IndexKeys batch_index(attn::IndexKeys k,const int* slots,int ratio){
  if(slots) {
    k.cap=kBatchContext/ratio;
    k.slot=slots;
    k.k_stride=k.cap*64;
    k.sc_stride=k.cap*4;
  }
  return k;
}
// For a short sequence whose entire compressed history fits, the indexer's
// ordered top-k selection is the ascending sequence of all live positions.
__global__ void all_live_positions(const int* pos,int ratio,int* ids){
  int r=blockIdx.x, k=threadIdx.x;
  ids[(size_t)r*kIdxTopk+k]=k<(pos[r]+1)/ratio?k:-1;
}

struct Client {
  int fd = -1;
  Req req;
  int32_t last=0;
  int generated=0,proposed=0,accepted=0;
  int hidden_offset=0,hidden_count=0,hidden_pos=0;
  bool active=true;
  // During packed decoding prompt_ids holds committed inputs plus one
  // emitted anchor. Restore its original length before solo copy matching.
  int original=0,pages=0,cached=0,steps=0,paired=0,peak=1,copies=0,floor=0;
  double pf_ms=0,draft_ms=0;
  bool approximate=false;
  std::chrono::steady_clock::time_point decode{};
  bool disconnected() const {
    pollfd p{fd,POLLRDHUP,0};
    return fd<0 || (poll(&p,1,0)>0 && (p.revents&(POLLERR|POLLHUP|POLLNVAL|POLLRDHUP)));
  }
  bool send_all(const char* data,size_t bytes) const {
    while(bytes){
      ssize_t n=send(fd,data,bytes,MSG_NOSIGNAL);
      if(n<0 && errno==EINTR)continue;
      if(n<=0)return false;
      data+=n;
      bytes-=n;
    }
    return true;
  }
  bool emit(int32_t token) {
    char buf[48];
    int len=snprintf(buf,sizeof(buf),"{\"token\":%d}\n",token);
    last=token;
    if(!send_all(buf,len)) {active=false;return false;}
    active=(++generated<req.max_tokens && last!=1);
    return true;
  }
  bool eligible() const {
    return fd>=0 && req.images.empty() && req.spec && req.temperature==0.f && req.prediction_ids.empty() &&
           req.prompt_ids.size()>=16 && req.prompt_ids.size()<=kBatchPrompt &&
           req.prompt_ids.size()+req.max_tokens<=kBatchContext;
  }
};
static Client read_client(int srv) {
  Client c;
  c.fd=accept(srv,nullptr,nullptr);
  if(c.fd<0)return c;
  int one=1;
  setsockopt(c.fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));
  timeval timeout{15,0};
  setsockopt(c.fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
  setsockopt(c.fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
  std::string line;
  char buf[65536];
  bool complete=false;
  size_t extra=0;
  while(true) {
    ssize_t n=read(c.fd,buf,sizeof(buf));
    if(n<0 && errno==EINTR)continue;
    if(n<=0)break;
    auto* nl=static_cast<char*>(memchr(buf,'\n',n));
    line.append(buf,nl?nl-buf:n);
    if(line.size()>16u*1024*1024)break;
    if(nl){
      complete=true;
      extra=n-(nl+1-buf);
      std::memmove(buf,nl+1,extra);
      break;
    }
  }
  // A single read can contain both the newline and the first binary rows.
  auto read_images=[&]{
    size_t offset=0;
    for(auto& s:c.req.images.spans){
      s.values.resize(size_t(s.count)*kDim);
      auto* dst=reinterpret_cast<char*>(s.values.data());
      size_t left=s.values.size()*2;
      size_t take=std::min(left,extra-offset);
      std::memcpy(dst,buf+offset,take);
      offset+=take;dst+=take;left-=take;
      while(left){
        ssize_t n=read(c.fd,dst,left);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)return false;
        dst+=n;left-=n;
      }
    }
    return offset==extra;
  };
  if(complete && line=="{\"cmd\":\"shutdown\"}") {
    close(c.fd);
    c.fd=-2;
  } else if(!complete || !parse_req_line(line,c.req) || !read_images()){
    if(!line.empty()){
      const char* err="{\"error\":\"bad request\"}\n";
      c.send_all(err,strlen(err));
    }
    close(c.fd);
    c.fd=-1;
  }
  return c;
}
