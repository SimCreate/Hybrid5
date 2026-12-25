#include "network.hpp"
#include "relay.inc"
#include <signal.h>
using namespace comm;
static void replenish(ibv_qp* q) {
  ibv_recv_wr r{},*bad=nullptr;
  if (ibv_post_recv(q,&r,&bad)) die("relay: cannot post receive");
}
struct Path {
  Link l[2];
  ibv_mr* cross[2];
  unsigned outstanding[2]{};
  size_t bytes;
  void start(int d, size_t n, PeerInfo peer[2][2],PeerInfo mine[2][2]){
    bytes=n;
    for (int s=0;s<2;s++) {
      auto mem=aligned_alloc(4096,n);
      if(!mem) die("relay alloc");
      memset(mem,0,n);
      open_link(l[s],s?h5_device("HYBRID5_RIGHT_DEV","mlx5_1"):h5_device("HYBRID5_LEFT_DEV","mlx5_0"),h5_gid(),s?h5_config("HYBRID5_COORD_RIGHT"):h5_config("HYBRID5_COORD_LEFT"),"bridge","bridge",mem,n,9193+4*d+s);
      l[s].peer=peer[s][d];
      mine[s][d]=l[s].me;
    }
    for(int s=0;s<2;s++){
      cross[s]=ibv_reg_mr(l[1-s].pd,(void*)l[s].me.base,n,IBV_ACCESS_ON_DEMAND|IBV_ACCESS_LOCAL_WRITE);
      if(!cross[s])die("cross MR");
      connect_link(l[s],"relay",5);
      for(int i=0;i<192;i++){replenish(l[s].qp);replenish(l[s].rqp);}
    }
  }
  void loop(){
    int idle=0;
    for(;;){
      int count=0;
      for(int s=0;s<2;s++){
        ibv_wc wc[32];
        int n=ibv_poll_cq(l[s].cq,32,wc);
        if(n<0)die("bridge poll");
        count+=n;
        for(int i=0;i<n;i++){
          auto &c=wc[i];
          if(c.status!=IBV_WC_SUCCESS)die("bridge WC %s",ibv_wc_status_str(c.status));
          if(c.opcode==IBV_WC_RDMA_WRITE){--outstanding[s];continue;}
          if(c.opcode!=IBV_WC_RECV_RDMA_WITH_IMM)die("relay bad opcode");
          uint64_t off=ntohl(c.imm_data);
          if(off+c.byte_len>bytes)die("relay size");
          int dst=1-s;
          bool r=c.qp_num==l[s].rqp->qp_num;
          ibv_sge sg{l[s].me.base+off,c.byte_len,cross[s]->lkey};
          ibv_send_wr w{},*bad=nullptr;
          w.sg_list=&sg;w.num_sge=1;w.opcode=IBV_WR_RDMA_WRITE;
          w.send_flags=IBV_SEND_SIGNALED | (c.byte_len<=128 ? IBV_SEND_INLINE:0);
          w.wr.rdma.remote_addr=l[dst].peer.base+off;
          w.wr.rdma.rkey=l[dst].peer.rkey;
          if(ibv_post_send(r?l[dst].rqp:l[dst].qp,&w,&bad))die("relay post send");
          ++outstanding[dst];
          replenish(r?l[s].rqp:l[s].qp);
        }
      }
      if(count)idle=0;
      else if(++idle>500000){usleep(20);idle=500000;}
    }
  }
};
static void pipebytes(int a,int b){
  char buf[65536];
  for(;;){ssize_t n=read(a,buf,sizeof buf);if(n<=0)_exit(0);send_all(b,buf,n);}
}
int main(){
  signal(SIGPIPE,SIG_IGN);
  int ls=tcp_listen(h5_config("HYBRID5_COORD_LEFT"),18628);
  int fd[2]={tcp_accept(ls,300),tcp_connect(h5_config("HYBRID5_R3_UP"),18628,180)};
  int h[2][3];PeerInfo peer[2][2],mine[2][2];
  for(int s=0;s<2;s++)recv_all(fd[s],h[s],sizeof h[s]);
  if(h[0][0]!=2||h[1][0]!=3||h[0][1]!=8388608||h[1][1]!=8388608||h[0][2]||h[1][2])die("unexpected bootstrap");
  for(int s=0;s<2;s++)send_all(fd[s],h[1-s],sizeof h[0]);
  for(int s=0;s<2;s++)recv_all(fd[s],peer[s],sizeof peer[s]);
  Path p[2];
  for(int d=0;d<2;d++){
    p[d].start(d,(make_layout(h[0][1]).total+4095)&~size_t(4095),peer,mine);
    std::thread(&Path::loop,&p[d]).detach();
  }
  for(int s=0;s<2;s++)send_all(fd[s],mine[s],sizeof mine[s]);
  fprintf(stderr,"[relay] connected r2 <-> r3\n");
  std::thread(pipebytes,fd[0],fd[1]).detach();pipebytes(fd[1],fd[0]);
}
