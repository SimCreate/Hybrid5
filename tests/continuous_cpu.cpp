#include "../src/continuous.hpp"
#include <array>
#include <cassert>
#include <climits>
#include <cstring>
#include <random>

using namespace h5cb;
int main(){
  static_assert(Pages::need(223857,256000)==8);
  static_assert(Pages::need(10240,256000)==5);
  static_assert(Pages::need(65535,1)==1 && Pages::need(65536,1)==2);
  static_assert(Pages::need(1,INT_MAX)>16);
  static_assert(Pages::need(1048567,1)==16);
  Pages p;
  assert(p.reserve(0,8) && p.reserve(8,5));
  assert(p.find(4)==-1 && p.find(3)==13);
  p.release(0,8);
  assert(p.find(8)==0 && p.find(9)==-1);
  for(unsigned bits=0;bits<65536;bits++){
    for(int size=1;size<=16;size++){
      Pages t{bits};
      int pos=t.find(size);
      int first=-1;
      for(int i=0;i+size<=16;i++){
        bool fits=true;
        for(int j=i;j<i+size;j++)if(bits&(1u<<j))fits=false;
        if(fits){first=i;break;}
      }
      assert(first==pos);
      if(pos<0)continue;
      assert(t.reserve(pos,size));
      assert(!t.reserve(pos,size));
      t.release(pos,size);
      assert(t.used==bits);
    }
  }
  for(int n=1;n<=1048576;n++){
    int m=chunk(n);
    assert(m>=1 && m<=1024 && m<=n);
    assert(n==m || n-m>=16);
  }
  for(int n=9216;n<=1048576;n++){
    for(int left=n;left;){
      auto w=h5cb::plan(left);
      assert(w.rows>=3072 && w.rows<=8192-128 && w.rows%16==0);
      assert(w.chunks>=3 && w.chunks<=6);
      assert(w.pad>=0 && w.pad<w.chunks*16);
      assert(w.length==w.rows*w.chunks-w.pad);
      assert(w.length<=left && w.last==(left==w.length));
      if(!w.last)assert(!w.pad);
      left-=w.length;
    }
  }
  std::array<int,16384> ring{};
  std::mt19937 rng(42);
  auto check=[&](int pos,int start,int from,int dest,int to){
    for(int i=std::max(0,pos-128);i<pos;i++)ring[start+i%from]=i;
    move_window(pos,start,from,dest,to,[&](int a,int b,int n){
      assert(a+n<=b || b+n<=a);
      std::memcpy(ring.data()+b,ring.data()+a,sizeof(int)*n);
    });
    for(int i=std::max(0,pos-128);i<pos;i++)assert(ring[dest+i%to]==i);
  };
  for(int j=0;j<20000;j++){
    int pos=j<1024?j:rng()%1048576,base=(rng()%16)*512;
    check(pos,0,16384,0,512);
    check(pos,8192,8192,base,512);
    check(pos,base,512,0,16384);
  }
}
