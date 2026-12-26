#pragma once
#include <algorithm>
#include <cstdint>

// A slot is the first page of a contiguous reservation. Window, carry and
// draft state use just this first page's index. The dense keys grow linearly
// into the following reserved pages. Never overcommit the output budget.
namespace h5cb {
struct Pages {
  static constexpr int count=16, size=65536;
  unsigned used=0;
  static constexpr int need(int prompt,int output) {
    if(prompt<1 || output<1 || int64_t(prompt)+output>int64_t(size)*count)return count+1;
    return (prompt+output+size-1)/size;
  }
  static constexpr unsigned mask(int base,int n) {
    return n>0 && n<=count && base>=0 && base<=count-n ? ((1u<<n)-1)<<base : 0u;
  }
  int find(int n) const {
    if(n<1 || n>count)return -1;
    for(int i=0;i<=count-n;i++)if(!(used&mask(i,n)))return i;
    return -1;
  }
  bool reserve(int base,int n) {
    unsigned m=mask(base,n);
    if(!m || (used&m))return false;
    used|=m;
    return true;
  }
  void release(int base,int n){used&=~mask(base,n);}
};

// Keep a final tensor-core prefill of at least 16 rows. The very short case
// uses the ordinary packed verifier instead. No hot expert storage is borrowed.
constexpr int chunk(int left,int limit=1024) {
  if(left<=limit)return left;
  return left-limit<16 ? limit-16 : limit;
}

// CED encodes a cold long prompt in bounded waves. Only the last wave
// produces a decoder replay. Every intermediate wave ends at a real row.
struct Wave { int rows, chunks, pad, length; bool last; };
constexpr Wave plan(int left) {
  constexpr int cap=24576;
  int waves=(left+cap-1)/cap;
  int target=left/waves;
  int chunks=std::clamp(target/3072,3,6);
  int rows=((target+16*chunks-1)/(16*chunks))*16;
  int length=waves==1 ? left : rows*chunks;
  return {rows,chunks,rows*chunks-length,length,waves==1};
}

// Only the last 128 positions survive a ring change. Both rings have
// aligned bases and power-of-two lengths, so overlapping intervals coincide.
template<class F>
void move_window(int pos,int src,int from,int dst,int to,F copy) {
  for(int p=std::max(0,pos-128);p<pos;) {
    int a=p%from,b=p%to;
    int n=std::min({pos-p,from-a,to-b});
    if(src+a!=dst+b)copy(src+a,dst+b,n);
    p+=n;
  }
}
}
