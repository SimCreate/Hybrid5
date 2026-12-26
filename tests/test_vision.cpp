#include "../src/vision.hpp"
#include <cassert>
int main(){
  using namespace h5vision;
  std::vector<int32_t> ids(140000, 1);
  std::fill_n(ids.begin()+131100,8,token);
  Images a,b,none;
  assert(a.init(ids,{131100,4,131104,4}));
  assert(b.init(ids,{131100,4,131104,4}));
  assert(a.shared(b,140000)==140000);
  assert(a.shared(none,140000)==131100);
  b.spans[1].values.push_back(2);
  assert(a.shared(b,140000)==131104);
  assert(b.shared(a,130000)==130000);
  assert(!Images{}.init(ids,{131100,4,131103,4}));
  assert(!Images{}.init(ids,{131099,4}));
  assert(!Images{}.init(ids,{131100,1025}));
  assert(!Images{}.init(ids,{131100,-1}));
  assert(!Images{}.init(ids,{131100}));
  assert(!Images{}.init(ids,{139999,4}));
  int32_t segment[7]={1,2,3,4,5,6,7};
  a.mask(segment,131103,7);
  for(int i=0;i<5;i++)assert(segment[i]==-1);
  assert(segment[5]==6 && segment[6]==7);
  int visited=0;
  a.runs(131102,4,[&](int pos,int count,const Span&,int offset){
    assert(pos==visited && count==2 && pos+offset==2);
    visited+=count;
  });
  assert(visited==4);
}
