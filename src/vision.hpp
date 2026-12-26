#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

// Local API -> coordinator only. The JSON line contains [start,rows,...].
// Immediately following the newline are contiguous little-endian BF16 rows.
// Position ranges, never token values alone, grant permission to inject rows.
namespace h5vision {
constexpr int token=129264, width=5120, max_images=50, max_rows=1024;
struct Span {
  int start, count;
  std::vector<uint16_t> values;
};
struct Images {
  std::vector<Span> spans;
  bool empty() const {return spans.empty();}
  int text_prefix(int n) const {return empty()?n:std::min(n,spans.front().start);}
  bool init(const std::vector<int32_t>& ids,const std::vector<int32_t>& layout){
    if(layout.size()%2 || layout.size()>2*max_images)return false;
    int prev=0;
    for(size_t j=0;j<layout.size();j+=2){
      int start=layout[j], n=layout[j+1];
      if(start<prev || n<4 || n>max_rows || start>int(ids.size())-n)return false;
      for(int r=start;r<start+n;r++)if(ids[r]!=token)return false;
      spans.push_back({start,n,{}});
      prev=start+n;
    }
    return true;
  }
  // Intersect with a prefill tile. A span may straddle any tile boundary.
  template<class F> void runs(int pos,int n,F fn) const {
    for(const auto& s:spans){
      if(s.start>=pos+n)break;
      int a=std::max(pos,s.start), b=std::min(pos+n,s.start+s.count);
      if(a<b)fn(a-pos,b-a,s,a-s.start);
    }
  }
  void mask(int32_t* ids,int pos,int n) const {
    runs(pos,n,[&](int i,int count,const Span&,int){std::fill_n(ids+i,count,-1);});
  }
  // Equal placeholder IDs can describe entirely different pictures.
  int shared(const Images& other,int limit) const {
    size_t i=0;
    for(;i<spans.size() && i<other.spans.size();i++){
      auto& a=spans[i];auto& b=other.spans[i];
      int start=std::min(a.start,b.start);
      if(start>=limit)return limit;
      if(a.start!=b.start || a.count!=b.count || a.values!=b.values)return start;
    }
    if(i<spans.size())limit=std::min(limit,spans[i].start);
    if(i<other.spans.size())limit=std::min(limit,other.spans[i].start);
    return limit;
  }
};
}
