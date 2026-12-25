// Variable-length edits. A short suffix of the committed answer is aligned
// to a bounded window in this request, using sparse, informative anchors.
// Only the verifier emits output. No token or alignment survives the request.
struct SpanEdits {
  int offset=0,pause=0;
  bool aligned=false;
  void observe(int generated,int proposed,int accepted) {
    if(accepted*2<proposed) {
      aligned=false;
      pause=generated+accepted+20;
    }
  }
  template<typename Hasher>
  int draft(const std::vector<int32_t>& source,
            const std::unordered_map<uint64_t,std::vector<int>>& index,
            const std::vector<int32_t>& history,int32_t bonus,int cap,int32_t* result,
            const int32_t* ds,const float* prob,int available,Hasher hash){
    constexpr int window=144,padding=16;
    const int size=int(source.size()),n=int(history.size())-size+1;
    if(n<16 || n<pause || cap<15 || size<128)return 0;
    auto at=[&](int j){return j==n-1?bonus:history[size+j];};
    std::vector<int> votes;
    if(aligned && n+offset>=12 && n+offset<size)votes.insert(votes.end(),3,n+offset);
    for(int j=n-1;j>=std::max(3,n-56);--j){
      auto it=index.find(hash(at(j-3),at(j-2),at(j-1),at(j)));
      if(it==index.end() || it->second.size()>16)continue;
      for(int end:it->second) {
        int pos=end+(n-1-j);
        if(pos>=12 && pos<size)votes.push_back(pos);
      }
    }
    if(votes.size()<2)return 0;
    std::sort(votes.begin(),votes.end());
    int support=0,center=-1;
    for(int lo=0,hi=0;hi<int(votes.size());++hi){
      while(votes[hi]-votes[lo]>12)lo++;
      if(hi-lo+1>support){support=hi-lo+1;center=votes[(hi+lo)/2];}
    }
    if(support<2)return 0;
    // Local alignment anchored at the last committed token. Free leading
    // gaps allow a header or code fence before an otherwise literal copy.
    const int m=std::min(n,window),s0=std::max(0,center-m-padding);
    const int cols=std::min(size,center+padding)-s0;
    int16_t score[window+1][window+2*padding+1];
    std::fill_n(score[0],cols+1,0);
    for(int i=1;i<=m;i++){
      score[i][0]=0;
      const int32_t value=at(n-m+i-1);
      for(int j=1;j<=cols;j++){
        int diagonal=score[i-1][j-1]+(source[s0+j-1]==value?4:-3);
        int gap=std::max(score[i-1][j],score[i][j-1])-4;
        score[i][j]=int16_t(std::max(0,std::max(diagonal,gap)));
      }
    }
    int j=0;
    for(int z=1;z<=cols;z++)if(score[m][z]>score[m][j])j=z;
    const int chosen=s0+j;
    if(chosen<12 || chosen+15>size || score[m][j]<44)return 0;
    struct Match {int s,t;};
    Match points[window];
    int i=m,count=0,tail=0;
    while(i && j && score[i][j]){
      int si=s0+j-1,ti=n-m+i-1;
      bool same=source[si]==at(ti);
      if(score[i][j]==score[i-1][j-1]+(same?4:-3)){
        if(same){points[count++]={si,ti};tail+=ti>=n-12;}
        i--;j--;
      } else if(score[i][j]==score[i-1][j]-4)i--;
      else j--;
    }
    const int longer=std::max(m-i,chosen-s0-j);
    const bool large_edit=count*100<87*longer || 12*std::abs(m-i-(chosen-s0-j))>longer;
    if(count<14 || tail<7 || count*100<61*longer)return 0;
    std::reverse(points,points+count);
    // Find substitutions, insertions and deletions flanked by two matching
    // tokens on both sides. Discard contradictory observations rather than
    // assuming a transformation of an unseen number or identifier.
    auto adjacent=[](Match a,Match b){return b.s==a.s+1 && b.t==a.t+1;};
    // A nearby identifier may itself vary. Accept three context tokens
    // on either side, or split across the two sides of the edit.
    auto matches=[&](int a,int b,int span){
      if(a+span>size || b+span>size)return false;
      if(!std::equal(source.begin()+a,source.begin()+a+span,source.begin()+b))return false;
      int left=0,right=0;
      while(left<3 && std::min(a,b)>left && source[a-left-1]==source[b-left-1])left++;
      while(right<3 && std::max(a,b)+span+right<size &&
            source[a+span+right]==source[b+span+right])right++;
      // Repeated removals may be delimited by a single separator.
      return left+right>=((large_edit && span>=2)?1:3);
    };
    struct Edit {int left,ns,first,nt,period;};
    Edit rules[window];
    int nr=0,explained=0;
    for(int a=1;a+2<count;++a){
      if(!adjacent(points[a-1],points[a]) || !adjacent(points[a+1],points[a+2]))continue;
      const int left=points[a].s+1,first=points[a].t+1;
      const int ns=points[a+1].s-left,nt=points[a+1].t-first;
      if(ns>8 || nt>8 || !(ns+nt))continue;
      int support=1;
      bool conflict=false;
      for(int v=1;v+1<count && !conflict;v++){
        if(a==v || !adjacent(points[v-1],points[v]))continue;
        int x=points[v].s+1;
        if(!matches(left,x,ns))continue;
        int w=v+1;
        while(w<count && points[w].s<x+ns)++w;
        if(w+1>=count || points[w].s!=x+ns || !adjacent(points[w],points[w+1]))continue;
        int y=points[v].t+1;
        conflict=points[w].t-y!=nt;
        for(int t=0;t<nt && !conflict;t++)conflict=at(first+t)!=at(y+t);
        if(!conflict)++support;
      }
      int period=0;
      if(conflict && ns==1 && nt==1){
        // Alternating flags in a fixed-size record: require two identical
        // changes with a verified unchanged instance in between. A single
        // counterexample prevents applying the rule at this stride.
        int repeat=-1;
        for(int v=a+1;v+1<count;++v){
          int x=points[v].s+1;
          if(!matches(left,x,1) || points[v+1].s!=x+1 || points[v+1].t!=points[v].t+2)continue;
          if(at(points[v].t+1)==at(first)){repeat=x;break;}
        }
        if(repeat>left){
          int stride=repeat-left,identity=0;
          bool valid=true;
          for(int v=0;v+1<count;v++){
            int x=points[v].s+1;
            if(!matches(left,x,1))continue;
            if((x-left)%stride==0){
              valid &= points[v+1].s==x+1 && points[v+1].t==points[v].t+2 &&
                       at(points[v].t+1)==at(first);
            }else{
              valid &= adjacent(points[v],points[v+1]);
              identity+=x>left && x<repeat;
            }
          }
          if(valid && identity){period=stride;conflict=false;}
        }
      }
      if(!conflict && (!large_edit || support>=2)){
        rules[nr++]={left,ns,first,nt,period};
        explained+=std::max(ns,nt);
      }
    }
    // Only extrapolate a substantial insertion or deletion after repeated
    // examples account for most of the observed mismatch. Fresh computed
    // fields, especially counters, should stay on the neural draft.
    if(large_edit && (nr<2 || explained*5<4*(longer-count)))return 0;
    int k=0;
    int32_t out[63];
    const int limit=std::min(63,cap);
    for(int pos=chosen;pos<size && k<limit;){
      const Edit* best=nullptr;
      for(int a=0;a<nr;a++){
        const Edit& e=rules[a];
        if((!e.period || (pos-e.left)%e.period==0) && matches(e.left,pos,e.ns)){best=&e;break;}
      }
      if(!best){out[k++]=source[pos++];continue;}
      for(int t=0;t<best->nt && k<limit;t++)out[k++]=at(best->first+t);
      pos+=best->ns;
      // Advance past this boundary exactly once, even for a pure insertion.
      if(!best->ns && k<limit)out[k++]=source[pos++];
    }
    if(k<15)return 0;
    for(int z=0;z<std::min(3,available);z++)
      if(prob[z]>.78f && out[z]!=ds[z])return 0;
    offset=chosen-n;
    aligned=true;
    k=k>=63?63:k>=31?31:15;
    std::copy_n(out,k,result);
    return k;
  }
};
