// Process-local launch choices. The budget changes draft lengths only. It
// never skips the target verifier, changes its temperature or commits a guess.
struct SpecPolicy {
  int gate=0, depth=0, suffix=0, max_copy=7;
  float rate=1.f, temperature=.8f, bias=1.f;
  bool edit=false;
  static SpecPolicy load(){
    const char* file=getenv("HYBRID5_SPEC_PLAN");
    if(!file)return {};
    SpecPolicy x;
    std::ifstream f(file);
    if(!(f>>x.gate>>x.depth>>x.suffix>>x.max_copy>>x.rate>>x.temperature>>x.bias) ||
       x.gate<0 || x.gate>3 || x.depth<0 || x.depth>4 || x.suffix< -1 || x.suffix>64 ||
       x.max_copy<3 || x.max_copy>63 || !(x.rate>.25f && x.rate<4.f) ||
       !(x.temperature>.1f && x.temperature<=2.f) || !(x.bias>=.4f && x.bias<=2.f))return {};
    int edit=0;
    if(f>>edit && edit==3)x.edit=true;
    return x;
  }
  int select(const float* surv,int limit,int pos,const double* ema) const {
    // Warm graph measurements include the head and next draft. A wider
    // step amortizes those costs, but spends more memory bandwidth.
    constexpr double ms[]={0,11.4,14.26,16.76,19.22,21.91,24.04,26.68,28.72};
    const double extra=pos>=32768?1.25:pos>=512?.5:0.;
    auto time=[&](int r) {
      const double t=(gate==2 && ema[r]>0)?ema[r]:ms[r]+extra;
      return t;
    };
    const double base=time(1);
    double expected=1.,best=1./base;
    int n=0;
    for(int j=0;j<limit;j++) {
      expected+=pow(std::clamp(double(surv[j]),0.,1.),double(bias));
      double cost=base+rate*std::max(0.,time(j+2)-base);
      if(gate==3)cost=base+rate*(j+1)*2.55;
      if(expected/cost>best) {
        n=j+1;
        best=expected/cost;
      }
    }
    return n;
  }
  bool longer(int n,int prev,const float* survival,int available) const {
    if(depth==1)return true;
    if(depth==2)return false;
    if(depth==3)return n>=4;
    if(depth==4)return available>=4 && survival[3]>.4f;
    return n>=5 && prev>=4;
  }
};
