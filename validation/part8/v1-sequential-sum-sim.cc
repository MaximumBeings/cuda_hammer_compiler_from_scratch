#include "bench_common.hpp"
#include <cstdio>
#include <random>
#include <algorithm>
#include <numeric>
using namespace std;
static inline float relu(float v){ return v>0.f?v:0.f; }
int main(int argc,char**argv){ long long n=atoll(argv[1]);
 for(string wl:{"diamond","sumchain","meancenter"}){ HostInputs in=makeInputs(wl,n); auto ref=referenceOutput(wl,in,n); double abss=referenceAbsSum(wl,in,n);
  vector<float> t(n); for(long long i=0;i<n;i++){ if(wl=="diamond"){float a=in.arrays["a"][i]; t[i]=((relu(a)*0.5f)+0.5f)*0.5f+0.5f;} else if(wl=="sumchain"){float a=in.arrays["a"][i],c=in.arrays["c"][i]; t[i]=relu(a*c+a)*c;} else t[i]=in.arrays["x"][i]; }
  for(int ord=0;ord<2;ord++){ vector<long long> idx(n); iota(idx.begin(),idx.end(),0); if(ord){ mt19937_64 g(7); shuffle(idx.begin(),idx.end(),g);} 
   float s=0; for(auto k:idx) s+=t[k];
   vector<float> got; if(wl=="sumchain") got.assign(1,s); else if(wl=="diamond"){ got.resize(n); for(long long i=0;i<n;i++) got[i]=s+t[i]*0.5f;} else { float nm=(s*in.arrays["inv"][0])*-1.0f; got.resize(n); for(long long i=0;i<n;i++) got[i]=t[i]+nm; }
   auto r=checkOutput(got,ref,abss); printf("v1 %-10s n=%lld order=%s s=%.1f worstRel=%.3e %s\n", wl.c_str(), n, ord?"rand":"asc ", s, r.worstRel, r.ok?"PASS":"FAIL"); }
 }
}
