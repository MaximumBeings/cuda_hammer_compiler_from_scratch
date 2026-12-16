#pragma once
#include "bench_common.hpp"
#include <stdexcept>
inline HostInputs rematInputs(const std::string& name,long long n){
 if(n<2)throw std::runtime_error("remat inputs require n>=2");
 const int count=name=="remat_help"?2:name=="remat_tie"?3:name=="remat_lose"?4:0;
 if(!count)throw std::runtime_error("unknown remat workload");
 HostInputs in;const char* names[]={"a","c","d","e"};
 for(int i=0;i<count;++i)in.arrays[names[i]]=benchVector(n,i+1);
 return in;
}
// Independent mathematical host reference; no generated statements or compiler graph evaluation.
inline std::vector<double> rematReference(const std::string& name,const HostInputs& in,long long n){
 const auto& a=in.arrays.at("a");const auto& c=in.arrays.at("c");std::vector<double> t(n),y(n);double sum=0;
 for(long long i=0;i<n;++i){t[i]=static_cast<double>(a[i])*c[i];
  if(name=="remat_help")t[i]+=a[i];
  else if(name=="remat_tie")t[i]+=in.arrays.at("d")[i];
  else if(name=="remat_lose")t[i]+=static_cast<double>(in.arrays.at("d")[i])*in.arrays.at("e")[i];
  else throw std::runtime_error("unknown reference workload");
  sum+=t[i];
 }
 for(long long i=0;i<n;++i)y[i]=sum+t[i]*(name=="remat_help"?c[i]:1.0);
 return y;
}
