// GPU correctness-only probe: full matrix reference, aligned and offset base pointers, second launch, canaries.
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 2;} } while(0)
int main(){
 struct S{int m,n,k;};
 const S shapes[]={{100,70,50},{129,65,33},{64,64,64},{128,128,8},{256,384,64},{132,260,36},{100,72,52},{4,4,4},{129,132,12},{1,4,4},{300,132,100}};
 int tested=0,failed=0;
 for(auto s:shapes){
  auto A=benchVector(static_cast<long long>(s.m)*s.k,11),B=benchVector(static_cast<long long>(s.k)*s.n,12),bias=benchVector(s.n,13);
  std::vector<double> ref(static_cast<size_t>(s.m)*s.n);
  for(int i=0;i<s.m;++i)for(int j=0;j<s.n;++j){double sum=0;for(int k=0;k<s.k;++k)sum+=double(A[size_t(i)*s.k+k])*B[size_t(k)*s.n+j];ref[size_t(i)*s.n+j]=std::fmax(0.0,sum+bias[j]);}
  for(int shift=0;shift<2;++shift){
   const size_t guard=64+shift;size_t sizes[]={A.size(),B.size(),bias.size(),ref.size()};
   float* raw[4]={};float* d[4]={};
   for(int i=0;i<4;++i){CK(cudaMalloc(&raw[i],(sizes[i]+2*guard)*sizeof(float)));CK(cudaMemset(raw[i],0xff,(sizes[i]+2*guard)*sizeof(float)));d[i]=raw[i]+guard;}
   CK(cudaMemcpy(d[0],A.data(),A.size()*sizeof(float),cudaMemcpyHostToDevice));CK(cudaMemcpy(d[1],B.data(),B.size()*sizeof(float),cudaMemcpyHostToDevice));CK(cudaMemcpy(d[2],bias.data(),bias.size()*sizeof(float),cudaMemcpyHostToDevice));
   for(int ci=0;ci<hammer_gemm_num_configs;++ci){auto c=hammer_gemm_configs[ci];CK(cudaMemset(d[3],0xff,sizes[3]*sizeof(float)));
    for(int repeat=0;repeat<2;++repeat){c.launch(d[0],d[1],d[2],d[3],s.m,s.n,s.k,nullptr);CK(cudaGetLastError());CK(cudaDeviceSynchronize());}
    std::vector<float> got(sizes[3]);CK(cudaMemcpy(got.data(),d[3],got.size()*sizeof(float),cudaMemcpyDeviceToHost));auto r=checkOutput(got,ref);bool intact=true;
    for(int i=0;i<4;++i){std::vector<uint32_t> all(sizes[i]+2*guard);CK(cudaMemcpy(all.data(),raw[i],all.size()*sizeof(float),cudaMemcpyDeviceToHost));for(size_t j=0;j<guard;++j)intact &= all[j]==0xffffffffu && all[all.size()-1-j]==0xffffffffu;}
    bool path=true;if(shift && std::strcmp(c.name,"v2_t128x128")==0)path=hammer_gemm_v2_last_path==0;
    const bool ok=r.ok&&intact&&path;std::printf("%s M=%d N=%d K=%d offset=%d error=%.9g guards=%d dispatch=%d %s\n",c.name,s.m,s.n,s.k,shift,r.worstRel,intact,path,ok?"PASS":"FAIL");std::fflush(stdout);++tested;if(!ok)++failed;
   }
   for(auto p:raw)CK(cudaFree(p));
  }
 }
 std::printf("%d GPU GEMM checks, %d failed\n",tested,failed);return failed?1:0;
}
