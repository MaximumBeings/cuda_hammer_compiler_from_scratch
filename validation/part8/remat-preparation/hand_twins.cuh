#pragma once
// Independent scalar grid-stride CUDA implementations, not emitted/compiler-transcribed kernels.
// Reuse only the established hand grid and warp block-sum helper from hand_kernels.cuh.
#include "hand_kernels.cuh"
template<int W> __device__ __forceinline__ float hand_remat_term(float a,float c,float d,float e){
 if constexpr(W==0)return a*c+a;
 if constexpr(W==1)return a*c+d;
 return a*c+d*e;
}
template<int W> __global__ void hand_remat_store(const float* a,const float* c,const float* d,const float* e,float* t,long long n){
 const long long stride=static_cast<long long>(gridDim.x)*blockDim.x;
 for(long long i=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=stride)
  t[i]=hand_remat_term<W>(a[i],c[i],W>=1?d[i]:0.f,W==2?e[i]:0.f);
}
template<int Variant> __global__ void hand_remat_sum(const float* a,const float* c,const float* d,const float* e,const float* t,float* sum,long long n){
 constexpr int W=Variant/2;constexpr bool Recompute=Variant%2;
 const long long stride=static_cast<long long>(gridDim.x)*blockDim.x;float partial=0.f;
 for(long long i=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=stride){
  if constexpr(Recompute)partial+=hand_remat_term<W>(a[i],c[i],W>=1?d[i]:0.f,W==2?e[i]:0.f);
  else partial+=t[i];
 }
 hand_block_sum_atomic(partial,sum);
}
template<int Variant> __global__ void hand_remat_write(const float* a,const float* c,const float* d,const float* e,const float* t,const float* sum,float* y,long long n){
 constexpr int W=Variant/2;constexpr bool Recompute=Variant%2;
 const long long stride=static_cast<long long>(gridDim.x)*blockDim.x;const float s=sum[0];
 for(long long i=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=stride){
  float v;if constexpr(Recompute)v=hand_remat_term<W>(a[i],c[i],W>=1?d[i]:0.f,W==2?e[i]:0.f);else v=t[i];
  if constexpr(W==0)y[i]=s+v*c[i];else y[i]=s+v;
 }
}
template<int W,bool R> inline void hand_remat_run(float** p,long long n,cudaStream_t st){
 constexpr int inputs=W+2;float* a=p[0];float* c=p[1];float* d=W>=1?p[2]:nullptr;float* e=W==2?p[3]:nullptr;
 float* t=R?nullptr:p[inputs];float* s=p[inputs+(R?0:1)];float* y=p[inputs+(R?1:2)];g_hand_waves=1;
 if constexpr(!R){HAMMER_LAUNCH(hand_remat_store<W>,hand_grid(hand_remat_store<W>,n),256,st,a,c,d,e,t,n);}
 cudaMemsetAsync(s,0,sizeof(float),st);
 HAMMER_LAUNCH(hand_remat_sum<2*W+R>,hand_grid(hand_remat_sum<2*W+R>,n),256,st,a,c,d,e,t,s,n);
 HAMMER_LAUNCH(hand_remat_write<2*W+R>,hand_grid(hand_remat_write<2*W+R>,n),256,st,a,c,d,e,t,s,y,n);
}
