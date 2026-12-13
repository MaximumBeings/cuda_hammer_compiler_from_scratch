#include <cuda_runtime.h>
#include <cstdio>
__global__ void smoke(int* value) { if(threadIdx.x==0)*value=42; }
int main(){int *d=nullptr,x=0;if(cudaMalloc(&d,sizeof(int))!=cudaSuccess)return 1;smoke<<<1,32>>>(d);if(cudaDeviceSynchronize()!=cudaSuccess)return 2;if(cudaMemcpy(&x,d,sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess)return 3;cudaFree(d);printf("smoke=%d\n",x);return x==42?0:4;}
