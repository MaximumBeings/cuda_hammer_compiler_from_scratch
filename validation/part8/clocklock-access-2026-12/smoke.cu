// Compile only on a separately authorized host: nvcc -arch=sm_90 smoke.cu -o smoke
#include <cuda_runtime.h>
#include <cstdio>
__global__ void smoke_kernel(int *p) { if (threadIdx.x == 0) *p = 42; }
int main() {
    int *p = nullptr, h = 0;
    if (cudaMalloc(&p, sizeof(int)) != cudaSuccess) return 1;
    smoke_kernel<<<1, 32>>>(p);
    cudaError_t launch = cudaGetLastError();
    cudaError_t copy = cudaMemcpy(&h, p, sizeof(int), cudaMemcpyDeviceToHost);
    cudaError_t freed = cudaFree(p);
    if (launch != cudaSuccess || copy != cudaSuccess || freed != cudaSuccess || h != 42) return 2;
    std::puts("smoke kernel completed");
    return 0;
}
