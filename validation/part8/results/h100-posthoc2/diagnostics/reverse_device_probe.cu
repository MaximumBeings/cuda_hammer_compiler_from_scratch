// Diagnostic: compare only the output passes with a shared small scalar; reduction order is held fixed.
#define main unused_benchmark_main
#include "111_bench_cuda.cu"
#undef main
int main() {
  int checks=0, failed=0;
  for (long long n : {1LL,3LL,256LL,259LL,4096LL,4099LL,65536LL,65539LL}) {
    std::vector<float> a(n); for(long long i=0;i<n;++i)a[i]=float((i*13)%97-48)/31.f;
    float *da,*db,*ds,*xf,*xr; CK(cudaMalloc(&da,n*4)); CK(cudaMalloc(&db,4)); CK(cudaMalloc(&ds,4));
    CK(cudaMalloc(&xf,(n+8)*4)); CK(cudaMalloc(&xr,(n+8)*4));
    float b=0.7f,s=0.125f; CK(cudaMemcpy(da,a.data(),n*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(db,&b,4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds,&s,4,cudaMemcpyHostToDevice));
    for(int grid : {1,7,132}) for(int family=0;family<2;++family) {
      CK(cudaMemset(xf,0xff,(n+8)*4)); CK(cudaMemset(xr,0xff,(n+8)*4));
      for(int repeat=0;repeat<2;++repeat) {
        if(family==0) {
          if(n%4==0) { k_diamond_fused_v2_remat_y_lane4<<<grid,256>>>(ds,da,db,xf+4,n); k_diamond_fused_v2_remat_rev_y_lane4<<<grid,256>>>(ds,da,db,xr+4,n); }
          else { k_diamond_fused_v2_remat_y_lane1<<<grid,256>>>(ds,da,db,xf+4,n); k_diamond_fused_v2_remat_rev_y_lane1<<<grid,256>>>(ds,da,db,xr+4,n); }
        } else {
          if(n%4==0) { hk_diamond_out_4<<<grid,256>>>(da,db,ds,xf+4,n/4); hk_diamond_out_4_rev<<<grid,256>>>(da,db,ds,xr+4,n/4); }
          else { hk_diamond_out_1<<<grid,256>>>(da,db,ds,xf+4,n); hk_diamond_out_1_rev<<<grid,256>>>(da,db,ds,xr+4,n); }
        }
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> f(n+8),r(n+8); CK(cudaMemcpy(f.data(),xf,(n+8)*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r.data(),xr,(n+8)*4,cudaMemcpyDeviceToHost));
        bool ok=std::memcmp(f.data(),r.data(),(n+8)*4)==0;
        for(long long i=0;i<n+8;++i) {
          if(i<4||i>=n+4) { if(!std::isnan(f[i])||!std::isnan(r[i]))ok=false; }
          else { double t=std::max(0.0,double(a[i-4])); for(int k=0;k<2;++k)t=t*b+b; double expected=s+t*b;
            if(!std::isfinite(f[i])||std::abs(f[i]-expected)>2e-5*(1+std::abs(expected)))ok=false; }
        }
        ++checks; if(!ok){++failed;std::printf("FAIL n=%lld grid=%d family=%d repeat=%d\n",n,grid,family,repeat);}
      }
    }
    CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(ds));CK(cudaFree(xf));CK(cudaFree(xr));
  }
  std::printf("Reverse-output probe: %d comparisons, %d failures; finite outputs, float64 reference, bitwise twins, NaN guards.\n",checks,failed);
  return failed?1:0;
}
