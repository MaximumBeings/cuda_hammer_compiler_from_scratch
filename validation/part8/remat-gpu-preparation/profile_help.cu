#include <cuda_runtime.h>
#include "remat_common.hpp"
#include "remat_registry.cuh"
#include "bench_runtime.hpp"
#include <cstdio>
int main(int argc,char** argv){
 if(argc!=3||std::string(argv[1])!="--policy")return 2;
 std::string mode=argv[2];if(mode!="force"&&mode!="never")return 2;
 const HammerPlan* p=nullptr;for(int i=0;i<9;++i)if(std::string(remat_plans[i].workload)=="remat_help"&&mode==remat_plans[i].mode)p=&remat_plans[i];if(!p)return 2;
 constexpr long long n=1LL<<26;auto in=rematInputs("remat_help",n);PlanInstance inst;auto error=instantiate(*p,n,in,inst);if(!error.empty())return 3;
 p->run(inst.d.data(),n,nullptr);auto launch=cudaGetLastError();auto sync=cudaDeviceSynchronize();releaseInstance(inst);
 std::printf("exploratory profile only: %s; no timing verdict; launch=%d sync=%d\n",p->id,int(launch),int(sync));return launch==cudaSuccess&&sync==cudaSuccess?0:3;
}
