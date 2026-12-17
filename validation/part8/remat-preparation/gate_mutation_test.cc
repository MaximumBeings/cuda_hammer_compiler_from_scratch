#include "cuda_shim.hpp"
#include "remat_common.hpp"
#include "remat_registry.cuh"
#include "remat_hand_registry.cuh"
#include "bench_runtime.hpp"
#include "arm_gates.hpp"
#include <stdexcept>
#include <cstdio>
int main(int argc,char** argv){
 bool hands=argc==2&&std::string(argv[1])=="--hands";int generatedPairs=0,handPairs=0;bool saved=false,failed=false;std::string error;
 auto validate=[](const HammerPlan& p,long long n){auto in=rematInputs(p.workload,n);PlanInstance inst;auto err=instantiate(p,n,in,inst);if(!err.empty())throw std::runtime_error(err);runTwiceForCheck(p,inst,n);auto check=checkOutput(readOutput(inst),rematReference(p.workload,in,n));releaseInstance(inst);if(!check.ok)throw std::runtime_error("corrupt plan: "+std::string(p.id));};
 try{
  bool ok=runRematArms(hands,
   [&](){for(long long n:{256LL,259LL,4096LL,4099LL})for(int i=0;i<9;++i)validate(remat_plans[i],n);},
   [&](){generatedPairs=3;},[&](){saved=true;},
   [&](){for(long long n:{256LL,259LL,4096LL,4099LL})for(int i=0;i<6;++i)validate(remat_hand_plans[i],n);},
   [&](){handPairs=3;},[&](const std::string& e){failed=true;error=e;});
  std::printf("{\"generated_pairs\":%d,\"generated_saved\":%s,\"hand_pairs\":%d,\"hands\":\"%s\",\"generated_failed\":false}\n",generatedPairs,saved?"true":"false",handPairs,hands?(failed?"failed":"complete"):"not requested");return ok?0:1;
 }catch(const std::exception&){std::printf("{\"generated_pairs\":%d,\"generated_saved\":%s,\"hand_pairs\":%d,\"hands\":\"not reached\",\"generated_failed\":true}\n",generatedPairs,saved?"true":"false",handPairs);return 1;}
}
