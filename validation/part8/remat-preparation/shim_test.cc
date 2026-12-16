#include "cuda_shim.hpp"
#include "remat_common.hpp"
#include "remat_registry.cuh"
#include "remat_hand_registry.cuh"
#include "bench_runtime.hpp"
#include <cstring>
// Interpreter bridge is compiled without CUDA-shim macros in a separate translation unit.
std::vector<float> rematInterpreter(const std::string&,const HostInputs&,long long);
int main(int argc,char** argv){
 std::string only=argc==2?argv[1]:"";int runs=0,failed=0,generated=0,hands=0,bitwise=0;
 for(long long n:{256LL,259LL,4096LL,4099LL}){
  std::map<std::string,std::vector<float>> outputs;
  for(int i=0;i<15;++i){const HammerPlan& p=i<9?remat_plans[i]:remat_hand_plans[i-9];
   if(!only.empty()&&p.id!=only)continue;
   auto in=rematInputs(p.workload,n);auto interpreted=rematInterpreter(p.workload,in,n);auto reference=rematReference(p.workload,in,n);
   PlanInstance inst;auto err=instantiate(p,n,in,inst);if(!err.empty()){std::printf("FAIL setup %s\n",err.c_str());return 1;}
   runTwiceForCheck(p,inst,n);auto actual=readOutput(inst);
   auto a=checkOutput(actual,reference);std::vector<double> refInterpreter(interpreted.begin(),interpreted.end());auto b=checkOutput(actual,refInterpreter);
   bool ok=a.ok&&b.ok;std::printf("%s n=%lld interpreter+double %s %.3e %.3e\n",p.id,n,ok?"PASS":"FAIL",a.worstRel,b.worstRel);fflush(stdout);
   ++runs;if(i<9)++generated;else ++hands;if(!ok)++failed;outputs[p.id]=actual;releaseInstance(inst);
  }
  if(only.empty())for(const std::string w:{"remat_help","remat_tie","remat_lose"}){
   const auto& a=outputs.at(w+"_auto");const auto& b=outputs.at(w+(w=="remat_help"?"_force":"_never"));
   bool same=a.size()==b.size()&&std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0;std::printf("%s n=%lld selected output bitwise %s\n",w.c_str(),n,same?"PASS":"FAIL");++bitwise;if(!same)++failed;
  }
 }
 std::printf("%d generated plan comparisons; %d hand comparisons; %d selected bitwise checks; %d failures\n",generated,hands,bitwise,failed);return failed?1:0;
}
