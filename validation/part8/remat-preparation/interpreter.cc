#define REMAT_GENERATOR_LIBRARY
#include "generator.cc"
#include "remat_common.hpp"
std::vector<float> rematInterpreter(const std::string& name,const HostInputs& in,long long n){
 for(const auto& w:rematWorkloads())if(w.name==name){auto p=makePlan(w,n,false);return evaluateArrays(p.graph,in.arrays,p.counts).at("y");}
 throw std::runtime_error("interpreter workload unknown");
}
