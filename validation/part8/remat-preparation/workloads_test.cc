#define main archived_workloads_codegen_main
#include "110_hammer_bench_codegen.cc"
#undef main
#include "workloads.hpp"
#include "remat_common.hpp"
int main(){int inputs=0,checks=0,rejected=0;
 for(const auto& w:rematWorkloads()){
  requireFullInputs(w);auto p=makePlan(w,64,false);auto in=rematInputs(w.name,64);auto y=evaluateArrays(p.graph,in.arrays,p.counts).at("y");if(!checkOutput(y,rematReference(w.name,in,64)).ok)return 1;++checks;
  for(const auto& node:p.graph.nodes())if(node->op==OpKind::Input){if(p.counts.at(node->id)!=64)return 2;++inputs;}
  for(size_t i=0;i<w.inputs.size();++i){auto bad=w;bad.inputs[i].second=false;bool fails=false;try{requireFullInputs(bad);}catch(...){fails=true;}if(!fails)return 3;++rejected;}
 }
 std::printf("PASS %d workloads matched interpreter/reference; %d full-size declarations; %d scalar-slip rejections\n",checks,inputs,rejected);return 0;
}
