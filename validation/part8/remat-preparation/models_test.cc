#define REMAT_GENERATOR_LIBRARY
#include "generator.cc"
#include "remat_common.hpp"
int main(){try{
 int tested=0,scalarRejected=0;
 for(const auto& w:rematWorkloads()){
  requireFullInputs(w);auto original=makePlan(w,64,false);int inputCount=0;
  for(const auto& node:original.graph.nodes())if(node->op==OpKind::Input){if(original.counts.at(node->id)!=64)return 1;++inputCount;}
  if(inputCount!=(w.name=="remat_help"?2:w.name=="remat_tie"?3:4))return 1;
  auto data=rematInputs(w.name,64);auto ref=rematReference(w.name,data,64);auto interp=evaluateArrays(original.graph,data.arrays,original.counts).at("y");if(!checkOutput(interp,ref).ok)return 1;
  for(const auto& mode:{"auto","force","never"}){semanticCheck(w,mode);auto e=emitPlan(prepared(w,mode,4096),"fused_v2",4096,0,w.name+"_selected");bool recompute=std::string(mode)=="force"||(std::string(mode)=="auto"&&w.name=="remat_help");if(e.kernels!=(recompute?2:3))return 2;
   int expected=w.name=="remat_help"?(recompute?5:7):w.name=="remat_tie"?7:recompute?9:8;if(e.floatsPerElem!=expected)return 3;
   std::printf("PASS %s/%s inputs full-size, independent reference, interpreter, %d kernels, %d floats\n",w.name.c_str(),mode,e.kernels,expected);++tested;
  }
  // Every scalar slip must be rejected, including d/e: not just inferred from two other vectors.
  for(size_t i=0;i<w.inputs.size();++i){auto bad=w;bad.inputs[i].second=false;bool rejected=false;try{prepared(bad,"force",64);}catch(const std::runtime_error&){rejected=true;}if(!rejected)return 4;++scalarRejected;}
 }
 std::printf("%d plan model cases; %d scalar slips rejected\n",tested,scalarRejected);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL model contract: %s\n",e.what());return 5;}
}
