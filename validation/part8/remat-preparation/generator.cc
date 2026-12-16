// Reuse, rather than edit or duplicate, the book's actual generator/emitter/pass.
#define main archived_codegen_main
#include "110_hammer_bench_codegen.cc"
#undef main
#include "workloads.hpp"

static Workload prepared(const Workload& w,const std::string& policy,long long n) {
 requireFullInputs(w);
 if(policy!="auto"&&policy!="force"&&policy!="never")throw std::runtime_error("invalid --remat policy");
 Workload result=w;
 result.build=[w,policy,n](Graph& g,std::map<std::string,Value>& inputs){
  w.build(g,inputs);
  if(policy=="never")return;
  std::map<int,Shape> declared;
  for(const auto& kv:w.inputs)declared[inputs.at(kv.first).nodeId]=Shape{{static_cast<int>(n)}};
  auto shapes=inferShapes(g,declared);std::map<int,long long> counts;
  for(const auto& kv:shapes)counts[kv.first]=numElements(kv.second);
  RematStats stats;Graph rewritten=rematerializeCheapCones(g,counts,n,32,stats,policy=="force");
  // makePlan owns the input declarations: preserve their IDs or refuse, never silently reuse wrong shapes.
  for(const auto& node:rewritten.nodes())if(node->op==OpKind::Input && inputs.at(node->debugName).nodeId!=node->id)
   throw std::runtime_error("rewriter reordered input IDs");
  g=std::move(rewritten);
 };
 return result;
}
static void semanticCheck(const Workload& w,const std::string& policy) {
 for(long long n:{64LL,67LL}){
  std::map<std::string,std::vector<float>> data;
  for(const auto& kv:w.inputs){auto& v=data[kv.first];v.resize(n);for(long long i=0;i<n;++i)v[i]=std::sin(.31f*i+kv.first[0])*.8f;}
  auto original=makePlan(w,n,false);auto selected=makePlan(prepared(w,policy,n),n,true);
  const auto a=evaluateArrays(original.graph,data,original.counts).at("y");
  const auto b=evaluateArrays(selected.graph,data,selected.counts).at("y");
  if(a.size()!=b.size())throw std::runtime_error("interpreter shape mismatch");
  for(size_t i=0;i<a.size();++i)if(!std::isfinite(b[i])||std::fabs(a[i]-b[i])>1e-5f*(1+std::fabs(a[i])))throw std::runtime_error("interpreter mismatch");
 }
}
#ifndef REMAT_GENERATOR_LIBRARY
int main(int argc,char** argv){
 try{
  std::string out,policy;
  for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--out"&&i+1<argc)out=argv[++i];else if(a=="--remat"&&i+1<argc)policy=argv[++i];else if(a.rfind("--remat=",0)==0)policy=a.substr(8);else throw std::runtime_error("unknown/missing argument");}
  if(out.empty()||(policy!="auto"&&policy!="force"&&policy!="never"))throw std::runtime_error("--out DIR --remat=auto|force|never required");
  std::string held; if(!rematSelfChecks(held))throw std::runtime_error("held-out failure: "+held);
  mkdir(out.c_str(),0755);std::string manifest="{\"policy\":\""+policy+"\",\"plans\":[";bool comma=false;
  for(const auto& w:rematWorkloads()){
   requireFullInputs(w);semanticCheck(w,policy);
   auto transformed=prepared(w,policy,4096);
   // Canonical symbol and comment names are independent of the selection flag. Actual files are byte-comparable.
   auto e=emitPlan(transformed,"fused_v2",4096,0,w.name+"_selected");
   writeText(out+"/hammer_"+w.name+"_selected.cuh",e.source);
   if(comma)manifest+=",";comma=true;
   manifest+="{\"workload\":\""+w.name+"\",\"kernels\":"+std::to_string(e.kernels)+",\"floats_per_element\":"+std::to_string(e.floatsPerElem)+",\"inputs\":[";
   for(size_t i=0;i<w.inputs.size();++i){if(i)manifest+=",";manifest+="\""+w.inputs[i].first+"\"";}
   manifest+="],\"names\":[";for(size_t i=0;i<e.nodeNames.size();++i){if(i)manifest+=",";manifest+="\""+e.nodeNames[i]+"\"";}
   auto ints=[&](const char* key,const std::vector<int>& v){manifest+="],\""+std::string(key)+"\":[";for(size_t i=0;i<v.size();++i){if(i)manifest+=",";manifest+=std::to_string(v[i]);}};
   ints("kind",e.nodeKind);ints("scales",e.nodeScalesN);manifest+="]}";
   std::printf("%s/%s: two interpreter comparisons PASS; %d kernels; %.0f floats/element\n",w.name.c_str(),policy.c_str(),e.kernels,e.floatsPerElem);
  }
  manifest+="]}\n";writeText(out+"/manifest.json",manifest);return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}

#endif
