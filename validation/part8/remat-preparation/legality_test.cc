#define REMAT_GENERATOR_LIBRARY
#include "generator.cc"
int main(){
 Workload over{"remat_lose",{{"a",true},{"c",true},{"d",true},{"e",true}},[](Graph& g,std::map<std::string,Value>& v){auto t=v.at("a");for(int i=0;i<33;++i)t=g.addBinary(OpKind::Add,t,v.at("c"),i==32?"t":"p"+std::to_string(i));auto s=g.addUnary(OpKind::Sum,t,"s");g.addBinary(OpKind::Add,s,t,"y");}};
 Workload budget{"remat_lose",over.inputs,[](Graph& g,std::map<std::string,Value>& v){auto t=v.at("a");for(int i=0;i<8;++i)t=g.addBinary(OpKind::Add,t,v.at("c"),i==7?"t":"p"+std::to_string(i));auto total=g.addUnary(OpKind::Sum,t,"s");for(int i=0;i<20;++i){auto u=g.addBinary(OpKind::Mul,t,v.at("d"),"u"+std::to_string(i));total=g.addBinary(OpKind::Add,total,u,i==19?"y":"z"+std::to_string(i));}}};
 for(const auto& w:{over,budget}){
  auto raw=makePlan(w,64,false);RematStats stats;auto rewritten=rematerializeCheapCones(raw.graph,raw.counts,64,32,stats,true);
  if(stats.cones!=0||stats.clones!=0){std::fprintf(stderr,"force bypassed a legality bound\n");return 1;}
  // Exercise the public preparation path too, retaining its interpreter contract.
  semanticCheck(w,"force");
 }
 std::puts("PASS forced 33-op cone refused; forced over-budget fanout refused; 4 interpreter comparisons");return 0;
}
