#pragma once
// Included after the unchanged 110 generator: Workload and Graph are its real types.
static std::vector<Workload> rematWorkloads() {
 return {
  {"remat_help",{{"a",true},{"c",true}},[](Graph& g,std::map<std::string,Value>& v){
   auto t=g.addBinary(OpKind::Add,g.addBinary(OpKind::Mul,v.at("a"),v.at("c"),"ac"),v.at("a"),"t");
   auto s=g.addUnary(OpKind::Sum,t,"s");auto u=g.addBinary(OpKind::Mul,t,v.at("c"),"u");g.addBinary(OpKind::Add,s,u,"y");}},
  {"remat_tie",{{"a",true},{"c",true},{"d",true}},[](Graph& g,std::map<std::string,Value>& v){
   auto t=g.addBinary(OpKind::Add,g.addBinary(OpKind::Mul,v.at("a"),v.at("c"),"ac"),v.at("d"),"t");
   auto s=g.addUnary(OpKind::Sum,t,"s");g.addBinary(OpKind::Add,s,t,"y");}},
  {"remat_lose",{{"a",true},{"c",true},{"d",true},{"e",true}},[](Graph& g,std::map<std::string,Value>& v){
   auto ac=g.addBinary(OpKind::Mul,v.at("a"),v.at("c"),"ac");auto de=g.addBinary(OpKind::Mul,v.at("d"),v.at("e"),"de");
   auto t=g.addBinary(OpKind::Add,ac,de,"t");auto s=g.addUnary(OpKind::Sum,t,"s");g.addBinary(OpKind::Add,s,t,"y");}}
 };
}
static void requireFullInputs(const Workload& w) {
 const size_t expected=w.name=="remat_help"?2:w.name=="remat_tie"?3:4;
 if(w.inputs.size()!=expected)throw std::runtime_error("wrong frontier input count");
 for(const auto& kv:w.inputs)if(!kv.second)throw std::runtime_error("remat boundary input must be full-size: "+kv.first);
}
