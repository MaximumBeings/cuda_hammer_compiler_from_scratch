#pragma once
#include <chrono>
#include <vector>
// Instrument backend boundaries without modifying the dispatcher or its policy.
// All values are host wall times; run() measures submission, not GPU completion.
template<class Backend> struct ObservedBackend : Backend {
 using Plan=typename Backend::Plan;
 using Stream=typename Backend::Stream;
 struct Call {double host_us;};
 std::vector<Call> create_times,allocation_times,submission_times;
 static double stamp(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
 std::shared_ptr<Plan> create(const hlt::GemmDesc& g,const hlt::Alignments& a,hlt::Status& why){
  const double t=stamp();auto p=Backend::create(g,a,why);create_times.push_back({stamp()-t});return p;
 }
 void* alloc_workspace(size_t bytes){const double t=stamp();void* p=Backend::alloc_workspace(bytes);allocation_times.push_back({stamp()-t});return p;}
 hlt::Status run(Plan& p,const hlt::LtArgs& args,const void* x,const void* w,void* y,void* ws,size_t bytes,Stream st){
  const double t=stamp();auto status=Backend::run(p,args,x,w,y,ws,bytes,st);submission_times.push_back({stamp()-t});return status;
 }
};
