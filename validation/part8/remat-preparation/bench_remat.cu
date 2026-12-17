// Add a separate paired arm to the unchanged 111 harness; reuse its real runtime/flush/error helpers.
#define main archived_cuda_benchmark_main
#include "111_bench_cuda.cu"
#undef main
#include "remat_common.hpp"
#include "paired_timing.hpp"
#include "arm_gates.hpp"
#include "remat_registry.cuh"
#include "remat_hand_registry.cuh"
#include <chrono>
#include <iomanip>
#include <stdexcept>
static long long utcUs(){return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
static void handCuda(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("hand CUDA error: ")+cudaGetErrorString(e));}
static double hostUs(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static const HammerPlan& chooseRemat(const std::string& w,const std::string& mode,bool hand=false){
 const HammerPlan* plans=hand?&remat_hand_plans[0]:&remat_plans[0];int count=hand?remat_hand_num_plans:remat_num_plans;
 for(int i=0;i<count;++i)if(w==plans[i].workload&&mode==plans[i].mode)return plans[i];
 throw std::runtime_error("plan not registered");
}
int main(int argc,char** argv){
 int reps=100,warm=10;std::string path;bool hands=false;
 for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::puts("--json FILE [--reps EVEN=100] [--warmup EVEN=10] [--hands]; fixed n=2^26; unlocked; host timing; ABBA");return 0;}
  if(a=="--hands"){hands=true;continue;}if(i+1>=argc)return 2;std::string v=argv[++i];
  try{if(a=="--json")path=v;else if(a=="--reps")reps=std::stoi(v);else if(a=="--warmup")warm=std::stoi(v);else return 2;}catch(...){return 2;}}
 if(path.empty()||reps<2||reps%2||warm<2||warm%2)return 2;
 constexpr long long n=1LL<<26;std::ostringstream rows;rows<<std::setprecision(17);bool comma=false,generatedComplete=false;std::string handState=hands?"pending":"not requested";
 auto checkpoint=[&](bool complete,const std::string& error=""){
  std::ofstream f(path+".tmp");f<<"{\"schema\":1,\"kind\":\"remat-paired-host\",\"n\":"<<n<<",\"clock_policy\":\"unlocked; no lock requests\",\"reps_per_plan\":"<<reps<<",\"warmups_per_plan\":"<<warm<<",\"order\":\"materialise,recompute,recompute,materialise\",\"generated_complete\":"<<(generatedComplete?"true":"false")<<",\"hands\":\""<<handState<<"\",\"complete\":"<<(complete?"true":"false")<<",\"error\":\""<<jsonEscape(error)<<"\",\"pairs\":["<<rows.str()<<"]}\n";f.close();if(!f||std::rename((path+".tmp").c_str(),path.c_str()))throw std::runtime_error("checkpoint failure");
 };
 try{
  checkpoint(false);int device;cudaDeviceProp prop;CK(cudaGetDevice(&device));CK(cudaGetDeviceProperties(&prop,device));
  const size_t bytes=std::max<size_t>(static_cast<size_t>(prop.l2CacheSize)*2,64u<<20);float *flush,*sink;CK(cudaMalloc(&flush,bytes));CK(cudaMalloc(&sink,4));CK(cudaMemset(flush,0,bytes));CK(cudaMemset(sink,0,4));CK(cudaDeviceSynchronize());
  auto validate=[&](const HammerPlan& p,long long size){auto in=rematInputs(p.workload,size);PlanInstance inst;auto err=instantiate(p,size,in,inst);if(!err.empty())throw std::runtime_error(err);runTwiceForCheck(p,inst,size);CK(cudaGetLastError());CK(cudaDeviceSynchronize());auto result=checkOutput(readOutput(inst),rematReference(p.workload,in,size));releaseInstance(inst);if(!result.ok)throw std::runtime_error(std::string(p.id)+" correctness failed n="+std::to_string(size));};
  auto handValidate=[&](const HammerPlan& p,long long size){auto in=rematInputs(p.workload,size);PlanInstance inst;auto err=instantiate(p,size,in,inst);if(!err.empty())throw std::runtime_error(err);runTwiceForCheck(p,inst,size);handCuda(cudaGetLastError());handCuda(cudaDeviceSynchronize());auto result=checkOutput(readOutput(inst),rematReference(p.workload,in,size));releaseInstance(inst);if(!result.ok)throw std::runtime_error(std::string(p.id)+" correctness failed n="+std::to_string(size));};
  auto pair=[&](const std::string& w,bool hand){
   auto in=rematInputs(w,n);auto reference=rematReference(w,in,n);
   const auto& a=chooseRemat(w,hand?"hand_force":"force",hand);const auto& b=chooseRemat(w,hand?"hand_never":"never",hand);
    PlanInstance ia,ib;for(auto pair:{std::make_pair(&a,&ia),std::make_pair(&b,&ib)}){auto err=instantiate(*pair.first,n,in,*pair.second);if(!err.empty())throw std::runtime_error(err);runTwiceForCheck(*pair.first,*pair.second,n);if(hand){handCuda(cudaGetLastError());handCuda(cudaDeviceSynchronize());}else{CK(cudaGetLastError());CK(cudaDeviceSynchronize());}if(!checkOutput(readOutput(*pair.second),reference).ok)throw std::runtime_error(std::string(pair.first->id)+" measurement-size correctness failed");}
    for(int r=0;r<warm/2;++r){b.run(ib.d.data(),n,nullptr);a.run(ia.d.data(),n,nullptr);a.run(ia.d.data(),n,nullptr);b.run(ib.d.data(),n,nullptr);}if(hand)handCuda(cudaDeviceSynchronize());else{CK(cudaDeviceSynchronize());}
    std::vector<double> recompute,materialise,paired;
    auto timed=[&](const HammerPlan& p,PlanInstance& inst){
     flush_read_kernel<<<prop.multiProcessorCount*8,256>>>(reinterpret_cast<float4*>(flush),bytes/16,sink);CK(cudaGetLastError());CK(cudaDeviceSynchronize());
     double start=hostUs();p.run(inst.d.data(),n,nullptr);CK(cudaGetLastError());CK(cudaDeviceSynchronize());return hostUs()-start;
    };
    auto handTimed=[&](const HammerPlan& p,PlanInstance& inst){
     flush_read_kernel<<<prop.multiProcessorCount*8,256>>>(reinterpret_cast<float4*>(flush),bytes/16,sink);handCuda(cudaGetLastError());handCuda(cudaDeviceSynchronize());
     double start=hostUs();p.run(inst.d.data(),n,nullptr);handCuda(cudaGetLastError());handCuda(cudaDeviceSynchronize());return hostUs()-start;
    };
    const long long windowStart=utcUs();
    for(int r=0;r<reps/2;++r){auto round=rematRound([&](bool recompute){if(hand)return recompute?handTimed(a,ia):handTimed(b,ib);return recompute?timed(a,ia):timed(b,ib);});materialise.push_back(round.elapsed[0]);recompute.push_back(round.elapsed[1]);recompute.push_back(round.elapsed[2]);materialise.push_back(round.elapsed[3]);paired.push_back(round.ratio);}
    const long long windowEnd=utcUs();
    if(comma)rows<<",";comma=true;rows<<"{\"workload\":\""<<w<<"\",\"system\":\""<<(hand?"hand":"hammer")<<"\",\"force\":\""<<a.id<<"\",\"never\":\""<<b.id<<"\",\"timing_window_start_unix_us\":"<<windowStart<<",\"timing_window_end_unix_us\":"<<windowEnd<<",\"flush_bytes\":"<<bytes<<",\"l2_bytes\":"<<prop.l2CacheSize<<",\"ratio_recompute_over_materialise\":"<<summarize(paired).median;
    auto samples=[&](const char* key,const std::vector<double>& v){rows<<",\""<<key<<"\":[";for(size_t i=0;i<v.size();++i){if(i)rows<<",";rows<<JNum{v[i]};}rows<<"]";};samples("recompute_us",recompute);samples("materialise_us",materialise);samples("abba_ratios",paired);rows<<"}";checkpoint(false);releaseInstance(ia);releaseInstance(ib);
  };
  auto generatedGate=[&](){
   probeGridCap=1;
   for(long long probe:{256LL,259LL,4096LL,4099LL})for(int i=0;i<9;++i)validate(remat_plans[i],probe);
   probeGridCap=0;
   // All nine measurement-size checks precede every pair, including failures in a later workload.
   for(int i=0;i<9;++i)validate(remat_plans[i],n);
  };
  const bool complete=runRematArms(hands,generatedGate,
   [&](){for(const std::string w:{"remat_help","remat_tie","remat_lose"})pair(w,false);},
   [&](){generatedComplete=true;checkpoint(!hands);},
   [&](){probeGridCap=1;for(long long probe:{256LL,259LL,4096LL,4099LL})for(int i=0;i<6;++i)handValidate(remat_hand_plans[i],probe);probeGridCap=0;for(int i=0;i<6;++i)handValidate(remat_hand_plans[i],n);handState="validated";},
   [&](){for(const std::string w:{"remat_help","remat_tie","remat_lose"})pair(w,true);handState="complete";},
   [&](const std::string& error){probeGridCap=0;handState="failed";checkpoint(false,error);});
  if(!complete){cudaFree(flush);cudaFree(sink);return 1;}
  CK(cudaFree(flush));CK(cudaFree(sink));checkpoint(true);return 0;
 }catch(const std::exception& e){checkpoint(false,e.what());std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
