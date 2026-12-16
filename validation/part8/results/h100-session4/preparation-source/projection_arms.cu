// Session 4 descriptive arms. Reuse the frozen harness's actual backend,
// direct baseline, algorithm records and sampled reference; never edit it.
#define main archived_projection_main
#include "125_bench_lt_projection.cu"
#undef main
#include "observed_backend.hpp"

// Read-only L2 eviction helper, copied from the book's 111_bench_cuda.cu.
__global__ void s4_flush_read(const float4* p,long long n4,float* sink){
 float acc=0.0f;const long long stride=static_cast<long long>(gridDim.x)*blockDim.x;
 for(long long i=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;i<n4;i+=stride){float4 v=p[i];acc+=v.x+v.y+v.z+v.w;}
 if(acc==1.2345678e30f)*sink=acc;
}
int main(int argc,char** argv){
 std::string arm,shape,path;int reps=100;
 for(int i=1;i<argc;++i){std::string a=argv[i];if(i+1>=argc)return 2;std::string v=argv[++i];if(a=="--arm")arm=v;else if(a=="--shape")shape=v;else if(a=="--json")path=v;else if(a=="--reps")reps=std::stoi(v);else return 2;}
 if(path.empty()||reps<1||(arm!="firstcall"&&arm!="coldl2"&&arm!="context"))return 2;
 const int M=shape=="P1"?ltshapes::M_PREFILL:shape=="D1"?ltshapes::M_DECODE1:shape=="D2"?ltshapes::M_DECODE16:0;
 if(!M||(arm=="coldl2"&&shape!="P1"))return 2;
 using Backend=ObservedBackend<hlt::CublasLtBackend>;
 auto f=bf16ref::random_fixture(M,ltshapes::N,ltshapes::K,4242,"session4");
 cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));
 void *x=nullptr,*w=nullptr,*y=nullptr;const size_t count=static_cast<size_t>(M)*f.N;
 CK(cudaMalloc(&x,f.x.size()*2));CK(cudaMalloc(&w,f.w.size()*2));CK(cudaMalloc(&y,count*2));
 CK(cudaMemcpy(x,f.x.data(),f.x.size()*2,cudaMemcpyHostToDevice));CK(cudaMemcpy(w,f.w.data(),f.w.size()*2,cudaMemcpyHostToDevice));CK(cudaMemset(y,0xFF,count*2));
 cudaStream_t st;CK(cudaStreamCreate(&st));CK(cudaDeviceSynchronize());
 double t=nowUs();Backend be;const double backend_init=nowUs()-t;if(!be.ok())return 3;
 hlt::Dispatcher<Backend> disp(be);auto g=hlt::GemmDesc::packed(M,f.N,f.K);g.workspace_bytes=ltshapes::kWorkspaceBytes;
 // This is the FIRST and only cold dispatch of this key in this process.
 t=nowUs();auto first=disp.gemm(g,x,w,y,st);const double dispatch=nowUs()-t;
 double sync_start=nowUs();CK(cudaStreamSynchronize(st));const double completion_wait=nowUs()-sync_start;
 auto read=[&](){std::vector<uint16_t> v(count);CK(cudaMemcpy(v.data(),y,count*2,cudaMemcpyDeviceToHost));return v;};
 auto checked=sampledCheck(M,f.N,f.K,f.x,f.w,read(),false);
 bool ok=first==hlt::Status::OK&&checked.ok&&be.create_times.size()==1&&be.allocation_times.size()==1&&be.submission_times.size()==1;
 auto plan=disp.peek(g,x,w,y);if(!plan)ok=false;
 std::ofstream out(path);out<<"{\"arm\":\""<<arm<<"\",\"shape\":\""<<shape<<"\",\"descriptive\":true,\"registered_threshold\":null,\"M\":"<<M<<",\"N\":"<<f.N<<",\"K\":"<<f.K<<",\"first_output_reference_ok\":"<<(ok?"true":"false");
 if(arm=="firstcall"){
  out<<",\"backend_initialization_host_us\":"<<jnum(backend_init)<<",\"plan_creation_host_us\":"<<(be.create_times.empty()?"null":jnum(be.create_times[0].host_us))<<",\"workspace_allocation_host_us\":"<<(be.allocation_times.empty()?"null":jnum(be.allocation_times[0].host_us))<<",\"first_submission_host_us\":"<<(be.submission_times.empty()?"null":jnum(be.submission_times[0].host_us))<<",\"dispatch_total_host_us\":"<<jnum(dispatch)<<",\"completion_wait_after_submission_us\":"<<jnum(completion_wait)<<",\"workspace_allowance_bytes\":"<<g.workspace_bytes<<",\"workspace_needed_bytes\":"<<(plan?plan->workspaceNeeded:0)<<",\"sampled_reference_checked\":"<<checked.checked;
 }else if(ok){
  hlt::CublasLtBackend steady_backend;if(!steady_backend.ok())return 3;
  hlt::Dispatcher<hlt::CublasLtBackend> steady(steady_backend);
  CK(cudaMemset(y,0xFF,count*2));if(steady.gemm(g,x,w,y,st)!=hlt::Status::OK)return 3;CK(cudaStreamSynchronize(st));
  const bool steady_correct=sampledCheck(M,f.N,f.K,f.x,f.w,read(),false).ok;
  auto steady_plan=steady.peek(g,x,w,y);if(!steady_plan)return 3;
  DirectLt direct;if(!direct.init(M,f.N,f.K,x,w,y,g.workspace_bytes))return 3;
  CK(cudaMemset(y,0xFF,count*2));if(direct.run(x,w,y,st)!=0)return 3;CK(cudaStreamSynchronize(st));
  const bool direct_correct=sampledCheck(M,f.N,f.K,f.x,f.w,read(),false).ok;
  const bool identity=algoRecord(steady_plan->algo,steady_plan->workspaceNeeded)==direct.rec;
  ok=ok&&identity&&direct_correct&&steady_correct;out<<",\"algorithm_identity\":"<<(identity?"true":"false")<<",\"algo_hammer\":"<<recordStr(algoRecord(steady_plan->algo,steady_plan->workspaceNeeded))<<",\"algo_direct\":"<<recordStr(direct.rec);
  if(ok){
   std::vector<void*> weights{w};
   for(int i=1;i<ltshapes::kWeightBuffers;++i){void* v;CK(cudaMalloc(&v,f.w.size()*2));CK(cudaMemcpy(v,f.w.data(),f.w.size()*2,cudaMemcpyHostToDevice));weights.push_back(v);}
   for(int i=0;i<20;++i){void* v=weights[i%weights.size()];if(steady.gemm(g,x,v,y,st)!=hlt::Status::OK||direct.run(x,v,y,st)!=0)return 3;}CK(cudaStreamSynchronize(st));
   const size_t bytes=(static_cast<size_t>(prop.l2CacheSize)*2+15)/16*16;if(bytes==0)return 3;
   float4* flush;float* sink;CK(cudaMalloc(&flush,bytes));CK(cudaMalloc(&sink,sizeof(float)));CK(cudaMemset(flush,0,bytes));CK(cudaMemset(sink,0,4));CK(cudaDeviceSynchronize());
   const auto plans=steady.stats().plans_created;out<<",\"weight_buffers\":"<<weights.size()<<",\"flush_bytes\":"<<bytes<<",\"l2_bytes\":"<<prop.l2CacheSize<<",\"method\":\"host monotonic call plus stream synchronization; eviction and warmups excluded\",\"rows\":[";bool comma=false;
   for(bool cold:{false,true}){
    if(cold&&arm=="context")continue;
    std::vector<double> h,d;
    auto time_call=[&](bool hammer,void* weight){
     if(cold){s4_flush_read<<<256,256,0,st>>>(flush,bytes/16,sink);CK(cudaGetLastError());CK(cudaStreamSynchronize(st));}
     const double begin=nowUs();if(hammer){if(steady.gemm(g,x,weight,y,st)!=hlt::Status::OK)std::exit(3);}else if(direct.run(x,weight,y,st)!=0)std::exit(3);
     CK(cudaStreamSynchronize(st));return nowUs()-begin;
    };
    for(int i=0;i<reps;++i){void* w0=weights[(2*i)%weights.size()];void* w1=weights[(2*i+1)%weights.size()];d.push_back(time_call(false,w0));h.push_back(time_call(true,w0));h.push_back(time_call(true,w1));d.push_back(time_call(false,w1));}
    if(comma)out<<",";comma=true;
    out<<"{\"cache_protocol\":\""<<(cold?"weights_rotated_read_evicted":"weights_rotated_no_explicit_flush")<<"\",\"samples_per_arm\":"<<h.size()<<",\"hammer_median_us\":"<<jnum(median(h))<<",\"direct_median_us\":"<<jnum(median(d))<<",\"hammer_samples_us\":[";
    for(size_t i=0;i<h.size();++i){if(i)out<<",";out<<jnum(h[i]);}out<<"],\"direct_samples_us\":[";for(size_t i=0;i<d.size();++i){if(i)out<<",";out<<jnum(d[i]);}out<<"]}";
   }
   out<<"],\"plans_created_in_timing\":"<<steady.stats().plans_created-plans;ok=ok&&steady.stats().plans_created==plans;
   CK(cudaFree(flush));CK(cudaFree(sink));for(size_t i=1;i<weights.size();++i)CK(cudaFree(weights[i]));
  }
 }
 out<<",\"complete\":"<<(ok?"true":"false")<<"}\n";out.close();
 CK(cudaStreamDestroy(st));CK(cudaFree(x));CK(cudaFree(w));CK(cudaFree(y));return ok?0:1;
}
