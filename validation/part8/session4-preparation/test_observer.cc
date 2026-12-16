#include "123_lt_stub.hpp"
#include "observed_backend.hpp"
#include <cstdio>
int main(){
 ObservedBackend<hlt::StubBackend> backend;backend.execute=false;
 hlt::Dispatcher<ObservedBackend<hlt::StubBackend>> dispatcher(backend);
 alignas(256) static uint16_t x[32*64],w[64*64],y[32*64];
 auto g=hlt::GemmDesc::packed(32,64,64);
 if(dispatcher.gemm(g,x,w,y,1)!=hlt::Status::OK)return 1;
 if(backend.create_times.size()!=1||backend.allocation_times.size()!=1||backend.submission_times.size()!=1)return 2;
 if(dispatcher.gemm(g,x,w,y,1)!=hlt::Status::OK)return 3;
 if(backend.create_times.size()!=1||backend.allocation_times.size()!=1||backend.submission_times.size()!=2)return 4;
 if(dispatcher.gemm(g,x,w,y,2)!=hlt::Status::OK)return 5;
 if(backend.create_times.size()!=1||backend.allocation_times.size()!=2||backend.submission_times.size()!=3)return 6;
 for(auto c:backend.create_times)if(c.host_us<0)return 7;
 puts("PASS: first key creates one plan/workspace; cache hits and second-stream allocation remain distinguishable (CPU only)");
}
