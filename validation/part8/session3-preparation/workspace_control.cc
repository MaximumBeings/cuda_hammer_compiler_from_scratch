// CPU test of workspace ownership only. The stub cannot simulate asynchronous GPU races.
#include "123_lt_stub.hpp"
#include <cstdio>
int main() {
 hlt::StubBackend be; be.execute=false;
 hlt::Dispatcher<hlt::StubBackend> dispatcher(be);
 alignas(256) static uint16_t x[64*64],w[64*64],y[64*64];
 auto g=hlt::GemmDesc::packed(32,64,64);
 if(dispatcher.gemm(g,x,w,y,1)!=hlt::Status::OK || dispatcher.gemm(g,x,w,y,2)!=hlt::Status::OK)return 1;
 if(be.calls.size()!=2 || !be.calls[0].ws || !be.calls[1].ws)return 2;
 const bool shared=be.calls[0].ws==be.calls[1].ws;
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
 if(!shared || dispatcher.stats().workspaces_created!=1)return 3;
 puts("PASS: exploratory build deliberately aliases workspace across streams; no GPU-race inference");
#else
 if(shared || dispatcher.stats().workspaces_created!=2)return 4;
 puts("PASS: production workspace ownership is per plan/stream; no GPU-race inference");
#endif
}
