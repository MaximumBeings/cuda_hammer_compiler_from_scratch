// Run-condition helper and independent API probe; no benchmark/evaluator edits.
#define main captured_projection_harness_main
#include "125_bench_lt_projection.cu"
#undef main
__global__ void runtime_query_control(int* p) { if (threadIdx.x == 0) *p = 1; }
int main(int argc, char** argv) {
    bool query = argc > 1 && std::string(argv[1]) == "query";
    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    auto f = bf16ref::random_fixture(2048, 14336, 4096, 4242, "same P1 load");
    void *x=nullptr, *w=nullptr, *y=nullptr;
    CK(cudaMalloc(&x, f.x.size()*2)); CK(cudaMalloc(&w, f.w.size()*2)); CK(cudaMalloc(&y, size_t(2048)*14336*2));
    CK(cudaMemcpy(x,f.x.data(),f.x.size()*2,cudaMemcpyHostToDevice)); CK(cudaMemcpy(w,f.w.data(),f.w.size()*2,cudaMemcpyHostToDevice));
    DirectLt direct; if (!direct.init(2048,14336,4096,x,w,y,32u<<20)) return 3;
    if (!query) {
        const double start=nowUs(); size_t calls=0;
        do { if (direct.run(x,w,y,stream)!=0) return 3; CK(cudaStreamSynchronize(stream)); ++calls; } while (nowUs()-start < 60e6);
        std::printf("P1 warmup: calls=%zu wall_seconds=%.9f; no performance claim\n",calls,(nowUs()-start)/1e6);
    } else {
        if (direct.run(x,w,y,stream)!=0) return 3; CK(cudaStreamSynchronize(stream));
        int* control=nullptr; CK(cudaMalloc(&control,sizeof(int)));
        for (int which=0;which<2;++which) {
            cudaGraph_t graph=nullptr; CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            if (which==0) runtime_query_control<<<1,1,0,stream>>>(control);
            else if(direct.run(x,w,y,stream)!=0) return 3;
            CK(cudaStreamEndCapture(stream,&graph));
            size_t count=0; CK(cudaGraphGetNodes(graph,nullptr,&count)); std::vector<cudaGraphNode_t> nodes(count); CK(cudaGraphGetNodes(graph,nodes.data(),&count));
            for(size_t i=0;i<count;++i) {
                cudaGraphNodeType type; CK(cudaGraphNodeGetType(nodes[i],&type));
                if(type!=cudaGraphNodeTypeKernel) { std::printf("%s node=%zu nonkernel_type=%d\n",which?"cublaslt_P1":"native_control",i,int(type)); continue; }
                cudaKernelNodeParams runtime{}; cudaError_t status=cudaGraphKernelNodeGetParams(nodes[i],&runtime);
                std::printf("%s node=%zu runtime_status=%d runtime_message=%s\n",which?"cublaslt_P1":"native_control",i,int(status),cudaGetErrorString(status));
                cudaGetLastError();
                auto driver=driverKernelParams(nodes[i]);
                std::printf("%s node=%zu driver_query=SUCCESS grid=%u,%u,%u block=%u,%u,%u smem=%u\n",which?"cublaslt_P1":"native_control",i,driver.gridDimX,driver.gridDimY,driver.gridDimZ,driver.blockDimX,driver.blockDimY,driver.blockDimZ,driver.sharedMemBytes);
                if(which==0 && status!=cudaSuccess) return 4;
            }
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaFree(control));
    }
    CK(cudaStreamSynchronize(stream)); direct.destroy(); CK(cudaFree(x)); CK(cudaFree(w)); CK(cudaFree(y)); CK(cudaStreamDestroy(stream));
    return 0;
}
