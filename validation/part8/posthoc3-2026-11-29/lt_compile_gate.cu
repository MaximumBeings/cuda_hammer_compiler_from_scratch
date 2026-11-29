#include "121_lt_gemm_cublaslt.cuh"
int main() { hlt::CublasLtBackend be; hlt::Dispatcher<hlt::CublasLtBackend> d(be); return be.ok() ? 0 : 1; }
