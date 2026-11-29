#include <cstdint>
#include <cuda_runtime.h>
#include "hammer_gemm_generated.cuh"
int main() { return hammer_gemm_num_configs > 0 ? 0 : 1; }
