// Chapter 39: correctness before speed for the generated GEMM kernels, on the CPU.
// 115_gemm_shim_test.cc
//
// Runs every generated GEMM configuration through cuda_shim.hpp at sizes that are NOT multiples of
// the tile (so every boundary branch executes) and compares C = relu(A*B + bias) with a
// double-precision host computation of every element.
//
// Build: ./hammer_gemm_codegen --out generated
//        g++ -std=c++17 -O2 -pthread -I. -Igenerated 115_gemm_shim_test.cc -o gemm_shim_test
#include "cuda_shim.hpp"
#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"

int main() {
    struct Shape3 { int M, N, K; } shapes[] = {{100, 70, 50}, {129, 65, 33}, {64, 64, 64}};
    int runs = 0, failed = 0;
    std::printf("=== Chapter 39: GEMM CPU-shim correctness run ===\n\n");
    for (const Shape3& s : shapes) {
        std::vector<float> A = benchVector(static_cast<long long>(s.M) * s.K, 11), B = benchVector(static_cast<long long>(s.K) * s.N, 12), bias = benchVector(s.N, 13);
        std::vector<double> ref(static_cast<size_t>(s.M) * s.N);
        for (int i = 0; i < s.M; ++i)
            for (int j = 0; j < s.N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < s.K; ++k) acc += static_cast<double>(A[static_cast<size_t>(i) * s.K + k]) * B[static_cast<size_t>(k) * s.N + j];
                acc += bias[j];
                ref[static_cast<size_t>(i) * s.N + j] = acc > 0.0 ? acc : 0.0;
            }
        for (int ci = 0; ci < hammer_gemm_num_configs; ++ci) {
            const HammerGemmConfig& c = hammer_gemm_configs[ci];
            std::vector<float> C(ref.size(), -777.0f);   // sentinel: any unwritten element fails the check
            c.launch(A.data(), B.data(), bias.data(), C.data(), s.M, s.N, s.K, nullptr);
            CheckResult r = checkOutput(C, ref);
            std::printf("M=%-4d N=%-4d K=%-4d  %-10s worst-rel-error %.3e  %s\n", s.M, s.N, s.K, c.name, r.worstRel, r.ok ? "PASS" : "FAIL");
            ++runs; if (!r.ok) ++failed;
        }
    }
    std::printf("\n%d runs, %d failed\n", runs, failed);
    return failed ? 1 : 0;
}
