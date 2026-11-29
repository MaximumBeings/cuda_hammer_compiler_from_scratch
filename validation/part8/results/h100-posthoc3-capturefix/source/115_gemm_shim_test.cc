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
#include <limits>
#include <algorithm>
#include <cmath>

// Every operand lives inside a block of NaN "canary" floats. A kernel that reads past the end of A, B or bias pulls a NaN into
// the arithmetic (NaN * 0 is NaN, so the zero-fill that hides a missing guard in one operand cannot hide it in both), and a kernel that
// writes past the end of C overwrites a canary. Both are failures.
static int kCanary = 64;
static std::vector<float> withCanaries(const std::vector<float>& v) {
    std::vector<float> o(v.size() + 2 * kCanary, std::numeric_limits<float>::quiet_NaN());
    std::copy(v.begin(), v.end(), o.begin() + kCanary);
    return o;
}
static bool canariesIntact(const std::vector<float>& o) {
    for (int i = 0; i < kCanary; ++i)
        if (!std::isnan(o[static_cast<size_t>(i)]) || !std::isnan(o[o.size() - 1 - static_cast<size_t>(i)])) return false;
    return true;
}

int main() {
    // Ragged in every way, and the multiples-of-four shapes the 128-bit v2 kernel is selected for (including ragged M, one-row and
    // one-K-tile cases, and a tile boundary exactly on the matrix edge).
    struct Shape3 { int M, N, K; } shapes[] = {{100, 70, 50}, {129, 65, 33}, {64, 64, 64},
        {128, 128, 8}, {256, 384, 64}, {132, 260, 36}, {100, 72, 52}, {4, 4, 4}, {129, 132, 12}, {1, 4, 4}, {300, 132, 100},
        // Chapter 42 (the 64x128 tile): a block row exactly on the matrix edge, one row past it, a single K tile, and a column tile that is half empty
        {64, 128, 8}, {65, 128, 8}, {63, 132, 12}, {192, 128, 64}, {130, 260, 36}};
    int runs = 0, failed = 0;
    std::printf("=== Chapter 39 and 41: GEMM CPU-shim correctness run ===\n\n");
    for (int misaligned = 0; misaligned < 2; ++misaligned) {
    kCanary = 64 + misaligned;  // shift every base by one float to exercise scalar dispatch
    for (const Shape3& s : shapes) {
        std::vector<float> A0 = benchVector(static_cast<long long>(s.M) * s.K, 11), B0 = benchVector(static_cast<long long>(s.K) * s.N, 12), bias0 = benchVector(s.N, 13);
        std::vector<float> A = withCanaries(A0), B = withCanaries(B0), bias = withCanaries(bias0);
        std::vector<double> ref(static_cast<size_t>(s.M) * s.N);
        for (int i = 0; i < s.M; ++i)
            for (int j = 0; j < s.N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < s.K; ++k) acc += static_cast<double>(A0[static_cast<size_t>(i) * s.K + k]) * B0[static_cast<size_t>(k) * s.N + j];
                acc += bias0[j];
                ref[static_cast<size_t>(i) * s.N + j] = acc > 0.0 ? acc : 0.0;
            }
        for (int ci = 0; ci < hammer_gemm_num_configs; ++ci) {
            const HammerGemmConfig& c = hammer_gemm_configs[ci];
            std::vector<float> C(ref.size() + 2 * kCanary, std::numeric_limits<float>::quiet_NaN());
            for (size_t q = 0; q < ref.size(); ++q) C[kCanary + q] = -777.0f;   // sentinel: any unwritten element fails the check
            c.launch(A.data() + kCanary, B.data() + kCanary, bias.data() + kCanary, C.data() + kCanary, s.M, s.N, s.K, nullptr);
            std::vector<float> out(C.begin() + kCanary, C.end() - kCanary);
            CheckResult r = checkOutput(out, ref);
            const bool intact = canariesIntact(C) && canariesIntact(A) && canariesIntact(B) && canariesIntact(bias);
            const char* path = std::string(c.name) == "v2_t128x128" ? (hammer_gemm_v2_last_path == 1 ? " [128-bit kernel]" : " [scalar fallback]")
                             : std::string(c.name) == "v2_t64x128" ? (hammer_gemm_v2t64_last_path == 1 ? " [64x128 128-bit kernel]" : " [scalar fallback]") : "";
            std::printf("M=%-4d N=%-4d K=%-4d  %-12s worst-rel-error %.3e  %s%s%s\n", s.M, s.N, s.K, c.name, r.worstRel,
                        (r.ok && intact) ? "PASS" : "FAIL", intact ? "" : " (a canary was overwritten)", path);
            ++runs; if (!(r.ok && intact)) ++failed;
        }
    }
    }
    std::printf("\n%d runs, %d failed\n", runs, failed);
    return failed ? 1 : 0;
}
