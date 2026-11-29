// Chapter 41.10 (post-hoc 2): a no-counter attribution of SGEMM v2's time. 119_gemm_ablation.cu
//
// Nsight Compute counters were not available on the benchmark host (ERR_NVGPUCTRPERM), so this program times ABLATED COPIES of the real
// generated kernel instead. 119_gemm_ablation.py derives the copies from hammer_gemm_generated.cuh by exact text substitution (each must match
// exactly once) and writes them to hammer_gemm_ablation_kernels.cuh. The copies compute WRONG RESULTS BY DESIGN. Nothing printed here is a
// benchmark row, a claim, or evidence about correctness; it is a diagnostic about where the time of ONE kernel goes.
//
//   abl_full        the production kernel, renamed. Checked here, bit for bit, against the production launch on a small problem.
//   abl_fma8        one FFMA in eight (the guard ((i + j) & 7) == kk keeps every operand load and every accumulator in use)
//   abl_gload_l1    the global prefetch loads stay in the loop with the same registers, but always re-read the first two K tiles (L1/L2 hits)
//
// Timing: variants are interleaved (A B C A B C ...) so a clock or thermal drift hits all of them alike; L2 is flushed by reading a buffer twice its
// size before every launch, as in 113_bench_gemm.cu.
//
// Build: nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated -Iablation 119_gemm_ablation.cu -o gemm_ablation     (the .py script does this)
// Run:   ./gemm_ablation [--sizes 2048,4096] [--reps 30] [--warmup 3] [--json out.json]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "hammer_gemm_generated.cuh"            // the production kernels (used only to check abl_full against hammer_gemm_v2_t128x128_launch)
#include "hammer_gemm_ablation_kernels.cuh"     // generated: abl_* kernels, abl_launch_*() wrappers and the abl_variants[] table

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)

__global__ void flush_read_kernel(const float4* p, long long n4, float* sink) {
    float acc = 0.0f;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += static_cast<long long>(gridDim.x) * blockDim.x) { float4 v = p[i]; acc += v.x + v.y + v.z + v.w; }
    if (acc == 123456.0f) *sink = acc;   // keeps the loads alive
}
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

static void fill(std::vector<float>& v, unsigned seed) {
    unsigned s = seed;
    for (float& x : v) { s = s * 1664525u + 1013904223u; x = (static_cast<int>(s >> 9) % 2001 - 1000) / 1000.0f; }
}

int main(int argc, char** argv) {
    std::vector<int> sizes = {2048, 4096};
    int reps = 30, warm = 3; std::string jsonPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") { sizes.clear(); std::string v = next(), tok; size_t p = 0; while (p <= v.size()) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); sizes.push_back(std::stoi(v.substr(p, q - p))); p = q + 1; } }
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warm = std::stoi(next());
        else if (a == "--json") jsonPath = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (reps < 1 || warm < 0 || sizes.empty()) { std::fprintf(stderr, "positive repetitions and sizes, nonnegative warmup required\n"); return 2; }
    for (int sz : sizes) if (sz < 256 || sz % 128 != 0) { std::fprintf(stderr, "sizes must be multiples of 128 and at least 256 (the L1-reuse variant needs K >= 16)\n"); return 2; }
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s  cc %d.%d  SMs %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("DIAGNOSTIC ONLY: ablated kernels compute wrong results by design; these timings are not benchmark rows.\n\n");

    // 1. the renamed copy must be the production kernel: compare outputs bit for bit on a small problem
    {
        const int S = 512; const size_t e = static_cast<size_t>(S) * S;
        std::vector<float> hA(e), hB(e), hbias(S); fill(hA, 1); fill(hB, 2); fill(hbias, 3);
        float *dA, *dB, *dbias, *dC1, *dC2;
        CK(cudaMalloc(&dA, e * 4)); CK(cudaMalloc(&dB, e * 4)); CK(cudaMalloc(&dbias, S * 4)); CK(cudaMalloc(&dC1, e * 4)); CK(cudaMalloc(&dC2, e * 4));
        CK(cudaMemcpy(dA, hA.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbias, hbias.data(), S * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dC1, 0xFF, e * 4)); CK(cudaMemset(dC2, 0xFF, e * 4));
        hammer_gemm_v2_t128x128_launch(dA, dB, dbias, dC1, S, S, S, nullptr);
        abl_variants[0].launch(dA, dB, dbias, dC2, S, S, S, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> c1(e), c2(e);
        CK(cudaMemcpy(c1.data(), dC1, e * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(c2.data(), dC2, e * 4, cudaMemcpyDeviceToHost));
        const bool finite = std::all_of(c1.begin(), c1.end(), [](float v){ return std::isfinite(v); }) && std::all_of(c2.begin(), c2.end(), [](float v){ return std::isfinite(v); });
        const bool same = finite && std::memcmp(c1.data(), c2.data(), e * 4) == 0 && hammer_gemm_v2_last_path == 1 && std::string(abl_variants[0].name) == "full";
        std::printf("abl_full is bit-identical to the production hammer_gemm_v2_t128x128 launch (512^3, 128-bit path): %s\n\n", same ? "yes" : "NO");
        cudaFree(dA); cudaFree(dB); cudaFree(dbias); cudaFree(dC1); cudaFree(dC2);
        if (!same) return 1;
    }

    size_t flushBytes = std::max<size_t>(static_cast<size_t>(prop.l2CacheSize) * 2, 64u << 20);
    float *flushBuf, *flushSink; CK(cudaMalloc(&flushBuf, flushBytes)); CK(cudaMalloc(&flushSink, 4)); CK(cudaMemset(flushBuf, 0, flushBytes));
    const int flushGrid = prop.multiProcessorCount * 8;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::ofstream js; if (!jsonPath.empty()) js.open(jsonPath);
    if (js) js << "{\n  \"schema\": 1, \"diagnostic_only\": true, \"device\": \"" << prop.name << "\", \"reps\": " << reps << ",\n  \"results\": [\n";
    bool firstRow = true;
    for (int sz : sizes) {
        const size_t e = static_cast<size_t>(sz) * sz;
        std::vector<float> hA(e), hB(e), hbias(sz); fill(hA, 11); fill(hB, 12); fill(hbias, 13);
        float *dA, *dB, *dbias, *dC;
        CK(cudaMalloc(&dA, e * 4)); CK(cudaMalloc(&dB, e * 4)); CK(cudaMalloc(&dbias, sz * 4)); CK(cudaMalloc(&dC, e * 4));
        CK(cudaMemcpy(dA, hA.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbias, hbias.data(), sz * 4, cudaMemcpyHostToDevice));
        const int nv = abl_num_variants;
        std::vector<std::vector<float>> ms(nv);
        for (int r = -warm; r < reps; ++r) {
            for (int v = 0; v < nv; ++v) {     // interleaved: every repetition times every variant once
                flush_read_kernel<<<flushGrid, 256>>>(reinterpret_cast<const float4*>(flushBuf), static_cast<long long>(flushBytes / 16), flushSink);
                spin_kernel<<<1, 1>>>(300000ull);
                CK(cudaEventRecord(e0, nullptr));
                abl_variants[v].launch(dA, dB, dbias, dC, sz, sz, sz, nullptr);
                CK(cudaEventRecord(e1, nullptr)); CK(cudaEventSynchronize(e1));
                CK(cudaGetLastError());
                float t = 0; CK(cudaEventElapsedTime(&t, e0, e1));
                if (r >= 0) ms[v].push_back(t);
            }
        }
        std::printf("n = %d  (median of %d interleaved repetitions; wrong results by design except the first row)\n", sz, reps);
        std::printf("%-14s %10s %14s\n", "variant", "median ms", "time vs full");
        double full = 0;
        for (int v = 0; v < nv; ++v) {
            std::sort(ms[v].begin(), ms[v].end());
            double med = ms[v][ms[v].size() / 2]; if (v == 0) full = med;
            std::printf("%-14s %10.4f %13.3fx\n", abl_variants[v].name, med, med / full);
            if (js) { js << (firstRow ? "" : ",\n") << "    {\"n\": " << sz << ", \"variant\": \"" << abl_variants[v].name << "\", \"median_ms\": " << med << ", \"p10_ms\": " << ms[v][ms[v].size() / 10] << ", \"p90_ms\": " << ms[v][(ms[v].size() * 9) / 10] << "}"; firstRow = false; }
        }
        std::printf("\n");
        cudaFree(dA); cudaFree(dB); cudaFree(dbias); cudaFree(dC);
    }
    if (js) js << "\n  ]\n}\n";
    return 0;
}
