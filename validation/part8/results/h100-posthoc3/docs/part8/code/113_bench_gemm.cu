// Chapter 39: GEMM + bias + ReLU -- CUDA Hammer's generated kernels against cuBLAS, cuBLASLt and CUTLASS.
// 113_bench_gemm.cu
//
// Problem: C[M,N] = relu(A[M,K] * B[K,N] + bias[N]), row-major FP32 storage, M = N = K.
//
// Systems timed (every one produces C, bias and ReLU included, and every one is checked):
//   hammer_<cfg>        CUDA Hammer's generated tiled SGEMM with the fused epilogue (FP32, CUDA cores)
//   cublas_sgemm        cublasSgemm (FP32, CUDA cores) + a separate bias/ReLU kernel
//   cublas_tf32         cublasGemmEx FAST_TF32 (tensor cores, 10-bit mantissa inputs) + separate epilogue
//   cublaslt_fp32       cublasLt with CUBLASLT_EPILOGUE_RELU_BIAS, FP32 compute
//   cublaslt_tf32       the same with FAST_TF32
//   cutlass_simt_fp32   CUTLASS 2.x SIMT GEMM, LinearCombinationRelu epilogue, bias read through a stride-0 C   (-DHAMMER_WITH_CUTLASS)
//   cutlass_tf32        CUTLASS 2.x tensor-op GEMM, TF32, same epilogue                                       (-DHAMMER_WITH_CUTLASS)
//
// FP32 systems are compared against each other and the TF32 ones are listed separately: TF32 rounds
// the inputs to 10 mantissa bits, so it is a different numerical contract, not a faster
// implementation of the same one. Correctness is checked on 512 sampled output elements against a
// double-precision dot product of the full K length; a system that fails is not timed.
//
// Build: ./hammer_gemm_codegen --out generated
//        nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated -DHAMMER_WITH_CUTLASS -I$CUTLASS/include \
//             113_bench_gemm.cu -lcublas -lcublasLt -o bench_gemm
//        (omit -DHAMMER_WITH_CUTLASS and the -I to build without CUTLASS)
// Run:   ./bench_gemm --json results_gemm.json [--sizes 1024,2048,4096 | --shapes 1024x1024x1024,1x14336x4096] [--reps 20]
//        --shapes (Chapter 42) takes MxNxK triples and replaces --sizes; the correctness probe and the timing loop are unchanged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"

#ifdef HAMMER_WITH_CUTLASS
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/numeric_types.h"
#endif

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)

typedef std::function<bool(const float*, const float*, const float*, float*, int, int, int, cudaStream_t)> GemmFn;
struct System { std::string name, family, precision; double tol; GemmFn run; std::string unavailable; };

// Separate epilogue used by the cuBLAS baselines: C = relu(C + bias[col]). One block per row, 32-bit column index:
// no 64-bit remainder per element, so the unfused epilogue is bandwidth-bound and not an ALU-bound strawman.
__global__ void bias_relu_kernel(float* __restrict__ C, const float* __restrict__ bias, int N) {
    float* row = C + static_cast<size_t>(blockIdx.x) * N;
    for (int c = threadIdx.x; c < N; c += blockDim.x) row[c] = fmaxf(0.0f, row[c] + bias[c]);
}
static void launchEpilogue(float* C, const float* bias, int M, int N, cudaStream_t st) {
    bias_relu_kernel<<<static_cast<unsigned>(M), 256, 0, st>>>(C, bias, N);
}

// Reads a buffer twice the L2 size (evicts without dirtying L2) and then occupies the GPU for 300 us so the host
// finishes enqueueing the timed call while the GPU is busy; see 111_bench_cuda.cu for the reasoning.
__global__ void flush_read_kernel(const float4* p, long long n4, float* sink) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) { float4 v = p[i]; acc += v.x + v.y + v.z + v.w; }
    if (acc == 1.2345678e30f) *sink = acc;
}
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

// ---- cuBLAS ---------------------------------------------------------------------------------
static System makeCublas(cublasHandle_t h, bool tf32) {
    System s;
    s.name = tf32 ? "cublas_tf32+epilogue" : "cublas_sgemm+epilogue"; s.family = "cublas"; s.precision = tf32 ? "tf32" : "fp32"; s.tol = tf32 ? 1e-2 : 1e-4;
    s.run = [h, tf32](const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
        // Row-major C = A*B is column-major C^T = B^T * A^T: swap the operands and the M/N roles.
        cublasStatus_t r = tf32
            ? cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
                           CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT)
            : cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
        if (r != CUBLAS_STATUS_SUCCESS) return false;
        launchEpilogue(C, bias, M, N, st);
        return true;
    };
    return s;
}

// ---- cuBLASLt with a fused RELU_BIAS epilogue -------------------------------------------------
struct LtState {
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulHeuristicResult_t heur;
    void* workspace = nullptr;
    size_t wsBytes = 32u << 20;
    int M = 0, N = 0, K = 0;
    bool ok = false;
    const float* biasPtr = nullptr;
};
static System makeCublasLt(bool tf32, std::shared_ptr<LtState> st_) {
    System s;
    s.name = tf32 ? "cublaslt_tf32(fused)" : "cublaslt_fp32(fused)"; s.family = "cublaslt"; s.precision = tf32 ? "tf32" : "fp32"; s.tol = tf32 ? 1e-2 : 1e-4;
    s.run = [tf32, st_](const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {
        LtState& L = *st_;
        if (!L.ok || L.M != M || L.N != N || L.K != K || L.biasPtr != bias) {
            // (re)build descriptors for this problem
            if (!L.lt && cublasLtCreate(&L.lt) != CUBLAS_STATUS_SUCCESS) return false;
            if (L.op) cublasLtMatmulDescDestroy(L.op);
            if (L.la) cublasLtMatrixLayoutDestroy(L.la);
            if (L.lb) cublasLtMatrixLayoutDestroy(L.lb);
            if (L.lc) cublasLtMatrixLayoutDestroy(L.lc);
            if (!L.workspace && cudaMalloc(&L.workspace, L.wsBytes) != cudaSuccess) return false;
            if (cublasLtMatmulDescCreate(&L.op, tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
            cublasOperation_t nt = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_TRANSA, &nt, sizeof(nt));
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_TRANSB, &nt, sizeof(nt));
            cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_RELU_BIAS;
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
            // column-major view: C^T[N x M] = B^T[N x K] * A^T[K x M]
            cublasLtMatrixLayoutCreate(&L.la, CUDA_R_32F, N, K, N);
            cublasLtMatrixLayoutCreate(&L.lb, CUDA_R_32F, K, M, K);
            cublasLtMatrixLayoutCreate(&L.lc, CUDA_R_32F, N, M, N);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &L.wsBytes, sizeof(L.wsBytes));
            int found = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(L.lt, L.op, L.la, L.lb, L.lc, L.lc, pref, 1, &L.heur, &found);
            cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || found < 1) return false;
            L.M = M; L.N = N; L.K = K; L.biasPtr = bias; L.ok = true;
        }
        const float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(L.lt, L.op, &alpha, B, L.la, A, L.lb, &beta, C, L.lc, C, L.lc, &L.heur.algo, L.workspace, L.wsBytes, st) == CUBLAS_STATUS_SUCCESS;
    };
    return s;
}

#ifdef HAMMER_WITH_CUTLASS
// ---- CUTLASS 2.x ------------------------------------------------------------------------------
// The bias is delivered through the epilogue's C operand with leading dimension 0, so every row of
// the "source" matrix is the same bias vector: D = relu(1.0 * acc + 1.0 * bias[col]).
using CutlassReluScalar = cutlass::epilogue::thread::LinearCombinationRelu<float, 1, float, float>;   // SIMT epilogues must operate on scalars
using CutlassRelu = cutlass::epilogue::thread::LinearCombinationRelu<float, 128 / cutlass::sizeof_bits<float>::value, float, float>;
using CutlassSimt = cutlass::gemm::device::Gemm<float, cutlass::layout::RowMajor, float, cutlass::layout::RowMajor, float, cutlass::layout::RowMajor,
                                                float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
                                                cutlass::gemm::GemmShape<128, 128, 8>, cutlass::gemm::GemmShape<32, 64, 8>, cutlass::gemm::GemmShape<1, 1, 1>,
                                                CutlassReluScalar, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;
using CutlassTf32 = cutlass::gemm::device::Gemm<cutlass::tfloat32_t, cutlass::layout::RowMajor, cutlass::tfloat32_t, cutlass::layout::RowMajor,
                                                float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                                cutlass::gemm::GemmShape<128, 128, 16>, cutlass::gemm::GemmShape<64, 64, 16>, cutlass::gemm::GemmShape<16, 8, 8>,
                                                CutlassRelu, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

template <class G, class EA>
static System makeCutlass(const char* name, const char* precision, double tol) {
    System s; s.name = name; s.family = "cutlass"; s.precision = precision; s.tol = tol;
    s.run = [](const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {
        typename G::Arguments args({M, N, K}, {reinterpret_cast<const EA*>(A), K}, {reinterpret_cast<const EA*>(B), N},
                                   {bias, 0}, {C, N}, {1.0f, 1.0f});
        G gemm;
        if (gemm.can_implement(args) != cutlass::Status::kSuccess) return false;
        if (gemm.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return false;
        return gemm(st) == cutlass::Status::kSuccess;
    };
    return s;
}
#endif

static std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else o += c; }
    return o;
}

int main(int argc, char** argv) {
    struct ShapeMNK { int M, N, K; };
    std::vector<ShapeMNK> shapes = {{1024, 1024, 1024}, {2048, 2048, 2048}, {4096, 4096, 4096}};
    int reps = 20, warm = 3;
    std::string jsonPath = "results_gemm.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") { shapes.clear(); std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) { const int v = std::stoi(t); shapes.push_back({v, v, v}); } }
        else if (a == "--shapes") {
            shapes.clear(); std::stringstream ss(next()); std::string t;
            while (std::getline(ss, t, ',')) {
                int m = 0, n = 0, k = 0; char x1 = 0, x2 = 0; std::stringstream ts(t);
                if (!(ts >> m >> x1 >> n >> x2 >> k) || x1 != 'x' || x2 != 'x' || m <= 0 || n <= 0 || k <= 0 || !ts.eof()) { std::fprintf(stderr, "bad shape '%s' (expected MxNxK)\n", t.c_str()); return 2; }
                shapes.push_back({m, n, k});
            }
            if (shapes.empty()) { std::fprintf(stderr, "--shapes needs at least one MxNxK\n"); return 2; }
        }
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warm = std::stoi(next());
        else if (a == "--json") jsonPath = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    int dev = 0, rt = 0, drv = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaRuntimeGetVersion(&rt)); CK(cudaDriverGetVersion(&drv));
    std::printf("device: %s  cc %d.%d  SMs %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cublasHandle_t h; if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); return 3; }
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);

    size_t flushBytes = std::max<size_t>(static_cast<size_t>(prop.l2CacheSize) * 2, 64u << 20);
    float* flushBuf = nullptr; float* flushSink = nullptr;
    CK(cudaMalloc(&flushBuf, flushBytes)); CK(cudaMalloc(&flushSink, sizeof(float))); CK(cudaMemset(flushBuf, 0, flushBytes));
    const int flushGrid = prop.multiProcessorCount * 8;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    std::ostringstream js;
    js << "{\n  \"schema\": 1,\n  \"kind\": \"gemm\",\n  \"device\": {\"name\": \"" << jsonEscape(prop.name) << "\", \"cc\": \"" << prop.major << "." << prop.minor
       << "\", \"sms\": " << prop.multiProcessorCount << ", \"runtime\": " << rt << ", \"driver\": " << drv << "},\n"
       << "  \"settings\": {\"reps\": " << reps << ", \"warmup\": " << warm << ", \"l2_flush\": true},\n  \"results\": [\n";
    auto checkpoint = [&]() {
        const std::string tmp = jsonPath + ".tmp";
        { std::ofstream out(tmp); out << js.str() << "\n  ]\n}\n"; out.flush();
          if (!out) { std::fprintf(stderr, "cannot checkpoint %s\n", tmp.c_str()); std::exit(3); } }
        if (std::rename(tmp.c_str(), jsonPath.c_str()) != 0) { std::perror("checkpoint rename"); std::exit(3); }
    };
    checkpoint();
    bool firstRow = true; int failures = 0, timed = 0;

    for (const ShapeMNK& shp : shapes) {
        const int M = shp.M, N = shp.N, K = shp.K;
        const std::string label = (M == N && N == K) ? std::to_string(M) : std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        std::vector<float> hA = benchVector(static_cast<long long>(M) * K, 21), hB = benchVector(static_cast<long long>(K) * N, 22), hBias = benchVector(N, 23);
        float *dA, *dB, *dBias, *dC;
        CK(cudaMalloc(&dA, hA.size() * 4)); CK(cudaMalloc(&dB, hB.size() * 4)); CK(cudaMalloc(&dBias, hBias.size() * 4)); CK(cudaMalloc(&dC, static_cast<size_t>(M) * N * 4));
        CK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBias, hBias.data(), hBias.size() * 4, cudaMemcpyHostToDevice));

        // 512 sampled output positions, reference computed in double over the full K.
        std::vector<long long> pos; std::vector<double> ref;
        uint64_t rs = 99;
        for (int s = 0; s < 512; ++s) {
            rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
            long long idx = static_cast<long long>(rs % (static_cast<uint64_t>(M) * N));
            int r = static_cast<int>(idx / N), c = static_cast<int>(idx % N);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(hA[static_cast<size_t>(r) * K + k]) * hB[static_cast<size_t>(k) * N + c];
            acc += hBias[c];
            pos.push_back(idx); ref.push_back(acc > 0.0 ? acc : 0.0);
        }

        std::vector<System> systems;
        for (int ci = 0; ci < hammer_gemm_num_configs; ++ci) {
            const HammerGemmConfig& c = hammer_gemm_configs[ci];
            System s; s.name = std::string("hammer_") + c.name; s.family = "hammer"; s.precision = "fp32"; s.tol = 1e-4;
            auto launch = c.launch;
            s.run = [launch](const float* A, const float* B, const float* bias, float* C, int m, int n, int k, cudaStream_t st) { launch(A, B, bias, C, m, n, k, st); return true; };
            systems.push_back(s);
        }
        systems.push_back(makeCublas(h, false));
        systems.push_back(makeCublas(h, true));
        systems.push_back(makeCublasLt(false, std::make_shared<LtState>()));
        systems.push_back(makeCublasLt(true, std::make_shared<LtState>()));
#ifdef HAMMER_WITH_CUTLASS
        systems.push_back(makeCutlass<CutlassSimt, float>("cutlass_simt_fp32(fused)", "fp32", 1e-4));
        systems.push_back(makeCutlass<CutlassTf32, cutlass::tfloat32_t>("cutlass_tf32(fused)", "tf32", 1e-2));
#endif
        for (System& s : systems) {
            CK(cudaMemset(dC, 0xFF, static_cast<size_t>(M) * N * 4));   // NaN pattern: an unwritten element fails the check
            bool launched = s.run(dA, dB, dBias, dC, M, N, K, nullptr);
            cudaError_t le = cudaGetLastError(), se = cudaDeviceSynchronize();
            bool correct = false; double worst = -1.0; std::string note;
            if (!launched) note = "library or kernel reported failure to run";
            else if (le != cudaSuccess || se != cudaSuccess) note = std::string("CUDA error: ") + cudaGetErrorString(le != cudaSuccess ? le : se);
            else {
                std::vector<float> got(static_cast<size_t>(M) * N);
                CK(cudaMemcpy(got.data(), dC, got.size() * 4, cudaMemcpyDeviceToHost));
                correct = true; worst = 0.0;
                for (size_t q = 0; q < pos.size(); ++q) {
                    float g = got[static_cast<size_t>(pos[q])];
                    if (!std::isfinite(g)) { worst = INFINITY; break; }   // an unwritten (0xFF = NaN) element must fail
                    double rel = std::fabs(static_cast<double>(g) - ref[q]) / (1.0 + std::fabs(ref[q]));
                    if (rel > worst) worst = rel;
                }
                if (!(worst <= s.tol)) { correct = false; note = "sampled outputs differ from host reference"; }
            }
            std::vector<double> ms;
            if (correct) {
                for (int i = 0; i < warm; ++i) s.run(dA, dB, dBias, dC, M, N, K, nullptr);
                CK(cudaDeviceSynchronize());
                for (int r = 0; r < reps; ++r) {
                    flush_read_kernel<<<flushGrid, 256>>>(reinterpret_cast<const float4*>(flushBuf), static_cast<long long>(flushBytes / 16), flushSink);
                    spin_kernel<<<1, 1>>>(300000ull);
                    CK(cudaEventRecord(e0, nullptr));
                    s.run(dA, dB, dBias, dC, M, N, K, nullptr);
                    CK(cudaEventRecord(e1, nullptr)); CK(cudaEventSynchronize(e1));
                    float t = 0; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
                }
                CK(cudaGetLastError());
                std::sort(ms.begin(), ms.end());
                ++timed;
            } else ++failures;
            const double flops = 2.0 * M * N * K;
            if (!firstRow) js << ",\n";
            firstRow = false;
            js << "    {\"system\": \"" << s.name << "\", \"family\": \"" << s.family << "\", \"precision\": \"" << s.precision << "\", \"m\": " << M << ", \"n\": " << N
               << ", \"k\": " << K << ", \"correct\": " << (correct ? "true" : "false") << ", \"worst_rel_error\": " << JNum{worst} << ", \"tolerance\": " << s.tol;
            if (correct) {
                double med = ms[ms.size() / 2];
                js << ", \"median_ms\": " << med << ", \"min_ms\": " << ms.front() << ", \"p10_ms\": " << ms[ms.size() / 10] << ", \"p90_ms\": " << ms[(ms.size() * 9) / 10]
                   << ", \"reps\": " << ms.size() << ", \"gflops\": " << flops / (med * 1e-3) / 1e9;
                std::printf("%-14s %-26s %-4s ok    median %9.4f ms  %9.1f GFLOP/s\n", label.c_str(), s.name.c_str(), s.precision.c_str(), med, flops / (med * 1e-3) / 1e9);
            } else {
                js << ", \"note\": \"" << jsonEscape(note) << "\"";
                std::printf("%-14s %-26s %-4s FAIL  %s\n", label.c_str(), s.name.c_str(), s.precision.c_str(), note.c_str());
            }
            js << "}";
            checkpoint();
        }
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dBias)); CK(cudaFree(dC));
    }
    js << "\n  ]\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\n%d systems timed, %d failed; wrote %s\n", timed, failures, jsonPath.c_str());
    return failures ? 1 : 0;
}
