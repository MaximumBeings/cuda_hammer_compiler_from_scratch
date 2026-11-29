// Chapter 42: the GPU harness for the BF16 projection (stage 0).   125_bench_lt_projection.cu
//
// STATUS: the supplied version was compile-checked only. First-run failures must be classified: harness defects need a CPU-stub
// regression where possible; contrary library behavior is a finding, not permission to loosen a gate; the stop rule of Chapter 42 says that if the
// correctness or identity phase fails, nothing else runs.
//
// Systems:  direct_lt     a cuBLASLt call written out independently below (own handle, descriptors, heuristic query, workspace)
//           hammer_lt     hlt::Dispatcher<hlt::CublasLtBackend> from 120/121
//           incumbent     cast x to FP32, SGEMM v2 against PRE-CAST FP32 weights, cast y to BF16 (all of it inside the timed region)
// Phases (acceptance criteria of Chapter 42 in brackets):
//   correctness  every fixture of 122_bf16_reference.hpp through hammer_lt, and the registered shapes sampled              [A1, A8]
//   identity     bitwise equality of hammer_lt and direct_lt, algo records, library version, graph-captured kernel sequence [A2, A3]
//   latency      P1 (and D1, D2 for information): steady-clock latency to stream sync, paired ABBA, 3 batches                  [A4]
//   host         decode host-dispatch cost: paired group differences, bootstrap interval, null and positive controls         [A5]
//   incumbent    hammer_lt against the FP32 incumbent, casts included                                                           [A6]
//   capture      200 captured calls replay bitwise equal to eager; two streams sharing one plan                                [A7]
//
//   nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated 125_bench_lt_projection.cu -lcublasLt -o bench_lt_projection
//   ./bench_lt_projection --json results_lt.json [--phases correctness,identity,latency,host,incumbent,capture] [--cpu 3] [--reps 200]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <sched.h>
#include <dlfcn.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cublasLt.h>

#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"
#include "120_lt_gemm_core.hpp"
#include "121_lt_gemm_cublaslt.cuh"
#include "122_bf16_reference.hpp"
#include "lt_shapes.hpp"

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)
using Clock = std::chrono::steady_clock;
static double nowUs() { return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count(); }

// Optional identity-only NVTX labels for correlating each arm with CUPTI kernel records.
// Enable only in a profiler process: HAMMER_PROFILE_RANGES=1; no credentials are needed in that environment.
struct IdentityRanges {
    void* library = nullptr;
    using Push = int (*)(const char*); using Pop = int (*)();
    Push push = nullptr; Pop pop = nullptr;
    IdentityRanges() {
        if (!std::getenv("HAMMER_PROFILE_RANGES")) return;
        library = dlopen("libnvToolsExt.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!library) { std::fprintf(stderr, "identity profiling requested but NVTX library is unavailable\n"); std::exit(3); }
        push = reinterpret_cast<Push>(dlsym(library, "nvtxRangePushA")); pop = reinterpret_cast<Pop>(dlsym(library, "nvtxRangePop"));
        if (!push || !pop) { std::fprintf(stderr, "identity profiling requires NVTX range symbols\n"); std::exit(3); }
    }
    ~IdentityRanges() { if (library) dlclose(library); }
    void begin(const std::string& name) { if (push) push(name.c_str()); }
    void end() { if (pop) pop(); }
};

// cuBLASLt may capture driver-loaded kernels that the runtime cannot translate to a host function.
// Query their CUfunction with the driver API; compare the same function identity and full launch geometry.
static CUDA_KERNEL_NODE_PARAMS driverKernelParams(cudaGraphNode_t node) {
    using Query = CUresult (CUDAAPI *)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
    static void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    static Query query = driver ? reinterpret_cast<Query>(dlsym(driver, "cuGraphKernelNodeGetParams")) : nullptr;
    if (!query) { std::fprintf(stderr, "driver graph-query API is unavailable\n"); std::exit(3); }
    CUDA_KERNEL_NODE_PARAMS params{};
    const CUresult status = query(reinterpret_cast<CUgraphNode>(node), &params);
    if (status != CUDA_SUCCESS) { std::fprintf(stderr, "cuGraphKernelNodeGetParams failed: %d\n", static_cast<int>(status)); std::exit(3); }
    return params;
}

// ------------------------------------------------------------------------------------------------------------------------------
// The direct baseline. Deliberately NOT built on hlt::build_lt_plan: its own alignment arithmetic, its own descriptors, its own
// heuristic call. It sets the same preference attributes (workspace 32 MiB, true alignments, reduction mask NONE | COMPUTE_TYPE),
// so a difference between the arms can come from the dispatcher, never from a different search.
// ------------------------------------------------------------------------------------------------------------------------------
using AlgoRecord = std::array<uint32_t, 8>;   // id, tile, stages, splitk, reduction, swizzle, custom, workspace bytes
static AlgoRecord algoRecord(const cublasLtMatmulAlgo_t& a, size_t workspace) {
    AlgoRecord r{};
    const cublasLtMatmulAlgoConfigAttributes_t attrs[7] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    for (int i = 0; i < 7; ++i) {
        uint32_t v = 0xFFFFFFFFu; size_t written = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&a, attrs[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS) v = 0xFFFFFFFFu;
        r[static_cast<size_t>(i)] = v;
    }
    r[7] = static_cast<uint32_t>(workspace);
    return r;
}
static std::string recordStr(const AlgoRecord& r) {
    std::ostringstream o; o << "{\"id\": " << r[0] << ", \"tile\": " << r[1] << ", \"stages\": " << r[2] << ", \"splitk\": " << r[3] << ", \"reduction\": " << r[4]
                            << ", \"swizzle\": " << r[5] << ", \"custom\": " << r[6] << ", \"workspace_bytes\": " << r[7] << "}";
    return o.str();
}

struct DirectLt {
    ~DirectLt() { destroy(); }
    DirectLt() = default;
    DirectLt(const DirectLt&) = delete;
    DirectLt& operator=(const DirectLt&) = delete;
    cublasLtHandle_t h = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    void* ws = nullptr; size_t wsBytes = 0;
    int M = 0, N = 0, K = 0;
    AlgoRecord rec{};
    static int align(const void* p, size_t strideBytes) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p) | strideBytes; int a = 256;
        while (a > 1 && v % static_cast<uintptr_t>(a)) a /= 2;
        return a;
    }
    bool init(int M_, int N_, int K_, const void* x, const void* w, const void* y, size_t wsBytes_) {
        M = M_; N = N_; K = K_; wsBytes = wsBytes_;
        if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)) != CUBLAS_STATUS_SUCCESS) return false;
        // y^T[N,M] = W[N,K] x^T[K,M]  in column-major terms:  A = W stored [K x N] with ld K (transposed), B = x stored [K x M] with ld K, D = y stored [N x M] with ld N.
        if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
        cublasLtMatmulPreference_t pref = nullptr; if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
        bool prefOk = true;
        uint64_t wsb = wsBytes; prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)) == CUBLAS_STATUS_SUCCESS;
        uint32_t aw = static_cast<uint32_t>(align(w, static_cast<size_t>(K) * 2)), ax = static_cast<uint32_t>(align(x, static_cast<size_t>(K) * 2)), ay = static_cast<uint32_t>(align(y, static_cast<size_t>(N) * 2));
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aw, sizeof(aw)) == CUBLAS_STATUS_SUCCESS;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &ax, sizeof(ax)) == CUBLAS_STATUS_SUCCESS;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &ay, sizeof(ay)) == CUBLAS_STATUS_SUCCESS;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &ay, sizeof(ay)) == CUBLAS_STATUS_SUCCESS;
        uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulHeuristicResult_t res{}; int found = 0;
        cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(h, op, la, lb, lc, lc, pref, 1, &res, &found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (!prefOk || s != CUBLAS_STATUS_SUCCESS || found < 1 || res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > wsBytes) return false;
        algo = res.algo; rec = algoRecord(algo, res.workspaceSize);
        return cudaMalloc(&ws, wsBytes) == cudaSuccess;
    }
    int run(const void* x, const void* w, void* y, cudaStream_t st) const {
        const float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(h, op, &alpha, w, la, x, lb, &beta, y, lc, y, lc, &algo, ws, wsBytes, st) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
    }
    void destroy() {
        if (ws) cudaFree(ws);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (op) cublasLtMatmulDescDestroy(op);
        if (h) cublasLtDestroy(h);
        ws = nullptr; la = lb = lc = nullptr; op = nullptr; h = nullptr;
    }
};

// ------------------------------------------------------------------------------------------------------------------------------
// The FP32 incumbent: what Hammer does today for a BF16 model.
// NOTE (a documented limitation): the generated SGEMM kernel always applies its fused epilogue relu(A*B + bias). Here bias = 0, so the
// incumbent computes relu(y), and its error is checked against relu(reference). Its TIMING is the point of A6; its error is reported.
// ------------------------------------------------------------------------------------------------------------------------------
__global__ void k_bf16_to_f32(const uint16_t* __restrict__ in, float* __restrict__ out, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x)
        out[i] = __uint_as_float(static_cast<unsigned>(in[i]) << 16);
}
__global__ void k_transpose_bf16_to_f32(const uint16_t* __restrict__ W, float* __restrict__ Wt, int N, int K) {   // W[N,K] -> Wt[K,N]
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < static_cast<long long>(N) * K; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long n = i / K, k = i % K;
        Wt[k * N + n] = __uint_as_float(static_cast<unsigned>(W[i]) << 16);
    }
}
__global__ void k_f32_to_bf16_rne(const float* __restrict__ in, uint16_t* __restrict__ out, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        unsigned u = __float_as_uint(in[i]);
        if ((u & 0x7F800000u) == 0x7F800000u) { out[i] = static_cast<uint16_t>((u >> 16) | ((u & 0x7FFFFFu) ? 0x40u : 0u)); continue; }
        u += 0x7FFFu + ((u >> 16) & 1u);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Statistics
// ------------------------------------------------------------------------------------------------------------------------------
static double pct(std::vector<double> v, double p) { if (v.empty()) return NAN; std::sort(v.begin(), v.end()); size_t i = static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5); return v[i]; }
static double median(const std::vector<double>& v) { return pct(v, 0.5); }
struct CI { double med, lo, hi; };
static CI bootstrapMedian(const std::vector<double>& v, int resamples = 2000) {
    CI c{median(v), NAN, NAN};
    if (v.size() < 8) return c;
    uint64_t s = 0x9E3779B97F4A7C15ull; std::vector<double> meds; meds.reserve(static_cast<size_t>(resamples)); std::vector<double> tmp(v.size());
    for (int r = 0; r < resamples; ++r) {
        for (size_t i = 0; i < v.size(); ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; tmp[i] = v[static_cast<size_t>(s % v.size())]; }
        meds.push_back(median(tmp));
    }
    c.lo = pct(meds, 0.025); c.hi = pct(meds, 0.975);
    return c;
}
static std::string jnum(double v) { if (!std::isfinite(v)) return "null"; std::ostringstream o; o.precision(9); o << v; return o.str(); }

// ------------------------------------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------------------------------------
struct Device {
    std::vector<void*> W;          // kWeightBuffers copies of the BF16 weights [N,K]
    void* x = nullptr; void* y[2] = {nullptr, nullptr};
};
static bool sampledCheck(int M, int N, int K, const std::vector<uint16_t>& hx, const std::vector<uint16_t>& hw, const std::vector<uint16_t>& got, bool relu, std::string& note) {
    for (uint16_t value : got) {
        if (!std::isfinite(bf16ref::to_float(value))) { note = "non-finite value in the registered-shape output"; return false; }
    }
    std::vector<std::pair<int, int>> pos;
    uint64_t s = 99;
    for (int i = 0; i < 512; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; const uint64_t idx = s % (static_cast<uint64_t>(M) * N); pos.push_back({static_cast<int>(idx / N), static_cast<int>(idx % N)}); }
    for (int n = 0; n < N; ++n) { pos.push_back({0, n}); pos.push_back({M - 1, n}); }
    int bad = 0;
    for (auto& p : pos) {
        long double acc = 0, S = 0;
        for (int k = 0; k < K; ++k) {
            const long double t = static_cast<long double>(bf16ref::to_float(hx[static_cast<size_t>(p.first) * K + k])) * bf16ref::to_float(hw[static_cast<size_t>(p.second) * K + k]);
            acc += t; S += t < 0 ? -t : t;
        }
        double ref = static_cast<double>(acc); if (relu && ref < 0) ref = 0;
        const uint16_t o = got[static_cast<size_t>(p.first) * N + p.second];
        const double allowed = bf16ref::ulp(ref) + bf16ref::gamma(K) * static_cast<double>(S);
        const double err = std::fabs(static_cast<double>(bf16ref::to_float(o)) - ref);
        if (!(err <= allowed)) { if (bad == 0) note = "element (" + std::to_string(p.first) + "," + std::to_string(p.second) + ") out=" + std::to_string(bf16ref::to_float(o)) + " ref=" + std::to_string(ref); ++bad; }
    }
    return bad == 0;
}

// ------------------------------------------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string jsonPath = "results_lt.json", phases = "correctness,identity,latency,host,incumbent,capture";
    int reps = 200, cpu = -1, hostGroups = 600;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--json") jsonPath = next(); else if (a == "--phases") phases = next(); else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--cpu") cpu = std::stoi(next()); else if (a == "--host-groups") hostGroups = std::stoi(next());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (reps < 1 || hostGroups < 8 || cpu >= CPU_SETSIZE) { std::fprintf(stderr, "invalid reps, host groups or CPU index\n"); return 2; }
    auto want = [&](const char* p) { return ("," + phases + ",").find(std::string(",") + p + ",") != std::string::npos; };
    if ((want("latency") || want("host") || want("incumbent")) && cpu < 0) { std::fprintf(stderr, "timed phases require --cpu with a permitted core\n"); return 2; }
    if (cpu >= 0) { cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set); if (sched_setaffinity(0, sizeof(set), &set) != 0) { std::perror("sched_setaffinity"); return 2; } }

    cudaDeviceProp prop; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&prop, dev));
    int rt = 0, drv = 0; CK(cudaRuntimeGetVersion(&rt)); CK(cudaDriverGetVersion(&drv));
    const size_t ltVersion = cublasLtGetVersion();
    std::printf("device: %s  cc %d.%d  SMs %d  cuBLASLt %zu  pinned cpu %d (running on %d)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, ltVersion, cpu, sched_getcpu());

    std::ostringstream js;
    js << "{\n  \"schema\": 1,\n  \"kind\": \"lt_projection\",\n  \"device\": {\"name\": \"" << prop.name << "\", \"cc\": \"" << prop.major << "." << prop.minor << "\", \"sms\": " << prop.multiProcessorCount
       << ", \"runtime\": " << rt << ", \"driver\": " << drv << ", \"cublaslt_version\": " << ltVersion << "},\n  \"settings\": {\"reps\": " << reps << ", \"host_groups\": " << hostGroups << ", \"workspace_bytes\": " << ltshapes::kWorkspaceBytes << ", \"pinned_cpu\": " << cpu << "},\n";
    bool anyFail = false;
    std::set<hlt::Key> keys;                        // every distinct key the harness asked the dispatcher for (A3)
    auto section = [&](const std::string& name, const std::string& body) { js << "  \"" << name << "\": " << body << ",\n";
        const std::string tmp = jsonPath + ".tmp"; { std::ofstream out(tmp); out << js.str() << "  \"complete\": false\n}\n"; } std::rename(tmp.c_str(), jsonPath.c_str()); };

    hlt::CublasLtBackend be; if (!be.ok()) { std::fprintf(stderr, "cublasLtCreate failed\n"); return 3; }
    hlt::Dispatcher<hlt::CublasLtBackend> disp(be);
    auto hcall = [&](const hlt::GemmDesc& g, const void* x, const void* w, void* y, cudaStream_t st) {
        const bool first = keys.insert(hlt::make_key(g, hlt::alignments_of(g, x, w, y))).second;
        const double t0 = first ? nowUs() : 0.0;
        const auto status = disp.gemm(g, x, w, y, st);
        if (first) std::printf("first dispatch M=%d N=%d K=%d: %.3f us (plan/workspace/submission; excludes completion)\n", g.M, g.N, g.K, nowUs() - t0);
        return status;
    };

    // ---------------- host data (one fixture: P1 uses all rows, D1 and D2 the first row(s)) ----------------
    using namespace ltshapes;
    std::printf("generating host data ...\n");
    bf16ref::Fixture big = bf16ref::random_fixture(M_PREFILL, N, K, 4242, "registered shapes");
    Device d;
    for (int i = 0; i < kWeightBuffers; ++i) { void* p = nullptr; CK(cudaMalloc(&p, static_cast<size_t>(N) * K * 2)); CK(cudaMemcpy(p, big.w.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice)); d.W.push_back(p); }
    CK(cudaMalloc(&d.x, static_cast<size_t>(M_PREFILL) * K * 2)); CK(cudaMemcpy(d.x, big.x.data(), static_cast<size_t>(M_PREFILL) * K * 2, cudaMemcpyHostToDevice));
    for (int i = 0; i < 2; ++i) CK(cudaMalloc(&d.y[i], static_cast<size_t>(M_PREFILL) * N * 2));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    struct Reg { const char* name; int M; } regs[3] = {{"P1", M_PREFILL}, {"D1", M_DECODE1}, {"D2", M_DECODE16}};
    auto descFor = [&](int M) { hlt::GemmDesc g = hlt::GemmDesc::packed(M, N, K); g.workspace_bytes = kWorkspaceBytes; return g; };
    auto nanFill = [&](void* y, size_t elems) { CK(cudaMemset(y, 0xFF, elems * 2)); };
    auto readY = [&](void* y, size_t elems) { std::vector<uint16_t> o(elems); CK(cudaMemcpy(o.data(), y, elems * 2, cudaMemcpyDeviceToHost)); return o; };

    // ================= correctness (A1, A8) =================
    if (want("correctness")) {
        std::ostringstream rows; rows << "[";
        bool first = true; int served = 0, refused = 0, wrongSilent = 0, failed = 0;
        for (const bf16ref::Fixture& f : bf16ref::all_fixtures()) {
            for (int off = 0; off < 2; ++off) {   // off = 0: 256-byte aligned views; off = 1: every base moved by 2 bytes (a deliberately misaligned view)
                const size_t xb = f.x.size() * 2 + 512, wb = f.w.size() * 2 + 512, yb = static_cast<size_t>(f.M) * f.N * 2 + 512;
                void *dx, *dw, *dy; CK(cudaMalloc(&dx, xb)); CK(cudaMalloc(&dw, wb)); CK(cudaMalloc(&dy, yb));
                char* px = static_cast<char*>(dx) + off * 2; char* pw = static_cast<char*>(dw) + off * 2; char* py = static_cast<char*>(dy) + off * 2;
                CK(cudaMemcpy(px, f.x.data(), f.x.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pw, f.w.data(), f.w.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemset(dy, 0xFF, yb));
                hlt::Status stt = hcall(hlt::GemmDesc::packed(f.M, f.N, f.K), px, pw, py, st);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> out(static_cast<size_t>(f.M) * f.N); CK(cudaMemcpy(out.data(), py, out.size() * 2, cudaMemcpyDeviceToHost));
                bool ok; std::string why;
                if (stt == hlt::Status::OK) {
                    ++served; bf16ref::Reference R = bf16ref::reference(f.M, f.N, f.K, f.x, f.w);
                    bf16ref::CheckResult c = bf16ref::check(f.M, f.N, f.K, out, R, f.exact); ok = c.ok; why = c.first;
                } else {
                    bool untouched = true; for (uint16_t v : out) if (v != 0xFFFFu) untouched = false;
                    ok = hlt::honest_refusal(stt, untouched);
                    if (stt == hlt::Status::UNSUPPORTED) ++refused;
                    if (!untouched) { ++wrongSilent; why = "status was not OK but the output buffer was written"; }
                    else if (stt == hlt::Status::ERROR) why = "backend returned ERROR; this is not an unsupported-shape pass";
                }
                if (!ok) { ++failed; anyFail = true; }
                if (!first) rows << ","; first = false;
                rows << "\n    {\"fixture\": \"" << f.name << "\", \"misaligned\": " << (off ? "true" : "false") << ", \"status\": \"" << (stt == hlt::Status::OK ? "OK" : stt == hlt::Status::UNSUPPORTED ? "UNSUPPORTED" : "ERROR")
                     << "\", \"correct\": " << (ok ? "true" : "false") << ", \"note\": \"" << why << "\"}";
                std::printf("fixture %-34s %s  %-11s %s\n", f.name.c_str(), off ? "misaligned" : "aligned   ", stt == hlt::Status::OK ? "OK" : "UNSUPPORTED", ok ? "PASS" : ("FAIL " + why).c_str());
                CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dy));
            }
        }
        rows << "\n  ]";
        for (const Reg& r : regs) {
            hlt::GemmDesc g = descFor(r.M);
            nanFill(d.y[0], static_cast<size_t>(r.M) * N);
            hlt::Status stt = hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));
            std::string note; bool ok = (stt == hlt::Status::OK);
            if (ok) { std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K); ok = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[0], static_cast<size_t>(r.M) * N), false, note); }
            else note = "dispatcher did not serve the registered shape";
            std::printf("shape %s (M=%d): %s %s\n", r.name, r.M, ok ? "PASS" : "FAIL", note.c_str());
            if (!ok) anyFail = true;
        }
        section("correctness", std::string("{\"fixtures_served\": ") + std::to_string(served) + ", \"fixtures_refused\": " + std::to_string(refused) + ", \"silent_wrong_outputs\": " + std::to_string(wrongSilent) + ", \"failed\": " + std::to_string(failed) + ", \"rows\": " + rows.str() + "}");
    }

    IdentityRanges identityRanges;
    // ================= identity (A2, A3) =================
    std::vector<std::shared_ptr<DirectLt>> directs(3);
    for (int ri = 0; ri < 3; ++ri) { directs[static_cast<size_t>(ri)] = std::make_shared<DirectLt>(); if (!directs[static_cast<size_t>(ri)]->init(regs[ri].M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) { std::fprintf(stderr, "direct plan failed for %s\n", regs[ri].name); return 3; } }
    if (want("identity")) {
        std::ostringstream rows; rows << "[";
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
            nanFill(d.y[0], ye); nanFill(d.y[1], ye);
            identityRanges.begin(std::string("identity/") + r.name + "/hammer");
            hlt::Status hs = hcall(g, d.x, d.W[0], d.y[0], st);
            identityRanges.end();
            identityRanges.begin(std::string("identity/") + r.name + "/direct");
            const int ds = directs[static_cast<size_t>(ri)]->run(d.x, d.W[0], d.y[1], st);
            identityRanges.end();
            CK(cudaStreamSynchronize(st));
            const bool bitwise = (hs == hlt::Status::OK && ds == 0) && readY(d.y[0], ye) == readY(d.y[1], ye);
            auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
            AlgoRecord hrec = plan ? algoRecord(plan->algo, plan->workspaceNeeded) : AlgoRecord{};
            const bool sameAlgo = plan && hrec == directs[static_cast<size_t>(ri)]->rec;
            // kernel sequence of ONE call in each arm, from a stream capture (same count, grids and blocks required)
            auto captureKernels = [&](const std::function<void()>& call) {
                std::vector<std::array<uintptr_t, 9>> ks; cudaGraph_t gr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); call(); CK(cudaStreamEndCapture(st, &gr));
                size_t n = 0; CK(cudaGraphGetNodes(gr, nullptr, &n)); std::vector<cudaGraphNode_t> nodes(n); CK(cudaGraphGetNodes(gr, nodes.data(), &n));
                std::vector<cudaGraphNode_t> ordered;
                while (ordered.size() < nodes.size()) {
                    bool advanced = false;
                    for (cudaGraphNode_t nd : nodes) {
                        if (std::find(ordered.begin(), ordered.end(), nd) != ordered.end()) continue;
                        size_t count = 0; CK(cudaGraphNodeGetDependencies(nd, nullptr, &count));
                        std::vector<cudaGraphNode_t> deps(count); CK(cudaGraphNodeGetDependencies(nd, deps.data(), &count));
                        if (std::all_of(deps.begin(), deps.end(), [&](cudaGraphNode_t dep) { return std::find(ordered.begin(), ordered.end(), dep) != ordered.end(); })) {
                            ordered.push_back(nd); advanced = true;
                        }
                    }
                    if (!advanced) { std::fprintf(stderr, "cannot order captured graph dependencies\n"); std::exit(3); }
                }
                for (cudaGraphNode_t nd : ordered) { cudaGraphNodeType t; CK(cudaGraphNodeGetType(nd, &t)); if (t != cudaGraphNodeTypeKernel) {
                        std::array<uintptr_t, 9> sig{0xFFFFu, static_cast<unsigned>(t), 0, 0, 0, 0, 0, 0, 0};
                        if (t == cudaGraphNodeTypeMemset) {
                            cudaMemsetParams mp{}; CK(cudaGraphMemsetNodeGetParams(nd, &mp));
                            sig = {0xFFFFu, static_cast<unsigned>(t), mp.elementSize, mp.width, mp.height, mp.pitch, mp.value, 0, 0};
                        }
                        ks.push_back(sig); continue;
                    }
                    const CUDA_KERNEL_NODE_PARAMS kp = driverKernelParams(nd); ks.push_back({0u, reinterpret_cast<uintptr_t>(kp.func), kp.gridDimX, kp.gridDimY, kp.gridDimZ, kp.blockDimX, kp.blockDimY, kp.blockDimZ, kp.sharedMemBytes}); }
                CK(cudaGraphDestroy(gr)); return ks; };
            const auto kh = captureKernels([&] { hcall(g, d.x, d.W[0], d.y[0], st); });
            const auto kd = captureKernels([&] { directs[static_cast<size_t>(ri)]->run(d.x, d.W[0], d.y[1], st); });
            const size_t kernelH = std::count_if(kh.begin(), kh.end(), [](const auto& sig) { return sig[0] == 0; });
            const size_t kernelD = std::count_if(kd.begin(), kd.end(), [](const auto& sig) { return sig[0] == 0; });
            const bool sameSeq = kh == kd;
            const bool ok = bitwise && sameAlgo && sameSeq; if (!ok) anyFail = true;
            if (ri) rows << ","; rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"bitwise_equal\": " << (bitwise ? "true" : "false") << ", \"algo_equal\": " << (sameAlgo ? "true" : "false")
                << ", \"kernel_sequence_equal\": " << (sameSeq ? "true" : "false") << ", \"kernels_hammer\": " << kernelH << ", \"kernels_direct\": " << kernelD << ", \"graph_nodes_hammer\": " << kh.size() << ", \"graph_nodes_direct\": " << kd.size()
                << ", \"algo_hammer\": " << recordStr(hrec) << ", \"algo_direct\": " << recordStr(directs[static_cast<size_t>(ri)]->rec) << "}";
            std::printf("identity %s: bitwise %s, algo %s, kernel sequence %s (%zu vs %zu kernel nodes)\n", r.name, bitwise ? "equal" : "DIFFERENT", sameAlgo ? "equal" : "DIFFERENT", sameSeq ? "equal" : "DIFFERENT", kernelH, kernelD);
        }
        rows << "\n  ]";
        const hlt::Stats ss = disp.stats();
        const bool a3 = ss.plans_created == static_cast<long long>(keys.size());
        if (!a3) anyFail = true;
        section("identity", std::string("{\"cublaslt_version\": ") + std::to_string(ltVersion) + ", \"plans_created\": " + std::to_string(ss.plans_created) + ", \"distinct_keys_requested\": " + std::to_string(keys.size()) + ", \"a3_plans_equal_keys\": " + (a3 ? "true" : "false") + ", \"rows\": " + rows.str() + "}");
    }
    if (anyFail) {
        std::printf("\nSTOP RULE: correctness or identity failed; no timing phase runs.\n");
        std::ofstream(jsonPath) << js.str() << "  \"stopped\": true,\n  \"complete\": false\n}\n";
        return 1;
    }

    // Verify algorithm identity in the process that will actually time the calls, not just in a previous process.
    if (want("latency") || want("host") || want("incumbent")) {
        std::ostringstream rows; rows << "[";
        bool equal = true;
        for (int ri = 0; ri < 3; ++ri) {
            auto g = descFor(regs[ri].M);
            const auto status = hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));
            auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
            const auto record = plan ? algoRecord(plan->algo, plan->workspaceNeeded) : AlgoRecord{};
            const bool same = status == hlt::Status::OK && plan && record == directs[static_cast<size_t>(ri)]->rec;
            equal = equal && same;
            if (ri) rows << ",";
            rows << "{\"shape\": \"" << regs[ri].name << "\", \"algo_equal\": " << (same ? "true" : "false")
                 << ", \"algo_hammer\": " << recordStr(record) << ", \"algo_direct\": " << recordStr(directs[static_cast<size_t>(ri)]->rec) << "}";
        }
        rows << "]"; section("timing_identity", rows.str());
        if (!equal) {
            std::ofstream(jsonPath) << js.str() << "  \"stopped\": true, \"complete\": false\n}\n";
            std::fprintf(stderr, "STOP RULE: algorithm identity failed in timing process\n"); return 1;
        }
    }

    // ================= latency (A4) =================
    auto timedCall = [&](const std::function<void()>& call) { const double t0 = nowUs(); call(); CK(cudaStreamSynchronize(st)); return nowUs() - t0; };
    if (want("latency")) {
        std::ostringstream rows; rows << "[";
        bool firstRow = true;
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M);
            for (int w = 0; w < 20; ++w) { hcall(g, d.x, d.W[static_cast<size_t>(w % kWeightBuffers)], d.y[0], st); directs[static_cast<size_t>(ri)]->run(d.x, d.W[static_cast<size_t>(w % kWeightBuffers)], d.y[1], st); }
            CK(cudaStreamSynchronize(st));
            const long long createdBefore = disp.stats().plans_created;
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> th, td;
                for (int rep = 0; rep < reps; ++rep) {
                    void* w0 = d.W[static_cast<size_t>((2 * rep) % kWeightBuffers)]; void* w1 = d.W[static_cast<size_t>((2 * rep + 1) % kWeightBuffers)];
                    auto H = [&](void* w) { return timedCall([&] { if (disp.gemm(g, d.x, w, d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "timed dispatcher call failed\n"); std::exit(3); } }); };
                    auto D = [&](void* w) { return timedCall([&] { directs[static_cast<size_t>(ri)]->run(d.x, w, d.y[1], st); }); };
                    // ABBA with both arms seeing the same weight-buffer sequence (w0 then w1)
                    td.push_back(D(w0)); th.push_back(H(w0)); th.push_back(H(w1)); td.push_back(D(w1));
                }
                const double mh = median(th), md = median(td);
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"batch\": " << batch << ", \"mode\": \"warm\", \"hammer_median_us\": " << jnum(mh) << ", \"direct_median_us\": " << jnum(md) << ", \"ratio\": " << jnum(mh / md)
                     << ", \"hammer_p10_us\": " << jnum(pct(th, 0.1)) << ", \"hammer_p90_us\": " << jnum(pct(th, 0.9)) << ", \"direct_p10_us\": " << jnum(pct(td, 0.1)) << ", \"direct_p90_us\": " << jnum(pct(td, 0.9)) << ", \"samples_per_arm\": " << th.size() << "}";
                std::printf("latency %s batch %d: hammer %.2f us, direct %.2f us, ratio %.4f\n", r.name, batch, mh, md, mh / md);
            }
            if (disp.stats().plans_created != createdBefore) { anyFail = true; std::printf("A3 VIOLATION: a plan was created inside a timed region for %s\n", r.name); }
        }
        rows << "\n  ]";
        section("latency", rows.str());
    }

    // ================= host dispatch overhead (A5) =================
    if (want("host")) {
        std::ostringstream rows; rows << "[";
        bool firstRow = true;
        DirectLt second; hlt::GemmDesc g1 = descFor(M_DECODE1);
        if (!second.init(M_DECODE1, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) { std::fprintf(stderr, "second direct plan failed\n"); return 3; }
        // calibrate the spin so that "spin(ns)" costs ns of wall time including the clock reads
        auto spinNs = [](double ns) { const double t0 = nowUs() * 1000.0; while (nowUs() * 1000.0 - t0 < ns) {} };
        struct Arm { const char* name; std::function<void(int)> call; };
        for (int ri = 1; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const DirectLt& dl = *directs[static_cast<size_t>(ri)];
            if (hcall(g, d.x, d.W[0], d.y[0], st) != hlt::Status::OK) return 3;
            const long long plansBeforeHost = disp.stats().plans_created;
            DirectLt dl2; dl2.init(r.M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes);
            auto callDirect = [&](int i) { dl.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callDirect2 = [&](int i) { dl2.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callHammer = [&](int i) { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "host dispatcher call failed\n"); std::exit(3); } };
            auto callHammerSpin = [&](double ns) { return [&, ns](int i) { callHammer(i); spinNs(ns); }; };
            struct Cmp { const char* label; std::function<void(int)> B; };
            std::vector<Cmp> cmps = {{"hammer_vs_direct", callHammer}, {"null_direct2_vs_direct", callDirect2}, {"positive_hammer_plus_500ns", callHammerSpin(500.0)}, {"positive_hammer_plus_1000ns", callHammerSpin(1000.0)}};
            for (int i = 0; i < 2000; ++i) { callDirect(i); callHammer(i); } CK(cudaStreamSynchronize(st));   // warm-up
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> med(cmps.size(), NAN); std::vector<CI> ci(cmps.size()); std::vector<int> voided(cmps.size(), 0), used(cmps.size(), 0);
                for (size_t c = 0; c < cmps.size(); ++c) {
                    std::vector<double> diffs;
                    for (int grp = 0; grp < hostGroups; ++grp) {
                        // one group = 64 enqueues of one arm; returns the mean host time per call (us) and whether the group saw launch-queue backpressure
                        auto group = [&](const std::function<void(int)>& call, bool& bp) {
                            double t[65]; t[0] = nowUs(); for (int i = 0; i < 64; ++i) { call(i); t[i + 1] = nowUs(); }
                            double head = 0, tail = 0; for (int i = 0; i < 16; ++i) { head += t[i + 1] - t[i]; tail += t[64 - i] - t[63 - i]; }
                            bp = tail > 1.2 * head; const double mean = (t[64] - t[0]) / 64.0; CK(cudaStreamSynchronize(st)); return mean; };
                        bool b1, b2, b3, b4;
                        const double a1 = group(callDirect, b1), x1 = group(cmps[c].B, b2), x2 = group(cmps[c].B, b3), a2 = group(callDirect, b4);   // ABBA
                        if (b1 || b2 || b3 || b4) { ++voided[c]; continue; }
                        diffs.push_back((x1 + x2) / 2.0 - (a1 + a2) / 2.0); ++used[c];
                    }
                    ci[c] = bootstrapMedian(diffs); med[c] = ci[c].med;
                }
                // validity of the method, then the verdict inputs
                const bool nullOk = ci[1].lo <= 0.0 && ci[1].hi >= 0.0;
                const bool pos05 = std::fabs((med[2] - med[0]) - 0.5) <= 0.15, pos10 = std::fabs((med[3] - med[0]) - 1.0) <= 0.15;
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"method_valid\": " << ((nullOk && pos05 && pos10) ? "true" : "false") << ", \"null_interval_contains_zero\": " << (nullOk ? "true" : "false")
                     << ", \"positive_0.5us_recovered\": " << (pos05 ? "true" : "false") << ", \"positive_1.0us_recovered\": " << (pos10 ? "true" : "false") << ", \"comparisons\": [";
                for (size_t c = 0; c < cmps.size(); ++c)
                    rows << (c ? ", " : "") << "{\"label\": \"" << cmps[c].label << "\", \"median_diff_us\": " << jnum(ci[c].med) << ", \"ci95_lo_us\": " << jnum(ci[c].lo) << ", \"ci95_hi_us\": " << jnum(ci[c].hi) << ", \"groups_used\": " << used[c] << ", \"groups_void\": " << voided[c] << "}";
                rows << "]}";
                std::printf("host %s batch %d: hammer-direct median %.3f us [%.3f, %.3f]; null [%.3f, %.3f]; controls %s/%s; void groups %d\n", r.name, batch, ci[0].med, ci[0].lo, ci[0].hi, ci[1].lo, ci[1].hi, pos05 ? "0.5ok" : "0.5MISS", pos10 ? "1.0ok" : "1.0MISS", voided[0]);
            }
            if (disp.stats().plans_created != plansBeforeHost) { anyFail = true; std::fprintf(stderr, "A3 VIOLATION: plan creation in host timing\n"); }
            dl2.destroy();
        }
        second.destroy();
        rows << "\n  ]";
        section("host", rows.str());
    }

    // ================= incumbent (A6) =================
    if (want("incumbent")) {
        std::ostringstream rows; rows << "[";
        std::vector<float*> W32;   // pre-cast, pre-transposed FP32 weights [K,N]: cast once, OUTSIDE the timed region, reported as 2x weight memory
        for (int i = 0; i < kWeightBuffers; ++i) { float* p; CK(cudaMalloc(&p, static_cast<size_t>(N) * K * 4)); k_transpose_bf16_to_f32<<<prop.multiProcessorCount * 8, 256>>>(static_cast<const uint16_t*>(d.W[static_cast<size_t>(i)]), p, N, K); W32.push_back(p); }
        float *x32, *y32, *bias0; CK(cudaMalloc(&x32, static_cast<size_t>(M_PREFILL) * K * 4)); CK(cudaMalloc(&y32, static_cast<size_t>(M_PREFILL) * N * 4)); CK(cudaMalloc(&bias0, static_cast<size_t>(N) * 4)); CK(cudaMemset(bias0, 0, static_cast<size_t>(N) * 4));
        CK(cudaDeviceSynchronize());
        bool firstRow = true;
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M);
            auto inc = [&](void* w, int widx) { k_bf16_to_f32<<<prop.multiProcessorCount * 8, 256, 0, st>>>(static_cast<const uint16_t*>(d.x), x32, static_cast<long long>(r.M) * K); (void)w;
                hammer_gemm_v2_t128x128_launch(x32, W32[static_cast<size_t>(widx)], bias0, y32, r.M, N, K, st);
                k_f32_to_bf16_rne<<<prop.multiProcessorCount * 8, 256, 0, st>>>(y32, static_cast<uint16_t*>(d.y[1]), static_cast<long long>(r.M) * N); };
            nanFill(d.y[1], static_cast<size_t>(r.M) * N); inc(nullptr, 0); CK(cudaStreamSynchronize(st));
            std::string note; std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K);
            const bool ok = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[1], static_cast<size_t>(r.M) * N), true, note);   // relu(reference): see the note at the top of this section
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> th, ti;
                for (int rep = 0; rep < std::max(20, reps / 4); ++rep) {
                    const int s0 = (2 * rep) % kWeightBuffers, s1 = (2 * rep + 1) % kWeightBuffers;
                    ti.push_back(timedCall([&] { inc(nullptr, s0); })); th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s0)], d.y[0], st) != hlt::Status::OK) std::exit(3); }));
                    th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s1)], d.y[0], st) != hlt::Status::OK) std::exit(3); })); ti.push_back(timedCall([&] { inc(nullptr, s1); }));
                }
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"hammer_median_us\": " << jnum(median(th)) << ", \"hammer_p10_us\": " << jnum(pct(th, 0.1)) << ", \"hammer_p90_us\": " << jnum(pct(th, 0.9))
                     << ", \"incumbent_median_us\": " << jnum(median(ti)) << ", \"incumbent_p10_us\": " << jnum(pct(ti, 0.1)) << ", \"incumbent_p90_us\": " << jnum(pct(ti, 0.9)) << ", \"incumbent_correct_vs_relu_reference\": " << (ok ? "true" : "false") << ", \"incumbent_note\": \"" << note << "\"}";
                std::printf("incumbent %s batch %d: hammer_lt %.2f us, incumbent %.2f us\n", r.name, batch, median(th), median(ti));
            }
        }
        rows << "\n  ]";
        for (float* p : W32) cudaFree(p); cudaFree(x32); cudaFree(y32); cudaFree(bias0);
        section("incumbent", std::string("{\"weight_memory_note\": \"FP32 weights are 2x the BF16 bytes\", \"rows\": ") + rows.str() + "}");
    }

    // ================= capture and stream safety (A7) =================
    if (want("capture")) {
        const Reg& r = regs[1]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
        nanFill(d.y[0], ye); hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));   // plan and workspace exist BEFORE capture
        const std::vector<uint16_t> eager = readY(d.y[0], ye);
        const long long before = disp.stats().plans_created;
        cudaGraph_t gr; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 200; ++i) hcall(g, d.x, d.W[0], d.y[0], st);
        CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0)); nanFill(d.y[0], ye);
        CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
        const bool graphEq = readY(d.y[0], ye) == eager, noCreate = disp.stats().plans_created == before;
        // two streams, one plan, concurrent; compared with the serial result
        cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2)); nanFill(d.y[0], ye); nanFill(d.y[1], ye);
        for (int i = 0; i < 50; ++i) { hcall(g, d.x, d.W[0], d.y[0], s1); hcall(g, d.x, d.W[1], d.y[1], s2); }
        CK(cudaDeviceSynchronize());
        const bool twoStreams = readY(d.y[0], ye) == eager && readY(d.y[1], ye) == eager;   // weights are identical copies, so both outputs must equal the eager result
        if (!(graphEq && noCreate && twoStreams)) anyFail = true;
        section("capture", std::string("{\"graph_replay_bitwise_equal_to_eager\": ") + (graphEq ? "true" : "false") + ", \"plans_created_during_capture\": " + std::to_string(disp.stats().plans_created - before) + ", \"two_streams_bitwise_equal_to_serial\": " + (twoStreams ? "true" : "false") + "}");
        std::printf("capture: graph %s, no plan created %s, two streams %s\n", graphEq ? "bitwise equal" : "DIFFERENT", noCreate ? "yes" : "NO", twoStreams ? "bitwise equal" : "DIFFERENT");
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }

    const hlt::Stats fs = disp.stats();
    js << "  \"final_stats\": {\"plans_created\": " << fs.plans_created << ", \"plan_hits\": " << fs.plan_hits << ", \"workspaces_created\": " << fs.workspaces_created << ", \"unsupported\": " << fs.unsupported << ", \"distinct_keys_requested\": " << keys.size() << "},\n  \"complete\": true\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\nwrote %s (%s)\n", jsonPath.c_str(), anyFail ? "WITH FAILURES" : "no failures");
    CK(cudaStreamSynchronize(st));
    for (void* p : d.W) cudaFree(p);
    cudaFree(d.x); cudaFree(d.y[0]); cudaFree(d.y[1]); cudaStreamDestroy(st);
    return anyFail ? 1 : 0;
}
