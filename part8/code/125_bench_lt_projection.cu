// Chapter 42: the GPU harness for the BF16 projection (stage 0).   125_bench_lt_projection.cu
//
// STATUS: the supplied version was compile-checked only. First-run failures must be classified: harness defects need a CPU-stub
// regression where possible; contrary library behavior is a finding, not permission to loosen a gate; the stop rule of Chapter 42 says that if the
// correctness or identity phase fails, nothing else runs.
//
// Systems:  direct_lt     a cuBLASLt call written out independently below (own handle, descriptors, heuristic query, workspace)
//           hammer_lt     hlt::Dispatcher<hlt::CublasLtBackend> from 120/121
//           incumbent     cast x to FP32, SGEMM v2 against PRE-CAST FP32 weights, cast y to BF16 (all of it inside the timed region)
// Phases (acceptance criteria of Chapter 42 in brackets). They run in this order, and any failure before the timing phases stops the run:
//   correctness  every fixture of 122_bf16_reference.hpp through hammer_lt, then the three registered shapes: a bit-exact check on
//                small-integer data through the SAME plan key as the timed call, and a tolerance check on random data                 [A1, A8]
//   identity     bitwise equality of hammer_lt and direct_lt, whole-algorithm memcmp, kernel sequence of one captured call each     [A2, A3]
//   capture      200 captured calls replay bitwise equal to eager; two streams sharing one plan; nothing created under capture        [A7]
//   latency      P1 (and D1, D2 for information): steady-clock latency to stream sync, paired ABBA, 3 batches                        [A4]
//   host         decode host-dispatch cost: paired group differences, bootstrap interval, null and positive controls               [A5]
//   incumbent    hammer_lt against the FP32 incumbent, casts included                                                                 [A6]
// A process that runs ANY of capture, latency, host or incumbent runs the identity phase first, in that same process, and refuses to time
// anything if it fails: the plans being timed are the plans whose identity was checked. Nothing in a timed path records, counts or hashes:
// the key bookkeeping for A3 lives in hcall (used only outside timed regions); timed regions call the dispatcher directly (hfast).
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
static double unixUs() { return std::chrono::duration<double, std::micro>(std::chrono::system_clock::now().time_since_epoch()).count(); }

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
using AlgoRecord = std::array<uint32_t, 10>;   // id, tile, stages, splitk, reduction, swizzle, custom, inner shape, cluster shape, workspace bytes
static AlgoRecord algoRecord(const cublasLtMatmulAlgo_t& a, size_t workspace) {
    AlgoRecord r{};
    // sizes per cublasLt.h: attributes 7 and 8 (inner shape, cluster shape) are uint16_t, the rest uint32_t
    const cublasLtMatmulAlgoConfigAttributes_t attrs[9] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
        CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
    for (int i = 0; i < 9; ++i) {
        uint32_t v = 0xFFFFFFFFu; size_t written = 0;
        if (i < 7) { if (cublasLtMatmulAlgoConfigGetAttribute(&a, attrs[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS) v = 0xFFFFFFFFu; }
        else { uint16_t v16 = 0xFFFFu; if (cublasLtMatmulAlgoConfigGetAttribute(&a, attrs[i], &v16, sizeof(v16), &written) != CUBLAS_STATUS_SUCCESS) v = 0xFFFFFFFFu; else v = v16; }
        r[static_cast<size_t>(i)] = v;
    }
    r[9] = static_cast<uint32_t>(workspace);
    return r;
}
// The identity test is the WHOLE algorithm struct, byte for byte (the named fields above are for the reader, not the comparison).
static bool sameAlgoBytes(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
static std::string recordStr(const AlgoRecord& r) {
    std::ostringstream o; o << "{\"id\": " << r[0] << ", \"tile\": " << r[1] << ", \"stages\": " << r[2] << ", \"splitk\": " << r[3] << ", \"reduction\": " << r[4]
                            << ", \"swizzle\": " << r[5] << ", \"custom\": " << r[6] << ", \"inner_shape\": " << r[7] << ", \"cluster_shape\": " << r[8] << ", \"workspace_bytes\": " << r[9] << "}";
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
static std::string jnum(double v) { if (!std::isfinite(v)) return "null"; std::ostringstream o; o.precision(17); o << v; return o.str(); }

// ------------------------------------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------------------------------------
struct Device {
    std::vector<void*> W;          // kWeightBuffers copies of the BF16 weights [N,K]
    void* x = nullptr; void* y[2] = {nullptr, nullptr};
};
struct Sampled { bool ok = true; int checked = 0, nontrivial = 0, bad = 0; double maxAbsErrNontrivial = 0.0; std::string note; };
// Tolerance check of sampled elements against an 80-bit reference. With relu = true (the incumbent) the reference is relu(y): every element with a
// negative reference is then only checked for being zero, so `nontrivial` counts the elements that carry real information about the value.
// NOTE: at K = 4096 this tolerance is several BF16 steps wide on random data (124_lt_self_test.cc records that it accepts truncated stores), so
// it is a sanity check on indexing and layout. The rounding mode and the reduction scheme are judged by exactChecks below.
static Sampled sampledCheck(int M, int N, int K, const std::vector<uint16_t>& hx, const std::vector<uint16_t>& hw, const std::vector<uint16_t>& got, bool relu) {
    Sampled r;
    for (uint16_t v : got) if (!std::isfinite(bf16ref::to_float(v))) { r.ok = false; ++r.bad; r.note = "non-finite registered output"; return r; }
    for (auto& p : bf16ref::sampled_positions(M, N, 99, 512)) {
        long double acc = 0, S = 0;
        for (int k = 0; k < K; ++k) {
            const long double t = static_cast<long double>(bf16ref::to_float(hx[static_cast<size_t>(p.first) * K + k])) * bf16ref::to_float(hw[static_cast<size_t>(p.second) * K + k]);
            acc += t; S += t < 0 ? -t : t;
        }
        double ref = static_cast<double>(acc); if (relu && ref < 0) ref = 0;
        const uint16_t o = got[static_cast<size_t>(p.first) * N + p.second];
        const double allowed = bf16ref::ulp(ref) + bf16ref::gamma(K) * static_cast<double>(S);
        const double got_f = static_cast<double>(bf16ref::to_float(o));
        const double err = std::isnan(got_f) ? INFINITY : std::fabs(got_f - ref);
        ++r.checked; if (!(relu && ref == 0.0)) { ++r.nontrivial; if (std::isfinite(err) && err > r.maxAbsErrNontrivial) r.maxAbsErrNontrivial = err; }
        if (!(err <= allowed)) { if (r.bad == 0) r.note = "element (" + std::to_string(p.first) + "," + std::to_string(p.second) + ") out=" + std::to_string(got_f) + " ref=" + std::to_string(ref); ++r.bad; r.ok = false; }
    }
    return r;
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
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
    if (want("latency") || want("host") || want("incumbent")) {
        std::fprintf(stderr, "exploratory shared-workspace control refuses all timing phases\n"); return 2;
    }
#endif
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

#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
    section("exploratory_workspace_control", "true");
    std::fprintf(stderr, "EXPLORATORY shared-workspace control: not collector input\n");
#endif
    hlt::CublasLtBackend be; if (!be.ok()) { std::fprintf(stderr, "cublasLtCreate failed\n"); return 3; }
    hlt::Dispatcher<hlt::CublasLtBackend> disp(be);
    // hcall records the key (A3 bookkeeping) and is used ONLY outside timed regions. hfast is the bare dispatcher call used inside them.
    auto hcall = [&](const hlt::GemmDesc& g, const void* x, const void* w, void* y, cudaStream_t st) {
        const bool first = keys.insert(hlt::make_key(g, hlt::alignments_of(g, x, w, y))).second;
        const double t0 = first ? nowUs() : 0.0;
        const auto status = disp.gemm(g, x, w, y, st);
        if (first) std::printf("first dispatch M=%d N=%d K=%d: %.3f us (plan/workspace/submission; excludes completion)\n", g.M, g.N, g.K, nowUs() - t0);
        return status;
    };
    auto hfast = [&](const hlt::GemmDesc& g, const void* x, const void* w, void* y, cudaStream_t st) { return disp.gemm(g, x, w, y, st); };

    // ---------------- host data (one fixture: P1 uses all rows, D1 and D2 the first row(s)) ----------------
    using namespace ltshapes;
    std::printf("generating host data ...\n");
    bf16ref::Fixture big = bf16ref::random_fixture(M_PREFILL, N, K, 4242, "registered shapes");
    std::vector<uint16_t> xi, wi;                    // small-integer data for the bit-exact check at the registered shapes
    bf16ref::fill_small_ints(xi, static_cast<size_t>(M_PREFILL) * K, 7); bf16ref::fill_small_ints(wi, static_cast<size_t>(N) * K, 8);
    Device d;
    for (int i = 0; i < kWeightBuffers; ++i) { void* p = nullptr; CK(cudaMalloc(&p, static_cast<size_t>(N) * K * 2)); CK(cudaMemcpy(p, big.w.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice)); d.W.push_back(p); }
    CK(cudaMalloc(&d.x, static_cast<size_t>(M_PREFILL) * K * 2)); CK(cudaMemcpy(d.x, big.x.data(), static_cast<size_t>(M_PREFILL) * K * 2, cudaMemcpyHostToDevice));
    for (int i = 0; i < 2; ++i) CK(cudaMalloc(&d.y[i], static_cast<size_t>(M_PREFILL) * N * 2));
    void *dxi = nullptr, *dwi = nullptr;             // cudaMalloc returns 256-byte aligned pointers, so these hit the SAME plan key as d.x and d.W[i]
    CK(cudaMalloc(&dxi, static_cast<size_t>(M_PREFILL) * K * 2)); CK(cudaMemcpy(dxi, xi.data(), static_cast<size_t>(M_PREFILL) * K * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dwi, static_cast<size_t>(N) * K * 2)); CK(cudaMemcpy(dwi, wi.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    struct Reg { const char* name; int M; } regs[3] = {{"P1", M_PREFILL}, {"D1", M_DECODE1}, {"D2", M_DECODE16}};
    auto descFor = [&](int M) { hlt::GemmDesc g = hlt::GemmDesc::packed(M, N, K); g.workspace_bytes = kWorkspaceBytes; return g; };
    auto nanFill = [&](void* y, size_t elems) { CK(cudaMemset(y, 0xFF, elems * 2)); };
    auto readY = [&](void* y, size_t elems) { std::vector<uint16_t> o(elems); CK(cudaMemcpy(o.data(), y, elems * 2, cudaMemcpyDeviceToHost)); return o; };
    auto countCanary = [&](const std::vector<uint16_t>& v) { size_t n = 0; for (uint16_t e : v) n += (e == 0xFFFFu); return n; };
    const char* statusName[3] = {"OK", "UNSUPPORTED", "ERROR"};

    // ================= correctness (A1, A8) =================
    if (want("correctness")) {
        std::ostringstream rows; rows << "[";
        bool first = true; int served = 0, refused = 0, errors = 0, wrongSilent = 0, failed = 0, alignedServed = 0, alignedRefused = 0;
        bool tieFixtureServedAndPassed = false;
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
                    ++served; if (!off) ++alignedServed;
                    bf16ref::Reference R = bf16ref::reference(f.M, f.N, f.K, f.x, f.w);
                    bf16ref::CheckResult c = bf16ref::check(f.M, f.N, f.K, out, R, f.exact); ok = c.ok; why = c.first;
                    if (c.flushed) why += (why.empty() ? "" : "; ") + std::to_string(c.flushed) + " subnormal results flushed to zero (ruling 2, counted)";
                    if (ok && !off && f.name.rfind("rounding ties", 0) == 0) tieFixtureServedAndPassed = true;
                } else if (stt == hlt::Status::UNSUPPORTED) {
                    ++refused; if (!off) ++alignedRefused;
                    ok = (countCanary(out) == out.size());   // a refusal must leave the NaN-pattern canary untouched; whether the refusal itself is acceptable is judged by the evaluator
                    if (!ok) { ++wrongSilent; why = "status was UNSUPPORTED but the output buffer was written"; }
                } else {
                    ++errors; ok = false; why = "status ERROR: an API failure, a failed allocation or a capture refusal is never a pass";
                }
                if (!ok) { ++failed; anyFail = true; }
                if (!first) rows << ","; first = false;
                rows << "\n    {\"fixture\": \"" << f.name << "\", \"misaligned\": " << (off ? "true" : "false") << ", \"status\": \"" << statusName[static_cast<int>(stt)]
                     << "\", \"correct\": " << (ok ? "true" : "false") << ", \"note\": \"" << why << "\"}";
                std::printf("fixture %-34s %s  %-11s %s\n", f.name.c_str(), off ? "misaligned" : "aligned   ", statusName[static_cast<int>(stt)], ok ? (stt == hlt::Status::OK ? "PASS" : "REFUSED (canary intact)") : ("FAIL " + why).c_str());
                CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dy));
            }
        }
        rows << "\n  ]";
        // the registered shapes: bit-exact on small integers through the SAME key as the timed call, then the tolerance on random data
        std::ostringstream regRows; regRows << "[";
        long long tiesSeparating = 0; bool regAllOk = true, exactBad = false;
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
            nanFill(d.y[0], ye);
            hlt::Status s1 = hcall(g, dxi, dwi, d.y[0], st); CK(cudaStreamSynchronize(st));
            bf16ref::ExactResult er; bool exactServed = (s1 == hlt::Status::OK);
            if (exactServed) {
                std::vector<uint16_t> xM(xi.begin(), xi.begin() + static_cast<long>(r.M) * K);
                er = bf16ref::exact_sampled_check(r.M, N, K, xM, wi, readY(d.y[0], ye), bf16ref::sampled_positions(r.M, N, 5, 512));
                tiesSeparating += er.tiesSeparatingHalfAway;
                if (!er.ok) exactBad = true;
            }
            nanFill(d.y[0], ye);
            hlt::Status s2 = hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));
            Sampled tol; bool tolServed = (s2 == hlt::Status::OK);
            if (tolServed) { std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K); tol = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[0], ye), false); }
            const bool ok = exactServed && er.ok && tolServed && tol.ok;
            if (!ok) { regAllOk = false; anyFail = true; }
            if (ri) regRows << ",";
            regRows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"exact_status\": \"" << statusName[static_cast<int>(s1)] << "\", \"exact_checked\": " << er.checked << ", \"exact_bad\": " << er.bad
                    << ", \"exact_inexact_elements\": " << er.inexact << ", \"exact_ties\": " << er.ties << ", \"exact_ties_separating_half_away\": " << er.tiesSeparatingHalfAway
                    << ", \"tolerance_status\": \"" << statusName[static_cast<int>(s2)] << "\", \"tolerance_checked\": " << tol.checked << ", \"tolerance_bad\": " << tol.bad << ", \"ok\": " << (ok ? "true" : "false") << "}";
            std::printf("shape %s (M=%d): exact %s (%lld checked, %lld ties, %lld separate half-away from nearest-even)  tolerance %s %s\n", r.name, r.M, exactServed ? (er.ok ? "PASS" : "FAIL") : "NOT SERVED", er.checked, er.ties, er.tiesSeparatingHalfAway,
                        tolServed ? (tol.ok ? "PASS" : "FAIL") : "NOT SERVED", (er.first + tol.note).c_str());
        }
        regRows << "\n  ]";
        // The hypothesis "cuBLASLt stores BF16 with round-to-nearest-even and keeps FP32 partial sums" is TESTED only if the aligned tie fixture was served
        // and passed AND at least one registered shape exercised a tie that separates half-away from nearest-even; otherwise it is UNDECIDED, never a pass.
        const char* rne = exactBad ? "TESTED_FAIL" : ((tieFixtureServedAndPassed && tiesSeparating > 0 && regAllOk) ? "TESTED_PASS" : "UNDECIDED");
        if (alignedServed == 0) anyFail = true;
        section("correctness", std::string("{\"fixtures_served\": ") + std::to_string(served) + ", \"fixtures_refused\": " + std::to_string(refused) + ", \"fixtures_error\": " + std::to_string(errors) + ", \"aligned_served\": " + std::to_string(alignedServed)
                + ", \"aligned_refused\": " + std::to_string(alignedRefused) + ", \"silent_wrong_outputs\": " + std::to_string(wrongSilent) + ", \"failed\": " + std::to_string(failed) + ", \"tie_fixture_served_and_passed\": " + (tieFixtureServedAndPassed ? "true" : "false")
                + ", \"registered_ties_separating_half_away\": " + std::to_string(tiesSeparating) + ", \"rne_hypothesis\": \"" + rne + "\", \"registered\": " + regRows.str() + ", \"rows\": " + rows.str() + "}");
        std::printf("rounding hypothesis (nearest-even store, FP32 partial sums): %s\n", rne);
    }

    // ================= identity (A2, A3). Runs in EVERY process that times anything. =================
    const bool needIdentity = want("identity") || want("capture") || want("latency") || want("host") || want("incumbent");
    IdentityRanges identityRanges;
    std::vector<std::shared_ptr<DirectLt>> directs(3);
    if (needIdentity) {
        for (int ri = 0; ri < 3; ++ri) { directs[static_cast<size_t>(ri)] = std::make_shared<DirectLt>(); if (!directs[static_cast<size_t>(ri)]->init(regs[ri].M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) { std::fprintf(stderr, "direct plan failed for %s\n", regs[ri].name); return 3; } }
        std::ostringstream rows; rows << "[";
        struct KRec { const void* f; unsigned g[3], b[3], smem; bool operator==(const KRec& o) const { return f == o.f && !std::memcmp(g, o.g, sizeof g) && !std::memcmp(b, o.b, sizeof b) && smem == o.smem; } };
        struct Cap { bool ok = true; std::vector<KRec> k; };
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
            const std::vector<uint16_t> yh = readY(d.y[0], ye), yd = readY(d.y[1], ye);
            const size_t canH = countCanary(yh), canD = countCanary(yd);    // an arm that wrote nothing must not pass by equalling the other untouched arm
            const bool bitwise = (hs == hlt::Status::OK && ds == 0) && canH == 0 && canD == 0 && yh == yd;
            auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
            AlgoRecord hrec = plan ? algoRecord(plan->algo, plan->workspaceNeeded) : AlgoRecord{};
            const bool sameAlgo = plan && sameAlgoBytes(plan->algo, directs[static_cast<size_t>(ri)]->algo) && hrec == directs[static_cast<size_t>(ri)]->rec;
            // kernel sequence of ONE call in each arm, from a stream capture (same count, grids and blocks required)
            auto captureKernels = [&](const std::function<bool()>& call) {
                std::vector<std::array<uintptr_t, 9>> ks; cudaGraph_t gr = nullptr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); const bool callOk = call(); CK(cudaStreamEndCapture(st, &gr)); if (!callOk || !gr) { std::fprintf(stderr, "identity capture failed\n"); std::exit(3); }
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
            const auto kh = captureKernels([&] { return hcall(g, d.x, d.W[0], d.y[0], st) == hlt::Status::OK; });
            const auto kd = captureKernels([&] { return directs[static_cast<size_t>(ri)]->run(d.x, d.W[0], d.y[1], st) == 0; });
            const size_t kernelH = std::count_if(kh.begin(), kh.end(), [](const auto& sig) { return sig[0] == 0; });
            const size_t kernelD = std::count_if(kd.begin(), kd.end(), [](const auto& sig) { return sig[0] == 0; });
            const bool sameSeq = kernelH > 0 && kernelD > 0 && kh == kd;
            const bool ok = bitwise && sameAlgo && sameSeq; if (!ok) anyFail = true;
            if (ri) rows << ","; rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"bitwise_equal\": " << (bitwise ? "true" : "false") << ", \"algo_equal\": " << (sameAlgo ? "true" : "false")
                << ", \"kernel_sequence_equal\": " << (sameSeq ? "true" : "false") << ", \"captures_ok\": true, \"kernels_hammer\": " << kernelH << ", \"kernels_direct\": " << kernelD << ", \"graph_nodes_hammer\": " << kh.size() << ", \"graph_nodes_direct\": " << kd.size()
                << ", \"algo_hammer\": " << recordStr(hrec) << ", \"algo_direct\": " << recordStr(directs[static_cast<size_t>(ri)]->rec) << "}";
            std::printf("identity %s: bitwise %s, algo %s, kernel sequence %s (%zu vs %zu kernel nodes)\n", r.name, bitwise ? "equal" : "DIFFERENT", sameAlgo ? "equal" : "DIFFERENT", sameSeq ? "equal" : "DIFFERENT", kernelH, kernelD);
        }
        rows << "\n  ]";
        const hlt::Stats ss = disp.stats();
        const bool a3 = ss.plans_created == static_cast<long long>(keys.size()) && ss.errors == 0;
        if (!a3) anyFail = true;
        section("identity", std::string("{\"cublaslt_version\": ") + std::to_string(ltVersion) + ", \"plans_created\": " + std::to_string(ss.plans_created) + ", \"distinct_keys_requested\": " + std::to_string(keys.size()) + ", \"dispatcher_errors\": " + std::to_string(ss.errors) + ", \"a3_plans_equal_keys\": " + (a3 ? "true" : "false") + ", \"rows\": " + rows.str() + "}");
    }

    // ================= capture and stream safety (A7); runs BEFORE any timing, so a failure here also stops the run =================
    if (want("capture") || want("latency") || want("host") || want("incumbent")) {
        const Reg& r = regs[1]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
        cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
        // EVERY (key, stream) used inside a capture or concurrently is warmed eagerly first: the dispatcher refuses to create anything under capture
        nanFill(d.y[0], ye); hlt::Status w0 = hcall(g, d.x, d.W[0], d.y[0], st); hlt::Status w1 = hcall(g, d.x, d.W[0], d.y[0], s1); hlt::Status w2 = hcall(g, d.x, d.W[1], d.y[1], s2); CK(cudaDeviceSynchronize());
        const bool warmOk = w0 == hlt::Status::OK && w1 == hlt::Status::OK && w2 == hlt::Status::OK;
        const std::vector<uint16_t> eager = readY(d.y[0], ye);
        const hlt::Stats before = disp.stats();
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr; bool callsOk = true;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 200; ++i) callsOk = (hcall(g, d.x, d.W[0], d.y[0], st) == hlt::Status::OK) && callsOk;
        const bool endOk = cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr;
        bool graphEq = false;
        if (endOk) { CK(cudaGraphInstantiate(&ge, gr, 0)); nanFill(d.y[0], ye); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); graphEq = readY(d.y[0], ye) == eager; }
        const hlt::Stats after = disp.stats();
        const bool nothingCreated = after.plans_created == before.plans_created && after.workspaces_created == before.workspaces_created && after.capture_refusals == before.capture_refusals;
        // two streams, one plan, concurrent; compared with the serial result
        nanFill(d.y[0], ye); nanFill(d.y[1], ye);
        bool twoCallsOk = true;
        for (int i = 0; i < 50; ++i) { twoCallsOk = (hcall(g, d.x, d.W[0], d.y[0], s1) == hlt::Status::OK) && twoCallsOk; twoCallsOk = (hcall(g, d.x, d.W[1], d.y[1], s2) == hlt::Status::OK) && twoCallsOk; }
        CK(cudaDeviceSynchronize());
        const bool twoStreams = twoCallsOk && readY(d.y[0], ye) == eager && readY(d.y[1], ye) == eager;   // weights are identical copies, so both outputs must equal the eager result
        auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
        const size_t wsNeeded = plan ? plan->workspaceNeeded : 0;
        const bool exercised = wsNeeded > 0;     // if the chosen algorithm uses no workspace, sharing one cannot race and the stream test proves nothing about rule 3
        const bool a7 = warmOk && callsOk && endOk && graphEq && nothingCreated && twoStreams;
        if (!a7) anyFail = true;
        section("capture", std::string("{\"warm_calls_ok\": ") + (warmOk ? "true" : "false") + ", \"captured_calls_ok\": " + (callsOk ? "true" : "false") + ", \"capture_ended_ok\": " + (endOk ? "true" : "false") + ", \"graph_replay_bitwise_equal_to_eager\": " + (graphEq ? "true" : "false")
            + ", \"plans_created_during_capture\": " + std::to_string(after.plans_created - before.plans_created) + ", \"workspaces_created_during_capture\": " + std::to_string(after.workspaces_created - before.workspaces_created)
            + ", \"capture_refusals_during_capture\": " + std::to_string(after.capture_refusals - before.capture_refusals) + ", \"two_streams_bitwise_equal_to_serial\": " + (twoStreams ? "true" : "false")
            + ", \"two_stream_workspace_bytes_needed\": " + std::to_string(wsNeeded) + ", \"two_stream_workspace_exercised\": " + (exercised ? "true" : "false") + ", \"capture_mode\": \"thread_local\"}");
        std::printf("capture: warm %s, captured calls %s, graph %s, nothing created %s, two streams %s (workspace %zu bytes, %s)\n", warmOk ? "ok" : "FAILED", callsOk ? "ok" : "FAILED", graphEq ? "bitwise equal" : "DIFFERENT", nothingCreated ? "yes" : "NO", twoStreams ? "bitwise equal" : "DIFFERENT", wsNeeded, exercised ? "stream test exercised" : "stream test NOT EXERCISED");
        if (ge) CK(cudaGraphExecDestroy(ge));
        if (gr) CK(cudaGraphDestroy(gr));
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }
    // Supplementary P1 capture/stream test. Separate from D1 and the registered A7 object.
    if (want("capture") || want("latency") || want("host") || want("incumbent")) {
        const Reg& r = regs[0]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
        cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
        // EVERY (key, stream) used inside a capture or concurrently is warmed eagerly first: the dispatcher refuses to create anything under capture
        nanFill(d.y[0], ye); hlt::Status w0 = hcall(g, d.x, d.W[0], d.y[0], st); hlt::Status w1 = hcall(g, d.x, d.W[0], d.y[0], s1); hlt::Status w2 = hcall(g, d.x, d.W[1], d.y[1], s2); CK(cudaDeviceSynchronize());
        const bool warmOk = w0 == hlt::Status::OK && w1 == hlt::Status::OK && w2 == hlt::Status::OK;
        const std::vector<uint16_t> eager = readY(d.y[0], ye);
        const hlt::Stats before = disp.stats();
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr; bool callsOk = true;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 200; ++i) callsOk = (hcall(g, d.x, d.W[0], d.y[0], st) == hlt::Status::OK) && callsOk;
        const bool endOk = cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr;
        bool graphEq = false;
        if (endOk) { CK(cudaGraphInstantiate(&ge, gr, 0)); nanFill(d.y[0], ye); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); graphEq = readY(d.y[0], ye) == eager; }
        const hlt::Stats after = disp.stats();
        const bool nothingCreated = after.plans_created == before.plans_created && after.workspaces_created == before.workspaces_created && after.capture_refusals == before.capture_refusals;
        // two streams, one plan, concurrent; compared with the serial result
        nanFill(d.y[0], ye); nanFill(d.y[1], ye);
        bool twoCallsOk = true;
        for (int i = 0; i < 50; ++i) { twoCallsOk = (hcall(g, d.x, d.W[0], d.y[0], s1) == hlt::Status::OK) && twoCallsOk; twoCallsOk = (hcall(g, d.x, d.W[1], d.y[1], s2) == hlt::Status::OK) && twoCallsOk; }
        CK(cudaDeviceSynchronize());
        const auto concurrent0 = readY(d.y[0], ye), concurrent1 = readY(d.y[1], ye);
        size_t mismatches = 0;
        for (size_t i = 0; i < ye; ++i) mismatches += (concurrent0[i] != eager[i]) + (concurrent1[i] != eager[i]);
        const bool twoStreams = twoCallsOk && mismatches == 0; // final outputs only; not a claim about every intermediate call
        auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
        const size_t wsNeeded = plan ? plan->workspaceNeeded : 0;
        const bool exercised = wsNeeded > 0;     // if the chosen algorithm uses no workspace, sharing one cannot race and the stream test proves nothing about rule 3
        const bool a7 = warmOk && callsOk && endOk && graphEq && nothingCreated && twoStreams;
        if (!a7) anyFail = true;
        section("capture_p1", std::string("{\"warm_calls_ok\": ") + (warmOk ? "true" : "false") + ", \"captured_calls_ok\": " + (callsOk ? "true" : "false") + ", \"capture_ended_ok\": " + (endOk ? "true" : "false") + ", \"graph_replay_bitwise_equal_to_eager\": " + (graphEq ? "true" : "false")
            + ", \"plans_created_during_capture\": " + std::to_string(after.plans_created - before.plans_created) + ", \"workspaces_created_during_capture\": " + std::to_string(after.workspaces_created - before.workspaces_created)
            + ", \"capture_refusals_during_capture\": " + std::to_string(after.capture_refusals - before.capture_refusals) + ", \"two_streams_bitwise_equal_to_serial\": " + (twoStreams ? "true" : "false")
            + ", \"two_stream_mismatched_elements\": " + std::to_string(mismatches) + ", \"two_stream_calls_ok\": " + (twoCallsOk ? "true" : "false")
            + ", \"two_stream_workspace_bytes_needed\": " + std::to_string(wsNeeded) + ", \"two_stream_workspace_exercised\": " + (exercised ? "true" : "false") + ", \"capture_mode\": \"thread_local\"}");
        std::printf("capture_p1: warm %s, captured calls %s, graph %s, nothing created %s, two streams %s (workspace %zu bytes, %s)\n", warmOk ? "ok" : "FAILED", callsOk ? "ok" : "FAILED", graphEq ? "bitwise equal" : "DIFFERENT", nothingCreated ? "yes" : "NO", twoStreams ? "bitwise equal" : "DIFFERENT", wsNeeded, exercised ? "stream test exercised" : "stream test NOT EXERCISED");
        if (ge) CK(cudaGraphExecDestroy(ge));
        if (gr) CK(cudaGraphDestroy(gr));
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }
    if (anyFail) {
        std::printf("\nSTOP RULE: correctness, identity or capture failed; no timing phase runs.\n");
        std::ofstream(jsonPath) << js.str() << "  \"stopped\": true,\n  \"complete\": false\n}\n";
        return 1;
    }
    const hlt::Stats statsAtTimingStart = disp.stats();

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
                std::vector<double> th, td; const double t0u = unixUs();
                for (int rep = 0; rep < reps; ++rep) {
                    void* w0 = d.W[static_cast<size_t>((2 * rep) % kWeightBuffers)]; void* w1 = d.W[static_cast<size_t>((2 * rep + 1) % kWeightBuffers)];
                    auto H = [&](void* w) { return timedCall([&] { if (disp.gemm(g, d.x, w, d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "timed dispatcher call failed\n"); std::exit(3); } }); };
                    auto D = [&](void* w) { return timedCall([&] { directs[static_cast<size_t>(ri)]->run(d.x, w, d.y[1], st); }); };
                    // ABBA with both arms seeing the same weight-buffer sequence (w0 then w1)
                    td.push_back(D(w0)); th.push_back(H(w0)); th.push_back(H(w1)); td.push_back(D(w1));
                }
                const double t1u = unixUs();
                const double mh = median(th), md = median(td);
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"batch\": " << batch << ", \"mode\": \"weights_rotated\", \"unix_start_us\": " << jnum(t0u) << ", \"unix_end_us\": " << jnum(t1u) << ", \"hammer_median_us\": " << jnum(mh) << ", \"direct_median_us\": " << jnum(md) << ", \"ratio\": " << jnum(mh / md)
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
        // calibrate the spin so that "spin(ns)" costs ns of wall time including the clock reads
        auto spinNs = [](double ns) { const double t0 = nowUs() * 1000.0; while (nowUs() * 1000.0 - t0 < ns) {} };
        for (int ri = 1; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const DirectLt& dl = *directs[static_cast<size_t>(ri)];
            if (hcall(g, d.x, d.W[0], d.y[0], st) != hlt::Status::OK) return 3;
            const long long plansBeforeHost = disp.stats().plans_created;
            DirectLt dl2; if (!dl2.init(r.M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) return 3;
            auto callDirect = [&](int i) { dl.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callDirect2 = [&](int i) { dl2.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callHammer = [&](int i) { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "host dispatcher call failed\n"); std::exit(3); } };
            auto callHammerSpin = [&](double ns) { return [&, ns](int i) { callHammer(i); spinNs(ns); }; };
            struct Cmp { const char* label; std::function<void(int)> B; };
            std::vector<Cmp> cmps = {{"hammer_vs_direct", callHammer}, {"null_direct2_vs_direct", callDirect2}, {"positive_hammer_plus_500ns", callHammerSpin(500.0)}, {"positive_hammer_plus_1000ns", callHammerSpin(1000.0)}};
            hcall(g, d.x, d.W[0], d.y[0], st);   // records the key (A3 bookkeeping) once, outside every timed group
            for (int i = 0; i < 2000; ++i) { callDirect(i); callHammer(i); } CK(cudaStreamSynchronize(st));   // warm-up
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> med(cmps.size(), NAN); std::vector<CI> ci(cmps.size()); std::vector<int> voided(cmps.size(), 0), used(cmps.size(), 0); const double t0u = unixUs();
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
                // Validity of the method (registered in Chapter 42, evaluated by the frozen evaluator in 117_collect_results.py from the intervals written below).
                // The null control is valid if its interval contains zero OR lies inside +-0.10 us (an equivalence margin: with many groups two correct plans can differ by a few ns).
                // A positive control is recovered if the whole interval of (control - hammer_vs_direct) lies inside target +- 0.15 us.
                const double nullMax = std::max(std::fabs(ci[1].lo), std::fabs(ci[1].hi));
                const bool nullOk = (ci[1].lo <= 0.0 && ci[1].hi >= 0.0) || nullMax <= 0.10;
                const double p05lo = ci[2].lo - ci[0].hi, p05hi = ci[2].hi - ci[0].lo, p10lo = ci[3].lo - ci[0].hi, p10hi = ci[3].hi - ci[0].lo;
                const bool pos05 = p05lo >= 0.35 && p05hi <= 0.65, pos10 = p10lo >= 0.85 && p10hi <= 1.15;
                const double t1u = unixUs();
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"unix_start_us\": " << jnum(t0u) << ", \"unix_end_us\": " << jnum(t1u) << ", \"method_valid\": " << ((nullOk && pos05 && pos10) ? "true" : "false") << ", \"null_ok\": " << (nullOk ? "true" : "false")
                     << ", \"positive_0.5us_interval\": [" << jnum(p05lo) << ", " << jnum(p05hi) << "], \"positive_0.5us_recovered\": " << (pos05 ? "true" : "false") << ", \"positive_1.0us_interval\": [" << jnum(p10lo) << ", " << jnum(p10hi) << "], \"positive_1.0us_recovered\": " << (pos10 ? "true" : "false") << ", \"comparisons\": [";
                for (size_t c = 0; c < cmps.size(); ++c)
                    rows << (c ? ", " : "") << "{\"label\": \"" << cmps[c].label << "\", \"median_diff_us\": " << jnum(ci[c].med) << ", \"ci95_lo_us\": " << jnum(ci[c].lo) << ", \"ci95_hi_us\": " << jnum(ci[c].hi) << ", \"groups_used\": " << used[c] << ", \"groups_void\": " << voided[c] << "}";
                rows << "]}";
                std::printf("host %s batch %d: hammer-direct median %.3f us [%.3f, %.3f]; null [%.3f, %.3f]; controls %s/%s; void groups %d\n", r.name, batch, ci[0].med, ci[0].lo, ci[0].hi, ci[1].lo, ci[1].hi, pos05 ? "0.5ok" : "0.5MISS", pos10 ? "1.0ok" : "1.0MISS", voided[0]);
            }
            if (disp.stats().plans_created != plansBeforeHost) { anyFail = true; std::fprintf(stderr, "A3 VIOLATION: plan creation in host timing\n"); }
            dl2.destroy();
        }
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
            std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K);
            const Sampled sc = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[1], static_cast<size_t>(r.M) * N), true);   // relu(reference): see the note at the top of this file
            hcall(g, d.x, d.W[0], d.y[0], st);   // records the key once, outside the timed region
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> th, ti; const double t0u = unixUs();
                for (int rep = 0; rep < std::max(20, reps / 4); ++rep) {
                    const int s0 = (2 * rep) % kWeightBuffers, s1 = (2 * rep + 1) % kWeightBuffers;
                    ti.push_back(timedCall([&] { inc(nullptr, s0); })); th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s0)], d.y[0], st) != hlt::Status::OK) std::exit(3); }));
                    th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s1)], d.y[0], st) != hlt::Status::OK) std::exit(3); })); ti.push_back(timedCall([&] { inc(nullptr, s1); }));
                }
                const double t1u = unixUs();
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"unix_start_us\": " << jnum(t0u) << ", \"unix_end_us\": " << jnum(t1u) << ", \"hammer_median_us\": " << jnum(median(th)) << ", \"hammer_p10_us\": " << jnum(pct(th, 0.1)) << ", \"hammer_p90_us\": " << jnum(pct(th, 0.9))
                     << ", \"incumbent_median_us\": " << jnum(median(ti)) << ", \"incumbent_p10_us\": " << jnum(pct(ti, 0.1)) << ", \"incumbent_p90_us\": " << jnum(pct(ti, 0.9)) << ", \"incumbent_correct_vs_relu_reference\": " << (sc.ok ? "true" : "false")
                     << ", \"incumbent_elements_checked\": " << sc.checked << ", \"incumbent_elements_nontrivial\": " << sc.nontrivial << ", \"incumbent_max_abs_err_nontrivial\": " << jnum(sc.maxAbsErrNontrivial) << ", \"incumbent_note\": \"" << sc.note << "\"}";
                std::printf("incumbent %s batch %d: hammer_lt %.2f us, incumbent %.2f us (%d of %d sampled elements carry information under ReLU)\n", r.name, batch, median(th), median(ti), sc.nontrivial, sc.checked);
            }
        }
        rows << "\n  ]";
        for (float* p : W32) cudaFree(p); cudaFree(x32); cudaFree(y32); cudaFree(bias0);
        section("incumbent", std::string("{\"weight_memory_note\": \"FP32 weights are 2x the BF16 bytes\", \"relu_note\": \"the generated epilogue is relu(AB + bias) with bias = 0: negative references are checked only for being zero\", \"rows\": ") + rows.str() + "}");
    }

    const hlt::Stats fs = disp.stats();
    js << "  \"final_stats\": {\"plans_created\": " << fs.plans_created << ", \"plans_created_at_timing_start\": " << statsAtTimingStart.plans_created << ", \"plan_hits\": " << fs.plan_hits << ", \"workspaces_created\": " << fs.workspaces_created << ", \"workspaces_created_at_timing_start\": " << statsAtTimingStart.workspaces_created
       << ", \"unsupported\": " << fs.unsupported << ", \"errors\": " << fs.errors << ", \"alloc_failures\": " << fs.alloc_failures << ", \"capture_refusals\": " << fs.capture_refusals << ", \"distinct_keys_requested\": " << keys.size() << "},\n  \"complete\": true\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\nwrote %s (%s)\n", jsonPath.c_str(), anyFail ? "WITH FAILURES" : "no failures");
    CK(cudaStreamSynchronize(st));
    for (void* p : d.W) cudaFree(p);
    cudaFree(dxi); cudaFree(dwi); cudaFree(d.x); cudaFree(d.y[0]); cudaFree(d.y[1]); cudaStreamDestroy(st);
    return anyFail ? 1 : 0;
}
