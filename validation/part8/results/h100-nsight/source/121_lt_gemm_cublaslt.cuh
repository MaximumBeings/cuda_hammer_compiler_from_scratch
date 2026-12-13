// Chapter 42: the real cuBLASLt backend for hlt::Dispatcher.   121_lt_gemm_cublaslt.cuh
//
// One plan = one matmul descriptor + four matrix layouts + the algorithm the library's heuristic returned for THIS key. The plan is
// built once and is immutable; run() only calls cublasLtMatmul. The same algorithm search (same preference attributes) is used by
// the direct baseline in 125_bench_lt_projection.cu, so a difference between the two arms cannot come from a different algorithm choice.
//
// Contract with the dispatcher (see 120_lt_gemm_core.hpp):  Plan, Stream, create, run, alloc_workspace, free_workspace.
// The supplied CPU stage only compiled this backend; subsequent H100 tests are in validation/part8/results/.
#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include "120_lt_gemm_core.hpp"

namespace hlt {

struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t workspaceNeeded = 0;
    ~LtPlan() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (d) cublasLtMatrixLayoutDestroy(d);
    }
};

// Shared by the backend and by the direct baseline: fills desc/layouts and asks the heuristic for one algorithm.
// Returns OK with a plan, UNSUPPORTED when the library ANSWERED that it has no algorithm for this key (the dispatcher caches that and
// turns it into UNSUPPORTED or the fallback), and ERROR when any API call failed (the dispatcher does not cache that).
inline int alignOfRole(const Alignments& al, LtArgs::Role r) { return r == LtArgs::X ? al.x : (r == LtArgs::W ? al.w : al.y); }
inline Status build_lt_plan(cublasLtHandle_t h, const GemmDesc& g, const Alignments& al, LtPlan& p) {
    const LtArgs la = ltArgs(g);
    const Status E = Status::ERROR;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return E;
    const cublasOperation_t ta = la.transa ? CUBLAS_OP_T : CUBLAS_OP_N, tb = la.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS) return E;
    // A is stored as [k x m] column-major when transposed (that is the row-major [N,K] weight), B as [k x n].
    const uint64_t aRows = la.transa ? la.k : la.m, aCols = la.transa ? la.m : la.k;
    const uint64_t bRows = la.transb ? la.n : la.k, bCols = la.transb ? la.k : la.n;
    if (cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, aRows, aCols, la.lda) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, bRows, bCols, la.ldb) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatrixLayoutCreate(&p.d, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return E;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return E;
    bool ok = true;
    const uint64_t ws = g.workspace_bytes;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS;
    // TRUE alignment of each operand (part of the dispatcher's key); y feeds both C and D.
    const uint32_t aA = alignOfRole(al, la.a), aB = alignOfRole(al, la.b), aC = alignOfRole(al, la.d), aD = alignOfRole(al, la.d);
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aA, sizeof(aA)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &aB, sizeof(aB)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &aC, sizeof(aC)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &aD, sizeof(aD)) == CUBLAS_STATUS_SUCCESS;
    // Split-K is allowed, but only schemes that keep the FP32 error model: NONE or COMPUTE_TYPE. REDUCTION_SCHEME_INPLACE
    // (partial sums accumulated in the output) and REDUCTION_SCHEME_OUTPUT_TYPE (partial sums reduced in the BF16 output type) would
    // void the FP32 error model of Chapter 42, so the mask leaves both out.
    const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t res{};
    int found = 0;
    cublasStatus_t hs = CUBLAS_STATUS_SUCCESS;
    if (ok) hs = cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.d, pref, 1, &res, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (!ok) return E;                                                 // setting a preference failed: not an answer
    if (hs == CUBLAS_STATUS_NOT_SUPPORTED || (hs == CUBLAS_STATUS_SUCCESS && found < 1)) return Status::UNSUPPORTED;   // the heuristic ANSWERED: no algorithm
    if (hs != CUBLAS_STATUS_SUCCESS) return E;                         // any other failure is not an answer
    if (res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > g.workspace_bytes) return E;
    p.algo = res.algo;
    p.workspaceNeeded = res.workspaceSize;
    return Status::OK;
}

class CublasLtBackend {
public:
    using Plan = LtPlan;
    using Stream = cudaStream_t;

    CublasLtBackend() { if (cudaGetDevice(&device_) != cudaSuccess || cublasLtCreate(&h_) != CUBLAS_STATUS_SUCCESS) h_ = nullptr; }
    ~CublasLtBackend() { if (h_) cublasLtDestroy(h_); }
    CublasLtBackend(const CublasLtBackend&) = delete;
    CublasLtBackend& operator=(const CublasLtBackend&) = delete;
    bool ok() const { return h_ != nullptr; }
    cublasLtHandle_t handle() const { return h_; }

    // One handle serves every call: the backend is for ONE device (g.device must be the device the handle was created on).
    std::shared_ptr<Plan> create(const GemmDesc& g, const Alignments& al, Status& why) {
        if (!h_ || g.device != device_) { why = Status::ERROR; return nullptr; }
        int prev = 0; if (cudaGetDevice(&prev) != cudaSuccess) { why = Status::ERROR; return nullptr; }
        if (prev != g.device && cudaSetDevice(g.device) != cudaSuccess) { why = Status::ERROR; return nullptr; }
        auto p = std::make_shared<Plan>();
        why = build_lt_plan(h_, g, al, *p);
        if (prev != g.device && cudaSetDevice(prev) != cudaSuccess) { why = Status::ERROR; return nullptr; }        // the caller's current device is restored
        if (why != Status::OK) return nullptr;
        return p;
    }

    Status run(Plan& p, const LtArgs& la, const void* x, const void* w, void* y, void* ws, size_t wsBytes, Stream st) {
        const float alpha = 1.0f, beta = 0.0f;
        // The operand roles come from ltArgs(): A = la.a, B = la.b, C = D = la.d. Layouts were built from the same LtArgs in build_lt_plan().
        auto in = [&](LtArgs::Role r) -> const void* { return r == LtArgs::X ? x : (r == LtArgs::W ? w : y); };
        if (la.d != LtArgs::Y) return Status::ERROR;      // only y can be written
        cublasStatus_t s = cublasLtMatmul(h_, p.op, &alpha, in(la.a), p.a, in(la.b), p.b, &beta, y, p.c, y, p.d, &p.algo, ws, wsBytes, st);
        return s == CUBLAS_STATUS_SUCCESS ? Status::OK : Status::ERROR;
    }

    // True while the stream is being captured. A failed query counts as capturing: refusing to allocate is the safe answer.
    bool capturing(Stream st) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        return cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
    }

    void* alloc_workspace(size_t bytes) { void* p = nullptr; return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr; }
    void free_workspace(void* p) { if (p) cudaFree(p); }

private:
    cublasLtHandle_t h_ = nullptr;
    int device_ = -1;
};

}  // namespace hlt
