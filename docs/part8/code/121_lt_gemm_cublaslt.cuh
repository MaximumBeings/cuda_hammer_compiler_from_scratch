// Chapter 42: the real cuBLASLt backend for hlt::Dispatcher.   121_lt_gemm_cublaslt.cuh
//
// One plan = one matmul descriptor + four matrix layouts + the algorithm the library's heuristic returned for THIS key. The plan is
// built once and is immutable; run() only calls cublasLtMatmul. The same algorithm search (same preference attributes) is used by
// the direct baseline in 125_bench_lt_projection.cu, so a difference between the two arms cannot come from a different algorithm choice.
//
// Contract with the dispatcher (see 120_lt_gemm_core.hpp):  Plan, Stream, create, run, alloc_workspace, free_workspace.
// Nothing here has been executed on a GPU in this repository's CPU stage; the file is compile-checked for sm_90 only.
#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include "120_lt_gemm_core.hpp"

namespace hlt {

#define HLT_CHECK_LT(call) do { cublasStatus_t s_ = (call); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", static_cast<int>(s_), __FILE__, __LINE__); return nullptr; } } while (0)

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
// Returns false when the library has no algorithm for this key (the dispatcher turns that into UNSUPPORTED or the fallback).
inline bool build_lt_plan(cublasLtHandle_t h, const GemmDesc& g, const Alignments& al, LtPlan& p) {
    const LtArgs la = ltArgs(g);
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    const cublasOperation_t ta = la.transa ? CUBLAS_OP_T : CUBLAS_OP_N, tb = la.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS) return false;
    // A is stored as [k x m] column-major when transposed (that is the row-major [N,K] weight), B as [k x n].
    const uint64_t aRows = la.transa ? la.k : la.m, aCols = la.transa ? la.m : la.k;
    const uint64_t bRows = la.transb ? la.n : la.k, bCols = la.transb ? la.k : la.n;
    if (cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, aRows, aCols, la.lda) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, bRows, bCols, la.ldb) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.d, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return false;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    bool ok = true;
    const uint64_t ws = g.workspace_bytes;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS;
    // TRUE alignment of each operand (part of the dispatcher's key); y feeds both C and D.
    const uint32_t aA = al.w, aB = al.x, aC = al.y, aD = al.y;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aA, sizeof(aA)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &aB, sizeof(aB)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &aC, sizeof(aC)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &aD, sizeof(aD)) == CUBLAS_STATUS_SUCCESS;
    // Split-K is allowed, but only schemes that keep the FP32 error model: NONE or COMPUTE_TYPE. REDUCTION_SCHEME_INPLACE would
    // accumulate partial sums in the BF16 output and void the tolerance model of Chapter 42, so it is excluded.
    const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t res{};
    int found = 0;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.d, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulPreferenceDestroy(pref);
    if (!ok || found < 1 || res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > g.workspace_bytes) return false;
    p.algo = res.algo;
    p.workspaceNeeded = res.workspaceSize;
    return true;
}

class CublasLtBackend {
public:
    using Plan = LtPlan;
    using Stream = cudaStream_t;

    CublasLtBackend() { if (cublasLtCreate(&h_) != CUBLAS_STATUS_SUCCESS) h_ = nullptr; }
    ~CublasLtBackend() { if (h_) cublasLtDestroy(h_); }
    CublasLtBackend(const CublasLtBackend&) = delete;
    CublasLtBackend& operator=(const CublasLtBackend&) = delete;
    bool ok() const { return h_ != nullptr; }
    cublasLtHandle_t handle() const { return h_; }

    std::shared_ptr<Plan> create(const GemmDesc& g, const Alignments& al) {
        if (!h_) return nullptr;
        cudaSetDevice(g.device);
        auto p = std::make_shared<Plan>();
        if (!build_lt_plan(h_, g, al, *p)) return nullptr;
        return p;
    }

    Status run(Plan& p, const LtArgs&, const void* x, const void* w, void* y, void* ws, size_t wsBytes, Stream st) {
        const float alpha = 1.0f, beta = 0.0f;
        // A = W, B = x, C = D = y: the roles fixed by ltArgs() and by the layouts built in build_lt_plan().
        cublasStatus_t s = cublasLtMatmul(h_, p.op, &alpha, w, p.a, x, p.b, &beta, y, p.c, y, p.d, &p.algo, ws, wsBytes, st);
        return s == CUBLAS_STATUS_SUCCESS ? Status::OK : Status::ERROR;
    }

    void* alloc_workspace(size_t bytes) { void* p = nullptr; return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr; }
    void free_workspace(void* p) { if (p) cudaFree(p); }

private:
    cublasLtHandle_t h_ = nullptr;
};

}  // namespace hlt
