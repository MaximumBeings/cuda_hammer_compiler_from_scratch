// Chapter 42: the dispatcher core for one library GEMM contract.   120_lt_gemm_core.hpp
//
//   y[M,N] = x[M,K] * W[N,K]^T        BF16 operands, FP32 accumulation, BF16 output, alpha = 1, beta = 0, no epilogue
//
// Hammer stores tensors row-major; cuBLASLt is column-major. A row-major [N,K] weight IS a column-major [K,N] matrix with
// ld = K, so with transa = T, transb = N the library call is
//        D[N,M] (col-major, ld = ldy) = op(A)[N,K] * B[K,M],   A = W (ld = ldw),  B = x (ld = ldx),  C = D = y.
// ltArgs() below is the only place that mapping is WRITTEN, and it is a pure function so a CPU test can check it. The CPU stub
// EXECUTES the roles it is handed, so the CPU tests prove the mapping against the stub. The real backend (121) reads the same roles to
// pick its pointers and to build its layouts, but nothing on a CPU can prove that wiring: only the GPU correctness phase (A1) can.
//
// This header contains no CUDA and no cuBLASLt. A Backend supplies five operations (create a plan, run it, allocate and free a
// workspace, and describe itself); 121_lt_gemm_cublaslt.cuh is the real one, 123_lt_stub.hpp is a CPU stand-in that records every
// call and can also EXECUTE the column-major call it receives, which is how the CPU tests prove the mapping above.
//
// Rules the class enforces (each has a test in 124_lt_self_test.cc):
//   * one immutable plan per distinct key; plans_created counts them; a repeated call never creates another;
//   * the key contains the TRUE alignment of every operand (largest power of two up to 256 dividing the address and the row stride),
//     because the alignment changes which algorithms are valid;
//   * the workspace belongs to the pair (plan, stream): two streams can never share a split-K workspace;
//   * a shape the library cannot serve either returns UNSUPPORTED or takes the caller-supplied fallback; it is never silently skipped;
//   * only a DEFINITIVE "no algorithm" answer is cached as unsupported. An API failure or a failed workspace allocation returns ERROR
//     and is NOT cached, so a transient failure is retried instead of becoming a permanent answer;
//   * during stream capture the dispatcher refuses to create a plan or a workspace (it returns ERROR and counts a capture refusal):
//     creating either would call cudaMalloc or the heuristic inside a capture. The caller must warm every (key, stream) it will capture
//     BEFORE any capture starts anywhere in the process, because in global capture mode an eager cudaMalloc on any thread is itself
//     unsafe while another thread is capturing. The dispatcher cannot enforce that part; the harness reports it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace hlt {

enum class Status { OK, UNSUPPORTED, ERROR };
// Boundary probes accept only an explicit unsupported result that left storage untouched.
inline bool honest_refusal(Status status, bool output_untouched) { return status == Status::UNSUPPORTED && output_untouched; }

struct GemmDesc {
    int M = 0, N = 0, K = 0;
    int ldx = 0, ldw = 0, ldy = 0;        // leading dimensions in ELEMENTS of the row-major tensors (>= K, >= K, >= N)
    size_t workspace_bytes = 32u << 20;   // the allowance given to the library's heuristic (the same for the direct baseline)
    int device = 0;
    static GemmDesc packed(int M, int N, int K) { GemmDesc d; d.M = M; d.N = N; d.K = K; d.ldx = K; d.ldw = K; d.ldy = N; return d; }
};

// Largest power of two, at most 256, that divides both the address and the stride in bytes.
inline int true_alignment(const void* p, size_t stride_bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) | static_cast<uintptr_t>(stride_bytes);
    int al = 256;
    while (al > 1 && (a % static_cast<uintptr_t>(al)) != 0) al >>= 1;
    return al;
}
struct Alignments { int x, w, y; };      // y serves as both the C and the D operand of the library call
inline Alignments alignments_of(const GemmDesc& d, const void* x, const void* w, const void* y) {
    return {true_alignment(x, static_cast<size_t>(d.ldx) * 2), true_alignment(w, static_cast<size_t>(d.ldw) * 2), true_alignment(y, static_cast<size_t>(d.ldy) * 2)};
}

// The row-major -> column-major mapping, as plain data.
struct LtArgs {
    bool transa, transb;
    int m, n, k;
    int lda, ldb, ldd;
    // which tensor feeds which operand
    enum Role { X, W, Y } a, b, d;
};
inline LtArgs ltArgs(const GemmDesc& g) {
    LtArgs a;
    a.transa = true;  a.transb = false;
    a.m = g.N; a.n = g.M; a.k = g.K;
    a.lda = g.ldw; a.ldb = g.ldx; a.ldd = g.ldy;
    a.a = LtArgs::W; a.b = LtArgs::X; a.d = LtArgs::Y;
    return a;
}

struct Key {
    int device, M, N, K, ldx, ldw, ldy;
    size_t ws;
    int alignX, alignW, alignY;
    bool operator<(const Key& o) const {
        return std::tie(device, M, N, K, ldx, ldw, ldy, ws, alignX, alignW, alignY) < std::tie(o.device, o.M, o.N, o.K, o.ldx, o.ldw, o.ldy, o.ws, o.alignX, o.alignW, o.alignY);
    }
};
inline Key make_key(const GemmDesc& g, const Alignments& al) {
    return {g.device, g.M, g.N, g.K, g.ldx, g.ldw, g.ldy, g.workspace_bytes, al.x, al.w, al.y};
}

struct Stats {
    long long plans_created = 0, plan_hits = 0, workspaces_created = 0, unsupported = 0, fallbacks = 0;
    long long errors = 0, alloc_failures = 0, capture_refusals = 0;
};

// Backend requirements:
//   using Plan;  using Stream;                                    (Stream must be copyable and comparable with <)
//   std::shared_ptr<Plan> create(const GemmDesc&, const Alignments&, Status& why)
//        a plan, or nullptr with why = UNSUPPORTED (the library answered: no algorithm for this key; cached) or why = ERROR (an API
//        call failed; not cached)
//   Status run(Plan&, const LtArgs&, const void* x, const void* w, void* y, void* workspace, size_t workspace_bytes, Stream)
//   void* alloc_workspace(size_t);  void free_workspace(void*);          nullptr = allocation failed (not cached)
//   bool capturing(Stream)                                               true if the stream is being captured (or the query failed)
template <class Backend>
class Dispatcher {
public:
    using Stream = typename Backend::Stream;
    using Fallback = std::function<Status(const GemmDesc&, const void* x, const void* w, void* y, Stream)>;

    explicit Dispatcher(Backend& b, Fallback fb = nullptr) : be_(b), fallback_(std::move(fb)) {}
    ~Dispatcher() { for (auto& kv : ws_) be_.free_workspace(kv.second.first); }

    Status gemm(const GemmDesc& g, const void* x, const void* w, void* y, Stream st) {
        if (g.M <= 0 || g.N <= 0 || g.K <= 0 || g.ldx < g.K || g.ldw < g.K || g.ldy < g.N || g.device < 0 || !x || !w || !y) return Status::ERROR;
        const Alignments al = alignments_of(g, x, w, y);
        const Key key = make_key(g, al);
        std::shared_ptr<typename Backend::Plan> plan;
        void* ws = nullptr;
        bool unsupported = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = plans_.find(key);
            if (it != plans_.end()) { plan = it->second; ++stats_.plan_hits; }
            else {
                if (be_.capturing(st)) { ++stats_.capture_refusals; return Status::ERROR; }
                Status why = Status::UNSUPPORTED;
                plan = be_.create(g, al, why);
                ++stats_.plans_created;
                if (!plan && why == Status::ERROR) { ++stats_.errors; return Status::ERROR; }   // an API failure is not an answer: do not cache it
                plans_.emplace(key, plan);        // a nullptr plan is cached too: "no algorithm" is an answer, not a reason to ask again
            }
            if (!plan) { unsupported = true; ++stats_.unsupported; }
            else {
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
                // Deliberately unsafe sensitivity control; never a production/timing build.
                auto wk = key;
#else
                auto wk = std::make_pair(key, st);
#endif
                auto wi = ws_.find(wk);
                if (wi == ws_.end()) {
                    if (be_.capturing(st)) { ++stats_.capture_refusals; return Status::ERROR; }
                    void* p = be_.alloc_workspace(g.workspace_bytes);
                    if (!p && g.workspace_bytes != 0) { ++stats_.alloc_failures; return Status::ERROR; }
                    wi = ws_.emplace(wk, std::make_pair(p, g.workspace_bytes)).first;
                    ++stats_.workspaces_created;
                }
                ws = wi->second.first;
            }
        }
        if (unsupported) {
            if (fallback_) { { std::lock_guard<std::mutex> lock(mu_); ++stats_.fallbacks; } return fallback_(g, x, w, y, st); }
            return Status::UNSUPPORTED;
        }
        return be_.run(*plan, ltArgs(g), x, w, y, ws, g.workspace_bytes, st);
    }
    Stats stats() const { std::lock_guard<std::mutex> lock(mu_); return stats_; }
    // The cached plan for this call's key, or nullptr if there is none (it never creates one). The GPU harness uses it to log the
    // algorithm record of the plan that is actually executing, not of a second plan built for the log.
    std::shared_ptr<typename Backend::Plan> peek(const GemmDesc& g, const void* x, const void* w, const void* y) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = plans_.find(make_key(g, alignments_of(g, x, w, y)));
        return it == plans_.end() ? nullptr : it->second;
    }

private:
    Backend& be_;
    Fallback fallback_;
    mutable std::mutex mu_;
    std::map<Key, std::shared_ptr<typename Backend::Plan>> plans_;
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
    std::map<Key, std::pair<void*, size_t>> ws_;
#else
    std::map<std::pair<Key, Stream>, std::pair<void*, size_t>> ws_;
#endif
    Stats stats_;
};

}  // namespace hlt
