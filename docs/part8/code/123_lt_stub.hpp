// Chapter 42: a CPU stand-in for the library calls the dispatcher makes.   123_lt_stub.hpp
//
// It does three things a real library cannot do for a test: it counts plan creations and workspace allocations, it records every
// "matmul" call with the exact arguments it received, and (when execute is true) it EXECUTES that call under cuBLASLt's
// COLUMN-MAJOR semantics, in BF16 with FP32 accumulation and one round-to-nearest-even store. A dispatcher that maps a row-major
// problem onto the wrong transpose flags or leading dimensions therefore produces a wrong y here, and the checker sees it.
// The stub's "heuristic" serves a shape only if K and N are multiples of 8; the real library's answer is a GPU-side fact that the
// harness records, not something this file pretends to know.
#pragma once
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "120_lt_gemm_core.hpp"
#include "122_bf16_reference.hpp"

namespace hlt {

struct StubBackend {
    using Stream = int;
    struct Plan { GemmDesc desc; Alignments al; };
    struct Call { LtArgs args; const void* x; const void* w; void* y; void* ws; size_t wsBytes; int stream; };

    bool execute = true;
    std::atomic<int> createDelayUs{0};   // lets a test hold create() open long enough for racing threads to collide
    std::atomic<long long> creates{0};
    std::mutex mu;
    std::vector<Call> calls;
    std::vector<size_t> workspaceAllocs;
    long long freed = 0;

    std::shared_ptr<Plan> create(const GemmDesc& g, const Alignments& al) {
        ++creates;
        if (createDelayUs.load() > 0) std::this_thread::sleep_for(std::chrono::microseconds(createDelayUs.load()));
        if (g.K % 8 != 0 || g.N % 8 != 0) return nullptr;
        return std::make_shared<Plan>(Plan{g, al});
    }
    void* alloc_workspace(size_t bytes) {
        std::lock_guard<std::mutex> lock(mu);
        workspaceAllocs.push_back(bytes);
        return std::malloc(16);   // the stub never writes to it; the pointer's identity is what the tests compare
    }
    void free_workspace(void* p) { std::free(p); ++freed; }

    Status run(Plan&, const LtArgs& a, const void* x, const void* w, void* y, void* ws, size_t wsBytes, Stream st) {
        {
            std::lock_guard<std::mutex> lock(mu);
            calls.push_back({a, x, w, y, ws, wsBytes, st});
        }
        if (!execute) return Status::OK;
        auto ptr = [&](LtArgs::Role r) -> const void* { return r == LtArgs::X ? x : (r == LtArgs::W ? w : y); };
        const uint16_t* A = static_cast<const uint16_t*>(ptr(a.a));
        const uint16_t* B = static_cast<const uint16_t*>(ptr(a.b));
        uint16_t* D = static_cast<uint16_t*>(const_cast<void*>(ptr(a.d)));
        // column-major: element (i, j) of a matrix with leading dimension ld lives at [i + j * ld]; op(A) is m x k, op(B) is k x n
        for (int j = 0; j < a.n; ++j)
            for (int i = 0; i < a.m; ++i) {
                float acc = 0.0f;
                for (int k = 0; k < a.k; ++k) {
                    const uint16_t av = a.transa ? A[k + static_cast<size_t>(i) * a.lda] : A[i + static_cast<size_t>(k) * a.lda];
                    const uint16_t bv = a.transb ? B[j + static_cast<size_t>(k) * a.ldb] : B[k + static_cast<size_t>(j) * a.ldb];
                    acc += bf16ref::to_float(av) * bf16ref::to_float(bv);
                }
                D[i + static_cast<size_t>(j) * a.ldd] = bf16ref::from_float_rne(acc);
            }
        return Status::OK;
    }
};

}  // namespace hlt
