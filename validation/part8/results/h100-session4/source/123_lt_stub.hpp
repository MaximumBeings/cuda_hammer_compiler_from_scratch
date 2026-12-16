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
    std::atomic<int> failCreates{0};     // the next N create() calls fail with an API ERROR (not "no algorithm")
    std::atomic<int> failAllocs{0};      // the next N alloc_workspace() calls return nullptr
    std::vector<int> capturingStreams;   // streams the test declares to be under capture
    std::mutex mu;
    std::vector<Call> calls;
    std::vector<size_t> workspaceAllocs;
    long long freed = 0;

    std::shared_ptr<Plan> create(const GemmDesc& g, const Alignments& al, Status& why) {
        ++creates;
        if (createDelayUs.load() > 0) std::this_thread::sleep_for(std::chrono::microseconds(createDelayUs.load()));
        if (failCreates.load() > 0) { --failCreates; why = Status::ERROR; return nullptr; }
        if (g.K % 8 != 0 || g.N % 8 != 0) { why = Status::UNSUPPORTED; return nullptr; }
        why = Status::OK;
        return std::make_shared<Plan>(Plan{g, al});
    }
    bool capturing(Stream st) {
        std::lock_guard<std::mutex> lock(mu);
        for (int s : capturingStreams) if (s == st) return true;
        return false;
    }
    void* alloc_workspace(size_t bytes) {
        if (failAllocs.load() > 0) { --failAllocs; return nullptr; }
        std::lock_guard<std::mutex> lock(mu);
        workspaceAllocs.push_back(bytes);
        return std::malloc(16);   // the stub never writes to it; the pointer's identity is what the tests compare
    }
    void free_workspace(void* p) { std::free(p); ++freed; }

    Status run(Plan& pl, const LtArgs& a, const void* x, const void* w, void* y, void* ws, size_t wsBytes, Stream st) {
        {
            std::lock_guard<std::mutex> lock(mu);
            calls.push_back({a, x, w, y, ws, wsBytes, st});
        }
        if (!execute) return Status::OK;
        auto ptr = [&](LtArgs::Role r) -> const void* { return r == LtArgs::X ? x : (r == LtArgs::W ? w : y); };
        // Every access is bounds-checked against the extent the DESCRIPTOR promises for that tensor, so a wrong mapping is reported as an
        // ERROR status (and a failed assertion in the test), never as a crash or a silent out-of-bounds read.
        const GemmDesc& g = pl.desc;
        auto extent = [&](LtArgs::Role r) -> size_t {
            return r == LtArgs::X ? static_cast<size_t>(g.M - 1) * g.ldx + g.K : (r == LtArgs::W ? static_cast<size_t>(g.N - 1) * g.ldw + g.K : static_cast<size_t>(g.M - 1) * g.ldy + g.N);
        };
        bool oob = false;
        const uint16_t* A = static_cast<const uint16_t*>(ptr(a.a));
        const uint16_t* B = static_cast<const uint16_t*>(ptr(a.b));
        uint16_t* D = static_cast<uint16_t*>(const_cast<void*>(ptr(a.d)));
        const size_t extA = extent(a.a), extB = extent(a.b), extD = extent(a.d);
        auto rd = [&](const uint16_t* P, size_t ext, size_t idx) -> uint16_t { if (idx >= ext) { oob = true; return 0; } return P[idx]; };
        // column-major: element (i, j) of a matrix with leading dimension ld lives at [i + j * ld]; op(A) is m x k, op(B) is k x n
        for (int j = 0; j < a.n && !oob; ++j)
            for (int i = 0; i < a.m && !oob; ++i) {
                float acc = 0.0f;
                for (int k = 0; k < a.k; ++k) {
                    const uint16_t av = a.transa ? rd(A, extA, k + static_cast<size_t>(i) * a.lda) : rd(A, extA, i + static_cast<size_t>(k) * a.lda);
                    const uint16_t bv = a.transb ? rd(B, extB, j + static_cast<size_t>(k) * a.ldb) : rd(B, extB, k + static_cast<size_t>(j) * a.ldb);
                    acc += bf16ref::to_float(av) * bf16ref::to_float(bv);
                }
                const size_t di = i + static_cast<size_t>(j) * a.ldd;
                if (di >= extD) { oob = true; break; }
                D[di] = bf16ref::from_float_rne(acc);
            }
        return oob ? Status::ERROR : Status::OK;
    }
};

}  // namespace hlt
