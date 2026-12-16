// Chapter 42: CPU tests for the BF16 reference, the checker and the dispatcher.   124_lt_self_test.cc
//
//   Build: g++ -std=c++17 -O2 -pthread -I. 124_lt_self_test.cc -o lt_self_test
//   Run:   ./lt_self_test            (prints one line per check and a final "N runs, M failed")
//
// Groups: (1) hand-computed BF16 facts; (2) the TESTS OF THE TESTER: the checker is run on a correct naive implementation, which
// must pass every fixture, and on eight deliberately wrong ones, each of which must be rejected by at least one fixture; (2b) the same
// at the REGISTERED K = 4096 with the exact small-integer check, including a BF16-partial split-K, plus a recorded limit of the
// tolerance at that K; (3) the dispatcher driven end to end through the stub, which executes the column-major call it is given;
// (4) the plan cache, the per-stream workspace, the alignment key and thread safety; (4b) failure handling: a failed allocation or an
// API error is never cached, and nothing is created while a stream is being captured; (5) the tolerance at a small K.
// Not covered here: the real backend (121) is compile-checked only. Its use of the operand roles is verified by the GPU correctness phase.
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>
#include "120_lt_gemm_core.hpp"
#include "122_bf16_reference.hpp"
#include "123_lt_stub.hpp"

using namespace bf16ref;
static int g_runs = 0, g_failed = 0;
static void report(const std::string& name, bool ok, const std::string& detail = "") {
    ++g_runs; if (!ok) ++g_failed;
    std::printf("%-86s %s%s%s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.empty() ? "" : "  ", detail.c_str());
}

// ----- a naive implementation with an optional deliberate bug -----
enum class Bug { None, Truncate, HalfAway, Fp16, TransposeW, DropK, WrongLd, FirstRowUnwritten, Bf16Accum };
static const char* bugName(Bug b) {
    switch (b) {
        case Bug::None: return "correct";
        case Bug::Truncate: return "truncation instead of round-to-nearest-even";
        case Bug::HalfAway: return "round-half-away instead of round-to-nearest-even";
        case Bug::Fp16: return "FP16 rounding instead of BF16";
        case Bug::TransposeW: return "W read as [K,N] instead of [N,K]";
        case Bug::DropK: return "the last K term is dropped";
        case Bug::WrongLd: return "wrong leading dimension for W";
        case Bug::FirstRowUnwritten: return "row 0 is never written";
        case Bug::Bf16Accum: return "accumulation in BF16 instead of FP32";
    }
    return "?";
}
static std::vector<uint16_t> naive(const Fixture& f, Bug bug) {
    std::vector<uint16_t> out(static_cast<size_t>(f.M) * f.N, 0x7FC0u);   // NaN canary: an element never written stays NaN
    for (int m = 0; m < f.M; ++m) {
        if (bug == Bug::FirstRowUnwritten && m == 0) continue;
        for (int n = 0; n < f.N; ++n) {
            float acc = 0.0f;
            const int kEnd = (bug == Bug::DropK) ? f.K - 1 : f.K;
            for (int k = 0; k < kEnd; ++k) {
                size_t wi = static_cast<size_t>(n) * f.K + k;
                if (bug == Bug::TransposeW) wi = static_cast<size_t>(k) * f.N + n;
                if (bug == Bug::WrongLd) wi = (static_cast<size_t>(n) * (f.K + 1) + k) % f.w.size();
                acc += to_float(f.x[static_cast<size_t>(m) * f.K + k]) * to_float(f.w[wi]);
                if (bug == Bug::Bf16Accum) acc = to_float(from_float_rne(acc));
            }
            uint16_t o;
            switch (bug) {
                case Bug::Truncate: o = from_float_truncate(acc); break;
                case Bug::HalfAway: o = from_float_half_away(acc); break;
                case Bug::Fp16: o = from_float_rne(round_to_fp16_value(acc)); break;
                default: o = from_float_rne(acc);
            }
            out[static_cast<size_t>(m) * f.N + n] = o;
        }
    }
    return out;
}

int main() {
    std::printf("=== Chapter 42: BF16 reference, checker and dispatcher (CPU) ===\n\n");

    // ---------------- 1. hand-computed facts ----------------
    const float tie3 = 1.0f + 3.0f * std::ldexp(1.0f, -8);   // between 1 + 2^-7 (0x3F81, odd) and 1 + 2^-6 (0x3F82, even)
    const float tie1 = 1.0f + std::ldexp(1.0f, -8);          // between 1 (0x3F80, even) and 1 + 2^-7 (0x3F81, odd)
    report("rne(1 + 3*2^-8) = 0x3F82 (ties to even, up)", from_float_rne(tie3) == 0x3F82u);
    report("truncate(1 + 3*2^-8) = 0x3F81", from_float_truncate(tie3) == 0x3F81u);
    report("half-away(1 + 3*2^-8) = 0x3F82 (agrees with nearest-even here)", from_float_half_away(tie3) == 0x3F82u);
    report("rne(1 + 2^-8) = 0x3F80 (ties to even, down)", from_float_rne(tie1) == 0x3F80u);
    report("half-away(1 + 2^-8) = 0x3F81 (separates half-away from nearest-even)", from_float_half_away(tie1) == 0x3F81u);
    report("truncate(1 + 2^-8) = 0x3F80 (agrees with nearest-even here)", from_float_truncate(tie1) == 0x3F80u);
    report("double -> BF16 equals float -> BF16 on representable ties", from_double_rne(tie3) == from_float_rne(tie3) && from_double_rne(tie1) == from_float_rne(tie1));
    report("255.5 * 2^120 rounds to +Inf, 255.25 * 2^120 stays the largest finite", from_double_rne(255.5 * std::ldexp(1.0, 120)) == 0x7F80u && from_double_rne(255.25 * std::ldexp(1.0, 120)) == 0x7F7Fu);
    report("NaN stays NaN, Inf stays Inf", is_nan_bf16(from_float_rne(std::nanf(""))) && from_float_rne(INFINITY) == 0x7F80u && from_float_rne(-INFINITY) == 0xFF80u);
    report("FP16 rounding overflows at 2^17 and keeps 65504", std::isinf(round_to_fp16_value(131072.0f)) && round_to_fp16_value(65504.0f) == 65504.0f);
    report("ulp(1) = 2^-7, ulp(2^-130) = 2^-133", ulp(1.0) == std::ldexp(1.0, -7) && ulp(std::ldexp(1.0, -130)) == std::ldexp(1.0, -133));
    {
        hlt::GemmDesc d = hlt::GemmDesc::packed(3, 40, 24);
        hlt::LtArgs a = hlt::ltArgs(d);
        report("row-major -> column-major mapping: transa=T, transb=N, m=N, n=M, k=K, lda=ldw, ldb=ldx, ldd=ldy, A=W, B=x, D=y",
               a.transa && !a.transb && a.m == 40 && a.n == 3 && a.k == 24 && a.lda == 24 && a.ldb == 24 && a.ldd == 40 &&
               a.a == hlt::LtArgs::W && a.b == hlt::LtArgs::X && a.d == hlt::LtArgs::Y);
        alignas(256) static char buf[1024];
        report("true_alignment: 256-byte base, 4096-element stride -> 256", hlt::true_alignment(buf, 8192) == 256);
        report("true_alignment: base + 2 bytes -> 2", hlt::true_alignment(buf + 2, 8192) == 2);
        report("true_alignment: aligned base, stride of 7 elements (14 bytes) -> 2", hlt::true_alignment(buf, 14) == 2);
        report("true_alignment: aligned base, stride of 8 elements (16 bytes) -> 16", hlt::true_alignment(buf, 16) == 16);
    }

    // ---------------- 2. tests of the tester ----------------
    const std::vector<Fixture> fixtures = all_fixtures();
    std::vector<Reference> refs;
    for (const Fixture& f : fixtures) refs.push_back(reference(f.M, f.N, f.K, f.x, f.w));
    {
        int bad = 0; std::string first;
        for (size_t i = 0; i < fixtures.size(); ++i) {
            CheckResult c = check(fixtures[i].M, fixtures[i].N, fixtures[i].K, naive(fixtures[i], Bug::None), refs[i], fixtures[i].exact);
            if (!c.ok) { ++bad; if (first.empty()) first = fixtures[i].name + ": " + c.first; }
        }
        report("checker accepts the correct implementation on all " + std::to_string(fixtures.size()) + " fixtures", bad == 0, first);
    }
    for (Bug bug : {Bug::Truncate, Bug::HalfAway, Bug::Fp16, Bug::TransposeW, Bug::DropK, Bug::WrongLd, Bug::FirstRowUnwritten, Bug::Bf16Accum}) {
        std::string caughtBy;
        for (size_t i = 0; i < fixtures.size() && caughtBy.empty(); ++i)
            if (!check(fixtures[i].M, fixtures[i].N, fixtures[i].K, naive(fixtures[i], bug), refs[i], fixtures[i].exact).ok) caughtBy = fixtures[i].name;
        report(std::string("checker REJECTS: ") + bugName(bug), !caughtBy.empty(), caughtBy.empty() ? "NOT CAUGHT" : "first caught by: " + caughtBy);
    }


    // ---------------- 2b. the registered K = 4096: exact small-integer data ----------------
    {
        const int M = 2, N = 256, K = 4096;
        std::vector<uint16_t> X, Wt; fill_small_ints(X, static_cast<size_t>(M) * K, 11); fill_small_ints(Wt, static_cast<size_t>(N) * K, 12);
        const auto pos = sampled_positions(M, N, 5, 0);
        enum Kind { Rne, Trunc, Half, F16, SplitBf16, AccBf16, FirstQuarterOnly };
        auto impl = [&](Kind kd) {
            std::vector<uint16_t> out(static_cast<size_t>(M) * N);
            for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
                float acc = 0.0f, part[4] = {0, 0, 0, 0};
                for (int k = 0; k < K; ++k) {
                    const float t = to_float(X[static_cast<size_t>(m) * K + k]) * to_float(Wt[static_cast<size_t>(n) * K + k]);
                    acc += t; part[k / (K / 4)] += t;
                    if (kd == AccBf16) acc = to_float(from_float_rne(acc));
                }
                uint16_t o;
                switch (kd) {
                    case Trunc: o = from_float_truncate(acc); break;
                    case Half: o = from_float_half_away(acc); break;
                    case F16: o = from_float_rne(round_to_fp16_value(acc)); break;
                    case SplitBf16: { float t = 0.0f; for (int q = 0; q < 4; ++q) t += to_float(from_float_rne(part[q])); o = from_float_rne(t); break; }
                    case FirstQuarterOnly: o = from_float_rne(part[0]); break;
                    default: o = from_float_rne(acc);
                }
                out[static_cast<size_t>(m) * N + n] = o;
            }
            return out;
        };
        const ExactResult good = exact_sampled_check(M, N, K, X, Wt, impl(Rne), pos);
        report("exact check at K=4096 accepts the correct implementation (and exercises ties and visible rounding)", good.ok && good.ties > 0 && good.tiesSeparatingHalfAway > 0 && good.inexact > good.checked / 2,
               "checked=" + std::to_string(good.checked) + " inexact=" + std::to_string(good.inexact) + " ties=" + std::to_string(good.ties) + " ties separating half-away=" + std::to_string(good.tiesSeparatingHalfAway));
        const std::pair<Kind, const char*> wrong[] = {{Trunc, "truncated store"}, {Half, "round-half-away store"}, {F16, "FP16 store"}, {SplitBf16, "split-K with BF16 partial sums"},
                                                      {AccBf16, "BF16 accumulation"}, {FirstQuarterOnly, "three quarters of K dropped"}};
        for (const auto& w : wrong) {
            const ExactResult r = exact_sampled_check(M, N, K, X, Wt, impl(w.first), pos);
            report(std::string("exact check at K=4096 REJECTS: ") + w.second, !r.ok, "bad=" + std::to_string(r.bad) + " of " + std::to_string(r.checked));
        }
        // the recorded limit: the random-data tolerance at K = 4096 is wide enough to accept truncation, so it cannot be the rounding evidence
        Fixture rf = random_fixture(4, 64, 4096, 21, "limit");
        Reference rr = reference(rf.M, rf.N, rf.K, rf.x, rf.w);
        std::vector<uint16_t> tr(static_cast<size_t>(rf.M) * rf.N);
        for (int m = 0; m < rf.M; ++m) for (int n = 0; n < rf.N; ++n) { float acc = 0.0f; for (int k = 0; k < rf.K; ++k) acc += to_float(rf.x[static_cast<size_t>(m) * rf.K + k]) * to_float(rf.w[static_cast<size_t>(n) * rf.K + k]); tr[static_cast<size_t>(m) * rf.N + n] = from_float_truncate(acc); }
        report("RECORDED LIMIT: at K=4096 on random data the tolerance ACCEPTS truncated stores (the exact check above is the rounding evidence)", check(rf.M, rf.N, rf.K, tr, rr, false).ok);
        // rulings: flush to zero of a subnormal-magnitude result is accepted and counted; zero for a normal result is rejected; the sign of zero is not judged
        const Fixture sp = specials(); const Reference sr = reference(sp.M, sp.N, sp.K, sp.x, sp.w);
        std::vector<uint16_t> so = naive(sp, Bug::None);
        std::vector<uint16_t> flushed = so; for (int n = 0; n < sp.N; ++n) flushed[static_cast<size_t>(4) * sp.N + n] = 0;
        const CheckResult cf = check(sp.M, sp.N, sp.K, flushed, sr, false);
        report("ruling: a subnormal-magnitude result returned as zero is accepted and COUNTED (4 columns flushed)", cf.ok && cf.flushed == sp.N, "flushed=" + std::to_string(cf.flushed));
        std::vector<uint16_t> zeroed = so; zeroed[static_cast<size_t>(1) * sp.N + 0] = 0;   // row 1 column 0 is +Inf in the reference
        report("ruling does not widen: zero where the reference is infinite is rejected", !check(sp.M, sp.N, sp.K, zeroed, sr, false).ok);
        std::vector<uint16_t> negz = so; for (int n = 0; n < sp.N; ++n) negz[static_cast<size_t>(3) * sp.N + n] = 0x8000u;
        report("ruling: the sign of a zero result is not judged (-0 accepted for the all -0 row)", check(sp.M, sp.N, sp.K, negz, sr, false).ok);
        const Fixture ones = all_ones(4096); const Reference orf = reference(ones.M, ones.N, ones.K, ones.x, ones.w);
        std::vector<uint16_t> zeros(static_cast<size_t>(ones.M) * ones.N, 0);
        report("ruling does not widen: an all-zero output where the reference is 4096 is rejected by the tolerance path", !check(ones.M, ones.N, ones.K, zeros, orf, false).ok);
        // the cancellation fixture can fail now
        const Fixture cf4 = cancellation(4096); const Reference cr = reference(cf4.M, cf4.N, cf4.K, cf4.x, cf4.w);
        std::vector<uint16_t> allzero(static_cast<size_t>(cf4.M) * cf4.N, 0);
        report("cancellation fixture (exact integers around 2^20) rejects an all-zero output (the random version accepted it)", !check(cf4.M, cf4.N, cf4.K, allzero, cr, cf4.exact).ok);
    }

    // ---------------- 3. the dispatcher, end to end through the stub ----------------
    auto fillCanary = [](std::vector<uint16_t>& v) { std::fill(v.begin(), v.end(), static_cast<uint16_t>(0x7FC0u)); };
    {
        hlt::StubBackend be;
        hlt::Dispatcher<hlt::StubBackend> disp(be);
        for (size_t i = 0; i < fixtures.size(); ++i) {
            const Fixture& f = fixtures[i];
            std::vector<uint16_t> y(static_cast<size_t>(f.M) * f.N); fillCanary(y);
            hlt::Status st = disp.gemm(hlt::GemmDesc::packed(f.M, f.N, f.K), f.x.data(), f.w.data(), y.data(), 0);
            const bool served = (f.K % 8 == 0 && f.N % 8 == 0);
            if (served) {
                CheckResult c = check(f.M, f.N, f.K, y, refs[i], f.exact);
                report("dispatcher -> stub (column-major execution) matches the reference: " + f.name, st == hlt::Status::OK && c.ok, c.first);
            } else {
                bool untouched = true; for (uint16_t v : y) untouched = untouched && v == 0x7FC0u;
                report("dispatcher refuses a shape the library cannot serve, output untouched: " + f.name, st == hlt::Status::UNSUPPORTED && untouched);
            }
        }
        // small-alignment shape: K = 7, N = 12
        Fixture odd = random_fixture(5, 12, 7, 31, "small-alignment");
        Reference r = reference(odd.M, odd.N, odd.K, odd.x, odd.w);
        std::vector<uint16_t> y(static_cast<size_t>(odd.M) * odd.N); fillCanary(y);
        hlt::Status st = disp.gemm(hlt::GemmDesc::packed(odd.M, odd.N, odd.K), odd.x.data(), odd.w.data(), y.data(), 0);
        report("small-alignment shape K=7, N=12 without a fallback: UNSUPPORTED, never garbage", st == hlt::Status::UNSUPPORTED);
        hlt::Dispatcher<hlt::StubBackend> withFb(be, [&](const hlt::GemmDesc& g, const void* x, const void* w, void* yy, int) {
            Fixture tmp = odd; tmp.x.assign(static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(x) + static_cast<size_t>(g.M) * g.K);
            tmp.w.assign(static_cast<const uint16_t*>(w), static_cast<const uint16_t*>(w) + static_cast<size_t>(g.N) * g.K);
            std::vector<uint16_t> o = naive(tmp, Bug::None);
            std::copy(o.begin(), o.end(), static_cast<uint16_t*>(yy));
            return hlt::Status::OK; });
        fillCanary(y);
        st = withFb.gemm(hlt::GemmDesc::packed(odd.M, odd.N, odd.K), odd.x.data(), odd.w.data(), y.data(), 0);
        report("small-alignment shape with the fallback: result matches the reference, fallbacks counted",
               st == hlt::Status::OK && check(odd.M, odd.N, odd.K, y, r, false).ok && withFb.stats().fallbacks == 1);
    }

    // padded leading dimensions: the mapping must use ldx/ldw/ldy, and must never touch the padding of y
    {
        hlt::StubBackend be;
        hlt::Dispatcher<hlt::StubBackend> disp(be);
        Fixture f = random_fixture(5, 40, 24, 77, "padded");
        Reference r = reference(f.M, f.N, f.K, f.x, f.w);
        hlt::GemmDesc d = hlt::GemmDesc::packed(f.M, f.N, f.K);
        d.ldx = f.K + 8; d.ldw = f.K + 16; d.ldy = f.N + 8;
        std::vector<uint16_t> X(static_cast<size_t>(f.M) * d.ldx, 0x7FC0u), Wp(static_cast<size_t>(f.N) * d.ldw, 0x7FC0u), Yp(static_cast<size_t>(f.M) * d.ldy, 0x7FC0u);
        for (int m = 0; m < f.M; ++m) for (int k = 0; k < f.K; ++k) X[static_cast<size_t>(m) * d.ldx + k] = f.x[static_cast<size_t>(m) * f.K + k];
        for (int n = 0; n < f.N; ++n) for (int k = 0; k < f.K; ++k) Wp[static_cast<size_t>(n) * d.ldw + k] = f.w[static_cast<size_t>(n) * f.K + k];
        hlt::Status st = disp.gemm(d, X.data(), Wp.data(), Yp.data(), 0);
        std::vector<uint16_t> y(static_cast<size_t>(f.M) * f.N);
        bool padOk = true;
        for (int m = 0; m < f.M; ++m) {
            for (int n = 0; n < f.N; ++n) y[static_cast<size_t>(m) * f.N + n] = Yp[static_cast<size_t>(m) * d.ldy + n];
            for (int n = f.N; n < d.ldy; ++n) padOk = padOk && Yp[static_cast<size_t>(m) * d.ldy + n] == 0x7FC0u;
        }
        CheckResult c = check(f.M, f.N, f.K, y, r, false);
        report("padded leading dimensions (ldx=K+8, ldw=K+16, ldy=N+8): result matches the reference", st == hlt::Status::OK && c.ok, c.first);
        report("padded leading dimensions: the padding columns of y are never written", padOk);
    }

    // ---------------- 4. plan cache, workspace, alignment key, threads ----------------
    {
        hlt::StubBackend be; be.execute = false;
        hlt::Dispatcher<hlt::StubBackend> disp(be);
        alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
        hlt::GemmDesc d = hlt::GemmDesc::packed(32, 64, 64);
        for (int i = 0; i < 1000; ++i) disp.gemm(d, X, W, Y, 0);
        report("1000 identical calls create exactly one plan (999 hits)", disp.stats().plans_created == 1 && disp.stats().plan_hits == 999, "created=" + std::to_string(disp.stats().plans_created));
        hlt::GemmDesc d2 = d; d2.ldy = 192;   // 384 bytes: the same 128-byte alignment as ldy = 64, so only the leading dimension differs
        disp.gemm(d2, X, W, Y, 0);
        report("a different leading dimension is a different key", disp.stats().plans_created == 2);
        disp.gemm(d, reinterpret_cast<const char*>(X) + 2, W, Y, 0);
        report("a 2-byte-aligned x pointer is a different key from a 256-byte-aligned one", disp.stats().plans_created == 3);
        disp.gemm(d, X, reinterpret_cast<const char*>(W) + 4, Y, 0);
        report("a 4-byte-aligned W pointer is a different key", disp.stats().plans_created == 4);
        disp.gemm(d, X, W, reinterpret_cast<char*>(Y) + 8, 0);
        report("an 8-byte-aligned y pointer is a different key", disp.stats().plans_created == 5);
        report("peek() never creates a plan, and returns the executing plan once it exists",
               disp.peek(d, X, W, Y) != nullptr && disp.stats().plans_created == 5 && disp.peek(hlt::GemmDesc::packed(16, 16, 16), X, W, Y) == nullptr && disp.stats().plans_created == 5);
        hlt::GemmDesc d3 = d; d3.workspace_bytes = 8u << 20;
        disp.gemm(d3, X, W, Y, 0);
        report("a different workspace allowance is a different key", disp.stats().plans_created == 6);
        hlt::GemmDesc bad = hlt::GemmDesc::packed(5, 12, 7);
        for (int i = 0; i < 10; ++i) disp.gemm(bad, X, W, Y, 0);
        report("an unsupported key is cached too: ten calls ask the library once", disp.stats().plans_created == 7 && disp.stats().unsupported == 10);
    }
    {
        hlt::StubBackend be; be.execute = false;
        {
            hlt::Dispatcher<hlt::StubBackend> disp(be);
            alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
            hlt::GemmDesc d = hlt::GemmDesc::packed(32, 64, 64);
            disp.gemm(d, X, W, Y, 1); disp.gemm(d, X, W, Y, 2); disp.gemm(d, X, W, Y, 1);
            void *s1a = nullptr, *s1b = nullptr, *s2 = nullptr;
            { std::lock_guard<std::mutex> lock(be.mu); s1a = be.calls[0].ws; s2 = be.calls[1].ws; s1b = be.calls[2].ws; }
            report("same plan, two streams: two different workspaces", s1a != s2);
            report("same plan, same stream: the same workspace is reused", s1a == s1b && disp.stats().workspaces_created == 2);
            bool sized = true; for (size_t b : be.workspaceAllocs) sized = sized && b == d.workspace_bytes;
            bool passed = true; for (auto& c : be.calls) passed = passed && c.wsBytes == d.workspace_bytes;
            report("the workspace allocated and the workspace passed to the library equal the allowance in the descriptor", sized && passed);
        }
        report("destroying the dispatcher frees every workspace", be.freed == static_cast<long long>(be.workspaceAllocs.size()) && be.freed == 2);
    }
    {
        hlt::StubBackend be; be.execute = false;
        hlt::Dispatcher<hlt::StubBackend> disp(be);
        alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
        hlt::GemmDesc d = hlt::GemmDesc::packed(32, 64, 64);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t) th.emplace_back([&, t] { for (int i = 0; i < 500; ++i) disp.gemm(d, X, W, Y, t % 2); });
        for (auto& t : th) t.join();
        report("four threads, 2000 calls, one key: exactly one plan, two workspaces (one per stream)", disp.stats().plans_created == 1 && disp.stats().workspaces_created == 2 && be.calls.size() == 2000,
               "created=" + std::to_string(disp.stats().plans_created) + " workspaces=" + std::to_string(disp.stats().workspaces_created));
    }

    {
        // Racing first calls: create() is held open for 20 ms, so without the cache lock every thread would miss the cache and create its own plan.
        hlt::StubBackend be; be.execute = false; be.createDelayUs = 20000;
        hlt::Dispatcher<hlt::StubBackend> disp(be);
        alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
        hlt::GemmDesc d = hlt::GemmDesc::packed(32, 64, 64);
        std::atomic<bool> go{false};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t) th.emplace_back([&] { while (!go.load()) {} disp.gemm(d, X, W, Y, 0); });
        go = true;
        for (auto& t : th) t.join();
        report("four threads race on the first call of one key: exactly one plan is created", disp.stats().plans_created == 1 && be.creates.load() == 1, "creates=" + std::to_string(be.creates.load()));
    }

    {
        hlt::StubBackend be; be.execute = false;
        hlt::Dispatcher<hlt::StubBackend> disp(be);
        alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
        auto d = hlt::GemmDesc::packed(32, 64, 64); d.ldx = 63;
        report("invalid leading dimension returns ERROR before plan creation", disp.gemm(d, X, W, Y, 0) == hlt::Status::ERROR && be.creates == 0);
        d = hlt::GemmDesc::packed(0, 64, 64);
        report("empty dimensions return ERROR before plan creation", disp.gemm(d, X, W, Y, 0) == hlt::Status::ERROR && be.creates == 0);
        d = hlt::GemmDesc::packed(32, 64, 64);
        report("null operands return ERROR before plan creation", disp.gemm(d, nullptr, W, Y, 0) == hlt::Status::ERROR && be.creates == 0);
    }

    report("an ERROR with untouched output is not an honest unsupported result", !hlt::honest_refusal(hlt::Status::ERROR, true));
    report("an unsupported result that wrote output is not an honest refusal", !hlt::honest_refusal(hlt::Status::UNSUPPORTED, false) && hlt::honest_refusal(hlt::Status::UNSUPPORTED, true));

    // Allocation failure must never enqueue a backend call with a missing nonzero workspace.
    {
        struct FailedAllocation : hlt::StubBackend {
            void* alloc_workspace(size_t) { return nullptr; }
        } be;
        be.execute = false;
        hlt::Dispatcher<FailedAllocation> disp(be);
        alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
        hlt::GemmDesc d = hlt::GemmDesc::packed(32, 64, 64);
        const auto status = disp.gemm(d, X, W, Y, 0);
        report("workspace allocation failure returns ERROR without launching", status == hlt::Status::ERROR && be.calls.empty());
        report("failed workspace allocations are not cached or counted as successful", disp.stats().workspaces_created == 0);
        d.workspace_bytes = 0;
        report("a null zero-byte workspace is valid and reaches the backend", disp.gemm(d, X, W, Y, 0) == hlt::Status::OK && be.calls.size() == 1);
    }


    // ---------------- 4b. failures are not cached; nothing is created during capture ----------------
    {
        alignas(256) static uint16_t X[64 * 64], W[64 * 64], Y[64 * 64];
        hlt::GemmDesc d = hlt::GemmDesc::packed(32, 64, 64);
        {
            hlt::StubBackend be; be.execute = false; hlt::Dispatcher<hlt::StubBackend> disp(be);
            be.failAllocs = 1;
            hlt::Status s1 = disp.gemm(d, X, W, Y, 0);
            hlt::Status s2 = disp.gemm(d, X, W, Y, 0);
            report("a failed workspace allocation returns ERROR and is NOT cached: the next call allocates and succeeds",
                   s1 == hlt::Status::ERROR && s2 == hlt::Status::OK && disp.stats().alloc_failures == 1 && disp.stats().workspaces_created == 1 && be.calls.size() == 1 && be.calls[0].ws != nullptr);
        }
        {
            hlt::StubBackend be; be.execute = false; hlt::Dispatcher<hlt::StubBackend> disp(be);
            be.failCreates = 1;
            hlt::Status s1 = disp.gemm(d, X, W, Y, 0);
            hlt::Status s2 = disp.gemm(d, X, W, Y, 0);
            report("an API error while building a plan returns ERROR and is NOT cached as unsupported: the retry builds the plan",
                   s1 == hlt::Status::ERROR && s2 == hlt::Status::OK && disp.stats().errors == 1 && disp.stats().unsupported == 0);
        }
        {
            hlt::StubBackend be; be.execute = false; hlt::Dispatcher<hlt::StubBackend> disp(be);
            be.capturingStreams.push_back(7);
            hlt::Status s1 = disp.gemm(d, X, W, Y, 7);
            report("under capture a call with no cached plan creates nothing and returns ERROR (a capture refusal)", s1 == hlt::Status::ERROR && be.creates.load() == 0 && disp.stats().capture_refusals == 1 && be.workspaceAllocs.empty());
            disp.gemm(d, X, W, Y, 3);                                  // warm the key on another stream: plan exists, no workspace for stream 7 yet
            hlt::Status s2 = disp.gemm(d, X, W, Y, 7);
            report("under capture a cached plan but no workspace for THIS stream: refused, no allocation", s2 == hlt::Status::ERROR && disp.stats().workspaces_created == 1 && disp.stats().capture_refusals == 2);
            be.capturingStreams.clear(); disp.gemm(d, X, W, Y, 7); be.capturingStreams.push_back(7);
            hlt::Status s3 = disp.gemm(d, X, W, Y, 7);
            report("under capture a warmed (plan, stream) pair runs normally with nothing created", s3 == hlt::Status::OK && disp.stats().plans_created == 1 && disp.stats().workspaces_created == 2);
        }
    }

    // ---------------- 5. the tolerance at a small K ----------------
    {
        Fixture f = random_fixture(9, 72, 264, 5, "tolerance");
        Reference r = reference(f.M, f.N, f.K, f.x, f.w);
        std::vector<uint16_t> good = naive(f, Bug::None);
        size_t big = 0; for (size_t i = 0; i < good.size(); ++i) if (std::fabs(static_cast<double>(r.y[i])) > std::fabs(static_cast<double>(r.y[big]))) big = i;
        std::vector<uint16_t> off = good; off[big] = static_cast<uint16_t>(off[big] + 3);        // three BF16 steps away: far beyond ulp + gamma_K * S here
        report("tolerance at K=264 is not too loose: an element three BF16 steps off is rejected (this does NOT transfer to K=4096)", !check(f.M, f.N, f.K, off, r, false).ok);
        std::vector<uint16_t> rev(good.size());
        for (int m = 0; m < f.M; ++m) for (int n = 0; n < f.N; ++n) {
            float acc = 0.0f;
            for (int k = f.K - 1; k >= 0; --k) acc += to_float(f.x[static_cast<size_t>(m) * f.K + k]) * to_float(f.w[static_cast<size_t>(n) * f.K + k]);
            rev[static_cast<size_t>(m) * f.N + n] = from_float_rne(acc);
        }
        report("tolerance is not too tight: a different FP32 summation order (K reversed) is accepted", check(f.M, f.N, f.K, rev, r, false).ok);
    }

    std::printf("\n%d runs, %d failed\n", g_runs, g_failed);
    return g_failed ? 1 : 0;
}
