// bench_common.hpp -- inputs, CPU references and tolerances shared by the GPU harness
// (111_bench_cuda.cu) and the CPU-shim test (112_shim_test.cc). Pure host C++.
//
// The reference is computed in double precision on the host, from the same deterministic inputs
// the kernels see. A system is "correct" only if every output element is within tolerance; the
// harness refuses to report a timing as valid for a plan that fails this check.
#pragma once
#include <cmath>
#include <ostream>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct HostInputs { std::map<std::string, std::vector<float>> arrays; };

// Deterministic xorshift in [-1, 1): identical on every machine, so logs are reproducible.
inline std::vector<float> benchVector(long long n, uint64_t seed) {
    std::vector<float> v(static_cast<size_t>(n));
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (auto& x : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x = static_cast<float>(static_cast<double>(s >> 11) / 9007199254740992.0 * 2.0 - 1.0);
    }
    return v;
}

inline HostInputs makeInputs(const std::string& workload, long long n) {
    HostInputs in;
    if (workload == "diamond") { in.arrays["a"] = benchVector(n, 1); in.arrays["b"] = {0.5f}; }
    else if (workload == "chain8") { in.arrays["a"] = benchVector(n, 1); in.arrays["b"] = {0.5f}; in.arrays["c"] = benchVector(n, 2); }
    else if (workload == "sumchain") { in.arrays["a"] = benchVector(n, 1); in.arrays["c"] = benchVector(n, 2); }
    else if (workload == "meancenter") { in.arrays["x"] = benchVector(n, 3); for (auto& v : in.arrays["x"]) v += 0.5f; in.arrays["inv"] = {static_cast<float>(1.0 / static_cast<double>(n))}; in.arrays["neg"] = {-1.0f}; }
    else if (workload == "stream") { in.arrays["x"] = benchVector(n, 4); }
    return in;
}

// Sizes used for the small-n correctness probe (run untimed before any timing, on the GPU and in the shim).
// At large n, diamond's output is dominated by the sum s (~0.8 n), so an error in its elementwise term t5*b is
// below fp32 resolution of the output and below any sane tolerance; at n = 256 that term is visible. 259 is not a
// multiple of four, so the scalar (lane1) paths are executed on the GPU too.
inline const long long* probeSizes() { static const long long p[2] = {256, 259}; return p; }
inline int probeSizeCount() { return 2; }

inline long long expectedOutputCount(const std::string& workload, long long n) {
    return (workload == "sumchain") ? 1 : n;
}

inline std::vector<double> referenceOutput(const std::string& workload, const HostInputs& in, long long n) {
    std::vector<double> y;
    auto relu = [](double v) { return v > 0.0 ? v : 0.0; };
    if (workload == "diamond") {
        const auto& a = in.arrays.at("a"); double b = in.arrays.at("b")[0];
        auto t5 = [&](long long i) { return ((relu(a[static_cast<size_t>(i)]) * b) + b) * b + b; };
        double s = 0.0;
        for (long long i = 0; i < n; ++i) s += t5(i);
        y.resize(static_cast<size_t>(n));
        for (long long i = 0; i < n; ++i) y[static_cast<size_t>(i)] = s + t5(i) * b;
    } else if (workload == "chain8") {
        const auto& a = in.arrays.at("a"); const auto& c = in.arrays.at("c"); double b = in.arrays.at("b")[0];
        y.resize(static_cast<size_t>(n));
        for (long long i = 0; i < n; ++i) {
            double t3 = relu(a[i] * b + c[i]);
            double t6 = relu(t3 * b + c[i]);
            y[i] = t6 * b + c[i];
        }
    } else if (workload == "sumchain") {
        const auto& a = in.arrays.at("a"); const auto& c = in.arrays.at("c");
        double s = 0.0;
        for (long long i = 0; i < n; ++i) s += relu(static_cast<double>(a[i]) * c[i] + a[i]) * c[i];
        y.assign(1, s);
    } else if (workload == "meancenter") {
        const auto& x = in.arrays.at("x"); double inv = in.arrays.at("inv")[0], neg = in.arrays.at("neg")[0];
        double s = 0.0;
        for (long long i = 0; i < n; ++i) s += x[i];
        double nm = (s * inv) * neg;
        y.resize(static_cast<size_t>(n));
        for (long long i = 0; i < n; ++i) y[i] = x[i] + nm;
    } else if (workload == "stream") {
        const auto& x = in.arrays.at("x");
        y.assign(x.begin(), x.end());
    }
    return y;
}

// Sum of |terms| of the scalar reduction (sumchain), the natural scale of its rounding error. 0 for other workloads.
inline double referenceAbsSum(const std::string& workload, const HostInputs& in, long long n) {
    if (workload != "sumchain") return 0.0;
    const auto& a = in.arrays.at("a"); const auto& c = in.arrays.at("c");
    double s = 0.0;
    for (long long i = 0; i < n; ++i) { double v = static_cast<double>(a[i]) * c[i] + a[i]; s += std::fabs((v > 0.0 ? v : 0.0) * c[i]); }
    return s;
}

// JSON has no NaN/Inf: a non-finite error is written as null (the collector reads null as "incorrect, error unbounded").
struct JNum { double v; };
inline std::ostream& operator<<(std::ostream& o, JNum j) { if (std::isfinite(j.v)) o << j.v; else o << "null"; return o; }

// Result of comparing a device result to the reference.
struct CheckResult { bool ok; double worstRel; long long worstIndex; };

// absScale > 0 marks a scalar reduction: its error is judged against the sum of |terms| (2e-5 of it), not against
// the value of the sum, so a kernel that silently drops a few thousand terms cannot hide inside the tolerance.
constexpr double kTolerance = 2e-5;
inline CheckResult checkOutput(const std::vector<float>& got, const std::vector<double>& ref, double absScale = 0.0) {
    CheckResult r{true, 0.0, -1};
    if (got.size() != ref.size()) return CheckResult{false, INFINITY, -1};
    if (absScale > 0.0 && got.size() == 1) {
        if (!std::isfinite(got[0])) return CheckResult{false, INFINITY, 0};
        r.worstRel = std::fabs(static_cast<double>(got[0]) - ref[0]) / absScale; r.worstIndex = 0;
        r.ok = r.worstRel <= kTolerance;
        return r;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return CheckResult{false, INFINITY, static_cast<long long>(i)};   // NaN/Inf never passes
        double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        double rel = err / (1.0 + std::fabs(ref[i]));   // mixed absolute/relative: robust near zero
        if (!(rel <= r.worstRel)) { r.worstRel = rel; r.worstIndex = static_cast<long long>(i); }
    }
    r.ok = r.worstRel <= kTolerance;   // fp32 chains + summation order; 10x above what a correct kernel does, far below a dropped term
    return r;
}

// The minimum traffic of the best TWO-PASS (reduce, then consume) schedule for each workload, in floats per element.
// It is not an absolute lower bound: a grid-persistent kernel that keeps the data on chip across the reduction
// could move fewer (Chapter 40). It is the yardstick for "% of roofline" among schedules of this shape: a system
// that moves more is wasting bandwidth, whatever its kernel count.
//   diamond:    read a, [recompute t5], read a again, write y          -> 3   (materializing t5 costs 4+)
//   chain8:     read a, read c, write y                                -> 3
//   sumchain:   read a, read c                                         -> 2
//   meancenter: read x for the sum, read x and write y for the centre  -> 3
//   stream:     read x, write y (the copy that defines the machine's achievable bandwidth) -> 2
inline double minimumFloatsPerElem(const std::string& workload) {
    if (workload == "diamond") return 3.0;
    if (workload == "chain8") return 3.0;
    if (workload == "sumchain") return 2.0;
    if (workload == "meancenter") return 3.0;
    if (workload == "stream") return 2.0;
    return 0.0;
}
