// Chapter 42: BF16 helpers, an FP64 reference for y = x * W^T, a dtype-aware checker and a set of fixtures.   122_bf16_reference.hpp
//
// Everything here runs on a CPU. It is what a GPU result is compared with, and 124_lt_self_test.cc first proves that the checker
// itself rejects eight deliberately wrong implementations before it is trusted with a real one.
//
// Contract under test (the model-native one): BF16 operands, FP32 accumulation, one round-to-nearest-even to BF16 on the store.
// Layout: x is [M,K] row-major, W is [N,K] row-major (the nn.Linear weight), y is [M,N] row-major, y = x * W^T.
//
// Two ways of judging an output element:
//   exact      out == bf16_rne(reference) bit for bit. Used ONLY where the data are chosen so that the FP32 sum is exact (small
//              integers times powers of two), so any difference is a rounding-mode or indexing bug and never an accumulation-order effect.
//   tolerance  |out - ref| <= ulp_bf16(ref) + gamma_K * S, with S = sum_k |x_k w_k| and gamma_K = K u / (1 - K u), u = 2^-23.
//              LIMIT, measured by 124_lt_self_test.cc: at the registered K = 4096 this allowance is several BF16 steps wide on random
//              data, wide enough to accept truncated stores and BF16 partial sums. The tolerance is therefore NOT the evidence for the
//              rounding mode or the reduction scheme at the registered shapes. That evidence is exact_sampled_check() below, run on
//              small-integer data through the same plan key as the timed call.
//              Revised rulings frozen before the revised GPU run: (1) the sign of a zero result is not judged (+0 and -0 are both accepted); (2) a
//              result whose reference magnitude is below 2^-126 (a BF16 subnormal) may be returned as a zero (flush to zero) and is
//              COUNTED in CheckResult::flushed, so a library that flushes is reported, not hidden; (3) a false rejection near heavy
//              cancellation is possible (the rounding envelope is ulp(ref), not ulp(|ref| + gamma_K * S)); it errs on the side of
//              rejecting, so it can never hide a defect, and it is investigated, never "fixed" by loosening the harness.
//              The first term is an envelope for the output rounding (round-to-nearest-even needs only half of it); the second bounds the
//              FP32 accumulation error for ANY summation order. u = 2^-23 rather than 2^-24 because published studies of tensor-core
//              accumulation report truncating adds; nothing has been measured here, so choosing the looser constant now is not a loosening.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace bf16ref {

// ---------------------------------------------------------------------------------------------------------------------------
// BF16 conversions
// ---------------------------------------------------------------------------------------------------------------------------
inline float to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
inline uint32_t float_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline bool is_nan_bf16(uint16_t b) { return (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0; }

// float -> BF16, round to nearest even (the integer trick: add 0x7FFF plus the lowest kept bit, then drop 16 bits).
inline uint16_t from_float_rne(float f) {
    uint32_t u = float_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return (u & 0x007FFFFFu) ? static_cast<uint16_t>((u >> 16) | 0x0040u) : static_cast<uint16_t>(u >> 16);   // Inf stays, NaN stays quiet
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
// Wrong on purpose (used only by the tests of the checker).
inline uint16_t from_float_truncate(float f) {
    uint32_t u = float_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return from_float_rne(f);
    return static_cast<uint16_t>(u >> 16);
}
inline uint16_t from_float_half_away(float f) {     // ties go away from zero instead of to even
    uint32_t u = float_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return from_float_rne(f);
    u += 0x8000u;
    return static_cast<uint16_t>(u >> 16);
}
// Round a float to the nearest FP16 value (11 significant bits, range +-65504, overflow to Inf), returned as a float.
inline float round_to_fp16_value(float f) {
    if (!std::isfinite(f) || f == 0.0f) return f;
    const double a = std::fabs(static_cast<double>(f));
    int e = std::ilogb(a);
    if (e < -14) e = -14;                                   // FP16 subnormals share the exponent -14
    const double q = std::ldexp(1.0, e - 10);
    double r = std::nearbyint(a / q) * q;
    if (r > 65504.0) r = std::numeric_limits<double>::infinity();
    return static_cast<float>(f < 0 ? -r : r);
}

// double -> BF16 with ONE rounding (not via float, which would round twice). Round to nearest even.
inline uint16_t from_double_rne(double r) {
    if (std::isnan(r)) return 0x7FC0u;
    if (std::isinf(r)) return r > 0 ? 0x7F80u : 0xFF80u;
    if (r == 0.0) return std::signbit(r) ? 0x8000u : 0x0000u;
    const double a = std::fabs(r);
    int e = std::ilogb(a);
    if (e < -126) e = -126;                                 // BF16 subnormals share the exponent -126
    const double q = std::ldexp(1.0, e - 7);                // spacing of BF16 values in this binade
    double v = std::nearbyint(a / q) * q;                   // default rounding mode is to-nearest-even; a/q is exact (power-of-two scaling)
    const double maxbf = std::ldexp(2.0 - std::ldexp(1.0, -7), 127);
    if (v > maxbf) return r > 0 ? 0x7F80u : 0xFF80u;
    const uint16_t bits = static_cast<uint16_t>(float_bits(static_cast<float>(v)) >> 16);
    return r < 0 ? static_cast<uint16_t>(bits | 0x8000u) : bits;
}
// spacing of BF16 values around r (used by the tolerance)
inline double ulp(double r) {
    const double a = std::fabs(r);
    if (a < std::ldexp(1.0, -126)) return std::ldexp(1.0, -133);
    return std::ldexp(1.0, std::ilogb(a) - 7);
}

// ---------------------------------------------------------------------------------------------------------------------------
// The reference
// ---------------------------------------------------------------------------------------------------------------------------
struct Reference {
    std::vector<long double> y;   // exact-ish (80-bit) y = x * W^T
    std::vector<long double> S;   // sum_k |x_k w_k| for every output element
};
inline Reference reference(int M, int N, int K, const std::vector<uint16_t>& x, const std::vector<uint16_t>& w) {
    Reference R; R.y.assign(static_cast<size_t>(M) * N, 0.0L); R.S.assign(static_cast<size_t>(M) * N, 0.0L);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            long double acc = 0.0L, s = 0.0L;
            for (int k = 0; k < K; ++k) {
                const long double p = static_cast<long double>(to_float(x[static_cast<size_t>(m) * K + k])) * static_cast<long double>(to_float(w[static_cast<size_t>(n) * K + k]));
                acc += p; s += p < 0 ? -p : p;
            }
            R.y[static_cast<size_t>(m) * N + n] = acc; R.S[static_cast<size_t>(m) * N + n] = s;
        }
    return R;
}

// ---------------------------------------------------------------------------------------------------------------------------
// The checker
// ---------------------------------------------------------------------------------------------------------------------------
struct CheckResult {
    bool ok = true;
    long long bad = 0, checked = 0;
    std::string first;          // description of the first failing element
    double worstExcess = 0.0;   // worst (|out-ref| - allowed) / ulp
    long long flushed = 0;      // subnormal-magnitude references returned as zero (accepted by ruling 2, and counted)
};
constexpr double kU = 1.1920928955078125e-07;   // 2^-23
inline double gamma(int K) { const double ku = K * kU; return ku / (1.0 - ku); }

inline CheckResult check(int M, int N, int K, const std::vector<uint16_t>& out, const Reference& R, bool exact) {
    CheckResult c;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            const size_t i = static_cast<size_t>(m) * N + n;
            ++c.checked;
            const double ref = static_cast<double>(R.y[i]);
            const uint16_t o = out[i];
            bool pass;
            std::string why;
            if (std::isnan(ref)) { pass = is_nan_bf16(o); why = "reference is NaN, output is not"; }
            else if (std::isinf(ref)) { pass = (o == (ref > 0 ? 0x7F80u : 0xFF80u)); why = "reference is infinite, output differs"; }
            else if (is_nan_bf16(o)) { pass = false; why = "output is NaN (never written, or computed wrongly)"; }
            else if ((from_double_rne(ref) & 0x7FFFu) == 0x7F80u) { pass = (o == from_double_rne(ref)); why = "the sum rounds to infinity in BF16, output differs"; }
            else if (exact) { const uint16_t want = from_double_rne(ref); pass = (o == want); why = "bits differ from round-to-nearest-even of the exact sum"; }
            else if (std::fabs(ref) < std::ldexp(1.0, -126) && (o & 0x7FFFu) == 0 && ref != 0.0) { pass = true; ++c.flushed; }
            else {
                const double allowed = ulp(ref) + gamma(K) * static_cast<double>(R.S[i]);
                const double got = static_cast<double>(to_float(o));
                const double err = std::isinf(got) ? std::numeric_limits<double>::infinity() : std::fabs(got - ref);
                pass = err <= allowed;
                if (!pass) { const double ex = (err - allowed) / ulp(ref); if (ex > c.worstExcess) c.worstExcess = ex; }
                why = "error exceeds ulp + gamma_K * S";
            }
            if (!pass) {
                if (c.bad == 0) c.first = "element (" + std::to_string(m) + "," + std::to_string(n) + "): " + why + " [out=" + std::to_string(to_float(o)) + " ref=" + std::to_string(ref) + "]";
                ++c.bad; c.ok = false;
            }
        }
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------------------------------------
struct Fixture {
    std::string name;
    int M, N, K;
    bool exact;                       // judged bit for bit (data chosen so that the FP32 sum is exact)
    std::vector<uint16_t> x, w;       // x [M,K], W [N,K]
};
struct Lcg {
    uint32_t s;
    explicit Lcg(uint32_t seed) : s(seed) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s >> 8; }
    double unit() { return (next() % 20001) / 10000.0 - 1.0; }          // [-1, 1]
    int small() { return static_cast<int>(next() % 5) - 2; }              // {-2..2}
};
inline uint16_t B(double v) { return from_double_rne(v); }              // BF16 value of a double that is already representable, or its nearest

// Layout trap: asymmetric shape, small integers: every sum is exact in FP32 and in BF16, so a transposed W or a wrong
// leading dimension changes the result bit for bit.
inline Fixture layout_trap(int M, int N, int K, uint32_t seed) {
    Fixture f{"layout trap " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K), M, N, K, true, {}, {}};
    Lcg r(seed);
    f.x.resize(static_cast<size_t>(M) * K); f.w.resize(static_cast<size_t>(N) * K);
    for (auto& v : f.x) v = B(r.small());
    for (auto& v : f.w) v = B(r.small());
    return f;
}
// Rounding mode and range. K = 16 and N = 8 so a real library path (not a small-alignment fallback) is exercised.
// x row = [1, 3*2^-8, 2^-8, 2^-10, 2^8, 0, ...]. Columns of W:
//   0: 1 + 3*2^-8  (a tie between 1 + 2^-7 and 1 + 2^-6; nearest-even and half-away give 1 + 2^-6, truncation gives 1 + 2^-7)
//   1: its negative
//   2: 1 + 2^-8    (a tie between 1 and 1 + 2^-7; nearest-even and truncation give 1, half-away gives 1 + 2^-7)
//   3: its negative
//   4: the tie plus 2^-20 (just above: every nearest mode rounds up)      5: the tie minus 2^-20 (just below: every nearest mode rounds down)
//   6: 2^17 = 131072 (beyond the FP16 range, exactly representable in BF16)       7: exactly zero
// Rows: 0 = the row above; 1 = its negative; 2 = all zeros (an output that must still be overwritten); 3 = row 0 scaled by 2^-100.
inline Fixture rounding_ties() {
    Fixture f{"rounding ties and range 4x8x16", 4, 8, 16, true, {}, {}};
    const double t3 = 3.0 * std::ldexp(1.0, -8), t1 = std::ldexp(1.0, -8), e10 = std::ldexp(1.0, -10), big = 256.0;
    double row0[16] = {1.0, t3, t1, e10, big};
    f.x.assign(4 * 16, 0);
    for (int k = 0; k < 16; ++k) { f.x[0 * 16 + k] = B(row0[k]); f.x[1 * 16 + k] = B(-row0[k]); f.x[3 * 16 + k] = B(std::ldexp(row0[k], -100)); }
    double W[8][16] = {};
    W[0][0] = 1; W[0][1] = 1;
    W[1][0] = -1; W[1][1] = -1;
    W[2][0] = 1; W[2][2] = 1;
    W[3][0] = -1; W[3][2] = -1;
    W[4][0] = 1; W[4][1] = 1; W[4][3] = e10;
    W[5][0] = 1; W[5][1] = 1; W[5][3] = -e10;
    W[6][4] = 512.0;
    f.w.assign(8 * 16, 0);
    for (int n = 0; n < 8; ++n) for (int k = 0; k < 16; ++k) f.w[n * 16 + k] = B(W[n][k]);
    return f;
}
// The round-to-infinity edge. The largest finite BF16 is 255 * 2^120. x = [255, 1, 1, 0...], columns of W:
//   0: 255 * 2^120                 -> the largest finite BF16
//   1: 255.5 * 2^120               -> a tie between 255 * 2^120 (odd mantissa) and 2^128, so it rounds to +Inf
//   2: 255.25 * 2^120              -> just below the tie: stays 255 * 2^120
//   3: -255.5 * 2^120              -> -Inf
inline Fixture overflow_edge() {
    Fixture f{"overflow edge 1x8x16", 1, 8, 16, true, {}, {}};
    f.x.assign(16, 0); f.x[0] = B(255.0); f.x[1] = B(1.0); f.x[2] = B(1.0);
    double W[8][16] = {};
    W[0][0] = std::ldexp(1.0, 120);
    W[1][0] = std::ldexp(1.0, 120); W[1][1] = std::ldexp(1.0, 119);
    W[2][0] = std::ldexp(1.0, 120); W[2][2] = std::ldexp(1.0, 118);
    W[3][0] = -std::ldexp(1.0, 120); W[3][1] = -std::ldexp(1.0, 119);
    f.w.assign(8 * 16, 0);
    for (int n = 0; n < 8; ++n) for (int k = 0; k < 16; ++k) f.w[n * 16 + k] = B(W[n][k]);
    return f;
}
// Random BF16 data: judged by the tolerance.
inline Fixture random_fixture(int M, int N, int K, uint32_t seed, const std::string& tag) {
    Fixture f{tag + " " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K), M, N, K, false, {}, {}};
    Lcg r(seed);
    f.x.resize(static_cast<size_t>(M) * K); f.w.resize(static_cast<size_t>(N) * K);
    for (auto& v : f.x) v = B(r.unit());
    for (auto& v : f.w) v = B(r.unit());
    return f;
}
// Cancellation: +-2^20 at the two ends, small INTEGERS between, W all ones. Every partial sum is an integer below 2^24, so the FP32 sum is
// exact in ANY order and the fixture is judged bit for bit: a library that loses the small terms next to 2^20 (a narrower accumulator, or a
// reduction through BF16) cannot hide behind the tolerance. (With random middle terms the allowance is about one thousand and the fixture
// could not fail; that version was replaced.)
inline Fixture cancellation(int K) {
    Fixture f{"cancellation K=" + std::to_string(K), 2, 8, K, true, {}, {}};
    Lcg r(77);
    f.x.assign(static_cast<size_t>(2) * K, 0); f.w.assign(static_cast<size_t>(8) * K, 0);
    for (int m = 0; m < 2; ++m) for (int k = 0; k < K; ++k) f.x[static_cast<size_t>(m) * K + k] = B(r.small());
    for (int m = 0; m < 2; ++m) { f.x[static_cast<size_t>(m) * K] = B(std::ldexp(1.0, 20)); f.x[static_cast<size_t>(m) * K + K - 1] = B(-std::ldexp(1.0, 20)); }
    for (int n = 0; n < 8; ++n) for (int k = 0; k < K; ++k) f.w[static_cast<size_t>(n) * K + k] = B(1.0);
    return f;
}
// All terms equal: the sum is exactly K (4096 is a power of two, so it is exact in BF16 too). Judged by tolerance.
inline Fixture all_ones(int K) {
    Fixture f{"all ones K=" + std::to_string(K), 2, 8, K, false, {}, {}};
    f.x.assign(static_cast<size_t>(2) * K, B(1.0)); f.w.assign(static_cast<size_t>(8) * K, B(1.0));
    return f;
}
// Specials: NaN and Inf propagate as in the reference, Inf * 0 is NaN, subnormal operands (flush to zero permitted and counted, ruling 2).
// Row 3 is all -0: the reference is +0 and the sign of a zero is NOT judged (ruling 1), so that row only checks that the result is a zero.
inline Fixture specials() {
    Fixture f{"specials 6x4x16", 6, 4, 16, false, {}, {}};
    f.x.assign(6 * 16, B(1.0)); f.w.assign(4 * 16, B(1.0));
    f.x[0 * 16 + 3] = 0x7FC0u;                    // row 0 contains a NaN
    f.x[1 * 16 + 5] = 0x7F80u;                    // row 1 contains +Inf (times positive w = +Inf)
    f.x[2 * 16 + 5] = 0x7F80u; f.w[2 * 16 + 5] = 0x0000u;   // row 2 x column 2: Inf * 0 = NaN
    for (int k = 0; k < 16; ++k) f.x[3 * 16 + k] = 0x8000u;  // row 3: all -0 (the result is a zero; its sign is not judged)
    for (int k = 0; k < 16; ++k) f.x[4 * 16 + k] = 0x0001u;  // row 4: BF16 subnormal operands
    for (int k = 0; k < 16; ++k) f.x[5 * 16 + k] = B(std::ldexp(1.0, 126));   // row 5: 16 * 2^126 * 1 = 2^130: overflows BF16 -> Inf
    return f;
}
// ---------------------------------------------------------------------------------------------------------------------------
// Exact check at ANY shape, on sampled elements: small-integer data (values 0..3), so every FP32 partial sum is an integer below 2^24 and
// the result is exact in ANY summation order. The expected output is the nearest-even BF16 of that exact integer, bit for bit. At K = 4096
// the sums reach tens of thousands, far above 256, so most of them are NOT representable in BF16: a truncating store, a half-away store, a
// reduction through BF16 partial sums and an FP16 store all change bits. The sampled set always contains whole rows, so it contains
// hundreds of exact ties; the result reports how many, so "no tie was exercised" is visible, not silent.
// ---------------------------------------------------------------------------------------------------------------------------
// The values come from a hash of the index, not from the low bits of the LCG above: the low bits of a power-of-two-modulus LCG repeat with a
// short period (a first version of this function produced identical partial sums in every quarter of K and an all-equal output).
inline uint32_t hash32(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; x ^= x >> 31;
    return static_cast<uint32_t>(x >> 32);
}
inline void fill_small_ints(std::vector<uint16_t>& v, size_t n, uint32_t seed) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = B(static_cast<double>(hash32((static_cast<uint64_t>(seed) << 40) ^ i) % 4));
}
struct ExactResult {
    bool ok = true;
    long long checked = 0, bad = 0, inexact = 0;   // inexact: the exact sum is not representable in BF16 (rounding is visible)
    long long ties = 0, tiesSeparatingHalfAway = 0;  // exact ties; ties where half-away would differ from nearest-even
    std::string first;
};
inline std::vector<std::pair<int, int>> sampled_positions(int M, int N, uint64_t seed, int random_count) {
    std::vector<std::pair<int, int>> pos;
    uint64_t s = seed;
    for (int i = 0; i < random_count; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; const uint64_t idx = s % (static_cast<uint64_t>(M) * N); pos.push_back({static_cast<int>(idx / N), static_cast<int>(idx % N)}); }
    for (int n = 0; n < N; ++n) { pos.push_back({0, n}); pos.push_back({M - 1, n}); }
    return pos;
}
// got is the [M,N] row-major output; x and w are small-integer BF16 data ([M,K] and [N,K]).
inline ExactResult exact_sampled_check(int M, int N, int K, const std::vector<uint16_t>& x, const std::vector<uint16_t>& w, const std::vector<uint16_t>& got,
                                       const std::vector<std::pair<int, int>>& pos) {
    ExactResult r;
    for (const auto& p : pos) {
        long long sum = 0;
        for (int k = 0; k < K; ++k) sum += static_cast<long long>(to_float(x[static_cast<size_t>(p.first) * K + k])) * static_cast<long long>(to_float(w[static_cast<size_t>(p.second) * K + k]));
        const uint16_t want = from_double_rne(static_cast<double>(sum));
        const uint16_t o = got[static_cast<size_t>(p.first) * N + p.second];
        ++r.checked;
        if (static_cast<double>(to_float(want)) != static_cast<double>(sum)) {
            ++r.inexact;
            // a tie: the exact value lies exactly halfway between the two neighbouring BF16 values
            const double lo = static_cast<double>(to_float(from_float_truncate(static_cast<float>(sum))));
            const double hi = lo + ulp(static_cast<double>(sum));
            if (static_cast<double>(sum) - lo == hi - static_cast<double>(sum)) {
                ++r.ties;
                if (from_float_half_away(static_cast<float>(sum)) != want) ++r.tiesSeparatingHalfAway;
            }
        }
        if (o != want) { if (r.bad == 0) r.first = "element (" + std::to_string(p.first) + "," + std::to_string(p.second) + "): exact sum " + std::to_string(sum) + ", wanted bits " + std::to_string(want) + ", got " + std::to_string(o); ++r.bad; r.ok = false; }
    }
    return r;
}
inline std::vector<Fixture> all_fixtures() {
    std::vector<Fixture> v;
    v.push_back(layout_trap(3, 40, 24, 1));
    v.push_back(layout_trap(7, 72, 136, 2));
    v.push_back(rounding_ties());
    v.push_back(overflow_edge());
    v.push_back(cancellation(4096));
    v.push_back(all_ones(4096));
    for (int m : {1, 2, 7, 17, 65}) v.push_back(random_fixture(m, 72, 264, 100 + m, "ragged M"));
    v.push_back(random_fixture(17, 136, 520, 9, "ragged"));
    v.push_back(specials());
    return v;
}

}  // namespace bf16ref
