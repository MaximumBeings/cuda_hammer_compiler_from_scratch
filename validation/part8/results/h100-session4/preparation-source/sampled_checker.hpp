#pragma once
#include "122_bf16_reference.hpp"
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

