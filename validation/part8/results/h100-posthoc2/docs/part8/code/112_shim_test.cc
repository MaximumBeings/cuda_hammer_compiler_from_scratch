// Chapter 36: correctness before speed -- run every Part 8 kernel on the CPU through cuda_shim.hpp.
// 112_shim_test.cc
//
// Executes every generated Hammer plan and every hand-written baseline (with real thread-level
// __syncthreads, shared memory, warp shuffles and atomics) and compares each output with a
// double-precision host reference. This proves the KERNEL LOGIC. It says nothing about speed and
// is no substitute for the same check on a GPU (111_bench_cuda.cu repeats it before timing).
//
// Build: ./hammer_bench_codegen --out generated --v1-sizes 4096,4099
//        g++ -std=c++17 -O2 -pthread -I. -Igenerated 112_shim_test.cc -o shim_test
// Run:   ./shim_test
#include "cuda_shim.hpp"
#include "bench_common.hpp"
#include "hammer_registry.cuh"
#include "hand_kernels.cuh"
#include "bench_runtime.hpp"
#include <cstring>

int main() {
    // 256 and 259 are the small-n probe sizes (the GPU harness repeats them untimed): there the elementwise term of
    // diamond's output is still visible. 4096 and 4099 are multiples of 4 (float4 path) and ragged (scalar path).
    const long long sizes[] = {256, 259, 4096, 4099};
    int tested = 0, failed = 0;
    std::printf("=== Chapter 36: CPU-shim correctness run ===\n\n");
    std::printf("%-30s %7s %-14s %-9s %s\n", "plan", "n", "mode", "kernels", "worst-rel-error  result");
    for (long long n : sizes) {
        std::vector<const HammerPlan*> all;
        for (int i = 0; i < hammer_num_plans; ++i) all.push_back(&hammer_plans[i]);
        for (int i = 0; i < hand_num_plans; ++i) all.push_back(&hand_plans[i]);
        for (const HammerPlan* p : all) {
            if (p->fixedN != 0 && p->fixedN != n) continue;
            if (std::string(p->workload) == "stream" && (n & 3)) continue;
            HostInputs in = makeInputs(p->workload, n);
            PlanInstance inst;
            std::string err = instantiate(*p, n, in, inst);
            if (!err.empty()) { std::printf("%-30s %7lld SETUP FAILED: %s\n", p->id, n, err.c_str()); ++failed; continue; }
            runTwiceForCheck(*p, inst, n);
            CheckResult r = checkOutput(readOutput(inst), referenceOutput(p->workload, in, n), referenceAbsSum(p->workload, in, n));
            std::printf("%-30s %7lld %-14s %-9d %.3e        %s\n", p->id, n, p->mode, p->kernels, r.worstRel, r.ok ? "PASS" : "FAIL");
            ++tested; if (!r.ok) ++failed;
            releaseInstance(inst);
        }
    }
    // Rematerialization (Chapter 41) must change the schedule and nothing else: on the shim, where blocks run in a fixed order,
    // a remat plan's output is bitwise identical to the same workload's fused_v2 output.
    int bitwiseChecked = 0;
    for (long long n : sizes) {
        for (int i = 0; i < hammer_num_plans; ++i) {
            const HammerPlan* rp = &hammer_plans[i];
            // fused_v2_remat must equal fused_v2; the reverse-order variant (post-hoc 2) must equal fused_v2_remat: the order of the visits
            // changes, the per-element arithmetic does not, and the sum kernel is untouched, so on the shim the output is bitwise equal.
            const std::string rmode = rp->mode;
            if (rmode != "fused_v2_remat" && rmode != "fused_v2_remat_rev") continue;
            const std::string twinMode = (rmode == "fused_v2_remat") ? "fused_v2" : "fused_v2_remat";
            const HammerPlan* base = nullptr;
            for (int j = 0; j < hammer_num_plans; ++j)
                if (std::string(hammer_plans[j].workload) == rp->workload && std::string(hammer_plans[j].mode) == twinMode) base = &hammer_plans[j];
            if (!base) { std::printf("%s has no %s twin\n", rp->id, twinMode.c_str()); ++failed; continue; }
            HostInputs in = makeInputs(rp->workload, n);
            PlanInstance ia, ib;
            std::string ea = instantiate(*base, n, in, ia), eb = instantiate(*rp, n, in, ib);
            if (!ea.empty() || !eb.empty()) { std::printf("bitwise setup failed\n"); ++failed; continue; }
            runTwiceForCheck(*base, ia, n); runTwiceForCheck(*rp, ib, n);
            std::vector<float> ya = readOutput(ia), yb = readOutput(ib);
            const bool same = ya.size() == yb.size() && std::memcmp(ya.data(), yb.data(), ya.size() * sizeof(float)) == 0;
            std::printf("%-30s %7lld bitwise identical to %s: %s\n", rp->id, n, twinMode.c_str(), same ? "yes" : "NO");
            ++bitwiseChecked; if (!same) ++failed;
            releaseInstance(ia); releaseInstance(ib);
        }
    }
    std::printf("\n%d plan runs, %d failed\n", tested, failed);
    return failed ? 1 : 0;
}
