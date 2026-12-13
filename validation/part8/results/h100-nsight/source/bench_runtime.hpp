// bench_runtime.hpp -- allocate, fill, run and read back one plan. Shared by the GPU harness and
// the CPU-shim test, so the code that is tested on the CPU is the code that runs on the GPU.
// Include after hammer_registry.cuh, bench_common.hpp and (on the CPU) cuda_shim.hpp.
#pragma once
#include <string>
#include <vector>

struct PlanInstance {
    const HammerPlan* plan = nullptr;
    long long n = 0;
    std::vector<float*> d;       // one device buffer per node, in plan node order
    std::vector<long long> cnt;  // element count per node
    int outIdx = -1;
};

inline long long nodeCount(const HammerPlan& p, int i, long long n) { return p.scalesN[i] ? n : 1; }

// Returns an empty string on success, otherwise the reason.
inline std::string instantiate(const HammerPlan& p, long long n, const HostInputs& in, PlanInstance& inst) {
    inst = PlanInstance();
    inst.plan = &p; inst.n = n;
    for (int i = 0; i < p.numNodes; ++i) {
        long long c = nodeCount(p, i, n);
        float* buf = nullptr;
        if (cudaMalloc(&buf, static_cast<size_t>(c) * sizeof(float)) != cudaSuccess) return std::string("cudaMalloc failed for ") + p.names[i];
        // Inputs are uploaded below. Every other buffer starts as NaN (0xFF bytes) so a plan that forgets to write an
        // element, or to zero its own accumulator, produces NaN and fails the check instead of reading a free zero.
        cudaMemsetAsync(buf, 0xFF, static_cast<size_t>(c) * sizeof(float), nullptr);
        inst.d.push_back(buf); inst.cnt.push_back(c);
        if (p.kind[i] == 0) {
            auto it = in.arrays.find(p.names[i]);
            if (it == in.arrays.end()) return std::string("no host input named ") + p.names[i];
            if (static_cast<long long>(it->second.size()) != c) return std::string("input size mismatch for ") + p.names[i];
            if (cudaMemcpy(buf, it->second.data(), static_cast<size_t>(c) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                return std::string("upload failed for ") + p.names[i];
        }
        if (p.kind[i] == 3) inst.outIdx = i;
    }
    if (inst.outIdx < 0) return "plan has no output node";
    return "";
}

// The correctness check runs on the output of the SECOND of two consecutive runs: a plan that accumulates into a
// buffer it never re-zeroes gives the right answer once (on the NaN-prefilled buffer it fails at once, but a plan
// that zeroes only on its first launch would not) and a doubled one the second time.
inline void runTwiceForCheck(const HammerPlan& p, PlanInstance& inst, long long n) {
    p.run(inst.d.data(), n, nullptr);
    cudaDeviceSynchronize();
    p.run(inst.d.data(), n, nullptr);
}

inline void releaseInstance(PlanInstance& inst) {
    for (float* b : inst.d) cudaFree(b);
    inst.d.clear();
}

inline std::vector<float> readOutput(const PlanInstance& inst) {
    std::vector<float> out(static_cast<size_t>(inst.cnt[static_cast<size_t>(inst.outIdx)]));
    cudaMemcpy(out.data(), inst.d[static_cast<size_t>(inst.outIdx)], out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    return out;
}
