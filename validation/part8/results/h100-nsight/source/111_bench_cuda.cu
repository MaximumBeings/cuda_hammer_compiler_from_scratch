// Chapter 35: the Part 8 benchmark harness (CUDA side).
// 111_bench_cuda.cu
//
// Times, on a real GPU, every plan CUDA Hammer generated (110_hammer_bench_codegen.cc) against the
// hand-written CUDA baselines (hand_kernels.cuh), with the SAME buffers, the SAME inputs, the SAME
// timing loop and the SAME correctness check. Rules the harness enforces:
//
//   1. Correctness first. Every plan's output is compared with a double-precision host reference,
//      at two small probe sizes (256, 259) and at every timed size. A plan that fails any of them
//      is reported FAIL and is NOT timed -- a fast wrong answer is not a result. The probes exist
//      because at large n some outputs are dominated by a sum and an error in the rest of the
//      output is below fp32 resolution (diamond), so only a small n can see it.
//   2. Timing uses CUDA events around the plan's complete launch sequence, including the
//      cudaMemsetAsync that zeroes a reduction's accumulator. A 300 microsecond spin kernel is
//      enqueued BEFORE the first event, so the host finishes enqueueing the plan while the GPU is
//      busy and the window measures GPU time: inter-kernel gaps inside the plan are charged to it,
//      host enqueue latency is not. (Without the spin, host time beyond the length of the flush
//      leaks into the window, and it leaks differently for C++ and for Python.)
//   3. The L2 cache is flushed before every timed repetition by READING a buffer twice the L2 size.
//      (A memset would leave L2 full of dirty lines whose write-back lands inside the timed region.)
//   4. The report is the MEDIAN of --reps repetitions, with min, p10, p90 and mean beside it.
//   5. "% of roofline" divides by the bandwidth a plain float4 copy kernel achieves on THIS
//      machine in THIS run (workload "stream"), not by a datasheet number.
//
// Build: ./hammer_bench_codegen --out generated
//        nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated 111_bench_cuda.cu -o bench_cuda
//        (use -arch=sm_100 on Blackwell, -arch=sm_80 on A100; the book's -arch=sm_90a binaries do not run on B200)
// Run:   ./bench_cuda --json results_cuda.json [--sizes 65536,1048576,16777216,67108864] [--reps 100]
// Exit status: 0 if every row passed, 1 if any row failed or was skipped (the JSON is written either way).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "bench_common.hpp"
static int probeGridCap = 0;
#define HAMMER_PROBE_CAP() probeGridCap
#include "hammer_registry.cuh"
#include "hand_kernels.cuh"
#include "bench_runtime.hpp"

struct Timing { double median = 0, min = 0, p10 = 0, p90 = 0, mean = 0; int reps = 0; };

static Timing summarize(std::vector<double> ms) {
    std::sort(ms.begin(), ms.end());
    Timing t;
    t.reps = static_cast<int>(ms.size());
    t.min = ms.front(); t.median = ms[ms.size() / 2];
    t.p10 = ms[ms.size() / 10]; t.p90 = ms[(ms.size() * 9) / 10];
    double s = 0; for (double v : ms) s += v; t.mean = s / static_cast<double>(ms.size());
    return t;
}

// Reads the whole buffer: evicts whatever the previous repetition left in L2 without dirtying it.
__global__ void flush_read_kernel(const float4* p, long long n4, float* sink) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) { float4 v = p[i]; acc += v.x + v.y + v.z + v.w; }
    if (acc == 1.2345678e30f) *sink = acc;   // never true for a zero-filled buffer; keeps the loads alive
}
// Occupies the GPU for ns nanoseconds so the host can enqueue the timed plan while the GPU is busy.
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

static std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else o += c; }
    return o;
}

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)

int main(int argc, char** argv) {
    std::vector<long long> sizes = {65536, 1048576, 16777216, 67108864};
    int reps = 100, warm = 10;
    bool flush = true, spin = true;
    std::string jsonPath = "results_cuda.json";
    std::vector<std::string> onlyWorkloads;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") { sizes.clear(); std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) sizes.push_back(std::stoll(t)); }
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warm = std::stoi(next());
        else if (a == "--json") jsonPath = next();
        else if (a == "--no-flush") flush = false;
        else if (a == "--no-spin") spin = false;
        else if (a == "--workloads") { std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) onlyWorkloads.push_back(t); }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    for (long long n : sizes) if (n % 4 != 0) { std::fprintf(stderr, "sizes must be multiples of 4\n"); return 2; }

    int dev = 0, rt = 0, drv = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaRuntimeGetVersion(&rt)); CK(cudaDriverGetVersion(&drv));
    std::printf("device: %s  cc %d.%d  SMs %d  L2 %d KiB  runtime %d  driver %d\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.l2CacheSize / 1024, rt, drv);

    size_t flushBytes = std::max<size_t>(static_cast<size_t>(prop.l2CacheSize) * 2, 64u << 20);
    float* flushBuf = nullptr; float* flushSink = nullptr;
    CK(cudaMalloc(&flushBuf, flushBytes)); CK(cudaMalloc(&flushSink, sizeof(float)));
    CK(cudaMemset(flushBuf, 0, flushBytes));
    const int flushGrid = prop.multiProcessorCount * 8;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    std::vector<const HammerPlan*> all;
    for (int i = 0; i < hammer_num_plans; ++i) all.push_back(&hammer_plans[i]);
    for (int i = 0; i < hand_num_plans; ++i) all.push_back(&hand_plans[i]);
    const std::vector<std::string> order = {"stream", "chain8", "sumchain", "meancenter", "diamond"};

    std::ostringstream js;
    js << "{\n  \"schema\": 1,\n  \"kind\": \"cuda\",\n  \"device\": {\"name\": \"" << jsonEscape(prop.name) << "\", \"cc\": \"" << prop.major << "." << prop.minor
       << "\", \"sms\": " << prop.multiProcessorCount << ", \"l2_kib\": " << prop.l2CacheSize / 1024 << ", \"runtime\": " << rt << ", \"driver\": " << drv << "},\n"
       << "  \"settings\": {\"reps\": " << reps << ", \"warmup\": " << warm << ", \"l2_flush\": " << (flush ? "true" : "false") << ", \"spin_ns\": " << (spin ? 300000 : 0) << ", \"flush\": \"read\"},\n  \"results\": [\n";
    auto checkpoint = [&]() {
        const std::string tmp = jsonPath + ".tmp";
        { std::ofstream out(tmp); out << js.str() << "\n  ]\n}\n"; out.flush();
          if (!out) { std::fprintf(stderr, "cannot checkpoint %s\n", tmp.c_str()); std::exit(3); } }
        if (std::rename(tmp.c_str(), jsonPath.c_str()) != 0) { std::perror("checkpoint rename"); std::exit(3); }
    };
    checkpoint();
    bool firstRow = true;
    int failures = 0, timed = 0;

    // Small-n probe: every size-independent plan must pass at n = 256 and n = 259 before it is ever timed.
    std::map<std::string, std::string> probeFail;
    std::map<std::string, std::string> probeFailMode;   // "workload/mode" -> reason, for Chapter 18 plans generated at the probe sizes
    probeGridCap = 1;  // untimed probes force repeated grid-stride iterations
    for (const HammerPlan* p : all) {
        const bool fixedProbe = p->fixedN != 0 && (p->fixedN == probeSizes()[0] || p->fixedN == probeSizes()[1]);
        if (p->fixedN != 0 && !fixedProbe) continue;
        if (!onlyWorkloads.empty() && std::string(p->workload) != "stream" && std::find(onlyWorkloads.begin(), onlyWorkloads.end(), std::string(p->workload)) == onlyWorkloads.end()) continue;
        for (const long long pn : {256LL, 259LL, 4096LL, 4099LL}) {
            if (p->fixedN != 0 && p->fixedN != pn) continue;
            if (std::string(p->workload) == "stream" && (pn & 3)) continue;
            HostInputs pin = makeInputs(p->workload, pn);
            PlanInstance pi;
            std::string reason, perr = instantiate(*p, pn, pin, pi);
            if (!perr.empty()) reason = "probe setup failed: " + perr;
            else {
                runTwiceForCheck(*p, pi, pn);
                cudaError_t ple = cudaGetLastError(), pse = cudaDeviceSynchronize();
                CheckResult pr = checkOutput(readOutput(pi), referenceOutput(p->workload, pin, pn), referenceAbsSum(p->workload, pin, pn));
                if (ple != cudaSuccess || pse != cudaSuccess) reason = "probe n=" + std::to_string(pn) + ": CUDA error " + cudaGetErrorString(ple != cudaSuccess ? ple : pse);
                else if (!pr.ok) reason = "probe n=" + std::to_string(pn) + ": output differs from host reference (worst error " + std::to_string(pr.worstRel) + ")";
            }
            releaseInstance(pi);
            if (!reason.empty()) {
                if (p->fixedN != 0) probeFailMode[std::string(p->workload) + "/" + p->mode] = reason; else probeFail[p->id] = reason;
                break;
            }
        }
    }
    std::printf("small-n probes (n = 256, 259, 4096, 4099; one-block grid): %zu plan(s) failed\n", probeFail.size() + probeFailMode.size());

    probeGridCap = 0;  // restore occupancy-selected grids for all measurements
    for (long long n : sizes) {
        for (const std::string& wl : order) {
            if (!onlyWorkloads.empty() && wl != "stream" && std::find(onlyWorkloads.begin(), onlyWorkloads.end(), wl) == onlyWorkloads.end()) continue;
            HostInputs in = makeInputs(wl, n);
            std::vector<double> ref = referenceOutput(wl, in, n);
            for (const HammerPlan* p : all) {
                if (wl != p->workload) continue;
                if (p->fixedN != 0 && p->fixedN != n) continue;
                PlanInstance inst;
                std::string err = instantiate(*p, n, in, inst);
                if (!err.empty()) { std::fprintf(stderr, "%s n=%lld setup failed: %s\n", p->id, n, err.c_str()); ++failures; continue; }

                runTwiceForCheck(*p, inst, n);
                cudaError_t le = cudaGetLastError();
                cudaError_t se = cudaDeviceSynchronize();
                bool correct = false; double worstRel = -1.0; std::string note;
                const std::string modeKey = std::string(p->workload) + "/" + p->mode;
                if (probeFail.count(p->id)) note = probeFail[p->id];
                else if (p->fixedN != 0 && probeFailMode.count(modeKey)) note = probeFailMode[modeKey] + " (Chapter 18 plan generated at the probe size)";
                else if (le != cudaSuccess || se != cudaSuccess) note = std::string("CUDA error: ") + cudaGetErrorString(le != cudaSuccess ? le : se);
                else { CheckResult r = checkOutput(readOutput(inst), ref, referenceAbsSum(wl, in, n)); correct = r.ok; worstRel = r.worstRel; if (!r.ok) note = "output differs from host reference"; }

                Timing t;
                if (correct) {
                    for (int i = 0; i < warm; ++i) p->run(inst.d.data(), n, nullptr);
                    CK(cudaDeviceSynchronize());
                    std::vector<double> ms;
                    for (int r = 0; r < reps; ++r) {
                        if (flush) flush_read_kernel<<<flushGrid, 256>>>(reinterpret_cast<const float4*>(flushBuf), static_cast<long long>(flushBytes / 16), flushSink);
                        if (spin) spin_kernel<<<1, 1>>>(300000ull);
                        CK(cudaEventRecord(e0, nullptr));
                        p->run(inst.d.data(), n, nullptr);
                        CK(cudaEventRecord(e1, nullptr));
                        CK(cudaEventSynchronize(e1));
                        float m = 0; CK(cudaEventElapsedTime(&m, e0, e1));
                        ms.push_back(m);
                    }
                    CK(cudaGetLastError());
                    t = summarize(ms);
                    ++timed;
                } else ++failures;

                const double bytesMin = minimumFloatsPerElem(p->workload) * 4.0 * static_cast<double>(n);
                const double bytesPlan = p->floatsPerElem * 4.0 * static_cast<double>(n);
                const double gbpsUseful = correct ? bytesMin / (t.median * 1e-3) / 1e9 : 0.0;
                const double gbpsPlan = correct ? bytesPlan / (t.median * 1e-3) / 1e9 : 0.0;

                if (!firstRow) js << ",\n";
                firstRow = false;
                js << "    {\"plan\": \"" << p->id << "\", \"workload\": \"" << p->workload << "\", \"mode\": \"" << p->mode << "\", \"n\": " << n
                   << ", \"kernels\": " << p->kernels << ", \"plan_floats_per_elem\": " << p->floatsPerElem
                   << ", \"min_floats_per_elem\": " << minimumFloatsPerElem(p->workload)
                   << ", \"correct\": " << (correct ? "true" : "false") << ", \"worst_rel_error\": " << JNum{worstRel};
                if (correct)
                    js << ", \"median_ms\": " << t.median << ", \"min_ms\": " << t.min << ", \"p10_ms\": " << t.p10 << ", \"p90_ms\": " << t.p90 << ", \"mean_ms\": " << t.mean
                       << ", \"reps\": " << t.reps << ", \"useful_gbps\": " << gbpsUseful << ", \"plan_gbps\": " << gbpsPlan;
                else js << ", \"note\": \"" << jsonEscape(note) << "\"";
                js << "}";
                checkpoint();
            checkpoint();
                std::printf("n=%-9lld %-30s %-13s k=%d  %s", n, p->id, p->mode, p->kernels, correct ? "ok  " : "FAIL");
                if (correct) std::printf("  median %9.4f ms  useful %7.1f GB/s", t.median, gbpsUseful); else std::printf("  %s", note.c_str());
                std::printf("\n");
                std::fflush(stdout);
                releaseInstance(inst);
            }
        }
    }
    js << "\n  ]\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\n%d plans timed, %d failed or skipped; wrote %s\n", timed, failures, jsonPath.c_str());
    CK(cudaFree(flushBuf)); CK(cudaFree(flushSink));
    return failures ? 1 : 0;
}
