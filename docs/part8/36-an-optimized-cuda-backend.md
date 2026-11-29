# Chapter 36: An Optimized CUDA Backend

<!-- hammer:figure:opener-36:start -->
<figure class="chapter-figure" markdown="1">

[![An Optimized CUDA Backend](../images/openers/36.svg?v=3a1bae99158b)](../images/openers/36.svg?v=3a1bae99158b)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-36:end -->

Chapter 18 introduced itself with an honest sentence: its reductions are "correct, not fastest". Benchmarking that backend against hand-written CUDA would measure the gap between a teaching artifact and an expert, and would say little about the *compiler*. This chapter builds the backend a compiler author would actually ship for the op set CUDA Hammer has, keeps the Chapter 18 backend alongside it for an ablation, and shows how every generated kernel is executed and checked on a CPU before it touches a GPU.

Nothing in the compiler core changes. `hammer_core.hpp` is lines 41-504 of Chapter 18's `044` listing and `hammer_backend_v1.hpp` is lines 507-623 of the same file, copied byte for byte; `tools/verify_part8.py` re-extracts both ranges and fails if either differs. The new code is the v2 emitter in `110_hammer_bench_codegen.cc`.

## 36.1 What Chapter 18's Backend Costs

Reading the generated code of Chapter 18 for the diamond graph at `n = 16777216` (the real output of the generator, kept for this ablation) shows four properties:

```cuda
__global__ void k_diamond_fused_v1_n16777216_t5(const float* ext0, const float* ext1, long long extCount0, long long extCount1, float* out, long long n) {
    long long flat = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (flat >= n) return;
    float step0 = fmaxf(0.0f, ext0[(flat) % extCount0]);
    float step1 = step0 * ext1[(flat) % extCount1];
    float step2 = step1 + ext1[(flat) % extCount1];
    ...
}

__global__ void k_diamond_fused_v1_n16777216_s(const float* ext0, long long extCount0, float* out) {
    long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (r >= 16777216) return;
    atomicAdd(out, ext0[(r) % extCount0]);
}
```

1. **A 64-bit remainder on every input read.** `% extCount` is how Chapter 18 implements broadcasting generally, and it is applied even when the input is the same size as the output or is a one-element scalar. Integer division and remainder on a GPU are many instructions.
2. **One `atomicAdd` per element.** Sixteen million threads add to one address. The atomic unit serializes updates to the same address, so the reduction's throughput may be limited by atomics, not by memory. There is a second, numerical, consequence. A running fp32 sum of terms of size about 0.1 stops growing correctly once the sum is large enough that its spacing between representable values (its *ulp*) is more than twice a term. A CPU simulation recorded in `validation/part8/v1-sequential-sum-hypothesis.txt` accumulates each reduction's terms sequentially in fp32, in ascending and in random order, with the harness's own inputs and checker. It is a simulation of the GPU's per-element atomics, not a measurement of them, and both simulated orders failed on these inputs. This does not prove every possible GPU accumulation order; once the running sum's ulp is more than twice a term, the term vanishes whenever it arrives. At n = 2^26 diamond's sum sticks at exactly 16777216 and its output is 69 percent wrong, sumchain is 3.9 percent wrong, and both are already 16 percent and 0.2 percent wrong at 2^24, against a tolerance of 2e-5. **So the Chapter 18 reduction is expected to fail the correctness check on diamond and sumchain at the decisive sizes, and its rows will be listed as failed.** `meancenter` passes at 2^26 only because its input has mean 0.5, which puts the true sum (2^25) exactly where the fp32 running sum stalls; that pass is a coincidence of the input, not evidence of a correct reduction. Claim C3 is therefore reported as measured on the workloads where Chapter 18 is correct and as `V1-FAILED` (an undecided speed comparison) on the others, never as a speedup it did not measure.
3. **The grid is `ceil(n / 256)` blocks and the extent is a literal.** Every problem size needs its own generated kernel, and the scalar input `b` is, as written, re-read from memory in every step of every thread (the compiler may merge those loads; the generated source does not).
4. **The Chapter 18 driver calls `cudaDeviceSynchronize()` after each kernel.** That is a driver choice rather than a code-generation choice, so the benchmark's launcher omits it for the v1 backend as well; Chapter 18's *kernels* are unchanged.

These are hypotheses about cost, drawn from reading the code. Whether they matter is a measurement, and the v1 rows in Chapter 37's tables are how it gets measured (claim C3).

## 36.2 Five Changes

The v2 emitter keeps Chapter 18's central idea, one C++ expression per fused step produced by walking `FusedStep` records, and changes how loads, loops and reductions are shaped. Each change below is visible in the real generated source for `chain8` and `sumchain`.

**Input classes.** For each external input the emitter compares its element count with the loop extent. Equal: a *full* input, read as `ext[i]`. One element: a *scalar*, read once before the loop into a register. Anything else: *general*, which still uses `% extCount`. The three workloads' scalars (`b`, `inv`, `neg`) therefore cost one load per thread instead of one per use per element.

**Grid-stride loops with a runtime `n`.** The grid is one full resident wave of 256-thread blocks: `hammer_grid()` asks the runtime how many blocks of *this kernel* fit on an SM (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), multiplies by the SM count, and caps the result by the work. A fixed blocks-per-SM cap is wrong whenever registers limit residency below the cap, because the blocks beyond the resident limit run as a second, partly empty wave. Each thread loops, and one generated kernel serves every `n`.

**float4 loads and stores.** When every non-scalar input is full-size and `n` is a multiple of four, a second kernel variant (`_lane4`) loads and stores `float4`. The launcher chooses at run time.

**Block-level reductions.** Each thread accumulates privately, the block reduces in shared memory, and one thread per block issues one `atomicAdd`. The number of atomics falls from `n` to the number of blocks.

**Dead loads removed.** Only externals some step reads are loaded.

The generated `chain8` kernel, with the scalar hoisted and the loop strided:

```cuda
__global__ void k_chain8_fused_v2_y_lane1(const float* __restrict__ ext0, const float* __restrict__ ext1, const float* __restrict__ ext2, float* __restrict__ out, long long n) {
    const float sc1 = ext1[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float e0 = ext0[i];
        const float e2 = ext2[i];
        const float step0 = e0 * sc1;
        const float step1 = step0 + e2;
        const float step2 = fmaxf(0.0f, step1);
        const float step3 = step2 * sc1;
        const float step4 = step3 + e2;
        const float step5 = fmaxf(0.0f, step4);
        const float step6 = step5 * sc1;
        const float step7 = step6 + e2;
        out[i] = step7;
    }
}
```

and the fused `sumchain` reduction (scalar variant), where the accumulator, shared-memory tree and single atomic replace Chapter 18's one atomic per element:

```cuda
__global__ void __launch_bounds__(256) k_sumchain_fused_v2_y_lane1(const float* __restrict__ ext0, const float* __restrict__ ext1, float* __restrict__ out, long long n) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float e0 = ext0[i];
        const float e1 = ext1[i];
        ...
        acc += step3;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}
```

(The `...` elides the step lines; the complete generated files are in the repository's `validation/part8/generated-samples/`.)

## 36.3 What the Fusion Pass Produced

The generator first checks, for each workload, that fusion did not change the answer: it evaluates the original and the fused graph with the book's own interpreter (`evaluateArrays`) on 64-element inputs and compares every output element. The recorded run:

```text
=== Chapter 36: generating Part 8 benchmark plans ===

[diamond] fusion preserves semantics (interpreter, N=64): yes  (unfused nodes=10 fused nodes=5 worst relative difference=0.000000)
[chain8] fusion preserves semantics (interpreter, N=64): yes  (unfused nodes=11 fused nodes=4 worst relative difference=0.000000)
[sumchain] fusion preserves semantics (interpreter, N=64): yes  (unfused nodes=7 fused nodes=3 worst relative difference=0.000000)
[meancenter] fusion preserves semantics (interpreter, N=64): yes  (unfused nodes=7 fused nodes=5 worst relative difference=0.000000)

plan                                kernels  N-fixed floats/elem
diamond_unfused_v2                        8        0       15.0
diamond_fused_v2                          3        0        5.0
diamond_fused_v1_n65536                   3    65536        5.0
diamond_fused_v1_n1048576                 3  1048576        5.0
diamond_fused_v1_n16777216                3 16777216        5.0
diamond_fused_v1_n67108864                3 67108864        5.0
chain8_unfused_v2                         8        0       19.0
chain8_fused_v2                           1        0        3.0
chain8_fused_v1_n65536                    1    65536        3.0
chain8_fused_v1_n1048576                  1  1048576        3.0
chain8_fused_v1_n16777216                 1 16777216        3.0
chain8_fused_v1_n67108864                 1 67108864        3.0
sumchain_unfused_v2                       5        0       12.0
sumchain_fused_v2                         1        0        2.0
sumchain_fused_v1_n65536                  1    65536        2.0
sumchain_fused_v1_n1048576                1  1048576        2.0
sumchain_fused_v1_n16777216               1 16777216        2.0
sumchain_fused_v1_n67108864               1 67108864        2.0
meancenter_unfused_v2                     4        0        3.0
meancenter_fused_v2                       2        0        3.0
meancenter_fused_v1_n65536                2    65536        3.0
meancenter_fused_v1_n1048576              2  1048576        3.0
meancenter_fused_v1_n16777216             2 16777216        3.0
meancenter_fused_v1_n67108864             2 67108864        3.0

wrote 24 plans to gen_default/
generation complete
```

`chain8` collapses from 8 kernels to 1 and `sumchain` from 5 to 1. `meancenter` goes from 4 kernels to 2 and stays at 3 floats per element either way, because the mean is a global barrier that fusion cannot remove. `diamond` goes from 8 kernels to 3 and from 15 floats per element to 5, but not to 3, because Chapter 16's pass materializes the shared `t5`. That gap is a property of the compiler, not of the backend, and it is the subject of Section 37.2.

## 36.4 Compile-Time Facts

`cuobjdump -res-usage` on the `sm_90` harness reports, for the generated kernels and two hand kernels:

```text
# registers and shared memory per kernel, cuobjdump -res-usage on the sm_90 harness (compile-time facts, not performance)
hk_center_1PKfS0_S0_S0_Pfx: REG:32 SHARED:0
hk_center_4PKfS0_S0_S0_Pfx: REG:32 SHARED:0
hk_chain8_1PKfS0_S0_Pfx: REG:32 SHARED:0
hk_chain8_4PKfS0_S0_Pfx: REG:39 SHARED:0
hk_diamond_out_1PKfS0_S0_Pfx: REG:30 SHARED:0
hk_diamond_out_4PKfS0_S0_Pfx: REG:32 SHARED:0
hk_diamond_sum_1PKfS0_Pfx: REG:28 SHARED:1152
hk_diamond_sum_4PKfS0_Pfx: REG:32 SHARED:1152
hk_stream_copy4PKfPfx: REG:32 SHARED:0
hk_sum_1PKfPfx: REG:28 SHARED:1152
hk_sum_4PKfPfx: REG:32 SHARED:1152
hk_sum_simplePKfPfx: REG:28 SHARED:1152
hk_sumchain_1PKfS0_Pfx: REG:32 SHARED:1152
hk_sumchain_4PKfS0_Pfx: REG:36 SHARED:1152
k_chain8_fused_v2_y_lane1PKfS0_S0_Pfx: REG:32 SHARED:0
k_chain8_fused_v2_y_lane4PKfS0_S0_Pfx: REG:39 SHARED:0
k_diamond_fused_v2_s_lane1PKfPfx: REG:30 SHARED:2048
k_diamond_fused_v2_s_lane4PKfPfx: REG:32 SHARED:2048
k_diamond_fused_v2_t5_lane1PKfS0_Pfx: REG:32 SHARED:0
k_diamond_fused_v2_t5_lane4PKfS0_Pfx: REG:32 SHARED:0
k_diamond_fused_v2_y_lane1PKfS0_S0_Pfx: REG:32 SHARED:0
k_diamond_fused_v2_y_lane4PKfS0_S0_Pfx: REG:32 SHARED:0
k_meancenter_fused_v2_s_lane1PKfPfx: REG:30 SHARED:2048
k_meancenter_fused_v2_s_lane4PKfPfx: REG:32 SHARED:2048
k_meancenter_fused_v2_y_lane1PKfS0_S0_S0_Pfx: REG:32 SHARED:0
k_meancenter_fused_v2_y_lane4PKfS0_S0_S0_Pfx: REG:32 SHARED:0
k_sumchain_fused_v2_y_lane1PKfS0_Pfx: REG:32 SHARED:2048
k_sumchain_fused_v2_y_lane4PKfS0_Pfx: REG:36 SHARED:2048
```

These are facts about the compiled code, not performance claims. None of the kernels spills (the full table has no local memory), but registers do limit residency: at 39 registers per thread the compiler allocates in units of eight, so a 256-thread block holds about 40 x 256 = 10,240 registers and an SM with 65,536 registers fits about six such blocks, not eight. A launch that assumed eight would leave two blocks per SM in a second, partly empty wave. That is why `hammer_grid()` (Section 36.2) asks the runtime for each kernel's actual occupancy instead of using a constant. The arithmetic here is a derivation from the register counts, not a measurement of occupancy.

## 36.5 Executing the Kernels on a CPU

`cuda_shim.hpp` defines the CUDA keywords and built-ins as ordinary C++: `__global__` expands to nothing, `threadIdx`/`blockIdx` are thread-local variables, `__shared__` is `static`, `__syncthreads()` is a barrier across the block's threads, `__shfl_down_sync` is a warp-scoped exchange, and `atomicAdd` takes a lock. A launch runs each block on `blockDim.x` real `std::thread`s. It supports only what Part 8's kernels use and refuses the rest at compile time, so a kernel that needs something else cannot silently pass.

`112_shim_test.cc` includes the generated registry and the hand-written plans, runs each at four sizes (256 and 259, the probe sizes the GPU harness also uses; 4096 and 4099), and compares the output with `referenceOutput()`, a double-precision host computation. Each pair is a multiple of four (the `float4` path) and a ragged size (the scalar path). The result is the table in Section 35.7: 118 plan runs, 0 failures.

A test that cannot fail proves nothing, so the repository carries a mutation suite, `118_mutation_suite.py`. It applies one deliberate bug at a time to a copy of the generated and hand-written kernels, rebuilds the shim test, and requires at least one run to fail. The mutations are bugs a real kernel could have: an overwritten or doubled or dropped reduction, a skipped last iteration or ragged tail, a dropped elementwise term, a wrong shuffle lane. An earlier version of this chapter had a single mutation and, when the review of that version tried a second one (replacing diamond's output `s + t5*b` with `s`), the test passed it: at large n that term is below the tolerance, and even at n = 4096 the sum swamped it. The probe sizes 256 and 259 exist because of that, and the suite now includes that exact mutation:

```text
# Mutation suite (118_mutation_suite.py --gen <generated plans for --v1-sizes 256,259,4096,4099>): each line is one deliberate bug; the shim must FAIL at least one plan run.
baseline: 118 plan runs, 0 failed

CAUGHT    sumchain: every block overwrites the sum instead of atomicAdd
          2 substitution(s); 3 of 118 plan runs failed: sumchain_fused_v2@259, sumchain_fused_v2@4096, sumchain_fused_v2@4099
CAUGHT    sumchain: the reduction contributes nothing
          2 substitution(s); 4 of 118 plan runs failed: sumchain_fused_v2@256, sumchain_fused_v2@259, sumchain_fused_v2@4096, sumchain_fused_v2@4099
CAUGHT    sumchain: every block is counted twice
          2 substitution(s); 4 of 118 plan runs failed: sumchain_fused_v2@256, sumchain_fused_v2@259, sumchain_fused_v2@4096, sumchain_fused_v2@4099
CAUGHT    sumchain: the last grid-stride iteration is skipped (vector path)
          1 substitution(s); 1 of 118 plan runs failed: sumchain_fused_v2@4096
CAUGHT    sumchain: the ragged tail is skipped (scalar path)
          1 substitution(s); 1 of 118 plan runs failed: sumchain_fused_v2@4099
CAUGHT    chain8: the last elementwise term is dropped (vector path)
          4 substitution(s); 2 of 118 plan runs failed: chain8_fused_v2@256, chain8_fused_v2@4096
CAUGHT    chain8: the last elementwise term is dropped (scalar path)
          1 substitution(s); 2 of 118 plan runs failed: chain8_fused_v2@259, chain8_fused_v2@4099
CAUGHT    chain8: the last vector is skipped
          1 substitution(s); 2 of 118 plan runs failed: chain8_fused_v2@256, chain8_fused_v2@4096
CAUGHT    diamond: y = s (the elementwise term t5*b is dropped)
          1 substitution(s); 2 of 118 plan runs failed: diamond_fused_v2@259, diamond_fused_v2@4099
CAUGHT    diamond: y = s (the elementwise term is dropped, vector path)
          4 substitution(s); 2 of 118 plan runs failed: diamond_fused_v2@256, diamond_fused_v2@4096
CAUGHT    diamond: the sum is dropped
          2 substitution(s); 4 of 118 plan runs failed: diamond_fused_v2@256, diamond_fused_v2@259, diamond_fused_v2@4096, diamond_fused_v2@4099
CAUGHT    meancenter: the mean is dropped
          2 substitution(s); 4 of 118 plan runs failed: meancenter_fused_v2@256, meancenter_fused_v2@259, meancenter_fused_v2@4096, meancenter_fused_v2@4099
CAUGHT    hand: only lane 1 of the final warp-shuffle reduction writes (wrong lane)
          1 substitution(s); 48 of 118 plan runs failed: diamond_hand_unfused@256, diamond_hand_fused_w1@256, diamond_hand_fused_w2@256, diamond_hand_fused_w4@256, sumchain_hand_unfused@256, sumchain_hand_fused_w1@256 ...
CAUGHT    hand: meancenter forgets to subtract the mean (vector path)
          1 substitution(s); 6 of 118 plan runs failed: meancenter_hand_fused_w1@256, meancenter_hand_fused_w2@256, meancenter_hand_fused_w4@256, meancenter_hand_fused_w1@4096, meancenter_hand_fused_w2@4096, meancenter_hand_fused_w4@4096
CAUGHT    hand: diamond output drops t5*b
          1 substitution(s); 6 of 118 plan runs failed: diamond_hand_fused_w1@256, diamond_hand_fused_w2@256, diamond_hand_fused_w4@256, diamond_hand_fused_w1@4096, diamond_hand_fused_w2@4096, diamond_hand_fused_w4@4096
CAUGHT    hand: diamond output re-reads the first wave on later grid-stride iterations
          1 substitution(s); 1 of 118 plan runs failed: diamond_hand_fused_w1@4096
CAUGHT    diamond: output re-reads the first wave on later grid-stride iterations (vector path)
          1 substitution(s); 1 of 118 plan runs failed: diamond_fused_v2@4096
CAUGHT    sumchain: the grid-stride step is doubled (vector path skips every other wave)
          1 substitution(s); 1 of 118 plan runs failed: sumchain_fused_v2@4096
CAUGHT    meancenter: the grid-stride step is doubled (vector path skips every other wave)
          2 substitution(s); 1 of 118 plan runs failed: meancenter_fused_v2@4096
CAUGHT    diamond: the accumulator is never zeroed before the reduction
          1 substitution(s); 4 of 118 plan runs failed: diamond_fused_v2@256, diamond_fused_v2@259, diamond_fused_v2@4096, diamond_fused_v2@4099
CAUGHT    hand: sumchain fused forgets to zero its accumulator
          1 substitution(s); 12 of 118 plan runs failed: sumchain_hand_fused_w1@256, sumchain_hand_fused_w2@256, sumchain_hand_fused_w4@256, sumchain_hand_fused_w1@259, sumchain_hand_fused_w2@259, sumchain_hand_fused_w4@259 ...
CAUGHT    chain8: one output element is NaN (scalar path)
          1 substitution(s); 2 of 118 plan runs failed: chain8_fused_v2@259, chain8_fused_v2@4099
CAUGHT    chain8: one output element is NaN (vector path)
          1 substitution(s); 2 of 118 plan runs failed: chain8_fused_v2@256, chain8_fused_v2@4096

26 mutations, 26 caught, 0 missed
```

Every mutation is caught, the unmutated kernels pass, and a mutation that did not apply (its pattern missing from the source) is reported as a failure of the suite; a mutation that hangs is caught by a time limit. Two limits matter. The shim runs blocks one after another with sequentially consistent atomics, so it cannot expose a missing `__threadfence`, a wrong warp mask or a race that needs two blocks to run at once; those can only be found on a GPU. And it runs deliberately tiny grids (two SMs with one block each, 512 threads), so that at the shim's sizes the grid-stride loops really loop: n = 4096 runs the vector loop twice and n = 4099 runs the scalar loop eight times, and the mutations that corrupt only the second wave are caught there. On the GPU the loops first iterate at around n = 2^24, and a defect that corrupts only later iterations of one input can move the output by less than the 2e-5 tolerance, so the GPU check is weak against that class of bug; the shim is the check for it. The small-n GPU probes (n = 256 and 259) run one or two blocks and do not exercise the loops at all.

Chapter 41 adds eleven more mutations to the same suite (five against the rematerialized plan and six against the new SGEMM kernel), for 37 in total; the log of that later run is kept in `validation/part8/posthoc-2026-11-29/mutation-test.txt` and the log above is left as it was run.

## 36.6 What the v2 Backend Still Does Not Do

- **No tuning of block size or unrolling.** 256 threads per block, one resident wave, one `float4` per iteration are fixed. An autotuner in the style of Chapter 23 could search them; this chapter does not. The hand-written baselines in Chapter 37 *are* swept over one, two and four resident waves, so the comparison is a fixed Hammer configuration against the best of three hand configurations, which favors the hand kernels.
- **No asynchronous copies, no TMA, no cache hints.** Plain coalesced loads.
- **Nondeterministic floating-point sums.** The order in which blocks' partial sums reach the atomic varies between runs, so a reduction's last bits can too. The correctness tolerance accounts for this; a deterministic mode is future work. It need not cost a second launch: each block writes its partial, increments a counter, and the last block to arrive sums the partials in a fixed order, which would also remove the `cudaMemsetAsync` from every reduction plan.
- **No rematerialization.** The backend emits whatever the fusion pass decides. If the pass materializes a tensor that recomputation would have avoided, the backend cannot fix it (Section 37.2).
- **Only the vector shapes `[n]` and scalars.** Matrices, strided access and broadcasting along an axis are the general case the `% extCount` fallback keeps correct and slow.

## 36.7 The Generator and Test Listings

<!-- listing:hammer_core.hpp:begin -->
```cpp
// hammer_core.hpp -- the CUDA Hammer compiler core used by Part 8's benchmarks.
//
// PROVENANCE: lines 41-504 of docs/part4/code/044_a_full_cuda_program_from_ir_to_gpu_end_to_end.cu,
// copied byte for byte (Value/Graph/topologicalSort/inferShapes/boundedReductionFusionPass/
// evaluateArrays/buildLoopNest/lowerNode). tools/verify_part8.py re-extracts that range and
// fails if the body of this file differs. Nothing in the compiler core was changed for the
// benchmarks; Part 8's new code is the optimized backend in 110_hammer_bench_codegen.cc.
#pragma once
#include <cstdlib>
#include <cerrno>
#include <locale.h>
#include <limits>
#include <iomanip>
#include <locale>
#include <cstdio>
#include <sys/wait.h>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <set>
#include <deque>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <cmath>

// Parse finite decimal comparison output without iostream float underflow
// truncation or std::stof's ERANGE exception for representable subnormals.
static float parseFiniteFloat(const std::string& text) {
    const char* start = text.c_str();
    char* end = nullptr;
    locale_t numericLocale = newlocale(LC_NUMERIC_MASK, "C", nullptr);
    if (!numericLocale) throw std::runtime_error("cannot create C numeric locale");
    errno = 0;
    float value = strtof_l(start, &end, numericLocale);
    int conversionError = errno;
    freelocale(numericLocale);
    if (conversionError == ERANGE && value == 0.0f)
        throw std::runtime_error("float comparison token underflows to zero: " + text);
    if (end == start) throw std::runtime_error("invalid float comparison token: " + text);
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end || !std::isfinite(value))
        throw std::runtime_error("non-finite or malformed float comparison token: " + text);
    return value;
}
static bool readFloatToken(std::istream& input, float& value) {
    std::string token;
    if (!(input >> token)) return false;
    value = parseFiniteFloat(token);
    return true;
}

// Nonnegative logical counts: fail before arithmetic exceeds the representation.
[[maybe_unused]] static long long checkedCountAdd(long long a, long long b) {
    if (a < 0 || b < 0 || a > std::numeric_limits<long long>::max() - b)
        throw std::overflow_error("logical count addition overflow or negative count");
    return a + b;
}
[[maybe_unused]] static long long checkedCountMul(long long a, long long b) {
    if (a < 0 || b < 0 || (b != 0 && a > std::numeric_limits<long long>::max() / b))
        throw std::overflow_error("logical count multiplication overflow or negative count");
    return a * b;
}

// Locale-independent exact finite-float source literal. Hexadecimal output
// preserves every float bit (including negative zero) without fixed-decimal loss.
static std::string floatLiteral(float value) {
    if (!std::isfinite(value)) throw std::invalid_argument("codegen requires finite float literals");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::hexfloat << value;
    return out.str() + "f";
}

// ==================== Value / OpKind / FusedStep / Node / Graph (from Chapters 13-14, unchanged) ====================

struct Value { int nodeId = -1; int outputIndex = 0; };

enum class OpKind { Input, Const, Add, Mul, ReLU, Sum, FusedElementwise, FusedReduction };
enum class OperandKind { ExternalInput, PriorStep };

struct FusedOperand { OperandKind kind; int index; };
struct FusedStep { OpKind op; std::vector<FusedOperand> operands; long long reduceElementCount = 1; };

struct Node {
    int id;
    OpKind op;
    std::string debugName;
    std::vector<Value> inputs;
    float constValue = 0.0f;
    std::vector<FusedStep> fusedSteps;
};

class Graph {
public:
    Value addInput(const std::string& name) { return addNode(OpKind::Input, {}, name); }
    Value addConst(float v, const std::string& name) {
        Value out = addNode(OpKind::Const, {}, name);
        nodes_.back()->constValue = v;
        return out;
    }
    Value addUnary(OpKind op, Value in, const std::string& name) { return addNode(op, {in}, name); }
    Value addBinary(OpKind op, Value lhs, Value rhs, const std::string& name) { return addNode(op, {lhs, rhs}, name); }
    Value addFusedElementwise(std::vector<Value> externalInputs, std::vector<FusedStep> steps, const std::string& name) {
        Value out = addNode(OpKind::FusedElementwise, std::move(externalInputs), name);
        nodes_.back()->fusedSteps = std::move(steps);
        return out;
    }
    Value addFusedReduction(std::vector<Value> externalInputs, std::vector<FusedStep> steps, const std::string& name) {
        Value out = addNode(OpKind::FusedReduction, std::move(externalInputs), name);
        nodes_.back()->fusedSteps = std::move(steps);
        return out;
    }
    const Node* node(int id) const { return nodes_.at(static_cast<size_t>(id)).get(); }
    size_t size() const { return nodes_.size(); }
    const std::vector<std::unique_ptr<Node>>& nodes() const { return nodes_; }

private:
    Value addNode(OpKind op, std::vector<Value> inputs, const std::string& name) {
        auto n = std::make_unique<Node>();
        n->id = nextId_++;
        n->op = op;
        n->debugName = name;
        n->inputs = std::move(inputs);
        int id = n->id;
        nodes_.push_back(std::move(n));
        return Value{id, 0};
    }
    std::vector<std::unique_ptr<Node>> nodes_;
    int nextId_ = 0;
};

// ==================== Topological sort (from Chapter 4, unchanged) ====================

struct TopoResult { std::vector<int> order; bool ok = true; };

static TopoResult topologicalSort(const Graph& g) {
    std::map<int, int> inDegree;
    for (const auto& n : g.nodes()) inDegree[n->id] = static_cast<int>(n->inputs.size());
    std::deque<int> ready;
    for (const auto& n : g.nodes()) if (inDegree[n->id] == 0) ready.push_back(n->id);
    TopoResult result;
    while (!ready.empty()) {
        int id = ready.front();
        ready.pop_front();
        result.order.push_back(id);
        for (const auto& n : g.nodes()) {
            for (const Value& in : n->inputs) {
                if (in.nodeId == id) { if (--inDegree[n->id] == 0) ready.push_back(n->id); }
            }
        }
    }
    result.ok = (result.order.size() == g.size());
    return result;
}

// ==================== Shape / broadcastShapes / inferShapes (from Chapters 6 and 14, unchanged) ====================

struct Shape { std::vector<int> dims; };
static Shape validatedShape(const Shape& shape) {
    long long count = 1;
    for (int d : shape.dims) {
        if (d <= 0) throw std::invalid_argument("shape dimensions must be positive");
        count = checkedCountMul(count, d);
    }
    return shape;
}


static std::string shapeStr(const Shape& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.dims.size(); ++i) { if (i) out += ", "; out += std::to_string(s.dims[i]); }
    out += "]";
    return out;
}
static long long numElements(const Shape& s) {
    long long n = 1;
    for (int d : s.dims) {
        if (d <= 0) throw std::runtime_error("shape dimensions must be positive");
        if (n > std::numeric_limits<long long>::max() / d)
            throw std::overflow_error("shape element count overflow");
        n *= d;
    }
    return n;
}
static Shape broadcastShapes(const Shape& a, const Shape& b, const std::string& context) {
    (void)validatedShape(a); (void)validatedShape(b);
    size_t rank = std::max(a.dims.size(), b.dims.size());
    std::vector<int> result(rank);
    for (size_t i = 0; i < rank; ++i) {
        int da = (i < a.dims.size()) ? a.dims[a.dims.size() - 1 - i] : 1;
        int db = (i < b.dims.size()) ? b.dims[b.dims.size() - 1 - i] : 1;
        int outDim;
        if (da == db) outDim = da;
        else if (da == 1) outDim = db;
        else if (db == 1) outDim = da;
        else throw std::runtime_error(context + ": shapes " + shapeStr(a) + " and " + shapeStr(b) + " incompatible");
        result[rank - 1 - i] = outDim;
    }
    return validatedShape(Shape{result});
}

static std::map<int, Shape> inferShapes(const Graph& g, const std::map<int, Shape>& declaredShapes) {
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("inferShapes: graph is not acyclic");
    std::map<int, Shape> shapes;
    for (int id : topo.order) {
        const Node* n = g.node(id);
        std::string context = "node %" + std::to_string(id) + " (" + n->debugName + ")";
        if (n->op == OpKind::Input || n->op == OpKind::Const) shapes[id] = validatedShape(declaredShapes.at(id));
        else if (n->op == OpKind::Add || n->op == OpKind::Mul)
            shapes[id] = broadcastShapes(shapes.at(n->inputs[0].nodeId), shapes.at(n->inputs[1].nodeId), context);
        else if (n->op == OpKind::ReLU) shapes[id] = shapes.at(n->inputs[0].nodeId);
        else shapes[id] = Shape{};
    }
    return shapes;
}

// ==================== boundedReductionFusionPass() (from Chapter 16 / Section 17.3, unchanged) ====================

struct FusionResult { Graph graph; std::map<int, int> representativeOldId; };

static std::map<int, long long> computeChainDepths(const Graph& g, const std::map<int, int>& consumers,
                                                     const TopoResult& topo) {
    std::map<int, long long> depth;
    for (int id : topo.order) {
        const Node* n = g.node(id);
        bool isChainCandidate = (n->op == OpKind::Add || n->op == OpKind::Mul || n->op == OpKind::ReLU) &&
                                 consumers.at(id) == 1;
        if (!isChainCandidate) { depth[id] = 0; continue; }
        long long best = 0;
        for (const Value& in : n->inputs) {
            const Node* pred = g.node(in.nodeId);
            bool predIsChainMember = (pred->op == OpKind::Add || pred->op == OpKind::Mul || pred->op == OpKind::ReLU) &&
                                      consumers.at(pred->id) == 1;
            if (predIsChainMember) best = std::max(best, depth.at(pred->id));
        }
        depth[id] = best + 1;
    }
    return depth;
}
static std::set<int> computeSizeCapBoundaries(const Graph& g, const std::map<int, int>& consumers,
                                               long long maxChainLength) {
    if (maxChainLength <= 0) throw std::invalid_argument("fusion body step budget must be positive");
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("computeSizeCapBoundaries: graph is not acyclic");
    std::map<int, long long> groupSize;
    std::set<int> boundaries;
    for (int id : topo.order) {
        const Node* n = g.node(id);
        if (n->op == OpKind::Input || n->op == OpKind::Const) { groupSize[id] = 0; continue; }
        long long size = 1; // this group's own final operation, including Sum
        for (const Value& in : n->inputs) {
            const Node* pred = g.node(in.nodeId);
            bool canInline = (pred->op == OpKind::Add || pred->op == OpKind::Mul || pred->op == OpKind::ReLU) &&
                             consumers.at(pred->id) == 1 && boundaries.count(pred->id) == 0;
            if (!canInline) continue;
            long long childSize = groupSize.at(pred->id);
            if (childSize > maxChainLength - size) boundaries.insert(pred->id);
            else size += childSize;
        }
        groupSize[id] = size;
    }
    return boundaries;
}
static FusedOperand resolveIntoGroupBounded(int oldId, const Graph& g, const std::map<int, int>& consumers,
                                             const std::set<int>& sizeCapBoundaries,
                                             const std::map<int, Value>& materialized,
                                             std::vector<Value>& externalInputs,
                                             std::map<int, int>& externalIndexByOldId,
                                             std::vector<FusedStep>& steps,
                                             std::map<int, int>& stepIndexByOldId) {
    auto stepIt = stepIndexByOldId.find(oldId);
    if (stepIt != stepIndexByOldId.end()) return FusedOperand{OperandKind::PriorStep, stepIt->second};
    const Node* p = g.node(oldId);
    bool mustBeExternal = (p->op == OpKind::Input || p->op == OpKind::Const) ||
                           (p->op == OpKind::Sum) || (consumers.at(oldId) != 1) ||
                           (sizeCapBoundaries.count(oldId) > 0);
    if (mustBeExternal) {
        auto extIt = externalIndexByOldId.find(oldId);
        if (extIt != externalIndexByOldId.end()) return FusedOperand{OperandKind::ExternalInput, extIt->second};
        int idx = static_cast<int>(externalInputs.size());
        externalInputs.push_back(materialized.at(oldId));
        externalIndexByOldId[oldId] = idx;
        return FusedOperand{OperandKind::ExternalInput, idx};
    }
    std::vector<FusedOperand> operands;
    for (const Value& in : p->inputs) {
        operands.push_back(resolveIntoGroupBounded(in.nodeId, g, consumers, sizeCapBoundaries, materialized,
                                                     externalInputs, externalIndexByOldId, steps, stepIndexByOldId));
    }
    int myStepIndex = static_cast<int>(steps.size());
    steps.push_back(FusedStep{p->op, operands});
    stepIndexByOldId[oldId] = myStepIndex;
    return FusedOperand{OperandKind::PriorStep, myStepIndex};
}
static FusionResult boundedReductionFusionPass(const Graph& g, const std::map<int, long long>& elementCounts,
                                                long long maxChainLength) {
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("boundedReductionFusionPass: graph is not acyclic");
    std::map<int, int> consumers;
    for (const auto& n : g.nodes()) consumers[n->id] = 0;
    for (const auto& n : g.nodes())
        for (const Value& in : n->inputs) consumers[in.nodeId]++;
    std::set<int> sizeCapBoundaries = computeSizeCapBoundaries(g, consumers, maxChainLength);

    FusionResult result;
    Graph& out = result.graph;
    std::map<int, Value> materialized;
    for (int oldId : topo.order) {
        const Node* n = g.node(oldId);
        if (n->op == OpKind::Input) {
            Value v = out.addInput(n->debugName);
            materialized[oldId] = v; result.representativeOldId[v.nodeId] = oldId; continue;
        }
        if (n->op == OpKind::Const) {
            Value v = out.addConst(n->constValue, n->debugName);
            materialized[oldId] = v; result.representativeOldId[v.nodeId] = oldId; continue;
        }
        if (n->op == OpKind::Sum) {
            std::vector<Value> externalInputs; std::map<int, int> externalIndexByOldId;
            std::vector<FusedStep> steps; std::map<int, int> stepIndexByOldId;
            FusedOperand summedOperand = resolveIntoGroupBounded(n->inputs[0].nodeId, g, consumers, sizeCapBoundaries,
                                                                   materialized, externalInputs, externalIndexByOldId,
                                                                   steps, stepIndexByOldId);
            long long count = elementCounts.at(n->inputs[0].nodeId);
            steps.push_back(FusedStep{OpKind::Sum, {summedOperand}, count});
            Value v = out.addFusedReduction(externalInputs, steps, n->debugName);
            materialized[oldId] = v; result.representativeOldId[v.nodeId] = oldId; continue;
        }
        if (consumers.at(oldId) == 1 && sizeCapBoundaries.count(oldId) == 0) continue;
        std::vector<Value> externalInputs; std::map<int, int> externalIndexByOldId;
        std::vector<FusedStep> steps; std::map<int, int> stepIndexByOldId;
        std::vector<FusedOperand> operands;
        for (const Value& in : n->inputs) {
            operands.push_back(resolveIntoGroupBounded(in.nodeId, g, consumers, sizeCapBoundaries, materialized,
                                                         externalInputs, externalIndexByOldId, steps, stepIndexByOldId));
        }
        steps.push_back(FusedStep{n->op, operands});
        Value v;
        if (steps.size() == 1) {
            if (n->op == OpKind::ReLU) v = out.addUnary(OpKind::ReLU, externalInputs[0], n->debugName);
            else v = out.addBinary(n->op, externalInputs[0], externalInputs[1], n->debugName);
        } else {
            v = out.addFusedElementwise(externalInputs, steps, n->debugName);
        }
        materialized[oldId] = v; result.representativeOldId[v.nodeId] = oldId;
    }
    return result;
}

// ==================== evaluateArrays() (from Section 17.1, unchanged) ====================

static std::map<std::string, std::vector<float>> evaluateArrays(
        const Graph& g, const std::map<std::string, std::vector<float>>& inputArraysByName,
        const std::map<int, long long>& elementCounts) {
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("evaluateArrays: graph is not acyclic");
    std::map<int, std::vector<float>> buffersById;
    std::map<std::string, std::vector<float>> buffersByName;
    for (int id : topo.order) {
        const Node* n = g.node(id);
        std::vector<float> buf;
        if (n->op == OpKind::Input) {
            buf = inputArraysByName.at(n->debugName);
        } else if (n->op == OpKind::Const) {
            buf = {n->constValue};
        } else if (n->op == OpKind::Add || n->op == OpKind::Mul || n->op == OpKind::ReLU) {
            long long count = elementCounts.at(id);
            buf.resize(static_cast<size_t>(count));
            const std::vector<float>& lhs = buffersById.at(n->inputs[0].nodeId);
            long long lhsCount = static_cast<long long>(lhs.size());
            if (n->op == OpKind::ReLU) {
                for (long long i = 0; i < count; ++i) buf[i] = std::max(0.0f, lhs[i % lhsCount]);
            } else {
                const std::vector<float>& rhs = buffersById.at(n->inputs[1].nodeId);
                long long rhsCount = static_cast<long long>(rhs.size());
                for (long long i = 0; i < count; ++i) {
                    float lv = lhs[i % lhsCount], rv = rhs[i % rhsCount];
                    buf[i] = (n->op == OpKind::Add) ? (lv + rv) : (lv * rv);
                }
            }
        } else if (n->op == OpKind::Sum) {
            const std::vector<float>& in = buffersById.at(n->inputs[0].nodeId);
            float acc = 0.0f;
            for (float v : in) acc += v;
            buf = {acc};
        } else {
            std::vector<const std::vector<float>*> ext;
            for (const Value& in : n->inputs) ext.push_back(&buffersById.at(in.nodeId));
            bool isReduction = (n->op == OpKind::FusedReduction);
            auto readOperand = [&](const FusedOperand& o, const std::vector<float>& stepVals, long long idx) -> float {
                if (o.kind == OperandKind::ExternalInput) {
                    const std::vector<float>& b = *ext[o.index];
                    return b[idx % static_cast<long long>(b.size())];
                }
                return stepVals[o.index];
            };
            if (!isReduction) {
                long long count = elementCounts.at(id);
                buf.resize(static_cast<size_t>(count));
                for (long long i = 0; i < count; ++i) {
                    std::vector<float> stepVals;
                    for (const FusedStep& step : n->fusedSteps) {
                        float sv;
                        if (step.op == OpKind::ReLU) sv = std::max(0.0f, readOperand(step.operands[0], stepVals, i));
                        else if (step.op == OpKind::Add)
                            sv = readOperand(step.operands[0], stepVals, i) + readOperand(step.operands[1], stepVals, i);
                        else
                            sv = readOperand(step.operands[0], stepVals, i) * readOperand(step.operands[1], stepVals, i);
                        stepVals.push_back(sv);
                    }
                    buf[i] = stepVals.back();
                }
            } else {
                long long reduceCount = n->fusedSteps.back().reduceElementCount;
                float acc = 0.0f;
                for (long long r = 0; r < reduceCount; ++r) {
                    std::vector<float> stepVals;
                    for (size_t s = 0; s + 1 < n->fusedSteps.size(); ++s) {
                        const FusedStep& step = n->fusedSteps[s];
                        float sv;
                        if (step.op == OpKind::ReLU) sv = std::max(0.0f, readOperand(step.operands[0], stepVals, r));
                        else if (step.op == OpKind::Add)
                            sv = readOperand(step.operands[0], stepVals, r) + readOperand(step.operands[1], stepVals, r);
                        else
                            sv = readOperand(step.operands[0], stepVals, r) * readOperand(step.operands[1], stepVals, r);
                        stepVals.push_back(sv);
                    }
                    acc += readOperand(n->fusedSteps.back().operands[0], stepVals, r);
                }
                buf = {acc};
            }
        }
        buffersById[id] = buf;
        buffersByName[n->debugName] = buf;
    }
    return buffersByName;
}

// ==================== Loop / LoopNest / buildLoopNest() / lowerNode() (from Chapter 15 / Section 17.2, unchanged) ====================

struct Loop { std::string dimName; long long extent; };
struct LoopNest { std::vector<Loop> loops; };
static LoopNest buildLoopNest(const Node* n, const std::map<int, Shape>& shapes,
                               const std::map<int, long long>& elementCounts) {
    LoopNest nest;
    const Shape& outShape = shapes.at(n->id);
    for (size_t i = 0; i < outShape.dims.size(); ++i) nest.loops.push_back(Loop{"dim" + std::to_string(i), outShape.dims[i]});
    if (n->op == OpKind::Sum) nest.loops.push_back(Loop{"reduce", elementCounts.at(n->inputs[0].nodeId)});
    else if (n->op == OpKind::FusedReduction) nest.loops.push_back(Loop{"reduce", n->fusedSteps.back().reduceElementCount});
    return nest;
}
struct LoweredNode { std::vector<FusedStep> steps; LoopNest nest; };
static LoweredNode lowerNode(const Node* n, const std::map<int, Shape>& shapes,
                              const std::map<int, long long>& elementCounts) {
    LoweredNode result;
    if (n->op == OpKind::FusedElementwise || n->op == OpKind::FusedReduction) {
        result.steps = n->fusedSteps;
    } else if (n->op == OpKind::Add || n->op == OpKind::Mul) {
        result.steps = {FusedStep{n->op, {FusedOperand{OperandKind::ExternalInput, 0}, FusedOperand{OperandKind::ExternalInput, 1}}}};
    } else if (n->op == OpKind::ReLU) {
        result.steps = {FusedStep{OpKind::ReLU, {FusedOperand{OperandKind::ExternalInput, 0}}}};
    } else {
        long long count = elementCounts.at(n->inputs[0].nodeId);
        result.steps = {FusedStep{OpKind::Sum, {FusedOperand{OperandKind::ExternalInput, 0}}, count}};
    }
    result.nest = buildLoopNest(n, shapes, elementCounts);
    return result;
}
```
<!-- listing:hammer_core.hpp:end -->

<!-- listing:hammer_backend_v1.hpp:begin -->
```cpp
// hammer_backend_v1.hpp -- the Chapter 18 CUDA backend, unchanged, for the Part 8 ablation.
//
// PROVENANCE: lines 507-623 of docs/part4/code/044_a_full_cuda_program_from_ir_to_gpu_end_to_end.cu
// (Target, readExternal, emitSteps, generateCuda{Elementwise,Reduction}Kernel, generateCudaKernelForNode),
// copied byte for byte. tools/verify_part8.py re-extracts that range and fails on any difference.
// Requires hammer_core.hpp to be included first.
#pragma once

enum class Target { Cpu, Cuda };

static std::string readExternal(Target target, int index, const std::string& idxExpr) {
    if (target == Target::Cpu) return "ext[" + std::to_string(index) + "][(" + idxExpr + ") % extCounts[" + std::to_string(index) + "]]";
    return "ext" + std::to_string(index) + "[(" + idxExpr + ") % extCount" + std::to_string(index) + "]";
}
static std::string maxExpr(Target target, const std::string& x) {
    return (target == Target::Cpu) ? ("std::max(0.0f, " + x + ")") : ("fmaxf(0.0f, " + x + ")");
}
static std::vector<std::string> emitSteps(const std::vector<FusedStep>& steps, bool isReduction,
                                           const std::string& idxExpr, Target target, std::string& finalValueExpr) {
    std::vector<std::string> lines;
    std::vector<std::string> stepVars;
    size_t stepCount = isReduction ? steps.size() - 1 : steps.size();
    auto operandExpr = [&](const FusedOperand& o) -> std::string {
        if (o.kind == OperandKind::ExternalInput) return readExternal(target, o.index, idxExpr);
        return stepVars[static_cast<size_t>(o.index)];
    };
    for (size_t s = 0; s < stepCount; ++s) {
        const FusedStep& step = steps[s];
        std::string expr;
        if (step.op == OpKind::ReLU) expr = maxExpr(target, operandExpr(step.operands[0]));
        else if (step.op == OpKind::Add) expr = operandExpr(step.operands[0]) + " + " + operandExpr(step.operands[1]);
        else expr = operandExpr(step.operands[0]) + " * " + operandExpr(step.operands[1]);
        std::string varName = "step" + std::to_string(s);
        lines.push_back("float " + varName + " = " + expr + ";");
        stepVars.push_back(varName);
    }
    if (isReduction) {
        const FusedOperand& sumOperand = steps.back().operands[0];
        finalValueExpr = (sumOperand.kind == OperandKind::ExternalInput)
                              ? readExternal(target, sumOperand.index, idxExpr)
                              : stepVars[static_cast<size_t>(sumOperand.index)];
    } else {
        finalValueExpr = stepVars.back();
    }
    return lines;
}

// ---- Section 18.1: CPU / CUDA elementwise ----
static std::string generateCpuElementwiseFunction(const std::string& funcName, const LoweredNode& lowered) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, false, "flat", Target::Cpu, finalExpr);
    std::string src = "void " + funcName + "(const std::vector<const float*>& ext, "
                       "const std::vector<long long>& extCounts, float* out, long long n) {\n";
    src += "    for (long long flat = 0; flat < n; ++flat) {\n";
    for (const std::string& line : body) src += "        " + line + "\n";
    src += "        out[flat] = " + finalExpr + ";\n";
    src += "    }\n}\n";
    return src;
}
static std::string generateCudaElementwiseKernel(const std::string& kernelName, const LoweredNode& lowered,
                                                   int numExternalInputs) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, false, "flat", Target::Cuda, finalExpr);
    std::string src = "__global__ void " + kernelName + "(";
    for (int i = 0; i < numExternalInputs; ++i) src += "const float* ext" + std::to_string(i) + ", ";
    for (int i = 0; i < numExternalInputs; ++i) src += "long long extCount" + std::to_string(i) + ", ";
    src += "float* out, long long n) {\n";
    src += "    long long flat = blockIdx.x * (long long)blockDim.x + threadIdx.x;\n";
    src += "    if (flat >= n) return;\n";
    for (const std::string& line : body) src += "    " + line + "\n";
    src += "    out[flat] = " + finalExpr + ";\n";
    src += "}\n";
    return src;
}

// ---- Section 18.2: CPU / CUDA reduction (atomicAdd(), not a race) ----
static std::string generateCpuReductionFunction(const std::string& funcName, const LoweredNode& lowered) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, true, "r", Target::Cpu, finalExpr);
    long long reduceExtent = lowered.nest.loops.back().extent;
    std::string src = "void " + funcName + "(const std::vector<const float*>& ext, "
                       "const std::vector<long long>& extCounts, float* out) {\n";
    src += "    float acc = 0.0f;\n";
    src += "    for (long long r = 0; r < " + std::to_string(reduceExtent) + "; ++r) {\n";
    for (const std::string& line : body) src += "        " + line + "\n";
    src += "        acc += " + finalExpr + ";\n";
    src += "    }\n";
    src += "    out[0] = acc;\n}\n";
    return src;
}
static std::string generateCudaReductionKernel(const std::string& kernelName, const LoweredNode& lowered,
                                                int numExternalInputs) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, true, "r", Target::Cuda, finalExpr);
    long long reduceExtent = lowered.nest.loops.back().extent;
    std::string src = "__global__ void " + kernelName + "(";
    for (int i = 0; i < numExternalInputs; ++i) src += "const float* ext" + std::to_string(i) + ", ";
    for (int i = 0; i < numExternalInputs; ++i) src += "long long extCount" + std::to_string(i) + ", ";
    src += "float* out) {\n";
    src += "    long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x;\n";
    src += "    if (r >= " + std::to_string(reduceExtent) + ") return;\n";
    for (const std::string& line : body) src += "    " + line + "\n";
    src += "    atomicAdd(out, " + finalExpr + ");\n";
    src += "}\n";
    return src;
}

// ==================== Section 18.3: a WHOLE graph, dispatched per node, chained end to end ====================

// One node's op fully determines which of the two backend-pair generators
// applies -- Sum/FusedReduction go through the reduction pair (Section
// 18.2), everything else (Add/Mul/ReLU/FusedElementwise) through the
// elementwise pair (Section 18.1). Both pairs already agree on what
// "numExternalInputs" means (n->inputs.size(), the group's own materialized
// external operands), so ONE dispatch function per backend is all this
// section needs -- no new per-node-kind logic, just routing to the two
// backends' own already-built generators.
static bool isReductionNode(const Node* n) { return n->op == OpKind::Sum || n->op == OpKind::FusedReduction; }

static std::string generateCudaKernelForNode(const std::string& kernelName, const Node* n, const LoweredNode& lowered) {
    int numExt = static_cast<int>(n->inputs.size());
    return isReductionNode(n) ? generateCudaReductionKernel(kernelName, lowered, numExt)
                               : generateCudaElementwiseKernel(kernelName, lowered, numExt);
}
```
<!-- listing:hammer_backend_v1.hpp:end -->

<!-- listing:110_hammer_bench_codegen.cc:begin -->
```cpp
// Chapter 36: An Optimized CUDA Backend -- the code generator behind every Part 8 benchmark.
// 110_hammer_bench_codegen.cc
//
// Builds four benchmark graphs with CUDA Hammer's own IR, runs them through the book's own
// boundedReductionFusionPass(), and emits CUDA source in three forms:
//
//   unfused_v2   every IR node becomes its own kernel, optimized backend (isolates codegen quality)
//   fused_v2     the fusion pass first, then the optimized backend       (the real compiler)
//   fused_v1_nN  the fusion pass first, then Chapter 18's backend unchanged, for one fixed N
//                                                                         (isolates what v2 adds)
//
// Output (all under --out DIR): one hammer_<plan>.cuh per plan and hammer_registry.cuh, which the
// benchmark harness (111_bench_cuda.cu) and the CPU-shim test (112_shim_test.cc) include.
// Nothing here measures performance; it generates text and checks fusion preserved semantics.
//
// Build: g++ -std=c++17 -O2 -I. 110_hammer_bench_codegen.cc -o hammer_bench_codegen
// Run:   ./hammer_bench_codegen --out generated [--v1-sizes 65536,1048576,16777216,67108864]
#include "hammer_core.hpp"
#include "hammer_backend_v1.hpp"
#include <functional>
#include <sys/stat.h>

// ---------------------------------------------------------------------------------------------
// Workloads. Every shape is either [N] or a scalar, so each tensor's size is "n" or "1" at run
// time, and the generated v2 code is valid for every N (the kernels take n as an argument).
// ---------------------------------------------------------------------------------------------
struct Workload {
    std::string name;
    std::vector<std::pair<std::string, bool>> inputs;  // (name, isVector)
    std::function<void(Graph&, std::map<std::string, Value>&)> build;  // last node must be named "y"
};

static std::vector<Workload> workloads() {
    std::vector<Workload> w;
    // Chapter 16's 10-node capstone graph (the "diamond": t5 feeds both the sum and y2).
    w.push_back({"diamond", {{"a", true}, {"b", false}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value a = v["a"], b = v["b"];
        Value t1 = g.addUnary(OpKind::ReLU, a, "t1");
        Value t2 = g.addBinary(OpKind::Mul, t1, b, "t2");
        Value t3 = g.addBinary(OpKind::Add, t2, b, "t3");
        Value t4 = g.addBinary(OpKind::Mul, t3, b, "t4");
        Value t5 = g.addBinary(OpKind::Add, t4, b, "t5");
        Value s = g.addUnary(OpKind::Sum, t5, "s");
        Value y2 = g.addBinary(OpKind::Mul, t5, b, "y2");
        g.addBinary(OpKind::Add, s, y2, "y");
    }});
    // A long pure-elementwise chain: 8 operations, one fused kernel is possible.
    w.push_back({"chain8", {{"a", true}, {"b", false}, {"c", true}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value a = v["a"], b = v["b"], c = v["c"];
        Value t1 = g.addBinary(OpKind::Mul, a, b, "t1");
        Value t2 = g.addBinary(OpKind::Add, t1, c, "t2");
        Value t3 = g.addUnary(OpKind::ReLU, t2, "t3");
        Value t4 = g.addBinary(OpKind::Mul, t3, b, "t4");
        Value t5 = g.addBinary(OpKind::Add, t4, c, "t5");
        Value t6 = g.addUnary(OpKind::ReLU, t5, "t6");
        Value t7 = g.addBinary(OpKind::Mul, t6, b, "t7");
        g.addBinary(OpKind::Add, t7, c, "y");
    }});
    // A reduction fed by a chain: sum(relu(a*c + a) * c) -> scalar.
    w.push_back({"sumchain", {{"a", true}, {"c", true}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value a = v["a"], c = v["c"];
        Value t1 = g.addBinary(OpKind::Mul, a, c, "t1");
        Value t2 = g.addBinary(OpKind::Add, t1, a, "t2");
        Value t3 = g.addUnary(OpKind::ReLU, t2, "t3");
        Value t4 = g.addBinary(OpKind::Mul, t3, c, "t4");
        g.addUnary(OpKind::Sum, t4, "y");
    }});
    // Mean-centering (Chapter 32's layernorm building block): y = x - mean(x).
    w.push_back({"meancenter", {{"x", true}, {"inv", false}, {"neg", false}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value x = v["x"], inv = v["inv"], neg = v["neg"];
        Value s = g.addUnary(OpKind::Sum, x, "s");
        Value m = g.addBinary(OpKind::Mul, s, inv, "m");
        Value nm = g.addBinary(OpKind::Mul, m, neg, "nm");
        g.addBinary(OpKind::Add, x, nm, "y");
    }});
    return w;
}

// ---------------------------------------------------------------------------------------------
// A plan = a (possibly fused) graph, its shapes, and the element counts at one concrete N.
// ---------------------------------------------------------------------------------------------
struct Plan {
    Graph graph;
    std::map<int, long long> counts;
    std::map<int, Shape> shapes;
};


// STRUCTURAL GUARD. hammer_core.hpp's boundedReductionFusionPass (Chapter 18, unedited) emits a single-step binary node with
// out.addBinary(op, externalInputs[0], externalInputs[1]). When both operands of that node are the SAME value, the external inputs are
// de-duplicated to ONE entry and externalInputs[1] is read out of bounds. Under -D_GLIBCXX_ASSERTIONS the generator aborts there, under
// AddressSanitizer it reports a heap-buffer-overflow, and without either it happens to read a stale value (an earlier version of this file
// asserted that stale value, which asserted undefined behaviour; it no longer does). The pattern is any binary node whose two operands are
// the same node: y = t*t with t materialised, or y = a*a with a a plain input. The generator therefore REFUSES to run the fusion pass on a
// graph that contains it. The rematerializing rewrite removes it from the cases below (the clones give the node distinct operands).
static bool hasSelfUse(const Graph& g) {
    for (const auto& n : g.nodes())
        if (n->op != OpKind::Input && n->op != OpKind::Const && n->inputs.size() == 2 && n->inputs[0].nodeId == n->inputs[1].nodeId) return true;
    return false;
}

// ---------------------------------------------------------------------------------------------
// Rematerialization (post-hoc, Part 8 Chapter 41). Chapter 16's pass materializes an elementwise result that has
// two consumers (diamond's t5: one feeds the Sum, one feeds the output), because inlining it into both would
// compute it twice. For a CHEAP cone over ONE full-size input that is the wrong trade on a memory-bound machine:
// storing t5 and reading it back costs more bytes than reading `a` again. This pass runs BEFORE the book's fusion
// pass, clones such a cone once per extra use, and leaves the unchanged boundedReductionFusionPass to fuse each copy
// into its consumer. hammer_core.hpp is untouched.
//
// Profitability, in floats of traffic per element (scalars are free):
//   materialize: read the F full-size frontier tensors once, write X, read X back k times     = F + 1 + k
//   rematerialize: every one of the k uses re-reads the frontier                               = k * F
//   clone iff k * F < F + 1 + k   (so k = 2 allows F <= 2, k >= 3 allows F <= 1), and the cone has <= 32 ops.
// Legality: Add/Mul/ReLU only; never a Sum, Input or Const; never the output "y"; full-size only.
// ---------------------------------------------------------------------------------------------
struct RematCandidate { std::string name; int uses = 0, F = 0, ops = 0; bool profitable = false, take = false; };
struct RematStats { int cones = 0, clones = 0; std::string log; std::vector<RematCandidate> cands; };

// force = true skips ONLY the profitability test (the cost rule). Every legality check (Add/Mul/ReLU only, never "y", full-size
// only, the cone-size limit and the clone budget) still applies, so a forced plan is a plan the rule might have chosen on other
// shapes, never an illegal one.
static Graph rematerializeCheapCones(const Graph& g, const std::map<int, long long>& counts, long long N,
                                     int maxConeOps, RematStats& st, bool force = false) {
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("remat: graph is not acyclic");
    std::map<int, int> consumers;  // EDGE uses, which is what boundedReductionFusionPass counts
    for (const auto& n : g.nodes()) consumers[n->id] = 0;
    for (const auto& n : g.nodes()) for (const Value& in : n->inputs) consumers[in.nodeId]++;
    auto isEw = [&](const Node* n) { return n->op == OpKind::Add || n->op == OpKind::Mul || n->op == OpKind::ReLU; };
    // cone(X): X plus every Add/Mul/ReLU input reached through single-consumer edges (what fusion would inline anyway)
    std::function<void(int, std::vector<int>&, std::set<int>&)> cone = [&](int id, std::vector<int>& nodes, std::set<int>& frontier) {
        nodes.push_back(id);
        for (const Value& in : g.node(id)->inputs) {
            const Node* p = g.node(in.nodeId);
            if (isEw(p) && consumers.at(p->id) == 1) cone(p->id, nodes, frontier); else frontier.insert(p->id);
        }
    };
    std::set<int> rematRoots;
    int cloneBudget = static_cast<int>(g.size());   // total clones may not exceed the original graph size
    for (int id : topo.order) {
        const Node* n = g.node(id);
        if (!isEw(n) || consumers.at(id) < 2 || n->debugName == "y") continue;
        if (counts.at(id) != N || N == 1) continue;   // scalar cones are never worth cloning
        std::vector<int> nodes; std::set<int> frontier; cone(id, nodes, frontier);
        int F = 0;
        for (int f : frontier) if (counts.at(f) != 1) ++F;
        const int k = consumers.at(id);
        const int cost = static_cast<int>(nodes.size()) * (k - 1);
        const bool profitable = k * F < F + 1 + k;
        const bool take = (profitable || force) && static_cast<int>(nodes.size()) <= maxConeOps && cost <= cloneBudget;
        st.cands.push_back({n->debugName, k, F, static_cast<int>(nodes.size()), profitable, take});
        st.log += "  candidate " + n->debugName + ": uses=" + std::to_string(k) + " cone ops=" + std::to_string(nodes.size()) +
                  " full-size inputs F=" + std::to_string(F) + " remat traffic " + std::to_string(k * F) + " vs materialize " +
                  std::to_string(F + 1 + k) + (take ? " -> REMAT\n" : " -> keep\n");
        if (take) { rematRoots.insert(id); st.cones++; cloneBudget -= cost; }
    }
    Graph out;
    // Reserve EVERY original name before assigning clone names: a later original node may already be named
    // t_r1, and two cloned cones may otherwise reuse the same child/suffix combination.
    std::set<std::string> allocatedNames;
    for (const auto& n : g.nodes())
        if (!allocatedNames.insert(n->debugName).second)
            throw std::runtime_error("remat: duplicate original name " + n->debugName);
    auto cloneName = [&](const std::string& base) {
        std::string name = base;
        int serial = 0;
        while (!allocatedNames.insert(name).second) name = base + "_u" + std::to_string(++serial);
        return name;
    };
    std::map<int, Value> primary;           // old id -> new value (first copy)
    std::map<int, int> usesSeen;            // remat root -> uses handed out so far
    std::function<Value(int, const std::string&)> cloneCone = [&](int id, const std::string& sfx) -> Value {
        const Node* n = g.node(id);
        if (!(isEw(n) && (consumers.at(id) == 1 || rematRoots.count(id)))) return primary.at(id);
        std::vector<Value> ins;
        for (const Value& in : n->inputs) {
            const Node* p = g.node(in.nodeId);
            ins.push_back((isEw(p) && consumers.at(p->id) == 1) ? cloneCone(p->id, sfx) : primary.at(p->id));
        }
        st.clones++;
        const std::string name = cloneName(n->debugName + sfx);
        if (n->op == OpKind::ReLU) return out.addUnary(OpKind::ReLU, ins[0], name);
        return out.addBinary(n->op, ins[0], ins[1], name);
    };
    // The ORIGINAL goes to the first use and clones to the others: if every use got a clone, the original would have
    // no consumer and the fusion pass would still emit it as a dead kernel.
    auto operandFor = [&](int oldIn) -> Value {
        if (!rematRoots.count(oldIn)) return primary.at(oldIn);
        int k = usesSeen[oldIn]++;
        if (k == 0) return primary.at(oldIn);
        return cloneCone(oldIn, "_r" + std::to_string(k));
    };
    for (int id : topo.order) {
        const Node* n = g.node(id);
        Value v;
        if (n->op == OpKind::Input) v = out.addInput(n->debugName);
        else if (n->op == OpKind::Const) v = out.addConst(n->constValue, n->debugName);
        else if (n->op == OpKind::Sum || n->op == OpKind::ReLU) v = out.addUnary(n->op, operandFor(n->inputs[0].nodeId), n->debugName);
        else if (n->op == OpKind::Add || n->op == OpKind::Mul) {
            Value l = operandFor(n->inputs[0].nodeId); Value r = operandFor(n->inputs[1].nodeId);
            v = out.addBinary(n->op, l, r, n->debugName);
        } else throw std::runtime_error("remat: unexpected fused node in input graph");
        primary[id] = v;
    }
    std::set<std::string> names;
    for (const auto& n : out.nodes()) if (!names.insert(n->debugName).second) throw std::runtime_error("remat: duplicate name " + n->debugName);
    std::map<int, int> cons2;
    for (const auto& n : out.nodes()) for (const Value& in : n->inputs) cons2[in.nodeId]++;
    for (const auto& n : out.nodes())
        if (n->op != OpKind::Input && n->op != OpKind::Const && n->debugName != "y" && cons2[n->id] == 0)
            throw std::runtime_error("remat: node " + n->debugName + " has no consumer (it would become a dead kernel)");
    return out;
}

static Plan makePlan(const Workload& w, long long N, bool fuse, bool remat = false, RematStats* rsOut = nullptr) {
    Graph g;
    std::map<std::string, Value> in;
    std::map<int, Shape> declared;
    for (const auto& kv : w.inputs) {
        Value v = g.addInput(kv.first);
        in[kv.first] = v;
        declared[v.nodeId] = kv.second ? Shape{{static_cast<int>(N)}} : Shape{};
    }
    w.build(g, in);
    std::map<int, Shape> shapes = inferShapes(g, declared);
    std::map<int, long long> counts;
    for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
    if (remat) {
        RematStats rs;
        Graph r = rematerializeCheapCones(g, counts, N, 32, rs);
        std::map<int, Shape> d2;
        for (const auto& n : r.nodes())
            if (n->op == OpKind::Input)
                for (const auto& kv : w.inputs) if (kv.first == n->debugName) d2[n->id] = kv.second ? Shape{{static_cast<int>(N)}} : Shape{};
        g = std::move(r);
        shapes = inferShapes(g, d2);
        counts.clear();
        for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
        if (rsOut) *rsOut = rs;
    }
    Plan p;
    if (!fuse) { p.graph = std::move(g); p.shapes = shapes; p.counts = counts; return p; }
    if (hasSelfUse(g)) { std::fprintf(stderr, "generator: refusing to fuse a graph with a binary node whose two operands are the same value (see hasSelfUse)\n"); std::exit(2); }
    FusionResult fr = boundedReductionFusionPass(g, counts, 1000000);
    for (const auto& n : fr.graph.nodes()) {
        int oldId = fr.representativeOldId.at(n->id);
        p.shapes[n->id] = shapes.at(oldId);
        p.counts[n->id] = counts.at(oldId);
    }
    p.graph = std::move(fr.graph);
    return p;
}

// Fusion must not change the answer. Evaluate original and fused graphs with the book's own
// interpreter on small deterministic inputs and compare every output element.
static bool fusionPreservesSemantics(const Workload& w, std::string& report) {
    const long long N = 64;
    std::map<std::string, std::vector<float>> inputs;
    for (const auto& kv : w.inputs) {
        std::vector<float> v(kv.second ? static_cast<size_t>(N) : 1u);
        for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(0.37f * static_cast<float>(i) + (kv.first[0] % 7)) * 0.9f;
        if (!kv.second) v[0] = 0.5f;
        inputs[kv.first] = v;
    }
    Plan plain = makePlan(w, N, false), fused = makePlan(w, N, true);
    auto A = evaluateArrays(plain.graph, inputs, plain.counts);
    auto B = evaluateArrays(fused.graph, inputs, fused.counts);
    const auto& ya = A.at("y"); const auto& yb = B.at("y");
    bool ok = ya.size() == yb.size();
    float worst = 0.0f;
    for (size_t i = 0; ok && i < ya.size(); ++i) {
        float d = std::fabs(ya[i] - yb[i]) / (1.0f + std::fabs(ya[i]));
        worst = std::max(worst, d);
        if (d > 1e-5f) ok = false;
    }
    report = "unfused nodes=" + std::to_string(plain.graph.size()) + " fused nodes=" + std::to_string(fused.graph.size()) +
             " worst relative difference=" + std::to_string(worst);
    return ok;
}


// Self-checks for the rematerialization pass, run at generation time. A held-out set of graphs the pass was NOT
// designed around, with the decision it must make, and the interpreter comparing every rewritten graph with the
// original. A wrong decision or a changed answer fails generation (the generator exits nonzero).
//
// Chapter 42 adds the three graphs whose decisions straddle the cost rule's boundary k*F == F+1+k (help, tie, lose), and for each
// of them the generator's OWN count of floats moved per element by the whole fused plan, with the rewrite (forced recompute) and
// without it (materialise). planTraffic() is that count: every fused kernel reads each distinct full-size input once and writes its
// output once if it is full-size; scalars (reduction results) are free.
static long long planTraffic(const Graph& g, const std::map<int, long long>& counts, long long N) {
    if (hasSelfUse(g)) return -1;      // the fusion pass cannot be run on this graph (see hasSelfUse)
    FusionResult fr = boundedReductionFusionPass(g, counts, 1000000);
    std::map<int, long long> c;
    for (const auto& n : fr.graph.nodes()) c[n->id] = counts.at(fr.representativeOldId.at(n->id));
    long long total = 0;
    for (const auto& n : fr.graph.nodes()) {
        if (n->op == OpKind::Input || n->op == OpKind::Const) continue;
        std::set<int> distinct;
        for (const Value& in : n->inputs) if (c.at(in.nodeId) == N) distinct.insert(in.nodeId);
        total += static_cast<long long>(distinct.size()) + (c.at(n->id) == N ? 1 : 0);
    }
    return total;
}

struct RematCase {
    std::string name; int expectCones;
    std::function<void(Graph&, std::map<std::string, Value>&)> build;
    std::vector<std::string> extra = {};   // additional FULL-SIZE inputs (d, e): the tie and lose graphs must have every input full-size
    std::string root = "";                 // the candidate whose (uses, F) is checked
    int expectK = -1, expectF = -1;
    int expectForcedCones = -1;            // cones taken when the profitability test is skipped (legality still applies)
    int trafficMaterialise = -1, trafficRecompute = -1;   // floats per element for the whole plan, without / with the rewrite
    // The fused plan of the UNREWRITTEN graph (the "materialise" arm) must also compute the right answer, EXCEPT for a graph that contains a
    // binary node with the same value on both operands: hammer_core.hpp's fusion pass reads out of bounds there (see hasSelfUse), so the
    // generator refuses to build that arm. The flag below says the case is such a graph; the case then asserts that the guard fires, that no
    // fusion pass was run on the unrewritten graph, and that the rewritten graphs (which no longer contain the pattern) are still correct.
    bool selfUseGuard = false;
    int expectClones = -1;                 // number of cloned nodes in the auto plan (a clone of a reduction would show up here)
};
static bool rematSelfChecks(std::string& report) {
    const long long N = 64;
    std::vector<RematCase> cases = {
        {"k=2, F=2: t=a*c+a feeds sum and y", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"], c = v["c"];
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, a, c, "t1"), a, "t");
            Value s = g.addUnary(OpKind::Sum, t, "s");
            g.addBinary(OpKind::Add, s, g.addBinary(OpKind::Mul, t, c, "y2"), "y"); }, {}, "t", 2, 2, 1, 7, 5},
        {"k=3, F=2: three uses of a two-input cone must be refused (the boundary k*F == F+1+k)", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"], c = v["c"];
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, a, c, "t1"), a, "t");
            Value s = g.addUnary(OpKind::Sum, t, "s");
            Value u = g.addBinary(OpKind::Mul, t, c, "u");
            Value w2 = g.addBinary(OpKind::Add, t, c, "w2");
            g.addBinary(OpKind::Add, g.addBinary(OpKind::Add, s, u, "p"), w2, "y"); }, {}, "t", 3, 2, 1},
        {"k=3, F=1: three uses of a one-input cone are recomputed", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value c = v["c"];
            Value t = g.addUnary(OpKind::ReLU, v["a"], "t");
            Value s = g.addUnary(OpKind::Sum, t, "s");
            Value u = g.addBinary(OpKind::Mul, t, c, "u");
            Value w2 = g.addBinary(OpKind::Add, t, c, "w2");
            g.addBinary(OpKind::Add, g.addBinary(OpKind::Add, s, u, "p"), w2, "y"); }, {}, "t", 3, 1, 1},
        {"tie, k=2, F=3: t=a*c+d, all inputs full-size, rule says keep (6 < 6 is false)", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, v["a"], v["c"], "t1"), v["d"], "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s"), t, "y"); }, {"d"}, "t", 2, 3, 1, 7, 7},
        {"lose, k=2, F=4: t=a*c+d*e, all inputs full-size, rule says keep (8 < 7 is false)", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, v["a"], v["c"], "t1"), g.addBinary(OpKind::Mul, v["d"], v["e"], "t2"), "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s"), t, "y"); }, {"d", "e"}, "t", 2, 4, 1, 8, 9},
        {"self-use: y = t*t", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"], b = v["b"];
            Value t = g.addBinary(OpKind::Mul, g.addUnary(OpKind::ReLU, a, "r"), b, "t");
            g.addBinary(OpKind::Mul, t, t, "y"); }, {}, "t", 2, 1, 1, -1, -1, true},
        {"clone-name collision: a live original already owns t_r1", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addUnary(OpKind::ReLU, v["a"], "t");
            Value existing = g.addUnary(OpKind::ReLU, v["a"], "t_r1");
            Value square = g.addBinary(OpKind::Mul, t, t, "square");
            g.addBinary(OpKind::Add, square, existing, "y"); }, {}, "", -1, -1, -1, -1, -1, true},
        {"the cone IS the output: nothing to clone, even when forced", 0, [](Graph& g, std::map<std::string, Value>& v) {
            g.addUnary(OpKind::ReLU, g.addBinary(OpKind::Mul, v["a"], v["b"], "t"), "y"); }, {}, "", -1, -1, 0},
        {"a shared REDUCTION is never cloned, even when forced", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value s = g.addUnary(OpKind::Sum, v["a"], "s");
            g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, v["a"], s, "u"), s, "y"); }, {}, "", -1, -1, 0},
        {"a 33-op cone is over the size limit: refused even when forced", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = v["a"];
            for (int i = 0; i < 33; ++i) t = g.addBinary(OpKind::Add, t, v["c"], "c" + std::to_string(i));
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s"), t, "y"); }, {}, "c32", 2, 2, 0},
        {"a reduction feeding a cone is a frontier input, never part of the clone", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"];
            Value s0 = g.addUnary(OpKind::Sum, a, "s0");
            Value t = g.addBinary(OpKind::Mul, a, s0, "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s1"), t, "y"); }, {}, "t", 2, 1, 1, -1, -1, false, 1},
        {"cone feeding two Sums", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addBinary(OpKind::Mul, g.addUnary(OpKind::ReLU, v["a"], "r"), v["b"], "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s1"), g.addUnary(OpKind::Sum, t, "s2"), "y"); }},
        {"nested: a shared cone inside a second reduction", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value b = v["b"];
            Value t3 = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, g.addUnary(OpKind::ReLU, v["a"], "t1"), b, "t2"), b, "t3");
            Value s = g.addUnary(OpKind::Sum, t3, "s");
            Value s2 = g.addUnary(OpKind::Sum, g.addBinary(OpKind::Mul, t3, b, "y2"), "s2");
            g.addBinary(OpKind::Add, s, s2, "y"); }},
    };
    bool ok = true;
    report.clear();
    for (const RematCase& rc : cases) {
        Graph g;
        std::map<std::string, Value> in;
        std::map<int, Shape> declared;
        std::map<std::string, std::vector<float>> inputs;
        std::vector<std::string> names = {"a", "b", "c"};
        for (const std::string& e : rc.extra) names.push_back(e);
        std::map<std::string, bool> isVec;
        for (const std::string& nm : names) {
            Value v = g.addInput(nm);
            in[nm] = v;
            const bool vec = nm != "b";     // b is the scalar input, unless a case does not use it
            isVec[nm] = vec;
            declared[v.nodeId] = vec ? Shape{{static_cast<int>(N)}} : Shape{};
            std::vector<float> d(vec ? static_cast<size_t>(N) : 1u);
            for (size_t i = 0; i < d.size(); ++i) d[i] = std::sin(0.31f * static_cast<float>(i) + nm[0]) * 0.8f;
            if (!vec) d[0] = 0.6f;
            inputs[nm] = d;
        }
        rc.build(g, in);
        std::map<int, Shape> shapes = inferShapes(g, declared);
        std::map<int, long long> counts;
        for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
        auto A = evaluateArrays(g, inputs, counts);
        // One helper: rewrite (auto or forced), run the interpreter on the rewritten and on the fused rewritten graph, return worst difference.
        struct Outcome { RematStats rs; float worst; long long traffic; };
        auto trial = [&](bool force) {
            Outcome o; o.worst = 0.0f;
            Graph r = rematerializeCheapCones(g, counts, N, 32, o.rs, force);
            std::map<int, Shape> d2;
            for (const auto& n : r.nodes()) if (n->op == OpKind::Input) d2[n->id] = declared.at(in.at(n->debugName).nodeId);
            std::map<int, Shape> shapes2 = inferShapes(r, d2);
            std::map<int, long long> counts2;
            for (const auto& kv : shapes2) counts2[kv.first] = numElements(kv.second);
            auto B = evaluateArrays(r, inputs, counts2);
            if (hasSelfUse(r)) { o.worst = 1e9f; o.traffic = -1; return o; }   // the rewrite must remove the pattern; the fusion pass is never run on it
            FusionResult fr = boundedReductionFusionPass(r, counts2, 1000000);
            std::map<int, long long> counts3;
            for (const auto& n : fr.graph.nodes()) counts3[n->id] = counts2.at(fr.representativeOldId.at(n->id));
            auto C = evaluateArrays(fr.graph, inputs, counts3);
            for (const auto* X : {&B, &C}) {
                const auto& ya = A.at("y"); const auto& yb = X->at("y");
                if (ya.size() != yb.size()) { o.worst = 1e9f; continue; }
                for (size_t i = 0; i < ya.size(); ++i) o.worst = std::max(o.worst, std::fabs(ya[i] - yb[i]) / (1.0f + std::fabs(ya[i])));
            }
            o.traffic = planTraffic(r, counts2, N);
            return o;
        };
        const Outcome au = trial(false), fo = trial(true);
        const bool guardFires = hasSelfUse(g);
        const long long keepTraffic = planTraffic(g, counts, N);
        float keepWorst = 0.0f;
        if (!guardFires) {
            FusionResult kf = boundedReductionFusionPass(g, counts, 1000000);
            std::map<int, long long> kc;
            for (const auto& n : kf.graph.nodes()) kc[n->id] = counts.at(kf.representativeOldId.at(n->id));
            auto K = evaluateArrays(kf.graph, inputs, kc);
            const auto& ya = A.at("y"); const auto& yb = K.at("y");
            if (ya.size() != yb.size()) keepWorst = 1e9f;
            else for (size_t i = 0; i < ya.size(); ++i) keepWorst = std::max(keepWorst, std::fabs(ya[i] - yb[i]) / (1.0f + std::fabs(ya[i])));
        }
        bool right = (au.rs.cones == rc.expectCones) && au.worst <= 1e-5f && fo.worst <= 1e-5f;
        std::string detail;
        if (guardFires != rc.selfUseGuard) { right = false; detail += std::string(" the self-use guard ") + (guardFires ? "FIRED but the case does not expect it;" : "did NOT fire but the case expects it;"); }
        if (guardFires) detail += " self-use guard: the unrewritten graph has a binary node with the same operand twice, so its fusion pass was NOT run (out-of-bounds in hammer_core.hpp);";
        else if (keepWorst > 1e-5f) { right = false; detail += " the unrewritten fused plan is WRONG (worst " + std::to_string(keepWorst) + ");"; }
        if (rc.expectForcedCones >= 0 && fo.rs.cones != rc.expectForcedCones) { right = false; detail += " forced cones=" + std::to_string(fo.rs.cones) + " (expected " + std::to_string(rc.expectForcedCones) + ");"; }
        for (const RematCandidate& cd : fo.rs.cands) if (cd.take && (cd.name == "y" || cd.name == "s")) { right = false; detail += " forced pass took " + cd.name + ";"; }
        if (rc.expectClones >= 0 && au.rs.clones != rc.expectClones) { right = false; detail += " clones=" + std::to_string(au.rs.clones) + " (expected " + std::to_string(rc.expectClones) + ");"; }
        if (!rc.root.empty()) {
            const RematCandidate* cd = nullptr;
            for (const RematCandidate& x : au.rs.cands) if (x.name == rc.root) cd = &x;
            if (!cd) { right = false; detail += " no candidate " + rc.root + ";"; }
            else {
                detail += " k=" + std::to_string(cd->uses) + " F=" + std::to_string(cd->F) + " k*F=" + std::to_string(cd->uses * cd->F) + " vs F+1+k=" + std::to_string(cd->F + 1 + cd->uses) + ";";
                if (rc.expectK >= 0 && (cd->uses != rc.expectK || cd->F != rc.expectF)) { right = false; detail += " EXPECTED k=" + std::to_string(rc.expectK) + " F=" + std::to_string(rc.expectF) + ";"; }
            }
        }
        if (rc.trafficMaterialise >= 0 && !guardFires) {
            detail += " plan traffic: materialise " + std::to_string(keepTraffic) + ", recompute " + std::to_string(fo.traffic) + ";";
            if (keepTraffic != rc.trafficMaterialise || fo.traffic != rc.trafficRecompute) { right = false; detail += " EXPECTED " + std::to_string(rc.trafficMaterialise) + " and " + std::to_string(rc.trafficRecompute) + ";"; }
        }
        ok = ok && right;
        report += std::string("  ") + (right ? "ok   " : "FAIL ") + rc.name + ": cones=" + std::to_string(au.rs.cones) + " (expected " +
                  std::to_string(rc.expectCones) + "), worst difference " + std::to_string(std::max(au.worst, fo.worst)) + "," + detail + "\n";
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// The optimized (v2) backend. Same emitSteps() idea as Chapter 18 -- one C++ expression per fused
// step -- but with five changes. Part 8 measures them TOGETHER (fused_v2 against fused_v1); it does not
// ablate them one at a time, so no chapter may attribute a speed-up to any single one of them:
//   1. grid-stride loops, so the grid is one occupancy-sized wave, not ceil(n / 256) blocks
//   2. input classes: a full-size input is read as ext[i]; a size-1 input is read ONCE before the
//      loop; only an irregular broadcast keeps the "% count" of Chapter 18
//   3. float4 loads/stores when every input is full-size and n % 4 == 0
//   4. reductions accumulate in a register, reduce in shared memory, and issue ONE atomicAdd per
//      block instead of one per element
//   5. a runtime n, so one generated kernel serves every problem size
// ---------------------------------------------------------------------------------------------
enum InputClass { FULL = 0, SCALAR = 1, GENERAL = 2 };
static const char* kLaneName[4] = {"x", "y", "z", "w"};

static std::string v2Operand(const FusedOperand& o, const std::vector<int>& cls, const std::vector<std::string>& stepVars,
                             bool vec4, int lane) {
    if (o.kind == OperandKind::PriorStep) return stepVars[static_cast<size_t>(o.index)];
    int i = o.index;
    std::string idx = std::to_string(i);
    if (cls[static_cast<size_t>(i)] == SCALAR) return "sc" + idx;
    if (vec4) return "v" + idx + "." + kLaneName[lane];
    return "e" + idx;
}

// Emits the step lines for one lane; returns the final expression.
static std::string v2Steps(const std::vector<FusedStep>& steps, bool isReduction, const std::vector<int>& cls, bool vec4,
                           int lane, std::vector<std::string>& lines) {
    std::vector<std::string> stepVars;
    std::string suffix = vec4 ? std::string("_") + kLaneName[lane] : std::string();
    size_t stepCount = isReduction ? steps.size() - 1 : steps.size();
    for (size_t s = 0; s < stepCount; ++s) {
        const FusedStep& st = steps[s];
        std::string expr;
        auto op = [&](size_t k) { return v2Operand(st.operands[k], cls, stepVars, vec4, lane); };
        if (st.op == OpKind::ReLU) expr = "fmaxf(0.0f, " + op(0) + ")";
        else if (st.op == OpKind::Add) expr = op(0) + " + " + op(1);
        else expr = op(0) + " * " + op(1);
        std::string var = "step" + std::to_string(s) + suffix;
        lines.push_back("const float " + var + " = " + expr + ";");
        stepVars.push_back(var);
    }
    if (isReduction) return v2Operand(steps.back().operands[0], cls, stepVars, vec4, lane);
    return stepVars.back();
}

static std::string v2Params(size_t numExt, const std::vector<int>& cls, bool withOut) {
    std::string s;
    for (size_t i = 0; i < numExt; ++i) s += "const float* __restrict__ ext" + std::to_string(i) + ", ";
    s += withOut ? "float* __restrict__ out, long long n" : "float* __restrict__ out, long long n";
    for (size_t i = 0; i < numExt; ++i)
        if (cls[i] == GENERAL) s += ", long long extCount" + std::to_string(i);
    return s;
}

static std::string v2Loads(const std::vector<int>& cls, bool vec4, const std::string& idx, const std::string& indent,
                           const std::vector<FusedStep>& steps, bool isReduction) {
    // Only emit loads for externals that some step reads.
    std::set<int> used;
    size_t stepCount = steps.size();
    for (size_t s = 0; s < stepCount; ++s)
        for (const FusedOperand& o : steps[s].operands)
            if (o.kind == OperandKind::ExternalInput) used.insert(o.index);
    (void)isReduction;
    std::string out;
    for (int i : used) {
        std::string k = std::to_string(i);
        if (cls[static_cast<size_t>(i)] == SCALAR) continue;
        if (cls[static_cast<size_t>(i)] == GENERAL) out += indent + "const float e" + k + " = ext" + k + "[" + idx + " % extCount" + k + "];\n";
        else if (vec4) out += indent + "const float4 v" + k + " = reinterpret_cast<const float4*>(ext" + k + ")[" + idx + "];\n";
        else out += indent + "const float e" + k + " = ext" + k + "[" + idx + "];\n";
    }
    return out;
}

static std::string v2Hoists(const std::vector<int>& cls, const std::vector<FusedStep>& steps) {
    std::set<int> used;
    for (const FusedStep& st : steps)
        for (const FusedOperand& o : st.operands)
            if (o.kind == OperandKind::ExternalInput) used.insert(o.index);
    std::string out;
    for (int i : used)
        if (cls[static_cast<size_t>(i)] == SCALAR)
            out += "    const float sc" + std::to_string(i) + " = ext" + std::to_string(i) + "[0];\n";
    return out;
}

// rev (post-hoc, Chapter 41.9): visit the elements of a grid-stride loop in DESCENDING order, so the output kernel of a
// two-pass plan starts at the end of the input that the first pass read last (most likely still in L2). Every output element
// is still computed from exactly the same inputs by exactly the same arithmetic; only the order of the visits changes.
static std::string v2ElementwiseKernel(const std::string& name, const LoweredNode& L, size_t numExt,
                                       const std::vector<int>& cls, bool vec4, bool rev = false) {
    std::string src = "__global__ void " + name + "(" + v2Params(numExt, cls, true) + ") {\n";
    src += v2Hoists(cls, L.steps);
    src += "    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;\n";
    if (vec4) {
        src += "    const long long n4 = n >> 2;\n";
        if (rev) {
            src += "    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n4; j += stride) {\n";
            src += "        const long long i = n4 - 1 - j;\n";
        } else {
            src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {\n";
        }
        src += v2Loads(cls, true, "i", "        ", L.steps, false);
        std::vector<std::string> lines; std::string fin[4];
        for (int lane = 0; lane < 4; ++lane) fin[lane] = v2Steps(L.steps, false, cls, true, lane, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        reinterpret_cast<float4*>(out)[i] = make_float4(" + fin[0] + ", " + fin[1] + ", " + fin[2] + ", " + fin[3] + ");\n";
    } else {
        if (rev) {
            src += "    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n; j += stride) {\n";
            src += "        const long long i = n - 1 - j;\n";
        } else {
            src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {\n";
        }
        src += v2Loads(cls, false, "i", "        ", L.steps, false);
        std::vector<std::string> lines;
        std::string fin = v2Steps(L.steps, false, cls, false, 0, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        out[i] = " + fin + ";\n";
    }
    src += "    }\n}\n";
    return src;
}

static std::string v2ReductionKernel(const std::string& name, const LoweredNode& L, size_t numExt,
                                     const std::vector<int>& cls, bool vec4) {
    std::string src = "__global__ void __launch_bounds__(256) " + name + "(" + v2Params(numExt, cls, true) + ") {\n";
    src += v2Hoists(cls, L.steps);
    src += "    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;\n";
    src += "    float acc = 0.0f;\n";
    if (vec4) {
        src += "    const long long n4 = n >> 2;\n";
        src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {\n";
        src += v2Loads(cls, true, "i", "        ", L.steps, true);
        std::vector<std::string> lines; std::string fin[4];
        for (int lane = 0; lane < 4; ++lane) fin[lane] = v2Steps(L.steps, true, cls, true, lane, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        acc += (" + fin[0] + " + " + fin[1] + ") + (" + fin[2] + " + " + fin[3] + ");\n";
    } else {
        src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {\n";
        src += v2Loads(cls, false, "i", "        ", L.steps, true);
        std::vector<std::string> lines;
        std::string fin = v2Steps(L.steps, true, cls, false, 0, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        acc += " + fin + ";\n";
    }
    src += "    }\n";
    src += "    __shared__ float sh[256];\n";
    src += "    sh[threadIdx.x] = acc;\n";
    src += "    __syncthreads();\n";
    src += "    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {\n";
    src += "        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];\n";
    src += "        __syncthreads();\n";
    src += "    }\n";
    src += "    if (threadIdx.x == 0) atomicAdd(out, sh[0]);\n";
    src += "}\n";
    return src;
}

// ---------------------------------------------------------------------------------------------
// Plan emission
// ---------------------------------------------------------------------------------------------
struct EmittedPlan {
    std::string id, workload, mode;
    long long fixedN = 0;
    int kernels = 0;
    double floatsPerElem = 0.0;
    std::vector<std::string> nodeNames;
    std::vector<int> nodeKind;     // 0 input, 2 temp, 3 output
    std::vector<int> nodeScalesN;  // 1 if the tensor has n elements, 0 if it has 1
    std::string source;
};

static bool isLeaf(const Node* n) { return n->op == OpKind::Input || n->op == OpKind::Const; }

static EmittedPlan emitPlan(const Workload& w, const std::string& mode, long long N, long long fixedN, const std::string& id) {
    const bool fuse = (mode != "unfused_v2");
    const bool v1 = (mode == "fused_v1");
    const bool rev = (mode == "fused_v2_remat_rev");   // post-hoc: remat plan whose elementwise (output) kernels visit elements in descending order
    Plan p = makePlan(w, N, fuse, mode == "fused_v2_remat" || rev);
    const Graph& g = p.graph;
    TopoResult topo = topologicalSort(g);
    EmittedPlan e;
    e.id = id; e.workload = w.name; e.mode = mode; e.fixedN = fixedN;

    std::map<int, int> slot;  // node id -> index into d[]
    for (size_t i = 0; i < topo.order.size(); ++i) {
        const Node* n = g.node(topo.order[i]);
        slot[n->id] = static_cast<int>(i);
        e.nodeNames.push_back(n->debugName);
        e.nodeKind.push_back(isLeaf(n) ? 0 : (n->debugName == "y" ? 3 : 2));
        long long c = p.counts.at(n->id);
        if (c != 1 && c != N) throw std::runtime_error("workload tensor is neither scalar nor [N]");
        e.nodeScalesN.push_back(c == N && N != 1 ? 1 : 0);
    }
    auto cntExpr = [&](int nodeId) -> std::string {
        if (v1) return std::to_string(p.counts.at(nodeId));
        return p.counts.at(nodeId) == 1 ? std::string("1") : std::string("n");
    };

    std::string kernels, launches;
    double floats = 0.0;
    for (int nodeId : topo.order) {
        const Node* n = g.node(nodeId);
        if (isLeaf(n)) continue;
        e.kernels++;
        const bool red = isReductionNode(n);
        LoweredNode L = lowerNode(n, p.shapes, p.counts);
        std::string kname = "k_" + id + "_" + n->debugName;
        std::string outD = "d[" + std::to_string(slot.at(nodeId)) + "]";
        std::vector<std::string> extD;
        for (const Value& in : n->inputs) extD.push_back("d[" + std::to_string(slot.at(in.nodeId)) + "]");
        // traffic model: every non-scalar input read once, plus the non-scalar output written once
        for (const Value& in : n->inputs) if (p.counts.at(in.nodeId) == N && N != 1) floats += 1.0;
        if (p.counts.at(nodeId) == N && N != 1) floats += 1.0;

        if (v1) {
            kernels += generateCudaKernelForNode(kname, n, L) + "\n";
            long long extent = red ? L.nest.loops.back().extent : p.counts.at(nodeId);
            std::string args;
            for (const auto& d : extD) args += d + ", ";
            for (const Value& in : n->inputs) args += std::to_string(p.counts.at(in.nodeId)) + ", ";
            args += outD;
            if (!red) args += ", " + std::to_string(extent);
            if (red) launches += "    cudaMemsetAsync(" + outD + ", 0, sizeof(float), st);\n";
            launches += "    HAMMER_LAUNCH(" + kname + ", static_cast<unsigned>((" + std::to_string(extent) + "LL + 255) / 256), 256, st, " + args + ");\n";
            continue;
        }

        // v2: classify every external input against the loop extent of this kernel.
        long long extent = red ? L.nest.loops.back().extent : p.counts.at(nodeId);
        std::vector<int> cls;
        bool anyGeneral = false, allFullOrScalar = true;
        for (const Value& in : n->inputs) {
            long long c = p.counts.at(in.nodeId);
            int k = (c == extent) ? FULL : (c == 1 ? SCALAR : GENERAL);
            if (extent == 1) k = (c == 1) ? FULL : GENERAL;  // a size-1 kernel reading a scalar: plain index 0
            cls.push_back(k);
            if (k == GENERAL) anyGeneral = true;
        }
        (void)allFullOrScalar;
        if (red && extent != N) throw std::runtime_error("reduction extent must equal N for these workloads");
        const bool canVec = !anyGeneral && extent == N;
        std::string ksrc = red ? v2ReductionKernel(kname + "_lane1", L, n->inputs.size(), cls, false)
                               : v2ElementwiseKernel(kname + "_lane1", L, n->inputs.size(), cls, false, rev);
        kernels += ksrc + "\n";
        if (canVec)
            kernels += (red ? v2ReductionKernel(kname + "_lane4", L, n->inputs.size(), cls, true)
                            : v2ElementwiseKernel(kname + "_lane4", L, n->inputs.size(), cls, true, rev)) + "\n";

        std::string cn = red ? "n" : cntExpr(nodeId);
        std::string args;
        for (const auto& d : extD) args += d + ", ";
        args += outD + ", " + cn;
        for (size_t i = 0; i < n->inputs.size(); ++i)
            if (cls[i] == GENERAL) args += ", " + cntExpr(n->inputs[i].nodeId);
        launches += "    {\n";
        if (red) launches += "        cudaMemsetAsync(" + outD + ", 0, sizeof(float), st);\n";
        launches += "        const long long cn = " + cn + ";\n";
        if (canVec) {
            launches += "        if ((cn & 3) == 0) {\n";
            launches += "            HAMMER_LAUNCH(" + kname + "_lane4, hammer_grid(" + kname + "_lane4, cn / 4), 256, st, " + args + ");\n";
            launches += "        } else {\n";
            launches += "            HAMMER_LAUNCH(" + kname + "_lane1, hammer_grid(" + kname + "_lane1, cn), 256, st, " + args + ");\n";
            launches += "        }\n";
        } else {
            launches += "        HAMMER_LAUNCH(" + kname + "_lane1, hammer_grid(" + kname + "_lane1, cn), 256, st, " + args + ");\n";
        }
        launches += "    }\n";
    }
    e.floatsPerElem = floats;
    std::string s = "// GENERATED by 110_hammer_bench_codegen.cc -- plan " + id + " (workload " + w.name + ", mode " + mode + ")\n";
    s += "// Kernels: " + std::to_string(e.kernels) + "   modelled traffic: " + std::to_string(static_cast<int>(floats)) + " floats per element\n";
    s += "#pragma once\n\n" + kernels;
    s += "inline void hammer_run_" + id + "(float** d, long long n, cudaStream_t st) {\n    (void)n;\n" + launches + "}\n";
    e.source = s;
    return e;
}

static void writeText(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << text;
}

int main(int argc, char** argv) {
    std::string outDir = "generated";
    std::vector<long long> v1Sizes = {65536, 1048576, 16777216, 67108864};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--v1-sizes" && i + 1 < argc) {
            v1Sizes.clear();
            std::stringstream ss(argv[++i]); std::string tok;
            while (std::getline(ss, tok, ',')) v1Sizes.push_back(std::stoll(tok));
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    mkdir(outDir.c_str(), 0755);
    const long long NSYM = 4096;  // symbolic size used to generate the n-independent v2 plans

    std::vector<EmittedPlan> plans;
    bool ok = true;
    std::printf("=== Chapter 36: generating Part 8 benchmark plans ===\n\n");
    {
        std::string rr;
        bool rok = rematSelfChecks(rr);
        std::printf("rematerialization held-out checks: %s\n%s\n", rok ? "all passed" : "FAILED", rr.c_str());
        ok = ok && rok;
    }
    for (const Workload& w : workloads()) {
        std::string report;
        bool sem = fusionPreservesSemantics(w, report);
        std::printf("[%s] fusion preserves semantics (interpreter, N=64): %s  (%s)\n", w.name.c_str(), sem ? "yes" : "NO", report.c_str());
        ok = ok && sem;
        plans.push_back(emitPlan(w, "unfused_v2", NSYM, 0, w.name + "_unfused_v2"));
        plans.push_back(emitPlan(w, "fused_v2", NSYM, 0, w.name + "_fused_v2"));
        {   // post-hoc rematerialization (Chapter 41): registered only where it changes the plan; a no-op must reproduce fused_v2 exactly
            RematStats rs;
            Plan rp = makePlan(w, NSYM, true, true, &rs);
            std::printf("[%s] rematerialization: %d cone(s), %d clone(s)\n%s", w.name.c_str(), rs.cones, rs.clones, rs.log.c_str());
            if (rs.cones > 0) {
                plans.push_back(emitPlan(w, "fused_v2_remat", NSYM, 0, w.name + "_fused_v2_remat"));
                if (w.name == "diamond") {   // Chapter 41.9: the same plan with its output kernel walking the array backwards
                    plans.push_back(emitPlan(w, "fused_v2_remat_rev", NSYM, 0, w.name + "_fused_v2_remat_rev"));
                    // Static proof that the reverse plan differs from the remat plan ONLY in its loop headers: delete the two
                    // `const long long i = ... - 1 - j;` lines, turn the two `j` headers back into `i` headers, rename the plan id,
                    // and the text must equal the remat plan's text. (Correctness tests cannot tell that a reversal was applied at all.)
                    std::string a = plans[plans.size() - 1].source, b = plans[plans.size() - 2].source;
                    auto replaceAll = [](std::string t, const std::string& from, const std::string& to) {
                        size_t p = 0; int count = 0;
                        while ((p = t.find(from, p)) != std::string::npos) { t.replace(p, from.size(), to); p += to.size(); ++count; }
                        return std::make_pair(t, count);
                    };
                    int reversals = 0;
                    auto r1 = replaceAll(a, "        const long long i = n4 - 1 - j;\n", ""); reversals += r1.second;
                    auto r2 = replaceAll(r1.first, "        const long long i = n - 1 - j;\n", ""); reversals += r2.second;
                    std::string t = r2.first;
                    for (const char* pr : {"long long j = ", "; j < ", "; j += stride"}) {
                        std::string from = pr, to = pr; to[to.find('j')] = 'i';
                        t = replaceAll(t, from, to).first;
                    }
                    t = replaceAll(t, "fused_v2_remat_rev", "fused_v2_remat").first;
                    t = replaceAll(t, "mode fused_v2_remat)", "mode fused_v2_remat)").first;
                    const bool onlyHeaders = (reversals == 2) && (t == b);
                    std::printf("[%s] reverse-order plan differs from the remat plan only in its 2 loop headers: %s\n", w.name.c_str(), onlyHeaders ? "yes" : "NO");
                    ok = ok && onlyHeaders;
                }
            }
            else {
                EmittedPlan same = emitPlan(w, "fused_v2_remat", NSYM, 0, w.name + "_fused_v2");
                std::string a = same.source, b = plans.back().source;
                auto strip = [](std::string t) { size_t p; while ((p = t.find("fused_v2_remat")) != std::string::npos) t.replace(p, 14, "fused_v2"); return t; };
                const bool identical = strip(a) == strip(b);
                std::printf("[%s] rematerialization is a no-op here; plan identical to fused_v2: %s\n", w.name.c_str(), identical ? "yes" : "NO");
                ok = ok && identical;
            }
        }
        for (long long n : v1Sizes) plans.push_back(emitPlan(w, "fused_v1", n, n, w.name + "_fused_v1_n" + std::to_string(n)));
    }
    std::string reg = "// GENERATED by 110_hammer_bench_codegen.cc -- plan registry\n#pragma once\n";
    reg += "#ifndef HAMMER_LAUNCH\n#define HAMMER_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)\n#endif\n";
    reg += "#include <map>\n";
    reg += "#ifndef HAMMER_PROBE_CAP\n#define HAMMER_PROBE_CAP() 0\n#endif\n";
    reg += "static inline int hammer_sm_count() {\n    static int v = 0;\n    if (!v) { int sm = 0; cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0); v = (sm > 0 ? sm : 1); }\n    return v;\n}\n";
    reg += "// Grid for a grid-stride kernel of 256-thread blocks: exactly one full resident wave (the occupancy the compiler\n";
    reg += "// reports for THIS kernel, times the SM count), or fewer blocks if the work does not fill it. A fixed blocks-per-SM\n";
    reg += "// cap would leave a partly filled second wave whenever registers limit residency below the cap.\n";
    reg += "template <class K> static inline unsigned hammer_grid(K kernel, long long work, int waves = 1) {\n";
    reg += "    static std::map<const void*, int> cache;\n    const void* key = reinterpret_cast<const void*>(kernel);\n";
    reg += "    auto it = cache.find(key);\n    if (it == cache.end()) { int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, 256, 0); if (nb < 1) nb = 1; it = cache.emplace(key, nb).first; }\n";
    reg += "    long long cap = static_cast<long long>(it->second) * hammer_sm_count() * waves;\n    long long b = (work + 255) / 256;\n    if (b < 1) b = 1;\n    if (b > cap) b = cap;\n    if (HAMMER_PROBE_CAP() > 0 && b > HAMMER_PROBE_CAP()) b = HAMMER_PROBE_CAP();\n    return static_cast<unsigned>(b);\n}\n\n";
    for (const EmittedPlan& e : plans) {
        writeText(outDir + "/hammer_" + e.id + ".cuh", e.source);
        reg += "#include \"hammer_" + e.id + ".cuh\"\n";
    }
    reg += "\nstruct HammerPlan {\n    const char* id; const char* workload; const char* mode; long long fixedN; int kernels; double floatsPerElem;\n";
    reg += "    int numNodes; const char* const* names; const int* kind; const int* scalesN;\n    void (*run)(float**, long long, cudaStream_t);\n};\n\n";
    for (const EmittedPlan& e : plans) {
        reg += "static const char* const hn_" + e.id + "[] = {";
        for (const auto& s : e.nodeNames) reg += "\"" + s + "\",";
        reg += "};\nstatic const int hk_" + e.id + "[] = {";
        for (int k : e.nodeKind) reg += std::to_string(k) + ",";
        reg += "};\nstatic const int hs_" + e.id + "[] = {";
        for (int k : e.nodeScalesN) reg += std::to_string(k) + ",";
        reg += "};\n";
    }
    reg += "\nstatic const HammerPlan hammer_plans[] = {\n";
    for (const EmittedPlan& e : plans) {
        reg += "    {\"" + e.id + "\", \"" + e.workload + "\", \"" + e.mode + "\", " + std::to_string(e.fixedN) + "LL, " +
               std::to_string(e.kernels) + ", " + std::to_string(e.floatsPerElem) + ", " + std::to_string(e.nodeNames.size()) +
               ", hn_" + e.id + ", hk_" + e.id + ", hs_" + e.id + ", hammer_run_" + e.id + "},\n";
    }
    reg += "};\nstatic const int hammer_num_plans = " + std::to_string(plans.size()) + ";\n";
    writeText(outDir + "/hammer_registry.cuh", reg);

    std::printf("\n%-34s %8s %8s %10s\n", "plan", "kernels", "N-fixed", "floats/elem");
    for (const EmittedPlan& e : plans)
        std::printf("%-34s %8d %8lld %10.1f\n", e.id.c_str(), e.kernels, e.fixedN, e.floatsPerElem);
    std::printf("\nwrote %zu plans to %s/\n", plans.size(), outDir.c_str());
    if (!ok) { std::printf("FAILED: fusion changed a result\n"); return 1; }
    std::printf("generation complete\n");
    return 0;
}
```
<!-- listing:110_hammer_bench_codegen.cc:end -->

<!-- listing:cuda_shim.hpp:begin -->
```cpp
// cuda_shim.hpp -- run CUDA-style kernels on a CPU, for CORRECTNESS testing only.
//
// This is NOT a CUDA emulator for performance and not a substitute for a GPU run. It exists so
// that the kernels in Part 8 (generated by CUDA Hammer, and the hand-written baselines) are
// executed -- with real thread-level semantics for __syncthreads(), __shared__ memory,
// __shfl_down_sync() and atomicAdd() -- and compared with a CPU reference BEFORE anyone spends
// GPU time on them. Every block runs on its own set of std::threads (one per CUDA thread),
// blocks run one after another, which is a legal CUDA schedule.
//
// Supported subset: 1-D grids and blocks, float/int shuffles and atomics, static __shared__.
// A kernel using anything else fails to compile here instead of silently misbehaving.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <cmath>

#define HAMMER_CPU_SHIM 1
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))   // CUDA spells alignment __align__; the host compiler spells it this way
#define __restrict__ __restrict
#define __ldg(p) (*(p))

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

namespace shim {
struct Barrier {
    std::mutex m; std::condition_variable cv; unsigned count = 0, gen = 0, expected = 1;
    void reset(unsigned n) { expected = n; count = 0; }
    void wait() {
        std::unique_lock<std::mutex> lk(m);
        unsigned g = gen;
        if (++count == expected) { count = 0; ++gen; cv.notify_all(); }
        else cv.wait(lk, [&] { return g != gen; });
    }
};
inline Barrier block_barrier;
inline std::mutex atomic_mutex;
inline std::vector<std::unique_ptr<Barrier>> warp_barrier;
inline std::vector<float> shfl_f;
inline std::vector<int> shfl_i;
inline thread_local dim3 tIdx, bIdx, bDim, gDim;
}  // namespace shim

// CUDA built-ins as references to the per-thread shim state.
#define threadIdx (::shim::tIdx)
#define blockIdx (::shim::bIdx)
#define blockDim (::shim::bDim)
#define gridDim (::shim::gDim)

static inline void __syncthreads() { shim::block_barrier.wait(); }
static inline float atomicAdd(float* p, float v) {
    std::lock_guard<std::mutex> lk(shim::atomic_mutex); float old = *p; *p = old + v; return old;
}
static inline int atomicAdd(int* p, int v) {
    std::lock_guard<std::mutex> lk(shim::atomic_mutex); int old = *p; *p = old + v; return old;
}
static inline float __shfl_down_sync(unsigned, float v, int delta, int width = 32) {
    int t = static_cast<int>(shim::tIdx.x), lane = t % 32;
    shim::Barrier& wb = *shim::warp_barrier[static_cast<size_t>(t / 32)];
    shim::shfl_f[static_cast<size_t>(t)] = v; wb.wait();
    float r = (lane + delta < width) ? shim::shfl_f[static_cast<size_t>(t + delta)] : v;
    wb.wait();
    return r;
}

namespace shim {
template <class F>
inline void launch(dim3 grid, dim3 block, F&& body) {
    if (grid.y != 1 || grid.z != 1 || block.y != 1 || block.z != 1) { std::fprintf(stderr, "shim: 1-D only\n"); std::abort(); }
    if (block.x % 32 != 0) { std::fprintf(stderr, "shim: block size must be a multiple of 32\n"); std::abort(); }
    shfl_f.assign(block.x, 0.0f); shfl_i.assign(block.x, 0);
    warp_barrier.clear();
    for (unsigned w = 0; w < block.x / 32; ++w) { warp_barrier.push_back(std::make_unique<Barrier>()); warp_barrier.back()->reset(32); }
    for (unsigned b = 0; b < grid.x; ++b) {
        block_barrier.reset(block.x);
        std::vector<std::thread> threads;
        threads.reserve(block.x);
        for (unsigned t = 0; t < block.x; ++t)
            threads.emplace_back([&, b, t] {
                tIdx = dim3(t); bIdx = dim3(b); bDim = block; gDim = grid; body();
            });
        for (auto& th : threads) th.join();
    }
}
}  // namespace shim

// Runtime API stubs (host memory plays the role of device memory).
typedef int cudaError_t;
typedef int* cudaStream_t;
enum { cudaSuccess = 0 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
static inline const char* cudaGetErrorString(cudaError_t) { return "shim"; }
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
static inline cudaError_t cudaMalloc(float** p, size_t bytes) { *p = static_cast<float*>(std::calloc(1, bytes ? bytes : 1)); return *p ? cudaSuccess : 2; }
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
static inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) { std::memcpy(dst, src, bytes); return cudaSuccess; }
static inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
static inline cudaError_t cudaMemsetAsync(void* p, int v, size_t bytes, cudaStream_t = nullptr) { std::memset(p, v, bytes); return cudaSuccess; }
static inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 2; return cudaSuccess; }

// Occupancy query used by hammer_grid()/hand_grid(): the shim pretends every kernel fits ONE block per SM (two SMs, so
// 512 threads). The grid is deliberately tiny so that, at the shim's test sizes, every grid-stride loop runs several
// iterations: n = 4096 gives 1024 float4 elements and so two iterations of the vector path, n = 4099 gives eight of the
// scalar path. A real GPU has far more threads and needs far larger n (Chapter 36, Section 36.5).
template <class K> static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* nb, K, int, size_t) { *nb = 1; return cudaSuccess; }

// Launch macro used by every Part 8 launcher. On a GPU it is the ordinary <<<>>> launch.
#define HAMMER_LAUNCH(kernel, grid, block, stream, ...) \
    ::shim::launch(dim3(grid), dim3(block), [&] { kernel(__VA_ARGS__); })
```
<!-- listing:cuda_shim.hpp:end -->

<!-- listing:112_shim_test.cc:begin -->
```cpp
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
```
<!-- listing:112_shim_test.cc:end -->

<!-- listing:118_mutation_suite.py:begin -->
```python
#!/usr/bin/env python3
"""Chapter 36: a test that cannot fail proves nothing -- so break the kernels on purpose and require the CPU shim to notice.

Takes the generated plans (a --v1-sizes 256,259,4096,4099 directory written by 110_hammer_bench_codegen) and the
hand-written baselines, applies one deliberate bug at a time to a COPY, rebuilds 112_shim_test.cc and requires at
least one plan run to FAIL. An unmutated run must fail nothing. Every mutation below is a bug a real kernel could
have; each one is one the tolerance of an earlier version of the harness could not see (diamond's elementwise
term and meancenter's mean are invisible at large n, which is why the small-n probe sizes exist).

  python3 118_mutation_suite.py --gen GENERATED_DIR [--code .] [--jobs 4]

Exit status 0 only if the baseline passes AND every mutation is caught. Writes nothing outside a temp directory.
"""
import argparse
import concurrent.futures
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# (name, file, regex, replacement, count) -- applied with re.subn; count of substitutions must be >= 1
MUTATIONS = [
    ("v1: final chain8 term is dropped", "hammer_chain8_fused_v1_n4096.cuh", r"float step7 = step6 \+ ext2\[\(flat\) % extCount2\];", "float step7 = step6;"),
    ("unfused_v2: elementwise multiplication is dropped", "hammer_chain8_unfused_v2.cuh", r"const float step0 = e0 \* sc1;", "const float step0 = e0;"),
    ("stream: final vector is not written", "hand_kernels.cuh", r"(void hk_stream_copy4[\s\S]*?i < n4);", r"\1 - 1;"),
    ("sumchain: every block overwrites the sum instead of atomicAdd", "hammer_sumchain_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "*out = sh[0]"),
    ("sumchain: the reduction contributes nothing", "hammer_sumchain_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 0.0f)"),
    ("sumchain: every block is counted twice", "hammer_sumchain_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 2.0f * sh[0])"),
    ("sumchain: the last grid-stride iteration is skipped (vector path)", "hammer_sumchain_fused_v2.cuh", r"i < n4;", "i < n4 - 1;"),
    ("sumchain: the ragged tail is skipped (scalar path)", "hammer_sumchain_fused_v2.cuh", r"i < n;", "i < n - 1;"),
    ("chain8: the last elementwise term is dropped (vector path)", "hammer_chain8_fused_v2.cuh", r"(step7_[xyzw]) = (step6_[xyzw]) \+ v2\.[xyzw]", r"\1 = \2"),
    ("chain8: the last elementwise term is dropped (scalar path)", "hammer_chain8_fused_v2.cuh", r"step7 = step6 \+ e2", "step7 = step6"),
    ("chain8: the last vector is skipped", "hammer_chain8_fused_v2.cuh", r"i < n4;", "i < n4 - 1;"),
    ("diamond: y = s (the elementwise term t5*b is dropped)", "hammer_diamond_fused_v2.cuh", r"const float step1 = sc0 \+ step0;", "const float step1 = sc0;"),
    ("diamond: y = s (the elementwise term is dropped, vector path)", "hammer_diamond_fused_v2.cuh", r"(const float step1_[xyzw]) = sc0 \+ step0_[xyzw];", r"\1 = sc0;"),
    ("diamond: the sum is dropped", "hammer_diamond_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 0.0f)"),
    ("meancenter: the mean is dropped", "hammer_meancenter_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 0.0f)"),
    ("hand: only lane 1 of the final warp-shuffle reduction writes (wrong lane)", "hand_kernels.cuh", r"if \(lane == 0\) atomicAdd\(out, v\);", "if (lane == 1) atomicAdd(out, v);"),
    ("hand: meancenter forgets to subtract the mean (vector path)", "hand_kernels.cuh", r"make_float4\(v\.x \+ nm, v\.y \+ nm, v\.z \+ nm, v\.w \+ nm\)", "make_float4(v.x, v.y, v.z, v.w)"),
    ("hand: diamond output drops t5*b", "hand_kernels.cuh", r"r\.x = ss \+ diamond_t5\(va\.x, bb\) \* bb;", "r.x = ss;"),
    ("hand: diamond output re-reads the first wave on later grid-stride iterations", "hand_kernels.cuh", r"(float4 va = reinterpret_cast<const float4\*>\(a\))\[i\], r;", r"\1[i % stride], r;"),
    ("diamond: output re-reads the first wave on later grid-stride iterations (vector path)", "hammer_diamond_fused_v2.cuh", r"(const float4 v1 = reinterpret_cast<const float4\*>\(ext1\))\[i\];", r"\1[i % stride];"),
    ("sumchain: the grid-stride step is doubled (vector path skips every other wave)", "hammer_sumchain_fused_v2.cuh", r"i < n4; i \+= stride", "i < n4; i += 2 * stride"),
    ("meancenter: the grid-stride step is doubled (vector path skips every other wave)", "hammer_meancenter_fused_v2.cuh", r"i < n4; i \+= stride", "i < n4; i += 2 * stride"),
    ("diamond: the accumulator is never zeroed before the reduction", "hammer_diamond_fused_v2.cuh", r"cudaMemsetAsync\(d\[3\], 0, sizeof\(float\), st\);", ""),
    ("hand: sumchain fused forgets to zero its accumulator", "hand_kernels.cuh", r"(inline void hand_run_sumchain_fused\(float\*\* d, long long n, cudaStream_t st\) \{\n)    cudaMemsetAsync\(d\[2\], 0, sizeof\(float\), st\);\n", r"\1"),
    ("chain8: one output element is NaN (scalar path)", "hammer_chain8_fused_v2.cuh", r"out\[i\] = step7;", "out[i] = (i == 5) ? NAN : step7;"),
    ("chain8: one output element is NaN (vector path)", "hammer_chain8_fused_v2.cuh", r"reinterpret_cast<float4\*>\(out\)\[i\] = make_float4\(step7_x,", "reinterpret_cast<float4*>(out)[i] = make_float4(i == 1 ? NAN : step7_x,"),
    ("remat diamond: the recomputed chain in the output kernel loses an add (vector path)", "hammer_diamond_fused_v2_remat.cuh", r"const float step2_x = step1_x \+ sc2;", "const float step2_x = step1_x;"),
    ("remat diamond: the output kernel re-reads the first wave on later iterations (vector path)", "hammer_diamond_fused_v2_remat.cuh", r"(const float4 v1 = reinterpret_cast<const float4\*>\(ext1\))\[i\];", r"\1[i % stride];"),
    ("remat diamond: the sum accumulator is never zeroed", "hammer_diamond_fused_v2_remat.cuh", r"cudaMemsetAsync\(d\[2\], 0, sizeof\(float\), st\);", ""),
    ("remat diamond: the output drops the reduction result s (vector path)", "hammer_diamond_fused_v2_remat.cuh", r"const float step6_x = sc0 \+ step5_x;", "const float step6_x = step5_x;"),
    ("remat diamond: the recomputed chain in the SUM kernel loses a multiply (scalar path)", "hammer_diamond_fused_v2_remat.cuh", r"const float step3 = step2 \* sc1;", "const float step3 = step2;"),
    ("remat_rev diamond: the reversed index is off by one (vector path)", "hammer_diamond_fused_v2_remat_rev.cuh", r"const long long i = n4 - 1 - j;", "const long long i = n4 - j;"),
    ("remat_rev diamond: the reversed index is off by one (scalar path)", "hammer_diamond_fused_v2_remat_rev.cuh", r"const long long i = n - 1 - j;", "const long long i = n - j;"),
    ("hand_rev diamond: the reversed index is off by one (vector path)", "hand_kernels.cuh", r"const long long i = n4 - 1 - j;", "const long long i = n4 - j;"),
    ("hand_rev diamond: the reversed output re-reads the first wave on later iterations (scalar path)", "hand_kernels.cuh", r"y\[i\] = ss \+ diamond_t5\(a\[i\], bb\) \* bb;\n    \}\n\}\n\n// ---- launchers", "y[i] = ss + diamond_t5(a[i % stride], bb) * bb;\n    }\n}\n\n// ---- launchers"),
    ("gemm v2: the A K-tail guard is dropped on the prefetch", "hammer_gemm_generated.cuh", r"ra = \(aRowOk && k0 \+ aK < K\) \?", "ra = (aRowOk) ?"),
    ("gemm v2: the prefetch is stored into the buffer being read", "hammer_gemm_generated.cuh", r"const int nx = cur \^ 1;", "const int nx = cur;"),
    ("gemm v2: the last K tile is skipped", "hammer_gemm_generated.cuh", r"const bool more = t \+ 1 < tiles;", "const bool more = t + 2 < tiles;"),
    ("gemm v2: the second B sub-tile reads the first", "hammer_gemm_generated.cuh", r"Bs\[cur\]\[kk\]\[64 \+ tx \* 4\]", "Bs[cur][kk][tx * 4]"),
    ("gemm v2: the column guard of the epilogue is off by one (writes past C)", "hammer_gemm_generated.cuh", r"if \(gc >= N\) continue;", "if (gc > N) continue;"),
    ("gemm v2: the epilogue loses its ReLU on lane x", "hammer_gemm_generated.cuh", r"const float ep1_0 = fmaxf\(0\.0f, ep0_0\);", "const float ep1_0 = ep0_0;"),
    # ---- Chapter 42: the rematerialization RULE, caught by the generator's own held-out checks (the generator exits nonzero) ----
    ("remat rule: the strict inequality becomes <= (the tie graph would be cloned)", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = k * F <= F + 1 + k;"),
    ("remat rule: the F term is dropped from the materialise cost", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = k * F < 1 + k;"),
    ("remat rule: the write-back term is dropped from the materialise cost", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = k * F < F + k;"),
    ("remat rule: every candidate is profitable (the rule is bypassed)", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = true;"),
    ("remat rule: forcing also skips the legality checks (the cone-size limit)", "110_hammer_bench_codegen.cc", r"const bool take = \(profitable \|\| force\) && static_cast<int>\(nodes\.size\(\)\) <= maxConeOps && cost <= cloneBudget;", "const bool take = (profitable || force);"),
    ("remat rule: a Sum may be cloned", "110_hammer_bench_codegen.cc", r"auto isEw = \[&\]\(const Node\* n\) \{ return n->op == OpKind::Add \|\| n->op == OpKind::Mul \|\| n->op == OpKind::ReLU; \};", "auto isEw = [&](const Node* n) { return n->op == OpKind::Add || n->op == OpKind::Mul || n->op == OpKind::ReLU || n->op == OpKind::Sum; };"),
    ("remat traffic count ignores the output write", "110_hammer_bench_codegen.cc", r"\(c\.at\(n->id\) == N \? 1 : 0\)", "0"),
    # ---- Chapter 42: the 64x128 tile (v2_t64x128) ----
    ("gemm t64: every thread stores the A tile (threads 128..255 overwrite it with zeros)", "hammer_gemm_generated.cuh", r"if \(aLd\) \{ As\[0\]", "{ As[0]"),
    ("gemm t64: the epilogue row map uses the wrong stride (ty * 2)", "hammer_gemm_generated.cuh", r"const int gr = rowBase \+ ty \* 4 \+ i;", "const int gr = rowBase + ty * 2 + i;"),
    ("gemm t64: the grid has one block row too few when M is not a multiple of 64", "hammer_gemm_generated.cuh", r"\(\(M \+ 63\) / 64\)", "((M + 62) / 64)"),
    ("gemm t64: the A K-tail guard is dropped on the prefetch", "hammer_gemm_generated.cuh", r"ra = \(aLd && aRowOk && k0 \+ aK < K\) \?", "ra = (aLd && aRowOk) ?"),
    ("gemm t64: two rows of the 4-row register tile use the same A value", "hammer_gemm_generated.cuh", r"const float af\[4\] = \{a0\.x, a0\.y, a0\.z, a0\.w\};", "const float af[4] = {a0.x, a0.x, a0.z, a0.w};"),
    # ---- CPU regressions for the independent preflight corrections ----
    ("preflight: a null zero-byte workspace is incorrectly rejected", "120_lt_gemm_core.hpp", r"!p && g\.workspace_bytes != 0", "!p"),
    ("preflight: invalid descriptors and operands are accepted", "120_lt_gemm_core.hpp", r"        if \(g\.M <= 0[^\n]+return Status::ERROR;\n", ""),
    ("preflight: backend ERROR is counted as an honest refusal", "120_lt_gemm_core.hpp", r"status == Status::UNSUPPORTED && output_untouched", "status != Status::OK && output_untouched"),
    # ---- Chapter 42: the BF16 projection's tester, mapping and dispatcher (CPU stub, 124_lt_self_test.cc) ----
    ("lt: the transpose flags are swapped", "120_lt_gemm_core.hpp", r"a\.transa = true;  a\.transb = false;", "a.transa = false; a.transb = true;"),
    ("lt: m and n are swapped in the library call", "120_lt_gemm_core.hpp", r"a\.m = g\.N; a\.n = g\.M;", "a.m = g.M; a.n = g.N;"),
    ("lt: the weight and the activation swap operand roles", "120_lt_gemm_core.hpp", r"a\.a = LtArgs::W; a\.b = LtArgs::X;", "a.a = LtArgs::X; a.b = LtArgs::W;"),
    ("lt: lda ignores the padded weight stride", "120_lt_gemm_core.hpp", r"a\.lda = g\.ldw;", "a.lda = g.K;"),
    ("lt: ldb ignores the padded activation stride", "120_lt_gemm_core.hpp", r"a\.ldb = g\.ldx;", "a.ldb = g.K;"),
    ("lt: ldd ignores the padded output stride", "120_lt_gemm_core.hpp", r"a\.ldd = g\.ldy;", "a.ldd = g.N;"),
    ("lt: the plan key drops the operand alignments", "120_lt_gemm_core.hpp", r"g\.workspace_bytes, al\.x, al\.w, al\.y\};", "g.workspace_bytes, 0, 0, 0};"),
    ("lt: the plan key drops the leading dimensions", "120_lt_gemm_core.hpp", r"g\.M, g\.N, g\.K, g\.ldx, g\.ldw, g\.ldy, g\.workspace_bytes", "g.M, g.N, g.K, 0, 0, 0, g.workspace_bytes"),
    ("lt: the plan key drops the workspace allowance", "120_lt_gemm_core.hpp", r"g\.ldy, g\.workspace_bytes, al\.x", "g.ldy, 0, al.x"),
    ("lt: a plan is created on every call (nothing is cached)", "120_lt_gemm_core.hpp", r"plans_\.emplace\(key, plan\);", ""),
    ("lt: a missing algorithm is not cached, so the library is asked again", "120_lt_gemm_core.hpp", r"plans_\.emplace\(key, plan\);", "if (plan) plans_.emplace(key, plan);"),
    ("lt: one workspace is shared by every stream", "120_lt_gemm_core.hpp", r"auto wk = std::make_pair\(key, st\);", "auto wk = std::make_pair(key, Stream());"),
    ("lt: the workspace is allocated at half the allowance", "120_lt_gemm_core.hpp", r"be_\.alloc_workspace\(g\.workspace_bytes\)", "be_.alloc_workspace(g.workspace_bytes / 2)"),
    ("lt: the workspace size passed to the library differs from the allowance", "120_lt_gemm_core.hpp", r"x, w, y, ws, g\.workspace_bytes, st\);", "x, w, y, ws, g.workspace_bytes / 2, st);"),
    ("lt: the fallback is never taken", "120_lt_gemm_core.hpp", r"if \(fallback_\) \{ \{", "if (false) { {"),
    ("lt: the workspaces are never freed", "120_lt_gemm_core.hpp", r"~Dispatcher\(\) \{ for \(auto& kv : ws_\) be_\.free_workspace\(kv\.second\.first\); \}", "~Dispatcher() {}"),
    ("lt: the dispatcher is not thread safe (the cache lock is removed)", "120_lt_gemm_core.hpp", r"(Status gemm\(const GemmDesc& g, const void\* x, const void\* w, void\* y, Stream st\) \{[\s\S]*?)std::lock_guard<std::mutex> lock\(mu_\);\n            auto it", r"\1auto it"),
    ("lt: true alignment looks only at the address, not the row stride", "120_lt_gemm_core.hpp", r"\| static_cast<uintptr_t>\(stride_bytes\)", ""),
    ("lt: the checker accepts any error (tolerance made huge)", "122_bf16_reference.hpp", r"gamma\(K\) \* static_cast<double>\(R\.S\[i\]\)", "1.0e9"),
    ("lt: the checker skips the bit-exact comparison", "122_bf16_reference.hpp", r"else if \(exact\) \{", "else if (false) {"),
    ("lt: the checker treats a NaN output as a pass", "122_bf16_reference.hpp", r"else if \(is_nan_bf16\(o\)\) \{ pass = false;", "else if (is_nan_bf16(o)) { pass = true;"),
    ("lt: the checker ignores the BF16 overflow-to-infinity rule", "122_bf16_reference.hpp", r"else if \(\(from_double_rne\(ref\) & 0x7FFFu\) == 0x7F80u\) \{", "else if (false) {"),
    ("lt: the reference rounds the exact sum half-away from zero", "122_bf16_reference.hpp", r"std::nearbyint\(a / q\) \* q;", "std::floor(a / q + 0.5) * q;"),
    # ---- Chapter 42 review round: failure handling, capture refusal, the exact check, the flush ruling, the self-use guard ----
    ("lt: a failed workspace allocation is cached as a null workspace", "120_lt_gemm_core.hpp", r"if \(!p && g\.workspace_bytes != 0\) \{ \+\+stats_\.alloc_failures; return Status::ERROR; \}", ""),
    ("lt: an API error while building a plan is cached as unsupported", "120_lt_gemm_core.hpp", r"if \(!plan && why == Status::ERROR\) \{ \+\+stats_\.errors; return Status::ERROR; \}", ""),
    ("lt: a plan may be created while the stream is being captured", "120_lt_gemm_core.hpp", r"if \(be_\.capturing\(st\)\) \{ \+\+stats_\.capture_refusals; return Status::ERROR; \}\n(\s+)Status why", r"\n\1Status why"),
    ("lt: a workspace may be allocated while the stream is being captured", "120_lt_gemm_core.hpp", r"if \(be_\.capturing\(st\)\) \{ \+\+stats_\.capture_refusals; return Status::ERROR; \}\n(\s+)void\* p", r"\n\1void* p"),
    ("lt: the exact check at the registered K never compares the output", "122_bf16_reference.hpp", r"if \(o != want\) \{ if \(r\.bad == 0\)", "if (false) { if (r.bad == 0)"),
    ("lt: the flush-to-zero ruling accepts a zero for any non-zero reference", "122_bf16_reference.hpp", r"else if \(std::fabs\(ref\) < std::ldexp\(1\.0, -126\) && \(o & 0x7FFFu\) == 0 && ref != 0\.0\)", "else if ((o & 0x7FFFu) == 0 && ref != 0.0)"),
    ("remat guard: the self-use guard never fires (the fusion pass would run on y = t*t)", "110_hammer_bench_codegen.cc", r"n->inputs\[0\]\.nodeId == n->inputs\[1\]\.nodeId\) return true;", "false) return true;"),
]


def run(cmd, cwd, timeout=900):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def build_and_run(code, gen, work, test="112_shim_test.cc"):
    exe = Path(work) / "shim_test"
    c = run(["g++", "-std=c++17", "-O1", "-pthread", "-I" + str(code), "-I" + str(gen), str(code / test), "-o", str(exe)], work)
    if c.returncode:
        return None, "compile error: " + c.stderr[-400:]
    try:
        r = run([str(exe)], work, timeout=300)
    except subprocess.TimeoutExpired:
        return (0, 1, ["HUNG@timeout"]), ""   # a mutation that deadlocks a barrier or loops forever is caught by the time limit
    m = re.search(r"(\d+) (?:plan )?runs, (\d+) failed", r.stdout)
    if not m:
        if r.returncode != 0:   # the test aborted or was killed by a signal before it could print a summary: an out-of-bounds write that corrupts the heap is a detection too
            return (0, 1, ["CRASH@rc=%d" % r.returncode]), ""
        return None, "no summary line: " + r.stdout[-200:]
    if test.startswith("124"):
        failed = [ln[:70].strip() for ln in r.stdout.splitlines() if re.search(r"\sFAIL(\s|$)", ln)]
    else:
        failed = [ln.split()[0] + "@" + ln.split()[1] for ln in r.stdout.splitlines() if "FAIL" in ln.split("worst-rel-error")[-1][-60:] or ln.rstrip().endswith("FAIL")]
    return (int(m.group(1)), int(m.group(2)), failed), ""


def test_for(fname):
    """Which self-test must notice a mutation of this file."""
    if fname == "hammer_gemm_generated.cuh":
        return "115_gemm_shim_test.cc"
    if re.match(r"12[0-4]_", fname):
        return "124_lt_self_test.cc"
    return "112_shim_test.cc"


def one_gen(args, name, fname, pat, rep):
    """Mutate the plan GENERATOR itself: it is caught if the generator's own held-out checks make it exit nonzero."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        code = td / "code"
        shutil.copytree(args.code, code, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
        text = (code / fname).read_text()
        new, n = re.subn(pat, rep, text)
        if n == 0:
            return name, False, "the mutation did not apply (pattern not found): the suite is out of date"
        (code / fname).write_text(new)
        exe = td / "gen_mut"
        c = run(["g++", "-std=c++17", "-O1", "-I" + str(code), str(code / fname), "-o", str(exe)], td)
        if c.returncode:
            return name, False, "compile error: " + c.stderr[-300:]
        out = td / "out"; out.mkdir()
        try:
            r = run([str(exe), "--out", str(out), "--v1-sizes", "256,259"], td, timeout=300)
        except subprocess.TimeoutExpired:
            return name, False, "%d substitution(s); the generator HUNG: a hang is not an assertion, so it does not count as caught" % n
        lines = [ln.strip()[:110] for ln in re.findall(r"^\s*FAIL.*$", r.stdout, re.M)]
        # Caught means the generator's OWN held-out checks said FAIL (exit status 1 with a FAIL line). A crash (a signal) or a nonzero exit with no FAIL line
        # is reported but does not count: it could come from anything, which is how the earlier undefined behaviour in the fusion pass would have hidden.
        caught = r.returncode != 0 and bool(lines)
        tag = "" if caught else (" [NOT COUNTED: no FAIL line; exit status %d]" % r.returncode if r.returncode != 0 else "")
        return name, caught, "%d substitution(s); generator exit status %d; %s%s" % (n, r.returncode, "; ".join(lines[:3]) or "no FAIL line", tag)


def one(args, name, fname, pat, rep):
    if fname == "110_hammer_bench_codegen.cc":
        return one_gen(args, name, fname, pat, rep)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        code, gen = td / "code", td / "gen"
        shutil.copytree(args.code, code, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
        shutil.copytree(args.gen, gen)
        target = gen / fname if (gen / fname).exists() else code / fname
        text = target.read_text()
        new, n = re.subn(pat, rep, text)
        if n == 0:
            return name, False, "the mutation did not apply (pattern not found): the suite is out of date"
        target.write_text(new)
        res, err = build_and_run(code, gen, td, test_for(fname))
        if res is None:
            return name, False, err
        runs, failed, which = res
        return name, failed > 0, "%d substitution(s); %d of %d plan runs failed: %s" % (n, failed, runs, ", ".join(which[:6]) + (" ..." if len(which) > 6 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="", help="run only mutations whose name contains this text")
    a = ap.parse_args()
    a.code, a.gen = Path(a.code).resolve(), Path(a.gen).resolve()
    with tempfile.TemporaryDirectory() as td:
        base, err = build_and_run(a.code, a.gen, td)
    if base is None or base[1] != 0:
        print("BASELINE FAILED (the unmutated kernels must pass before a mutation means anything): %s" % (err or base))
        return 2
    print("baseline: %d plan runs, 0 failed" % base[0])
    with tempfile.TemporaryDirectory() as td:
        base2, err2 = build_and_run(a.code, a.gen, td, "124_lt_self_test.cc")
    if base2 is None or base2[1] != 0:
        print("BASELINE FAILED for 124_lt_self_test.cc: %s" % (err2 or base2))
        return 2
    print("baseline: %d Chapter 42 CPU checks, 0 failed" % base2[0])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); exe = td / "gen_base"; (td / "out").mkdir()
        c = run(["g++", "-std=c++17", "-O1", "-I" + str(a.code), str(a.code / "110_hammer_bench_codegen.cc"), "-o", str(exe)], td)
        rb = None if c.returncode else run([str(exe), "--out", str(td / "out"), "--v1-sizes", "256,259"], td, timeout=300)
        if rb is None or rb.returncode != 0 or "held-out checks: all passed" not in rb.stdout or re.search(r"^\s*FAIL", rb.stdout, re.M):
            print("BASELINE FAILED for the unmutated generator under the suite's own settings (-O1, --v1-sizes 256,259): %s" % ((c.stderr[-300:] if c.returncode else (rb.stdout[-300:] + rb.stderr[-200:]))))
            return 2
        print("baseline: the unmutated generator exits 0 with all held-out checks passed (the generator mutations are measured against this)\n")
    bad = 0
    crash_only = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        muts = [m for m in MUTATIONS if a.only in m[0]]
        futs = [ex.submit(one, a, *m) for m in muts]
        for f in futs:
            name, caught, detail = f.result()
            only_crash = caught and "CRASH@" in detail and "FAIL" not in detail.replace("failed", "")
            crash_only += 1 if only_crash else 0
            print("%-9s %s\n          %s%s" % ("CAUGHT" if caught else "MISSED", name, detail, "  [caught only by a crash or timeout, not by an assertion]" if only_crash else ""))
            bad += 0 if caught else 1
    print("\n%d mutations, %d caught, %d missed, %d of the caught only by a crash or timeout" % (len(muts), len(muts) - bad, bad, crash_only))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
```
<!-- listing:118_mutation_suite.py:end -->

## Chapter Summary

The v2 backend replaces per-read remainders, per-element atomics and literal extents with input classes, grid-stride loops, `float4` access and block-level reductions, all driven by the same fused steps. Its generated code was executed on a CPU under thread-accurate semantics and matched a double-precision reference on every workload at four sizes, and 26 deliberately broken variants were each caught. None of this says it is fast.

## Self-Check Questions

1. Which two properties of Chapter 18's reduction kernel does the v2 reduction remove, and which of them changes the *number* of atomic operations?
2. Why does the emitter produce a separate scalar kernel instead of handling `n % 4 != 0` inside the `float4` kernel?
3. The shim runs blocks one after another. Why is that a legal CUDA schedule, and what kind of bug can it therefore never expose?
4. Why does `verify_part8.py` compare `hammer_core.hpp` to Chapter 18's listing instead of trusting a comment that says they match?

## Where We Go Next

Chapter 37 puts the generated code next to hand-written CUDA, and states what the byte model predicts before any number is read.

## Worked Solutions

1. It removes the per-element `atomicAdd` (replaced by a register accumulator and one atomic per block) and the 64-bit remainder on each read. Only the first changes the atomic count, from `n` to the number of blocks.
2. Keeping the tail inside the vector kernel would work (a vector body plus a scalar tail is the usual structure) but needs a second code path and per-lane bounds checks in the generated source. Two whole kernels keep each simple and let the launcher pick by `n % 4`. A condition that holds for either design: `float4` access needs every base pointer 16-byte aligned, which is true for `cudaMalloc` buffers and not for arbitrary views into them, so the vector kernels are only correct for buffers the harness allocates.
3. CUDA guarantees nothing about the order in which blocks run, so one block at a time is one of the allowed orders. It can never expose a bug that needs two blocks to run *concurrently*, such as a data race between blocks, a missing grid-wide barrier, or a deadlock that depends on residency. Because its atomics and barriers are also sequentially consistent, it cannot expose memory-ordering bugs (a missing fence) either.
4. A comment can be wrong or go stale; a byte comparison cannot. The chapters' claim that the compiler core is unchanged is only worth anything if a machine re-checks it.
