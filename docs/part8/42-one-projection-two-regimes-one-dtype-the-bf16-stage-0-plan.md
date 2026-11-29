# Chapter 42: One Projection, Two Regimes, One Dtype: The BF16 Stage-0 Plan (Execution Record Available)

<!-- hammer:figure:opener-42:start -->
<figure class="chapter-figure" markdown="1">

[![One Projection, Two Regimes, One Dtype: The BF16 Stage-0 Plan (Execution Record Available)](../images/openers/42.svg?v=4f0fd4d2f645)](../images/openers/42.svg?v=4f0fd4d2f645)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-42:end -->

Chapter 41 ended with a sentence the H100 had earned: the generated FP32 SGEMM reaches 83 to 85 percent of the library's FP32 kernel at the two large squares and about 57 percent at 1024, while the library's TF32 path is roughly eight to nine times faster still. Two lessons follow. First, the next large step toward "approach the best library" is not a better FP32 SIMT kernel, because the strict-FP32 library kernels inspected in our earlier run also used SIMT arithmetic. Second, the model projection selected for this experiment uses BF16, so the first honest question is not how fast our kernel is but **what the compiler costs on top of the best library call, and what it replaces**.

This chapter plans that experiment, builds everything that can be built and tested without a GPU, and registers the criteria **before any measurement**. It reports no timing. Every label below is one of *measured* (a program printed it and the log is committed), *derived* (arithmetic from stated inputs), *hypothesis* (stated so that a run can refute it) or *proposed* (a rule or threshold chosen now, frozen before the run).

!!! info "H100 execution recorded — inline performance tables pending"
    The H100 execution record is now available, including the original failed harness attempt, its correction, correctness and identity checks, caller-visible timing, failed host-method controls, shape-aware tile comparisons and explicit remaining gaps. See the [verified execution report](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3). The frozen criteria and predictions below are retained unchanged. No GPU performance values are embedded here: a dedicated scoped projection collector is still required. The frozen-core fusion defect and the unimplemented rematerialization timing arms remain open.
    <!-- RESULTS-PENDING: projection display collector -->

## 42.1 The Bounded Scope

| item | choice | why |
|---|---|---|
| projection | Llama-3.1-8B MLP `gate_proj` (`up_proj` has the same shape): `y = x W^T`, `W` stored `[N=14336, K=4096]` row-major as in `nn.Linear` | large, representative, no bias and no epilogue inside the GEMM, so the comparison is not confounded by an epilogue |
| dtype contract | BF16 inputs, BF16 output, **FP32 accumulate**, round-to-nearest-even on the store | the model-native contract; FP16 and FP8 are out of scope |
| prefill | **P1: M = 2048** (one 2048-token prompt) | compute-bound |
| decode | **D1: M = 1** and **D2: M = 16** | memory-bound; M = 1 is the worst case for dispatch overhead, M = 16 the first batched case |
| out of scope | other projections, attention, KV cache, FP8, quantised weights, multi-GPU, any custom Tensor Core kernel | deferred until a measured fusion opportunity justifies one |

*Derived.* At M = 2048 the projection is 240518168576 floating-point operations (`lt_shapes.hpp`). The weight matrix is 117440512 bytes, 112 MiB, per buffer. That exceeds the H100's L2 cache, so the complete weight matrix cannot remain resident there. Decode is expected to depend heavily on weight reads; partial cache reuse is still possible, particularly between consecutive calls using the same weight buffer. A kernel-speed contest is therefore not the decode question; **dispatch overhead and not wasting bandwidth are.** (Vendor-quoted peak numbers are context only and are not used as evidence anywhere in this chapter.)

## 42.2 Architecture: a Dispatcher Over One Library Call

Stage 0 adds no IR. It is a runtime dispatch layer that a later lowering pass could emit calls to. Dtype on tensors, a `MatMul` node and layout rules are stage 1, gated on the criteria of Section 42.5.

`120_lt_gemm_core.hpp` holds everything that does not need CUDA: the descriptor, the true-alignment function, the plan key, the cache and the dispatcher template. A backend supplies five operations. `121_lt_gemm_cublaslt.cuh` is the real one; `123_lt_stub.hpp` is a CPU stand-in that counts every creation, records every call, and **executes the column-major call it receives**, so that a wrong mapping produces a wrong `y` on the CPU.

**The layout rule.** Hammer is row-major and cuBLASLt is column-major. A row-major `[N,K]` weight *is* a column-major `[K,N]` matrix with leading dimension `K`, so `y[M,N] = x[M,K] W[N,K]^T` becomes `cublasLtMatmul(transa = T, transb = N, m = N, n = M, k = K, A = W, B = x, D = y)`. `ltArgs()` is the only place that mapping is written, and it is a pure function, so a CPU test can check every field. This is the classic silent-transpose trap.

**Design rules, each of which has a test (Section 42.4):**

1. *Same algorithm, same workspace.* The direct baseline and the dispatcher set the same preference attributes: a 32 MiB workspace allowance, the true alignment of all four operands, and a reduction-scheme mask of NONE and COMPUTE_TYPE. The mask excludes INPLACE, which the header documents as reducing in the output buffer *and output data type*: BF16 partial sums would void the one-rounding error model below. The harness logs the algorithm record (ID, tile, stages, split-K, reduction scheme, swizzle, custom option) and the workspace actually required, for both arms. **A run where the two records differ is void.**
2. *One immutable plan per key.* The key holds the device, the shape, the three leading dimensions, the workspace allowance and the **true alignment** of each operand: the largest power of two up to 256 that divides both the address and the row stride in bytes, because the alignment changes which algorithms are valid. A repeated call never creates another plan, and "no algorithm for this key" is cached as an answer too.
3. *The workspace belongs to the pair (plan, stream).* A stream-independent key with a plan-owned workspace would let two streams, or a graph and an eager call, race on a split-K workspace.
4. *Unsupported shapes never produce wrong output.* Which BF16 shapes the library serves is **tested, not assumed**. Where the heuristic returns nothing, the dispatcher takes a caller-supplied fallback or returns an explicit `UNSUPPORTED` status; it never returns a result that was not computed.
5. *Capture-safe.* The plan and the workspace exist before a graph capture begins, so a captured call performs no allocation, no synchronisation and no plan creation.
6. *Thread-safe.* Plans are read-only after creation and the map is guarded.

## 42.3 The BF16 Reference, the Tolerance and Why the Checker Is Tested

`122_bf16_reference.hpp` contains the BF16 conversions, a `long double` reference (host precision is platform-dependent) that accumulates `y = x W^T` and `S = sum |x_k w_k|` exactly enough, the checker and thirteen fixtures.

**Tolerance [proposed, frozen].** An output element passes iff `|out - ref| <= ulp_bf16(ref) + gamma_K * S`, with `gamma_K = K u / (1 - K u)` and **`u = 2^-23`**. The looser constant is deliberate: published studies of NVIDIA tensor-core accumulation report truncating rather than round-to-nearest adds, and `2^-24` would assume the latter. Nothing here has been measured, so choosing the looser constant now is not a loosening later. The first term is an envelope for the output rounding, so this tolerance alone **cannot catch truncation or half-away rounding**. That is the job of the exact-sum fixtures, whose data are chosen so the FP32 sum is exact and which require **bit equality** with round-to-nearest-even of the exact sum. That cuBLASLt rounds BF16 stores to nearest-even is a *hypothesis*; the tie fixtures are its test.

**The tie fixtures.** BF16 has seven explicit mantissa bits, so near 1 the spacing is `2^-7`. The sum `1 + 3 x 2^-8` is a tie between `1 + 2^-7` (odd mantissa) and `1 + 2^-6` (even): nearest-even gives `1 + 2^-6`, truncation gives `1 + 2^-7`, and **round-half-away also gives `1 + 2^-6`**. The sum `1 + 2^-8` separates the other pair: nearest-even and truncation give 1, half-away gives `1 + 2^-7`. Both ties of both signs are in the fixture, zero-padded to K = 16 and N = 8 so that they test the library path and not the fallback, and results of magnitude near `1e5` are included, where an FP16 conversion would overflow.

**Tests of the tester.** A checker that cannot fail proves nothing, so `124_lt_self_test.cc` runs it against a correct naive GEMM, which must pass all thirteen fixtures, and against eight deliberately wrong ones, **each of which must be rejected**: truncation instead of nearest-even; round-half-away; FP16 rounding instead of BF16; `W` read as `[K,N]`; the last K term dropped; a wrong leading dimension for `W`; row 0 never written; accumulation in BF16 instead of FP32. All eight are rejected [measured: `lt-self-test.txt`]. Two further tests pin the tolerance from both sides: an element three BF16 steps off must be rejected (it is not too loose), and a different FP32 summation order, K reversed, must be accepted (it is not too tight).

## 42.4 What the CPU Stage Established

*Measured* (logs under `validation/part8/posthoc3-2026-11-29/`):

- `lt-self-test.txt`: **58 checks, 0 failed.** They cover the hand-computed BF16 facts, the mapping, true alignment, the eight checker mutants, the dispatcher driven end to end through the executing stub on every fixture, padded leading dimensions (the padding of `y` must stay untouched), plan creation counts, the key distinguishing leading dimension, each of the four alignments and the workspace allowance, a cached `UNSUPPORTED`, per-stream workspaces, workspace size equal to the allowance, destruction freeing every workspace, and four threads racing on the first call of one key (create is held open so that, without the lock, every thread would create its own plan).
- The dispatcher, mapping and checker mutations added to `118_mutation_suite.py` (swapped transpose flags, swapped m and n, swapped operand roles, each leading dimension ignoring its padded stride, the key dropping alignments, leading dimensions or the workspace allowance, no caching, a missing algorithm not cached, one workspace shared by every stream, half-size workspaces, a wrong size passed to the library, a fallback never taken, workspaces never freed, the cache lock removed, alignment ignoring the row stride, and four checker and reference defects): **23 of 23 caught**. The first run of that group caught 20; the three it missed each exposed a gap in the tests, and each is closed. A leading-dimension test that changed the stride also changed the alignment and so hid the missing key field; the thread-safety mutation was invisible until the stub's `create()` could be held open; and a checker whose tolerance had been made enormous passed because no test pinned the tolerance from above.
- The **whole** mutation suite, rerun at the end on the final code: **76 mutations, 76 caught** (the earlier 41 plus 35 new: 23 dispatcher, mapping and checker, 7 rematerialization rule and traffic counter, 5 for the new tile) [measured: `mutation-test.txt`]. On a two-core machine it takes about 45 minutes, because each mutation recompiles and runs a thread-accurate shim.
- `nvcc` 12.0 compiles `121_lt_gemm_cublaslt.cuh` and `125_bench_lt_projection.cu` for `sm_90` against the real `cublasLt.h` (`nvcc-compile.txt`). Those supplied captures used no GPU and apply to the original baseline. The corrected harness and subsequent library behavior are documented separately in the execution report.

**Independent preflight additions.** The fresh dispatcher suite passes **65 checks**, including allocation failure, invalid descriptors/null operands and rejection of ERROR as an unsupported-boundary pass. Three added mutations that remove those checks are all caught. These checks supplement the supplied 58-check capture above; its original log is preserved. The [correction record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/main/validation/part8/results/FIXES-posthoc3.md) distinguishes the supplied evidence from the fresh review. Graph identity now compares kernel function identity and every grid/block dimension; timing arms exclude the harness's key-tracking set.

*Not established by the CPU stage:* library algorithm choice, supported alignments, store behavior, timing or overhead. The subsequent execution report records what the GPU checks established and which acceptance criteria remain unresolved. Timed phases require an explicit permitted `--cpu`; failed affinity setup is an error.

## 42.5 Acceptance Criteria [proposed; frozen before the first GPU run]

None of these is a result. A criterion that is not met is reported as not met.

| id | criterion | applies to |
|---|---|---|
| A1 | **Correctness.** Every fixture passes full-output comparison against the reference under the stated tolerance, tie fixtures bit-exact, NaN canaries all overwritten, for `hammer_lt` on the GPU | all fixtures; P1, D1, D2 sampled at 512 random elements plus full rows 0 and M-1 |
| A2 | **Same work.** `hammer_lt` output is **bitwise identical** to `direct_lt`; the algorithm records (including split-K, reduction scheme, workspace size) and the library version are equal; a graph capture of each arm shows the same kernel sequence (count, grids, blocks), and `nsys` shows the same per-call kernel names | P1, D1, D2 |
| A3 | **No repeated plan creation.** The number of plans created equals the number of distinct keys requested; zero creations inside timed regions and inside graph capture | whole run |
| A4 | **Prefill overhead.** In latency mode (steady clock from the call to the return of the stream synchronisation, paired ABBA, warm weights), the ratio of medians `hammer_lt / direct_lt` is at most 1.05 in each of the three interleaved batches. This is a **gross-error gate**: with the same kernel on the same stream it can catch re-planning, synchronisation and extra launches, not a small extra copy. A ratio below 0.97 triggers an identity audit, not a celebration | P1 |
| A5 | **Decode dispatch overhead.** The 95 percent bootstrap interval of the median paired difference `host(hammer_lt) - host(direct_lt)` has an upper bound below one microsecond in all three batches, with the null and positive controls valid. UNDECIDED if the controls fail or the interval straddles one microsecond | D1, D2 |
| A6 | **Replacement check, not a compiler result.** `hammer_lt` is faster than the FP32 incumbent with non-overlapping p10 to p90 ranges in each regime, casts included, and the incumbent's error is reported. Its outcome follows from the library choice (tensor cores against FFMA, and half the weight bytes at decode) | P1, D1, D2 |
| A7 | **Capture and stream safety.** A graph of 200 captured calls replays bitwise identically to eager; two streams sharing one plan produce outputs bitwise equal to the serial result | D1 |
| A8 | **Honest boundary.** Shapes the heuristic does not serve take the fallback or return the error status, with zero silent wrong outputs, on the GPU as well as the CPU | fixtures |

**If A2 fails, A4 to A6 are void.** If A4 or A5 fail, the report says by how much and where the time went, using the host-timing groups and not counters.

**The constructed FP32 comparison route, and one limitation.** This experiment constructs an incumbent-style route: cast `x` to FP32, run SGEMM v2 against pre-cast FP32 weights (cast once, outside the timed region, reported as twice the weight memory), cast the result to BF16, with every cast and extra kernel inside the timed region. The generated SGEMM kernel always applies its fused epilogue `relu(A*B + bias)`. The harness passes a zero bias, so the incumbent computes `relu(y)` and is checked against `relu(reference)`. Its **timing** is the point of A6; its error is reported, not compared with `y`.

## 42.6 Measurement Design

**What is timed.** Caller-visible latency, from the call into the Hammer entry point to the output being ready, including any cast, extra kernel launch and host dispatch.

**Warm, not cache-flushed squares.** The primary mode rotates over eight distinct weight buffers, so each call finds its activations hot and its weights cold, which resembles a layer loop. Both arms walk the **same buffer-index sequence**: in each repetition the order is `direct(w0), hammer(w0), hammer(w1), direct(w1)`, ABBA. A cold view (L2 flush before each call) is a secondary view for P1 only. Three interleaved batches per shape; batch medians are reported individually and never pooled before the decision.

**Host dispatch overhead (A5).** GPU events cannot see a sub-microsecond host cost, and cuBLASLt itself costs several microseconds of host time per call, so the quantity of interest is a **small difference of two noisy numbers**. A method that cannot recover a known delay cannot support "below one microsecond", so the protocol carries its own controls:

- the timing thread is pinned to one core; groups of 64 enqueues, arm order ABBA per group, 600 groups per batch, with synchronisation between groups outside the timed region;
- **a group is void** if the mean per-call time of its last 16 enqueues exceeds that of its first 16 by more than 20 percent (launch-queue backpressure), and the number of void groups is reported;
- the statistic is the median of the paired group differences, with a 95 percent bootstrap interval, per batch;
- **null control:** `direct_lt` against a second, independent `direct_lt` plan; its interval must contain zero. **Positive controls:** `hammer_lt` plus a calibrated busy-wait of half a microsecond and of one microsecond; each must be recovered to within fifteen hundredths of a microsecond. If either control fails the method is invalid and A5 is UNDECIDED.

Graph replay is **not** a dispatch-overhead measurement, because the dispatcher's host code does not run during replay. It is used for one thing only: showing that both arms enqueue the same kernel sequence.

**First-call cost.** First-dispatch latency is logged separately for each new key. It includes plan creation, workspace allocation and submission, excludes device completion, and is not an isolated measurement of plan creation. Warm timing excludes these first calls.

## 42.7 Two Bounded Items From the Same Review

### 42.7.1 Shape-aware SGEMM v2 (FP32; the engineering and educational track)

*Hypothesis.* The 1024 gap to the library is dominated by grid underfill. At 1024 a 128x128 tile launches 64 blocks on a 132-SM GPU; a 64x128 tile launches 128. *Derived:* if per-SM throughput were unchanged, time would halve; a smaller register tile loses some per-SM efficiency (a 4x8 thread tile has 32 FFMAs per 12 shared-memory operands against 64 per 16 for 8x8), so a gain smaller than a factor of two is expected. **Caveat.** At 4096, 128 registers by 256 threads can allow two resident blocks per SM and 1024 may have run one, so the earlier 91 percent per-SM comparison mixes different occupancy and ramp cost. It supports underfill as a candidate; it does not isolate it.

**Registered prediction [proposed].** `t(v2_t64x128) / t(v2_t128x128)` at 1024 lies between 0.60 and 0.85. **A ratio below 0.60 also falsifies it**: it would mean the old kernel lost more than underfill explains. At 2048 and 4096 the new tile is expected to be within three percent of the 128x128 tile, or slower; the selection rule picks it only where it wins.

**What was built.** One tile only, as a *v2* kernel (128-bit loads, padded transposed A tile, conflict-free shared-memory reads, register prefetch plus double buffer, one barrier per K tile), so that tile size is the only difference: `BM = 64, BN = 128, BK = 8`, 256 threads, a 4x8 accumulator per thread, only threads 0 to 127 load the A tile. *Measured by `ptxas` (CUDA 12.0, `sm_90`, `nvcc-compile.txt`):* 91 registers per thread and no spills for the new kernel, 128 registers and no spills for the 128x128 kernel. Chapter 41's CUDA 12.8 build of the 128x128 kernel did spill, so **the 12.8 resources of both kernels must be re-reported by the GPU session without interpretation**.

**Tests.** The CPU shim runs the new tile with NaN canaries around every operand, at the original shapes plus a block row exactly on the matrix edge, one row past it, a single K tile and a half-empty column tile: **160 runs, 0 failed** [measured: `gemm-shim-test.txt`]. Five tile-specific mutations are caught (every thread storing the A tile, a wrong epilogue row stride, a grid one block row short, a dropped K-tail guard, a duplicated A value). A sixth, removing the mask on the A-tile row index, is *equivalent* to the original kernel because the load guard already stops those threads, and it was discarded rather than counted. The harness gains `--shapes MxNxK`, and the collector tabulates each shape under its own heading.

**Shapes.** The timed budget goes first to the model's prefill shape with FP32 operands (a stand-in; FP32 is not the model's dtype), then to square 1024, 2048 and 4096. The decode shape is **not** included: at M = 16 both tiles are underfilled. Neighbouring squares and rectangles are *exploratory*, kept in a separate directory and never fed to the collector. Ragged cases are correctness-only and run first on the shim, then once on the GPU under the memory checker.

### 42.7.2 Is rematerialization profitable where the rule says it should be, and not where it says it should not?

The pass clones a shared elementwise cone iff `k * F < F + 1 + k` (`k` uses, `F` full-size inputs of the cone). It is validated for correctness on held-out graphs and measured on one benchmark. Three graphs straddle the boundary:

| graph | k, F | rule says | whole-plan floats per element, materialise vs recompute |
|---|---|---|---|
| **help:** `t = a*c + a; y = Sum(t) + t*c` | 2, 2 | recompute (4 < 5) | 7 vs 5 |
| **tie:** `t = a*c + d; y = Sum(t) + t`, every input full-size | 2, 3 | keep (6 < 6 is false) | 7 vs 7 |
| **lose:** `t = a*c + d*e; y = Sum(t) + t`, every input full-size | 2, 4 | keep (8 < 7 is false) | 8 vs 9 |

*Measured by the generator itself* (`codegen.txt`; the plan's earlier hand-derived counts, which had ignored the consumer kernel's reads, are now replaced by these): the generator counts, for the whole fused plan, every full-size input each kernel reads once plus its output write, and prints 7 and 5, 7 and 7, and 8 and 9. They agree with the corrected hand derivation. The tie and lose graphs declare **every** input full-size, because a scalar input would give `F = 2` and silently test a different graph.

**The forced mode is new code and keeps every legality check.** It is a parameter of the pass, used so far only inside the generator's self-check; it skips only the profitability test; a forced plan never clones a reduction or the output, never exceeds the cone-size limit or the clone budget, and is compared with the original graph by the interpreter. The generator's held-out set is now **thirteen** cases (six added to Chapter 41's seven), including a 33-operation cone that is refused even when forced, a shared reduction that is never cloned, a reduction feeding a cone that stays a frontier input, and both sides of the boundary `k*F == F+1+k`. Seven mutations of the rule and its traffic counter (`<` becomes `<=`; the `F` term dropped; the write-back term dropped; every candidate profitable; forcing also skipping the size limit; a `Sum` allowed in the cone; the output write missing from the traffic count) are **all caught by the generator's own checks**, which exit nonzero. Two further candidate mutations were discarded as equivalent, not counted as caught: allowing the output `y` to be cloned (the output has one consumer, so the existing consumer-count test already refuses it) and counting a repeated input once per use (the fused node already lists each external input once).

**Not built yet, and therefore not testable yet.** Emitting help, tie and lose as GPU workloads, with the three plans per graph (the compiler's choice, forced recompute, forced materialise; a generator flag `--remat=auto|force|never`) and hand-written twins, is **open work**. Until it exists the three predictions at the end of this section cannot be tested, and step 3(d) of Section 42.8 is blocked on it. The CPU stage established the decisions, the traffic counts and the legality of the forced mode, nothing about time.

**Open correctness defect in the frozen Chapter 18 core.** Building the keep-arm check for every case showed that the book's own fusion pass (`hammer_core.hpp`, byte-identical to Chapter 18 and not edited here) gives `y = t*t`, with `t` materialised and used twice by one consumer, a **wrong second operand** (the fused node reads the first external input in place of `t`). The interpreter differs from the original graph by about 0.12 on the test data [measured: `codegen.txt`]. Rematerialization hides this for `y = t*t` because it clones `t`; the *forced-materialise* arm of any future graph with a self-use would be wrong. The generator therefore records the case as a **known defect that must still be present**: if a future change repairs the fusion pass, the case fails and says to update it. None of the help, tie or lose graphs has a self-use. The stage-0 library dispatcher bypasses this IR pass, so validating it does not validate or repair the compiler defect. A versioned repair and a repeated-operand regression are prerequisites for treating a later IR-integrated stage as correct.

**Registered predictions [proposed], as ratios** `t(forced recompute) / t(forced materialise)` at `n = 2^26`: help about 0.71 (band 0.65 to 0.85); tie within 0.97 to 1.03; lose above 1. Register-pressure effects may move the tie either way, and a result that contradicts the cost model is the useful outcome: it says what the model is missing (registers, occupancy, operand reuse), and the chapter will report it as such.

## 42.8 Registration and Ordering

1. **Freeze** Sections 42.1, 42.3, 42.5 and the registered predictions of 42.7 in a commit **before** the first GPU run; its hash goes into the report. (The post-hoc rounds had no public preregistration commit; this one should.)
2. The CPU stage (this chapter) is committed first.
3. **GPU budget, in order, with a stop rule:** (a) correctness and identity (A1 to A3, A7, A8); (b) A4 to A6 timing, including the null and positive controls; (c) 42.7.1; (d) 42.7.2, **only once its GPU workloads exist (open work, Section 42.7.2)**. If (a) fails, nothing else runs; fix on the CPU stub first.
4. Exploratory runs (other M, other shapes) go in a separate directory, are never fed to the collector, and are labelled exploratory in any prose.
5. Tolerances and gates are not loosened; a failed gate is a result.
6. For every profiler run: start it with a **scrubbed environment** (`env -i PATH=... HOME=... nsys ...`), and grep the raw reports for tokens, keys and account identifiers before committing, because the previous Nsight Systems capture stored a cloud credential in its process metadata and the push was rejected. Do not bypass push protection.

## 42.9 What This Chapter Does Not Claim

It claims no speed-up, no overhead figure and no library behaviour. It claims that a dispatcher, a BF16 checker that rejects eight classes of wrong implementation, a shape-aware tile and a profitability boundary test exist, that their CPU tests pass, that their mutations are caught, and that the GPU criteria are written down before they can be tuned to a result. The listings below are the exact sources.

## 42.10 Listings

### `lt_shapes.hpp`

<!-- listing:lt_shapes.hpp:begin -->
```cpp
// Chapter 42: the registered shapes of the BF16 projection experiment.   lt_shapes.hpp
//
// One model projection (Llama-3.1-8B MLP gate_proj; up_proj has the same shape), two inference regimes, one dtype.
// y[M,N] = x[M,K] * W[N,K]^T with BF16 operands, FP32 accumulation and a BF16 output. These constants are registered BEFORE any GPU run.
#pragma once

namespace ltshapes {
constexpr int K = 4096;      // hidden size
constexpr int N = 14336;     // MLP intermediate size
constexpr int M_PREFILL = 2048;   // P1: one 2048-token prompt (compute-bound)
constexpr int M_DECODE1 = 1;      // D1: one sequence (memory-bound, worst case for dispatch overhead)
constexpr int M_DECODE16 = 16;    // D2: batched decode
constexpr int kWeightBuffers = 8;                    // rotated in "warm" mode so each call finds its weights cold and its activations hot
constexpr unsigned long long kWorkspaceBytes = 32ull << 20;   // the allowance given to the library heuristic, in BOTH arms
// Arithmetic that follows from the constants (derived, not measured):
//   weights: N * K * 2 bytes = 117440512 bytes (112 MiB) per buffer
//   prefill: 2 * M * N * K   = 240518168576 floating-point operations at M = 2048
}  // namespace ltshapes
```
<!-- listing:lt_shapes.hpp:end -->

### `120_lt_gemm_core.hpp`

<!-- listing:120_lt_gemm_core.hpp:begin -->
```cpp
// Chapter 42: the dispatcher core for one library GEMM contract.   120_lt_gemm_core.hpp
//
//   y[M,N] = x[M,K] * W[N,K]^T        BF16 operands, FP32 accumulation, BF16 output, alpha = 1, beta = 0, no epilogue
//
// Hammer stores tensors row-major; cuBLASLt is column-major. A row-major [N,K] weight IS a column-major [K,N] matrix with
// ld = K, so with transa = T, transb = N the library call is
//        D[N,M] (col-major, ld = ldy) = op(A)[N,K] * B[K,M],   A = W (ld = ldw),  B = x (ld = ldx),  C = D = y.
// ltArgs() below is the ONLY place that mapping is written, and it is a pure function so a CPU test can check it.
//
// This header contains no CUDA and no cuBLASLt. A Backend supplies five operations (create a plan, run it, allocate and free a
// workspace, and describe itself); 121_lt_gemm_cublaslt.cuh is the real one, 123_lt_stub.hpp is a CPU stand-in that records every
// call and can also EXECUTE the column-major call it receives, which is how the CPU tests prove the mapping above.
//
// Rules the class enforces (each has a test in 124_lt_self_test.cc):
//   * one immutable plan per distinct key; plans_created counts them; a repeated call never creates another;
//   * the key contains the TRUE alignment of every operand (largest power of two up to 256 dividing the address and the row stride),
//     because the alignment changes which algorithms are valid;
//   * the workspace belongs to the pair (plan, stream): two streams can never share a split-K workspace;
//   * a shape the library cannot serve either returns UNSUPPORTED or takes the caller-supplied fallback; it is never silently skipped.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace hlt {

enum class Status { OK, UNSUPPORTED, ERROR };
// Boundary probes accept only an explicit unsupported result that left storage untouched.
inline bool honest_refusal(Status status, bool output_untouched) { return status == Status::UNSUPPORTED && output_untouched; }

struct GemmDesc {
    int M = 0, N = 0, K = 0;
    int ldx = 0, ldw = 0, ldy = 0;        // leading dimensions in ELEMENTS of the row-major tensors (>= K, >= K, >= N)
    size_t workspace_bytes = 32u << 20;   // the allowance given to the library's heuristic (the same for the direct baseline)
    int device = 0;
    static GemmDesc packed(int M, int N, int K) { GemmDesc d; d.M = M; d.N = N; d.K = K; d.ldx = K; d.ldw = K; d.ldy = N; return d; }
};

// Largest power of two, at most 256, that divides both the address and the stride in bytes.
inline int true_alignment(const void* p, size_t stride_bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) | static_cast<uintptr_t>(stride_bytes);
    int al = 256;
    while (al > 1 && (a % static_cast<uintptr_t>(al)) != 0) al >>= 1;
    return al;
}
struct Alignments { int x, w, y; };      // y serves as both the C and the D operand of the library call
inline Alignments alignments_of(const GemmDesc& d, const void* x, const void* w, const void* y) {
    return {true_alignment(x, static_cast<size_t>(d.ldx) * 2), true_alignment(w, static_cast<size_t>(d.ldw) * 2), true_alignment(y, static_cast<size_t>(d.ldy) * 2)};
}

// The row-major -> column-major mapping, as plain data.
struct LtArgs {
    bool transa, transb;
    int m, n, k;
    int lda, ldb, ldd;
    // which tensor feeds which operand
    enum Role { X, W, Y } a, b, d;
};
inline LtArgs ltArgs(const GemmDesc& g) {
    LtArgs a;
    a.transa = true;  a.transb = false;
    a.m = g.N; a.n = g.M; a.k = g.K;
    a.lda = g.ldw; a.ldb = g.ldx; a.ldd = g.ldy;
    a.a = LtArgs::W; a.b = LtArgs::X; a.d = LtArgs::Y;
    return a;
}

struct Key {
    int device, M, N, K, ldx, ldw, ldy;
    size_t ws;
    int alignX, alignW, alignY;
    bool operator<(const Key& o) const {
        return std::tie(device, M, N, K, ldx, ldw, ldy, ws, alignX, alignW, alignY) < std::tie(o.device, o.M, o.N, o.K, o.ldx, o.ldw, o.ldy, o.ws, o.alignX, o.alignW, o.alignY);
    }
};
inline Key make_key(const GemmDesc& g, const Alignments& al) {
    return {g.device, g.M, g.N, g.K, g.ldx, g.ldw, g.ldy, g.workspace_bytes, al.x, al.w, al.y};
}

struct Stats {
    long long plans_created = 0, plan_hits = 0, workspaces_created = 0, unsupported = 0, fallbacks = 0;
};

// Backend requirements:
//   using Plan;  using Stream;                                    (Stream must be copyable and comparable with <)
//   std::shared_ptr<Plan> create(const GemmDesc&, const Alignments&)     nullptr = the library has no algorithm for this key
//   Status run(Plan&, const LtArgs&, const void* x, const void* w, void* y, void* workspace, size_t workspace_bytes, Stream)
//   void* alloc_workspace(size_t);  void free_workspace(void*);
template <class Backend>
class Dispatcher {
public:
    using Stream = typename Backend::Stream;
    using Fallback = std::function<Status(const GemmDesc&, const void* x, const void* w, void* y, Stream)>;

    explicit Dispatcher(Backend& b, Fallback fb = nullptr) : be_(b), fallback_(std::move(fb)) {}
    ~Dispatcher() { for (auto& kv : ws_) be_.free_workspace(kv.second.first); }

    Status gemm(const GemmDesc& g, const void* x, const void* w, void* y, Stream st) {
        if (g.M <= 0 || g.N <= 0 || g.K <= 0 || g.ldx < g.K || g.ldw < g.K || g.ldy < g.N || g.device < 0 || !x || !w || !y) return Status::ERROR;
        const Alignments al = alignments_of(g, x, w, y);
        const Key key = make_key(g, al);
        std::shared_ptr<typename Backend::Plan> plan;
        void* ws = nullptr;
        bool unsupported = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = plans_.find(key);
            if (it != plans_.end()) { plan = it->second; ++stats_.plan_hits; }
            else {
                plan = be_.create(g, al);
                ++stats_.plans_created;
                plans_.emplace(key, plan);        // a nullptr plan is cached too: "no algorithm" is an answer, not a reason to ask again
            }
            if (!plan) { unsupported = true; ++stats_.unsupported; }
            else {
                auto wk = std::make_pair(key, st);
                auto wi = ws_.find(wk);
                if (wi == ws_.end()) {
                    void* p = be_.alloc_workspace(g.workspace_bytes);
                    if (!p && g.workspace_bytes != 0) return Status::ERROR;
                    wi = ws_.emplace(wk, std::make_pair(p, g.workspace_bytes)).first;
                    ++stats_.workspaces_created;
                }
                ws = wi->second.first;
            }
        }
        if (unsupported) {
            if (fallback_) { { std::lock_guard<std::mutex> lock(mu_); ++stats_.fallbacks; } return fallback_(g, x, w, y, st); }
            return Status::UNSUPPORTED;
        }
        return be_.run(*plan, ltArgs(g), x, w, y, ws, g.workspace_bytes, st);
    }
    Stats stats() const { std::lock_guard<std::mutex> lock(mu_); return stats_; }
    // The cached plan for this call's key, or nullptr if there is none (it never creates one). The GPU harness uses it to log the
    // algorithm record of the plan that is actually executing, not of a second plan built for the log.
    std::shared_ptr<typename Backend::Plan> peek(const GemmDesc& g, const void* x, const void* w, const void* y) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = plans_.find(make_key(g, alignments_of(g, x, w, y)));
        return it == plans_.end() ? nullptr : it->second;
    }

private:
    Backend& be_;
    Fallback fallback_;
    mutable std::mutex mu_;
    std::map<Key, std::shared_ptr<typename Backend::Plan>> plans_;
    std::map<std::pair<Key, Stream>, std::pair<void*, size_t>> ws_;
    Stats stats_;
};

}  // namespace hlt
```
<!-- listing:120_lt_gemm_core.hpp:end -->

### `121_lt_gemm_cublaslt.cuh`

<!-- listing:121_lt_gemm_cublaslt.cuh:begin -->
```cuda
// Chapter 42: the real cuBLASLt backend for hlt::Dispatcher.   121_lt_gemm_cublaslt.cuh
//
// One plan = one matmul descriptor + four matrix layouts + the algorithm the library's heuristic returned for THIS key. The plan is
// built once and is immutable; run() only calls cublasLtMatmul. The same algorithm search (same preference attributes) is used by
// the direct baseline in 125_bench_lt_projection.cu, so a difference between the two arms cannot come from a different algorithm choice.
//
// Contract with the dispatcher (see 120_lt_gemm_core.hpp):  Plan, Stream, create, run, alloc_workspace, free_workspace.
// Nothing here has been executed on a GPU in this repository's CPU stage; the file is compile-checked for sm_90 only.
#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include "120_lt_gemm_core.hpp"

namespace hlt {

#define HLT_CHECK_LT(call) do { cublasStatus_t s_ = (call); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", static_cast<int>(s_), __FILE__, __LINE__); return nullptr; } } while (0)

struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t workspaceNeeded = 0;
    ~LtPlan() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (d) cublasLtMatrixLayoutDestroy(d);
    }
};

// Shared by the backend and by the direct baseline: fills desc/layouts and asks the heuristic for one algorithm.
// Returns false when the library has no algorithm for this key (the dispatcher turns that into UNSUPPORTED or the fallback).
inline bool build_lt_plan(cublasLtHandle_t h, const GemmDesc& g, const Alignments& al, LtPlan& p) {
    const LtArgs la = ltArgs(g);
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    const cublasOperation_t ta = la.transa ? CUBLAS_OP_T : CUBLAS_OP_N, tb = la.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS) return false;
    // A is stored as [k x m] column-major when transposed (that is the row-major [N,K] weight), B as [k x n].
    const uint64_t aRows = la.transa ? la.k : la.m, aCols = la.transa ? la.m : la.k;
    const uint64_t bRows = la.transb ? la.n : la.k, bCols = la.transb ? la.k : la.n;
    if (cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, aRows, aCols, la.lda) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, bRows, bCols, la.ldb) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.d, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return false;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    bool ok = true;
    const uint64_t ws = g.workspace_bytes;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS;
    // TRUE alignment of each operand (part of the dispatcher's key); y feeds both C and D.
    const uint32_t aA = al.w, aB = al.x, aC = al.y, aD = al.y;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aA, sizeof(aA)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &aB, sizeof(aB)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &aC, sizeof(aC)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &aD, sizeof(aD)) == CUBLAS_STATUS_SUCCESS;
    // Split-K is allowed, but only schemes that keep the FP32 error model: NONE or COMPUTE_TYPE. REDUCTION_SCHEME_INPLACE would
    // accumulate partial sums in the BF16 output and void the tolerance model of Chapter 42, so it is excluded.
    const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t res{};
    int found = 0;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.d, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulPreferenceDestroy(pref);
    if (!ok || found < 1 || res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > g.workspace_bytes) return false;
    p.algo = res.algo;
    p.workspaceNeeded = res.workspaceSize;
    return true;
}

class CublasLtBackend {
public:
    using Plan = LtPlan;
    using Stream = cudaStream_t;

    CublasLtBackend() { if (cublasLtCreate(&h_) != CUBLAS_STATUS_SUCCESS) h_ = nullptr; }
    ~CublasLtBackend() { if (h_) cublasLtDestroy(h_); }
    CublasLtBackend(const CublasLtBackend&) = delete;
    CublasLtBackend& operator=(const CublasLtBackend&) = delete;
    bool ok() const { return h_ != nullptr; }
    cublasLtHandle_t handle() const { return h_; }

    std::shared_ptr<Plan> create(const GemmDesc& g, const Alignments& al) {
        if (!h_) return nullptr;
        cudaSetDevice(g.device);
        auto p = std::make_shared<Plan>();
        if (!build_lt_plan(h_, g, al, *p)) return nullptr;
        return p;
    }

    Status run(Plan& p, const LtArgs&, const void* x, const void* w, void* y, void* ws, size_t wsBytes, Stream st) {
        const float alpha = 1.0f, beta = 0.0f;
        // A = W, B = x, C = D = y: the roles fixed by ltArgs() and by the layouts built in build_lt_plan().
        cublasStatus_t s = cublasLtMatmul(h_, p.op, &alpha, w, p.a, x, p.b, &beta, y, p.c, y, p.d, &p.algo, ws, wsBytes, st);
        return s == CUBLAS_STATUS_SUCCESS ? Status::OK : Status::ERROR;
    }

    void* alloc_workspace(size_t bytes) { void* p = nullptr; return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr; }
    void free_workspace(void* p) { if (p) cudaFree(p); }

private:
    cublasLtHandle_t h_ = nullptr;
};

}  // namespace hlt
```
<!-- listing:121_lt_gemm_cublaslt.cuh:end -->

### `122_bf16_reference.hpp`

<!-- listing:122_bf16_reference.hpp:begin -->
```cpp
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
//              The first term is an envelope for the output rounding (round-to-nearest-even needs only half of it); the second bounds the
//              FP32 accumulation error for ANY summation order. u = 2^-23 rather than 2^-24 because published studies of tensor-core
//              accumulation report truncating adds; nothing has been measured here, so choosing the looser constant now is not a loosening.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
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
// Cancellation: +-2^20 at the two ends, small terms between. The bound gamma_K * S is huge here, and honest: it is the worst case for ANY order.
inline Fixture cancellation(int K) {
    Fixture f{"cancellation K=" + std::to_string(K), 2, 8, K, false, {}, {}};
    Lcg r(77);
    f.x.assign(static_cast<size_t>(2) * K, 0); f.w.assign(static_cast<size_t>(8) * K, 0);
    for (int m = 0; m < 2; ++m) for (int k = 0; k < K; ++k) f.x[static_cast<size_t>(m) * K + k] = B(r.unit());
    for (int m = 0; m < 2; ++m) { f.x[static_cast<size_t>(m) * K] = B(std::ldexp(1.0, 20)); f.x[static_cast<size_t>(m) * K + K - 1] = B(-std::ldexp(1.0, 20)); }
    for (int n = 0; n < 8; ++n) for (int k = 0; k < K; ++k) f.w[static_cast<size_t>(n) * K + k] = B(1.0);
    return f;
}
// All terms equal: the sum is exactly K, saturating nothing, and exactly representable up to 256 (so it is judged by tolerance, not exactly).
inline Fixture all_ones(int K) {
    Fixture f{"all ones K=" + std::to_string(K), 2, 8, K, false, {}, {}};
    f.x.assign(static_cast<size_t>(2) * K, B(1.0)); f.w.assign(static_cast<size_t>(8) * K, B(1.0));
    return f;
}
// Specials: NaN and Inf propagate as in the reference, Inf * 0 is NaN, signed zeros, subnormal operands.
inline Fixture specials() {
    Fixture f{"specials 6x4x16", 6, 4, 16, false, {}, {}};
    f.x.assign(6 * 16, B(1.0)); f.w.assign(4 * 16, B(1.0));
    f.x[0 * 16 + 3] = 0x7FC0u;                    // row 0 contains a NaN
    f.x[1 * 16 + 5] = 0x7F80u;                    // row 1 contains +Inf (times positive w = +Inf)
    f.x[2 * 16 + 5] = 0x7F80u; f.w[2 * 16 + 5] = 0x0000u;   // row 2 x column 2: Inf * 0 = NaN
    for (int k = 0; k < 16; ++k) f.x[3 * 16 + k] = 0x8000u;  // row 3: all -0 -> -0 + ... (sum of -0 * 1 = -0)
    for (int k = 0; k < 16; ++k) f.x[4 * 16 + k] = 0x0001u;  // row 4: BF16 subnormal operands
    for (int k = 0; k < 16; ++k) f.x[5 * 16 + k] = B(std::ldexp(1.0, 126));   // row 5: 16 * 2^126 * 1 = 2^130: overflows BF16 -> Inf
    return f;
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
```
<!-- listing:122_bf16_reference.hpp:end -->

### `123_lt_stub.hpp`

<!-- listing:123_lt_stub.hpp:begin -->
```cpp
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
```
<!-- listing:123_lt_stub.hpp:end -->

### `124_lt_self_test.cc`

<!-- listing:124_lt_self_test.cc:begin -->
```cpp
// Chapter 42: CPU tests for the BF16 reference, the checker and the dispatcher.   124_lt_self_test.cc
//
//   Build: g++ -std=c++17 -O2 -pthread -I. 124_lt_self_test.cc -o lt_self_test
//   Run:   ./lt_self_test            (prints one line per check and a final "N runs, M failed")
//
// Four groups: (1) hand-computed BF16 facts; (2) the TESTS OF THE TESTER: the checker is run on a correct naive implementation, which
// must pass every fixture, and on eight deliberately wrong ones, each of which must be rejected by at least one fixture; (3) the
// dispatcher driven end to end through the stub, which executes the column-major call it is given; (4) the plan cache, the
// per-stream workspace, the alignment key and thread safety.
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
    }

    // ---------------- 5. the tolerance is neither too loose nor too tight ----------------
    {
        Fixture f = random_fixture(9, 72, 264, 5, "tolerance");
        Reference r = reference(f.M, f.N, f.K, f.x, f.w);
        std::vector<uint16_t> good = naive(f, Bug::None);
        size_t big = 0; for (size_t i = 0; i < good.size(); ++i) if (std::fabs(static_cast<double>(r.y[i])) > std::fabs(static_cast<double>(r.y[big]))) big = i;
        std::vector<uint16_t> off = good; off[big] = static_cast<uint16_t>(off[big] + 3);        // three BF16 steps away: far beyond ulp + gamma_K * S here
        report("tolerance is not too loose: an element three BF16 steps off is rejected", !check(f.M, f.N, f.K, off, r, false).ok);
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
```
<!-- listing:124_lt_self_test.cc:end -->

### `125_bench_lt_projection.cu`

<!-- listing:125_bench_lt_projection.cu:begin -->
```cuda
// Chapter 42: the GPU harness for the BF16 projection (stage 0).   125_bench_lt_projection.cu
//
// STATUS: the supplied version was compile-checked only. First-run failures must be classified: harness defects need a CPU-stub
// regression where possible; contrary library behavior is a finding, not permission to loosen a gate; the stop rule of Chapter 42 says that if the
// correctness or identity phase fails, nothing else runs.
//
// Systems:  direct_lt     a cuBLASLt call written out independently below (own handle, descriptors, heuristic query, workspace)
//           hammer_lt     hlt::Dispatcher<hlt::CublasLtBackend> from 120/121
//           incumbent     cast x to FP32, SGEMM v2 against PRE-CAST FP32 weights, cast y to BF16 (all of it inside the timed region)
// Phases (acceptance criteria of Chapter 42 in brackets):
//   correctness  every fixture of 122_bf16_reference.hpp through hammer_lt, and the registered shapes sampled              [A1, A8]
//   identity     bitwise equality of hammer_lt and direct_lt, algo records, library version, graph-captured kernel sequence [A2, A3]
//   latency      P1 (and D1, D2 for information): steady-clock latency to stream sync, paired ABBA, 3 batches                  [A4]
//   host         decode host-dispatch cost: paired group differences, bootstrap interval, null and positive controls         [A5]
//   incumbent    hammer_lt against the FP32 incumbent, casts included                                                           [A6]
//   capture      200 captured calls replay bitwise equal to eager; two streams sharing one plan                                [A7]
//
//   nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated 125_bench_lt_projection.cu -lcublasLt -o bench_lt_projection
//   ./bench_lt_projection --json results_lt.json [--phases correctness,identity,latency,host,incumbent,capture] [--cpu 3] [--reps 200]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <sched.h>
#include <dlfcn.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cublasLt.h>

#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"
#include "120_lt_gemm_core.hpp"
#include "121_lt_gemm_cublaslt.cuh"
#include "122_bf16_reference.hpp"
#include "lt_shapes.hpp"

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)
using Clock = std::chrono::steady_clock;
static double nowUs() { return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count(); }

// Optional identity-only NVTX labels for correlating each arm with CUPTI kernel records.
// Enable only in a profiler process: HAMMER_PROFILE_RANGES=1; no credentials are needed in that environment.
struct IdentityRanges {
    void* library = nullptr;
    using Push = int (*)(const char*); using Pop = int (*)();
    Push push = nullptr; Pop pop = nullptr;
    IdentityRanges() {
        if (!std::getenv("HAMMER_PROFILE_RANGES")) return;
        library = dlopen("libnvToolsExt.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!library) { std::fprintf(stderr, "identity profiling requested but NVTX library is unavailable\n"); std::exit(3); }
        push = reinterpret_cast<Push>(dlsym(library, "nvtxRangePushA")); pop = reinterpret_cast<Pop>(dlsym(library, "nvtxRangePop"));
        if (!push || !pop) { std::fprintf(stderr, "identity profiling requires NVTX range symbols\n"); std::exit(3); }
    }
    ~IdentityRanges() { if (library) dlclose(library); }
    void begin(const std::string& name) { if (push) push(name.c_str()); }
    void end() { if (pop) pop(); }
};

// cuBLASLt may capture driver-loaded kernels that the runtime cannot translate to a host function.
// Query their CUfunction with the driver API; compare the same function identity and full launch geometry.
static CUDA_KERNEL_NODE_PARAMS driverKernelParams(cudaGraphNode_t node) {
    using Query = CUresult (CUDAAPI *)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
    static void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    static Query query = driver ? reinterpret_cast<Query>(dlsym(driver, "cuGraphKernelNodeGetParams")) : nullptr;
    if (!query) { std::fprintf(stderr, "driver graph-query API is unavailable\n"); std::exit(3); }
    CUDA_KERNEL_NODE_PARAMS params{};
    const CUresult status = query(reinterpret_cast<CUgraphNode>(node), &params);
    if (status != CUDA_SUCCESS) { std::fprintf(stderr, "cuGraphKernelNodeGetParams failed: %d\n", static_cast<int>(status)); std::exit(3); }
    return params;
}

// ------------------------------------------------------------------------------------------------------------------------------
// The direct baseline. Deliberately NOT built on hlt::build_lt_plan: its own alignment arithmetic, its own descriptors, its own
// heuristic call. It sets the same preference attributes (workspace 32 MiB, true alignments, reduction mask NONE | COMPUTE_TYPE),
// so a difference between the arms can come from the dispatcher, never from a different search.
// ------------------------------------------------------------------------------------------------------------------------------
using AlgoRecord = std::array<uint32_t, 8>;   // id, tile, stages, splitk, reduction, swizzle, custom, workspace bytes
static AlgoRecord algoRecord(const cublasLtMatmulAlgo_t& a, size_t workspace) {
    AlgoRecord r{};
    const cublasLtMatmulAlgoConfigAttributes_t attrs[7] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
    for (int i = 0; i < 7; ++i) {
        uint32_t v = 0xFFFFFFFFu; size_t written = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&a, attrs[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS) v = 0xFFFFFFFFu;
        r[static_cast<size_t>(i)] = v;
    }
    r[7] = static_cast<uint32_t>(workspace);
    return r;
}
static std::string recordStr(const AlgoRecord& r) {
    std::ostringstream o; o << "{\"id\": " << r[0] << ", \"tile\": " << r[1] << ", \"stages\": " << r[2] << ", \"splitk\": " << r[3] << ", \"reduction\": " << r[4]
                            << ", \"swizzle\": " << r[5] << ", \"custom\": " << r[6] << ", \"workspace_bytes\": " << r[7] << "}";
    return o.str();
}

struct DirectLt {
    ~DirectLt() { destroy(); }
    DirectLt() = default;
    DirectLt(const DirectLt&) = delete;
    DirectLt& operator=(const DirectLt&) = delete;
    cublasLtHandle_t h = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    void* ws = nullptr; size_t wsBytes = 0;
    int M = 0, N = 0, K = 0;
    AlgoRecord rec{};
    static int align(const void* p, size_t strideBytes) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p) | strideBytes; int a = 256;
        while (a > 1 && v % static_cast<uintptr_t>(a)) a /= 2;
        return a;
    }
    bool init(int M_, int N_, int K_, const void* x, const void* w, const void* y, size_t wsBytes_) {
        M = M_; N = N_; K = K_; wsBytes = wsBytes_;
        if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t t = CUBLAS_OP_T, nn = CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)) != CUBLAS_STATUS_SUCCESS) return false;
        // y^T[N,M] = W[N,K] x^T[K,M]  in column-major terms:  A = W stored [K x N] with ld K (transposed), B = x stored [K x M] with ld K, D = y stored [N x M] with ld N.
        if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
        cublasLtMatmulPreference_t pref = nullptr; if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
        bool prefOk = true;
        uint64_t wsb = wsBytes; prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)) == CUBLAS_STATUS_SUCCESS;
        uint32_t aw = static_cast<uint32_t>(align(w, static_cast<size_t>(K) * 2)), ax = static_cast<uint32_t>(align(x, static_cast<size_t>(K) * 2)), ay = static_cast<uint32_t>(align(y, static_cast<size_t>(N) * 2));
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aw, sizeof(aw)) == CUBLAS_STATUS_SUCCESS;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &ax, sizeof(ax)) == CUBLAS_STATUS_SUCCESS;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &ay, sizeof(ay)) == CUBLAS_STATUS_SUCCESS;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &ay, sizeof(ay)) == CUBLAS_STATUS_SUCCESS;
        uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        prefOk &= cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulHeuristicResult_t res{}; int found = 0;
        cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(h, op, la, lb, lc, lc, pref, 1, &res, &found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (!prefOk || s != CUBLAS_STATUS_SUCCESS || found < 1 || res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > wsBytes) return false;
        algo = res.algo; rec = algoRecord(algo, res.workspaceSize);
        return cudaMalloc(&ws, wsBytes) == cudaSuccess;
    }
    int run(const void* x, const void* w, void* y, cudaStream_t st) const {
        const float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(h, op, &alpha, w, la, x, lb, &beta, y, lc, y, lc, &algo, ws, wsBytes, st) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
    }
    void destroy() {
        if (ws) cudaFree(ws);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (op) cublasLtMatmulDescDestroy(op);
        if (h) cublasLtDestroy(h);
        ws = nullptr; la = lb = lc = nullptr; op = nullptr; h = nullptr;
    }
};

// ------------------------------------------------------------------------------------------------------------------------------
// The FP32 incumbent: what Hammer does today for a BF16 model.
// NOTE (a documented limitation): the generated SGEMM kernel always applies its fused epilogue relu(A*B + bias). Here bias = 0, so the
// incumbent computes relu(y), and its error is checked against relu(reference). Its TIMING is the point of A6; its error is reported.
// ------------------------------------------------------------------------------------------------------------------------------
__global__ void k_bf16_to_f32(const uint16_t* __restrict__ in, float* __restrict__ out, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x)
        out[i] = __uint_as_float(static_cast<unsigned>(in[i]) << 16);
}
__global__ void k_transpose_bf16_to_f32(const uint16_t* __restrict__ W, float* __restrict__ Wt, int N, int K) {   // W[N,K] -> Wt[K,N]
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < static_cast<long long>(N) * K; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long n = i / K, k = i % K;
        Wt[k * N + n] = __uint_as_float(static_cast<unsigned>(W[i]) << 16);
    }
}
__global__ void k_f32_to_bf16_rne(const float* __restrict__ in, uint16_t* __restrict__ out, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        unsigned u = __float_as_uint(in[i]);
        if ((u & 0x7F800000u) == 0x7F800000u) { out[i] = static_cast<uint16_t>((u >> 16) | ((u & 0x7FFFFFu) ? 0x40u : 0u)); continue; }
        u += 0x7FFFu + ((u >> 16) & 1u);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Statistics
// ------------------------------------------------------------------------------------------------------------------------------
static double pct(std::vector<double> v, double p) { if (v.empty()) return NAN; std::sort(v.begin(), v.end()); size_t i = static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5); return v[i]; }
static double median(const std::vector<double>& v) { return pct(v, 0.5); }
struct CI { double med, lo, hi; };
static CI bootstrapMedian(const std::vector<double>& v, int resamples = 2000) {
    CI c{median(v), NAN, NAN};
    if (v.size() < 8) return c;
    uint64_t s = 0x9E3779B97F4A7C15ull; std::vector<double> meds; meds.reserve(static_cast<size_t>(resamples)); std::vector<double> tmp(v.size());
    for (int r = 0; r < resamples; ++r) {
        for (size_t i = 0; i < v.size(); ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; tmp[i] = v[static_cast<size_t>(s % v.size())]; }
        meds.push_back(median(tmp));
    }
    c.lo = pct(meds, 0.025); c.hi = pct(meds, 0.975);
    return c;
}
static std::string jnum(double v) { if (!std::isfinite(v)) return "null"; std::ostringstream o; o.precision(9); o << v; return o.str(); }

// ------------------------------------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------------------------------------
struct Device {
    std::vector<void*> W;          // kWeightBuffers copies of the BF16 weights [N,K]
    void* x = nullptr; void* y[2] = {nullptr, nullptr};
};
static bool sampledCheck(int M, int N, int K, const std::vector<uint16_t>& hx, const std::vector<uint16_t>& hw, const std::vector<uint16_t>& got, bool relu, std::string& note) {
    for (uint16_t value : got) {
        if (!std::isfinite(bf16ref::to_float(value))) { note = "non-finite value in the registered-shape output"; return false; }
    }
    std::vector<std::pair<int, int>> pos;
    uint64_t s = 99;
    for (int i = 0; i < 512; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; const uint64_t idx = s % (static_cast<uint64_t>(M) * N); pos.push_back({static_cast<int>(idx / N), static_cast<int>(idx % N)}); }
    for (int n = 0; n < N; ++n) { pos.push_back({0, n}); pos.push_back({M - 1, n}); }
    int bad = 0;
    for (auto& p : pos) {
        long double acc = 0, S = 0;
        for (int k = 0; k < K; ++k) {
            const long double t = static_cast<long double>(bf16ref::to_float(hx[static_cast<size_t>(p.first) * K + k])) * bf16ref::to_float(hw[static_cast<size_t>(p.second) * K + k]);
            acc += t; S += t < 0 ? -t : t;
        }
        double ref = static_cast<double>(acc); if (relu && ref < 0) ref = 0;
        const uint16_t o = got[static_cast<size_t>(p.first) * N + p.second];
        const double allowed = bf16ref::ulp(ref) + bf16ref::gamma(K) * static_cast<double>(S);
        const double err = std::fabs(static_cast<double>(bf16ref::to_float(o)) - ref);
        if (!(err <= allowed)) { if (bad == 0) note = "element (" + std::to_string(p.first) + "," + std::to_string(p.second) + ") out=" + std::to_string(bf16ref::to_float(o)) + " ref=" + std::to_string(ref); ++bad; }
    }
    return bad == 0;
}

// ------------------------------------------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string jsonPath = "results_lt.json", phases = "correctness,identity,latency,host,incumbent,capture";
    int reps = 200, cpu = -1, hostGroups = 600;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--json") jsonPath = next(); else if (a == "--phases") phases = next(); else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--cpu") cpu = std::stoi(next()); else if (a == "--host-groups") hostGroups = std::stoi(next());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (reps < 1 || hostGroups < 8 || cpu >= CPU_SETSIZE) { std::fprintf(stderr, "invalid reps, host groups or CPU index\n"); return 2; }
    auto want = [&](const char* p) { return ("," + phases + ",").find(std::string(",") + p + ",") != std::string::npos; };
    if ((want("latency") || want("host") || want("incumbent")) && cpu < 0) { std::fprintf(stderr, "timed phases require --cpu with a permitted core\n"); return 2; }
    if (cpu >= 0) { cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set); if (sched_setaffinity(0, sizeof(set), &set) != 0) { std::perror("sched_setaffinity"); return 2; } }

    cudaDeviceProp prop; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&prop, dev));
    int rt = 0, drv = 0; CK(cudaRuntimeGetVersion(&rt)); CK(cudaDriverGetVersion(&drv));
    const size_t ltVersion = cublasLtGetVersion();
    std::printf("device: %s  cc %d.%d  SMs %d  cuBLASLt %zu  pinned cpu %d (running on %d)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, ltVersion, cpu, sched_getcpu());

    std::ostringstream js;
    js << "{\n  \"schema\": 1,\n  \"kind\": \"lt_projection\",\n  \"device\": {\"name\": \"" << prop.name << "\", \"cc\": \"" << prop.major << "." << prop.minor << "\", \"sms\": " << prop.multiProcessorCount
       << ", \"runtime\": " << rt << ", \"driver\": " << drv << ", \"cublaslt_version\": " << ltVersion << "},\n  \"settings\": {\"reps\": " << reps << ", \"host_groups\": " << hostGroups << ", \"workspace_bytes\": " << ltshapes::kWorkspaceBytes << ", \"pinned_cpu\": " << cpu << "},\n";
    bool anyFail = false;
    std::set<hlt::Key> keys;                        // every distinct key the harness asked the dispatcher for (A3)
    auto section = [&](const std::string& name, const std::string& body) { js << "  \"" << name << "\": " << body << ",\n";
        const std::string tmp = jsonPath + ".tmp"; { std::ofstream out(tmp); out << js.str() << "  \"complete\": false\n}\n"; } std::rename(tmp.c_str(), jsonPath.c_str()); };

    hlt::CublasLtBackend be; if (!be.ok()) { std::fprintf(stderr, "cublasLtCreate failed\n"); return 3; }
    hlt::Dispatcher<hlt::CublasLtBackend> disp(be);
    auto hcall = [&](const hlt::GemmDesc& g, const void* x, const void* w, void* y, cudaStream_t st) {
        const bool first = keys.insert(hlt::make_key(g, hlt::alignments_of(g, x, w, y))).second;
        const double t0 = first ? nowUs() : 0.0;
        const auto status = disp.gemm(g, x, w, y, st);
        if (first) std::printf("first dispatch M=%d N=%d K=%d: %.3f us (plan/workspace/submission; excludes completion)\n", g.M, g.N, g.K, nowUs() - t0);
        return status;
    };

    // ---------------- host data (one fixture: P1 uses all rows, D1 and D2 the first row(s)) ----------------
    using namespace ltshapes;
    std::printf("generating host data ...\n");
    bf16ref::Fixture big = bf16ref::random_fixture(M_PREFILL, N, K, 4242, "registered shapes");
    Device d;
    for (int i = 0; i < kWeightBuffers; ++i) { void* p = nullptr; CK(cudaMalloc(&p, static_cast<size_t>(N) * K * 2)); CK(cudaMemcpy(p, big.w.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice)); d.W.push_back(p); }
    CK(cudaMalloc(&d.x, static_cast<size_t>(M_PREFILL) * K * 2)); CK(cudaMemcpy(d.x, big.x.data(), static_cast<size_t>(M_PREFILL) * K * 2, cudaMemcpyHostToDevice));
    for (int i = 0; i < 2; ++i) CK(cudaMalloc(&d.y[i], static_cast<size_t>(M_PREFILL) * N * 2));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    struct Reg { const char* name; int M; } regs[3] = {{"P1", M_PREFILL}, {"D1", M_DECODE1}, {"D2", M_DECODE16}};
    auto descFor = [&](int M) { hlt::GemmDesc g = hlt::GemmDesc::packed(M, N, K); g.workspace_bytes = kWorkspaceBytes; return g; };
    auto nanFill = [&](void* y, size_t elems) { CK(cudaMemset(y, 0xFF, elems * 2)); };
    auto readY = [&](void* y, size_t elems) { std::vector<uint16_t> o(elems); CK(cudaMemcpy(o.data(), y, elems * 2, cudaMemcpyDeviceToHost)); return o; };

    // ================= correctness (A1, A8) =================
    if (want("correctness")) {
        std::ostringstream rows; rows << "[";
        bool first = true; int served = 0, refused = 0, wrongSilent = 0, failed = 0;
        for (const bf16ref::Fixture& f : bf16ref::all_fixtures()) {
            for (int off = 0; off < 2; ++off) {   // off = 0: 256-byte aligned views; off = 1: every base moved by 2 bytes (a deliberately misaligned view)
                const size_t xb = f.x.size() * 2 + 512, wb = f.w.size() * 2 + 512, yb = static_cast<size_t>(f.M) * f.N * 2 + 512;
                void *dx, *dw, *dy; CK(cudaMalloc(&dx, xb)); CK(cudaMalloc(&dw, wb)); CK(cudaMalloc(&dy, yb));
                char* px = static_cast<char*>(dx) + off * 2; char* pw = static_cast<char*>(dw) + off * 2; char* py = static_cast<char*>(dy) + off * 2;
                CK(cudaMemcpy(px, f.x.data(), f.x.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pw, f.w.data(), f.w.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemset(dy, 0xFF, yb));
                hlt::Status stt = hcall(hlt::GemmDesc::packed(f.M, f.N, f.K), px, pw, py, st);
                CK(cudaStreamSynchronize(st));
                std::vector<uint16_t> out(static_cast<size_t>(f.M) * f.N); CK(cudaMemcpy(out.data(), py, out.size() * 2, cudaMemcpyDeviceToHost));
                bool ok; std::string why;
                if (stt == hlt::Status::OK) {
                    ++served; bf16ref::Reference R = bf16ref::reference(f.M, f.N, f.K, f.x, f.w);
                    bf16ref::CheckResult c = bf16ref::check(f.M, f.N, f.K, out, R, f.exact); ok = c.ok; why = c.first;
                } else {
                    bool untouched = true; for (uint16_t v : out) if (v != 0xFFFFu) untouched = false;
                    ok = hlt::honest_refusal(stt, untouched);
                    if (stt == hlt::Status::UNSUPPORTED) ++refused;
                    if (!untouched) { ++wrongSilent; why = "status was not OK but the output buffer was written"; }
                    else if (stt == hlt::Status::ERROR) why = "backend returned ERROR; this is not an unsupported-shape pass";
                }
                if (!ok) { ++failed; anyFail = true; }
                if (!first) rows << ","; first = false;
                rows << "\n    {\"fixture\": \"" << f.name << "\", \"misaligned\": " << (off ? "true" : "false") << ", \"status\": \"" << (stt == hlt::Status::OK ? "OK" : stt == hlt::Status::UNSUPPORTED ? "UNSUPPORTED" : "ERROR")
                     << "\", \"correct\": " << (ok ? "true" : "false") << ", \"note\": \"" << why << "\"}";
                std::printf("fixture %-34s %s  %-11s %s\n", f.name.c_str(), off ? "misaligned" : "aligned   ", stt == hlt::Status::OK ? "OK" : "UNSUPPORTED", ok ? "PASS" : ("FAIL " + why).c_str());
                CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dy));
            }
        }
        rows << "\n  ]";
        for (const Reg& r : regs) {
            hlt::GemmDesc g = descFor(r.M);
            nanFill(d.y[0], static_cast<size_t>(r.M) * N);
            hlt::Status stt = hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));
            std::string note; bool ok = (stt == hlt::Status::OK);
            if (ok) { std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K); ok = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[0], static_cast<size_t>(r.M) * N), false, note); }
            else note = "dispatcher did not serve the registered shape";
            std::printf("shape %s (M=%d): %s %s\n", r.name, r.M, ok ? "PASS" : "FAIL", note.c_str());
            if (!ok) anyFail = true;
        }
        section("correctness", std::string("{\"fixtures_served\": ") + std::to_string(served) + ", \"fixtures_refused\": " + std::to_string(refused) + ", \"silent_wrong_outputs\": " + std::to_string(wrongSilent) + ", \"failed\": " + std::to_string(failed) + ", \"rows\": " + rows.str() + "}");
    }

    IdentityRanges identityRanges;
    // ================= identity (A2, A3) =================
    std::vector<std::shared_ptr<DirectLt>> directs(3);
    for (int ri = 0; ri < 3; ++ri) { directs[static_cast<size_t>(ri)] = std::make_shared<DirectLt>(); if (!directs[static_cast<size_t>(ri)]->init(regs[ri].M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) { std::fprintf(stderr, "direct plan failed for %s\n", regs[ri].name); return 3; } }
    if (want("identity")) {
        std::ostringstream rows; rows << "[";
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
            nanFill(d.y[0], ye); nanFill(d.y[1], ye);
            identityRanges.begin(std::string("identity/") + r.name + "/hammer");
            hlt::Status hs = hcall(g, d.x, d.W[0], d.y[0], st);
            identityRanges.end();
            identityRanges.begin(std::string("identity/") + r.name + "/direct");
            const int ds = directs[static_cast<size_t>(ri)]->run(d.x, d.W[0], d.y[1], st);
            identityRanges.end();
            CK(cudaStreamSynchronize(st));
            const bool bitwise = (hs == hlt::Status::OK && ds == 0) && readY(d.y[0], ye) == readY(d.y[1], ye);
            auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
            AlgoRecord hrec = plan ? algoRecord(plan->algo, plan->workspaceNeeded) : AlgoRecord{};
            const bool sameAlgo = plan && hrec == directs[static_cast<size_t>(ri)]->rec;
            // kernel sequence of ONE call in each arm, from a stream capture (same count, grids and blocks required)
            auto captureKernels = [&](const std::function<void()>& call) {
                std::vector<std::array<uintptr_t, 9>> ks; cudaGraph_t gr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); call(); CK(cudaStreamEndCapture(st, &gr));
                size_t n = 0; CK(cudaGraphGetNodes(gr, nullptr, &n)); std::vector<cudaGraphNode_t> nodes(n); CK(cudaGraphGetNodes(gr, nodes.data(), &n));
                std::vector<cudaGraphNode_t> ordered;
                while (ordered.size() < nodes.size()) {
                    bool advanced = false;
                    for (cudaGraphNode_t nd : nodes) {
                        if (std::find(ordered.begin(), ordered.end(), nd) != ordered.end()) continue;
                        size_t count = 0; CK(cudaGraphNodeGetDependencies(nd, nullptr, &count));
                        std::vector<cudaGraphNode_t> deps(count); CK(cudaGraphNodeGetDependencies(nd, deps.data(), &count));
                        if (std::all_of(deps.begin(), deps.end(), [&](cudaGraphNode_t dep) { return std::find(ordered.begin(), ordered.end(), dep) != ordered.end(); })) {
                            ordered.push_back(nd); advanced = true;
                        }
                    }
                    if (!advanced) { std::fprintf(stderr, "cannot order captured graph dependencies\n"); std::exit(3); }
                }
                for (cudaGraphNode_t nd : ordered) { cudaGraphNodeType t; CK(cudaGraphNodeGetType(nd, &t)); if (t != cudaGraphNodeTypeKernel) {
                        std::array<uintptr_t, 9> sig{0xFFFFu, static_cast<unsigned>(t), 0, 0, 0, 0, 0, 0, 0};
                        if (t == cudaGraphNodeTypeMemset) {
                            cudaMemsetParams mp{}; CK(cudaGraphMemsetNodeGetParams(nd, &mp));
                            sig = {0xFFFFu, static_cast<unsigned>(t), mp.elementSize, mp.width, mp.height, mp.pitch, mp.value, 0, 0};
                        }
                        ks.push_back(sig); continue;
                    }
                    const CUDA_KERNEL_NODE_PARAMS kp = driverKernelParams(nd); ks.push_back({0u, reinterpret_cast<uintptr_t>(kp.func), kp.gridDimX, kp.gridDimY, kp.gridDimZ, kp.blockDimX, kp.blockDimY, kp.blockDimZ, kp.sharedMemBytes}); }
                CK(cudaGraphDestroy(gr)); return ks; };
            const auto kh = captureKernels([&] { hcall(g, d.x, d.W[0], d.y[0], st); });
            const auto kd = captureKernels([&] { directs[static_cast<size_t>(ri)]->run(d.x, d.W[0], d.y[1], st); });
            const size_t kernelH = std::count_if(kh.begin(), kh.end(), [](const auto& sig) { return sig[0] == 0; });
            const size_t kernelD = std::count_if(kd.begin(), kd.end(), [](const auto& sig) { return sig[0] == 0; });
            const bool sameSeq = kh == kd;
            const bool ok = bitwise && sameAlgo && sameSeq; if (!ok) anyFail = true;
            if (ri) rows << ","; rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"bitwise_equal\": " << (bitwise ? "true" : "false") << ", \"algo_equal\": " << (sameAlgo ? "true" : "false")
                << ", \"kernel_sequence_equal\": " << (sameSeq ? "true" : "false") << ", \"kernels_hammer\": " << kernelH << ", \"kernels_direct\": " << kernelD << ", \"graph_nodes_hammer\": " << kh.size() << ", \"graph_nodes_direct\": " << kd.size()
                << ", \"algo_hammer\": " << recordStr(hrec) << ", \"algo_direct\": " << recordStr(directs[static_cast<size_t>(ri)]->rec) << "}";
            std::printf("identity %s: bitwise %s, algo %s, kernel sequence %s (%zu vs %zu kernel nodes)\n", r.name, bitwise ? "equal" : "DIFFERENT", sameAlgo ? "equal" : "DIFFERENT", sameSeq ? "equal" : "DIFFERENT", kernelH, kernelD);
        }
        rows << "\n  ]";
        const hlt::Stats ss = disp.stats();
        const bool a3 = ss.plans_created == static_cast<long long>(keys.size());
        if (!a3) anyFail = true;
        section("identity", std::string("{\"cublaslt_version\": ") + std::to_string(ltVersion) + ", \"plans_created\": " + std::to_string(ss.plans_created) + ", \"distinct_keys_requested\": " + std::to_string(keys.size()) + ", \"a3_plans_equal_keys\": " + (a3 ? "true" : "false") + ", \"rows\": " + rows.str() + "}");
    }
    if (anyFail) {
        std::printf("\nSTOP RULE: correctness or identity failed; no timing phase runs.\n");
        std::ofstream(jsonPath) << js.str() << "  \"stopped\": true,\n  \"complete\": false\n}\n";
        return 1;
    }

    // Verify algorithm identity in the process that will actually time the calls, not just in a previous process.
    if (want("latency") || want("host") || want("incumbent")) {
        std::ostringstream rows; rows << "[";
        bool equal = true;
        for (int ri = 0; ri < 3; ++ri) {
            auto g = descFor(regs[ri].M);
            const auto status = hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));
            auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
            const auto record = plan ? algoRecord(plan->algo, plan->workspaceNeeded) : AlgoRecord{};
            const bool same = status == hlt::Status::OK && plan && record == directs[static_cast<size_t>(ri)]->rec;
            equal = equal && same;
            if (ri) rows << ",";
            rows << "{\"shape\": \"" << regs[ri].name << "\", \"algo_equal\": " << (same ? "true" : "false")
                 << ", \"algo_hammer\": " << recordStr(record) << ", \"algo_direct\": " << recordStr(directs[static_cast<size_t>(ri)]->rec) << "}";
        }
        rows << "]"; section("timing_identity", rows.str());
        if (!equal) {
            std::ofstream(jsonPath) << js.str() << "  \"stopped\": true, \"complete\": false\n}\n";
            std::fprintf(stderr, "STOP RULE: algorithm identity failed in timing process\n"); return 1;
        }
    }

    // ================= latency (A4) =================
    auto timedCall = [&](const std::function<void()>& call) { const double t0 = nowUs(); call(); CK(cudaStreamSynchronize(st)); return nowUs() - t0; };
    if (want("latency")) {
        std::ostringstream rows; rows << "[";
        bool firstRow = true;
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M);
            for (int w = 0; w < 20; ++w) { hcall(g, d.x, d.W[static_cast<size_t>(w % kWeightBuffers)], d.y[0], st); directs[static_cast<size_t>(ri)]->run(d.x, d.W[static_cast<size_t>(w % kWeightBuffers)], d.y[1], st); }
            CK(cudaStreamSynchronize(st));
            const long long createdBefore = disp.stats().plans_created;
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> th, td;
                for (int rep = 0; rep < reps; ++rep) {
                    void* w0 = d.W[static_cast<size_t>((2 * rep) % kWeightBuffers)]; void* w1 = d.W[static_cast<size_t>((2 * rep + 1) % kWeightBuffers)];
                    auto H = [&](void* w) { return timedCall([&] { if (disp.gemm(g, d.x, w, d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "timed dispatcher call failed\n"); std::exit(3); } }); };
                    auto D = [&](void* w) { return timedCall([&] { directs[static_cast<size_t>(ri)]->run(d.x, w, d.y[1], st); }); };
                    // ABBA with both arms seeing the same weight-buffer sequence (w0 then w1)
                    td.push_back(D(w0)); th.push_back(H(w0)); th.push_back(H(w1)); td.push_back(D(w1));
                }
                const double mh = median(th), md = median(td);
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"batch\": " << batch << ", \"mode\": \"warm\", \"hammer_median_us\": " << jnum(mh) << ", \"direct_median_us\": " << jnum(md) << ", \"ratio\": " << jnum(mh / md)
                     << ", \"hammer_p10_us\": " << jnum(pct(th, 0.1)) << ", \"hammer_p90_us\": " << jnum(pct(th, 0.9)) << ", \"direct_p10_us\": " << jnum(pct(td, 0.1)) << ", \"direct_p90_us\": " << jnum(pct(td, 0.9)) << ", \"samples_per_arm\": " << th.size() << "}";
                std::printf("latency %s batch %d: hammer %.2f us, direct %.2f us, ratio %.4f\n", r.name, batch, mh, md, mh / md);
            }
            if (disp.stats().plans_created != createdBefore) { anyFail = true; std::printf("A3 VIOLATION: a plan was created inside a timed region for %s\n", r.name); }
        }
        rows << "\n  ]";
        section("latency", rows.str());
    }

    // ================= host dispatch overhead (A5) =================
    if (want("host")) {
        std::ostringstream rows; rows << "[";
        bool firstRow = true;
        DirectLt second; hlt::GemmDesc g1 = descFor(M_DECODE1);
        if (!second.init(M_DECODE1, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) { std::fprintf(stderr, "second direct plan failed\n"); return 3; }
        // calibrate the spin so that "spin(ns)" costs ns of wall time including the clock reads
        auto spinNs = [](double ns) { const double t0 = nowUs() * 1000.0; while (nowUs() * 1000.0 - t0 < ns) {} };
        struct Arm { const char* name; std::function<void(int)> call; };
        for (int ri = 1; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const DirectLt& dl = *directs[static_cast<size_t>(ri)];
            if (hcall(g, d.x, d.W[0], d.y[0], st) != hlt::Status::OK) return 3;
            const long long plansBeforeHost = disp.stats().plans_created;
            DirectLt dl2; dl2.init(r.M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes);
            auto callDirect = [&](int i) { dl.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callDirect2 = [&](int i) { dl2.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callHammer = [&](int i) { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "host dispatcher call failed\n"); std::exit(3); } };
            auto callHammerSpin = [&](double ns) { return [&, ns](int i) { callHammer(i); spinNs(ns); }; };
            struct Cmp { const char* label; std::function<void(int)> B; };
            std::vector<Cmp> cmps = {{"hammer_vs_direct", callHammer}, {"null_direct2_vs_direct", callDirect2}, {"positive_hammer_plus_500ns", callHammerSpin(500.0)}, {"positive_hammer_plus_1000ns", callHammerSpin(1000.0)}};
            for (int i = 0; i < 2000; ++i) { callDirect(i); callHammer(i); } CK(cudaStreamSynchronize(st));   // warm-up
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> med(cmps.size(), NAN); std::vector<CI> ci(cmps.size()); std::vector<int> voided(cmps.size(), 0), used(cmps.size(), 0);
                for (size_t c = 0; c < cmps.size(); ++c) {
                    std::vector<double> diffs;
                    for (int grp = 0; grp < hostGroups; ++grp) {
                        // one group = 64 enqueues of one arm; returns the mean host time per call (us) and whether the group saw launch-queue backpressure
                        auto group = [&](const std::function<void(int)>& call, bool& bp) {
                            double t[65]; t[0] = nowUs(); for (int i = 0; i < 64; ++i) { call(i); t[i + 1] = nowUs(); }
                            double head = 0, tail = 0; for (int i = 0; i < 16; ++i) { head += t[i + 1] - t[i]; tail += t[64 - i] - t[63 - i]; }
                            bp = tail > 1.2 * head; const double mean = (t[64] - t[0]) / 64.0; CK(cudaStreamSynchronize(st)); return mean; };
                        bool b1, b2, b3, b4;
                        const double a1 = group(callDirect, b1), x1 = group(cmps[c].B, b2), x2 = group(cmps[c].B, b3), a2 = group(callDirect, b4);   // ABBA
                        if (b1 || b2 || b3 || b4) { ++voided[c]; continue; }
                        diffs.push_back((x1 + x2) / 2.0 - (a1 + a2) / 2.0); ++used[c];
                    }
                    ci[c] = bootstrapMedian(diffs); med[c] = ci[c].med;
                }
                // validity of the method, then the verdict inputs
                const bool nullOk = ci[1].lo <= 0.0 && ci[1].hi >= 0.0;
                const bool pos05 = std::fabs((med[2] - med[0]) - 0.5) <= 0.15, pos10 = std::fabs((med[3] - med[0]) - 1.0) <= 0.15;
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"method_valid\": " << ((nullOk && pos05 && pos10) ? "true" : "false") << ", \"null_interval_contains_zero\": " << (nullOk ? "true" : "false")
                     << ", \"positive_0.5us_recovered\": " << (pos05 ? "true" : "false") << ", \"positive_1.0us_recovered\": " << (pos10 ? "true" : "false") << ", \"comparisons\": [";
                for (size_t c = 0; c < cmps.size(); ++c)
                    rows << (c ? ", " : "") << "{\"label\": \"" << cmps[c].label << "\", \"median_diff_us\": " << jnum(ci[c].med) << ", \"ci95_lo_us\": " << jnum(ci[c].lo) << ", \"ci95_hi_us\": " << jnum(ci[c].hi) << ", \"groups_used\": " << used[c] << ", \"groups_void\": " << voided[c] << "}";
                rows << "]}";
                std::printf("host %s batch %d: hammer-direct median %.3f us [%.3f, %.3f]; null [%.3f, %.3f]; controls %s/%s; void groups %d\n", r.name, batch, ci[0].med, ci[0].lo, ci[0].hi, ci[1].lo, ci[1].hi, pos05 ? "0.5ok" : "0.5MISS", pos10 ? "1.0ok" : "1.0MISS", voided[0]);
            }
            if (disp.stats().plans_created != plansBeforeHost) { anyFail = true; std::fprintf(stderr, "A3 VIOLATION: plan creation in host timing\n"); }
            dl2.destroy();
        }
        second.destroy();
        rows << "\n  ]";
        section("host", rows.str());
    }

    // ================= incumbent (A6) =================
    if (want("incumbent")) {
        std::ostringstream rows; rows << "[";
        std::vector<float*> W32;   // pre-cast, pre-transposed FP32 weights [K,N]: cast once, OUTSIDE the timed region, reported as 2x weight memory
        for (int i = 0; i < kWeightBuffers; ++i) { float* p; CK(cudaMalloc(&p, static_cast<size_t>(N) * K * 4)); k_transpose_bf16_to_f32<<<prop.multiProcessorCount * 8, 256>>>(static_cast<const uint16_t*>(d.W[static_cast<size_t>(i)]), p, N, K); W32.push_back(p); }
        float *x32, *y32, *bias0; CK(cudaMalloc(&x32, static_cast<size_t>(M_PREFILL) * K * 4)); CK(cudaMalloc(&y32, static_cast<size_t>(M_PREFILL) * N * 4)); CK(cudaMalloc(&bias0, static_cast<size_t>(N) * 4)); CK(cudaMemset(bias0, 0, static_cast<size_t>(N) * 4));
        CK(cudaDeviceSynchronize());
        bool firstRow = true;
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M);
            auto inc = [&](void* w, int widx) { k_bf16_to_f32<<<prop.multiProcessorCount * 8, 256, 0, st>>>(static_cast<const uint16_t*>(d.x), x32, static_cast<long long>(r.M) * K); (void)w;
                hammer_gemm_v2_t128x128_launch(x32, W32[static_cast<size_t>(widx)], bias0, y32, r.M, N, K, st);
                k_f32_to_bf16_rne<<<prop.multiProcessorCount * 8, 256, 0, st>>>(y32, static_cast<uint16_t*>(d.y[1]), static_cast<long long>(r.M) * N); };
            nanFill(d.y[1], static_cast<size_t>(r.M) * N); inc(nullptr, 0); CK(cudaStreamSynchronize(st));
            std::string note; std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K);
            const bool ok = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[1], static_cast<size_t>(r.M) * N), true, note);   // relu(reference): see the note at the top of this section
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> th, ti;
                for (int rep = 0; rep < std::max(20, reps / 4); ++rep) {
                    const int s0 = (2 * rep) % kWeightBuffers, s1 = (2 * rep + 1) % kWeightBuffers;
                    ti.push_back(timedCall([&] { inc(nullptr, s0); })); th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s0)], d.y[0], st) != hlt::Status::OK) std::exit(3); }));
                    th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s1)], d.y[0], st) != hlt::Status::OK) std::exit(3); })); ti.push_back(timedCall([&] { inc(nullptr, s1); }));
                }
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"hammer_median_us\": " << jnum(median(th)) << ", \"hammer_p10_us\": " << jnum(pct(th, 0.1)) << ", \"hammer_p90_us\": " << jnum(pct(th, 0.9))
                     << ", \"incumbent_median_us\": " << jnum(median(ti)) << ", \"incumbent_p10_us\": " << jnum(pct(ti, 0.1)) << ", \"incumbent_p90_us\": " << jnum(pct(ti, 0.9)) << ", \"incumbent_correct_vs_relu_reference\": " << (ok ? "true" : "false") << ", \"incumbent_note\": \"" << note << "\"}";
                std::printf("incumbent %s batch %d: hammer_lt %.2f us, incumbent %.2f us\n", r.name, batch, median(th), median(ti));
            }
        }
        rows << "\n  ]";
        for (float* p : W32) cudaFree(p); cudaFree(x32); cudaFree(y32); cudaFree(bias0);
        section("incumbent", std::string("{\"weight_memory_note\": \"FP32 weights are 2x the BF16 bytes\", \"rows\": ") + rows.str() + "}");
    }

    // ================= capture and stream safety (A7) =================
    if (want("capture")) {
        const Reg& r = regs[1]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
        nanFill(d.y[0], ye); hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));   // plan and workspace exist BEFORE capture
        const std::vector<uint16_t> eager = readY(d.y[0], ye);
        const long long before = disp.stats().plans_created;
        cudaGraph_t gr; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 200; ++i) hcall(g, d.x, d.W[0], d.y[0], st);
        CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0)); nanFill(d.y[0], ye);
        CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
        const bool graphEq = readY(d.y[0], ye) == eager, noCreate = disp.stats().plans_created == before;
        // two streams, one plan, concurrent; compared with the serial result
        cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2)); nanFill(d.y[0], ye); nanFill(d.y[1], ye);
        for (int i = 0; i < 50; ++i) { hcall(g, d.x, d.W[0], d.y[0], s1); hcall(g, d.x, d.W[1], d.y[1], s2); }
        CK(cudaDeviceSynchronize());
        const bool twoStreams = readY(d.y[0], ye) == eager && readY(d.y[1], ye) == eager;   // weights are identical copies, so both outputs must equal the eager result
        if (!(graphEq && noCreate && twoStreams)) anyFail = true;
        section("capture", std::string("{\"graph_replay_bitwise_equal_to_eager\": ") + (graphEq ? "true" : "false") + ", \"plans_created_during_capture\": " + std::to_string(disp.stats().plans_created - before) + ", \"two_streams_bitwise_equal_to_serial\": " + (twoStreams ? "true" : "false") + "}");
        std::printf("capture: graph %s, no plan created %s, two streams %s\n", graphEq ? "bitwise equal" : "DIFFERENT", noCreate ? "yes" : "NO", twoStreams ? "bitwise equal" : "DIFFERENT");
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }

    const hlt::Stats fs = disp.stats();
    js << "  \"final_stats\": {\"plans_created\": " << fs.plans_created << ", \"plan_hits\": " << fs.plan_hits << ", \"workspaces_created\": " << fs.workspaces_created << ", \"unsupported\": " << fs.unsupported << ", \"distinct_keys_requested\": " << keys.size() << "},\n  \"complete\": true\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\nwrote %s (%s)\n", jsonPath.c_str(), anyFail ? "WITH FAILURES" : "no failures");
    CK(cudaStreamSynchronize(st));
    for (void* p : d.W) cudaFree(p);
    cudaFree(d.x); cudaFree(d.y[0]); cudaFree(d.y[1]); cudaStreamDestroy(st);
    return anyFail ? 1 : 0;
}
```
<!-- listing:125_bench_lt_projection.cu:end -->
