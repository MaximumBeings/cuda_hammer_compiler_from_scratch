# Chapter 42: One Projection, Two Regimes, One Dtype: The BF16 Stage-0 Plan (Execution Record Available)

<!-- hammer:figure:opener-42:start -->
<figure class="chapter-figure" markdown="1">

[![One Projection, Two Regimes, One Dtype: The BF16 Stage-0 Plan (Execution Record Available)](../images/openers/42.svg?v=4f0fd4d2f645)](../images/openers/42.svg?v=4f0fd4d2f645)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-42:end -->

Chapter 41 ended with a sentence the H100 had earned: the generated FP32 SGEMM reaches 83 to 85 percent of the library's FP32 kernel at the two large squares and about 57 percent at 1024, while the library's TF32 path is roughly eight to nine times faster still. Two lessons follow. First, the next large step toward "approach the best library" is not a better FP32 SIMT kernel, because the strict-FP32 library kernels inspected in our earlier run also used SIMT arithmetic. Second, the model projection selected for this experiment uses BF16, so the first honest question is not how fast our kernel is but **what the compiler costs on top of the best library call, and what it replaces**.

This chapter plans that experiment, builds everything that can be built and tested without a GPU, and registers revised criteria **before the next measurement**. This revision follows the original H100 run; it does not change the verdicts of that run. Every label below is one of *measured* (a program printed it and the log is committed), *derived* (arithmetic from stated inputs), *hypothesis* (stated so that a run can refute it) or *proposed* (a rule or threshold chosen now, frozen before the run).

!!! info "H100 execution recorded — projection verdict tables pending"
    The H100 execution record is now available, including the original failed harness attempt, its correction, correctness and identity checks, caller-visible timing, failed host-method controls, shape-aware tile comparisons and explicit remaining gaps. See the [verified execution report](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3). The original run used the original criteria. The revised null-control equivalence margin and numerical rulings below apply only to a fresh run; the original A5 verdict remains UNDECIDED. The third follow-up record contains the registered rematerialization ratios and descriptive rematerialization tables; the fourth adds descriptive projection timings with no registered threshold or new verdict. The earlier projection rulings remain as recorded. A dedicated scoped projection collector is still required. The frozen-core fusion defect remains; a structural guard now rejects self-use before entering that unsafe path. The rematerialization GPU timing arms were unimplemented when that record was written; a [third follow-up record](#third-follow-up-record-the-rematerialization-gpu-test) now reports them. A later [follow-up record](#follow-up-record-december-12-2026) repeats the timing five times and corrects one statement about workspace use. A [second follow-up record](#second-follow-up-record-the-p1-workspace-race-test) runs the workspace-race test that the first one left open, the third reports the rematerialization help, tie and lose test, and the [fourth](#fourth-follow-up-record-first-call-timing-cache-views-and-pytorch-context) reports a descriptive session (first-call timing, two cache views and PyTorch context) that ran before the third.
    <!-- RESULTS-PENDING: projection display collector -->

The [revised-protocol record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/posthoc3-review2-2026-11-29) distinguishes supplied CPU evidence, integration checks and the [completed guard-corrected H100 experiment](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3-capturefix). The revised exact registered-shape checks, identity checks and memory checker passed. The post-hoc revised A5 passes; the original registered A5 remains UNDECIDED; A4 and A6 remain UNDECIDED because of clock drift or insufficient clock samples. Workspace-race safety remains unexercised with the selected zero-workspace algorithm. The original H100 run passed its original checks; it did not test the stronger registered-shape rounding checks added here. Its two-stream algorithm used zero workspace, so that run did not exercise workspace-race safety.

### A5 history: original result and post-hoc revision

**The originally registered A5 was not established: its recorded verdict remains UNDECIDED.** Verbatim excerpt from the [original archived criterion record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/94c79bb/validation/part8/results/h100-posthoc3/criteria-results.json):

```json
"A5": "UNDECIDED"
```

The original null-control rule required its interval to contain zero. Every original null interval excluded zero, so that method could not establish A5. Those logs and that verdict remain unedited. The original protocol was frozen at `8390139`; a standalone mechanical evaluator was added later, so the original verdict must not be described as output from a standalone evaluator frozen before that first run.

**What changed after those data existed:** the revised null control accepts an interval containing zero **or lying wholly within plus or minus one tenth of a microsecond**. Positive controls changed from point-estimate recovery to requiring their whole difference intervals to lie within fifteen hundredths of a microsecond of the injected delay. The one-microsecond overhead limit was unchanged. The equivalence margin was introduced because two independent direct plans could show a small nonzero difference even with narrow intervals; choosing that margin after seeing the earlier data makes it a **post-hoc protocol revision**, not validation of the original method.

The revised criteria and evaluator were committed at `196e87e` before fresh revised GPU runs. The final guard-corrected run at `82f6588` passes **only this post-hoc revised A5**, not the originally registered A5. Its [raw timing JSON](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/94c79bb/validation/part8/results/h100-posthoc3-capturefix/evidence/results_lt_b.json) and [unedited evaluator table](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/94c79bb/validation/part8/results/h100-posthoc3-capturefix/evidence/lt-verdicts.md) are separate from the original record. The intervening run with the capture-phase omission is also preserved and explicitly qualified.

**Still open as of that revised-protocol record:** design rule 3 has no GPU workspace-race evidence because the selected algorithm used zero workspace; the rematerialization help/tie/lose GPU arms, controlled first-call timing and controlled cold-L2 view remain unimplemented. First-dispatch diagnostic logging is not a controlled first-call measurement. The frozen-core self-use defect is guarded, not repaired. A4/A6 remain UNDECIDED under the unchanged clock rule; qualifying them needs a stable-clock rerun with adequate sampling windows, not a weaker rule. *Later records supersede this implementation-status snapshot: the first updates A6, the second exercises P1 workspace-race safety, the third reports rematerialization, and the [fourth](#fourth-follow-up-record-first-call-timing-cache-views-and-pytorch-context) reports controlled first-call and cache-view timing. A4 remains open.*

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

The real backend is a **single-GPU backend**: construct and use the dispatcher with that GPU current, keep it current through workspace destruction, and pass explicit streams from that device. The device field in a key does not make this a multi-device dispatcher. Cross-device use is outside this chapter's contract.

Stage 0 adds no IR. It is a runtime dispatch layer that a later lowering pass could emit calls to. Dtype on tensors, a `MatMul` node and layout rules are stage 1, gated on the criteria of Section 42.5.

`120_lt_gemm_core.hpp` holds everything that does not need CUDA: the descriptor, the true-alignment function, the plan key, the cache and the dispatcher template. A backend supplies six operations (create a plan, run it, allocate and free a workspace, say whether a stream is being captured). `121_lt_gemm_cublaslt.cuh` is the real one; `123_lt_stub.hpp` is a CPU stand-in that counts every creation, records every call, and **executes the column-major call it receives**, bounds-checking every access against the extent the descriptor promises, so that a wrong mapping produces a wrong `y` or an `ERROR` status on the CPU, never a crash.

**The layout rule.** Hammer is row-major and cuBLASLt is column-major. A row-major `[N,K]` weight *is* a column-major `[K,N]` matrix with leading dimension `K`, so `y[M,N] = x[M,K] W[N,K]^T` becomes `cublasLtMatmul(transa = T, transb = N, m = N, n = M, k = K, A = W, B = x, D = y)`. `ltArgs()` is the only place that mapping is *written*, and it is a pure function, so a CPU test can check every field. **What the CPU proves and what it does not.** The stub executes the roles and strides it is handed, so the CPU tests prove the mapping against the stub. The real backend reads the same `LtArgs` to choose its operand pointers and to build its layouts, but nothing on a CPU can prove that wiring; an earlier version ignored the roles and hard-coded the operands, which made the operand-swap mutation meaningless for the real backend. Only the GPU correctness phase (A1) tests `121`. This is the classic silent-transpose trap.

**Design rules, each of which has a test (Section 42.4):**

1. *Same algorithm, same workspace.* The direct baseline and the dispatcher set the same preference attributes: a 32 MiB workspace allowance, the true alignment of all four operands, and a reduction-scheme mask of NONE and COMPUTE_TYPE. The mask excludes INPLACE, which the header documents as reducing in the output buffer *and output data type*: BF16 partial sums would void the one-rounding error model below. The mask excludes OUTPUT_TYPE too, which also reduces in BF16. The harness logs the algorithm record (ID, tile, stages, split-K, reduction scheme, swizzle, custom option, **inner shape and cluster shape**, which are what tell Hopper kernels apart) and the workspace actually required, for both arms, and compares the **whole algorithm struct byte for byte**; the named fields are for the reader. **A run where the two differ is void.**
2. *One immutable plan per key.* The key holds the device, the shape, the three leading dimensions, the workspace allowance and the **true alignment** of each operand: the largest power of two up to 256 that divides both the address and the row stride in bytes, because the alignment changes which algorithms are valid. A repeated call never creates another plan, and "no algorithm for this key" is cached as an answer too. **Only a definitive answer is cached**: a failed API call or a failed workspace allocation returns `ERROR` and is retried on the next call, so a transient failure can never become a permanent "unsupported".
3. *The workspace belongs to the pair (plan, stream).* A stream-independent key with a plan-owned workspace would let two streams, or a graph and an eager call, race on a split-K workspace.
4. *Unsupported shapes never produce wrong output.* Which BF16 shapes the library serves is **tested, not assumed**. Where the heuristic returns nothing, the dispatcher takes a caller-supplied fallback or returns an explicit `UNSUPPORTED` status; it never returns a result that was not computed.
5. *Capture-safe, as an enforced refusal plus a caller obligation.* While a stream is being captured the dispatcher **refuses** to create a plan or a workspace (it returns `ERROR` and counts a capture refusal), because both would call the heuristic or `cudaMalloc` inside a capture. The caller must warm every (key, stream) it will capture **before any capture starts anywhere in the process**: in global capture mode an eager `cudaMalloc` on any thread is itself unsafe while another thread is capturing, and the dispatcher cannot prevent that. The harness warms eagerly and reports creations and refusals during capture. A captured graph keeps raw workspace pointers, so it must be destroyed before the dispatcher is.
6. *Thread-safe.* Plans are read-only after creation and the map is guarded.

## 42.3 The BF16 Reference, the Tolerance and Why the Checker Is Tested

`122_bf16_reference.hpp` contains the BF16 conversions, an 80-bit reference that accumulates `y = x W^T` and `S = sum |x_k w_k|` exactly enough, the checker, thirteen fixtures, and an exact small-integer check that works at any shape.

**Tolerance [proposed, frozen].** An output element passes iff `|out - ref| <= ulp_bf16(ref) + gamma_K * S`, with `gamma_K = K u / (1 - K u)` and **`u = 2^-23`**. The looser constant is deliberate: published studies of NVIDIA tensor-core accumulation report truncating rather than round-to-nearest adds, and `2^-24` would assume the latter. Nothing here has been measured, so choosing the looser constant now is not a loosening later. The first term is an envelope for the output rounding, so this tolerance alone **cannot catch truncation or half-away rounding**. That is the job of the exact-sum fixtures, whose data are chosen so the FP32 sum is exact and which require **bit equality** with round-to-nearest-even of the exact sum. That cuBLASLt rounds BF16 stores to nearest-even is a *hypothesis*.

**The tolerance is not the evidence at the registered K.** At K = 4096 the allowance is several BF16 steps wide on random data, wide enough to accept truncated stores and BF16 partial sums; `124_lt_self_test.cc` records the first of these as a test that *passes* (a recorded limit), and the two tolerance-pinning tests below hold at K = 264 only. The evidence at the registered shapes is therefore an **exact check on small-integer data** (`exact_sampled_check`): operands drawn from 0 to 3 make every FP32 partial sum an integer below two to the 24, so the result is exact in any summation order, and the expected output is the nearest-even BF16 of that integer, bit for bit. Most sums at K = 4096 are not representable in BF16, so a truncating store, a half-away store, an FP16 store, split-K with BF16 partial sums, BF16 accumulation and a dropped part of K all change bits. The sampled set always contains whole rows, hence hundreds of exact ties, and the result counts them, so "no tie was exercised" is visible. The harness runs this check **through the same plan key as the timed call** (same shape, strides and alignments), because a 4x8x16 fixture may be served by a different kernel than the registered shapes.

**Revised numerical rulings, frozen before the revised GPU run.** (1) The sign of a zero result is not judged. (2) A result whose reference magnitude is below the smallest normal BF16 may be returned as zero (flush to zero); it is **counted**, so a library that flushes is reported rather than hidden. (3) The rounding envelope is `ulp(ref)`, not `ulp(|ref| + gamma_K S)`, so a correct output near heavy cancellation could in principle be rejected; that errs toward rejecting, can never hide a defect, and is investigated rather than fixed by loosening the harness.

**The tie fixtures.** BF16 has seven explicit mantissa bits, so near 1 the spacing is `2^-7`. The sum `1 + 3 x 2^-8` is a tie between `1 + 2^-7` (odd mantissa) and `1 + 2^-6` (even): nearest-even gives `1 + 2^-6`, truncation gives `1 + 2^-7`, and **round-half-away also gives `1 + 2^-6`**. The sum `1 + 2^-8` separates the other pair: nearest-even and truncation give 1, half-away gives `1 + 2^-7`. Both ties of both signs are in the fixture, zero-padded to K = 16 and N = 8, and results of magnitude near `1e5` are included, where an FP16 conversion would overflow. **A refused or errored fixture is never a pass.** The harness dispatcher has no fallback, so a refusal is visible: an `ERROR` status fails A1; an aligned tie fixture that the library refuses leaves the rounding hypothesis **UNDECIDED**, and so does a run whose registered shapes exercised no tie that separates half-away from nearest-even. The cancellation fixture uses integer middle terms around plus and minus two to the 20, so it is exact in any order and can fail (its earlier random version had an allowance near one thousand and accepted an all-zero output).

**Tests of the tester.** A checker that cannot fail proves nothing, so `124_lt_self_test.cc` runs it against a correct naive GEMM, which must pass all thirteen fixtures, and against eight deliberately wrong ones, **each of which must be rejected**: truncation instead of nearest-even; round-half-away; FP16 rounding instead of BF16; `W` read as `[K,N]`; the last K term dropped; a wrong leading dimension for `W`; row 0 never written; accumulation in BF16 instead of FP32. All eight are rejected [measured: `lt-self-test.txt`]. Two further tests pin the tolerance from both sides **at K = 264 only**: an element three BF16 steps off must be rejected, and a different FP32 summation order, K reversed, must be accepted. At K = 4096 the six wrong implementations listed above are each rejected by the exact check, and the three rulings have their own tests.

## 42.4 What the CPU Stage Established

*Supplied CPU-stage evidence* (logs under `validation/part8/posthoc3-review2-2026-11-29/supplied/`; merged integration checks are recorded separately):

- `lt-self-test.txt`: **76 checks, 0 failed.** They cover the hand-computed BF16 facts, the mapping, true alignment, the eight checker mutants, the dispatcher driven end to end through the executing stub on every fixture, padded leading dimensions (the padding of `y` must stay untouched), plan creation counts, the key distinguishing leading dimension, each of the four alignments and the workspace allowance, a cached `UNSUPPORTED`, per-stream workspaces, workspace size equal to the allowance, destruction freeing every workspace, four threads racing on the first call of one key (create is held open so that, without the lock, every thread would create its own plan), the exact K = 4096 check with six wrong implementations, the three rulings, and failure handling: a failed workspace allocation and an API error are not cached, and nothing is created while a stream is being captured.
- The dispatcher, mapping, checker and failure-handling mutations added to `118_mutation_suite.py` (swapped transpose flags, swapped m and n, swapped operand roles, each leading dimension ignoring its padded stride, the key dropping alignments, leading dimensions or the workspace allowance, no caching, a missing algorithm not cached, one workspace shared by every stream, half-size workspaces, a wrong size passed to the library, a fallback never taken, workspaces never freed, the cache lock removed, alignment ignoring the row stride, four checker and reference defects, a failed allocation cached, an API error cached as unsupported, a plan or a workspace created under capture, an exact check that never compares, a flush ruling that accepts any zero): **29 of 29 caught** (the original 23 plus six added in the review round). The first run of the original group caught 20 of 23; the three it missed each exposed a gap in the tests, and each is closed. A leading-dimension test that changed the stride also changed the alignment and so hid the missing key field; the thread-safety mutation was invisible until the stub's `create()` could be held open; and a checker whose tolerance had been made enormous passed because no test pinned the tolerance from above. In the review round two mapping mutants were being counted through a crash of the stub rather than through an assertion; the stub now bounds-checks, and the suite reports how many mutations were caught **only** by a crash or a timeout: two of the 83, both of them older shim mutations of the reversed diamond kernel's index (`remat_rev` and `hand_rev`, vector path) that abort the shim; none of the dispatcher, mapping, checker or generator mutations is caught that way.
- The **whole** mutation suite, rerun at the end on the final code: **83 mutations, 83 caught, 0 missed** (the earlier 41 plus 42 new: 29 dispatcher, mapping, checker and failure-handling, 8 rematerialization rule, traffic counter and self-use guard, 5 for the new tile) [measured: `mutation-test.txt`]. The suite now also runs the **unmutated** generator under its own settings first (it must exit 0 with every held-out check passed), and a generator mutation counts as caught only if the generator's own checks print a `FAIL` line, so a crash or a hang no longer counts. On a two-core machine it takes about an hour, because each mutation recompiles and runs a thread-accurate shim.
- No mutation can reach `121_lt_gemm_cublaslt.cuh` or `125_bench_lt_projection.cu`: they do not run on a CPU. Their only CPU-side evidence is that they compile for `sm_90`, and CPU reading of the operand mapping does not prove GPU behavior. The later H100 execution record supplies that separate device evidence.
- `nvcc` 12.0 compiles `121_lt_gemm_cublaslt.cuh` and `125_bench_lt_projection.cu` for `sm_90` against the real `cublasLt.h` (`nvcc-compile.txt`). No GPU was used, so nothing about library behaviour is claimed.

The merged integration checker passes **84 CPU checks** and the final integration suite catches **86 of 86 mutations**, with one crash/timeout-only catch disclosed. Those integration logs are separate from the supplied 76-check and 83-mutation CPU evidence above.

*Not established by the CPU stage:* library algorithm choice, supported alignments, store behavior, timing or overhead. The subsequent execution report records what the GPU checks established and which acceptance criteria remain unresolved. Timed phases require an explicit permitted `--cpu`; failed affinity setup is an error.

## 42.5 Revised Acceptance Criteria [frozen before the revised GPU run]

None of these is a result. A criterion that is not met is reported as not met.

| id | criterion | applies to |
|---|---|---|
| A1 | **Correctness.** Every served fixture passes full-output comparison against the reference under the stated tolerance, exact fixtures bit-exact, NaN canaries overwritten. An `ERROR` status fails; a refusal leaves the canary intact and is reported, and at least one aligned fixture must be served. At each registered shape **both** the bit-exact check on small-integer data (through the same plan key as the timed call) and the tolerance check on random data must pass. The rounding hypothesis is reported as TESTED_PASS, TESTED_FAIL or UNDECIDED (UNDECIDED if the aligned tie fixture was refused or no registered shape exercised a tie that separates half-away from nearest-even); UNDECIDED is not a pass of the hypothesis | all fixtures; P1, D1, D2 sampled at 512 random elements plus full rows 0 and M-1 |
| A2 | **Same work.** `hammer_lt` output is **bitwise identical** to `direct_lt`; the whole algorithm struct is byte-identical (the readable record adds inner and cluster shape) and the library version is equal; a graph capture of each arm succeeds, is not empty, and shows the same kernel sequence (kernel function, grids, blocks, shared memory); neither output may still hold the NaN canary; `nsys` shows the same per-call kernel names (checked by hand). **Every process that times anything runs this first, in that process.** | P1, D1, D2 |
| A3 | **No repeated plan creation.** The number of plans created equals the number of distinct keys requested, with zero dispatcher errors; zero plan creations inside timed regions and zero plan or workspace creations inside graph capture | whole run |
| A4 | **Prefill overhead.** In latency mode (steady clock from the call to the return of the stream synchronisation, paired ABBA, weights rotated over eight buffers), the ratio of medians `hammer_lt / direct_lt` is at most 1.05 in each of the three interleaved batches. This is a **gross-error gate**: with the same kernel on the same stream it can catch re-planning, synchronisation and extra launches, not a small extra copy. A ratio below 0.97 gives the verdict AUDIT_REQUIRED: it is neither a pass nor a fail until an identity audit shows the two arms did the same work | P1 |
| A5 | **Post-hoc revised decode dispatch overhead.** The 95 percent bootstrap interval of the median paired difference `host(hammer_lt) - host(direct_lt)` has an upper bound below one microsecond in all three batches, with the null and positive controls valid and at most a quarter of a batch's groups void. FAIL if some interval lies wholly above one microsecond; UNDECIDED if the controls fail, too many groups are void, or an interval straddles one microsecond | D1, D2 |
| A6 | **Replacement check, not a compiler result.** `hammer_lt` is faster than the FP32 incumbent with non-overlapping p10 to p90 ranges in each regime, casts included, and the incumbent's error is reported (with the number of sampled elements that carry information under its ReLU). Its outcome follows from the library choice (tensor cores against FFMA, and half the weight bytes at decode) | P1, D1, D2 |
| A7 | **Capture and stream safety.** Every (key, stream) is warmed eagerly first; every captured call returns `OK`; a graph of 200 captured calls replays bitwise identically to eager with zero plans, zero workspaces and zero capture refusals created during capture; two streams sharing one plan produce outputs bitwise equal to the serial result. If the chosen algorithm needs no workspace the two-stream part cannot race and is **reported as not exercised**, not as evidence for design rule 3 | D1 |
| A8 | **Honest boundary.** Shapes the heuristic does not serve take the fallback or return `UNSUPPORTED`, with zero API errors or silent wrong outputs, on the GPU as well as the CPU | fixtures |

**If A1, A2, A3 or A7 fails, A4 to A6 are void.** If A4 or A5 fail, the report says by how much and where the time went, using the host-timing groups and not counters.

**The evaluator is frozen with the criteria.** The verdicts for A1 to A8 are computed by `lt_evaluate` in `117_collect_results.py`, written and self-tested on synthetic rows (thirty supplied verdict checks plus four integration regressions for missing shape evidence and an incorrect incumbent, including every FAIL, UNDECIDED, VOID and AUDIT_REQUIRED branch) **before the revised GPU run**. These are post-hoc revisions relative to the original run, especially the plus or minus one tenth of a microsecond null-equivalence margin; the original A5 remains UNDECIDED and is not reclassified. Timing batches are voided, and the criterion is UNDECIDED, if the SM clock log (`clocks.csv`, taken with `TZ=UTC`) is missing for a batch or varies by more than five percent inside the batch's window. **Registered rulings:** a sign of zero is not judged; a flush of subnormal-magnitude results is accepted and counted (Section 42.3).

**The constructed FP32 comparison route, and one limitation.** This experiment constructs an incumbent-style route: cast `x` to FP32, run SGEMM v2 against pre-cast FP32 weights (cast once, outside the timed region, reported as twice the weight memory), cast the result to BF16, with every cast and extra kernel inside the timed region. The generated SGEMM kernel always applies its fused epilogue `relu(A*B + bias)`. The harness passes a zero bias, so the incumbent computes `relu(y)` and is checked against `relu(reference)`. Its **timing** is the point of A6; its error is reported, not compared with `y`.

## 42.6 Measurement Design

**What is timed.** Caller-visible latency, from the call into the Hammer entry point to the output being ready, including any cast, extra kernel launch and host dispatch.

**Weights rotated, not cache-flushed.** The primary mode rotates over eight distinct weight buffers, so each call finds its activations hot and its weights cold, which resembles a layer loop. Because ABBA runs each weight buffer once per arm in immediate succession, a small residual L2 benefit to the second arm of a pair is possible; the order is symmetric (each arm is first once and second once per repetition), and the claim is "mostly cold", not "controlled cold". Both arms walk the **same buffer-index sequence**: in each repetition the order is `direct(w0), hammer(w0), hammer(w1), direct(w1)`, ABBA. A cold view (L2 flush before each call) is a secondary view for P1 only **and is not implemented yet** (open work). Three interleaved batches per shape; batch medians are reported individually and never pooled before the decision.

**Host dispatch overhead (A5).** GPU events cannot see a sub-microsecond host cost, and cuBLASLt itself costs several microseconds of host time per call, so the quantity of interest is a **small difference of two noisy numbers**. A method that cannot recover a known delay cannot support "below one microsecond", so the protocol carries its own controls:

- the timing thread is pinned to one core; groups of 64 enqueues, arm order ABBA per group, 600 groups per batch, with synchronisation between groups outside the timed region;
- **a group is void** if the mean per-call time of its last 16 enqueues exceeds that of its first 16 by more than 20 percent (launch-queue backpressure), and the number of void groups is reported;
- the statistic is the median of the paired group differences, with a 95 percent bootstrap interval, per batch;
- **null control:** `direct_lt` against a second, independent `direct_lt` plan; its interval must contain zero **or** lie inside plus or minus a tenth of a microsecond (an equivalence margin: with six hundred groups two correct plans at different addresses can differ by a few nanoseconds and still exclude zero). **Positive controls:** `hammer_lt` plus a calibrated busy-wait of half a microsecond and of one microsecond; the whole interval of the control's difference from `hammer_lt` must lie within fifteen hundredths of a microsecond of the injected delay (an interval, not a point estimate, so a noisy method cannot pass by luck). If either control fails the method is invalid and A5 is UNDECIDED;
- **no bookkeeping in a timed path.** The harness records keys for A3 in a separate wrapper used only outside timed regions; the timed Hammer call is the bare dispatcher call, because an earlier version inserted into a set on every call and so measured the dispatcher plus the test instrumentation.

Graph replay is **not** a dispatch-overhead measurement, because the dispatcher's host code does not run during replay. It is used for one thing only: showing that both arms enqueue the same kernel sequence.

**First-call cost.** Plan creation would be timed separately, once per key, and reported, not folded into per-call numbers. The harness logs the first dispatcher call, including planning, workspace allocation and submission, while excluding completion. It is diagnostic output, not a controlled first-call latency comparison.

## 42.7 Two Bounded Items From the Same Review

### 42.7.1 Shape-aware SGEMM v2 (FP32; the engineering and educational track)

*Hypothesis.* The 1024 gap to the library is dominated by grid underfill. At 1024 a 128x128 tile launches 64 blocks on a 132-SM GPU; a 64x128 tile launches 128. *Derived:* if per-SM throughput were unchanged, time would halve; a smaller register tile loses some per-SM efficiency (a 4x8 thread tile has 32 FFMAs per 12 shared-memory operands against 64 per 16 for 8x8), so a gain smaller than a factor of two is expected. **Caveat.** At 4096, 128 registers by 256 threads can allow two resident blocks per SM and 1024 may have run one, so the earlier 91 percent per-SM comparison mixes different occupancy and ramp cost. It supports underfill as a candidate; it does not isolate it.

**Registered prediction [proposed].** `t(v2_t64x128) / t(v2_t128x128)` at 1024 lies between 0.60 and 0.85. **A ratio below 0.60 also falsifies it** as registered. *Interpretation, corrected in review:* pure underfill predicts a ratio of one half (64 blocks become 128 with half the work each), so a ratio in the interval from one half to 0.60 is fully explained by underfill with a smaller per-SM loss than guessed; only a ratio **below one half** says the old kernel lost more than underfill explains. The registered band edge stays at 0.60, and a result between one half and 0.60 will be reported as falsifying the band but consistent with underfill. At 2048 and 4096 the new tile is expected to be within three percent of the 128x128 tile, or slower; the selection rule picks it only where it wins.

**What was built.** One tile only, as a *v2* kernel (128-bit loads, padded transposed A tile, conflict-free shared-memory reads, register prefetch plus double buffer, one barrier per K tile), so that tile size is the only difference: `BM = 64, BN = 128, BK = 8`, 256 threads, a 4x8 accumulator per thread, only threads 0 to 127 load the A tile. *Measured by `ptxas` (CUDA 12.0, `sm_90`, `nvcc-compile.txt`):* 91 registers per thread and no spills for the new kernel, 128 registers and no spills for the 128x128 kernel. Chapter 41's CUDA 12.8 build of the 128x128 kernel did spill, so **the 12.8 resources of both kernels must be re-reported by the GPU session without interpretation**.

**Tests.** The CPU shim runs the new tile with NaN canaries around every operand, at the original shapes plus a block row exactly on the matrix edge, one row past it, a single K tile and a half-empty column tile: **160 runs, 0 failed** [measured: `gemm-shim-test.txt`]. Of those 160, **only 14 execute the new kernel** (sixteen shapes, minus two whose K or N is not a multiple of four and which therefore take the scalar 128x128 fallback); the review of the indexing, the shared-memory bounds, the half-block A-load predicate and the epilogue row map found them correct. Five tile-specific mutations are caught (every thread storing the A tile, a wrong epilogue row stride, a grid one block row short, a dropped K-tail guard, a duplicated A value). A sixth, removing the mask on the A-tile row index, is *equivalent* to the original kernel because the load guard already stops those threads, and it was discarded rather than counted. The harness gains `--shapes MxNxK`, and the collector tabulates each shape under its own heading.

**Shapes.** The timed budget goes first to the model's prefill shape with FP32 operands (a stand-in; FP32 is not the model's dtype), then to square 1024, 2048 and 4096. The decode shape is **not** included: at M = 16 both tiles are underfilled. Neighbouring squares and rectangles are *exploratory*, kept in a separate directory and never fed to the collector. Ragged cases are correctness-only and run first on the shim, then once on the GPU under the memory checker.

### 42.7.2 Is rematerialization profitable where the rule says it should be, and not where it says it should not?

The pass clones a shared elementwise cone iff `k * F < F + 1 + k` (`k` uses, `F` full-size inputs of the cone). It is validated for correctness on held-out graphs and measured on one benchmark. Three graphs straddle the boundary:

| graph | k, F | rule says | whole-plan floats per element, materialise vs recompute |
|---|---|---|---|
| **help:** `t = a*c + a; y = Sum(t) + t*c` | 2, 2 | recompute (4 < 5) | 7 vs 5 |
| **tie:** `t = a*c + d; y = Sum(t) + t`, every input full-size | 2, 3 | keep (6 < 6 is false) | 7 vs 7 |
| **lose:** `t = a*c + d*e; y = Sum(t) + t`, every input full-size | 2, 4 | keep (8 < 7 is false) | 8 vs 9 |

*Derived by the generator's cost model, printed by the program* (`codegen.txt`; this is model output, not a measurement of anything on a device, and the plan's earlier hand-derived counts, which had ignored the consumer kernel's reads, were corrected to agree with it after the program disagreed with them): the generator counts, for the whole fused plan, every full-size input each kernel reads once plus its output write, and prints 7 and 5, 7 and 7, and 8 and 9. An independent hand count of the same model, done in review, gives the same numbers. The tie and lose graphs declare **every** input full-size, because a scalar input would give `F = 2` and silently test a different graph.

**The forced mode is new code and keeps every legality check.** It is a parameter of the pass, used so far only inside the generator's self-check; it skips only the profitability test; a forced plan never clones a reduction or the output, never exceeds the cone-size limit or the clone budget, and is compared with the original graph by the interpreter. The generator's held-out set is now **thirteen** cases (six added to Chapter 41's seven), including a 33-operation cone that is refused even when forced, a shared reduction that is never cloned, a reduction feeding a cone that stays a frontier input, and both sides of the boundary `k*F == F+1+k`. Eight mutations (`<` becomes `<=`; the `F` term dropped; the write-back term dropped; every candidate profitable; forcing also skipping the size limit; a `Sum` allowed in the cone; the output write missing from the traffic count; the self-use guard never firing) are **all caught by the generator's own checks**, which exit nonzero with a `FAIL` line. Two further candidate mutations were discarded as equivalent, not counted as caught: allowing the output `y` to be cloned (the output has one consumer, so the existing consumer-count test already refuses it) and counting a repeated input once per use (a node with the same operand twice cannot reach the traffic counter any more, because the self-use guard below refuses it first; the mutant is equivalent only because of that guard, and would be a missing test if the guard were removed).

**Not built yet, and therefore not testable yet [as first written; built and run since, see the [third follow-up record](#third-follow-up-record-the-rematerialization-gpu-test)].** Emitting help, tie and lose as GPU workloads, with the three plans per graph (the compiler's choice, forced recompute, forced materialise; a generator flag `--remat=auto|force|never`) and hand-written twins, is **open work**. Until it exists the three predictions at the end of this section cannot be tested, and step 3(d) of Section 42.8 is blocked on it. The CPU stage established the decisions, the traffic counts and the legality of the forced mode, nothing about time.

**A finding that is not ours to fix, and what the generator does about it.** Building the keep-arm check for every case showed that the book's own fusion pass (`hammer_core.hpp`, byte-identical to Chapter 18 and not edited here) mishandles a binary node whose two operands are the **same value**: `y = t*t` with `t` materialised, but also `y = a*a` on a plain input. Both operands de-duplicate to one external input and the pass then reads the second external input one element past the end of a one-element vector. The first version of this chapter described one accidental outcome of that read (a wrong second operand, a difference of about 0.12 on the test data) and asserted that the defect "must still be present", which was an assertion about undefined behaviour: under `-D_GLIBCXX_ASSERTIONS` the generator aborts, under AddressSanitizer it reports a heap-buffer-overflow, and plain builds happen to read a stale value. That design is replaced. The generator now has a **structural guard**, `hasSelfUse()`: it refuses to run the fusion pass on any graph that contains the pattern (the production path exits with a message), and the held-out cases that contain it assert that the guard fires, that the unrewritten arm is **not** built, and that the rewritten graphs, which no longer contain the pattern because the clones give the node distinct operands, are still correct. The generator now runs clean under `-fsanitize=address,undefined` with `-D_GLIBCXX_ASSERTIONS`, and its generated plans are byte-identical to before [measured: `codegen.txt`, `codegen-sanitized.txt`]. A forced-materialise arm for any future graph with a self-use is refused rather than computed. None of the help, tie or lose graphs has a self-use.

**Registered predictions [proposed], as ratios** `t(forced recompute) / t(forced materialise)` at `n = 2^26`: help about 0.71 (band 0.65 to 0.85); tie within 0.97 to 1.03; lose above 1. Register-pressure effects may move the tie either way, and a result that contradicts the cost model is the useful outcome: it says what the model is missing (registers, occupancy, operand reuse), and the chapter will report it as such. *The outcome of the single registered run is in the [third follow-up record](#third-follow-up-record-the-rematerialization-gpu-test); the predictions above are unchanged.*

## 42.8 Registration and Ordering

1. **Freeze** Sections 42.1, 42.3, 42.5 and the registered predictions of 42.7, **together with the evaluator `lt_evaluate` and its self-test**, in a commit **before** the fresh revised GPU run; its hash goes into the report. (For this revision, that means before its fresh revised run; it does not erase the earlier data or make the revision originally preregistered.)
2. The CPU stage (this chapter) is committed first.
3. **GPU budget, in order, with a stop rule:** (a) correctness, identity and capture (A1 to A3, A7, A8), one process; (b) A4 to A6 timing, including the null and positive controls, **in a process that first re-runs identity and capture itself and refuses to time if either fails**, so the plans being timed are the plans whose identity was checked (phase (b)'s JSON carries its own algorithm records); (c) 42.7.1; (d) 42.7.2, **only once its GPU workloads exist (open work, Section 42.7.2; they now exist, and the one registered run is reported in the third follow-up record)**. If (a) fails, nothing else runs; fix on the CPU stub first.
4. Exploratory runs (other M, other shapes) go in a separate directory, are never fed to the collector, and are labelled exploratory in any prose.
5. Tolerances and gates are not loosened; a failed gate is a result.
6. For every profiler run: start it with a **scrubbed environment** (`env -i PATH=... HOME=... nsys ...`), and grep the raw reports for tokens, keys and account identifiers before committing, because the previous Nsight Systems capture stored a cloud credential in its process metadata and the push was rejected. Do not bypass push protection.

## 42.9 What This Chapter Does Not Claim

The CPU stage alone claims no speed-up, overhead figure or library behavior. It claims that a dispatcher, a BF16 checker that rejects eight classes of wrong implementation (and six more at the registered K through the exact check), a shape-aware tile and a profitability boundary test exist, that their CPU tests pass, that their mutations are caught, and that the GPU criteria **and the program that evaluates them** are written down before they can be tuned to a result. The later H100 execution record tests `121_lt_gemm_cublaslt.cuh` and `125_bench_lt_projection.cu`; it distinguishes passing correctness checks, failed or incomplete methods, and unexercised paths. These observations are not a universal guarantee for other algorithms or devices. The listings below are the exact sources.

### Execution snapshot — November 29, 2026

The final guard-corrected run used one H100 SXM with 132 SMs, Ubuntu 24.04.3, driver 595.112.07 and CUDA Toolkit 12.8.93. Correctness and full capture checks ran in both the validation and timing processes; memory checking reported zero errors. The post-hoc revised A5 passes; the original registered A5 remains UNDECIDED; clock drift and insufficient samples leave A4/A6 UNDECIDED. This representative output is preserved in the [dated execution record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3-capturefix):

```text
identity P1: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
identity D1: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
identity D2: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
capture: warm ok, captured calls ok, graph bitwise equal, nothing created yes, two streams bitwise equal (workspace 0 bytes, stream test NOT EXERCISED)
```

### Follow-up record: December 12, 2026

This follow-up used one H100 SXM in a single pod session, committed at [`127a39d`](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/127a39d/validation/part8/results/h100-posthoc3-stableclock). No criterion, threshold or evaluator was changed, and every earlier verdict and log remains as recorded. The aim was narrow: repeat the timing under conditions where the clock rule might be satisfied, and settle three loose ends.

**Clocks could not be locked.** Persistence mode was enabled, but the request to fix the graphics clock was refused by the device for lack of permission, so the unchanged five percent rule had to be met, or not, by the hardware's own behaviour. The harness ran five complete timing processes, each with sixteen hundred repetitions and six hundred host groups per comparison, after a sixty-second warm-up. All five are reported. None was selected, trimmed or pooled.

```text
run  A4          revised A5  A6    workspace race exercised
1    UNDECIDED   PASS        PASS  False
2    UNDECIDED   PASS        PASS  False
3    UNDECIDED   PASS        PASS  False
4    UNDECIDED   PASS        PASS  False
5    UNDECIDED   PASS        PASS  False

A4 windows over the five percent rule (P1 batches; min/max SM clock in MHz, variation):
run 1  batch 0  1230/1980  37.9 %    batch 1  1440/1530   5.9 %
run 2  batch 0  1200/1980  39.4 %    batch 1  1440/1620  11.1 %    batch 2  1440/1560  7.7 %
run 3  batch 0  1215/1980  38.6 %    batch 1  1440/1605  10.3 %    batch 2  1470/1635  10.1 %
run 4  batch 0  1185/1650  28.2 %    batch 1  1440/1530   5.9 %    batch 2  1455/1560   6.7 %
run 5  batch 0  1290/1980  34.8 %    batch 1  1455/1635  11.0 %
```

**A4 stays UNDECIDED, and the table shows why.** The first batch of every run contains the climb from idle clocks to boost, a swing of between twenty-eight and thirty-nine percent in these runs. Later batches sit much closer to the limit but still wander by a few points because the boost clock steps with load. A warm-up inside each process might remove the first effect, but it would not remove the second, and the rule is not ours to relax. A decision needs an instance where the clock can be fixed.

**Revised A5 passes in all five runs; the original A5 remains UNDECIDED.** The upper confidence bounds for both decode shapes stayed between about a twentieth and a seventh of a microsecond, far below the one-microsecond limit, and every control was valid. This is repeated evidence for the post-hoc revised protocol. It does not turn the original registered method into a passing one.

**A6 passes in all five runs, under a larger repetition count than the run that left it UNDECIDED.** The earlier verdict came from clock-log sampling that was too sparse to evaluate; the longer windows here supply enough samples. That makes this a follow-up-protocol result, and the earlier record stays as it was. The comparison still has the limit recorded before: the FP32 incumbent includes the ReLU epilogue and the BF16 projection does not.

**A2 now has real kernel names.** Nsight Systems identity captures show that, in each of the three registered shapes, the Hammer path and the direct path launch the same kernel:

```text
P1  identity/hammer and identity/direct: nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT
D1  identity/hammer and identity/direct: nvjet_tst_64x8_64x16_2x1_v_bz_TNT
D2  identity/hammer and identity/direct: nvjet_tst_64x16_64x16_2x1_v_bz_TNT
```

The evaluator's A2 line still prints "MANUAL" for this field, because it was not changed; the names are in the derived export in the [Nsight directory](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/127a39d/validation/part8/results/h100-nsight).

**Correction: the zero-workspace statements apply to decode only.** Earlier sections of this chapter and its report say the selected algorithm used zero workspace, so the two-stream workspace test proved nothing. That is true of the algorithm for the decode shape D1, because the two-stream test in `125_bench_lt_projection.cu` runs on D1 alone. The recorded algorithms for P1, on both arms, list a workspace of four bytes, and the P1 graph contains a memset node before its kernel. A four-byte workspace that is zeroed before each launch is consistent with a small synchronization counter, but the records do not establish what it is. What they do establish is that a workspace-sharing race test can be exercised on P1, and it has not been run. Design rule 3 therefore still has no GPU evidence, for a reason that differs from the one given earlier. The [second follow-up record](#second-follow-up-record-the-p1-workspace-race-test) below supersedes this sentence: the test was run on P1 afterwards.

**The graph-query question is answered.** Asking the CUDA runtime for the parameters of the cuBLASLt kernel node fails with status ninety-eight, "invalid device function"; the driver query for the same node succeeds and reports its grid, block and shared-memory size. A control kernel works through both. The harness already reads library kernel nodes through the driver query, so its node counts stand, but code that relies on the runtime query cannot inspect these library kernels on this runtime and driver pair.

**Still open as of this record (the first item was closed by the next record):** the workspace-race test on P1, the rematerialization help, tie and lose workloads, controlled first-call timing, the cold-L2 view, the `torch_bf16` arm, and a clock-locked rerun for A4. The frozen-core self-use defect remains guarded, not repaired.

### Second follow-up record: the P1 workspace-race test

This record covers one further H100 SXM pod session, committed at [`fe9f0be`](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/fe9f0be/validation/part8/results/h100-session3). It ran after the first follow-up record and was meant to do three things: run the workspace-race test on P1, repeat the timing with locked clocks, and take Nsight Compute counters. Only the first was possible. No criterion, threshold, evaluator, earlier verdict or earlier raw capture was changed, and no performance number from this session appears anywhere in this book.

**The host was not a profiling host.** The pod was a RunPod H100 SXM with 132 SMs, driver 595.112.07, CUDA runtime 12.8 and cuBLASLt 12.8.4. The provider's documentation was reviewed beforehand: one provider documents clock locking and counters, but only for a whole eight-GPU allocation, and no authenticated access to it was available. No such guarantee was established for this account, so the session used the permission-free fallback and makes no claim of a profiling-qualified host. The pod ran for under four minutes and was confirmed stopped after every captured file was hashed and retrieved.

```text
preflight outcome                                  result
nvidia-smi -lgc (lock graphics clock)              exit 4: user lacks permission to change clocks
clock-locked A4 timing                             not attempted; A4 stays UNDECIDED
Nsight Compute smoke test                          skipped by the runner's version gate (no Nsight Systems in the image)
Nsight Compute counters                            no new result; the earlier permission refusal is the only evidence
five-run unlocked repeat                           not run; no new A4, A5 or A6 verdict is claimed
```

The Nsight Compute line needs care. The harness skipped its smoke test because the image did not contain a matching Nsight Systems, so this session neither confirms nor repeats the earlier counter-permission error. It simply did not test it.

**The test ran on P1, with a four-byte workspace.** The harness gained a separate `capture_p1` object that repeats the two-stream test on P1 and leaves the original decode `capture` object and the evaluator untouched. Warm-up and capture checks ran as before; then two streams each issued fifty calls on the same plan, and both final outputs were compared with the serial result.

```text
                                   capture (D1, unchanged)   capture_p1 (P1, new)
two-stream workspace bytes needed  0                         4
two-stream test exercised          False                     True
graph replay equals eager          True                      True
plans/workspaces created in capture 0 / 0                    0 / 0
two streams equal to serial        True                      True
final-output mismatches            not applicable            0
```

The production build gives each (plan, stream) pair its own workspace allowance, so the two streams do not share memory. It passed, and the memory checker repeat reported zero errors. The same run also served twenty-six fixtures with no wrong outputs, errors or refusals, and the identity rows for all three shapes again showed equal bits, equal algorithm records and equal kernel sequences.

**A deliberately unsafe build fails every time.** The exploratory binary changes one thing at build time: the workspace is keyed by plan alone, so both streams share one workspace allocation; the selected algorithm requires four bytes. It refuses to run any timing phase and labels its output as exploratory, and its results are not collector input. Ten independent processes each ran the same fifty-call, two-stream loop.

```text
control runs                                  10
exit status                                   1 in all ten (stop rule triggered)
final P1 element mismatches, each run         20709376 in all ten
API calls OK / graph replay OK                True / True in all ten
algorithm records equal to production         True in all ten
```

P1 has shape `M=2048, N=14336`, so the two output buffers contain `2 × 2048 × 14336 = 58720256` elements. The recorded 20709376 mismatches are about 35.27% of that combined total. The count does not identify which positions or which buffer were wrong. These are retained as failures and are not recast as completed runs.

**What this shows and what it does not.** It shows that the two-stream test can fail on P1: the check is not passing vacuously, and the design rule that gives each (plan, stream) pair its own workspace is the difference between a pass and repeatable numerical failure for this algorithm on this device. The control demonstrates sensitivity to this particular defect, with partial output corruption in every run; it does not establish sensitivity to every rare or intermittent race. The harness records only an aggregate mismatch count, not whether the wrong elements were stale values or wrong results. It compares final outputs, not every intermediate call, and it covers one algorithm on one device. The registered criterion A7 is defined on D1, so this evidence is supplementary and A7 is not reclassified.

**Still open:** a clock-locked rerun for A4, Nsight Compute counters on a host that permits them, the rematerialization help, tie and lose workloads, controlled first-call timing, the cold-L2 view and the `torch_bf16` arm. The first two require a host with documented clock/counter permissions and suitable profiling tools. *The next record closes the rematerialization run and establishes counter access for two selected kernels; broader profiling and the clock-locked rerun remain open. The fourth record reports controlled first-call timing, the cold-cache view and the `torch_bf16` arm as descriptive evidence.*

### Third follow-up record: the rematerialization GPU test

This record covers the one registered run of the rematerialization help, tie and lose workloads of Section 42.7.2. The preparation is committed at [`37cc9cd`](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/37cc9cd/validation/part8/remat-preparation) and the gating change and frozen execution plan at `7e9ad30`, both before any data. The raw timings and clocks are at [`0315671`](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/0315671/validation/part8/results/h100-remat), and the [full report](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/78e4336/validation/part8/results/h100-remat/REPORT.md) is at `78e4336`. No band, evaluator, prediction, earlier verdict or earlier capture was edited. This is the first record in this chapter to embed measured timing ratios: only the three primary rematerialization ratios receive registered verdicts; the hand and secondary-process tables below are descriptive.

**What was built before the run.** The preparation generator exposes the `--remat=auto|force|never` flag and emits nine plans, the compiler's choice, forced recompute and forced materialise for each graph, through the actual pass and the actual CUDA emitter. The compiler's choice is byte-identical to forced recompute for help and to forced materialise for tie and lose, which is what the rule of Section 42.7.2 says it should pick. Six hand-written twins exist as a descriptive arm. The 86 mutations of the earlier suite and 20 new ones were all caught, and the chapter's listed sources were not edited. The preparation translation units include the unchanged sources instead.

**The rematerialization host.** One Modal sandbox with one NVIDIA H100 SXM, driver 620.70.10 and CUDA toolkit 12.8; the exact HBM3 model and full device metadata are preserved in the execution report. No clock lock was requested. The harness times with unlocked clocks, and an external logger sampled the clocks every tenth of a second for the whole session. The sandbox ran for about thirteen minutes and was confirmed stopped, and the provider app was stopped as well. The invoice has not been checked.

**Method, frozen before the run.** The size is `n = 2^26` and every input is full-size. All three primary workloads ran in a single process, each with its two forced plans interleaved in the order materialise, recompute, recompute, materialise, fifty rounds, so one hundred timed calls per plan after ten warm-up calls. A round's ratio is the square root of the product of its two recompute times over the product of its two materialise times, and the workload's figure is the median of its fifty round ratios. A read-only eviction scan ran before every timed call, outside the timing; no cache-hit measurement establishes complete eviction. The timing is host steady-clock time around submission plus a device synchronization, **not** the CUDA-event timing of the earlier general harness, so these figures must not be compared with event-timed numbers from other chapters. Before any timing, all nine generated plans passed a correctness check at the measurement size and at four small sizes under the unchanged tolerance. The twin checks were moved to the optional arm by a documented, tested change. The generated validation and timing function definitions remained byte-identical; all nine measurement-size checks were additionally placed before any pair, while the existing per-pair checks remained.

**A first attempt failed before any data existed.** The launcher exported an empty `CUDA_VISIBLE_DEVICES`, which hid the device, so the process stopped at its first device query with no pair written and no check failed. Those files are preserved. The retry removed only that variable, in the same sandbox, and it is the run reported here. No run was repeated because of a result.

**Result, from the frozen evaluator.**

```text
workload     band (registered)     ratio recompute/materialise   evaluator   cost-model ratio   round range (rounded)
remat_help   0.65 to 0.85, closed  0.698                         inside      5/7  = 0.714       0.694687 to 0.702128
remat_tie    0.97 to 1.03, closed  0.977                         inside      7/7  = 1.000       0.973651 to 0.980371
remat_lose   above 1, strict       1.089                         inside      9/8  = 1.125       1.086140 to 1.091485
```

All three measured primary ratios fall inside their registered bands. The ratios were recomputed independently from the raw call durations and agree with the report to rounding. The help ratio is close to the registered 0.71. The lose band is one-sided, so "inside" there says only that recompute was slower than materialise, which is the direction the rule's refusal assumes.

**What the result does and does not say.** The cost model counts floats moved per element, and the measured ratios move in its direction at each of the three points: recompute is faster where the rule recomputes, falls inside the registered tie band where the counts tie, and is slower where the rule refuses. All three departures from the model have the same sign: recompute was a little cheaper than the float counts predict. The help ratio is a little under the model's, the tie ratio is below the model's one, and the lose penalty is smaller than the model's. The run did not test why. Register pressure, occupancy and operand reuse are the candidates named in Section 42.7.2; no controlled ablation isolated their contributions. The tie ratio lies only a small margin above the lower edge of its band, and its lowest single round lies just above it, but this single run does not establish how a repeat would fall; this record does not claim the tie boundary is located more precisely than the band.

**Limits of the evidence.** There was one run on one device. Each primary workload's timing window lasted a fraction of a second and contains only one clock sample; the descriptive process has one or two per window. All sampled clocks have the same value and no active throttle mask was reported at those samples, but this cannot establish constant clocks within a window or rule out faster changes between samples. Splitting each workload's rounds into the first twenty-five and the last twenty-five gives medians that agree to within a few thousandths for all three, which is evidence of stability inside a window and says nothing about drift over minutes. The paired order cancels first-order drift, not arbitrary plan-dependent drift. Each full-size array is larger than the cache, but no run without the eviction scan exists, so neither a small effect nor a zero effect has been established. Nothing here is reproduced on a second device or provider.

**Hand twins, descriptive only.** The twins use a scalar grid-stride structure, unlike the generated vector kernels, so differences between the two systems are not attributable to the profitability rule alone. They ran in a separate process after the primary files were copied off.

```text
workload     hand-twin ratio   generated plans, same process
remat_help   0.703             0.700
remat_tie    0.934             0.976
remat_lose   1.054             1.090
```

No band or verdict is applied to these figures. The tie twin's ratio would lie outside the tie band if the band applied to it; it does not, and no cause is claimed.

**Counters worked on this host when the profiler was told not to lock clocks.** After the raw files were committed, one `ncu --clock-control none` smoke test on a trivial kernel exited cleanly with metrics. The earlier [Nsight follow-up](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/127a39d/validation/part8/results/h100-nsight/REPORT.md) recorded an explicit counter-permission refusal on a different host; it is not reclassified. The intervening workspace-race session skipped its smoke test and did not establish a new counter-permission result. Two exploratory captures then read the DRAM byte counters of one launch each, outside every registered criterion.

```text
kernel launch (one each; different stages, not whole-plan totals)   dram read bytes   dram write bytes
help, forced recompute: fused reduction                              536892672         2092032
help, forced materialise: producer of the intermediate               536889088         254744064
```

The two kernels read nearly the same bytes. The materialise stage writes the intermediate array; the recompute stage uses block-level atomic additions into one scalar result, not a global partial-sum array. The measured DRAM write count is not the logical size of that scalar. These are different functional stages, so this is not a measurement of the plans' total traffic, and no traffic-model conclusion is drawn.

**Still open:** a clock-locked rerun for A4, which needs a host that permits clock locking, replication of this run on a second device or at another time, and the remaining Nsight Compute targets beyond the two selected help stages. Controlled first-call timing, the cold-cache view and the `torch_bf16` arm ran in a separate session after the second record and before this rematerialization test; the fourth record reports that evidence. The frozen-core self-use defect is guarded, not repaired.

### Fourth follow-up record: first-call timing, cache views and PyTorch context

This record reports one Modal H100 session on December 16, 2026 (UTC), committed at [`3581b85`](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/3581b85/validation/part8/results/h100-session4) with its [raw report](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/3581b85/validation/part8/results/h100-session4/REPORT.md). By date it ran after the second record and before the rematerialization test of the third; it is recorded here afterwards because its evidence was reviewed afterwards. **Every timing figure below is descriptive.** There was no registered performance threshold and there is no new performance pass or fail verdict. No criterion, evaluator, earlier verdict or earlier raw capture was changed, and A4 and A6 are not reclassified. The executed source was the preparation commit `cddc72c`; the plan was written before any data. The rematerialization workloads were deferred in this session and were run in the third record's.

**The host.** One Modal sandbox with one NVIDIA H100 80GB HBM3, driver 620.70.10, CUDA 12.8, cuBLASLt 12.8.4, Nsight Compute 2025.1.1.0 and PyTorch 2.8.0 for CUDA 12.8. Clocks were not locked. The sandbox ran for a little over nine minutes and was terminated explicitly, with its runtime compute cost bounded well below the approved cap; the invoice was not checked.

**What the session could not do, and why the two failures differ.** The preflight tried once to lock the graphics clock, and the driver answered that this user may not change clocks (exit status four). A clock-locked rerun for A4 therefore did not happen, no unlocked repeat was substituted, and A4 stays UNDECIDED. The second failure is easy to mistake for the first. The single Nsight Compute smoke test on a trivial kernel exited with status nine, and its message says the profiler **failed to lock the GPU clock frequencies** and suggests profiling without fixed frequencies. That is a clock-control failure of the profiler's default setting. It is **not** the counter-permission error the earlier Nsight follow-up recorded on a different host, which the profiler did not report here, and the preflight parameter query printed `RmProfilingAdminOnly: 0`; this is configuration evidence, not an access test. The smoke produced no counter measurements, so it established nothing about counter access in either direction, and no workload profiler ran. The third record's later smoke test used `--clock-control none` on a different sandbox and read counters successfully. Whether this sandbox would have done the same was not tested, so this record neither says that counters were refused here nor that they were available.

**The frozen checks still passed.** The unchanged projection harness reported twenty-six fixtures served, zero refusals, errors, failed checks or silent wrong outputs on those recorded checks, and no dispatcher errors. The registered exact and sampled shape checks passed. Identity and capture phases completed, including a P1 two-stream comparison with zero final-output mismatches against serial execution. These are the recorded checks, not an exhaustive proof for every possible output or input. The memory checker run over the cache-view program reported no errors; its own slow timings are excluded from everything below.

**Controlled first call.** Each shape ran in a fresh process. The CUDA context and input buffers were prepared first, the backend's own initialization was timed separately, and the first dispatcher call was split into plan creation, workspace allocation, submission and, after submission, the wait for completion. Submission is host time and is not the GPU's execution time. Each row is a single observation.

```text
shape   backend init   plan create   workspace alloc   submit    dispatch total   completion wait   workspace needed (bytes)
        ms             ms            ms                ms        ms               ms
P1      1828.48        315.73        3.56              2.15      321.46           0.31              4
D1      2209.31        244.76        6.28              1.81      252.89           0.05              0
D2      1917.56        395.47        2.76              1.70      399.96           0.05              0

Workspace allowance requested in every row: 33554432 bytes
```

Plan creation accounts for nearly all of the first dispatcher call at every shape, excluding the separately measured backend initialization. A retained key hits the plan cache on later calls, so this is a cold-key cost in these observations, not a per-call charge or a guarantee that cache entries are never evicted. The workspace column times requesting the full configured allowance, which has the same size for all three shapes in the raw files, and not the few bytes P1 needs or the none that D1 and D2 need. With one observation per shape, the order of the three plan-creation times is not explained and should not be extrapolated. In each fresh process the first output passed the sampled reference check, which the harness source describes as a sanity check on indexing and layout, not as a full verification.

**Two cache views of P1.** Both views alternate Hammer and the direct library call in the order A, B, B, A, with eight rotated weight buffers, two hundred timed calls per system and host timing around submission plus stream synchronization, which is not the CUDA-event timing of the earlier general harness. The first view has no explicit flush, which keeps the cold-weight and hot-activation intent of the registered warm protocol without claiming warm weights. The second runs a read-only scan over twice the reported cache size before each call, outside the timing. No counter establishes complete eviction or a hit rate, and both views ran in one process, one after the other.

```text
view                                 Hammer median (us)   direct median (us)   block medians of forty calls, Hammer (us)
weights_rotated_no_explicit_flush    337.259              337.219              314.4  337.8  339.3  336.6  336.8
weights_rotated_read_evicted         358.979              359.029              341.1  340.0  363.9  355.4  363.8
```

Within each view the full-arm medians differ by a small fraction of a percent. Interleaving reduces confounding from slow common drift; it does not guarantee identical drift or remove call-to-call noise, and these median differences do not settle a registered criterion. The difference between the two views, roughly six percent higher with the read scan, **cannot be attributed to eviction**. Full-arm medians use the raw harness's upper-middle convention; the forty-call block medians shown here average their two middle values. Each view's own block medians span about seven to eight percent, so time-ordered drift of a similar size is present, and the views ran sequentially. The earlier registered protocol and its verdicts are unchanged.

**PyTorch BF16 context.** The same seeded inputs, shapes, eight rotated weights and warm-up count were used for three rows. The two native rows are interleaved in one process (the numbers are Hammer and the direct call). The PyTorch row runs in a separate, otherwise idle process, includes Python dispatch overhead, and synchronizes the whole device where the native rows synchronize one stream. PyTorch's reduced-precision BF16 reductions were disabled, and no claim is made that PyTorch chose the same algorithm. Both of the frozen correctness checks, the exact small-integer one and the sampled reference, reported no mismatches for the PyTorch rows.

```text
shape (M x N x K)         Hammer (us)   direct (us)   PyTorch (us)   block medians of forty calls (us)
P1 (2048 x 14336 x 4096)  339.138       339.089       339.549        Hammer 311.8 326.1 339.8 339.4 371.5 | PyTorch 330.4 330.3 341.1 361.2 364.4
D1 (1 x 14336 x 4096)      51.702        51.601        67.542        Hammer 51.7 51.7 51.8 51.8 51.5 | PyTorch 68.0 67.9 67.4 67.0 67.3
D2 (16 x 14336 x 4096)     53.852        53.651        66.902        Hammer 53.9 54.0 53.7 53.9 53.7 | PyTorch 66.6 67.0 66.7 67.0 67.0
```

**What these rows do and do not say.** The full-arm Hammer and direct-library medians differ by a few tenths of a microsecond or less at every shape, a fraction of a percent. This is not a bound on individual call differences: some paired calls differ by tens of microseconds. Interleaving helps with slow common drift, but these observations do not isolate the compiler's cost from noise or establish zero wrapper overhead. For P1, however, both processes drifted: Hammer's block medians rise by about nineteen percent over the run and PyTorch's by about ten percent, in separate processes at different times. PyTorch's P1 median happens to land within a few tenths of a percent of Hammer's, and **that agreement is neither evidence of parity nor of a difference**, because the drift is larger than any gap between them. D1 and D2 show much smaller within-process trends, with block medians within about one to two percent, but their cross-process comparison remains descriptive: they are about thirty percent (D1) and about twenty-four percent (D2) higher than Hammer's. That gap includes Python dispatch overhead and a possibly different algorithm, so it is not a statement about kernels, about the compiler or about PyTorch in general, and it carries no threshold. The sequential, unlocked-clock design is why none of this settles A4.

**Still open:** a clock-locked rerun for A4 on a host that permits clock locking, and replication of the rematerialization run and of these descriptive arms on another device or at another time. Nsight Compute counters beyond the two selected help stages remain unexplored, and this session produced no projection counter capture. The frozen-core self-use defect is guarded, not repaired.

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
// ltArgs() below is the only place that mapping is WRITTEN, and it is a pure function so a CPU test can check it. The CPU stub
// EXECUTES the roles it is handed, so the CPU tests prove the mapping against the stub. The real backend (121) reads the same roles to
// pick its pointers and to build its layouts, but nothing on a CPU can prove that wiring: only the GPU correctness phase (A1) can.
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
//   * a shape the library cannot serve either returns UNSUPPORTED or takes the caller-supplied fallback; it is never silently skipped;
//   * only a DEFINITIVE "no algorithm" answer is cached as unsupported. An API failure or a failed workspace allocation returns ERROR
//     and is NOT cached, so a transient failure is retried instead of becoming a permanent answer;
//   * during stream capture the dispatcher refuses to create a plan or a workspace (it returns ERROR and counts a capture refusal):
//     creating either would call cudaMalloc or the heuristic inside a capture. The caller must warm every (key, stream) it will capture
//     BEFORE any capture starts anywhere in the process, because in global capture mode an eager cudaMalloc on any thread is itself
//     unsafe while another thread is capturing. The dispatcher cannot enforce that part; the harness reports it.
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
    long long errors = 0, alloc_failures = 0, capture_refusals = 0;
};

// Backend requirements:
//   using Plan;  using Stream;                                    (Stream must be copyable and comparable with <)
//   std::shared_ptr<Plan> create(const GemmDesc&, const Alignments&, Status& why)
//        a plan, or nullptr with why = UNSUPPORTED (the library answered: no algorithm for this key; cached) or why = ERROR (an API
//        call failed; not cached)
//   Status run(Plan&, const LtArgs&, const void* x, const void* w, void* y, void* workspace, size_t workspace_bytes, Stream)
//   void* alloc_workspace(size_t);  void free_workspace(void*);          nullptr = allocation failed (not cached)
//   bool capturing(Stream)                                               true if the stream is being captured (or the query failed)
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
                if (be_.capturing(st)) { ++stats_.capture_refusals; return Status::ERROR; }
                Status why = Status::UNSUPPORTED;
                plan = be_.create(g, al, why);
                ++stats_.plans_created;
                if (!plan && why == Status::ERROR) { ++stats_.errors; return Status::ERROR; }   // an API failure is not an answer: do not cache it
                plans_.emplace(key, plan);        // a nullptr plan is cached too: "no algorithm" is an answer, not a reason to ask again
            }
            if (!plan) { unsupported = true; ++stats_.unsupported; }
            else {
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
                // Deliberately unsafe sensitivity control; never a production/timing build.
                auto wk = key;
#else
                auto wk = std::make_pair(key, st);
#endif
                auto wi = ws_.find(wk);
                if (wi == ws_.end()) {
                    if (be_.capturing(st)) { ++stats_.capture_refusals; return Status::ERROR; }
                    void* p = be_.alloc_workspace(g.workspace_bytes);
                    if (!p && g.workspace_bytes != 0) { ++stats_.alloc_failures; return Status::ERROR; }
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
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
    std::map<Key, std::pair<void*, size_t>> ws_;
#else
    std::map<std::pair<Key, Stream>, std::pair<void*, size_t>> ws_;
#endif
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
// The supplied CPU stage only compiled this backend; subsequent H100 tests are in validation/part8/results/.
#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include "120_lt_gemm_core.hpp"

namespace hlt {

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
// Returns OK with a plan, UNSUPPORTED when the library ANSWERED that it has no algorithm for this key (the dispatcher caches that and
// turns it into UNSUPPORTED or the fallback), and ERROR when any API call failed (the dispatcher does not cache that).
inline int alignOfRole(const Alignments& al, LtArgs::Role r) { return r == LtArgs::X ? al.x : (r == LtArgs::W ? al.w : al.y); }
inline Status build_lt_plan(cublasLtHandle_t h, const GemmDesc& g, const Alignments& al, LtPlan& p) {
    const LtArgs la = ltArgs(g);
    const Status E = Status::ERROR;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return E;
    const cublasOperation_t ta = la.transa ? CUBLAS_OP_T : CUBLAS_OP_N, tb = la.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) != CUBLAS_STATUS_SUCCESS) return E;
    // A is stored as [k x m] column-major when transposed (that is the row-major [N,K] weight), B as [k x n].
    const uint64_t aRows = la.transa ? la.k : la.m, aCols = la.transa ? la.m : la.k;
    const uint64_t bRows = la.transb ? la.n : la.k, bCols = la.transb ? la.k : la.n;
    if (cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, aRows, aCols, la.lda) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, bRows, bCols, la.ldb) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return E;
    if (cublasLtMatrixLayoutCreate(&p.d, CUDA_R_16BF, la.m, la.n, la.ldd) != CUBLAS_STATUS_SUCCESS) return E;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return E;
    bool ok = true;
    const uint64_t ws = g.workspace_bytes;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS;
    // TRUE alignment of each operand (part of the dispatcher's key); y feeds both C and D.
    const uint32_t aA = alignOfRole(al, la.a), aB = alignOfRole(al, la.b), aC = alignOfRole(al, la.d), aD = alignOfRole(al, la.d);
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aA, sizeof(aA)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &aB, sizeof(aB)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &aC, sizeof(aC)) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &aD, sizeof(aD)) == CUBLAS_STATUS_SUCCESS;
    // Split-K is allowed, but only schemes that keep the FP32 error model: NONE or COMPUTE_TYPE. REDUCTION_SCHEME_INPLACE
    // (partial sums accumulated in the output) and REDUCTION_SCHEME_OUTPUT_TYPE (partial sums reduced in the BF16 output type) would
    // void the FP32 error model of Chapter 42, so the mask leaves both out.
    const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    ok = ok && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t res{};
    int found = 0;
    cublasStatus_t hs = CUBLAS_STATUS_SUCCESS;
    if (ok) hs = cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.d, pref, 1, &res, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (!ok) return E;                                                 // setting a preference failed: not an answer
    if (hs == CUBLAS_STATUS_NOT_SUPPORTED || (hs == CUBLAS_STATUS_SUCCESS && found < 1)) return Status::UNSUPPORTED;   // the heuristic ANSWERED: no algorithm
    if (hs != CUBLAS_STATUS_SUCCESS) return E;                         // any other failure is not an answer
    if (res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > g.workspace_bytes) return E;
    p.algo = res.algo;
    p.workspaceNeeded = res.workspaceSize;
    return Status::OK;
}

class CublasLtBackend {
public:
    using Plan = LtPlan;
    using Stream = cudaStream_t;

    CublasLtBackend() { if (cudaGetDevice(&device_) != cudaSuccess || cublasLtCreate(&h_) != CUBLAS_STATUS_SUCCESS) h_ = nullptr; }
    ~CublasLtBackend() { if (h_) cublasLtDestroy(h_); }
    CublasLtBackend(const CublasLtBackend&) = delete;
    CublasLtBackend& operator=(const CublasLtBackend&) = delete;
    bool ok() const { return h_ != nullptr; }
    cublasLtHandle_t handle() const { return h_; }

    // One handle serves every call: the backend is for ONE device (g.device must be the device the handle was created on).
    std::shared_ptr<Plan> create(const GemmDesc& g, const Alignments& al, Status& why) {
        if (!h_ || g.device != device_) { why = Status::ERROR; return nullptr; }
        int prev = 0; if (cudaGetDevice(&prev) != cudaSuccess) { why = Status::ERROR; return nullptr; }
        if (prev != g.device && cudaSetDevice(g.device) != cudaSuccess) { why = Status::ERROR; return nullptr; }
        auto p = std::make_shared<Plan>();
        why = build_lt_plan(h_, g, al, *p);
        if (prev != g.device && cudaSetDevice(prev) != cudaSuccess) { why = Status::ERROR; return nullptr; }        // the caller's current device is restored
        if (why != Status::OK) return nullptr;
        return p;
    }

    Status run(Plan& p, const LtArgs& la, const void* x, const void* w, void* y, void* ws, size_t wsBytes, Stream st) {
        const float alpha = 1.0f, beta = 0.0f;
        // The operand roles come from ltArgs(): A = la.a, B = la.b, C = D = la.d. Layouts were built from the same LtArgs in build_lt_plan().
        auto in = [&](LtArgs::Role r) -> const void* { return r == LtArgs::X ? x : (r == LtArgs::W ? w : y); };
        if (la.d != LtArgs::Y) return Status::ERROR;      // only y can be written
        cublasStatus_t s = cublasLtMatmul(h_, p.op, &alpha, in(la.a), p.a, in(la.b), p.b, &beta, y, p.c, y, p.d, &p.algo, ws, wsBytes, st);
        return s == CUBLAS_STATUS_SUCCESS ? Status::OK : Status::ERROR;
    }

    // True while the stream is being captured. A failed query counts as capturing: refusing to allocate is the safe answer.
    bool capturing(Stream st) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        return cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
    }

    void* alloc_workspace(size_t bytes) { void* p = nullptr; return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr; }
    void free_workspace(void* p) { if (p) cudaFree(p); }

private:
    cublasLtHandle_t h_ = nullptr;
    int device_ = -1;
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
// Phases (acceptance criteria of Chapter 42 in brackets). They run in this order, and any failure before the timing phases stops the run:
//   correctness  every fixture of 122_bf16_reference.hpp through hammer_lt, then the three registered shapes: a bit-exact check on
//                small-integer data through the SAME plan key as the timed call, and a tolerance check on random data                 [A1, A8]
//   identity     bitwise equality of hammer_lt and direct_lt, whole-algorithm memcmp, kernel sequence of one captured call each     [A2, A3]
//   capture      200 captured calls replay bitwise equal to eager; two streams sharing one plan; nothing created under capture        [A7]
//   latency      P1 (and D1, D2 for information): steady-clock latency to stream sync, paired ABBA, 3 batches                        [A4]
//   host         decode host-dispatch cost: paired group differences, bootstrap interval, null and positive controls               [A5]
//   incumbent    hammer_lt against the FP32 incumbent, casts included                                                                 [A6]
// A process that runs ANY of capture, latency, host or incumbent runs the identity phase first, in that same process, and refuses to time
// anything if it fails: the plans being timed are the plans whose identity was checked. Nothing in a timed path records, counts or hashes:
// the key bookkeeping for A3 lives in hcall (used only outside timed regions); timed regions call the dispatcher directly (hfast).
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
static double unixUs() { return std::chrono::duration<double, std::micro>(std::chrono::system_clock::now().time_since_epoch()).count(); }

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
using AlgoRecord = std::array<uint32_t, 10>;   // id, tile, stages, splitk, reduction, swizzle, custom, inner shape, cluster shape, workspace bytes
static AlgoRecord algoRecord(const cublasLtMatmulAlgo_t& a, size_t workspace) {
    AlgoRecord r{};
    // sizes per cublasLt.h: attributes 7 and 8 (inner shape, cluster shape) are uint16_t, the rest uint32_t
    const cublasLtMatmulAlgoConfigAttributes_t attrs[9] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
        CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
    for (int i = 0; i < 9; ++i) {
        uint32_t v = 0xFFFFFFFFu; size_t written = 0;
        if (i < 7) { if (cublasLtMatmulAlgoConfigGetAttribute(&a, attrs[i], &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS) v = 0xFFFFFFFFu; }
        else { uint16_t v16 = 0xFFFFu; if (cublasLtMatmulAlgoConfigGetAttribute(&a, attrs[i], &v16, sizeof(v16), &written) != CUBLAS_STATUS_SUCCESS) v = 0xFFFFFFFFu; else v = v16; }
        r[static_cast<size_t>(i)] = v;
    }
    r[9] = static_cast<uint32_t>(workspace);
    return r;
}
// The identity test is the WHOLE algorithm struct, byte for byte (the named fields above are for the reader, not the comparison).
static bool sameAlgoBytes(const cublasLtMatmulAlgo_t& a, const cublasLtMatmulAlgo_t& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
static std::string recordStr(const AlgoRecord& r) {
    std::ostringstream o; o << "{\"id\": " << r[0] << ", \"tile\": " << r[1] << ", \"stages\": " << r[2] << ", \"splitk\": " << r[3] << ", \"reduction\": " << r[4]
                            << ", \"swizzle\": " << r[5] << ", \"custom\": " << r[6] << ", \"inner_shape\": " << r[7] << ", \"cluster_shape\": " << r[8] << ", \"workspace_bytes\": " << r[9] << "}";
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
static std::string jnum(double v) { if (!std::isfinite(v)) return "null"; std::ostringstream o; o.precision(17); o << v; return o.str(); }

// ------------------------------------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------------------------------------
struct Device {
    std::vector<void*> W;          // kWeightBuffers copies of the BF16 weights [N,K]
    void* x = nullptr; void* y[2] = {nullptr, nullptr};
};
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
#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
    if (want("latency") || want("host") || want("incumbent")) {
        std::fprintf(stderr, "exploratory shared-workspace control refuses all timing phases\n"); return 2;
    }
#endif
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

#ifdef HAMMER_EXPLORATORY_SHARED_WORKSPACE
    section("exploratory_workspace_control", "true");
    std::fprintf(stderr, "EXPLORATORY shared-workspace control: not collector input\n");
#endif
    hlt::CublasLtBackend be; if (!be.ok()) { std::fprintf(stderr, "cublasLtCreate failed\n"); return 3; }
    hlt::Dispatcher<hlt::CublasLtBackend> disp(be);
    // hcall records the key (A3 bookkeeping) and is used ONLY outside timed regions. hfast is the bare dispatcher call used inside them.
    auto hcall = [&](const hlt::GemmDesc& g, const void* x, const void* w, void* y, cudaStream_t st) {
        const bool first = keys.insert(hlt::make_key(g, hlt::alignments_of(g, x, w, y))).second;
        const double t0 = first ? nowUs() : 0.0;
        const auto status = disp.gemm(g, x, w, y, st);
        if (first) std::printf("first dispatch M=%d N=%d K=%d: %.3f us (plan/workspace/submission; excludes completion)\n", g.M, g.N, g.K, nowUs() - t0);
        return status;
    };
    auto hfast = [&](const hlt::GemmDesc& g, const void* x, const void* w, void* y, cudaStream_t st) { return disp.gemm(g, x, w, y, st); };

    // ---------------- host data (one fixture: P1 uses all rows, D1 and D2 the first row(s)) ----------------
    using namespace ltshapes;
    std::printf("generating host data ...\n");
    bf16ref::Fixture big = bf16ref::random_fixture(M_PREFILL, N, K, 4242, "registered shapes");
    std::vector<uint16_t> xi, wi;                    // small-integer data for the bit-exact check at the registered shapes
    bf16ref::fill_small_ints(xi, static_cast<size_t>(M_PREFILL) * K, 7); bf16ref::fill_small_ints(wi, static_cast<size_t>(N) * K, 8);
    Device d;
    for (int i = 0; i < kWeightBuffers; ++i) { void* p = nullptr; CK(cudaMalloc(&p, static_cast<size_t>(N) * K * 2)); CK(cudaMemcpy(p, big.w.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice)); d.W.push_back(p); }
    CK(cudaMalloc(&d.x, static_cast<size_t>(M_PREFILL) * K * 2)); CK(cudaMemcpy(d.x, big.x.data(), static_cast<size_t>(M_PREFILL) * K * 2, cudaMemcpyHostToDevice));
    for (int i = 0; i < 2; ++i) CK(cudaMalloc(&d.y[i], static_cast<size_t>(M_PREFILL) * N * 2));
    void *dxi = nullptr, *dwi = nullptr;             // cudaMalloc returns 256-byte aligned pointers, so these hit the SAME plan key as d.x and d.W[i]
    CK(cudaMalloc(&dxi, static_cast<size_t>(M_PREFILL) * K * 2)); CK(cudaMemcpy(dxi, xi.data(), static_cast<size_t>(M_PREFILL) * K * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dwi, static_cast<size_t>(N) * K * 2)); CK(cudaMemcpy(dwi, wi.data(), static_cast<size_t>(N) * K * 2, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    struct Reg { const char* name; int M; } regs[3] = {{"P1", M_PREFILL}, {"D1", M_DECODE1}, {"D2", M_DECODE16}};
    auto descFor = [&](int M) { hlt::GemmDesc g = hlt::GemmDesc::packed(M, N, K); g.workspace_bytes = kWorkspaceBytes; return g; };
    auto nanFill = [&](void* y, size_t elems) { CK(cudaMemset(y, 0xFF, elems * 2)); };
    auto readY = [&](void* y, size_t elems) { std::vector<uint16_t> o(elems); CK(cudaMemcpy(o.data(), y, elems * 2, cudaMemcpyDeviceToHost)); return o; };
    auto countCanary = [&](const std::vector<uint16_t>& v) { size_t n = 0; for (uint16_t e : v) n += (e == 0xFFFFu); return n; };
    const char* statusName[3] = {"OK", "UNSUPPORTED", "ERROR"};

    // ================= correctness (A1, A8) =================
    if (want("correctness")) {
        std::ostringstream rows; rows << "[";
        bool first = true; int served = 0, refused = 0, errors = 0, wrongSilent = 0, failed = 0, alignedServed = 0, alignedRefused = 0;
        bool tieFixtureServedAndPassed = false;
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
                    ++served; if (!off) ++alignedServed;
                    bf16ref::Reference R = bf16ref::reference(f.M, f.N, f.K, f.x, f.w);
                    bf16ref::CheckResult c = bf16ref::check(f.M, f.N, f.K, out, R, f.exact); ok = c.ok; why = c.first;
                    if (c.flushed) why += (why.empty() ? "" : "; ") + std::to_string(c.flushed) + " subnormal results flushed to zero (ruling 2, counted)";
                    if (ok && !off && f.name.rfind("rounding ties", 0) == 0) tieFixtureServedAndPassed = true;
                } else if (stt == hlt::Status::UNSUPPORTED) {
                    ++refused; if (!off) ++alignedRefused;
                    ok = (countCanary(out) == out.size());   // a refusal must leave the NaN-pattern canary untouched; whether the refusal itself is acceptable is judged by the evaluator
                    if (!ok) { ++wrongSilent; why = "status was UNSUPPORTED but the output buffer was written"; }
                } else {
                    ++errors; ok = false; why = "status ERROR: an API failure, a failed allocation or a capture refusal is never a pass";
                }
                if (!ok) { ++failed; anyFail = true; }
                if (!first) rows << ","; first = false;
                rows << "\n    {\"fixture\": \"" << f.name << "\", \"misaligned\": " << (off ? "true" : "false") << ", \"status\": \"" << statusName[static_cast<int>(stt)]
                     << "\", \"correct\": " << (ok ? "true" : "false") << ", \"note\": \"" << why << "\"}";
                std::printf("fixture %-34s %s  %-11s %s\n", f.name.c_str(), off ? "misaligned" : "aligned   ", statusName[static_cast<int>(stt)], ok ? (stt == hlt::Status::OK ? "PASS" : "REFUSED (canary intact)") : ("FAIL " + why).c_str());
                CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dy));
            }
        }
        rows << "\n  ]";
        // the registered shapes: bit-exact on small integers through the SAME key as the timed call, then the tolerance on random data
        std::ostringstream regRows; regRows << "[";
        long long tiesSeparating = 0; bool regAllOk = true, exactBad = false;
        for (int ri = 0; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
            nanFill(d.y[0], ye);
            hlt::Status s1 = hcall(g, dxi, dwi, d.y[0], st); CK(cudaStreamSynchronize(st));
            bf16ref::ExactResult er; bool exactServed = (s1 == hlt::Status::OK);
            if (exactServed) {
                std::vector<uint16_t> xM(xi.begin(), xi.begin() + static_cast<long>(r.M) * K);
                er = bf16ref::exact_sampled_check(r.M, N, K, xM, wi, readY(d.y[0], ye), bf16ref::sampled_positions(r.M, N, 5, 512));
                tiesSeparating += er.tiesSeparatingHalfAway;
                if (!er.ok) exactBad = true;
            }
            nanFill(d.y[0], ye);
            hlt::Status s2 = hcall(g, d.x, d.W[0], d.y[0], st); CK(cudaStreamSynchronize(st));
            Sampled tol; bool tolServed = (s2 == hlt::Status::OK);
            if (tolServed) { std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K); tol = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[0], ye), false); }
            const bool ok = exactServed && er.ok && tolServed && tol.ok;
            if (!ok) { regAllOk = false; anyFail = true; }
            if (ri) regRows << ",";
            regRows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"exact_status\": \"" << statusName[static_cast<int>(s1)] << "\", \"exact_checked\": " << er.checked << ", \"exact_bad\": " << er.bad
                    << ", \"exact_inexact_elements\": " << er.inexact << ", \"exact_ties\": " << er.ties << ", \"exact_ties_separating_half_away\": " << er.tiesSeparatingHalfAway
                    << ", \"tolerance_status\": \"" << statusName[static_cast<int>(s2)] << "\", \"tolerance_checked\": " << tol.checked << ", \"tolerance_bad\": " << tol.bad << ", \"ok\": " << (ok ? "true" : "false") << "}";
            std::printf("shape %s (M=%d): exact %s (%lld checked, %lld ties, %lld separate half-away from nearest-even)  tolerance %s %s\n", r.name, r.M, exactServed ? (er.ok ? "PASS" : "FAIL") : "NOT SERVED", er.checked, er.ties, er.tiesSeparatingHalfAway,
                        tolServed ? (tol.ok ? "PASS" : "FAIL") : "NOT SERVED", (er.first + tol.note).c_str());
        }
        regRows << "\n  ]";
        // The hypothesis "cuBLASLt stores BF16 with round-to-nearest-even and keeps FP32 partial sums" is TESTED only if the aligned tie fixture was served
        // and passed AND at least one registered shape exercised a tie that separates half-away from nearest-even; otherwise it is UNDECIDED, never a pass.
        const char* rne = exactBad ? "TESTED_FAIL" : ((tieFixtureServedAndPassed && tiesSeparating > 0 && regAllOk) ? "TESTED_PASS" : "UNDECIDED");
        if (alignedServed == 0) anyFail = true;
        section("correctness", std::string("{\"fixtures_served\": ") + std::to_string(served) + ", \"fixtures_refused\": " + std::to_string(refused) + ", \"fixtures_error\": " + std::to_string(errors) + ", \"aligned_served\": " + std::to_string(alignedServed)
                + ", \"aligned_refused\": " + std::to_string(alignedRefused) + ", \"silent_wrong_outputs\": " + std::to_string(wrongSilent) + ", \"failed\": " + std::to_string(failed) + ", \"tie_fixture_served_and_passed\": " + (tieFixtureServedAndPassed ? "true" : "false")
                + ", \"registered_ties_separating_half_away\": " + std::to_string(tiesSeparating) + ", \"rne_hypothesis\": \"" + rne + "\", \"registered\": " + regRows.str() + ", \"rows\": " + rows.str() + "}");
        std::printf("rounding hypothesis (nearest-even store, FP32 partial sums): %s\n", rne);
    }

    // ================= identity (A2, A3). Runs in EVERY process that times anything. =================
    const bool needIdentity = want("identity") || want("capture") || want("latency") || want("host") || want("incumbent");
    IdentityRanges identityRanges;
    std::vector<std::shared_ptr<DirectLt>> directs(3);
    if (needIdentity) {
        for (int ri = 0; ri < 3; ++ri) { directs[static_cast<size_t>(ri)] = std::make_shared<DirectLt>(); if (!directs[static_cast<size_t>(ri)]->init(regs[ri].M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) { std::fprintf(stderr, "direct plan failed for %s\n", regs[ri].name); return 3; } }
        std::ostringstream rows; rows << "[";
        struct KRec { const void* f; unsigned g[3], b[3], smem; bool operator==(const KRec& o) const { return f == o.f && !std::memcmp(g, o.g, sizeof g) && !std::memcmp(b, o.b, sizeof b) && smem == o.smem; } };
        struct Cap { bool ok = true; std::vector<KRec> k; };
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
            const std::vector<uint16_t> yh = readY(d.y[0], ye), yd = readY(d.y[1], ye);
            const size_t canH = countCanary(yh), canD = countCanary(yd);    // an arm that wrote nothing must not pass by equalling the other untouched arm
            const bool bitwise = (hs == hlt::Status::OK && ds == 0) && canH == 0 && canD == 0 && yh == yd;
            auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
            AlgoRecord hrec = plan ? algoRecord(plan->algo, plan->workspaceNeeded) : AlgoRecord{};
            const bool sameAlgo = plan && sameAlgoBytes(plan->algo, directs[static_cast<size_t>(ri)]->algo) && hrec == directs[static_cast<size_t>(ri)]->rec;
            // kernel sequence of ONE call in each arm, from a stream capture (same count, grids and blocks required)
            auto captureKernels = [&](const std::function<bool()>& call) {
                std::vector<std::array<uintptr_t, 9>> ks; cudaGraph_t gr = nullptr; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); const bool callOk = call(); CK(cudaStreamEndCapture(st, &gr)); if (!callOk || !gr) { std::fprintf(stderr, "identity capture failed\n"); std::exit(3); }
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
            const auto kh = captureKernels([&] { return hcall(g, d.x, d.W[0], d.y[0], st) == hlt::Status::OK; });
            const auto kd = captureKernels([&] { return directs[static_cast<size_t>(ri)]->run(d.x, d.W[0], d.y[1], st) == 0; });
            const size_t kernelH = std::count_if(kh.begin(), kh.end(), [](const auto& sig) { return sig[0] == 0; });
            const size_t kernelD = std::count_if(kd.begin(), kd.end(), [](const auto& sig) { return sig[0] == 0; });
            const bool sameSeq = kernelH > 0 && kernelD > 0 && kh == kd;
            const bool ok = bitwise && sameAlgo && sameSeq; if (!ok) anyFail = true;
            if (ri) rows << ","; rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"bitwise_equal\": " << (bitwise ? "true" : "false") << ", \"algo_equal\": " << (sameAlgo ? "true" : "false")
                << ", \"kernel_sequence_equal\": " << (sameSeq ? "true" : "false") << ", \"captures_ok\": true, \"kernels_hammer\": " << kernelH << ", \"kernels_direct\": " << kernelD << ", \"graph_nodes_hammer\": " << kh.size() << ", \"graph_nodes_direct\": " << kd.size()
                << ", \"algo_hammer\": " << recordStr(hrec) << ", \"algo_direct\": " << recordStr(directs[static_cast<size_t>(ri)]->rec) << "}";
            std::printf("identity %s: bitwise %s, algo %s, kernel sequence %s (%zu vs %zu kernel nodes)\n", r.name, bitwise ? "equal" : "DIFFERENT", sameAlgo ? "equal" : "DIFFERENT", sameSeq ? "equal" : "DIFFERENT", kernelH, kernelD);
        }
        rows << "\n  ]";
        const hlt::Stats ss = disp.stats();
        const bool a3 = ss.plans_created == static_cast<long long>(keys.size()) && ss.errors == 0;
        if (!a3) anyFail = true;
        section("identity", std::string("{\"cublaslt_version\": ") + std::to_string(ltVersion) + ", \"plans_created\": " + std::to_string(ss.plans_created) + ", \"distinct_keys_requested\": " + std::to_string(keys.size()) + ", \"dispatcher_errors\": " + std::to_string(ss.errors) + ", \"a3_plans_equal_keys\": " + (a3 ? "true" : "false") + ", \"rows\": " + rows.str() + "}");
    }

    // ================= capture and stream safety (A7); runs BEFORE any timing, so a failure here also stops the run =================
    if (want("capture") || want("latency") || want("host") || want("incumbent")) {
        const Reg& r = regs[1]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
        cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
        // EVERY (key, stream) used inside a capture or concurrently is warmed eagerly first: the dispatcher refuses to create anything under capture
        nanFill(d.y[0], ye); hlt::Status w0 = hcall(g, d.x, d.W[0], d.y[0], st); hlt::Status w1 = hcall(g, d.x, d.W[0], d.y[0], s1); hlt::Status w2 = hcall(g, d.x, d.W[1], d.y[1], s2); CK(cudaDeviceSynchronize());
        const bool warmOk = w0 == hlt::Status::OK && w1 == hlt::Status::OK && w2 == hlt::Status::OK;
        const std::vector<uint16_t> eager = readY(d.y[0], ye);
        const hlt::Stats before = disp.stats();
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr; bool callsOk = true;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 200; ++i) callsOk = (hcall(g, d.x, d.W[0], d.y[0], st) == hlt::Status::OK) && callsOk;
        const bool endOk = cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr;
        bool graphEq = false;
        if (endOk) { CK(cudaGraphInstantiate(&ge, gr, 0)); nanFill(d.y[0], ye); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); graphEq = readY(d.y[0], ye) == eager; }
        const hlt::Stats after = disp.stats();
        const bool nothingCreated = after.plans_created == before.plans_created && after.workspaces_created == before.workspaces_created && after.capture_refusals == before.capture_refusals;
        // two streams, one plan, concurrent; compared with the serial result
        nanFill(d.y[0], ye); nanFill(d.y[1], ye);
        bool twoCallsOk = true;
        for (int i = 0; i < 50; ++i) { twoCallsOk = (hcall(g, d.x, d.W[0], d.y[0], s1) == hlt::Status::OK) && twoCallsOk; twoCallsOk = (hcall(g, d.x, d.W[1], d.y[1], s2) == hlt::Status::OK) && twoCallsOk; }
        CK(cudaDeviceSynchronize());
        const bool twoStreams = twoCallsOk && readY(d.y[0], ye) == eager && readY(d.y[1], ye) == eager;   // weights are identical copies, so both outputs must equal the eager result
        auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
        const size_t wsNeeded = plan ? plan->workspaceNeeded : 0;
        const bool exercised = wsNeeded > 0;     // if the chosen algorithm uses no workspace, sharing one cannot race and the stream test proves nothing about rule 3
        const bool a7 = warmOk && callsOk && endOk && graphEq && nothingCreated && twoStreams;
        if (!a7) anyFail = true;
        section("capture", std::string("{\"warm_calls_ok\": ") + (warmOk ? "true" : "false") + ", \"captured_calls_ok\": " + (callsOk ? "true" : "false") + ", \"capture_ended_ok\": " + (endOk ? "true" : "false") + ", \"graph_replay_bitwise_equal_to_eager\": " + (graphEq ? "true" : "false")
            + ", \"plans_created_during_capture\": " + std::to_string(after.plans_created - before.plans_created) + ", \"workspaces_created_during_capture\": " + std::to_string(after.workspaces_created - before.workspaces_created)
            + ", \"capture_refusals_during_capture\": " + std::to_string(after.capture_refusals - before.capture_refusals) + ", \"two_streams_bitwise_equal_to_serial\": " + (twoStreams ? "true" : "false")
            + ", \"two_stream_workspace_bytes_needed\": " + std::to_string(wsNeeded) + ", \"two_stream_workspace_exercised\": " + (exercised ? "true" : "false") + ", \"capture_mode\": \"thread_local\"}");
        std::printf("capture: warm %s, captured calls %s, graph %s, nothing created %s, two streams %s (workspace %zu bytes, %s)\n", warmOk ? "ok" : "FAILED", callsOk ? "ok" : "FAILED", graphEq ? "bitwise equal" : "DIFFERENT", nothingCreated ? "yes" : "NO", twoStreams ? "bitwise equal" : "DIFFERENT", wsNeeded, exercised ? "stream test exercised" : "stream test NOT EXERCISED");
        if (ge) CK(cudaGraphExecDestroy(ge));
        if (gr) CK(cudaGraphDestroy(gr));
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }
    // Supplementary P1 capture/stream test. Separate from D1 and the registered A7 object.
    if (want("capture") || want("latency") || want("host") || want("incumbent")) {
        const Reg& r = regs[0]; hlt::GemmDesc g = descFor(r.M); const size_t ye = static_cast<size_t>(r.M) * N;
        cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
        // EVERY (key, stream) used inside a capture or concurrently is warmed eagerly first: the dispatcher refuses to create anything under capture
        nanFill(d.y[0], ye); hlt::Status w0 = hcall(g, d.x, d.W[0], d.y[0], st); hlt::Status w1 = hcall(g, d.x, d.W[0], d.y[0], s1); hlt::Status w2 = hcall(g, d.x, d.W[1], d.y[1], s2); CK(cudaDeviceSynchronize());
        const bool warmOk = w0 == hlt::Status::OK && w1 == hlt::Status::OK && w2 == hlt::Status::OK;
        const std::vector<uint16_t> eager = readY(d.y[0], ye);
        const hlt::Stats before = disp.stats();
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr; bool callsOk = true;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 200; ++i) callsOk = (hcall(g, d.x, d.W[0], d.y[0], st) == hlt::Status::OK) && callsOk;
        const bool endOk = cudaStreamEndCapture(st, &gr) == cudaSuccess && gr != nullptr;
        bool graphEq = false;
        if (endOk) { CK(cudaGraphInstantiate(&ge, gr, 0)); nanFill(d.y[0], ye); CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); graphEq = readY(d.y[0], ye) == eager; }
        const hlt::Stats after = disp.stats();
        const bool nothingCreated = after.plans_created == before.plans_created && after.workspaces_created == before.workspaces_created && after.capture_refusals == before.capture_refusals;
        // two streams, one plan, concurrent; compared with the serial result
        nanFill(d.y[0], ye); nanFill(d.y[1], ye);
        bool twoCallsOk = true;
        for (int i = 0; i < 50; ++i) { twoCallsOk = (hcall(g, d.x, d.W[0], d.y[0], s1) == hlt::Status::OK) && twoCallsOk; twoCallsOk = (hcall(g, d.x, d.W[1], d.y[1], s2) == hlt::Status::OK) && twoCallsOk; }
        CK(cudaDeviceSynchronize());
        const auto concurrent0 = readY(d.y[0], ye), concurrent1 = readY(d.y[1], ye);
        size_t mismatches = 0;
        for (size_t i = 0; i < ye; ++i) mismatches += (concurrent0[i] != eager[i]) + (concurrent1[i] != eager[i]);
        const bool twoStreams = twoCallsOk && mismatches == 0; // final outputs only; not a claim about every intermediate call
        auto plan = disp.peek(g, d.x, d.W[0], d.y[0]);
        const size_t wsNeeded = plan ? plan->workspaceNeeded : 0;
        const bool exercised = wsNeeded > 0;     // if the chosen algorithm uses no workspace, sharing one cannot race and the stream test proves nothing about rule 3
        const bool a7 = warmOk && callsOk && endOk && graphEq && nothingCreated && twoStreams;
        if (!a7) anyFail = true;
        section("capture_p1", std::string("{\"warm_calls_ok\": ") + (warmOk ? "true" : "false") + ", \"captured_calls_ok\": " + (callsOk ? "true" : "false") + ", \"capture_ended_ok\": " + (endOk ? "true" : "false") + ", \"graph_replay_bitwise_equal_to_eager\": " + (graphEq ? "true" : "false")
            + ", \"plans_created_during_capture\": " + std::to_string(after.plans_created - before.plans_created) + ", \"workspaces_created_during_capture\": " + std::to_string(after.workspaces_created - before.workspaces_created)
            + ", \"capture_refusals_during_capture\": " + std::to_string(after.capture_refusals - before.capture_refusals) + ", \"two_streams_bitwise_equal_to_serial\": " + (twoStreams ? "true" : "false")
            + ", \"two_stream_mismatched_elements\": " + std::to_string(mismatches) + ", \"two_stream_calls_ok\": " + (twoCallsOk ? "true" : "false")
            + ", \"two_stream_workspace_bytes_needed\": " + std::to_string(wsNeeded) + ", \"two_stream_workspace_exercised\": " + (exercised ? "true" : "false") + ", \"capture_mode\": \"thread_local\"}");
        std::printf("capture_p1: warm %s, captured calls %s, graph %s, nothing created %s, two streams %s (workspace %zu bytes, %s)\n", warmOk ? "ok" : "FAILED", callsOk ? "ok" : "FAILED", graphEq ? "bitwise equal" : "DIFFERENT", nothingCreated ? "yes" : "NO", twoStreams ? "bitwise equal" : "DIFFERENT", wsNeeded, exercised ? "stream test exercised" : "stream test NOT EXERCISED");
        if (ge) CK(cudaGraphExecDestroy(ge));
        if (gr) CK(cudaGraphDestroy(gr));
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }
    if (anyFail) {
        std::printf("\nSTOP RULE: correctness, identity or capture failed; no timing phase runs.\n");
        std::ofstream(jsonPath) << js.str() << "  \"stopped\": true,\n  \"complete\": false\n}\n";
        return 1;
    }
    const hlt::Stats statsAtTimingStart = disp.stats();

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
                std::vector<double> th, td; const double t0u = unixUs();
                for (int rep = 0; rep < reps; ++rep) {
                    void* w0 = d.W[static_cast<size_t>((2 * rep) % kWeightBuffers)]; void* w1 = d.W[static_cast<size_t>((2 * rep + 1) % kWeightBuffers)];
                    auto H = [&](void* w) { return timedCall([&] { if (disp.gemm(g, d.x, w, d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "timed dispatcher call failed\n"); std::exit(3); } }); };
                    auto D = [&](void* w) { return timedCall([&] { directs[static_cast<size_t>(ri)]->run(d.x, w, d.y[1], st); }); };
                    // ABBA with both arms seeing the same weight-buffer sequence (w0 then w1)
                    td.push_back(D(w0)); th.push_back(H(w0)); th.push_back(H(w1)); td.push_back(D(w1));
                }
                const double t1u = unixUs();
                const double mh = median(th), md = median(td);
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"m\": " << r.M << ", \"batch\": " << batch << ", \"mode\": \"weights_rotated\", \"unix_start_us\": " << jnum(t0u) << ", \"unix_end_us\": " << jnum(t1u) << ", \"hammer_median_us\": " << jnum(mh) << ", \"direct_median_us\": " << jnum(md) << ", \"ratio\": " << jnum(mh / md)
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
        // calibrate the spin so that "spin(ns)" costs ns of wall time including the clock reads
        auto spinNs = [](double ns) { const double t0 = nowUs() * 1000.0; while (nowUs() * 1000.0 - t0 < ns) {} };
        for (int ri = 1; ri < 3; ++ri) {
            const Reg& r = regs[ri]; hlt::GemmDesc g = descFor(r.M); const DirectLt& dl = *directs[static_cast<size_t>(ri)];
            if (hcall(g, d.x, d.W[0], d.y[0], st) != hlt::Status::OK) return 3;
            const long long plansBeforeHost = disp.stats().plans_created;
            DirectLt dl2; if (!dl2.init(r.M, N, K, d.x, d.W[0], d.y[0], kWorkspaceBytes)) return 3;
            auto callDirect = [&](int i) { dl.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callDirect2 = [&](int i) { dl2.run(d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[1], st); };
            auto callHammer = [&](int i) { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(i % kWeightBuffers)], d.y[0], st) != hlt::Status::OK) { std::fprintf(stderr, "host dispatcher call failed\n"); std::exit(3); } };
            auto callHammerSpin = [&](double ns) { return [&, ns](int i) { callHammer(i); spinNs(ns); }; };
            struct Cmp { const char* label; std::function<void(int)> B; };
            std::vector<Cmp> cmps = {{"hammer_vs_direct", callHammer}, {"null_direct2_vs_direct", callDirect2}, {"positive_hammer_plus_500ns", callHammerSpin(500.0)}, {"positive_hammer_plus_1000ns", callHammerSpin(1000.0)}};
            hcall(g, d.x, d.W[0], d.y[0], st);   // records the key (A3 bookkeeping) once, outside every timed group
            for (int i = 0; i < 2000; ++i) { callDirect(i); callHammer(i); } CK(cudaStreamSynchronize(st));   // warm-up
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> med(cmps.size(), NAN); std::vector<CI> ci(cmps.size()); std::vector<int> voided(cmps.size(), 0), used(cmps.size(), 0); const double t0u = unixUs();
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
                // Validity of the method (registered in Chapter 42, evaluated by the frozen evaluator in 117_collect_results.py from the intervals written below).
                // The null control is valid if its interval contains zero OR lies inside +-0.10 us (an equivalence margin: with many groups two correct plans can differ by a few ns).
                // A positive control is recovered if the whole interval of (control - hammer_vs_direct) lies inside target +- 0.15 us.
                const double nullMax = std::max(std::fabs(ci[1].lo), std::fabs(ci[1].hi));
                const bool nullOk = (ci[1].lo <= 0.0 && ci[1].hi >= 0.0) || nullMax <= 0.10;
                const double p05lo = ci[2].lo - ci[0].hi, p05hi = ci[2].hi - ci[0].lo, p10lo = ci[3].lo - ci[0].hi, p10hi = ci[3].hi - ci[0].lo;
                const bool pos05 = p05lo >= 0.35 && p05hi <= 0.65, pos10 = p10lo >= 0.85 && p10hi <= 1.15;
                const double t1u = unixUs();
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"unix_start_us\": " << jnum(t0u) << ", \"unix_end_us\": " << jnum(t1u) << ", \"method_valid\": " << ((nullOk && pos05 && pos10) ? "true" : "false") << ", \"null_ok\": " << (nullOk ? "true" : "false")
                     << ", \"positive_0.5us_interval\": [" << jnum(p05lo) << ", " << jnum(p05hi) << "], \"positive_0.5us_recovered\": " << (pos05 ? "true" : "false") << ", \"positive_1.0us_interval\": [" << jnum(p10lo) << ", " << jnum(p10hi) << "], \"positive_1.0us_recovered\": " << (pos10 ? "true" : "false") << ", \"comparisons\": [";
                for (size_t c = 0; c < cmps.size(); ++c)
                    rows << (c ? ", " : "") << "{\"label\": \"" << cmps[c].label << "\", \"median_diff_us\": " << jnum(ci[c].med) << ", \"ci95_lo_us\": " << jnum(ci[c].lo) << ", \"ci95_hi_us\": " << jnum(ci[c].hi) << ", \"groups_used\": " << used[c] << ", \"groups_void\": " << voided[c] << "}";
                rows << "]}";
                std::printf("host %s batch %d: hammer-direct median %.3f us [%.3f, %.3f]; null [%.3f, %.3f]; controls %s/%s; void groups %d\n", r.name, batch, ci[0].med, ci[0].lo, ci[0].hi, ci[1].lo, ci[1].hi, pos05 ? "0.5ok" : "0.5MISS", pos10 ? "1.0ok" : "1.0MISS", voided[0]);
            }
            if (disp.stats().plans_created != plansBeforeHost) { anyFail = true; std::fprintf(stderr, "A3 VIOLATION: plan creation in host timing\n"); }
            dl2.destroy();
        }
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
            std::vector<uint16_t> hxM(big.x.begin(), big.x.begin() + static_cast<long>(r.M) * K);
            const Sampled sc = sampledCheck(r.M, N, K, hxM, big.w, readY(d.y[1], static_cast<size_t>(r.M) * N), true);   // relu(reference): see the note at the top of this file
            hcall(g, d.x, d.W[0], d.y[0], st);   // records the key once, outside the timed region
            for (int batch = 0; batch < 3; ++batch) {
                std::vector<double> th, ti; const double t0u = unixUs();
                for (int rep = 0; rep < std::max(20, reps / 4); ++rep) {
                    const int s0 = (2 * rep) % kWeightBuffers, s1 = (2 * rep + 1) % kWeightBuffers;
                    ti.push_back(timedCall([&] { inc(nullptr, s0); })); th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s0)], d.y[0], st) != hlt::Status::OK) std::exit(3); }));
                    th.push_back(timedCall([&] { if (disp.gemm(g, d.x, d.W[static_cast<size_t>(s1)], d.y[0], st) != hlt::Status::OK) std::exit(3); })); ti.push_back(timedCall([&] { inc(nullptr, s1); }));
                }
                const double t1u = unixUs();
                if (!firstRow) rows << ","; firstRow = false;
                rows << "\n    {\"shape\": \"" << r.name << "\", \"batch\": " << batch << ", \"unix_start_us\": " << jnum(t0u) << ", \"unix_end_us\": " << jnum(t1u) << ", \"hammer_median_us\": " << jnum(median(th)) << ", \"hammer_p10_us\": " << jnum(pct(th, 0.1)) << ", \"hammer_p90_us\": " << jnum(pct(th, 0.9))
                     << ", \"incumbent_median_us\": " << jnum(median(ti)) << ", \"incumbent_p10_us\": " << jnum(pct(ti, 0.1)) << ", \"incumbent_p90_us\": " << jnum(pct(ti, 0.9)) << ", \"incumbent_correct_vs_relu_reference\": " << (sc.ok ? "true" : "false")
                     << ", \"incumbent_elements_checked\": " << sc.checked << ", \"incumbent_elements_nontrivial\": " << sc.nontrivial << ", \"incumbent_max_abs_err_nontrivial\": " << jnum(sc.maxAbsErrNontrivial) << ", \"incumbent_note\": \"" << sc.note << "\"}";
                std::printf("incumbent %s batch %d: hammer_lt %.2f us, incumbent %.2f us (%d of %d sampled elements carry information under ReLU)\n", r.name, batch, median(th), median(ti), sc.nontrivial, sc.checked);
            }
        }
        rows << "\n  ]";
        for (float* p : W32) cudaFree(p); cudaFree(x32); cudaFree(y32); cudaFree(bias0);
        section("incumbent", std::string("{\"weight_memory_note\": \"FP32 weights are 2x the BF16 bytes\", \"relu_note\": \"the generated epilogue is relu(AB + bias) with bias = 0: negative references are checked only for being zero\", \"rows\": ") + rows.str() + "}");
    }

    const hlt::Stats fs = disp.stats();
    js << "  \"final_stats\": {\"plans_created\": " << fs.plans_created << ", \"plans_created_at_timing_start\": " << statsAtTimingStart.plans_created << ", \"plan_hits\": " << fs.plan_hits << ", \"workspaces_created\": " << fs.workspaces_created << ", \"workspaces_created_at_timing_start\": " << statsAtTimingStart.workspaces_created
       << ", \"unsupported\": " << fs.unsupported << ", \"errors\": " << fs.errors << ", \"alloc_failures\": " << fs.alloc_failures << ", \"capture_refusals\": " << fs.capture_refusals << ", \"distinct_keys_requested\": " << keys.size() << "},\n  \"complete\": true\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\nwrote %s (%s)\n", jsonPath.c_str(), anyFail ? "WITH FAILURES" : "no failures");
    CK(cudaStreamSynchronize(st));
    for (void* p : d.W) cudaFree(p);
    cudaFree(dxi); cudaFree(dwi); cudaFree(d.x); cudaFree(d.y[0]); cudaFree(d.y[1]); cudaStreamDestroy(st);
    return anyFail ? 1 : 0;
}
```
<!-- listing:125_bench_lt_projection.cu:end -->
