# Adversarial review: Chapter 42 CPU stage (BF16 stage-0 plan)

Reviewer scope: `/tmp/hammer/live3` at `cdad8bc` plus the uncommitted changes. Nothing under `/tmp/hammer/live3` was modified. The scratch work is in `/tmp/hammer/opus_scratch/`.

What I ran myself:
- `124_lt_self_test.cc`: built and ran it. Result: 58 runs, 0 failed, which reproduces the log.
- Two probe programs against `122_bf16_reference.hpp`: `/tmp/hammer/opus_scratch/probe.cc` and `probe2.cc`.
- The generator `110` built three ways: under `-D_GLIBCXX_ASSERTIONS`, under `-fsanitize=address`, and at `-O0`/`-O1`.
- A four-line program, `/tmp/hammer/opus_scratch/sq.cc`, that runs `boundedReductionFusionPass` on `y = a*a` under ASan.
- I did not run the full mutation suite.

Labels used below: **BUG**, **TEST GAP**, **CLAIM OVERSTATES**, **NIT**.

---

## 1. Correctness at the registered shapes is not tested by anything that can fail (highest impact)

### 1a. TEST GAP / CLAIM OVERSTATES: at K = 4096 the tolerance is loose enough to accept the failure modes the design excludes

`122_bf16_reference.hpp:138` sets the tolerance, and `125:191` reuses the same formula in `sampledCheck`. A1 judges the P1, D1 and D2 shapes only by this tolerance.

Program output from `probe2`, on random data generated with the harness's own generator:

```
allowed in BF16 ulps of ref at K=4096: p10 3.00 median 8.88 p90 32.94
allowed at K=264 (the only K where 'not too loose' is tested): p10 1.03 median 1.13 p90 1.54
```

Program output from `probe`, at K = 4096 on 1024 elements:

```
split-K=4, partials stored BF16 (INPLACE-like)          ACCEPTED (bad 0/1024)
truncation of output                                    ACCEPTED (bad 0/1024)
FP16 accumulation                                       rejected (bad 13/1024)
```

Concrete failure scenario:
- Suppose the heuristic for D1 returns a split-K algorithm whose partial sums are reduced in BF16. That is exactly the case `121:62-65` and Chapter 42 line 33 say "would void the error model".
- Or suppose the store truncates instead of rounding to nearest-even.
- A1 passes in either case.

Why the existing tests do not cover this:
- The two "pin the tolerance" tests (`124:246-259`) run only at K = 264. The statement "an element three BF16 steps off is rejected" therefore does not transfer to the registered K, where the median allowance is about nine steps.
- Chapter 42 line 48 presents these tests as pinning the tolerance from both sides. That holds at one small K only.

### 1b. CLAIM OVERSTATES: the tie fixtures are not evidence about the registered shapes' kernels

- The tie and overflow fixtures are 4x8x16 and 1x8x16 (`122:190`, `122:213`).
- cuBLASLt selects a different algorithm per key. The epilogue and the store path for a 4x8x16 problem need not be the ones used at 2048x14336x4096 or at 1x14336x4096.
- Chapter 42 line 44 says "That cuBLASLt rounds BF16 stores to nearest-even is a hypothesis; the tie fixtures are its test". At most this tests the algorithm chosen for a 4x8x16 problem.

Fix: add an exact-sum fixture at each registered shape, run through the same key (same M, ld and alignment).
- Use small non-negative integers for x and W, for example values in {0..3}. Every FP32 partial sum is then exact up to 4096·9, and a large fraction of outputs fall where BF16 rounding is visible, so truncation, half-away and BF16-partial reductions all differ bit-for-bit.
- Add one engineered tie column.

### 1c. BUG: a refused or errored fixture counts as "correct", so A1 can pass with no fixture served

`125:261-267`: when the status is not OK (UNSUPPORTED **or ERROR**), the harness sets `ok = true` as long as the canary is untouched.

Concrete scenario:
- The heuristic refuses the 4x8x16 tie fixture (plausible), or `cublasLtMatmul` returns an error at run time.
- The row prints "PASS" (and `125:272` labels an ERROR as "UNSUPPORTED").
- JSON records `"correct": true`. A1 ("every fixture passes") is met, and the RNE hypothesis was never tested.

Fix:
- ERROR must be a failure.
- An UNSUPPORTED aligned tie, overflow or layout fixture must make A1 UNDECIDED for the rounding hypothesis.
- Require `fixtures_served > 0` for the aligned set.

### 1d. TEST GAP: fixtures that cannot fail or do not test what they say

- **`cancellation(4096)`** (`122:235`). The allowance is about 1026 against |ref| ≈ 21. An all-zeros output is ACCEPTED (probe output). The fixture tests nothing except NaN and Inf.
- **Signed zero, `specials` row 3** (`122:257`). The reference accumulator starts at `+0.0L`, so ref is +0, and the row is judged by tolerance. A `-0` output is ACCEPTED (probe). The comment's "signed zeros" claim is false.
- **Subnormals, `specials` row 4.** If the library flushes BF16 subnormal operands or FP32 subnormal results to zero, A1 fails (probe output: "specials with row4 flushed to 0 (FTZ): rejected"). Whether FTZ violates the contract is not registered. The first GPU run could therefore end in a temptation to "fix the harness". Register the ruling now.
- **`specials` is never executed by the stub.** N = 4 is refused. So "the dispatcher driven end to end through the executing stub on every fixture" (chapter line 54) covers 12 of 13 fixtures. NIT.
- **`all_ones` comment** (`122:244`) says "exactly representable up to 256". 4096 is a power of two and exact. NIT.

### 1e. NIT / soundness: the ulp(ref) envelope can be too tight under heavy cancellation

When |acc − ref| is comparable to or larger than |ref|, the store rounding is ½ulp(acc), not ½ulp(ref).

The sound envelope is `ulp(|ref| + gamma_K*S)`. The current form can falsely reject a correct output that is near its own worst-case accumulation error. This is rare on random data, but the "neither too loose nor too tight" claim is not proven by one K-reversed IEEE order on a CPU. That order is also not the truncating accumulation that motivated u = 2^-23.

---

## 2. A2 "same work" can pass while the work differs

### 2a. BUG: the algorithm record omits the fields that distinguish Hopper kernels

`125:54-65` reads ID, TILE, STAGES, SPLITK, REDUCTION, SWIZZLE and CUSTOM. It does not read `CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID` or `CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID` (`/usr/include/cublasLt.h:1691,1696`, uint16).

On sm_90, several algorithms can share an ID and tile (or report `TILE_UNDEFINED`) and differ only in cluster or inner shape.

Fix: compare `memcmp(&a.data, &b.data, sizeof a.data)`, and print the extra fields.

### 2b. TEST GAP: the kernel-sequence comparison can be equal for different or absent kernels

`125:305-313` records grid, `blockDim.x` and shared memory, but not `kp.func`.
- Two different kernels with the same launch geometry compare equal.

Statuses returned inside capture are ignored (`125:311-312`).
- If both arms fail during capture, both sequences are empty and `kernel_sequence_equal` is true.

A2 itself (chapter line 68) also needs "nsys per-call kernel names". The harness does not check names; they are compared by hand afterwards.

Fix:
- Record `kp.func` and/or `cudaFuncGetName`.
- Require `kh.size() > 0` and an OK status.

### 2c. TEST GAP: the bitwise check can pass on two untouched canaries

`125:300` compares `y[0]` with `y[1]` after both are NaN-filled. If both arms returned OK but wrote nothing, they compare equal.

In the requested phase (a), A1 runs first and would catch this. With `--phases identity` alone it would not. Add a canary assertion.

### 2d. CLAIM OVERSTATES: "ltArgs() is the ONLY place that mapping is written" (`120:8`, chapter line 29) is false

- `121:96-101`: `run()` ignores its `LtArgs` argument and hard-codes A = w, B = x, C = D = y. `build_lt_plan` uses only the flags and dimensions from `ltArgs`, never the roles.
- The stub executes the `LtArgs` roles (`123:181-184`). So the CPU proof covers the stub, not `121`.
- The mutation "lt: the weight and the activation swap operand roles" (`118`) is **equivalent with respect to the real backend**. It is caught only because the stub obeys a field that `121` ignores.
- No mutation can touch `121` or `125` at all. `test_for()` would route `121_*` to `124`, which does not include it.

---

## 3. The timed hammer arm includes harness bookkeeping (BUG; biases A5 against Hammer)

`125:227-230`: every hammer call goes through `hcall`.
- `hcall` runs `alignments_of` plus `make_key`, then a `std::set<Key>::insert` (an 11-field `std::tie` comparison at each of about log2(30) nodes).
- `disp.gemm` then recomputes the alignment and the key.

`hcall` is used in the timed latency loop (`125:346`), in every host-phase group (`125:377`, including the positive controls) and in the incumbent phase (`125:437-438`). The direct arm pays none of this.

Impact:
- The hypothesis is that this costs on the order of a tenth of a microsecond or more of host time per call. That is a material fraction of A5's one-microsecond gate.
- The harness therefore measures "dispatcher plus test instrumentation".

Fix: record keys outside the timed paths, for example by reading the dispatcher's map after the phase, or with a non-recording call.

---

## 4. The stop rule and registration can be bypassed, and verdicts are not mechanised

### 4a. BUG / TEST GAP: phase (b) runs in a different process from phase (a)

The request's phase (b) command is `--phases latency,host,incumbent`.
- In that process `anyFail` starts false, so the harness's own stop rule (`125:326`) guards nothing.
- More importantly, the plans being timed were created in this new process, and their algorithm identity (A2) is **never checked in the process that is timed**. Yet "If A2 fails, A4 to A6 are void".

Fix:
- The timing phases should always run identity in-process first and refuse to time if it fails.
- The algorithm records should be written into the phase (b) JSON.

### 4b. Inconsistency: step (a) of the stop rule includes A7, but the code runs capture after all timing

The stop rule (chapter line 135) places A7 in step (a). In `125:452` the capture phase runs after every timing phase.

### 4c. TEST GAP / gameable: there is no frozen evaluator for A1 to A8

- The harness computes `method_valid` and booleans for A1 to A3 and A7.
- It does **not** compute the A4 verdict (ratio ≤ 1.05 in each batch), the A5 verdict (upper bound < 1 µs in all three batches, UNDECIDED rules), or the A6 verdict (p10–p90 non-overlap).
- `117_collect_results.py` has no `lt_projection` support (the request admits this in section 4.3).
- The verdict logic will be written after the data exist. That is the moment pre-registration is meant to exclude.

Fix: write and freeze the evaluator, with synthetic-row self-tests (as `117` does), in the freeze commit.

### 4d. Criterion flaw: the A5 null control gets harder to pass as precision improves

"Its interval must contain zero" (chapter line 91, `125:400`).
- With 600 paired groups, a real but irrelevant difference of a few tens of nanoseconds between two `DirectLt` instances excludes zero. Two handles and workspaces at different addresses could plausibly produce one. A5 then becomes UNDECIDED.
- Conversely, a very noisy method passes the null control trivially.
- The positive controls compare point estimates only (`125:401`), so a noisy method can recover 0.5 ± 0.15 by luck.

Fix: use an equivalence margin for the null control, for example |CI| within ±0.1 µs, and CIs for the controls.

### 4e. A4 has no verdict below 0.97

A ratio below 0.97 "triggers an identity audit", but no verdict is defined.

Also, A4 says "warm weights" while section 42.6 says "weights cold". The mode is called warm and the weights are cold. NIT.

---

## 5. Dispatcher (120 and 121)

### 5a. BUG: a failed workspace allocation is cached forever as a null pointer

- `120:121-123`: `alloc_workspace` can return `nullptr`, and `121:103` does so when `cudaMalloc` fails. The pair (key, stream) is then cached with `ws = nullptr`.
- Every later call passes `nullptr` with 32 MiB to `cublasLtMatmul`. Depending on the library, that is an error on every call or a kernel using a null workspace. It is never retried.

The most likely trigger is section 5b.

### 5b. BUG / CLAIM OVERSTATES: capture safety is a precondition, not something the code enforces

Chapter rule 5 (line 37) says "a captured call performs no allocation".
- That holds only if the caller warmed exactly that (key, stream) eagerly first.
- The first call on a new stream inside a capture calls `cudaMalloc`. In Global or ThreadLocal mode that is a capture-unsafe call: it fails and invalidates the capture. Section 5a then poisons the entry permanently.
- `create()` and `cudaMalloc` run under the dispatcher's global mutex. A first call on thread B can therefore break a Global-mode capture running on thread A. PyTorch uses Global mode.
- A7 (`125:454`) pre-warms the exact stream it captures on, so it cannot detect any of this.
- A3 checks plan creations during capture, not workspace creations.

Fix:
- Check `cudaStreamIsCapturing` and refuse to plan or allocate, with an explicit status.
- Add `workspaces_created` to the A3 and A7 checks.

### 5c. BUG: API failures are cached as "unsupported"

`build_lt_plan` (`121:37-74`) returns false both for "no algorithm found" and for any API failure (descriptor create, `ALLOC_FAILED`, `NOT_INITIALIZED`). The dispatcher caches that `nullptr` permanently (`120:114`).

A transient error becomes a permanent fallback, or `UNSUPPORTED`. That contradicts rule 4's "tested, not assumed". Return a tri-state.

### 5d. NIT / BUG

- `121:90`: `create()` calls `cudaSetDevice(g.device)` and never restores the caller's device. It also uses a single handle for any `g.device`.
- With `--default-stream per-thread`, stream handle `0` from two threads refers to two different streams that share one workspace.
- A captured graph keeps raw workspace pointers that the dispatcher's destructor frees. Replaying it afterwards is a use-after-free.
- One 32 MiB workspace per (key, stream) is wasteful. Each tiny fixture key costs 32 MiB, roughly 1 GB across the correctness phase. Workspace per stream would be equally safe, because work on one stream runs in order.
- The `HLT_CHECK_LT` macro (`121:18`) is unused.

### 5e. Verified correct

- The operand and layout mapping: A = W as a [K×N] column-major matrix with ld = K and transa = T; B = x as [K×M] with ld = K; C = D = y as [N×M] with ld = N.
- The alignment wiring (A ← al.w, B ← al.x, C and D ← al.y).
- The reduction mask: NONE = 0, COMPUTE_TYPE = 2, which excludes INPLACE = 1 and OUTPUT_TYPE = 4. OUTPUT_TYPE also reduces in BF16, and the chapter mentions only INPLACE.
- beta = 0 with C == D.
- The lock covering both the plan lookup and the workspace map, with `run()` outside the lock.

`DirectLt` (`125:85-111`) ignores every `SetAttribute` return code. If one fails, the direct arm searches with defaults while the hammer arm reports failure. NIT.

### 5f. TEST GAP: A7's two-stream test is vacuous if the chosen algorithm uses no workspace

If the D1 algorithm has `workspaceSize == 0` or split-K = 1, sharing a workspace cannot race, and the test proves nothing about rule 3.

The record is logged in the identity rows, but the A7 verdict ignores it. Report A7's stream part as "not exercised" in that case, or force a split-K shape.

---

## 6. The GPU harness (125): other first-run issues

- **Incumbent check is half vacuous.** Under ReLU, every element with a negative reference is checked only for being zero, which is roughly half of them (`125:432`). The incumbent's error on y is therefore not reported, only its error on relu(y). The chapter's "its error is reported" should say this. It also does extra epilogue work (a bias load), which is negligible. The handling is otherwise honest.
- **Residual L2 across arms.** `lt_shapes.hpp:123` and chapter line 84 say "each call finds its weights cold". In the ABBA order (`125:349`), H(w0) runs immediately after D(w0), and D(w1) immediately after H(w1). With 112 MiB of weights against the L2 size, the residual is probably small under streaming eviction, and the order is symmetric (each arm gets one first touch and one second touch per repetition). The claim is stronger than what is controlled. NIT.
- **Dead or unchecked code.** `DirectLt second` (`125:367`) is never used. `dl2.init` (`125:374`) is unchecked; if it fails, the null control times a failing call. Plan-creation ("first-call") timing (chapter line 95) and the cold-L2 P1 view (chapter line 84) are **described but not implemented**. The request admits the cold view, not the first-call timing.
- **Capture node parameters.** `cudaGraphKernelNodeGetParams` on cuBLASLt nodes launched through the driver or with `cudaLaunchKernelEx` cluster attributes is a plausible first-run `CK` exit (3) point. I am not sure of the outcome; check it on the stub before the run.
- **Memory.** About 940 MB of BF16 weights, 1.88 GB of FP32 copies, a 117 MB FP32 output buffer, and roughly 1 GB of per-key workspaces. Fine on 80 GB; nothing will run out of memory.

---

## 7. Rematerialization (110)

### 7a. The traffic counts are correct, but the label is not

I derived them by hand under the stated model (separate Sum kernel, one read per distinct full-size input per kernel, one write per full-size output, scalars free):
- **help:** materialise 3 + 1 + 3 = 7; recompute 2 + 3 = 5.
- **tie:** 4 + 1 + 2 = 7; 3 + 4 = 7.
- **lose:** 5 + 1 + 2 = 8; 4 + 5 = 9.

The rule's decisions agree: 4 < 5, 6 < 6 false, 8 < 7 false.

But `planTraffic()` is a **model**, not a measurement. The chapter calls it "*Measured* by the generator itself" (line 121), which is CLAIM OVERSTATES; it should be *derived (by program)*. Also, "they agree with the corrected hand derivation" is post hoc: the hand count was corrected after the program disagreed with it.

### 7b. The forced-mode legality argument is sound

Force bypasses only `profitable`. The size, budget, output and Sum guards are each covered by a case and a mutation.

### 7c. BUG and wrong design: the "known defect" is undefined behaviour, its description is wrong, and its scope is wider than stated

The defect is real. Where it happens: `hammer_core.hpp:345` runs `out.addBinary(n->op, externalInputs[0], externalInputs[1], ...)` when a single-step node has both operands deduplicated to one external input, so `externalInputs.size() == 1` and index 1 is **out of bounds**.

Verified behaviour:
- `-D_GLIBCXX_ASSERTIONS`: the generator **aborts** with `Assertion '__n < this->size()' failed`.
- `-fsanitize=address`: `heap-buffer-overflow in boundedReductionFusionPass`.
- At `-O0`, `-O1` and `-O2` it happens to read a stale `Value` and gives 0.124837.

So:
- The chapter's mechanism, "the fused node reads the first external input in place of t" (line 127), is an observation of one UB outcome, not a property of the pass.
- The case's assertion that the defect "must still be present" (`110:428-430`) checks that UB keeps producing a nonzero difference. Any change of allocator, hardening flag or compiler can flip it or crash the generator. `planTraffic()` (`110:415`) also runs the fusion pass on this graph and triggers the UB a second time.
- **Scope is wider than stated.** `y = a*a` with `a` a plain Input hits the same overflow (ASan, `sq.cc`). The condition is any single-step binary node whose two operands are the same external value, not only "materialised t used twice".

Better design:
- The generator should detect the pattern **structurally** before calling the pass, and refuse to emit such a plan, including any future forced-materialise arm.
- It should record the defect as a documented limitation, or run the reproducer in a subprocess under ASan expecting the error. It should not assert a UB value.

### 7d. TEST GAP: the "equivalent mutant" "count a repeated input once per use" is not equivalent

It is equivalent only because no test graph contains a plain binary node that lists the same input twice. Once the UB above is fixed, such nodes exist (the `addBinary(ext0, ext0)` shape). This is a missing test, not an equivalence.

---

## 8. 64x128 tile (114)

### 8a. The kernel indexing checks out

- A load: tid < 128, aRow = (tid>>1)&63, aK ∈ {0,4}. That is 128 float4 loads covering 64×8.
- Transposed shared-memory stores are conflict-free: the offset 4·68 ≡ 16 (mod 32) separates the two aK halves.
- B tile: 8×32 float4 loads.
- Compute rows ty·4+i and columns tx·4 and 64+tx·4 match the epilogue mapping.
- Float4 shared reads are 16-byte aligned (row pitch 68 floats).
- The single-barrier double buffer is safe, because the write to `nx` follows the barrier that ended the reads of `nx`.
- K and N tails are guarded given K % 4 == N % 4 == 0. Misaligned or odd shapes fall back to the scalar t128x128 kernel.
- The equivalent `&63` mutant really is equivalent.

### 8b. CLAIM OVERSTATES: "160 runs, 0 failed" mostly exercises other kernels

Of the 160 runs, only **14** execute the new kernel: 16 shapes × aligned, minus 2 shapes whose K or N is not a multiple of 4. The misaligned half runs the old scalar fallback. This matches the mutation log, "14 of 160 failed".

The coverage is adequate for indexing. Say 14.

### 8c. BUG in reasoning: the prediction's falsification rationale is wrong

Chapter line 101 derives that pure underfill gives time ÷ 2, a ratio of 0.5 (64 → 128 blocks with half the work each).

Line 103 then says a ratio below 0.60 "would mean the old kernel lost more than underfill explains". That is false: anything in [0.5, 0.6) is fully explained by underfill with a smaller per-SM loss than guessed. Only a ratio below 0.5 exceeds underfill.

Keeping 0.60 as a pre-registered edge of the band is fine. Correct the interpretation.

---

## 9. Mutation suite (118)

### 9a. TEST GAP: generator mutations have no baseline, and any nonzero exit counts as caught

`one_gen` (`118:141-162`) counts any nonzero exit, and a timeout ("generator hung", `118:160`), as caught. The suite never runs the **unmutated** generator under its own settings (`-O1`, `--v1-sizes 256,259`).

I checked by hand: it exits 0 today. But the generator contains a live heap overflow (section 7c), so a mutation that merely perturbs heap layout could be "caught" by a crash unrelated to the rule.

Fix: add a baseline run, and require a `FAIL` line rather than just a nonzero exit.

### 9b. Two mutations are counted as caught through the crash path, not by an assertion

- "lt: the transpose flags are swapped" → `CRASH@rc=-11`.
- "lt: m and n are swapped" → `CRASH@rc=-6`.

The stub read out of bounds. The mapping unit test (`124:88`) would have reported FAIL, but the crash discarded the output, and the suite counts any crash (`118:122-123`). Run `124` under ASan, or make the stub bounds-check its accesses, so that these are caught by an assertion.

### 9c. Covered elsewhere

The equivalent operand-roles mutation is in section 2d. The absence of any mutation of `121` or `125` (`test_for` maps `121_*` to a test that does not compile it) is in the same section.

### 9d. NIT

The request says the full suite takes "about 25 minutes"; the chapter says "about 45 minutes".

---

## 10. Chapter text: other labels and claims

- Line 33 says the harness logs the algorithm record "(ID, tile, stages, split-K, reduction scheme, swizzle, custom option)". That record is insufficient on Hopper (section 2a).
- Line 46 says the tie fixtures are padded "so that they test the library path and not the fallback". The harness dispatcher has **no fallback** (`125:226`), and a refusal still passes (section 1c).
- Line 54 says "the dispatcher driven ... on every fixture". It is 12 of 13 (section 1d).
- Lines 37 and 38 present design rules 5 and 6 as properties. Rule 5 is a caller obligation (section 5b).
- Line 95 describes first-call timing and line 84 a cold view. Neither is implemented (section 6).
- Prose numbers with units:
  - "112 MiB" and "32 MiB" (lines 21, 33) and "91 percent" (line 101) are configuration, derived or Chapter 41 values, so they are defensible. They sit outside result blocks.
  - The A5 thresholds are spelled out ("one microsecond", "fifteen hundredths of a microsecond"). The lint in `verify_part8.py:102` matches digits only, so these pass it by construction. Registered thresholds are fine to state; say explicitly that they are proposed constants rather than relying on spelling. NIT.

---

## 11. What the plan should have included

1. A bit-exact integer fixture at P1, D1 and D2 through the registered key (section 1b).
2. Accounting that separates ERROR from UNSUPPORTED, plus "aligned tie fixtures must be served or the RNE hypothesis is UNDECIDED" (section 1c).
3. Algorithm identity by `memcmp` of `algo.data`; kernel identity by function; non-empty capture required (section 2).
4. No instrumentation in timed paths (section 3).
5. Identity and algorithm records in every process that times anything (section 4a).
6. A frozen, self-tested evaluator for A1 to A8 committed with the registration (section 4c).
7. An equivalence-margin null control and CIs on the positive controls (section 4d).
8. A capture guard and a non-cached allocation failure; `workspaces_created` included in A3 and A7 (section 5).
9. Rulings registered in advance for FTZ and subnormals, and for the sign of zero (section 1d).
10. A clock or thermal exclusion rule. `clocks.csv` is recorded, but no rule says what a throttled batch means.
11. A structural guard for the self-use pattern instead of asserting UB (section 7c).

---

## Summary (ranked)

1. **Registered-shape correctness cannot fail on the errors the design worries about.** At K = 4096 the tolerance allows a median of about 9 BF16 ulps. A BF16-partial split-K reduction (the excluded INPLACE/OUTPUT_TYPE case) and output truncation are both accepted (probe output). The RNE evidence comes from 4x8x16 fixtures that are likely served by a different algorithm. And `125:261-267` counts refused **and errored** fixtures as correct, so A1 can pass with the tie fixture never run. Fix: an exact-integer fixture at each registered shape; ERROR fails; an unserved tie fixture makes the hypothesis UNDECIDED.
2. **A2 identity is weak.** The algorithm record omits `CLUSTER_SHAPE_ID` and `INNER_SHAPE_ID`, which matter on Hopper. The kernel-sequence check ignores the kernel function and passes on empty captures, because capture statuses are ignored.
3. **The timed hammer arm includes harness bookkeeping.** `hcall` adds a `std::set` insert and a second key computation on every timed call. That biases A5 against Hammer by a material fraction of the one-microsecond gate.
4. **The stop rule and A2 are not enforced in the timing process,** because phase (b) is a separate invocation. There is **no frozen evaluator** for the A4, A5 and A6 verdicts, and the collector has no `lt_projection` support. The null control's "interval contains zero" rule fails as precision rises.
5. **The y = t*t "known defect" is a heap buffer overflow** at `hammer_core.hpp:345`. I verified it under `_GLIBCXX_ASSERTIONS` (abort) and ASan. The chapter's description of the mechanism is one UB outcome, and the same overflow is hit by `y = a*a` on a plain Input. Asserting that the defect "must remain present" asserts UB. Replace it with a structural guard.
6. **Dispatcher defects.** A failed `cudaMalloc` (for example the first call on a new stream inside a capture) is cached as a null workspace forever. Capture safety is a caller precondition that A7 cannot test, and allocating under the global lock can break another thread's Global-mode capture. API errors are cached as "unsupported".
7. **The CPU proof of the mapping covers the stub, not `121`.** `run()` ignores `LtArgs` and hard-codes the operand roles, so "ltArgs is the only place" is false and the operand-roles mutation is equivalent for the real backend. A7's two-stream test is vacuous if the algorithm uses no workspace.
8. **Smaller items.**
   - The rematerialization counts 7/5, 7/7 and 8/9 are correct by hand, but they are model output labelled "measured".
   - The 64x128 kernel indexing is correct, but only 14 of the 160 shim runs exercise it. The rationale "below 0.60 means more than underfill" is wrong, since pure underfill gives 0.5.
   - Some fixtures are vacuous: cancellation, signed zero, and an unregistered FTZ ruling.
   - Generator mutations have no baseline and count any crash or hang as caught.
   - The cold-L2 view and first-call timing are described but not implemented.
