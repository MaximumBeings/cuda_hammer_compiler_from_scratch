# Chapter 40: Reading the Results, and the Limits of the Claim

<!-- hammer:figure:opener-40:start -->
<figure class="chapter-figure" markdown="1">

[![Reading the Results, and the Limits of the Claim](../images/openers/40.svg?v=aff580f30bc9)](../images/openers/40.svg?v=aff580f30bc9)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-40:end -->

Chapters 35 through 39 built the instruments. This chapter says how to read what they will produce: which outcome supports which sentence about CUDA Hammer, which does not, and what the book should change in response. It is written before the data on purpose, so that the interpretation cannot drift toward whatever the data turns out to be.

!!! success "H100 execution — November 28, 2026 (US Eastern)"
    Three corrected full runs on one RunPod H100 SXM are archived in the [execution dataset](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-sxm). Each run captured 124 CUDA rows, 140 Python rows and 27 GEMM rows. The same four Chapter 18 reduction rows failed correctness in each run; Python, GEMM, v2 and hand-written rows passed. The displayed tables use the first corrected run (`run2`), selected by execution order, with all repeat tables preserved. No B200 result is implied.


## 40.1 From Outcome to Sentence

| If the committed results show | The book may say | The book may not say |
|---|---|---|
| `fused_v2` <= 1.10x `hand_fused` on every workload at the decisive sizes (`n >= 2^26`), in three agreeing runs | "Within 10 percent of well-written hand CUDA on these workloads, on this GPU" | "Matches hand CUDA" in general; "beats" |
| the same, except `diamond` is about 1.5-1.7x behind | the sentence above, **plus** "loses on `diamond` because the fusion pass materializes `t5`; recomputation would close the gap" | that the backend is the cause |
| `fused_v2` ahead of `hand_fused` on a workload | the measured ratio, with the p10-p90 spread, and the *mechanism* the generated code has that the hand kernel lacks (read the two sources) | that the compiler is "faster than experts" without that mechanism |
| `fused_v2` well behind `hand_fused` on `chain8` | that the v2 backend has a defect or an unmodelled cost, which must be diagnosed (check the resource table, the grid cap, alignment) before any claim is made | any claim about fusion |
| `fused_v1` failed its correctness check at large `n` | that Chapter 18's per-element atomic summation is numerically inadequate at that size (Section 36.1's simulation confirmed on the GPU), with the error the harness recorded; the row is labelled `V1-FAILED`, C3 is UNDECIDED there, not a measured speedup | that the v2 backend is faster than a correct v1 |
| `fused_v1` close to `fused_v2` | that Section 36.1's cost hypotheses were not confirmed on this GPU; the chapter text is rewritten to say so | that the Chapter 36 backend "fixes" Chapter 18 |
| `fused_v2` ahead of `torch_compile` | the ratio, per workload and size | a general statement about TorchInductor |
| `torch_compile` or Triton ahead on `diamond` | that they recompute a cheap producer and Hammer does not | anything softer |
| a competitor row failed to run | the error text, and that the comparison is incomplete for that system | any ranking against it |
| a Hammer GEMM row is the only GEMM row that fails correctness | that the harness has a bug to find first | any GEMM comparison |
| GEMM: Hammer at a small fraction of best FP32 | that a compiler without pipelining or tensor cores is far from the libraries, with the number | that GEMM is "handled" |

Two principles run through the table. A result is reported at the precision the data supports (a ratio with a spread, not "about the same"). And a *mechanism* accompanies every win, because a win with no explanation is more likely to be a measurement artifact than an insight.

## 40.2 What a Win Would Not Prove

Even the best realistic outcome supports a narrow claim.

- **The workloads are chosen.** Four elementwise and reduction graphs with FP32 vectors are the shapes CUDA Hammer's six ops can express. They are not LayerNorm over a matrix, attention, convolution or anything with a real layout problem. A moat built on these four is a statement about *this class*.
- **One GPU per run.** An H100 result and a B200 result are two results. Memory systems, L2 sizes and clock behavior differ, and a result on one does not transfer to the other without being measured.
- **The baselines are ones the author wrote.** The hand-written ceiling is a careful but fixed point; a better CUDA programmer might beat it, and the Triton and cuTile kernels were written without those systems' autotuners beyond a four-point sweep. A reviewer who thinks the baselines are weak is entitled to say so, and the sources are in the book so they can improve them and rerun.
- **Memory-bound workloads leave little room.** When the right answer is "move the minimum bytes at full bandwidth", most competent systems converge on one answer. A parity result there is good news about the compiler and weak evidence of a *moat*, which is a lead that is hard to copy.

- **The byte model is a model.** It ignores L2 reuse between the kernels of one plan, DRAM write-back of the previous repetition's output, and gaps between kernels. The harness removes the worst of the second (read-based flush) and the host-side part of the third (spin kernel), and decides claims at sizes where L2 holds a small part of a plan's data, but the measured ratios will not equal the modelled ones, and the tables, not the model, are the result.
- **One process per harness, one input per size.** Systems are compared across separate processes (Section 38.5), with fixed-order, back-to-back repetitions; clock and thermal drift can correlate with system identity. Three runs per GPU and the recorded clock state are the mitigation, not a cure.

## 40.3 What Each Loss Would Motivate

The book's compiler can only improve where the benchmark exposes a cause. The prediction register of Chapters 37 and 38 points to three.

1. **Recompute versus materialize.** On `diamond`, the 5-versus-3 float gap is a compiler decision. A cost-model-driven choice in the fusion pass, recomputing a cheap elementwise producer chain when that moves fewer bytes than storing it, would remove the gap. It also belongs in the book's own discussion of fusion, because Chapter 16 currently treats "two consumers" as a hard boundary.
2. **A tuning search over the backend's fixed parameters.** Block size, blocks per SM and the vector width are constants in Chapter 36. Chapter 23's autotuner is the tool; the benchmark's per-config reporting for Triton and GEMM is the model for how to evaluate it fairly.
3. **A real matrix-multiply path.** Chapter 39's gap, if it is as large as expected, is a statement that a compiler needs a tensor-core mainloop and layout system, not a better epilogue.

Each of these is a testable change with a pre-existing benchmark to measure it. That is the value of this part independent of the first set of numbers.

## 40.4 Known Gaps in This Part, Stated Up Front

A review of an earlier draft of Part 8 found and this version fixed: a correctness check that could not see diamond's elementwise half or meancenter's mean at large n (now small-n probes, a non-zero-mean input and a sum-of-terms tolerance), a timed window that leaked host enqueue time and L2 write-back (now a spin kernel and a read-based flush), a fixed eight-blocks-per-SM grid that left a tail wave (now occupancy-sized), a ceiling and roof that shared Hammer's launch heuristic (now independent and swept), a run script that stopped at the first failing row (now it records every status and always collects), and prose that overclaimed (corrected in place). These remain open, and none is hidden:

- no ablation of the five backend changes one at a time (only v2 against v1 as a whole);
- no deterministic-reduction mode, and no recompute-versus-materialize pass; both are compiler work this part motivates but does not do;
- no single-process comparison with the Python systems, no interleaved or randomized repetition order, and no automatic median-of-three-runs in the collector (the rule is stated in Section 35.1 and applied by hand);
- the Triton reductions are simple (Section 38.5), `torch.compile` runs in default mode, and these baselines do not exhaust the optimizations available to those systems;
- the GEMM comparison has a confounded fusion pair, a top-one cuBLASLt heuristic, no unfused Hammer GEMM row and CUTLASS 2.x kernels only (Section 39.5);
- the shim cannot find GPU memory-ordering bugs. The GPU harness now also uses one-block correctness-only grids at both vector-aligned and ragged sizes, forcing repeated grid-stride iterations before restoring occupancy-sized grids for timing. These checks complement the shim; they do not prove arbitrary kernel correctness.

## 40.5 The Reproduction Contract

Anyone can check a result because everything that produces it is in the repository and byte-checked.

- **Compiler under test**: `hammer_core.hpp` and `hammer_backend_v1.hpp` are byte-identical to Chapter 18's listing (`tools/verify_part8.py` re-extracts and compares).
- **Environment**: `environment.txt` records the GPU, driver, `nvcc`, clocks and git commit, and whether the working tree was dirty.
- **Inputs**: deterministic generators, identical on every machine (CUDA side); the Python side states its own generator.
- **Correctness**: the CUDA plan harness and Python runners check the second of two consecutive runs before timing. CUDA plan buffers and persistent Python output/scratch buffers start as NaN. The GEMM harness checks sampled output positions after a NaN-prefilled launch; it does not exhaustively validate the whole matrix. NaN and Inf in the checked values fail.
- **Tables**: produced by `117_collect_results.py` from the JSON, never typed. A table in a chapter that cannot be regenerated from a committed file is a defect.

A reader who does not trust the author's numbers can rerun `run_part8_benchmarks.sh` on their own GPU, commit the output beside the original, and the verifier accepts both.

## 40.6 Results Summary

<!-- results:summary:begin -->
<!-- results-source:validation/part8/results/h100-sxm/run2/tables_summary.md -->
### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0658 | hand CUDA, best fused | 0.0658 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, no fusion, v2 backend | 0.4634 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, fusion + Chapter 18 backend | 0.0873 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0658 | Triton (best of its configs) | 0.0652 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0658 | torch.compile | 0.0652 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0658 | cuTile | 0.0654 | 1.00x | PASS |
| C1 | sumchain | 16777216 | no | 0.0500 | hand CUDA, best fused | 0.0499 | 1.00x | PASS |
| C2 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, no fusion, v2 backend | 0.2891 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0500 | Triton (best of its configs) | 0.0520 | 0.96x | PASS |
| C5 | sumchain | 16777216 | no | 0.0500 | torch.compile | 0.0511 | 0.98x | PASS |
| C6 | sumchain | 16777216 | no | 0.0500 | cuTile | 0.0904 | 0.55x | PASS |
| C1 | meancenter | 16777216 | no | 0.0736 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0736 | CUDA Hammer, no fusion, v2 backend | 0.0784 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0736 | CUDA Hammer, fusion + Chapter 18 backend | 29.5941 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0736 | Triton (best of its configs) | 0.0735 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0736 | torch.compile | 0.0717 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0736 | cuTile | 0.1216 | 0.61x | PASS |
| C1 | diamond | 16777216 | no | 0.1232 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, no fusion, v2 backend | 0.3739 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1232 | Triton (best of its configs) | 0.0731 | 1.69x | FAIL |
| C5 | diamond | 16777216 | no | 0.1232 | torch.compile | 0.0719 | 1.71x | FAIL |
| C6 | diamond | 16777216 | no | 0.1232 | cuTile | 0.1233 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8115 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3359 | 0.80x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | 0.2622 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | 0.2584 | 1.04x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | 0.2625 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1788 | hand CUDA, best fused | 0.1775 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, no fusion, v2 backend | 1.1270 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1788 | Triton (best of its configs) | 0.1777 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1788 | torch.compile | 0.1805 | 0.99x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1788 | cuTile | 0.3374 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2783 | hand CUDA, best fused | 0.2750 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2783 | CUDA Hammer, no fusion, v2 backend | 0.2821 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2783 | CUDA Hammer, fusion + Chapter 18 backend | 118.1630 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2783 | Triton (best of its configs) | 0.2705 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2783 | torch.compile | 0.2686 | 1.04x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2783 | cuTile | 0.4642 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4706 | hand CUDA, best fused | 0.2755 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4706 | CUDA Hammer, no fusion, v2 backend | 1.4412 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4706 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4706 | Triton (best of its configs) | 0.2702 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4706 | torch.compile | 0.2702 | 1.74x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4706 | cuTile | 0.4703 | 1.00x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C1 | parity with hand-written fused CUDA | FAIL (1 of 4 required rows failed) |
| C2 | fusion pays (fused faster than unfused, same backend) | PASS (3 of 3 required rows) |
| C3 | the new backend pays (v2 faster than Chapter 18's, both fused) | UNDECIDED (2 of 4 Chapter 18 comparison rows failed correctness; no speedup is measurable there) |
| C4 | parity with Triton (best of its configurations) | FAIL (1 of 4 required rows failed) |
| C5 | parity with torch.compile | FAIL (1 of 4 required rows failed) |
| C6 | parity with cuTile | PASS (4 of 4 required rows) |
<!-- results:summary:end -->

## Chapter Summary

The H100 runs support a narrow conclusion: fusion helps these graphs, while materializing the shared producer leaves Hammer behind on diamond. The original prediction of that loss held. C1, C4 and C5 fail because of diamond; C2 and C6 pass in these runs. C3 remains undecided where the v1 output is wrong. C7 is descriptive, with no speed pass threshold: the GEMM tables show Hammer behind the tested library kernels. These are results for this host, these shapes and these baselines, subject to the gaps in Section 40.4.

## Self-Check Questions

1. A run shows `fused_v2` 1.06x behind `hand_fused` on `chain8` and 1.62x behind on `diamond`. State, in Section 35.1's vocabulary, the status of C1, and write the one sentence the book may print.
2. Why must a reported win be accompanied by a mechanism?
3. Give two reasons a parity result on these four workloads is weak evidence of a moat.
4. You rerun the harness on a different GPU and get a different ranking on `meancenter`. Where in the repository does that result go, and what does it do to the first GPU's result?

## Where We Go Next

Part 8 ends with reproducible H100 measurements. A recompute-versus-materialize pass is a motivated next experiment, not an improvement included in these results.

## Worked Solutions

1. C1 fails as stated, because its pass condition covers every workload and `diamond` is outside parity. The book may print: "CUDA Hammer is within 1.10x of hand-written CUDA on `chain8` (1.06x) and behind on `diamond` (1.62x), where the fusion pass materializes an intermediate that the hand kernel recomputes." (The numbers in this solution are an exercise, not results.)
2. An unexplained win is as likely to be a defect in the measurement or the baseline as an insight. A mechanism visible in the two sources (a missing vector load, an extra pass) can be checked by reading code and by an ablation.
3. The workloads are memory-bound, so most competent systems converge on the same bandwidth-limited time, and they are the four graphs CUDA Hammer's ops can express, so a lead is not evidence about harder shapes.
4. Into its own directory under `validation/part8/results/<host>/`. It does not change the first GPU's result; the two stand side by side, and a chapter that discusses the ranking states which GPU each sentence is about.
