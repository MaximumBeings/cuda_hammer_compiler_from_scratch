# Validation Status

The November 20, 2026 independent re-audit found 12 further defects after the first publication, including a constant-folding heap overflow and incorrect generated constants. All 12 have been corrected. [The second-pass correction record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/main/SECOND_PASS_CORRECTIONS.md) links implementation changes, actual results and remaining limits. Passing ordinary exit-code checks was insufficient; current checks include sanitizer and deliberate-failure regressions.

## November 20 follow-up publication audit

A fresh follow-up reran all **78 host lessons with sanitizers**, 21 foundations regressions, 15 local case-study acceptance/calibration checks, all 12 application safety drivers, and five C++ code-generation/JIT/numerical regression programs. All passed on native macOS. The built-site checker additionally checks relative HTML links, assets, anchor targets and duplicate IDs across all 44 generated HTML pages (43 content pages plus the 404 page).

The follow-up repaired incomplete fresh-machine setup instructions, removed stray editing instructions, supplied the missing `c` input in three shared-value diagrams, and added soft wrapping for syntax-highlighted code. GPU-runner regressions now reject overwriting existing evidence and prevent sanitizer checks against stale child executables after driver failure. Those regression tests simulate process outcomes; they are not fresh device tests. A Linux/macOS workflow now gates publication on host and publication checks. A final benchmark check also corrected Chapter 22’s unconditional timing conclusion; the revised driver was compiled and run with sanitizers and its actual stdout is shown on that page. Instrumented timings are identified separately from optimized historical timings.

The [follow-up record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/blob/main/FINAL_REVIEW_2026-11-20.md) and [captured evidence](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/final-followup-2026-11-20) preserve the scope. No GPU instance was used or provisioned for this follow-up. The changed CUDA generators still need the fresh device rerun described below.

## Current local correction-pass checks

- **78/78 standalone host C++ drivers pass** native macOS/Apple Clang builds with AddressSanitizer, UndefinedBehaviorSanitizer and float-cast-overflow instrumentation. Generated child programs are exercised but are not automatically sanitizer-instrumented by that driver sweep.
- **38/38 foundations examples** also pass an independent sanitized run, including the formerly failing complete constant-folding example. **21 focused foundations regression suites** pass.
- Four targeted systems regressions also pass with ASan/UBSan. JIT regressions reject diagnostic and silent compiler failures with an existing library, preserve the prior artifact, and promote only a successful staged build. Successful compiler warnings remain diagnostics rather than false failures.
- Float-literal and comparison-output tests preserve nine finite bit patterns, including subnormal/negative zero. The formerly incorrect generated calculation now returns **10 for `1e8 * 1e-7`**. CUDA-source text is checked locally; device code was not freshly compiled or executed in this pass.
- Fifteen local NumPy/AST acceptance/calibration checks pass; application safety and actual-body-budget regressions pass across standalone copies. Adapters test failure wiring, not unavailable framework compiler internals.
- **17 negative coverage cases pass**: host, GPU, foundations and publication validators reject missing/empty manifests, absent inputs and incomplete expected coverage.
- All **108 actual source files** match their embedded listings. All **159 SVG diagrams** retain the shared deep-blue 760-unit canvas and accessible labels. Strict MkDocs and local publication checks pass. The previous displayed count of 109 included a cache directory, not an additional source file.

Current evidence is under [second-pass fixes](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/second-pass-fixes). Native sample stdout was refreshed where code changed. Timings, random-library details and compiler IR need not be byte-identical across platforms.

## Earlier Linux/A100 baseline — not rerun for the changed CUDA generators

The earlier `69a3b19` validation used an **NVIDIA A100-PCIE-40GB**, driver 580.105.08 and CUDA toolkit 12.8. The runs below were actual executions, but they preceded the latest literal, JIT and fusion-budget corrections. **The GPU stayed off during the correction pass; the modified CUDA generators have no fresh device run.** The unchanged Triton kernels retain their matching source-hash evidence for the stated cases.

| Check | Result | Scope |
| --- | --- | --- |
| GCC/Linux host lessons | **78/78 passed** | All actual standalone C++ sources; macOS archive metadata is excluded as non-source. |
| Foundations regressions on Linux | **5/5 passed** | GNU g++ 13.3 with undefined-behavior and float-cast sanitizers. |
| Generated CUDA programs | **3 drivers, 4 numerical cases passed** | Elementwise, reduction, and capped/uncapped full-graph variants compared with their interpreter. |
| Direct CUDA diagnostics | **12 clean runs** | Memcheck, racecheck and synccheck on each of the four generated executables. Earlier uninstrumented wrapper attempts are explicitly superseded. |
| Triton attention and int8 dot | **12 numerical checks passed** | Six attention cases including incomplete KV tiles; six random/extreme int8 cases against independent references. |
| Triton memory check | **0 errors; exit 0** | All 12 cases rerun under Compute Sanitizer memcheck. This is not a claim of separate Triton racecheck/synccheck runs. |
| Framework CPU probes | **10 passed** | JAX/PyTorch/NumPy examples on the installed versions. TVM is not installed. |
| Fresh Triton AOT examples | **2 passed** | Attention and quantized-dot compiler dumps; separate from their numerical GPU tests. |

The attention comparison's largest observed absolute error was approximately **2.38e-7** against a float64 reference; its stated test tolerance was 3e-5. No device timing or speedup is inferred from these correctness tests.

The instance had Python 3.12.3, PyTorch 2.7.0, Triton 3.3.0, NumPy 1.26.4 and JAX 0.6.0. Historical book transcripts may target different versions. Optional introspection was guarded where the installed PyTorch lacked a newer API; no claim of an exhaustive framework-version compatibility sweep is made.

Actual commands, device metadata, numerical output, sanitizer summaries and source hashes are retained in [GPU code-generation logs](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/accuracy-fixes/gpu), [A100 case-study logs](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/accuracy-fixes/a100-case-studies), and [Linux host records](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/linux-host). These historical results supersede the original no-device diagnostics for their exercised revision and cases; they do not validate later CUDA-generator changes.

## Part 8 (benchmarks) — H100 execution recorded

Recorded under `validation/part8/`: generator output and interpreter fusion checks, CPU execution of every generated and hand-written kernel (118/118 plan runs at four sizes including two small probe sizes; GEMM 9/9), a 26-mutation suite (the new rerun is under `validation/part8/review-2026-11-28/`) (`118_mutation_suite.py`) in which every deliberately broken kernel is caught, `nvcc` builds for `sm_80` and `sm_90` (compile-only here), Triton 3.9.0 compilation of the Python-side kernels to `sm_90`, and a collector self-test. `tools/verify_part8.py` enforces provenance and that no chapter quotes a GPU rate without a committed results file. These authoring-time compile-only captures are supplemented by the three full H100 executions below, including the library and Python paths.

## Part 8, Chapter 41 (post-hoc changes) — H100 execution recorded

Recorded under `validation/part8/posthoc-2026-11-29/`: the generator's held-out rematerialization checks and no-op proof, CPU execution of every generated plan including the rematerialized `diamond` plan (bitwise identical to `fused_v2` on the shim), the GEMM shim run with NaN canaries around every operand (including shapes that select the 128-bit kernel), an extended mutation suite (the new rematerialization and GEMM mutations are caught), `nvcc` builds for sm_80 and sm_90 with `ptxas` resource and SASS counts for the new GEMM kernel, and the collector's synthetic self-test. Those original captures are compile/CPU evidence. Three later full H100 runs, the memory-checker probes, Inductor output and rejected tuning experiments are archived under `validation/part8/results/h100-posthoc/`. C8 passes in all three. Nsight Compute was blocked by counter permissions; the pod is confirmed stopped.

## Part 8, Chapter 42 — CPU stage and H100 execution recorded

The supplied CPU evidence remains under `validation/part8/posthoc3-2026-11-29/`, with independent preflight checks under its `fresh-review/` directory. H100 execution, tested sources, failures, per-batch data and criterion decisions are under [`validation/part8/results/h100-posthoc3/`](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3).

Numerical correctness, algorithm/kernel identity, graph replay and the gross prefill-latency gate passed for the recorded experiment. The decode host-overhead claim is UNDECIDED because its null control failed. The constructed FP32 comparison has a different ReLU contract and lacks numerical error magnitudes; its timing result is not an equivalent-projection speedup. Every BF16 fixture was served, so GPU unsupported-path behavior remains unexercised. The tile's registered prediction and retained TF32 failures are reported without loosening tolerances.

The repeated-materialized-operand fusion defect in the frozen Chapter 18 core remains open, and the help/tie/lose GPU arms remain unimplemented. Stage 0 bypasses that IR. Chapter 42 links to the execution record; a dedicated scoped projection collector is required before publishing GPU values inline. The pod was stopped after safe evidence retrieval and checksum verification. Credential-bearing raw profiler containers were excluded; derived CSV is preserved.

### Chapter 42 revised protocol, November 29, 2026

The [independent review and integration record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/posthoc3-review2-2026-11-29) adds exact registered-shape rounding checks, tri-state failures, a structural self-use guard and a frozen evaluator. Integration checks pass: 84 dispatcher/checker cases, 138 kernel shim cases, 160 GEMM shim cases, 34 evaluator regressions and 86 mutation cases. Only 14 GEMM shim cases execute the new vector tile; one older mutation is detected only by a crash/timeout.

The first revised H100 record is preserved at [h100-posthoc3-review2](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3-review2), including three failed TF32 rows and clock-based UNDECIDED outcomes. A final audit found that its timing process omitted the full capture/replay phase; its emitted timing verdicts are conditional, not a fully protocol-compliant conclusion. The corrected harness forces that guard in every timing process. The original experiment's A5 remains UNDECIDED under its original criteria.

The [completed capture-guard rerun](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc3-capturefix) uses 82f6588 and records successful full capture/replay checks in both processes, zero memory-checker errors and independent Nsight kernel identity. A5 passes under the revised method; A4/A6 remain UNDECIDED because of clock drift or insufficient samples. Workspace-race safety is still unexercised with the selected zero-workspace algorithm. Both pods used for the revision are stopped, with safe archives verified first.
