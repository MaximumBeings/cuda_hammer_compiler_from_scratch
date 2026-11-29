# Chapter 41: Closing the Gaps: Rematerialization and a Faster SGEMM (Post-Hoc)

Chapters 35 through 40 measured CUDA Hammer against hand-written CUDA, Triton, `torch.compile`, cuTile, cuBLAS, cuBLASLt and CUTLASS on an H100, and reported the result as it came. Two things lost, and for both the book had already named the cause. This chapter changes the compiler to remove those two causes, says what it expects to happen, and sets the test that can prove it wrong. **The optimization and C8 are post-hoc: they were designed after the first results. The prediction sections retain their pre-run expectations; the execution results below now test them.** The original claims and captured results in Chapters 35 through 40 keep their original verdicts; source listings and explanations are updated to show the later code.

!!! success "H100 execution — November 28, 2026 (US Eastern)"
    Three full runs on one H100 SXM each recorded 128 CUDA rows, 140 Python rows and 30 GEMM rows. Every remat, Python and GEMM row passed; the same four frozen v1 reduction rows failed. All three runs pass C8. The [dataset](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc) preserves commands, system versions, outputs and tested sources. Memory checking passed the dedicated probes. Nsight Compute counter profiling was blocked by host permissions. The pod is stopped.

!!! note "Which source produced which numbers"
    The H100 tables in Chapters 37 through 40 were produced by the sources archived in `validation/part8/results/h100-sxm/tested-source/`. The listings in this part now show the sources **with** the changes of this chapter. The two differ only by the additions described here; the plans and kernels that Chapters 37 through 40 measured are generated unchanged by the new generator (Section 41.3 shows how that is checked).

## 41.1 What the H100 Said

On the four decisive workloads (`n = 2^26`), three behave the way a compiler with the right fusion should: `chain8`, `sumchain` and `meancenter` are within a few percent of the fastest system, and for the memory-bound ones that means at the machine's measured copy bandwidth. Little can be gained there. Two results are different.

| Result | Size of the loss | The cause the book had already written down |
|---|---|---|
| `diamond`: `fused_v2` against hand CUDA, Triton and `torch.compile` | about 1.7x slower, so claims C1, C4 and C5 failed | Chapter 16's pass stores the shared intermediate `t5` (three kernels, five floats of traffic per element) where the hand CUDA and Triton implementations recompute it; Inductor's generated schedule still needs inspection |
| GEMM + bias + ReLU, FP32: best Hammer configuration against cuBLASLt | roughly one half at 2048 and 4096, one quarter at 1024 | the generated template has no latency hiding and several avoidable memory-system penalties (Section 41.5); it is also not a tensor-core kernel |

A separate set of rows, Chapter 18's backend on `diamond` and `sumchain`, failed correctness. That is a finding about Chapter 18, it is documented, and this chapter does not touch it: `hammer_backend_v1.hpp` stays a byte-identical copy of Chapter 18.

## 41.2 Rematerialization: Trading an ALU Op for a Memory Access

Chapter 16 fuses a chain of elementwise operations into one kernel only if each intermediate has **one** consumer. `diamond`'s `t5` has two: the `Sum` and the final multiply. The pass therefore materializes it: a kernel writes `t5` to memory, the reduction reads it, and the output kernel reads it again. That is a sound rule when recomputing would be expensive. Here `t5` is five cheap operations on one input `a`, and the machine is limited by memory, not arithmetic.

Count the traffic per element, in floats, for a cone `X` with `F` full-size input tensors (scalars are free) and `k` uses:

```text
materialize X :  read the F inputs once + write X once + read X back k times   =  F + 1 + k
recompute X   :  every one of the k uses re-reads the F inputs                 =  k * F
clone X iff     k * F  <  F + 1 + k
```

For `diamond`, `F = 1` and `k = 2`: recomputation moves two floats where materialization moves four, and each kernel's own output adds the same amount either way. The rule generalizes without being fitted to this graph. With two uses a cone of two full-size inputs is still worth cloning (`4 < 5`); with three uses only a one-input cone is (`3 < 5`, but `6 < 6` is false for two inputs); a cone of three inputs is never cloned.

The pass is an IR-to-IR rewrite that runs **before** the book's fusion pass, in `110_hammer_bench_codegen.cc` (listed in Chapter 36): it clones the cone once per extra use and leaves `boundedReductionFusionPass` unchanged to fuse each copy into its consumer. `hammer_core.hpp` is untouched, and `tools/verify_part8.py` still proves it is the same file as Chapter 18's. Its legality rules are narrow on purpose:

- only `Add`, `Mul` and `ReLU` nodes are cloned; never a `Sum`, an input or a constant (cloning a reduction would duplicate a whole pass over the data);
- never the output node, and never a scalar cone;
- a cone may have at most 32 operations, and the total cloned may not exceed the size of the original graph, so a nest of shared cones cannot blow up the kernel;
- the **original** node goes to the first use and clones to the others. If every use received a clone, the original would have no consumer and the fusion pass would still emit it as a dead kernel;
- clone names are unique and identifier-safe, because they become kernel names and the interpreter keys its buffers by name.

For `diamond` the result is the plan hand CUDA already uses: a reduction kernel that reads `a` and computes the sum, and an output kernel that reads `a` and the scalar `s` and writes `y`. Two kernels, three floats per element, and the same per-element arithmetic as before: the generator checks that the two plans' outputs agree bitwise on the shim (Section 41.3).

## 41.3 Checking a Pass That Was Written After the Result

A pass designed after seeing the one workload it changes invites a fair objection: it is overfitted. Three checks answer it, and all of them run at generation time, so a regression fails the build rather than a benchmark.

**It must not change what it was not meant to change.** For `chain8`, `sumchain` and `meancenter` the pass finds no candidate, and the generator verifies that the plan it would emit is character for character the `fused_v2` plan (apart from the plan's name). Only `diamond` gains a new plan, `fused_v2_remat`. The Chapter 37 and 38 rows for the other three workloads are therefore the same code as before, not merely similar code.

**It must decide correctly on graphs it was not designed around.** Seven held-out graphs, each with the decision the cost model requires, are built, rewritten, fused, and compared with the original graph by the book's interpreter:

| Held-out graph | Required decision |
|---|---|
| `t = a*c + a` feeds a `Sum` and an elementwise use (`F = 2`, `k = 2`) | clone (`4 < 5`) |
| the same `t` with three uses (`F = 2`, `k = 3`) | refuse (`6 < 6` is false) |
| `y = t * t`: both uses come from one consumer | clone, and the clone is used on the second operand |
| the cone is the output | nothing to clone |
| one cone feeding two `Sum`s | clone |
| a shared cone inside a second reduction | clone |
| a valid graph already containing the would-be clone name `t_r1` | choose a fresh name without changing the graph's result |

**It must preserve the answer.** Every rewritten graph agrees with the original, and on the shim `diamond_fused_v2_remat` is bitwise identical to `diamond_fused_v2` at all four sizes. On a GPU only the order of the atomic additions into `s` can differ, as it already differs between two runs of `fused_v2`, so the book claims the same per-element arithmetic not bitwise identity of `s`. Recomputed arithmetic can change register pressure; each kernel's occupancy query determines its own launch grid. The GPU results below measure the combined effect.

Five new entries in the mutation suite (Chapter 36, Section 36.5) break the remat plan on purpose (a dropped add, a first-wave re-read, an unzeroed accumulator, a dropped `s`, a dropped multiply in the sum kernel), and the shim must catch each one.

NaN guards and the CPU shim catch many defects but do not prove memory safety: ReLU can suppress a NaN, and a canary that remains a NaN may hide a NaN write. The device memory-checker results are a separate required check.

## 41.4 Claim C8, Registered Before the Run

The original claims C1 through C7 keep their definitions and their verdicts: C1, C4 and C5 failed on `diamond`, and they stay failed. A new claim is added and **labelled post-hoc**, because it was designed after the result:

> **C8 (post-hoc).** At every decisive size, `diamond` with rematerialization is (a) within 1.10x of hand CUDA, Triton and `torch.compile`, and (b) faster than `diamond` without it, with non-overlapping p10-p90 ranges. A missing or incorrect row makes the claim UNDECIDED or FAIL, never a pass.

**Prediction, written before any new run.** The remat plan moves three floats per element, the same as hand CUDA's two-kernel plan and the same as `meancenter`'s fused plan, which was within 1.04x of the fastest system. So `diamond_fused_v2_remat` is expected within about 1.00 to 1.06x of hand CUDA, and about 0.6x of the time of `diamond_fused_v2` (three floats against five). **If the remat row lands outside that range, the quantitative prediction failed. C8 can fail even when materialization was costly, because launch, occupancy or other kernel costs remain; profiling and the ablation must distinguish those explanations.**

How to read a pass. It is evidence that the diagnosis was right: the loss was the materialized intermediate. It is **not** evidence that the compiler matches Triton in general. Parity with `torch.compile` and Triton on this workload says nothing about their schedule at the decisive shape, which this capture did not cover, and a reading of "beats" would be wrong even at a ratio below 1.0: the result is parity, and the section that reports it says so. The tested cuTile implementation also recomputes `t5`, storing only per-tile partial sums. Its earlier slower result cannot be attributed to materializing the full intermediate.

The collector keeps `fused_v2_remat` in Hammer's own variants: it is never counted as an external competitor, and C1 through C7 still read `fused_v2`.

## 41.5 A Faster SGEMM, Without Tensor Cores

Chapter 39's template is a correct tiled SGEMM with a fused epilogue. Read as the GPU sees it (`cuobjdump -sass` on the `sm_90` build), it has five avoidable costs, in the order the review ranked their expected effect:

1. **No latency hiding.** Global loads are issued after the multiply of a K tile and there are two barriers per tile, so the load latency is exposed. This is a leading hypothesis to check with profiling.
2. **A bank-conflicted store.** The A tile is stored transposed; with a row length of 128 floats, eight threads of a warp write the same bank.
3. **Scalar shared-memory reads and a K loop that is not unrolled.** Each K step carries loop overhead and several reads that conflict in pairs.
4. **Scalar global loads.** The kernel issues eight scalar global loads per thread per full K tile, each with its own index arithmetic and bounds test.
5. **Occupancy bookkeeping.** The kernel uses 122 registers per thread, which is at most two register-limited resident blocks per SM at 256 threads per block, before other resource limits.

The new post-hoc configuration `v2_t128x128` (in `114_hammer_gemm_codegen.cc`, Chapter 39) keeps the algorithm (a 128x128x8 tile, 256 threads, an 8x8 accumulator per thread, plain FP32 FFMA) and removes those costs: one 128-bit load per operand per thread per tile; the A tile padded by four floats; the accumulator organised as two 4x4 sub-tiles per axis so every shared-memory read is a conflict-free 128-bit load; the next tile prefetched into registers and the shared tile double-buffered, so each K tile costs one barrier; the K loop unrolled; and the operand pointers advanced instead of re-derived. The fused bias+ReLU epilogue is the same `FusedElementwise` node, spliced once per lane of each 128-bit store.

It needs 16-byte-aligned base pointers and 16-byte rows: `K % 4 == 0` and `N % 4 == 0`. The dispatcher now also checks all four base addresses. For any unsupported shape or misaligned view the launch function calls the **original** scalar kernel unchanged, preserving the original path for those shapes; selected vector-path shapes still require correctness and performance validation, and the shim prints which kernel each test shape used. The original offline compiler reported 128 registers and zero spills. The actual H100 benchmark build instead reports 128 registers and a 24-byte stack; its fresh exploratory `ptxas` log reports spilling. Shared-memory payload is 16,640 bytes (16.25 KiB); the production resource report includes the additional system reservation. These are build-specific static facts, not performance counters. Both the original compile captures and the fresh production reports remain archived; the zero-spill statement is not carried forward as a fact about the tested binary.

**Prediction.** At 2048 and 4096 the kernel is expected at roughly two thirds to four fifths of cuBLASLt FP32 and in the neighbourhood of the CUTLASS SIMT kernel; 1024 is lower, because 128x128 tiles leave a large part of the GPU idle on a matrix that small. **Matching cuBLAS would be a surprise and should be reported as one: an FFMA-only kernel spends issue slots on loads, address arithmetic and barriers, and cuBLAS has already tuned those away.** C7 stays descriptive, with no pass threshold, and the original rows stay in the table beside the new ones.

### Why no tensor-core variant

A TF32 `mma.sync` kernel was designed and rejected for this iteration. CUTLASS's own kernel of that kind, in the same run, reached only a little over half of cuBLASLt TF32, so even a well-tuned version of the same design sits far below the best library; a first, untuned one would plausibly land at a fifth to two fifths of it. It would move Hammer from "a small part of the best overall" to "a larger small part", under a different numerical contract (TF32 rounds its inputs), and it cannot be debugged without a GPU. If it is attempted later it needs a shim emulation of the fragment layout and a one-warp layout self-test before any timing.

## 41.6 What This Chapter Still Cannot Show

- **It is post-hoc.** Both changes were designed after the data. C8 is a test of the diagnosis, registered before the new run, and it never replaces C1 through C7.
- **One workload gains from rematerialization.** The held-out graphs show the rule is general; no benchmark in this part exercises it on more than `diamond`.
- **GPU testing has finite scope.** The three H100 runs and memory checks below establish these cases, not arbitrary graphs or devices. No hardware-counter profile was obtained.
- **The reduction order differs only by atomics**, which is not a determinism guarantee. A deterministic two-stage reduction is future work.
- **Not attempted:** reverse-order second passes to reuse L2 (a gain of a few percent on the two-pass plans, needing a matching hand-CUDA baseline to be fair), a persistent `diamond` that retains every input on chip across the global reduction (the input at `n = 2^26` exceeds on-chip capacity; a single-launch implementation could still make two global-memory passes), autotuning of the new GEMM, and a tensor-core backend.

## 41.7 What to Run, and Where the Results Go

On an H100 (and a second GPU model if available), from `docs/part8/code`:

```bash
CUDA_VISIBLE_DEVICES=0 CUTLASS=/path/to/cutlass/include ARCH=sm_90 ./run_part8_benchmarks.sh   # three times, back to back
```

The collector prints the C8 table whenever a `fused_v2_remat` row exists, and labels the new GEMM rows `(post-hoc)`. Before trusting the new rows:

- rerun the unchanged systems and confirm they land within a couple of percent of the archived H100 results (a drift control: if the old rows moved, the machine moved);
- run the GEMM harness at sizes 1000, 1001 and 4100 correctness-only under `compute-sanitizer --tool memcheck` (1000 takes the 128-bit path, 1001 the scalar fallback);
- profile `hammer_gemm_v2_t128x128_vec` at 4096 with `ncu` (FMA pipe utilisation, shared-memory bank conflicts, stall reasons, achieved occupancy);
- capture `TORCH_LOGS=output_code` for `diamond` and `meancenter`, so any statement about how `torch.compile` schedules them rests on its generated code.

The results of those runs, once they exist, belong here, between the markers, pasted byte for byte from the collector and nowhere else.

The tables use `run2`, the first final run, selected by chronological order rather than performance. The other two runs are retained and agree on C8. Original C1–C7 results remain in their original chapters.

<!-- results:summary:begin -->
<!-- results-source:validation/part8/results/h100-posthoc/run2/tables_summary.md -->
### C8 (post-hoc, registered after the first H100 results): rematerialization closes the diamond gap

Diamond only: the rematerialization pass changes no other workload (the generator proves each plan identical to `fused_v2`). C1-C7 above are unchanged and keep their verdicts. A pass here is evidence that the diagnosis was right, not a pre-registered win.

| n | decisive | remat ms | comparison | comparison ms | ratio | verdict |
|---:|:-:|---:|---|---:|---:|---|
| 16777216 | no | 0.0726 | hand CUDA, best fused | 0.0724 | 1.00x | PASS |
| 16777216 | no | 0.0726 | Triton (best of its configs) | 0.0729 | 1.00x | PASS |
| 16777216 | no | 0.0726 | torch.compile | 0.0715 | 1.01x | PASS |
| 16777216 | no | 0.0726 | CUDA Hammer, fusion + v2 backend | 0.1228 | 0.59x | PASS |
| 67108864 | yes | 0.2796 | hand CUDA, best fused | 0.2752 | 1.02x | PASS |
| 67108864 | yes | 0.2796 | Triton (best of its configs) | 0.2701 | 1.03x | PASS |
| 67108864 | yes | 0.2796 | torch.compile | 0.2699 | 1.04x | PASS |
| 67108864 | yes | 0.2796 | CUDA Hammer, fusion + v2 backend | 0.4711 | 0.59x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | PASS (4 of 4 required rows) |

### Systems that failed correctness or did not run

| workload | n | system | note |
|---|---:|---|---|
| sumchain | 16777216 | sumchain_fused_v1_n16777216 | output differs from host reference |
| diamond | 16777216 | diamond_fused_v1_n16777216 | output differs from host reference |
| sumchain | 67108864 | sumchain_fused_v1_n67108864 | output differs from host reference |
| diamond | 67108864 | diamond_fused_v1_n67108864 | output differs from host reference |
<!-- results:summary:end -->

<!-- results:gemm:begin -->
<!-- results-source:validation/part8/results/h100-posthoc/run2/tables_gemm.md -->
### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0181 | 118358 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0223 | 96282 | - | 81.3 |
| cutlass_tf32(fused) | tf32 | 0.0346 | 62138 | - | 52.5 |
| cublaslt_fp32(fused) | fp32 | 0.0629 | 34152 | 100.0 | 28.9 |
| cublas_sgemm+epilogue | fp32 | 0.0676 | 31760 | 93.0 | 26.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1109 | 19356 | 56.7 | 16.4 |
| cutlass_simt_fp32(fused) | fp32 | 0.1142 | 18808 | 55.1 | 15.9 |
| hammer_t128x64 | fp32 | 0.2383 | 9013 | 26.4 | 7.6 |
| hammer_t64x64 | fp32 | 0.2390 | 8984 | 26.3 | 7.6 |
| hammer_t128x128 | fp32 | 0.2757 | 7790 | 22.8 | 6.6 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.4% of the best correct FP32 system and 7.6% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 56.7% of the best correct FP32 system and 16.4% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0516 | 332840 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0619 | 277740 | - | 83.4 |
| cutlass_tf32(fused) | tf32 | 0.0908 | 189239 | - | 56.9 |
| cublaslt_fp32(fused) | fp32 | 0.3458 | 49683 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3549 | 48410 | 97.4 | 14.5 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4077 | 42134 | 84.8 | 12.7 |
| cutlass_simt_fp32(fused) | fp32 | 0.4235 | 40564 | 81.6 | 12.2 |
| hammer_t128x128 | fp32 | 0.6923 | 24817 | 50.0 | 7.5 |
| hammer_t128x64 | fp32 | 1.0375 | 16559 | 33.3 | 5.0 |
| hammer_t64x64 | fp32 | 1.0477 | 16398 | 33.0 | 4.9 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 50.0% of the best correct FP32 system and 7.5% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 84.8% of the best correct FP32 system and 12.7% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3488 | 393998 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3986 | 344811 | - | 87.5 |
| cutlass_tf32(fused) | tf32 | 0.6560 | 209500 | - | 53.2 |
| cublaslt_fp32(fused) | fp32 | 2.6380 | 52101 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6904 | 51084 | 98.0 | 13.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1664 | 43405 | 83.3 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3832 | 40624 | 78.0 | 10.3 |
| hammer_t128x128 | fp32 | 5.4597 | 25173 | 48.3 | 6.4 |
| hammer_t128x64 | fp32 | 7.8522 | 17503 | 33.6 | 4.4 |
| hammer_t64x64 | fp32 | 8.1202 | 16926 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.3% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 83.3% of the best correct FP32 system and 11.0% of the best correct system overall.
<!-- results:gemm:end -->

## 41.8 What the Additional Checks Established

**Memory safety.** The device probe completed 132 full-matrix checks, including aligned/ragged shapes, misaligned scalar fallback and the two exploratory grouped schedules, with zero memcheck errors. The second graph, `t=a*c+a; y=Sum(t)+t*c`, passed 16 device runs against a float64 reference under both one-block and occupancy grids, also with zero memcheck errors. This tests a two-input cone beyond diamond. The larger-shape harness check likewise reported zero memory errors; CUTLASS TF32 declined the unsupported odd 1001 shape, recorded as a non-pass rather than erased. These sanitizer-run timings are not benchmark results.

**Compiler output.** Captured Inductor code uses one kernel invocation at `n=2048` and three at `n=65536` for both diamond and meancenter. Diamond recomputes `t5` in the output phase at both captured shapes, without a full-size `t5` buffer. One invocation still makes two logical input traversals. These generated schedules do not establish physical HBM traffic or the specialization at the decisive size.

**Rejected experiments.** Grouping output tiles in groups of four or eight did not improve GEMM reproducibly. Allowing only one resident block through a relaxed launch bound was substantially slower in both exploratory repeats, despite its different register allocation. Neither experiment replaces the supplied v2 configuration. Their source, JSON and logs remain archived.

**Profiling limitation.** Nsight Compute returned `ERR_NVGPUCTRPERM`. No claims about measured bank conflicts, FMA-pipe utilization or stall counters follow from this run. Static resource/SASS evidence and event timings are distinct from a hardware-counter profile.

**Reading the result.** Rematerialization closes the measured diamond gap under C8, while the old v2 row stays visible as its ablation. The new GEMM exceeds the original template substantially and approaches the tested FP32 libraries more closely; it remains a prototype rather than a general library replacement. The grouped and launch-bound experiments show why plausible optimizations must be measured, including when the answer is to reject them.


## Exercises

1. Apply the cost rule by hand to a cone with two full-size inputs that has three uses. Predict the decision, then add it to the held-out cases in `rematSelfChecks` (Chapter 36's listing of `110_hammer_bench_codegen.cc`) to confirm it.
2. `y = t * t` takes the clone on its second operand. Explain why the kernel then computes the cone twice per element, why that is still profitable here, and when it would not be.
3. The pass hands the original to the first use and clones to the rest. Remove that rule and describe the failure the generator's "no consumer" check reports.
4. The vector GEMM kernel is selected for `K % 4 == 0 && N % 4 == 0`. Give a shape where the 128-bit path is selected although `M` is ragged, and a shape where the original kernel is used, and say what each guard in the new kernel protects.
5. Design the mutation that would show the A tile's padding is necessary for speed but not for correctness, and explain why the shim cannot catch it.
