# Chapter 41: Closing the Gaps: Rematerialization and a Faster SGEMM (Post-Hoc)

<!-- hammer:figure:opener-41:start -->
<figure class="chapter-figure" markdown="1">

[![Closing the Gaps: Rematerialization and a Faster SGEMM (Post-Hoc)](../images/openers/41.svg?v=024a37672ca4)](../images/openers/41.svg?v=024a37672ca4)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-41:end -->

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

**It must decide correctly on graphs it was not designed around.** Seven held-out graphs (Chapter 42 later extends the set to thirteen, adding both sides of the rule's boundary), each with the decision the cost model requires, are built, rewritten, fused, and compared with the original graph by the book's interpreter:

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
- **Designed but not yet run:** the reverse-order second pass (Section 41.9) and the no-counter SGEMM attribution (Section 41.10) were written after the H100 results above and have no GPU timings yet.
- **Not attempted:** a persistent `diamond` that retains every input on chip across the global reduction (the input at `n = 2^26` exceeds on-chip capacity; a single-launch implementation could still make two global-memory passes), autotuning of the new GEMM, and a tensor-core backend.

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


## 41.9 A Reverse-Order Output Pass (Post-Hoc 2, Registered Before Its Run)

!!! info "Executed November 29, 2026 — C9 UNDECIDED; ablation gate failed"
    Three sequential runs on a RunPod H100 80GB HBM3 tested the reverse-order variant. All three leave C9 UNDECIDED. CUDA 12.8 changed spill traffic in both SGEMM diagnostic copies, so their timings were skipped. The predictions below are retained as pre-run predictions, not successful results. See the [execution record](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc2).

After rematerialization, diamond is two passes over the same array. The first pass (the sum) reads `a` from its first element to its last; the second (the output) reads `a` again from its first element and writes `y`. At the sizes that decide the claims the array is far larger than the L2 cache. Starting the second pass at the end might reuse input cache lines left by the first pass. This is a hypothesis: GPU blocks run concurrently, their completion order is unspecified, and cache replacement and output stores can change what remains resident. A forward grid-stride traversal does not guarantee that the final contiguous slice of `a` remains cached. The change is one line in a grid-stride loop: visit `i = n - 1 - j` instead of `j`.

Three things keep this honest.

1. **It changes nothing but the order.** Every output element is computed from the same inputs by the same arithmetic. The generator proves statically that the reverse plan differs from the remat plan in exactly two loop headers (the vector path and the scalar path), and on the CPU shim its output is bitwise identical to the forward remat plan, at the aligned and the ragged probe sizes. A correctness test alone could not tell that a reversal had been applied at all, so the static check is the part that notices a silent no-op. Four new mutations (an index that is off by one on each path of each twin, one of which re-reads the first wave) are caught: two by wrong output, two by an out-of-bounds write that aborts the test.
2. **Hand CUDA gets the same change.** `hk_diamond_out_4_rev` and `hk_diamond_out_1_rev` are the hand-written twins, registered as `hand_fused_rev`. If the trick helps both by the same amount, the gain belongs to the trick and not to the compiler, and that is what the control row in the collector shows. Neither new variant is ever ranked as an external competitor in C1 through C7.
3. **The claim names the mechanism, not only the outcome.** A cache effect saves a fixed number of bytes, because the cache has a fixed size, so the absolute saving in time should not grow with `n`. A saving that scaled with `n` would be something else.

**Claim C9 (post-hoc 2).** At every decisive size (`n >= 2^26`): (a) `fused_v2_remat_rev` is at least 1.5% faster than `fused_v2_remat` with non-overlapping p10-p90 ranges, **and** (b) the absolute saving `t(remat) - t(remat_rev)` at `2^26` is between 0.67 and 1.5 times the saving at `2^24`. The ratio against `hand_fused_rev` and the comparison with the original `hand_fused` are printed for information; the second is not like for like (hand CUDA is also the best of three launch shapes) and decides nothing.

**Prediction, as ratios of `remat_rev` to `remat`, registered now.** At `2^26`, between 0.96 and 0.995. At `2^24`, between 0.87 and 0.96, because the same saved bytes are a larger share of a smaller run. At `2^22` the whole array fits in L2 after the first pass in either order, so about 1.00. The largest relative gain should appear where the array only just exceeds L2. The hand-CUDA control should move by a similar ratio. The run-to-run spread at `2^26` was under one percent in the earlier runs, so a gain below about one and a half percent will come out UNDECIDED rather than PASS; that outcome is accepted in advance and is a legitimate result. If C9 fails or is undecided, that is reported, and the pass stays as an optional variant.

What C9 cannot show even if it passes: that the cache was the cause (no counter was available, so "consistent with an L2 effect" is the strongest wording), or that Hammer beats hand CUDA (the comparison that matters is between the two reverse-order twins).

The size sweep belongs in its own file, not in the collector's inputs: diamond only, `2^22` through `2^27`, so that the pattern with `n` is visible, and so that the extra sizes cannot add a decisive row to C1 through C6.

### H100 result: the predicted gain was not established

The first of three runs is displayed below because it is first, not fastest. Each run recorded 144 CUDA rows (140 correct and the four frozen v1 reduction failures), 140 correct Python rows and 30 correct GEMM rows. C8 still passes in all three runs. C9 remains UNDECIDED: the decisive reverse-order gain is only about 0.35–0.61%, below the pre-run 1.5% minimum. The hand-CUDA reverse control is slightly slower at that size in these three runs, so the result does not establish a shared cache benefit or a win over hand CUDA.

The supplied prose already accepted gains below about 1.5% as UNDECIDED. Before GPU execution, the collector was made to enforce that floor in both required checks; it is not a threshold chosen from these results. There was no separate public preregistration commit before execution.

<!-- results:summary:begin -->
<!-- results-source:validation/part8/results/h100-posthoc2/run1/tables_summary.md -->
### C9 (post-hoc 2, registered after the post-hoc H100 run): a reverse-order output pass

Diamond only. The only change is the order in which the output kernels visit elements; every element is computed from the same inputs by the same arithmetic. The hand-CUDA twin gets the same change, so the like-for-like rows compare the same trick. C1-C8 above are unchanged. A saving that is consistent with an L2 effect is an inference from timings, not a measurement of the cache.

| n | decisive | comparison | remat_rev ms | comparison ms | ratio | role | verdict |
|---:|:-:|---|---:|---:|---:|---|---|
| 16777216 | no | remat_rev vs remat (does the order help Hammer?) | 0.0730 | 0.0735 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 16777216 | no | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.0730 | 0.0706 | 1.03x | information | information only |
| 16777216 | no | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.0730 | 0.0722 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs remat (does the order help Hammer?) | 0.2798 | 0.2815 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 67108864 | yes | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.2798 | 0.2762 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.2798 | 0.2747 | 1.02x | information | information only |

| quantity | n = 2^24 | n = 2^26 | 2^26 / 2^24 | verdict |
|---|---:|---:|---:|---|
| Hammer: t(remat) - t(remat_rev), ms | 0.0005 | 0.0017 | - | UNDECIDED (decisive gain below the registered 1.5% floor) |
| control, hand CUDA: t(hand_fused) - t(hand_fused_rev), ms | 0.0016 | -0.0014 | - | no saving at one of the sizes |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C9 (post-hoc 2) | a reverse-order output pass makes diamond remat faster, by a saving that does not grow with n | UNDECIDED (2 of 2 required checks undecided) |
<!-- results:summary:end -->

The separate single size sweep is exploratory. It includes a slowdown at the smallest size, a local improvement at `2^24`, and almost no improvement at the decisive size. Its `2^24` result differs from the three main runs, so it does not establish a repeatable cache mechanism. The sweep JSON never enters the collector. The forward plan remains the default; the reverse plan stays optional.

## 41.10 Attributing the SGEMM Time Without Counters (Post-Hoc 2)

The H100 host refused hardware counters, so the 15 or so percent that separates the new kernel from cuBLASLt has no measured explanation. Static facts exist (the production build reports 128 registers and a small stack frame under the launch bound, where the offline build had none), but a spill is not the same as a slowdown, and the one launch-bound experiment that removed register pressure made things worse. Without counters the honest tool is an ablation: time copies of the **real** kernel with one kind of work removed, and read the difference.

`119_gemm_ablation.py` derives the copies from the generated header by exact text substitution (each pattern must match exactly once or the script stops), and `119_gemm_ablation.cu` times them interleaved with the full kernel, flushing L2 before each launch. Two ablations survived review:

| copy | what changes | what must not change |
|---|---|---|
| `fma8` | one FFMA in eight is kept: `if (((i + j) & 7) == kk)` guards the multiply-add | every operand load, every accumulator, the barriers, the register count |
| `gload_l1` | the global prefetch loads stay in the loop with the same registers but always re-read the first two K tiles, so they hit in the L1 and L2 caches | the instruction count and mix, the register count |

Two obvious ablations were rejected after checking the compiled code. Guarding the multiply-add with `j == kk` also halves the shared-memory loads, so its timing would mix two effects. Deleting the global loads frees registers and changes the schedule, which makes the timing about something else. The script therefore ends with a **gate**: it compiles all copies, reads `-Xptxas -v` and `cuobjdump -sass`, and refuses to let a copy be interpreted unless its register count, stack frame, spill bytes and the tracked non-target instruction-class counts match the full kernel. These are necessary checks, not a proof that instruction scheduling, dependencies or cache behavior are unchanged. If the static gate passes, the full diagnostic copy is compared bit for bit with the production launch on a small problem, with a finite-output check. The failed gate in this execution prevented that device comparison as well as timing.

**Interpretation limits.** The supplied proposal treated `t(full) - t(copy)` as exposed work. More cautiously, it is a conditional timing difference for that diagnostic copy. Even after the static gate passes, altered dependencies, instruction scheduling, clock behavior and cache contention can affect the result. It is neither an additive cost breakdown nor a rigorous upper bound on a future optimization. A faster `fma8` would support investigating arithmetic issue; an unchanged `gload_l1` would suggest that this cache-hit substitution did not improve the tested schedule. Neither alone proves a bottleneck. The copies compute wrong results by design, so nothing they print is a benchmark row or a claim. A reduced instruction mix also draws less power and can run at a higher clock, which flatters the copy, so the script can log the SM clock while it times.

**Prediction.** The full kernel is expected to be limited by FFMA issue, not by global loads: `gload_l1` close to `full`, `fma8` clearly faster. A different outcome would redirect the next change away from the FFMA stream and toward the load pipeline, and would be reported as such.

The two files below are the whole tool.

<!-- listing:119_gemm_ablation.py:begin -->
```python
#!/usr/bin/env python3
"""Chapter 41.10 (post-hoc 2): no-counter attribution for SGEMM v2 by timing ablated copies of the real generated kernel.

Why: Nsight Compute counters were blocked on the benchmark host (ERR_NVGPUCTRPERM), so "where does the time go?" had no measured answer.
What: derive two ablated copies of hammer_gemm_v2_t128x128_vec from the generated header by EXACT text substitution (each pattern must match
exactly once, or the script stops), compile them with the full kernel into one diagnostic binary (119_gemm_ablation.cu), check with
-Xptxas -v and cuobjdump -sass that tracked resources and non-target instruction-class counts match, then time them interleaved.
This necessary gate does not prove identical scheduling, dependencies or cache behavior.

  full         the production kernel, renamed
  fma8         `acc[i][j] += af[i] * bf[j];` becomes `if (((i + j) & 7) == kk) acc[i][j] += ...;`: one FFMA in eight, but every
               operand is still loaded and every accumulator still used (a guard like `j == kk` also removes shared-memory loads: rejected)
  gload_l1     the global prefetch loads stay in the loop with the same registers and addresses arithmetic, but always re-read the first two
               K tiles, so they hit in L1/L2 (deleting the loads would free registers and change the schedule: rejected)

Interpretation: t(full) - t(variant) is a conditional difference for this diagnostic copy, not an additive cost breakdown or a rigorous
upper bound on a future optimization. Scheduling, dependencies, clocks and caches can still change despite equal tracked counts.
The variants compute wrong results; nothing here is a benchmark row or evidence of correctness.

Usage:
  python3 119_gemm_ablation.py --gen GENERATED_DIR --out WORKDIR [--arch sm_90] [--compile-only] [--sizes 2048,4096] [--reps 30] [--clock-log]
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

KERNEL_BEGIN = "// config v2_t128x128 (post-hoc)"
KERNEL_END = "// Which kernel the last v2 launch used"
KERNEL_NAME = "hammer_gemm_v2_t128x128_vec"

VARIANTS = [   # (name, [(exact old text, new text), ...], instruction classes that MAY differ from the full kernel)
    ("full", [], set()),
    ("fma8", [("acc[i][j] += af[i] * bf[j];", "if (((i + j) & 7) == kk) acc[i][j] += af[i] * bf[j];")], {"FFMA"}),
    ("gload_l1", [("    float acc[8][8];\n", "    const float* aPtr0 = aPtr; const float* bPtr0 = bPtr;\n    float acc[8][8];\n"),
                  ("aPtr += BK; bPtr += static_cast<size_t>(BK) * N;", "aPtr = aPtr0 + (t & 1) * BK; bPtr = bPtr0 + static_cast<size_t>((t & 1) * BK) * N;")], set()),
]
CLASSES = ["FFMA", "LDS", "LDG", "STS", "BAR", "STL", "LDL"]


def extract_kernel(text):
    a, b = text.index(KERNEL_BEGIN), text.index(KERNEL_END)
    k = text[a:b]
    if k.count("__global__") != 1 or KERNEL_NAME not in k:
        raise SystemExit("could not isolate exactly one v2 kernel in the generated header (the generator and this script are out of step)")
    return k


def build_header(kernel):
    out = ["// GENERATED by 119_gemm_ablation.py -- ablated copies of %s (DIAGNOSTIC ONLY: wrong results by design)\n#pragma once\n" % KERNEL_NAME]
    out.append("struct AblVariant { const char* name; void (*launch)(const float*, const float*, const float*, float*, int, int, int, cudaStream_t); };\n")
    for name, subs, _ in VARIANTS:
        k = kernel
        for old, new in subs:
            if k.count(old) != 1:
                raise SystemExit("ablation %s: pattern %r matched %d times (need exactly 1): the generator changed" % (name, old, k.count(old)))
            k = k.replace(old, new)
        k = k.replace(KERNEL_NAME, "abl_" + name)
        out.append(k)
        out.append("static void abl_launch_%s(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n"
                   "    const long long blocks = static_cast<long long>((M + 127) / 128) * ((N + 127) / 128);\n"
                   "    abl_%s<<<static_cast<unsigned>(blocks), 256, 0, st>>>(A, B, bias, C, M, N, K);\n}\n" % (name, name))
    out.append("static const AblVariant abl_variants[] = {%s};" % ", ".join('{"%s", abl_launch_%s}' % (n, n) for n, _, _ in VARIANTS))
    out.append("static const int abl_num_variants = %d;\n" % len(VARIANTS))
    return "\n".join(out)


def sass_counts(binary, cuobjdump):
    dump = subprocess.run([cuobjdump, "-sass", str(binary)], capture_output=True, text=True, check=True)
    txt = dump.stdout
    per, cur = {}, None
    for line in txt.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1); per[cur] = Counter(); continue
        if cur is None:
            continue
        m = re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)([.A-Z0-9_]*)", line)
        if m:
            per[cur][m.group(1)] += 1
            if m.group(1) == "LDS" and ".128" in m.group(2): per[cur]["LDS.128"] += 1
    return per


def ptxas_resources(log):
    res, cur = {}, None
    for line in log.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m: cur = m.group(1); continue
        m = re.search(r"Used (\d+) registers", line)
        if m and cur: res.setdefault(cur, {}).update(regs=int(m.group(1)))
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and cur: res.setdefault(cur, {}).update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="directory with hammer_gemm_generated.cuh")
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="sm_90")
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--cuobjdump", default="cuobjdump")
    ap.add_argument("--compile-only", action="store_true", help="build and print the instruction/register gate, run nothing (no GPU needed)")
    ap.add_argument("--sizes", default="2048,4096")
    ap.add_argument("--reps", default="30")
    ap.add_argument("--clock-log", action="store_true", help="log SM clock and power with nvidia-smi while the timing runs")
    a = ap.parse_args()
    out, code, gen = Path(a.out), Path(a.code), Path(a.gen)
    out.mkdir(parents=True, exist_ok=True)
    kernel = extract_kernel((gen / "hammer_gemm_generated.cuh").read_text())
    (out / "hammer_gemm_ablation_kernels.cuh").write_text(build_header(kernel))
    exe = out / "gemm_ablation"
    cmd = [a.nvcc, "-std=c++17", "-O3", "-arch=" + a.arch, "-Xptxas", "-v", "-I" + str(code), "-I" + str(gen), "-I" + str(out), str(code / "119_gemm_ablation.cu"), "-o", str(exe)]
    c = subprocess.run(cmd, capture_output=True, text=True)
    (out / "ablation-compile.log").write_text(c.stdout + c.stderr)
    if c.returncode:
        print(c.stderr[-1500:]); return 2
    res = ptxas_resources(c.stderr)
    counts = sass_counts(exe, a.cuobjdump)
    def find(d, name):
        for k, v in d.items():
            if "abl_" + name in k and "launch" not in k: return v
        return None
    table, ok = {}, True
    for name, _, may_differ in VARIANTS:
        r, s = find(res, name), find(counts, name)
        if r is None or s is None:
            print("no ptxas/SASS data for abl_%s (names changed?)" % name); return 2
        table[name] = (r, s)
    fr, fs = table["full"]
    print("Instruction and resource gate (tracked non-target counts and resources must match before interpreting timings):\n")
    print("%-10s %5s %6s %6s | %s" % ("variant", "regs", "stack", "spill", "  ".join("%-7s" % x for x in CLASSES + ["LDS.128"])))
    for name, _, may_differ in VARIANTS:
        r, s = table[name]
        print("%-10s %5d %6d %6d | %s" % (name, r["regs"], r.get("stack", 0), r.get("spill_st", 0) + r.get("spill_ld", 0), "  ".join("%-7d" % s[x] for x in CLASSES + ["LDS.128"])))
        if name == "full":
            continue
        bad = [x for x in CLASSES + ["LDS.128"] if s[x] != fs[x] and x not in may_differ]
        if any(key not in r or key not in fr or r[key] != fr[key] for key in ("regs", "stack", "spill_st", "spill_ld")): bad.append("registers/stack/spill bytes")
        if not any(s[x] != fs[x] for x in may_differ) and may_differ: bad.append("the intended class did not change")
        if bad:
            ok = False
            print("  GATE FAILED for %s: %s differ from the full kernel; its timing must not be interpreted" % (name, ", ".join(bad)))
    print("\ngate: %s" % ("PASS" if ok else "FAIL"))
    (out / "ablation-gate.json").write_text(json.dumps({"gate": ok, "arch": a.arch, "variants": {n: {"ptxas": table[n][0], "sass": {k: table[n][1][k] for k in CLASSES + ["LDS.128"]}} for n in table}}, indent=1))
    if a.compile_only:
        return 0 if ok else 1
    if not ok:
        print("Timing skipped: the compiled ablation gate failed. No causal timing claim is valid.")
        return 1
    log = None
    if a.clock_log and shutil.which("nvidia-smi"):
        log = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.max.sm,power.draw,temperature.gpu", "--format=csv", "-lms", "200", "-f", str(out / "clocks.csv")])
    r = subprocess.run([str(exe), "--sizes", a.sizes, "--reps", a.reps, "--json", str(out / "ablation_results.json")], capture_output=True, text=True)
    if log: log.terminate()
    (out / "ablation-run.log").write_text(r.stdout + r.stderr)
    print(r.stdout + r.stderr)
    return r.returncode if ok else 1


if __name__ == "__main__":
    sys.exit(main())
```
<!-- listing:119_gemm_ablation.py:end -->

<!-- listing:119_gemm_ablation.cu:begin -->
```cuda
// Chapter 41.10 (post-hoc 2): a no-counter attribution of SGEMM v2's time. 119_gemm_ablation.cu
//
// Nsight Compute counters were not available on the benchmark host (ERR_NVGPUCTRPERM), so this program times ABLATED COPIES of the real
// generated kernel instead. 119_gemm_ablation.py derives the copies from hammer_gemm_generated.cuh by exact text substitution (each must match
// exactly once) and writes them to hammer_gemm_ablation_kernels.cuh. The copies compute WRONG RESULTS BY DESIGN. Nothing printed here is a
// benchmark row, a claim, or evidence about correctness; it is a diagnostic about where the time of ONE kernel goes.
//
//   abl_full        the production kernel, renamed. Checked here, bit for bit, against the production launch on a small problem.
//   abl_fma8        one FFMA in eight (the guard ((i + j) & 7) == kk keeps every operand load and every accumulator in use)
//   abl_gload_l1    the global prefetch loads stay in the loop with the same registers, but always re-read the first two K tiles (L1/L2 hits)
//
// Timing: variants are interleaved (A B C A B C ...) so a clock or thermal drift hits all of them alike; L2 is flushed by reading a buffer twice its
// size before every launch, as in 113_bench_gemm.cu.
//
// Build: nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated -Iablation 119_gemm_ablation.cu -o gemm_ablation     (the .py script does this)
// Run:   ./gemm_ablation [--sizes 2048,4096] [--reps 30] [--warmup 3] [--json out.json]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "hammer_gemm_generated.cuh"            // the production kernels (used only to check abl_full against hammer_gemm_v2_t128x128_launch)
#include "hammer_gemm_ablation_kernels.cuh"     // generated: abl_* kernels, abl_launch_*() wrappers and the abl_variants[] table

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)

__global__ void flush_read_kernel(const float4* p, long long n4, float* sink) {
    float acc = 0.0f;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += static_cast<long long>(gridDim.x) * blockDim.x) { float4 v = p[i]; acc += v.x + v.y + v.z + v.w; }
    if (acc == 123456.0f) *sink = acc;   // keeps the loads alive
}
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

static void fill(std::vector<float>& v, unsigned seed) {
    unsigned s = seed;
    for (float& x : v) { s = s * 1664525u + 1013904223u; x = (static_cast<int>(s >> 9) % 2001 - 1000) / 1000.0f; }
}

int main(int argc, char** argv) {
    std::vector<int> sizes = {2048, 4096};
    int reps = 30, warm = 3; std::string jsonPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") { sizes.clear(); std::string v = next(), tok; size_t p = 0; while (p <= v.size()) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); sizes.push_back(std::stoi(v.substr(p, q - p))); p = q + 1; } }
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warm = std::stoi(next());
        else if (a == "--json") jsonPath = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (reps < 1 || warm < 0 || sizes.empty()) { std::fprintf(stderr, "positive repetitions and sizes, nonnegative warmup required\n"); return 2; }
    for (int sz : sizes) if (sz < 256 || sz % 128 != 0) { std::fprintf(stderr, "sizes must be multiples of 128 and at least 256 (the L1-reuse variant needs K >= 16)\n"); return 2; }
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s  cc %d.%d  SMs %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("DIAGNOSTIC ONLY: ablated kernels compute wrong results by design; these timings are not benchmark rows.\n\n");

    // 1. the renamed copy must be the production kernel: compare outputs bit for bit on a small problem
    {
        const int S = 512; const size_t e = static_cast<size_t>(S) * S;
        std::vector<float> hA(e), hB(e), hbias(S); fill(hA, 1); fill(hB, 2); fill(hbias, 3);
        float *dA, *dB, *dbias, *dC1, *dC2;
        CK(cudaMalloc(&dA, e * 4)); CK(cudaMalloc(&dB, e * 4)); CK(cudaMalloc(&dbias, S * 4)); CK(cudaMalloc(&dC1, e * 4)); CK(cudaMalloc(&dC2, e * 4));
        CK(cudaMemcpy(dA, hA.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbias, hbias.data(), S * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dC1, 0xFF, e * 4)); CK(cudaMemset(dC2, 0xFF, e * 4));
        hammer_gemm_v2_t128x128_launch(dA, dB, dbias, dC1, S, S, S, nullptr);
        abl_variants[0].launch(dA, dB, dbias, dC2, S, S, S, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> c1(e), c2(e);
        CK(cudaMemcpy(c1.data(), dC1, e * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(c2.data(), dC2, e * 4, cudaMemcpyDeviceToHost));
        const bool finite = std::all_of(c1.begin(), c1.end(), [](float v){ return std::isfinite(v); }) && std::all_of(c2.begin(), c2.end(), [](float v){ return std::isfinite(v); });
        const bool same = finite && std::memcmp(c1.data(), c2.data(), e * 4) == 0 && hammer_gemm_v2_last_path == 1 && std::string(abl_variants[0].name) == "full";
        std::printf("abl_full is bit-identical to the production hammer_gemm_v2_t128x128 launch (512^3, 128-bit path): %s\n\n", same ? "yes" : "NO");
        cudaFree(dA); cudaFree(dB); cudaFree(dbias); cudaFree(dC1); cudaFree(dC2);
        if (!same) return 1;
    }

    size_t flushBytes = std::max<size_t>(static_cast<size_t>(prop.l2CacheSize) * 2, 64u << 20);
    float *flushBuf, *flushSink; CK(cudaMalloc(&flushBuf, flushBytes)); CK(cudaMalloc(&flushSink, 4)); CK(cudaMemset(flushBuf, 0, flushBytes));
    const int flushGrid = prop.multiProcessorCount * 8;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::ofstream js; if (!jsonPath.empty()) js.open(jsonPath);
    if (js) js << "{\n  \"schema\": 1, \"diagnostic_only\": true, \"device\": \"" << prop.name << "\", \"reps\": " << reps << ",\n  \"results\": [\n";
    bool firstRow = true;
    for (int sz : sizes) {
        const size_t e = static_cast<size_t>(sz) * sz;
        std::vector<float> hA(e), hB(e), hbias(sz); fill(hA, 11); fill(hB, 12); fill(hbias, 13);
        float *dA, *dB, *dbias, *dC;
        CK(cudaMalloc(&dA, e * 4)); CK(cudaMalloc(&dB, e * 4)); CK(cudaMalloc(&dbias, sz * 4)); CK(cudaMalloc(&dC, e * 4));
        CK(cudaMemcpy(dA, hA.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), e * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbias, hbias.data(), sz * 4, cudaMemcpyHostToDevice));
        const int nv = abl_num_variants;
        std::vector<std::vector<float>> ms(nv);
        for (int r = -warm; r < reps; ++r) {
            for (int v = 0; v < nv; ++v) {     // interleaved: every repetition times every variant once
                flush_read_kernel<<<flushGrid, 256>>>(reinterpret_cast<const float4*>(flushBuf), static_cast<long long>(flushBytes / 16), flushSink);
                spin_kernel<<<1, 1>>>(300000ull);
                CK(cudaEventRecord(e0, nullptr));
                abl_variants[v].launch(dA, dB, dbias, dC, sz, sz, sz, nullptr);
                CK(cudaEventRecord(e1, nullptr)); CK(cudaEventSynchronize(e1));
                CK(cudaGetLastError());
                float t = 0; CK(cudaEventElapsedTime(&t, e0, e1));
                if (r >= 0) ms[v].push_back(t);
            }
        }
        std::printf("n = %d  (median of %d interleaved repetitions; wrong results by design except the first row)\n", sz, reps);
        std::printf("%-14s %10s %14s\n", "variant", "median ms", "time vs full");
        double full = 0;
        for (int v = 0; v < nv; ++v) {
            std::sort(ms[v].begin(), ms[v].end());
            double med = ms[v][ms[v].size() / 2]; if (v == 0) full = med;
            std::printf("%-14s %10.4f %13.3fx\n", abl_variants[v].name, med, med / full);
            if (js) { js << (firstRow ? "" : ",\n") << "    {\"n\": " << sz << ", \"variant\": \"" << abl_variants[v].name << "\", \"median_ms\": " << med << ", \"p10_ms\": " << ms[v][ms[v].size() / 10] << ", \"p90_ms\": " << ms[v][(ms[v].size() * 9) / 10] << "}"; firstRow = false; }
        }
        std::printf("\n");
        cudaFree(dA); cudaFree(dB); cudaFree(dbias); cudaFree(dC);
    }
    if (js) js << "\n  ]\n}\n";
    return 0;
}
```
<!-- listing:119_gemm_ablation.cu:end -->

## Exercises

1. Apply the cost rule by hand to a cone with two full-size inputs that has three uses. Predict the decision, then add it to the held-out cases in `rematSelfChecks` (Chapter 36's listing of `110_hammer_bench_codegen.cc`) to confirm it.
2. `y = t * t` takes the clone on its second operand. Explain why the kernel then computes the cone twice per element, why that is still profitable here, and when it would not be.
3. The pass hands the original to the first use and clones to the rest. Remove that rule and describe the failure the generator's "no consumer" check reports.
4. The vector GEMM kernel is selected for `K % 4 == 0 && N % 4 == 0`. Give a shape where the 128-bit path is selected although `M` is ragged, and a shape where the original kernel is used, and say what each guard in the new kernel protects.
5. Design the mutation that would show the A tile's padding is necessary for speed but not for correctness, and explain why the shim cannot catch it.
6. The reverse-order loop starts at the last element, so a thread whose `j` is at its largest visits element zero last. Explain why that does not change the result of the output pass but would change the result of the sum pass if it were also reversed, and what the collector would show.
7. `fma8` keeps one FFMA in eight but leaves every operand load in place. Construct a kernel where the copy would change which instruction the compiler can delete, and say how the gate would catch it.


## 41.11 What the Follow-Up Diagnostics Established

**System and date.** November 29, 2026, US Eastern and UTC; one H100 80GB HBM3, 132 SMs, driver 595.112.07, CUDA compiler 12.8.93, PyTorch 2.8.0+cu128, Triton 3.4.0, cuTile 1.8.1 and CUTLASS v4.3.2. The [saved evidence](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-posthoc2) contains exact sources, generated headers, environment details, raw JSON, outputs and checksums. The pod was stopped after all 182 captured files were downloaded and checksum-verified.

**Correctness before speed.** The fresh CPU shim passed 138 plan runs, and the mutation suite caught all 41 deliberate faults. On the GPU, an additional output-pass probe compared the forward and reverse twins with the same small scalar, keeping the elementwise term visible. It checked finite outputs against a float64 reference, bitwise equality within each twin pair and NaN guards around storage, including aligned/ragged sizes, three grid shapes and two consecutive executions. Its captured output was:

```text
========= COMPUTE-SANITIZER
Reverse-output probe: 96 comparisons, 0 failures; finite outputs, float64 reference, bitwise twins, NaN guards.
========= ERROR SUMMARY: 0 errors
```

A separate memcheck run of the diamond harness also reported zero errors. Instrumented timings are excluded from benchmark comparisons.

**The CUDA 12.8 ablation gate failed.** The original offline CUDA 12.0 gate remains archived. The actual H100 toolchain produced the following resource and instruction report (display trims trailing line whitespace; the raw log is unchanged):

```text
Instruction and resource gate (tracked non-target counts and resources must match before interpreting timings):

variant     regs  stack  spill | FFMA     LDS      LDG      STS      BAR      STL      LDL      LDS.128
full         128     24     48 | 512      32       20       10       2        5        5        32
fma8         128      8     16 | 64       32       20       10       2        2        2        32
  GATE FAILED for fma8: STL, LDL, registers/stack/spill bytes differ from the full kernel; its timing must not be interpreted
gload_l1     128      0      0 | 512      32       20       10       2        0        0        32
  GATE FAILED for gload_l1: STL, LDL, registers/stack/spill bytes differ from the full kernel; its timing must not be interpreted

gate: FAIL
```

Both modified copies keep 128 registers but change stack size, spill bytes and local-memory instructions. Their timings were therefore skipped. The expected FFMA diagnosis remains unconfirmed; no causal attribution or proposed speedup follows from this failed gate. The gate now preserves all parsed stack/spill fields, fails on a failed SASS dump and stops before timing when resources do not match. Regression tests exercise these failure paths.

**Where the spill sits.** The production SASS has a backward K-loop branch from `0x30d0` to `0x0a80`. Reloads at `0x2f60`, `0x2f70` and `0x2f80` are inside its conditional prefetch path; two further reloads are after the loop, and the spill stores precede it. The spill is therefore not entirely outside the loop. Static location does not measure the number of executed loads, cache hits or stall cost, and does not prove that spills explain the remaining library gap.

**Which library kernels actually ran.** A separate Nsight Systems CUDA trace used the same cuBLASLt FP32 call and heuristic selection, with all other systems filtered out in an archived diagnostic copy. At size 2048 it selected `cutlass_80_simt_sgemm_256x128_8x4_nn_align1`, launched with grid `(128,1,1)`, block `(256,1,1)` and 202 registers per thread. This is an internal cuBLASLt kernel whose name includes CUTLASS; it is distinct from the harness's external CUTLASS comparison row. At 4096 it selected `sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize256x128x8_stage3_warpsize4x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, with grid `(16,32,1)`, block `(256,1,1)` and 254 registers per thread. The call uses `CUBLAS_COMPUTE_32F`, not the separately benchmarked TF32 compute type. A filtered library SASS dump was also captured for the latter kernel. Trace timings are diagnostic, not replacements for unprofiled benchmark timings. The raw Nsight report and SQLite export captured a RunPod credential in process metadata and are retained privately; the safe CSV export, library SASS, source and benchmark logs are published unchanged.

**Drift and limits.** Thirty unchanged decisive-size CUDA rows matched the previous execution. Their median time ratio to the previous first final run is about 1.002–1.003 across the new runs; individual ratios span roughly 0.998–1.023. This supports overall repeatability, not a sub-percent speedup claim. Periodic telemetry begins partway through run 1 and continues through the timing diagnostics; it is not per-kernel clock attribution. No hardware-counter measurements were collected in this follow-up. The size sweep and failed ablations remain separate from the claim datasets, and all original logs remain preserved.
