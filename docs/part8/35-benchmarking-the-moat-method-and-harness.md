# Chapter 35: Benchmarking the Moat -- Method and Harness

<!-- hammer:figure:opener-35:start -->
<figure class="chapter-figure" markdown="1">

[![Benchmarking the Moat -- Method and Harness](../images/openers/35.svg?v=ad7db3371157)](../images/openers/35.svg?v=ad7db3371157)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-35:end -->

Parts 1 through 5 built CUDA Hammer, Part 6 compared its design with XLA, TVM, Triton and TorchInductor, and Part 7 pointed it at four small domain problems. Every one of those chapters argued that fusion and generated code *should* help. None of them measured CUDA Hammer's generated CUDA on a GPU against the systems a practitioner would otherwise use, because Chapter 18's backend was written to be *correct*, and its own text says so. This part does the measuring.

The claim being tested is the one that makes a compiler worth building: **CUDA Hammer's automatic fusion and code generation reach efficiency comparable to, or better than, hand-written CUDA, CUTLASS-class libraries, Triton, torch.compile and cuTile on the workloads its IR can express.** A *moat* is a claim of that kind that a competitor cannot match cheaply. Whether CUDA Hammer has one is an empirical question, and this chapter's job is to fix the method *before* any number exists, so that the answer cannot be bent to fit.

!!! success "Execution recorded on H100"
    The original offline validation remains archived. This part now also includes three corrected full H100 SXM executions, covering generated and hand CUDA, PyTorch eager, torch.compile, Triton, cuTile, cuBLAS, cuBLASLt and CUTLASS. The chapter tables are copied from the collector and checked against their specific committed JSON. The failures remain visible. See the [execution dataset](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-sxm).

## 35.1 What Would Count as a Moat: Claims Fixed Before the Data

Each claim below has a pass condition written now. "Median" means the median of the harness's repetitions; "fused" and "no fusion" refer to CUDA Hammer's own fusion pass. **Decisive sizes are n >= 2^26.** At n = 2^24 a fused plan on a current GPU runs for tens of microseconds, and launch gaps of a microsecond or two are as large as the 10 percent parity band, so 2^24 is shown for information and never decides a claim.

| Claim | Statement | Pass condition (every required workload, decisive sizes) | What the byte model predicts |
|---|---|---|---|
| C1 | Parity with the best hand-written CUDA | CUDA Hammer fused median <= 1.10 x `hand_fused` | Pass on chain8, sumchain, meancenter; **fail on diamond** (Section 37.2) |
| C2 | Fusion pays | fused median < no-fusion median, same backend, on **chain8, sumchain and diamond** (meancenter is reported but not required: its unfused plan already moves the minimum) | Pass on the three required workloads; **no difference on meancenter** |
| C3 | The new backend pays | v2 backend median < Chapter 18 backend median, both fused | Decided on the workloads where Chapter 18's plan produces a correct result. Where it does not (Section 36.1: diamond and sumchain will not), the row is reported as `V1-FAILED`, which makes C3 UNDECIDED for that comparison; it is not counted as a measured speedup |
| C4 | Parity with Triton | <= 1.10 x Triton (best of its configurations) | Unknown; Triton is a serious competitor |
| C5 | Parity with torch.compile | <= 1.10 x `torch.compile` | Unknown |
| C6 | Parity with cuTile | <= 1.10 x cuTile, where it runs | Unknown; cuTile needs a supported GPU and toolchain |
| C7 | GEMM | **No pass condition for speed.** Report CUDA Hammer's generated GEMM + fused epilogue as a percentage of cuBLAS and CUTLASS FP32 | Expected to be far behind (Chapter 39) |

These rules are fixed once, here, and `117_collect_results.py` applies them mechanically (its "Claims C1-C6" table): a claim holds only if *every* required workload passes at *every* decisive size, one failing workload fails the claim, and a missing or failed comparison row makes the claim UNDECIDED, never a pass. The parity threshold is applied to the medians; when the two systems' p10-p90 ranges overlap the table also flags the row as `noise`, which qualifies the sentence the book may print but does not change the verdict. Results from different GPUs are never combined, and a result is reported only after at least three independent runs of the script on the same GPU have been committed and agree on every verdict.

Three words get fixed meanings so that Chapter 40 cannot slide between them:

- **Leads** on a workload and size: CUDA Hammer's median is the lowest among all *correct* systems.
- **Parity**: CUDA Hammer's median is at most 1.10 times the lowest.
- **Behind**: anything else. A system that failed its correctness check is excluded from the ranking and listed separately.

C7 deserves a sentence of explanation. CUDA Hammer's IR has no matrix multiply, no tensor-core path and no shared-memory tiling machinery beyond a fixed template, and cuBLAS and CUTLASS are the product of years of work on exactly those. A benchmark that expected CUDA Hammer to beat them on a GEMM would be testing a claim nobody should make. The GEMM comparison exists to measure the *epilogue* idea honestly and to put a number on the distance to a real library, not to find a win.

## 35.2 The Workloads

All four are FP32. Every tensor is either a scalar or a vector of `n` elements, so one generated kernel serves every `n`. They are built from the six ops Chapter 4 gave the IR (`Input`, `Const`, `Add`, `Mul`, `ReLU`, `Sum`), and each runs through the book's own `boundedReductionFusionPass()`, unchanged.

| Workload | Graph | Output | Floats moved per element: unfused / fused plan / minimum |
|---|---|---|---|
| `chain8` | eight elementwise ops on `a`, `c` with a scalar `b` | `[n]` | 19 / 3 / 3 |
| `sumchain` | `sum(relu(a*c + a) * c)` | scalar | 12 / 2 / 2 |
| `meancenter` | `y = x - mean(x)`, global mean-centering (the reduction half of Chapter 32's LayerNorm, over one vector, not per row) | `[n]` | 3 / 3 / 3 |
| `diamond` | Chapter 16's graph: `t5` feeds both a `Sum` and the output | `[n]` | 15 / 5 / **3** |
| `stream` | a float4 copy kernel; not a compiler workload | `[n]` | 2 (defines the machine's copy bandwidth) |

"Floats moved per element" counts every full-size tensor a kernel reads or writes, once per kernel; scalars are ignored. The *minimum* column is the least that the best two-pass schedule (reduce, then consume) must move, and it is what the harness uses as the numerator of "useful bandwidth", so a system that moves more than that is charged for it. It is not an absolute bound: a grid-persistent kernel that keeps the data on chip across the reduction could move fewer floats, a design Chapter 40 lists as future work. The `diamond` row is the interesting one. Chapter 16's pass treats `t5` as a fusion boundary because two consumers read it, so the compiler materializes it: write `t5`, read it for the sum, read it again for the output. A programmer can instead *recompute* `t5` from `a` in the second kernel and never store it. Three floats beat five. Section 37.2 turns that observation into a prediction.

## 35.3 The Systems Compared

| System | What it is | Why it is in the comparison |
|---|---|---|
| CUDA Hammer, fusion + v2 backend | Fusion pass, then Chapter 36's backend | The thing being evaluated |
| CUDA Hammer, no fusion, v2 backend | One kernel per IR node, same backend | Isolates what *fusion* contributes |
| CUDA Hammer, fusion + Chapter 18 backend | The book's original backend, unchanged, one build per `n` | Isolates what the *backend rewrite* contributes |
| hand CUDA, one kernel per op | What eager execution does | The floor |
| hand CUDA, best fused | float4, grid-stride, warp-shuffle reductions, recompute where it moves fewer bytes | The ceiling a competent programmer writes by hand |
| PyTorch eager | One library op per IR node | What most users run today |
| `torch.compile` | TorchInductor, which emits Triton | The mainstream automatic-fusion competitor |
| Triton | Hand-written fused kernels, several `(BLOCK, num_warps)` configurations; the best correct one is used | The block-level programming model of Chapter 27 |
| cuTile | NVIDIA's Python tile language, `cuda.tile` | The newest vendor entry; see Section 38.2 for its hardware requirements |
| cuBLAS, cuBLASLt, CUTLASS | Vendor GEMM libraries, with and without a fused bias+ReLU epilogue | GEMM only (Chapter 39) |

## 35.4 Measurement Rules

1. **Correctness first, at two scales.** Every system's output is compared with a double-precision host reference computed from the same inputs, at the timed sizes *and* at small probe sizes (n = 256 and 259 on the CUDA side, 2048 on the Python side). The CUDA probes also run at n = 4096 and 4099 with a one-block grid, forcing later grid-stride iterations on the actual device. The Python diamond check additionally reuses the same shape-specialized callable with alternating zero/two inputs and scalar b = -0.5: its reduction cancels exactly and its elementwise output stays visible. The probes exist because at large n some outputs are dominated by a sum: diamond's output is `s + t5*b` with `s` about 0.8n, so at n = 2^26 the elementwise term is below fp32 resolution of the output and no tolerance can see an error in it, while at n = 256 it is not. The tolerance is a mixed absolute/relative error of 2e-5; a scalar reduction (sumchain) is judged against 2e-5 of the sum of its terms' absolute values, so a kernel that drops thousands of terms cannot hide in the tolerance. `meancenter`'s input has mean 0.5, because a zero-mean input makes the mean smaller than any tolerance at large n. A system that fails any check is recorded as failed and is **not timed**; a fast wrong answer is not a result. Section 36.5 lists the 26 deliberately broken kernels the checks must catch. A NaN or Inf anywhere in a fully checked vector is a failure; GEMM checks sampled positions as described below. CUDA plan buffers and persistent Python scratch/output buffers start as NaN, so an element a plan forgets to write, or an accumulator it forgets to zero, shows up as NaN, and the check reads the output of the *second* of two consecutive runs, so a plan that accumulates into a buffer it never re-zeroes is not accepted on its first run. For GEMM the check is 512 sampled output elements against a full-length double-precision dot product, with a looser tolerance (1e-2) only for TF32 systems, which round their inputs to ten mantissa bits and are therefore a different numerical contract.
2. **Events around the whole operation, with the host out of the window.** Timing uses `cudaEvent`s around the plan's complete launch sequence, including the `cudaMemsetAsync` that zeroes a reduction's accumulator, so gaps *between* a plan's kernels are charged to it. A 300 microsecond spin kernel is enqueued just before the first event, so the host finishes enqueueing the plan while the GPU is busy; the window therefore measures GPU time. Host enqueue latency (which is much larger for Python systems than for C++ ones) is deliberately *not* charged, and a launch-latency comparison, which would charge it, is a different benchmark that Part 8 does not run.
3. **Cold L2.** Before each timed repetition the harness *reads* a buffer twice the L2 size, so a 256 KB problem is not secretly measured out of cache and a 256 MB problem is not penalized relative to it. A read, not a memset: a memset leaves L2 full of dirty lines whose write-back would land inside the timed region and pull every ratio toward one.
4. **Median of many repetitions.** 100 repetitions by default after 10 warm-up runs; the tables show the median and the p10-p90 spread. A comparison whose p10-p90 ranges overlap is flagged as within noise. Claim verdicts are decided on the medians (Section 35.1); the flag qualifies the sentence the book may print. Each GPU is run at least three times, and a verdict is reported only if all three runs agree.
5. **The roofline is measured, not quoted.** "% of copy roof" divides by the useful bandwidth a plain float4 copy kernel (the `stream` workload) achieves on the same machine in the same run, taking the best of three grid sizes. A datasheet number is never used. A kernel that only reads (sumchain) can legitimately exceed this copy roof, so a percentage above 100 is possible and is reported, not clipped.
6. **Failures are data.** A system that cannot run (missing toolchain, unsupported GPU) is listed with its error message. Nothing is skipped silently and nothing is replaced by an estimate.

The spin delay is a measurement assumption: it must outlast host enqueueing. These runs did not capture a host/device timeline proving that condition on every repetition, so the event measurements should not be read as an unconditional separation of all host overhead.

## 35.5 From IR to a JSON Row

```text
Graph (IR) --boundedReductionFusionPass--> fused Graph --lowerNode--> LoweredNode steps
     |                                                                      |
     |  v2 backend (110_hammer_bench_codegen.cc)  /  Chapter 18 backend (hammer_backend_v1.hpp)
     v                                                                      v
 hammer_<plan>.cuh  +  hammer_registry.cuh  --included by-->  111_bench_cuda.cu  --> results_cuda.json
 hand_kernels.cuh  ---------------------------------------^   112_shim_test.cc  --> CPU correctness run
 116_bench_python.py (torch eager, torch.compile, Triton, cuTile) --------------> results_python.json
 113_bench_gemm.cu (+ 114_hammer_gemm_codegen.cc) ------------------------------> results_gemm.json
 117_collect_results.py: the three JSON files --> Markdown tables, nothing typed by hand
```

Two design choices keep the comparison honest. First, a *plan* is just a function `run(float** d, long long n, cudaStream_t)` plus a node table; generated plans and hand-written plans have the same shape, so the harness cannot treat one more kindly than the other. Second, `bench_runtime.hpp` (allocate, upload, run, read back) is shared by the GPU harness and the CPU test: the code that runs on the CPU in `112_shim_test.cc` is the code that runs on the GPU.

## 35.6 Running It on a GPU Host

```bash
cd docs/part8/code
ARCH=sm_90  ./run_part8_benchmarks.sh          # H100
ARCH=sm_80  ./run_part8_benchmarks.sh          # A100
ARCH=sm_100 ./run_part8_benchmarks.sh          # B200 (needs CUDA 12.8 or newer)
CUTLASS=/path/to/cutlass/include ARCH=sm_90 ./run_part8_benchmarks.sh   # adds the CUTLASS GEMM rows
```

The script writes everything under `results/<host>-<UTC time>/`: `environment.txt` (driver, `nvcc`, GPU clocks, git commit), the CPU-shim logs, the three JSON files, and `part8_tables.md`. The CPU-shim correctness run is a hard gate: if it fails, no GPU time is spent. After that the script does not stop at a failing harness: every step's exit code goes to `status.txt` and the collector always runs, so one failing row (a CUTLASS kernel, a cuTile import) never discards the other results. The CUDA harness also builds one Chapter 18 plan per benchmark size, so no size silently loses its backend-ablation row.

!!! warning "Architecture flags"
    Binaries built with `-arch=sm_90a`, the flag the H100 chapters use for WGMMA, do **not** run on Blackwell. Part 8's kernels use no `sm_90a` features, so build them for the GPU in front of you (`sm_80`, `sm_90`, `sm_100`). Results from different GPUs belong in different directories and are never averaged.

For repeatable numbers, record the clock state (`environment.txt` captures `clocks.sm` and `clocks.max.sm`), enable persistence mode, and where the host allows it lock the graphics and memory clocks. Report the thermal and power state if the card throttles.

## 35.7 What Has Been Validated Without a GPU, and What Has Not

The CPU test (`cuda_shim.hpp`, Chapter 36) executes every generated and hand-written kernel with real thread-level semantics for `__syncthreads()`, shared memory, warp shuffles and `atomicAdd`, and compares the result with the double-precision reference at four sizes: the two probe sizes (256, a multiple of four, and 259, not) and 4096 and 4099. The recorded run (118 plan runs: every plan at n = 256 and 259, the probe sizes, and at 4096 and 4099):

```text
=== Chapter 36: CPU-shim correctness run ===

plan                                 n mode           kernels   worst-rel-error  result
diamond_unfused_v2                 256 unfused_v2     8         6.408e-08        PASS
diamond_fused_v2                   256 fused_v2       3         6.408e-08        PASS
diamond_fused_v1_n256              256 fused_v1       3         8.087e-08        PASS
chain8_unfused_v2                  256 unfused_v2     8         4.001e-08        PASS
chain8_fused_v2                    256 fused_v2       1         4.001e-08        PASS
chain8_fused_v1_n256               256 fused_v1       1         4.001e-08        PASS
sumchain_unfused_v2                256 unfused_v2     5         2.045e-08        PASS
sumchain_fused_v2                  256 fused_v2       1         2.045e-08        PASS
sumchain_fused_v1_n256             256 fused_v1       1         1.355e-07        PASS
meancenter_unfused_v2              256 unfused_v2     4         4.115e-08        PASS
meancenter_fused_v2                256 fused_v2       2         4.115e-08        PASS
meancenter_fused_v1_n256           256 fused_v1       2         8.669e-08        PASS
diamond_hand_unfused               256 hand_unfused   8         6.408e-08        PASS
diamond_hand_fused_w1              256 hand_fused     2         6.408e-08        PASS
diamond_hand_fused_w2              256 hand_fused     2         6.408e-08        PASS
diamond_hand_fused_w4              256 hand_fused     2         6.408e-08        PASS
chain8_hand_unfused                256 hand_unfused   8         4.001e-08        PASS
chain8_hand_fused_w1               256 hand_fused     1         4.001e-08        PASS
chain8_hand_fused_w2               256 hand_fused     1         4.001e-08        PASS
chain8_hand_fused_w4               256 hand_fused     1         4.001e-08        PASS
sumchain_hand_unfused              256 hand_unfused   5         2.045e-08        PASS
sumchain_hand_fused_w1             256 hand_fused     1         2.045e-08        PASS
sumchain_hand_fused_w2             256 hand_fused     1         2.045e-08        PASS
sumchain_hand_fused_w4             256 hand_fused     1         2.045e-08        PASS
meancenter_hand_unfused            256 hand_unfused   4         2.862e-08        PASS
meancenter_hand_fused_w1           256 hand_fused     2         3.805e-08        PASS
meancenter_hand_fused_w2           256 hand_fused     2         3.805e-08        PASS
meancenter_hand_fused_w4           256 hand_fused     2         3.805e-08        PASS
stream_hand_fused_w1               256 hand_fused     1         0.000e+00        PASS
stream_hand_fused_w2               256 hand_fused     1         0.000e+00        PASS
stream_hand_fused_w4               256 hand_fused     1         0.000e+00        PASS
diamond_unfused_v2                 259 unfused_v2     8         3.854e-08        PASS
diamond_fused_v2                   259 fused_v2       3         3.854e-08        PASS
diamond_fused_v1_n259              259 fused_v1       3         3.854e-08        PASS
chain8_unfused_v2                  259 unfused_v2     8         4.001e-08        PASS
chain8_fused_v2                    259 fused_v2       1         4.001e-08        PASS
chain8_fused_v1_n259               259 fused_v1       1         4.001e-08        PASS
sumchain_unfused_v2                259 unfused_v2     5         2.514e-08        PASS
sumchain_fused_v2                  259 fused_v2       1         2.514e-08        PASS
sumchain_fused_v1_n259             259 fused_v1       1         1.264e-07        PASS
meancenter_unfused_v2              259 unfused_v2     4         2.092e-08        PASS
meancenter_fused_v2                259 fused_v2       2         2.092e-08        PASS
meancenter_fused_v1_n259           259 fused_v1       2         1.173e-07        PASS
diamond_hand_unfused               259 hand_unfused   8         3.854e-08        PASS
diamond_hand_fused_w1              259 hand_fused     2         3.854e-08        PASS
diamond_hand_fused_w2              259 hand_fused     2         3.854e-08        PASS
diamond_hand_fused_w4              259 hand_fused     2         3.854e-08        PASS
chain8_hand_unfused                259 hand_unfused   8         4.001e-08        PASS
chain8_hand_fused_w1               259 hand_fused     1         4.001e-08        PASS
chain8_hand_fused_w2               259 hand_fused     1         4.001e-08        PASS
chain8_hand_fused_w4               259 hand_fused     1         4.001e-08        PASS
sumchain_hand_unfused              259 hand_unfused   5         2.514e-08        PASS
sumchain_hand_fused_w1             259 hand_fused     1         2.514e-08        PASS
sumchain_hand_fused_w2             259 hand_fused     1         2.514e-08        PASS
sumchain_hand_fused_w4             259 hand_fused     1         2.514e-08        PASS
meancenter_hand_unfused            259 hand_unfused   4         2.092e-08        PASS
meancenter_hand_fused_w1           259 hand_fused     2         2.092e-08        PASS
meancenter_hand_fused_w2           259 hand_fused     2         2.092e-08        PASS
meancenter_hand_fused_w4           259 hand_fused     2         2.092e-08        PASS
diamond_unfused_v2                4096 unfused_v2     8         8.281e-08        PASS
diamond_fused_v2                  4096 fused_v2       3         8.281e-08        PASS
diamond_fused_v1_n4096            4096 fused_v1       3         2.293e-07        PASS
chain8_unfused_v2                 4096 unfused_v2     8         4.752e-08        PASS
chain8_fused_v2                   4096 fused_v2       1         4.752e-08        PASS
chain8_fused_v1_n4096             4096 fused_v1       1         4.752e-08        PASS
sumchain_unfused_v2               4096 unfused_v2     5         5.034e-08        PASS
sumchain_fused_v2                 4096 fused_v2       1         5.034e-08        PASS
sumchain_fused_v1_n4096           4096 fused_v1       1         3.131e-07        PASS
meancenter_unfused_v2             4096 unfused_v2     4         3.801e-08        PASS
meancenter_fused_v2               4096 fused_v2       2         3.801e-08        PASS
meancenter_fused_v1_n4096         4096 fused_v1       2         5.877e-07        PASS
diamond_hand_unfused              4096 hand_unfused   8         1.561e-07        PASS
diamond_hand_fused_w1             4096 hand_fused     2         8.281e-08        PASS
diamond_hand_fused_w2             4096 hand_fused     2         8.281e-08        PASS
diamond_hand_fused_w4             4096 hand_fused     2         8.281e-08        PASS
chain8_hand_unfused               4096 hand_unfused   8         4.752e-08        PASS
chain8_hand_fused_w1              4096 hand_fused     1         4.752e-08        PASS
chain8_hand_fused_w2              4096 hand_fused     1         4.752e-08        PASS
chain8_hand_fused_w4              4096 hand_fused     1         4.752e-08        PASS
sumchain_hand_unfused             4096 hand_unfused   5         1.024e-08        PASS
sumchain_hand_fused_w1            4096 hand_fused     1         1.024e-08        PASS
sumchain_hand_fused_w2            4096 hand_fused     1         1.024e-08        PASS
sumchain_hand_fused_w4            4096 hand_fused     1         1.024e-08        PASS
meancenter_hand_unfused           4096 hand_unfused   4         2.534e-08        PASS
meancenter_hand_fused_w1          4096 hand_fused     2         4.058e-08        PASS
meancenter_hand_fused_w2          4096 hand_fused     2         4.058e-08        PASS
meancenter_hand_fused_w4          4096 hand_fused     2         4.058e-08        PASS
stream_hand_fused_w1              4096 hand_fused     1         0.000e+00        PASS
stream_hand_fused_w2              4096 hand_fused     1         0.000e+00        PASS
stream_hand_fused_w4              4096 hand_fused     1         0.000e+00        PASS
diamond_unfused_v2                4099 unfused_v2     8         7.661e-08        PASS
diamond_fused_v2                  4099 fused_v2       3         7.661e-08        PASS
diamond_fused_v1_n4099            4099 fused_v1       3         1.429e-07        PASS
chain8_unfused_v2                 4099 unfused_v2     8         4.752e-08        PASS
chain8_fused_v2                   4099 fused_v2       1         4.752e-08        PASS
chain8_fused_v1_n4099             4099 fused_v1       1         4.752e-08        PASS
sumchain_unfused_v2               4099 unfused_v2     5         5.424e-08        PASS
sumchain_fused_v2                 4099 fused_v2       1         5.424e-08        PASS
sumchain_fused_v1_n4099           4099 fused_v1       1         2.963e-07        PASS
meancenter_unfused_v2             4099 unfused_v2     4         2.356e-09        PASS
meancenter_fused_v2               4099 fused_v2       2         2.356e-09        PASS
meancenter_fused_v1_n4099         4099 fused_v1       2         5.088e-07        PASS
diamond_hand_unfused              4099 hand_unfused   8         1.429e-07        PASS
diamond_hand_fused_w1             4099 hand_fused     2         1.429e-07        PASS
diamond_hand_fused_w2             4099 hand_fused     2         1.429e-07        PASS
diamond_hand_fused_w4             4099 hand_fused     2         1.429e-07        PASS
chain8_hand_unfused               4099 hand_unfused   8         4.752e-08        PASS
chain8_hand_fused_w1              4099 hand_fused     1         4.752e-08        PASS
chain8_hand_fused_w2              4099 hand_fused     1         4.752e-08        PASS
chain8_hand_fused_w4              4099 hand_fused     1         4.752e-08        PASS
sumchain_hand_unfused             4099 hand_unfused   5         6.277e-09        PASS
sumchain_hand_fused_w1            4099 hand_fused     1         5.424e-08        PASS
sumchain_hand_fused_w2            4099 hand_fused     1         6.277e-09        PASS
sumchain_hand_fused_w4            4099 hand_fused     1         6.277e-09        PASS
meancenter_hand_unfused           4099 hand_unfused   4         2.356e-09        PASS
meancenter_hand_fused_w1          4099 hand_fused     2         2.356e-09        PASS
meancenter_hand_fused_w2          4099 hand_fused     2         2.356e-09        PASS
meancenter_hand_fused_w4          4099 hand_fused     2         2.356e-09        PASS

118 plan runs, 0 failed
```

What this does **not** establish: that any kernel is fast; that the kernels are free of memory-ordering bugs (the shim's atomics and barriers are sequentially consistent and it runs blocks one after another, so a missing `__threadfence`, a wrong warp mask or a race that needs two blocks to run concurrently cannot show up on it); that the CUDA math library rounds as the host does (the shim uses the host's `fmaxf`, and `nvcc` may contract `a*b+c` into an FMA); that the framework/library paths behave correctly beyond the specific H100 cases subsequently executed and recorded; or that the logs a GPU host later produces are genuine. `tools/verify_part8.py` checks provenance and consistency, not authenticity: it proves that `hammer_core.hpp` and `hammer_backend_v1.hpp` are byte-for-byte the Chapter 18 compiler, that every listing in this part matches its file, and that no chapter quotes a GPU rate without a committed results file. It cannot prove that a results file came from a real run. Treat any log, including these, as evidence only to the extent its method is reproducible.

## 35.8 The Harness Listings

<!-- listing:bench_common.hpp:begin -->
```cpp
// bench_common.hpp -- inputs, CPU references and tolerances shared by the GPU harness
// (111_bench_cuda.cu) and the CPU-shim test (112_shim_test.cc). Pure host C++.
//
// The reference is computed in double precision on the host, from the same deterministic inputs
// the kernels see. A system is "correct" only if every output element is within tolerance; the
// harness refuses to report a timing as valid for a plan that fails this check.
#pragma once
#include <cmath>
#include <ostream>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct HostInputs { std::map<std::string, std::vector<float>> arrays; };

// Deterministic xorshift in [-1, 1): identical on every machine, so logs are reproducible.
inline std::vector<float> benchVector(long long n, uint64_t seed) {
    std::vector<float> v(static_cast<size_t>(n));
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    for (auto& x : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x = static_cast<float>(static_cast<double>(s >> 11) / 9007199254740992.0 * 2.0 - 1.0);
    }
    return v;
}

inline HostInputs makeInputs(const std::string& workload, long long n) {
    HostInputs in;
    if (workload == "diamond") { in.arrays["a"] = benchVector(n, 1); in.arrays["b"] = {0.5f}; }
    else if (workload == "chain8") { in.arrays["a"] = benchVector(n, 1); in.arrays["b"] = {0.5f}; in.arrays["c"] = benchVector(n, 2); }
    else if (workload == "sumchain") { in.arrays["a"] = benchVector(n, 1); in.arrays["c"] = benchVector(n, 2); }
    else if (workload == "meancenter") { in.arrays["x"] = benchVector(n, 3); for (auto& v : in.arrays["x"]) v += 0.5f; in.arrays["inv"] = {static_cast<float>(1.0 / static_cast<double>(n))}; in.arrays["neg"] = {-1.0f}; }
    else if (workload == "stream") { in.arrays["x"] = benchVector(n, 4); }
    return in;
}

// Sizes used for the small-n correctness probe (run untimed before any timing, on the GPU and in the shim).
// At large n, diamond's output is dominated by the sum s (~0.8 n), so an error in its elementwise term t5*b is
// below fp32 resolution of the output and below any sane tolerance; at n = 256 that term is visible. 259 is not a
// multiple of four, so the scalar (lane1) paths are executed on the GPU too.
inline const long long* probeSizes() { static const long long p[2] = {256, 259}; return p; }
inline int probeSizeCount() { return 2; }

inline long long expectedOutputCount(const std::string& workload, long long n) {
    return (workload == "sumchain") ? 1 : n;
}

inline std::vector<double> referenceOutput(const std::string& workload, const HostInputs& in, long long n) {
    std::vector<double> y;
    auto relu = [](double v) { return v > 0.0 ? v : 0.0; };
    if (workload == "diamond") {
        const auto& a = in.arrays.at("a"); double b = in.arrays.at("b")[0];
        auto t5 = [&](long long i) { return ((relu(a[static_cast<size_t>(i)]) * b) + b) * b + b; };
        double s = 0.0;
        for (long long i = 0; i < n; ++i) s += t5(i);
        y.resize(static_cast<size_t>(n));
        for (long long i = 0; i < n; ++i) y[static_cast<size_t>(i)] = s + t5(i) * b;
    } else if (workload == "chain8") {
        const auto& a = in.arrays.at("a"); const auto& c = in.arrays.at("c"); double b = in.arrays.at("b")[0];
        y.resize(static_cast<size_t>(n));
        for (long long i = 0; i < n; ++i) {
            double t3 = relu(a[i] * b + c[i]);
            double t6 = relu(t3 * b + c[i]);
            y[i] = t6 * b + c[i];
        }
    } else if (workload == "sumchain") {
        const auto& a = in.arrays.at("a"); const auto& c = in.arrays.at("c");
        double s = 0.0;
        for (long long i = 0; i < n; ++i) s += relu(static_cast<double>(a[i]) * c[i] + a[i]) * c[i];
        y.assign(1, s);
    } else if (workload == "meancenter") {
        const auto& x = in.arrays.at("x"); double inv = in.arrays.at("inv")[0], neg = in.arrays.at("neg")[0];
        double s = 0.0;
        for (long long i = 0; i < n; ++i) s += x[i];
        double nm = (s * inv) * neg;
        y.resize(static_cast<size_t>(n));
        for (long long i = 0; i < n; ++i) y[i] = x[i] + nm;
    } else if (workload == "stream") {
        const auto& x = in.arrays.at("x");
        y.assign(x.begin(), x.end());
    }
    return y;
}

// Sum of |terms| of the scalar reduction (sumchain), the natural scale of its rounding error. 0 for other workloads.
inline double referenceAbsSum(const std::string& workload, const HostInputs& in, long long n) {
    if (workload != "sumchain") return 0.0;
    const auto& a = in.arrays.at("a"); const auto& c = in.arrays.at("c");
    double s = 0.0;
    for (long long i = 0; i < n; ++i) { double v = static_cast<double>(a[i]) * c[i] + a[i]; s += std::fabs((v > 0.0 ? v : 0.0) * c[i]); }
    return s;
}

// JSON has no NaN/Inf: a non-finite error is written as null (the collector reads null as "incorrect, error unbounded").
struct JNum { double v; };
inline std::ostream& operator<<(std::ostream& o, JNum j) { if (std::isfinite(j.v)) o << j.v; else o << "null"; return o; }

// Result of comparing a device result to the reference.
struct CheckResult { bool ok; double worstRel; long long worstIndex; };

// absScale > 0 marks a scalar reduction: its error is judged against the sum of |terms| (2e-5 of it), not against
// the value of the sum, so a kernel that silently drops a few thousand terms cannot hide inside the tolerance.
constexpr double kTolerance = 2e-5;
inline CheckResult checkOutput(const std::vector<float>& got, const std::vector<double>& ref, double absScale = 0.0) {
    CheckResult r{true, 0.0, -1};
    if (got.size() != ref.size()) return CheckResult{false, INFINITY, -1};
    if (absScale > 0.0 && got.size() == 1) {
        if (!std::isfinite(got[0])) return CheckResult{false, INFINITY, 0};
        r.worstRel = std::fabs(static_cast<double>(got[0]) - ref[0]) / absScale; r.worstIndex = 0;
        r.ok = r.worstRel <= kTolerance;
        return r;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return CheckResult{false, INFINITY, static_cast<long long>(i)};   // NaN/Inf never passes
        double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        double rel = err / (1.0 + std::fabs(ref[i]));   // mixed absolute/relative: robust near zero
        if (!(rel <= r.worstRel)) { r.worstRel = rel; r.worstIndex = static_cast<long long>(i); }
    }
    r.ok = r.worstRel <= kTolerance;   // fp32 chains + summation order; 10x above what a correct kernel does, far below a dropped term
    return r;
}

// The minimum traffic of the best TWO-PASS (reduce, then consume) schedule for each workload, in floats per element.
// It is not an absolute lower bound: a grid-persistent kernel that keeps the data on chip across the reduction
// could move fewer (Chapter 40). It is the yardstick for "% of roofline" among schedules of this shape: a system
// that moves more is wasting bandwidth, whatever its kernel count.
//   diamond:    read a, [recompute t5], read a again, write y          -> 3   (materializing t5 costs 4+)
//   chain8:     read a, read c, write y                                -> 3
//   sumchain:   read a, read c                                         -> 2
//   meancenter: read x for the sum, read x and write y for the centre  -> 3
//   stream:     read x, write y (the copy that defines the machine's achievable bandwidth) -> 2
inline double minimumFloatsPerElem(const std::string& workload) {
    if (workload == "diamond") return 3.0;
    if (workload == "chain8") return 3.0;
    if (workload == "sumchain") return 2.0;
    if (workload == "meancenter") return 3.0;
    if (workload == "stream") return 2.0;
    return 0.0;
}
```
<!-- listing:bench_common.hpp:end -->

<!-- listing:bench_runtime.hpp:begin -->
```cpp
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
```
<!-- listing:bench_runtime.hpp:end -->

<!-- listing:111_bench_cuda.cu:begin -->
```cuda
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
```
<!-- listing:111_bench_cuda.cu:end -->

<!-- listing:117_collect_results.py:begin -->
```python
#!/usr/bin/env python3
"""Chapter 35: turn the harness JSON files into the tables in Part 8 -- mechanically, with no editing.

Reads any of results_cuda.json (111_bench_cuda.cu), results_python.json (116_bench_python.py) and
results_gemm.json (113_bench_gemm.cu) and writes Markdown. Every number in the output is copied or
derived (ratio, percentage) from a row in those files; nothing is typed by hand, so a table pasted
into a chapter can be regenerated and diffed. Systems that failed their correctness check are listed
in their own section and excluded from every ranking.

  python3 117_collect_results.py --cuda results_cuda.json --python results_python.json \
                                 --gemm results_gemm.json --out part8_tables.md
  python3 117_collect_results.py --self-test      # exercises the code on synthetic rows (NOT results)

The "verdict" line under each table states only what the numbers say: Hammer's rank among the correct
EXTERNAL systems (Hammer's own ablation variants are listed but do not count as competitors) and its time as a
fraction of the fastest one. The claims table (C1-C6) is evaluated mechanically from the same rows, at the decisive
sizes (n >= 2^26); sizes 2^24 .. 2^26 are shown as informational. It never rounds a loss into a win.
"""
import argparse
import json
import sys
from collections import defaultdict

DISPLAY = {
    "fused_v2": "CUDA Hammer, fusion + v2 backend",
    "unfused_v2": "CUDA Hammer, no fusion, v2 backend",
    "fused_v1": "CUDA Hammer, fusion + Chapter 18 backend",
    "fused_v2_remat": "CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc)",
    "fused_v2_remat_rev": "CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2)",
    "hand_unfused": "hand CUDA, one kernel per op",
    "hand_fused": "hand CUDA, best fused",
    "hand_fused_rev": "hand CUDA, best fused, output pass in reverse order (post-hoc 2)",
    "torch_eager": "PyTorch eager",
    "torch_compile": "torch.compile",
    "triton": "Triton (best of its configs)",
    "cutile": "cuTile",
}
HAMMER = "fused_v2"
HAMMER_VARIANTS = ("fused_v2", "unfused_v2", "fused_v1", "fused_v2_remat", "fused_v2_remat_rev", "hand_fused_rev")   # Hammer's own rows and post-hoc variants: ablations, never competitors in C1-C7
DECISIVE_N = 1 << 26                  # claims C1-C6 are decided here; 2^24 <= n < 2^26 is informational
PARITY = 1.10
WORKLOADS = ["chain8", "sumchain", "meancenter", "diamond"]
WL_TITLE = {
    "chain8": "chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)",
    "sumchain": "sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)",
    "meancenter": "meancenter -- y = x - mean(x) (3 floats/elem)",
    "diamond": "diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)",
}


def load(path):
    if not path:
        return None
    with open(path) as fh:
        d = json.load(fh)
    if d.get("schema") != 1:
        raise SystemExit("%s: unsupported schema %r" % (path, d.get("schema")))
    return d


def family(system):
    for key in ("triton", "cutile"):
        if system.startswith(key):
            return key
    return system


def normalize(cuda, py):
    """-> list of dict(workload, n, system, kernels, correct, median_ms, useful_gbps, note, cfg, compile_s).

    Python rows at the probe size are not results: a (workload, configuration) that fails ANY probe row is marked
    failed at every size (the CUDA harness already applies its probes before timing)."""
    rows = []
    if cuda:
        for r in cuda["results"]:
            rows.append(dict(workload=r["workload"], n=r["n"], system=r["mode"], cfg=r["plan"], kernels=r.get("kernels"),
                             correct=r["correct"], median_ms=r.get("median_ms"), p10=r.get("p10_ms"), p90=r.get("p90_ms"),
                             useful_gbps=r.get("useful_gbps"), note=r.get("note", ""), compile_s=None))
    if py:
        probe_bad = {}
        for r in py["results"]:
            if r.get("probe") and not r.get("correct", False):
                probe_bad[(r["workload"], r["system"])] = r.get("note", "failed the small-n probe")
        for r in py["results"]:
            if r.get("probe"):
                continue
            bad = probe_bad.get((r["workload"], r["system"]))
            rows.append(dict(workload=r["workload"], n=r["n"], system=family(r["system"]), cfg=r["system"], kernels=r.get("kernels"),
                             correct=r.get("correct", False) and bad is None, median_ms=r.get("median_ms"), p10=r.get("p10_ms"), p90=r.get("p90_ms"),
                             useful_gbps=r.get("useful_gbps"), note=("probe: " + bad) if bad else r.get("note", ""), compile_s=r.get("compile_s")))
    return rows


def best_of_family(rows):
    """Keep the fastest correct row of each (workload, n, system); configs of one family collapse into it."""
    best = {}
    for r in rows:
        if not r["correct"] or r["median_ms"] is None:
            continue
        key = (r["workload"], r["n"], r["system"])
        if key not in best or r["median_ms"] < best[key]["median_ms"]:
            best[key] = r
    return best


def fmt(x, nd=3):
    return "-" if x is None else ("%.*f" % (nd, x))


CLAIMS = [  # (id, other system, rule, text)
    ("C1", "hand_fused", "parity", "parity with hand-written fused CUDA"),
    ("C2", "unfused_v2", "faster", "fusion pays (fused faster than unfused, same backend)"),
    ("C3", "fused_v1", "faster", "the new backend pays (v2 faster than Chapter 18's, both fused)"),
    ("C4", "triton", "parity", "parity with Triton (best of its configurations)"),
    ("C5", "torch_compile", "parity", "parity with torch.compile"),
    ("C6", "cutile", "parity", "parity with cuTile"),
]
C2_REQUIRED = ("chain8", "sumchain", "diamond")   # where the unfused plan moves more bytes than the fused one


def claims_table(rows, best, sizes, out):
    """Decide C1-C6 from the rows. A claim holds only if EVERY required workload passes at EVERY decisive size;
    a missing or failed comparison row makes it UNDECIDED, never a pass. One failing workload fails the claim."""
    fail_note = {}
    for r in rows:
        if not r["correct"]:
            fail_note.setdefault((r["workload"], r["n"], r["system"]), r["note"] or "did not run")
    out.append("### Claims C1-C6 (mechanical)\n")
    out.append("Decisive size: n >= %d. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most %.2fx the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.\n" % (DECISIVE_N, PARITY))
    out.append("| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |")
    out.append("|---|---|---:|:-:|---:|---|---:|---:|---|")
    status = {c[0]: [] for c in CLAIMS}
    for n in [x for x in sizes if x >= (1 << 24)]:
        for wl in WORKLOADS:
            h = best.get((wl, n, HAMMER))
            for cid, other, rule, _ in CLAIMS:
                required = not (cid == "C2" and wl not in C2_REQUIRED)
                o = best.get((wl, n, other))
                decisive = n >= DECISIVE_N
                if h is None and (wl, n, HAMMER) in fail_note:
                    ratio = None
                    verdict = "FAIL (Hammer output incorrect: %s)" % fail_note[(wl, n, HAMMER)]   # a wrong compiler fails the claim, it does not leave it open
                elif cid == "C3" and h is not None and o is None and (wl, n, other) in fail_note:
                    ratio = None
                    verdict = "V1-FAILED (Chapter 18's plan did not produce a correct result: %s)" % fail_note[(wl, n, other)]
                elif h is None or o is None:
                    why = "no correct Hammer row" if h is None else "no correct %s row: %s" % (DISPLAY.get(other, other), fail_note.get((wl, n, other), "not run"))
                    verdict = "UNDECIDED (%s)" % why
                    ratio = None
                else:
                    ratio = h["median_ms"] / o["median_ms"]
                    ok = ratio <= PARITY if rule == "parity" else ratio < 1.0
                    overlap = (h["p10"] is not None and o["p10"] is not None and h["p10"] <= o["p90"] and o["p10"] <= h["p90"])
                    verdict = ("PASS" if ok else "FAIL") + (" (noise)" if overlap and not ok else "")
                    if rule != "parity" and ok and overlap:
                        verdict = "UNDECIDED (faster, but the p10-p90 ranges overlap: within noise)"   # a "faster" claim needs separated ranges
                    if not required:
                        verdict = "info only: " + verdict
                if decisive and required:
                    status[cid].append("UNDECIDED" if verdict.startswith("UNDECIDED") else verdict.split(" ")[0])
                out.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                    cid, wl, n, "yes" if decisive else "no", fmt(h["median_ms"], 4) if h else "-", DISPLAY.get(other, other),
                    fmt(o["median_ms"], 4) if o else "-", ("%.2fx" % ratio) if ratio is not None else "-", verdict))
    out.append("\n| claim | statement | overall (decisive rows only) |\n|---|---|---|")
    for cid, other, rule, text in CLAIMS:
        st = status[cid]
        if not st:
            overall = "UNDECIDED (no decisive-size rows)"
        elif "FAIL" in st:
            overall = "FAIL (%d of %d required rows failed)" % (st.count("FAIL"), len(st))
        elif "UNDECIDED" in st:
            overall = "UNDECIDED (%d of %d required rows have no comparison)" % (st.count("UNDECIDED"), len(st))
        elif "V1-FAILED" in st:
            overall = "UNDECIDED (%d of %d Chapter 18 comparison rows failed correctness; no speedup is measurable there)" % (st.count("V1-FAILED"), len(st))
        else:
            overall = "PASS (%d of %d required rows)" % (len(st), len(st))
        out.append("| %s | %s | %s |" % (cid, text, overall))
    out.append("")
    cs = [r for r in rows if r.get("compile_s")]
    if cs:
        out.append("### torch.compile first-call (compile) time, excluded from the timings above\n")
        out.append("| workload | n | compile s |\n|---|---:|---:|")
        for r in cs:
            out.append("| %s | %d | %.1f |" % (r["workload"], r["n"], r["compile_s"]))
        out.append("")


POSTHOC_PARITY_AGAINST = ("hand_fused", "triton", "torch_compile")


def posthoc_table(rows, best, sizes, out):
    """C8 (POST-HOC): registered after the first H100 results showed diamond 1.74x behind. It is a hypothesis test of the
    diagnosis (the loss is the materialized shared intermediate), not a re-run of C1-C7, which keep their original
    definition and verdicts. Rematerialization changes only diamond (the plan is identical to fused_v2 elsewhere).
    C8 holds iff, at every decisive size, diamond with rematerialization is (a) within PARITY of hand CUDA, Triton and
    torch.compile and (b) faster than diamond without it with non-overlapping p10-p90 ranges."""
    fail_note = {(r["workload"], r["n"], r["system"]): (r["note"] or "did not run") for r in rows if not r["correct"]}
    out.append("### C8 (post-hoc, registered after the first H100 results): rematerialization closes the diamond gap\n")
    out.append("Diamond only: the rematerialization pass changes no other workload (the generator proves each plan identical to `fused_v2`). C1-C7 above are unchanged and keep their verdicts. A pass here is evidence that the diagnosis was right, not a pre-registered win.\n")
    out.append("| n | decisive | remat ms | comparison | comparison ms | ratio | verdict |")
    out.append("|---:|:-:|---:|---|---:|---:|---|")
    verdicts = []
    for n in [x for x in sizes if x >= (1 << 24)]:
        h = best.get(("diamond", n, "fused_v2_remat"))
        decisive = n >= DECISIVE_N
        for other in POSTHOC_PARITY_AGAINST + ("fused_v2",):
            o = best.get(("diamond", n, other))
            if h is None:
                failure = fail_note.get(("diamond", n, "fused_v2_remat"))
                v = ("FAIL (remat output incorrect: %s)" % failure) if failure is not None else "UNDECIDED (no measured remat row: not run)"
                ratio = None
            elif o is None:
                v = "UNDECIDED (no correct %s row: %s)" % (DISPLAY.get(other, other), fail_note.get(("diamond", n, other), "not run"))
                ratio = None
            else:
                ratio = h["median_ms"] / o["median_ms"]
                if other == "fused_v2":
                    separated = (h["p90"] is not None and o["p10"] is not None and h["p90"] < o["p10"])
                    v = "PASS" if (ratio < 1.0 and separated) else ("UNDECIDED (faster, ranges overlap)" if ratio < 1.0 else "FAIL")
                else:
                    v = "PASS" if ratio <= PARITY else "FAIL"
            if decisive:
                verdicts.append("UNDECIDED" if v.startswith("UNDECIDED") else v.split(" ")[0])
            out.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                n, "yes" if decisive else "no", fmt(h["median_ms"], 4) if h else "-", DISPLAY.get(other, other),
                fmt(o["median_ms"], 4) if o else "-", ("%.2fx" % ratio) if ratio is not None else "-", v))
    if not verdicts:
        overall = "UNDECIDED (no decisive-size rows)"
    elif "FAIL" in verdicts:
        overall = "FAIL (%d of %d required rows failed)" % (verdicts.count("FAIL"), len(verdicts))
    elif "UNDECIDED" in verdicts:
        overall = "UNDECIDED (%d of %d required rows undecided)" % (verdicts.count("UNDECIDED"), len(verdicts))
    else:
        overall = "PASS (%d of %d required rows)" % (len(verdicts), len(verdicts))
    out.append("\n| claim | statement | overall (decisive rows only) |\n|---|---|---|")
    out.append("| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | %s |" % overall)
    out.append("")


def posthoc2_table(rows, best, sizes, out):
    """C9 (POST-HOC 2, registered after the post-hoc H100 run and before this one): walking the output pass of a two-pass plan
    in reverse order lets its first loads hit in L2 (the last slice of the input is what the first pass read last).
    C9 holds iff, at every decisive size (n >= 2^26),
      (a) diamond remat_rev is faster than diamond remat with non-overlapping p10-p90 ranges, AND
      (b) the saving is the signature of a cache effect: the ABSOLUTE saving dt = t(remat) - t(remat_rev) at 2^26 stays within
          [0.67, 1.5]x of the saving at 2^24 (an L2 hit saves a fixed number of bytes, because L2 has a fixed size, so the
          saving in milliseconds should not grow with n; a saving that scales with n would point at something else).
    The hand-CUDA twin gets the same change and its saving is reported as the control; the ratio against hand_fused_rev is shown
    for information, and so is the comparison with the ORIGINAL hand_fused (not like for like)."""
    fail_note = {(r["workload"], r["n"], r["system"]): (r["note"] or "did not run") for r in rows if not r["correct"]}
    out.append("### C9 (post-hoc 2, registered after the post-hoc H100 run): a reverse-order output pass\n")
    out.append("Diamond only. The only change is the order in which the output kernels visit elements; every element is computed from the same inputs by the same arithmetic. The hand-CUDA twin gets the same change, so the like-for-like rows compare the same trick. C1-C8 above are unchanged. A saving that is consistent with an L2 effect is an inference from timings, not a measurement of the cache.\n")
    out.append("| n | decisive | comparison | remat_rev ms | comparison ms | ratio | role | verdict |")
    out.append("|---:|:-:|---|---:|---:|---:|---|---|")
    verdicts = []
    spec = [("fused_v2_remat", "remat_rev vs remat (does the order help Hammer?)", "decides (a)"),
            ("hand_fused_rev", "remat_rev vs hand_fused_rev (same trick in hand CUDA)", "information"),
            ("hand_fused", "remat_rev vs the ORIGINAL hand_fused (not like for like)", "information")]
    for n in [x for x in sizes if x >= (1 << 24)]:
        h = best.get(("diamond", n, "fused_v2_remat_rev"))
        decisive = n >= DECISIVE_N
        for other, label, role in spec:
            o = best.get(("diamond", n, other))
            if h is None:
                failure = fail_note.get(("diamond", n, "fused_v2_remat_rev"))
                v = ("FAIL (reverse-order output incorrect: %s)" % failure) if failure is not None else "UNDECIDED (no measured remat_rev row: not run)"
                ratio = None
            elif o is None:
                v = "UNDECIDED (no correct %s row: %s)" % (DISPLAY.get(other, other), fail_note.get(("diamond", n, other), "not run"))
                ratio = None
            else:
                ratio = h["median_ms"] / o["median_ms"]
                if other == "fused_v2_remat":
                    separated = (h["p90"] is not None and o["p10"] is not None and h["p90"] < o["p10"])
                    v = "PASS" if (ratio < 1.0 and separated) else ("UNDECIDED (faster, ranges overlap)" if ratio < 1.0 else "FAIL")
                    if 0.985 < ratio < 1.0:
                        v = "UNDECIDED (positive gain below the registered 1.5% floor)"
                else:
                    v = "information only"
            if decisive and role.startswith("decides"):
                verdicts.append("UNDECIDED" if v.startswith("UNDECIDED") else v.split(" ")[0])
            out.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                n, "yes" if decisive else "no", label, fmt(h["median_ms"], 4) if h else "-", fmt(o["median_ms"], 4) if o else "-",
                ("%.2fx" % ratio) if ratio is not None else "-", role, v))
    # (b) the constant-saving test, and the hand-CUDA control, from absolute savings in ms
    out.append("\n| quantity | n = 2^24 | n = 2^26 | 2^26 / 2^24 | verdict |\n|---|---:|---:|---:|---|")
    def saving(system_fwd, system_rev, n):
        f, r = best.get(("diamond", n, system_fwd)), best.get(("diamond", n, system_rev))
        return None if (f is None or r is None) else f["median_ms"] - r["median_ms"]
    n_lo, n_hi = 1 << 24, DECISIVE_N
    sv = {}
    for label, fwd, rev in (("Hammer: t(remat) - t(remat_rev), ms", "fused_v2_remat", "fused_v2_remat_rev"),
                            ("control, hand CUDA: t(hand_fused) - t(hand_fused_rev), ms", "hand_fused", "hand_fused_rev")):
        lo, hi = saving(fwd, rev, n_lo), saving(fwd, rev, n_hi)
        sv[fwd] = (lo, hi)
        if lo is None or hi is None:
            ratio_s, v = "-", "UNDECIDED (a row is missing)"
        elif 0 < hi < 0.015 * best[("diamond", n_hi, fwd)]["median_ms"]:
            ratio_s, v = "-", "UNDECIDED (decisive gain below the registered 1.5% floor)"
        elif lo <= 0 or hi <= 0:
            ratio_s, v = "-", "no saving at one of the sizes"
        else:
            r = hi / lo
            ratio_s = "%.2fx" % r
            v = "constant saving (within 0.67-1.5x)" if 0.67 <= r <= 1.5 else "saving changes with n"
        out.append("| %s | %s | %s | %s | %s |" % (label, fmt(lo, 4), fmt(hi, 4), ratio_s, v))
        if fwd == "fused_v2_remat":
            verdicts.append("UNDECIDED" if v.startswith("UNDECIDED") else ("PASS" if v.startswith("constant") else "FAIL"))
    if not any(n >= DECISIVE_N for n in sizes) or not verdicts:
        overall = "UNDECIDED (no decisive-size rows)"
    elif "FAIL" in verdicts:
        overall = "FAIL (%d of %d required checks failed)" % (verdicts.count("FAIL"), len(verdicts))
    elif "UNDECIDED" in verdicts:
        overall = "UNDECIDED (%d of %d required checks undecided)" % (verdicts.count("UNDECIDED"), len(verdicts))
    else:
        overall = "PASS (%d of %d required checks)" % (len(verdicts), len(verdicts))
    out.append("\n| claim | statement | overall (decisive rows only) |\n|---|---|---|")
    out.append("| C9 (post-hoc 2) | a reverse-order output pass makes diamond remat faster, by a saving that does not grow with n | %s |" % overall)
    out.append("")


def cuda_tables(cuda, py, out):
    rows = normalize(cuda, py)
    best = best_of_family(rows)
    stream = {}
    for r in rows:
        if r["workload"] == "stream" and r["correct"] and r["useful_gbps"]:
            stream[r["n"]] = max(stream.get(r["n"], 0.0), r["useful_gbps"])   # best of the wave variants
    sizes = sorted({r["n"] for r in rows})
    out.append("### Device\n")
    for name, d in (("CUDA harness", cuda), ("Python harness", py)):
        if d:
            dev = d["device"]
            out.append("- %s: %s, compute capability %s, %s SMs; settings %s" % (name, dev["name"], dev["cc"], dev.get("sms"), json.dumps(d["settings"])))
    if py:
        out.append("- versions: %s" % json.dumps(py["versions"]))
    out.append("")
    if stream:
        out.append("Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): " +
                   ", ".join("n=%d: %.0f GB/s" % (n, g) for n, g in sorted(stream.items())) + "\n")
    for wl in WORKLOADS:
        out.append("### %s\n" % WL_TITLE[wl])
        for n in sizes:
            sel = [(k[2], v) for k, v in best.items() if k[0] == wl and k[1] == n]
            if not sel:
                continue
            sel.sort(key=lambda kv: kv[1]["median_ms"])
            fastest = sel[0][1]["median_ms"]
            out.append("**n = %d**\n" % n)
            out.append("| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |")
            out.append("|---|---:|---:|---:|---:|---:|---:|")
            for system, r in sel:
                roof = stream.get(n)
                pct = (100.0 * r["useful_gbps"] / roof) if (roof and r["useful_gbps"]) else None
                cfg = "" if r["cfg"] in (r["system"],) else " (%s)" % r["cfg"].split("[", 1)[-1].rstrip("]") if "[" in r["cfg"] else ""
                out.append("| %s%s | %s | %s | %s-%s | %s | %s | %.2fx |" % (
                    DISPLAY.get(system, system), cfg, r["kernels"] if r["kernels"] is not None else "-", fmt(r["median_ms"], 4),
                    fmt(r["p10"], 4), fmt(r["p90"], 4), fmt(r["useful_gbps"], 1), fmt(pct, 1), r["median_ms"] / fastest))
            ext = [(k, v) for k, v in sel if k not in HAMMER_VARIANTS]
            ranked = [k for k, _ in ext]
            if HAMMER in dict(sel) and ext:
                h = dict(sel)[HAMMER]
                pos = [k for k, _ in sorted(ext + [(HAMMER, h)], key=lambda kv: kv[1]["median_ms"])].index(HAMMER) + 1
                lead = min(ext, key=lambda kv: kv[1]["median_ms"])
                tie = (h["p10"] is not None and lead[1]["p90"] is not None and h["p10"] <= lead[1]["p90"] and lead[1]["p10"] <= h["p90"])
                out.append("\nVerdict (mechanical): CUDA Hammer fused ranks %d of %d among correct external systems plus itself; its time is %.2fx the fastest external system (%s)%s.\n" % (
                    pos, len(ext) + 1, h["median_ms"] / lead[1]["median_ms"], DISPLAY.get(lead[0], lead[0]),
                    "; the p10-p90 spreads overlap, so the ordering is within measurement noise" if tie else ""))
            else:
                out.append("\nVerdict: no correct CUDA Hammer fused row for this size.\n")
    claims_table(rows, best, sizes, out)
    # An incorrect remat plan still has to decide C8 as FAIL; filtering through best would hide it entirely.
    if any(r["system"] == "fused_v2_remat" for r in rows):
        posthoc_table(rows, best, sizes, out)
    if any(r["system"] == "fused_v2_remat_rev" for r in rows):
        posthoc2_table(rows, best, sizes, out)
    fails = [r for r in rows if not r["correct"]]
    out.append("### Systems that failed correctness or did not run\n")
    if not fails:
        out.append("None.\n")
    else:
        out.append("| workload | n | system | note |\n|---|---:|---|---|")
        for r in fails:
            out.append("| %s | %d | %s | %s |" % (r["workload"], r["n"], r["cfg"], (r["note"] or "").replace("|", "/")))
        out.append("")


def gemm_tables(g, out):
    out.append("### GEMM + bias + ReLU\n")
    dev = g["device"]
    out.append("- %s, compute capability %s, %s SMs; settings %s\n" % (dev["name"], dev["cc"], dev.get("sms"), json.dumps(g["settings"])))
    sizes = sorted({(r["m"], r["n"], r["k"]) for r in g["results"]})
    for (m, n_, k_) in sizes:
        rows = [r for r in g["results"] if (r["m"], r["n"], r["k"]) == (m, n_, k_)]
        ok = sorted([r for r in rows if r["correct"]], key=lambda r: -r["gflops"])
        out.append(("**M = N = K = %d**\n" % m) if (m == n_ == k_) else ("**M = %d, N = %d, K = %d**\n" % (m, n_, k_)))
        out.append("| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |")
        out.append("|---|---|---:|---:|---:|---:|")
        fp32 = [r["gflops"] for r in ok if r["precision"] == "fp32"]
        best32 = max(fp32) if fp32 else None
        bestall = ok[0]["gflops"] if ok else None
        for r in ok:
            p32 = "%.1f" % (100.0 * r["gflops"] / best32) if (best32 and r["precision"] == "fp32") else "-"
            pall = "%.1f" % (100.0 * r["gflops"] / bestall) if bestall else "-"
            out.append("| %s | %s | %.4f | %.0f | %s | %s |" % (r["system"] + (" (post-hoc)" if r["system"].startswith("hammer_v2_") else ""), r["precision"], r["median_ms"], r["gflops"], p32, pall))
        hammer = [r for r in ok if r["family"] == "hammer"]
        pre = [r for r in hammer if not r["system"].startswith("hammer_v2_")]
        post = [r for r in hammer if r["system"].startswith("hammer_v2_")]
        out.append("")
        if pre and best32:
            h = max(pre, key=lambda r: r["gflops"])
            out.append("Verdict (mechanical): best Hammer configuration" + (" of the original template" if post else "") + " (%s) reaches %.1f%% of the best correct FP32 system and %.1f%% of the best correct system overall." % (
                h["system"], 100.0 * h["gflops"] / best32, 100.0 * h["gflops"] / bestall))
        if post and best32:
            h = max(post, key=lambda r: r["gflops"])
            scope = "Chapters 41–42" if any(r["system"] == "hammer_v2_t64x128" for r in post) else "Chapter 41"
            out.append(("\nPost-hoc kernel (%s, written after the first H100 results; descriptive, no pass threshold): " % scope) + "%s reaches %.1f%% of the best correct FP32 system and %.1f%% of the best correct system overall." % (
                h["system"], 100.0 * h["gflops"] / best32, 100.0 * h["gflops"] / bestall))
        out.append("")
        for r in rows:
            if not r["correct"]:
                out.append("- FAILED/NOT RUN: %s (%s)" % (r["system"], r.get("note", "")))
        out.append("")


# ----------------------------------------------------------------------------------------------------------------------
# Chapter 42: the FROZEN evaluator for acceptance criteria A1 to A8 of the BF16 projection (125_bench_lt_projection.cu).
# It is written, self-tested on synthetic rows and committed BEFORE any GPU run, so the verdicts cannot be shaped by the data. Every
# threshold below is the registered one in Section 42.5 and 42.6 of the chapter. A verdict is PASS, FAIL, UNDECIDED (the method or the data
# cannot support either), VOID (a criterion it depends on failed) or MANUAL (needs a human, for example the nsys kernel names).
# ----------------------------------------------------------------------------------------------------------------------

LT_PREFILL_RATIO_MAX = 1.05       # A4: ratio of medians in each batch
LT_AUDIT_RATIO_MIN = 0.97         # A4: below this the result is held until an identity audit
LT_HOST_LIMIT_US = 1.0            # A5: upper bound of the 95 percent interval
LT_VOID_GROUP_FRACTION = 0.25     # A5: a batch with more void groups than this fraction of its groups is voided
LT_CLOCK_DRIFT_MAX = 0.05         # A4, A5, A6: a batch whose SM clock varies by more than this fraction is voided


def lt_parse_clocks(path):
    """clocks.csv from `TZ=UTC nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits -lms 100`; returns [(unix_us, mhz)]."""
    import datetime
    rows = []
    with open(path) as fh:
        for ln in fh:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) < 2:
                continue
            try:
                t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc)
                rows.append((t.timestamp() * 1e6, float(parts[1])))
            except ValueError:
                continue
    return rows


def lt_batch_clock_ok(row, clocks):
    """None when no clock log was supplied (the caller then says UNDECIDED), else True/False."""
    if clocks is None:
        return None
    t0, t1 = row.get("unix_start_us"), row.get("unix_end_us")
    if t0 is None or t1 is None:
        return None
    pts = [mhz for (t, mhz) in clocks if t0 <= t <= t1]
    if len(pts) < 2:
        return None
    return (max(pts) - min(pts)) / max(pts) <= LT_CLOCK_DRIFT_MAX


def lt_evaluate(a, b=None, clocks=None):
    """a: results of the correctness/identity/capture process; b: results of the timing process (may be the same dict). Returns an ordered dict id -> (verdict, why)."""
    v = {}
    c = (a or {}).get("correctness")
    if c is None:
        v["A1"] = ("NOT_RUN", "no correctness section")
    else:
        why = []
        bad = c["failed"] > 0 or c["fixtures_error"] > 0 or c["silent_wrong_outputs"] > 0 or c["aligned_served"] == 0 or len(c["registered"]) != 3 or not all(r["ok"] for r in c["registered"])
        if bad:
            v["A1"] = ("FAIL", "failed=%d errors=%d silent=%d aligned_served=%d registered_ok=%s" % (c["failed"], c["fixtures_error"], c["silent_wrong_outputs"], c["aligned_served"], [r["ok"] for r in c["registered"]]))
        else:
            rne = c.get("rne_hypothesis", "UNDECIDED")
            v["A1"] = ("PASS", "all served fixtures and the three registered shapes pass; rounding hypothesis (nearest-even store, FP32 partial sums): %s; %d aligned fixtures refused" % (rne, c["aligned_refused"]))
    # A2 and A3: identity must hold in EVERY process that timed anything
    procs = [x for x in (a, b) if x is not None]
    idrows, a3 = [], []
    for x in procs:
        idn = x.get("identity")
        if idn is None:
            v["A2"] = ("NOT_RUN", "a process has no identity section"); break
        idrows += idn["rows"]; a3.append(idn["a3_plans_equal_keys"])
        if sorted(r["shape"] for r in idn["rows"]) != ["D1", "D2", "P1"]:
            v["A2"] = ("FAIL", "identity must contain exactly P1, D1 and D2 in each process"); break
    else:
        okrows = all(r["bitwise_equal"] and r["algo_equal"] and r["kernel_sequence_equal"] and r["captures_ok"] and r["kernels_hammer"] > 0 for r in idrows)
        versions = {x["identity"]["cublaslt_version"] for x in procs}
        if okrows and len(versions) == 1:
            v["A2"] = ("PASS", "bitwise, whole-algorithm and kernel-sequence identity in %d process(es); nsys kernel names: MANUAL" % len(procs))
        else:
            v["A2"] = ("FAIL", "identity rows ok=%s, library versions=%s" % (okrows, sorted(versions)))
        cap = (b or a or {}).get("capture")
        created = 0 if cap is None else cap["plans_created_during_capture"] + cap["workspaces_created_during_capture"]
        v["A3"] = ("PASS", "plans equal keys in every process; nothing created inside a capture") if all(a3) and created == 0 else ("FAIL", "a3=%s created_in_capture=%s" % (a3, created))
    v.setdefault("A3", ("NOT_RUN", "no identity section"))
    cap = (b or a or {}).get("capture") or (a or {}).get("capture")
    if cap is None:
        v["A7"] = ("NOT_RUN", "no capture section")
    else:
        keys = ["warm_calls_ok", "captured_calls_ok", "capture_ended_ok", "graph_replay_bitwise_equal_to_eager", "two_streams_bitwise_equal_to_serial"]
        ok = all(cap[k] for k in keys) and cap["plans_created_during_capture"] == 0 and cap["workspaces_created_during_capture"] == 0 and cap["capture_refusals_during_capture"] == 0
        if not ok:
            v["A7"] = ("FAIL", {k: cap[k] for k in keys})
        else:
            v["A7"] = ("PASS", "graph replay equals eager, nothing created under capture" + ("" if cap["two_stream_workspace_exercised"] else "; two-stream workspace sharing NOT EXERCISED (the chosen algorithm needs no workspace)"))
    v["A8"] = ("PASS", "no silent wrong outputs, no errors") if c is not None and c["silent_wrong_outputs"] == 0 and c["fixtures_error"] == 0 else (("FAIL", "silent wrong outputs or errors") if c is not None else ("NOT_RUN", "no correctness section"))
    gate = [v.get(k, ("NOT_RUN", ""))[0] for k in ("A1", "A2", "A3", "A7")]
    t = b if b is not None else a
    if any(g != "PASS" for g in gate):
        for k in ("A4", "A5", "A6"):
            v[k] = ("VOID", "A1, A2, A3 and A7 must all pass before any timing counts (stop rule)")
        return v
    # A4
    lat = [r for r in (t or {}).get("latency", []) if r["shape"] == "P1"]
    if len(lat) < 3:
        v["A4"] = ("NOT_RUN", "fewer than three P1 batches")
    else:
        cl = [lt_batch_clock_ok(r, clocks) for r in lat]
        if any(x is None for x in cl):
            v["A4"] = ("UNDECIDED", "no usable clock log for every batch (clocks.csv is required)")
        elif not all(cl):
            v["A4"] = ("UNDECIDED", "a batch's SM clock drifted by more than %.0f percent" % (100 * LT_CLOCK_DRIFT_MAX))
        else:
            ratios = [r["ratio"] for r in lat]
            if any(x > LT_PREFILL_RATIO_MAX for x in ratios): v["A4"] = ("FAIL", "ratios %s" % ratios)
            elif any(x < LT_AUDIT_RATIO_MIN for x in ratios): v["A4"] = ("AUDIT_REQUIRED", "ratio below %.2f: an identity audit must pass before this counts: %s" % (LT_AUDIT_RATIO_MIN, ratios))
            else: v["A4"] = ("PASS", "ratios %s" % ratios)
    # A5
    host = [r for r in (t or {}).get("host", [])]
    parts = {}
    for sh in ("D1", "D2"):
        rs = [r for r in host if r["shape"] == sh]
        if len(rs) < 3: parts[sh] = ("NOT_RUN", "fewer than three batches"); continue
        cl = [lt_batch_clock_ok(r, clocks) for r in rs]
        if any(x is None for x in cl): parts[sh] = ("UNDECIDED", "no usable clock log for every batch"); continue
        if not all(cl): parts[sh] = ("UNDECIDED", "a batch's SM clock drifted by more than %.0f percent" % (100 * LT_CLOCK_DRIFT_MAX)); continue
        if not all(r["method_valid"] for r in rs): parts[sh] = ("UNDECIDED", "null or positive control failed in a batch: the method cannot support the claim"); continue
        hv = [next(x for x in r["comparisons"] if x["label"] == "hammer_vs_direct") for r in rs]
        used = [x["groups_used"] + x["groups_void"] for x in hv]
        if any(x["groups_void"] > LT_VOID_GROUP_FRACTION * u for x, u in zip(hv, used)): parts[sh] = ("UNDECIDED", "more than a quarter of the groups were void in a batch"); continue
        his = [x["ci95_hi_us"] for x in hv]; los = [x["ci95_lo_us"] for x in hv]
        if all(h < LT_HOST_LIMIT_US for h in his): parts[sh] = ("PASS", "upper bounds %s" % his)
        elif any(l >= LT_HOST_LIMIT_US for l in los): parts[sh] = ("FAIL", "lower bounds %s" % los)
        else: parts[sh] = ("UNDECIDED", "an interval straddles one microsecond: upper bounds %s" % his)
    order = ["FAIL", "UNDECIDED", "NOT_RUN", "PASS"]
    worst = min(parts.values(), key=lambda p: order.index(p[0]))
    v["A5"] = (worst[0], "; ".join("%s: %s (%s)" % (k, p[0], p[1]) for k, p in parts.items()))
    # A6
    inc = (t or {}).get("incumbent", {})
    rows = inc.get("rows", []) if isinstance(inc, dict) else []
    res6 = []
    for sh in ("P1", "D1", "D2"):
        rs = [r for r in rows if r["shape"] == sh]
        if len(rs) < 3: res6.append((sh, "NOT_RUN")); continue
        cl = [lt_batch_clock_ok(r, clocks) for r in rs]
        if any(x is None for x in cl) or not all(cl): res6.append((sh, "UNDECIDED")); continue
        res6.append((sh, "PASS" if all(r.get("incumbent_correct_vs_relu_reference", False) and r["hammer_p90_us"] < r["incumbent_p10_us"] for r in rs) else "FAIL"))
    w6 = min(res6, key=lambda p: order.index(p[1]))
    v["A6"] = (w6[1], ", ".join("%s %s" % p for p in res6) + "; the incumbent's error is in the JSON (relu reference; elements that carry information are counted)")
    return v


def lt_table(v):
    out = ["| criterion | verdict | evidence |", "|---|---|---|"]
    for k in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
        verdict, why = v.get(k, ("NOT_RUN", ""))
        out.append("| %s | %s | %s |" % (k, verdict, str(why).replace("|", "/")))
    return out


def lt_self_test():
    """Synthetic rows (NOT results) for every branch of the evaluator."""
    import copy
    def idrow(sh): return {"shape": sh, "bitwise_equal": True, "algo_equal": True, "kernel_sequence_equal": True, "captures_ok": True, "kernels_hammer": 1, "kernels_direct": 1}
    def cmp_(lo, hi, void=0): return [{"label": "hammer_vs_direct", "ci95_lo_us": lo, "ci95_hi_us": hi, "groups_used": 600 - void, "groups_void": void}]
    def batch(sh, i, t0, ratio=1.0): return {"shape": sh, "batch": i, "ratio": ratio, "unix_start_us": t0, "unix_end_us": t0 + 5e4}
    base = {
        "correctness": {"failed": 0, "fixtures_error": 0, "silent_wrong_outputs": 0, "aligned_served": 12, "aligned_refused": 0, "rne_hypothesis": "TESTED_PASS", "registered": [{"ok": True}] * 3},
        "identity": {"cublaslt_version": 120000, "a3_plans_equal_keys": True, "rows": [idrow("P1"), idrow("D1"), idrow("D2")]},
        "capture": {"warm_calls_ok": True, "captured_calls_ok": True, "capture_ended_ok": True, "graph_replay_bitwise_equal_to_eager": True, "two_streams_bitwise_equal_to_serial": True,
                    "plans_created_during_capture": 0, "workspaces_created_during_capture": 0, "capture_refusals_during_capture": 0, "two_stream_workspace_exercised": True},
        "latency": [batch("P1", i, 1e6 * (i + 1)) for i in range(3)],
        "host": [dict(batch(sh, i, 2e6 + 1e5 * i + (0 if sh == "D1" else 1e6)), method_valid=True, comparisons=cmp_(0.1, 0.6)) for sh in ("D1", "D2") for i in range(3)],
        "incumbent": {"rows": [dict(batch(sh, i, 4e6 + 1e5 * i), hammer_p90_us=10.0, incumbent_p10_us=20.0, incumbent_correct_vs_relu_reference=True) for sh in ("P1", "D1", "D2") for i in range(3)]},
    }
    clocks = [(t * 1e4, 1980.0) for t in range(0, 600)]            # steady clock covering every synthetic batch (one sample per 10 ms)
    def ev(mut=None, clk=clocks):
        d = copy.deepcopy(base)
        if mut: mut(d)
        return lt_evaluate(d, None, clk)
    n_checks = [0]
    def expect(name, key, want, mut=None, clk=clocks):
        n_checks[0] += 1
        got = ev(mut, clk)[key][0]
        assert got == want, "%s: %s expected %s, got %s (%s)" % (name, key, want, got, ev(mut, clk)[key][1])
    expect("all good", "A1", "PASS"); expect("all good", "A2", "PASS"); expect("all good", "A3", "PASS"); expect("all good", "A4", "PASS")
    expect("all good", "A5", "PASS"); expect("all good", "A6", "PASS"); expect("all good", "A7", "PASS"); expect("all good", "A8", "PASS")
    expect("an errored fixture fails A1", "A1", "FAIL", lambda d: d["correctness"].update(fixtures_error=1))
    expect("no aligned fixture served fails A1", "A1", "FAIL", lambda d: d["correctness"].update(aligned_served=0))
    expect("a failed registered shape fails A1", "A1", "FAIL", lambda d: d["correctness"]["registered"].__setitem__(1, {"ok": False}))
    expect("a silent wrong output fails A8", "A8", "FAIL", lambda d: d["correctness"].update(silent_wrong_outputs=1))
    expect("different algorithm voids timing", "A2", "FAIL", lambda d: d["identity"]["rows"][1].update(algo_equal=False))
    expect("an A2 failure voids A4", "A4", "VOID", lambda d: d["identity"]["rows"][1].update(algo_equal=False))
    expect("an A7 failure voids A5", "A5", "VOID", lambda d: d["capture"].update(graph_replay_bitwise_equal_to_eager=False))
    expect("an empty captured kernel sequence fails A2", "A2", "FAIL", lambda d: d["identity"]["rows"][0].update(kernels_hammer=0))
    expect("a plan created under capture fails A3", "A3", "FAIL", lambda d: d["capture"].update(plans_created_during_capture=1))
    expect("a workspace created under capture fails A7", "A7", "FAIL", lambda d: d["capture"].update(workspaces_created_during_capture=1))
    expect("A4 ratio 1.06 in one batch fails", "A4", "FAIL", lambda d: d["latency"][1].update(ratio=1.06))
    expect("A4 ratio exactly 1.05 passes", "A4", "PASS", lambda d: d["latency"][1].update(ratio=1.05))
    expect("A4 ratio 0.95 requires an audit", "A4", "AUDIT_REQUIRED", lambda d: d["latency"][2].update(ratio=0.95))
    expect("A4 without a clock log is undecided", "A4", "UNDECIDED", None, None)
    expect("A4 with a drifting clock is undecided", "A4", "UNDECIDED", None, [(t * 1e4, 1980.0 if t % 2 else 1700.0) for t in range(600)])
    expect("A5 upper bound 1.0 fails to pass (straddle)", "A5", "UNDECIDED", lambda d: d["host"][0].update(comparisons=cmp_(0.5, 1.0)))
    expect("A5 interval straddling one microsecond is undecided", "A5", "UNDECIDED", lambda d: d["host"][0].update(comparisons=cmp_(0.5, 1.4)))
    expect("A5 interval wholly above one microsecond fails", "A5", "FAIL", lambda d: d["host"][4].update(comparisons=cmp_(1.2, 1.9)))
    expect("A5 with a failed control is undecided", "A5", "UNDECIDED", lambda d: d["host"][2].update(method_valid=False))
    expect("A5 with a quarter of the groups void is undecided", "A5", "UNDECIDED", lambda d: d["host"][3].update(comparisons=cmp_(0.1, 0.6, void=200)))
    expect("A6 overlapping p10 to p90 ranges fail", "A6", "FAIL", lambda d: d["incumbent"]["rows"][4].update(hammer_p90_us=25.0))
    expect("missing registered correctness cannot pass", "A1", "FAIL", lambda d: d["correctness"].update(registered=[]))
    expect("empty identity cannot pass", "A2", "FAIL", lambda d: d["identity"].update(rows=[]))
    expect("duplicate identity shape cannot pass", "A2", "FAIL", lambda d: d["identity"]["rows"][1].update(shape="P1"))
    expect("incorrect incumbent cannot establish replacement", "A6", "FAIL", lambda d: d["incumbent"]["rows"][0].update(incumbent_correct_vs_relu_reference=False))
    got = ev(lambda d: d["capture"].update(two_stream_workspace_exercised=False))["A7"]
    assert got[0] == "PASS" and "NOT EXERCISED" in got[1], got
    print("lt evaluator self-test: %d verdict checks passed" % (n_checks[0] + 1))


def self_test():
    """Synthetic rows only: proves the script runs, that failures and probe failures are excluded, and that the claims
    logic cannot turn a loss or a missing row into a pass. Prints a banner so the output can never pass for data."""
    N = 1 << 26

    def crow(plan, wl, mode, ms, p10=None, p90=None, gbps=50.0, ok=True, note=""):
        r = {"plan": plan, "workload": wl, "mode": mode, "n": N, "kernels": 1, "correct": ok}
        if ok:
            r.update(median_ms=ms, p10_ms=p10 if p10 is not None else ms * 0.95, p90_ms=p90 if p90 is not None else ms * 1.05, useful_gbps=gbps)
        else:
            r["note"] = note
        return r
    cuda = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {"reps": 1},
            "results": [
                crow("stream_hand_fused_w1", "stream", "hand_fused", 1.0, gbps=100.0),
                crow("stream_hand_fused_w2", "stream", "hand_fused", 0.9, gbps=110.0),
                crow("chain8_fused_v2", "chain8", "fused_v2", 2.0),
                crow("chain8_unfused_v2", "chain8", "unfused_v2", 6.0),
                crow("chain8_hand_fused_w1", "chain8", "hand_fused", 1.0),
                crow("chain8_hand_fused_w2", "chain8", "hand_fused", 1.5),
                crow("chain8_hand_unfused", "chain8", "hand_unfused", 0, ok=False, note="synthetic failure"),
                crow("chain8_fused_v1_n67108864", "chain8", "fused_v1", 0, ok=False, note="synthetic v1 failure"),
                crow("sumchain_fused_v2", "sumchain", "fused_v2", 0.99, p10=0.9, p90=1.1),
                crow("sumchain_unfused_v2", "sumchain", "unfused_v2", 1.0, p10=0.95, p90=1.05),
                crow("diamond_fused_v2", "diamond", "fused_v2", 0, ok=False, note="synthetic hammer wrong")]}
    py = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "versions": {},
          "results": [
              {"workload": "chain8", "system": "triton[BLOCK=1024,warps=4]", "n": 2048, "probe": True, "correct": False, "note": "synthetic probe failure"},
              {"workload": "chain8", "system": "triton[BLOCK=1024,warps=4]", "n": N, "correct": True, "median_ms": 0.1, "p10_ms": 0.1, "p90_ms": 0.1, "useful_gbps": 999.0},
              {"workload": "chain8", "system": "torch_compile", "n": N, "correct": True, "median_ms": 2.1, "p10_ms": 1.95, "p90_ms": 2.2, "useful_gbps": 40.0, "compile_s": 12.5}]}
    out = ["**SELF-TEST OUTPUT: SYNTHETIC ROWS, NOT BENCHMARK RESULTS**\n"]
    cuda_tables(cuda, py, out)
    text = "\n".join(out)
    assert "synthetic failure" in text and "synthetic probe failure" in text, text
    assert "999.0" not in text, "a system that failed its probe must not appear in any ranking"
    assert "| C1 | chain8 |" in text and "FAIL" in text, text                  # 2.0 / 1.0 = 2.00x is not parity
    assert "UNDECIDED (no correct Chapter 18 backend row" in text or "UNDECIDED (no correct CUDA Hammer, fusion + Chapter 18 backend row" in text, text
    assert "C5 | chain8" in text and "PASS (noise" not in text, text
    assert "12.5" in text, "compile time must be reported"
    # ---- C8 (post-hoc): synthetic rows only ----
    def drow(plan, mode, ms, p10=None, p90=None):
        return {"plan": plan, "workload": "diamond", "mode": mode, "n": N, "kernels": 2, "correct": True, "median_ms": ms,
                "p10_ms": p10 if p10 is not None else ms * 0.99, "p90_ms": p90 if p90 is not None else ms * 1.01, "useful_gbps": 100.0}
    cuda8 = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {"reps": 1}, "results": [
        drow("stream_hand_fused_w1", "hand_fused", 1.0), drow("diamond_fused_v2", "fused_v2", 0.47), drow("diamond_fused_v2_remat", "fused_v2_remat", 0.28),
        drow("diamond_hand_fused_w1", "hand_fused", 0.2755)]}
    cuda8["results"][0].update(workload="stream", useful_gbps=100.0)
    py8 = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "versions": {}, "results": [
        {"workload": "diamond", "system": "torch_compile", "n": N, "correct": True, "median_ms": 0.27, "p10_ms": 0.27, "p90_ms": 0.27, "useful_gbps": 1.0},
        {"workload": "diamond", "system": "triton[BLOCK=4096,warps=8]", "n": N, "correct": True, "median_ms": 0.27, "p10_ms": 0.27, "p90_ms": 0.27, "useful_gbps": 1.0}]}
    out8 = []
    cuda_tables(cuda8, py8, out8)
    t8 = "\n".join(out8)
    assert "C8 (post-hoc)" in t8 and "PASS (4 of 4" in t8.split("C8 (post-hoc) |")[-1], "C8 must pass on synthetic data that satisfies it\n" + t8
    cuda8["results"][2]["median_ms"] = 0.40   # a remat row 1.45x behind hand CUDA must FAIL C8
    out9 = []
    cuda_tables(cuda8, py8, out9)
    assert "FAIL (" in "\n".join(out9).split("C8 (post-hoc) |")[-1], "C8 must fail when remat is not at parity"
    assert "fastest external system (CUDA Hammer, rematerialization" not in t8, "a Hammer variant must never be judged as an external competitor"

    # A present but incorrect remat plan is a failure, even when no correct remat row exists at any size.
    import copy
    wrong8 = copy.deepcopy(cuda8)
    wrong8["results"][2].update(correct=False, note="synthetic remat output wrong")
    out_wrong = []
    cuda_tables(wrong8, py8, out_wrong)
    wrong_text = "\n".join(out_wrong)
    assert "### C8 (post-hoc" in wrong_text, "all-remat-wrong data must not hide the C8 table"
    assert "FAIL (remat output incorrect: synthetic remat output wrong)" in wrong_text
    assert "FAIL (4 of 4 required rows failed)" in wrong_text.split("| C8 (post-hoc) |")[-1]

    # A missing comparison supplies no speed evidence: it must leave C8 undecided, not pass by omission.
    for missing in POSTHOC_PARITY_AGAINST + ("fused_v2",):
        missing_cuda = copy.deepcopy(cuda8)
        missing_cuda["results"][2]["median_ms"] = 0.28
        missing_py = copy.deepcopy(py8)
        missing_cuda["results"] = [r for r in missing_cuda["results"]
                                   if not (r["workload"] == "diamond" and r["mode"] == missing)]
        missing_py["results"] = [r for r in missing_py["results"] if family(r["system"]) != missing]
        out_missing = []
        cuda_tables(missing_cuda, missing_py, out_missing)
        missing_text = "\n".join(out_missing)
        assert "| C8 (post-hoc) |" in missing_text
        assert "UNDECIDED (1 of 4 required rows undecided)" in missing_text.split("| C8 (post-hoc) |")[-1], missing_text

    # ---- C9 (post-hoc 2): synthetic rows at two sizes ----
    def c9rows(n, fwd, rev, hfwd, hrev, spread=0.003):
        def r(plan, mode, ms):
            return {"plan": plan, "workload": "diamond", "mode": mode, "n": n, "kernels": 2, "correct": True, "median_ms": ms,
                    "p10_ms": ms * (1 - spread), "p90_ms": ms * (1 + spread), "useful_gbps": 100.0}
        return [r("diamond_fused_v2_remat", "fused_v2_remat", fwd), r("diamond_fused_v2_remat_rev", "fused_v2_remat_rev", rev),
                r("diamond_hand_fused_w1", "hand_fused", hfwd), r("diamond_hand_fused_rev_w1", "hand_fused_rev", hrev)]
    def c9text(res):
        c = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "results": res}
        o = []
        cuda_tables(c, None, o)
        return "\n".join(o)
    # constant absolute saving (0.01 ms at both sizes): PASS
    ok9 = c9text(c9rows(1 << 24, 0.0700, 0.0600, 0.0690, 0.0590) + c9rows(1 << 26, 0.2800, 0.2700, 0.2750, 0.2650))
    assert "| C9 (post-hoc 2) |" in ok9 and "PASS (2 of 2 required checks)" in ok9.split("| C9 (post-hoc 2) |")[-1], ok9
    # a saving that grows 4x with n is not the signature of a cache effect: FAIL (b), even though (a) passes
    bad9 = c9text(c9rows(1 << 24, 0.0700, 0.0690, 0.0690, 0.0680) + c9rows(1 << 26, 0.2800, 0.2600, 0.2750, 0.2650))
    assert "FAIL (1 of 2 required checks failed)" in bad9.split("| C9 (post-hoc 2) |")[-1], bad9
    # no saving at all, or inside the noise, must never pass
    none9 = c9text(c9rows(1 << 24, 0.0700, 0.0700, 0.0690, 0.0690) + c9rows(1 << 26, 0.2800, 0.2800, 0.2750, 0.2750))
    assert "PASS" not in none9.split("| C9 (post-hoc 2) |")[-1], none9
    noisy9 = c9text(c9rows(1 << 24, 0.0700, 0.0690, 0.0690, 0.0680, spread=0.05) + c9rows(1 << 26, 0.2800, 0.2790, 0.2750, 0.2740, spread=0.05))
    assert "PASS" not in noisy9.split("| C9 (post-hoc 2) |")[-1] and "UNDECIDED" in noisy9.split("| C9 (post-hoc 2) |")[-1], noisy9
    tiny9 = c9text(c9rows(1 << 24, 0.0700, 0.0672, 0.0690, 0.0662, spread=0.0001) + c9rows(1 << 26, 0.2800, 0.2772, 0.2750, 0.2722, spread=0.0001))
    assert "UNDECIDED" in tiny9.split("| C9 (post-hoc 2) |")[-1], tiny9
    # a missing hand twin must not decide anything about Hammer's own claim, and a missing 2^24 row leaves (b) undecided
    nolo9 = c9text(c9rows(1 << 26, 0.2800, 0.2700, 0.2750, 0.2650))
    assert "UNDECIDED" in nolo9.split("| C9 (post-hoc 2) |")[-1], nolo9
    # a reverse-order variant is never ranked as an external competitor
    assert "fastest external system (CUDA Hammer, rematerialization, output pass in reverse" not in ok9
    assert "fastest external system (hand CUDA, best fused, output pass in reverse" not in ok9

    assert "FAIL (Hammer output incorrect: synthetic hammer wrong)" in text, "a wrong Hammer row must FAIL the claim"
    assert "UNDECIDED (faster, but the p10-p90 ranges overlap" in text, "a faster claim inside the noise must not pass"
    assert "V1-FAILED" in text, "a failing Chapter 18 plan must be labelled, not hidden"
    # ---- GEMM rows of different SHAPES must be tabled separately, never merged under one square heading (Chapter 42) ----
    def grow(sys_, m, n, k, gf, fam="hammer", prec="fp32"):
        return {"system": sys_, "family": fam, "precision": prec, "m": m, "n": n, "k": k, "correct": True, "median_ms": 1.0, "gflops": gf, "tolerance": 1e-4}
    gem = {"schema": 1, "kind": "gemm", "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "results": [
        grow("hammer_v2_t128x128", 1024, 1024, 1024, 100.0), grow("cublasLt_fp32", 1024, 1024, 1024, 200.0, "cublasLt"),
        grow("hammer_v2_t64x128", 1024, 14336, 4096, 150.0), grow("cublasLt_fp32", 1024, 14336, 4096, 300.0, "cublasLt")]}
    gout = []
    gemm_tables(gem, gout)
    gtext = "\n".join(gout)
    assert "**M = N = K = 1024**" in gtext and "**M = 1024, N = 14336, K = 4096**" in gtext, gtext
    assert gtext.count("| hammer_v2_t64x128 (post-hoc) |") == 1 and gtext.count("| hammer_v2_t128x128 (post-hoc) |") == 1, "each shape's table lists only its own rows"
    print(text)
    lt_self_test()
    print("\nself-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda"); ap.add_argument("--python"); ap.add_argument("--gemm"); ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--lt", help="results_lt.json of the correctness/identity/capture process (Chapter 42)")
    ap.add_argument("--lt-timing", help="results_lt.json of the timing process, if it is a separate run")
    ap.add_argument("--clocks", help="clocks.csv from nvidia-smi, run with TZ=UTC")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    if a.lt:
        lt_a = json.load(open(a.lt)); lt_b = json.load(open(a.lt_timing)) if a.lt_timing else None
        lines = lt_table(lt_evaluate(lt_a, lt_b, lt_parse_clocks(a.clocks) if a.clocks else None))
        text = "\n".join(lines) + "\n"
        if a.out:
            open(a.out, "w").write(text); print("wrote", a.out)
        else:
            sys.stdout.write(text)
        return 0
    cuda, py, gemm = load(a.cuda), load(a.python), load(a.gemm)
    devs = {(d["device"]["name"], d["device"]["cc"]) for d in (cuda, py, gemm) if d}
    if len(devs) > 1:
        raise SystemExit("refusing to combine results from different devices (%s): run the collector once per GPU" % ", ".join(sorted("%s cc %s" % x for x in devs)))
    if not (cuda or py or gemm):
        ap.error("give at least one of --cuda --python --gemm")
    out = []
    if cuda or py:
        cuda_tables(cuda, py, out)
    if gemm:
        gemm_tables(gemm, out)
    text = "\n".join(out) + "\n"
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
        print("wrote", a.out)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```
<!-- listing:117_collect_results.py:end -->

<!-- listing:run_part8_benchmarks.sh:begin -->
```bash
#!/usr/bin/env bash
# run_part8_benchmarks.sh -- build, self-check, and run every Part 8 benchmark on a GPU host.
#
#   ARCH=sm_90 ./run_part8_benchmarks.sh                    # H100
#   ARCH=sm_80 ./run_part8_benchmarks.sh                    # A100
#   ARCH=sm_100 ./run_part8_benchmarks.sh                   # B200 (needs CUDA >= 12.8; the book's sm_90a binaries do not run there)
#   CUTLASS=/path/to/cutlass/include ARCH=sm_90 ./run_part8_benchmarks.sh   # adds the CUTLASS GEMM rows
#
# Order: generate -> CPU-shim correctness -> build -> GPU runs -> tables.
# The CPU-shim check is a hard gate (nothing runs on the GPU if it fails). After that a failing harness does NOT stop
# the script: each step's exit code goes to $OUT/status.txt and the collector always runs, so one failing row (a
# CUTLASS kernel, a cuTile import) never discards the other results. A non-zero status is data, not a reason to stop.
# Results land in $OUT (default results/<host>-<UTC time>). Nothing is written outside it except build products.
set -uo pipefail
cd "$(dirname "$0")"
ARCH="${ARCH:-sm_90}"
OUT="${OUT:-results/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)}"
SIZES="${SIZES:-65536,1048576,16777216,67108864}"
GEMM_SIZES="${GEMM_SIZES:-1024,2048,4096}"
REPS="${REPS:-100}"
mkdir -p "$OUT" build generated
: > "$OUT/status.txt"
step() { local name="$1"; shift; "$@"; local rc=$?; echo "$name exit=$rc" | tee -a "$OUT/status.txt"; return 0; }
gate() { "$@" || { echo "GATE FAILED: $*" | tee -a "$OUT/status.txt"; exit 1; }; }

{
  echo "date_utc: $(date -u +%FT%TZ)"; echo "host: $(hostname)"; echo "arch: $ARCH"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"; echo "git_dirty: $(git status --porcelain 2>/dev/null | wc -l)"
  nvidia-smi; nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,persistence_mode --format=csv
  nvcc --version; g++ --version | head -1; python3 --version
} > "$OUT/environment.txt" 2>&1

echo "== 1/6 generate"
gate g++ -std=c++17 -O2 -I. 110_hammer_bench_codegen.cc -o build/hammer_bench_codegen
gate g++ -std=c++17 -O2 -I. 114_hammer_gemm_codegen.cc -o build/hammer_gemm_codegen
# --v1-sizes: one Chapter 18 plan per benchmark size, so no size silently loses its v1 row (claim C3), plus the two probe
# sizes. The list is de-duplicated (a repeated size would generate two plans with the same name and fail to compile).
V1SIZES="$(printf '%s\n' ${SIZES//,/ } 256 259 | sort -un | paste -sd, -)"
rm -rf generated build/shim_generated; mkdir -p generated
rm -f build/bench_cuda build/bench_gemm build/shim_test build/gemm_shim_test   # never run a binary left over from an earlier build
gate build/hammer_bench_codegen --out generated --v1-sizes "$V1SIZES" > "$OUT/codegen.txt"; cat "$OUT/codegen.txt"
gate build/hammer_gemm_codegen --out generated > "$OUT/gemm_codegen.txt"; cat "$OUT/gemm_codegen.txt"

echo "== 2/6 CPU-shim correctness (must pass before any GPU time is spent)"
gate build/hammer_bench_codegen --out build/shim_generated --v1-sizes 256,259,4096,4099 > /dev/null
gate g++ -std=c++17 -O2 -pthread -I. -Ibuild/shim_generated 112_shim_test.cc -o build/shim_test
build/shim_test | tee "$OUT/shim_test.txt"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "GATE FAILED: shim_test" | tee -a "$OUT/status.txt"; exit 1; }
gate g++ -std=c++17 -O2 -pthread -I. -Igenerated 115_gemm_shim_test.cc -o build/gemm_shim_test
build/gemm_shim_test | tee "$OUT/gemm_shim_test.txt"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "GATE FAILED: gemm_shim_test" | tee -a "$OUT/status.txt"; exit 1; }

echo "== 3/6 build GPU harnesses for $ARCH"
step build_cuda nvcc -std=c++17 -O3 -arch="$ARCH" -I. -Igenerated 111_bench_cuda.cu -o build/bench_cuda
GEMM_FLAGS=""
if [[ -n "${CUTLASS:-}" ]]; then GEMM_FLAGS="-DHAMMER_WITH_CUTLASS -I$CUTLASS"; fi
step build_gemm nvcc -std=c++17 -O3 -arch="$ARCH" -I. -Igenerated $GEMM_FLAGS 113_bench_gemm.cu -lcublas -lcublasLt -o build/bench_gemm

echo "== 4/6 CUDA harness"
if [[ -x build/bench_cuda ]]; then
step cuda_harness bash -c "build/bench_cuda --sizes \"$SIZES\" --reps \"$REPS\" --json \"$OUT/results_cuda.json\" | tee \"$OUT/cuda_run.txt\"; exit \${PIPESTATUS[0]}"
else echo "cuda_harness exit=SKIPPED (build_cuda failed)" | tee -a "$OUT/status.txt"; fi

echo "== 5/6 GEMM harness"
if [[ -x build/bench_gemm ]]; then
step gemm_harness bash -c "build/bench_gemm --sizes \"$GEMM_SIZES\" --reps 20 --json \"$OUT/results_gemm.json\" | tee \"$OUT/gemm_run.txt\"; exit \${PIPESTATUS[0]}"
else echo "gemm_harness exit=SKIPPED (build_gemm failed)" | tee -a "$OUT/status.txt"; fi

echo "== 6/6 Python harness (torch eager / torch.compile / Triton / cuTile)"
if python3 -c "import torch" 2>/dev/null; then
  step python_harness bash -c "python3 116_bench_python.py --sizes \"$SIZES\" --reps \"$REPS\" --json \"$OUT/results_python.json\" 2>&1 | tee \"$OUT/python_run.txt\"; exit \${PIPESTATUS[0]}"
else
  echo "torch is not installed here: Python rows skipped" | tee "$OUT/python_run.txt"
fi

PY_ARG=""; [[ -f "$OUT/results_python.json" ]] && PY_ARG="--python $OUT/results_python.json"
CU_ARG=""; [[ -f "$OUT/results_cuda.json" ]] && CU_ARG="--cuda $OUT/results_cuda.json"
GE_ARG=""; [[ -f "$OUT/results_gemm.json" ]] && GE_ARG="--gemm $OUT/results_gemm.json"
step collect python3 117_collect_results.py $CU_ARG $PY_ARG $GE_ARG --out "$OUT/part8_tables.md"
echo; echo "exit statuses (a non-zero status means some rows failed; the JSON still holds every row):"; cat "$OUT/status.txt"
echo "done: $OUT"
```
<!-- listing:run_part8_benchmarks.sh:end -->

## Chapter Summary

The moat is a testable claim, so this chapter fixed its tests first: seven claims with pass conditions, four workloads whose minimum memory traffic is known, ten rows of systems (three of them CUDA Hammer's own variants), and six measurement rules. The harness refuses to time a wrong answer, charges every system for its own kernels and the gaps between them (and none of them for host enqueue time), measures the roofline on the machine it runs on, and turns JSON into tables without a human in the loop. The CPU shim and the compile checks validate the *logic* of every kernel; they say nothing about speed.

## Self-Check Questions

1. Why does the harness exclude a failed system from the ranking instead of reporting its time with a warning?
2. `meancenter` moves 3 floats per element unfused and 3 fused. What, if anything, should fusion buy it, and which claim in Section 35.1 does that affect?
3. Why is the "% of copy roof" denominator measured in the same run rather than taken from the GPU's datasheet?
4. A results file shows CUDA Hammer at 1.14 times the best system on one workload. Using Section 35.1's vocabulary, is that parity?

## Where We Go Next

Chapter 36 rewrites the CUDA backend so that the comparison is against a compiler that has tried, and shows how the CPU shim catches a broken reduction.

## Worked Solutions

1. A timing for a wrong answer measures a different computation. Including it would let a system "win" by skipping work, and a warning in a table is too easy to miss. Failures are listed with their error text so they stay visible without entering the ranking.
2. Almost nothing in memory traffic, because the unfused version already moves only the minimum. Fusion removes launches and a few scalar kernels, so any gain is launch overhead, visible mainly at small `n`. It affects C2, which the byte model predicts will show no difference on this workload at `n >= 2^24`.
3. Achievable bandwidth depends on the clock state, memory configuration, ECC and the driver in front of you. A copy kernel measured in the same run, on the same buffers, includes all of that; a datasheet number includes none of it.
4. No. Parity is at most 1.10 times the lowest median, so 1.14 is behind. If the two systems' p10-p90 ranges overlap, the right description is "within noise of the spread, behind on the median", and the table reports both.
