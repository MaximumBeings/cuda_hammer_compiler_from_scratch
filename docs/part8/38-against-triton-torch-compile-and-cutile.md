# Chapter 38: Against Triton, torch.compile and cuTile

<!-- hammer:figure:opener-38:start -->
<figure class="chapter-figure" markdown="1">

[![Against Triton, torch.compile and cuTile](../images/openers/38.svg?v=d89abc8f1944)](../images/openers/38.svg?v=d89abc8f1944)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-38:end -->

Hand-written CUDA is the ceiling few teams will write by hand. The comparison that decides whether a compiler is worth using is against the *other compilers and DSLs* a team would pick instead: PyTorch's eager mode and `torch.compile`, Triton, and NVIDIA's newer cuTile. Claims C4, C5 and C6 are decided here.

!!! success "H100 execution — November 28, 2026 (US Eastern)"
    Three corrected full runs on one RunPod H100 SXM are archived in the [execution dataset](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-sxm). Each run captured 124 CUDA rows, 140 Python rows and 27 GEMM rows. The same four Chapter 18 reduction rows failed correctness in each run; Python, GEMM, v2 and hand-written rows passed. The displayed tables use the first corrected run (`run2`), selected by execution order, with all repeat tables preserved. No B200 result is implied.


## 38.1 Five Python-Side Systems

`116_bench_python.py` runs the same four workloads with the same rules as the CUDA harness: a double-precision reference first, CUDA events, an L2 flush before each repetition, the median of `--reps` repetitions.

| System | What is timed | Notes |
|---|---|---|
| `torch_eager` | one PyTorch op per IR node (8, 8, 5 and 4 kernels for `diamond`, `chain8`, `sumchain`, `meancenter`) | what most users run today |
| `torch_compile` | the same function through `torch.compile` in its default mode (TorchInductor, which emits Triton) | warm-up includes compilation; compile time is recorded separately (the collector prints it in its own table) and is **not** part of the timed region |
| `triton[BLOCK, warps]` | hand-written fused Triton kernels, four configurations `(1024,4)`, `(2048,4)`, `(4096,8)`, `(8192,8)` | all four are timed and reported; the collector takes the best correct one |
| `cutile[tile=2048]` | cuTile kernels, one tile of 2048 elements per block | requires `n` to be a multiple of the tile; reported as failed otherwise |

Taking the best of Triton's four configurations is deliberate. It is the fairest reading of "what an expert gets from Triton", and it is more favorable to Triton than CUDA Hammer's single fixed configuration is to Hammer. If CUDA Hammer reaches parity with the best of several Triton configs, the claim is stronger; if it does not, the gap includes the missing autotuner of Chapter 23, which the book can and should name.

## 38.2 What Each Competitor Needs

Hardware and toolchain constraints decide which rows exist at all, and a row that cannot run is data.

- **Triton** needs a GPU its backend supports. On Blackwell it needs a Triton build that targets `sm_100`; the harness records the Triton version and any compile error.
- **`torch.compile`** needs a working Inductor and a C++ toolchain for its host-side wrapper. Its first call compiles for seconds; the harness warms up before timing.
- **cuTile** (`cuda.tile`) is written here against the Python documentation of its 1.8.1 release. This chapter does **not** state which GPU architectures or drivers it supports, because that was not verified on a machine; the requirements are those of the version installed on the benchmark host. The harness does not assume an answer: it attempts the import and the kernels and records either a timing or the error. A cuTile row that reads "failed: <message>" is a finding about that machine, not about cuTile's design, and its kernels (including scalar loads of shape `()` and `keepdims` reductions) subsequently passed the H100 smoke test and full workloads recorded below. That establishes this tested toolchain, not every architecture or release.

The decision to **report these as data rather than skip them** matters more here than anywhere: it is easy to quietly drop a competitor that fails to run and then claim a clean win over the ones that did.

## 38.3 The Structural Difference: Who Chooses the Fusion

The Triton kernels in the harness were written by a person, with the fusion decided in advance (including `diamond`, which is written as two kernels that recompute `t5`). `torch.compile` and CUDA Hammer decide fusion *automatically*. That asymmetry has to be stated next to any table.

| System | Who decides the fusion | Who chooses block size and warps | Reductions |
|---|---|---|---|
| CUDA Hammer | the book's pass (Chapter 16) | a fixed template (256 threads, a grid of one occupancy-sized resident wave) | block tree + one atomic per block |
| `torch.compile` | Inductor's scheduler | Inductor's heuristics, optionally autotuned | its own reduction codegen, may use multiple passes |
| Triton (harness) | the person | the person, then a four-point sweep | `tl.sum` per block + one atomic |
| cuTile (harness) | the person | the person (tile size) | tile reduction + partials |
| PyTorch eager | none | the library's kernels | library kernels |

So the cleanest comparison for the *compiler* claim is CUDA Hammer against `torch.compile` (C5), both automatic. The comparison against hand-fused Triton and cuTile (C4, C6) measures whether an automatic compiler reaches what a person writes in a block-level DSL, which is a harder bar and the more informative one for a moat argument.

## 38.4 What the Prediction Is

Unlike Chapter 37, there is no clean byte-model prediction here, because other compilers make their own fusion decisions. Three expectations are recorded, each explicitly a guess:

1. Against `torch_eager`, CUDA Hammer should be well ahead wherever fusion removes launches and traffic (`chain8`, `sumchain`), simply because eager does not fuse.
2. Against `torch.compile`, parity or a loss is the realistic expectation on `diamond`: Inductor's scheduler can inline (recompute) cheap pointwise producers into their consumers instead of materializing them, which is an optimization Chapter 16's pass lacks. Whether it does so for this exact graph is something the run will show, not something this chapter asserts.
3. Against hand-written Triton, parity on the elementwise workloads is plausible; on reductions it depends on how Triton's `tl.sum` and the harness's atomic combine compare to the generated shared-memory tree.

If any of these turn out wrong, the chapter will say which, using the vocabulary of Section 35.1.

## 38.5 Limits of This Comparison

These are known weaknesses of the Python-side rows. They are listed here so that no reader has to find them.

- **Separate processes.** CUDA Hammer is timed by the CUDA harness and the Python systems by the Python harness, in different processes, minutes apart, on different random inputs. The collector puts them in one table and divides both by the same copy roof. Clock, thermal and power state can differ between the two runs, which is why every GPU is run at least three times (Section 35.1) and the clock state is recorded. A single-process comparison, loading the generated plans into the Python process, would be better and is future work.
- **Probe, then time.** Each Python system also runs at n = 2048 before any timing, and diamond additionally checks the same callable at each timed shape using an exactly cancelling input; a system that fails there is excluded at every size, because at large n some outputs cannot reveal an error. Python inputs come from torch's generator, not the CUDA harness's xorshift, so the two harnesses' error columns are not comparable bit for bit.
- **torch.compile in default mode only.** No `max-autotune`, no CUDA graphs. Inductor's generated code is not captured, so a sentence of the form "it wins because it recomputes" cannot be checked from these results alone; capture it with `TORCH_LOGS=output_code` before making that claim.
- **The Triton reductions are simple.** One `tl.atomic_add` per program and no persistent grid, so at BLOCK = 1024 and n = 2^26 there are 65,536 same-address atomics. A Triton expert would likely write a persistent or two-stage reduction, and the sweep over `(BLOCK, num_warps)` does not cover that, so a CUDA Hammer win on the reductions against this Triton is weaker evidence than a win on the elementwise workloads. Taking the best of four noisy medians also biases Triton's number slightly low, which is the conservative direction for the moat.
- **Host enqueue time is excluded** by the spin kernel (Section 35.4). Python systems pay a larger host cost per call than C++ ones, so a latency-bound comparison would rank them differently.

## 38.6 Reproducing the Python Side

```bash
python3 116_bench_python.py --json results_python.json --sizes 65536,1048576,16777216,67108864 --reps 100
python3 117_collect_results.py --cuda results_cuda.json --python results_python.json --out part8_tables.md
```

The script prints the torch, Triton, CUDA and driver versions into the JSON header. The inputs are drawn from the same distribution as the CUDA harness but by torch's generator, so they are not bit-identical to the CUDA harness's inputs; correctness is always checked against a reference computed from the *same tensors the system received*.

## 38.7 Results

<!-- results:python:begin -->
<!-- results-source:validation/part8/results/h100-sxm/run2/tables_python.md -->
### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0058 | 0.0056-0.0059 | 136.5 | 152.5 | 1.00x |
| torch.compile | - | 0.0058 | 0.0057-0.0059 | 135.0 | 150.8 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.03x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.03x |
| cuTile (tile=2048) | 1 | 0.0061 | 0.0060-0.0063 | 129.3 | 144.5 | 1.06x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0059-0.0063 | 128.0 | 143.0 | 1.07x |
| hand CUDA, one kernel per op | 8 | 0.0221 | 0.0218-0.0226 | 35.5 | 39.7 | 3.84x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0231 | 0.0225-0.0237 | 34.0 | 38.0 | 4.01x |
| PyTorch eager | 8 | 0.0242 | 0.0238-0.0246 | 32.5 | 36.3 | 4.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| cuTile (tile=2048) | 1 | 0.0090 | 0.0089-0.0092 | 1399.3 | 128.6 | 1.00x |
| torch.compile | - | 0.0090 | 0.0089-0.0093 | 1394.4 | 128.2 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0090 | 0.0089-0.0093 | 1394.4 | 128.2 | 1.00x |
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 128.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 126.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0103 | 0.0101-0.0105 | 1221.2 | 112.3 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0371 | 0.0363-0.0377 | 339.6 | 31.2 | 4.12x |
| PyTorch eager | 8 | 0.0403 | 0.0396-0.0412 | 312.3 | 28.7 | 4.48x |
| hand CUDA, one kernel per op | 8 | 0.0433 | 0.0424-0.0440 | 290.8 | 26.7 | 4.81x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (cuTile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0652 | 0.0645-0.0657 | 3089.3 | 106.7 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0652 | 0.0645-0.0656 | 3087.1 | 106.6 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0654 | 0.0647-0.0658 | 3076.5 | 106.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0658 | 0.0650-0.0662 | 3061.5 | 105.8 | 1.01x |
| hand CUDA, best fused | 1 | 0.0658 | 0.0651-0.0663 | 3061.5 | 105.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2307.1 | 79.7 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4634 | 0.4609-0.4654 | 434.4 | 15.0 | 7.11x |
| PyTorch eager | 8 | 0.4688 | 0.4676-0.4702 | 429.5 | 14.8 | 7.19x |
| hand CUDA, one kernel per op | 8 | 0.5224 | 0.5213-0.5234 | 385.4 | 13.3 | 8.02x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2584 | 0.2577-0.2592 | 3116.9 | 107.3 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2622 | 0.2614-0.2631 | 3071.4 | 105.7 | 1.01x |
| cuTile (tile=2048) | 1 | 0.2625 | 0.2617-0.2634 | 3067.5 | 105.6 | 1.02x |
| hand CUDA, best fused | 1 | 0.2696 | 0.2689-0.2704 | 2986.7 | 102.8 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2688-0.2711 | 2983.5 | 102.7 | 1.04x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3359 | 0.3351-0.3367 | 2397.4 | 82.5 | 1.30x |
| PyTorch eager | 8 | 1.7999 | 1.7984-1.8013 | 447.4 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8115 | 1.8067-1.8141 | 444.5 | 15.3 | 7.01x |
| hand CUDA, one kernel per op | 8 | 2.0073 | 2.0063-2.0093 | 401.2 | 13.8 | 7.77x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0077-0.0080 | 66.9 | 74.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0081 | 0.0079-0.0082 | 65.0 | 72.6 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0089 | 0.0086-0.0091 | 59.1 | 66.1 | 1.13x |
| torch.compile | - | 0.0097 | 0.0094-0.0099 | 54.3 | 60.6 | 1.23x |
| cuTile (tile=2048) | 2 | 0.0100 | 0.0098-0.0101 | 52.3 | 58.5 | 1.28x |
| hand CUDA, one kernel per op | 5 | 0.0174 | 0.0169-0.0181 | 30.2 | 33.7 | 2.22x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0180 | 0.0175-0.0188 | 29.2 | 32.6 | 2.29x |
| PyTorch eager | 5 | 0.0225 | 0.0219-0.0242 | 23.3 | 26.0 | 2.87x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1220 | 0.1218-0.1222 | 4.3 | 4.8 | 15.56x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 799.2 | 73.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0106 | 0.0105-0.0109 | 789.6 | 72.6 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0111 | 0.0110-0.0115 | 753.3 | 69.3 | 1.06x |
| torch.compile | - | 0.0116 | 0.0114-0.0118 | 726.2 | 66.8 | 1.10x |
| cuTile (tile=2048) | 2 | 0.0145 | 0.0141-0.0146 | 579.3 | 53.3 | 1.38x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0272 | 0.0267-0.0278 | 308.8 | 28.4 | 2.59x |
| PyTorch eager | 5 | 0.0288 | 0.0280-0.0303 | 291.3 | 26.8 | 2.74x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0343-0.0355 | 241.4 | 22.2 | 3.31x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8469 | 1.8467-1.8471 | 4.5 | 0.4 | 175.96x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0499 | 0.0496-0.0508 | 2688.7 | 92.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0500 | 0.0499-0.0503 | 2681.8 | 92.6 | 1.00x |
| torch.compile | - | 0.0511 | 0.0505-0.0517 | 2627.2 | 90.8 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0520 | 0.0515-0.0525 | 2583.5 | 89.3 | 1.04x |
| cuTile (tile=2048) | 2 | 0.0904 | 0.0900-0.0909 | 1484.2 | 51.3 | 1.81x |
| PyTorch eager | 5 | 0.2876 | 0.2862-0.2894 | 466.8 | 16.1 | 5.76x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2891 | 0.2881-0.2906 | 464.3 | 16.0 | 5.79x |
| hand CUDA, one kernel per op | 5 | 0.3156 | 0.3150-0.3164 | 425.3 | 14.7 | 6.32x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1775 | 0.1766-0.1781 | 3025.1 | 104.1 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1777 | 0.1769-0.1780 | 3021.3 | 104.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1788 | 0.1780-0.1797 | 3003.4 | 103.4 | 1.01x |
| torch.compile | - | 0.1805 | 0.1797-0.1811 | 2974.2 | 102.4 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3374 | 0.3360-0.3385 | 1591.3 | 54.8 | 1.90x |
| PyTorch eager | 5 | 1.0779 | 1.0761-1.0794 | 498.1 | 17.1 | 6.07x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1270 | 1.1224-1.1295 | 476.4 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1972 | 1.1962-1.1981 | 448.4 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0105 | 0.0102-0.0108 | 74.9 | 83.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0108 | 0.0104-0.0110 | 73.1 | 81.7 | 1.02x |
| torch.compile | - | 0.0110 | 0.0104-0.0117 | 71.4 | 79.8 | 1.05x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0113 | 0.0106-0.0120 | 69.5 | 77.7 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0120-0.0129 | 64.5 | 72.0 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.0155 | 0.0147-0.0160 | 50.9 | 56.8 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0156 | 0.0150-0.0163 | 50.5 | 56.4 | 1.48x |
| PyTorch eager | 4 | 0.0271 | 0.0267-0.0277 | 29.0 | 32.4 | 2.58x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1259 | 0.1257-0.1263 | 6.2 | 7.0 | 12.00x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0136 | 0.0129-0.0141 | 924.1 | 85.0 | 1.00x |
| hand CUDA, best fused | 2 | 0.0137 | 0.0135-0.0140 | 918.7 | 84.5 | 1.01x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0138 | 0.0132-0.0144 | 909.2 | 83.6 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0145-0.0149 | 853.0 | 78.4 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0172-0.0184 | 718.9 | 66.1 | 1.29x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0189 | 0.0182-0.0196 | 666.5 | 61.3 | 1.39x |
| PyTorch eager | 4 | 0.0232 | 0.0225-0.0237 | 543.5 | 50.0 | 1.70x |
| hand CUDA, one kernel per op | 4 | 0.0245 | 0.0238-0.0251 | 514.0 | 47.3 | 1.80x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8547 | 1.8543-1.8549 | 6.8 | 0.6 | 136.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.08x the fastest external system (torch.compile).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0717 | 0.0708-0.0727 | 2806.8 | 97.0 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0735 | 0.0725-0.0745 | 2739.6 | 94.6 | 1.02x |
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0742 | 2736.6 | 94.5 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0736 | 0.0730-0.0742 | 2735.4 | 94.5 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0784 | 0.0779-0.0794 | 2567.9 | 88.7 | 1.09x |
| PyTorch eager | 4 | 0.0902 | 0.0894-0.0909 | 2232.6 | 77.1 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0905 | 0.0896-0.0912 | 2225.5 | 76.9 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1216 | 0.1207-0.1228 | 1655.6 | 57.2 | 1.70x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5941 | 29.5390-29.5977 | 6.8 | 0.2 | 412.59x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2686 | 0.2673-0.2698 | 2998.4 | 103.2 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2705 | 0.2693-0.2715 | 2977.0 | 102.5 | 1.01x |
| hand CUDA, best fused | 2 | 0.2750 | 0.2742-0.2758 | 2928.0 | 100.8 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2783 | 0.2770-0.2794 | 2893.9 | 99.6 | 1.04x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2821 | 0.2810-0.2831 | 2854.6 | 98.2 | 1.05x |
| PyTorch eager | 4 | 0.3122 | 0.3112-0.3129 | 2579.7 | 88.8 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3232 | 0.3223-0.3239 | 2491.7 | 85.8 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4642 | 0.4630-0.4658 | 1734.9 | 59.7 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1630 | 118.1580-118.1690 | 6.8 | 0.2 | 439.96x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.0 | 86.1 | 1.00x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 3 | 0.0113 | 0.0106-0.0120 | 69.5 | 77.7 | 1.11x |
| torch.compile | - | 0.0113 | 0.0105-0.0119 | 69.3 | 77.4 | 1.11x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0119-0.0130 | 64.7 | 72.2 | 1.19x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0135 | 0.0128-0.0141 | 58.1 | 64.9 | 1.33x |
| hand CUDA, one kernel per op | 8 | 0.0245 | 0.0238-0.0256 | 32.0 | 35.8 | 2.40x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0254 | 0.0249-0.0262 | 30.9 | 34.5 | 2.49x |
| PyTorch eager | 8 | 0.0315 | 0.0312-0.0320 | 25.0 | 27.9 | 3.08x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1277 | 0.1273-0.1284 | 6.2 | 6.9 | 12.51x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.33x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0135 | 0.0133-0.0138 | 931.8 | 85.7 | 1.00x |
| torch.compile | - | 0.0137 | 0.0130-0.0142 | 917.7 | 84.4 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0138 | 0.0132-0.0146 | 913.4 | 84.0 | 1.02x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0171-0.0185 | 718.9 | 66.1 | 1.30x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0183 | 0.0177-0.0191 | 687.4 | 63.2 | 1.36x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0374 | 0.0360-0.0387 | 336.4 | 30.9 | 2.77x |
| PyTorch eager | 8 | 0.0481 | 0.0465-0.0488 | 261.4 | 24.0 | 3.57x |
| hand CUDA, one kernel per op | 8 | 0.0487 | 0.0470-0.0497 | 258.2 | 23.7 | 3.61x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8593 | 1.8586-1.8600 | 6.8 | 0.6 | 137.68x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.36x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0719 | 0.0708-0.0729 | 2799.9 | 96.7 | 1.00x |
| hand CUDA, best fused | 2 | 0.0724 | 0.0716-0.0730 | 2780.1 | 96.0 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0731 | 0.0723-0.0739 | 2755.8 | 95.2 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1221-0.1243 | 1633.7 | 56.4 | 1.71x |
| cuTile (tile=2048) | 4 | 0.1233 | 0.1226-0.1244 | 1632.9 | 56.4 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3739 | 0.3714-0.3759 | 538.5 | 18.6 | 5.20x |
| PyTorch eager | 8 | 0.4154 | 0.4145-0.4160 | 484.7 | 16.7 | 5.78x |
| hand CUDA, one kernel per op | 8 | 0.4380 | 0.4366-0.4391 | 459.6 | 15.9 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.71x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2702 | 0.2690-0.2712 | 2980.5 | 102.6 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2702 | 0.2690-0.2716 | 2980.0 | 102.6 | 1.00x |
| hand CUDA, best fused | 2 | 0.2755 | 0.2743-0.2763 | 2923.5 | 100.6 | 1.02x |
| cuTile (tile=2048) | 4 | 0.4703 | 0.4688-0.4717 | 1712.4 | 58.9 | 1.74x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4706 | 0.4690-0.4726 | 1711.3 | 58.9 | 1.74x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4412 | 1.4357-1.4450 | 558.8 | 19.2 | 5.33x |
| PyTorch eager | 8 | 1.5590 | 1.5574-1.5607 | 516.5 | 17.8 | 5.77x |
| hand CUDA, one kernel per op | 8 | 1.6762 | 1.6745-1.6782 | 480.4 | 16.5 | 6.20x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.74x the fastest external system (torch.compile).
<!-- results:python:end -->

## 38.8 The Python Harness Listing

<!-- listing:116_bench_python.py:begin -->
```python
#!/usr/bin/env python3
"""Chapter 38: the Python side of the Part 8 benchmarks -- torch eager, torch.compile, Triton, cuTile.

Runs the SAME four workloads as 111_bench_cuda.cu (diamond, chain8, sumchain, meancenter) with the
SAME rules: correctness against a float64 reference first (a system that fails is recorded as
failed and is not timed), CUDA-event timing around the complete operation, an L2 flush before every
timed repetition, median of --reps repetitions. Output is JSON in the schema collect_results.py reads.

Systems
  torch_eager     the operation sequence the IR describes, one PyTorch op per IR node
  torch_compile   the same function through torch.compile (TorchInductor -> Triton), compile time recorded
  triton[...]     hand-written fused Triton kernels (what an expert writes); several (BLOCK, num_warps)
                  configurations are timed and ALL are reported -- collect_results.py takes the best
  cutile          cuTile Python (cuda.tile) kernels, if cuda.tile imports on this machine

STATUS OF THIS FILE: written against torch 2.x, Triton 3.x and the cuTile Python 1.8.1 documentation.
It was syntax-checked, but the kernels were NOT executed when this chapter was written (the authoring
machine has no GPU). Every system therefore goes through the correctness check, and any exception is
recorded as a failed row with the exception text -- never silently skipped and never replaced by a
number. Inputs are drawn from the same distribution as the CUDA harness (uniform in [-1, 1)) but
by torch's generator, so they are not bit-identical to the CUDA harness's inputs.

Usage: python3 116_bench_python.py --json results_python.json [--sizes 65536,1048576,16777216,67108864] [--reps 100]
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import torch

try:
    import triton
    import triton.language as tl
except Exception as exc:  # pragma: no cover - reported in the JSON header
    triton = None
    tl = None
    TRITON_ERR = repr(exc)
else:
    TRITON_ERR = None

try:
    import cuda.tile as ct  # cuTile Python
    CUTILE_ERR = None
except Exception as exc:  # pragma: no cover
    ct = None
    CUTILE_ERR = repr(exc)

MIN_FLOATS = {"diamond": 3.0, "chain8": 3.0, "sumchain": 2.0, "meancenter": 3.0}
EAGER_KERNELS = {"diamond": 8, "chain8": 8, "sumchain": 5, "meancenter": 4}
TOL = 2e-5          # mixed abs/rel; scalar reductions are judged against sum|terms| (see check())
PROBE_N = 2048      # a multiple of cuTile's tile; small enough that diamond's elementwise term is visible


# ----------------------------------------------------------------------------------------------
# Inputs and float64 references
# ----------------------------------------------------------------------------------------------
def make_inputs(workload, n, dev):
    g = torch.Generator(device=dev)
    g.manual_seed(1234)

    def vec():
        return torch.rand(n, generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0

    if workload == "diamond":
        return {"a": vec(), "b": torch.full((1,), 0.5, device=dev)}
    if workload == "chain8":
        return {"a": vec(), "b": torch.full((1,), 0.5, device=dev), "c": vec()}
    if workload == "sumchain":
        return {"a": vec(), "c": vec()}
    if workload == "meancenter":
        return {"x": vec() + 0.5, "inv": torch.full((1,), 1.0 / n, device=dev), "neg": torch.full((1,), -1.0, device=dev)}
    raise ValueError(workload)


def reference(workload, inp):
    d = {k: v.double() for k, v in inp.items()}
    relu = torch.relu
    if workload == "diamond":
        t5 = ((relu(d["a"]) * d["b"] + d["b"]) * d["b"]) + d["b"]
        return (t5.sum() + t5 * d["b"]).reshape(-1)
    if workload == "chain8":
        t3 = relu(d["a"] * d["b"] + d["c"])
        t6 = relu(t3 * d["b"] + d["c"])
        return t6 * d["b"] + d["c"]
    if workload == "sumchain":
        return (relu(d["a"] * d["c"] + d["a"]) * d["c"]).sum().reshape(1)
    if workload == "meancenter":
        s = d["x"].sum()
        return d["x"] + (s * d["inv"]) * d["neg"]
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------------
# torch eager / torch.compile: one function per workload, written op for op like the IR
# ----------------------------------------------------------------------------------------------
def f_diamond(a, b):
    t1 = torch.relu(a)
    t2 = t1 * b
    t3 = t2 + b
    t4 = t3 * b
    t5 = t4 + b
    s = t5.sum()
    y2 = t5 * b
    return s + y2


def f_chain8(a, b, c):
    t1 = a * b
    t2 = t1 + c
    t3 = torch.relu(t2)
    t4 = t3 * b
    t5 = t4 + c
    t6 = torch.relu(t5)
    t7 = t6 * b
    return t7 + c


def f_sumchain(a, c):
    t1 = a * c
    t2 = t1 + a
    t3 = torch.relu(t2)
    t4 = t3 * c
    return t4.sum()


def f_meancenter(x, inv, neg):
    s = x.sum()
    m = s * inv
    nm = m * neg
    return x + nm


TORCH_FN = {"diamond": (f_diamond, ("a", "b")), "chain8": (f_chain8, ("a", "b", "c")),
            "sumchain": (f_sumchain, ("a", "c")), "meancenter": (f_meancenter, ("x", "inv", "neg"))}


# ----------------------------------------------------------------------------------------------
# Triton: hand-written fused kernels. Reductions use one atomic_add per program (a program covers
# BLOCK elements), the same structure as the hand-CUDA baseline minus the grid-stride loop.
# ----------------------------------------------------------------------------------------------
if triton is not None:

    @triton.jit
    def _tri_chain8(a_ptr, b_ptr, c_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        c = tl.load(c_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr)
        t = tl.maximum(a * b + c, 0.0)
        t = tl.maximum(t * b + c, 0.0)
        tl.store(y_ptr + offs, t * b + c, mask=mask)

    @triton.jit
    def _tri_sumchain(a_ptr, c_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        c = tl.load(c_ptr + offs, mask=mask, other=0.0)
        t = tl.maximum(a * c + a, 0.0) * c
        t = tl.where(mask, t, 0.0)
        tl.atomic_add(out_ptr, tl.sum(t, axis=0))

    @triton.jit
    def _tri_diamond_sum(a_ptr, b_ptr, s_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr)
        t5 = ((tl.maximum(a, 0.0) * b + b) * b) + b
        t5 = tl.where(mask, t5, 0.0)
        tl.atomic_add(s_ptr, tl.sum(t5, axis=0))

    @triton.jit
    def _tri_diamond_out(a_ptr, b_ptr, s_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr)
        s = tl.load(s_ptr)
        t5 = ((tl.maximum(a, 0.0) * b + b) * b) + b
        tl.store(y_ptr + offs, s + t5 * b, mask=mask)

    @triton.jit
    def _tri_sum(x_ptr, s_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
        tl.atomic_add(s_ptr, tl.sum(x, axis=0))

    @triton.jit
    def _tri_center(x_ptr, s_ptr, inv_ptr, neg_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        nm = (tl.load(s_ptr) * tl.load(inv_ptr)) * tl.load(neg_ptr)
        tl.store(y_ptr + offs, x + nm, mask=mask)

TRITON_CONFIGS = [(1024, 4), (2048, 4), (4096, 8), (8192, 8)]


def triton_runner(workload, inp, n, block, warps):
    """Returns (callable producing the result tensor, kernel count)."""
    dev = next(iter(inp.values())).device
    grid = (triton.cdiv(n, block),)
    if workload == "chain8":
        y = torch.full((n,), float("nan"), device=dev)
        return (lambda: (_tri_chain8[grid](inp["a"], inp["b"], inp["c"], y, n, BLOCK=block, num_warps=warps), y)[1]), 1
    if workload == "sumchain":
        out = torch.full((1,), float("nan"), device=dev)

        def run():
            out.zero_()
            _tri_sumchain[grid](inp["a"], inp["c"], out, n, BLOCK=block, num_warps=warps)
            return out
        return run, 2   # memset + kernel
    if workload == "diamond":
        s = torch.full((1,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            s.zero_()
            _tri_diamond_sum[grid](inp["a"], inp["b"], s, n, BLOCK=block, num_warps=warps)
            _tri_diamond_out[grid](inp["a"], inp["b"], s, y, n, BLOCK=block, num_warps=warps)
            return y
        return run, 3
    if workload == "meancenter":
        s = torch.full((1,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            s.zero_()
            _tri_sum[grid](inp["x"], s, n, BLOCK=block, num_warps=warps)
            _tri_center[grid](inp["x"], s, inp["inv"], inp["neg"], y, n, BLOCK=block, num_warps=warps)
            return y
        return run, 3
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------------
# cuTile Python (cuda.tile). Written from the 1.8.1 documentation; sizes are multiples of the tile.
# Reductions write one partial sum per tile and a torch sum finishes them, so those rows count 2 kernels.
# ----------------------------------------------------------------------------------------------
CUTILE_TILE = 2048
if ct is not None:
    ConstInt = ct.Constant[int]

    @ct.kernel
    def _ct_chain8(a, b, c, y, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tc = ct.load(c, index=(pid,), shape=(tile,))
        tb = ct.load(b, index=(0,), shape=())
        t = ct.maximum(ta * tb + tc, 0.0)
        t = ct.maximum(t * tb + tc, 0.0)
        ct.store(y, index=(pid,), tile=t * tb + tc)

    @ct.kernel
    def _ct_sumchain(a, c, partial, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tc = ct.load(c, index=(pid,), shape=(tile,))
        t = ct.maximum(ta * tc + ta, 0.0) * tc
        ct.store(partial, index=(pid,), tile=ct.sum(t, axis=0, keepdims=True))

    @ct.kernel
    def _ct_diamond_part(a, b, partial, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tb = ct.load(b, index=(0,), shape=())
        t5 = ((ct.maximum(ta, 0.0) * tb + tb) * tb) + tb
        ct.store(partial, index=(pid,), tile=ct.sum(t5, axis=0, keepdims=True))

    @ct.kernel
    def _ct_diamond_out(a, b, s, y, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tb = ct.load(b, index=(0,), shape=())
        ts = ct.load(s, index=(0,), shape=())
        t5 = ((ct.maximum(ta, 0.0) * tb + tb) * tb) + tb
        ct.store(y, index=(pid,), tile=ts + t5 * tb)

    @ct.kernel
    def _ct_sum_part(x, partial, tile: ConstInt):
        pid = ct.bid(0)
        tx = ct.load(x, index=(pid,), shape=(tile,))
        ct.store(partial, index=(pid,), tile=ct.sum(tx, axis=0, keepdims=True))

    @ct.kernel
    def _ct_center(x, s, inv, neg, y, tile: ConstInt):
        pid = ct.bid(0)
        tx = ct.load(x, index=(pid,), shape=(tile,))
        nm = (ct.load(s, index=(0,), shape=()) * ct.load(inv, index=(0,), shape=())) * ct.load(neg, index=(0,), shape=())
        ct.store(y, index=(pid,), tile=tx + nm)


def cutile_runner(workload, inp, n):
    dev = next(iter(inp.values())).device
    if n % CUTILE_TILE:
        raise RuntimeError("cuTile runner requires n to be a multiple of the tile size %d" % CUTILE_TILE)
    tiles = n // CUTILE_TILE
    grid = (tiles, 1, 1)
    stream = torch.cuda.current_stream

    def launch(kernel, *args):
        ct.launch(stream(), grid, kernel, args + (CUTILE_TILE,))

    if workload == "chain8":
        y = torch.full((n,), float("nan"), device=dev)
        return (lambda: (launch(_ct_chain8, inp["a"], inp["b"], inp["c"], y), y)[1]), 1
    if workload == "sumchain":
        part = torch.full((tiles,), float("nan"), device=dev)
        return (lambda: (launch(_ct_sumchain, inp["a"], inp["c"], part), part.sum().reshape(1))[1]), 2
    if workload == "diamond":
        part = torch.full((tiles,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            launch(_ct_diamond_part, inp["a"], inp["b"], part)
            s = part.sum().reshape(1)
            launch(_ct_diamond_out, inp["a"], inp["b"], s, y)
            return y
        return run, 4
    if workload == "meancenter":
        part = torch.full((tiles,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            launch(_ct_sum_part, inp["x"], part)
            s = part.sum().reshape(1)
            launch(_ct_center, inp["x"], s, inp["inv"], inp["neg"], y)
            return y
        return run, 4
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------------------------
def abs_scale(workload, inp):
    """sum of |terms| of the scalar reduction (sumchain): the natural scale of its rounding error; 0 otherwise."""
    if workload != "sumchain":
        return 0.0
    a, c = inp["a"].double(), inp["c"].double()
    return float((torch.relu(a * c + a) * c).abs().sum())


def check(result, ref, scale=0.0):
    got = result.double().reshape(-1)
    if got.numel() != ref.numel():
        return False, None
    if not bool(torch.isfinite(got).all()) or not bool(torch.isfinite(ref).all()):
        return False, None
    if scale > 0.0 and got.numel() == 1:
        e = ((got - ref).abs() / scale).item()
        return bool(e <= TOL), e
    rel = ((got - ref).abs() / (1.0 + ref.abs())).max().item()
    return bool(rel <= TOL), rel


SPIN_CYCLES = None


def calibrate_spin(us=300.0):
    """cycles for torch.cuda._sleep() to keep the GPU busy for `us` microseconds (None if _sleep does not exist)."""
    if not hasattr(torch.cuda, "_sleep"):
        return None
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    a.record(); torch.cuda._sleep(20_000_000); b.record(); b.synchronize()
    ms = a.elapsed_time(b)
    return int(20_000_000 * (us * 1e-3) / ms) if ms > 0 else None


def time_it(fn, reps, warm, flush):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ms = []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        if flush is not None:
            flush.sum()            # READ the buffer: evicts L2 without leaving it full of dirty lines
        if SPIN_CYCLES:
            torch.cuda._sleep(SPIN_CYCLES)   # keep the GPU busy while the host enqueues the timed call
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ms.append(e0.elapsed_time(e1))
    ms.sort()
    return {"median_ms": statistics.median(ms), "min_ms": ms[0], "p10_ms": ms[len(ms) // 10],
            "p90_ms": ms[(len(ms) * 9) // 10], "mean_ms": statistics.fmean(ms), "reps": len(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results_python.json")
    ap.add_argument("--sizes", default="65536,1048576,16777216,67108864")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--workloads", default="chain8,sumchain,meancenter,diamond")
    ap.add_argument("--no-flush", action="store_true")
    ap.add_argument("--no-spin", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("no CUDA device available to torch; nothing to measure", file=sys.stderr)
        return 3
    global SPIN_CYCLES
    SPIN_CYCLES = None if args.no_spin else calibrate_spin()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    l2 = getattr(props, "L2_cache_size", 50 * 1024 * 1024)
    flush = None if args.no_flush else torch.empty(max(2 * l2, 64 << 20) // 4, dtype=torch.float32, device=dev)
    header = {
        "schema": 1, "kind": "python",
        "device": {"name": props.name, "cc": "%d.%d" % (props.major, props.minor), "sms": props.multi_processor_count},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                     "triton": getattr(triton, "__version__", None), "triton_error": TRITON_ERR,
                     "cutile_error": CUTILE_ERR},
        "settings": {"reps": args.reps, "warmup": args.warmup, "l2_flush": flush is not None, "flush": "read", "spin_cycles": SPIN_CYCLES, "tolerance": TOL, "probe_n": PROBE_N},
    }
    rows = []
    header["results"] = rows
    def checkpoint():
        tmp = Path(args.json + ".tmp")
        tmp.write_text(json.dumps(header, indent=1, allow_nan=False) + "\n")
        os.replace(tmp, args.json)
    checkpoint()
    # The probe size runs first, with every system, untimed (3 repetitions, rows marked probe). The collector treats a
    # system that fails ANY probe row as failed at every size, because at large n some outputs cannot reveal an error.
    sizes = list(dict.fromkeys([PROBE_N] + [int(s) for s in args.sizes.split(",")]))
    if any(n <= 0 for n in sizes) or args.reps < 1 or args.warmup < 0:
        raise ValueError("sizes/reps must be positive and warmup nonnegative")
    workloads = args.workloads.split(",")
    failures = 0
    for n in sizes:
        probe = (n == PROBE_N)
        for wl in workloads:
            inp = make_inputs(wl, n, dev)
            ref = reference(wl, inp)
            candidates = []   # (system label, builder returning (callable, kernels), extra)
            fn, names = TORCH_FN[wl]
            candidates.append(("torch_eager", lambda fn=fn, names=names: ((lambda: fn(*[inp[k] for k in names])), EAGER_KERNELS[wl]), {}))
            if not args.no_compile:
                def build_compiled(fn=fn, names=names):
                    torch._dynamo.reset()
                    cf = torch.compile(fn, fullgraph=True, dynamic=False)
                    t0 = time.perf_counter()
                    cf(*[inp[k] for k in names])
                    torch.cuda.synchronize()
                    build_compiled.compile_s = time.perf_counter() - t0
                    return (lambda: cf(*[inp[k] for k in names])), None
                candidates.append(("torch_compile", build_compiled, {"compile_note": "first-call time recorded as compile_s"}))
            if triton is not None:
                for block, warps in TRITON_CONFIGS:
                    candidates.append(("triton[BLOCK=%d,warps=%d]" % (block, warps),
                                       lambda b=block, w=warps: triton_runner(wl, inp, n, b, w), {}))
            if ct is not None:
                candidates.append(("cutile[tile=%d]" % CUTILE_TILE, lambda: cutile_runner(wl, inp, n), {}))
            def missing_framework(message):
                raise RuntimeError(message)
            if triton is None:
                candidates.append(("triton", lambda: missing_framework(TRITON_ERR), {}))
            if ct is None:
                candidates.append(("cutile", lambda: missing_framework(CUTILE_ERR), {}))
            for label, builder, extra in candidates:
                row = {"workload": wl, "system": label, "n": n, "min_floats_per_elem": MIN_FLOATS[wl], "probe": probe}
                try:
                    fn_run, kernels = builder()
                    row["kernels"] = kernels
                    if label == "torch_compile" and hasattr(build_compiled, "compile_s"):
                        row["compile_s"] = build_compiled.compile_s
                    fn_run()
                    torch.cuda.synchronize()
                    ok, rel = check(fn_run(), ref, abs_scale(wl, inp))
                    torch.cuda.synchronize()
                    # Check the SAME compiled, shape-specialized callable with a cancellation input.
                    # Unlike a small-shape compile, this exposes diamond's elementwise term at this n.
                    if ok and wl == "diamond":
                        saved_a = inp["a"].clone()
                        inp["a"][::2] = 0.0
                        inp["a"][1::2] = 2.0
                        inp["b"].fill_(-0.5)
                        diagnostic_ref = reference(wl, inp)
                        fn_run()
                        torch.cuda.synchronize()
                        diagnostic_ok, diagnostic_rel = check(fn_run(), diagnostic_ref)
                        torch.cuda.synchronize()
                        inp["a"].copy_(saved_a)
                        inp["b"].fill_(0.5)
                        row["cancellation_probe_correct"] = diagnostic_ok
                        row["cancellation_probe_error"] = diagnostic_rel
                        ok = ok and diagnostic_ok
                    row.update(correct=ok, worst_rel_error=rel)
                    if ok:
                        t = time_it(fn_run, 3 if probe else args.reps, 1 if probe else args.warmup, None if probe else flush)
                        row.update(t)
                        row["useful_gbps"] = MIN_FLOATS[wl] * 4.0 * n / (t["median_ms"] * 1e-3) / 1e9
                    else:
                        row["note"] = "output differs from float64 reference"
                        failures += 1
                except Exception as exc:  # recorded, never hidden
                    row.update(correct=False, worst_rel_error=None, note="%s: %s" % (type(exc).__name__, str(exc)[:300]))
                    failures += 1
                    traceback.print_exc(file=sys.stderr)
                rows.append(row)
                checkpoint()
                msg = "n=%-9d %-11s %-28s %s" % (n, wl, label, "ok   median %.4f ms" % row["median_ms"] if row.get("correct") else "FAIL " + row.get("note", ""))
                print(msg, flush=True)
    header["results"] = rows
    checkpoint()
    print("wrote %s (%d rows, %d failed)" % (args.json, len(rows), failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
```
<!-- listing:116_bench_python.py:end -->

## Chapter Summary

The Python-side comparison pits CUDA Hammer against the systems people use instead of writing CUDA: eager PyTorch, `torch.compile`, hand-fused Triton (best of four configurations) and cuTile. The honest framing is that the first two are automatic like CUDA Hammer and the last two are hand-fused by a person, and that each toolchain's availability on a given GPU decides which rows exist. Nothing has been timed yet.

## Self-Check Questions

1. Why does the harness report Triton's best of four configurations rather than a single default?
2. A cuTile row fails with an import error on the benchmark host. Which of the following may the chapter conclude: cuTile is slower, cuTile cannot run on that machine, cuTile is not competitive? Why?
3. Why is `torch.compile`'s compile time recorded but excluded from the timed region, and what claim would that choice make misleading if it were *not* also reported?
4. Which of C4, C5 and C6 compares two automatic compilers, and why does that make it the cleanest test of the book's compiler?

## Where We Go Next

Chapter 39 steps outside the elementwise-and-reduction world to a workload CUDA Hammer's IR cannot express: matrix multiply, with the fused epilogue as the one part the compiler genuinely owns.

## Worked Solutions

1. Triton's performance depends heavily on `(BLOCK, num_warps)`; one default can be arbitrarily bad. Reporting the best of a small sweep is the favorable-to-Triton choice, so a Hammer result against it cannot be dismissed as a strawman.
2. Only that cuTile cannot run on that machine with that software. Speed was never measured, and competitiveness is a statement about speed.
3. Compile time is paid once and amortized; steady-state throughput is what a repeated call costs. If compile time were hidden entirely, the comparison would flatter `torch.compile` for short-lived programs, so it is recorded next to the timing even though it is excluded from it.
4. C5. Both CUDA Hammer and `torch.compile` decide the fusion themselves, so the comparison measures compiler quality; against hand-fused Triton and cuTile, part of any difference is the author's skill.
