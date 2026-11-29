# Chapter 37: CUDA Hammer Against Hand-Written CUDA

<!-- hammer:figure:opener-37:start -->
<figure class="chapter-figure" markdown="1">

[![CUDA Hammer Against Hand-Written CUDA](../images/openers/37.svg?v=b3bae2bb437c)](../images/openers/37.svg?v=b3bae2bb437c)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-37:end -->

This is the chapter where the moat is tested most directly. Hand-written CUDA is the ceiling for every workload in Part 8: if a programmer who knows the memory-traffic model can beat a compiler by a wide margin, then the compiler's value is convenience, not efficiency. Claims C1, C2 and C3 from Section 35.1 are decided here.

!!! success "H100 execution — November 28, 2026 (US Eastern)"
    Three corrected full runs on one RunPod H100 SXM are archived in the [execution dataset](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-sxm). Each run captured 124 CUDA rows, 140 Python rows and 27 GEMM rows. The same four Chapter 18 reduction rows failed correctness in each run; Python, GEMM, v2 and hand-written rows passed. The displayed tables use the first corrected run (`run2`), selected by execution order, with all repeat tables preserved. No B200 result is implied.


## 37.1 The Two Hand-Written Baselines

`hand_kernels.cuh` contains two implementations per workload, in the same `HammerPlan` shape as the generated code, so the harness times them with identical code.

- **`hand_unfused`**: one kernel per IR operation, one thread per element, no vectorization (its reduction does use one `atomicAdd` per block). A naive per-operation floor; it is not a model of PyTorch eager, which vectorizes and has tuned reductions.
- **`hand_fused`**: `float4` loads and stores, grid-stride loops, warp-shuffle block reductions with one `atomicAdd` per block, and recomputation instead of materialization where that moves fewer bytes. This is the ceiling: the structure a careful CUDA programmer writes when they have already thought about memory traffic.

**The ceiling is independent of the compiler under test, and it is swept.** The hand kernels size their own grids (`hand_grid`, which asks the runtime for each kernel's occupancy) and do not share CUDA Hammer's launch heuristic: if they did, a defect in that heuristic would slow CUDA Hammer, the ceiling and the copy roof together and claim C1 could not see it. Each `hand_fused` plan is also registered three times, with one, two and four resident waves of blocks (`*_w1`, `*_w2`, `*_w4`), and the collector keeps the fastest. CUDA Hammer runs at a single fixed setting. The comparison therefore favors the hand kernels, which is the conservative direction for a moat claim.

Both are executed on the CPU by the shim at four sizes before any GPU time is spent (118 runs in Section 35.7, 0 failures), and the GPU harness repeats the small-size probe before timing. The ceiling has therefore passed the same checks as everything else (including the loop mutations, within the limits of Section 36.5); whether it is a *high* one is for the GPU to say.

The difference between the two baselines for `diamond` is the clearest illustration of what "fusion" can and cannot mean. The unfused baseline writes `t5` and reads it twice. The fused baseline never writes `t5` at all:

```cuda
// diamond, hand fused with recomputation: two kernels, no t5 in memory
inline void hand_run_diamond_fused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *s = d[2], *y = d[3];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    // kernel 1: s = sum over i of t5(a[i], b)       reads a        (1 float / elem)
    // kernel 2: y[i] = s + t5(a[i], b) * b          reads a, writes y   (2 floats / elem)
    ...
}
```

Three floats per element, against five for the plan CUDA Hammer's pass produces.

## 37.2 The Byte Model and What It Predicts

For a kernel that is limited by memory bandwidth, time is proportional to bytes moved. For `n` elements of FP32 each plan moves `floats_per_elem * 4 * n` bytes, ignoring scalars. The plan table printed by the generator (Section 36.3) and the hand baselines give:

| Workload | hand unfused | CUDA Hammer, no fusion | CUDA Hammer fused | hand fused | Fused/unfused (Hammer) | Hammer fused / hand fused |
|---|---:|---:|---:|---:|---:|---:|
| `chain8` | 19 | 19 | 3 | 3 | 6.33x less traffic | 1.00x |
| `sumchain` | 12 | 12 | 2 | 2 | 6.00x less traffic | 1.00x |
| `meancenter` | 3 | 3 | 3 | 3 | 1.00x | 1.00x |
| `diamond` | 15 | 15 | 5 | 3 | 3.00x less traffic | **1.67x more traffic than hand** |

The numbers in this table are arithmetic on floats-per-element counts, not measurements. Two things the byte model ignores will move the measured ratios: the harness reads a buffer twice the size of L2 before each repetition but L2 can still hold part of a plan's own intermediate between its kernels (a 64 MB `t5` at n = 2^24 may be partly resident on a large-L2 GPU, which makes materialization look cheaper than DRAM traffic says), and launch gaps between kernels, which are a larger share of a fast plan. This is why claims are decided at n >= 2^26, where both effects are smaller. They turn into three pre-registered predictions:

1. **C2 (fusion pays) should hold strongly on `chain8` and `sumchain`** (and on `diamond`) at the decisive sizes, with the speed-up approaching the traffic ratio from below. It should show **no meaningful difference on `meancenter`**, where the unfused plan already moves the minimum.
2. **C1 (parity with hand CUDA) should hold on `chain8`, `sumchain` and `meancenter`** if the v2 backend reaches the same fraction of bandwidth as the hand kernels. This is a hypothesis about code quality, not about the compiler's decisions, and it could fail.
3. **C1 should fail on `diamond`**, by about the 1.67x byte ratio, *regardless of how good the backend is*. This is a prediction that the compiler loses, written down in advance, because the loss is not a backend defect. Chapter 16's pass makes `t5` a fusion boundary whenever two consumers read it. A pass that could choose *recomputation* over *materialization* when the producer chain is cheap would close the gap; the book's pass does not, and Section 40.3 lists it as the first compiler improvement the benchmark motivates.

The byte model is the reason the harness reports "useful bandwidth" (the *minimum* floats moved, divided by time) beside raw time: it separates "this system moves extra bytes" from "this system moves its bytes slowly".

## 37.3 What the Model Does Not Say

A bandwidth-bound model is a useful prediction and a poor oracle. It says nothing about the following, all of which can reorder results at the sizes where they matter.

- **Launch overhead.** At `n = 65536` a kernel moving a few hundred kilobytes finishes in microseconds, and the eight-kernel unfused plan pays eight launches. Fusion's measured advantage at small `n` is mostly launch count, not bytes (and the harness's spin kernel keeps host enqueue time out of the window, so what is measured is the gaps between the plan's own kernels).
- **Occupancy and tail effects.** The v2 grid is one resident wave sized from each kernel's own occupancy (Section 36.2). An earlier version capped the grid at a fixed eight blocks per SM; at 36 to 39 registers per thread only about six blocks fit (Section 36.4), which would have left a partly filled second wave on `chain8` and `sumchain` for CUDA Hammer and for the hand kernels alike. Whether one wave is enough to saturate memory on a given GPU is an empirical question, which is why the hand kernels are swept over one, two and four waves and CUDA Hammer is not.
- **Atomic contention in reductions.** One `atomicAdd` per block is far fewer than one per element, but still a serialization point. Whether the hand kernels' warp-shuffle reduction and the generated kernels' shared-memory tree differ measurably is exactly what the tables will show.
- **Floating-point reassociation.** Atomic summation order changes the last bits of a reduction run to run. The harness tolerance (2e-5 mixed relative error, and for sumchain 2e-5 of the sum of the terms' absolute values) is meant to sit above the rounding error of a correct kernel and far below a dropped term. It was not tuned to any result, and it will not be loosened to rescue a row: a kernel that exceeds it is reported as failed. (An earlier version of the unfused diamond baseline, one atomic per 256-element block, exceeded it at n = 2^26 in an fp32 simulation although it was correct; the baseline now reduces with a grid-stride loop and one atomic per block of one resident wave, like the fused kernels.) Chapter 18's per-element atomic summation does exceed it at large n (Section 36.1), and is reported as failed, not forgiven.

## 37.4 The Ablations: Fusion and Backend Separately

Three Hammer rows per workload make the comparison separable.

| Row | Fusion pass | Backend | Isolates |
|---|---|---|---|
| `fused_v2` | on | Chapter 36 | the whole story |
| `unfused_v2` | off | Chapter 36 | what fusion contributes (C2) |
| `fused_v1` | on | Chapter 18, rebuilt per `n` | what the backend rewrite contributes (C3) |

Reading the three together answers questions a single "Hammer vs hand" number cannot. If `fused_v2` is within 10 percent of `hand_fused` but `unfused_v2` is far behind, the credit belongs to fusion. If `fused_v1` is close to `fused_v2`, then the Chapter 36 backend changes do not matter and the cost estimates of Section 36.1 were wrong, and the book should say so. The `fused_v1` rows use Chapter 18's kernels byte for byte; only the driver's per-kernel `cudaDeviceSynchronize()` is dropped, so the comparison measures kernel code and not a teaching-driver habit.

## 37.5 How Each Claim Will Be Decided

The collector (`117_collect_results.py`) prints, for each workload and size, every correct system ordered by median time, each system's time as a multiple of the fastest, and a mechanical verdict line giving CUDA Hammer's rank and its time as a fraction of the best. The claims are then read off those tables:

The decision rules live in one place, Section 35.1, and the collector's "Claims C1-C6" table applies them mechanically at the decisive sizes (n >= 2^26); this section only restates what each claim asks of the CUDA-side rows.

- **C1**: is `fused_v2` within 1.10x of the best `hand_fused` variant, on all four workloads? One failing workload fails C1 as stated, which is why the diamond prediction is written down first.
- **C2**: is `fused_v2` faster than `unfused_v2` on `chain8`, `sumchain` and `diamond`? (`meancenter` is reported, not required.)
- **C3**: is `fused_v2` faster than `fused_v1` at the same size? If the Chapter 18 plan fails its correctness check at that size, C3 is UNDECIDED there.

A system that fails the correctness check does not appear in any ranking, and overlapping p10-p90 ranges make a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

## 37.6 Results

<!-- results:cuda:begin -->
<!-- results-source:validation/part8/results/h100-sxm/run2/tables_cuda.md -->
### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.00x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0059-0.0063 | 128.0 | 143.0 | 1.04x |
| hand CUDA, one kernel per op | 8 | 0.0221 | 0.0218-0.0226 | 35.5 | 39.7 | 3.74x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0231 | 0.0225-0.0237 | 34.0 | 38.0 | 3.90x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 128.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 126.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0103 | 0.0101-0.0105 | 1221.2 | 112.3 | 1.14x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0371 | 0.0363-0.0377 | 339.6 | 31.2 | 4.11x |
| hand CUDA, one kernel per op | 8 | 0.0433 | 0.0424-0.0440 | 290.8 | 26.7 | 4.79x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Hammer, fusion + v2 backend | 1 | 0.0658 | 0.0650-0.0662 | 3061.5 | 105.8 | 1.00x |
| hand CUDA, best fused | 1 | 0.0658 | 0.0651-0.0663 | 3061.5 | 105.8 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2307.1 | 79.7 | 1.33x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4634 | 0.4609-0.4654 | 434.4 | 15.0 | 7.05x |
| hand CUDA, one kernel per op | 8 | 0.5224 | 0.5213-0.5234 | 385.4 | 13.3 | 7.94x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.2696 | 0.2689-0.2704 | 2986.7 | 102.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2688-0.2711 | 2983.5 | 102.7 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3359 | 0.3351-0.3367 | 2397.4 | 82.5 | 1.25x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8115 | 1.8067-1.8141 | 444.5 | 15.3 | 6.72x |
| hand CUDA, one kernel per op | 8 | 2.0073 | 2.0063-2.0093 | 401.2 | 13.8 | 7.44x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0077-0.0080 | 66.9 | 74.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0081 | 0.0079-0.0082 | 65.0 | 72.6 | 1.03x |
| hand CUDA, one kernel per op | 5 | 0.0174 | 0.0169-0.0181 | 30.2 | 33.7 | 2.22x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0180 | 0.0175-0.0188 | 29.2 | 32.6 | 2.29x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1220 | 0.1218-0.1222 | 4.3 | 4.8 | 15.56x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 799.2 | 73.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0106 | 0.0105-0.0109 | 789.6 | 72.6 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0272 | 0.0267-0.0278 | 308.8 | 28.4 | 2.59x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0343-0.0355 | 241.4 | 22.2 | 3.31x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8469 | 1.8467-1.8471 | 4.5 | 0.4 | 175.96x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0499 | 0.0496-0.0508 | 2688.7 | 92.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0500 | 0.0499-0.0503 | 2681.8 | 92.6 | 1.00x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2891 | 0.2881-0.2906 | 464.3 | 16.0 | 5.79x |
| hand CUDA, one kernel per op | 5 | 0.3156 | 0.3150-0.3164 | 425.3 | 14.7 | 6.32x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1775 | 0.1766-0.1781 | 3025.1 | 104.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1788 | 0.1780-0.1797 | 3003.4 | 103.4 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1270 | 1.1224-1.1295 | 476.4 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1972 | 1.1962-1.1981 | 448.4 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0105 | 0.0102-0.0108 | 74.9 | 83.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0108 | 0.0104-0.0110 | 73.1 | 81.7 | 1.02x |
| hand CUDA, one kernel per op | 4 | 0.0155 | 0.0147-0.0160 | 50.9 | 56.8 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0156 | 0.0150-0.0163 | 50.5 | 56.4 | 1.48x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1259 | 0.1257-0.1263 | 6.2 | 7.0 | 12.00x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0137 | 0.0135-0.0140 | 918.7 | 84.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0145-0.0149 | 853.0 | 78.4 | 1.08x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0189 | 0.0182-0.0196 | 666.5 | 61.3 | 1.38x |
| hand CUDA, one kernel per op | 4 | 0.0245 | 0.0238-0.0251 | 514.0 | 47.3 | 1.79x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8547 | 1.8543-1.8549 | 6.8 | 0.6 | 135.42x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.08x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0742 | 2736.6 | 94.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0736 | 0.0730-0.0742 | 2735.4 | 94.5 | 1.00x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0784 | 0.0779-0.0794 | 2567.9 | 88.7 | 1.07x |
| hand CUDA, one kernel per op | 4 | 0.0905 | 0.0896-0.0912 | 2225.5 | 76.9 | 1.23x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5941 | 29.5390-29.5977 | 6.8 | 0.2 | 402.27x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2750 | 0.2742-0.2758 | 2928.0 | 100.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2783 | 0.2770-0.2794 | 2893.9 | 99.6 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2821 | 0.2810-0.2831 | 2854.6 | 98.2 | 1.03x |
| hand CUDA, one kernel per op | 4 | 0.3232 | 0.3223-0.3239 | 2491.7 | 85.8 | 1.18x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1630 | 118.1580-118.1690 | 6.8 | 0.2 | 429.62x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.0 | 86.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0135 | 0.0128-0.0141 | 58.1 | 64.9 | 1.33x |
| hand CUDA, one kernel per op | 8 | 0.0245 | 0.0238-0.0256 | 32.0 | 35.8 | 2.40x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0254 | 0.0249-0.0262 | 30.9 | 34.5 | 2.49x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1277 | 0.1273-0.1284 | 6.2 | 6.9 | 12.51x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.33x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0135 | 0.0133-0.0138 | 931.8 | 85.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0183 | 0.0177-0.0191 | 687.4 | 63.2 | 1.36x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0374 | 0.0360-0.0387 | 336.4 | 30.9 | 2.77x |
| hand CUDA, one kernel per op | 8 | 0.0487 | 0.0470-0.0497 | 258.2 | 23.7 | 3.61x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8593 | 1.8586-1.8600 | 6.8 | 0.6 | 137.68x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.36x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0724 | 0.0716-0.0730 | 2780.1 | 96.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1221-0.1243 | 1633.7 | 56.4 | 1.70x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3739 | 0.3714-0.3759 | 538.5 | 18.6 | 5.16x |
| hand CUDA, one kernel per op | 8 | 0.4380 | 0.4366-0.4391 | 459.6 | 15.9 | 6.05x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.70x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2755 | 0.2743-0.2763 | 2923.5 | 100.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4706 | 0.4690-0.4726 | 1711.3 | 58.9 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4412 | 1.4357-1.4450 | 558.8 | 19.2 | 5.23x |
| hand CUDA, one kernel per op | 8 | 1.6762 | 1.6745-1.6782 | 480.4 | 16.5 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.71x the fastest external system (hand CUDA, best fused).
<!-- results:cuda:end -->

## 37.7 The Hand-Written Kernel Listing

<!-- listing:hand_kernels.cuh:begin -->
```cuda
// hand_kernels.cuh -- the hand-written CUDA baselines for Part 8.
//
// Two baselines per workload, written the way an experienced CUDA programmer would:
//
//   hand_unfused  one kernel per IR operation, one thread per element. This is what eager
//                 execution does and what an author does before thinking about memory traffic.
//   hand_fused    the best structure we know how to write by hand: float4 loads, grid-stride
//                 loops, warp-shuffle block reductions with one atomicAdd per block, and
//                 recomputation instead of materialization when that moves fewer bytes.
//
// hand_fused is the ceiling Hammer is judged against. If CUDA Hammer's generated code beats it, the
// harness reports that; if not, it reports that too. These kernels are also run through
// cuda_shim.hpp on the CPU (112_shim_test.cc), so every baseline is checked for correctness
// before any timing is trusted.
//
// Include after hammer_registry.cuh (it supplies HammerPlan, hammer_sm_count() and HAMMER_LAUNCH).
//
// INDEPENDENCE FROM THE COMPILER UNDER TEST. The baselines must not share a launch heuristic with CUDA Hammer, or a
// defect in it would lower Hammer, the "ceiling" and the copy "roof" together and claim C1 could not see it. The
// hand_fused plans and the stream kernel therefore size their own grids (hand_grid) and every one of them is
// registered three times, with 1, 2 and 4 resident waves of blocks (ids *_w1, *_w2, *_w4). The collector keeps the
// best of the three, so the ceiling is the best of a small sweep while CUDA Hammer is judged at ONE fixed setting.
#pragma once
#include <map>
#ifndef HAMMER_PROBE_CAP
#define HAMMER_PROBE_CAP() 0
#endif

inline int g_hand_waves = 1;   // set by the _w1/_w2/_w4 wrappers below
template <class K> static inline unsigned hand_grid(K kernel, long long work) {
    static std::map<const void*, int> cache;
    const void* key = reinterpret_cast<const void*>(kernel);
    auto it = cache.find(key);
    if (it == cache.end()) { int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, 256, 0); if (nb < 1) nb = 1; it = cache.emplace(key, nb).first; }
    long long cap = static_cast<long long>(it->second) * hammer_sm_count() * g_hand_waves;
    long long b = (work + 255) / 256;
    if (b < 1) b = 1;
    if (b > cap) b = cap;
    if (HAMMER_PROBE_CAP() > 0 && b > HAMMER_PROBE_CAP()) b = HAMMER_PROBE_CAP();
    return static_cast<unsigned>(b);
}

// ---- building blocks -------------------------------------------------------------------------
__device__ __forceinline__ void hand_block_sum_atomic(float v, float* out) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __shared__ float ws[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) ws[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < static_cast<int>(blockDim.x >> 5)) ? ws[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) atomicAdd(out, v);
    }
}

// ---- unfused kernels: one per operation, one thread per element ------------------------------
__global__ void hk_relu(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(0.0f, x[i]);
}
// y operand either has n elements or is a scalar (ybc != 0 -> read y[0]).
__global__ void hk_mul(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, long long n, int ybc) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] * y[ybc ? 0 : i];
}
__global__ void hk_add(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, long long n, int ybc) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[ybc ? 0 : i];
}
// scalar (op) vector, scalar first: out[i] = s[0] + y[i]
__global__ void hk_add_sv(const float* __restrict__ s, const float* __restrict__ y, float* __restrict__ out, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s[0] + y[i];
}
__global__ void hk_scalar_mul(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = x[0] * y[0];
}
// Grid-stride so the grid is one occupancy wave, not n/256 blocks: one atomic per block at n = 2^26 would be 262144
// atomics into a running sum of ~5e7 (fp32 ulp 4), which rounds each ~208-valued partial away and fails the
// 2e-5 check for a CORRECT kernel (Chapter 37, Section 37.3). A fixed wave keeps the atomics near one thousand.
__global__ void hk_sum_simple(const float* __restrict__ x, float* __restrict__ out, long long n) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    float v = 0.0f;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) v += x[i];
    hand_block_sum_atomic(v, out);
}

// ---- fused kernels ---------------------------------------------------------------------------
__global__ void hk_stream_copy4(const float* __restrict__ x, float* __restrict__ out, long long n4) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride)
        reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(x)[i];
}
__global__ void hk_chain8_4(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                            float* __restrict__ y, long long n4) {
    const float bb = b[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i], vc = reinterpret_cast<const float4*>(c)[i], r;
        r.x = fmaxf(0.0f, fmaxf(0.0f, va.x * bb + vc.x) * bb + vc.x) * bb + vc.x;
        r.y = fmaxf(0.0f, fmaxf(0.0f, va.y * bb + vc.y) * bb + vc.y) * bb + vc.y;
        r.z = fmaxf(0.0f, fmaxf(0.0f, va.z * bb + vc.z) * bb + vc.z) * bb + vc.z;
        r.w = fmaxf(0.0f, fmaxf(0.0f, va.w * bb + vc.w) * bb + vc.w) * bb + vc.w;
        reinterpret_cast<float4*>(y)[i] = r;
    }
}
__global__ void hk_chain8_1(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                            float* __restrict__ y, long long n) {
    const float bb = b[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = fmaxf(0.0f, fmaxf(0.0f, a[i] * bb + c[i]) * bb + c[i]) * bb + c[i];
}
__global__ void hk_sumchain_4(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ out, long long n4) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i], vc = reinterpret_cast<const float4*>(c)[i];
        acc += (fmaxf(0.0f, va.x * vc.x + va.x) * vc.x + fmaxf(0.0f, va.y * vc.y + va.y) * vc.y) +
               (fmaxf(0.0f, va.z * vc.z + va.z) * vc.z + fmaxf(0.0f, va.w * vc.w + va.w) * vc.w);
    }
    hand_block_sum_atomic(acc, out);
}
__global__ void hk_sumchain_1(const float* __restrict__ a, const float* __restrict__ c, float* __restrict__ out, long long n) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        acc += fmaxf(0.0f, a[i] * c[i] + a[i]) * c[i];
    hand_block_sum_atomic(acc, out);
}
// diamond: t5 = (((relu(a)*b)+b)*b)+b ; s = sum(t5) ; y = s + t5*b. Recompute t5 instead of storing it.
__device__ __forceinline__ float diamond_t5(float a, float b) { return ((fmaxf(0.0f, a) * b) + b) * b + b; }
__global__ void hk_diamond_sum_4(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ s, long long n4) {
    const float bb = b[0];
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i];
        acc += (diamond_t5(va.x, bb) + diamond_t5(va.y, bb)) + (diamond_t5(va.z, bb) + diamond_t5(va.w, bb));
    }
    hand_block_sum_atomic(acc, s);
}
__global__ void hk_diamond_sum_1(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ s, long long n) {
    const float bb = b[0];
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) acc += diamond_t5(a[i], bb);
    hand_block_sum_atomic(acc, s);
}
__global__ void hk_diamond_out_4(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                 float* __restrict__ y, long long n4) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 va = reinterpret_cast<const float4*>(a)[i], r;
        r.x = ss + diamond_t5(va.x, bb) * bb; r.y = ss + diamond_t5(va.y, bb) * bb;
        r.z = ss + diamond_t5(va.z, bb) * bb; r.w = ss + diamond_t5(va.w, bb) * bb;
        reinterpret_cast<float4*>(y)[i] = r;
    }
}
__global__ void hk_diamond_out_1(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                 float* __restrict__ y, long long n) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = ss + diamond_t5(a[i], bb) * bb;
}
__global__ void hk_sum_4(const float* __restrict__ x, float* __restrict__ out, long long n4) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = reinterpret_cast<const float4*>(x)[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    hand_block_sum_atomic(acc, out);
}
__global__ void hk_sum_1(const float* __restrict__ x, float* __restrict__ out, long long n) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) acc += x[i];
    hand_block_sum_atomic(acc, out);
}
// y = x + ((s*inv)*neg)
__global__ void hk_center_4(const float* __restrict__ x, const float* __restrict__ s, const float* __restrict__ inv,
                            const float* __restrict__ neg, float* __restrict__ y, long long n4) {
    const float nm = (s[0] * inv[0]) * neg[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = reinterpret_cast<const float4*>(x)[i];
        reinterpret_cast<float4*>(y)[i] = make_float4(v.x + nm, v.y + nm, v.z + nm, v.w + nm);
    }
}
__global__ void hk_center_1(const float* __restrict__ x, const float* __restrict__ s, const float* __restrict__ inv,
                            const float* __restrict__ neg, float* __restrict__ y, long long n) {
    const float nm = (s[0] * inv[0]) * neg[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) y[i] = x[i] + nm;
}

// POST-HOC (Chapter 41.9): the same two output kernels walking the array from the END. The sum kernel above visits ascending
// indices, so the last slice of `a` it read is the one most likely to still be in L2; starting the output pass there lets the
// first loads of the pass hit in L2. Same arithmetic, same inputs per element, different visit order. This is the hand-CUDA twin of
// the generated plan diamond_fused_v2_remat_rev: the comparison between "backwards" variants is made between like and like.
__global__ void hk_diamond_out_4_rev(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                     float* __restrict__ y, long long n4) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n4; j += stride) {
        const long long i = n4 - 1 - j;
        float4 va = reinterpret_cast<const float4*>(a)[i], r;
        r.x = ss + diamond_t5(va.x, bb) * bb; r.y = ss + diamond_t5(va.y, bb) * bb;
        r.z = ss + diamond_t5(va.z, bb) * bb; r.w = ss + diamond_t5(va.w, bb) * bb;
        reinterpret_cast<float4*>(y)[i] = r;
    }
}
__global__ void hk_diamond_out_1_rev(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ s,
                                     float* __restrict__ y, long long n) {
    const float bb = b[0], ss = s[0];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n; j += stride) {
        const long long i = n - 1 - j;
        y[i] = ss + diamond_t5(a[i], bb) * bb;
    }
}

// ---- launchers: same d[] convention as the generated plans (index = position in the node list) --
#define HK_PLAIN(n) static_cast<unsigned>(((n) + 255) / 256)

// diamond, unfused. nodes: a b t1 t2 t3 t4 t5 s y2 y
inline void hand_run_diamond_unfused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *t1 = d[2], *t2 = d[3], *t3 = d[4], *t4 = d[5], *t5 = d[6], *s = d[7], *y2 = d[8], *y = d[9];
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, a, t1, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t1, b, t2, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t2, b, t3, n, 1);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t3, b, t4, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t4, b, t5, n, 1);
    cudaMemsetAsync(s, 0, sizeof(float), st);
    HAMMER_LAUNCH(hk_sum_simple, hand_grid(hk_sum_simple, n), 256, st, t5, s, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t5, b, y2, n, 1);
    HAMMER_LAUNCH(hk_add_sv, HK_PLAIN(n), 256, st, s, y2, y, n);
}
// diamond, hand fused with recomputation. nodes: a b s y
inline void hand_run_diamond_fused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *s = d[2], *y = d[3];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    if ((n & 3) == 0) {
        HAMMER_LAUNCH(hk_diamond_sum_4, hand_grid(hk_diamond_sum_4, n / 4), 256, st, a, b, s, n / 4);
        HAMMER_LAUNCH(hk_diamond_out_4, hand_grid(hk_diamond_out_4, n / 4), 256, st, a, b, s, y, n / 4);
    } else {
        HAMMER_LAUNCH(hk_diamond_sum_1, hand_grid(hk_diamond_sum_1, n), 256, st, a, b, s, n);
        HAMMER_LAUNCH(hk_diamond_out_1, hand_grid(hk_diamond_out_1, n), 256, st, a, b, s, y, n);
    }
}
// diamond, hand fused with recomputation, output pass backwards (post-hoc twin of diamond_fused_v2_remat_rev). nodes: a b s y
inline void hand_run_diamond_fused_rev(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *s = d[2], *y = d[3];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    if ((n & 3) == 0) {
        HAMMER_LAUNCH(hk_diamond_sum_4, hand_grid(hk_diamond_sum_4, n / 4), 256, st, a, b, s, n / 4);
        HAMMER_LAUNCH(hk_diamond_out_4_rev, hand_grid(hk_diamond_out_4_rev, n / 4), 256, st, a, b, s, y, n / 4);
    } else {
        HAMMER_LAUNCH(hk_diamond_sum_1, hand_grid(hk_diamond_sum_1, n), 256, st, a, b, s, n);
        HAMMER_LAUNCH(hk_diamond_out_1_rev, hand_grid(hk_diamond_out_1_rev, n), 256, st, a, b, s, y, n);
    }
}
// chain8, unfused. nodes: a b c t1 t2 t3 t4 t5 t6 t7 y
inline void hand_run_chain8_unfused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *b = d[1], *c = d[2], *t1 = d[3], *t2 = d[4], *t3 = d[5], *t4 = d[6], *t5 = d[7], *t6 = d[8], *t7 = d[9], *y = d[10];
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, a, b, t1, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t1, c, t2, n, 0);
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, t2, t3, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t3, b, t4, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t4, c, t5, n, 0);
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, t5, t6, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t6, b, t7, n, 1);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t7, c, y, n, 0);
}
// chain8, hand fused. nodes: a b c y
inline void hand_run_chain8_fused(float** d, long long n, cudaStream_t st) {
    if ((n & 3) == 0) { HAMMER_LAUNCH(hk_chain8_4, hand_grid(hk_chain8_4, n / 4), 256, st, d[0], d[1], d[2], d[3], n / 4); }
    else { HAMMER_LAUNCH(hk_chain8_1, hand_grid(hk_chain8_1, n), 256, st, d[0], d[1], d[2], d[3], n); }
}
// sumchain, unfused. nodes: a c t1 t2 t3 t4 y
inline void hand_run_sumchain_unfused(float** d, long long n, cudaStream_t st) {
    float *a = d[0], *c = d[1], *t1 = d[2], *t2 = d[3], *t3 = d[4], *t4 = d[5], *y = d[6];
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, a, c, t1, n, 0);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, t1, a, t2, n, 0);
    HAMMER_LAUNCH(hk_relu, HK_PLAIN(n), 256, st, t2, t3, n);
    HAMMER_LAUNCH(hk_mul, HK_PLAIN(n), 256, st, t3, c, t4, n, 0);
    cudaMemsetAsync(y, 0, sizeof(float), st);
    HAMMER_LAUNCH(hk_sum_simple, hand_grid(hk_sum_simple, n), 256, st, t4, y, n);
}
// sumchain, hand fused. nodes: a c y
inline void hand_run_sumchain_fused(float** d, long long n, cudaStream_t st) {
    cudaMemsetAsync(d[2], 0, sizeof(float), st);
    if ((n & 3) == 0) { HAMMER_LAUNCH(hk_sumchain_4, hand_grid(hk_sumchain_4, n / 4), 256, st, d[0], d[1], d[2], n / 4); }
    else { HAMMER_LAUNCH(hk_sumchain_1, hand_grid(hk_sumchain_1, n), 256, st, d[0], d[1], d[2], n); }
}
// meancenter, unfused. nodes: x inv neg s m nm y
inline void hand_run_meancenter_unfused(float** d, long long n, cudaStream_t st) {
    float *x = d[0], *inv = d[1], *neg = d[2], *s = d[3], *m = d[4], *nm = d[5], *y = d[6];
    cudaMemsetAsync(s, 0, sizeof(float), st);
    HAMMER_LAUNCH(hk_sum_simple, hand_grid(hk_sum_simple, n), 256, st, x, s, n);
    HAMMER_LAUNCH(hk_scalar_mul, 1, 32, st, s, inv, m);
    HAMMER_LAUNCH(hk_scalar_mul, 1, 32, st, m, neg, nm);
    HAMMER_LAUNCH(hk_add, HK_PLAIN(n), 256, st, x, nm, y, n, 1);
}
// meancenter, hand fused (two kernels: the reduction is a global barrier). nodes: x inv neg s y
inline void hand_run_meancenter_fused(float** d, long long n, cudaStream_t st) {
    cudaMemsetAsync(d[3], 0, sizeof(float), st);
    if ((n & 3) == 0) {
        HAMMER_LAUNCH(hk_sum_4, hand_grid(hk_sum_4, n / 4), 256, st, d[0], d[3], n / 4);
        HAMMER_LAUNCH(hk_center_4, hand_grid(hk_center_4, n / 4), 256, st, d[0], d[3], d[1], d[2], d[4], n / 4);
    } else {
        HAMMER_LAUNCH(hk_sum_1, hand_grid(hk_sum_1, n), 256, st, d[0], d[3], n);
        HAMMER_LAUNCH(hk_center_1, hand_grid(hk_center_1, n), 256, st, d[0], d[3], d[1], d[2], d[4], n);
    }
}
// stream: the machine's achievable copy bandwidth. nodes: x y
inline void hand_run_stream(float** d, long long n, cudaStream_t st) {
    HAMMER_LAUNCH(hk_stream_copy4, hand_grid(hk_stream_copy4, n / 4), 256, st, d[0], d[1], n / 4);
}

// ---- hand plan table (same HammerPlan struct as the generated plans) ---------------------------
static const char* const hh_d_un[] = {"a", "b", "t1", "t2", "t3", "t4", "t5", "s", "y2", "y"};
static const int hhk_d_un[] = {0, 0, 2, 2, 2, 2, 2, 2, 2, 3};
static const int hhs_d_un[] = {1, 0, 1, 1, 1, 1, 1, 0, 1, 1};
static const char* const hh_d_fu[] = {"a", "b", "s", "y"};
static const int hhk_d_fu[] = {0, 0, 2, 3};
static const int hhs_d_fu[] = {1, 0, 0, 1};
static const char* const hh_c_un[] = {"a", "b", "c", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "y"};
static const int hhk_c_un[] = {0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 3};
static const int hhs_c_un[] = {1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const char* const hh_c_fu[] = {"a", "b", "c", "y"};
static const int hhk_c_fu[] = {0, 0, 0, 3};
static const int hhs_c_fu[] = {1, 0, 1, 1};
static const char* const hh_s_un[] = {"a", "c", "t1", "t2", "t3", "t4", "y"};
static const int hhk_s_un[] = {0, 0, 2, 2, 2, 2, 3};
static const int hhs_s_un[] = {1, 1, 1, 1, 1, 1, 0};
static const char* const hh_s_fu[] = {"a", "c", "y"};
static const int hhk_s_fu[] = {0, 0, 3};
static const int hhs_s_fu[] = {1, 1, 0};
static const char* const hh_m_un[] = {"x", "inv", "neg", "s", "m", "nm", "y"};
static const int hhk_m_un[] = {0, 0, 0, 2, 2, 2, 3};
static const int hhs_m_un[] = {1, 0, 0, 0, 0, 0, 1};
static const char* const hh_m_fu[] = {"x", "inv", "neg", "s", "y"};
static const int hhk_m_fu[] = {0, 0, 0, 2, 3};
static const int hhs_m_fu[] = {1, 0, 0, 0, 1};
static const char* const hh_st[] = {"x", "y"};
static const int hhk_st[] = {0, 3};
static const int hhs_st[] = {1, 1};

// wave variants: the same launcher with 1, 2 or 4 resident waves of blocks (see the header comment)
#define HAND_WAVES(fn) \
    inline void fn##_w1(float** d, long long n, cudaStream_t st) { g_hand_waves = 1; fn(d, n, st); } \
    inline void fn##_w2(float** d, long long n, cudaStream_t st) { g_hand_waves = 2; fn(d, n, st); } \
    inline void fn##_w4(float** d, long long n, cudaStream_t st) { g_hand_waves = 4; fn(d, n, st); }
HAND_WAVES(hand_run_diamond_fused)
HAND_WAVES(hand_run_diamond_fused_rev)
HAND_WAVES(hand_run_chain8_fused)
HAND_WAVES(hand_run_sumchain_fused)
HAND_WAVES(hand_run_meancenter_fused)
HAND_WAVES(hand_run_stream)

static const HammerPlan hand_plans[] = {
    {"diamond_hand_unfused", "diamond", "hand_unfused", 0, 8, 15.0, 10, hh_d_un, hhk_d_un, hhs_d_un, hand_run_diamond_unfused},
    {"diamond_hand_fused_w1", "diamond", "hand_fused", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_w1},
    {"diamond_hand_fused_w2", "diamond", "hand_fused", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_w2},
    {"diamond_hand_fused_w4", "diamond", "hand_fused", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_w4},
    {"diamond_hand_fused_rev_w1", "diamond", "hand_fused_rev", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_rev_w1},
    {"diamond_hand_fused_rev_w2", "diamond", "hand_fused_rev", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_rev_w2},
    {"diamond_hand_fused_rev_w4", "diamond", "hand_fused_rev", 0, 2, 3.0, 4, hh_d_fu, hhk_d_fu, hhs_d_fu, hand_run_diamond_fused_rev_w4},
    {"chain8_hand_unfused", "chain8", "hand_unfused", 0, 8, 19.0, 11, hh_c_un, hhk_c_un, hhs_c_un, hand_run_chain8_unfused},
    {"chain8_hand_fused_w1", "chain8", "hand_fused", 0, 1, 3.0, 4, hh_c_fu, hhk_c_fu, hhs_c_fu, hand_run_chain8_fused_w1},
    {"chain8_hand_fused_w2", "chain8", "hand_fused", 0, 1, 3.0, 4, hh_c_fu, hhk_c_fu, hhs_c_fu, hand_run_chain8_fused_w2},
    {"chain8_hand_fused_w4", "chain8", "hand_fused", 0, 1, 3.0, 4, hh_c_fu, hhk_c_fu, hhs_c_fu, hand_run_chain8_fused_w4},
    {"sumchain_hand_unfused", "sumchain", "hand_unfused", 0, 5, 12.0, 7, hh_s_un, hhk_s_un, hhs_s_un, hand_run_sumchain_unfused},
    {"sumchain_hand_fused_w1", "sumchain", "hand_fused", 0, 1, 2.0, 3, hh_s_fu, hhk_s_fu, hhs_s_fu, hand_run_sumchain_fused_w1},
    {"sumchain_hand_fused_w2", "sumchain", "hand_fused", 0, 1, 2.0, 3, hh_s_fu, hhk_s_fu, hhs_s_fu, hand_run_sumchain_fused_w2},
    {"sumchain_hand_fused_w4", "sumchain", "hand_fused", 0, 1, 2.0, 3, hh_s_fu, hhk_s_fu, hhs_s_fu, hand_run_sumchain_fused_w4},
    {"meancenter_hand_unfused", "meancenter", "hand_unfused", 0, 4, 3.0, 7, hh_m_un, hhk_m_un, hhs_m_un, hand_run_meancenter_unfused},
    {"meancenter_hand_fused_w1", "meancenter", "hand_fused", 0, 2, 3.0, 5, hh_m_fu, hhk_m_fu, hhs_m_fu, hand_run_meancenter_fused_w1},
    {"meancenter_hand_fused_w2", "meancenter", "hand_fused", 0, 2, 3.0, 5, hh_m_fu, hhk_m_fu, hhs_m_fu, hand_run_meancenter_fused_w2},
    {"meancenter_hand_fused_w4", "meancenter", "hand_fused", 0, 2, 3.0, 5, hh_m_fu, hhk_m_fu, hhs_m_fu, hand_run_meancenter_fused_w4},
    {"stream_hand_fused_w1", "stream", "hand_fused", 0, 1, 2.0, 2, hh_st, hhk_st, hhs_st, hand_run_stream_w1},
    {"stream_hand_fused_w2", "stream", "hand_fused", 0, 1, 2.0, 2, hh_st, hhk_st, hhs_st, hand_run_stream_w2},
    {"stream_hand_fused_w4", "stream", "hand_fused", 0, 1, 2.0, 2, hh_st, hhk_st, hhs_st, hand_run_stream_w4},
};
static const int hand_num_plans = static_cast<int>(sizeof(hand_plans) / sizeof(hand_plans[0]));
```
<!-- listing:hand_kernels.cuh:end -->

## Chapter Summary

Hand CUDA is the ceiling, and CUDA Hammer is predicted to match it wherever fusion removes the traffic a programmer would also remove, and to lose on `diamond` by the 5-to-3 float gap that Chapter 16's pass leaves in place. Three Hammer variants (fused with the new backend, unfused with the new backend, fused with Chapter 18's backend) separate the contribution of fusion from the contribution of code generation. The predictions were written before the measurements, so that the measurements can embarrass them.

## Self-Check Questions

1. Why is "useful bandwidth" computed from the *minimum* floats moved rather than the plan's own count?
2. `meancenter` unfused and fused both move 3 floats per element. Name one effect that could still make fusion faster at `n = 65536`, and say why it vanishes at `n = 2^26`.
3. If `fused_v2` and `fused_v1` have the same median on `sumchain`, what does that say about the claim in Section 36.1 that one atomic per element limits throughput?
4. The diamond prediction says Hammer loses. Is a measured loss on `diamond` a failure of the benchmark, of the backend, or of the compiler? What would each answer imply you should change?

## Where We Go Next

Chapter 38 repeats the comparison against the automatic-fusion competitors a practitioner would actually choose between: PyTorch, `torch.compile`, Triton and cuTile.

## Worked Solutions

1. So a system that moves extra bytes is penalized for them. If the numerator were each plan's own traffic, a plan that moves five floats where three suffice would report a *higher* bandwidth than one that moves three, and the table would reward the wasteful plan.
2. Launch count: the unfused plan launches four kernels and the fused plan two, and at small `n` each launch is a large share of the total. At large `n` the kernels run longer and the fixed per-launch cost becomes a smaller share: at n = 2^26 `meancenter` moves about 800 MB, which takes a few tenths of a millisecond on current HBM GPUs (an estimate, not a measurement), so two extra launches of a few microseconds are around one percent, not zero. That is why the decisive sizes start at 2^26 and not 2^24.
3. That the hypothesis was wrong for this GPU and size, or that one of the two rows is not valid: either atomics on one address are not the bottleneck at that scale, or both backends are limited by something else (for example, the `%` or the memory system) equally, or Chapter 18's summation failed its correctness check at that size, in which case there is no v1 row to compare (Section 36.1). The correct response is to report it and weaken the claim in the text, not to explain it away.
4. Of the *compiler*: the backend emitted exactly the plan it was given, and the benchmark measured the plan correctly. The implication is a compiler change (let the fusion pass recompute a cheap producer chain instead of materializing it), not a backend or harness change.
