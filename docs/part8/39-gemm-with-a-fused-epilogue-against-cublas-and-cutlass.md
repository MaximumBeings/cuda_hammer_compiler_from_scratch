# Chapter 39: GEMM with a Fused Epilogue Against cuBLAS and CUTLASS

<!-- hammer:figure:opener-39:start -->
<figure class="chapter-figure" markdown="1">

[![GEMM with a Fused Epilogue Against cuBLAS and CUTLASS](../images/openers/39.svg?v=5161b6a3763a)](../images/openers/39.svg?v=5161b6a3763a)

<figcaption>Chapter roadmap. Execution evidence and open limits are stated separately.</figcaption>
</figure>
<!-- hammer:figure:opener-39:end -->

CUDA Hammer's IR has no matrix multiply. This chapter does not pretend otherwise. It measures the one idea from Part 3 that *does* transfer to GEMM, **epilogue fusion**, and it puts a number on the distance between a compiler-generated tiled SGEMM and the libraries a practitioner would call. Claim C7 has no speed pass condition: the expected result is that CUDA Hammer is far behind, and the chapter exists so that the distance is stated rather than avoided.

!!! success "H100 execution — November 28, 2026 (US Eastern)"
    Three corrected full runs on one RunPod H100 SXM are archived in the [execution dataset](https://github.com/MaximumBeings/cuda_hammer_compiler_from_scratch/tree/main/validation/part8/results/h100-sxm). Each run captured 124 CUDA rows, 140 Python rows and 27 GEMM rows. The same four Chapter 18 reduction rows failed correctness in each run; Python, GEMM, v2 and hand-written rows passed. The displayed tables use the first corrected run (`run2`), selected by execution order, with all repeat tables preserved. No B200 result is implied.


## 39.1 The Problem

`C = relu(A * B + bias)`, with `A` of shape `[M, K]`, `B` of shape `[K, N]`, `bias` of shape `[N]`, FP32 row-major, `M = N = K` in the benchmark (1024, 2048 and 4096 by default). It is the core of an MLP layer, so it is the workload where fusing the epilogue into the matmul matters in practice.

For an `M = N = K = 4096` problem the arithmetic is fixed: `2*M*N*K` = 137,438,953,472 floating-point operations. An *unfused* epilogue adds one more pass over `C`: write `C`, then read and rewrite it for bias and ReLU. That extra traffic is `2*M*N*4` = 134,217,728 bytes at this size, small against the work of the product but not free, and exactly what epilogue fusion deletes.

## 39.2 What CUDA Hammer Does Here, and What It Does Not

`114_hammer_gemm_codegen.cc` takes the epilogue as an ordinary graph (`y = relu(acc + bias)`), runs it through the book's own `boundedReductionFusionPass()`, and gets back one fused node with two steps. The generator's recorded output:

```text
=== Chapter 39: GEMM + fused epilogue ===
epilogue fusion: graph nodes 4 -> 3; fused node 'y' has 2 steps
  const float ep0 = accv + bias[gc];
  const float ep1 = fmaxf(0.0f, ep0);
  C[...] = ep1

wrote /tmp/hammer/build2/gen_default/hammer_gemm_generated.cuh (3 configurations)
```

The matmul itself is *not* compiled from the IR. It is a fixed template: a tiled, shared-memory SGEMM in which each thread holds a `TM x TN` block of accumulators in registers. This is the same relationship Triton has with `tl.dot` and TVM has with its operator templates: the compiler fuses *around* a matrix-multiply unit it treats as a primitive. The generator splices the fused node's steps into the point where each thread already holds its accumulator, so the bias and ReLU cost no extra pass over `C`:

```cuda
const float ep0 = accv + bias[gc];
const float ep1 = fmaxf(0.0f, ep0);
C[...] = ep1
```

Three tile configurations are generated and **all are timed and reported**: `t128x128` (256 threads, 64 accumulators each), `t64x64` (16 accumulators each) and `t128x64`. They stand in for the schedule space an autotuner (Chapter 23) would search; the benchmark does not hide behind the best one. (`t128x64` has 256 threads and 32 accumulators each.)

What is explicitly missing, and what the result will therefore reflect:

- **No tensor cores.** The kernel is plain FP32 on CUDA cores. A TF32 or half-precision tensor-core kernel has several times the peak arithmetic of the FP32 CUDA cores on the GPUs in question (the exact ratio is in each GPU's datasheet and is not asserted here).
- **No software pipelining.** No `cp.async`, no double buffering, no warp specialization, no TMA.
- **No swizzled shared-memory layout** and no vectorized shared-memory access tuned to bank structure beyond the template's choices.

Each of these is something cuBLAS and CUTLASS do. Expecting parity would be expecting a compiler without them to match a library with them.

## 39.3 The Competitors, and Why TF32 Is a Different Row

| System | Precision | Epilogue | Notes |
|---|---|---|---|
| `hammer_t128x128`, `hammer_t64x64`, `hammer_t128x64` | FP32 | fused (generated) | the system under test |
| `cublas_sgemm+epilogue` | FP32 | separate kernel | `cublasSgemm` then a bias+ReLU kernel |
| `cublas_tf32+epilogue` | TF32 | separate kernel | `cublasGemmEx`, fast TF32 |
| `cublaslt_fp32(fused)` | FP32 | fused (`RELU_BIAS`) | cuBLASLt epilogue |
| `cublaslt_tf32(fused)` | TF32 | fused | same, TF32 |
| `cutlass_simt_fp32(fused)` | FP32 | fused (`LinearCombinationRelu`) | CUTLASS 2.x SIMT kernel; bias read through a stride-0 `C` operand |
| `cutlass_tf32(fused)` | TF32 | fused | CUTLASS 2.x tensor-op kernel |

**TF32 rounds its inputs to ten mantissa bits.** It is therefore a different numerical contract, not a faster implementation of the same one, and the harness uses a looser tolerance for it: 1e-2 for TF32 systems against 1e-4 for FP32 ones, both measured on 512 sampled output elements against a full-length double-precision dot product. The tables keep FP32 and TF32 apart: Hammer's percentage of the best *FP32* system is the like-for-like number; its percentage of the best system overall is reported beside it and is dominated by tensor cores. Presenting only the second would be unfair to Hammer; presenting only the first would hide the real distance to what a user can get.

Two things are *not* claimed. The CUTLASS rows use CUTLASS 2.x-style kernels built for the architecture's older instruction set; on Hopper and Blackwell, CUTLASS 3.x/4.x kernels with TMA and warp-specialized mainloops are the performance state of the art, and those are not in this harness. And cuBLAS heuristics change with versions, so the cuBLAS rows say something about *this* library version on *this* GPU.

## 39.4 What Each Possible Result Would Mean

- **Hammer's best configuration within a few tens of percent of the best FP32 library row.** Surprising. Would indicate the template is well matched to the GPU and the libraries' FP32 SIMT path is not heavily tuned; it would still be far behind TF32.
- **A fraction of the best FP32 row (the expectation).** Reports the cost of having no software pipelining and no tuned layout. This is the cost of treating GEMM as a fixed template; the chapter says so and points to the work a real backend needs.
- **Fusion visible in the unfused-versus-fused comparison.** The `cublas_sgemm` row (separate epilogue kernel) against `cublaslt_fp32` (fused epilogue) is the library-side measurement of what epilogue fusion is worth at each size; Hammer's fused-epilogue kernel cannot demonstrate that benefit on its own, because Hammer has no unfused GEMM row to compare against. That is a limitation of the harness, stated here so Chapter 40 does not claim more.

## 39.5 Limits of This Comparison

- **The unfused-versus-fused pair is confounded.** `cublas_sgemm+epilogue` (a separate bias+ReLU kernel) against `cublaslt_fp32(fused)` also changes which GEMM kernel the library selects. A clean measurement of what epilogue fusion is worth would use one cuBLASLt algorithm with `CUBLASLT_EPILOGUE_DEFAULT` plus a separate kernel against the same algorithm with `RELU_BIAS`. This harness does not do that, and there is no unfused CUDA Hammer GEMM row either, so Chapter 40 may not claim to have measured the epilogue's value.
- **Algorithm search is lopsided.** cuBLASLt is asked for its single top heuristic (`requestedAlgoCount = 1`) while CUDA Hammer is given the best of three tile configurations; requesting several algorithms and timing them all would be fairer to cuBLASLt.
- **The separate epilogue kernel is a plain bandwidth-bound kernel** (one block per row, 32-bit column index), so it is not an ALU-bound strawman, but it is also not tuned beyond that.
- **The CUTLASS rows are CUTLASS 2.x Sm80-style kernels.** On Hopper and Blackwell CUTLASS 3.x/4.x kernels with TMA and warp-specialized mainloops are faster; wherever a chapter writes "CUTLASS" it means these kernels.
- **CUTLASS kernels are re-initialized on every timed call**, which puts a little host work in the window; the spin kernel hides it while it is shorter than 300 microseconds.

## 39.6 Reproducing

```bash
CUTLASS=/path/to/cutlass/include ARCH=sm_90 ./run_part8_benchmarks.sh      # H100 (sm_100 for B200)
./build/bench_gemm --sizes 1024,2048,4096 --reps 20 --json results_gemm.json
```

Without `CUTLASS=...` the script builds without the CUTLASS rows; they simply do not appear in the output, so a table with no CUTLASS rows means they were not built, not that they were run and lost. A GPU with no cuBLASLt epilogue support, or a library version that rejects a configuration, produces a failed row with the library's status code; those rows stay in the table.

## 39.7 Results

<!-- results:gemm:begin -->
<!-- results-source:validation/part8/results/h100-sxm/run2/tables_gemm.md -->
### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0187 | 115110 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0237 | 90688 | - | 78.8 |
| cutlass_tf32(fused) | tf32 | 0.0350 | 61287 | - | 53.2 |
| cublaslt_fp32(fused) | fp32 | 0.0634 | 33876 | 100.0 | 29.4 |
| cublas_sgemm+epilogue | fp32 | 0.0679 | 31625 | 93.4 | 27.5 |
| cutlass_simt_fp32(fused) | fp32 | 0.1146 | 18746 | 55.3 | 16.3 |
| hammer_t128x64 | fp32 | 0.2384 | 9009 | 26.6 | 7.8 |
| hammer_t64x64 | fp32 | 0.2405 | 8928 | 26.4 | 7.8 |
| hammer_t128x128 | fp32 | 0.2786 | 7707 | 22.8 | 6.7 |

Verdict (mechanical): best Hammer configuration (hammer_t128x64) reaches 26.6% of the best correct FP32 system and 7.8% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0518 | 331811 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0612 | 280790 | - | 84.6 |
| cutlass_tf32(fused) | tf32 | 0.0909 | 189039 | - | 57.0 |
| cublaslt_fp32(fused) | fp32 | 0.3478 | 49399 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3542 | 48507 | 98.2 | 14.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4246 | 40460 | 81.9 | 12.2 |
| hammer_t128x128 | fp32 | 0.6956 | 24700 | 50.0 | 7.4 |
| hammer_t128x64 | fp32 | 1.0356 | 16588 | 33.6 | 5.0 |
| hammer_t64x64 | fp32 | 1.0458 | 16428 | 33.3 | 5.0 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 50.0% of the best correct FP32 system and 7.4% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3496 | 393096 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3998 | 343790 | - | 87.5 |
| cutlass_tf32(fused) | tf32 | 0.6589 | 208595 | - | 53.1 |
| cublaslt_fp32(fused) | fp32 | 2.6196 | 52466 | 100.0 | 13.3 |
| cublas_sgemm+epilogue | fp32 | 2.6944 | 51010 | 97.2 | 13.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.4004 | 40418 | 77.0 | 10.3 |
| hammer_t128x128 | fp32 | 5.4678 | 25136 | 47.9 | 6.4 |
| hammer_t128x64 | fp32 | 7.8734 | 17456 | 33.3 | 4.4 |
| hammer_t64x64 | fp32 | 8.1309 | 16903 | 32.2 | 4.3 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 47.9% of the best correct FP32 system and 6.4% of the best correct system overall.
<!-- results:gemm:end -->

## 39.8 The GEMM Listings

<!-- listing:114_hammer_gemm_codegen.cc:begin -->
```cpp
// Chapter 39: matrix multiply with a fused epilogue -- a prototype lowering for CUDA Hammer.
// 114_hammer_gemm_codegen.cc
//
// CUDA Hammer's IR has no MatMul node, and this program does not add one. It does the part the
// compiler is genuinely good at and the part Part 3 built: the EPILOGUE. The graph below is
//
//        y = relu(acc + bias)        acc: the matmul result [M,N]   bias: [N]
//
// It goes through the book's own boundedReductionFusionPass(), which fuses the Add and the ReLU
// into one FusedElementwise node. The generator then emits a tiled shared-memory SGEMM kernel
// (a fixed template, the way TVM's TOPI templates or Triton's tl.dot treat a matmul as a unit) and
// splices the fused node's steps into the point where each thread already holds its accumulator
// in registers -- so the epilogue costs zero extra passes over C.
//
// The tile shape (BM, BN, BK, TM, TN) is the schedule the autotuner of Part 5 would search; the
// harness (113_bench_gemm.cu) times every configuration and reports all of them, not only the best.
// Everything here is plain FP32 on CUDA cores: no tensor cores. That is a stated limit, not an
// oversight, and Chapter 39 reports what it costs against cuBLAS and CUTLASS.
//
// Build: g++ -std=c++17 -O2 -I. 114_hammer_gemm_codegen.cc -o hammer_gemm_codegen
// Run:   ./hammer_gemm_codegen --out generated      (writes generated/hammer_gemm_generated.cuh)
#include "hammer_core.hpp"
#include <regex>
#include <sys/stat.h>

struct GemmConfig { std::string name; int BM, BN, BK, TM, TN; };

// The fused epilogue: returns the C++ lines and the final expression, with the accumulator named
// by accExpr and the bias read as biasExpr (both strings are supplied by the kernel template).
static std::vector<std::string> epilogueFromFusedGraph(std::string& finalExpr, std::string& graphReport) {
    Graph g;
    Value acc = g.addInput("acc");
    Value bias = g.addInput("bias");
    Value t = g.addBinary(OpKind::Add, acc, bias, "t");
    g.addUnary(OpKind::ReLU, t, "y");
    std::map<int, Shape> declared = {{acc.nodeId, Shape{{64, 64}}}, {bias.nodeId, Shape{{64}}}};
    std::map<int, Shape> shapes = inferShapes(g, declared);
    std::map<int, long long> counts;
    for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
    FusionResult fr = boundedReductionFusionPass(g, counts, 1000000);
    const Node* fused = nullptr;
    for (const auto& n : fr.graph.nodes()) if (n->op == OpKind::FusedElementwise) fused = n.get();
    if (!fused) throw std::runtime_error("epilogue did not fuse into one FusedElementwise node");
    graphReport = "graph nodes " + std::to_string(g.size()) + " -> " + std::to_string(fr.graph.size()) +
                  "; fused node '" + fused->debugName + "' has " + std::to_string(fused->fusedSteps.size()) + " steps";
    std::vector<std::string> extName;
    for (const Value& in : fused->inputs) extName.push_back(fr.graph.node(in.nodeId)->debugName);
    std::vector<std::string> lines, stepVars;
    auto operand = [&](const FusedOperand& o) -> std::string {
        if (o.kind == OperandKind::PriorStep) return stepVars[static_cast<size_t>(o.index)];
        const std::string& nm = extName[static_cast<size_t>(o.index)];
        if (nm == "acc") return "accv";
        if (nm == "bias") return "bias[gc]";
        throw std::runtime_error("unexpected epilogue input " + nm);
    };
    for (size_t s = 0; s < fused->fusedSteps.size(); ++s) {
        const FusedStep& st = fused->fusedSteps[s];
        std::string e;
        if (st.op == OpKind::ReLU) e = "fmaxf(0.0f, " + operand(st.operands[0]) + ")";
        else if (st.op == OpKind::Add) e = operand(st.operands[0]) + " + " + operand(st.operands[1]);
        else e = operand(st.operands[0]) + " * " + operand(st.operands[1]);
        std::string v = "ep" + std::to_string(s);
        lines.push_back("const float " + v + " = " + e + ";");
        stepVars.push_back(v);
    }
    finalExpr = stepVars.back();
    return lines;
}

static std::string gemmKernel(const GemmConfig& c, const std::vector<std::string>& epi, const std::string& fin) {
    const int NT = (c.BM / c.TM) * (c.BN / c.TN);
    std::string k;
    const std::string name = "hammer_gemm_" + c.name;
    k += "// config " + c.name + ": tile " + std::to_string(c.BM) + "x" + std::to_string(c.BN) + "x" + std::to_string(c.BK) +
         ", per-thread " + std::to_string(c.TM) + "x" + std::to_string(c.TN) + ", " + std::to_string(NT) + " threads/block\n";
    k += "__global__ void __launch_bounds__(" + std::to_string(NT) + ") " + name +
         "(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias, float* __restrict__ C, int M, int N, int K) {\n";
    k += "    constexpr int BM = " + std::to_string(c.BM) + ", BN = " + std::to_string(c.BN) + ", BK = " + std::to_string(c.BK) +
         ", TM = " + std::to_string(c.TM) + ", TN = " + std::to_string(c.TN) + ", NT = " + std::to_string(NT) + ";\n";
    k += "    __shared__ float As[BK][BM];\n    __shared__ float Bs[BK][BN];\n";
    k += "    const int tilesN = (N + BN - 1) / BN;\n";
    k += "    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM;\n";
    k += "    const int colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;\n";
    k += "    const int tid = threadIdx.x, tx = tid % (BN / TN), ty = tid / (BN / TN);\n";
    k += "    float acc[TM][TN];\n";
    k += "    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;\n";
    k += "    for (int k0 = 0; k0 < K; k0 += BK) {\n";
    k += "        for (int idx = tid; idx < BM * BK; idx += NT) {\n";
    k += "            const int r = idx / BK, cc = idx % BK;\n";
    k += "            As[cc][r] = (rowBase + r < M && k0 + cc < K) ? A[static_cast<size_t>(rowBase + r) * K + k0 + cc] : 0.0f;\n";
    k += "        }\n";
    k += "        for (int idx = tid; idx < BK * BN; idx += NT) {\n";
    k += "            const int r = idx / BN, cc = idx % BN;\n";
    k += "            Bs[r][cc] = (k0 + r < K && colBase + cc < N) ? B[static_cast<size_t>(k0 + r) * N + colBase + cc] : 0.0f;\n";
    k += "        }\n";
    k += "        __syncthreads();\n";
    k += "        for (int kk = 0; kk < BK; ++kk) {\n";
    k += "            float af[TM], bf[TN];\n";
    k += "            for (int i = 0; i < TM; ++i) af[i] = As[kk][ty * TM + i];\n";
    k += "            for (int j = 0; j < TN; ++j) bf[j] = Bs[kk][tx * TN + j];\n";
    k += "            for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] += af[i] * bf[j];\n";
    k += "        }\n";
    k += "        __syncthreads();\n";
    k += "    }\n";
    k += "    // ---- fused epilogue, generated from the FusedElementwise node ----\n";
    k += "    for (int i = 0; i < TM; ++i) {\n";
    k += "        const int gr = rowBase + ty * TM + i;\n";
    k += "        for (int j = 0; j < TN; ++j) {\n";
    k += "            const int gc = colBase + tx * TN + j;\n";
    k += "            if (gr < M && gc < N) {\n";
    k += "                const float accv = acc[i][j];\n";
    for (const std::string& l : epi) k += "                " + l + "\n";
    k += "                C[static_cast<size_t>(gr) * N + gc] = " + fin + ";\n";
    k += "            }\n        }\n    }\n}\n";
    k += "inline void " + name + "_launch(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n";
    k += "    const long long blocks = static_cast<long long>((M + " + std::to_string(c.BM) + " - 1) / " + std::to_string(c.BM) + ") * ((N + " +
         std::to_string(c.BN) + " - 1) / " + std::to_string(c.BN) + ");\n";
    k += "    HAMMER_LAUNCH(" + name + ", static_cast<unsigned>(blocks), " + std::to_string(NT) + ", st, A, B, bias, C, M, N, K);\n}\n";
    return k;
}


// ---------------------------------------------------------------------------------------------
// POST-HOC kernel "v2" (Chapter 41). Written after the first H100 run showed the template above at about half of cuBLAS
// FP32. It is the same algorithm (a 128x128x8 tile, 256 threads, an 8x8 accumulator per thread, plain FP32 FFMA, no tensor cores)
// with the inefficiencies of the first template removed:
//   * 128-bit global loads (one LDG.128 per operand per thread per K tile) instead of eight scalar global loads per K tile;
//   * the transposed A tile is padded to BM+4 floats, which removes an 8-way shared-memory bank conflict on its store;
//   * the 8x8 accumulator is two 4x4 sub-tiles per axis, so every shared-memory read is a conflict-free 128-bit load;
//   * the next K tile is prefetched into registers while the current one is multiplied, and the shared tile is
//     double-buffered, so each K tile costs ONE barrier instead of two and the load latency is hidden;
//   * the K loop is unrolled.
// It needs 16-byte rows: K % 4 == 0 and N % 4 == 0 (M may be anything). For any other shape the launch function calls the
// ORIGINAL scalar t128x128 kernel unchanged, so no shape is ever slower or wrong because of this kernel.
// The fused epilogue is the same FusedElementwise node, spliced once per lane of each 128-bit store.
// ---------------------------------------------------------------------------------------------
static std::string gemmKernelV2(const std::vector<std::string>& epi, const std::string& fin) {
    const std::string name = "hammer_gemm_v2_t128x128";
    std::string k;
    k += "// config v2_t128x128 (post-hoc): tile 128x128x8, 8x8 per thread as 2x2 sub-tiles of 4x4, 256 threads/block, 128-bit loads, register prefetch + double buffer\n";
    k += "__global__ void __launch_bounds__(256, 2) " + name + "_vec(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias, float* __restrict__ C, int M, int N, int K) {\n";
    k += "    constexpr int BM = 128, BN = 128, BK = 8, PAD = 4;\n";
    k += "    __shared__ __align__(16) float As[2][BK][BM + PAD];\n    __shared__ __align__(16) float Bs[2][BK][BN];\n";
    k += "    const int tilesN = (N + BN - 1) / BN;\n";
    k += "    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM, colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;\n";
    k += "    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;\n";
    k += "    const int aRow = tid >> 1, aK = (tid & 1) * 4;          // A tile: 128 rows x 2 float4\n";
    k += "    const int bRow = tid >> 5, bCol = (tid & 31) * 4;       // B tile: 8 rows x 32 float4\n";
    k += "    const bool aRowOk = rowBase + aRow < M, bColOk = colBase + bCol < N;\n";
    k += "    const float* aPtr = A + static_cast<size_t>(aRowOk ? rowBase + aRow : 0) * K + aK;\n";
    k += "    const float* bPtr = B + static_cast<size_t>(bRow) * N + (bColOk ? colBase + bCol : 0);\n";
    k += "    float acc[8][8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i)\n#pragma unroll\n        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n";
    k += "    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n";
    k += "    float4 ra = (aRowOk && aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "    float4 rb = (bColOk && bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n";
    k += "    As[0][aK + 0][aRow] = ra.x; As[0][aK + 1][aRow] = ra.y; As[0][aK + 2][aRow] = ra.z; As[0][aK + 3][aRow] = ra.w;\n";
    k += "    *reinterpret_cast<float4*>(&Bs[0][bRow][bCol]) = rb;\n    __syncthreads();\n";
    k += "    const int tiles = (K + BK - 1) / BK;\n    int cur = 0;\n";
    k += "    for (int t = 0; t < tiles; ++t) {\n";
    k += "        const bool more = t + 1 < tiles;\n";
    k += "        if (more) {\n            const int k0 = (t + 1) * BK;\n";
    k += "            aPtr += BK; bPtr += static_cast<size_t>(BK) * N;   // advance the two operand pointers one K tile (no per-tile index arithmetic)\n";
    k += "            ra = (aRowOk && k0 + aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "            rb = (bColOk && k0 + bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n        }\n";
    k += "#pragma unroll\n        for (int kk = 0; kk < BK; ++kk) {\n";
    k += "            const float4 a0 = *reinterpret_cast<const float4*>(&As[cur][kk][ty * 4]);\n";
    k += "            const float4 a1 = *reinterpret_cast<const float4*>(&As[cur][kk][64 + ty * 4]);\n";
    k += "            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][kk][tx * 4]);\n";
    k += "            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][kk][64 + tx * 4]);\n";
    k += "            const float af[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};\n";
    k += "            const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n";
    k += "#pragma unroll\n            for (int i = 0; i < 8; ++i)\n#pragma unroll\n                for (int j = 0; j < 8; ++j) acc[i][j] += af[i] * bf[j];\n        }\n";
    k += "        if (more) {\n            const int nx = cur ^ 1;\n";
    k += "            As[nx][aK + 0][aRow] = ra.x; As[nx][aK + 1][aRow] = ra.y; As[nx][aK + 2][aRow] = ra.z; As[nx][aK + 3][aRow] = ra.w;\n";
    k += "            *reinterpret_cast<float4*>(&Bs[nx][bRow][bCol]) = rb;\n            __syncthreads();\n            cur = nx;\n        }\n    }\n";
    k += "    // ---- fused epilogue, generated from the FusedElementwise node, once per lane of each 128-bit store ----\n";
    k += "#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n";
    k += "        const int gr = rowBase + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));\n        if (gr >= M) continue;\n";
    k += "#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n";
    k += "            const int gc = colBase + h * 64 + tx * 4;\n            if (gc >= N) continue;   // N % 4 == 0: the whole float4 is in range\n";
    k += "            const float4 bv = *reinterpret_cast<const float4*>(bias + gc);\n            float4 o;\n";
    const char* lanes[4] = {"x", "y", "z", "w"};
    for (int l = 0; l < 4; ++l) {
        k += "            {\n";
        for (const std::string& line : epi) {
            std::string t = std::regex_replace(line, std::regex("\\baccv\\b"), "acc[i][h * 4 + " + std::to_string(l) + "]");
            t = std::regex_replace(t, std::regex("bias\\[gc\\]"), std::string("bv.") + lanes[l]);
            t = std::regex_replace(t, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
            k += "                " + t + "\n";
        }
        std::string f = std::regex_replace(fin, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
        k += std::string("                o.") + lanes[l] + " = " + f + ";\n            }\n";
    }
    k += "            *reinterpret_cast<float4*>(C + static_cast<size_t>(gr) * N + gc) = o;\n        }\n    }\n}\n";
    k += "// Which kernel the last v2 launch used (1 = the 128-bit kernel above, 0 = the original scalar t128x128 kernel): the CPU test prints it.\n";
    k += "static int hammer_gemm_v2_last_path = -1;\n";
    k += "inline void " + name + "_launch(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n";
    k += "    const bool aligned = ((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(B) | reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(C)) & 15u) == 0;\n    if (K % 4 == 0 && N % 4 == 0 && aligned) {\n        hammer_gemm_v2_last_path = 1;\n";
    k += "        const long long blocks = static_cast<long long>((M + 127) / 128) * ((N + 127) / 128);\n";
    k += "        HAMMER_LAUNCH(" + name + "_vec, static_cast<unsigned>(blocks), 256, st, A, B, bias, C, M, N, K);\n    } else {\n";
    k += "        hammer_gemm_v2_last_path = 0;\n        hammer_gemm_t128x128_launch(A, B, bias, C, M, N, K, st);\n    }\n}\n";
    return k;
}

// ---------------------------------------------------------------------------------------------
// Chapter 42: ONE shape-aware tile, v2_t64x128. Everything of v2 is kept (128-bit loads, padded transposed A tile, conflict-free
// 4-wide shared-memory reads, register prefetch plus double buffer, ONE barrier per K tile, the same fused epilogue); only the
// tile changes, from 128x128 to 64x128 (BM = 64, BN = 128, BK = 8). Each of the 256 threads now owns a 4x8 accumulator (rows
// ty*4..ty*4+3, columns tx*4..+3 and 64+tx*4..+3) instead of 8x8, so the block needs half the A tile: only threads 0..127 load A.
// The reason for the tile is arithmetic, not a measurement: at 1024^3 a 128x128 tile launches 64 blocks on a 132-SM GPU and a 64x128
// tile launches 128. The price is a smaller register tile (32 FFMAs per 12 shared-memory operands per K step instead of 64 per 16).
// Same dispatch rule as v2: K % 4 == 0, N % 4 == 0 and 16-byte aligned operands, otherwise the original scalar t128x128 kernel.
// ---------------------------------------------------------------------------------------------
static std::string gemmKernelV2T64(const std::vector<std::string>& epi, const std::string& fin) {
    const std::string name = "hammer_gemm_v2_t64x128";
    std::string k;
    k += "// config v2_t64x128 (Chapter 42): tile 64x128x8, 4x8 per thread, 256 threads/block, only threads 0..127 load A, 128-bit loads, register prefetch + double buffer\n";
    k += "__global__ void __launch_bounds__(256, 2) " + name + "_vec(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias, float* __restrict__ C, int M, int N, int K) {\n";
    k += "    constexpr int BM = 64, BN = 128, BK = 8, PAD = 4;\n";
    k += "    __shared__ __align__(16) float As[2][BK][BM + PAD];\n    __shared__ __align__(16) float Bs[2][BK][BN];\n";
    k += "    const int tilesN = (N + BN - 1) / BN;\n";
    k += "    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM, colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;\n";
    k += "    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;\n";
    k += "    const bool aLd = tid < 128;                               // the A tile is 64 rows x 2 float4 = 128 loads\n";
    k += "    const int aRow = (tid >> 1) & 63, aK = (tid & 1) * 4;\n";
    k += "    const int bRow = tid >> 5, bCol = (tid & 31) * 4;       // B tile: 8 rows x 32 float4\n";
    k += "    const bool aRowOk = rowBase + aRow < M, bColOk = colBase + bCol < N;\n";
    k += "    const float* aPtr = A + static_cast<size_t>(aRowOk ? rowBase + aRow : 0) * K + aK;\n";
    k += "    const float* bPtr = B + static_cast<size_t>(bRow) * N + (bColOk ? colBase + bCol : 0);\n";
    k += "    float acc[4][8];\n#pragma unroll\n    for (int i = 0; i < 4; ++i)\n#pragma unroll\n        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n";
    k += "    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n";
    k += "    float4 ra = (aLd && aRowOk && aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "    float4 rb = (bColOk && bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n";
    k += "    if (aLd) { As[0][aK + 0][aRow] = ra.x; As[0][aK + 1][aRow] = ra.y; As[0][aK + 2][aRow] = ra.z; As[0][aK + 3][aRow] = ra.w; }\n";
    k += "    *reinterpret_cast<float4*>(&Bs[0][bRow][bCol]) = rb;\n    __syncthreads();\n";
    k += "    const int tiles = (K + BK - 1) / BK;\n    int cur = 0;\n";
    k += "    for (int t = 0; t < tiles; ++t) {\n";
    k += "        const bool more = t + 1 < tiles;\n";
    k += "        if (more) {\n            const int k0 = (t + 1) * BK;\n";
    k += "            aPtr += BK; bPtr += static_cast<size_t>(BK) * N;   // advance the two operand pointers one K tile (no per-tile index arithmetic)\n";
    k += "            ra = (aLd && aRowOk && k0 + aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "            rb = (bColOk && k0 + bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n        }\n";
    k += "#pragma unroll\n        for (int kk = 0; kk < BK; ++kk) {\n";
    k += "            const float4 a0 = *reinterpret_cast<const float4*>(&As[cur][kk][ty * 4]);\n";
    k += "            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][kk][tx * 4]);\n";
    k += "            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][kk][64 + tx * 4]);\n";
    k += "            const float af[4] = {a0.x, a0.y, a0.z, a0.w};\n";
    k += "            const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n";
    k += "#pragma unroll\n            for (int i = 0; i < 4; ++i)\n#pragma unroll\n                for (int j = 0; j < 8; ++j) acc[i][j] += af[i] * bf[j];\n        }\n";
    k += "        if (more) {\n            const int nx = cur ^ 1;\n";
    k += "            if (aLd) { As[nx][aK + 0][aRow] = ra.x; As[nx][aK + 1][aRow] = ra.y; As[nx][aK + 2][aRow] = ra.z; As[nx][aK + 3][aRow] = ra.w; }\n";
    k += "            *reinterpret_cast<float4*>(&Bs[nx][bRow][bCol]) = rb;\n            __syncthreads();\n            cur = nx;\n        }\n    }\n";
    k += "    // ---- fused epilogue, generated from the FusedElementwise node, once per lane of each 128-bit store ----\n";
    k += "#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n";
    k += "        const int gr = rowBase + ty * 4 + i;\n        if (gr >= M) continue;\n";
    k += "#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n";
    k += "            const int gc = colBase + h * 64 + tx * 4;\n            if (gc >= N) continue;   // N % 4 == 0: the whole float4 is in range\n";
    k += "            const float4 bv = *reinterpret_cast<const float4*>(bias + gc);\n            float4 o;\n";
    const char* lanes[4] = {"x", "y", "z", "w"};
    for (int l = 0; l < 4; ++l) {
        k += "            {\n";
        for (const std::string& line : epi) {
            std::string t = std::regex_replace(line, std::regex("\\baccv\\b"), "acc[i][h * 4 + " + std::to_string(l) + "]");
            t = std::regex_replace(t, std::regex("bias\\[gc\\]"), std::string("bv.") + lanes[l]);
            t = std::regex_replace(t, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
            k += "                " + t + "\n";
        }
        std::string f = std::regex_replace(fin, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
        k += std::string("                o.") + lanes[l] + " = " + f + ";\n            }\n";
    }
    k += "            *reinterpret_cast<float4*>(C + static_cast<size_t>(gr) * N + gc) = o;\n        }\n    }\n}\n";
    k += "// Which kernel the last v2_t64x128 launch used (1 = the 64x128 128-bit kernel, 0 = the original scalar t128x128 kernel).\n";
    k += "static int hammer_gemm_v2t64_last_path = -1;\n";
    k += "inline void " + name + "_launch(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n";
    k += "    const bool aligned = ((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(B) | reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(C)) & 15u) == 0;\n    if (K % 4 == 0 && N % 4 == 0 && aligned) {\n        hammer_gemm_v2t64_last_path = 1;\n";
    k += "        const long long blocks = static_cast<long long>((M + 63) / 64) * ((N + 127) / 128);\n";
    k += "        HAMMER_LAUNCH(" + name + "_vec, static_cast<unsigned>(blocks), 256, st, A, B, bias, C, M, N, K);\n    } else {\n";
    k += "        hammer_gemm_v2t64_last_path = 0;\n        hammer_gemm_t128x128_launch(A, B, bias, C, M, N, K, st);\n    }\n}\n";
    return k;
}

int main(int argc, char** argv) {
    std::string outDir = "generated";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    mkdir(outDir.c_str(), 0755);
    std::string fin, report;
    std::vector<std::string> epi = epilogueFromFusedGraph(fin, report);
    std::printf("=== Chapter 39: GEMM + fused epilogue ===\nepilogue fusion: %s\n", report.c_str());
    for (const std::string& l : epi) std::printf("  %s\n", l.c_str());
    std::printf("  C[...] = %s\n\n", fin.c_str());

    std::vector<GemmConfig> cfgs = {
        {"t128x128", 128, 128, 8, 8, 8},   // 256 threads, 64 accumulators per thread
        {"t64x64",    64,  64, 8, 4, 4},   // 256 threads, 16 accumulators per thread
        {"t128x64",  128,  64, 8, 8, 4},   // 256 threads, 32 accumulators per thread
    };
    std::string src = "// GENERATED by 114_hammer_gemm_codegen.cc -- fused GEMM + epilogue kernels\n#pragma once\n#include <cstdint>\n";
    src += "#ifndef HAMMER_LAUNCH\n#define HAMMER_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)\n#endif\n\n";
    for (const GemmConfig& c : cfgs) src += gemmKernel(c, epi, fin) + "\n";
    src += gemmKernelV2(epi, fin) + "\n";
    src += gemmKernelV2T64(epi, fin) + "\n";
    src += "struct HammerGemmConfig { const char* name; void (*launch)(const float*, const float*, const float*, float*, int, int, int, cudaStream_t); int bm, bn, bk, tm, tn; };\n";
    src += "static const HammerGemmConfig hammer_gemm_configs[] = {\n";
    for (const GemmConfig& c : cfgs)
        src += "    {\"" + c.name + "\", hammer_gemm_" + c.name + "_launch, " + std::to_string(c.BM) + ", " + std::to_string(c.BN) + ", " +
               std::to_string(c.BK) + ", " + std::to_string(c.TM) + ", " + std::to_string(c.TN) + "},\n";
    src += "    {\"v2_t128x128\", hammer_gemm_v2_t128x128_launch, 128, 128, 8, 8, 8},\n";
    src += "    {\"v2_t64x128\", hammer_gemm_v2_t64x128_launch, 64, 128, 8, 4, 8},\n";
    src += "};\nstatic const int hammer_gemm_num_configs = " + std::to_string(cfgs.size() + 2) + ";\n";
    std::ofstream(outDir + "/hammer_gemm_generated.cuh") << src;
    std::printf("wrote %s/hammer_gemm_generated.cuh (%zu configurations)\n", outDir.c_str(), cfgs.size() + 2);
    return 0;
}
```
<!-- listing:114_hammer_gemm_codegen.cc:end -->

<!-- listing:115_gemm_shim_test.cc:begin -->
```cpp
// Chapter 39: correctness before speed for the generated GEMM kernels, on the CPU.
// 115_gemm_shim_test.cc
//
// Runs every generated GEMM configuration through cuda_shim.hpp at sizes that are NOT multiples of
// the tile (so every boundary branch executes) and compares C = relu(A*B + bias) with a
// double-precision host computation of every element.
//
// Build: ./hammer_gemm_codegen --out generated
//        g++ -std=c++17 -O2 -pthread -I. -Igenerated 115_gemm_shim_test.cc -o gemm_shim_test
#include "cuda_shim.hpp"
#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"
#include <limits>
#include <algorithm>
#include <cmath>

// Every operand lives inside a block of NaN "canary" floats. A kernel that reads past the end of A, B or bias pulls a NaN into
// the arithmetic (NaN * 0 is NaN, so the zero-fill that hides a missing guard in one operand cannot hide it in both), and a kernel that
// writes past the end of C overwrites a canary. Both are failures.
static int kCanary = 64;
static std::vector<float> withCanaries(const std::vector<float>& v) {
    std::vector<float> o(v.size() + 2 * kCanary, std::numeric_limits<float>::quiet_NaN());
    std::copy(v.begin(), v.end(), o.begin() + kCanary);
    return o;
}
static bool canariesIntact(const std::vector<float>& o) {
    for (int i = 0; i < kCanary; ++i)
        if (!std::isnan(o[static_cast<size_t>(i)]) || !std::isnan(o[o.size() - 1 - static_cast<size_t>(i)])) return false;
    return true;
}

int main() {
    // Ragged in every way, and the multiples-of-four shapes the 128-bit v2 kernel is selected for (including ragged M, one-row and
    // one-K-tile cases, and a tile boundary exactly on the matrix edge).
    struct Shape3 { int M, N, K; } shapes[] = {{100, 70, 50}, {129, 65, 33}, {64, 64, 64},
        {128, 128, 8}, {256, 384, 64}, {132, 260, 36}, {100, 72, 52}, {4, 4, 4}, {129, 132, 12}, {1, 4, 4}, {300, 132, 100},
        // Chapter 42 (the 64x128 tile): a block row exactly on the matrix edge, one row past it, a single K tile, and a column tile that is half empty
        {64, 128, 8}, {65, 128, 8}, {63, 132, 12}, {192, 128, 64}, {130, 260, 36}};
    int runs = 0, failed = 0;
    std::printf("=== Chapter 39 and 41: GEMM CPU-shim correctness run ===\n\n");
    for (int misaligned = 0; misaligned < 2; ++misaligned) {
    kCanary = 64 + misaligned;  // shift every base by one float to exercise scalar dispatch
    for (const Shape3& s : shapes) {
        std::vector<float> A0 = benchVector(static_cast<long long>(s.M) * s.K, 11), B0 = benchVector(static_cast<long long>(s.K) * s.N, 12), bias0 = benchVector(s.N, 13);
        std::vector<float> A = withCanaries(A0), B = withCanaries(B0), bias = withCanaries(bias0);
        std::vector<double> ref(static_cast<size_t>(s.M) * s.N);
        for (int i = 0; i < s.M; ++i)
            for (int j = 0; j < s.N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < s.K; ++k) acc += static_cast<double>(A0[static_cast<size_t>(i) * s.K + k]) * B0[static_cast<size_t>(k) * s.N + j];
                acc += bias0[j];
                ref[static_cast<size_t>(i) * s.N + j] = acc > 0.0 ? acc : 0.0;
            }
        for (int ci = 0; ci < hammer_gemm_num_configs; ++ci) {
            const HammerGemmConfig& c = hammer_gemm_configs[ci];
            std::vector<float> C(ref.size() + 2 * kCanary, std::numeric_limits<float>::quiet_NaN());
            for (size_t q = 0; q < ref.size(); ++q) C[kCanary + q] = -777.0f;   // sentinel: any unwritten element fails the check
            c.launch(A.data() + kCanary, B.data() + kCanary, bias.data() + kCanary, C.data() + kCanary, s.M, s.N, s.K, nullptr);
            std::vector<float> out(C.begin() + kCanary, C.end() - kCanary);
            CheckResult r = checkOutput(out, ref);
            const bool intact = canariesIntact(C) && canariesIntact(A) && canariesIntact(B) && canariesIntact(bias);
            const char* path = std::string(c.name) == "v2_t128x128" ? (hammer_gemm_v2_last_path == 1 ? " [128-bit kernel]" : " [scalar fallback]")
                             : std::string(c.name) == "v2_t64x128" ? (hammer_gemm_v2t64_last_path == 1 ? " [64x128 128-bit kernel]" : " [scalar fallback]") : "";
            std::printf("M=%-4d N=%-4d K=%-4d  %-12s worst-rel-error %.3e  %s%s%s\n", s.M, s.N, s.K, c.name, r.worstRel,
                        (r.ok && intact) ? "PASS" : "FAIL", intact ? "" : " (a canary was overwritten)", path);
            ++runs; if (!(r.ok && intact)) ++failed;
        }
    }
    }
    std::printf("\n%d runs, %d failed\n", runs, failed);
    return failed ? 1 : 0;
}
```
<!-- listing:115_gemm_shim_test.cc:end -->

<!-- listing:113_bench_gemm.cu:begin -->
```cuda
// Chapter 39: GEMM + bias + ReLU -- CUDA Hammer's generated kernels against cuBLAS, cuBLASLt and CUTLASS.
// 113_bench_gemm.cu
//
// Problem: C[M,N] = relu(A[M,K] * B[K,N] + bias[N]), row-major FP32 storage, M = N = K.
//
// Systems timed (every one produces C, bias and ReLU included, and every one is checked):
//   hammer_<cfg>        CUDA Hammer's generated tiled SGEMM with the fused epilogue (FP32, CUDA cores)
//   cublas_sgemm        cublasSgemm (FP32, CUDA cores) + a separate bias/ReLU kernel
//   cublas_tf32         cublasGemmEx FAST_TF32 (tensor cores, 10-bit mantissa inputs) + separate epilogue
//   cublaslt_fp32       cublasLt with CUBLASLT_EPILOGUE_RELU_BIAS, FP32 compute
//   cublaslt_tf32       the same with FAST_TF32
//   cutlass_simt_fp32   CUTLASS 2.x SIMT GEMM, LinearCombinationRelu epilogue, bias read through a stride-0 C   (-DHAMMER_WITH_CUTLASS)
//   cutlass_tf32        CUTLASS 2.x tensor-op GEMM, TF32, same epilogue                                       (-DHAMMER_WITH_CUTLASS)
//
// FP32 systems are compared against each other and the TF32 ones are listed separately: TF32 rounds
// the inputs to 10 mantissa bits, so it is a different numerical contract, not a faster
// implementation of the same one. Correctness is checked on 512 sampled output elements against a
// double-precision dot product of the full K length; a system that fails is not timed.
//
// Build: ./hammer_gemm_codegen --out generated
//        nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated -DHAMMER_WITH_CUTLASS -I$CUTLASS/include \
//             113_bench_gemm.cu -lcublas -lcublasLt -o bench_gemm
//        (omit -DHAMMER_WITH_CUTLASS and the -I to build without CUTLASS)
// Run:   ./bench_gemm --json results_gemm.json [--sizes 1024,2048,4096 | --shapes 1024x1024x1024,1x14336x4096] [--reps 20]
//        --shapes (Chapter 42) takes MxNxK triples and replaces --sizes; the correctness probe and the timing loop are unchanged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include "bench_common.hpp"
#include "hammer_gemm_generated.cuh"

#ifdef HAMMER_WITH_CUTLASS
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/numeric_types.h"
#endif

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(3); } } while (0)

typedef std::function<bool(const float*, const float*, const float*, float*, int, int, int, cudaStream_t)> GemmFn;
struct System { std::string name, family, precision; double tol; GemmFn run; std::string unavailable; };

// Separate epilogue used by the cuBLAS baselines: C = relu(C + bias[col]). One block per row, 32-bit column index:
// no 64-bit remainder per element, so the unfused epilogue is bandwidth-bound and not an ALU-bound strawman.
__global__ void bias_relu_kernel(float* __restrict__ C, const float* __restrict__ bias, int N) {
    float* row = C + static_cast<size_t>(blockIdx.x) * N;
    for (int c = threadIdx.x; c < N; c += blockDim.x) row[c] = fmaxf(0.0f, row[c] + bias[c]);
}
static void launchEpilogue(float* C, const float* bias, int M, int N, cudaStream_t st) {
    bias_relu_kernel<<<static_cast<unsigned>(M), 256, 0, st>>>(C, bias, N);
}

// Reads a buffer twice the L2 size (evicts without dirtying L2) and then occupies the GPU for 300 us so the host
// finishes enqueueing the timed call while the GPU is busy; see 111_bench_cuda.cu for the reasoning.
__global__ void flush_read_kernel(const float4* p, long long n4, float* sink) {
    float acc = 0.0f;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) { float4 v = p[i]; acc += v.x + v.y + v.z + v.w; }
    if (acc == 1.2345678e30f) *sink = acc;
}
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

// ---- cuBLAS ---------------------------------------------------------------------------------
static System makeCublas(cublasHandle_t h, bool tf32) {
    System s;
    s.name = tf32 ? "cublas_tf32+epilogue" : "cublas_sgemm+epilogue"; s.family = "cublas"; s.precision = tf32 ? "tf32" : "fp32"; s.tol = tf32 ? 1e-2 : 1e-4;
    s.run = [h, tf32](const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
        // Row-major C = A*B is column-major C^T = B^T * A^T: swap the operands and the M/N roles.
        cublasStatus_t r = tf32
            ? cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
                           CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT)
            : cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
        if (r != CUBLAS_STATUS_SUCCESS) return false;
        launchEpilogue(C, bias, M, N, st);
        return true;
    };
    return s;
}

// ---- cuBLASLt with a fused RELU_BIAS epilogue -------------------------------------------------
struct LtState {
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulHeuristicResult_t heur;
    void* workspace = nullptr;
    size_t wsBytes = 32u << 20;
    int M = 0, N = 0, K = 0;
    bool ok = false;
    const float* biasPtr = nullptr;
};
static System makeCublasLt(bool tf32, std::shared_ptr<LtState> st_) {
    System s;
    s.name = tf32 ? "cublaslt_tf32(fused)" : "cublaslt_fp32(fused)"; s.family = "cublaslt"; s.precision = tf32 ? "tf32" : "fp32"; s.tol = tf32 ? 1e-2 : 1e-4;
    s.run = [tf32, st_](const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {
        LtState& L = *st_;
        if (!L.ok || L.M != M || L.N != N || L.K != K || L.biasPtr != bias) {
            // (re)build descriptors for this problem
            if (!L.lt && cublasLtCreate(&L.lt) != CUBLAS_STATUS_SUCCESS) return false;
            if (L.op) cublasLtMatmulDescDestroy(L.op);
            if (L.la) cublasLtMatrixLayoutDestroy(L.la);
            if (L.lb) cublasLtMatrixLayoutDestroy(L.lb);
            if (L.lc) cublasLtMatrixLayoutDestroy(L.lc);
            if (!L.workspace && cudaMalloc(&L.workspace, L.wsBytes) != cudaSuccess) return false;
            if (cublasLtMatmulDescCreate(&L.op, tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
            cublasOperation_t nt = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_TRANSA, &nt, sizeof(nt));
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_TRANSB, &nt, sizeof(nt));
            cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_RELU_BIAS;
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
            cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
            // column-major view: C^T[N x M] = B^T[N x K] * A^T[K x M]
            cublasLtMatrixLayoutCreate(&L.la, CUDA_R_32F, N, K, N);
            cublasLtMatrixLayoutCreate(&L.lb, CUDA_R_32F, K, M, K);
            cublasLtMatrixLayoutCreate(&L.lc, CUDA_R_32F, N, M, N);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &L.wsBytes, sizeof(L.wsBytes));
            int found = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(L.lt, L.op, L.la, L.lb, L.lc, L.lc, pref, 1, &L.heur, &found);
            cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || found < 1) return false;
            L.M = M; L.N = N; L.K = K; L.biasPtr = bias; L.ok = true;
        }
        const float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(L.lt, L.op, &alpha, B, L.la, A, L.lb, &beta, C, L.lc, C, L.lc, &L.heur.algo, L.workspace, L.wsBytes, st) == CUBLAS_STATUS_SUCCESS;
    };
    return s;
}

#ifdef HAMMER_WITH_CUTLASS
// ---- CUTLASS 2.x ------------------------------------------------------------------------------
// The bias is delivered through the epilogue's C operand with leading dimension 0, so every row of
// the "source" matrix is the same bias vector: D = relu(1.0 * acc + 1.0 * bias[col]).
using CutlassReluScalar = cutlass::epilogue::thread::LinearCombinationRelu<float, 1, float, float>;   // SIMT epilogues must operate on scalars
using CutlassRelu = cutlass::epilogue::thread::LinearCombinationRelu<float, 128 / cutlass::sizeof_bits<float>::value, float, float>;
using CutlassSimt = cutlass::gemm::device::Gemm<float, cutlass::layout::RowMajor, float, cutlass::layout::RowMajor, float, cutlass::layout::RowMajor,
                                                float, cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
                                                cutlass::gemm::GemmShape<128, 128, 8>, cutlass::gemm::GemmShape<32, 64, 8>, cutlass::gemm::GemmShape<1, 1, 1>,
                                                CutlassReluScalar, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;
using CutlassTf32 = cutlass::gemm::device::Gemm<cutlass::tfloat32_t, cutlass::layout::RowMajor, cutlass::tfloat32_t, cutlass::layout::RowMajor,
                                                float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                                cutlass::gemm::GemmShape<128, 128, 16>, cutlass::gemm::GemmShape<64, 64, 16>, cutlass::gemm::GemmShape<16, 8, 8>,
                                                CutlassRelu, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

template <class G, class EA>
static System makeCutlass(const char* name, const char* precision, double tol) {
    System s; s.name = name; s.family = "cutlass"; s.precision = precision; s.tol = tol;
    s.run = [](const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {
        typename G::Arguments args({M, N, K}, {reinterpret_cast<const EA*>(A), K}, {reinterpret_cast<const EA*>(B), N},
                                   {bias, 0}, {C, N}, {1.0f, 1.0f});
        G gemm;
        if (gemm.can_implement(args) != cutlass::Status::kSuccess) return false;
        if (gemm.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return false;
        return gemm(st) == cutlass::Status::kSuccess;
    };
    return s;
}
#endif

static std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else o += c; }
    return o;
}

int main(int argc, char** argv) {
    struct ShapeMNK { int M, N, K; };
    std::vector<ShapeMNK> shapes = {{1024, 1024, 1024}, {2048, 2048, 2048}, {4096, 4096, 4096}};
    int reps = 20, warm = 3;
    std::string jsonPath = "results_gemm.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--sizes") { shapes.clear(); std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) { const int v = std::stoi(t); shapes.push_back({v, v, v}); } }
        else if (a == "--shapes") {
            shapes.clear(); std::stringstream ss(next()); std::string t;
            while (std::getline(ss, t, ',')) {
                int m = 0, n = 0, k = 0; char x1 = 0, x2 = 0; std::stringstream ts(t);
                if (!(ts >> m >> x1 >> n >> x2 >> k) || x1 != 'x' || x2 != 'x' || m <= 0 || n <= 0 || k <= 0 || !ts.eof()) { std::fprintf(stderr, "bad shape '%s' (expected MxNxK)\n", t.c_str()); return 2; }
                shapes.push_back({m, n, k});
            }
            if (shapes.empty()) { std::fprintf(stderr, "--shapes needs at least one MxNxK\n"); return 2; }
        }
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warm = std::stoi(next());
        else if (a == "--json") jsonPath = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    int dev = 0, rt = 0, drv = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaRuntimeGetVersion(&rt)); CK(cudaDriverGetVersion(&drv));
    std::printf("device: %s  cc %d.%d  SMs %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cublasHandle_t h; if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); return 3; }
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);

    size_t flushBytes = std::max<size_t>(static_cast<size_t>(prop.l2CacheSize) * 2, 64u << 20);
    float* flushBuf = nullptr; float* flushSink = nullptr;
    CK(cudaMalloc(&flushBuf, flushBytes)); CK(cudaMalloc(&flushSink, sizeof(float))); CK(cudaMemset(flushBuf, 0, flushBytes));
    const int flushGrid = prop.multiProcessorCount * 8;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    std::ostringstream js;
    js << "{\n  \"schema\": 1,\n  \"kind\": \"gemm\",\n  \"device\": {\"name\": \"" << jsonEscape(prop.name) << "\", \"cc\": \"" << prop.major << "." << prop.minor
       << "\", \"sms\": " << prop.multiProcessorCount << ", \"runtime\": " << rt << ", \"driver\": " << drv << "},\n"
       << "  \"settings\": {\"reps\": " << reps << ", \"warmup\": " << warm << ", \"l2_flush\": true},\n  \"results\": [\n";
    auto checkpoint = [&]() {
        const std::string tmp = jsonPath + ".tmp";
        { std::ofstream out(tmp); out << js.str() << "\n  ]\n}\n"; out.flush();
          if (!out) { std::fprintf(stderr, "cannot checkpoint %s\n", tmp.c_str()); std::exit(3); } }
        if (std::rename(tmp.c_str(), jsonPath.c_str()) != 0) { std::perror("checkpoint rename"); std::exit(3); }
    };
    checkpoint();
    bool firstRow = true; int failures = 0, timed = 0;

    for (const ShapeMNK& shp : shapes) {
        const int M = shp.M, N = shp.N, K = shp.K;
        const std::string label = (M == N && N == K) ? std::to_string(M) : std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        std::vector<float> hA = benchVector(static_cast<long long>(M) * K, 21), hB = benchVector(static_cast<long long>(K) * N, 22), hBias = benchVector(N, 23);
        float *dA, *dB, *dBias, *dC;
        CK(cudaMalloc(&dA, hA.size() * 4)); CK(cudaMalloc(&dB, hB.size() * 4)); CK(cudaMalloc(&dBias, hBias.size() * 4)); CK(cudaMalloc(&dC, static_cast<size_t>(M) * N * 4));
        CK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBias, hBias.data(), hBias.size() * 4, cudaMemcpyHostToDevice));

        // 512 sampled output positions, reference computed in double over the full K.
        std::vector<long long> pos; std::vector<double> ref;
        uint64_t rs = 99;
        for (int s = 0; s < 512; ++s) {
            rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
            long long idx = static_cast<long long>(rs % (static_cast<uint64_t>(M) * N));
            int r = static_cast<int>(idx / N), c = static_cast<int>(idx % N);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(hA[static_cast<size_t>(r) * K + k]) * hB[static_cast<size_t>(k) * N + c];
            acc += hBias[c];
            pos.push_back(idx); ref.push_back(acc > 0.0 ? acc : 0.0);
        }

        std::vector<System> systems;
        for (int ci = 0; ci < hammer_gemm_num_configs; ++ci) {
            const HammerGemmConfig& c = hammer_gemm_configs[ci];
            System s; s.name = std::string("hammer_") + c.name; s.family = "hammer"; s.precision = "fp32"; s.tol = 1e-4;
            auto launch = c.launch;
            s.run = [launch](const float* A, const float* B, const float* bias, float* C, int m, int n, int k, cudaStream_t st) { launch(A, B, bias, C, m, n, k, st); return true; };
            systems.push_back(s);
        }
        systems.push_back(makeCublas(h, false));
        systems.push_back(makeCublas(h, true));
        systems.push_back(makeCublasLt(false, std::make_shared<LtState>()));
        systems.push_back(makeCublasLt(true, std::make_shared<LtState>()));
#ifdef HAMMER_WITH_CUTLASS
        systems.push_back(makeCutlass<CutlassSimt, float>("cutlass_simt_fp32(fused)", "fp32", 1e-4));
        systems.push_back(makeCutlass<CutlassTf32, cutlass::tfloat32_t>("cutlass_tf32(fused)", "tf32", 1e-2));
#endif
        for (System& s : systems) {
            CK(cudaMemset(dC, 0xFF, static_cast<size_t>(M) * N * 4));   // NaN pattern: an unwritten element fails the check
            bool launched = s.run(dA, dB, dBias, dC, M, N, K, nullptr);
            cudaError_t le = cudaGetLastError(), se = cudaDeviceSynchronize();
            bool correct = false; double worst = -1.0; std::string note;
            if (!launched) note = "library or kernel reported failure to run";
            else if (le != cudaSuccess || se != cudaSuccess) note = std::string("CUDA error: ") + cudaGetErrorString(le != cudaSuccess ? le : se);
            else {
                std::vector<float> got(static_cast<size_t>(M) * N);
                CK(cudaMemcpy(got.data(), dC, got.size() * 4, cudaMemcpyDeviceToHost));
                correct = true; worst = 0.0;
                for (size_t q = 0; q < pos.size(); ++q) {
                    float g = got[static_cast<size_t>(pos[q])];
                    if (!std::isfinite(g)) { worst = INFINITY; break; }   // an unwritten (0xFF = NaN) element must fail
                    double rel = std::fabs(static_cast<double>(g) - ref[q]) / (1.0 + std::fabs(ref[q]));
                    if (rel > worst) worst = rel;
                }
                if (!(worst <= s.tol)) { correct = false; note = "sampled outputs differ from host reference"; }
            }
            std::vector<double> ms;
            if (correct) {
                for (int i = 0; i < warm; ++i) s.run(dA, dB, dBias, dC, M, N, K, nullptr);
                CK(cudaDeviceSynchronize());
                for (int r = 0; r < reps; ++r) {
                    flush_read_kernel<<<flushGrid, 256>>>(reinterpret_cast<const float4*>(flushBuf), static_cast<long long>(flushBytes / 16), flushSink);
                    spin_kernel<<<1, 1>>>(300000ull);
                    CK(cudaEventRecord(e0, nullptr));
                    s.run(dA, dB, dBias, dC, M, N, K, nullptr);
                    CK(cudaEventRecord(e1, nullptr)); CK(cudaEventSynchronize(e1));
                    float t = 0; CK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
                }
                CK(cudaGetLastError());
                std::sort(ms.begin(), ms.end());
                ++timed;
            } else ++failures;
            const double flops = 2.0 * M * N * K;
            if (!firstRow) js << ",\n";
            firstRow = false;
            js << "    {\"system\": \"" << s.name << "\", \"family\": \"" << s.family << "\", \"precision\": \"" << s.precision << "\", \"m\": " << M << ", \"n\": " << N
               << ", \"k\": " << K << ", \"correct\": " << (correct ? "true" : "false") << ", \"worst_rel_error\": " << JNum{worst} << ", \"tolerance\": " << s.tol;
            if (correct) {
                double med = ms[ms.size() / 2];
                js << ", \"median_ms\": " << med << ", \"min_ms\": " << ms.front() << ", \"p10_ms\": " << ms[ms.size() / 10] << ", \"p90_ms\": " << ms[(ms.size() * 9) / 10]
                   << ", \"reps\": " << ms.size() << ", \"gflops\": " << flops / (med * 1e-3) / 1e9;
                std::printf("%-14s %-26s %-4s ok    median %9.4f ms  %9.1f GFLOP/s\n", label.c_str(), s.name.c_str(), s.precision.c_str(), med, flops / (med * 1e-3) / 1e9);
            } else {
                js << ", \"note\": \"" << jsonEscape(note) << "\"";
                std::printf("%-14s %-26s %-4s FAIL  %s\n", label.c_str(), s.name.c_str(), s.precision.c_str(), note.c_str());
            }
            js << "}";
            checkpoint();
        }
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dBias)); CK(cudaFree(dC));
    }
    js << "\n  ]\n}\n";
    std::ofstream(jsonPath) << js.str();
    std::printf("\n%d systems timed, %d failed; wrote %s\n", timed, failures, jsonPath.c_str());
    return failures ? 1 : 0;
}
```
<!-- listing:113_bench_gemm.cu:end -->

## Chapter Summary

CUDA Hammer's contribution to GEMM is the epilogue: the bias and ReLU are produced by the same fusion pass as everything else and spliced into the accumulator registers. The matmul is a fixed FP32 template with no tensor cores, no pipelining and no tuned layout, and the benchmark exists to put a measured number on how far that is from cuBLAS, cuBLASLt and CUTLASS. TF32 rows are a different numerical contract and are kept separate. The expected finding is a large gap; the harness reports whatever the GPU says.

## Self-Check Questions

1. Why does epilogue fusion not appear as a measured speed-up of Hammer's own kernel in this harness?
2. A TF32 library kernel is 8 times faster than Hammer's FP32 kernel. Why is "Hammer is 12.5 percent of cuBLAS" the wrong summary on its own?
3. At `M = N = K = 4096`, how many extra bytes does an unfused epilogue move relative to a fused one? Show the arithmetic.
4. Name two features missing from the generated SGEMM that cuBLAS and CUTLASS have, and say which part of the compiler (IR, fusion pass, schedule search, backend) would have to grow to supply each.

## Where We Go Next

Chapter 40 reads the results once they exist, and sets out, in advance, what each outcome would and would not support as a claim about the compiler.

## Worked Solutions

1. Because the harness has no unfused Hammer GEMM to compare with. The library-side pair (`cublas_sgemm` with a separate epilogue kernel against `cublaslt_fp32` with a fused one) measures what fusion is worth; Hammer's row only shows the cost of its matmul template.
2. Because TF32 is a different numerical contract (inputs rounded to ten mantissa bits). The like-for-like comparison is against the best FP32 system; the percentage against the best overall includes a precision change the user must opt into.
3. `2 * M * N * 4` bytes = `2 * 4096 * 4096 * 4` = 134,217,728 bytes: one extra read of `C` and one extra write of `C` that fusion removes (the first write of `C` is needed either way).
4. Software pipelining with asynchronous copies and double buffering: needs the *backend* to emit them and the *schedule search* to choose stage counts. Tensor-core instructions: need an IR node for matrix multiply (the *IR* and its lowering) and a layout system that feeds the instruction (the *backend*).
