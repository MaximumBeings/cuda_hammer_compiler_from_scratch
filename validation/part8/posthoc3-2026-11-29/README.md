# Chapter 42 (BF16 stage 0): CPU-stage evidence

Produced on a machine without a GPU: CUDA 12.0 `nvcc` for compile checks only, g++ for everything that ran. **Nothing in this directory is a benchmark result, and nothing was executed on a GPU.** `125_bench_lt_projection.cu` has been compiled for `sm_90` and never run.

- `lt-self-test.txt` — `124_lt_self_test.cc`: BF16 facts worked out by hand, the row-major to column-major mapping, true alignment, the BF16 checker against one correct and eight deliberately wrong implementations (all eight rejected), the dispatcher driven through the executing CPU stub on every fixture, padded strides, plan-cache and workspace rules, a four-thread race, and the two-sided tolerance tests. Last line: `58 runs, 0 failed`.
- `codegen.txt` — generator output. Contains the rematerialization held-out checks (thirteen cases, including the boundary graphs help, tie and lose with the generator's own whole-plan traffic counts 7/5, 7/7, 8/9, forced-mode legality, and the **known defect** record for `y = t*t` in the Chapter 18 fusion pass) and the plan summaries.
- `gemm-codegen.txt` — GEMM generator output (five configurations, including `v2_t64x128`).
- `shim-test.txt` — every generated and hand-written plan on the CPU shim: `138 plan runs, 0 failed`.
- `gemm-shim-test.txt` — every GEMM configuration on the shim with NaN canaries, aligned and misaligned bases: `160 runs, 0 failed`.
- `mutation-test.txt` — the full mutation suite (the earlier 41 plus the Chapter 42 mutations). Mutations judged *equivalent* to the unmodified code were removed from the suite rather than counted; they are listed in Chapter 42, Sections 42.4 and 42.7.
- `collector-selftest.txt` — synthetic rows only; now includes a check that GEMM rows of different shapes are tabled under their own headings.
- `nvcc-compile.txt` — compile-only gates for `sm_90` with `-Xptxas -v`: `121_lt_gemm_cublaslt.cuh` (through `lt_compile_gate.cu`), `125_bench_lt_projection.cu`, `113_bench_gemm.cu` and the generated GEMM kernels (through `gemm_gate.cu`). ptxas resources of the new `v2_t64x128` kernel and of `v2_t128x128` under **CUDA 12.0**; the H100 session must re-report both under CUDA 12.8.
- `lt_compile_gate.cu`, `gemm_gate.cu` — the two one-line translation units used by the gates above.

The statements above describe the original supplied CPU-stage captures, which remain unchanged. Subsequent preflight corrections and H100 execution are recorded separately in [`../results/h100-posthoc3/`](../results/h100-posthoc3/README.md).
