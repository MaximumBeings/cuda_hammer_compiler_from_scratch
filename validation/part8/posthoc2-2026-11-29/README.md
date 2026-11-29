# Post-hoc round 2: original CPU and compiler evidence

Produced on a machine without a GPU, CUDA 12.0 `nvcc` only. Nothing in these original captures is a benchmark result. The subsequent H100 execution is recorded separately in [`../results/h100-posthoc2/`](../results/h100-posthoc2/README.md); its CUDA 12.8 ablation gate failed. Original captures below remain unchanged.

- `codegen.txt` — generator output; includes "reverse-order plan differs from the remat plan only in its 2 loop headers: yes".
- `shim-test.txt` — 138 plan runs, 0 failed; the reverse-order plan is bitwise identical to the forward remat plan.
- `gemm-shim-test.txt` — 88 GEMM runs, 0 failed.
- `mutation-test.txt` — 41 mutations, 41 caught (37 earlier + 4 for the reverse-order plan and its hand twin).
- `collector-selftest.txt` — includes the C9 synthetic cases.
- `ablation-gate-cuda12.0-sm90.json`, `ablation-compile-...log` — the SGEMM ablation gate on CUDA 12.0 / sm_90: only the intended instruction class differs. The gate must be re-run on the 12.8 build.
- `nvcc-bench-cuda-sm90.txt` — `111_bench_cuda.cu` compiles for sm_90 with the new plans and hand twin.
- `opus-review-round3.md` — adversarial review of this plan; its recommendations (C9(b) as a constant-saving test, the ablation substitutions, the gate) are applied.
