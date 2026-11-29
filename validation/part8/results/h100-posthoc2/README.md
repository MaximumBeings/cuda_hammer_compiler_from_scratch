# Reverse-order traversal and SGEMM diagnostics — November 29, 2026

One RunPod H100 80GB HBM3 (132 SMs) ran three sequential full benchmark passes. Driver 595.112.07, CUDA compiler 12.8.93, PyTorch 2.8.0+cu128, Triton 3.4.0, cuTile 1.8.1 / tileiras 13.5.37, CUTLASS v4.3.2 at 5c149f52a436782210263fb2f19b354443a61c6a. The image and stopped status are in `pod-status.json`. All times fall on November 29 in UTC and US Eastern. The pod ran about twelve minutes and was stopped after the archive and all 182 captured file hashes were locally verified.

## Protocol and results

The supplied patch SHA256 is `060cb63c9fe6d3f8d9eafa7f815341e531d356185697c4a856cf5d98329881a3`, archived in `../../posthoc2-2026-11-29/fresh-review/supplied-posthoc2.patch`. The pre-run review and predictions remain in that original evidence folder and Chapter 41. There was no public preregistration commit before testing. The separate request Markdown was not found among the supplied Downloads files; the bundled review and chapter protocol guided execution.

From `/workspace/hammer/docs/part8/code`:

```bash
CUDA_VISIBLE_DEVICES=0 CUTLASS=/workspace/cutlass/include ARCH=sm_90 \
  OUT=/workspace/hammer/run1 bash run_part8_benchmarks.sh
# Repeated sequentially with OUT=/workspace/hammer/run2 and run3.
```

Each run: 144 CUDA rows (140 correct, four frozen v1 reduction failures), 140 correct Python rows, 30 correct GEMM rows. The top-level script exits 0 after collection; each `status.txt` truthfully records the CUDA harness exit 1. No failure was removed or relabelled as a pass. Defaults: four vector sizes 65536, 1048576, 16777216, 67108864; 100 timing repetitions; GEMM sizes 1024, 2048, 4096 with 20 repetitions.

- C8 passes all four decisive comparisons in each run.
- **C9 is UNDECIDED in all three runs.** At 2^26, reverse/forward is 0.99409, 0.99647, 0.99386: only 0.35–0.61% improvement. At 2^24 it is 0.99347, 0.99433, 0.99083. These gains do not establish the predicted cache benefit. The reverse hand control is slightly slower than forward at the decisive size in the main runs.
- The supplied prose already accepted gains below about 1.5% as UNDECIDED. Before the first GPU execution, the collector was corrected to enforce the minimum in both required checks. This is not a threshold selected after seeing timings. Synthetic tests cover the case of a sub-threshold positive gain with separated ranges.
- The unchanged SGEMM v2 reproduces the earlier result: roughly 83–85% of the tested cuBLASLt FP32 throughput at the larger sizes. No speculative new SGEMM optimization was adopted from an invalid diagnostic.
- Thirty unchanged decisive-size CUDA rows match the previous first final run (`h100-posthoc/run2`). Across the three new runs, the median new/old time ratio is 1.00304, 1.00259, 1.00240; individual ratios range about 0.998–1.023. `analysis.json` contains derived comparisons, not raw measurements.

`run1/tables_summary.md` is displayed because it is the first run, not the fastest. Derived tables and per-run JSON checksums were generated after retrieval. The raw `part8_tables.md`, JSON and logs are untouched. The original datasets `h100-sxm` and `h100-posthoc` remain unchanged.

## Separate diagnostics

All GPU diagnostics ran after the three full benchmark passes, sequentially. CPU-only compilation and package setup overlapped some benchmark time; the archived unchanged controls and spread show the practical repeatability, not a proof of absence of interference.

```bash
build/bench_cuda --workloads diamond \
  --sizes 4194304,8388608,16777216,33554432,67108864,134217728 \
  --reps 100 --json /workspace/hammer/diagnostics/diamond_sweep.json
compute-sanitizer --tool memcheck --error-exitcode 99 build/bench_cuda \
  --workloads diamond --sizes 65536 --reps 1 --warmup 0 \
  --json /workspace/hammer/diagnostics/memcheck.json
compute-sanitizer --tool memcheck --error-exitcode 99 \
  /workspace/hammer/diagnostics/reverse_device_probe
python3 119_gemm_ablation.py --gen generated \
  --out /workspace/hammer/diagnostics/ablation-final --arch sm_90 --compile-only
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --force-overwrite=true --output=/workspace/hammer/diagnostics/cublaslt \
  /workspace/hammer/diagnostics/cublaslt_trace --sizes 2048,4096 \
  --reps 2 --warmup 1 --json /workspace/hammer/diagnostics/cublaslt-profile.json
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv \
  --force-export=true /workspace/hammer/diagnostics/cublaslt.nsys-rep
```

### Sweep

The harness also runs its stream control even when diamond is selected. It produced 84 timed rows and two expected unavailable v1 rows (fixed-size v1 binaries were not generated at the extra sweep sizes). This JSON is **never** passed to the main collector. One sweep is exploratory: reverse/forward is 1.1257, 1.0034, 0.9614, 1.0084, 0.9950, 1.0025 over 2^22..2^27. The local 2^24 improvement does not repeat at the same magnitude in the three main runs. No cache mechanism or robust speedup is established.

### Memory and output checks

Both sanitizer invocations exited 0 with zero errors. The extra device probe passed 96 comparisons: eight aligned/ragged sizes, grid 1/7/132, two kernel families, two consecutive executions. It holds the small scalar constant to expose the elementwise term, checks every output against a float64 reference, compares forward/reverse output bits within each family, and checks NaN guards. It isolates output passes; it is not an additional reduction correctness claim. The full harness checks complete plans separately.

### Ablation: invalid on this toolchain

Both compile-only gates exited 1. The final script reports full/fma8/gload_l1 at 128 registers, but stack sizes 24/8/0 bytes and total static spill store+load bytes 48/16/0; SASS STL/LDL counts differ too. No ablation timings were run or used. Offline CUDA 12.0 captures remain preserved as separate compilation evidence, not a substitute for this failed CUDA 12.8 gate.

Preflight fixes preserve all resource fields in the parser, propagate failed SASS dumps and stop before timing on a gate failure. Three regression tests cover these cases. The driver uses a nanosecond global timer, rejects empty/invalid repetitions, requires finite outputs in its full-copy comparison, and reports diagnostic time ratios rather than misleading throughput for deliberately wrong copies. The interpretation was also narrowed: matching tracked counts cannot prove equal dependencies or scheduling, and diagnostic time differences are not rigorous cost bounds.

### Spill placement and cuBLASLt identity

`sgemm-v2.sass` and `spill-analysis.txt`: the backward K-loop branch is 0x30d0 -> 0x0a80. Three reload instructions at 0x2f60/0x2f70/0x2f80 occur inside the conditional prefetch path; the other two reloads are after the loop, and stores precede it. This refutes the possibility that all spills are outside the K loop. It does not quantify stall cost.

Nsight Systems 2025.6.3 successfully captured CUDA activity without hardware counters. The diagnostic source differs from the main GEMM harness only by filtering `System::name` to `cublaslt_fp32(fused)`; compile command was `nvcc -std=c++17 -O3 -arch=sm_90 -I. -Igenerated diagnostics/cublaslt_trace.cu -lcublas -lcublasLt -o diagnostics/cublaslt_trace` with absolute diagnostic paths in execution. It keeps the same `CUBLAS_COMPUTE_32F` call, inputs and heuristic selection. No NVTX ranges were added.

- 2048: internal `cutlass_80_simt_sgemm_256x128_8x4_nn_align1`, grid (128,1,1), block (256,1,1), 202 registers/thread, dynamic shared memory 0.049 MB as displayed by Nsight. It is a cuBLASLt-internal kernel, distinct from the harness's external CUTLASS row.
- 4096: `sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize256x128x8_stage3_warpsize4x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`, grid (16,32,1), block (256,1,1), 254 registers/thread, dynamic shared memory 0.068 MB as displayed by Nsight.

The raw report, SQLite export, CSV and filtered library SASS were captured. The two raw profiler containers (`cublaslt.nsys-rep` and `cublaslt.sqlite`) also captured a RunPod credential in process metadata. GitHub push protection rejected them; they were withheld from the published commit and retained privately, without editing the originals. Public CSV, SASS, source, logs and benchmark JSON remain unchanged. The original capture ledger binds all 182 downloaded files; `checksums-published.json` verifies the 180 publicly retained captures. No push-protection bypass was used. `cuobjdump` emits function-not-found warnings for other fatbins, but its output contains the requested function and 1280 FFMA instructions. Static counts cannot be directly compared as dynamic costs. No counter profile, register-bank conflict measurement or per-kernel clock equivalence is claimed. The previous `ncu` permission failure remains in the earlier dataset; `ncu` was not retried in this follow-up.

## Evidence scope

`checksums-captured.json` was generated remotely before retrieval and binds all 182 captured files. The compressed archive SHA256 was `a38393f50c67b264f645309ff5dff296d0460a70a9942fccf388e0a5e0a9a175`. Derived README, analysis, per-run tables/checksums and stopped-pod metadata are intentionally outside that capture ledger. `diagnostics/final-source-sha256.json` binds final top-level source files; they match the published Part 8 source byte for byte. The last update to the ablation Python file changed explanatory text only; its final compile gate was repeated and captured in `ablation-final.*`.

Telemetry begins at 05:29:41 UTC (partway through run 1), sampled at approximately five-second intervals through the timing diagnostics. It is not full-run-1 or per-kernel telemetry. Its sampled SM clock is not proof that two individual kernels ran at equal clocks. Raw diagnostic timings, including sanitizer/profile values, never replace benchmark rows.
