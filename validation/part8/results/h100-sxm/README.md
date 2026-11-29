# H100 Part 8 execution record — November 28, 2026 (US Eastern)

These captures were made on RunPod pod `6md1eotwvqpt42`, one NVIDIA H100 80GB HBM3 (SXM, 132 SMs), driver 595.112.07. The CUDA compiler was 12.8.93; PyTorch was 2.8.0+cu128 and Triton 3.4.0. cuTile 1.8.1 used the optional tileiras toolkit packages (13.5.37). The CUDA version shown by nvidia-smi is the driver's supported version, not the compiler version. CUTLASS was checked out at v4.3.2, commit `5c149f52a436782210263fb2f19b354443a61c6a`; the tested kernels use the documented CUTLASS 2.x Sm80 interfaces.

## Commands and order

From `/workspace/hammer/docs/part8/code`, each full run used:

```bash
CUDA_VISIBLE_DEVICES=0 CUTLASS=/workspace/cutlass/include ARCH=sm_90 \
  OUT=/workspace/hammer/run2 bash run_part8_benchmarks.sh
# Repeated back to back with OUT=/workspace/hammer/run3 and /workspace/hammer/run4.
```

The unchanged defaults used sizes 65536, 1048576, 16777216, 67108864; 100 timing repetitions and 10 warmups for CUDA/Python; GEMM sizes 1024, 2048, 4096 with 20 repetitions. Untimed GPU probes also covered aligned/ragged sizes and forced repeated grid-stride iterations. Every Python diamond candidate passed an exactly cancelling diagnostic using the same callable at each tested shape.

Run start timestamps (UTC): run2 2026-11-29T02:05:00Z; run3 02:07:21Z; run4 02:09:43Z. These are November 28 evening in US Eastern time. Each directory retains its own environment capture, raw JSON, raw stdout and status file. GPU persistence mode was already on; MIG was disabled and the device was idle before testing. The telemetry files preserve sampled clocks, power and event masks; they are not a per-kernel profiler trace.

## Outcomes

Each corrected run has 124 CUDA rows (120 correct, four failed), 140 Python rows (all correct) and 27 GEMM rows (all correct). The four CUDA failures are Chapter 18 `fused_v1` diamond and sumchain at 2^24 and 2^26. Their failed rows have no timings. The v1 source is deliberately unchanged for this backend ablation; it is not silently repaired to erase the result. Every v2 and hand-written CUDA row passed. The CUDA harness exits 1 because it includes those failures; GEMM and Python exit 0. The enclosing run script records individual statuses and finishes collection even when a harness fails.

The derived collector outputs `tables_*.md` are regenerated from the captured JSON with the corrected collector. Original `part8_tables.md` captures are preserved unchanged, including their older C3 wording. The published interpretation uses `V1-FAILED` as an undecided speed comparison, not a win by default. All three corrected runs agree: C1/C4/C5 fail due to diamond; C2/C6 pass; C3 is undecided. C7 is descriptive (no speed pass threshold): generated SGEMM trails the tested libraries. The chapter tables show run2, selected by chronological order rather than by performance. Raw repeat tables remain available for comparison; no median-of-medians is substituted for captured values.

`run1` is a preliminary full execution, not one of the three reported repeats. It used an initial cancellation diagnostic whose floating-point rounding made some valid Python outputs fail. That diagnostic was replaced with alternating exactly representable inputs (a = 0, 2; b = -0.5), and run2–run4 passed it. The preliminary failures, smoke captures and setup logs are retained unchanged.

## Integrity and scope

`tested-source/` preserves the exact source files on the pod; `generated/` preserves generated headers. The benchmark generators, harnesses, Python runner, runtime, baseline kernels and run script match the published listing files byte for byte. The current collector and additional CPU mutations are later offline changes, and their differences are explicit. `metadata/final-source-sha256.json` binds the pod's source snapshot. The remote working tree was uploaded without `.git`, so its environment capture truthfully says `git: unknown`; source hashes provide its identity instead of an invented commit.

`checksums-captured.json` was generated on the pod. Its smoke paths begin `docs/part8/code/smoke/`; these files are archived under `smoke/` here. Per-run `checksums.json` files bind the copied raw/derived files locally. Hashes detect changes; they do not provide independent third-party authentication of the execution.

The pod was stopped after the archive was downloaded. `pod-status.json` records the confirmed EXITED state. All further documentation and verification work ran locally.

Limitations remain: fixed-order cross-process comparisons with different C++/Python input generators, a finite spin-delay assumption rather than a profiled enqueue bound, no persistent Triton reduction or extra compile modes, sampled GEMM correctness, no matched-algorithm GEMM fusion ablation, no autotuning/rematerialization pass and no additional GPU model in this dataset. No stronger production or portability claim follows from these runs.
