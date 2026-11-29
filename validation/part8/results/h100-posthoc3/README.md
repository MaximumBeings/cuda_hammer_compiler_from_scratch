# Chapter 42 H100 execution — November 29, 2026

## Registration, system and scope

The CPU-stage plan was publicly committed and pushed as **83901396aef446ec0136597c9963bab1355ac5aa before the first GPU execution**. A1–A8, their tolerances, shapes and prediction bands were unchanged during execution. Subsequent harness corrections are documented in [`../FIXES-posthoc3.md`](../FIXES-posthoc3.md); failed and intermediate attempts remain under `evidence/attempt1` and `evidence/attempt2`.

One RunPod H100 80GB HBM3, 132 SMs, driver 595.112.07, CUDA compiler 12.8.93, cuBLASLt version 120804. Image: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. CPU: Intel Xeon Platinum 8480+, timing thread pinned to permitted core 3; recorded governor `schedutil`. Persistence mode was enabled; `CUDA_MODULE_LOADING=EAGER` was set. Nsight Systems 2025.6.3 and CUTLASS v4.3.2 were used. Full metadata is in `evidence/system.txt`, package/compile logs and `pod-status.json`. Execution occurred on November 29 in UTC and US Eastern.

The bounded BF16 projection uses W[N=14336,K=4096], x[M,K], y[M,N], with P1 M=2048, D1 M=1 and D2 M=16. BF16 operands/output, FP32 accumulation, beta=0, no epilogue. Both arms have a 32 MiB workspace allowance; actual algorithm workspace is recorded separately. Eight distinct weight buffers are rotated. These are warm caller-visible tests, not cache-flushed square GEMM timings or whole-model token latency.

**The pod is stopped.** All 137 safe captured files and the safe archive hash were verified locally before shutdown. Runtime reported about 813 seconds. No further compute is needed to read this record.

## A1–A8 outcomes

| criterion | result | evidence and limit |
|---|---|---|
| A1 numerical correctness | **MET** | All 26 fixture/alignment cases passed, including exact rounding ties, overflow/special values and two-byte-offset views. P1/D1/D2 passed sampled reference checks plus full first/last rows; all downloaded registered-shape output values were checked finite. The same gate passed under memcheck with zero errors. |
| A2 identical work | **MET** | Bitwise-equal outputs, equal algorithm records and graph signatures for every shape; independently captured NVTX/CUPTI kernel names and launch geometry also match. Actual timing-process algorithm records match the profiled records. |
| A3 cached plans | **MET for recorded calls** | Correctness/identity created 27 plans for 27 distinct keys; timing processes each created three plans for three keys, outside measured loops. Capture created no plans. Process exit codes and source checks enforce no repeated planning inside timing. |
| A4 prefill latency | **MET** | All three paired batches meet <=1.05: ratios 1.00012619, 0.99985667, 1.00009839. None triggers the <0.97 identity-audit condition. This gross-error gate does not establish zero host overhead. |
| A5 sub-microsecond decode dispatch | **UNDECIDED** | Every batch recovered both injected delays, but every independent-direct null interval excluded zero. The method is invalid under the registered rule; its small observed differences cannot establish the overhead claim. No controls were changed or batches pooled. |
| A6 constructed FP32 replacement comparison | **UNDECIDED overall; timing condition MET** | All nine paired comparisons have separated p10–p90 ranges and the FP32 route passes its ReLU-reference check. However, that route computes ReLU(y), while BF16 computes y. Only the error-check boolean/notes were captured, not a maximum numerical error magnitude. This is not an equivalent-projection speedup or a complete numerical-error report. |
| A7 graph/stream safety | **MET for D1 test** | A graph of 200 calls replays bitwise equal to eager, with zero plan creations; two concurrent streams using separate workspaces match serial outputs. This is not a claim about arbitrary graph lifetimes or all concurrent-host submission patterns. |
| A8 unsupported boundary on GPU | **Not exercised / UNDECIDED** | The real heuristic served every registered fixture/alignment case. No silent wrong outputs were observed, but there is no GPU unsupported case establishing refusal/fallback behavior. The CPU stub exercises both paths. |

`criteria-results.json` contains the verified per-batch inputs and decisions. [`report-tables.md`](report-tables.md) prints every batch, confidence interval and void-group count. `tools/verify_projection_execution.py` verifies capture hashes, identities and control-aware decisions; it is not a collector for embedding GPU numbers into Chapter 42. The chapter links here without publishing performance values inline.

### Caller-visible latency and host-control limits

The three P1 Hammer medians were 340.558960, 355.947998 and 356.108032 us, against direct 340.515991, 355.999023 and 356.072998 us. The ratios above are paired within batches. D1/D2 warm caller-visible ratios also stayed near one; these include execution and synchronization, so they do not isolate host dispatch.

The host-only Hammer-minus-direct differences were about 0.082–0.088 us, with upper confidence bounds below 0.1 us. **They are diagnostic observations, not validated overhead estimates**, because the null control was biased under the registered test. Null intervals were:

| shape | batch | null 95% interval, us | Hammer-comparison void groups |
|---|---:|---|---:|
| D1 | 0 | [-0.026023, -0.011244] | 4 |
| D1 | 1 | [-0.019470, -0.001867] | 4 |
| D1 | 2 | [-0.023617, -0.006837] | 5 |
| D2 | 0 | [-0.029720, -0.010281] | 3 |
| D2 | 1 | [-0.034280, -0.018149] | 2 |
| D2 | 2 | [-0.030039, -0.016577] | 7 |

All four comparisons' void counts are retained per batch in JSON and the derived tables. The cause of the null bias was not established. Host frequency policy, process state and call ordering are possible follow-up questions, not measured explanations. No threshold was relaxed to convert these data into a pass.

First-dispatch latencies are logged separately. They include plan/workspace creation and submission, exclude an explicit completion wait, and are not isolated plan-creation measurements. Per-phase latency changes must not be combined into a single pooled timing; use each phase's paired batches and the accompanying telemetry.

### Algorithms and kernels

Algorithm fields below are the recorded enum/ID values, not decoded stage counts:

| shape | ID | tile | stages enum | split-K | reduction | swizzle | custom | needed workspace bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 66 | 24 | 35 | 1 | 0 | 0 | 7 | 4 |
| D1 | 66 | 10 | 35 | 1 | 0 | 0 | 1 | 0 |
| D2 | 66 | 312 | 35 | 1 | 0 | 0 | 1 | 0 |

Both arms have these same records in correctness/identity, profiling and actual timing processes. Nsight recorded one kernel per arm/shape, grid (2,66,1), block (384,1,1), 168 registers/thread:

- P1: `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT`, dynamic shared memory 213188 bytes.
- D1: `nvjet_tst_64x8_64x16_2x1_v_bz_TNT`, dynamic shared memory 164308 bytes.
- D2: `nvjet_tst_64x16_64x16_2x1_v_bz_TNT`, dynamic shared memory 180692 bytes.

P1's captured graph also contains a non-kernel node. The intermediate harness called every graph node a kernel; the final harness reports one kernel and two total graph nodes, and compares memset extents/values. It compares driver function identity and full launch geometry in dependency order. See `evidence/identity-kernels.csv`, `identity-trace.csv`, `identity-kernel-check.json` and the source snapshots.

## Shape-aware FP32 tile

The registered 1024 ratio is **0.799129** (0.088096 / 0.110240 ms), inside the frozen [0.60,0.85] prediction band. That is about a 20.1% reduction in time in this run. It supports using a smaller tile for this shape; it does not isolate underfill as the sole mechanism.

| M x N x K | t64/t128 | interpretation |
|---|---:|---|
| 1024 x 1024 x 1024 | 0.799129 | smaller v2 tile wins |
| 2048 x 2048 x 2048 | 1.164415 | smaller tile slower |
| 4096 x 4096 x 4096 | 1.165732 | smaller tile slower |
| 2048 x 14336 x 4096 | 1.150300 | smaller tile slower on the FP32 projection stand-in |

Use shape-aware selection rather than replacing the old tile globally. The projection stand-in is FP32 with the harness's row-major B and fused bias+ReLU; it is not the native BF16 model call.

Native CUDA 12.8 reports t64 at 91 registers, no stack/spill, 12544 bytes shared memory; t128 at 128 registers, 24-byte stack, 24 spill-store bytes, 24 spill-load bytes, 16640 bytes shared memory. Compile logs/resource output are captured. Different resources accompany the shape change and are not a causal spill-cost measurement.

### Failures and exploratory scope

The main shape run timed 42 rows and retained two numerical failures on 2048x14336x4096: `cublas_tf32+epilogue` and `cublaslt_tf32(fused)`, both reporting worst relative error 0.0106607 against the unchanged 0.01 tolerance. They are not timed or ranked as correct. The raw `gemm.exit` is 1. No tolerance or input was changed.

The ragged memcheck run reported **zero memory errors**, while its application exit was 1 because CUTLASS TF32 declined 1001x1001x1001 and 1022x1030x1024. All Hammer rows passed. This distinguishes unsupported rows from memory errors. Instrumented values are excluded from performance comparisons.

Five exploratory shapes, stored in `../h100-posthoc3-exploratory/`, passed correctness. Their t64/t128 ratios were approximately 0.7772 at square 768, 0.9703 at square 1536, 1.1068 at 1024x2048x1024, 1.1137 at 2048x1024x1024 and 0.7822 at 1024x1024x4096. They were never fed to the registered collector. These single exploratory runs are not tuning acceptance criteria.

## Rematerialization and the frozen fusion defect

Help/tie/lose GPU timing arms remain **not implemented and not run**, as the supplied request explicitly stated. CPU decisions, traffic counts and legality checks were exercised. No profitability measurements are invented.

The repeated-materialized-operand defect (`y=t*t`) in the frozen Chapter 18 core remains open. That code and its byte-identity check were not changed. Stage 0 bypasses the IR; a later IR-integrated lowering must repair this defect in a versioned implementation and add the regression before claiming compiler correctness.

## Capture integrity and profiler safety

The original remote capture ledger binds 139 files. Two credential-bearing profiler containers were excluded. The public archive SHA256 is `a1fca9b8e1d5492faf198c52478d268f27f149c4e8601963e5e32f1aa566c5c5`; all 137 safe capture hashes were locally verified before shutdown. `publication-paths.json` explicitly moves the three exploratory files into their separate published directory without changing their bytes. `checksums-public.json` retains their original remote-relative names; the verifier applies only that documented mapping.

The profiler was launched with an allowlisted `env -i` environment. Nevertheless, raw container scans found credential patterns. Their origin was not established. Automatic approval review rejected transferring the raw archive. The profiler containers were **not retrieved or published** and were discarded with the ephemeral pod at shutdown. Their hashes and the scan counts remain; safe derived CSV exports preserve the kernel data. There was no push-protection bypass and no hand-editing of captured logs. All public capture files passed the credential-pattern scan.

The protocol freeze hash and initial source hashes remain captured. Attempt 1 preserves the runtime graph-query failure; attempt 2 preserves the first successful driver-query run. Final compiled `125` source is under `docs/part8/code/` with `evidence/source-sha256-final.json`; it matches the published source. The collector's post-hoc chapter label was corrected on the CPU and uploaded for the final source snapshot; derived GEMM tables were generated after retrieval. This does not change benchmark JSON.

## Commands and remaining work

The key commands, all from `/workspace/hammer/docs/part8/code` unless absolute:

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -I. -I/workspace/hammer/gen \
  125_bench_lt_projection.cu -lcublasLt -ldl -Xptxas -v -o /workspace/hammer/bench_lt
CUDA_MODULE_LOADING=EAGER /workspace/hammer/bench_lt --cpu 3 \
  --phases correctness,identity,capture --json /workspace/hammer/evidence/results_lt_a.json
compute-sanitizer --tool memcheck --error-exitcode 99 /workspace/hammer/bench_lt \
  --cpu 3 --phases correctness,identity,capture \
  --json /workspace/hammer/evidence/results_lt_a_memcheck.json
env -i PATH="$PATH" HOME=/tmp/nsysh LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  CUDA_MODULE_LOADING=EAGER HAMMER_PROFILE_RANGES=1 \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --force-overwrite=true --output=/workspace/hammer/private-profile/identity \
  /workspace/hammer/bench_lt --cpu 3 --phases identity \
  --json /workspace/hammer/evidence/results_lt_identity_profile.json
# Each timing phase ran in a separate process, with the unchanged default repetitions/groups:
CUDA_MODULE_LOADING=EAGER /workspace/hammer/bench_lt --cpu 3 --phases latency \
  --json /workspace/hammer/evidence/results_lt_latency.json
CUDA_MODULE_LOADING=EAGER /workspace/hammer/bench_lt --cpu 3 --phases host \
  --json /workspace/hammer/evidence/results_lt_host.json
CUDA_MODULE_LOADING=EAGER /workspace/hammer/bench_lt --cpu 3 --phases incumbent \
  --json /workspace/hammer/evidence/results_lt_incumbent.json
/workspace/hammer/bench_gemm --shapes 2048x14336x4096,1024x1024x1024,2048x2048x2048,4096x4096x4096 \
  --reps 20 --json /workspace/hammer/evidence/results_gemm.json
```

Telemetry at approximately 200 ms intervals spans the timed phases and subsequent checks. No hardware counters were collected. The cold-cache P1 view and torch BF16 context arm were not added. Remaining work: validate an overhead method whose null control passes; capture a comparable incumbent/error magnitude before claiming equivalent replacement; exercise an actual GPU unsupported boundary; implement the separate remat GPU arms; repair the frozen-core defect in a versioned implementation; and build a scoped projection collector before embedding GPU values in Chapter 42.
