# H100 capture-guard correction — November 29, 2026

This bounded rerun fixes the execution-protocol omission in [the first revised run](../h100-posthoc3-review2/README.md). The numerical criteria, timing thresholds, null-equivalence margin, positive-control intervals, repetitions and group counts are unchanged. It is not a retry to select better timings. The previous run, its conditional verdicts, clock failures and failed TF32 rows all remain preserved. The original pre-review A5 remains **UNDECIDED** under its original method.

## Source, system and procedure

- Executed commit: **82f6588be2c04a6950b620473d7d5e491bfa3037**, committed and pushed before this rerun. The changed guard forces the full A7 capture/replay phase whenever latency, host or incumbent timing is requested.
- One NVIDIA H100 SXM, 80 GB class, 132 SMs; Ubuntu 24.04.3 LTS; driver 595.112.07; CUDA Toolkit 12.8.93; `sm_90`, C++17, `-O3`. Full environment and compiler output: `evidence/system-info.log` and `evidence/setup-compile.log`.
- Timing: November 29, 2026, **09:21:10–09:24:03 UTC**, pinned to CPU 3; EAGER module loading; eight weight buffers; 32 MiB allowance; 200 repetitions and 600 host groups; three interleaved batches per shape. Clocks sampled at the registered 100-millisecond interval.
- The correctness/capture process and the timing process **both** recorded a full successful capture phase, before timing in the latter. A regression and publication guard now reject a timing record missing that phase, even if its checksum were updated.
- Memory checking and Nsight identity ran on this same source revision before timing. All compiler, correctness, memory, profiling, export, timing and evaluator exit markers are zero.

## Frozen evaluator output

| criterion | verdict | evidence |
|---|---|---|
| A1 | PASS | all served fixtures and the three registered shapes pass; rounding hypothesis (nearest-even store, FP32 partial sums): TESTED_PASS; 0 aligned fixtures refused |
| A2 | PASS | bitwise, whole-algorithm and kernel-sequence identity in 2 process(es); nsys kernel names: MANUAL |
| A3 | PASS | plans equal keys in every process; nothing created inside a capture |
| A4 | UNDECIDED | a batch's SM clock drifted by more than 5 percent |
| A5 | PASS | D1: PASS (upper bounds [0.06075763702392578, 0.058414459228515625, 0.06242942810058594]); D2: PASS (upper bounds [0.03785133361816406, 0.03720283508300781, 0.03615570068359375]) |
| A6 | UNDECIDED | P1 PASS, D1 UNDECIDED, D2 UNDECIDED; the incumbent's error is in the JSON (relu reference; elements that carry information are counted) |
| A7 | PASS | graph replay equals eager, nothing created under capture; two-stream workspace sharing NOT EXERCISED (the chosen algorithm needs no workspace) |
| A8 | PASS | no silent wrong outputs, no errors |

## Findings and limits

All 26 fixture/alignment cases passed, as did exact small-integer and random-data checks at P1, D1 and D2. Nearest-even is TESTED_PASS for these exercised kernels and data. This is tested evidence, not proof about every possible library algorithm or input. All cases were served, so GPU `UNSUPPORTED` behavior remains unexercised.

Hammer and the independent direct cuBLASLt call matched bit for bit, matched whole algorithm bytes and readable configuration records, and matched successful nonempty captured kernel sequences. The safe Nsight CSV independently matches all six labelled calls by kernel name, geometry and resource fields. Memory checking reported **zero errors**.

Both processes replayed the 200-call graph bitwise identically to eager, with no plan or workspace creation or capture refusal during capture. The two-stream output check passed. The selected D1 algorithm needs **zero workspace**, so workspace-race safety remains **NOT EXERCISED**.

A5 passes under the revised registered method, with valid null and interval-based positive controls in every decode batch. This is a small dispatcher overhead relative to the same cuBLASLt work, not a faster GEMM kernel. The older A5 result is not retroactively changed.

A4 is **UNDECIDED** because a batch exceeds the five-percent SM-clock drift limit. A6 is **UNDECIDED** overall: P1 passes, while D1/D2 have insufficient clock samples in their short incumbent windows. The original polling rule is retained. A future controlled-clock/longer-window experiment is needed; these data are not pooled with or substituted for the earlier run. The FP32 incumbent computes a ReLU projection, so its comparison also does not establish equivalence to the plain BF16 projection.

The independent 66-row GEMM run was not repeated here because this correction only changes the host capture-phase routing. Its **three failed TF32 rows** remain in the earlier revised record, alongside all passing Hammer rows. No tolerance or verifier was loosened.

## Representative captured output

```text
identity P1: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
identity D1: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
identity D2: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
capture: warm ok, captured calls ok, graph bitwise equal, nothing created yes, two streams bitwise equal (workspace 0 bytes, stream test NOT EXERCISED)
```

The full records identify the actual source and library versions. `checksums-public.json` covers all **62 capture files**. The publication verifier reproduces the table from the archived evaluator and checks full capture records in both processes; it does not merely trust `complete: true`.

## Retrieval and shutdown

Safe archive SHA256: `6d0169645227f6b795f690b6759725a7df4aa1439eb17eef1b5f339fedb5686e`. The archive and all 62 file hashes were verified locally before stopping RunPod. The pod is **EXITED** and compute billing has ended. Raw profiler containers again contained credential-pattern matches and were excluded from retrieval/publication; only hashes, counts and safe derived exports were retained.

Remaining GPU work: controlled-clock/longer-window A4/A6 testing; workspace-race testing with a workspace-using algorithm; the rematerialization help/tie/lose timing arms; and the controlled cold-L2 comparison. A scoped collector for inline projection performance tables is still open. The frozen Chapter 18 self-use defect is guarded in this generator, not repaired in that frozen implementation.
