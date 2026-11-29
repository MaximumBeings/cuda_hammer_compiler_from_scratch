# H100 projection experiment: revised protocol, November 29, 2026

This is a separate experiment, not a reclassification of `../h100-posthoc3`. The original A5 stays **UNDECIDED** under its original zero-containing-null rule. This run uses the revised null-equivalence margin and interval-based positive controls registered in **196e87e** before execution. A PASS here must not be presented as validation of the original method.

## System and source

- NVIDIA H100 SXM, 80 GB class, 132 SMs; Ubuntu 24.04.3 LTS; driver 595.112.07; CUDA Toolkit 12.8.93; cuBLASLt version is recorded in each JSON.
- Execution on November 29, 2026, ending at 09:08:18 UTC. The primary correctness and timing process used **b4200c0** with `sm_90`, C++17 and `-O3`; eight weight buffers, 32 MiB workspace allowance, EAGER module loading and CPU affinity to core 3. CPU governor: `schedutil`.
- Memory checking and the identity-only Nsight capture used **6646e71**. The subsequent b4200c0 change only increased JSON numerical serialization precision to preserve microsecond timestamps. Final correctness and timing reran after that change.
- `source/` is the final source snapshot; `gen/` holds generated kernels. `checksums-public.json` covers all 77 public capture files. `tools/verify_projection_review2.py` checks those hashes and reproduces the verdict table using the **archived** evaluator.

## Protocol deviation discovered after capture

The phase-b command reran identity but omitted the separate full capture/replay phase in that process. The frozen evaluator accepted the phase-a capture record and therefore did not detect that mismatch with the chapter's per-process protocol. The emitted table below is preserved verbatim, **but its timing verdicts do not establish full protocol compliance**. In particular, its A5 PASS is conditional evidence, not the final qualified conclusion. The harness is being corrected to force the full capture phase before any timing phase, followed by the [separate completed capture-guard rerun](../h100-posthoc3-capturefix/README.md). No threshold is changed and this run is not discarded.

## Frozen evaluator output

| criterion | verdict | evidence |
|---|---|---|
| A1 | PASS | all served fixtures and the three registered shapes pass; rounding hypothesis (nearest-even store, FP32 partial sums): TESTED_PASS; 0 aligned fixtures refused |
| A2 | PASS | bitwise, whole-algorithm and kernel-sequence identity in 2 process(es); nsys kernel names: MANUAL |
| A3 | PASS | plans equal keys in every process; nothing created inside a capture |
| A4 | UNDECIDED | a batch's SM clock drifted by more than 5 percent |
| A5 | PASS | D1: PASS (upper bounds [0.07338428497314453, 0.07629680633544922, 0.07440567016601562]); D2: PASS (upper bounds [0.06125831604003906, 0.06311702728271484, 0.07208442687988281]) |
| A6 | UNDECIDED | P1 PASS, D1 UNDECIDED, D2 UNDECIDED; the incumbent's error is in the JSON (relu reference; elements that carry information are counted) |
| A7 | PASS | graph replay equals eager, nothing created under capture; two-stream workspace sharing NOT EXERCISED (the chosen algorithm needs no workspace) |
| A8 | PASS | no silent wrong outputs, no errors |

## What the record establishes

All 26 fixture/alignment combinations were served and passed; the GPU `UNSUPPORTED` path was therefore not exercised (the CPU stub separately tests refusal policy); API errors, silent wrong outputs and failed fixtures were zero. Exact small-integer checks at P1, D1 and D2 passed through the registered plan keys, alongside the random-data checks. The nearest-even hypothesis is TESTED_PASS for these tests. The 682 ties separating half-away are **comparison counts**, not distinct element counts; sampled coordinates may repeat.

At all three shapes, Hammer matched the direct call bit for bit and matched the whole algorithm structure, graph kernel functions and geometry. The safe Nsight export independently matches kernel names and geometry for all six labelled calls. Memory checking reported zero errors. The two-stream output comparison and 200-call graph replay passed, with no allocations or plan creation during capture. The D1 algorithm needed **zero workspace**, so the workspace-race part is **not exercised**.

The preserved emitter reports A5 PASS under the revised method, conditional on the protocol deviation above: every decode batch's bootstrap upper bound is below the registered one-microsecond limit, and all revised controls pass. This establishes bounded dispatcher overhead for this run, not a faster GEMM than cuBLASLt.

A4 remains UNDECIDED: the first P1 latency window contains SM clock samples from 1470 to 1980 MHz, exceeding the frozen five-percent drift allowance. The other two windows do not rescue that criterion. A6 remains UNDECIDED overall: P1 has usable steady clocks, but D1 and D2 incumbent batches are too short to contain the required two samples at the prescribed 100-millisecond polling interval. Their windows have zero or one sample. A future controlled-clock/longer-batch experiment would be needed; no failed window was discarded and no threshold was relaxed. The incumbent still computes a ReLU projection, while the BF16 route computes the plain projection: this is a route/timing comparison, not numerical equivalence of those operators.

## FP32 tile rerun and preserved failures

The GEMM harness recorded **66 rows: 63 passed/timed, three failed and were not timed**. All Hammer rows passed. Under the unchanged TF32 tolerance, cuBLAS and cuBLASLt failed at 2048x14336x4096; CUTLASS TF32 failed at 16x14336x4096. The harness correctly exited 1 and those captured failures remain in the JSON and log.

The 64x128 tile again helps 1024 square and loses at the larger shapes, supporting shape-aware dispatch rather than replacing the larger tile everywhere. The raw per-shape data are in `evidence/results_gemm.json`; no unchecked performance numbers have been inserted into Chapter 42.

## Representative captured output

```text
identity P1: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
identity D1: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
identity D2: bitwise equal, algo equal, kernel sequence equal (1 vs 1 kernel nodes)
capture: warm ok, captured calls ok, graph bitwise equal, nothing created yes, two streams bitwise equal (workspace 0 bytes, stream test NOT EXERCISED)
```

The full logs remain exact. Initial setup stopped at an affinity diagnostic referring to an exited background parent; the first native compilation then caught a missing profiler object declaration. Both failed attempts are preserved; the declaration was restored before any GPU test. Numerical timestamp serialization was corrected before timing. The final binary compiled and its correctness and identity phases passed before any measured phase.

## Retrieval and remaining work

The safe archive SHA256 was `1dbac5fa885994bd634ce16e3843c14f088a32817f05c36ce2d4cc04240dc894`; it and all 77 capture hashes were verified locally before stopping RunPod. Raw `.nsys-rep` and `.sqlite` containers contained credential-pattern matches despite the scrubbed launch environment. They were **not retrieved or published**; only their hashes/scanning counts and safe derived exports were retained. The pod was stopped (EXITED, compute billing ended).

Still open: controlled-clock/longer-window A4/A6 testing; workspace-race testing with an algorithm requiring workspace; the GPU help/tie/lose rematerialization arms; a controlled cold-L2 view; and a scoped inline projection-results display collector. The Chapter 18 self-use defect is mitigated by the new structural guard in this generator, not repaired in the frozen core.
