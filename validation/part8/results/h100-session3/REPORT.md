# H100 session 3 — raw-evidence review record

December 12, 2026 (America/New_York). CPU preparation was pushed as 763fd7d before renting. Item commits: aa260db (P1), f229de2 (control), 41d4bfd (deferrals), fa75396 (NCU command). No registered criterion, threshold, prediction, original verdict or earlier raw capture changed. No new GPU number was embedded in a chapter.

## Instance, provider gate and budget

One RunPod Secure H100 SXM, US-NE-1; pod 96st1gbsh9evik. NVIDIA H100 80GB HBM3, 132 SMs, cc 9.0; Ubuntu 24.04.3; driver 595.112.07, driver-supported CUDA 13.2; actual toolkit 12.8.93, runtime 12.8, cuBLASLt 12.8.4. Exact root identity, hardware, OS and compiler output are in preflight/.

The provider review is preserved under ../../session3-preparation/. SF Compute explicitly documents SXM H100 clock locking and profiling, with counters requiring a whole eight-GPU allocation, but no authenticated access to that provider was available. No equivalent provider guarantee was established for the connected RunPod account, so this session used the request's permission-free fallback, not a claim of a profiling-qualified host.

Budget set before rental: at most $10/60 minutes, target under 30 minutes. Rate: $4.39/hour. Created 02:20:42.369 UTC; confirmed EXITED by 02:24:20 UTC, after safe retrieval. That observation bounds compute time below four minutes (compute-rate upper bound about $0.27, not an invoice). No persistent volume was attached.

## Every preflight outcome

- `id`: root inside the container, exit 0. This did not imply host clock permissions.
- Full `nvidia-smi -q`, profiling driver parameter read, supported clocks and environment collection: exit 0, raw output retained.
- Persistence was already enabled; enable returned 0, and the original enabled state was retained.
- The single `nvidia-smi -lgc 1350,1350` request returned **4**, stating that the current user lacked permission. No retry/workaround, locked-clock warmup, constant-clock load validation, or A4 timing was attempted. No five-run unlocked repeat exists.
- Installed NCU reported 2025.1.1.0. No NSYS executable/version was available in this image. The preparation runner's conservative version-pair gate therefore **skipped the counter smoke test**; it did not execute and did not establish a fresh ERR_NVGPUCTRPERM result. No NCU upgrade, workload profile or NSYS capture was attempted on this unqualified fallback host. Counter metrics remain unavailable. This is a recorded incomplete preflight, not a passed permission test.

## Build and production correctness

The host rebuilt production, -lineinfo profile and exploratory control binaries for sm_90 with -Xptxas -v: all exit 0. The trivial smoke binary also compiled, but was not profiled. Phase (a) exited 0: 26 fixtures served, zero wrong outputs/errors/refusals; registered P1/D1/D2 exact and tolerance checks passed. Each identity row reports bitwise equality, matching whole algorithm records and matching captured kernel sequences. The production memcheck repeat exited 0 with `ERROR SUMMARY: 0 errors`.

The original D1 `capture` object is separate and unchanged in structure. Its selected algorithm still needed zero workspace. No A7 reclassification was performed.

## Supplementary P1 and sensitivity control

Production `capture_p1` reports a selected workspace requirement of **4 bytes**, `two_stream_workspace_exercised=true`, API calls and graph replay passing, no plan/workspace creation under capture, and **0 final-output element mismatches**. The memcheck repeat agrees. The production dispatcher grants each (plan,stream) its own 32 MiB allowance; the needed four bytes is the algorithm's observed usage requirement, not the allowance.

The exploratory binary changes only the build-time workspace-sharing switch, refuses all timing phases, and labels its JSON. Ten independent processes each ran the same 50-iteration two-stream loop. Every process matched the production algorithm records and passed its serial identity, warm-call and graph checks, then produced wrong final outputs and stopped with exit 1. These failures are retained as failures, not recast as completed successful applications. The evidence demonstrates sensitivity to this deliberately shared-workspace defect on this device/algorithm. It is not a proof for every library algorithm or schedule, and final-output comparisons do not inspect every intermediate invocation.

| Control run | Exit | Final P1 element mismatches | API calls OK | Graph replay OK | Algorithms match production |
|---|---:|---:|---|---|---|
| 1 | 1 | 20709376 | True | True | True |
| 2 | 1 | 20709376 | True | True | True |
| 3 | 1 | 20709376 | True | True | True |
| 4 | 1 | 20709376 | True | True | True |
| 5 | 1 | 20709376 | True | True | True |
| 6 | 1 | 20709376 | True | True | True |
| 7 | 1 | 20709376 | True | True | True |
| 8 | 1 | 20709376 | True | True | True |
| 9 | 1 | 20709376 | True | True | True |
| 10 | 1 | 20709376 | True | True | True |

## Skipped and deferred

- A4 locked-clock timing: skipped after refusal; earlier UNDECIDED outcomes untouched. No new A4/A5/A6 timing verdict is claimed.
- NCU targets: none ran; limiter, stall reason, achieved occupancy, throughput percentages, roofline and tool-rule output are unavailable. No tool-based book contradiction is asserted.
- Remat help/tie/lose GPU arms and twins: explicitly deferred in Stage 0; no ratios against the registered bands exist.
- Controlled first-call, cold-L2 P1 and torch_bf16: deferred.
- No profiler ran, so there was no timing/profiling ordering crossover and no raw profiler container to transfer. No unprofiled result was sent to a performance collector.

## Retrieval and shutdown

All 99 captured files were secret-scanned and hashed on the host, safely retrieved, and verified locally before shutdown. Archive SHA256: 37e760b021bf04d4181f59f9aee9734dd0c797f91dd711eb6afe6ed85a56f160. The captured ledger remains unedited. This derived report and lifecycle record were written after retrieval. The pod is EXITED and its ephemeral disk is discarded. No GPU remains running for this task.

No production harness defect was discovered on the GPU. The intended shared-workspace control failed; it was not repaired or weakened to produce a pass. The local x86 QEMU compiler crash and native ARM64 successful builds remain in the preparation evidence.
