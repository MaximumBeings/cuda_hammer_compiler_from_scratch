# Session 4 — Modal H100 raw-results report

December 16, 2026. All numbers below are descriptive, with no registered threshold or pass verdict. No chapter, registered evaluator, prediction, historical verdict or earlier raw capture was edited.

## Preparation and provenance

Stage 0 commits: `e8c7351` (1a permitted remat deferral), `b4225af` (1b observed boundaries), `fa024a0` (1c shared first-call/cache harness), `6b1dcf6` (1d Torch/reference bridge), `80c4725` (1e committed plan/runner/CPU logs), `7b15241` (1f NCU-only smoke). Image/provenance amendments: `3ac0dab`, `cddc72c`. Source actually executed: `cddc72c557e38de206cc1a0fc14de27b947391f5`.

The initial extra apt layer failed an Ubuntu mirror size/hash check before Sandbox creation. The base image was already built; removing the extra layer allowed allocation. The base has g++/nvcc/Torch but no git: its uploaded git archive and source-commit manifest identify exactly the pushed revision. No packages were installed during GPU time. The archive checksum is in uploaded-source.sha256. The original planned create-state SHA precedes the archive-provenance amendment; executed_source_commit records the actual test source. The local Modal SDK legacy file API was refused; retrieval used its supported filesystem API.

CPU gates: book/Part 8 verifiers, validation coverage, publication regressions, evidence tests, foundations regressions, 84-check dispatcher self-test, thirteen-case held-out generation, full 86/86 mutation suite and new 4/4 mutation suite passed. The sm_90 CUDA 12.8.93 compile exited 0. See session4-preparation/cpu/. Two original-suite mutations were caught only by crash/timeout; this is not hidden.

## Instance and preflight

Modal Sandbox `sb-tmKn04hubqhlxCET3bmObN`, strict H100! selector, NVIDIA H100 80GB HBM3 (SXM class), driver 620.70.10, CUDA toolkit/runtime 12.8, cuBLASLt version integer 120804 (12.8.4), Nsight Compute 2025.1.1.0, PyTorch 2.8.0+cu128. Root uid and full tool/library versions are retained in preflight/ and baseline/results.json. CPU limit 4, memory limit 16 GiB, lifetime 2700 s. Modal documentation establishes GPU class and timeout, not clock/counter privileges: https://modal.com/docs/guide/gpu and https://modal.com/docs/guide/sandboxes .

| Preflight command | Exit |
|---|---:|
| id | 0 |
| nvidia-smi-q | 0 |
| environment | 0 |
| profiling-param | 0 |
| persistence-before | 0 |
| persistence-enable | 0 |
| supported-clocks | 0 |
| lock | 4 |
| gemm-codegen-build | 0 |
| gemm-codegen | 0 |
| build-arms | 0 |
| build-original | 0 |
| build-helper | 0 |
| build-smoke | 0 |
| build-reference | 0 |
| ncu-version | 0 |
| ncu-smoke | 9 |
| state-after | 0 |

The one clock-lock attempt exited 4: permission to change clocks was refused. No locked-load validation or A4 rerun occurred, and no unlocked timing substitute or rule change was made. NCU was present and was tested independently of NSYS. Its single scrubbed smoke exited 9 because it could not lock GPU clock frequencies. ERR_NVGPUCTRPERM was not observed; counter availability itself is unresolved. No different flags, driver settings, retry or workaround was attempted. No workload profiler ran.

## Stage outcomes

Frozen correctness/identity/capture baseline exited 0 and completed. All first-call rows, P1 cache views, three native context rows and three Torch context rows exited 0 with complete JSON. Exact and random Torch checks each used the frozen native reference and reported zero mismatches. Compute Sanitizer memcheck exited 0 with zero errors; its instrumented timing samples are retained but excluded from the tables below. No timing loop created another dispatcher plan. Algorithm records matched Hammer/direct for every native pair.

**Remat remains deferred:** none of the nine GPU plans, three ratios, auto/forced GPU byte-identity checks or CUDA twins exists from this session. The three registered bands remain untested and unchanged.

## Controlled first call — descriptive milliseconds

Fresh process/key after CUDA context/input initialization. Backend initialization is separate. Submission measures host submission, not GPU duration; completion wait is after it. Single observations, not amortized performance.

| Shape | Backend init | Plan create | Workspace alloc | Submit | Dispatch total | Completion wait | Workspace needed bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | 1828.4816 | 315.7321 | 3.5582 | 2.1458 | 321.4588 | 0.3075 | 4 |
| D1 | 2209.3076 | 244.7574 | 6.2775 | 1.8141 | 252.8879 | 0.0502 | 0 |
| D2 | 1917.5632 | 395.4686 | 2.7583 | 1.7019 | 399.9558 | 0.0503 | 0 |

## P1 cache views — descriptive microseconds

Eight rotated 112-MiB weights; 200 samples per native arm, ABBA order, caller-visible host submission plus stream synchronization. Read-only eviction is 104,857,600 bytes (twice reported 52,428,800-byte L2), synchronized outside the timed interval. No counter evidence establishes total eviction or cache-hit rates. The no-explicit-flush view preserves the cold-weight/hot-activation intention of the existing protocol; it is not a claim of entirely warm weights.

| Cache protocol | Hammer median us | Direct cuBLASLt median us |
|---|---:|---:|
| weights_rotated_no_explicit_flush | 337.259 | 337.219 |
| weights_rotated_read_evicted | 358.979 | 359.029 |

## BF16 context — descriptive microseconds

Same seed, shapes, eight rotated weights and warmup count. Native uses host submission plus stream synchronization; Python uses host submission plus device synchronization in its otherwise idle process, including Python dispatch overhead. These are context rows, not a registered comparison. Torch BF16 reduced-precision reductions were disabled. No cross-system algorithm identity is claimed for PyTorch. Measurements were sequential and clocks were not locked; differences do not settle A4 or any speed claim.

| Shape (M x N x K) | Hammer median us | Direct cuBLASLt median us | Torch BF16 median us |
|---|---:|---:|---:|
| P1 (2048 x 14336 x 4096) | 339.138 | 339.089 | 339.549 |
| D1 (1 x 14336 x 4096) | 51.702 | 51.601 | 67.542 |
| D2 (16 x 14336 x 4096) | 53.852 | 53.651 | 66.902 |

Torch P1 output serialization took several CPU minutes outside all timed windows; both exact and random checks completed. This is harness overhead, not GPU matmul time.

## Retrieval, shutdown and cost

Public capture archive SHA256: `086011d84ae3179c8167a8060771841db05cbe5fe5731bf31456a1e597d229ac`. All 117 public files and the archive checksum were verified locally before shutdown; checksums-public.json and safe-scan.json preserve the capture ledger. Raw profiler containers were neither produced nor retrieved. Lifecycle/report files added locally are separately hashed in checksums-derived.json.

Sandbox requested 2026-12-16T22:46:13.376330+00:00; explicitly terminated 2026-12-16T22:55:32.119769+00:00. Final poll exit **137**, the expected result of explicit termination after driver exit 0, not a test crash. Allocation duration bound: 558.7 s (9.31 minutes), below 45-minute automatic and 60-minute approved limits.

At the documented rates ($0.001192 GPU/s + 4*$0.00003942 CPU/s + 16*$0.00000667 GiB/s), runtime compute is bounded at **$0.814**, before credits. CPU image-build billing is additional and was not read from an invoice; this is not a final charge or an invoice-verified total. The approved cap was $10. Pricing source: https://modal.com/pricing .

No new GPU number was placed in a chapter. The user should review these raw files before any book result is updated.
