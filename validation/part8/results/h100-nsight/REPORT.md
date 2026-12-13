# Nsight follow-up — December 12, 2026

Unprofiled timing evidence was committed and pushed as `5400852dc0f0b6c9221a5057ec22e101675ea578` before any profiler invocation in the same H100 SXM pod. This directory contains profiling evidence only. Application JSON timings under profiling are not performance results and were not fed to the benchmark collector.

## Captured and unavailable

Nsight Systems 2025.6.3 completed diamond (n=16777216), chain8 (n=1048576), and P1/D1/D2 identity captures. All capture, export and statistics commands exited zero; commands and selected-field CSV exports are retained. Separate production builds add `-lineinfo`; both generators (110 and 114), the driver's `-ldl` dependency and the production CUTLASS flags are included. Book harness, evaluator and numerical criteria were unchanged.

Nsight Compute stopped at the first requested fused-diamond target with exit 1:

> ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.

See `fused_diamond-ncu.txt` for exact full output. No counter-permission workaround or second clock-control mode was attempted. The installed CLI lacks `--source-folding-level`; help and the unsupported-flag record are preserved. The remaining five counter targets were not run. No achieved occupancy, stall breakdown, roofline classification, measured cache bandwidth, local-memory traffic or NCU-derived speedup can be reported. Static resources and timeline traces do not replace those counters. No counter-based contradiction or confirmation of the book's bottleneck classifications is established.

## Timeline observations

Timed kernel attribution uses spin markers plus the JSON's exact plan order, repetition counts and kernel counts, including hand baselines with shared kernel names. Within-invocation gaps exclude deliberate between-repetition flush/spin work. They remain observations under profiling, not unprofiled latency estimates.

| Capture/plan | Within-invocation gaps | Median gap (ns) | Min–max (ns) |
|---|---:|---:|---:|
| diamond_unfused_v2 | 140 | 1136.0 | 928–5696 |
| diamond_fused_v2 | 40 | 2928.0 | 864–5056 |
| diamond_fused_v2_remat | 20 | 1088.0 | 992–1664 |
| diamond_fused_v2_remat_rev | 20 | 1120.0 | 992–1376 |
| diamond_hand_unfused | 140 | 1152.0 | 960–4576 |
| diamond_hand_fused_w1 | 20 | 1120.0 | 992–1248 |
| diamond_hand_fused_w2 | 20 | 1088.0 | 992–1280 |
| diamond_hand_fused_w4 | 20 | 1120.0 | 992–1728 |
| diamond_hand_fused_rev_w1 | 20 | 1136.0 | 1024–1728 |
| diamond_hand_fused_rev_w2 | 20 | 1088.0 | 992–1216 |
| diamond_hand_fused_rev_w4 | 20 | 1120.0 | 992–1344 |
| chain8_unfused_v2 | 140 | 1216.0 | 896–2080 |
| chain8_fused_v2 | 0 | None | None–None |
| chain8_hand_unfused | 140 | 1216.0 | 896–2368 |
| chain8_hand_fused_w1 | 0 | None | None–None |
| chain8_hand_fused_w2 | 0 | None | None–None |
| chain8_hand_fused_w4 | 0 | None | None–None |

Whole-capture idle fractions (union of kernels and memory operations) are nsys_diamond: 86.489653%, nsys_chain8: 57.708990%, nsys_lt_identity: 69.427101%. These spans include setup, CPU reference work, probes, warmups and deliberate helpers. They are not steady-state GPU utilization or pure host-enqueue overhead. Between-repetition gaps likewise include deliberate work and must not be called GPU idle.

## Evidence handling

Raw profiler containers were scanned on the pod and excluded from retrieval/publication. Only selected-field text/CSV exports, source, commands and keyword-count/hash inventories were retrieved. Public credential-pattern scans passed. All 168 captured public-file hashes were verified locally before stopping the pod. Original containers were discarded when its ephemeral disk was stopped; `private-report-scan.json` retains their hashes and scan counts.

The pod returned `EXITED` after safe retrieval. No book chapter or Appendix G was edited. Appendix interpretation remains for review.
