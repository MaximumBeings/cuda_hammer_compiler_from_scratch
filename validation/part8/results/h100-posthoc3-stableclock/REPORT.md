# Stable-clock follow-up: all runs, no selection or pooling

The archived frozen evaluator was reproduced without changing its thresholds. Original historical verdicts remain unchanged. A5 below is the post-hoc revised protocol, never the original registered A5.

| run | A4 | revised A5 | A6 | workspace race exercised |
|---|---|---|---|---|
| 1 | UNDECIDED | PASS | PASS | False |
| 2 | UNDECIDED | PASS | PASS | False |
| 3 | UNDECIDED | PASS | PASS | False |
| 4 | UNDECIDED | PASS | PASS | False |
| 5 | UNDECIDED | PASS | PASS | False |

Each unedited `lt_verdicts_runN.md`, timing JSON and UTC `clocks_runN.csv` is retained. `all-runs-summary.json` lists every window’s sample count, min/max clock, fractional variation and every comparison’s void/used group count; no batch was removed.

## Lock conditions

Persistence enable exit: 0; graphics lock exit: 4. The exact commands and their output/refusal are retained. Memory clocks were not changed. Five full processes used 1600 repetitions and 600 host groups; the increased repetitions lengthen clock-sampling windows, not loosen a rule.

## Requested supplementary items

(a) Workspace flags are reported for every process. A false flag means the chosen D1 algorithm required zero workspace; output concurrency checks are not GPU evidence for workspace-race safety. No algorithm was forced to exercise a workspace.
(b) Controlled first-call timing, cold-L2 P1 and torch_bf16 context arm were not implemented or run. Existing first-dispatch diagnostics exclude completion and are not controlled first-call comparisons.
(c) The nine remat help/tie/lose GPU plans remain unimplemented. CPU cost-model/held-out checks and mutations passed in preflight, but they are not GPU results. No remat measurement or registered-prediction verdict is invented.
(d) The separate runtime/driver graph-query probe runs only after this timing record is committed; its exact output is appended to this directory. The published harness already uses the driver-query adapter.

Profiling is a later stage in the same pod and a separate `h100-nsight/` directory. No number from this session has been put into the book.

## A4 windows violating the unchanged clock rule

| run | P1 batch | samples | min/max MHz | variation % | excess percentage points over five |
|---|---|---|---|---|---|
| 1 | 0 | 24 | 1230 / 1980 | 37.878788 | 32.878788 |
| 1 | 1 | 24 | 1440 / 1530 | 5.882353 | 0.882353 |
| 2 | 0 | 24 | 1200 / 1980 | 39.393939 | 34.393939 |
| 2 | 1 | 24 | 1440 / 1620 | 11.111111 | 6.111111 |
| 2 | 2 | 23 | 1440 / 1560 | 7.692308 | 2.692308 |
| 3 | 0 | 24 | 1215 / 1980 | 38.636364 | 33.636364 |
| 3 | 1 | 24 | 1440 / 1605 | 10.280374 | 5.280374 |
| 3 | 2 | 23 | 1470 / 1635 | 10.091743 | 5.091743 |
| 4 | 0 | 23 | 1185 / 1650 | 28.181818 | 23.181818 |
| 4 | 1 | 24 | 1440 / 1530 | 5.882353 | 0.882353 |
| 4 | 2 | 24 | 1455 / 1560 | 6.730769 | 1.730769 |
| 5 | 0 | 24 | 1290 / 1980 | 34.848485 | 29.848485 |
| 5 | 1 | 24 | 1455 / 1635 | 11.009174 | 6.009174 |

## Host groups, every batch

Each entry is void / used; groups are never pooled.

| run | shape | batch | Hammer/direct | null | plus 500 ns | plus 1000 ns |
|---|---|---|---|---|---|---|
| 1 | D1 | 0 | 12 / 588 | 17 / 583 | 11 / 589 | 14 / 586 |
| 1 | D1 | 1 | 8 / 592 | 9 / 591 | 8 / 592 | 14 / 586 |
| 1 | D1 | 2 | 7 / 593 | 10 / 590 | 12 / 588 | 7 / 593 |
| 1 | D2 | 0 | 10 / 590 | 10 / 590 | 6 / 594 | 8 / 592 |
| 1 | D2 | 1 | 13 / 587 | 9 / 591 | 7 / 593 | 11 / 589 |
| 1 | D2 | 2 | 8 / 592 | 9 / 591 | 12 / 588 | 10 / 590 |
| 2 | D1 | 0 | 7 / 593 | 8 / 592 | 10 / 590 | 10 / 590 |
| 2 | D1 | 1 | 12 / 588 | 8 / 592 | 9 / 591 | 5 / 595 |
| 2 | D1 | 2 | 13 / 587 | 13 / 587 | 10 / 590 | 9 / 591 |
| 2 | D2 | 0 | 7 / 593 | 4 / 596 | 9 / 591 | 10 / 590 |
| 2 | D2 | 1 | 8 / 592 | 8 / 592 | 11 / 589 | 9 / 591 |
| 2 | D2 | 2 | 11 / 589 | 13 / 587 | 9 / 591 | 2 / 598 |
| 3 | D1 | 0 | 11 / 589 | 7 / 593 | 9 / 591 | 13 / 587 |
| 3 | D1 | 1 | 9 / 591 | 6 / 594 | 7 / 593 | 11 / 589 |
| 3 | D1 | 2 | 10 / 590 | 10 / 590 | 7 / 593 | 11 / 589 |
| 3 | D2 | 0 | 8 / 592 | 9 / 591 | 10 / 590 | 6 / 594 |
| 3 | D2 | 1 | 11 / 589 | 9 / 591 | 8 / 592 | 7 / 593 |
| 3 | D2 | 2 | 13 / 587 | 10 / 590 | 9 / 591 | 11 / 589 |
| 4 | D1 | 0 | 5 / 595 | 7 / 593 | 7 / 593 | 9 / 591 |
| 4 | D1 | 1 | 9 / 591 | 13 / 587 | 13 / 587 | 12 / 588 |
| 4 | D1 | 2 | 14 / 586 | 12 / 588 | 6 / 594 | 1 / 599 |
| 4 | D2 | 0 | 2 / 598 | 0 / 600 | 2 / 598 | 1 / 599 |
| 4 | D2 | 1 | 2 / 598 | 3 / 597 | 3 / 597 | 3 / 597 |
| 4 | D2 | 2 | 9 / 591 | 9 / 591 | 15 / 585 | 6 / 594 |
| 5 | D1 | 0 | 8 / 592 | 10 / 590 | 6 / 594 | 8 / 592 |
| 5 | D1 | 1 | 8 / 592 | 10 / 590 | 11 / 589 | 10 / 590 |
| 5 | D1 | 2 | 9 / 591 | 14 / 586 | 11 / 589 | 12 / 588 |
| 5 | D2 | 0 | 5 / 595 | 6 / 594 | 7 / 593 | 10 / 590 |
| 5 | D2 | 1 | 9 / 591 | 10 / 590 | 8 / 592 | 8 / 592 |
| 5 | D2 | 2 | 7 / 593 | 8 / 592 | 10 / 590 | 8 / 592 |

## Retrieval before profiling

All 103 captured file hashes and the initial safe archive SHA256 `0f4a55767f01e94452e7c5ea6b4fa9503f404664a8ebe8260c351a90ccdf28c5` were verified locally before this timing record was committed. No Nsight tool had run. The larger repetitions resolved the earlier missing-sample limitation for A6 in these runs; they did not change its evaluator, semantic limitations or historical UNDECIDED records. The FP32 incumbent still includes ReLU, unlike the plain BF16 projection.

## Subsequent graph-query probe and retrieval

After the timing-evidence commit, the native runtime query returned status 0. The cuBLASLt runtime query returned status 98 (`invalid device function`), while driver queries succeeded for both. The existing driver-query adapter already handles this behavior; no benchmark harness repair was needed. Exact output is in `graph-query-probe.log`.

Final retrieval verified 108 capture hashes. The original 103-file stage-1 manifest is retained as `checksums-stage1.json`; its original scan metadata is retained as `safe-scan-stage1.json`. The final `safe-scan.json` was regenerated to cover the appended evidence; all original raw captures remain byte-identical. Both archives were safely retrieved and checked before the pod returned EXITED.
