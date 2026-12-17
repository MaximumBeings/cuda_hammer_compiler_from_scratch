# H100 rematerialization GPU session — raw-evidence report

GPU execution: December 17, 2026 UTC (December 16 America/New_York). Source/gating commit **7e9ad30**. Unprofiled raw evidence was retrieved, checksum-verified and pushed as **0315671 before any profiler**, including the smoke test. No chapter, TOC line, source listing, registered band, evaluator, old verdict or earlier capture was edited.

## Frozen primary evaluator output

Only remat-pairs.json is primary. One successful primary process, one evaluator invocation. No run was repeated because of any band result.

| Workload | t(recompute)/t(materialise) | Registered band | Frozen evaluator |
|---|---:|---|---|
| remat_help | 0.698252054694 | [0.65, 0.85] inclusive | inside |
| remat_tie | 0.976861609911 | [0.97, 1.03] inclusive | inside |
| remat_lose | 1.088937689376 | >1 strictly | inside |

These are the unchanged evaluator classifications, with no additional cost-model verdict. Raw input, full 100 call durations per mode and all 50 ABBA ratios per workload remain in evaluator-input.json, evaluator.log and remat-pairs.json.

## Stage 0 and exact checks

One pre-GPU commit, 7e9ad30, moved twin checks to the optional arm. The generated validation and host timing function definitions remain byte-for-byte identical to 37cc9cd (hash proof under remat-gpu-preparation/cpu/preserved-procedures.json). The original timing-plan text is preserved with a dated addendum. All nine measurement-size checks additionally precede every pair, preventing a failure in a later workload from leaving earlier timing data; existing per-pair checks remain. Generated small probes are 256,259,4096,4099 with the one-block cap, NaN/two-run checks and the unchanged 2e-5 tolerance.

Stage 0: 86/86 original mutations caught (zero only by crash/timeout in this rerun); 20/20 remat mutations caught, zero misses/errors/crash-only catches; six real-kernel/scheduler scenarios passed, including four corruption scenarios. A corrupt generated plan stops before any pairs; a corrupt twin does not affect default execution and fails only the requested hand arm after generated pairs are saved. All 12 verifier/shim/unit gates and both local sm_90 compiles passed. No generated-plan check was weakened.

## Host and execution

Exactly one Modal Sandbox, strict H100!, NVIDIA H100 80GB HBM3, driver 620.70.10; CUDA toolkit 12.8; Nsight Compute 2025.1.1.0. Full hardware/id/OS/compiler logs are under preflight/. All commands used an explicit scrubbed environment; no attached secrets, package installation, clock-lock request or permission workaround. Persistence state was recorded and not changed. All nine freshly generated CUDA headers matched committed hashes before host compilation and timing.

The mandatory 100-ms UTC logger captured timestamp, SM clock, memory clock, power, temperature and clocks_event_reasons.active. It was checked before timing, remained live through the last timed call, and its complete untrimmed raw file is clocks.csv. No clock filter or exclusion was applied.

Host steady-clock timing surrounds plan submission plus device synchronization. **This is not the CUDA-event timing of the unchanged general 111 harness**, so comparisons with older event numbers must state the method difference. Default warmup/repetition counts and ABBA/paired-ratio arithmetic remain frozen. The read-only eviction scan is max(2*L2,64 MiB), synchronized outside timing. With 256-MiB arrays versus the reported 50-MiB L2, eviction is expected to be nearly irrelevant to the large-array regime; it still changes cache/power state slightly and was retained for protocol consistency. No no-scan ablation establishes zero impact, and no cross-method speed claim is made.

## Drift — descriptive, no trimming

| File / system / workload | Clock samples | SM MHz median [min,max] | First 25 ratio | Last 25 ratio |
|---|---:|---|---:|---:|
| remat-pairs.json / hammer / remat_help | 1 | 1980.0 [1980.0,1980.0] | 0.698581492 | 0.697604620 |
| remat-pairs.json / hammer / remat_tie | 1 | 1980.0 [1980.0,1980.0] | 0.977006680 | 0.976511404 |
| remat-pairs.json / hammer / remat_lose | 1 | 1980.0 [1980.0,1980.0] | 1.088449368 | 1.089056026 |
| remat-pairs-hands.json / hammer / remat_help | 2 | 1980.0 [1980.0,1980.0] | 0.700208778 | 0.700293055 |
| remat-pairs-hands.json / hammer / remat_tie | 1 | 1980.0 [1980.0,1980.0] | 0.976395933 | 0.976052426 |
| remat-pairs-hands.json / hammer / remat_lose | 2 | 1980.0 [1980.0,1980.0] | 1.089491034 | 1.090277307 |
| remat-pairs-hands.json / hand / remat_help | 2 | 1980.0 [1980.0,1980.0] | 0.703344415 | 0.703127251 |
| remat-pairs-hands.json / hand / remat_tie | 2 | 1980.0 [1980.0,1980.0] | 0.933560680 | 0.934246372 |
| remat-pairs-hands.json / hand / remat_lose | 1 | 1980.0 [1980.0,1980.0] | 1.053845478 | 1.053697878 |

Each window is short relative to the 100-ms logger interval: only **one or two clock samples** fall inside each. Observed SM-clock median/range is 1980 MHz, but this sparse sampling cannot establish that clocks never varied between samples or rule out rapid/plan-dependent drift. The table includes all first 25 and last 25 rounds, with no trimming or reweighting. UTC timing-window markers were added outside the measured calls only. ABBA cancels first-order common drift, not arbitrary drift.

## Optional hand arm — descriptive only

Primary JSON/log/exit/evaluator files were copied off and verified before the separate --hands process was acknowledged (primary-retrieval.json). Both its generated and hand checks completed. Its secondary generated pairs are descriptive and never replace primary results; no evaluator or band verdict was applied to them or to the hand pairs. All six twin forms ran with unchanged probes and tolerance.

| Hand workload | Descriptive paired ratio |
|---|---:|
| remat_help | 0.703334942954 |
| remat_tie | 0.933810361976 |
| remat_lose | 1.053738722952 |

## Counter smoke and exploratory byte captures

Only after 0315671 was pushed: one `ncu --clock-control none --section SpeedOfLight` trivial-kernel smoke, exit **0**, with metric output. Counter access worked on this Sandbox. No clock lock was attempted; the earlier session-4 lock failure is not reclassified as a counter refusal.

The two subsequent exploratory captures each selected exactly one kernel launch and only dram__bytes_read.sum / dram__bytes_write.sum, with --clock-control none. Both exited 0; raw CSV/text and exact commands are under ncu/.

| Selected stage | DRAM read bytes | DRAM write bytes |
|---|---:|---:|
| help-force / k_remat_help_selected_s_lane4(const float *, const float *, float *, long long) | 536892672 | 2092032 |
| help-never / k_remat_help_selected_t_lane4(const float *, const float *, float *, long long) | 536889088 | 254744064 |

Selection was frozen in the pre-GPU plan: recompute uses the fused reduction s_lane4; materialise uses the t producer lane4. These are **different functional stages**, not functionally identical kernels, and these counters are **not whole-plan traffic**. They are exploratory, outside every registered criterion, and receive no verdict or traffic-model conclusion. No raw profiler containers were produced or published.

## Deviations and preserved failure

1. **One permitted pre-pair retry.** The initial scrubbed launcher expanded the Sandbox's unset CUDA_VISIBLE_DEVICES into an explicitly empty variable, hiding CUDA devices. cudaGetDevice failed before correctness/timing, exit 3; the checkpoint contains pairs=[], generated_complete=false. Every initial file is preserved under attempt0/. The original Sandbox environment was checked and the variable was confirmed unset. The retry omitted that accidental empty variable in the same Sandbox. There was no driver/permission/source/check/band change. No generated plan had failed correctness, no pair existed, and the request explicitly permits a recorded retry in this circumstance. The successful process was not repeated for its results. See retry-reason.txt.
2. The automatic Sandbox timeout was **45 minutes**, stricter than the approved 60-minute maximum; no second Sandbox was created.
3. The nine measurement-size checks were globally scheduled before all timing in addition to the unchanged per-pair checks, enforcing the requested hard gate. UTC markers were added outside measured calls so windows could be joined to clocks. The exact generated validation/timing definitions are unchanged.
4. Exploratory counters selected one producer/reduction stage per plan as documented before data; they do not supply full-plan DRAM totals.
5. On the user's reminder, the task-specific Modal app was explicitly stopped in addition to Sandbox termination. The first noninteractive app-stop call refused its confirmation prompt and reported no containers running; the authorized --yes stop then succeeded. Both command records are preserved in modal-lifecycle.json.

No other source, timing protocol, threshold or data-selection change was made after GPU data existed. No failure was relabelled or edited into a pass.

## Retrieval, stop, cost and unverified items

Sandbox `sb-M9DGYXG0RznbJJRw8HdFOb` requested 2026-12-17T00:50:52.356963+00:00; terminated 2026-12-17T01:03:36.760054+00:00; final poll exit **137**, the expected result of explicit termination after completed jobs. Task app `ap-K4NQ7POrTnYr9hdUivFEyB` stopped 2026-12-17T01:04:46.023995+00:00, CLI exit 0. No task containers remain running.

Observed allocation bound 764.403 seconds (12.740 minutes). At the checked public GPU/CPU/memory rates, rounding up to 13 minutes gives a conservative runtime compute bound **$1.136** before credits. CPU/memory limits were 4 physical cores / 16 GiB; lifetime 2700 s. Invoice was **not checked**, and any image-build/network charges are not invoice-verified. The image was already cached; no package installation or new build was observed during allocation. Approved total cap was $10. Rate source: [Modal pricing](https://modal.com/pricing).

Before termination, the original archive SHA256 and all 123 public unprofiled files were checked locally; the 14 new profiler files were separately scanned/retrieved/hash-verified. Both capture ledgers remain unchanged in checksums-public.json and ncu/checksums-public.json. Added lifecycle/report/derived data receive a separate checksum ledger; source hashes and all raw samples remain available.

**Not verified:** invoice/final charged total; CI/deployment for the final evidence commit at report time; faster-than-100-ms clock behavior; any whole-plan DRAM total; cross-provider/GPU reproducibility or statistical replication (only the requested successful primary run was evaluated). No new GPU number was embedded in any book chapter, TOC or listed source. The user should review these raw files before any book update.
