# Codex request: remat GPU timing session (Part 8, Chapter 42 §42.7.2)

Repository: `MaximumBeings/cuda_hammer_compiler_from_scratch`, `main` at or after `37cc9cd`.
Codex performs all commits and pushes. Nothing here changes a chapter.

## What this request is

Run the nine prepared remat plans on a real H100 and retain the raw evidence. The registered
predictions are the ones in Chapter 42 §42.7.2 and in `remat-preparation/evaluate_ratios.py`:

- help: ratio t(forced recompute) / t(forced materialise) inside 0.65 to 0.85, inclusive
- tie: inside 0.97 to 1.03, inclusive
- lose: strictly greater than 1

Do not change a band, an evaluator, the frozen timing plan (`TIMING_PLAN.md`, commit `9c2cc6a`),
the frozen `hammer_core.hpp` / `hammer_backend_v1.hpp`, or any earlier raw capture.
**No GPU number goes into any chapter until the user has reviewed the raw files.**

## Stage 0: resolve the twin-gate behaviour on the CPU, before any GPU is rented

You reported that `bench_remat.cu` validates all fifteen plans (nine generated, six hand twins)
before any timing, even without `--hands`, so a twin failure aborts the run with no pair data.
The twins have never run on a GPU, so that is a real risk to a paid session, and the twins are
descriptive only. Handle it this way, in one commit, before renting anything:

1. **Generated plans stay a hard gate, unchanged in strength.** All nine generated plans keep the
   same probe sizes (256, 259, 4096, 4099 with the one-block grid cap) and the same
   measurement-size check at n = 2^26 (auto and both forced plans, 2e-5 tolerance). A failure
   there still aborts with no timing.
2. **Twin validation moves out of the default path.** Without `--hands`, the twins are neither
   validated nor timed, and the JSON says so (`"hands":"not requested"`). With `--hands`, the
   twins are validated first and a twin failure blocks only the hand arm. Hand pairs are timed
   only after the generated pairs are complete and checkpointed. A twin failure is written to the
   JSON as a failure; it is never relabelled or skipped silently.
3. **The check is moved, not weakened.** The twin check keeps its probes and tolerance. Do not
   loosen anything to make a twin pass.
4. Add a dated addendum to `TIMING_PLAN.md` describing exactly this, committed before any GPU
   data exists. It must say that generated-plan gating and timing are byte-for-byte the same
   procedure as before.
5. Add mutation coverage and run the whole existing suite again:
   - a corrupted generated plan must still abort the default run before timing;
   - a corrupted twin must not abort the default run, and must fail the `--hands` run's hand arm
     without touching the generated pairs already written;
   - the original 86 and the new 20 mutations still all caught.
6. Re-run `verify_book`, `verify_part8`, the shim and unit tests, and the sm_90 compile
   (`-Xptxas -v`). Report the result.

If you judge that this cannot be done without weakening a generated-plan check, stop and say so.
The fallback is to run the harness as it stands, accept that a twin failure ends the session
with no timing, and report that outcome as it is.

## Stage 1: one Modal H100 session

Same envelope as session 4, and the same rules:

- Modal, the existing authenticated account, no new account, **$10 hard cap, 60 minutes hard cap**.
  Strict `gpu="H100!"`, one Sandbox only, never a second one as a retry, save its id locally at
  once, explicit termination after retrieval, `poll()` confirmed. Target under 30 minutes.
- No package installs during GPU time. No secrets attached. Profile and run in a scrubbed
  environment (`env -i`), and secret-scan every raw file before committing. Never bypass GitHub
  push protection.
- Do not attempt a clock lock. The harness is unlocked by design; a lock attempt is not part of
  this request. Both RunPod and Modal refused it earlier.

Order:

1. **Preflight:** full `nvidia-smi`, CUDA and OS versions, persistence state. Start the external
   100 ms UTC clock logger (SM clock, memory clock, power, temperature, and clock-throttle reasons
   with a UTC timestamp per row) before the first timed call, and keep it running until the last.
   Retain its raw output. The logger is mandatory; if it cannot run, stop before timing and
   report.
2. **Build** the harness on the GPU host with `-arch=sm_90 -Xptxas -v` and the generated
   registries. Re-run the hash checks of the nine generated headers against the committed ones.
3. **Primary run, one process:**
   `bench-remat --json remat-pairs.json --reps 100 --warmup 10`
   (no `--hands`). Retain all 100 call durations and all 50 ABBA ratios per workload, with the
   checkpoint file.
4. **Evaluate** with the frozen `evaluate_ratios.py` against the generated ratios only. Report
   inside or outside for each band, with no commentary beyond what the evaluator says. One run
   only. Do not repeat a run because a band was missed. A repeat is allowed only if the process
   failed before any pair was written, and the reason is recorded.
5. **Descriptive hand arm, separate process, only after step 3's files are copied off:**
   `bench-remat --json remat-pairs-hands.json --reps 100 --warmup 10 --hands`. It has no verdict,
   no band, and does not replace anything from step 3. If a twin fails validation, retain the
   failure and move on.
6. **Drift report, descriptive:** from the clock log, give SM clock median and range for each
   workload's timing window, and for each workload the median ratio of the first 25 rounds and
   of the last 25 rounds. Do not exclude, trim or re-weight any round. Session 4 showed about
   20% drift in P1 within a run, and ABBA cancels first-order drift only, so this is how the
   reader judges whether a ratio is trustworthy.
7. **One `ncu --clock-control none` smoke** on a trivial kernel, scrubbed environment, once.
   Session 4's smoke exited 9 because ncu could not lock the GPU clock; that was a clock-lock
   failure, not a counter-permission failure. Report whether counters work. If the smoke passes
   and time remains, after committing and pushing everything from steps 1 to 6, profile one
   launch each of `remat_help` forced recompute and forced materialise for
   `dram__bytes_read.sum` and `dram__bytes_write.sum` only, with `--clock-control none`. This
   is exploratory, outside the registered criteria, and gets no verdict. If anything in this step
   fails, record it and stop. Never change driver parameters or work around a refusal.
8. **Commit and push** raw files before any profiler run. Then retrieve, hash locally, terminate.

## Output

Put everything under `validation/part8/results/h100-remat/`: `REPORT.md`, `preflight/`,
`remat-pairs.json`, `remat-pairs-hands.json` if run, the clock log, evaluator output, drift
table, per-command `.log` / `.exit`, `commands.jsonl`, `stage-status.json`, checksums, and the
Modal id, start and stop times and a conservative compute-cost bound (state whether the invoice
was checked).

The REPORT must say plainly:

- which of the three bands each workload fell inside or outside, as the frozen evaluator says;
- every deviation from this request;
- that the timing method is host steady clock, not CUDA events, with an eviction scan that is
  nearly irrelevant at 256 MiB per array;
- that hand twins, if run, are descriptive;
- what was not verified (invoice, CI, anything unrun).

**Do not edit any chapter, TOC line or listing with a GPU number.** Report back with the commit
and stop. The user will review the raw files first.

## Stop conditions

Stop and report, without working around, if: a generated plan fails correctness at any size; the
clock logger cannot run; the Sandbox cannot be created as specified; spend would exceed the cap;
or anything asks you to weaken a check to obtain a pass.
