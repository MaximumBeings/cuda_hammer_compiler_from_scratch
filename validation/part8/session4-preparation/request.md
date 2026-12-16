# Codex request: fourth H100 session (Part 8, Chapter 42: the remaining open arms)

Read this whole file before doing anything. It has two stages. Stage 0 is CPU work with no pod. Stage 1 is one short pod session that starts only if every Stage 0 gate passes.

## 0. What this session is for, and what it must not do

Chapter 42 and Appendix G are published. What is still open is listed in Chapter 42's second follow-up record:

1. **Rematerialization help, tie and lose workloads** (Section 42.7.2). Nine plans (three graphs, three plans each) have never been emitted as GPU workloads, so the three registered predictions cannot be tested.
2. **Controlled first-call timing**, the **cold-L2 P1 view** and the **`torch_bf16` context arm** (Chapter 42, the "First-call cost" paragraph and the open-items list). All three are unbuilt.
3. **A clock-locked A4 rerun** and **Nsight Compute counters.** Both were refused on the last RunPod pod (`nvidia-smi -lgc` exit 4; the Nsight Compute smoke test was skipped, not failed). This session retries both cheaply, once, and does not chase them.

Rules that do not change:

- **No registered criterion, threshold, prediction, evaluator, original verdict or earlier raw capture is edited.** The frozen `hammer_core.hpp` and `hammer_backend_v1.hpp` stay byte-identical. The known defect where a binary node reads the same value twice (`y = a*a`) is not ours to fix; none of the nine graphs below use a repeated operand, and the generator's guard stays.
- **No GPU number is written into any chapter.** The raw files go in the repo and I review them before any figure reaches the book.
- **Do not open an account with, or pay, any provider other than the one already connected.** If a clock-and-counter-capable host is needed and none is accessible, record that and stop that item.
- Never bypass GitHub push protection. Profile in a scrubbed environment (`env -i` plus only what the tool needs), secret-scan every raw file before committing, and if a push is rejected, report the message and stop.

## 1. Stage 0: CPU work, committed BEFORE a pod is rented

Each item is its own commit. Push them all and record each hash before Stage 1. Everything below runs on the CPU shim and the compile checks; no GPU is touched.

**1a. Remat workloads.** Implement as one clearly labelled change under its own heading in `FIXES-posthoc3.md`, following Section 42.7.2 exactly:

- workloads `remat_help`, `remat_tie`, `remat_lose` with the graphs in the table there (every input full-size for tie and lose);
- three plans per graph: the compiler's choice (`auto`), forced recompute, forced materialise, via a generator flag `--remat=auto|force|never`;
- forced plans keep every legality check (never clone a reduction or the output, cone-size limit, clone budget, comparison with the interpreter);
- **`auto` must be byte-identical to whichever forced plan the rule selects.** Add a test that diffs the generated source;
- a hand-written CUDA twin for each graph if feasible. If not, say that no twin exists. Do not fake one;
- run the CPU shim and the thirteen-case held-out set first, add mutations for each new path, and report counts;
- the harness reports the ratio `t(forced recompute) / t(forced materialise)` at `n = 2^26` per graph, with the registered bands unchanged: help about 0.71 (band 0.65 to 0.85), tie within 0.97 to 1.03, lose above 1.

**1b. Controlled first-call timing.** Time plan creation, workspace allocation and the first submission separately, once per key, in a process that has not run that key before (fresh process per key). Report it as its own table. It is never folded into per-call numbers. Label it descriptive: no threshold is registered for it, and you must not add one after seeing data.

**1c. Cold-L2 P1 view.** An arm that flushes L2 immediately before each timed P1 call (reuse the existing flush helper, and report its size). Keep the existing warm-L2 P1 arm and report both. Descriptive only, no threshold.

**1d. `torch_bf16` context arm.** A PyTorch BF16 matmul on the same three shapes, as a context row beside Hammer and direct cuBLASLt, with the same timing method as the other arms. It is context, not a comparison with a verdict. Check on the CPU side that the script runs its correctness comparison against the same reference as the other arms. If PyTorch is not already in the pod image, you may skip this arm in Stage 1 rather than spend pod time installing it. Record that choice.

**1e. Pre-run record.** Before renting, commit `validation/part8/session4-preparation/PLAN.md` stating, for each new arm, whether it has a registered prediction (remat only) or is descriptive (the other three), the exact command that will run it, the expected output file names, and the budget below. This is what makes the data predate the analysis.

**1f. Fix the Nsight Compute preflight gate.** The last session skipped the counter smoke test because the image had no Nsight Systems and the runner required a matching pair. The smoke test needs only `ncu`. Change the preflight so the smoke test runs whenever `ncu` exists, and the version-pair rule applies only when both tools are used together.

**Gate to proceed.** Stage 1 starts only if 1a through 1e are pushed and these pass in your environment: `python3 tools/verify_book.py`, `python3 tools/verify_part8.py`, `python3 tests/validation_coverage.py`, `python3 tests/publication_regressions.py`, `python3 tests/test_part8_evidence.py`, `python3 tests/foundations_regressions.py`, the lt self-test and mutation suite, an `sm_90` compile with `-Xptxas -v` that exits 0, and the held-out and mutation counts. If 1a is too large to finish correctly, say so, push what is solid, mark remat deferred again, and do not rent a pod for the other arms alone: rent only if at least the remat arms, or both 1b and 1c, are ready.

## 2. Stage 1: one short pod session

**Instance.** The connected RunPod account, one H100 SXM, the same class as the last session. Do not create new accounts. Record the instance, driver, CUDA runtime and cuBLASLt versions and whether you are root.

**Budget.** At most 10 US dollars and 60 minutes, whichever comes first, target under 40. Create the pod only after Stage 0 is pushed. Reserve time to retrieve and stop; stop the pod yourself before the limit and report what did not run. Confirm the pod is stopped before you report.

**Preflight, in this order (about ten minutes).**

1. `nvidia-smi -q`, `id`, environment collection, persistence mode (enable it, as before).
2. Try the clock lock once: `nvidia-smi -pm 1` then `nvidia-smi -lgc 1350,1350`. If it is refused, record the exit code and message verbatim, do not retry or work around it, and skip every locked-clock step. If it succeeds, run sixty seconds of the same GEMM load while logging clocks (`nvidia-smi -lms 100 --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits`), confirm the clock stays constant and no power or thermal event is active, and only then proceed to a clock-locked A4 run with the unchanged five percent rule.
3. The `ncu` smoke test from 1f, on a trivial kernel, in a scrubbed environment. Record the result verbatim. If `ERR_NVGPUCTRPERM` appears, stop that item; do not try to change driver parameters or find a workaround.

**Execution order.** Do the work that needs no special permission first, so a late failure costs little.

1. Correctness, identity and capture for the existing P1, D1 and D2, once, as in the last session (they must still pass; if anything fails, stop and report).
2. The remat arms: for each of the three graphs, the three plans, plus twins where they exist. Check `auto` against the forced plan the rule selects (byte-identical outputs and kernel sequences), then time them with the harness's existing method and report each ratio against its registered band. Report all of them whether they land inside the band or not.
3. First-call timing (1b), cold-L2 P1 (1c), then the `torch_bf16` arm (1d) if PyTorch is available.
4. Only if the clock lock succeeded in preflight: a clock-locked A4 run, run through the unchanged evaluator.
5. Only if the `ncu` smoke test passed: the Nsight Compute targets from `part8_codex_nsight_request.md`, one launch each, scrubbed environment.

If a stage fails, record the failure and continue to the next stage that does not depend on it. Do not repair or weaken a failing check to obtain a pass.

## 3. Where things go, and what to send back

Raw results go under `validation/part8/results/h100-session4/` with subdirectories `preflight/`, `remat/`, `firstcall/`, `coldl2/`, `torch_bf16/`, `lockedclock/` and `ncu/` (only those that ran), plus checksums for every file. Append a dated section to `FIXES-posthoc3.md`. Edit no chapter and no earlier results directory. Secret-scan all raw files before committing.

Report back, in this order:

1. The Stage 0 commit hashes and, for each of 1a to 1f, what was built and what was deferred.
2. The instance, the documentation or tests you relied on for clock locking and counters, and every preflight result with its exit code.
3. Per stage: what ran, what was skipped and why.
4. For remat: the nine plan results, the three ratios against their bands (inside or outside, stated neutrally), the `auto` byte-identity result, and whether twins exist.
5. The first-call, cold-L2 and `torch_bf16` tables, labelled descriptive.
6. The stop time, the pod's final state, an upper bound on cost, and the final commit hash.

Do not say a result agrees or disagrees with the cost model beyond the registered bands. I will review the raw files first.
