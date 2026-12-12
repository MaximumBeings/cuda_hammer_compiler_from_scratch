Repo: github.com/MaximumBeings/cuda_hammer_compiler_from_scratch, starting from the published Chapter 42 commit (4102459). $REPO is your checkout. This request supplements part8_codex_posthoc3_gpu_request.md; every ground rule in its Section 0 still applies (real output only, fix harness bugs and never a tolerance or gate, do not edit hammer_core.hpp / hammer_backend_v1.hpp, scrubbed nsys environment plus secret scan, exploratory runs in a separate directory and never fed to a collector).
Not asked: any change to criteria A1 to A8, to the registered predictions, to the evaluator's thresholds, or to the original UNDECIDED verdicts for A4, A5 and A6 already recorded at 94c79bb. Those results stay in the repository and in the chapter as they are. This session produces additional, separately named evidence under a new directory and a new section of the chapter, never an overwrite.
A4 and A6 were UNDECIDED because the SM clock varied by more than five percent inside the batch window (or no usable log existed). The five percent rule is not negotiable, so the fix is in the run conditions.
1. Record the starting state. nvidia-smi -q -d CLOCK,PERFORMANCE,POWER,TEMPERATURE before and after, persistence mode on, plus the throttle-reason lines. If the pod is shared or virtualised and nvidia-smi -lgc / -pm is refused, say so and keep the refusal output; do not work around it.
2. If locking is permitted: lock graphics clocks to one fixed value at or below the sustained clock (for example the value the card holds under this load, not the boost maximum), keep memory clocks default, and record the exact commands. Lock before the run and reset after.
3. If locking is not permitted: warm the GPU with 60 seconds of the same GEMM load, then run phase (b) in the existing batch structure and keep the clock log (TZ=UTC nvidia-smi -lms 100 --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits, same format as before). Repeat the whole phase (b) process at least five times, each with its own results_lt_b_runN.json and clocks_runN.csv. Report every run, including those the evaluator marks UNDECIDED. Do not select runs by their outcome, do not pool batches across runs, and do not trim windows to make the variation fit.
4. Run the frozen evaluator on each run unchanged:
bash
```bash
python3 $REPO/docs/part8/code/117_collect_results.py --lt $OUT/results_lt_a.json --lt-timing $OUT/results_lt_b_runN.json --clocks $OUT/clocks_runN.csv --out $OUT/lt_verdicts_runN.md
```
Report the per-run verdicts as printed. If A4 or A6 is still UNDECIDED in every run, that is the result; say which batch windows violated the five percent rule and by how much. 5. The identity phase re-runs inside every timing process, as before. The algorithm records must again equal phase (a)'s.

New directory for everything raw: $REPO/validation/part8/results/h100-posthoc3-stableclock/.
Run these only after Section 1 is complete and committed. Each gets its own heading in your report, and anything not already implemented in the harness is labelled exploratory (separate directory, never fed to a collector) unless it ships as the clearly labelled separate change described in item (c).

(a) Workspace-race test exercise. The report from the first session said workspace-race testing remains open. Report whether two_stream_workspace_exercised was true in any run, and if the harness never reaches the two-stream path on this device, say why instead of forcing it.

(b) First-call (plan creation) timing, cold-L2 view of P1, and the torch_bf16 context arm. None is implemented in 125. Implement them as exploratory additions in a clearly labelled change, or report that you did not.

(c) Remat help/tie/lose workloads (remat_help, remat_tie, remat_lose; three plans each; auto byte-identical to whichever forced plan the rule selects; forced plans keep every legality check). CPU shim and mutation tests first, as in Section 3.5 of the first request. Registered predictions: Chapter 42 Section 42.7.2.

(d) Possible cudaGraphKernelNodeGetParams issue in the capture path, flagged in validation/part8/posthoc3-2026-11-29/review-dispositions.md. Check it against the CUDA 12.8 runtime on the H100 and report what you observe. If it fails, treat that as a finding and a harness defect to fix on the stub path first.
1. Everything raw under h100-posthoc3-stableclock/: every JSON, log, clock log, nvidia-smi -q snapshots, the clock-locking commands and their output (or the refusal), the per-run evaluator tables, and a secret-scan result. Commit and push.
2. Append to FIXES-posthoc3.md (new dated section; nothing already there is edited).
3. No GPU number goes into Chapter 42 from this session without my review of the raw files first. I will draft the chapter text from your raw JSON and verdict tables, keeping the original verdicts and the post-hoc A5 label as they are.
4. A short report: whether clocks could be locked, the per-run verdict for A4, A5, A6 and each void-group count, the algorithm records and whether they matched, items (a) to (d) with what was and was not run, every harness defect fixed, every surprise.
5. Stop the pod when finished and say so.