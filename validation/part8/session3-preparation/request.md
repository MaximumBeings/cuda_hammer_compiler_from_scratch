Repo: github.com/MaximumBeings/cuda_hammer_compiler_from_scratch, starting from the published head (4274631 or later). $REPO is your checkout. This supplements part8_codex_posthoc3_gpu_request.md, part8_codex_ch42_followup_request.md and part8_codex_nsight_request.md. Every ground rule in Section 0 of the first one still applies: real output only; fix harness defects, never a tolerance or a gate; do not edit hammer_core.hpp or hammer_backend_v1.hpp; scrubbed environment for every profiler plus a secret scan before any commit; exploratory runs in their own directory and never fed to a collector.
Four open items remain, all of them GPU work:
1. The workspace-sharing race test on P1. The earlier test ran on D1 only, and D1's algorithm needs no workspace. P1's chosen algorithm records a four-byte workspace on both arms (workspace_bytes: 4 in results_lt_a.json, and a memset node before the kernel in the graph-query probe).
2. A clock-locked rerun for A4. Five unlocked runs left A4 UNDECIDED under the five percent rule because clocks could not be locked.
3. Nsight Compute on the book's kernels. It was blocked by ERR_NVGPUCTRPERM.
4. The rematerialization help, tie and lose workloads, which have never been emitted as GPU workloads.
Not asked, and forbidden: any change to criteria A1 to A8, to the evaluator's thresholds, to the registered predictions in Chapter 42, or to any earlier verdict or raw file. A7 was registered on D1. A P1 race test therefore cannot change A7's verdict. It is supplementary evidence for design rule 3 and is reported under its own heading. No GPU number goes into any chapter until I have reviewed the raw files.

Two of the four items depend on permissions the previous pod did not give: locking graphics clocks (nvidia-smi -lgc was refused, exit 4) and GPU performance counters (ERR_NVGPUCTRPERM). The other two need no special permission. That shapes the order below, and it is why the instance choice in Section 2 comes before anything is rented.
Pod time should be spent running things, not writing them. Do all of this first, push it, and record the commit hash. Each item is its own commit.

1a. P1 race test, harness change. In 125_bench_lt_projection.cu the capture and two-stream test runs on regs[1] (D1) only. Keep the existing capture JSON object exactly as it is, because the frozen evaluator reads it. Add a second, separate object (for example capture_p1) with the same fields measured on regs[0] (P1), including two_stream_workspace_bytes_needed and two_stream_workspace_exercised. Do not change the evaluator. The workspace belongs to the pair (plan, stream) by design (120_lt_gemm_core.hpp, ws_ keyed by key and stream), so each stream gets its own 32 MiB allowance; the test checks that this design holds when a workspace is really used.
- Run 124_lt_self_test.cc (76 checks) and the mutation suite for what the stub can express. If the CPU stub cannot express a workspace race, say so in the commit message instead of faking one.
- Compile for sm_90 with -Xptxas -v; it must still exit 0.
1b. A sensitivity control for that test (exploratory only). A passing race test proves little unless the same test can fail. Add a build-time switch, off by default and absent from the production build, that keys the workspace by plan only (wk = key, not (key, stream)), so two streams share one. Build it as a separate binary, run it only in the exploratory directory, and never feed it to a collector. Report what happens without predicting it: if it produces mismatches, the test has shown sensitivity; if it does not, the test could not detect a race on this device and the P1 pass is weaker evidence than it looks, and you say exactly that.

1c. Remat help, tie and lose workloads. Implement as one clearly labelled change, under its own heading in FIXES-posthoc3.md. Contract, from Chapter 42 Section 42.7.2:
- workloads remat_help, remat_tie, remat_lose with the graphs in that section (every input full-size for tie and lose);
- three plans per graph: the compiler's choice (auto), forced recompute, forced materialise, selected by a generator flag --remat=auto|force|never;
- hand-written twins, if feasible; if not, say that no twin exists;
- forced plans keep every legality check (never clone a reduction or the output, cone-size limit, clone budget, interpreter comparison);
- auto must be byte-identical to whichever forced plan the rule selects;
- run the CPU shim and the held-out set first, add mutations for each new path, and report counts. The registered predictions stay as written: ratio of forced recompute to forced materialise at n = 2^26 is about 0.71 for help (band 0.65 to 0.85), within 0.97 to 1.03 for tie, above 1 for lose. If this proves too large, say so and defer it. Do not rent a pod for this item alone.
1d. Fix the Nsight Compute command. The earlier request listed --source-folding-level, which the installed CLI rejects. Remove it from every script. Keep --set full, --import-source yes, --launch-skip, --launch-count 1, -k regex: and default --clock-control base. Use an ncu at least as new as the nsys you use, and record both versions.

1e. Deferred unless trivial: controlled first-call timing, the cold-L2 P1 view and the torch_bf16 context arm. If you do not build them, say so again; do not build them in a hurry.

When Stage 0 is pushed, send me the hash. Do not rent a pod until it exists.
The previous instance granted neither clock locking nor counters, so renting the same kind again will repeat the result. Requirements for the clock and counter items:
- an H100 SXM, the same GPU as before, so the new results are comparable. A different GPU is a different device and its results go in their own labelled directory;
- root or administrator control inside the instance, ideally a full virtual machine or bare-metal host rather than a shared container;
- the provider's own documentation must say that GPU performance counters can be enabled and that graphics clocks can be locked. I have not verified which providers allow this, so check the documentation first and keep the page you relied on.
If no instance meeting this can be found, run only the items that need no special permission (1a, 1b and 1c) and say that Nsight Compute and the clock-locked rerun remain blocked.
Run these before any benchmark and save every output under $OUT/preflight/. Stop the pod and report if the stated condition for a stage fails; do not work around a permission.
bash
```bash
id; nvidia-smi -q > preflight/nvidia-smi-q.txt
grep -i profil /proc/driver/nvidia/params > preflight/profiling-param.txt     # record it; do not edit it
nvidia-smi -pm 1
nvidia-smi -q -d SUPPORTED_CLOCKS > preflight/supported-clocks.txt
nvidia-smi -lgc 1350,1350 ; echo "exit=$?" > preflight/lock.exit              # use a supported value at or below the sustained clock; record the value
# 60 seconds of the same GEMM load, with TZ=UTC nvidia-smi -lms 100 --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits > preflight/clocks-warm.csv
# then confirm clocks.sm is constant and no power or thermal event is active in nvidia-smi -q -d PERFORMANCE
ncu --section SpeedOfLight ./trivial_kernel   # a one-kernel program; must print metrics, not ERR_NVGPUCTRPERM
```
- Clock lock exits non-zero, or clocks still move: skip the locked A4 rerun entirely. Do not repeat unlocked runs; five already exist.
- The counter smoke test prints ERR_NVGPUCTRPERM: skip Nsight Compute.
- Both fail: run only the stages that need no permission, or stop, and say which.
The order protects the timing evidence from the profiler, which changes clocks and perturbs launches.
1. Build the production binaries and the profile (-lineinfo) binaries separately, as in the earlier requests. Record nvcc, driver, runtime, cuBLASLt and tool versions. Export CUDA_MODULE_LOADING=EAGER.
2. Phase (a) again, plus the P1 race test. Run correctness, identity and capture with the new capture_p1 object, under compute-sanitizer --tool memcheck as before. Report two_stream_workspace_exercised for P1 and the bytes. Then run the control binary from 1b in the exploratory directory, with the same fifty-iteration two-stream loop repeated enough times to give a race a fair chance, and report mismatches per run. Stop if correctness or identity fails (the harness enforces this).
3. Clock-locked timing (only if the lock worked). The same phase (b) as the five earlier runs: sixteen hundred repetitions, six hundred host groups, pinned core, clocks_runN.csv beside each run, the frozen evaluator on each. Five runs. Report all of them, including any the evaluator marks UNDECIDED, and any window that still violates the five percent rule, with its sample count and variation. Do not select, trim or pool.
4. Remat workloads (only if 1c exists). Time the three plans for each graph at n = 2^26 under the same locked clocks (or, if the lock failed, under the unlocked protocol with the clock log, labelled as such). Report the ratios against the registered bands. A result outside a band is a result; do not reinterpret the band.
5. Commit and push all unprofiled evidence now, before any profiler runs. Record the hash.
6. Nsight Systems (only if useful): one capture on the remat workloads, scrubbed environment, derived CSV only, as in the earlier Nsight request.
7. Nsight Compute last (only if counters worked). The five targets from part8_codex_nsight_request.md, in that order: the fused diamond kernel (steady-state launch, found from the nsys trace), an unfused kernel for contrast, the two SGEMM tiles (v2_t128x128 at the large square, v2_t64x128 at 1024), the cuBLASLt kernel for P1, and the D1 decode kernel. Add the remat kernels if time allows. Save --page details, --page raw --csv, the Speed Of Light, Memory Workload Analysis, Occupancy, Warp State Statistics and Source Counters sections, the roofline data, and the tool's rule output verbatim. If a counter result contradicts a statement already in the book, report it unedited; that is the most valuable result. Nsight Compute may change clocks, so run nvidia-smi -rgc afterwards and never time anything after it in this session.
8. Retrieve, scan, stop. Hash every retrieved file, secret-scan raw containers (grep -aEi 'key|token|secret|runpod|credential|password'), commit derived CSV and text only unless a raw container is clean and small, then stop the pod and say so.
Use $REPO/validation/part8/results/h100-session3/ with subdirectories preflight/, race-p1/, lockedclock/, remat/, ncu/, and exploratory/ for the control binary. Append a dated section to FIXES-posthoc3.md; edit nothing already there.

Report: the Stage 0 commit hash and what was and was not built; the instance and the documentation you relied on; every preflight result; per stage what ran and what was skipped and why; for the race test, P1's workspace bytes, whether it was exercised, and the control result; for A4, the per-run verdicts and any still-violating windows; for remat, the ratio per graph against its band; for Nsight Compute, per target the limiter, stall reason, occupancy, throughput percentages, roofline position and the tool's own rule output; every harness defect fixed; every surprise. Then stop the pod.
Decide the budget before renting and write it in the report. Each stage stops on its own failure condition. If the instance cannot provide what Section 2 requires, the right outcome is a short session that runs the permission-free stages and says what stayed blocked, not a long one that repeats the earlier refusals.