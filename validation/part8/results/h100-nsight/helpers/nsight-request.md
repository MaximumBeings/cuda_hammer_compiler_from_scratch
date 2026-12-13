Repo: github.com/MaximumBeings/cuda_hammer_compiler_from_scratch, from the current published head. $REPO is your checkout. Ground rules from part8_codex_posthoc3_gpu_request.md Section 0 apply: real output only, no tolerance or gate is loosened, hammer_core.hpp / hammer_backend_v1.hpp untouched, exploratory runs kept out of every collector.

This is profiling for explanation, not a benchmark. Profiler overhead distorts timing, so no profiled run is ever used as a performance number. Timing claims come only from the unprofiled harness runs already on record. The appendix will use these reports to show how to find a bottleneck in kernels the reader already knows, and will say so.

Run this after (or in the same pod session as) the Chapter 42 stable-clock rerun, but in its own directory: $REPO/validation/part8/results/h100-nsight/. Do not mix it into h100-posthoc3-stableclock/.
1. Every profiler starts in a scrubbed environment: env -i PATH="$PATH" HOME=/tmp/nsysh LD_LIBRARY_PATH="$LD_LIBRARY_PATH" .... The same for ncu.
2. Before any commit, grep -aEi 'key|token|secret|runpod|credential|password' every raw report (.nsys-rep, .ncu-rep, .sqlite). If anything matches, do not commit that container; publish the derived CSV only. Never bypass push protection.
3. Prefer committing derived CSV and text (nsys stats, ncu --csv, ncu --page details text) and keep the raw containers out of git unless they are clean and under 20 MB each.
4. Record tool versions (nsys --version, ncu --version), driver, CUDA runtime, GPU clocks state, and whether ncu needed --clock-control changed. Use ncu's default --clock-control base for the main set so counters are reproducible, and say so. If the pod refuses counter access (ERR_NVGPUCTRPERM), keep the exact error and stop that half; do not work around it.
bash
```bash
cd $REPO/docs/part8/code
g++ -std=c++17 -O2 -I. 110_hammer_bench_codegen.cc -o /tmp/p8cg && /tmp/p8cg --out /tmp/p8gen --v1-sizes 4096
# add -lineinfo so ncu can attribute to source lines; keep -O3 (this is the production code)
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90 -I. -I/tmp/p8gen 111_bench_cuda.cu -o /workspace/hammer/bench_cuda_li
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90 -I. -I/tmp/p8gen 113_bench_gemm.cu -lcublas -lcublasLt -o /workspace/hammer/bench_gemm_li
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90 -I. -I/tmp/p8gen 125_bench_lt_projection.cu -lcublasLt -o /workspace/hammer/bench_lt_li
```
-lineinfo is the only difference from the benchmark builds; say in the report that profiled binaries are a separate build.
Three captures, each with --trace=cuda,nvtx,osrt and --sample=none (keep the capture small), each a short run (few reps) so the report is readable. Use --stats=false and extract tables afterwards.
bash
```bash
S="env -i PATH=$PATH HOME=/tmp/nsysh LD_LIBRARY_PATH=$LD_LIBRARY_PATH nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true"
# A. the Chapter 41 diamond, generated plans and hand twin, at the registered size
$S -o $OUT/nsys_diamond /workspace/hammer/bench_cuda_li --sizes 16777216 --reps 20 --warmup 5 --workloads diamond
# B. a chain where launch gaps matter (many small kernels)
$S -o $OUT/nsys_chain8 /workspace/hammer/bench_cuda_li --sizes 1048576 --reps 20 --warmup 5 --workloads chain8
# C. the Chapter 42 projection: cuBLASLt vs the hand-written path, P1/D1/D2 (identity phase is the shortest representative run)
$S -o $OUT/nsys_lt_identity /workspace/hammer/bench_lt_li --phases identity --cpu <core>
```
For each report produce, with nsys stats --report <name> --format csv: cuda_gpu_kern_sum, cuda_gpu_trace, cuda_api_sum, cuda_gpu_mem_time_sum, cuda_gpu_mem_size_sum, osrt_sum.

Then compute and report (derived, from cuda_gpu_trace): for A and B, the gap between consecutive kernel end and next kernel start (min / median / max, per workload plan) and the fraction of the capture's GPU timeline that is idle. This is the number the appendix needs for the "tiny kernels / launch gaps" bottleneck class. State plainly which plan each kernel name belongs to.
Profile one kernel instance per target, after warmup, using --launch-skip/--launch-count or -k regex: so the capture is a single steady-state launch, not the first (cold) one. Always --set full for the main capture and --import-source yes --source-folding-level 1 so source/SASS correlation is saved. Record exactly which launch was captured.

Targets (this is the order of usefulness for the appendix; do them in this order and stop if time runs short):
1. Memory-bound, fused: the generated fused diamond output kernel from the Chapter 41 default plan (large N). Expected shape: high DRAM throughput, low SM throughput. Report only what the tool prints.
2. Memory-bound, unfused: one of the unfused plan's kernels (the elementwise stage), for the contrast.
3. Compute-side GEMM: v2_t128x128 at 4096³ and v2_t64x128 at 1024³ from bench_gemm_li (--shapes 4096x4096x4096 and --shapes 1024x1024x1024, --reps 3). These are the tiles whose registers/spills Chapter 41 already reports, so the occupancy section and the register/spill lines can be cross-checked against ptxas -v.
4. Library kernel: the cuBLASLt kernel chosen for P1 in bench_lt_li (--phases identity). Do not interpret; the appendix will show its roofline position next to the hand tile's.
5. Latency-bound tiny kernel (decode): the D1 (M=1) cuBLASLt kernel, to show a kernel whose limiter is latency/launch, not throughput.
For each target save, as text/CSV: --page details (all sections), --page raw --csv, the Speed Of Light section, Memory Workload Analysis (DRAM/L2/L1 throughput), Warp State Statistics (the stall-reason breakdown), Occupancy, Launch Statistics, Roofline chart data (--section SpeedOfLight_RooflineChart), and Source Counters. Also save the rule output (ncu's own "Estimated Speedup" / OPT lines) verbatim. Do not rewrite or prune what the tool says.
bash
```bash
N="env -i PATH=$PATH HOME=/tmp/nsysh LD_LIBRARY_PATH=$LD_LIBRARY_PATH ncu --set full --import-source yes --source-folding-level 1 --launch-skip <k> --launch-count 1 -k regex:<name> -f"
```
Find <k> from the nsys cuda_gpu_trace so the captured instance is a warmed steady-state one; write it in the report.
Report, for each of the five ncu targets, the following in plain terms from what the tool printed: which of ncu's headline limits it reports (compute, memory, latency), the dominant warp stall reason, achieved occupancy versus theoretical and what limits it (registers, shared memory, block size), the DRAM/L2/L1 throughput percentages, the roofline position (above/below the memory or compute ceiling), any rule the tool raised with its estimated speedup, and any spill/local-memory traffic. If the tool's classification contradicts what the book already claims (for example the book calls the fused diamond bandwidth-bound and ncu says otherwise), that is the most valuable result in this request; report it unedited and do not try to reconcile it.
1. Everything under $REPO/validation/part8/results/h100-nsight/: raw .nsys-rep / .ncu-rep only if the secret scan is clean and sizes are reasonable, always the derived CSV/text; the exact command lines (scrubbed); tool and driver versions; the secret-scan result; any ERR_NVGPUCTRPERM-style refusal verbatim.
2. A short report: per target, the limiter, stall reason, occupancy numbers, throughput percentages, roofline position, rule output, and the gap statistics from Section 2, all copied from tool output. List every surprise and any place the tool disagreed with the book's existing claims. List what you could not capture and why.
3. Do not write any number into the book. I draft Appendix G from your raw files after reviewing them.
4. Stop the pod when finished and say so.