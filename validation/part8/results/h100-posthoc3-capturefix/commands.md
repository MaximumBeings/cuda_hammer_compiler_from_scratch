# Reproduction commands for the guard-corrected run

Executed from `/workspace/capturefix`, repository revision **82f6588**, CUDA 12.8.93. These are transcribed commands; captured output remains exact in `evidence/`.

```bash
cd repo
mkdir -p ../gen
g++ -std=c++17 -O2 docs/part8/code/114_hammer_gemm_codegen.cc -o ../codegen
../codegen --out ../gen
nvcc -std=c++17 -O3 -arch=sm_90 -Idocs/part8/code -I../gen \
  docs/part8/code/125_bench_lt_projection.cu -lcublasLt -ldl -Xptxas -v -o ../bench_lt
cd ..
CUDA_MODULE_LOADING=EAGER ./bench_lt --phases correctness,identity,capture \
  --json evidence/results_lt_a.json --cpu 3
CUDA_MODULE_LOADING=EAGER compute-sanitizer --tool memcheck --error-exitcode 99 \
  ./bench_lt --phases correctness,identity,capture \
  --json evidence/results_lt_memcheck.json --cpu 3
mkdir -p private-profile /tmp/hammer-nsys-home
env -i PATH="$PATH" HOME=/tmp/hammer-nsys-home LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
  CUDA_MODULE_LOADING=EAGER HAMMER_PROFILE_RANGES=1 \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
  -o private-profile/identity ./bench_lt --phases identity \
  --json evidence/results_lt_profile.json --cpu 3
```

Only after compilation, memory checking, profiling and installation finished:

```bash
TZ=UTC nvidia-smi -lms 100 --query-gpu=timestamp,clocks.sm \
  --format=csv,noheader,nounits > evidence/clocks.csv &
clock_pid=$!
TZ=UTC nvidia-smi -l 1 --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm \
  --format=csv > evidence/telemetry.csv &
telemetry_pid=$!
CUDA_MODULE_LOADING=EAGER ./bench_lt --phases latency,host,incumbent \
  --json evidence/results_lt_b.json --cpu 3 --reps 200 --host-groups 600
kill "$clock_pid" "$telemetry_pid"
python3 repo/docs/part8/code/117_collect_results.py \
  --lt evidence/results_lt_a.json --lt-timing evidence/results_lt_b.json \
  --clocks evidence/clocks.csv --out evidence/lt-verdicts.md
```

In this revision the last `bench_lt` command **automatically runs identity and full capture/replay before timing**, even though the phase list does not explicitly name them. Both sections are present in its JSON. The publication verifier requires that evidence.

Raw profiler containers must remain outside the public archive. The recorded safe CSV contains selected kernel identity/geometry fields; it is checked independently. CPU core 3 must be permitted on the target host. GPU and library results apply to the captured environment rather than every device or library release.
