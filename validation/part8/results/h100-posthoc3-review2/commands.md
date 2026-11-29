# Reproduction commands

These commands are transcribed from the tool invocations; captured stdout/stderr files remain exact. Start in `/workspace/review2` with the repository checked out at b4200c0 and CUDA 12.8.93. CPU 3 must be permitted by the container's affinity mask.

```bash
cd repo
g++ -std=c++17 -O2 docs/part8/code/114_hammer_gemm_codegen.cc -o ../gemm_codegen
../gemm_codegen --out ../gen
nvcc -std=c++17 -O3 -arch=sm_90 -Idocs/part8/code -I../gen \
  docs/part8/code/125_bench_lt_projection.cu -lcublasLt -ldl -Xptxas -v -o ../bench_lt
cd ..
CUDA_MODULE_LOADING=EAGER ./bench_lt --phases correctness,identity,capture \
  --json evidence/results_lt_a_final.json --cpu 3
```

Memory checking and profiling ran at 6646e71, before the host-only JSON precision correction:

```bash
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

Raw profiler containers must stay out of the public archive. The captured safe CSV contains only the selected kernel names, geometry and resource fields.

Timing used the b4200c0 binary, after compilation, profiling and installation activity ended:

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
  --lt evidence/results_lt_a_final.json --lt-timing evidence/results_lt_b.json \
  --clocks evidence/clocks.csv --out evidence/lt-verdicts.md
```

The independent FP32/TF32 harness ran after the projection process finished:

```bash
git clone --depth 1 --branch v4.3.2 https://github.com/NVIDIA/cutlass.git cutlass
cd repo
nvcc -std=c++17 -O3 -arch=sm_90 -Idocs/part8/code -I../gen \
  -DHAMMER_WITH_CUTLASS -I../cutlass/include docs/part8/code/113_bench_gemm.cu \
  -lcublas -lcublasLt -Xptxas -v -o ../bench_gemm
cd ..
CUDA_MODULE_LOADING=EAGER ./bench_gemm \
  --shapes 1024x1024x1024,2048x2048x2048,4096x4096x4096,2048x14336x4096,1x14336x4096,16x14336x4096 \
  --reps 20 --json evidence/results_gemm.json
```

The actual GEMM compile occurred before projection timing; its execution occurred afterward. The final GEMM exit status was **1** because three TF32 rows failed correctness. Do not replace that exit status with success when reproducing the run.
