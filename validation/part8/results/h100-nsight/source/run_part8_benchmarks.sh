#!/usr/bin/env bash
# run_part8_benchmarks.sh -- build, self-check, and run every Part 8 benchmark on a GPU host.
#
#   ARCH=sm_90 ./run_part8_benchmarks.sh                    # H100
#   ARCH=sm_80 ./run_part8_benchmarks.sh                    # A100
#   ARCH=sm_100 ./run_part8_benchmarks.sh                   # B200 (needs CUDA >= 12.8; the book's sm_90a binaries do not run there)
#   CUTLASS=/path/to/cutlass/include ARCH=sm_90 ./run_part8_benchmarks.sh   # adds the CUTLASS GEMM rows
#
# Order: generate -> CPU-shim correctness -> build -> GPU runs -> tables.
# The CPU-shim check is a hard gate (nothing runs on the GPU if it fails). After that a failing harness does NOT stop
# the script: each step's exit code goes to $OUT/status.txt and the collector always runs, so one failing row (a
# CUTLASS kernel, a cuTile import) never discards the other results. A non-zero status is data, not a reason to stop.
# Results land in $OUT (default results/<host>-<UTC time>). Nothing is written outside it except build products.
set -uo pipefail
cd "$(dirname "$0")"
ARCH="${ARCH:-sm_90}"
OUT="${OUT:-results/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)}"
SIZES="${SIZES:-65536,1048576,16777216,67108864}"
GEMM_SIZES="${GEMM_SIZES:-1024,2048,4096}"
REPS="${REPS:-100}"
mkdir -p "$OUT" build generated
: > "$OUT/status.txt"
step() { local name="$1"; shift; "$@"; local rc=$?; echo "$name exit=$rc" | tee -a "$OUT/status.txt"; return 0; }
gate() { "$@" || { echo "GATE FAILED: $*" | tee -a "$OUT/status.txt"; exit 1; }; }

{
  echo "date_utc: $(date -u +%FT%TZ)"; echo "host: $(hostname)"; echo "arch: $ARCH"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"; echo "git_dirty: $(git status --porcelain 2>/dev/null | wc -l)"
  nvidia-smi; nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,persistence_mode --format=csv
  nvcc --version; g++ --version | head -1; python3 --version
} > "$OUT/environment.txt" 2>&1

echo "== 1/6 generate"
gate g++ -std=c++17 -O2 -I. 110_hammer_bench_codegen.cc -o build/hammer_bench_codegen
gate g++ -std=c++17 -O2 -I. 114_hammer_gemm_codegen.cc -o build/hammer_gemm_codegen
# --v1-sizes: one Chapter 18 plan per benchmark size, so no size silently loses its v1 row (claim C3), plus the two probe
# sizes. The list is de-duplicated (a repeated size would generate two plans with the same name and fail to compile).
V1SIZES="$(printf '%s\n' ${SIZES//,/ } 256 259 | sort -un | paste -sd, -)"
rm -rf generated build/shim_generated; mkdir -p generated
rm -f build/bench_cuda build/bench_gemm build/shim_test build/gemm_shim_test   # never run a binary left over from an earlier build
gate build/hammer_bench_codegen --out generated --v1-sizes "$V1SIZES" > "$OUT/codegen.txt"; cat "$OUT/codegen.txt"
gate build/hammer_gemm_codegen --out generated > "$OUT/gemm_codegen.txt"; cat "$OUT/gemm_codegen.txt"

echo "== 2/6 CPU-shim correctness (must pass before any GPU time is spent)"
gate build/hammer_bench_codegen --out build/shim_generated --v1-sizes 256,259,4096,4099 > /dev/null
gate g++ -std=c++17 -O2 -pthread -I. -Ibuild/shim_generated 112_shim_test.cc -o build/shim_test
build/shim_test | tee "$OUT/shim_test.txt"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "GATE FAILED: shim_test" | tee -a "$OUT/status.txt"; exit 1; }
gate g++ -std=c++17 -O2 -pthread -I. -Igenerated 115_gemm_shim_test.cc -o build/gemm_shim_test
build/gemm_shim_test | tee "$OUT/gemm_shim_test.txt"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "GATE FAILED: gemm_shim_test" | tee -a "$OUT/status.txt"; exit 1; }

echo "== 3/6 build GPU harnesses for $ARCH"
step build_cuda nvcc -std=c++17 -O3 -arch="$ARCH" -I. -Igenerated 111_bench_cuda.cu -o build/bench_cuda
GEMM_FLAGS=""
if [[ -n "${CUTLASS:-}" ]]; then GEMM_FLAGS="-DHAMMER_WITH_CUTLASS -I$CUTLASS"; fi
step build_gemm nvcc -std=c++17 -O3 -arch="$ARCH" -I. -Igenerated $GEMM_FLAGS 113_bench_gemm.cu -lcublas -lcublasLt -o build/bench_gemm

echo "== 4/6 CUDA harness"
if [[ -x build/bench_cuda ]]; then
step cuda_harness bash -c "build/bench_cuda --sizes \"$SIZES\" --reps \"$REPS\" --json \"$OUT/results_cuda.json\" | tee \"$OUT/cuda_run.txt\"; exit \${PIPESTATUS[0]}"
else echo "cuda_harness exit=SKIPPED (build_cuda failed)" | tee -a "$OUT/status.txt"; fi

echo "== 5/6 GEMM harness"
if [[ -x build/bench_gemm ]]; then
step gemm_harness bash -c "build/bench_gemm --sizes \"$GEMM_SIZES\" --reps 20 --json \"$OUT/results_gemm.json\" | tee \"$OUT/gemm_run.txt\"; exit \${PIPESTATUS[0]}"
else echo "gemm_harness exit=SKIPPED (build_gemm failed)" | tee -a "$OUT/status.txt"; fi

echo "== 6/6 Python harness (torch eager / torch.compile / Triton / cuTile)"
if python3 -c "import torch" 2>/dev/null; then
  step python_harness bash -c "python3 116_bench_python.py --sizes \"$SIZES\" --reps \"$REPS\" --json \"$OUT/results_python.json\" 2>&1 | tee \"$OUT/python_run.txt\"; exit \${PIPESTATUS[0]}"
else
  echo "torch is not installed here: Python rows skipped" | tee "$OUT/python_run.txt"
fi

PY_ARG=""; [[ -f "$OUT/results_python.json" ]] && PY_ARG="--python $OUT/results_python.json"
CU_ARG=""; [[ -f "$OUT/results_cuda.json" ]] && CU_ARG="--cuda $OUT/results_cuda.json"
GE_ARG=""; [[ -f "$OUT/results_gemm.json" ]] && GE_ARG="--gemm $OUT/results_gemm.json"
step collect python3 117_collect_results.py $CU_ARG $PY_ARG $GE_ARG --out "$OUT/part8_tables.md"
echo; echo "exit statuses (a non-zero status means some rows failed; the JSON still holds every row):"; cat "$OUT/status.txt"
echo "done: $OUT"
