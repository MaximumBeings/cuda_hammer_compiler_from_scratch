#!/bin/bash
set -eu
nvcc --version > /out/nvcc-version.log
g++ --version > /out/gxx-version.log
for variant in production profile control; do
  extra=()
  if [ "$variant" = profile ]; then extra=(-lineinfo); fi
  if [ "$variant" = control ]; then extra=(-DHAMMER_EXPLORATORY_SHARED_WORKSPACE); fi
  nvcc -std=c++17 -O3 -arch=sm_90 -Xptxas -v -I/r/docs/part8/code -I/gen -I/opt/cublas-headers "${extra[@]}" /r/docs/part8/code/125_bench_lt_projection.cu -l:libcublasLt.so.12 -ldl -o /tmp/bench-lt-$variant > /out/sm90-$variant.log 2>&1
  echo 0 > /out/sm90-$variant.exit
 done
set +e
/tmp/bench-lt-control --phases latency > /out/control-timing-gate.log 2>&1
result=$?
set -e
echo "$result" > /out/control-timing-gate.exit
test "$result" = 2
grep -q 'refuses all timing phases' /out/control-timing-gate.log
printf 'PASS: three sm_90 builds; exploratory timing gate rejects before any GPU access\n'
