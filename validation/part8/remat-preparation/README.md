# Rematerialization CPU preparation

No cloud resource is created by these commands. There are no GPU execution results here. The nine generated CUDA sources, hand twins and timing plan await review and a separate hardware request.

Preparation translation units include the unchanged book generator (110), CUDA harness (111), hand helpers and runtime. Chapters and their listed sources remain byte-identical; this resolves the user's no-chapter-edit requirement without weakening the publication verifier. The new generator exposes the requested --remat switch and calls the actual rematerialization pass and CUDA emitter. It does not maintain a fork of them.

Run from the repository root (C++17 host compiler required):

```bash
mkdir -p /tmp/hammer-remat/legacy /tmp/hammer-remat/generated
c++ -std=c++17 -O1 -Idocs/part8/code docs/part8/code/110_hammer_bench_codegen.cc -o /tmp/hammer-remat/legacy-generator
/tmp/hammer-remat/legacy-generator --out /tmp/hammer-remat/legacy --v1-sizes 256,259,4096,4099
c++ -std=c++17 -O1 -Idocs/part8/code validation/part8/remat-preparation/generator.cc -o /tmp/hammer-remat/generator
python3 validation/part8/remat-preparation/build_registry.py --generator /tmp/hammer-remat/generator --out /tmp/hammer-remat/generated
python3 validation/part8/remat-preparation/build_hand_registry.py --out /tmp/hammer-remat/generated
c++ -std=c++17 -O1 -pthread -Idocs/part8/code -Ivalidation/part8/remat-preparation -I/tmp/hammer-remat/generated -I/tmp/hammer-remat/legacy validation/part8/remat-preparation/shim_test.cc validation/part8/remat-preparation/interpreter.cc -o /tmp/hammer-remat/shim
/tmp/hammer-remat/shim
python3 validation/part8/remat-preparation/test_cli.py --generator /tmp/hammer-remat/generator
python3 validation/part8/remat-preparation/test_identity.py
python3 validation/part8/remat-preparation/test_evaluator.py
python3 validation/part8/remat-preparation/mutations.py --gen /tmp/hammer-remat/generated --old-gen /tmp/hammer-remat/legacy --jobs 3
```

The generator can also emit any single mode: `generator --out DIR --remat=auto`, `--remat=force`, or `--remat=never`. All nine headers have canonical symbol names, so byte-identity checks are literal comparisons. Namespaces isolate genuinely different sources; identical sources use namespace aliases, because NVCC's pragma-once handling otherwise discards a second identical header. All nine files are still emitted and compared before registry publication.

Compile (do not execute) the CUDA harness on a CPU machine with nvcc:

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -Xptxas -v -Idocs/part8/code -Ivalidation/part8/remat-preparation -I/tmp/hammer-remat/generated -I/tmp/hammer-remat/legacy validation/part8/remat-preparation/bench_remat.cu -o /tmp/hammer-remat/bench-remat
```

For ASan/UBSan host checks, add `-fsanitize=address,undefined -fno-sanitize-recover=all` to the C++ compile/link command. `models_test.cc`, `workloads_test.cc` and `legality_test.cc` each compile independently with `-Idocs/part8/code`. `timing_test.cc` is a standalone synthetic test of the actual ABBA helper, not a CPU performance benchmark.

The ratio evaluator accepts a JSON object with `n` equal to 67108864 and `ratios` containing exactly `remat_help`, `remat_tie`, `remat_lose` numeric ratios. `python3 evaluate_ratios.py INPUT.json` reports inside/outside without changing LT evaluation. Its tests use synthetic values only. See TIMING_PLAN.md before any later GPU run; retain all raw timing samples and a clock log.
