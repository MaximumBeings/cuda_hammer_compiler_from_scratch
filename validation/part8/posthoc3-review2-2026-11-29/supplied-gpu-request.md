# Codex request: Part 8, Chapter 42 (BF16 stage 0) — verify the CPU stage, then run the GPU stage in the registered order

Book: **CUDA Hammer: A Tensor Compiler in C++**, Part 8. Repo: `github.com/MaximumBeings/cuda_hammer_compiler_from_scratch`. Base commit: **`cdad8bc`**. `$REPO` is your checkout.
Apply `part8_posthoc3.patch` (or extract `part8_posthoc3_bundle.tar.gz` at `$REPO`) and check `git status`. Nothing under `$REPO/validation/part8/results/` is touched by the patch. The CPU-stage evidence is under `$REPO/validation/part8/posthoc3-2026-11-29/` (read its `README.md` first).

The authoritative description of what is being tested, with every acceptance criterion and prediction, is **`$REPO/docs/part8/42-one-projection-two-regimes-one-dtype-the-bf16-stage-0-plan.md`** (Sections 42.1 to 42.9). This request only says how to run it.

## 0. Ground rules

1. **Every number must be real program output.** Nothing in this request or in Chapter 42 is a result. If a criterion is not met, that is the result.
2. **Fix harness bugs, never loosen a tolerance or a gate.** Tolerances: CUDA/Python `2e-5` (`$REPO/docs/part8/code/bench_common.hpp` `kTolerance`, `116_bench_python.py` `TOL`), GEMM FP32 `1e-4`, TF32 `1e-2`, and the BF16 rule `|out-ref| <= ulp_bf16(ref) + gamma_K*S`, `u = 2^-23`, in `$REPO/docs/part8/code/122_bf16_reference.hpp`. Never drop a failing row.
3. Do **not** edit `$REPO/docs/part8/code/hammer_core.hpp` or `hammer_backend_v1.hpp` (byte-checked copies of Chapter 18). That fusion pass reads out of bounds on any binary node whose two operands are the same value (`y = t*t`, `y = a*a`); the generator now refuses that pattern structurally (`hasSelfUse`, see `codegen.txt` and `codegen-sanitized.txt`). Leave both as they are.
4. **Do not change the registered criteria A1 to A8 or the registered predictions** in Chapter 42 (Sections 42.5 and 42.7). They were written before any GPU time. If one turns out to be wrong, report that; do not edit it.
5. **`$REPO/docs/part8/code/125_bench_lt_projection.cu` has never run on a GPU.** Expect the first run to expose harness defects. A harness defect is fixed on the CPU stub path first (`124_lt_self_test.cc`) where it can be, logged, and the run repeated. A *library* behaviour that contradicts a hypothesis (round-to-nearest-even stores, which small-alignment shapes are served, which algorithm is chosen) is a **finding**, not a bug.
6. **Stop rule.** If the correctness or identity phase fails, run nothing else (`125` enforces this itself). Report and stop.
7. Log every change you make in `$REPO/validation/part8/results/FIXES-posthoc3.md`.
8. **Profiler hygiene.** The previous `nsys` capture stored a cloud credential in its process metadata and GitHub rejected the push. Start every profiler with a scrubbed environment (`env -i PATH="$PATH" HOME=/tmp/nsysh LD_LIBRARY_PATH="$LD_LIBRARY_PATH" nsys ...`), `grep -aEi 'key|token|secret|runpod|credential|password'` the raw reports before committing, publish derived CSV only, keep raw containers out of git if anything is found. Do not bypass push protection.
9. Exploratory runs (other M values, other shapes, anything not named below) go in `$REPO/validation/part8/results/h100-posthoc3-exploratory/`, are never fed to a collector, and are labelled exploratory.

## 1. What changed (all paths from `$REPO`)

| file | change |
|---|---|
| `docs/part8/code/120_lt_gemm_core.hpp` | new: descriptor, true-alignment, plan key, cache, `Dispatcher<Backend>` (no CUDA). Failed allocations and API errors are never cached; nothing is created while a stream is being captured |
| `docs/part8/code/121_lt_gemm_cublaslt.cuh` | new: the real cuBLASLt backend (`CublasLtBackend`, `build_lt_plan`). `run()` uses the operand roles from `ltArgs()`; tri-state plan build; `capturing()` |
| `docs/part8/code/122_bf16_reference.hpp` | new: BF16 conversions, 80-bit reference, checker, 13 fixtures (cancellation is now exact), `exact_sampled_check` for small-integer data at any shape, registered rulings (sign of zero, flush to zero counted) |
| `docs/part8/code/123_lt_stub.hpp` | new: executing, bounds-checking CPU stand-in for the library calls, with failure and capture injection |
| `docs/part8/code/124_lt_self_test.cc` | new: 76 CPU checks, including 8 checker mutants and the exact K = 4096 check against 6 wrong implementations |
| `docs/part8/code/125_bench_lt_projection.cu` | new: GPU harness, phases `correctness,identity,capture,latency,host,incumbent` in that order (**compile-checked only**). Any timing phase re-runs identity first in its own process |
| `docs/part8/code/lt_shapes.hpp` | new: the registered shapes |
| `docs/part8/code/110_hammer_bench_codegen.cc` | `rematerializeCheapCones(..., force)`; `planTraffic()`; the held-out set grows from 7 to 13 cases, with help/tie/lose, forced-mode legality, keep-arm semantics, and the self-use guard (`hasSelfUse`) |
| `docs/part8/code/114_hammer_gemm_codegen.cc` | new kernel `v2_t64x128` (config 5 of 5) |
| `docs/part8/code/113_bench_gemm.cu` | `--shapes MxNxK[,MxNxK...]` (replaces `--sizes`); the stdout label is the shape |
| `docs/part8/code/115_gemm_shim_test.cc` | the new tile's shapes and dispatch path |
| `docs/part8/code/117_collect_results.py` | GEMM rows are tabled per `(m, n, k)`; **the frozen evaluator for A1 to A8** (`lt_evaluate`, `--lt`, `--lt-timing`, `--clocks`) with a 30-check synthetic self-test |
| `docs/part8/code/118_mutation_suite.py` | +42 mutations (dispatcher, mapping, checker, failure handling, remat rule, guard, new tile); generator mutations run the generator itself, are measured against an unmutated baseline, and count only on a `FAIL` line |
| `docs/part8/42-...-stage-0-plan.md`, `41-...md`, `mkdocs.yml`, `TABLE_OF_CONTENTS.md`, `README.md`, `docs/index.md`, `docs/validation-status.md`, `tools/verify_part8.py`, `tools/book-manifest.json`, `tests/validation_coverage.py` | Chapter 42 and its wiring; counts 51 pages, 133 sources |

## 2. Before any GPU time (CPU only; stop and report if anything fails)

```bash
cd $REPO/docs/part8/code
python3 117_collect_results.py --self-test                                          # "self-test passed"
g++ -std=c++17 -O2 -I. 110_hammer_bench_codegen.cc -o /tmp/p8cg && g++ -std=c++17 -O2 -I. 114_hammer_gemm_codegen.cc -o /tmp/p8gcg
/tmp/p8cg --out /tmp/p8gen --v1-sizes 256,259,4096,4099 | grep -A15 "held-out"      # "all passed"; help 7/5, tie 7/7, lose 8/9; two "self-use guard" lines
g++ -std=c++17 -O1 -D_GLIBCXX_ASSERTIONS -fsanitize=address,undefined -I. 110_hammer_bench_codegen.cc -o /tmp/p8cgs && /tmp/p8cgs --out /tmp/p8gens --v1-sizes 256,259,4096,4099 | tail -2   # exit 0, no sanitizer report
/tmp/p8gcg --out /tmp/p8gen
g++ -std=c++17 -O2 -pthread -I. 124_lt_self_test.cc -o /tmp/p8lt && /tmp/p8lt | tail -2          # 76 runs, 0 failed
g++ -std=c++17 -O2 -pthread -I. -I/tmp/p8gen 112_shim_test.cc -o /tmp/p8shim && /tmp/p8shim | tail -2   # 138 plan runs, 0 failed
g++ -std=c++17 -O2 -pthread -I. -I/tmp/p8gen 115_gemm_shim_test.cc -o /tmp/p8gshim && /tmp/p8gshim | tail -2   # 160 runs, 0 failed
python3 118_mutation_suite.py --gen /tmp/p8gen --jobs 2                              # 83 mutations, all caught, 2 of them only by a crash (older shim mutations) (about an hour on 2 cores; the shim is thread-heavy, do not use more jobs than cores)
nvcc -std=c++17 -O3 -arch=sm_90 -I. -I/tmp/p8gen -c 125_bench_lt_projection.cu -o /tmp/p8lt.o -Xptxas -v      # exit 0
cd $REPO && python3 tools/embed_part8_listings.py && python3 tools/verify_part8.py && python3 tools/verify_book.py
python3 tests/test_part8_evidence.py && python3 tests/publication_regressions.py && python3 tests/validation_coverage.py
python3 -m mkdocs build --strict
```

## 3. Freeze, then the GPU session (H100, one GPU, persistence mode on)

**3.0 Freeze.** Commit the patch (CPU stage only, no results) and record the commit hash **before** the first GPU run. That hash goes in the report; the registration is the Chapter 42 text at that commit.

**3.1 Environment record.** Save `nvidia-smi -q`, driver, CUDA runtime, `nvcc --version`, cuBLASLt version (`125` prints it), Nsight versions, CPU model, governor and the chosen pinned core. Run `TZ=UTC nvidia-smi -lms 100 --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits > clocks.csv` alongside every timed phase (this exact format and `TZ=UTC` are what the evaluator parses; a second log with power and temperature is welcome but separate). A batch with no usable clock log, or whose SM clock varies by more than five percent inside its window, makes its criterion UNDECIDED. Export `CUDA_MODULE_LOADING=EAGER`.

```bash
cd $REPO/docs/part8/code
/tmp/p8gcg --out /tmp/p8gen
nvcc -std=c++17 -O3 -arch=sm_90 -I. -I/tmp/p8gen 125_bench_lt_projection.cu -lcublasLt -o /workspace/hammer/bench_lt
nvcc -std=c++17 -O3 -arch=sm_90 -I. -I/tmp/p8gen 113_bench_gemm.cu -lcublas -lcublasLt -o /workspace/hammer/bench_gemm   # add -DHAMMER_WITH_CUTLASS -I$CUTLASS/include as in run_part8_benchmarks.sh
```

**3.2 Phase (a): correctness, identity, capture (about 10 minutes).** Criteria A1, A2, A3, A7, A8.

```bash
OUT=$REPO/validation/part8/results/h100-posthoc3 && mkdir -p $OUT
/workspace/hammer/bench_lt --json $OUT/results_lt_a.json --phases correctness,identity,capture --cpu <core> | tee $OUT/lt_a.log
compute-sanitizer --tool memcheck /workspace/hammer/bench_lt --json $OUT/results_lt_a_memcheck.json --phases correctness,identity,capture --cpu <core> | tee $OUT/lt_a_memcheck.log
```

If `results_lt_a.json` has `"stopped": true`, or any `correct`/`bitwise_equal`/`algo_equal`/`kernel_sequence_equal`/`captures_ok` is false, or `fixtures_error` is not 0, **stop and report**. Report `rne_hypothesis` as printed (TESTED_PASS, TESTED_FAIL or UNDECIDED), the aligned fixtures the library refused, and the `two_stream_workspace_exercised` flag. A refusal of an aligned tie fixture is a **finding** (it leaves the rounding hypothesis UNDECIDED); do not make it pass. Also run `nsys` (scrubbed environment) on `--phases identity` and save the per-call kernel names and grids for each of P1, D1, D2 for both arms as derived CSV; A2 requires the same names, not only the same count.

**3.3 Phase (b): timing (about 25 minutes).** Criteria A4, A5, A6.

```bash
/workspace/hammer/bench_lt --json $OUT/results_lt_b.json --phases latency,host,incumbent --cpu <core> | tee $OUT/lt_b.log
```

This process re-runs identity itself before timing and refuses to time if it fails; its JSON carries its own algorithm records, which must equal phase (a)'s. Report, per batch, exactly what the JSON says. For A5 the method is valid only if `method_valid` is true (null interval contains zero or lies within a tenth of a microsecond; the **whole interval** of each calibrated delay's difference lies within 0.15 microseconds of the injected 0.5 and 1.0). If it is false, **A5 is UNDECIDED and says why**; do not adjust the controls. Report the number of void groups. Do not pool batches. **Not implemented in the harness, by design or omission:** the cold-cache P1 view and the `torch_bf16` context arm. Add them only as exploratory (Section 0.9) and say so.

**3.4 Phase (c): shape-aware SGEMM tile (about 15 minutes).** Prediction in Chapter 42 Section 42.7.1: `t(v2_t64x128) / t(v2_t128x128)` at 1024 between 0.60 and 0.85, and a ratio below 0.60 also falsifies it.

```bash
/workspace/hammer/bench_gemm --json $OUT/results_gemm.json --shapes 2048x14336x4096,1024x1024x1024,2048x2048x2048,4096x4096x4096 --reps 20 | tee $OUT/gemm.log
python3 $REPO/docs/part8/code/117_collect_results.py --gemm $OUT/results_gemm.json --out $OUT/gemm_tables.md
nvcc -std=c++17 -O3 -arch=sm_90 -I$REPO/docs/part8/code -I/tmp/p8gen -c $REPO/docs/part8/code/113_bench_gemm.cu -Xptxas -v 2>&1 | grep -A3 "v2_t64x128\|v2_t128x128"   # on the H100 toolchain (CUDA 12.8): report registers, stack and spill bytes of BOTH kernels, without interpreting them
```

Exploratory (separate directory): 768, 1536, 1024x2048x1024, 2048x1024x1024, 1024x1024x4096. Correctness-only ragged cases (1000, 1001, 1022x1030x1024, M in {1, 17, 130}) under `compute-sanitizer --tool memcheck`, once.

**3.5 Phase (d): remat help/tie/lose: BLOCKED, open work.** The generator decides and counts these graphs on the CPU (`codegen.txt`), but they are **not emitted as GPU workloads**: there is no `--remat=auto|force|never` flag, no help/tie/lose workload in the plan registry, no hand-written twin. Do not invent them as part of this run. If you have time after 3.4, you may implement them as a **separate, clearly labelled change** (workloads `remat_help`, `remat_tie`, `remat_lose`; three plans each; forced plans must keep every legality check; `auto` must be byte-identical to whichever forced plan the rule selects), run its CPU shim and mutation tests first, and report it under its own heading. The registered predictions are in Chapter 42 Section 42.7.2.

## 4. Deliverables

1. Everything raw under `$REPO/validation/part8/results/h100-posthoc3/`: every JSON, log, `clocks.csv`, `nvidia-smi -q`, memcheck output, derived nsys CSV, the scrubbed-environment command lines, and a secret scan result. Commit and push.
2. `$REPO/validation/part8/results/FIXES-posthoc3.md`.
3. **Do not write any GPU number into Chapter 42.** The verdicts for A1 to A8 come from the frozen evaluator, run on your raw files, and its table goes in your report unedited:

```bash
python3 $REPO/docs/part8/code/117_collect_results.py --lt $OUT/results_lt_a.json --lt-timing $OUT/results_lt_b.json --clocks $OUT/clocks.csv --out $OUT/lt_verdicts.md
```

   There is no collector for the per-batch numbers of the `lt_projection` JSON yet (the evaluator only decides the criteria); writing one, with the same discipline as `117_collect_results.py`, is the next step. Not implemented in the harness, by omission: first-call (plan creation) timing, the cold-L2 P1 view, and the `torch_bf16` arm.
4. A short report: the freeze commit hash; for each of A1 to A8 whether it was met, not met, or UNDECIDED and why; the per-batch numbers as printed; the algorithm records for P1, D1, D2 and whether they were identical; whether the stores rounded to nearest-even (fixture result); which small-alignment shapes the heuristic served; the 12.8 `ptxas` resources of both SGEMM tiles; the 1024 ratio against its registered band; every harness defect you fixed; every surprise.
5. Stop the pod when finished and say so.
