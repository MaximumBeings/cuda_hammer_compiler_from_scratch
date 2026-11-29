# CUDA Hammer: a tensor compiler in C++

Source for the [published book](https://maximumbeings.github.io/cuda_hammer_compiler_from_scratch/).

Part 8 (Chapters 35–42) includes the original three full H100 benchmark runs against hand CUDA, Triton, `torch.compile`, cuTile, cuBLAS, cuBLASLt and CUTLASS. Raw JSON, logs, system information and tested sources are under `validation/part8/results/h100-sxm/`. The tables preserve failures and are checked against their specific dataset by `python3 tools/verify_part8.py`. Chapter 41 is post-hoc: it adds a rematerialization pass for the one workload that lost (`diamond`) and a faster FP32 GEMM kernel, validated on a CPU shim, a mutation suite and `ptxas`, with a prediction registered before any GPU run; three fresh H100 runs now pass C8 and measure the GEMM improvement. The new dataset is `validation/part8/results/h100-posthoc/`; original results remain unchanged. Chapter 42 records a bounded experiment for one BF16 model projection (a cuBLASLt dispatcher, a BF16 checker that is itself tested against eight deliberately wrong implementations, a 64x128 SGEMM tile and a rematerialization boundary test) whose CPU stage is recorded under `validation/part8/posthoc3-2026-11-29/`; its H100 execution is recorded under `validation/part8/results/h100-posthoc3/`, including passed correctness/identity checks, unresolved overhead controls and retained failures.

## Build and verify the documentation

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-docs.txt
python3 tools/build_diagrams.py
python -m mkdocs build --strict
python3 tools/verify_book.py --site site
python3 tools/verify_site_links.py --site site
python3 tests/publication_regressions.py
python3 tests/validation_coverage.py
python3 tools/validate_host.py --jobs 3
python3 tools/validate_host.py --jobs 3 --sanitize --log-dir validation/host-sanitized
```

The sources in `docs/part*/code/` and `docs/appendix/code/` are standalone lessons. Their listings are embedded in the corresponding Markdown pages; change both together. Host examples use C++17, with the additional compile/link flags documented in each lesson. JIT examples need a working compiler at runtime and POSIX dynamic loading.

`validation/accuracy-fixes/` records the technical review, fresh test results, dependency limitations and GPU validation scripts. Compiler acceptance, CPU-reference agreement and actual GPU execution are different forms of evidence. Historical output is identified separately from fresh measurements.

## GPU correctness checks

```sh
python3 tools/validate_gpu.py --arch sm_80 --sanitize --log-dir /tmp/hammer-gpu-check
python3 validation/accuracy-fixes/gpu_case_validation.py
compute-sanitizer --tool memcheck python3 validation/accuracy-fixes/gpu_case_validation.py
```

The first runner needs a Linux NVIDIA GPU, CUDA toolkit and Compute Sanitizer. The Python attention/dot checks additionally need compatible PyTorch, Triton and NumPy. `sm_80` matches the tested A100; `sm_86` is appropriate for the A10; select the architecture matching your actual GPU. A skipped or unavailable device test is not a pass. Large framework case-study dependencies are not required for building the documentation.

## Publishing

Pushes to `main` run the strict publication checks, all 78 sanitized host drivers and focused regressions on Linux and macOS before deploying. This CI workflow does not run CUDA workloads. For a manual fallback after the applicable checks:

```sh
python -m mkdocs gh-deploy --strict
```

The diagram builder is idempotent. All illustrations share a 760-unit deep-blue canvas, accessible labels and responsive full-width embeds. They describe contracts and data flow, not fabricated performance measurements.

Validation coverage is defined by `tools/book-manifest.json`. Update it deliberately when adding or removing a lesson; validators fail on missing, extra or empty input sets. This prevents a missing checkout from being reported as a successful zero-test run.

For a fresh machine, follow [Getting Started](docs/getting-started.md), including separate driver/toolkit and optional framework steps. GPU validation uses a new empty log directory per run; it never overwrites the archived A100 evidence. Run one GPU validation at a time because the lesson drivers use fixed `/tmp/hammer_ch18_*` paths.

Linked diagrams open in an accessible overlay on the same page. Use Close, Escape or the backdrop to return to the chapter. The viewer also works after instant navigation between chapters.
