#!/usr/bin/env python3
"""Part 8 consistency checks. Proves what CAN be proved without a GPU:

  1. hammer_core.hpp and hammer_backend_v1.hpp are byte-for-byte the Chapter 18 compiler (no silent edits).
  2. Every Part 8 source file is present, and the Python files byte-compile.
  3. No chapter reports a GPU number unless a results JSON for it is committed under validation/part8/results/.
     (A "results pending" marker must be present for every results table until its JSON exists.)

It cannot check that logs are genuine; see the Part 8 'what this does not prove' section.
"""
from pathlib import Path
import re, sys, json, hashlib

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "docs/part8/code"
CH18 = ROOT / "docs/part4/code/044_a_full_cuda_program_from_ir_to_gpu_end_to_end.cu"
errors = []


def body(path):
    text = path.read_text().splitlines()
    i = next(k for k, l in enumerate(text) if l.strip() == "#pragma once")
    return "\n".join(text[i + 1:]).strip("\n")


def lines(path, a, b):
    return "\n".join(path.read_text().splitlines()[a - 1:b]).strip("\n")


if body(CODE / "hammer_core.hpp") != lines(CH18, 41, 504):
    errors.append("hammer_core.hpp differs from lines 41-504 of Chapter 18's 044 listing")
if body(CODE / "hammer_backend_v1.hpp") != lines(CH18, 507, 623):
    errors.append("hammer_backend_v1.hpp differs from lines 507-623 of Chapter 18's 044 listing")

required = ["110_hammer_bench_codegen.cc", "111_bench_cuda.cu", "112_shim_test.cc", "113_bench_gemm.cu", "114_hammer_gemm_codegen.cc",
            "115_gemm_shim_test.cc", "116_bench_python.py", "117_collect_results.py", "118_mutation_suite.py", "119_gemm_ablation.cu", "119_gemm_ablation.py",
            "120_lt_gemm_core.hpp", "121_lt_gemm_cublaslt.cuh", "122_bf16_reference.hpp", "123_lt_stub.hpp", "124_lt_self_test.cc", "125_bench_lt_projection.cu", "lt_shapes.hpp", "hand_kernels.cuh", "bench_common.hpp",
            "bench_runtime.hpp", "cuda_shim.hpp", "run_part8_benchmarks.sh"]
for name in required:
    if not (CODE / name).is_file():
        errors.append("missing docs/part8/code/" + name)
for name in ("116_bench_python.py", "117_collect_results.py", "118_mutation_suite.py", "119_gemm_ablation.py"):
    try:
        compile((CODE / name).read_text(), name, "exec")   # syntax check only; writes nothing
    except SyntaxError as exc:
        errors.append("%s does not compile: %s" % (name, exc))

import subprocess
r = subprocess.run([sys.executable, str(ROOT / "tools/embed_part8_listings.py"), "--check"], capture_output=True, text=True)
if r.returncode:
    errors.append("listing embeds: " + r.stdout.strip())

results_dir = ROOT / "validation/part8/results"
results = list(results_dir.glob("**/results_*.json")) if results_dir.exists() else []
for page in sorted((ROOT / "docs/part8").glob("*.md")):
    t = page.read_text()
    # Evidence is scoped to EACH published block, never unlocked by an unrelated GPU's JSON.
    blocks = list(re.finditer(r"<!-- results:(cuda|python|gemm|summary):begin -->\n(.*?)<!-- results:\1:end -->", t, re.S))
    for block in blocks:
        kind, rendered = block.groups()
        sources = re.findall(r"<!-- results-source:([^>]+) -->", rendered)
        if len(sources) != 1:
            errors.append(page.name + ": each results block needs exactly one results-source table path")
            continue
        table = (ROOT / sources[0].strip()).resolve()
        if not table.is_relative_to(results_dir.resolve()) or not table.is_file():
            errors.append(page.name + ": missing or out-of-scope results source")
            continue
        args = {"cuda": ["cuda"], "python": ["cuda", "python"], "gemm": ["gemm"], "summary": ["cuda", "python", "gemm"]}[kind]
        command = [sys.executable, str(CODE / "117_collect_results.py")]
        devices = set()
        for harness in args:
            path = table.parent / ("results_" + harness + ".json")
            try:
                data = json.loads(path.read_text())
                devices.add((data["device"]["name"], data["device"]["cc"], data["device"]["sms"]))
            except (OSError, ValueError, KeyError) as exc:
                errors.append(page.name + ": invalid scoped evidence: " + str(exc))
                continue
            command += ["--" + harness, str(path)]
        if len(devices) != 1:
            errors.append(page.name + ": results block mixes GPUs or lacks device identity")
            continue
        try:
            ledger = json.loads((table.parent / "checksums.json").read_text())
            for harness in args:
                path = table.parent / ("results_" + harness + ".json")
                if ledger.get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
                    errors.append(page.name + ": scoped JSON checksum mismatch: " + path.name)
        except (OSError, ValueError) as exc:
            errors.append(page.name + ": missing or invalid scoped checksum ledger: " + str(exc))
        generated = subprocess.run(command, capture_output=True, text=True)
        if generated.returncode or generated.stdout.strip() != table.read_text().strip():
            errors.append(page.name + ": results source differs from the collector output")
        body = re.sub(r"<!-- results-source:[^>]+ -->\n?", "", rendered).strip()
        if not body or body not in generated.stdout:
            errors.append(page.name + ": displayed results are not verbatim collector output")
    # Generated result blocks alone can contain measurements. All other prose keeps the no-unbacked-number rule.
    prose = re.sub(r"```.*?```", "", t, flags=re.S)
    prose = re.sub(r"<!-- results:(cuda|python|gemm|summary):begin -->.*?<!-- results:\1:end -->", "", prose, flags=re.S)
    prose = re.sub(r"\b300 microseconds?\b", "SPIN-SETTING", prose)
    for m in re.finditer(r"\b\d+(\.\d+)?\s*(GB/s|TB/s|GiB/s|MB/s|GFLOP/s|TFLOP/s|GFLOPS|TFLOPS|ns|us|µs|μs|ms|milliseconds?|microseconds?|nanoseconds?)(?![\w/])", prose):
        errors.append("%s quotes an unbacked rate/time outside a verified results block: %r" % (page.name, m.group(0)))
    if not blocks and "RESULTS-PENDING" not in t and page.name[:2] in ("37", "38", "39", "40", "41", "42"):
        errors.append(page.name + ": no verified results block or RESULTS-PENDING marker")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print("PASS: Part 8 provenance, files and results-honesty checks (%d result files committed)" % len(results))
