#!/usr/bin/env python3
"""Chapter 36: a test that cannot fail proves nothing -- so break the kernels on purpose and require the CPU shim to notice.

Takes the generated plans (a --v1-sizes 256,259,4096,4099 directory written by 110_hammer_bench_codegen) and the
hand-written baselines, applies one deliberate bug at a time to a COPY, rebuilds 112_shim_test.cc and requires at
least one plan run to FAIL. An unmutated run must fail nothing. Every mutation below is a bug a real kernel could
have; each one is one the tolerance of an earlier version of the harness could not see (diamond's elementwise
term and meancenter's mean are invisible at large n, which is why the small-n probe sizes exist).

  python3 118_mutation_suite.py --gen GENERATED_DIR [--code .] [--jobs 4]

Exit status 0 only if the baseline passes AND every mutation is caught. Writes nothing outside a temp directory.
"""
import argparse
import concurrent.futures
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# (name, file, regex, replacement, count) -- applied with re.subn; count of substitutions must be >= 1
MUTATIONS = [
    ("v1: final chain8 term is dropped", "hammer_chain8_fused_v1_n4096.cuh", r"float step7 = step6 \+ ext2\[\(flat\) % extCount2\];", "float step7 = step6;"),
    ("unfused_v2: elementwise multiplication is dropped", "hammer_chain8_unfused_v2.cuh", r"const float step0 = e0 \* sc1;", "const float step0 = e0;"),
    ("stream: final vector is not written", "hand_kernels.cuh", r"(void hk_stream_copy4[\s\S]*?i < n4);", r"\1 - 1;"),
    ("sumchain: every block overwrites the sum instead of atomicAdd", "hammer_sumchain_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "*out = sh[0]"),
    ("sumchain: the reduction contributes nothing", "hammer_sumchain_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 0.0f)"),
    ("sumchain: every block is counted twice", "hammer_sumchain_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 2.0f * sh[0])"),
    ("sumchain: the last grid-stride iteration is skipped (vector path)", "hammer_sumchain_fused_v2.cuh", r"i < n4;", "i < n4 - 1;"),
    ("sumchain: the ragged tail is skipped (scalar path)", "hammer_sumchain_fused_v2.cuh", r"i < n;", "i < n - 1;"),
    ("chain8: the last elementwise term is dropped (vector path)", "hammer_chain8_fused_v2.cuh", r"(step7_[xyzw]) = (step6_[xyzw]) \+ v2\.[xyzw]", r"\1 = \2"),
    ("chain8: the last elementwise term is dropped (scalar path)", "hammer_chain8_fused_v2.cuh", r"step7 = step6 \+ e2", "step7 = step6"),
    ("chain8: the last vector is skipped", "hammer_chain8_fused_v2.cuh", r"i < n4;", "i < n4 - 1;"),
    ("diamond: y = s (the elementwise term t5*b is dropped)", "hammer_diamond_fused_v2.cuh", r"const float step1 = sc0 \+ step0;", "const float step1 = sc0;"),
    ("diamond: y = s (the elementwise term is dropped, vector path)", "hammer_diamond_fused_v2.cuh", r"(const float step1_[xyzw]) = sc0 \+ step0_[xyzw];", r"\1 = sc0;"),
    ("diamond: the sum is dropped", "hammer_diamond_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 0.0f)"),
    ("meancenter: the mean is dropped", "hammer_meancenter_fused_v2.cuh", r"atomicAdd\(out, sh\[0\]\)", "atomicAdd(out, 0.0f)"),
    ("hand: only lane 1 of the final warp-shuffle reduction writes (wrong lane)", "hand_kernels.cuh", r"if \(lane == 0\) atomicAdd\(out, v\);", "if (lane == 1) atomicAdd(out, v);"),
    ("hand: meancenter forgets to subtract the mean (vector path)", "hand_kernels.cuh", r"make_float4\(v\.x \+ nm, v\.y \+ nm, v\.z \+ nm, v\.w \+ nm\)", "make_float4(v.x, v.y, v.z, v.w)"),
    ("hand: diamond output drops t5*b", "hand_kernels.cuh", r"r\.x = ss \+ diamond_t5\(va\.x, bb\) \* bb;", "r.x = ss;"),
    ("hand: diamond output re-reads the first wave on later grid-stride iterations", "hand_kernels.cuh", r"(float4 va = reinterpret_cast<const float4\*>\(a\))\[i\], r;", r"\1[i % stride], r;"),
    ("diamond: output re-reads the first wave on later grid-stride iterations (vector path)", "hammer_diamond_fused_v2.cuh", r"(const float4 v1 = reinterpret_cast<const float4\*>\(ext1\))\[i\];", r"\1[i % stride];"),
    ("sumchain: the grid-stride step is doubled (vector path skips every other wave)", "hammer_sumchain_fused_v2.cuh", r"i < n4; i \+= stride", "i < n4; i += 2 * stride"),
    ("meancenter: the grid-stride step is doubled (vector path skips every other wave)", "hammer_meancenter_fused_v2.cuh", r"i < n4; i \+= stride", "i < n4; i += 2 * stride"),
    ("diamond: the accumulator is never zeroed before the reduction", "hammer_diamond_fused_v2.cuh", r"cudaMemsetAsync\(d\[3\], 0, sizeof\(float\), st\);", ""),
    ("hand: sumchain fused forgets to zero its accumulator", "hand_kernels.cuh", r"(inline void hand_run_sumchain_fused\(float\*\* d, long long n, cudaStream_t st\) \{\n)    cudaMemsetAsync\(d\[2\], 0, sizeof\(float\), st\);\n", r"\1"),
    ("chain8: one output element is NaN (scalar path)", "hammer_chain8_fused_v2.cuh", r"out\[i\] = step7;", "out[i] = (i == 5) ? NAN : step7;"),
    ("chain8: one output element is NaN (vector path)", "hammer_chain8_fused_v2.cuh", r"reinterpret_cast<float4\*>\(out\)\[i\] = make_float4\(step7_x,", "reinterpret_cast<float4*>(out)[i] = make_float4(i == 1 ? NAN : step7_x,"),
    ("remat diamond: the recomputed chain in the output kernel loses an add (vector path)", "hammer_diamond_fused_v2_remat.cuh", r"const float step2_x = step1_x \+ sc2;", "const float step2_x = step1_x;"),
    ("remat diamond: the output kernel re-reads the first wave on later iterations (vector path)", "hammer_diamond_fused_v2_remat.cuh", r"(const float4 v1 = reinterpret_cast<const float4\*>\(ext1\))\[i\];", r"\1[i % stride];"),
    ("remat diamond: the sum accumulator is never zeroed", "hammer_diamond_fused_v2_remat.cuh", r"cudaMemsetAsync\(d\[2\], 0, sizeof\(float\), st\);", ""),
    ("remat diamond: the output drops the reduction result s (vector path)", "hammer_diamond_fused_v2_remat.cuh", r"const float step6_x = sc0 \+ step5_x;", "const float step6_x = step5_x;"),
    ("remat diamond: the recomputed chain in the SUM kernel loses a multiply (scalar path)", "hammer_diamond_fused_v2_remat.cuh", r"const float step3 = step2 \* sc1;", "const float step3 = step2;"),
    ("remat_rev diamond: the reversed index is off by one (vector path)", "hammer_diamond_fused_v2_remat_rev.cuh", r"const long long i = n4 - 1 - j;", "const long long i = n4 - j;"),
    ("remat_rev diamond: the reversed index is off by one (scalar path)", "hammer_diamond_fused_v2_remat_rev.cuh", r"const long long i = n - 1 - j;", "const long long i = n - j;"),
    ("hand_rev diamond: the reversed index is off by one (vector path)", "hand_kernels.cuh", r"const long long i = n4 - 1 - j;", "const long long i = n4 - j;"),
    ("hand_rev diamond: the reversed output re-reads the first wave on later iterations (scalar path)", "hand_kernels.cuh", r"y\[i\] = ss \+ diamond_t5\(a\[i\], bb\) \* bb;\n    \}\n\}\n\n// ---- launchers", "y[i] = ss + diamond_t5(a[i % stride], bb) * bb;\n    }\n}\n\n// ---- launchers"),
    ("gemm v2: the A K-tail guard is dropped on the prefetch", "hammer_gemm_generated.cuh", r"ra = \(aRowOk && k0 \+ aK < K\) \?", "ra = (aRowOk) ?"),
    ("gemm v2: the prefetch is stored into the buffer being read", "hammer_gemm_generated.cuh", r"const int nx = cur \^ 1;", "const int nx = cur;"),
    ("gemm v2: the last K tile is skipped", "hammer_gemm_generated.cuh", r"const bool more = t \+ 1 < tiles;", "const bool more = t + 2 < tiles;"),
    ("gemm v2: the second B sub-tile reads the first", "hammer_gemm_generated.cuh", r"Bs\[cur\]\[kk\]\[64 \+ tx \* 4\]", "Bs[cur][kk][tx * 4]"),
    ("gemm v2: the column guard of the epilogue is off by one (writes past C)", "hammer_gemm_generated.cuh", r"if \(gc >= N\) continue;", "if (gc > N) continue;"),
    ("gemm v2: the epilogue loses its ReLU on lane x", "hammer_gemm_generated.cuh", r"const float ep1_0 = fmaxf\(0\.0f, ep0_0\);", "const float ep1_0 = ep0_0;"),
]


def run(cmd, cwd, timeout=900):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def build_and_run(code, gen, work, test="112_shim_test.cc"):
    exe = Path(work) / "shim_test"
    c = run(["g++", "-std=c++17", "-O1", "-pthread", "-I" + str(code), "-I" + str(gen), str(code / test), "-o", str(exe)], work)
    if c.returncode:
        return None, "compile error: " + c.stderr[-400:]
    try:
        r = run([str(exe)], work, timeout=300)
    except subprocess.TimeoutExpired:
        return (0, 1, ["HUNG@timeout"]), ""   # a mutation that deadlocks a barrier or loops forever is caught by the time limit
    m = re.search(r"(\d+) (?:plan )?runs, (\d+) failed", r.stdout)
    if not m:
        if r.returncode != 0:   # the test aborted or was killed by a signal before it could print a summary: an out-of-bounds write that corrupts the heap is a detection too
            return (0, 1, ["CRASH@rc=%d" % r.returncode]), ""
        return None, "no summary line: " + r.stdout[-200:]
    failed = [ln.split()[0] + "@" + ln.split()[1] for ln in r.stdout.splitlines() if "FAIL" in ln.split("worst-rel-error")[-1][-60:] or ln.rstrip().endswith("FAIL")]
    return (int(m.group(1)), int(m.group(2)), failed), ""


def one(args, name, fname, pat, rep):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        code, gen = td / "code", td / "gen"
        shutil.copytree(args.code, code, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
        shutil.copytree(args.gen, gen)
        target = gen / fname if (gen / fname).exists() else code / fname
        text = target.read_text()
        new, n = re.subn(pat, rep, text)
        if n == 0:
            return name, False, "the mutation did not apply (pattern not found): the suite is out of date"
        target.write_text(new)
        res, err = build_and_run(code, gen, td, "115_gemm_shim_test.cc" if fname == "hammer_gemm_generated.cuh" else "112_shim_test.cc")
        if res is None:
            return name, False, err
        runs, failed, which = res
        return name, failed > 0, "%d substitution(s); %d of %d plan runs failed: %s" % (n, failed, runs, ", ".join(which[:6]) + (" ..." if len(which) > 6 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--code", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="", help="run only mutations whose name contains this text")
    a = ap.parse_args()
    a.code, a.gen = Path(a.code).resolve(), Path(a.gen).resolve()
    with tempfile.TemporaryDirectory() as td:
        base, err = build_and_run(a.code, a.gen, td)
    if base is None or base[1] != 0:
        print("BASELINE FAILED (the unmutated kernels must pass before a mutation means anything): %s" % (err or base))
        return 2
    print("baseline: %d plan runs, 0 failed\n" % base[0])
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        muts = [m for m in MUTATIONS if a.only in m[0]]
        futs = [ex.submit(one, a, *m) for m in muts]
        for f in futs:
            name, caught, detail = f.result()
            print("%-9s %s\n          %s" % ("CAUGHT" if caught else "MISSED", name, detail))
            bad += 0 if caught else 1
    print("\n%d mutations, %d caught, %d missed" % (len(muts), len(muts) - bad, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
