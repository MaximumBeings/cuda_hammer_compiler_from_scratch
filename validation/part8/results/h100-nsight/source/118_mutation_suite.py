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
    # ---- Chapter 42: the rematerialization RULE, caught by the generator's own held-out checks (the generator exits nonzero) ----
    ("remat rule: the strict inequality becomes <= (the tie graph would be cloned)", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = k * F <= F + 1 + k;"),
    ("remat rule: the F term is dropped from the materialise cost", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = k * F < 1 + k;"),
    ("remat rule: the write-back term is dropped from the materialise cost", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = k * F < F + k;"),
    ("remat rule: every candidate is profitable (the rule is bypassed)", "110_hammer_bench_codegen.cc", r"const bool profitable = k \* F < F \+ 1 \+ k;", "const bool profitable = true;"),
    ("remat rule: forcing also skips the legality checks (the cone-size limit)", "110_hammer_bench_codegen.cc", r"const bool take = \(profitable \|\| force\) && static_cast<int>\(nodes\.size\(\)\) <= maxConeOps && cost <= cloneBudget;", "const bool take = (profitable || force);"),
    ("remat rule: a Sum may be cloned", "110_hammer_bench_codegen.cc", r"auto isEw = \[&\]\(const Node\* n\) \{ return n->op == OpKind::Add \|\| n->op == OpKind::Mul \|\| n->op == OpKind::ReLU; \};", "auto isEw = [&](const Node* n) { return n->op == OpKind::Add || n->op == OpKind::Mul || n->op == OpKind::ReLU || n->op == OpKind::Sum; };"),
    ("remat traffic count ignores the output write", "110_hammer_bench_codegen.cc", r"\(c\.at\(n->id\) == N \? 1 : 0\)", "0"),
    # ---- Chapter 42: the 64x128 tile (v2_t64x128) ----
    ("gemm t64: every thread stores the A tile (threads 128..255 overwrite it with zeros)", "hammer_gemm_generated.cuh", r"if \(aLd\) \{ As\[0\]", "{ As[0]"),
    ("gemm t64: the epilogue row map uses the wrong stride (ty * 2)", "hammer_gemm_generated.cuh", r"const int gr = rowBase \+ ty \* 4 \+ i;", "const int gr = rowBase + ty * 2 + i;"),
    ("gemm t64: the grid has one block row too few when M is not a multiple of 64", "hammer_gemm_generated.cuh", r"\(\(M \+ 63\) / 64\)", "((M + 62) / 64)"),
    ("gemm t64: the A K-tail guard is dropped on the prefetch", "hammer_gemm_generated.cuh", r"ra = \(aLd && aRowOk && k0 \+ aK < K\) \?", "ra = (aLd && aRowOk) ?"),
    ("gemm t64: two rows of the 4-row register tile use the same A value", "hammer_gemm_generated.cuh", r"const float af\[4\] = \{a0\.x, a0\.y, a0\.z, a0\.w\};", "const float af[4] = {a0.x, a0.x, a0.z, a0.w};"),
    # ---- CPU regressions for the independent preflight corrections ----
    ("preflight: a null zero-byte workspace is incorrectly rejected", "120_lt_gemm_core.hpp", r"!p && g\.workspace_bytes != 0", "!p"),
    ("preflight: invalid descriptors and operands are accepted", "120_lt_gemm_core.hpp", r"        if \(g\.M <= 0[^\n]+return Status::ERROR;\n", ""),
    ("preflight: backend ERROR is counted as an honest refusal", "120_lt_gemm_core.hpp", r"status == Status::UNSUPPORTED && output_untouched", "status != Status::OK && output_untouched"),
    # ---- Chapter 42: the BF16 projection's tester, mapping and dispatcher (CPU stub, 124_lt_self_test.cc) ----
    ("lt: the transpose flags are swapped", "120_lt_gemm_core.hpp", r"a\.transa = true;  a\.transb = false;", "a.transa = false; a.transb = true;"),
    ("lt: m and n are swapped in the library call", "120_lt_gemm_core.hpp", r"a\.m = g\.N; a\.n = g\.M;", "a.m = g.M; a.n = g.N;"),
    ("lt: the weight and the activation swap operand roles", "120_lt_gemm_core.hpp", r"a\.a = LtArgs::W; a\.b = LtArgs::X;", "a.a = LtArgs::X; a.b = LtArgs::W;"),
    ("lt: lda ignores the padded weight stride", "120_lt_gemm_core.hpp", r"a\.lda = g\.ldw;", "a.lda = g.K;"),
    ("lt: ldb ignores the padded activation stride", "120_lt_gemm_core.hpp", r"a\.ldb = g\.ldx;", "a.ldb = g.K;"),
    ("lt: ldd ignores the padded output stride", "120_lt_gemm_core.hpp", r"a\.ldd = g\.ldy;", "a.ldd = g.N;"),
    ("lt: the plan key drops the operand alignments", "120_lt_gemm_core.hpp", r"g\.workspace_bytes, al\.x, al\.w, al\.y\};", "g.workspace_bytes, 0, 0, 0};"),
    ("lt: the plan key drops the leading dimensions", "120_lt_gemm_core.hpp", r"g\.M, g\.N, g\.K, g\.ldx, g\.ldw, g\.ldy, g\.workspace_bytes", "g.M, g.N, g.K, 0, 0, 0, g.workspace_bytes"),
    ("lt: the plan key drops the workspace allowance", "120_lt_gemm_core.hpp", r"g\.ldy, g\.workspace_bytes, al\.x", "g.ldy, 0, al.x"),
    ("lt: a plan is created on every call (nothing is cached)", "120_lt_gemm_core.hpp", r"plans_\.emplace\(key, plan\);", ""),
    ("lt: a missing algorithm is not cached, so the library is asked again", "120_lt_gemm_core.hpp", r"plans_\.emplace\(key, plan\);", "if (plan) plans_.emplace(key, plan);"),
    ("lt: one workspace is shared by every stream", "120_lt_gemm_core.hpp", r"auto wk = std::make_pair\(key, st\);", "auto wk = std::make_pair(key, Stream());"),
    ("lt: the workspace is allocated at half the allowance", "120_lt_gemm_core.hpp", r"be_\.alloc_workspace\(g\.workspace_bytes\)", "be_.alloc_workspace(g.workspace_bytes / 2)"),
    ("lt: the workspace size passed to the library differs from the allowance", "120_lt_gemm_core.hpp", r"x, w, y, ws, g\.workspace_bytes, st\);", "x, w, y, ws, g.workspace_bytes / 2, st);"),
    ("lt: the fallback is never taken", "120_lt_gemm_core.hpp", r"if \(fallback_\) \{ \{", "if (false) { {"),
    ("lt: the workspaces are never freed", "120_lt_gemm_core.hpp", r"~Dispatcher\(\) \{ for \(auto& kv : ws_\) be_\.free_workspace\(kv\.second\.first\); \}", "~Dispatcher() {}"),
    ("lt: the dispatcher is not thread safe (the cache lock is removed)", "120_lt_gemm_core.hpp", r"(Status gemm\(const GemmDesc& g, const void\* x, const void\* w, void\* y, Stream st\) \{[\s\S]*?)std::lock_guard<std::mutex> lock\(mu_\);\n            auto it", r"\1auto it"),
    ("lt: true alignment looks only at the address, not the row stride", "120_lt_gemm_core.hpp", r"\| static_cast<uintptr_t>\(stride_bytes\)", ""),
    ("lt: the checker accepts any error (tolerance made huge)", "122_bf16_reference.hpp", r"gamma\(K\) \* static_cast<double>\(R\.S\[i\]\)", "1.0e9"),
    ("lt: the checker skips the bit-exact comparison", "122_bf16_reference.hpp", r"else if \(exact\) \{", "else if (false) {"),
    ("lt: the checker treats a NaN output as a pass", "122_bf16_reference.hpp", r"else if \(is_nan_bf16\(o\)\) \{ pass = false;", "else if (is_nan_bf16(o)) { pass = true;"),
    ("lt: the checker ignores the BF16 overflow-to-infinity rule", "122_bf16_reference.hpp", r"else if \(\(from_double_rne\(ref\) & 0x7FFFu\) == 0x7F80u\) \{", "else if (false) {"),
    ("lt: the reference rounds the exact sum half-away from zero", "122_bf16_reference.hpp", r"std::nearbyint\(a / q\) \* q;", "std::floor(a / q + 0.5) * q;"),
    # ---- Chapter 42 review round: failure handling, capture refusal, the exact check, the flush ruling, the self-use guard ----
    ("lt: a failed workspace allocation is cached as a null workspace", "120_lt_gemm_core.hpp", r"if \(!p && g\.workspace_bytes != 0\) \{ \+\+stats_\.alloc_failures; return Status::ERROR; \}", ""),
    ("lt: an API error while building a plan is cached as unsupported", "120_lt_gemm_core.hpp", r"if \(!plan && why == Status::ERROR\) \{ \+\+stats_\.errors; return Status::ERROR; \}", ""),
    ("lt: a plan may be created while the stream is being captured", "120_lt_gemm_core.hpp", r"if \(be_\.capturing\(st\)\) \{ \+\+stats_\.capture_refusals; return Status::ERROR; \}\n(\s+)Status why", r"\n\1Status why"),
    ("lt: a workspace may be allocated while the stream is being captured", "120_lt_gemm_core.hpp", r"if \(be_\.capturing\(st\)\) \{ \+\+stats_\.capture_refusals; return Status::ERROR; \}\n(\s+)void\* p", r"\n\1void* p"),
    ("lt: the exact check at the registered K never compares the output", "122_bf16_reference.hpp", r"if \(o != want\) \{ if \(r\.bad == 0\)", "if (false) { if (r.bad == 0)"),
    ("lt: the flush-to-zero ruling accepts a zero for any non-zero reference", "122_bf16_reference.hpp", r"else if \(std::fabs\(ref\) < std::ldexp\(1\.0, -126\) && \(o & 0x7FFFu\) == 0 && ref != 0\.0\)", "else if ((o & 0x7FFFu) == 0 && ref != 0.0)"),
    ("remat guard: the self-use guard never fires (the fusion pass would run on y = t*t)", "110_hammer_bench_codegen.cc", r"n->inputs\[0\]\.nodeId == n->inputs\[1\]\.nodeId\) return true;", "false) return true;"),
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
    if test.startswith("124"):
        failed = [ln[:70].strip() for ln in r.stdout.splitlines() if re.search(r"\sFAIL(\s|$)", ln)]
    else:
        failed = [ln.split()[0] + "@" + ln.split()[1] for ln in r.stdout.splitlines() if "FAIL" in ln.split("worst-rel-error")[-1][-60:] or ln.rstrip().endswith("FAIL")]
    return (int(m.group(1)), int(m.group(2)), failed), ""


def test_for(fname):
    """Which self-test must notice a mutation of this file."""
    if fname == "hammer_gemm_generated.cuh":
        return "115_gemm_shim_test.cc"
    if re.match(r"12[0-4]_", fname):
        return "124_lt_self_test.cc"
    return "112_shim_test.cc"


def one_gen(args, name, fname, pat, rep):
    """Mutate the plan GENERATOR itself: it is caught if the generator's own held-out checks make it exit nonzero."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        code = td / "code"
        shutil.copytree(args.code, code, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
        text = (code / fname).read_text()
        new, n = re.subn(pat, rep, text)
        if n == 0:
            return name, False, "the mutation did not apply (pattern not found): the suite is out of date"
        (code / fname).write_text(new)
        exe = td / "gen_mut"
        c = run(["g++", "-std=c++17", "-O1", "-I" + str(code), str(code / fname), "-o", str(exe)], td)
        if c.returncode:
            return name, False, "compile error: " + c.stderr[-300:]
        out = td / "out"; out.mkdir()
        try:
            r = run([str(exe), "--out", str(out), "--v1-sizes", "256,259"], td, timeout=300)
        except subprocess.TimeoutExpired:
            return name, False, "%d substitution(s); the generator HUNG: a hang is not an assertion, so it does not count as caught" % n
        lines = [ln.strip()[:110] for ln in re.findall(r"^\s*FAIL.*$", r.stdout, re.M)]
        # Caught means the generator's OWN held-out checks said FAIL (exit status 1 with a FAIL line). A crash (a signal) or a nonzero exit with no FAIL line
        # is reported but does not count: it could come from anything, which is how the earlier undefined behaviour in the fusion pass would have hidden.
        caught = r.returncode != 0 and bool(lines)
        tag = "" if caught else (" [NOT COUNTED: no FAIL line; exit status %d]" % r.returncode if r.returncode != 0 else "")
        return name, caught, "%d substitution(s); generator exit status %d; %s%s" % (n, r.returncode, "; ".join(lines[:3]) or "no FAIL line", tag)


def one(args, name, fname, pat, rep):
    if fname == "110_hammer_bench_codegen.cc":
        return one_gen(args, name, fname, pat, rep)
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
        res, err = build_and_run(code, gen, td, test_for(fname))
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
    print("baseline: %d plan runs, 0 failed" % base[0])
    with tempfile.TemporaryDirectory() as td:
        base2, err2 = build_and_run(a.code, a.gen, td, "124_lt_self_test.cc")
    if base2 is None or base2[1] != 0:
        print("BASELINE FAILED for 124_lt_self_test.cc: %s" % (err2 or base2))
        return 2
    print("baseline: %d Chapter 42 CPU checks, 0 failed" % base2[0])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); exe = td / "gen_base"; (td / "out").mkdir()
        c = run(["g++", "-std=c++17", "-O1", "-I" + str(a.code), str(a.code / "110_hammer_bench_codegen.cc"), "-o", str(exe)], td)
        rb = None if c.returncode else run([str(exe), "--out", str(td / "out"), "--v1-sizes", "256,259"], td, timeout=300)
        if rb is None or rb.returncode != 0 or "held-out checks: all passed" not in rb.stdout or re.search(r"^\s*FAIL", rb.stdout, re.M):
            print("BASELINE FAILED for the unmutated generator under the suite's own settings (-O1, --v1-sizes 256,259): %s" % ((c.stderr[-300:] if c.returncode else (rb.stdout[-300:] + rb.stderr[-200:]))))
            return 2
        print("baseline: the unmutated generator exits 0 with all held-out checks passed (the generator mutations are measured against this)\n")
    bad = 0
    crash_only = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        muts = [m for m in MUTATIONS if a.only in m[0]]
        futs = [ex.submit(one, a, *m) for m in muts]
        for f in futs:
            name, caught, detail = f.result()
            only_crash = caught and "CRASH@" in detail and "FAIL" not in detail.replace("failed", "")
            crash_only += 1 if only_crash else 0
            print("%-9s %s\n          %s%s" % ("CAUGHT" if caught else "MISSED", name, detail, "  [caught only by a crash or timeout, not by an assertion]" if only_crash else ""))
            bad += 0 if caught else 1
    print("\n%d mutations, %d caught, %d missed, %d of the caught only by a crash or timeout" % (len(muts), len(muts) - bad, bad, crash_only))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
