#!/usr/bin/env python3
"""Chapter 35: turn the harness JSON files into the tables in Part 8 -- mechanically, with no editing.

Reads any of results_cuda.json (111_bench_cuda.cu), results_python.json (116_bench_python.py) and
results_gemm.json (113_bench_gemm.cu) and writes Markdown. Every number in the output is copied or
derived (ratio, percentage) from a row in those files; nothing is typed by hand, so a table pasted
into a chapter can be regenerated and diffed. Systems that failed their correctness check are listed
in their own section and excluded from every ranking.

  python3 117_collect_results.py --cuda results_cuda.json --python results_python.json \
                                 --gemm results_gemm.json --out part8_tables.md
  python3 117_collect_results.py --self-test      # exercises the code on synthetic rows (NOT results)

The "verdict" line under each table states only what the numbers say: Hammer's rank among the correct
EXTERNAL systems (Hammer's own ablation variants are listed but do not count as competitors) and its time as a
fraction of the fastest one. The claims table (C1-C6) is evaluated mechanically from the same rows, at the decisive
sizes (n >= 2^26); sizes 2^24 .. 2^26 are shown as informational. It never rounds a loss into a win.
"""
import argparse
import json
import sys
from collections import defaultdict

DISPLAY = {
    "fused_v2": "CUDA Hammer, fusion + v2 backend",
    "unfused_v2": "CUDA Hammer, no fusion, v2 backend",
    "fused_v1": "CUDA Hammer, fusion + Chapter 18 backend",
    "fused_v2_remat": "CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc)",
    "hand_unfused": "hand CUDA, one kernel per op",
    "hand_fused": "hand CUDA, best fused",
    "torch_eager": "PyTorch eager",
    "torch_compile": "torch.compile",
    "triton": "Triton (best of its configs)",
    "cutile": "cuTile",
}
HAMMER = "fused_v2"
HAMMER_VARIANTS = ("fused_v2", "unfused_v2", "fused_v1", "fused_v2_remat")   # Hammer's own rows: ablations, not competitors
DECISIVE_N = 1 << 26                  # claims C1-C6 are decided here; 2^24 <= n < 2^26 is informational
PARITY = 1.10
WORKLOADS = ["chain8", "sumchain", "meancenter", "diamond"]
WL_TITLE = {
    "chain8": "chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)",
    "sumchain": "sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)",
    "meancenter": "meancenter -- y = x - mean(x) (3 floats/elem)",
    "diamond": "diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)",
}


def load(path):
    if not path:
        return None
    with open(path) as fh:
        d = json.load(fh)
    if d.get("schema") != 1:
        raise SystemExit("%s: unsupported schema %r" % (path, d.get("schema")))
    return d


def family(system):
    for key in ("triton", "cutile"):
        if system.startswith(key):
            return key
    return system


def normalize(cuda, py):
    """-> list of dict(workload, n, system, kernels, correct, median_ms, useful_gbps, note, cfg, compile_s).

    Python rows at the probe size are not results: a (workload, configuration) that fails ANY probe row is marked
    failed at every size (the CUDA harness already applies its probes before timing)."""
    rows = []
    if cuda:
        for r in cuda["results"]:
            rows.append(dict(workload=r["workload"], n=r["n"], system=r["mode"], cfg=r["plan"], kernels=r.get("kernels"),
                             correct=r["correct"], median_ms=r.get("median_ms"), p10=r.get("p10_ms"), p90=r.get("p90_ms"),
                             useful_gbps=r.get("useful_gbps"), note=r.get("note", ""), compile_s=None))
    if py:
        probe_bad = {}
        for r in py["results"]:
            if r.get("probe") and not r.get("correct", False):
                probe_bad[(r["workload"], r["system"])] = r.get("note", "failed the small-n probe")
        for r in py["results"]:
            if r.get("probe"):
                continue
            bad = probe_bad.get((r["workload"], r["system"]))
            rows.append(dict(workload=r["workload"], n=r["n"], system=family(r["system"]), cfg=r["system"], kernels=r.get("kernels"),
                             correct=r.get("correct", False) and bad is None, median_ms=r.get("median_ms"), p10=r.get("p10_ms"), p90=r.get("p90_ms"),
                             useful_gbps=r.get("useful_gbps"), note=("probe: " + bad) if bad else r.get("note", ""), compile_s=r.get("compile_s")))
    return rows


def best_of_family(rows):
    """Keep the fastest correct row of each (workload, n, system); configs of one family collapse into it."""
    best = {}
    for r in rows:
        if not r["correct"] or r["median_ms"] is None:
            continue
        key = (r["workload"], r["n"], r["system"])
        if key not in best or r["median_ms"] < best[key]["median_ms"]:
            best[key] = r
    return best


def fmt(x, nd=3):
    return "-" if x is None else ("%.*f" % (nd, x))


CLAIMS = [  # (id, other system, rule, text)
    ("C1", "hand_fused", "parity", "parity with hand-written fused CUDA"),
    ("C2", "unfused_v2", "faster", "fusion pays (fused faster than unfused, same backend)"),
    ("C3", "fused_v1", "faster", "the new backend pays (v2 faster than Chapter 18's, both fused)"),
    ("C4", "triton", "parity", "parity with Triton (best of its configurations)"),
    ("C5", "torch_compile", "parity", "parity with torch.compile"),
    ("C6", "cutile", "parity", "parity with cuTile"),
]
C2_REQUIRED = ("chain8", "sumchain", "diamond")   # where the unfused plan moves more bytes than the fused one


def claims_table(rows, best, sizes, out):
    """Decide C1-C6 from the rows. A claim holds only if EVERY required workload passes at EVERY decisive size;
    a missing or failed comparison row makes it UNDECIDED, never a pass. One failing workload fails the claim."""
    fail_note = {}
    for r in rows:
        if not r["correct"]:
            fail_note.setdefault((r["workload"], r["n"], r["system"]), r["note"] or "did not run")
    out.append("### Claims C1-C6 (mechanical)\n")
    out.append("Decisive size: n >= %d. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most %.2fx the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.\n" % (DECISIVE_N, PARITY))
    out.append("| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |")
    out.append("|---|---|---:|:-:|---:|---|---:|---:|---|")
    status = {c[0]: [] for c in CLAIMS}
    for n in [x for x in sizes if x >= (1 << 24)]:
        for wl in WORKLOADS:
            h = best.get((wl, n, HAMMER))
            for cid, other, rule, _ in CLAIMS:
                required = not (cid == "C2" and wl not in C2_REQUIRED)
                o = best.get((wl, n, other))
                decisive = n >= DECISIVE_N
                if h is None and (wl, n, HAMMER) in fail_note:
                    ratio = None
                    verdict = "FAIL (Hammer output incorrect: %s)" % fail_note[(wl, n, HAMMER)]   # a wrong compiler fails the claim, it does not leave it open
                elif cid == "C3" and h is not None and o is None and (wl, n, other) in fail_note:
                    ratio = None
                    verdict = "V1-FAILED (Chapter 18's plan did not produce a correct result: %s)" % fail_note[(wl, n, other)]
                elif h is None or o is None:
                    why = "no correct Hammer row" if h is None else "no correct %s row: %s" % (DISPLAY.get(other, other), fail_note.get((wl, n, other), "not run"))
                    verdict = "UNDECIDED (%s)" % why
                    ratio = None
                else:
                    ratio = h["median_ms"] / o["median_ms"]
                    ok = ratio <= PARITY if rule == "parity" else ratio < 1.0
                    overlap = (h["p10"] is not None and o["p10"] is not None and h["p10"] <= o["p90"] and o["p10"] <= h["p90"])
                    verdict = ("PASS" if ok else "FAIL") + (" (noise)" if overlap and not ok else "")
                    if rule != "parity" and ok and overlap:
                        verdict = "UNDECIDED (faster, but the p10-p90 ranges overlap: within noise)"   # a "faster" claim needs separated ranges
                    if not required:
                        verdict = "info only: " + verdict
                if decisive and required:
                    status[cid].append("UNDECIDED" if verdict.startswith("UNDECIDED") else verdict.split(" ")[0])
                out.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                    cid, wl, n, "yes" if decisive else "no", fmt(h["median_ms"], 4) if h else "-", DISPLAY.get(other, other),
                    fmt(o["median_ms"], 4) if o else "-", ("%.2fx" % ratio) if ratio is not None else "-", verdict))
    out.append("\n| claim | statement | overall (decisive rows only) |\n|---|---|---|")
    for cid, other, rule, text in CLAIMS:
        st = status[cid]
        if not st:
            overall = "UNDECIDED (no decisive-size rows)"
        elif "FAIL" in st:
            overall = "FAIL (%d of %d required rows failed)" % (st.count("FAIL"), len(st))
        elif "UNDECIDED" in st:
            overall = "UNDECIDED (%d of %d required rows have no comparison)" % (st.count("UNDECIDED"), len(st))
        elif "V1-FAILED" in st:
            overall = "UNDECIDED (%d of %d Chapter 18 comparison rows failed correctness; no speedup is measurable there)" % (st.count("V1-FAILED"), len(st))
        else:
            overall = "PASS (%d of %d required rows)" % (len(st), len(st))
        out.append("| %s | %s | %s |" % (cid, text, overall))
    out.append("")
    cs = [r for r in rows if r.get("compile_s")]
    if cs:
        out.append("### torch.compile first-call (compile) time, excluded from the timings above\n")
        out.append("| workload | n | compile s |\n|---|---:|---:|")
        for r in cs:
            out.append("| %s | %d | %.1f |" % (r["workload"], r["n"], r["compile_s"]))
        out.append("")


POSTHOC_PARITY_AGAINST = ("hand_fused", "triton", "torch_compile")


def posthoc_table(rows, best, sizes, out):
    """C8 (POST-HOC): registered after the first H100 results showed diamond 1.74x behind. It is a hypothesis test of the
    diagnosis (the loss is the materialized shared intermediate), not a re-run of C1-C7, which keep their original
    definition and verdicts. Rematerialization changes only diamond (the plan is identical to fused_v2 elsewhere).
    C8 holds iff, at every decisive size, diamond with rematerialization is (a) within PARITY of hand CUDA, Triton and
    torch.compile and (b) faster than diamond without it with non-overlapping p10-p90 ranges."""
    fail_note = {(r["workload"], r["n"], r["system"]): (r["note"] or "did not run") for r in rows if not r["correct"]}
    out.append("### C8 (post-hoc, registered after the first H100 results): rematerialization closes the diamond gap\n")
    out.append("Diamond only: the rematerialization pass changes no other workload (the generator proves each plan identical to `fused_v2`). C1-C7 above are unchanged and keep their verdicts. A pass here is evidence that the diagnosis was right, not a pre-registered win.\n")
    out.append("| n | decisive | remat ms | comparison | comparison ms | ratio | verdict |")
    out.append("|---:|:-:|---:|---|---:|---:|---|")
    verdicts = []
    for n in [x for x in sizes if x >= (1 << 24)]:
        h = best.get(("diamond", n, "fused_v2_remat"))
        decisive = n >= DECISIVE_N
        for other in POSTHOC_PARITY_AGAINST + ("fused_v2",):
            o = best.get(("diamond", n, other))
            if h is None:
                failure = fail_note.get(("diamond", n, "fused_v2_remat"))
                v = ("FAIL (remat output incorrect: %s)" % failure) if failure is not None else "UNDECIDED (no measured remat row: not run)"
                ratio = None
            elif o is None:
                v = "UNDECIDED (no correct %s row: %s)" % (DISPLAY.get(other, other), fail_note.get(("diamond", n, other), "not run"))
                ratio = None
            else:
                ratio = h["median_ms"] / o["median_ms"]
                if other == "fused_v2":
                    separated = (h["p90"] is not None and o["p10"] is not None and h["p90"] < o["p10"])
                    v = "PASS" if (ratio < 1.0 and separated) else ("UNDECIDED (faster, ranges overlap)" if ratio < 1.0 else "FAIL")
                else:
                    v = "PASS" if ratio <= PARITY else "FAIL"
            if decisive:
                verdicts.append("UNDECIDED" if v.startswith("UNDECIDED") else v.split(" ")[0])
            out.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                n, "yes" if decisive else "no", fmt(h["median_ms"], 4) if h else "-", DISPLAY.get(other, other),
                fmt(o["median_ms"], 4) if o else "-", ("%.2fx" % ratio) if ratio is not None else "-", v))
    if not verdicts:
        overall = "UNDECIDED (no decisive-size rows)"
    elif "FAIL" in verdicts:
        overall = "FAIL (%d of %d required rows failed)" % (verdicts.count("FAIL"), len(verdicts))
    elif "UNDECIDED" in verdicts:
        overall = "UNDECIDED (%d of %d required rows undecided)" % (verdicts.count("UNDECIDED"), len(verdicts))
    else:
        overall = "PASS (%d of %d required rows)" % (len(verdicts), len(verdicts))
    out.append("\n| claim | statement | overall (decisive rows only) |\n|---|---|---|")
    out.append("| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | %s |" % overall)
    out.append("")


def cuda_tables(cuda, py, out):
    rows = normalize(cuda, py)
    best = best_of_family(rows)
    stream = {}
    for r in rows:
        if r["workload"] == "stream" and r["correct"] and r["useful_gbps"]:
            stream[r["n"]] = max(stream.get(r["n"], 0.0), r["useful_gbps"])   # best of the wave variants
    sizes = sorted({r["n"] for r in rows})
    out.append("### Device\n")
    for name, d in (("CUDA harness", cuda), ("Python harness", py)):
        if d:
            dev = d["device"]
            out.append("- %s: %s, compute capability %s, %s SMs; settings %s" % (name, dev["name"], dev["cc"], dev.get("sms"), json.dumps(d["settings"])))
    if py:
        out.append("- versions: %s" % json.dumps(py["versions"]))
    out.append("")
    if stream:
        out.append("Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): " +
                   ", ".join("n=%d: %.0f GB/s" % (n, g) for n, g in sorted(stream.items())) + "\n")
    for wl in WORKLOADS:
        out.append("### %s\n" % WL_TITLE[wl])
        for n in sizes:
            sel = [(k[2], v) for k, v in best.items() if k[0] == wl and k[1] == n]
            if not sel:
                continue
            sel.sort(key=lambda kv: kv[1]["median_ms"])
            fastest = sel[0][1]["median_ms"]
            out.append("**n = %d**\n" % n)
            out.append("| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |")
            out.append("|---|---:|---:|---:|---:|---:|---:|")
            for system, r in sel:
                roof = stream.get(n)
                pct = (100.0 * r["useful_gbps"] / roof) if (roof and r["useful_gbps"]) else None
                cfg = "" if r["cfg"] in (r["system"],) else " (%s)" % r["cfg"].split("[", 1)[-1].rstrip("]") if "[" in r["cfg"] else ""
                out.append("| %s%s | %s | %s | %s-%s | %s | %s | %.2fx |" % (
                    DISPLAY.get(system, system), cfg, r["kernels"] if r["kernels"] is not None else "-", fmt(r["median_ms"], 4),
                    fmt(r["p10"], 4), fmt(r["p90"], 4), fmt(r["useful_gbps"], 1), fmt(pct, 1), r["median_ms"] / fastest))
            ext = [(k, v) for k, v in sel if k not in HAMMER_VARIANTS]
            ranked = [k for k, _ in ext]
            if HAMMER in dict(sel) and ext:
                h = dict(sel)[HAMMER]
                pos = [k for k, _ in sorted(ext + [(HAMMER, h)], key=lambda kv: kv[1]["median_ms"])].index(HAMMER) + 1
                lead = min(ext, key=lambda kv: kv[1]["median_ms"])
                tie = (h["p10"] is not None and lead[1]["p90"] is not None and h["p10"] <= lead[1]["p90"] and lead[1]["p10"] <= h["p90"])
                out.append("\nVerdict (mechanical): CUDA Hammer fused ranks %d of %d among correct external systems plus itself; its time is %.2fx the fastest external system (%s)%s.\n" % (
                    pos, len(ext) + 1, h["median_ms"] / lead[1]["median_ms"], DISPLAY.get(lead[0], lead[0]),
                    "; the p10-p90 spreads overlap, so the ordering is within measurement noise" if tie else ""))
            else:
                out.append("\nVerdict: no correct CUDA Hammer fused row for this size.\n")
    claims_table(rows, best, sizes, out)
    # An incorrect remat plan still has to decide C8 as FAIL; filtering through best would hide it entirely.
    if any(r["system"] == "fused_v2_remat" for r in rows):
        posthoc_table(rows, best, sizes, out)
    fails = [r for r in rows if not r["correct"]]
    out.append("### Systems that failed correctness or did not run\n")
    if not fails:
        out.append("None.\n")
    else:
        out.append("| workload | n | system | note |\n|---|---:|---|---|")
        for r in fails:
            out.append("| %s | %d | %s | %s |" % (r["workload"], r["n"], r["cfg"], (r["note"] or "").replace("|", "/")))
        out.append("")


def gemm_tables(g, out):
    out.append("### GEMM + bias + ReLU\n")
    dev = g["device"]
    out.append("- %s, compute capability %s, %s SMs; settings %s\n" % (dev["name"], dev["cc"], dev.get("sms"), json.dumps(g["settings"])))
    sizes = sorted({r["m"] for r in g["results"]})
    for m in sizes:
        rows = [r for r in g["results"] if r["m"] == m]
        ok = sorted([r for r in rows if r["correct"]], key=lambda r: -r["gflops"])
        out.append("**M = N = K = %d**\n" % m)
        out.append("| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |")
        out.append("|---|---|---:|---:|---:|---:|")
        fp32 = [r["gflops"] for r in ok if r["precision"] == "fp32"]
        best32 = max(fp32) if fp32 else None
        bestall = ok[0]["gflops"] if ok else None
        for r in ok:
            p32 = "%.1f" % (100.0 * r["gflops"] / best32) if (best32 and r["precision"] == "fp32") else "-"
            pall = "%.1f" % (100.0 * r["gflops"] / bestall) if bestall else "-"
            out.append("| %s | %s | %.4f | %.0f | %s | %s |" % (r["system"] + (" (post-hoc)" if r["system"].startswith("hammer_v2_") else ""), r["precision"], r["median_ms"], r["gflops"], p32, pall))
        hammer = [r for r in ok if r["family"] == "hammer"]
        pre = [r for r in hammer if not r["system"].startswith("hammer_v2_")]
        post = [r for r in hammer if r["system"].startswith("hammer_v2_")]
        out.append("")
        if pre and best32:
            h = max(pre, key=lambda r: r["gflops"])
            out.append("Verdict (mechanical): best Hammer configuration" + (" of the original template" if post else "") + " (%s) reaches %.1f%% of the best correct FP32 system and %.1f%% of the best correct system overall." % (
                h["system"], 100.0 * h["gflops"] / best32, 100.0 * h["gflops"] / bestall))
        if post and best32:
            h = max(post, key=lambda r: r["gflops"])
            out.append("\nPost-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): %s reaches %.1f%% of the best correct FP32 system and %.1f%% of the best correct system overall." % (
                h["system"], 100.0 * h["gflops"] / best32, 100.0 * h["gflops"] / bestall))
        out.append("")
        for r in rows:
            if not r["correct"]:
                out.append("- FAILED/NOT RUN: %s (%s)" % (r["system"], r.get("note", "")))
        out.append("")


def self_test():
    """Synthetic rows only: proves the script runs, that failures and probe failures are excluded, and that the claims
    logic cannot turn a loss or a missing row into a pass. Prints a banner so the output can never pass for data."""
    N = 1 << 26

    def crow(plan, wl, mode, ms, p10=None, p90=None, gbps=50.0, ok=True, note=""):
        r = {"plan": plan, "workload": wl, "mode": mode, "n": N, "kernels": 1, "correct": ok}
        if ok:
            r.update(median_ms=ms, p10_ms=p10 if p10 is not None else ms * 0.95, p90_ms=p90 if p90 is not None else ms * 1.05, useful_gbps=gbps)
        else:
            r["note"] = note
        return r
    cuda = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {"reps": 1},
            "results": [
                crow("stream_hand_fused_w1", "stream", "hand_fused", 1.0, gbps=100.0),
                crow("stream_hand_fused_w2", "stream", "hand_fused", 0.9, gbps=110.0),
                crow("chain8_fused_v2", "chain8", "fused_v2", 2.0),
                crow("chain8_unfused_v2", "chain8", "unfused_v2", 6.0),
                crow("chain8_hand_fused_w1", "chain8", "hand_fused", 1.0),
                crow("chain8_hand_fused_w2", "chain8", "hand_fused", 1.5),
                crow("chain8_hand_unfused", "chain8", "hand_unfused", 0, ok=False, note="synthetic failure"),
                crow("chain8_fused_v1_n67108864", "chain8", "fused_v1", 0, ok=False, note="synthetic v1 failure"),
                crow("sumchain_fused_v2", "sumchain", "fused_v2", 0.99, p10=0.9, p90=1.1),
                crow("sumchain_unfused_v2", "sumchain", "unfused_v2", 1.0, p10=0.95, p90=1.05),
                crow("diamond_fused_v2", "diamond", "fused_v2", 0, ok=False, note="synthetic hammer wrong")]}
    py = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "versions": {},
          "results": [
              {"workload": "chain8", "system": "triton[BLOCK=1024,warps=4]", "n": 2048, "probe": True, "correct": False, "note": "synthetic probe failure"},
              {"workload": "chain8", "system": "triton[BLOCK=1024,warps=4]", "n": N, "correct": True, "median_ms": 0.1, "p10_ms": 0.1, "p90_ms": 0.1, "useful_gbps": 999.0},
              {"workload": "chain8", "system": "torch_compile", "n": N, "correct": True, "median_ms": 2.1, "p10_ms": 1.95, "p90_ms": 2.2, "useful_gbps": 40.0, "compile_s": 12.5}]}
    out = ["**SELF-TEST OUTPUT: SYNTHETIC ROWS, NOT BENCHMARK RESULTS**\n"]
    cuda_tables(cuda, py, out)
    text = "\n".join(out)
    assert "synthetic failure" in text and "synthetic probe failure" in text, text
    assert "999.0" not in text, "a system that failed its probe must not appear in any ranking"
    assert "| C1 | chain8 |" in text and "FAIL" in text, text                  # 2.0 / 1.0 = 2.00x is not parity
    assert "UNDECIDED (no correct Chapter 18 backend row" in text or "UNDECIDED (no correct CUDA Hammer, fusion + Chapter 18 backend row" in text, text
    assert "C5 | chain8" in text and "PASS (noise" not in text, text
    assert "12.5" in text, "compile time must be reported"
    # ---- C8 (post-hoc): synthetic rows only ----
    def drow(plan, mode, ms, p10=None, p90=None):
        return {"plan": plan, "workload": "diamond", "mode": mode, "n": N, "kernels": 2, "correct": True, "median_ms": ms,
                "p10_ms": p10 if p10 is not None else ms * 0.99, "p90_ms": p90 if p90 is not None else ms * 1.01, "useful_gbps": 100.0}
    cuda8 = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {"reps": 1}, "results": [
        drow("stream_hand_fused_w1", "hand_fused", 1.0), drow("diamond_fused_v2", "fused_v2", 0.47), drow("diamond_fused_v2_remat", "fused_v2_remat", 0.28),
        drow("diamond_hand_fused_w1", "hand_fused", 0.2755)]}
    cuda8["results"][0].update(workload="stream", useful_gbps=100.0)
    py8 = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "versions": {}, "results": [
        {"workload": "diamond", "system": "torch_compile", "n": N, "correct": True, "median_ms": 0.27, "p10_ms": 0.27, "p90_ms": 0.27, "useful_gbps": 1.0},
        {"workload": "diamond", "system": "triton[BLOCK=4096,warps=8]", "n": N, "correct": True, "median_ms": 0.27, "p10_ms": 0.27, "p90_ms": 0.27, "useful_gbps": 1.0}]}
    out8 = []
    cuda_tables(cuda8, py8, out8)
    t8 = "\n".join(out8)
    assert "C8 (post-hoc)" in t8 and "PASS (4 of 4" in t8.split("C8 (post-hoc) |")[-1], "C8 must pass on synthetic data that satisfies it\n" + t8
    cuda8["results"][2]["median_ms"] = 0.40   # a remat row 1.45x behind hand CUDA must FAIL C8
    out9 = []
    cuda_tables(cuda8, py8, out9)
    assert "FAIL (" in "\n".join(out9).split("C8 (post-hoc) |")[-1], "C8 must fail when remat is not at parity"
    assert "fastest external system (CUDA Hammer, rematerialization" not in t8, "a Hammer variant must never be judged as an external competitor"

    # A present but incorrect remat plan is a failure, even when no correct remat row exists at any size.
    import copy
    wrong8 = copy.deepcopy(cuda8)
    wrong8["results"][2].update(correct=False, note="synthetic remat output wrong")
    out_wrong = []
    cuda_tables(wrong8, py8, out_wrong)
    wrong_text = "\n".join(out_wrong)
    assert "### C8 (post-hoc" in wrong_text, "all-remat-wrong data must not hide the C8 table"
    assert "FAIL (remat output incorrect: synthetic remat output wrong)" in wrong_text
    assert "FAIL (4 of 4 required rows failed)" in wrong_text.split("| C8 (post-hoc) |")[-1]

    # A missing comparison supplies no speed evidence: it must leave C8 undecided, not pass by omission.
    for missing in POSTHOC_PARITY_AGAINST + ("fused_v2",):
        missing_cuda = copy.deepcopy(cuda8)
        missing_cuda["results"][2]["median_ms"] = 0.28
        missing_py = copy.deepcopy(py8)
        missing_cuda["results"] = [r for r in missing_cuda["results"]
                                   if not (r["workload"] == "diamond" and r["mode"] == missing)]
        missing_py["results"] = [r for r in missing_py["results"] if family(r["system"]) != missing]
        out_missing = []
        cuda_tables(missing_cuda, missing_py, out_missing)
        missing_text = "\n".join(out_missing)
        assert "| C8 (post-hoc) |" in missing_text
        assert "UNDECIDED (1 of 4 required rows undecided)" in missing_text.split("| C8 (post-hoc) |")[-1], missing_text

    assert "FAIL (Hammer output incorrect: synthetic hammer wrong)" in text, "a wrong Hammer row must FAIL the claim"
    assert "UNDECIDED (faster, but the p10-p90 ranges overlap" in text, "a faster claim inside the noise must not pass"
    assert "V1-FAILED" in text, "a failing Chapter 18 plan must be labelled, not hidden"
    print(text)
    print("\nself-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda"); ap.add_argument("--python"); ap.add_argument("--gemm"); ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    cuda, py, gemm = load(a.cuda), load(a.python), load(a.gemm)
    devs = {(d["device"]["name"], d["device"]["cc"]) for d in (cuda, py, gemm) if d}
    if len(devs) > 1:
        raise SystemExit("refusing to combine results from different devices (%s): run the collector once per GPU" % ", ".join(sorted("%s cc %s" % x for x in devs)))
    if not (cuda or py or gemm):
        ap.error("give at least one of --cuda --python --gemm")
    out = []
    if cuda or py:
        cuda_tables(cuda, py, out)
    if gemm:
        gemm_tables(gemm, out)
    text = "\n".join(out) + "\n"
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
        print("wrote", a.out)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
