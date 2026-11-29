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
    "fused_v2_remat_rev": "CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2)",
    "hand_unfused": "hand CUDA, one kernel per op",
    "hand_fused": "hand CUDA, best fused",
    "hand_fused_rev": "hand CUDA, best fused, output pass in reverse order (post-hoc 2)",
    "torch_eager": "PyTorch eager",
    "torch_compile": "torch.compile",
    "triton": "Triton (best of its configs)",
    "cutile": "cuTile",
}
HAMMER = "fused_v2"
HAMMER_VARIANTS = ("fused_v2", "unfused_v2", "fused_v1", "fused_v2_remat", "fused_v2_remat_rev", "hand_fused_rev")   # Hammer's own rows and post-hoc variants: ablations, never competitors in C1-C7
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


def posthoc2_table(rows, best, sizes, out):
    """C9 (POST-HOC 2, registered after the post-hoc H100 run and before this one): walking the output pass of a two-pass plan
    in reverse order lets its first loads hit in L2 (the last slice of the input is what the first pass read last).
    C9 holds iff, at every decisive size (n >= 2^26),
      (a) diamond remat_rev is faster than diamond remat with non-overlapping p10-p90 ranges, AND
      (b) the saving is the signature of a cache effect: the ABSOLUTE saving dt = t(remat) - t(remat_rev) at 2^26 stays within
          [0.67, 1.5]x of the saving at 2^24 (an L2 hit saves a fixed number of bytes, because L2 has a fixed size, so the
          saving in milliseconds should not grow with n; a saving that scales with n would point at something else).
    The hand-CUDA twin gets the same change and its saving is reported as the control; the ratio against hand_fused_rev is shown
    for information, and so is the comparison with the ORIGINAL hand_fused (not like for like)."""
    fail_note = {(r["workload"], r["n"], r["system"]): (r["note"] or "did not run") for r in rows if not r["correct"]}
    out.append("### C9 (post-hoc 2, registered after the post-hoc H100 run): a reverse-order output pass\n")
    out.append("Diamond only. The only change is the order in which the output kernels visit elements; every element is computed from the same inputs by the same arithmetic. The hand-CUDA twin gets the same change, so the like-for-like rows compare the same trick. C1-C8 above are unchanged. A saving that is consistent with an L2 effect is an inference from timings, not a measurement of the cache.\n")
    out.append("| n | decisive | comparison | remat_rev ms | comparison ms | ratio | role | verdict |")
    out.append("|---:|:-:|---|---:|---:|---:|---|---|")
    verdicts = []
    spec = [("fused_v2_remat", "remat_rev vs remat (does the order help Hammer?)", "decides (a)"),
            ("hand_fused_rev", "remat_rev vs hand_fused_rev (same trick in hand CUDA)", "information"),
            ("hand_fused", "remat_rev vs the ORIGINAL hand_fused (not like for like)", "information")]
    for n in [x for x in sizes if x >= (1 << 24)]:
        h = best.get(("diamond", n, "fused_v2_remat_rev"))
        decisive = n >= DECISIVE_N
        for other, label, role in spec:
            o = best.get(("diamond", n, other))
            if h is None:
                failure = fail_note.get(("diamond", n, "fused_v2_remat_rev"))
                v = ("FAIL (reverse-order output incorrect: %s)" % failure) if failure is not None else "UNDECIDED (no measured remat_rev row: not run)"
                ratio = None
            elif o is None:
                v = "UNDECIDED (no correct %s row: %s)" % (DISPLAY.get(other, other), fail_note.get(("diamond", n, other), "not run"))
                ratio = None
            else:
                ratio = h["median_ms"] / o["median_ms"]
                if other == "fused_v2_remat":
                    separated = (h["p90"] is not None and o["p10"] is not None and h["p90"] < o["p10"])
                    v = "PASS" if (ratio < 1.0 and separated) else ("UNDECIDED (faster, ranges overlap)" if ratio < 1.0 else "FAIL")
                    if 0.985 < ratio < 1.0:
                        v = "UNDECIDED (positive gain below the registered 1.5% floor)"
                else:
                    v = "information only"
            if decisive and role.startswith("decides"):
                verdicts.append("UNDECIDED" if v.startswith("UNDECIDED") else v.split(" ")[0])
            out.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                n, "yes" if decisive else "no", label, fmt(h["median_ms"], 4) if h else "-", fmt(o["median_ms"], 4) if o else "-",
                ("%.2fx" % ratio) if ratio is not None else "-", role, v))
    # (b) the constant-saving test, and the hand-CUDA control, from absolute savings in ms
    out.append("\n| quantity | n = 2^24 | n = 2^26 | 2^26 / 2^24 | verdict |\n|---|---:|---:|---:|---|")
    def saving(system_fwd, system_rev, n):
        f, r = best.get(("diamond", n, system_fwd)), best.get(("diamond", n, system_rev))
        return None if (f is None or r is None) else f["median_ms"] - r["median_ms"]
    n_lo, n_hi = 1 << 24, DECISIVE_N
    sv = {}
    for label, fwd, rev in (("Hammer: t(remat) - t(remat_rev), ms", "fused_v2_remat", "fused_v2_remat_rev"),
                            ("control, hand CUDA: t(hand_fused) - t(hand_fused_rev), ms", "hand_fused", "hand_fused_rev")):
        lo, hi = saving(fwd, rev, n_lo), saving(fwd, rev, n_hi)
        sv[fwd] = (lo, hi)
        if lo is None or hi is None:
            ratio_s, v = "-", "UNDECIDED (a row is missing)"
        elif 0 < hi < 0.015 * best[("diamond", n_hi, fwd)]["median_ms"]:
            ratio_s, v = "-", "UNDECIDED (decisive gain below the registered 1.5% floor)"
        elif lo <= 0 or hi <= 0:
            ratio_s, v = "-", "no saving at one of the sizes"
        else:
            r = hi / lo
            ratio_s = "%.2fx" % r
            v = "constant saving (within 0.67-1.5x)" if 0.67 <= r <= 1.5 else "saving changes with n"
        out.append("| %s | %s | %s | %s | %s |" % (label, fmt(lo, 4), fmt(hi, 4), ratio_s, v))
        if fwd == "fused_v2_remat":
            verdicts.append("UNDECIDED" if v.startswith("UNDECIDED") else ("PASS" if v.startswith("constant") else "FAIL"))
    if not any(n >= DECISIVE_N for n in sizes) or not verdicts:
        overall = "UNDECIDED (no decisive-size rows)"
    elif "FAIL" in verdicts:
        overall = "FAIL (%d of %d required checks failed)" % (verdicts.count("FAIL"), len(verdicts))
    elif "UNDECIDED" in verdicts:
        overall = "UNDECIDED (%d of %d required checks undecided)" % (verdicts.count("UNDECIDED"), len(verdicts))
    else:
        overall = "PASS (%d of %d required checks)" % (len(verdicts), len(verdicts))
    out.append("\n| claim | statement | overall (decisive rows only) |\n|---|---|---|")
    out.append("| C9 (post-hoc 2) | a reverse-order output pass makes diamond remat faster, by a saving that does not grow with n | %s |" % overall)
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
    if any(r["system"] == "fused_v2_remat_rev" for r in rows):
        posthoc2_table(rows, best, sizes, out)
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
    sizes = sorted({(r["m"], r["n"], r["k"]) for r in g["results"]})
    for (m, n_, k_) in sizes:
        rows = [r for r in g["results"] if (r["m"], r["n"], r["k"]) == (m, n_, k_)]
        ok = sorted([r for r in rows if r["correct"]], key=lambda r: -r["gflops"])
        out.append(("**M = N = K = %d**\n" % m) if (m == n_ == k_) else ("**M = %d, N = %d, K = %d**\n" % (m, n_, k_)))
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
            scope = "Chapters 41–42" if any(r["system"] == "hammer_v2_t64x128" for r in post) else "Chapter 41"
            out.append(("\nPost-hoc kernel (%s, written after the first H100 results; descriptive, no pass threshold): " % scope) + "%s reaches %.1f%% of the best correct FP32 system and %.1f%% of the best correct system overall." % (
                h["system"], 100.0 * h["gflops"] / best32, 100.0 * h["gflops"] / bestall))
        out.append("")
        for r in rows:
            if not r["correct"]:
                out.append("- FAILED/NOT RUN: %s (%s)" % (r["system"], r.get("note", "")))
        out.append("")


# ----------------------------------------------------------------------------------------------------------------------
# Chapter 42: the FROZEN evaluator for acceptance criteria A1 to A8 of the BF16 projection (125_bench_lt_projection.cu).
# It is written, self-tested on synthetic rows and committed BEFORE any GPU run, so the verdicts cannot be shaped by the data. Every
# threshold below is the registered one in Section 42.5 and 42.6 of the chapter. A verdict is PASS, FAIL, UNDECIDED (the method or the data
# cannot support either), VOID (a criterion it depends on failed) or MANUAL (needs a human, for example the nsys kernel names).
# ----------------------------------------------------------------------------------------------------------------------

LT_PREFILL_RATIO_MAX = 1.05       # A4: ratio of medians in each batch
LT_AUDIT_RATIO_MIN = 0.97         # A4: below this the result is held until an identity audit
LT_HOST_LIMIT_US = 1.0            # A5: upper bound of the 95 percent interval
LT_VOID_GROUP_FRACTION = 0.25     # A5: a batch with more void groups than this fraction of its groups is voided
LT_CLOCK_DRIFT_MAX = 0.05         # A4, A5, A6: a batch whose SM clock varies by more than this fraction is voided


def lt_parse_clocks(path):
    """clocks.csv from `TZ=UTC nvidia-smi --query-gpu=timestamp,clocks.sm --format=csv,noheader,nounits -lms 100`; returns [(unix_us, mhz)]."""
    import datetime
    rows = []
    with open(path) as fh:
        for ln in fh:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) < 2:
                continue
            try:
                t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc)
                rows.append((t.timestamp() * 1e6, float(parts[1])))
            except ValueError:
                continue
    return rows


def lt_batch_clock_ok(row, clocks):
    """None when no clock log was supplied (the caller then says UNDECIDED), else True/False."""
    if clocks is None:
        return None
    t0, t1 = row.get("unix_start_us"), row.get("unix_end_us")
    if t0 is None or t1 is None:
        return None
    pts = [mhz for (t, mhz) in clocks if t0 <= t <= t1]
    if len(pts) < 2:
        return None
    return (max(pts) - min(pts)) / max(pts) <= LT_CLOCK_DRIFT_MAX


def lt_evaluate(a, b=None, clocks=None):
    """a: results of the correctness/identity/capture process; b: results of the timing process (may be the same dict). Returns an ordered dict id -> (verdict, why)."""
    v = {}
    c = (a or {}).get("correctness")
    if c is None:
        v["A1"] = ("NOT_RUN", "no correctness section")
    else:
        why = []
        bad = c["failed"] > 0 or c["fixtures_error"] > 0 or c["silent_wrong_outputs"] > 0 or c["aligned_served"] == 0 or len(c["registered"]) != 3 or not all(r["ok"] for r in c["registered"])
        if bad:
            v["A1"] = ("FAIL", "failed=%d errors=%d silent=%d aligned_served=%d registered_ok=%s" % (c["failed"], c["fixtures_error"], c["silent_wrong_outputs"], c["aligned_served"], [r["ok"] for r in c["registered"]]))
        else:
            rne = c.get("rne_hypothesis", "UNDECIDED")
            v["A1"] = ("PASS", "all served fixtures and the three registered shapes pass; rounding hypothesis (nearest-even store, FP32 partial sums): %s; %d aligned fixtures refused" % (rne, c["aligned_refused"]))
    # A2 and A3: identity must hold in EVERY process that timed anything
    procs = [x for x in (a, b) if x is not None]
    idrows, a3 = [], []
    for x in procs:
        idn = x.get("identity")
        if idn is None:
            v["A2"] = ("NOT_RUN", "a process has no identity section"); break
        idrows += idn["rows"]; a3.append(idn["a3_plans_equal_keys"])
        if sorted(r["shape"] for r in idn["rows"]) != ["D1", "D2", "P1"]:
            v["A2"] = ("FAIL", "identity must contain exactly P1, D1 and D2 in each process"); break
    else:
        okrows = all(r["bitwise_equal"] and r["algo_equal"] and r["kernel_sequence_equal"] and r["captures_ok"] and r["kernels_hammer"] > 0 for r in idrows)
        versions = {x["identity"]["cublaslt_version"] for x in procs}
        if okrows and len(versions) == 1:
            v["A2"] = ("PASS", "bitwise, whole-algorithm and kernel-sequence identity in %d process(es); nsys kernel names: MANUAL" % len(procs))
        else:
            v["A2"] = ("FAIL", "identity rows ok=%s, library versions=%s" % (okrows, sorted(versions)))
        cap = (b or a or {}).get("capture")
        created = 0 if cap is None else cap["plans_created_during_capture"] + cap["workspaces_created_during_capture"]
        v["A3"] = ("PASS", "plans equal keys in every process; nothing created inside a capture") if all(a3) and created == 0 else ("FAIL", "a3=%s created_in_capture=%s" % (a3, created))
    v.setdefault("A3", ("NOT_RUN", "no identity section"))
    cap = (b or a or {}).get("capture") or (a or {}).get("capture")
    if cap is None:
        v["A7"] = ("NOT_RUN", "no capture section")
    else:
        keys = ["warm_calls_ok", "captured_calls_ok", "capture_ended_ok", "graph_replay_bitwise_equal_to_eager", "two_streams_bitwise_equal_to_serial"]
        ok = all(cap[k] for k in keys) and cap["plans_created_during_capture"] == 0 and cap["workspaces_created_during_capture"] == 0 and cap["capture_refusals_during_capture"] == 0
        if not ok:
            v["A7"] = ("FAIL", {k: cap[k] for k in keys})
        else:
            v["A7"] = ("PASS", "graph replay equals eager, nothing created under capture" + ("" if cap["two_stream_workspace_exercised"] else "; two-stream workspace sharing NOT EXERCISED (the chosen algorithm needs no workspace)"))
    v["A8"] = ("PASS", "no silent wrong outputs, no errors") if c is not None and c["silent_wrong_outputs"] == 0 and c["fixtures_error"] == 0 else (("FAIL", "silent wrong outputs or errors") if c is not None else ("NOT_RUN", "no correctness section"))
    gate = [v.get(k, ("NOT_RUN", ""))[0] for k in ("A1", "A2", "A3", "A7")]
    t = b if b is not None else a
    if any(g != "PASS" for g in gate):
        for k in ("A4", "A5", "A6"):
            v[k] = ("VOID", "A1, A2, A3 and A7 must all pass before any timing counts (stop rule)")
        return v
    # A4
    lat = [r for r in (t or {}).get("latency", []) if r["shape"] == "P1"]
    if len(lat) < 3:
        v["A4"] = ("NOT_RUN", "fewer than three P1 batches")
    else:
        cl = [lt_batch_clock_ok(r, clocks) for r in lat]
        if any(x is None for x in cl):
            v["A4"] = ("UNDECIDED", "no usable clock log for every batch (clocks.csv is required)")
        elif not all(cl):
            v["A4"] = ("UNDECIDED", "a batch's SM clock drifted by more than %.0f percent" % (100 * LT_CLOCK_DRIFT_MAX))
        else:
            ratios = [r["ratio"] for r in lat]
            if any(x > LT_PREFILL_RATIO_MAX for x in ratios): v["A4"] = ("FAIL", "ratios %s" % ratios)
            elif any(x < LT_AUDIT_RATIO_MIN for x in ratios): v["A4"] = ("AUDIT_REQUIRED", "ratio below %.2f: an identity audit must pass before this counts: %s" % (LT_AUDIT_RATIO_MIN, ratios))
            else: v["A4"] = ("PASS", "ratios %s" % ratios)
    # A5
    host = [r for r in (t or {}).get("host", [])]
    parts = {}
    for sh in ("D1", "D2"):
        rs = [r for r in host if r["shape"] == sh]
        if len(rs) < 3: parts[sh] = ("NOT_RUN", "fewer than three batches"); continue
        cl = [lt_batch_clock_ok(r, clocks) for r in rs]
        if any(x is None for x in cl): parts[sh] = ("UNDECIDED", "no usable clock log for every batch"); continue
        if not all(cl): parts[sh] = ("UNDECIDED", "a batch's SM clock drifted by more than %.0f percent" % (100 * LT_CLOCK_DRIFT_MAX)); continue
        if not all(r["method_valid"] for r in rs): parts[sh] = ("UNDECIDED", "null or positive control failed in a batch: the method cannot support the claim"); continue
        hv = [next(x for x in r["comparisons"] if x["label"] == "hammer_vs_direct") for r in rs]
        used = [x["groups_used"] + x["groups_void"] for x in hv]
        if any(x["groups_void"] > LT_VOID_GROUP_FRACTION * u for x, u in zip(hv, used)): parts[sh] = ("UNDECIDED", "more than a quarter of the groups were void in a batch"); continue
        his = [x["ci95_hi_us"] for x in hv]; los = [x["ci95_lo_us"] for x in hv]
        if all(h < LT_HOST_LIMIT_US for h in his): parts[sh] = ("PASS", "upper bounds %s" % his)
        elif any(l >= LT_HOST_LIMIT_US for l in los): parts[sh] = ("FAIL", "lower bounds %s" % los)
        else: parts[sh] = ("UNDECIDED", "an interval straddles one microsecond: upper bounds %s" % his)
    order = ["FAIL", "UNDECIDED", "NOT_RUN", "PASS"]
    worst = min(parts.values(), key=lambda p: order.index(p[0]))
    v["A5"] = (worst[0], "; ".join("%s: %s (%s)" % (k, p[0], p[1]) for k, p in parts.items()))
    # A6
    inc = (t or {}).get("incumbent", {})
    rows = inc.get("rows", []) if isinstance(inc, dict) else []
    res6 = []
    for sh in ("P1", "D1", "D2"):
        rs = [r for r in rows if r["shape"] == sh]
        if len(rs) < 3: res6.append((sh, "NOT_RUN")); continue
        cl = [lt_batch_clock_ok(r, clocks) for r in rs]
        if any(x is None for x in cl) or not all(cl): res6.append((sh, "UNDECIDED")); continue
        res6.append((sh, "PASS" if all(r.get("incumbent_correct_vs_relu_reference", False) and r["hammer_p90_us"] < r["incumbent_p10_us"] for r in rs) else "FAIL"))
    w6 = min(res6, key=lambda p: order.index(p[1]))
    v["A6"] = (w6[1], ", ".join("%s %s" % p for p in res6) + "; the incumbent's error is in the JSON (relu reference; elements that carry information are counted)")
    return v


def lt_table(v):
    out = ["| criterion | verdict | evidence |", "|---|---|---|"]
    for k in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
        verdict, why = v.get(k, ("NOT_RUN", ""))
        out.append("| %s | %s | %s |" % (k, verdict, str(why).replace("|", "/")))
    return out


def lt_self_test():
    """Synthetic rows (NOT results) for every branch of the evaluator."""
    import copy
    def idrow(sh): return {"shape": sh, "bitwise_equal": True, "algo_equal": True, "kernel_sequence_equal": True, "captures_ok": True, "kernels_hammer": 1, "kernels_direct": 1}
    def cmp_(lo, hi, void=0): return [{"label": "hammer_vs_direct", "ci95_lo_us": lo, "ci95_hi_us": hi, "groups_used": 600 - void, "groups_void": void}]
    def batch(sh, i, t0, ratio=1.0): return {"shape": sh, "batch": i, "ratio": ratio, "unix_start_us": t0, "unix_end_us": t0 + 5e4}
    base = {
        "correctness": {"failed": 0, "fixtures_error": 0, "silent_wrong_outputs": 0, "aligned_served": 12, "aligned_refused": 0, "rne_hypothesis": "TESTED_PASS", "registered": [{"ok": True}] * 3},
        "identity": {"cublaslt_version": 120000, "a3_plans_equal_keys": True, "rows": [idrow("P1"), idrow("D1"), idrow("D2")]},
        "capture": {"warm_calls_ok": True, "captured_calls_ok": True, "capture_ended_ok": True, "graph_replay_bitwise_equal_to_eager": True, "two_streams_bitwise_equal_to_serial": True,
                    "plans_created_during_capture": 0, "workspaces_created_during_capture": 0, "capture_refusals_during_capture": 0, "two_stream_workspace_exercised": True},
        "latency": [batch("P1", i, 1e6 * (i + 1)) for i in range(3)],
        "host": [dict(batch(sh, i, 2e6 + 1e5 * i + (0 if sh == "D1" else 1e6)), method_valid=True, comparisons=cmp_(0.1, 0.6)) for sh in ("D1", "D2") for i in range(3)],
        "incumbent": {"rows": [dict(batch(sh, i, 4e6 + 1e5 * i), hammer_p90_us=10.0, incumbent_p10_us=20.0, incumbent_correct_vs_relu_reference=True) for sh in ("P1", "D1", "D2") for i in range(3)]},
    }
    clocks = [(t * 1e4, 1980.0) for t in range(0, 600)]            # steady clock covering every synthetic batch (one sample per 10 ms)
    def ev(mut=None, clk=clocks):
        d = copy.deepcopy(base)
        if mut: mut(d)
        return lt_evaluate(d, None, clk)
    n_checks = [0]
    def expect(name, key, want, mut=None, clk=clocks):
        n_checks[0] += 1
        got = ev(mut, clk)[key][0]
        assert got == want, "%s: %s expected %s, got %s (%s)" % (name, key, want, got, ev(mut, clk)[key][1])
    expect("all good", "A1", "PASS"); expect("all good", "A2", "PASS"); expect("all good", "A3", "PASS"); expect("all good", "A4", "PASS")
    expect("all good", "A5", "PASS"); expect("all good", "A6", "PASS"); expect("all good", "A7", "PASS"); expect("all good", "A8", "PASS")
    expect("an errored fixture fails A1", "A1", "FAIL", lambda d: d["correctness"].update(fixtures_error=1))
    expect("no aligned fixture served fails A1", "A1", "FAIL", lambda d: d["correctness"].update(aligned_served=0))
    expect("a failed registered shape fails A1", "A1", "FAIL", lambda d: d["correctness"]["registered"].__setitem__(1, {"ok": False}))
    expect("a silent wrong output fails A8", "A8", "FAIL", lambda d: d["correctness"].update(silent_wrong_outputs=1))
    expect("different algorithm voids timing", "A2", "FAIL", lambda d: d["identity"]["rows"][1].update(algo_equal=False))
    expect("an A2 failure voids A4", "A4", "VOID", lambda d: d["identity"]["rows"][1].update(algo_equal=False))
    expect("an A7 failure voids A5", "A5", "VOID", lambda d: d["capture"].update(graph_replay_bitwise_equal_to_eager=False))
    expect("an empty captured kernel sequence fails A2", "A2", "FAIL", lambda d: d["identity"]["rows"][0].update(kernels_hammer=0))
    expect("a plan created under capture fails A3", "A3", "FAIL", lambda d: d["capture"].update(plans_created_during_capture=1))
    expect("a workspace created under capture fails A7", "A7", "FAIL", lambda d: d["capture"].update(workspaces_created_during_capture=1))
    expect("A4 ratio 1.06 in one batch fails", "A4", "FAIL", lambda d: d["latency"][1].update(ratio=1.06))
    expect("A4 ratio exactly 1.05 passes", "A4", "PASS", lambda d: d["latency"][1].update(ratio=1.05))
    expect("A4 ratio 0.95 requires an audit", "A4", "AUDIT_REQUIRED", lambda d: d["latency"][2].update(ratio=0.95))
    expect("A4 without a clock log is undecided", "A4", "UNDECIDED", None, None)
    expect("A4 with a drifting clock is undecided", "A4", "UNDECIDED", None, [(t * 1e4, 1980.0 if t % 2 else 1700.0) for t in range(600)])
    expect("A5 upper bound 1.0 fails to pass (straddle)", "A5", "UNDECIDED", lambda d: d["host"][0].update(comparisons=cmp_(0.5, 1.0)))
    expect("A5 interval straddling one microsecond is undecided", "A5", "UNDECIDED", lambda d: d["host"][0].update(comparisons=cmp_(0.5, 1.4)))
    expect("A5 interval wholly above one microsecond fails", "A5", "FAIL", lambda d: d["host"][4].update(comparisons=cmp_(1.2, 1.9)))
    expect("A5 with a failed control is undecided", "A5", "UNDECIDED", lambda d: d["host"][2].update(method_valid=False))
    expect("A5 with a quarter of the groups void is undecided", "A5", "UNDECIDED", lambda d: d["host"][3].update(comparisons=cmp_(0.1, 0.6, void=200)))
    expect("A6 overlapping p10 to p90 ranges fail", "A6", "FAIL", lambda d: d["incumbent"]["rows"][4].update(hammer_p90_us=25.0))
    expect("missing registered correctness cannot pass", "A1", "FAIL", lambda d: d["correctness"].update(registered=[]))
    expect("empty identity cannot pass", "A2", "FAIL", lambda d: d["identity"].update(rows=[]))
    expect("duplicate identity shape cannot pass", "A2", "FAIL", lambda d: d["identity"]["rows"][1].update(shape="P1"))
    expect("incorrect incumbent cannot establish replacement", "A6", "FAIL", lambda d: d["incumbent"]["rows"][0].update(incumbent_correct_vs_relu_reference=False))
    got = ev(lambda d: d["capture"].update(two_stream_workspace_exercised=False))["A7"]
    assert got[0] == "PASS" and "NOT EXERCISED" in got[1], got
    print("lt evaluator self-test: %d verdict checks passed" % (n_checks[0] + 1))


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

    # ---- C9 (post-hoc 2): synthetic rows at two sizes ----
    def c9rows(n, fwd, rev, hfwd, hrev, spread=0.003):
        def r(plan, mode, ms):
            return {"plan": plan, "workload": "diamond", "mode": mode, "n": n, "kernels": 2, "correct": True, "median_ms": ms,
                    "p10_ms": ms * (1 - spread), "p90_ms": ms * (1 + spread), "useful_gbps": 100.0}
        return [r("diamond_fused_v2_remat", "fused_v2_remat", fwd), r("diamond_fused_v2_remat_rev", "fused_v2_remat_rev", rev),
                r("diamond_hand_fused_w1", "hand_fused", hfwd), r("diamond_hand_fused_rev_w1", "hand_fused_rev", hrev)]
    def c9text(res):
        c = {"schema": 1, "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "results": res}
        o = []
        cuda_tables(c, None, o)
        return "\n".join(o)
    # constant absolute saving (0.01 ms at both sizes): PASS
    ok9 = c9text(c9rows(1 << 24, 0.0700, 0.0600, 0.0690, 0.0590) + c9rows(1 << 26, 0.2800, 0.2700, 0.2750, 0.2650))
    assert "| C9 (post-hoc 2) |" in ok9 and "PASS (2 of 2 required checks)" in ok9.split("| C9 (post-hoc 2) |")[-1], ok9
    # a saving that grows 4x with n is not the signature of a cache effect: FAIL (b), even though (a) passes
    bad9 = c9text(c9rows(1 << 24, 0.0700, 0.0690, 0.0690, 0.0680) + c9rows(1 << 26, 0.2800, 0.2600, 0.2750, 0.2650))
    assert "FAIL (1 of 2 required checks failed)" in bad9.split("| C9 (post-hoc 2) |")[-1], bad9
    # no saving at all, or inside the noise, must never pass
    none9 = c9text(c9rows(1 << 24, 0.0700, 0.0700, 0.0690, 0.0690) + c9rows(1 << 26, 0.2800, 0.2800, 0.2750, 0.2750))
    assert "PASS" not in none9.split("| C9 (post-hoc 2) |")[-1], none9
    noisy9 = c9text(c9rows(1 << 24, 0.0700, 0.0690, 0.0690, 0.0680, spread=0.05) + c9rows(1 << 26, 0.2800, 0.2790, 0.2750, 0.2740, spread=0.05))
    assert "PASS" not in noisy9.split("| C9 (post-hoc 2) |")[-1] and "UNDECIDED" in noisy9.split("| C9 (post-hoc 2) |")[-1], noisy9
    tiny9 = c9text(c9rows(1 << 24, 0.0700, 0.0672, 0.0690, 0.0662, spread=0.0001) + c9rows(1 << 26, 0.2800, 0.2772, 0.2750, 0.2722, spread=0.0001))
    assert "UNDECIDED" in tiny9.split("| C9 (post-hoc 2) |")[-1], tiny9
    # a missing hand twin must not decide anything about Hammer's own claim, and a missing 2^24 row leaves (b) undecided
    nolo9 = c9text(c9rows(1 << 26, 0.2800, 0.2700, 0.2750, 0.2650))
    assert "UNDECIDED" in nolo9.split("| C9 (post-hoc 2) |")[-1], nolo9
    # a reverse-order variant is never ranked as an external competitor
    assert "fastest external system (CUDA Hammer, rematerialization, output pass in reverse" not in ok9
    assert "fastest external system (hand CUDA, best fused, output pass in reverse" not in ok9

    assert "FAIL (Hammer output incorrect: synthetic hammer wrong)" in text, "a wrong Hammer row must FAIL the claim"
    assert "UNDECIDED (faster, but the p10-p90 ranges overlap" in text, "a faster claim inside the noise must not pass"
    assert "V1-FAILED" in text, "a failing Chapter 18 plan must be labelled, not hidden"
    # ---- GEMM rows of different SHAPES must be tabled separately, never merged under one square heading (Chapter 42) ----
    def grow(sys_, m, n, k, gf, fam="hammer", prec="fp32"):
        return {"system": sys_, "family": fam, "precision": prec, "m": m, "n": n, "k": k, "correct": True, "median_ms": 1.0, "gflops": gf, "tolerance": 1e-4}
    gem = {"schema": 1, "kind": "gemm", "device": {"name": "SYNTHETIC", "cc": "0.0", "sms": 1}, "settings": {}, "results": [
        grow("hammer_v2_t128x128", 1024, 1024, 1024, 100.0), grow("cublasLt_fp32", 1024, 1024, 1024, 200.0, "cublasLt"),
        grow("hammer_v2_t64x128", 1024, 14336, 4096, 150.0), grow("cublasLt_fp32", 1024, 14336, 4096, 300.0, "cublasLt")]}
    gout = []
    gemm_tables(gem, gout)
    gtext = "\n".join(gout)
    assert "**M = N = K = 1024**" in gtext and "**M = 1024, N = 14336, K = 4096**" in gtext, gtext
    assert gtext.count("| hammer_v2_t64x128 (post-hoc) |") == 1 and gtext.count("| hammer_v2_t128x128 (post-hoc) |") == 1, "each shape's table lists only its own rows"
    print(text)
    lt_self_test()
    print("\nself-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda"); ap.add_argument("--python"); ap.add_argument("--gemm"); ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--lt", help="results_lt.json of the correctness/identity/capture process (Chapter 42)")
    ap.add_argument("--lt-timing", help="results_lt.json of the timing process, if it is a separate run")
    ap.add_argument("--clocks", help="clocks.csv from nvidia-smi, run with TZ=UTC")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    if a.lt:
        lt_a = json.load(open(a.lt)); lt_b = json.load(open(a.lt_timing)) if a.lt_timing else None
        lines = lt_table(lt_evaluate(lt_a, lt_b, lt_parse_clocks(a.clocks) if a.clocks else None))
        text = "\n".join(lines) + "\n"
        if a.out:
            open(a.out, "w").write(text); print("wrote", a.out)
        else:
            sys.stdout.write(text)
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
