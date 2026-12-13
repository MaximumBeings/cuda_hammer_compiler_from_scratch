#!/usr/bin/env python3
"""Chapter 38: the Python side of the Part 8 benchmarks -- torch eager, torch.compile, Triton, cuTile.

Runs the SAME four workloads as 111_bench_cuda.cu (diamond, chain8, sumchain, meancenter) with the
SAME rules: correctness against a float64 reference first (a system that fails is recorded as
failed and is not timed), CUDA-event timing around the complete operation, an L2 flush before every
timed repetition, median of --reps repetitions. Output is JSON in the schema collect_results.py reads.

Systems
  torch_eager     the operation sequence the IR describes, one PyTorch op per IR node
  torch_compile   the same function through torch.compile (TorchInductor -> Triton), compile time recorded
  triton[...]     hand-written fused Triton kernels (what an expert writes); several (BLOCK, num_warps)
                  configurations are timed and ALL are reported -- collect_results.py takes the best
  cutile          cuTile Python (cuda.tile) kernels, if cuda.tile imports on this machine

STATUS OF THIS FILE: written against torch 2.x, Triton 3.x and the cuTile Python 1.8.1 documentation.
It was syntax-checked, but the kernels were NOT executed when this chapter was written (the authoring
machine has no GPU). Every system therefore goes through the correctness check, and any exception is
recorded as a failed row with the exception text -- never silently skipped and never replaced by a
number. Inputs are drawn from the same distribution as the CUDA harness (uniform in [-1, 1)) but
by torch's generator, so they are not bit-identical to the CUDA harness's inputs.

Usage: python3 116_bench_python.py --json results_python.json [--sizes 65536,1048576,16777216,67108864] [--reps 100]
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import torch

try:
    import triton
    import triton.language as tl
except Exception as exc:  # pragma: no cover - reported in the JSON header
    triton = None
    tl = None
    TRITON_ERR = repr(exc)
else:
    TRITON_ERR = None

try:
    import cuda.tile as ct  # cuTile Python
    CUTILE_ERR = None
except Exception as exc:  # pragma: no cover
    ct = None
    CUTILE_ERR = repr(exc)

MIN_FLOATS = {"diamond": 3.0, "chain8": 3.0, "sumchain": 2.0, "meancenter": 3.0}
EAGER_KERNELS = {"diamond": 8, "chain8": 8, "sumchain": 5, "meancenter": 4}
TOL = 2e-5          # mixed abs/rel; scalar reductions are judged against sum|terms| (see check())
PROBE_N = 2048      # a multiple of cuTile's tile; small enough that diamond's elementwise term is visible


# ----------------------------------------------------------------------------------------------
# Inputs and float64 references
# ----------------------------------------------------------------------------------------------
def make_inputs(workload, n, dev):
    g = torch.Generator(device=dev)
    g.manual_seed(1234)

    def vec():
        return torch.rand(n, generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0

    if workload == "diamond":
        return {"a": vec(), "b": torch.full((1,), 0.5, device=dev)}
    if workload == "chain8":
        return {"a": vec(), "b": torch.full((1,), 0.5, device=dev), "c": vec()}
    if workload == "sumchain":
        return {"a": vec(), "c": vec()}
    if workload == "meancenter":
        return {"x": vec() + 0.5, "inv": torch.full((1,), 1.0 / n, device=dev), "neg": torch.full((1,), -1.0, device=dev)}
    raise ValueError(workload)


def reference(workload, inp):
    d = {k: v.double() for k, v in inp.items()}
    relu = torch.relu
    if workload == "diamond":
        t5 = ((relu(d["a"]) * d["b"] + d["b"]) * d["b"]) + d["b"]
        return (t5.sum() + t5 * d["b"]).reshape(-1)
    if workload == "chain8":
        t3 = relu(d["a"] * d["b"] + d["c"])
        t6 = relu(t3 * d["b"] + d["c"])
        return t6 * d["b"] + d["c"]
    if workload == "sumchain":
        return (relu(d["a"] * d["c"] + d["a"]) * d["c"]).sum().reshape(1)
    if workload == "meancenter":
        s = d["x"].sum()
        return d["x"] + (s * d["inv"]) * d["neg"]
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------------
# torch eager / torch.compile: one function per workload, written op for op like the IR
# ----------------------------------------------------------------------------------------------
def f_diamond(a, b):
    t1 = torch.relu(a)
    t2 = t1 * b
    t3 = t2 + b
    t4 = t3 * b
    t5 = t4 + b
    s = t5.sum()
    y2 = t5 * b
    return s + y2


def f_chain8(a, b, c):
    t1 = a * b
    t2 = t1 + c
    t3 = torch.relu(t2)
    t4 = t3 * b
    t5 = t4 + c
    t6 = torch.relu(t5)
    t7 = t6 * b
    return t7 + c


def f_sumchain(a, c):
    t1 = a * c
    t2 = t1 + a
    t3 = torch.relu(t2)
    t4 = t3 * c
    return t4.sum()


def f_meancenter(x, inv, neg):
    s = x.sum()
    m = s * inv
    nm = m * neg
    return x + nm


TORCH_FN = {"diamond": (f_diamond, ("a", "b")), "chain8": (f_chain8, ("a", "b", "c")),
            "sumchain": (f_sumchain, ("a", "c")), "meancenter": (f_meancenter, ("x", "inv", "neg"))}


# ----------------------------------------------------------------------------------------------
# Triton: hand-written fused kernels. Reductions use one atomic_add per program (a program covers
# BLOCK elements), the same structure as the hand-CUDA baseline minus the grid-stride loop.
# ----------------------------------------------------------------------------------------------
if triton is not None:

    @triton.jit
    def _tri_chain8(a_ptr, b_ptr, c_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        c = tl.load(c_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr)
        t = tl.maximum(a * b + c, 0.0)
        t = tl.maximum(t * b + c, 0.0)
        tl.store(y_ptr + offs, t * b + c, mask=mask)

    @triton.jit
    def _tri_sumchain(a_ptr, c_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        c = tl.load(c_ptr + offs, mask=mask, other=0.0)
        t = tl.maximum(a * c + a, 0.0) * c
        t = tl.where(mask, t, 0.0)
        tl.atomic_add(out_ptr, tl.sum(t, axis=0))

    @triton.jit
    def _tri_diamond_sum(a_ptr, b_ptr, s_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr)
        t5 = ((tl.maximum(a, 0.0) * b + b) * b) + b
        t5 = tl.where(mask, t5, 0.0)
        tl.atomic_add(s_ptr, tl.sum(t5, axis=0))

    @triton.jit
    def _tri_diamond_out(a_ptr, b_ptr, s_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr)
        s = tl.load(s_ptr)
        t5 = ((tl.maximum(a, 0.0) * b + b) * b) + b
        tl.store(y_ptr + offs, s + t5 * b, mask=mask)

    @triton.jit
    def _tri_sum(x_ptr, s_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
        tl.atomic_add(s_ptr, tl.sum(x, axis=0))

    @triton.jit
    def _tri_center(x_ptr, s_ptr, inv_ptr, neg_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        nm = (tl.load(s_ptr) * tl.load(inv_ptr)) * tl.load(neg_ptr)
        tl.store(y_ptr + offs, x + nm, mask=mask)

TRITON_CONFIGS = [(1024, 4), (2048, 4), (4096, 8), (8192, 8)]


def triton_runner(workload, inp, n, block, warps):
    """Returns (callable producing the result tensor, kernel count)."""
    dev = next(iter(inp.values())).device
    grid = (triton.cdiv(n, block),)
    if workload == "chain8":
        y = torch.full((n,), float("nan"), device=dev)
        return (lambda: (_tri_chain8[grid](inp["a"], inp["b"], inp["c"], y, n, BLOCK=block, num_warps=warps), y)[1]), 1
    if workload == "sumchain":
        out = torch.full((1,), float("nan"), device=dev)

        def run():
            out.zero_()
            _tri_sumchain[grid](inp["a"], inp["c"], out, n, BLOCK=block, num_warps=warps)
            return out
        return run, 2   # memset + kernel
    if workload == "diamond":
        s = torch.full((1,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            s.zero_()
            _tri_diamond_sum[grid](inp["a"], inp["b"], s, n, BLOCK=block, num_warps=warps)
            _tri_diamond_out[grid](inp["a"], inp["b"], s, y, n, BLOCK=block, num_warps=warps)
            return y
        return run, 3
    if workload == "meancenter":
        s = torch.full((1,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            s.zero_()
            _tri_sum[grid](inp["x"], s, n, BLOCK=block, num_warps=warps)
            _tri_center[grid](inp["x"], s, inp["inv"], inp["neg"], y, n, BLOCK=block, num_warps=warps)
            return y
        return run, 3
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------------
# cuTile Python (cuda.tile). Written from the 1.8.1 documentation; sizes are multiples of the tile.
# Reductions write one partial sum per tile and a torch sum finishes them, so those rows count 2 kernels.
# ----------------------------------------------------------------------------------------------
CUTILE_TILE = 2048
if ct is not None:
    ConstInt = ct.Constant[int]

    @ct.kernel
    def _ct_chain8(a, b, c, y, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tc = ct.load(c, index=(pid,), shape=(tile,))
        tb = ct.load(b, index=(0,), shape=())
        t = ct.maximum(ta * tb + tc, 0.0)
        t = ct.maximum(t * tb + tc, 0.0)
        ct.store(y, index=(pid,), tile=t * tb + tc)

    @ct.kernel
    def _ct_sumchain(a, c, partial, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tc = ct.load(c, index=(pid,), shape=(tile,))
        t = ct.maximum(ta * tc + ta, 0.0) * tc
        ct.store(partial, index=(pid,), tile=ct.sum(t, axis=0, keepdims=True))

    @ct.kernel
    def _ct_diamond_part(a, b, partial, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tb = ct.load(b, index=(0,), shape=())
        t5 = ((ct.maximum(ta, 0.0) * tb + tb) * tb) + tb
        ct.store(partial, index=(pid,), tile=ct.sum(t5, axis=0, keepdims=True))

    @ct.kernel
    def _ct_diamond_out(a, b, s, y, tile: ConstInt):
        pid = ct.bid(0)
        ta = ct.load(a, index=(pid,), shape=(tile,))
        tb = ct.load(b, index=(0,), shape=())
        ts = ct.load(s, index=(0,), shape=())
        t5 = ((ct.maximum(ta, 0.0) * tb + tb) * tb) + tb
        ct.store(y, index=(pid,), tile=ts + t5 * tb)

    @ct.kernel
    def _ct_sum_part(x, partial, tile: ConstInt):
        pid = ct.bid(0)
        tx = ct.load(x, index=(pid,), shape=(tile,))
        ct.store(partial, index=(pid,), tile=ct.sum(tx, axis=0, keepdims=True))

    @ct.kernel
    def _ct_center(x, s, inv, neg, y, tile: ConstInt):
        pid = ct.bid(0)
        tx = ct.load(x, index=(pid,), shape=(tile,))
        nm = (ct.load(s, index=(0,), shape=()) * ct.load(inv, index=(0,), shape=())) * ct.load(neg, index=(0,), shape=())
        ct.store(y, index=(pid,), tile=tx + nm)


def cutile_runner(workload, inp, n):
    dev = next(iter(inp.values())).device
    if n % CUTILE_TILE:
        raise RuntimeError("cuTile runner requires n to be a multiple of the tile size %d" % CUTILE_TILE)
    tiles = n // CUTILE_TILE
    grid = (tiles, 1, 1)
    stream = torch.cuda.current_stream

    def launch(kernel, *args):
        ct.launch(stream(), grid, kernel, args + (CUTILE_TILE,))

    if workload == "chain8":
        y = torch.full((n,), float("nan"), device=dev)
        return (lambda: (launch(_ct_chain8, inp["a"], inp["b"], inp["c"], y), y)[1]), 1
    if workload == "sumchain":
        part = torch.full((tiles,), float("nan"), device=dev)
        return (lambda: (launch(_ct_sumchain, inp["a"], inp["c"], part), part.sum().reshape(1))[1]), 2
    if workload == "diamond":
        part = torch.full((tiles,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            launch(_ct_diamond_part, inp["a"], inp["b"], part)
            s = part.sum().reshape(1)
            launch(_ct_diamond_out, inp["a"], inp["b"], s, y)
            return y
        return run, 4
    if workload == "meancenter":
        part = torch.full((tiles,), float("nan"), device=dev)
        y = torch.full((n,), float("nan"), device=dev)

        def run():
            launch(_ct_sum_part, inp["x"], part)
            s = part.sum().reshape(1)
            launch(_ct_center, inp["x"], s, inp["inv"], inp["neg"], y)
            return y
        return run, 4
    raise ValueError(workload)


# ----------------------------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------------------------
def abs_scale(workload, inp):
    """sum of |terms| of the scalar reduction (sumchain): the natural scale of its rounding error; 0 otherwise."""
    if workload != "sumchain":
        return 0.0
    a, c = inp["a"].double(), inp["c"].double()
    return float((torch.relu(a * c + a) * c).abs().sum())


def check(result, ref, scale=0.0):
    got = result.double().reshape(-1)
    if got.numel() != ref.numel():
        return False, None
    if not bool(torch.isfinite(got).all()) or not bool(torch.isfinite(ref).all()):
        return False, None
    if scale > 0.0 and got.numel() == 1:
        e = ((got - ref).abs() / scale).item()
        return bool(e <= TOL), e
    rel = ((got - ref).abs() / (1.0 + ref.abs())).max().item()
    return bool(rel <= TOL), rel


SPIN_CYCLES = None


def calibrate_spin(us=300.0):
    """cycles for torch.cuda._sleep() to keep the GPU busy for `us` microseconds (None if _sleep does not exist)."""
    if not hasattr(torch.cuda, "_sleep"):
        return None
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    a.record(); torch.cuda._sleep(20_000_000); b.record(); b.synchronize()
    ms = a.elapsed_time(b)
    return int(20_000_000 * (us * 1e-3) / ms) if ms > 0 else None


def time_it(fn, reps, warm, flush):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ms = []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        if flush is not None:
            flush.sum()            # READ the buffer: evicts L2 without leaving it full of dirty lines
        if SPIN_CYCLES:
            torch.cuda._sleep(SPIN_CYCLES)   # keep the GPU busy while the host enqueues the timed call
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ms.append(e0.elapsed_time(e1))
    ms.sort()
    return {"median_ms": statistics.median(ms), "min_ms": ms[0], "p10_ms": ms[len(ms) // 10],
            "p90_ms": ms[(len(ms) * 9) // 10], "mean_ms": statistics.fmean(ms), "reps": len(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results_python.json")
    ap.add_argument("--sizes", default="65536,1048576,16777216,67108864")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--workloads", default="chain8,sumchain,meancenter,diamond")
    ap.add_argument("--no-flush", action="store_true")
    ap.add_argument("--no-spin", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("no CUDA device available to torch; nothing to measure", file=sys.stderr)
        return 3
    global SPIN_CYCLES
    SPIN_CYCLES = None if args.no_spin else calibrate_spin()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    l2 = getattr(props, "L2_cache_size", 50 * 1024 * 1024)
    flush = None if args.no_flush else torch.empty(max(2 * l2, 64 << 20) // 4, dtype=torch.float32, device=dev)
    header = {
        "schema": 1, "kind": "python",
        "device": {"name": props.name, "cc": "%d.%d" % (props.major, props.minor), "sms": props.multi_processor_count},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                     "triton": getattr(triton, "__version__", None), "triton_error": TRITON_ERR,
                     "cutile_error": CUTILE_ERR},
        "settings": {"reps": args.reps, "warmup": args.warmup, "l2_flush": flush is not None, "flush": "read", "spin_cycles": SPIN_CYCLES, "tolerance": TOL, "probe_n": PROBE_N},
    }
    rows = []
    header["results"] = rows
    def checkpoint():
        tmp = Path(args.json + ".tmp")
        tmp.write_text(json.dumps(header, indent=1, allow_nan=False) + "\n")
        os.replace(tmp, args.json)
    checkpoint()
    # The probe size runs first, with every system, untimed (3 repetitions, rows marked probe). The collector treats a
    # system that fails ANY probe row as failed at every size, because at large n some outputs cannot reveal an error.
    sizes = list(dict.fromkeys([PROBE_N] + [int(s) for s in args.sizes.split(",")]))
    if any(n <= 0 for n in sizes) or args.reps < 1 or args.warmup < 0:
        raise ValueError("sizes/reps must be positive and warmup nonnegative")
    workloads = args.workloads.split(",")
    failures = 0
    for n in sizes:
        probe = (n == PROBE_N)
        for wl in workloads:
            inp = make_inputs(wl, n, dev)
            ref = reference(wl, inp)
            candidates = []   # (system label, builder returning (callable, kernels), extra)
            fn, names = TORCH_FN[wl]
            candidates.append(("torch_eager", lambda fn=fn, names=names: ((lambda: fn(*[inp[k] for k in names])), EAGER_KERNELS[wl]), {}))
            if not args.no_compile:
                def build_compiled(fn=fn, names=names):
                    torch._dynamo.reset()
                    cf = torch.compile(fn, fullgraph=True, dynamic=False)
                    t0 = time.perf_counter()
                    cf(*[inp[k] for k in names])
                    torch.cuda.synchronize()
                    build_compiled.compile_s = time.perf_counter() - t0
                    return (lambda: cf(*[inp[k] for k in names])), None
                candidates.append(("torch_compile", build_compiled, {"compile_note": "first-call time recorded as compile_s"}))
            if triton is not None:
                for block, warps in TRITON_CONFIGS:
                    candidates.append(("triton[BLOCK=%d,warps=%d]" % (block, warps),
                                       lambda b=block, w=warps: triton_runner(wl, inp, n, b, w), {}))
            if ct is not None:
                candidates.append(("cutile[tile=%d]" % CUTILE_TILE, lambda: cutile_runner(wl, inp, n), {}))
            def missing_framework(message):
                raise RuntimeError(message)
            if triton is None:
                candidates.append(("triton", lambda: missing_framework(TRITON_ERR), {}))
            if ct is None:
                candidates.append(("cutile", lambda: missing_framework(CUTILE_ERR), {}))
            for label, builder, extra in candidates:
                row = {"workload": wl, "system": label, "n": n, "min_floats_per_elem": MIN_FLOATS[wl], "probe": probe}
                try:
                    fn_run, kernels = builder()
                    row["kernels"] = kernels
                    if label == "torch_compile" and hasattr(build_compiled, "compile_s"):
                        row["compile_s"] = build_compiled.compile_s
                    fn_run()
                    torch.cuda.synchronize()
                    ok, rel = check(fn_run(), ref, abs_scale(wl, inp))
                    torch.cuda.synchronize()
                    # Check the SAME compiled, shape-specialized callable with a cancellation input.
                    # Unlike a small-shape compile, this exposes diamond's elementwise term at this n.
                    if ok and wl == "diamond":
                        saved_a = inp["a"].clone()
                        inp["a"][::2] = 0.0
                        inp["a"][1::2] = 2.0
                        inp["b"].fill_(-0.5)
                        diagnostic_ref = reference(wl, inp)
                        fn_run()
                        torch.cuda.synchronize()
                        diagnostic_ok, diagnostic_rel = check(fn_run(), diagnostic_ref)
                        torch.cuda.synchronize()
                        inp["a"].copy_(saved_a)
                        inp["b"].fill_(0.5)
                        row["cancellation_probe_correct"] = diagnostic_ok
                        row["cancellation_probe_error"] = diagnostic_rel
                        ok = ok and diagnostic_ok
                    row.update(correct=ok, worst_rel_error=rel)
                    if ok:
                        t = time_it(fn_run, 3 if probe else args.reps, 1 if probe else args.warmup, None if probe else flush)
                        row.update(t)
                        row["useful_gbps"] = MIN_FLOATS[wl] * 4.0 * n / (t["median_ms"] * 1e-3) / 1e9
                    else:
                        row["note"] = "output differs from float64 reference"
                        failures += 1
                except Exception as exc:  # recorded, never hidden
                    row.update(correct=False, worst_rel_error=None, note="%s: %s" % (type(exc).__name__, str(exc)[:300]))
                    failures += 1
                    traceback.print_exc(file=sys.stderr)
                rows.append(row)
                checkpoint()
                msg = "n=%-9d %-11s %-28s %s" % (n, wl, label, "ok   median %.4f ms" % row["median_ms"] if row.get("correct") else "FAIL " + row.get("note", ""))
                print(msg, flush=True)
    header["results"] = rows
    checkpoint()
    print("wrote %s (%d rows, %d failed)" % (args.json, len(rows), failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
