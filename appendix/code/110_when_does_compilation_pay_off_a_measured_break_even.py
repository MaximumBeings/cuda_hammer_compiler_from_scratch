# Appendix G, File 110: when does compilation pay off? A measured break-even.
#
# Compiled with:   (Python, nothing to compile)
# Run with:        python3 "110_when_does_compilation_pay_off_a_measured_break_even.py"
#
# Needs a real torch install and g++ (Inductor's CPU backend compiles C++).
# This file was run with torch 2.15.0, CPU only.
#
# The model being tested is the one in the appendix text:
#     T_eager    = n * t_e
#     T_compiled = C + n * t_c
#     compiled wins when n > C / (t_e - t_c),  and only if t_e > t_c.
#
# C, t_e and t_c are measured, never assumed. Each measurement runs in its
# own child process with its own Inductor cache directory, because a second
# call in the same process, or a second process pointed at a warm cache,
# measures a different thing than a cold start. The parent runs every size
# twice against one cache directory: the first child pays for a cold
# compile, the second starts a new process but finds the compiled kernels
# already on disk.

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

SIZES = [1 << 10, 1 << 22]   # tiny and large: where compilation should and should not pay
CHAIN = 8                     # elementwise steps in the function being compiled


def chain(x, u, v):
    # y = relu(...(((x*v + u)*v + u) ...)): CHAIN fused-able elementwise steps.
    y = x
    for _ in range(CHAIN):
        y = y * v + u
    return torch.relu(y)


def timed_ms(fn, reps):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def child(n):
    global torch
    import torch
    torch.manual_seed(0)
    x, u, v = (torch.randn(n) for _ in range(3))
    reps = 400 if n <= (1 << 12) else 60

    for _ in range(5):                 # warm the eager path
        chain(x, u, v)
    t_e = timed_ms(lambda: chain(x, u, v), reps)

    compiled = torch.compile(chain)    # default backend: Inductor
    t0 = time.perf_counter()
    first = compiled(x, u, v)          # capture + codegen + C++ build (or cache load)
    t_first = (time.perf_counter() - t0) * 1e3
    for _ in range(5):
        compiled(x, u, v)
    t_c = timed_ms(lambda: compiled(x, u, v), reps)

    same = bool(torch.allclose(first, chain(x, u, v), rtol=1e-5, atol=1e-5))
    print(json.dumps({"n": n, "t_e_ms": t_e, "t_c_ms": t_c,
                      "t_first_ms": t_first, "outputs_close": same}))


def run_child(n, cache_dir):
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache_dir)
    proc = subprocess.run([sys.executable, __file__, "--child", str(n)],
                          env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise SystemExit("child failed:\n" + proc.stderr[-2000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def breakeven(c_ms, t_e, t_c):
    return None if t_e <= t_c else c_ms / (t_e - t_c)


def main():
    import torch
    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
          "| cpu threads:", torch.get_num_threads(), "| chain length:", CHAIN)
    print()
    rows = []
    for n in SIZES:
        cache = tempfile.mkdtemp(prefix="g110_cache_")
        cold = run_child(n, cache)     # empty cache: full compile
        warm = run_child(n, cache)     # new process, same cache: kernels on disk
        rows.append((n, cold, warm))

    hdr = "%9s  %8s %8s  %10s %10s  %s" % ("elements", "t_e ms", "t_c ms",
                                           "C cold ms", "C warm ms", "break-even calls")
    print(hdr)
    print("-" * len(hdr))
    for n, cold, warm in rows:
        t_e, t_c = cold["t_e_ms"], cold["t_c_ms"]
        c_cold = cold["t_first_ms"] - t_c      # the first call also did one call's work
        c_warm = warm["t_first_ms"] - warm["t_c_ms"]
        be_cold = breakeven(c_cold, t_e, t_c)
        be_warm = breakeven(c_warm, warm["t_e_ms"], warm["t_c_ms"])
        if be_cold is None:
            text = "never (compiled is not faster per call)"
        else:
            text = "%d cold, %s warm" % (int(be_cold) + 1,
                   "never" if be_warm is None else str(int(be_warm) + 1))
        print("%9d  %8.4f %8.4f  %10.0f %10.0f  %s" % (n, t_e, t_c, c_cold, c_warm, text))

    print()
    for n, cold, warm in rows:
        print("n=%d outputs_close cold/warm: %s/%s" % (n, cold["outputs_close"], warm["outputs_close"]))
    print()
    print("raw per-child records:")
    for n, cold, warm in rows:
        print(" cold", json.dumps(cold))
        print(" warm", json.dumps(warm))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(int(sys.argv[2]))
    else:
        main()
