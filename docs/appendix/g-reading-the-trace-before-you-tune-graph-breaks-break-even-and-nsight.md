# Appendix G: Reading the Trace Before You Tune: Graph Breaks, Break-Even and Nsight

<!-- hammer:figure:appendix-G:start -->
<figure class="chapter-figure" markdown="1">

[![Reading the Trace Before You Tune: Graph Breaks, Break-Even and Nsight](../images/openers/appendix-g.svg?v=52cceba6f82f)](../images/openers/appendix-g.svg?v=52cceba6f82f)

<figcaption>Appendix roadmap.</figcaption>
</figure>
<!-- hammer:figure:appendix-G:end -->

Every chapter of this book that compared two implementations ended the same way: a number, and then an honest paragraph about what the number did and did not show. This appendix is about the step that comes before such a comparison, the one a practitioner meets first. A compiled program is slower than it should be, or slower than it was yesterday, and nothing has thrown an error. The failure is silent, so the only way to find it is to read what the system recorded about itself.

Three families of silent failure cover most of what goes wrong. The compiler may stop compiling: a graph break splits the program, a guard fails and forces a recompile, or a recompile limit is reached and the compiler quietly gives up. Compilation may be working perfectly and still not pay for itself, because the one-time cost is larger than the saving the program will ever collect. Or the program may be running exactly the kernels it should, on a GPU that spends most of its time waiting, or inside one kernel that is slow for a reason the source does not show. Sections G.1 and G.2 take the first two families with real runs. Section G.3 takes the third, with two Nsight tools that answer two different questions. Section G.4 turns all of it into a checklist.

!!! warning "Scope: forward graphs only"
    CUDA Hammer is an inference-side compiler. Every graph in this book is a forward computation, and nothing here builds, partitions or optimizes a backward pass. A training compiler has to decide which forward values to save for the backward pass and which to recompute, plan buffers across both, and handle the extra register pressure of fused backward kernels. Chapter 41's rematerialization rule is the forward-only cousin of that decision, and it is the closest this book comes. This appendix says nothing about training, and any statement below about "the compiler" means the forward path.

!!! info "Where the evidence comes from, and what is missing"
    Sections G.1 and G.2 run real Python files against a real `torch` install (version 2.15.0, CPU only, two cores), written for this appendix and listed in full. Section G.3 reads real Nsight Systems exports from the H100 benchmark pod, committed at `127a39d`. **Nsight Compute did not run.** The pod refused access to GPU performance counters with `ERR_NVGPUCTRPERM`, so no occupancy, stall, roofline or cache-throughput number exists in this book. Where this appendix describes that tool, it describes a workflow that has not been exercised here, and says so each time.

## Appendix G's own shape

```text
+------------------------------------------------------------------+
|  Appendix G's own shape, section by section                       |
|                                                                    |
|  G.1  When the Compiler Stops -- the SAME diamond graph with a     |
|       data-dependent branch, then run on ten input sizes. Real     |
|       log output shows the break, the guard that fails, the        |
|       recompile limit, and automatic dynamic shapes.               |
|                                                                    |
|  G.2  When Compiling Pays Off -- the break-even formula, with its  |
|       three terms measured in separate processes: cold compile,    |
|       warm-cache start, and steady state. A large size pays off    |
|       in hundreds of calls; a tiny size effectively never does.    |
|                                                                    |
|  G.3  Nsight Systems First, Nsight Compute Second -- real H100     |
|       timelines for the diamond and chain8 workloads, including    |
|       a lesson about the benchmark's own helper kernels. The        |
|       counter half is a labelled workflow, not a result.           |
|                                                                    |
|  G.4  Capstone: Read the Trace Before Tuning -- one checklist      |
|       that maps each symptom to the first tool to open and to      |
|       the part of this book that showed it.                        |
+------------------------------------------------------------------+
```

## G.1 -- When the Compiler Stops: Graph Breaks, Guards and Recompiles

<!-- hammer:figure:G.1:start -->
<figure class="chapter-figure" markdown="1">

[![When the Compiler Stops: Graph Breaks, Guards and Recompiles](../images/concepts/g-01.svg?v=ad046f71709a)](../images/concepts/g-01.svg?v=ad046f71709a)

<figcaption>Counter access is a separate requirement from timeline tracing.</figcaption>
</figure>
<!-- hammer:figure:G.1:end -->

A capturing compiler such as `torch.compile` does not read your program as a graph; it watches a Python function run and records the tensor operations it sees. Four terms describe what can go wrong, and each one leaves a distinct mark in the logs.

A **graph break** happens when the tracer meets something it cannot record, such as a branch whose condition is a tensor value. It ends the current graph, lets Python run the unrecordable part, and starts a new graph afterwards. The program stays correct, but the two graphs can no longer fuse across the break, and the value crossing it must be materialized in memory. Chapter 28.2 showed this once with `explain()`. A **guard** is a condition the compiler attaches to each compiled graph: the input tensor must have this dtype, device, shape and stride, no two inputs may alias, and so on. Every call checks the guards before it is allowed to reuse the compiled code. When a guard fails, the compiler **recompiles**: it captures and compiles the function again for the new conditions and adds the result to a cache of variants. The cache is bounded. Past a **recompile limit** the compiler stops compiling that function and runs the original Python instead, and again nothing is wrong with the answers.

```text
+--------------------------------------------------------------------+
|  One call to a compiled function                                    |
|                                                                      |
|   call f(a, b, c)                                                   |
|        |                                                            |
|        +--> check the guards of cached variant 0 ---- all hold ---> run it
|        |            | a guard fails                                  |
|        |            +--> variant 1 ... variant 7 ---- one holds ---> run it
|        |                        | none holds                         |
|        +----------------------- + ----> under the limit?             |
|                                              |             |         |
|                                             yes            no        |
|                                              |             |         |
|                                    capture and compile   run the     |
|                                    a new variant         original    |
|                                    (seconds, see G.2)    Python      |
+--------------------------------------------------------------------+
```

The experiment below runs the diamond graph, now familiar from Chapter 4, three ways. First it adds a branch on a tensor value and reads the break through three channels. Then it calls the function on one size, switches on the guard log, and counts what the compiler attached. Then it calls the function on ten different sizes twice: once with shapes pinned (`dynamic=False`) and once with the default behaviour, which lets the compiler switch a changing dimension to a symbolic one. Every case uses `backend="eager"`. Breaks, guards and recompiles are decided by the capture stage before any backend generates code, so a backend that generates nothing keeps the experiment fast and isolates exactly what is being studied. The cost of a real backend's compile is measured separately in G.2.

**Compile and run:**

```bash
python3 109_torch_compile_graph_breaks_guards_and_recompiles_read_from_the_logs.py
```

```python
# Appendix G, File 109: graph breaks, guards and recompiles, read from
# torch's own logs instead of guessed at.
#
# Compiled with:   (Python, nothing to compile)
# Run with:        python3 "109_torch_compile_graph_breaks_guards_and_recompiles_read_from_the_logs.py"
#
# Needs a real torch install (this file was run with torch 2.15.0, CPU only).
# Every case uses backend="eager": graph breaks, guards and recompiles are
# decided by TorchDynamo's capture stage, before any backend (Inductor
# included) is asked to generate code, so a backend that generates nothing
# keeps the experiment fast and isolates what is being studied.
#
# Why this appendix reads logs: Chapter 28.2 showed one graph break with
# torch._dynamo.explain(). A real program fails differently -- it recompiles
# on a new shape, or it silently falls back to eager after too many
# recompiles -- and neither shows up as a wrong answer. The logs are where
# those failures are visible.

import contextlib
import io
import re
import sys

import torch
import torch._dynamo as dynamo
import torch._logging
from torch._dynamo.utils import counters


class Logs:
    """Switches one torch log artifact on while the block runs and keeps
    what torch printed. torch writes its logs to stderr (that is what
    TORCH_LOGS=... does on the command line); capturing stderr here lets
    the script print only the lines that carry the diagnosis."""

    def __init__(self, **artifact):
        self.artifact = artifact
        self.text = ""

    def __enter__(self):
        self._buf = io.StringIO()
        self._cm = contextlib.redirect_stderr(self._buf)
        self._cm.__enter__()
        torch._logging.set_logs(**self.artifact)
        return self

    def __exit__(self, *exc):
        torch._logging.set_logs()
        self._cm.__exit__(*exc)
        self.text = self._buf.getvalue()
        return False

    def lines(self):
        # drop torch's "V1212 20:07:34.127000 700 file.py:5577] [0/0] [__x] " prefix
        prefix = re.compile(r"^[VWIE]\d{4} [\d:.]+ \d+ \S+\] (\[[\w/]+\] )*")
        return [prefix.sub("", raw).rstrip() for raw in self.text.splitlines()]


def diamond(a, b, c):
    # The graph used since Chapter 4: t1 feeds two consumers.
    t1 = a + b
    t2 = t1 * c
    t3 = torch.relu(t1)
    return t2 + t3


def diamond_with_branch(a, b, c):
    # A data-dependent Python branch: the condition is a tensor VALUE, which
    # Dynamo cannot know while tracing, so it must stop the graph here.
    t1 = a + b
    if t1.sum() > 0:
        t2 = t1 * c
    else:
        t2 = t1 - c
    return t2 + torch.relu(t1)


def reset():
    dynamo.reset()
    counters.clear()


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def make(n):
    g = torch.Generator().manual_seed(7)
    return tuple(torch.randn(n, generator=g) for _ in range(3))


print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("dynamo recompile_limit:", dynamo.config.recompile_limit,
      "| automatic_dynamic_shapes:", dynamo.config.automatic_dynamic_shapes)

# --------------------------------------------------------------------------
section("Case 1: a graph break, read three ways")
# --------------------------------------------------------------------------
args = make(8)

reset()
ok = dynamo.explain(diamond)(*args)
print("no branch   : graph_count =", ok.graph_count,
      "| graph_break_count =", ok.graph_break_count)

reset()
br = dynamo.explain(diamond_with_branch)(*args)
print("with branch : graph_count =", br.graph_count,
      "| graph_break_count =", br.graph_break_count)
for i, reason in enumerate(br.break_reasons):
    text = str(reason.reason).strip().splitlines()
    print("  break reason", i, "->", text[0] if text else "")
    print("    at", reason.user_stack[-1].filename.split("/")[-1] + ":" +
          str(reason.user_stack[-1].lineno), "in", reason.user_stack[-1].name)

# The same break through the log channel a real job would have switched on
# (TORCH_LOGS="graph_breaks" on the command line does the same thing).
reset()
with Logs(graph_breaks=True) as lg:
    torch.compile(diamond_with_branch, backend="eager")(*args)
log = lg.lines()
print("graph_breaks log: %d lines" % len(log))
for ln in log:
    if "Graph Break Reason" in ln or "Hint: Use" in ln:
        print("  ", ln.strip()[:120])

# fullgraph=True turns a silent break into an error you cannot miss.
reset()
try:
    torch.compile(diamond_with_branch, backend="eager", fullgraph=True)(*args)
    print("fullgraph=True: no error")
except Exception as exc:  # the exact class differs between torch versions
    first = str(exc).strip().splitlines()[0]
    print("fullgraph=True raised", type(exc).__name__ + ":", first[:110])

# --------------------------------------------------------------------------
section("Case 2: guards and recompiles on a changing shape")
# --------------------------------------------------------------------------
reset()
with Logs(guards=True) as lg:
    f = torch.compile(diamond, backend="eager", dynamic=False)
    f(*make(8))
log = [x for x in lg.lines() if x.strip()]
print("guard lines torch printed for ONE compile of a size-8 input:", len(log))
kinds = {}
for ln in log:
    for kind in ("TENSOR_MATCH", "NO_TENSOR_ALIASING", "ID_MATCH",
                 "DIMENSION_DYNAMIC_MARKING_GUARD", "GLOBAL_STATE"):
        if kind + ":" in ln or ln.rstrip().endswith(kind):
            kinds[kind] = kinds.get(kind, 0) + 1
for kind in sorted(kinds):
    print("  %-34s %d" % (kind, kinds[kind]))
tm = [x for x in log if "TENSOR_MATCH" in x][0]
print("  first TENSOR_MATCH guard carries the shape:", "size=[8]" in tm,
      "| dtype/device/strides also checked:", "stride=[1]" in tm)

print()
print("dynamic=False: one new input size per call")
reset()
f = torch.compile(diamond, backend="eager", dynamic=False)
sizes = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
rows = []
with Logs(recompiles=True) as lg:
    for n in sizes:
        before = counters["stats"]["unique_graphs"]
        f(*make(n))
        rows.append((n, counters["stats"]["unique_graphs"] - before))
print("   size  new graphs compiled")
for n, new in rows:
    print("  %5d  %d" % (n, new))
print("unique graphs compiled:", counters["stats"]["unique_graphs"],
      "(limit", dynamo.config.recompile_limit, "per code object)")
log = lg.lines()
why = [x.strip() for x in log if "size mismatch" in x]
print("recompile reasons logged:", len([x for x in log if "Recompiling function" in x]),
      "| first reason:", why[0][:80])
warn = [x.strip() for x in log if "recompile_limit" in x or "last reason" in x
        or x.strip().startswith("function:")]
print("when the limit is hit, torch prints:")
for ln in warn[:3]:
    # drop the absolute path torch prints after the function name
    print("  ", re.sub(r"\s*\(/[^)]*\)", "", ln)[:118])
print("sizes 2048 and 4096 compiled no new graph: the limit had been reached")

print()
print("default dynamic (automatic dynamic shapes): same ten sizes")
reset()
f = torch.compile(diamond, backend="eager")
rows = []
for n in sizes:
    before = counters["stats"]["unique_graphs"]
    f(*make(n))
    rows.append((n, counters["stats"]["unique_graphs"] - before))
print("   size  new graphs compiled")
for n, new in rows:
    print("  %5d  %d" % (n, new))
print("unique graphs compiled:", counters["stats"]["unique_graphs"])

print()
print("a size seen before is a cache hit, not a compile")
before = counters["stats"]["unique_graphs"]
f(*make(16))
f(*make(16))
print("new graphs after two more calls at a known size:",
      counters["stats"]["unique_graphs"] - before)
sys.stdout.flush()
```

**Output:**

```text
torch 2.15.0+cu132 | cuda available: False
dynamo recompile_limit: 8 | automatic_dynamic_shapes: True

========================================================================
Case 1: a graph break, read three ways
========================================================================
no branch   : graph_count = 1 | graph_break_count = 0
with branch : graph_count = 2 | graph_break_count = 1
  break reason 0 -> generic_jump TensorVariable()
    at 109_torch_compile_graph_breaks_guards_and_recompiles_read_from_the_logs.py:71 in diamond_with_branch
graph_breaks log: 24 lines
   Graph Break Reason: Data-dependent branching
   Hint: Use `torch.cond` to express dynamic control flow.
fullgraph=True raised Unsupported: Data-dependent branching

========================================================================
Case 2: guards and recompiles on a changing shape
========================================================================
guard lines torch printed for ONE compile of a size-8 input: 37
  DIMENSION_DYNAMIC_MARKING_GUARD    15
  GLOBAL_STATE                       1
  ID_MATCH                           2
  NO_TENSOR_ALIASING                 3
  TENSOR_MATCH                       3
  first TENSOR_MATCH guard carries the shape: True | dtype/device/strides also checked: True

dynamic=False: one new input size per call
   size  new graphs compiled
      8  1
     16  1
     32  1
     64  1
    128  1
    256  1
    512  1
   1024  1
   2048  0
   4096  0
unique graphs compiled: 8 (limit 8 per code object)
recompile reasons logged: 8 | first reason: - 0/0: tensor 'a' size mismatch at index 0. expected 8, actual 16
when the limit is hit, torch prints:
   torch._dynamo hit config.recompile_limit (8)
   function: 'diamond'
   last reason: 0/7: tensor 'a' size mismatch at index 0. expected 1024, actual 2048
sizes 2048 and 4096 compiled no new graph: the limit had been reached

default dynamic (automatic dynamic shapes): same ten sizes
   size  new graphs compiled
      8  1
     16  1
     32  0
     64  0
    128  0
    256  0
    512  0
   1024  0
   2048  0
   4096  0
unique graphs compiled: 2

a size seen before is a cache hit, not a compile
new graphs after two more calls at a known size: 0
```

**Reading the output.** The first case is the plainest. The function without the branch captures as one graph. With the branch, `explain()` reports two graphs and one break, and names the reason as a jump on a tensor. The `graph_breaks` log carries the same event in words, "Data-dependent branching", together with a hint to use `torch.cond`. `fullgraph=True` converts the silent split into an exception of class `Unsupported` carrying the same reason. That is the cheapest guard against a silent break: if a function is supposed to compile whole, say so, and a break becomes an error at the first call instead of a slowdown found weeks later.

The second case counts guards. One compile of one function attached thirty-seven guard lines, of which three are `TENSOR_MATCH`, one per input. Each carries the dtype, device, shape and strides it expects, which is why a shape change fails a guard. Most of the rest are bookkeeping about how the dimensions were marked, plus a check that the three inputs do not alias one another. Every call evaluates these before the compiled code runs. The cost is small, but for a very small function it is not zero.

The ten-size run with shapes pinned is the finding worth remembering. Each new size produced exactly one new compiled graph, with the log naming the failed guard, "size mismatch at index 0, expected 8, actual 16", and so on. After the eighth graph the next size, 2048, compiled nothing, and neither did 4096. The log printed the limit warning shown above, naming the function and the last guard that failed. This run shows the warning and the absence of any new graph; torch's documented behaviour at the limit is to run such calls without compiling them, which means as ordinary eager Python. No exception was raised at any point, which is exactly why this failure is silent. The only symptoms are a warning in a log that a production job may not capture and a program that has become slower.

With the default behaviour the same ten sizes compiled two graphs in total. The first size compiled a static graph. The second size failed its guard, and this time the compiler recompiled once with the dimension marked symbolic. Every later size, and a repeat of a known size, hit the cache. Automatic dynamic shapes are the standard remedy for a changing dimension, and the run shows its price as well as its benefit: one extra compile, and a graph that no longer specializes on the size.

**What this does and does not establish.** One torch version, CPU only, one function. The messages and configuration names are version-specific; this build's configuration lists both `recompile_limit` and `cache_size_limit`, and a different release may name or default them differently. The `eager` backend means no Inductor compile time appears here. The recompile count is real; its cost is the next section's subject.

## G.2 -- When Compiling Pays Off: A Measured Break-Even

<!-- hammer:figure:G.2:start -->
<figure class="chapter-figure" markdown="1">

[![When Compiling Pays Off: A Measured Break-Even](../images/concepts/g-02.svg?v=c072cbd26517)](../images/concepts/g-02.svg?v=c072cbd26517)

<figcaption>Counter access is a separate requirement from timeline tracing.</figcaption>
</figure>
<!-- hammer:figure:G.2:end -->

Compiling is an investment. A program is called `n` times. Running it eagerly costs `n` times the eager per-call time. Running it compiled costs a one-time compile cost plus `n` times the compiled per-call time:

```text
T_eager    = n * t_e
T_compiled = C + n * t_c

compiled wins when   n > C / (t_e - t_c)      and only if   t_e > t_c
```

If the compiled call is not faster per call, no number of calls pays the investment back. Where the saving is real, the break-even call count is the compile cost divided by the per-call saving. The three terms are separately measurable, and two of them have a trap. The compile cost `C` is not one number: a process starting with an empty compile cache pays for capture, code generation and a C++ build, while a new process that finds the compiled kernels already on disk pays far less. And `t_e` and `t_c` must be steady-state times, measured after warm-up, never the first call.

```text
   cost
    ^
    |                                    compiled: C + n * t_c
    |                                 /
    |                              /            eager: n * t_e
    |                           /            /
    |                        /            /
    |        C  +---------/-----------/
    |           |      /          /       break-even n
    |           |   /         /           is where the lines cross
    |           | /       /
    |           +-----/
    +------------------------------------------> calls
```

The experiment fixes one function, an eight-step elementwise chain ending in a ReLU, and measures it at two sizes: a tiny one where the arithmetic is almost free, and a large one where eager execution is bound by memory traffic and fusion has something to remove. Each measurement runs in its own child process with its own Inductor cache directory. The parent runs every size twice against one cache directory. The first child starts cold. The second is a new process, so it has no in-memory state, but it finds the compiled kernels on disk. The compile cost reported is the first compiled call minus one steady-state compiled call, since the first call also did one call's work.

**Compile and run:**

```bash
python3 110_when_does_compilation_pay_off_a_measured_break_even.py
```

```python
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
```

**Output:**

```text
torch 2.15.0+cu132 | cuda available: False | cpu threads: 2 | chain length: 8

 elements    t_e ms   t_c ms   C cold ms  C warm ms  break-even calls
---------------------------------------------------------------------
     1024    0.0150   0.0120       16134        858  5399614 cold, 154668 warm
  4194304   18.0307   1.5147       10860        868  658 cold, 44 warm

n=1024 outputs_close cold/warm: True/True
n=4194304 outputs_close cold/warm: True/True

raw per-child records:
 cold {"n": 1024, "t_e_ms": 0.014995000015005644, "t_c_ms": 0.012007000009361946, "t_first_ms": 16134.058111000002, "outputs_close": true}
 warm {"n": 1024, "t_e_ms": 0.014837000009038093, "t_c_ms": 0.009292000015648227, "t_first_ms": 857.6399720000154, "outputs_close": true}
 cold {"n": 4194304, "t_e_ms": 18.030733999978565, "t_c_ms": 1.5147309999861136, "t_first_ms": 10861.37472300004, "outputs_close": true}
 warm {"n": 4194304, "t_e_ms": 21.630806499985056, "t_c_ms": 1.6122890000076495, "t_first_ms": 869.8768799999925, "outputs_close": true}
```

**Reading the output.** At the large size the compiled function ran in roughly a twelfth of the eager time per call, about a millisecond and a half against eighteen. A cold start cost about eleven seconds of compile, which puts the break-even near six hundred and sixty calls. A new process with a warm cache paid under one second, which brings it down to forty-four. The two start-up conditions differ by a factor of about fifteen in break-even, which is why a benchmark that reports "compile time" without saying which condition it measured is not reporting a usable number. Chapter 38 recorded compile time separately from timed steady state for the same reason, and one of its discussion answers, that compile time is paid once and amortized, is this formula in words.

The tiny size shows the other half of the rule. The compiled call saved a few microseconds per call and the cold compile cost about sixteen seconds. The printed break-even is over five million calls cold and about a hundred and fifty-five thousand warm. Those two numbers come from the same code and differ by a factor of thirty-five. Both children ran the same compiled kernel, yet they measured per-call times that differ by about three microseconds, which is as large as the saving itself. The likely cause is variation between processes and not the cache. A break-even computed by dividing by a difference that small is not a measurement. The right reading is "effectively never at this size", and the right action is to leave a function this small in eager mode.

**What this does and does not establish.** One cold sample per size, two CPU cores, and a CPU backend whose eager path is memory-bound. A GPU would change `t_e`, `t_c` and `C`, and none of the ratios above transfer to it. The warm-cache figure holds only when the cache directory survives between runs, which a fresh container may not guarantee. The structure is the transferable result: measure cold and warm separately, subtract the first call's own work, and distrust any break-even built on a difference smaller than the noise.

## G.3 -- Finding the Bottleneck on a GPU: Nsight Systems First, Nsight Compute Second

<!-- hammer:figure:G.3:start -->
<figure class="chapter-figure" markdown="1">

[![Finding the Bottleneck on a GPU: Nsight Systems First, Nsight Compute Second](../images/concepts/g-03.svg?v=669a942b9770)](../images/concepts/g-03.svg?v=669a942b9770)

<figcaption>Counter access is a separate requirement from timeline tracing.</figcaption>
</figure>
<!-- hammer:figure:G.3:end -->

NVIDIA ships two profilers, and they answer different questions. **Nsight Systems** records a timeline: every kernel launch, memory copy, synchronization and CUDA API call, with timestamps, across the CPU and the GPU. It answers "where did the time go between and around my kernels". **Nsight Compute** replays one kernel many times while reading hardware counters, and answers "why is this one kernel as slow as it is". The order matters. A kernel can be perfectly tuned and still account for a tiny share of the run, and tuning it would change nothing.

```text
+--------------------------------------------------------------------+
|  Which tool, in which order                                         |
|                                                                      |
|   program is slow                                                   |
|        |                                                            |
|        +--> Nsight Systems: record the timeline                     |
|                 |                                                    |
|                 +-- many tiny kernels, gaps between them? --> fuse, or capture a graph
|                 +-- copies or syncs dominate?             --> move or overlap them
|                 +-- the GPU idles while the CPU works?    --> fix the host side
|                 +-- one kernel owns the time?                        |
|                         |                                            |
|                         +--> Nsight Compute: profile that kernel     |
|                                  |                                   |
|                                  +-- memory-bound? compute-bound? latency-bound?
|                                  +-- occupancy limited by registers or shared memory?
|                                  +-- stalls: what are the warps waiting for?
+--------------------------------------------------------------------+
```

### The evidence this book has

The H100 benchmark pod ran Nsight Systems version 2025.6.3 on three workloads: the Chapter 41 diamond at sixteen million elements, the eight-op chain at a million elements, and the Chapter 42 projection identity check. The binaries were separate builds with line information added; the benchmark source, the evaluator and every threshold were unchanged. **No timing from a profiled run is a performance result.** The profiler perturbs launches, so these captures are used only to show what is on the timeline. The unprofiled timings were committed before any profiler ran, and they are the only timings this book uses.

**First lesson: know what your own harness puts on the timeline.** The kernel summary for the diamond capture is led by a kernel that is not part of any compiler plan:

```text
Time (%)  Instances  Avg (ns)   Name
   60.2        280    300860    spin_kernel(unsigned long long)
    8.8        280     43745    flush_read_kernel(const float4 *, long long, float *)
    3.5        105     46748    hk_mul(const float *, const float *, float *, long long, int)
    3.0        186     22306    hk_diamond_sum_4(const float *, const float *, float *, long long)
```

Nearly seventy percent of all kernel time in this capture belongs to two helpers the benchmark harness launches on purpose, a fixed-length spin and a cache-flushing read. They exist so that each timed repetition starts from a known state. Ranking kernels by total time and tuning the top one would have meant optimizing the benchmark's own scaffolding. The eight-op chain capture is more extreme: the spin kernel alone is about eighty-five percent. The report attributes each real kernel to its plan using spin markers and the benchmark's own plan order and repetition counts, and that attribution step is the part a reader cannot skip. On any timeline, first identify which kernels are yours.

**Second lesson: whole-capture idle fractions are not utilization.** The union of kernels and memory operations covers a small part of each capture, so the derived idle fractions are large: about eighty-six percent for the diamond, fifty-eight for the chain and sixty-nine for the identity run. These spans include allocation, host-to-device copies, CPU reference computation, warm-up and the deliberate helpers, which is why the benchmark report refuses to call them GPU idleness. The API summary points the same way: memory allocation, memory copies and event synchronization head it, and none of them is steady-state kernel work.

**Third lesson: kernel boundaries are visible as gaps, and fusion deletes them.** Within one invocation of a plan, the gaps between consecutive kernels can be measured from the trace. The spin and flush work between repetitions is excluded, so only gaps inside one call remain:

```text
plan                       kernels  within-call gaps  median gap (ns)  range (ns)
diamond_unfused_v2               8              140             1136   928-5696
diamond_fused_v2                 3               40             2928   864-5056
diamond_fused_v2_remat           2               20             1088   992-1664
chain8_unfused_v2                8              140             1216   896-2080
chain8_fused_v2                  1                0                -         -
```

Twenty repetitions were captured, so an eight-kernel plan has seven gaps per call, one hundred and forty in all, and a one-kernel plan has none. The count of gaps falls as the plan gets fewer kernels, which is the Chapter 13 claim, that fusion removes kernel boundaries, seen directly on a hardware timeline. The typical gap here is about a microsecond. Under the profiler that figure is an observation, not a latency estimate, but it shows why a chain of many tiny kernels is a different problem from one slow kernel, and why capturing a sequence as a CUDA graph attacks the gaps and not the kernels. One row deserves a question the data cannot answer. The three-kernel fused plan shows a median gap about two and a half times the others. The export does not explain it, and neither does this appendix; it is exactly the kind of lead that Nsight Compute, or a second timeline with graph capture, would be used to follow.

**Fourth lesson: an A/B identity claim can be checked against the timeline.** The Chapter 42 identity capture records the kernel launched in each marked range. In all three registered shapes the generated path and the direct library path launched the same kernel:

```text
identity/P1/hammer  nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT
identity/P1/direct  nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT
identity/D1/hammer  nvjet_tst_64x8_64x16_2x1_v_bz_TNT
identity/D1/direct  nvjet_tst_64x8_64x16_2x1_v_bz_TNT
identity/D2/hammer  nvjet_tst_64x16_64x16_2x1_v_bz_TNT
identity/D2/direct  nvjet_tst_64x16_64x16_2x1_v_bz_TNT
```

This is stronger than comparing outputs, because two different kernels can agree bit for bit and still differ in speed.

### The part that did not run: Nsight Compute

The first target in the request was the generated fused diamond kernel, and Nsight Compute stopped at once:

```text
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```

A shared or containerized GPU instance commonly restricts counter access to administrators, and this pod did. The run was stopped without a workaround. Two further facts belong in the record. The installed Nsight Compute was an older release than Nsight Systems, version 2025.1.1.0 against 2025.6.3, and its command line did not accept the `--source-folding-level` flag that the request had included, which was the request's error and not the tool's. The remaining five counter targets were not run. As a result, **this book has no counter evidence for any kernel**. Where this book reasons that a streaming kernel is limited by memory bandwidth, as Chapter 12's arithmetic-intensity argument does and as Chapter 37 does when it uses a bandwidth-bound model as a prediction, that reasoning rests on arithmetic and on unprofiled throughput, and no counter-based confirmation or contradiction exists.

What follows is the workflow the tool supports, written down so that it can be run on an instance that permits counters. It is **not** a result and no output is shown for it.

```bash
# One warmed, steady-state launch of one kernel; full metric set; source correlation
ncu --set full --import-source yes \
    --launch-skip 11 --launch-count 1 \
    -k regex:k_diamond_fused_v2_y_lane4 \
    -o fused_diamond  ./bench_cuda_li --sizes 16777216 --reps 20 --workloads diamond
```

The sections of the report that matter first, in order, and what each would tell a reader of this book's kernels:

```text
Report section            Question it answers                       What a result would mean here
------------------------  ----------------------------------------  --------------------------------------------
Speed Of Light            Which limit is closest: compute or        A fused elementwise kernel should sit near
                          memory bandwidth?                         the memory limit and far from the compute one.
Memory Workload Analysis  Are DRAM, L2 and L1 throughput near       Far below peak on a streaming kernel points
                          their peaks? Any local-memory spills?     at access pattern or too little parallelism.
Occupancy                 What limits resident warps: registers,    Chapter 41's register and spill counts for the
                          shared memory, or block size?             SGEMM tiles can be cross-checked here.
Warp State Statistics     What are stalled warps waiting for?       Memory-dependency stalls dominating agrees
                          (memory, barrier, dependency, launch)     with a bandwidth-bound reading.
Roofline                  Where does the kernel sit against         Places a hand tile and a library kernel on
                          the compute and memory ceilings?          one chart, which no wall clock can.
```

Two cautions from earlier in this book apply with more force to counters than to clocks. Appendix E found a case where the mechanism Chapter 22 had named for a slowdown was not the one the measurement showed, so a counter is best read as a test of a stated hypothesis, not as a source of one. And profiling replays a kernel many times under fixed clocks by default, so its kernel durations are not the durations of an ordinary run.

## G.4 -- Capstone: Read the Trace Before Tuning

<!-- hammer:figure:G.4:start -->
<figure class="chapter-figure" markdown="1">

[![Capstone: Read the Trace Before Tuning](../images/concepts/g-04.svg?v=cbd9676d7814)](../images/concepts/g-04.svg?v=cbd9676d7814)

<figcaption>Counter access is a separate requirement from timeline tracing.</figcaption>
</figure>
<!-- hammer:figure:G.4:end -->

The same discipline runs through all three sections: do not tune until a recorded trace says what the problem is, and do not trust a trace until you know what produced each line in it. The checklist below pairs each symptom with the first thing to open, and with the place in this book where the symptom was seen with evidence.

```text
Symptom                      Open first                         Look for                              Seen in this book
---------------------------  ---------------------------------  ------------------------------------  --------------------
First call very slow, later  compile logs, cache directory      cold versus warm start cost           G.2; Chapter 38 notes
calls fast
Slow after a shape changes   TORCH_LOGS=recompiles              guard failure naming the dimension    G.1
Compiles, then silently      TORCH_LOGS=recompiles, config      limit warning for the function        G.1
slower after many shapes
Graph splits, fusion lost    TORCH_LOGS=graph_breaks or         break reason and its source line      G.1; Chapter 28.2
                             explain(); fullgraph=True
Many tiny kernels, gaps      Nsight Systems kernel trace        gap count and median between kernels  G.3; Chapter 13
Time in copies or syncs      Nsight Systems memory and API      copy size and time; sync calls        G.3 (setup copies)
                             summaries
One kernel owns the time     Nsight Systems, then Nsight        limiter, stalls, occupancy            G.3 (workflow only)
                             Compute on that kernel
Numbers differ run to run    clock log beside every timed       SM clock variation inside a window    Chapter 42 follow-up
                             window
A or B changed kernel        kernel names in a marked range     same name, grid and block             G.3; Chapter 42
unexpectedly
```

Three rules sit underneath the table. First, record the condition along with the number: cold or warm, profiled or unprofiled, which clock state. Second, identify your own scaffolding before ranking anything, because a benchmark harness that spins and flushes will lead any ranking by total time. Third, ask what each tool cannot see. A timeline cannot say why a kernel is slow, a counter report cannot say whether the kernel matters, and a compile log cannot say what compiling costs.

## What this appendix does not claim

It does not claim that any figure from G.1 or G.2 holds for other models, other devices or other torch versions. It does not claim a bottleneck classification for any CUDA Hammer kernel, because the counter half of the toolchain did not run. It does not interpret the three-kernel fused plan's larger gaps. It says nothing about training. The Nsight Systems excerpts are derived exports from a pod run that can be inspected at the committed evidence directory, and every number in G.3 comes from those exports as printed.

## Closing synthesis

The graph-break, guard and recompile mechanisms in G.1 and the break-even formula in G.2 are the same idea from two sides: a compiler is a one-time cost bought against a repeated saving, and every event that restarts the cost or erases the saving is a silent failure unless a log says otherwise. G.3 supplies the GPU-side view of the same question, whether the time is where you think it is, and demonstrates it on the book's own benchmark: the top kernel by total time was the benchmark's own spin helper, and the fusion claim of Chapter 13 shows up as a count of gaps on a hardware timeline. What the appendix could not supply is the last layer, hardware counters for any of these kernels. That is not hidden, and the workflow to obtain it is written out, but until it is run on an instance that permits counters, every statement in this book about why a kernel is as fast as it is remains an argument and not a measurement.

> **Interpretation:** The torch results are specific to one version, one CPU and the `eager` and default Inductor backends as run. The Nsight Systems figures come from profiled runs, are not performance results, and include benchmark helper kernels by design. Nsight Compute produced no data.
