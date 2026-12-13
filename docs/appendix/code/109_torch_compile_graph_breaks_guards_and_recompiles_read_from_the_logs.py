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
