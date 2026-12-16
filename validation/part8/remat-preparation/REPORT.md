# Rematerialization preparation — CPU-only final report

December 16, 2026. **No GPU rented or executed, no Sandbox created, no paid cloud resources used.** All six requested implementation milestones are complete. Every hardware result remains pending a separate request. No GPU timing or ratio is claimed.

## 1. Commits and contents

| Item | Commit | Contents |
|---|---|---|
| 1 | `65ad52a` | Exact help/tie/lose graphs, full-size input/reference helpers, declaration tests and separate paired harness arm |
| 2 | `50be976` | `--remat=auto|force|never` generator using the actual unchanged pass/emitter; model and forced-legality tests |
| 3 | `2bdbb4b` | Nine emitted sources, manifests/registry, exact source-identity gate and negative tests |
| 4 | `a495190` | Six independent scalar grid-stride hand-written CUDA twins and their registry |
| 5 | `04c63ed` | CPU shim/interpreter bridge, 20 new path mutations and CLI tests |
| 6 | `9f2252e` | Separate frozen band evaluator and self-tests, without any LT evaluator change |
| 7 | `9c2cc6a` | Frozen pre-data timing plan, reproduction commands and development-fix record |

These code commits preceded the final 26-command CPU gate run and both final mutation reruns. The later evidence/report commit adds only the CPU logs, hashes and this report. See `cpu/final-checks.json` for exact commands/exits. All code and snapshots regenerated from the committed sources matched byte for byte.

## 2. Nine sources and exact identity

Each row below has three actual emitted `.cuh` files under `generated/auto/`, `generated/force/`, `generated/never/`. Symbols/comments are canonical at emission time; **no text normalization or rewriting** is applied to the comparison. Every mode invokes the real pass independently. Model/CLI mutations that ignore the force/never selection are caught, so equality cannot silently replace mode selection.

| Workload | auto choice | Exact auto comparison | Kernels auto / force / never | Modeled floats per element auto / force / never |
|---|---|---|---|---|
| remat_help | force/recompute | auto == force | 2 / 2 / 3 | 5 / 5 / 7 |
| remat_tie | never/materialise | auto == never | 3 / 2 / 3 | 7 / 7 / 7 |
| remat_lose | never/materialise | auto == never | 3 / 2 / 3 | 8 / 9 / 8 |

These are compiler-model counts, not measured traffic or speed. All inputs, including d/e, are full-size arrays. Workload/model tests reject all nine possible scalar-input slips; dedicated mutations cover tie/d and lose/e. Exact hashes of the selected matching sources:

- remat_help: auto == force, SHA256 `aba1edaf149dcbb3340e5043826cc1191e8960f3ed1636a1431c76087ba63934`
- remat_tie: auto == never, SHA256 `d99aea73850d27fcf98ca7e8ecfc3ec7938a6337cde2391527f877381674a05f`
- remat_lose: auto == never, SHA256 `b878cdd6d87d826d4ead5f77842451b2cdac623ff1147711a4b89578498319be`

NVCC suppresses a second byte-identical pragma-once header even under another namespace. The combined registry therefore aliases the three identical source pairs after comparing their bytes; it separately includes every genuinely different source. All nine files remain present and checked. The successful compile audit confirms all 30 distinct generated CUDA kernel entries plus 15 hand kernel entries were compiled for sm_90.

## 3. Final test counts

- All **26 final CPU gates exited 0**, including every requested verifier/regression/foundations command, the dispatcher build/self-test, generator regeneration, host tests, identity, evaluator and strict MkDocs build.
- Unchanged held-out set: **13/13 cases** passed; auto/force/keep interpreter checks and structural self-use guard remain in place.
- Original CPU shim baseline: **138 plan runs, zero failed**. Dispatcher self-test: **84/84**.
- New generator: all **9 plans** passed at two interpreter sizes (64 and 67): **18 interpreter comparisons**. All mode-selection kernel/traffic model checks passed.
- New sanitized CPU shim: **36 generated-plan comparisons** (all nine at 256,259,4096,4099), **24 hand-twin comparisons** (all six at four sizes), **12 exact auto/selected output checks**, **zero failures**. Each output is compared against both the original graph interpreter and an independent double-precision reference. NaN prefill and two consecutive runs remain active. This is kernel-logic evidence, not GPU execution evidence.
- Full original mutation suite, post-commit: **86/86 caught, zero missed; 2 only by crash/timeout**. The earlier baseline rerun caught 86/86 with 1 only by crash/timeout; both raw logs remain. A crash-only catch is not relabelled as an assertion.
- New suite: **20/20 caught, zero missed, zero compilation errors, zero crash/timeout-only catches**. Cases cover force/never and CLI selection, all graph paths, scalar slips, source identity, force cone/budget limits, hand forms, ABBA ordering and a changed evaluator band edge. Compilation failures are suite errors, never catches.
- Evaluator: **6 self-test groups** passed, covering all three passing and failing predictions, exact/adjacent edges, lose's strict >1 boundary and invalid ratios. Changing help's upper edge to 0.90 is caught. Synthetic test ratios are not observations.
- Identity gate: **2 unittest groups**, including rejection of a real difference in each of the three auto/selected source pairs. CLI: **6 invalid configurations** rejected.
- Additional forced-legality checks reject a 33-op cone and an over-budget fanout; four associated interpreter comparisons pass. Shared reductions/output legality remain covered by the unchanged held-out cases.
- Local CUDA 12.8.93 `nvcc -std=c++17 -O3 -arch=sm_90 -Xptxas -v` compile/link: **exit 0**. `cpu/final-kernel-coverage.json` confirms all **45 new distinct kernel entries**. Only CPU-side help/invalid-argument paths of the compiled ARM64 executable were invoked (exits 0/2 before CUDA access); no CUDA workload ran.

The initial failed mutation anchor and initial CPU compile errors are retained in `cpu/new-mutations-initial.log` and `cpu/sm90-initial-failure.log`. They were corrected before the final suites; an initial anchor error was never counted as a catch. See FIXES.md for the development corrections.

## 4. Hand twins

**All six exist:** help/tie/lose each have forced materialise and recompute forms in `hand_twins.cuh`. They use independently written scalar grid-stride arithmetic plus the existing hand-only occupancy and warp-reduction helpers. They are not generated code or copies of emitted statements. All six pass the sanitized CPU shim/interpreter/reference checks and sm_90 compilation. They are correctness twins, not a claim of optimal hand performance; none has run or been timed on a GPU.

## 5. Frozen timing method and clock policy

`TIMING_PLAN.md`, committed at `9c2cc6a`, is the pre-data record. At fixed n=2^26, use **unlocked clocks**, an external 100-ms UTC clock logger, ten warmup calls and 100 measured calls **per plan**, in a single process. The 50 timed rounds are B0,A0,A1,B1, B=forced materialise and A=forced recompute. Every round records its four caller-visible steady-clock durations around submission plus device synchronization. A synchronized read-only eviction scan of max(2*L2,64 MiB) runs before each call, outside timing; no CUDA-event or spin timing is substituted.

The primary ratio is the median of 50 paired `sqrt(A0*A1/(B0*B1))` ratios using the existing upper-middle convention. All 100 durations per mode and all 50 paired ratios are retained. Plans are not timed in separate processes or separate mode blocks. ABBA cancels first-order common log-time drift over a short round, **not arbitrary rapid or plan-dependent drift**; clocks/raw samples must be reviewed. The actual ABBA callback helper has a synthetic drift/order test and a caught order mutation.

Registered bands are unchanged: help inclusive [0.65,0.85], tie inclusive [0.97,1.03], lose strictly >1. The new evaluator reports only inside/outside. There are no measured ratios in this task. Optional hand pairs are descriptive and cannot replace generated pairs.

The unchanged general 111 harness uses CUDA-event timing; this new arm implements the request's host-monotonic timing while retaining its warmup/repetition defaults. That distinction is explicit. Future invocation/build commands are in README.md. Any hardware failure remains a failure; no tolerance, criterion or data-selection rule is relaxed.

## 6. Layout judgment and other changes

The only implementation-layout adjustment was to put the new translation units under `validation/part8/remat-preparation/` and **include the real unchanged 110/111 generator/harness and existing runtime/helpers**, rather than edit their chapter-listed source files. The publication verifier requires literal source/listing equality; the user authorized judgment after that conflict was explained. This preserves both no-chapter-edit and verifier requirements, without weakening either.

Beyond the requested code, this directory adds reproduction instructions, compile coverage, hashes and the small synthetic ABBA helper test. No changes were made outside this preparation directory. **No chapter, table of contents, existing listed source, frozen core/backend, old evaluator, registered prediction, historical verdict or earlier raw capture was edited.** `cpu/unchanged-book-sources.json` records the original hashes. The old Chapter 42 open-work wording intentionally remains until later GPU evidence is reviewed, as requested.

No GPU/sandbox/provider CLI was invoked. The CUDA compiler ran in an existing local ARM64 Docker development image; there was no cloud resource or charge. The later GPU/NCU smoke request is entirely separate and was not executed.
