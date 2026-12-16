# Post-hoc 3 preflight corrections

No GPU execution has taken place for this stage yet. Registered criteria A1–A8 and numerical tolerances remain unchanged. The frozen Chapter 18 core/backend copies remain untouched; their documented repeated-materialized-operand defect is still open.

- `120`: reject failed nonzero workspace allocation before backend submission, without caching or counting a successful workspace. Two CPU regressions exercise the failure.
- `125`: backend ERROR is a correctness failure, not a successful unsupported-boundary case.
- `125`: graph comparison includes kernel function identity, all three grid and block dimensions, and shared-memory size. Captured nodes are traversed in dependency order rather than assuming API enumeration is chronological. Nsight per-call names are still required by A2.

Further findings and actual execution status will be recorded here before publication.
- `120`: reject null operands, nonpositive dimensions, invalid leading dimensions and negative device IDs before requesting plans. Three CPU regressions cover invalid inputs. Fresh CPU dispatcher suite: 65 checks after the boundary regressions below.
- `125`: exclude the harness's `std::set` key tracking from timed dispatcher calls; that bookkeeping is not part of the dispatcher API. Warm/identity calls still track keys. Add the missing host-phase no-replanning check.
- `125`: reject invalid repetition/group counts and CPU affinity failures rather than silently reporting a pinned-core experiment when pinning failed.
- `125`: log first-dispatch latency separately; this includes plan creation, workspace allocation and submission, not device completion or isolated plan-creation latency.
- `121`: reject a heuristic result with a failed per-result state or a workspace requirement exceeding the requested allowance.
- `125`: timed phases require a permitted pinned core; direct-plan objects release their descriptors, handles and workspaces, and normal completion releases the main device buffers and stream.
- Chapter 42 prose now distinguishes platform-dependent `long double` precision, partial cache reuse, the selected BF16 experiment from all possible models, and the constructed ReLU-bearing FP32 timing comparison from a same-semantics replacement. A6's registered wording remains unchanged, but its semantic limitation must be retained in the report.
- `125`: optional identity-only NVTX ranges identify each P1/D1/D2 arm in a scrubbed profiler process. Profiling explicitly fails if the requested NVTX library is unavailable. No ranges are enabled in timing processes.
- `125`: independent direct-baseline setup checks descriptor/preference calls and per-result heuristic state/workspace bounds instead of silently assuming they succeeded.
- `125`: registered-shape validation rejects non-finite values anywhere in the downloaded output, in addition to its sampled numerical reference comparisons.

- Added three preflight mutations for invalid-input validation, allocation failure and ERROR/refusal classification: all three caught. They are additional to the supplied 76-case suite.
- Added chapter-opening SVGs for Part 8 (35–42), including the new BF16 stage. The diagram builder now handles Part 8's longer chapter structure; diagram coverage increases from 159 to 167 rather than skipping validation. Chapter 42's opener was rendered and visually checked.

## CPU-stage outcome before GPU execution

Fresh positive checks: 138 plan-shim, 160 GEMM-shim, 65 dispatcher/reference checks. All pass. The supplied 76 mutations and three additional preflight mutations were caught in separately captured runs. Strict MkDocs, source/embed/provenance checks, site links, coverage regressions, publication regressions and the ablation-gate regressions pass. Native CUDA compilation of the corrected GPU harness remains the next gate; this workstation has no CUDA compiler. No GPU has executed this stage yet.

## First H100 correctness/identity attempt

The CUDA 12.8 native compile and 65 native CPU checks passed. Every numerical fixture (both alignments) and P1/D1/D2 reference check passed. Identity then aborted with `cudaGraphKernelNodeGetParams: invalid device function`; no timing ran. This is runtime/driver interoperability in the harness, not a numerical failure. The corrected adapter queries driver-loaded kernel nodes with `cuGraphKernelNodeGetParams` and retains exact function identity, full launch geometry and dependency ordering. That driver/runtime interoperability cannot be reproduced by the CPU arithmetic stub; native compilation and a repeated GPU identity gate validate the adapter. The failed first attempt is preserved separately. Acceptance criteria and tolerances are unchanged.
- The first passing identity run revealed that its `kernels_*` counts included non-kernel graph nodes. The final harness reports kernel counts and total graph-node counts separately, and compares memset-node extent/value parameters as well as kernel geometry. Passed intermediate captures remain archived as attempt 2.
- Timing processes now independently log and enforce actual algorithm-record equality before timing any arm; they do not rely solely on an identity result from a previous process.

## Final H100 outcome

Protocol freeze 83901396aef446ec0136597c9963bab1355ac5aa preceded first GPU execution. The corrected native harness passed all numerical fixtures, registered shapes, algorithm/graph identity and graph/two-stream checks, including a zero-error memcheck repeat. Independent NVTX/CUPTI exports confirm matching kernel names and geometry, and timing-process records match the profiled algorithms. Passed intermediate captures are preserved; no raw log was edited.

A4's gross prefill-latency gate passes. A5 remains UNDECIDED because every null-control interval excludes zero, even though both positive controls are recovered. Controls were not changed. A6's timing condition passes, but its ReLU-bearing FP32 comparison is not semantically equivalent and no error magnitudes were captured; the full replacement/error interpretation remains incomplete. All BF16 fixtures were served, leaving GPU unsupported-path behavior unexercised.

The t64 tile meets the registered 1024 prediction and is slower at the larger registered shapes. The main FP32 stand-in projection retains two TF32 numerical failures against the unchanged tolerance. Ragged memcheck reports zero memory errors and two unsupported CUTLASS TF32 rows; target exit 1 is retained. The remat GPU arms remain unimplemented as planned. No frozen-core repair or criterion/tolerance change was made.

The GPU pod was stopped after all 137 safe captures and the archive hash were locally verified. Raw profiler scans found credentials despite the scrubbed environment. Automatic approval review rejected raw-archive transfer; the two containers were excluded, never retrieved or published, and discarded at pod shutdown. Safe derived CSV, scan counts and original hashes remain. Public files passed the credential-pattern scan.

The CPU collector's post-hoc GEMM label now includes Chapter 42 when the new tile is present; historical table output remains byte-equivalent. `tools/verify_projection_execution.py` binds the captured hashes, identity records and control-aware outcomes. Its regression tests reject a biased null control even when an apparent overhead estimate is small. No GPU measurements were embedded into Chapter 42; it links to the raw/derived execution record pending a scoped display collector.


## Revised review integration — November 29, 2026

The original sections above are chronological records of the first experiment. Their A5 **UNDECIDED** verdict is unchanged. The later PASS belongs only to the **post-hoc revised protocol**, frozen at 196e87e before its fresh revised GPU runs, not the original registered protocol. Null acceptance gained a plus/minus-one-tenth-of-a-microsecond equivalence margin; positive controls moved from point estimates to whole-interval recovery. The original overhead limit and five-percent clock rule were not loosened. The original standalone evaluator was not frozen before the original first run; do not claim that it was.

### Three additional mutations: supplied 83 to integrated 86

All three are named in `docs/part8/code/118_mutation_suite.py`:

1. **`preflight: a null zero-byte workspace is incorrectly rejected`** — changes `!p && g.workspace_bytes != 0` to `!p`. The valid zero-byte/null-workspace regression must fail. This replaces the earlier duplicate allocation-failure mutation; the supplied suite already tests failed nonzero allocation.
2. **`preflight: invalid descriptors and operands are accepted`** — removes the descriptor/pointer preflight guard. Invalid leading dimensions, empty dimensions and null operands must be rejected before plan creation.
3. **`preflight: backend ERROR is counted as an honest refusal`** — changes the honest-refusal predicate from `UNSUPPORTED` to any non-OK status. The ERROR/refusal distinction regression must fail.

Final full integration run: **86 mutations, 86 caught, zero missed**; one older case was caught only by a crash/timeout on this platform. Exact output: `../posthoc3-review2-2026-11-29/integration/mutations-final.log`. Earlier unapplied-pattern failures and filtered fixups are retained separately, not relabelled as a passing full run.

### Remaining scope

- A4/A6 remain **UNDECIDED** under the unchanged clock rule. Stable-clock/adequate-window testing is needed.
- Design rule 3 has **no GPU workspace-race evidence**: the chosen D1 algorithm requires zero workspace.
- Rematerialization help/tie/lose GPU arms, controlled first-call timing and controlled cold-L2 testing remain open. First-dispatch diagnostic logging does not close controlled first-call timing.
- The frozen Chapter 18 core/backend copies remain byte-identical. The self-use defect is guarded in the generator, not repaired in the core.
- The first revised timing run omitted full capture/replay in its timing process and remains qualified. The guard-corrected rerun at 82f6588 records it in both processes. Both pods were stopped after verified safe retrieval.


## December 12, 2026 — stable-clock follow-up, before profiling

Prepared at 7e97b26 on top of 4102459; no book source, frozen evaluator, tolerance, criterion, prediction, old JSON or old verdict was edited. CPU checks passed again: 84 checker cases, 138 plan-shim cases, 160 GEMM-shim cases, 86/86 mutations (one crash/timeout-only catch), sanitized generator, derivation regressions and strict site checks.

Persistence mode was enabled; the assigned H100 refused the one requested 1350-MHz graphics-clock lock (exit 4, permission refusal preserved). No workaround was attempted and memory clocks stayed default. The same P1 GEMM load warmed the GPU for 60 seconds. Five complete timing processes ran at 1600 repetitions and 600 host groups. Increased repetitions lengthen the short incumbent windows for the required 100-ms clock sampling; no threshold changed.

Every run's frozen evaluator prints A4 UNDECIDED, revised/post-hoc A5 PASS and A6 PASS. A4's failed clock windows, full min/max/variation values and every comparison's void/used counts are in `h100-posthoc3-stableclock/REPORT.md` and `all-runs-summary.json`. Algorithm records match phase (a) in all processes; full capture/replay runs in every timing process. All chosen D1 algorithms need zero workspace, so the workspace-race test remains unexercised. Controlled first-call, cold-L2, torch_bf16 and nine remat GPU arms were not implemented or run; no results are invented for them. All original historical verdicts remain unchanged, and no number from this session has entered the book.

The timing record was retrieved, secret-scanned and checksum-verified for a separate commit before any Nsight invocation. Runtime/driver graph-query probing and profiling follow only after that commit, in the same pod; profiling evidence will be in a separate `h100-nsight/` directory.

## December 12, 2026 — graph probe, profiling and shutdown

Timing evidence commit 5400852 was pushed before profiling. Five runs retain A4 UNDECIDED, revised/post-hoc A5 PASS and A6 PASS under the unchanged evaluator. A6 remains a timing-condition result with the previously documented ReLU-comparator semantic qualification. D1 selected zero workspace throughout; workspace-race evidence and the predeclared optional exploratory arms remain open.

The graph-query probe reproduced runtime status 98 for the driver-loaded cuBLASLt kernel and status 0 for a native kernel; driver queries succeeded for both. The existing adapter needed no repair. Three Nsight Systems captures completed; Nsight Compute stopped on its first target with ERR_NVGPUCTRPERM. No permission workaround, unavailable counter inference or book performance claim was introduced. See h100-nsight/REPORT.md for scoped timeline observations and unavailable targets.

Safe archives were retrieved and verified: stable-final SHA256 92adff5ad64e2579dfeb427acef22a4aa7dd98d85feaebe2fce7e9e17fdf7be1 (108 captures), Nsight SHA256 bc019410287bfe5f6a35a8f42b858a64b863cb4db62f9408723f959a98ae0369 (168 captures). All 103 earlier capture hashes are preserved, with original scan metadata at safe-scan-stage1.json because the final scan inventory was extended. Raw profiler containers were never retrieved. Persistence was restored before shutdown. RunPod returned EXITED after safe verification; no compute remains running for this task. No new GPU numbers or appendix text were embedded in the book.

## December 12, 2026 — session 3 preparation, supplementary P1 object

The D1/A7 capture block is byte-identical to 4274631. A second P1 capture/stream block writes capture_p1 and final-output element mismatch counts, without modifying the evaluator or any historical result. Workspace needed is observed from the selected algorithm, not assumed to be four bytes. A supplementary P1 failure stops timing. The CPU self-test passes 84 checks; the full mutation suite catches 86/86, zero missed, one crash/timeout-only catch. The CPU stub can check ownership and allocation but cannot express asynchronous cuBLASLt GPU workspace races; no GPU sensitivity is claimed from it. GPU compilation and execution status will be reported separately.

### Session 3 preparation — exploratory workspace sensitivity control

A build-time HAMMER_EXPLORATORY_SHARED_WORKSPACE switch, undefined by default, deliberately keys workspace by plan alone. The separate exploratory binary refuses latency/host/incumbent phases and labels its JSON. The production branch retains the original (plan, stream) key. Sanitized CPU ownership checks confirm two allocations/distinct pointers in production and one shared allocation/pointer in the control; these are not GPU race simulations. All 29 affected LT mutations are caught, zero missed and no crash-only catches. The GPU control must report real final-output mismatch counts per process: a clean control run weakens sensitivity evidence, not strengthens it. D1/A7 and all earlier verdicts remain unchanged.

### Session 3 preparation — remat GPU workloads explicitly deferred

The nine help/tie/lose GPU plans and hand twins are not implemented in this session. Their generation, legality checks, dispatch, held-out comparisons and new mutation coverage are substantial separate work; the request explicitly permits deferral. Existing held-out CPU checks do not close this item. Registered predictions/bands are untouched. Controlled first-call timing, cold-L2 P1 and torch_bf16 context remain deferred. No pod is rented for remat alone.

### Session 3 preparation — supported Nsight command only

The active profiler runner never passes the unsupported source-folding CLI flag. It retains full metrics, source import, base clock control, exact regex selection and a single selected launch. NCU targets are skipped if its parsed version is unavailable or older than NSYS. Historical scripts captured as raw evidence remain immutable, including the previous optional-flag branch that was not taken on that host. Tool versions must be retained in a future profiling session.

### Session 3 preparation — local CUDA gate complete

CUDA 12.8.93 on native ARM64 Linux successfully compiled and linked production, -lineinfo profile and exploratory shared-workspace variants for sm_90 with -Xptxas -v (all exits 0). The exploratory executable rejects timing before GPU access (exit 2). An earlier x86-emulated compiler attempt segfaulted inside QEMU, exit 139, and its exact log is preserved; it was not relabelled as a source defect or a successful compile. The x86 GPU host must rebuild its own binaries. CPU/source/compile checks are evidence of preparation, not GPU workspace-race results. The selected provider documentation, explicit deferrals, budget and short permission-free fallback script are preserved under session3-preparation/.

### December 12, 2026 — session 3 permission-free H100 outcome

Preparation 763fd7d was pushed before rental. Production P1 used four workspace bytes, passed graph/two-stream comparisons with zero final-output mismatches, and passed memcheck with zero errors. All ten exploratory shared-workspace processes matched production algorithm records, passed serial identity/API/graph checks, then failed the final P1 comparison with 20,709,376 element mismatches each (exit 1, stopped/incomplete JSON preserved). This establishes sensitivity to the intended defect on this device/algorithm; it is supplementary P1 evidence and does not reclassify D1/A7. D1 still needed zero workspace. No production GPU harness defect required repair.

The one graphics-lock request was refused, exit 4. No unlocked timing repeat or locked-clock warmup/constant-clock test ran. NCU 2025.1.1 was installed but NSYS was absent, so the conservative version-pair gate skipped the counter smoke test; no fresh counter-access result is claimed. No workload profiler ran. The inaccessible documented SF Compute option and this RunPod permission-free fallback are distinguished in the report. All GPU remat/optional arms remain explicitly deferred; no criterion or band changed.

The 99 captures were scanned, safely retrieved and checksum-verified before stopping the single H100 pod. It was confirmed EXITED within four minutes of creation, below the predeclared $10/60-minute cap. See h100-session3/REPORT.md, production/memcheck JSON, all ten exploratory JSON and preflight logs. No new GPU number was embedded in the book and no historical raw file or verdict was edited.

### December 16, 2026 — session 4 Modal H100 descriptive arms

Stage 0 was pushed before allocation; the final executed source is cddc72c (see session4-preparation/PLAN.md and h100-session4/REPORT.md for individual hashes, the permitted remat deferral and source-archive image adaptation). All first-call, matched cache-view and native/Torch BF16 context rows completed with frozen-reference checks; memcheck reported zero errors. No production kernel/checker defect required repair. The slow Torch P1 reference serialization completed outside timed windows.

The sole graphics-lock attempt failed exit 4. NCU was independently smoke-tested even though NSYS was absent; it failed exit 9 because its own clock lock was refused. Counter permissions remain unresolved; no workaround, workload profile or locked A4 rerun occurred. Remat GPU plans, ratios and twins remain explicitly deferred, with predictions unchanged.

117 public captures were scanned, retrieved and hash-verified before explicit Modal termination; final poll exit 137 records that termination after successful driver exit 0. No chapter, earlier raw capture, evaluator, threshold or historical verdict changed. See h100-session4 for raw JSON, per-command exits, first-call/cache/context tables and lifecycle/cost accounting.
