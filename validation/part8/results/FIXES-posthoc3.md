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
