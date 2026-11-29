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
