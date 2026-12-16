# Session 4 preparation — December 16, 2026

1a: Remat help/tie/lose GPU arms deferred explicitly before data. No ratios or verdicts claimed. Rental eligibility instead requires both first-call and cold-L2 arms, as permitted by the attached request.
1b: Added observed backend boundaries and cache/allocation tests; no production backend changes.
1c: Added first-call and matched rotated-weight/cache-view harness, compiling sm_90 with CUDA 12.8.93; bare dispatcher used for timing, frozen reference and algorithm identity gate measurements.
1d: Added descriptive Torch BF16 context, native frozen reference bridge, NaN/exact checks, and four new mutation checks (all caught). Reduced precision reductions disabled; Python overhead included.
1e: Added pre-run Modal plan, bounded single Sandbox controller and staged runner. No chapter numbers or old evidence changed. Full original mutation suite: 86/86 caught. Foundations regressions, dispatcher self-test, held-out generation and book checks pass locally.
1f: NCU smoke eligibility depends on ncu alone; paired version check retained only for paired tools. Profile workflow requires pushed unprofiled receipt.

No GPU has executed this preparation at the time of these commits. Frozen core/backend/evaluator and earlier verdicts remain unchanged.

Image preparation amendment before GPU/data: the extra apt-install layer failed on an Ubuntu mirror checksum/size mismatch. No Sandbox ID or GPU allocation resulted. Removed the unnecessary layer; use existing development tools and source upload if git is absent. No test or criterion changed.

Environment adaptation before tests: the base image has g++, nvcc and Torch but no git. Upload a git archive of the pushed commit plus its full SHA in source-commit.txt; the runner reads that manifest when git is absent. No package is installed and no benchmark/checker logic changes.

Local retrieval API repair: Modal 1.4.3 exposes Sandbox.filesystem.copy_to_local; legacy Sandbox.open was refused by the service. Updated only the local controller transfer path. No benchmark, checker or result changes.
