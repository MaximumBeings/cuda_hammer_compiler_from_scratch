# Independent preflight — November 29, 2026

The supplied patch was applied to cdad8bc. Corrections are listed in `validation/part8/results/FIXES-posthoc3.md`; original supplied logs remain unchanged one directory above.

Fresh checks: 138 plan-shim checks, 160 GEMM-shim checks, 65 dispatcher/reference checks, all passed. The supplied 76 mutations were independently caught; three added preflight mutations were separately caught. The full-suite initial positive baseline was 58 dispatcher checks, before the additional regressions were added; the dispatcher mutant cases later in that same run execute the final 65-check suite. The original plan/GEMM test sources were unchanged during that run. The final positive 65-check run and three additional mutations are captured separately.

The developer workstation has no CUDA compiler. Supplied CUDA 12.0 compile-only captures are preserved. The revised GPU harness must pass a native CUDA 12.8 compile gate on the rented host before any GPU execution. A compilation failure will be corrected and recorded before execution. No GPU timing is claimed by these CPU-stage captures.
