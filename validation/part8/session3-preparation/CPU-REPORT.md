# Stage 0 preparation record

Base: 4274631. Item commits are aa260db (P1), f229de2 (exploratory control), 41d4bfd (explicit deferrals), fa75396 (NCU command). A later receipt adds the compiler evidence and fallback runner. No GPU rental precedes completion of the local compile gate.

- Sanitized 124 self-test: 84 checks, zero failed (the current suite has grown beyond the request's older count of 76).
- Full mutation suite: 86/86 caught, zero missed, one caught only by crash/timeout. Baselines include 138 plan-shim runs and 84 dispatcher checks.
- After introducing the control: all 29 affected LT mutations caught, zero missed and no crash-only catches.
- Sanitized CPU ownership tests: production has distinct per-stream workspaces; the exploratory build deliberately shares one. The stub cannot model a GPU workspace race.
- Contract regression: the D1/A7 source block remains byte-identical to 4274631. P1 is separate, with additional final-output mismatch diagnostics.
- Book verifier: 52 pages, 135 listings, 172 SVGs. Part 8 verifier, evidence/regression checks and strict MkDocs build pass. Historical captured hashes still verify.

## Local CUDA build environment

The first attempt used CUDA 12.8.93 in an x86 Linux container on the ARM64 Mac. QEMU segfaulted (exit 139) before any source diagnostic; the exact log is retained under cpu/x86-emulation/. It is a toolchain-emulation failure, not a successful compile or evidence of a source defect. A native ARM64 Linux toolchain is used next; its host architecture must be distinguished from the subsequent x86 GPU host build. Both target sm_90. Actual final build exits and ptxas resource logs belong under cpu/native-arm64/; do not infer success from the existence of this note.

## Explicitly unimplemented

Nine remat GPU plans/twins, controlled first-call, cold-L2 and torch_bf16 arms remain deferred. Registered predictions and criteria are unchanged. No CPU result establishes GPU race sensitivity, and no new GPU number is embedded in any chapter.

## Provider and budget

See provider-review.json and the gzip-preserved provider page. SF Compute documents H100 SXM clock locking and counters, with counters requiring the full eight-GPU allocation; that provider has no connected authenticated access here. No equivalent permission guarantee has been established for the connected RunPod account. If no eligible accessible host becomes available, use the explicit permission-free fallback only: one H100 SXM, maximum $10/60 minutes including retrieval, no repeated unlocked timings, no workload profiling on an unqualified provider. The fallback runner keeps production and exploratory JSON separate and reports every control process, including failures and cross-process algorithm differences.

## Completed compile gate

CUDA 12.8.93 on native ARM64 Linux compiled and linked all three sm_90 variants (production, profile, exploratory control), each exit 0, with -Xptxas -v output retained. The exploratory executable rejects --phases latency with exit 2 and the explicit refusal before GPU access. This is CPU compilation/guard evidence only; it does not establish GPU correctness. The GPU host will rebuild all three for its own x86 host architecture.
