# Chapter 42: revised protocol after the second independent review

This revision follows the completed original H100 experiment at `../results/h100-posthoc3`. It changes the checker and experimental method and must be tested as a new experiment. Original captured logs, source snapshots, hashes and verdicts remain intact.

## What changed

- Exact small-integer and tie-sensitive checks at P1, D1 and D2 supplement the random-data error envelope. The original random-data checks did not establish correct rounding or the absence of BF16 partial sums at K=4096.
- ERROR fails correctness; an unsupported tie fixture does not establish rounding behavior. Signed zero is unjudged; flushed subnormal results are counted under a revised numerical ruling.
- Whole algorithm bytes, inner/cluster shape, dependency-ordered graph functions and geometry, successful nonempty captures, and identity in each timing process strengthen A2.
- Transient API/allocation failures are retried; capture cannot create plans/workspaces. Operand roles are honored and the backend enforces its one-device contract.
- A structural guard refuses self-use before the unchanged Chapter 18 fusion pass can access a nonexistent second operand. It is a mitigation, not a repair of that frozen pass.
- A1–A8 have a mechanical evaluator with 34 synthetic verdict tests after integration (30 supplied plus four missing-evidence/incorrect-incumbent regressions). The null control accepts an interval containing zero or lying wholly within ±0.10 microseconds. This is a **post-hoc protocol change relative to the original experiment**, frozen before the revised experiment. It must not be applied retroactively: original A5 remains UNDECIDED.
- A two-stream output check using an algorithm with zero workspace cannot establish workspace-race safety. The revised harness reports whether that part was exercised.

## Evidence boundaries

`supplied/` preserves the revised author's CPU evidence, produced before integration; its source and counts are not evidence that our merged source passed. Integration checks and a fresh GPU record belong separately. The earlier runtime graph-query failure is addressed by retaining the GPU-proven driver API query, full geometry, dependency ordering and memset comparisons. Raw profiler containers are excluded from publication; only credential-scanned derived exports may be retrieved.

The separate [revised H100 execution record](../results/h100-posthoc3-review2/README.md) now preserves the new GPU results, including clock-based UNDECIDED outcomes and failed TF32 rows. First-dispatch diagnostics exclude completion; a controlled cold-L2 arm and GPU timings for the rematerialization help/tie/lose graphs remain unimplemented. Only 14 of the supplied 160 GEMM shim cases exercise the new vector tile.

## Integration registration

The merged dispatcher checker passes 84 CPU checks (76 supplied plus the retained preflight checks and a zero-byte-workspace regression). The generator passes ASan/UBSan with assertions, the kernel shim passes 138 plan runs, the GEMM shim passes 160 runs, and the evaluator passes 34 synthetic verdict checks. The full mutation rerun remains in progress at registration. Native CUDA compilation and the revised GPU run follow this registration; none is claimed by these CPU logs.

The final integration mutation rerun is complete: 86/86 caught, zero missed, with one crash/timeout-only catch disclosed. See `integration/mutations-final.log`; the earlier unapplied-pattern failures remain preserved separately.
