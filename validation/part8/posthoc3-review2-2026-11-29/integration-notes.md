# Integration notes

The merged checker adds eight checks to the supplied 76: seven retained preflight checks and the valid zero-byte-workspace case. A null pointer is an allocation error only for a nonzero workspace allowance. This keeps the failure guard without rejecting a valid zero-byte allowance.

The merged evaluator additionally rejects absent registered-shape evidence, empty or duplicate identity shapes, and an incorrect incumbent. Its synthetic suite contains 34 checks. CI runs this suite in both verification and publication.

Native compilation at registration first found a missing `IdentityRanges` object declaration (fixed in 6646e71). Before timing, serialization precision increased from nine to seventeen significant digits in b4200c0 so Unix microsecond batch timestamps retain useful precision. Neither change alters the registered criteria. Failed compile logs are retained.

The frozen 196e87e source ledger describes registration, not a later executed revision. GPU capture snapshots and their ledger identify actual executed sources. Sampled comparison counts may repeat coordinates (particularly D1, where rows zero and M-1 coincide); tie counts are comparison counts, not counts of distinct elements.

The dedicated CI projection step now compiles and runs the merged dispatcher self-test and guarded generator under AddressSanitizer/UBSan on Linux and macOS. The older standalone-host manifest covers `.cpp` lessons and did not cover these Part 8 `.cc` drivers.

The first integration mutation run loaded two old textual mutation patterns before the workspace guard was merged. It reported 84 caught and two unapplied patterns, not two surviving wrong kernels. Both patterns were corrected; filtered preflight (three cases) and allocation (one case) reruns caught their mutations. A full final-source rerun is required and is being recorded separately rather than relabelling that first run.

All 28 generated files shared with the earlier H100 snapshot are byte-identical, including the benchmark registry and GEMM kernel header. The structural guard changes unsafe-case handling without changing those previously benchmarked plans; `integration/generated-plan-comparison.json` records the hashes.

Final protocol audit found that an explicit timing-only phase list skipped the full capture/replay phase in that process, although the chapter required it. Identity itself captured matching kernel sequences, but that did not replace A7's replay test. The harness now forces A7 before any timing phase. This is an implementation/procedure correction under unchanged criteria, requiring a separate GPU rerun; the first revised run remains preserved with its deviation.

The complete final CPU-source mutation rerun finished: **86 mutations, 86 caught, zero missed**. One older reversed-index mutation was caught only by a crash/timeout on this platform; the log discloses it. This final rerun, rather than the failed-pattern run or the filtered fixups, is the integration result.

The final capture-guard run at 82f6588 completed on H100 with full replay checks in both processes, zero memory-checker errors, A5 PASS under the revised method and A4/A6 UNDECIDED. Its separate 62-file archive was verified before stopping the second pod. After execution, only the 121 backend's introductory status comment was updated to refer to the completed GPU record; executable statements are unchanged from the captured source.
