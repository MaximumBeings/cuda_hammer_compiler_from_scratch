# Adversarial review of the Chapter 42 CPU stage: what was found and what was done

An independent reviewer (a separate model instance, told to attack the plan) read the CPU stage before any GPU time. Every finding it made is listed here with its disposition. "Fixed" means a code or text change plus a test or mutation that fails without it. Nothing here is a GPU result.

| # | finding | disposition |
|---|---|---|
| 1a | At K = 4096 the tolerance accepts truncated stores and BF16-partial split-K | **Fixed.** `exact_sampled_check` on small-integer data, run at each registered shape through the same plan key; `124` shows it rejecting six wrong implementations; the tolerance's weakness is recorded as a passing test |
| 1b | Tie fixtures (4x8x16) are not evidence about the registered shapes' kernels | **Fixed** by the same exact check at P1, D1, D2; the rounding hypothesis is TESTED_PASS / TESTED_FAIL / UNDECIDED |
| 1c | A refused or errored fixture counted as correct | **Fixed.** ERROR fails A1; a refused aligned tie fixture leaves the hypothesis UNDECIDED; at least one aligned fixture must be served |
| 1d | Cancellation and signed-zero fixtures cannot fail; flush-to-zero unregistered | **Fixed.** Cancellation is exact integers around 2^20 and rejects an all-zero output; the sign of zero is registered as not judged; flush of subnormal-magnitude results is accepted and counted (rulings 1 and 2) |
| 1e | The ulp(ref) envelope can falsely reject under heavy cancellation | **Recorded** as ruling 3 (errs toward rejecting; investigated, never loosened) |
| 2a | Algorithm record omits cluster and inner shape | **Fixed.** Both added; identity is a `memcmp` of the whole algorithm struct |
| 2b | Kernel-sequence check ignores the function and passes on empty or failed captures | **Fixed.** Function pointer recorded; capture statuses and non-empty sequence required |
| 2c | Bitwise check could pass on two untouched canaries | **Fixed.** Canary count must be zero in both outputs |
| 2d | "ltArgs is the only place" false; `121` ignored the roles; operand-swap mutation equivalent for the real backend | **Fixed.** `run()` and `build_lt_plan` use the roles; the claim is rewritten; the chapter states that no CPU mutation reaches `121` or `125` |
| 3 | Timed Hammer arm included key bookkeeping | **Fixed.** `hfast` (bare dispatcher call) in every timed path; `hcall` only outside |
| 4a | Phase (b) runs in a separate process, so the stop rule and identity guard nothing there | **Fixed.** Any timing phase re-runs identity first, in its own process; capture runs before timing |
| 4b | Stop rule lists A7 in step (a) but capture ran last | **Fixed** (order changed) |
| 4c | No frozen evaluator for A1 to A8 | **Fixed.** `lt_evaluate` in `117_collect_results.py` with a 30-check synthetic self-test, frozen with the criteria |
| 4d | Null control "contains zero" gets harder as precision improves; positive controls were point estimates | **Fixed.** Null: contains zero or inside a tenth of a microsecond; positive controls use the whole interval |
| 4e | A4 has no verdict below 0.97; "warm" wording | **Fixed.** AUDIT_REQUIRED verdict; wording "weights rotated". Residual L2 effect between arms stated as a limitation |
| 5a | Failed workspace allocation cached as null forever | **Fixed** and mutation-tested |
| 5b | Capture safety was a precondition, not enforced; A7 pre-warmed so could not see it | **Partly fixed.** The dispatcher refuses to create a plan or workspace under capture (tested, mutation-tested); A3 and A7 count workspace creations and refusals. The part that cannot be enforced (global capture mode with eager allocation on another thread) is stated as a caller obligation |
| 5c | API errors cached as "unsupported" | **Fixed.** Tri-state build; only a definitive answer is cached |
| 5d | Device not restored; per-thread default stream; graph outliving dispatcher; wasteful workspaces; unused macro | Device restore and macro removal **fixed**; the others are **documented** (graphs must be destroyed first; explicit streams only; one workspace per (plan, stream) is the registered rule) |
| 5e | Operand mapping, alignment wiring, reduction mask, beta, locking | Reviewer verified correct; the OUTPUT_TYPE exclusion is now stated |
| 5f | Two-stream test vacuous if the algorithm needs no workspace | **Fixed.** Reported as NOT EXERCISED, not as evidence |
| 6 | Incumbent check half vacuous under ReLU; residual L2; dead code; unchecked init; capture-params risk; memory | Incumbent now reports how many sampled elements carry information; unchecked init and dead code **fixed**; L2 stated; memory fine on the target GPU. `cudaGraphKernelNodeGetParams` on library nodes is **flagged as a possible first-run failure**, not resolved |
| 7a | Traffic counts are model output labelled "measured" | **Fixed** (relabelled "derived by the generator's cost model"); hand recount agrees |
| 7c | The "known defect" asserts undefined behaviour | **Fixed.** Structural guard `hasSelfUse`; generator clean under ASan, UBSan and `_GLIBCXX_ASSERTIONS`; plans byte-identical; guard mutation caught |
| 7d | "Count a repeated input once" mutant not truly equivalent | **Recorded**: equivalent only because of the guard |
| 8b | 160 shim runs mostly exercise other kernels | **Fixed** in text: 14 of 160 execute the new kernel |
| 8c | Prediction rationale wrong (pure underfill gives one half) | **Fixed** in text; the registered band is unchanged |
| 9a | Generator mutations had no baseline and any crash counted | **Fixed.** Baseline run; credit only for a `FAIL` line |
| 9b | Two mapping mutants caught through a crash | **Fixed.** Stub bounds-checks; the suite counts crash-only catches (two remain, both older shim mutations) |
| 9d | Time estimate inconsistent | **Fixed** (about an hour) |
| 10, 11 | Chapter labels; missing items | Labels fixed. **Still open:** first-call timing and the cold-L2 view are described as not implemented; the thermal rule is enforced only through the clock log the evaluator requires |
