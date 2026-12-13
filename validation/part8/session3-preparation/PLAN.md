# Session 3 preparation — December 12, 2026

Base: 4274631. Each requested preparation item has a separate commit. No registered criterion, evaluator, prediction, historical verdict or raw evidence is changed. No new GPU number is embedded in the book. Frozen hammer_core.hpp and hammer_backend_v1.hpp remain unchanged.

## 1a: supplementary P1 test

The D1/A7 block is byte-identical to the base. P1 duplicates its capture and 50-iteration two-stream procedure, reporting under capture_p1. The frozen evaluator continues reading capture only. P1 failure stops subsequent timing. Needed workspace is measured, not hardcoded to the previous four-byte result. Each stream keeps the production 32 MiB allowance. The CPU stub validates ownership, not asynchronous library workspace behavior.

## 1b: exploratory sensitivity control

HAMMER_EXPLORATORY_SHARED_WORKSPACE is undefined in production. The control keys workspace by plan alone and refuses all timing phases. Its JSON carries exploratory_workspace_control=true. It is a separate binary, used only under results/h100-session3/exploratory/, never a collector input. Repeated processes retain every outcome, including early failure. A control pass is not proof of sensitivity; only observed numerical mismatches establish sensitivity on the tested device. An API error or graph failure alone is not a numerical race detection.

## 1c: explicitly deferred

The nine remat help/tie/lose GPU plans, hand twins and new mutations are not implemented. Existing CPU cost-model/held-out coverage is not GPU evidence. Implementing the complete generation/legality/dispatch/checking contract is a separate substantial change. No pod will be rented for this item alone; no registered band is changed or retrospectively interpreted.

## 1d: profiler command

Remove the unsupported source-folding CLI argument from the active runner. Historical evidence copies remain immutable. Keep full metrics, source import, exact launch selection, one launch and base clock control; refuse an older NCU than NSYS rather than silently use it.

## 1e: explicitly deferred

Controlled first-call timing, controlled cold-L2 P1 and torch_bf16 context arms are not implemented or measured.

## Instance gate and budget

The preserved SF Compute documentation explicitly offers clock locking and counters on H100 SXM, with counters requiring a full eight-GPU allocation. No authenticated account/CLI for that provider is available here. The connected RunPod service has not been established by provider documentation as supporting these permissions; the previous H100 refused both. Do not equate container root with host permissions.

If no accessible documented provider is available, use only a short permission-free single-H100 SXM RunPod session after preparation is pushed. Budget ceiling: $10 and 60 minutes, whichever is reached first (target under 30 minutes); reserve retrieval/shutdown time and actively stop before the deadline. Do not run five more unlocked timing processes. A denied lock skips A4; a denied counter smoke test skips NCU. No NCU workload profiling before the unprofiled evidence commit. Clock-lock and counter smoke preflight are explicitly permitted before benchmarks by the request.
