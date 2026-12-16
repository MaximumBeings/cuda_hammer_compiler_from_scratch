# Requested CPU preparation milestones

1. Three exact workload graphs, independent seeded full-size inputs/references and scalar-slip guards. No chapter/source-listing edits.
2. auto/force/never preparation generator reuses the book's actual pass/emitter. Force changes only the existing profitability flag. Nine plan-model checks, all input slips, and forced cone-size/clone-budget tests.
3. All nine emitted sources and manifest/registry. Three exact auto/selected byte comparisons with negative tests. Identical-source namespace aliases address NVCC pragma-once deduplication without rewriting source bytes.
4. Six independent hand-written twins (materialise/recompute for every graph), using scalar grid-stride arithmetic and the existing independent hand warp-sum/grid helpers. They are not generated code and have not been timed.
5. CPU shim compares every generated plan and hand twin with both the original-graph interpreter and independent double reference. NaN prefill, two consecutive runs, scalar/vector/ragged/multiple-iteration coverage. Mutation tooling changes disposable copies only; a compilation error is an error, never a caught mutation.
6. Separate frozen band evaluator and six self-tests, including failing predictions and exact/adjacent band edges; its band-edge mutation must be caught.
7. Pre-data unlocked host-monotonic ABBA method in TIMING_PLAN.md; actual callback ordering/drift arithmetic tested synthetically. No GPU execution, sandbox, rental or spend.

During CPU development, initial CUDA compilation exposed NVCC's suppression of byte-identical pragma-once headers, a missing iomanip include and a pointer-deduction issue. These were fixed before the successful final compile; the initial failing log remains. The initial mutation run had one wrong text anchor (ERROR, not counted as a catch) and two scalar-slip exceptions that aborted. The anchor was corrected and the model test now reports exceptions as ordinary nonzero rejections; initial logs remain. No kernel tolerance, legality rule, book verifier, registered criterion, historical verdict, raw capture, frozen core or v1 backend was changed.
