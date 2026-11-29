# Part 8 review fixes and H100 execution — 2026-11-28

Imported Chapters 35–40 from the later supplied `part8_benchmarks_bundle.tar.gz` (SHA256 `970859ebfc4d01539682ca7cc0d5da7cd38809a58a0fd441684ea21f1e047ed2`) onto repository main `5e049c7`. The separately supplied `(1)` bundle was older; it was inspected but not used to overwrite the later NaN and buffer fixes. Original authoring captures remain unchanged.

## Six open robustness items

1. Python persistent scratch/output buffers now start as NaN, and the correctness check reads the second consecutive run. Non-finite checked values fail and serialize as null; strict JSON serialization rejects accidental NaN literals. PyTorch/Inductor's internally allocated temporaries remain framework-owned; the harness does not claim to poison every internal allocation.
2. The actual CUDA device now runs correctness-only one-block grids at aligned and ragged sizes, forcing repeated grid-stride iterations. The occupancy grid is restored before timing. This tests later loop iterations without requiring a huge reduction-dominated output.
3. CUDA/GEMM harnesses checkpoint each completed row as a complete JSON document with atomic rename. Python checkpoints after each row. A later sticky CUDA error cannot erase already completed rows; a process killed during a row may still leave only the prior completed rows. Raw exit status remains authoritative.
4. Diamond additionally probes the same Python callable at every timed shape. Alternating a=0/2 with b=-0.5 gives exactly representable t5 values that sum to zero; the elementwise term stays observable even for a shape-specialized compiled kernel. A preliminary b=-0.8 probe introduced its own cancellation-rounding problem; those failures are preserved as run1 and excluded from the three corrected runs.
5. `verify_part8.py` now binds each published result block to its specific collector table, harness JSON, device identity and SHA256 ledger. It regenerates the collector output and requires displayed text to be copied verbatim. An unrelated GPU's file cannot unlock a page's numbers. Four negative regression tests cover unrelated evidence, missing pending state, mixed GPUs and modified JSON. CI runs both checks before publication.
6. The mutation suite adds Chapter 18, unfused-v2 and stream mutations to the existing 23. The new local run caught all 26. The original 23-test authoring log is preserved; the new transcript is `review-2026-11-28/mutation-test.txt`.

## Additional findings fixed

The collector's strict faster-than rule now describes its actual overlap behavior. C3's aggregate verdict is UNDECIDED when a v1 comparison is incorrect, rather than calling that a win by default. All three corrected H100 runs agree on C1–C6. Coverage contracts deliberately expand from 43 to 49 pages and 108 to 124 listings; the 78 host-driver and three historical CUDA-driver contracts remain intact. No existing verifier is disabled.

The H100 compiled and executed the CUDA, cuBLAS, cuBLASLt, CUTLASS, PyTorch eager, torch.compile, Triton and cuTile paths. Each corrected run records 124 CUDA rows (four v1 correctness failures), 140 Python rows (all passed) and 27 GEMM rows (all passed). The failed v1 sumchain/diamond rows at 2^24/2^26 are experimental results, not silently repaired or timed. The copied Chapter 18 compiler core/backend remain byte-identical to their original listing, as required by the benchmark's ablation contract.

The CUDA compiler was 12.8.93. cuTile 1.8.1 used tileiras 13.5.37 installed through the documented optional package extra. CUTLASS v4.3.2 was pinned at `5c149f52a436782210263fb2f19b354443a61c6a`. Raw setup logs and full package versions are retained. Published tables use the first corrected run, with repeat JSON/tables retained rather than selecting the fastest run. H100 pod `6md1eotwvqpt42` is confirmed EXITED after archive retrieval.

## Scope that remains open

The report's compiler improvements (rematerialization, autotuning, deterministic reductions and a tensor-core backend) remain follow-up work. The hand/copy sweep covers occupancy waves but not every unroll/ILP variant; it is a tested baseline, not a universal ceiling. Cross-process inputs/order, persistent Triton, extra torch.compile modes, matched-algorithm GEMM fusion comparisons, more cuBLASLt algorithms and an unfused Hammer GEMM row remain limitations stated in Chapter 40. A fixed spin delay is not a profiled guarantee about all host enqueue intervals. GEMM correctness is sampled, not exhaustive.

No B200 or other additional GPU was provisioned for these results. No new GPU testing is needed for the documentation/collector fixes; broader compiler or fairness changes require their own fresh runs. Raw captures were not hand-edited.
