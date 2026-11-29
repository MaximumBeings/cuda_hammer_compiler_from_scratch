# Opus feedback, round 3 (Part 8 post-hoc 2), ranked

## 1. B, ablation: your FMA/8 guard breaks the design. Use a Latin square instead. Verdict: valid only after these fixes.
I measured this on nvcc 12.0 sm_90 with the real generated kernel (scratch: /tmp/claude-0/rv/a_*.cu):

| variant | regs | FFMA | LDS | LDG | total SASS |
|---|---|---|---|---|---|
| full | 128 | 512 | 32x LDS.128 | 20 | 1048 |
| your `if (j == kk)` | 128 | 64 | **16x LDS.128 + 8x LDS** | 20 | - |
| same + `asm volatile("" :: "f"(..))` sink | identical: ptxas removes dead lanes anyway | | | | |
| **`if (((i + j) & 7) == kk)`** | 128 | 64 | 32x LDS.128 | 20 | 592 |
| ldg_l1 (see below) | 128 | 512 | 32 | 20 | 1056 |
| drop ra/rb loads | 124 | 512 | 32 | 18 | 1016 |
| shared reads only at kk=0 | **109** | 512 | 4 | 20 | 1016 |

Substitutions apply to the extracted `hammer_gemm_v2_t128x128_vec` text only, each with an assert that it matches exactly once, and the kernel is renamed:
- (i) `acc[i][j] += af[i] * bf[j];` becomes `if (((i + j) & 7) == kk) acc[i][j] += af[i] * bf[j];`. Each kk then still uses every af/bf lane and every accumulator once per tile.
- (ii) Do not delete the loads. Before `    float acc[8][8];` insert `const float* aPtr0 = aPtr; const float* bPtr0 = bPtr;`. Replace `aPtr += BK; bPtr += static_cast<size_t>(BK) * N;` with `aPtr = aPtr0 + (t & 1) * BK; bPtr = bPtr0 + static_cast<size_t>((t & 1) * BK) * N;`. The LDGs stay (not hoisted) and so do the registers, but the loads now hit L1. This needs K >= 16.
- (iii) Cut it. It drops 19 registers, which on 12.8 probably also removes the spill, so its timing confounds LDS cost with register allocation.
- Sanity gate: Codex runs `-Xptxas -v` plus `cuobjdump -sass | grep -oE '\b(FFMA|LDS|LDG|STS|BAR|STL|LDL)[.A-Z0-9]*' | sort | uniq -c` on the **12.8** build of each variant. A variant counts only if its regs, stack and non-target instruction counts equal the full kernel's.
- Timing: use a separate binary that is not in `hammer_gemm_configs` and runs no correctness check, with output in its own diagnostics directory. Use the same L2 flush, interleave the variants (A B C A B C), and log the SM clock for each batch. The FFMA/8 variant draws less power, boosts higher and so overstates its own delta.
- Interpretation rule: `t(full) - t(variant)` is the **exposed** time of X given everything else, which is an upper bound on what optimizing X could save. It is not X's cost, and the deltas do not add up. Delta near 0 means X is hidden. Also compare `t(i)` with `t(full)`: if `t(i) << t(full)`, the kernel is FFMA-issue bound and the 15% gap is issue efficiency. If `t(ii)` is about `t(full)`, global latency is already hidden.

## 2. A, reverse order: worth running, and the code is correct. But C9(b) can't fail, and the sweep must not touch C1-C6.
- Code: the generated rev plan differs from remat **only** in the two loop headers (I diffed them). The vec4 and scalar paths are consistent, and n%4 != 0 goes to the rev lane1 path. Restrict, the atomic and the stream order are unchanged, and lanes in reverse order inside a warp still coalesce. The L2 flush between reps is real (111:197), so there is no reuse across reps. No bugs found.
- Gap: correctness cannot tell whether rev was applied. Add a static check (rev source == remat source except the `j`/`i = n4 - 1 - j` lines). Also add a mutation `n4 - 1 - j` -> `n4 - j` that must be caught (out of bounds plus a missed element 0).
- C9(b): within 1.10x, starting from 1.02x, is effectively unfalsifiable. Replace it with a test of the mechanism:
  (b') the absolute saving `Δt = t(remat) - t(remat_rev)` satisfies `0.67 <= Δt(2^24)/Δt(2^26) <= 1.5`. A saving of fixed bytes points to L2; a fixed ratio points to something else. Report the hand control the same way. It is sufficient once it is also stated as Δt.
- Register these ratios: remat_rev/remat **0.96-0.995 at 2^26**, **0.87-0.96 at 2^24**, about 1.00 at 2^22. The p10-p90 width is about 0.7% at 2^26 (run2-4), so a gain under about 1.5% will come out UNDECIDED. Accept that in advance.
- Sweep 2^22, 2^23, 2^24, 2^25, 2^26, 2^27 for diamond only (`--workloads diamond`), in a **separate JSON that is never fed to the main collector**. 2^27 is >= DECISIVE_N and would silently add a decisive row to C1-C6. 2^23 (32 MB of `a`) is the sharpest point: forward order thrashes, reverse order hits.
- Cut: the L2 persistence window (harness changes, it interacts with the flush, and it is not something a compiler can apply) and `__ldcs`. If you want write pollution resolved, add at most one info row for hand rev with `__stcs(y)`. My preference is to cut that too.

## 3. C, spill
lb1/compile.log already answers the main question: unconstrained, 12.8 wants **134 registers** with 0 spill, while 12.0 fits in 128. The 24 B is 6 registers of pressure introduced by the 12.8 scheduler. lb1 (no spill, 1 block/SM) was slower, so the spill is not the bottleneck. Do not chase it.
- Plausible causes: (1) ptxas 12.8 hoists the next kk's LDS fragments more aggressively (+16 registers); (2) the ra/rb prefetch (8) and the 64-bit aPtr/bPtr stay live across the whole kk loop; (3) the epilogue (bias float4, `size_t` C address, 64 live accumulators). The af/bf copies are free: they are SSA, and the 12.0 SASS confirms it.
- Cheapest check (no source edits): Codex `cuobjdump -sass build/bench_gemm` and finds where the STL/LDL sit relative to the loop back-edge BRA. If they are outside the loop, the spill costs nothing.
- Experiments if needed: 32-bit int offsets instead of advancing pointers; unroll t by 2 so `cur` becomes a constant.
- Gap to cuBLASLt, testable without counters: (1) **pipeline depth**: one register prefetch, BK=8 and a barrier every 512 FFMA. Test with ablation (ii) plus a BK=16 variant. (2) **issue efficiency / register-bank conflicts**: compare SASS against cuBLASLt's actual kernel. `nsys --trace=cuda` gives the kernel name and launch config through CUPTI activity, which does not need ERR_NVGPUCTRPERM permission. Then `cuobjdump -res-usage/-sass libcublasLt.so` for that kernel gives its registers, smem and stages. This is the counter alternative to request from Codex. Also log clocks: confirm cuBLASLt ran at the same SM clock.

## 4. D, wording
- Never "beat". If rev passes, remat_rev vs the **original** hand_fused may drop below 1.0x. That comparison is not like for like and must be described that way. Hand CUDA is also still best-of-3 grids against Hammer's single grid.
- Even after the runs, "L2 reuse" stays an inference ("consistent with L2 reuse, unmeasured"). Ablation results read as "removing X saves at most Y%", never "X costs Y%".
- These remain predictions until Codex runs them: every rev ratio, Δt constancy, every ablation outcome, where the spill sits, and the identity and configuration of the cuBLASLt kernel.
- SGEMM: "about 83-85% of the cuBLASLt FP32 kernel tested". Confirm the compute type excludes TF32.

## 5. E, cut and add
- Cut: ablation (iii), deleting loads in (ii), the persistence window, ldcs.
- Add: the rev static-diff check and mutation, the separate sweep JSON, the nsys/cuobjdump request, the location of STL/LDL, and clock logging.
