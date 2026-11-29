# Agent review and H100 follow-up

The three review agents identified and helped fix:

1. A valid graph with an existing `t_r1` name could collide with a remat clone. Clone names now reserve original and allocated names; a seventh held-out regression passes.
2. GEMM vector dispatch checked row strides but not base alignment. It now checks all four base pointers and falls back to scalar loads for offset views. CPU coverage expanded to88 cases; the GPU probe verifies fallback and full outputs.
3. All failed remat rows could disappear from C8 because only correct rows triggered the table. Raw remat presence now triggers it; incorrect remat is FAIL and missing comparators remain UNDECIDED. New synthetic self-tests cover both.
4. Chapter41's occupancy arithmetic, scalar load counts and attribution to cuTile/Inductor were corrected. C8 failure is no longer presented as proof that materialization had no cost. Canary checks and single-launch versus single-read distinctions are qualified.

Three full H100 runs now pass C8 and every Python/GEMM case; original v1 failures remain. The original C1–C7 captures and definitions are preserved. The held-out remat graph and132-case device GEMM probe pass memcheck. The odd CUTLASS TF32 case remains a recorded unsupported case. Hardware-counter profiling is blocked by host permissions and remains the only requested measurement unavailable.

Two agent-suggested optimizations were tested separately: grouped tile order and a one-block launch bound. Neither justified replacing the supplied v2 configuration; the latter was clearly slower. All negative results and experimental headers are retained. No tolerance was loosened and no captured log was hand-edited. The GPU is stopped; further publication checks are local.
