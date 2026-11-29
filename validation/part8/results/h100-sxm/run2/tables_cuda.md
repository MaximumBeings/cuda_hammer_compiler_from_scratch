### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 90 GB/s, n=1048576: 1088 GB/s, n=16777216: 2895 GB/s, n=67108864: 2906 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.00x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0059-0.0063 | 128.0 | 143.0 | 1.04x |
| hand CUDA, one kernel per op | 8 | 0.0221 | 0.0218-0.0226 | 35.5 | 39.7 | 3.74x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0231 | 0.0225-0.0237 | 34.0 | 38.0 | 3.90x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 128.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 126.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0103 | 0.0101-0.0105 | 1221.2 | 112.3 | 1.14x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0371 | 0.0363-0.0377 | 339.6 | 31.2 | 4.11x |
| hand CUDA, one kernel per op | 8 | 0.0433 | 0.0424-0.0440 | 290.8 | 26.7 | 4.79x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Hammer, fusion + v2 backend | 1 | 0.0658 | 0.0650-0.0662 | 3061.5 | 105.8 | 1.00x |
| hand CUDA, best fused | 1 | 0.0658 | 0.0651-0.0663 | 3061.5 | 105.8 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2307.1 | 79.7 | 1.33x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4634 | 0.4609-0.4654 | 434.4 | 15.0 | 7.05x |
| hand CUDA, one kernel per op | 8 | 0.5224 | 0.5213-0.5234 | 385.4 | 13.3 | 7.94x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.2696 | 0.2689-0.2704 | 2986.7 | 102.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2688-0.2711 | 2983.5 | 102.7 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3359 | 0.3351-0.3367 | 2397.4 | 82.5 | 1.25x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8115 | 1.8067-1.8141 | 444.5 | 15.3 | 6.72x |
| hand CUDA, one kernel per op | 8 | 2.0073 | 2.0063-2.0093 | 401.2 | 13.8 | 7.44x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0077-0.0080 | 66.9 | 74.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0081 | 0.0079-0.0082 | 65.0 | 72.6 | 1.03x |
| hand CUDA, one kernel per op | 5 | 0.0174 | 0.0169-0.0181 | 30.2 | 33.7 | 2.22x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0180 | 0.0175-0.0188 | 29.2 | 32.6 | 2.29x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1220 | 0.1218-0.1222 | 4.3 | 4.8 | 15.56x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 799.2 | 73.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0106 | 0.0105-0.0109 | 789.6 | 72.6 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0272 | 0.0267-0.0278 | 308.8 | 28.4 | 2.59x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0343-0.0355 | 241.4 | 22.2 | 3.31x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8469 | 1.8467-1.8471 | 4.5 | 0.4 | 175.96x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0499 | 0.0496-0.0508 | 2688.7 | 92.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0500 | 0.0499-0.0503 | 2681.8 | 92.6 | 1.00x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2891 | 0.2881-0.2906 | 464.3 | 16.0 | 5.79x |
| hand CUDA, one kernel per op | 5 | 0.3156 | 0.3150-0.3164 | 425.3 | 14.7 | 6.32x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1775 | 0.1766-0.1781 | 3025.1 | 104.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1788 | 0.1780-0.1797 | 3003.4 | 103.4 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1270 | 1.1224-1.1295 | 476.4 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1972 | 1.1962-1.1981 | 448.4 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0105 | 0.0102-0.0108 | 74.9 | 83.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0108 | 0.0104-0.0110 | 73.1 | 81.7 | 1.02x |
| hand CUDA, one kernel per op | 4 | 0.0155 | 0.0147-0.0160 | 50.9 | 56.8 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0156 | 0.0150-0.0163 | 50.5 | 56.4 | 1.48x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1259 | 0.1257-0.1263 | 6.2 | 7.0 | 12.00x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0137 | 0.0135-0.0140 | 918.7 | 84.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0145-0.0149 | 853.0 | 78.4 | 1.08x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0189 | 0.0182-0.0196 | 666.5 | 61.3 | 1.38x |
| hand CUDA, one kernel per op | 4 | 0.0245 | 0.0238-0.0251 | 514.0 | 47.3 | 1.79x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8547 | 1.8543-1.8549 | 6.8 | 0.6 | 135.42x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.08x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0742 | 2736.6 | 94.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0736 | 0.0730-0.0742 | 2735.4 | 94.5 | 1.00x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0784 | 0.0779-0.0794 | 2567.9 | 88.7 | 1.07x |
| hand CUDA, one kernel per op | 4 | 0.0905 | 0.0896-0.0912 | 2225.5 | 76.9 | 1.23x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5941 | 29.5390-29.5977 | 6.8 | 0.2 | 402.27x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2750 | 0.2742-0.2758 | 2928.0 | 100.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2783 | 0.2770-0.2794 | 2893.9 | 99.6 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2821 | 0.2810-0.2831 | 2854.6 | 98.2 | 1.03x |
| hand CUDA, one kernel per op | 4 | 0.3232 | 0.3223-0.3239 | 2491.7 | 85.8 | 1.18x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1630 | 118.1580-118.1690 | 6.8 | 0.2 | 429.62x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.0 | 86.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0135 | 0.0128-0.0141 | 58.1 | 64.9 | 1.33x |
| hand CUDA, one kernel per op | 8 | 0.0245 | 0.0238-0.0256 | 32.0 | 35.8 | 2.40x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0254 | 0.0249-0.0262 | 30.9 | 34.5 | 2.49x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1277 | 0.1273-0.1284 | 6.2 | 6.9 | 12.51x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.33x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0135 | 0.0133-0.0138 | 931.8 | 85.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0183 | 0.0177-0.0191 | 687.4 | 63.2 | 1.36x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0374 | 0.0360-0.0387 | 336.4 | 30.9 | 2.77x |
| hand CUDA, one kernel per op | 8 | 0.0487 | 0.0470-0.0497 | 258.2 | 23.7 | 3.61x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8593 | 1.8586-1.8600 | 6.8 | 0.6 | 137.68x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.36x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0724 | 0.0716-0.0730 | 2780.1 | 96.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1221-0.1243 | 1633.7 | 56.4 | 1.70x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3739 | 0.3714-0.3759 | 538.5 | 18.6 | 5.16x |
| hand CUDA, one kernel per op | 8 | 0.4380 | 0.4366-0.4391 | 459.6 | 15.9 | 6.05x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.70x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2755 | 0.2743-0.2763 | 2923.5 | 100.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4706 | 0.4690-0.4726 | 1711.3 | 58.9 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4412 | 1.4357-1.4450 | 558.8 | 19.2 | 5.23x |
| hand CUDA, one kernel per op | 8 | 1.6762 | 1.6745-1.6782 | 480.4 | 16.5 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.71x the fastest external system (hand CUDA, best fused).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0658 | hand CUDA, best fused | 0.0658 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, no fusion, v2 backend | 0.4634 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, fusion + Chapter 18 backend | 0.0873 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0658 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | chain8 | 16777216 | no | 0.0658 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | chain8 | 16777216 | no | 0.0658 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | sumchain | 16777216 | no | 0.0500 | hand CUDA, best fused | 0.0499 | 1.00x | PASS |
| C2 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, no fusion, v2 backend | 0.2891 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0500 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | sumchain | 16777216 | no | 0.0500 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | sumchain | 16777216 | no | 0.0500 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | meancenter | 16777216 | no | 0.0736 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0736 | CUDA Hammer, no fusion, v2 backend | 0.0784 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0736 | CUDA Hammer, fusion + Chapter 18 backend | 29.5941 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0736 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | meancenter | 16777216 | no | 0.0736 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | meancenter | 16777216 | no | 0.0736 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | diamond | 16777216 | no | 0.1232 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, no fusion, v2 backend | 0.3739 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1232 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | diamond | 16777216 | no | 0.1232 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | diamond | 16777216 | no | 0.1232 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8115 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3359 | 0.80x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | sumchain | 67108864 | yes | 0.1788 | hand CUDA, best fused | 0.1775 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, no fusion, v2 backend | 1.1270 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1788 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | sumchain | 67108864 | yes | 0.1788 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | sumchain | 67108864 | yes | 0.1788 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | meancenter | 67108864 | yes | 0.2783 | hand CUDA, best fused | 0.2750 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2783 | CUDA Hammer, no fusion, v2 backend | 0.2821 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2783 | CUDA Hammer, fusion + Chapter 18 backend | 118.1630 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2783 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | meancenter | 67108864 | yes | 0.2783 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | meancenter | 67108864 | yes | 0.2783 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | diamond | 67108864 | yes | 0.4706 | hand CUDA, best fused | 0.2755 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4706 | CUDA Hammer, no fusion, v2 backend | 1.4412 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4706 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4706 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | diamond | 67108864 | yes | 0.4706 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | diamond | 67108864 | yes | 0.4706 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C1 | parity with hand-written fused CUDA | FAIL (1 of 4 required rows failed) |
| C2 | fusion pays (fused faster than unfused, same backend) | PASS (3 of 3 required rows) |
| C3 | the new backend pays (v2 faster than Chapter 18's, both fused) | UNDECIDED (2 of 4 Chapter 18 comparison rows failed correctness; no speedup is measurable there) |
| C4 | parity with Triton (best of its configurations) | UNDECIDED (4 of 4 required rows have no comparison) |
| C5 | parity with torch.compile | UNDECIDED (4 of 4 required rows have no comparison) |
| C6 | parity with cuTile | UNDECIDED (4 of 4 required rows have no comparison) |

### Systems that failed correctness or did not run

| workload | n | system | note |
|---|---:|---|---|
| sumchain | 16777216 | sumchain_fused_v1_n16777216 | output differs from host reference |
| diamond | 16777216 | diamond_fused_v1_n16777216 | output differs from host reference |
| sumchain | 67108864 | sumchain_fused_v1_n67108864 | output differs from host reference |
| diamond | 67108864 | diamond_fused_v1_n67108864 | output differs from host reference |

