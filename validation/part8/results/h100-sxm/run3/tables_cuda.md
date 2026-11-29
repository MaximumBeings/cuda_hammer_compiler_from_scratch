### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 89 GB/s, n=1048576: 1083 GB/s, n=16777216: 2895 GB/s, n=67108864: 2905 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0059-0.0061 | 132.8 | 149.2 | 1.00x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0059-0.0060 | 132.8 | 149.2 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0060-0.0062 | 128.0 | 143.7 | 1.04x |
| hand CUDA, one kernel per op | 8 | 0.0223 | 0.0220-0.0226 | 35.3 | 39.6 | 3.77x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0232 | 0.0228-0.0237 | 33.9 | 38.0 | 3.92x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0091 | 0.0089-0.0092 | 1389.5 | 128.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 127.4 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0104 | 0.0102-0.0106 | 1213.6 | 112.0 | 1.14x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0376 | 0.0368-0.0383 | 334.9 | 30.9 | 4.15x |
| hand CUDA, one kernel per op | 8 | 0.0436 | 0.0429-0.0442 | 288.7 | 26.7 | 4.81x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0656 | 0.0649-0.0661 | 3067.5 | 106.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0659 | 0.0650-0.0662 | 3057.1 | 105.6 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0874 | 0.0868-0.0876 | 2304.6 | 79.6 | 1.33x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4647 | 0.4616-0.4663 | 433.2 | 15.0 | 7.08x |
| hand CUDA, one kernel per op | 8 | 0.5225 | 0.5217-0.5235 | 385.3 | 13.3 | 7.96x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.2696 | 0.2687-0.2708 | 2987.0 | 102.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2690-0.2713 | 2983.5 | 102.7 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3352 | 0.3347-0.3357 | 2402.7 | 82.7 | 1.24x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8123 | 1.8061-1.8156 | 444.3 | 15.3 | 6.72x |
| hand CUDA, one kernel per op | 8 | 2.0079 | 2.0066-2.0095 | 401.1 | 13.8 | 7.45x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0077-0.0080 | 67.4 | 75.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0080 | 0.0079-0.0082 | 65.5 | 73.6 | 1.03x |
| hand CUDA, one kernel per op | 5 | 0.0175 | 0.0172-0.0183 | 29.9 | 33.6 | 2.26x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0179 | 0.0175-0.0189 | 29.4 | 33.0 | 2.30x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1221 | 0.1220-0.1222 | 4.3 | 4.8 | 15.71x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 799.2 | 73.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0107 | 0.0105-0.0109 | 787.2 | 72.7 | 1.02x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0273 | 0.0269-0.0281 | 307.0 | 28.3 | 2.60x |
| hand CUDA, one kernel per op | 5 | 0.0352 | 0.0348-0.0358 | 238.5 | 22.0 | 3.35x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8503 | 1.8500-1.8506 | 4.5 | 0.4 | 176.29x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0496 | 0.0494-0.0502 | 2706.0 | 93.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0502 | 0.0500-0.0505 | 2674.9 | 92.4 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2900 | 0.2878-0.2911 | 462.8 | 16.0 | 5.85x |
| hand CUDA, one kernel per op | 5 | 0.3156 | 0.3149-0.3163 | 425.3 | 14.7 | 6.36x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1776 | 0.1768-0.1781 | 3023.5 | 104.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1799 | 0.1791-0.1806 | 2983.7 | 102.7 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1259 | 1.1225-1.1290 | 476.8 | 16.4 | 6.34x |
| hand CUDA, one kernel per op | 5 | 1.1975 | 1.1967-1.1984 | 448.3 | 15.4 | 6.74x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0104 | 0.0104-0.0107 | 75.4 | 84.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0107 | 0.0106-0.0110 | 73.8 | 82.9 | 1.02x |
| hand CUDA, one kernel per op | 4 | 0.0154 | 0.0147-0.0160 | 51.2 | 57.5 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0158 | 0.0151-0.0163 | 49.8 | 56.0 | 1.51x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1262 | 0.1260-0.1264 | 6.2 | 7.0 | 12.10x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0138 | 0.0136-0.0141 | 910.2 | 84.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0146-0.0150 | 853.0 | 78.7 | 1.07x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0190 | 0.0183-0.0194 | 663.1 | 61.2 | 1.37x |
| hand CUDA, one kernel per op | 4 | 0.0246 | 0.0238-0.0252 | 512.0 | 47.3 | 1.78x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8580 | 1.8577-1.8584 | 6.8 | 0.6 | 134.40x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.07x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0742 | 2736.6 | 94.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0737 | 0.0729-0.0743 | 2730.7 | 94.3 | 1.00x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0788 | 0.0779-0.0796 | 2556.5 | 88.3 | 1.07x |
| hand CUDA, one kernel per op | 4 | 0.0906 | 0.0898-0.0914 | 2222.3 | 76.8 | 1.23x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5391 | 29.5382-29.5398 | 6.8 | 0.2 | 401.52x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2751 | 0.2739-0.2760 | 2926.9 | 100.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2786 | 0.2774-0.2796 | 2890.3 | 99.5 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2824 | 0.2814-0.2835 | 2851.3 | 98.1 | 1.03x |
| hand CUDA, one kernel per op | 4 | 0.3232 | 0.3225-0.3241 | 2491.9 | 85.8 | 1.17x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.3740 | 118.3650-118.3840 | 6.8 | 0.2 | 430.24x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.3 | 86.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0134 | 0.0127-0.0141 | 58.8 | 66.0 | 1.31x |
| hand CUDA, one kernel per op | 8 | 0.0248 | 0.0241-0.0256 | 31.7 | 35.6 | 2.44x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0257 | 0.0248-0.0264 | 30.6 | 34.4 | 2.53x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1280 | 0.1276-0.1285 | 6.1 | 6.9 | 12.58x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.31x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0136 | 0.0134-0.0139 | 923.0 | 85.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0187 | 0.0177-0.0193 | 673.3 | 62.2 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0383 | 0.0366-0.0393 | 328.5 | 30.3 | 2.81x |
| hand CUDA, one kernel per op | 8 | 0.0490 | 0.0474-0.0502 | 256.7 | 23.7 | 3.60x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8628 | 1.8620-1.8635 | 6.8 | 0.6 | 136.65x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.37x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0724 | 0.0719-0.0731 | 2778.9 | 96.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1229 | 0.1223-0.1240 | 1637.5 | 56.6 | 1.70x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3746 | 0.3729-0.3760 | 537.5 | 18.6 | 5.17x |
| hand CUDA, one kernel per op | 8 | 0.4382 | 0.4370-0.4396 | 459.4 | 15.9 | 6.05x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.70x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2755 | 0.2745-0.2763 | 2922.9 | 100.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4704 | 0.4690-0.4725 | 1711.8 | 58.9 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4382 | 1.4340-1.4416 | 560.0 | 19.3 | 5.22x |
| hand CUDA, one kernel per op | 8 | 1.6768 | 1.6751-1.6785 | 480.3 | 16.5 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.71x the fastest external system (hand CUDA, best fused).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0659 | hand CUDA, best fused | 0.0656 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0659 | CUDA Hammer, no fusion, v2 backend | 0.4647 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0659 | CUDA Hammer, fusion + Chapter 18 backend | 0.0874 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0659 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | chain8 | 16777216 | no | 0.0659 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | chain8 | 16777216 | no | 0.0659 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | sumchain | 16777216 | no | 0.0502 | hand CUDA, best fused | 0.0496 | 1.01x | PASS |
| C2 | sumchain | 16777216 | no | 0.0502 | CUDA Hammer, no fusion, v2 backend | 0.2900 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0502 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0502 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | sumchain | 16777216 | no | 0.0502 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | sumchain | 16777216 | no | 0.0502 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | meancenter | 16777216 | no | 0.0737 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, no fusion, v2 backend | 0.0788 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, fusion + Chapter 18 backend | 29.5391 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0737 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | meancenter | 16777216 | no | 0.0737 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | meancenter | 16777216 | no | 0.0737 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | diamond | 16777216 | no | 0.1229 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1229 | CUDA Hammer, no fusion, v2 backend | 0.3746 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1229 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1229 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | diamond | 16777216 | no | 0.1229 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | diamond | 16777216 | no | 0.1229 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8123 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3352 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | sumchain | 67108864 | yes | 0.1799 | hand CUDA, best fused | 0.1776 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1799 | CUDA Hammer, no fusion, v2 backend | 1.1259 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1799 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1799 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | sumchain | 67108864 | yes | 0.1799 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | sumchain | 67108864 | yes | 0.1799 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | meancenter | 67108864 | yes | 0.2786 | hand CUDA, best fused | 0.2751 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2786 | CUDA Hammer, no fusion, v2 backend | 0.2824 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2786 | CUDA Hammer, fusion + Chapter 18 backend | 118.3740 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2786 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | meancenter | 67108864 | yes | 0.2786 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | meancenter | 67108864 | yes | 0.2786 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | diamond | 67108864 | yes | 0.4704 | hand CUDA, best fused | 0.2755 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4704 | CUDA Hammer, no fusion, v2 backend | 1.4382 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4704 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4704 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | diamond | 67108864 | yes | 0.4704 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | diamond | 67108864 | yes | 0.4704 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |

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

