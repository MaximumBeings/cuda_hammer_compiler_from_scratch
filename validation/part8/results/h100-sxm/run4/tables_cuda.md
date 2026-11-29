### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 91 GB/s, n=1048576: 1049 GB/s, n=16777216: 2897 GB/s, n=67108864: 2905 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0062 | 0.0061-0.0064 | 126.0 | 139.2 | 1.00x |
| hand CUDA, best fused | 1 | 0.0062 | 0.0061-0.0064 | 126.0 | 139.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0063 | 0.0061-0.0064 | 125.4 | 138.5 | 1.01x |
| hand CUDA, one kernel per op | 8 | 0.0223 | 0.0220-0.0226 | 35.3 | 39.0 | 3.57x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0234 | 0.0226-0.0239 | 33.6 | 37.1 | 3.75x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 133.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0092 | 0.0090-0.0093 | 1374.9 | 131.1 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0103 | 0.0101-0.0105 | 1217.4 | 116.1 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0372 | 0.0364-0.0380 | 338.1 | 32.2 | 4.12x |
| hand CUDA, one kernel per op | 8 | 0.0430 | 0.0424-0.0439 | 292.8 | 27.9 | 4.76x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0656 | 0.0650-0.0662 | 3067.5 | 105.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0658 | 0.0650-0.0663 | 3061.5 | 105.7 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2306.2 | 79.6 | 1.33x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4637 | 0.4615-0.4655 | 434.2 | 15.0 | 7.06x |
| hand CUDA, one kernel per op | 8 | 0.5223 | 0.5213-0.5231 | 385.5 | 13.3 | 7.96x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.2697 | 0.2685-0.2709 | 2986.0 | 102.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2689-0.2710 | 2984.2 | 102.7 | 1.00x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3351 | 0.3347-0.3355 | 2403.4 | 82.7 | 1.24x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8158 | 1.8108-1.8186 | 443.5 | 15.3 | 6.73x |
| hand CUDA, one kernel per op | 8 | 2.0077 | 2.0061-2.0099 | 401.1 | 13.8 | 7.44x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0076-0.0079 | 67.4 | 74.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0080 | 0.0078-0.0082 | 65.5 | 72.4 | 1.03x |
| hand CUDA, one kernel per op | 5 | 0.0176 | 0.0171-0.0182 | 29.8 | 32.9 | 2.26x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0182 | 0.0178-0.0188 | 28.8 | 31.9 | 2.34x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1221 | 0.1220-0.1223 | 4.3 | 4.7 | 15.70x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0107 | 799.2 | 76.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0107 | 0.0105-0.0109 | 787.2 | 75.1 | 1.02x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0271 | 0.0267-0.0277 | 309.1 | 29.5 | 2.59x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0341-0.0355 | 241.4 | 23.0 | 3.31x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8504 | 1.8501-1.8508 | 4.5 | 0.4 | 176.30x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0495 | 0.0492-0.0500 | 2711.2 | 93.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0510 | 0.0508-0.0513 | 2631.3 | 90.8 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2900 | 0.2886-0.2912 | 462.7 | 16.0 | 5.86x |
| hand CUDA, one kernel per op | 5 | 0.3155 | 0.3149-0.3164 | 425.5 | 14.7 | 6.37x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1774 | 0.1765-0.1781 | 3025.7 | 104.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1794 | 0.1784-0.1801 | 2993.3 | 103.0 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1255 | 1.1214-1.1287 | 477.0 | 16.4 | 6.34x |
| hand CUDA, one kernel per op | 5 | 1.1974 | 1.1965-1.1982 | 448.4 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0104 | 0.0102-0.0107 | 75.4 | 83.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0105 | 0.0104-0.0108 | 74.7 | 82.5 | 1.01x |
| hand CUDA, one kernel per op | 4 | 0.0153 | 0.0147-0.0160 | 51.3 | 56.7 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0157 | 0.0149-0.0163 | 50.1 | 55.3 | 1.51x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1263 | 0.1260-0.1265 | 6.2 | 6.9 | 12.11x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0137 | 0.0134-0.0140 | 916.6 | 87.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0145-0.0150 | 853.0 | 81.3 | 1.07x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0185 | 0.0180-0.0188 | 681.5 | 65.0 | 1.34x |
| hand CUDA, one kernel per op | 4 | 0.0244 | 0.0240-0.0249 | 516.7 | 49.3 | 1.77x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8584 | 1.8580-1.8589 | 6.8 | 0.6 | 135.37x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.07x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0743 | 2735.4 | 94.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0737 | 0.0730-0.0742 | 2731.8 | 94.3 | 1.00x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0786 | 0.0778-0.0795 | 2562.7 | 88.5 | 1.07x |
| hand CUDA, one kernel per op | 4 | 0.0904 | 0.0896-0.0913 | 2227.8 | 76.9 | 1.23x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5926 | 29.5900-29.5970 | 6.8 | 0.2 | 402.07x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2750 | 0.2742-0.2758 | 2928.6 | 100.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2787 | 0.2776-0.2796 | 2889.3 | 99.5 | 1.01x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2826 | 0.2814-0.2836 | 2850.0 | 98.1 | 1.03x |
| hand CUDA, one kernel per op | 4 | 0.3230 | 0.3222-0.3238 | 2493.4 | 85.8 | 1.17x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1590 | 118.1550-118.1640 | 6.8 | 0.2 | 429.71x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0103 | 77.0 | 85.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0138 | 0.0131-0.0143 | 56.9 | 62.8 | 1.35x |
| hand CUDA, one kernel per op | 8 | 0.0260 | 0.0243-0.0267 | 30.2 | 33.4 | 2.55x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0261 | 0.0250-0.0274 | 30.1 | 33.3 | 2.56x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1282 | 0.1277-0.1290 | 6.1 | 6.8 | 12.56x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.35x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0135 | 0.0132-0.0138 | 931.8 | 88.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0187 | 0.0179-0.0193 | 672.2 | 64.1 | 1.39x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0383 | 0.0361-0.0391 | 328.5 | 31.3 | 2.84x |
| hand CUDA, one kernel per op | 8 | 0.0486 | 0.0469-0.0499 | 258.9 | 24.7 | 3.60x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8632 | 1.8623-1.8639 | 6.8 | 0.6 | 137.97x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.39x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0724 | 0.0717-0.0731 | 2778.9 | 95.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1222-0.1242 | 1634.1 | 56.4 | 1.70x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3740 | 0.3722-0.3765 | 538.4 | 18.6 | 5.16x |
| hand CUDA, one kernel per op | 8 | 0.4381 | 0.4368-0.4395 | 459.6 | 15.9 | 6.05x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.70x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2754 | 0.2747-0.2761 | 2923.9 | 100.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4708 | 0.4691-0.4723 | 1710.6 | 58.9 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4365 | 1.4327-1.4401 | 560.6 | 19.3 | 5.22x |
| hand CUDA, one kernel per op | 8 | 1.6766 | 1.6751-1.6782 | 480.3 | 16.5 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 3 among correct external systems plus itself; its time is 1.71x the fastest external system (hand CUDA, best fused).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0658 | hand CUDA, best fused | 0.0656 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, no fusion, v2 backend | 0.4637 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, fusion + Chapter 18 backend | 0.0873 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0658 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | chain8 | 16777216 | no | 0.0658 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | chain8 | 16777216 | no | 0.0658 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | sumchain | 16777216 | no | 0.0510 | hand CUDA, best fused | 0.0495 | 1.03x | PASS |
| C2 | sumchain | 16777216 | no | 0.0510 | CUDA Hammer, no fusion, v2 backend | 0.2900 | 0.18x | PASS |
| C3 | sumchain | 16777216 | no | 0.0510 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0510 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | sumchain | 16777216 | no | 0.0510 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | sumchain | 16777216 | no | 0.0510 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | meancenter | 16777216 | no | 0.0737 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, no fusion, v2 backend | 0.0786 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, fusion + Chapter 18 backend | 29.5926 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0737 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | meancenter | 16777216 | no | 0.0737 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | meancenter | 16777216 | no | 0.0737 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | diamond | 16777216 | no | 0.1232 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, no fusion, v2 backend | 0.3740 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1232 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | diamond | 16777216 | no | 0.1232 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | diamond | 16777216 | no | 0.1232 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2697 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8158 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3351 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | sumchain | 67108864 | yes | 0.1794 | hand CUDA, best fused | 0.1774 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1794 | CUDA Hammer, no fusion, v2 backend | 1.1255 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1794 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1794 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | sumchain | 67108864 | yes | 0.1794 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | sumchain | 67108864 | yes | 0.1794 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | meancenter | 67108864 | yes | 0.2787 | hand CUDA, best fused | 0.2750 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2787 | CUDA Hammer, no fusion, v2 backend | 0.2826 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2787 | CUDA Hammer, fusion + Chapter 18 backend | 118.1590 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2787 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | meancenter | 67108864 | yes | 0.2787 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | meancenter | 67108864 | yes | 0.2787 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |
| C1 | diamond | 67108864 | yes | 0.4708 | hand CUDA, best fused | 0.2754 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4708 | CUDA Hammer, no fusion, v2 backend | 1.4365 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4708 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4708 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: not run) |
| C5 | diamond | 67108864 | yes | 0.4708 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: not run) |
| C6 | diamond | 67108864 | yes | 0.4708 | cuTile | - | - | UNDECIDED (no correct cuTile row: not run) |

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

