### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 592709, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 89 GB/s, n=1048576: 1083 GB/s, n=16777216: 2895 GB/s, n=67108864: 2905 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0056 | 0.0055-0.0058 | 141.2 | 158.6 | 1.00x |
| torch.compile | - | 0.0057 | 0.0055-0.0059 | 138.1 | 155.1 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0059-0.0061 | 132.8 | 149.2 | 1.06x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0059-0.0060 | 132.8 | 149.2 | 1.06x |
| cuTile (tile=2048) | 1 | 0.0060 | 0.0059-0.0062 | 130.7 | 146.8 | 1.08x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0060-0.0062 | 128.0 | 143.7 | 1.10x |
| hand CUDA, one kernel per op | 8 | 0.0223 | 0.0220-0.0226 | 35.3 | 39.6 | 4.01x |
| PyTorch eager | 8 | 0.0228 | 0.0226-0.0230 | 34.4 | 38.7 | 4.10x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0232 | 0.0228-0.0237 | 33.9 | 38.0 | 4.17x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.06x the fastest external system (Triton (best of its configs)).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0088 | 0.0087-0.0091 | 1424.7 | 131.5 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0089 | 0.0087-0.0091 | 1419.6 | 131.0 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0089 | 0.0088-0.0091 | 1417.0 | 130.8 | 1.01x |
| hand CUDA, best fused | 1 | 0.0091 | 0.0089-0.0092 | 1389.5 | 128.3 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 127.4 | 1.03x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0104 | 0.0102-0.0106 | 1213.6 | 112.0 | 1.17x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0376 | 0.0368-0.0383 | 334.9 | 30.9 | 4.25x |
| PyTorch eager | 8 | 0.0385 | 0.0379-0.0393 | 326.5 | 30.1 | 4.36x |
| hand CUDA, one kernel per op | 8 | 0.0436 | 0.0429-0.0442 | 288.7 | 26.7 | 4.93x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0650 | 0.0642-0.0656 | 3097.0 | 107.0 | 1.00x |
| torch.compile | - | 0.0650 | 0.0644-0.0656 | 3096.2 | 107.0 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0653 | 0.0646-0.0657 | 3084.0 | 106.5 | 1.00x |
| hand CUDA, best fused | 1 | 0.0656 | 0.0649-0.0661 | 3067.5 | 106.0 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0659 | 0.0650-0.0662 | 3057.1 | 105.6 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0874 | 0.0868-0.0876 | 2304.6 | 79.6 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4647 | 0.4616-0.4663 | 433.2 | 15.0 | 7.15x |
| PyTorch eager | 8 | 0.4675 | 0.4662-0.4688 | 430.6 | 14.9 | 7.19x |
| hand CUDA, one kernel per op | 8 | 0.5225 | 0.5217-0.5235 | 385.3 | 13.3 | 8.04x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2582 | 0.2575-0.2590 | 3119.0 | 107.4 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2622 | 0.2612-0.2631 | 3071.1 | 105.7 | 1.02x |
| cuTile (tile=2048) | 1 | 0.2623 | 0.2615-0.2634 | 3069.9 | 105.7 | 1.02x |
| hand CUDA, best fused | 1 | 0.2696 | 0.2687-0.2708 | 2987.0 | 102.8 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2690-0.2713 | 2983.5 | 102.7 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3352 | 0.3347-0.3357 | 2402.7 | 82.7 | 1.30x |
| PyTorch eager | 8 | 1.7989 | 1.7977-1.8004 | 447.7 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8123 | 1.8061-1.8156 | 444.3 | 15.3 | 7.02x |
| hand CUDA, one kernel per op | 8 | 2.0079 | 2.0066-2.0095 | 401.1 | 13.8 | 7.78x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0077-0.0080 | 67.4 | 75.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0080 | 0.0079-0.0082 | 65.5 | 73.6 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0086 | 0.0084-0.0089 | 60.8 | 68.3 | 1.11x |
| torch.compile | - | 0.0094 | 0.0092-0.0096 | 55.7 | 62.6 | 1.21x |
| cuTile (tile=2048) | 2 | 0.0096 | 0.0095-0.0098 | 54.5 | 61.2 | 1.24x |
| hand CUDA, one kernel per op | 5 | 0.0175 | 0.0172-0.0183 | 29.9 | 33.6 | 2.26x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0179 | 0.0175-0.0189 | 29.4 | 33.0 | 2.30x |
| PyTorch eager | 5 | 0.0213 | 0.0211-0.0225 | 24.6 | 27.6 | 2.74x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1221 | 0.1220-0.1222 | 4.3 | 4.8 | 15.71x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 799.2 | 73.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0107 | 0.0105-0.0109 | 787.2 | 72.7 | 1.02x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0109 | 0.0108-0.0111 | 768.8 | 71.0 | 1.04x |
| torch.compile | - | 0.0113 | 0.0110-0.0115 | 742.6 | 68.6 | 1.08x |
| cuTile (tile=2048) | 2 | 0.0141 | 0.0139-0.0142 | 595.8 | 55.0 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0273 | 0.0269-0.0281 | 307.0 | 28.3 | 2.60x |
| PyTorch eager | 5 | 0.0283 | 0.0276-0.0299 | 296.7 | 27.4 | 2.69x |
| hand CUDA, one kernel per op | 5 | 0.0352 | 0.0348-0.0358 | 238.5 | 22.0 | 3.35x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8503 | 1.8500-1.8506 | 4.5 | 0.4 | 176.29x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0496 | 0.0494-0.0502 | 2706.0 | 93.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0502 | 0.0500-0.0505 | 2674.9 | 92.4 | 1.01x |
| torch.compile | - | 0.0508 | 0.0504-0.0515 | 2642.9 | 91.3 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0517 | 0.0512-0.0523 | 2595.5 | 89.7 | 1.04x |
| cuTile (tile=2048) | 2 | 0.0903 | 0.0899-0.0908 | 1485.8 | 51.3 | 1.82x |
| PyTorch eager | 5 | 0.2867 | 0.2858-0.2885 | 468.1 | 16.2 | 5.78x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2900 | 0.2878-0.2911 | 462.8 | 16.0 | 5.85x |
| hand CUDA, one kernel per op | 5 | 0.3156 | 0.3149-0.3163 | 425.3 | 14.7 | 6.36x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1775 | 0.1767-0.1779 | 3024.0 | 104.1 | 1.00x |
| hand CUDA, best fused | 1 | 0.1776 | 0.1768-0.1781 | 3023.5 | 104.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1799 | 0.1791-0.1806 | 2983.7 | 102.7 | 1.01x |
| torch.compile | - | 0.1802 | 0.1796-0.1807 | 2979.2 | 102.5 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3379 | 0.3367-0.3390 | 1589.1 | 54.7 | 1.90x |
| PyTorch eager | 5 | 1.0770 | 1.0754-1.0792 | 498.5 | 17.2 | 6.07x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1259 | 1.1225-1.1290 | 476.8 | 16.4 | 6.34x |
| hand CUDA, one kernel per op | 5 | 1.1975 | 1.1967-1.1984 | 448.3 | 15.4 | 6.74x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (Triton (best of its configs)).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0104 | 0.0104-0.0107 | 75.4 | 84.7 | 1.00x |
| torch.compile | - | 0.0106 | 0.0100-0.0111 | 74.0 | 83.1 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0107 | 0.0106-0.0110 | 73.8 | 82.9 | 1.02x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0107 | 0.0101-0.0114 | 73.5 | 82.5 | 1.03x |
| cuTile (tile=2048) | 4 | 0.0117 | 0.0115-0.0127 | 67.1 | 75.4 | 1.12x |
| hand CUDA, one kernel per op | 4 | 0.0154 | 0.0147-0.0160 | 51.2 | 57.5 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0158 | 0.0151-0.0163 | 49.8 | 56.0 | 1.51x |
| PyTorch eager | 4 | 0.0264 | 0.0261-0.0269 | 29.7 | 33.4 | 2.54x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1262 | 0.1260-0.1264 | 6.2 | 7.0 | 12.10x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0132 | 0.0125-0.0139 | 950.9 | 87.8 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0132 | 0.0127-0.0139 | 949.8 | 87.7 | 1.00x |
| hand CUDA, best fused | 2 | 0.0138 | 0.0136-0.0141 | 910.2 | 84.0 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0146-0.0150 | 853.0 | 78.7 | 1.11x |
| cuTile (tile=2048) | 4 | 0.0170 | 0.0167-0.0179 | 739.1 | 68.2 | 1.29x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0190 | 0.0183-0.0194 | 663.1 | 61.2 | 1.43x |
| PyTorch eager | 4 | 0.0226 | 0.0218-0.0231 | 557.4 | 51.5 | 1.71x |
| hand CUDA, one kernel per op | 4 | 0.0246 | 0.0238-0.0252 | 512.0 | 47.3 | 1.86x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8580 | 1.8577-1.8584 | 6.8 | 0.6 | 140.42x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.11x the fastest external system (torch.compile).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0712 | 0.0703-0.0721 | 2826.4 | 97.6 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0729 | 0.0719-0.0740 | 2761.8 | 95.4 | 1.02x |
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0742 | 2736.6 | 94.5 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0737 | 0.0729-0.0743 | 2730.7 | 94.3 | 1.04x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0788 | 0.0779-0.0796 | 2556.5 | 88.3 | 1.11x |
| PyTorch eager | 4 | 0.0895 | 0.0888-0.0903 | 2249.4 | 77.7 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0906 | 0.0898-0.0914 | 2222.3 | 76.8 | 1.27x |
| cuTile (tile=2048) | 4 | 0.1217 | 0.1207-0.1226 | 1654.8 | 57.2 | 1.71x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5391 | 29.5382-29.5398 | 6.8 | 0.2 | 414.69x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2681 | 0.2669-0.2691 | 3004.2 | 103.4 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2700 | 0.2688-0.2712 | 2982.3 | 102.7 | 1.01x |
| hand CUDA, best fused | 2 | 0.2751 | 0.2739-0.2760 | 2926.9 | 100.8 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2786 | 0.2774-0.2796 | 2890.3 | 99.5 | 1.04x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2824 | 0.2814-0.2835 | 2851.3 | 98.1 | 1.05x |
| PyTorch eager | 4 | 0.3116 | 0.3108-0.3123 | 2584.4 | 89.0 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3232 | 0.3225-0.3241 | 2491.9 | 85.8 | 1.21x |
| cuTile (tile=2048) | 4 | 0.4652 | 0.4639-0.4666 | 1730.9 | 59.6 | 1.74x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.3740 | 118.3650-118.3840 | 6.8 | 0.2 | 441.59x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.3 | 86.8 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0106 | 0.0101-0.0114 | 73.9 | 83.0 | 1.05x |
| torch.compile | - | 0.0107 | 0.0098-0.0113 | 73.6 | 82.6 | 1.05x |
| cuTile (tile=2048) | 4 | 0.0116 | 0.0113-0.0126 | 67.7 | 76.0 | 1.14x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0134 | 0.0127-0.0141 | 58.8 | 66.0 | 1.31x |
| hand CUDA, one kernel per op | 8 | 0.0248 | 0.0241-0.0256 | 31.7 | 35.6 | 2.44x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0257 | 0.0248-0.0264 | 30.6 | 34.4 | 2.53x |
| PyTorch eager | 8 | 0.0300 | 0.0297-0.0302 | 26.2 | 29.4 | 2.95x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1280 | 0.1276-0.1285 | 6.1 | 6.9 | 12.58x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.31x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0130 | 0.0124-0.0137 | 964.9 | 89.1 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0132 | 0.0127-0.0139 | 950.9 | 87.8 | 1.01x |
| hand CUDA, best fused | 2 | 0.0136 | 0.0134-0.0139 | 923.0 | 85.2 | 1.05x |
| cuTile (tile=2048) | 4 | 0.0169 | 0.0167-0.0178 | 743.3 | 68.6 | 1.30x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0187 | 0.0177-0.0193 | 673.3 | 62.2 | 1.43x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0383 | 0.0366-0.0393 | 328.5 | 30.3 | 2.94x |
| PyTorch eager | 8 | 0.0467 | 0.0452-0.0474 | 269.2 | 24.9 | 3.58x |
| hand CUDA, one kernel per op | 8 | 0.0490 | 0.0474-0.0502 | 256.7 | 23.7 | 3.76x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8628 | 1.8620-1.8635 | 6.8 | 0.6 | 142.85x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.43x the fastest external system (torch.compile).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0714 | 0.0704-0.0724 | 2818.8 | 97.4 | 1.00x |
| hand CUDA, best fused | 2 | 0.0724 | 0.0719-0.0731 | 2778.9 | 96.0 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0727 | 0.0718-0.0736 | 2770.3 | 95.7 | 1.02x |
| cuTile (tile=2048) | 4 | 0.1229 | 0.1222-0.1238 | 1638.4 | 56.6 | 1.72x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1229 | 0.1223-0.1240 | 1637.5 | 56.6 | 1.72x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3746 | 0.3729-0.3760 | 537.5 | 18.6 | 5.24x |
| PyTorch eager | 8 | 0.4143 | 0.4132-0.4150 | 486.0 | 16.8 | 5.80x |
| hand CUDA, one kernel per op | 8 | 0.4382 | 0.4370-0.4396 | 459.4 | 15.9 | 6.14x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.72x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2695 | 0.2683-0.2708 | 2987.8 | 102.8 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2699 | 0.2684-0.2711 | 2983.9 | 102.7 | 1.00x |
| hand CUDA, best fused | 2 | 0.2755 | 0.2745-0.2763 | 2922.9 | 100.6 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4704 | 0.4690-0.4725 | 1711.8 | 58.9 | 1.75x |
| cuTile (tile=2048) | 4 | 0.4712 | 0.4697-0.4724 | 1709.2 | 58.8 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4382 | 1.4340-1.4416 | 560.0 | 19.3 | 5.34x |
| PyTorch eager | 8 | 1.5588 | 1.5572-1.5603 | 516.6 | 17.8 | 5.78x |
| hand CUDA, one kernel per op | 8 | 1.6768 | 1.6751-1.6785 | 480.3 | 16.5 | 6.22x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.75x the fastest external system (torch.compile).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; a ratio inside the p10-p90 overlap is flagged `noise` but the threshold on medians decides.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0659 | hand CUDA, best fused | 0.0656 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0659 | CUDA Hammer, no fusion, v2 backend | 0.4647 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0659 | CUDA Hammer, fusion + Chapter 18 backend | 0.0874 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0659 | Triton (best of its configs) | 0.0650 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0659 | torch.compile | 0.0650 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0659 | cuTile | 0.0653 | 1.01x | PASS |
| C1 | sumchain | 16777216 | no | 0.0502 | hand CUDA, best fused | 0.0496 | 1.01x | PASS |
| C2 | sumchain | 16777216 | no | 0.0502 | CUDA Hammer, no fusion, v2 backend | 0.2900 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0502 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0502 | Triton (best of its configs) | 0.0517 | 0.97x | PASS |
| C5 | sumchain | 16777216 | no | 0.0502 | torch.compile | 0.0508 | 0.99x | PASS |
| C6 | sumchain | 16777216 | no | 0.0502 | cuTile | 0.0903 | 0.56x | PASS |
| C1 | meancenter | 16777216 | no | 0.0737 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, no fusion, v2 backend | 0.0788 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, fusion + Chapter 18 backend | 29.5391 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0737 | Triton (best of its configs) | 0.0729 | 1.01x | PASS |
| C5 | meancenter | 16777216 | no | 0.0737 | torch.compile | 0.0712 | 1.04x | PASS |
| C6 | meancenter | 16777216 | no | 0.0737 | cuTile | 0.1217 | 0.61x | PASS |
| C1 | diamond | 16777216 | no | 0.1229 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1229 | CUDA Hammer, no fusion, v2 backend | 0.3746 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1229 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1229 | Triton (best of its configs) | 0.0727 | 1.69x | FAIL |
| C5 | diamond | 16777216 | no | 0.1229 | torch.compile | 0.0714 | 1.72x | FAIL |
| C6 | diamond | 16777216 | no | 0.1229 | cuTile | 0.1229 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8123 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3352 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | 0.2622 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | 0.2582 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | 0.2623 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1799 | hand CUDA, best fused | 0.1776 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1799 | CUDA Hammer, no fusion, v2 backend | 1.1259 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1799 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1799 | Triton (best of its configs) | 0.1775 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1799 | torch.compile | 0.1802 | 1.00x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1799 | cuTile | 0.3379 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2786 | hand CUDA, best fused | 0.2751 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2786 | CUDA Hammer, no fusion, v2 backend | 0.2824 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2786 | CUDA Hammer, fusion + Chapter 18 backend | 118.3740 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2786 | Triton (best of its configs) | 0.2700 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2786 | torch.compile | 0.2681 | 1.04x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2786 | cuTile | 0.4652 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4704 | hand CUDA, best fused | 0.2755 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4704 | CUDA Hammer, no fusion, v2 backend | 1.4382 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4704 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4704 | Triton (best of its configs) | 0.2699 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4704 | torch.compile | 0.2695 | 1.75x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4704 | cuTile | 0.4712 | 1.00x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C1 | parity with hand-written fused CUDA | FAIL (1 of 4 required rows failed) |
| C2 | fusion pays (fused faster than unfused, same backend) | PASS (3 of 3 required rows) |
| C3 | the new backend pays (v2 faster than Chapter 18's, both fused) | PASS on 2 of 4 required rows; on 2 the Chapter 18 plan itself failed correctness (a v2 win by default, reported as such) |
| C4 | parity with Triton (best of its configurations) | FAIL (1 of 4 required rows failed) |
| C5 | parity with torch.compile | FAIL (1 of 4 required rows failed) |
| C6 | parity with cuTile | PASS (4 of 4 required rows) |

### torch.compile first-call (compile) time, excluded from the timings above

| workload | n | compile s |
|---|---:|---:|
| chain8 | 65536 | 0.0 |
| sumchain | 65536 | 0.0 |
| meancenter | 65536 | 0.0 |
| diamond | 65536 | 0.0 |
| chain8 | 1048576 | 0.0 |
| sumchain | 1048576 | 0.0 |
| meancenter | 1048576 | 0.0 |
| diamond | 1048576 | 0.0 |
| chain8 | 16777216 | 0.0 |
| sumchain | 16777216 | 0.1 |
| meancenter | 16777216 | 0.0 |
| diamond | 16777216 | 0.0 |
| chain8 | 67108864 | 0.0 |
| sumchain | 67108864 | 0.0 |
| meancenter | 67108864 | 0.0 |
| diamond | 67108864 | 0.0 |

### Systems that failed correctness or did not run

| workload | n | system | note |
|---|---:|---|---|
| sumchain | 16777216 | sumchain_fused_v1_n16777216 | output differs from host reference |
| diamond | 16777216 | diamond_fused_v1_n16777216 | output differs from host reference |
| sumchain | 67108864 | sumchain_fused_v1_n67108864 | output differs from host reference |
| diamond | 67108864 | diamond_fused_v1_n67108864 | output differs from host reference |

### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0189 | 113360 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0240 | 89598 | - | 79.0 |
| cutlass_tf32(fused) | tf32 | 0.0352 | 61064 | - | 53.9 |
| cublaslt_fp32(fused) | fp32 | 0.0636 | 33757 | 100.0 | 29.8 |
| cublas_sgemm+epilogue | fp32 | 0.0682 | 31492 | 93.3 | 27.8 |
| cutlass_simt_fp32(fused) | fp32 | 0.1148 | 18704 | 55.4 | 16.5 |
| hammer_t128x64 | fp32 | 0.2381 | 9019 | 26.7 | 8.0 |
| hammer_t64x64 | fp32 | 0.2395 | 8968 | 26.6 | 7.9 |
| hammer_t128x128 | fp32 | 0.2798 | 7676 | 22.7 | 6.8 |

Verdict (mechanical): best Hammer configuration (hammer_t128x64) reaches 26.7% of the best correct FP32 system and 8.0% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0521 | 329976 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0619 | 277453 | - | 84.1 |
| cutlass_tf32(fused) | tf32 | 0.0913 | 188178 | - | 57.0 |
| cublaslt_fp32(fused) | fp32 | 0.3476 | 49422 | 100.0 | 15.0 |
| cublas_sgemm+epilogue | fp32 | 0.3571 | 48115 | 97.4 | 14.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4258 | 40345 | 81.6 | 12.2 |
| hammer_t128x128 | fp32 | 0.6933 | 24781 | 50.1 | 7.5 |
| hammer_t128x64 | fp32 | 1.0372 | 16563 | 33.5 | 5.0 |
| hammer_t64x64 | fp32 | 1.0454 | 16434 | 33.3 | 5.0 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 50.1% of the best correct FP32 system and 7.5% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3510 | 391555 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.4006 | 343076 | - | 87.6 |
| cutlass_tf32(fused) | tf32 | 0.6555 | 209674 | - | 53.5 |
| cublaslt_fp32(fused) | fp32 | 2.6374 | 52112 | 100.0 | 13.3 |
| cublas_sgemm+epilogue | fp32 | 2.6919 | 51056 | 98.0 | 13.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3777 | 40690 | 78.1 | 10.4 |
| hammer_t128x128 | fp32 | 5.4693 | 25129 | 48.2 | 6.4 |
| hammer_t128x64 | fp32 | 7.8916 | 17416 | 33.4 | 4.4 |
| hammer_t64x64 | fp32 | 8.1424 | 16879 | 32.4 | 4.3 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 48.2% of the best correct FP32 system and 6.4% of the best correct system overall.


