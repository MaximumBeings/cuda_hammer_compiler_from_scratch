### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 591497, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 95 GB/s, n=1048576: 1070 GB/s, n=16777216: 2917 GB/s, n=67108864: 2910 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0054 | 0.0053-0.0056 | 144.6 | 152.6 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0054 | 0.0053-0.0055 | 144.6 | 152.6 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0058 | 0.0057-0.0060 | 135.8 | 143.4 | 1.06x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0060 | 0.0058-0.0062 | 130.7 | 138.0 | 1.11x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0060 | 0.0060-0.0062 | 130.7 | 138.0 | 1.11x |
| hand CUDA, best fused | 1 | 0.0060 | 0.0058-0.0062 | 130.7 | 138.0 | 1.11x |
| hand CUDA, one kernel per op | 8 | 0.0219 | 0.0218-0.0223 | 35.9 | 37.9 | 4.03x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0229 | 0.0223-0.0234 | 34.3 | 36.2 | 4.22x |
| PyTorch eager | 8 | 0.0235 | 0.0230-0.0240 | 33.5 | 35.4 | 4.31x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.11x the fastest external system (torch.compile).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0087 | 0.0086-0.0089 | 1451.0 | 135.6 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0087 | 0.0086-0.0091 | 1440.4 | 134.6 | 1.01x |
| cuTile (tile=2048) | 1 | 0.0087 | 0.0086-0.0090 | 1440.4 | 134.6 | 1.01x |
| hand CUDA, best fused | 1 | 0.0088 | 0.0087-0.0090 | 1435.1 | 134.1 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0089 | 0.0087-0.0091 | 1419.5 | 132.7 | 1.02x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0101 | 0.0099-0.0103 | 1248.3 | 116.7 | 1.16x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0367 | 0.0360-0.0376 | 342.5 | 32.0 | 4.24x |
| PyTorch eager | 8 | 0.0386 | 0.0378-0.0395 | 326.3 | 30.5 | 4.45x |
| hand CUDA, one kernel per op | 8 | 0.0426 | 0.0420-0.0435 | 295.2 | 27.6 | 4.92x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0644 | 0.0639-0.0651 | 3125.4 | 107.2 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0648 | 0.0641-0.0653 | 3107.7 | 106.5 | 1.01x |
| cuTile (tile=2048) | 1 | 0.0651 | 0.0644-0.0655 | 3093.1 | 106.0 | 1.01x |
| hand CUDA, best fused | 1 | 0.0654 | 0.0647-0.0658 | 3079.5 | 105.6 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0656 | 0.0648-0.0660 | 3070.5 | 105.3 | 1.02x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0868 | 0.0863-0.0871 | 2319.0 | 79.5 | 1.35x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4630 | 0.4607-0.4647 | 434.8 | 14.9 | 7.19x |
| PyTorch eager | 8 | 0.4676 | 0.4662-0.4688 | 430.6 | 14.8 | 7.26x |
| hand CUDA, one kernel per op | 8 | 0.5217 | 0.5209-0.5226 | 385.9 | 13.2 | 8.10x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2580 | 0.2573-0.2589 | 3121.0 | 107.2 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2621 | 0.2610-0.2628 | 3072.9 | 105.6 | 1.02x |
| cuTile (tile=2048) | 1 | 0.2622 | 0.2614-0.2629 | 3070.9 | 105.5 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2694 | 0.2686-0.2707 | 2989.2 | 102.7 | 1.04x |
| hand CUDA, best fused | 1 | 0.2694 | 0.2686-0.2701 | 2988.8 | 102.7 | 1.04x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3351 | 0.3346-0.3356 | 2402.9 | 82.6 | 1.30x |
| PyTorch eager | 8 | 1.7990 | 1.7977-1.8007 | 447.6 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8145 | 1.8107-1.8175 | 443.8 | 15.3 | 7.03x |
| hand CUDA, one kernel per op | 8 | 2.0072 | 2.0058-2.0090 | 401.2 | 13.8 | 7.78x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0075 | 0.0075-0.0076 | 70.0 | 73.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0077 | 0.0076-0.0077 | 68.0 | 71.8 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0084 | 0.0082-0.0087 | 62.3 | 65.8 | 1.12x |
| torch.compile | - | 0.0092 | 0.0090-0.0094 | 56.9 | 60.1 | 1.23x |
| cuTile (tile=2048) | 2 | 0.0095 | 0.0093-0.0096 | 55.0 | 58.1 | 1.27x |
| hand CUDA, one kernel per op | 5 | 0.0173 | 0.0169-0.0180 | 30.2 | 31.9 | 2.32x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0178 | 0.0173-0.0185 | 29.5 | 31.2 | 2.37x |
| PyTorch eager | 5 | 0.0215 | 0.0213-0.0234 | 24.4 | 25.7 | 2.87x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1216 | 0.1215-0.1218 | 4.3 | 4.6 | 16.24x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0102 | 0.0101-0.0105 | 821.8 | 76.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0103 | 0.0102-0.0106 | 811.6 | 75.9 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0107 | 0.0106-0.0108 | 782.5 | 73.1 | 1.05x |
| torch.compile | - | 0.0111 | 0.0109-0.0114 | 753.3 | 70.4 | 1.09x |
| cuTile (tile=2048) | 2 | 0.0139 | 0.0138-0.0141 | 602.6 | 56.3 | 1.36x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0270 | 0.0265-0.0278 | 310.2 | 29.0 | 2.65x |
| PyTorch eager | 5 | 0.0278 | 0.0270-0.0294 | 301.7 | 28.2 | 2.72x |
| hand CUDA, one kernel per op | 5 | 0.0344 | 0.0339-0.0350 | 243.9 | 22.8 | 3.37x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8473 | 1.8471-1.8476 | 4.5 | 0.4 | 180.97x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0494 | 0.0491-0.0501 | 2716.5 | 93.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0503 | 0.0497-0.0508 | 2669.8 | 91.5 | 1.02x |
| torch.compile | - | 0.0506 | 0.0502-0.0513 | 2653.8 | 91.0 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0516 | 0.0511-0.0522 | 2602.7 | 89.2 | 1.04x |
| cuTile (tile=2048) | 2 | 0.0901 | 0.0897-0.0907 | 1489.2 | 51.1 | 1.82x |
| PyTorch eager | 5 | 0.2868 | 0.2856-0.2883 | 468.0 | 16.0 | 5.80x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2887 | 0.2876-0.2901 | 464.8 | 15.9 | 5.84x |
| hand CUDA, one kernel per op | 5 | 0.3150 | 0.3143-0.3157 | 426.1 | 14.6 | 6.38x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1771 | 0.1763-0.1778 | 3031.1 | 104.2 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1773 | 0.1766-0.1777 | 3027.3 | 104.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1798 | 0.1789-0.1804 | 2985.8 | 102.6 | 1.02x |
| torch.compile | - | 0.1803 | 0.1796-0.1809 | 2978.4 | 102.3 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3379 | 0.3364-0.3390 | 1589.1 | 54.6 | 1.91x |
| PyTorch eager | 5 | 1.0770 | 1.0754-1.0788 | 498.5 | 17.1 | 6.08x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1246 | 1.1199-1.1274 | 477.4 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1967 | 1.1959-1.1978 | 448.6 | 15.4 | 6.76x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0101 | 0.0099-0.0104 | 78.0 | 82.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0102 | 0.0101-0.0106 | 76.8 | 81.1 | 1.02x |
| torch.compile | - | 0.0104 | 0.0098-0.0110 | 75.7 | 80.0 | 1.03x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0107 | 0.0101-0.0113 | 73.6 | 77.7 | 1.06x |
| cuTile (tile=2048) | 4 | 0.0115 | 0.0113-0.0125 | 68.6 | 72.5 | 1.14x |
| hand CUDA, one kernel per op | 4 | 0.0149 | 0.0144-0.0156 | 52.6 | 55.6 | 1.48x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0153 | 0.0145-0.0160 | 51.3 | 54.2 | 1.52x |
| PyTorch eager | 4 | 0.0260 | 0.0257-0.0263 | 30.2 | 31.9 | 2.58x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1258 | 0.1254-0.1260 | 6.3 | 6.6 | 12.48x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0130 | 0.0124-0.0136 | 967.3 | 90.4 | 1.00x |
| torch.compile | - | 0.0131 | 0.0123-0.0136 | 961.4 | 89.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0134 | 0.0131-0.0137 | 938.5 | 87.7 | 1.03x |
| hand CUDA, best fused | 2 | 0.0134 | 0.0131-0.0137 | 936.2 | 87.5 | 1.03x |
| cuTile (tile=2048) | 4 | 0.0169 | 0.0165-0.0178 | 746.1 | 69.7 | 1.30x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0181 | 0.0177-0.0186 | 694.7 | 64.9 | 1.39x |
| PyTorch eager | 4 | 0.0222 | 0.0215-0.0227 | 566.2 | 52.9 | 1.71x |
| hand CUDA, one kernel per op | 4 | 0.0239 | 0.0236-0.0243 | 525.7 | 49.1 | 1.84x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8563 | 1.8561-1.8567 | 6.8 | 0.6 | 142.71x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0711 | 0.0701-0.0721 | 2833.4 | 97.1 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0729 | 0.0720-0.0740 | 2761.8 | 94.7 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0732 | 0.0725-0.0738 | 2752.2 | 94.4 | 1.03x |
| hand CUDA, best fused | 2 | 0.0734 | 0.0725-0.0740 | 2743.8 | 94.1 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0780 | 0.0772-0.0791 | 2580.6 | 88.5 | 1.10x |
| PyTorch eager | 4 | 0.0892 | 0.0884-0.0899 | 2257.4 | 77.4 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0899 | 0.0892-0.0907 | 2238.9 | 76.8 | 1.27x |
| cuTile (tile=2048) | 4 | 0.1215 | 0.1204-0.1224 | 1657.6 | 56.8 | 1.71x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5499 | 29.5479-29.5519 | 6.8 | 0.2 | 415.87x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2680 | 0.2667-0.2690 | 3005.2 | 103.3 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2698 | 0.2683-0.2711 | 2984.9 | 102.6 | 1.01x |
| hand CUDA, best fused | 2 | 0.2757 | 0.2747-0.2764 | 2920.5 | 100.4 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2770 | 0.2757-0.2780 | 2907.7 | 99.9 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2821 | 0.2809-0.2834 | 2854.6 | 98.1 | 1.05x |
| PyTorch eager | 4 | 0.3112 | 0.3106-0.3121 | 2587.5 | 88.9 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3227 | 0.3217-0.3236 | 2495.6 | 85.8 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4646 | 0.4632-0.4661 | 1733.4 | 59.6 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.2040 | 118.1970-118.2140 | 6.8 | 0.2 | 441.11x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0098 | 0.0097-0.0101 | 80.1 | 84.5 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0101 | 0.0099-0.0104 | 77.8 | 82.1 | 1.03x |
| torch.compile | - | 0.0108 | 0.0099-0.0111 | 73.0 | 77.1 | 1.10x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 3 | 0.0108 | 0.0101-0.0113 | 72.9 | 77.0 | 1.10x |
| cuTile (tile=2048) | 4 | 0.0114 | 0.0112-0.0124 | 68.8 | 72.7 | 1.16x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0134 | 0.0129-0.0141 | 58.5 | 61.8 | 1.37x |
| hand CUDA, one kernel per op | 8 | 0.0256 | 0.0238-0.0263 | 30.8 | 32.5 | 2.60x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0257 | 0.0247-0.0271 | 30.6 | 32.4 | 2.61x |
| PyTorch eager | 8 | 0.0303 | 0.0298-0.0312 | 26.0 | 27.4 | 3.08x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1278 | 0.1272-0.1284 | 6.2 | 6.5 | 13.01x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.37x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0130 | 0.0124-0.0138 | 966.1 | 90.3 | 1.00x |
| hand CUDA, best fused | 2 | 0.0133 | 0.0130-0.0135 | 947.5 | 88.6 | 1.02x |
| torch.compile | - | 0.0135 | 0.0128-0.0140 | 935.1 | 87.4 | 1.03x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0144 | 0.0140-0.0146 | 873.8 | 81.7 | 1.11x |
| cuTile (tile=2048) | 4 | 0.0168 | 0.0165-0.0177 | 750.4 | 70.1 | 1.29x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0183 | 0.0176-0.0191 | 687.4 | 64.2 | 1.41x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0371 | 0.0358-0.0385 | 339.6 | 31.7 | 2.85x |
| PyTorch eager | 8 | 0.0464 | 0.0450-0.0471 | 271.2 | 25.3 | 3.56x |
| hand CUDA, one kernel per op | 8 | 0.0486 | 0.0468-0.0493 | 258.9 | 24.2 | 3.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8600 | 1.8595-1.8607 | 6.8 | 0.6 | 142.82x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.41x the fastest external system (Triton (best of its configs)).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0712 | 0.0705-0.0720 | 2827.6 | 96.9 | 1.00x |
| hand CUDA, best fused | 2 | 0.0723 | 0.0716-0.0729 | 2786.3 | 95.5 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0725 | 0.0716-0.0738 | 2775.8 | 95.2 | 1.02x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0727 | 0.0719-0.0733 | 2769.1 | 94.9 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1225 | 0.1217-0.1234 | 1644.0 | 56.4 | 1.72x |
| cuTile (tile=2048) | 4 | 0.1228 | 0.1220-0.1240 | 1638.8 | 56.2 | 1.73x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3732 | 0.3705-0.3755 | 539.5 | 18.5 | 5.24x |
| PyTorch eager | 8 | 0.4141 | 0.4133-0.4147 | 486.2 | 16.7 | 5.82x |
| hand CUDA, one kernel per op | 8 | 0.4375 | 0.4361-0.4389 | 460.1 | 15.8 | 6.15x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.72x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2693 | 0.2681-0.2704 | 2990.2 | 102.8 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2698 | 0.2685-0.2710 | 2985.3 | 102.6 | 1.00x |
| hand CUDA, best fused | 2 | 0.2750 | 0.2739-0.2759 | 2928.0 | 100.6 | 1.02x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.2793 | 0.2780-0.2805 | 2883.0 | 99.1 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4702 | 0.4687-0.4719 | 1712.5 | 58.8 | 1.75x |
| cuTile (tile=2048) | 4 | 0.4710 | 0.4696-0.4727 | 1709.9 | 58.8 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4375 | 1.4335-1.4412 | 560.2 | 19.3 | 5.34x |
| PyTorch eager | 8 | 1.5593 | 1.5573-1.5610 | 516.5 | 17.7 | 5.79x |
| hand CUDA, one kernel per op | 8 | 1.6767 | 1.6739-1.6794 | 480.3 | 16.5 | 6.23x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.75x the fastest external system (torch.compile).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0656 | hand CUDA, best fused | 0.0654 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0656 | CUDA Hammer, no fusion, v2 backend | 0.4630 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0656 | CUDA Hammer, fusion + Chapter 18 backend | 0.0868 | 0.76x | PASS |
| C4 | chain8 | 16777216 | no | 0.0656 | Triton (best of its configs) | 0.0648 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0656 | torch.compile | 0.0644 | 1.02x | PASS |
| C6 | chain8 | 16777216 | no | 0.0656 | cuTile | 0.0651 | 1.01x | PASS |
| C1 | sumchain | 16777216 | no | 0.0503 | hand CUDA, best fused | 0.0494 | 1.02x | PASS |
| C2 | sumchain | 16777216 | no | 0.0503 | CUDA Hammer, no fusion, v2 backend | 0.2887 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0503 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0503 | Triton (best of its configs) | 0.0516 | 0.97x | PASS |
| C5 | sumchain | 16777216 | no | 0.0503 | torch.compile | 0.0506 | 0.99x | PASS |
| C6 | sumchain | 16777216 | no | 0.0503 | cuTile | 0.0901 | 0.56x | PASS |
| C1 | meancenter | 16777216 | no | 0.0732 | hand CUDA, best fused | 0.0734 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0732 | CUDA Hammer, no fusion, v2 backend | 0.0780 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0732 | CUDA Hammer, fusion + Chapter 18 backend | 29.5499 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0732 | Triton (best of its configs) | 0.0729 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0732 | torch.compile | 0.0711 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0732 | cuTile | 0.1215 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1225 | hand CUDA, best fused | 0.0723 | 1.69x | FAIL |
| C2 | diamond | 16777216 | no | 0.1225 | CUDA Hammer, no fusion, v2 backend | 0.3732 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1225 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1225 | Triton (best of its configs) | 0.0725 | 1.69x | FAIL |
| C5 | diamond | 16777216 | no | 0.1225 | torch.compile | 0.0712 | 1.72x | FAIL |
| C6 | diamond | 16777216 | no | 0.1225 | cuTile | 0.1228 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2694 | hand CUDA, best fused | 0.2694 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2694 | CUDA Hammer, no fusion, v2 backend | 1.8145 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2694 | CUDA Hammer, fusion + Chapter 18 backend | 0.3351 | 0.80x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2694 | Triton (best of its configs) | 0.2621 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2694 | torch.compile | 0.2580 | 1.04x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2694 | cuTile | 0.2622 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1798 | hand CUDA, best fused | 0.1771 | 1.02x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1798 | CUDA Hammer, no fusion, v2 backend | 1.1246 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1798 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1798 | Triton (best of its configs) | 0.1773 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1798 | torch.compile | 0.1803 | 1.00x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1798 | cuTile | 0.3379 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2770 | hand CUDA, best fused | 0.2757 | 1.00x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2770 | CUDA Hammer, no fusion, v2 backend | 0.2821 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2770 | CUDA Hammer, fusion + Chapter 18 backend | 118.2040 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2770 | Triton (best of its configs) | 0.2698 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2770 | torch.compile | 0.2680 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2770 | cuTile | 0.4646 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4702 | hand CUDA, best fused | 0.2750 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4702 | CUDA Hammer, no fusion, v2 backend | 1.4375 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4702 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4702 | Triton (best of its configs) | 0.2698 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4702 | torch.compile | 0.2693 | 1.75x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4702 | cuTile | 0.4710 | 1.00x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C1 | parity with hand-written fused CUDA | FAIL (1 of 4 required rows failed) |
| C2 | fusion pays (fused faster than unfused, same backend) | PASS (3 of 3 required rows) |
| C3 | the new backend pays (v2 faster than Chapter 18's, both fused) | UNDECIDED (2 of 4 Chapter 18 comparison rows failed correctness; no speedup is measurable there) |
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

### C8 (post-hoc, registered after the first H100 results): rematerialization closes the diamond gap

Diamond only: the rematerialization pass changes no other workload (the generator proves each plan identical to `fused_v2`). C1-C7 above are unchanged and keep their verdicts. A pass here is evidence that the diagnosis was right, not a pre-registered win.

| n | decisive | remat ms | comparison | comparison ms | ratio | verdict |
|---:|:-:|---:|---|---:|---:|---|
| 16777216 | no | 0.0727 | hand CUDA, best fused | 0.0723 | 1.01x | PASS |
| 16777216 | no | 0.0727 | Triton (best of its configs) | 0.0725 | 1.00x | PASS |
| 16777216 | no | 0.0727 | torch.compile | 0.0712 | 1.02x | PASS |
| 16777216 | no | 0.0727 | CUDA Hammer, fusion + v2 backend | 0.1225 | 0.59x | PASS |
| 67108864 | yes | 0.2793 | hand CUDA, best fused | 0.2750 | 1.02x | PASS |
| 67108864 | yes | 0.2793 | Triton (best of its configs) | 0.2698 | 1.04x | PASS |
| 67108864 | yes | 0.2793 | torch.compile | 0.2693 | 1.04x | PASS |
| 67108864 | yes | 0.2793 | CUDA Hammer, fusion + v2 backend | 0.4702 | 0.59x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | PASS (4 of 4 required rows) |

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
| cublaslt_tf32(fused) | tf32 | 0.0184 | 116914 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0226 | 95190 | - | 81.4 |
| cutlass_tf32(fused) | tf32 | 0.0348 | 61738 | - | 52.8 |
| cublaslt_fp32(fused) | fp32 | 0.0632 | 33996 | 100.0 | 29.1 |
| cublas_sgemm+epilogue | fp32 | 0.0681 | 31536 | 92.8 | 27.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1108 | 19373 | 57.0 | 16.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.1146 | 18735 | 55.1 | 16.0 |
| hammer_t128x64 | fp32 | 0.2383 | 9013 | 26.5 | 7.7 |
| hammer_t64x64 | fp32 | 0.2398 | 8954 | 26.3 | 7.7 |
| hammer_t128x128 | fp32 | 0.2771 | 7750 | 22.8 | 6.6 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.5% of the best correct FP32 system and 7.7% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 57.0% of the best correct FP32 system and 16.6% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0514 | 334083 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0621 | 276738 | - | 82.8 |
| cutlass_tf32(fused) | tf32 | 0.0908 | 189172 | - | 56.6 |
| cublaslt_fp32(fused) | fp32 | 0.3455 | 49720 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3550 | 48393 | 97.3 | 14.5 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4108 | 41822 | 84.1 | 12.5 |
| cutlass_simt_fp32(fused) | fp32 | 0.4240 | 40522 | 81.5 | 12.1 |
| hammer_t128x128 | fp32 | 0.6930 | 24790 | 49.9 | 7.4 |
| hammer_t128x64 | fp32 | 1.0382 | 16548 | 33.3 | 5.0 |
| hammer_t64x64 | fp32 | 1.0483 | 16389 | 33.0 | 4.9 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 49.9% of the best correct FP32 system and 7.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 84.1% of the best correct FP32 system and 12.5% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3492 | 393636 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3996 | 343983 | - | 87.4 |
| cutlass_tf32(fused) | tf32 | 0.6594 | 208423 | - | 52.9 |
| cublaslt_fp32(fused) | fp32 | 2.6368 | 52123 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6901 | 51090 | 98.0 | 13.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1828 | 43182 | 82.8 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3672 | 40817 | 78.3 | 10.4 |
| hammer_t128x128 | fp32 | 5.4642 | 25153 | 48.3 | 6.4 |
| hammer_t128x64 | fp32 | 7.9090 | 17378 | 33.3 | 4.4 |
| hammer_t64x64 | fp32 | 8.1215 | 16923 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.3% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 82.8% of the best correct FP32 system and 11.0% of the best correct system overall.


