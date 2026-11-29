### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 591891, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 91 GB/s, n=1048576: 1049 GB/s, n=16777216: 2897 GB/s, n=67108864: 2905 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0057 | 0.0057-0.0059 | 137.3 | 151.7 | 1.00x |
| torch.compile | - | 0.0058 | 0.0057-0.0060 | 135.0 | 149.2 | 1.02x |
| cuTile (tile=2048) | 1 | 0.0061 | 0.0060-0.0063 | 128.0 | 141.4 | 1.07x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0062 | 0.0061-0.0064 | 126.0 | 139.2 | 1.09x |
| hand CUDA, best fused | 1 | 0.0062 | 0.0061-0.0064 | 126.0 | 139.2 | 1.09x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0063 | 0.0061-0.0064 | 125.4 | 138.5 | 1.09x |
| hand CUDA, one kernel per op | 8 | 0.0223 | 0.0220-0.0226 | 35.3 | 39.0 | 3.89x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0234 | 0.0226-0.0239 | 33.6 | 37.1 | 4.09x |
| PyTorch eager | 8 | 0.0251 | 0.0246-0.0257 | 31.4 | 34.7 | 4.38x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.09x the fastest external system (Triton (best of its configs)).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0090 | 0.0089-0.0092 | 1394.4 | 133.0 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0090 | 0.0089-0.0093 | 1394.4 | 133.0 | 1.00x |
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 133.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0090 | 0.0089-0.0092 | 1391.9 | 132.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0092 | 0.0090-0.0093 | 1374.9 | 131.1 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0103 | 0.0101-0.0105 | 1217.4 | 116.1 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0372 | 0.0364-0.0380 | 338.1 | 32.2 | 4.12x |
| PyTorch eager | 8 | 0.0400 | 0.0394-0.0409 | 314.2 | 30.0 | 4.44x |
| hand CUDA, one kernel per op | 8 | 0.0430 | 0.0424-0.0439 | 292.8 | 27.9 | 4.76x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0651 | 0.0645-0.0657 | 3092.4 | 106.8 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0651 | 0.0644-0.0656 | 3091.6 | 106.7 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0655 | 0.0647-0.0659 | 3075.0 | 106.2 | 1.01x |
| hand CUDA, best fused | 1 | 0.0656 | 0.0650-0.0662 | 3067.5 | 105.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0658 | 0.0650-0.0663 | 3061.5 | 105.7 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2306.2 | 79.6 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4637 | 0.4615-0.4655 | 434.2 | 15.0 | 7.12x |
| PyTorch eager | 8 | 0.4693 | 0.4680-0.4703 | 429.0 | 14.8 | 7.21x |
| hand CUDA, one kernel per op | 8 | 0.5223 | 0.5213-0.5231 | 385.5 | 13.3 | 8.02x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2582 | 0.2576-0.2591 | 3118.8 | 107.4 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2624 | 0.2614-0.2632 | 3069.4 | 105.7 | 1.02x |
| cuTile (tile=2048) | 1 | 0.2625 | 0.2617-0.2634 | 3067.3 | 105.6 | 1.02x |
| hand CUDA, best fused | 1 | 0.2697 | 0.2685-0.2709 | 2986.0 | 102.8 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2689-0.2710 | 2984.2 | 102.7 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3351 | 0.3347-0.3355 | 2403.4 | 82.7 | 1.30x |
| PyTorch eager | 8 | 1.8007 | 1.7994-1.8021 | 447.2 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8158 | 1.8108-1.8186 | 443.5 | 15.3 | 7.03x |
| hand CUDA, one kernel per op | 8 | 2.0077 | 2.0061-2.0099 | 401.1 | 13.8 | 7.78x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0076-0.0079 | 67.4 | 74.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0080 | 0.0078-0.0082 | 65.5 | 72.4 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0090 | 0.0088-0.0091 | 58.3 | 64.4 | 1.16x |
| torch.compile | - | 0.0099 | 0.0096-0.0100 | 52.9 | 58.4 | 1.28x |
| cuTile (tile=2048) | 2 | 0.0100 | 0.0098-0.0101 | 52.3 | 57.8 | 1.29x |
| hand CUDA, one kernel per op | 5 | 0.0176 | 0.0171-0.0182 | 29.8 | 32.9 | 2.26x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0182 | 0.0178-0.0188 | 28.8 | 31.9 | 2.34x |
| PyTorch eager | 5 | 0.0225 | 0.0222-0.0244 | 23.3 | 25.8 | 2.89x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1221 | 0.1220-0.1223 | 4.3 | 4.7 | 15.70x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0107 | 799.2 | 76.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0107 | 0.0105-0.0109 | 787.2 | 75.1 | 1.02x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0113 | 0.0111-0.0115 | 744.7 | 71.0 | 1.07x |
| torch.compile | - | 0.0116 | 0.0115-0.0119 | 722.2 | 68.9 | 1.11x |
| cuTile (tile=2048) | 2 | 0.0145 | 0.0143-0.0147 | 577.4 | 55.1 | 1.38x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0271 | 0.0267-0.0277 | 309.1 | 29.5 | 2.59x |
| PyTorch eager | 5 | 0.0287 | 0.0280-0.0307 | 292.4 | 27.9 | 2.73x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0341-0.0355 | 241.4 | 23.0 | 3.31x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8504 | 1.8501-1.8508 | 4.5 | 0.4 | 176.30x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0495 | 0.0492-0.0500 | 2711.2 | 93.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0510 | 0.0508-0.0513 | 2631.3 | 90.8 | 1.03x |
| torch.compile | - | 0.0512 | 0.0507-0.0518 | 2623.9 | 90.6 | 1.03x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0520 | 0.0515-0.0528 | 2581.1 | 89.1 | 1.05x |
| cuTile (tile=2048) | 2 | 0.0909 | 0.0903-0.0914 | 1476.9 | 51.0 | 1.84x |
| PyTorch eager | 5 | 0.2877 | 0.2862-0.2893 | 466.6 | 16.1 | 5.81x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2900 | 0.2886-0.2912 | 462.7 | 16.0 | 5.86x |
| hand CUDA, one kernel per op | 5 | 0.3155 | 0.3149-0.3164 | 425.5 | 14.7 | 6.37x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1774 | 0.1765-0.1781 | 3025.7 | 104.1 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1779 | 0.1771-0.1783 | 3018.6 | 103.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1794 | 0.1784-0.1801 | 2993.3 | 103.0 | 1.01x |
| torch.compile | - | 0.1806 | 0.1797-0.1810 | 2973.4 | 102.3 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3383 | 0.3370-0.3399 | 1587.1 | 54.6 | 1.91x |
| PyTorch eager | 5 | 1.0782 | 1.0766-1.0802 | 498.0 | 17.1 | 6.08x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1255 | 1.1214-1.1287 | 477.0 | 16.4 | 6.34x |
| hand CUDA, one kernel per op | 5 | 1.1974 | 1.1965-1.1982 | 448.4 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0104 | 0.0102-0.0107 | 75.4 | 83.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0105 | 0.0104-0.0108 | 74.7 | 82.5 | 1.01x |
| torch.compile | - | 0.0111 | 0.0103-0.0119 | 70.7 | 78.1 | 1.07x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0114 | 0.0106-0.0120 | 69.2 | 76.5 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0123 | 0.0120-0.0132 | 63.8 | 70.5 | 1.18x |
| hand CUDA, one kernel per op | 4 | 0.0153 | 0.0147-0.0160 | 51.3 | 56.7 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0157 | 0.0149-0.0163 | 50.1 | 55.3 | 1.51x |
| PyTorch eager | 4 | 0.0277 | 0.0271-0.0283 | 28.4 | 31.4 | 2.65x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1263 | 0.1260-0.1265 | 6.2 | 6.9 | 12.11x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0136 | 0.0128-0.0143 | 925.2 | 88.2 | 1.00x |
| hand CUDA, best fused | 2 | 0.0137 | 0.0134-0.0140 | 916.6 | 87.4 | 1.01x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0137 | 0.0131-0.0146 | 916.6 | 87.4 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0145-0.0150 | 853.0 | 81.3 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0176 | 0.0173-0.0186 | 713.0 | 68.0 | 1.30x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0185 | 0.0180-0.0188 | 681.5 | 65.0 | 1.36x |
| PyTorch eager | 4 | 0.0234 | 0.0226-0.0239 | 538.7 | 51.4 | 1.72x |
| hand CUDA, one kernel per op | 4 | 0.0244 | 0.0240-0.0249 | 516.7 | 49.3 | 1.79x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8584 | 1.8580-1.8589 | 6.8 | 0.6 | 136.65x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.08x the fastest external system (torch.compile).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0719 | 0.0710-0.0728 | 2799.9 | 96.7 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0734 | 0.0726-0.0744 | 2742.6 | 94.7 | 1.02x |
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0743 | 2735.4 | 94.4 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0737 | 0.0730-0.0742 | 2731.8 | 94.3 | 1.02x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0786 | 0.0778-0.0795 | 2562.7 | 88.5 | 1.09x |
| PyTorch eager | 4 | 0.0903 | 0.0897-0.0911 | 2228.6 | 76.9 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0904 | 0.0896-0.0913 | 2227.8 | 76.9 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1223 | 0.1215-0.1232 | 1645.9 | 56.8 | 1.70x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5926 | 29.5900-29.5970 | 6.8 | 0.2 | 411.56x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2686 | 0.2674-0.2698 | 2998.6 | 103.2 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2706 | 0.2694-0.2716 | 2975.7 | 102.4 | 1.01x |
| hand CUDA, best fused | 2 | 0.2750 | 0.2742-0.2758 | 2928.6 | 100.8 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2787 | 0.2776-0.2796 | 2889.3 | 99.5 | 1.04x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2826 | 0.2814-0.2836 | 2850.0 | 98.1 | 1.05x |
| PyTorch eager | 4 | 0.3127 | 0.3116-0.3136 | 2575.3 | 88.6 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3230 | 0.3222-0.3238 | 2493.4 | 85.8 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4654 | 0.4641-0.4669 | 1730.3 | 59.6 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1590 | 118.1550-118.1640 | 6.8 | 0.2 | 439.97x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0103 | 77.0 | 85.1 | 1.00x |
| torch.compile | - | 0.0112 | 0.0106-0.0118 | 70.2 | 77.6 | 1.10x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0115 | 0.0105-0.0120 | 68.6 | 75.8 | 1.12x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0119-0.0131 | 64.7 | 71.4 | 1.19x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0138 | 0.0131-0.0143 | 56.9 | 62.8 | 1.35x |
| hand CUDA, one kernel per op | 8 | 0.0260 | 0.0243-0.0267 | 30.2 | 33.4 | 2.55x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0261 | 0.0250-0.0274 | 30.1 | 33.3 | 2.56x |
| PyTorch eager | 8 | 0.0319 | 0.0315-0.0322 | 24.6 | 27.2 | 3.13x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1282 | 0.1277-0.1290 | 6.1 | 6.8 | 12.56x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.35x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0135 | 0.0132-0.0138 | 931.8 | 88.9 | 1.00x |
| torch.compile | - | 0.0136 | 0.0129-0.0143 | 922.0 | 87.9 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 3 | 0.0140 | 0.0132-0.0146 | 900.8 | 85.9 | 1.03x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0172-0.0184 | 717.5 | 68.4 | 1.30x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0187 | 0.0179-0.0193 | 672.2 | 64.1 | 1.39x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0383 | 0.0361-0.0391 | 328.5 | 31.3 | 2.84x |
| PyTorch eager | 8 | 0.0477 | 0.0466-0.0489 | 263.6 | 25.1 | 3.53x |
| hand CUDA, one kernel per op | 8 | 0.0486 | 0.0469-0.0499 | 258.9 | 24.7 | 3.60x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8632 | 1.8623-1.8639 | 6.8 | 0.6 | 137.97x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.39x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0720 | 0.0711-0.0729 | 2796.8 | 96.6 | 1.00x |
| hand CUDA, best fused | 2 | 0.0724 | 0.0717-0.0731 | 2778.9 | 95.9 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0732 | 0.0721-0.0740 | 2750.4 | 95.0 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1222-0.1242 | 1634.1 | 56.4 | 1.71x |
| cuTile (tile=2048) | 4 | 0.1236 | 0.1229-0.1245 | 1628.2 | 56.2 | 1.72x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3740 | 0.3722-0.3765 | 538.4 | 18.6 | 5.19x |
| PyTorch eager | 8 | 0.4157 | 0.4147-0.4165 | 484.3 | 16.7 | 5.78x |
| hand CUDA, one kernel per op | 8 | 0.4381 | 0.4368-0.4395 | 459.6 | 15.9 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.71x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2704 | 0.2691-0.2715 | 2978.7 | 102.5 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2705 | 0.2691-0.2716 | 2977.3 | 102.5 | 1.00x |
| hand CUDA, best fused | 2 | 0.2754 | 0.2747-0.2761 | 2923.9 | 100.6 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4708 | 0.4691-0.4723 | 1710.6 | 58.9 | 1.74x |
| cuTile (tile=2048) | 4 | 0.4717 | 0.4707-0.4734 | 1707.1 | 58.8 | 1.74x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4365 | 1.4327-1.4401 | 560.6 | 19.3 | 5.31x |
| PyTorch eager | 8 | 1.5611 | 1.5594-1.5631 | 515.9 | 17.8 | 5.77x |
| hand CUDA, one kernel per op | 8 | 1.6766 | 1.6751-1.6782 | 480.3 | 16.5 | 6.20x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.74x the fastest external system (torch.compile).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; a ratio inside the p10-p90 overlap is flagged `noise` but the threshold on medians decides.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0658 | hand CUDA, best fused | 0.0656 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, no fusion, v2 backend | 0.4637 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, fusion + Chapter 18 backend | 0.0873 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0658 | Triton (best of its configs) | 0.0651 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0658 | torch.compile | 0.0651 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0658 | cuTile | 0.0655 | 1.00x | PASS |
| C1 | sumchain | 16777216 | no | 0.0510 | hand CUDA, best fused | 0.0495 | 1.03x | PASS |
| C2 | sumchain | 16777216 | no | 0.0510 | CUDA Hammer, no fusion, v2 backend | 0.2900 | 0.18x | PASS |
| C3 | sumchain | 16777216 | no | 0.0510 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0510 | Triton (best of its configs) | 0.0520 | 0.98x | PASS |
| C5 | sumchain | 16777216 | no | 0.0510 | torch.compile | 0.0512 | 1.00x | PASS |
| C6 | sumchain | 16777216 | no | 0.0510 | cuTile | 0.0909 | 0.56x | PASS |
| C1 | meancenter | 16777216 | no | 0.0737 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, no fusion, v2 backend | 0.0786 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, fusion + Chapter 18 backend | 29.5926 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0737 | Triton (best of its configs) | 0.0734 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0737 | torch.compile | 0.0719 | 1.02x | PASS |
| C6 | meancenter | 16777216 | no | 0.0737 | cuTile | 0.1223 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1232 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, no fusion, v2 backend | 0.3740 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1232 | Triton (best of its configs) | 0.0732 | 1.68x | FAIL |
| C5 | diamond | 16777216 | no | 0.1232 | torch.compile | 0.0720 | 1.71x | FAIL |
| C6 | diamond | 16777216 | no | 0.1232 | cuTile | 0.1236 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2697 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8158 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3351 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | 0.2624 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | 0.2582 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | 0.2625 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1794 | hand CUDA, best fused | 0.1774 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1794 | CUDA Hammer, no fusion, v2 backend | 1.1255 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1794 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1794 | Triton (best of its configs) | 0.1779 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1794 | torch.compile | 0.1806 | 0.99x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1794 | cuTile | 0.3383 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2787 | hand CUDA, best fused | 0.2750 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2787 | CUDA Hammer, no fusion, v2 backend | 0.2826 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2787 | CUDA Hammer, fusion + Chapter 18 backend | 118.1590 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2787 | Triton (best of its configs) | 0.2706 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2787 | torch.compile | 0.2686 | 1.04x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2787 | cuTile | 0.4654 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4708 | hand CUDA, best fused | 0.2754 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4708 | CUDA Hammer, no fusion, v2 backend | 1.4365 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4708 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4708 | Triton (best of its configs) | 0.2705 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4708 | torch.compile | 0.2704 | 1.74x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4708 | cuTile | 0.4717 | 1.00x | PASS |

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
| cublaslt_tf32(fused) | tf32 | 0.0188 | 113937 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0239 | 89838 | - | 78.8 |
| cutlass_tf32(fused) | tf32 | 0.0350 | 61399 | - | 53.9 |
| cublaslt_fp32(fused) | fp32 | 0.0634 | 33859 | 100.0 | 29.7 |
| cublas_sgemm+epilogue | fp32 | 0.0681 | 31536 | 93.1 | 27.7 |
| cutlass_simt_fp32(fused) | fp32 | 0.1148 | 18714 | 55.3 | 16.4 |
| hammer_t128x64 | fp32 | 0.2380 | 9022 | 26.6 | 7.9 |
| hammer_t64x64 | fp32 | 0.2390 | 8984 | 26.5 | 7.9 |
| hammer_t128x128 | fp32 | 0.2784 | 7713 | 22.8 | 6.8 |

Verdict (mechanical): best Hammer configuration (hammer_t128x64) reaches 26.6% of the best correct FP32 system and 7.9% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0518 | 331606 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0611 | 281379 | - | 84.9 |
| cutlass_tf32(fused) | tf32 | 0.0904 | 190043 | - | 57.3 |
| cublaslt_fp32(fused) | fp32 | 0.3447 | 49844 | 100.0 | 15.0 |
| cublas_sgemm+epilogue | fp32 | 0.3539 | 48542 | 97.4 | 14.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4261 | 40315 | 80.9 | 12.2 |
| hammer_t128x128 | fp32 | 0.6926 | 24804 | 49.8 | 7.5 |
| hammer_t128x64 | fp32 | 1.0392 | 16531 | 33.2 | 5.0 |
| hammer_t64x64 | fp32 | 1.0450 | 16441 | 33.0 | 5.0 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 49.8% of the best correct FP32 system and 7.5% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3495 | 393240 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.4005 | 343186 | - | 87.3 |
| cutlass_tf32(fused) | tf32 | 0.6560 | 209500 | - | 53.3 |
| cublaslt_fp32(fused) | fp32 | 2.6387 | 52086 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6896 | 51100 | 98.1 | 13.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3652 | 40841 | 78.4 | 10.4 |
| hammer_t128x128 | fp32 | 5.4674 | 25138 | 48.3 | 6.4 |
| hammer_t128x64 | fp32 | 7.8916 | 17416 | 33.4 | 4.4 |
| hammer_t64x64 | fp32 | 8.1195 | 16927 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 48.3% of the best correct FP32 system and 6.4% of the best correct system overall.


