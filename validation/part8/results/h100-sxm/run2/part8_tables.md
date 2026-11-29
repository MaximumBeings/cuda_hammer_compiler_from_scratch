### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 597192, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 90 GB/s, n=1048576: 1088 GB/s, n=16777216: 2895 GB/s, n=67108864: 2906 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0058 | 0.0056-0.0059 | 136.5 | 152.5 | 1.00x |
| torch.compile | - | 0.0058 | 0.0057-0.0059 | 135.0 | 150.8 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.03x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 148.4 | 1.03x |
| cuTile (tile=2048) | 1 | 0.0061 | 0.0060-0.0063 | 129.3 | 144.5 | 1.06x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0059-0.0063 | 128.0 | 143.0 | 1.07x |
| hand CUDA, one kernel per op | 8 | 0.0221 | 0.0218-0.0226 | 35.5 | 39.7 | 3.84x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0231 | 0.0225-0.0237 | 34.0 | 38.0 | 4.01x |
| PyTorch eager | 8 | 0.0242 | 0.0238-0.0246 | 32.5 | 36.3 | 4.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| cuTile (tile=2048) | 1 | 0.0090 | 0.0089-0.0092 | 1399.3 | 128.6 | 1.00x |
| torch.compile | - | 0.0090 | 0.0089-0.0093 | 1394.4 | 128.2 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0090 | 0.0089-0.0093 | 1394.4 | 128.2 | 1.00x |
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 128.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 126.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0103 | 0.0101-0.0105 | 1221.2 | 112.3 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0371 | 0.0363-0.0377 | 339.6 | 31.2 | 4.12x |
| PyTorch eager | 8 | 0.0403 | 0.0396-0.0412 | 312.3 | 28.7 | 4.48x |
| hand CUDA, one kernel per op | 8 | 0.0433 | 0.0424-0.0440 | 290.8 | 26.7 | 4.81x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (cuTile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0652 | 0.0645-0.0657 | 3089.3 | 106.7 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0652 | 0.0645-0.0656 | 3087.1 | 106.6 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0654 | 0.0647-0.0658 | 3076.5 | 106.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0658 | 0.0650-0.0662 | 3061.5 | 105.8 | 1.01x |
| hand CUDA, best fused | 1 | 0.0658 | 0.0651-0.0663 | 3061.5 | 105.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2307.1 | 79.7 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4634 | 0.4609-0.4654 | 434.4 | 15.0 | 7.11x |
| PyTorch eager | 8 | 0.4688 | 0.4676-0.4702 | 429.5 | 14.8 | 7.19x |
| hand CUDA, one kernel per op | 8 | 0.5224 | 0.5213-0.5234 | 385.4 | 13.3 | 8.02x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2584 | 0.2577-0.2592 | 3116.9 | 107.3 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2622 | 0.2614-0.2631 | 3071.4 | 105.7 | 1.01x |
| cuTile (tile=2048) | 1 | 0.2625 | 0.2617-0.2634 | 3067.5 | 105.6 | 1.02x |
| hand CUDA, best fused | 1 | 0.2696 | 0.2689-0.2704 | 2986.7 | 102.8 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2688-0.2711 | 2983.5 | 102.7 | 1.04x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3359 | 0.3351-0.3367 | 2397.4 | 82.5 | 1.30x |
| PyTorch eager | 8 | 1.7999 | 1.7984-1.8013 | 447.4 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8115 | 1.8067-1.8141 | 444.5 | 15.3 | 7.01x |
| hand CUDA, one kernel per op | 8 | 2.0073 | 2.0063-2.0093 | 401.2 | 13.8 | 7.77x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0078 | 0.0077-0.0080 | 66.9 | 74.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0081 | 0.0079-0.0082 | 65.0 | 72.6 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0089 | 0.0086-0.0091 | 59.1 | 66.1 | 1.13x |
| torch.compile | - | 0.0097 | 0.0094-0.0099 | 54.3 | 60.6 | 1.23x |
| cuTile (tile=2048) | 2 | 0.0100 | 0.0098-0.0101 | 52.3 | 58.5 | 1.28x |
| hand CUDA, one kernel per op | 5 | 0.0174 | 0.0169-0.0181 | 30.2 | 33.7 | 2.22x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0180 | 0.0175-0.0188 | 29.2 | 32.6 | 2.29x |
| PyTorch eager | 5 | 0.0225 | 0.0219-0.0242 | 23.3 | 26.0 | 2.87x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1220 | 0.1218-0.1222 | 4.3 | 4.8 | 15.56x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 799.2 | 73.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0106 | 0.0105-0.0109 | 789.6 | 72.6 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0111 | 0.0110-0.0115 | 753.3 | 69.3 | 1.06x |
| torch.compile | - | 0.0116 | 0.0114-0.0118 | 726.2 | 66.8 | 1.10x |
| cuTile (tile=2048) | 2 | 0.0145 | 0.0141-0.0146 | 579.3 | 53.3 | 1.38x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0272 | 0.0267-0.0278 | 308.8 | 28.4 | 2.59x |
| PyTorch eager | 5 | 0.0288 | 0.0280-0.0303 | 291.3 | 26.8 | 2.74x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0343-0.0355 | 241.4 | 22.2 | 3.31x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8469 | 1.8467-1.8471 | 4.5 | 0.4 | 175.96x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0499 | 0.0496-0.0508 | 2688.7 | 92.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0500 | 0.0499-0.0503 | 2681.8 | 92.6 | 1.00x |
| torch.compile | - | 0.0511 | 0.0505-0.0517 | 2627.2 | 90.8 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0520 | 0.0515-0.0525 | 2583.5 | 89.3 | 1.04x |
| cuTile (tile=2048) | 2 | 0.0904 | 0.0900-0.0909 | 1484.2 | 51.3 | 1.81x |
| PyTorch eager | 5 | 0.2876 | 0.2862-0.2894 | 466.8 | 16.1 | 5.76x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2891 | 0.2881-0.2906 | 464.3 | 16.0 | 5.79x |
| hand CUDA, one kernel per op | 5 | 0.3156 | 0.3150-0.3164 | 425.3 | 14.7 | 6.32x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.00x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1775 | 0.1766-0.1781 | 3025.1 | 104.1 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1777 | 0.1769-0.1780 | 3021.3 | 104.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1788 | 0.1780-0.1797 | 3003.4 | 103.4 | 1.01x |
| torch.compile | - | 0.1805 | 0.1797-0.1811 | 2974.2 | 102.4 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3374 | 0.3360-0.3385 | 1591.3 | 54.8 | 1.90x |
| PyTorch eager | 5 | 1.0779 | 1.0761-1.0794 | 498.1 | 17.1 | 6.07x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1270 | 1.1224-1.1295 | 476.4 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1972 | 1.1962-1.1981 | 448.4 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0105 | 0.0102-0.0108 | 74.9 | 83.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0108 | 0.0104-0.0110 | 73.1 | 81.7 | 1.02x |
| torch.compile | - | 0.0110 | 0.0104-0.0117 | 71.4 | 79.8 | 1.05x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0113 | 0.0106-0.0120 | 69.5 | 77.7 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0120-0.0129 | 64.5 | 72.0 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.0155 | 0.0147-0.0160 | 50.9 | 56.8 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0156 | 0.0150-0.0163 | 50.5 | 56.4 | 1.48x |
| PyTorch eager | 4 | 0.0271 | 0.0267-0.0277 | 29.0 | 32.4 | 2.58x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1259 | 0.1257-0.1263 | 6.2 | 7.0 | 12.00x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0136 | 0.0129-0.0141 | 924.1 | 85.0 | 1.00x |
| hand CUDA, best fused | 2 | 0.0137 | 0.0135-0.0140 | 918.7 | 84.5 | 1.01x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0138 | 0.0132-0.0144 | 909.2 | 83.6 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0148 | 0.0145-0.0149 | 853.0 | 78.4 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0172-0.0184 | 718.9 | 66.1 | 1.29x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0189 | 0.0182-0.0196 | 666.5 | 61.3 | 1.39x |
| PyTorch eager | 4 | 0.0232 | 0.0225-0.0237 | 543.5 | 50.0 | 1.70x |
| hand CUDA, one kernel per op | 4 | 0.0245 | 0.0238-0.0251 | 514.0 | 47.3 | 1.80x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8547 | 1.8543-1.8549 | 6.8 | 0.6 | 136.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.08x the fastest external system (torch.compile).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0717 | 0.0708-0.0727 | 2806.8 | 97.0 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0735 | 0.0725-0.0745 | 2739.6 | 94.6 | 1.02x |
| hand CUDA, best fused | 2 | 0.0736 | 0.0729-0.0742 | 2736.6 | 94.5 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0736 | 0.0730-0.0742 | 2735.4 | 94.5 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0784 | 0.0779-0.0794 | 2567.9 | 88.7 | 1.09x |
| PyTorch eager | 4 | 0.0902 | 0.0894-0.0909 | 2232.6 | 77.1 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0905 | 0.0896-0.0912 | 2225.5 | 76.9 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1216 | 0.1207-0.1228 | 1655.6 | 57.2 | 1.70x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5941 | 29.5390-29.5977 | 6.8 | 0.2 | 412.59x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2686 | 0.2673-0.2698 | 2998.4 | 103.2 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2705 | 0.2693-0.2715 | 2977.0 | 102.5 | 1.01x |
| hand CUDA, best fused | 2 | 0.2750 | 0.2742-0.2758 | 2928.0 | 100.8 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2783 | 0.2770-0.2794 | 2893.9 | 99.6 | 1.04x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2821 | 0.2810-0.2831 | 2854.6 | 98.2 | 1.05x |
| PyTorch eager | 4 | 0.3122 | 0.3112-0.3129 | 2579.7 | 88.8 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3232 | 0.3223-0.3239 | 2491.7 | 85.8 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4642 | 0.4630-0.4658 | 1734.9 | 59.7 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1630 | 118.1580-118.1690 | 6.8 | 0.2 | 439.96x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.0 | 86.1 | 1.00x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 3 | 0.0113 | 0.0106-0.0120 | 69.5 | 77.7 | 1.11x |
| torch.compile | - | 0.0113 | 0.0105-0.0119 | 69.3 | 77.4 | 1.11x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0119-0.0130 | 64.7 | 72.2 | 1.19x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0135 | 0.0128-0.0141 | 58.1 | 64.9 | 1.33x |
| hand CUDA, one kernel per op | 8 | 0.0245 | 0.0238-0.0256 | 32.0 | 35.8 | 2.40x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0254 | 0.0249-0.0262 | 30.9 | 34.5 | 2.49x |
| PyTorch eager | 8 | 0.0315 | 0.0312-0.0320 | 25.0 | 27.9 | 3.08x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1277 | 0.1273-0.1284 | 6.2 | 6.9 | 12.51x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.33x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0135 | 0.0133-0.0138 | 931.8 | 85.7 | 1.00x |
| torch.compile | - | 0.0137 | 0.0130-0.0142 | 917.7 | 84.4 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0138 | 0.0132-0.0146 | 913.4 | 84.0 | 1.02x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0171-0.0185 | 718.9 | 66.1 | 1.30x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0183 | 0.0177-0.0191 | 687.4 | 63.2 | 1.36x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0374 | 0.0360-0.0387 | 336.4 | 30.9 | 2.77x |
| PyTorch eager | 8 | 0.0481 | 0.0465-0.0488 | 261.4 | 24.0 | 3.57x |
| hand CUDA, one kernel per op | 8 | 0.0487 | 0.0470-0.0497 | 258.2 | 23.7 | 3.61x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8593 | 1.8586-1.8600 | 6.8 | 0.6 | 137.68x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.36x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0719 | 0.0708-0.0729 | 2799.9 | 96.7 | 1.00x |
| hand CUDA, best fused | 2 | 0.0724 | 0.0716-0.0730 | 2780.1 | 96.0 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0731 | 0.0723-0.0739 | 2755.8 | 95.2 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1221-0.1243 | 1633.7 | 56.4 | 1.71x |
| cuTile (tile=2048) | 4 | 0.1233 | 0.1226-0.1244 | 1632.9 | 56.4 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3739 | 0.3714-0.3759 | 538.5 | 18.6 | 5.20x |
| PyTorch eager | 8 | 0.4154 | 0.4145-0.4160 | 484.7 | 16.7 | 5.78x |
| hand CUDA, one kernel per op | 8 | 0.4380 | 0.4366-0.4391 | 459.6 | 15.9 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.71x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2702 | 0.2690-0.2712 | 2980.5 | 102.6 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2702 | 0.2690-0.2716 | 2980.0 | 102.6 | 1.00x |
| hand CUDA, best fused | 2 | 0.2755 | 0.2743-0.2763 | 2923.5 | 100.6 | 1.02x |
| cuTile (tile=2048) | 4 | 0.4703 | 0.4688-0.4717 | 1712.4 | 58.9 | 1.74x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4706 | 0.4690-0.4726 | 1711.3 | 58.9 | 1.74x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4412 | 1.4357-1.4450 | 558.8 | 19.2 | 5.33x |
| PyTorch eager | 8 | 1.5590 | 1.5574-1.5607 | 516.5 | 17.8 | 5.77x |
| hand CUDA, one kernel per op | 8 | 1.6762 | 1.6745-1.6782 | 480.4 | 16.5 | 6.20x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.74x the fastest external system (torch.compile).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; a ratio inside the p10-p90 overlap is flagged `noise` but the threshold on medians decides.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0658 | hand CUDA, best fused | 0.0658 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, no fusion, v2 backend | 0.4634 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0658 | CUDA Hammer, fusion + Chapter 18 backend | 0.0873 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0658 | Triton (best of its configs) | 0.0652 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0658 | torch.compile | 0.0652 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0658 | cuTile | 0.0654 | 1.00x | PASS |
| C1 | sumchain | 16777216 | no | 0.0500 | hand CUDA, best fused | 0.0499 | 1.00x | PASS |
| C2 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, no fusion, v2 backend | 0.2891 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0500 | Triton (best of its configs) | 0.0520 | 0.96x | PASS |
| C5 | sumchain | 16777216 | no | 0.0500 | torch.compile | 0.0511 | 0.98x | PASS |
| C6 | sumchain | 16777216 | no | 0.0500 | cuTile | 0.0904 | 0.55x | PASS |
| C1 | meancenter | 16777216 | no | 0.0736 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0736 | CUDA Hammer, no fusion, v2 backend | 0.0784 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0736 | CUDA Hammer, fusion + Chapter 18 backend | 29.5941 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0736 | Triton (best of its configs) | 0.0735 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0736 | torch.compile | 0.0717 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0736 | cuTile | 0.1216 | 0.61x | PASS |
| C1 | diamond | 16777216 | no | 0.1232 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, no fusion, v2 backend | 0.3739 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1232 | Triton (best of its configs) | 0.0731 | 1.69x | FAIL |
| C5 | diamond | 16777216 | no | 0.1232 | torch.compile | 0.0719 | 1.71x | FAIL |
| C6 | diamond | 16777216 | no | 0.1232 | cuTile | 0.1233 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8115 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3359 | 0.80x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | 0.2622 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | 0.2584 | 1.04x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | 0.2625 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1788 | hand CUDA, best fused | 0.1775 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, no fusion, v2 backend | 1.1270 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1788 | Triton (best of its configs) | 0.1777 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1788 | torch.compile | 0.1805 | 0.99x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1788 | cuTile | 0.3374 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2783 | hand CUDA, best fused | 0.2750 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2783 | CUDA Hammer, no fusion, v2 backend | 0.2821 | 0.99x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2783 | CUDA Hammer, fusion + Chapter 18 backend | 118.1630 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2783 | Triton (best of its configs) | 0.2705 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2783 | torch.compile | 0.2686 | 1.04x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2783 | cuTile | 0.4642 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4706 | hand CUDA, best fused | 0.2755 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4706 | CUDA Hammer, no fusion, v2 backend | 1.4412 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4706 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4706 | Triton (best of its configs) | 0.2702 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4706 | torch.compile | 0.2702 | 1.74x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4706 | cuTile | 0.4703 | 1.00x | PASS |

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
| meancenter | 65536 | 0.1 |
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
| cublaslt_tf32(fused) | tf32 | 0.0187 | 115110 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0237 | 90688 | - | 78.8 |
| cutlass_tf32(fused) | tf32 | 0.0350 | 61287 | - | 53.2 |
| cublaslt_fp32(fused) | fp32 | 0.0634 | 33876 | 100.0 | 29.4 |
| cublas_sgemm+epilogue | fp32 | 0.0679 | 31625 | 93.4 | 27.5 |
| cutlass_simt_fp32(fused) | fp32 | 0.1146 | 18746 | 55.3 | 16.3 |
| hammer_t128x64 | fp32 | 0.2384 | 9009 | 26.6 | 7.8 |
| hammer_t64x64 | fp32 | 0.2405 | 8928 | 26.4 | 7.8 |
| hammer_t128x128 | fp32 | 0.2786 | 7707 | 22.8 | 6.7 |

Verdict (mechanical): best Hammer configuration (hammer_t128x64) reaches 26.6% of the best correct FP32 system and 7.8% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0518 | 331811 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0612 | 280790 | - | 84.6 |
| cutlass_tf32(fused) | tf32 | 0.0909 | 189039 | - | 57.0 |
| cublaslt_fp32(fused) | fp32 | 0.3478 | 49399 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3542 | 48507 | 98.2 | 14.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4246 | 40460 | 81.9 | 12.2 |
| hammer_t128x128 | fp32 | 0.6956 | 24700 | 50.0 | 7.4 |
| hammer_t128x64 | fp32 | 1.0356 | 16588 | 33.6 | 5.0 |
| hammer_t64x64 | fp32 | 1.0458 | 16428 | 33.3 | 5.0 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 50.0% of the best correct FP32 system and 7.4% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3496 | 393096 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3998 | 343790 | - | 87.5 |
| cutlass_tf32(fused) | tf32 | 0.6589 | 208595 | - | 53.1 |
| cublaslt_fp32(fused) | fp32 | 2.6196 | 52466 | 100.0 | 13.3 |
| cublas_sgemm+epilogue | fp32 | 2.6944 | 51010 | 97.2 | 13.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.4004 | 40418 | 77.0 | 10.3 |
| hammer_t128x128 | fp32 | 5.4678 | 25136 | 47.9 | 6.4 |
| hammer_t128x64 | fp32 | 7.8734 | 17456 | 33.3 | 4.4 |
| hammer_t64x64 | fp32 | 8.1309 | 16903 | 32.2 | 4.3 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 47.9% of the best correct FP32 system and 6.4% of the best correct system overall.


