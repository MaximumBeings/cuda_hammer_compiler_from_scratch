### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 591294, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 91 GB/s, n=1048576: 1083 GB/s, n=16777216: 2893 GB/s, n=67108864: 2907 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0058 | 0.0056-0.0059 | 136.5 | 150.8 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0058 | 0.0056-0.0059 | 136.5 | 150.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 146.8 | 1.03x |
| hand CUDA, best fused | 1 | 0.0059 | 0.0059-0.0061 | 132.8 | 146.8 | 1.03x |
| cuTile (tile=2048) | 1 | 0.0060 | 0.0060-0.0062 | 130.0 | 143.7 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0061 | 0.0060-0.0062 | 128.0 | 141.4 | 1.07x |
| hand CUDA, one kernel per op | 8 | 0.0223 | 0.0219-0.0226 | 35.3 | 39.0 | 3.87x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0233 | 0.0228-0.0237 | 33.8 | 37.3 | 4.04x |
| PyTorch eager | 8 | 0.0244 | 0.0237-0.0249 | 32.3 | 35.7 | 4.23x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0090 | 0.0089-0.0092 | 1399.3 | 129.2 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0090 | 0.0089-0.0092 | 1399.3 | 129.2 | 1.00x |
| hand CUDA, best fused | 1 | 0.0090 | 0.0089-0.0092 | 1394.4 | 128.7 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0091 | 0.0089-0.0092 | 1389.5 | 128.3 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0090-0.0093 | 1379.7 | 127.4 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0104 | 0.0102-0.0106 | 1213.6 | 112.0 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0377 | 0.0368-0.0384 | 333.5 | 30.8 | 4.20x |
| PyTorch eager | 8 | 0.0403 | 0.0396-0.0410 | 312.2 | 28.8 | 4.48x |
| hand CUDA, one kernel per op | 8 | 0.0436 | 0.0429-0.0443 | 288.3 | 26.6 | 4.85x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0652 | 0.0644-0.0656 | 3090.1 | 106.8 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0652 | 0.0644-0.0658 | 3087.1 | 106.7 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0654 | 0.0647-0.0658 | 3080.3 | 106.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0657 | 0.0650-0.0662 | 3066.0 | 106.0 | 1.01x |
| hand CUDA, best fused | 1 | 0.0658 | 0.0650-0.0662 | 3061.5 | 105.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0877 | 0.0872-0.0881 | 2294.5 | 79.3 | 1.35x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4640 | 0.4614-0.4660 | 433.9 | 15.0 | 7.12x |
| PyTorch eager | 8 | 0.4688 | 0.4675-0.4700 | 429.4 | 14.8 | 7.20x |
| hand CUDA, one kernel per op | 8 | 0.5231 | 0.5220-0.5242 | 384.9 | 13.3 | 8.03x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2582 | 0.2576-0.2591 | 3118.6 | 107.3 | 1.00x |
| cuTile (tile=2048) | 1 | 0.2624 | 0.2617-0.2633 | 3069.4 | 105.6 | 1.02x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2624 | 0.2611-0.2634 | 3068.4 | 105.5 | 1.02x |
| hand CUDA, best fused | 1 | 0.2696 | 0.2688-0.2703 | 2986.7 | 102.7 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2700 | 0.2690-0.2713 | 2982.8 | 102.6 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3367 | 0.3362-0.3376 | 2391.5 | 82.3 | 1.30x |
| PyTorch eager | 8 | 1.8001 | 1.7988-1.8016 | 447.4 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8122 | 1.8072-1.8154 | 444.4 | 15.3 | 7.02x |
| hand CUDA, one kernel per op | 8 | 2.0101 | 2.0084-2.0126 | 400.6 | 13.8 | 7.78x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0077 | 0.0077-0.0080 | 67.7 | 74.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0080 | 0.0079-0.0082 | 65.5 | 72.4 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0090 | 0.0088-0.0092 | 58.1 | 64.2 | 1.17x |
| torch.compile | - | 0.0099 | 0.0095-0.0100 | 53.2 | 58.8 | 1.27x |
| cuTile (tile=2048) | 2 | 0.0099 | 0.0098-0.0101 | 53.2 | 58.8 | 1.27x |
| hand CUDA, one kernel per op | 5 | 0.0175 | 0.0172-0.0183 | 30.0 | 33.2 | 2.26x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0178 | 0.0174-0.0189 | 29.4 | 32.5 | 2.30x |
| PyTorch eager | 5 | 0.0226 | 0.0223-0.0245 | 23.2 | 25.6 | 2.92x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1221 | 0.1220-0.1222 | 4.3 | 4.7 | 15.77x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0105 | 0.0103-0.0108 | 801.7 | 74.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0107 | 0.0105-0.0110 | 787.2 | 72.7 | 1.02x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0113 | 0.0111-0.0115 | 744.7 | 68.7 | 1.08x |
| torch.compile | - | 0.0117 | 0.0115-0.0118 | 718.2 | 66.3 | 1.12x |
| cuTile (tile=2048) | 2 | 0.0144 | 0.0141-0.0146 | 583.8 | 53.9 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0273 | 0.0268-0.0280 | 307.0 | 28.3 | 2.61x |
| PyTorch eager | 5 | 0.0287 | 0.0282-0.0305 | 292.1 | 27.0 | 2.74x |
| hand CUDA, one kernel per op | 5 | 0.0350 | 0.0346-0.0356 | 239.4 | 22.1 | 3.35x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8503 | 1.8499-1.8507 | 4.5 | 0.4 | 176.83x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0497 | 0.0494-0.0504 | 2702.5 | 93.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0500 | 0.0499-0.0503 | 2681.8 | 92.7 | 1.01x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0509 | 0.0505-0.0517 | 2636.3 | 91.1 | 1.03x |
| torch.compile | - | 0.0518 | 0.0515-0.0527 | 2589.1 | 89.5 | 1.04x |
| cuTile (tile=2048) | 2 | 0.0925 | 0.0919-0.0934 | 1450.3 | 50.1 | 1.86x |
| PyTorch eager | 5 | 0.2879 | 0.2868-0.2893 | 466.2 | 16.1 | 5.80x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2899 | 0.2884-0.2913 | 463.1 | 16.0 | 5.84x |
| hand CUDA, one kernel per op | 5 | 0.3159 | 0.3152-0.3168 | 424.9 | 14.7 | 6.36x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1775 | 0.1766-0.1782 | 3024.0 | 104.0 | 1.00x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.1781 | 0.1773-0.1789 | 3014.2 | 103.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1794 | 0.1786-0.1801 | 2992.7 | 102.9 | 1.01x |
| torch.compile | - | 0.1811 | 0.1803-0.1816 | 2964.2 | 102.0 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3379 | 0.3369-0.3397 | 1588.8 | 54.6 | 1.90x |
| PyTorch eager | 5 | 1.0779 | 1.0764-1.0804 | 498.1 | 17.1 | 6.07x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1261 | 1.1226-1.1285 | 476.7 | 16.4 | 6.34x |
| hand CUDA, one kernel per op | 5 | 1.1985 | 1.1973-1.1996 | 447.9 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0105 | 0.0103-0.0108 | 75.2 | 83.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0106 | 0.0106-0.0109 | 74.2 | 82.0 | 1.01x |
| torch.compile | - | 0.0109 | 0.0105-0.0119 | 71.9 | 79.4 | 1.05x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 3 | 0.0114 | 0.0107-0.0120 | 69.1 | 76.4 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0118-0.0131 | 64.5 | 71.3 | 1.17x |
| hand CUDA, one kernel per op | 4 | 0.0154 | 0.0147-0.0162 | 51.1 | 56.4 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0160 | 0.0152-0.0164 | 49.3 | 54.4 | 1.53x |
| PyTorch eager | 4 | 0.0273 | 0.0268-0.0279 | 28.8 | 31.9 | 2.61x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1262 | 0.1260-0.1265 | 6.2 | 6.9 | 12.06x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0137 | 0.0129-0.0142 | 919.8 | 84.9 | 1.00x |
| hand CUDA, best fused | 2 | 0.0137 | 0.0135-0.0140 | 916.6 | 84.6 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0138 | 0.0132-0.0146 | 912.3 | 84.2 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0147 | 0.0145-0.0150 | 854.8 | 78.9 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0171-0.0183 | 718.9 | 66.4 | 1.28x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0188 | 0.0184-0.0195 | 667.6 | 61.6 | 1.38x |
| PyTorch eager | 4 | 0.0231 | 0.0225-0.0238 | 543.9 | 50.2 | 1.69x |
| hand CUDA, one kernel per op | 4 | 0.0247 | 0.0238-0.0253 | 509.3 | 47.0 | 1.81x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8583 | 1.8578-1.8587 | 6.8 | 0.6 | 135.84x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.08x the fastest external system (torch.compile).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0716 | 0.0708-0.0724 | 2809.9 | 97.1 | 1.00x |
| hand CUDA, best fused | 2 | 0.0736 | 0.0730-0.0742 | 2735.4 | 94.6 | 1.03x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0736 | 0.0727-0.0747 | 2733.6 | 94.5 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0737 | 0.0731-0.0744 | 2730.7 | 94.4 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0788 | 0.0777-0.0796 | 2554.4 | 88.3 | 1.10x |
| PyTorch eager | 4 | 0.0901 | 0.0893-0.0909 | 2233.8 | 77.2 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0907 | 0.0899-0.0914 | 2220.0 | 76.7 | 1.27x |
| cuTile (tile=2048) | 4 | 0.1226 | 0.1218-0.1236 | 1641.8 | 56.8 | 1.71x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5973 | 29.5946-29.5997 | 6.8 | 0.2 | 413.09x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2694 | 0.2680-0.2704 | 2989.0 | 102.8 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2707 | 0.2691-0.2717 | 2975.4 | 102.3 | 1.00x |
| hand CUDA, best fused | 2 | 0.2751 | 0.2742-0.2758 | 2927.6 | 100.7 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2781 | 0.2771-0.2794 | 2895.3 | 99.6 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2828 | 0.2813-0.2842 | 2847.8 | 98.0 | 1.05x |
| PyTorch eager | 4 | 0.3127 | 0.3116-0.3135 | 2575.7 | 88.6 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3237 | 0.3228-0.3245 | 2487.7 | 85.6 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4657 | 0.4638-0.4672 | 1729.2 | 59.5 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1630 | 118.1590-118.3860 | 6.8 | 0.2 | 438.58x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0100-0.0104 | 77.3 | 85.4 | 1.00x |
| torch.compile | - | 0.0111 | 0.0104-0.0118 | 70.9 | 78.4 | 1.09x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0112 | 0.0106-0.0120 | 70.1 | 77.5 | 1.10x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0119-0.0131 | 64.4 | 71.2 | 1.20x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0134 | 0.0127-0.0140 | 58.8 | 65.0 | 1.31x |
| hand CUDA, one kernel per op | 8 | 0.0247 | 0.0243-0.0256 | 31.8 | 35.1 | 2.43x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0256 | 0.0248-0.0265 | 30.7 | 33.9 | 2.52x |
| PyTorch eager | 8 | 0.0323 | 0.0315-0.0331 | 24.3 | 26.9 | 3.18x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1280 | 0.1276-0.1286 | 6.1 | 6.8 | 12.58x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.31x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0136 | 0.0133-0.0139 | 925.2 | 85.4 | 1.00x |
| torch.compile | - | 0.0137 | 0.0129-0.0142 | 918.7 | 84.8 | 1.01x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0149 | 0.0141-0.0155 | 845.6 | 78.1 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0172-0.0183 | 717.5 | 66.2 | 1.29x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0186 | 0.0178-0.0191 | 676.8 | 62.5 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0381 | 0.0361-0.0391 | 329.9 | 30.5 | 2.80x |
| hand CUDA, one kernel per op | 8 | 0.0483 | 0.0474-0.0500 | 260.4 | 24.0 | 3.55x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8631 | 1.8622-1.8637 | 6.8 | 0.6 | 136.99x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 6 among correct external systems plus itself; its time is 1.37x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0725 | 0.0718-0.0731 | 2777.7 | 96.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0832 | 0.0818-0.0841 | 2420.7 | 83.7 | 1.15x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1233 | 0.1222-0.1240 | 1633.3 | 56.5 | 1.70x |
| cuTile (tile=2048) | 4 | 0.1234 | 0.1227-0.1245 | 1631.0 | 56.4 | 1.70x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3742 | 0.3717-0.3765 | 538.0 | 18.6 | 5.16x |
| hand CUDA, one kernel per op | 8 | 0.4393 | 0.4379-0.4405 | 458.3 | 15.8 | 6.06x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 5 among correct external systems plus itself; its time is 1.70x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.2754 | 0.2743-0.2762 | 2924.6 | 100.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4709 | 0.4692-0.4726 | 1710.2 | 58.8 | 1.71x |
| cuTile (tile=2048) | 4 | 0.4718 | 0.4705-0.4734 | 1707.0 | 58.7 | 1.71x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4379 | 1.4333-1.4411 | 560.1 | 19.3 | 5.22x |
| hand CUDA, one kernel per op | 8 | 1.6795 | 1.6774-1.6819 | 479.5 | 16.5 | 6.10x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 4 among correct external systems plus itself; its time is 1.71x the fastest external system (hand CUDA, best fused).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; a ratio inside the p10-p90 overlap is flagged `noise` but the threshold on medians decides.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0657 | hand CUDA, best fused | 0.0658 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0657 | CUDA Hammer, no fusion, v2 backend | 0.4640 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0657 | CUDA Hammer, fusion + Chapter 18 backend | 0.0877 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0657 | Triton (best of its configs) | 0.0652 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0657 | torch.compile | 0.0652 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0657 | cuTile | 0.0654 | 1.00x | PASS |
| C1 | sumchain | 16777216 | no | 0.0500 | hand CUDA, best fused | 0.0497 | 1.01x | PASS |
| C2 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, no fusion, v2 backend | 0.2899 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0500 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0500 | Triton (best of its configs) | 0.0509 | 0.98x | PASS |
| C5 | sumchain | 16777216 | no | 0.0500 | torch.compile | 0.0518 | 0.97x | PASS |
| C6 | sumchain | 16777216 | no | 0.0500 | cuTile | 0.0925 | 0.54x | PASS |
| C1 | meancenter | 16777216 | no | 0.0737 | hand CUDA, best fused | 0.0736 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, no fusion, v2 backend | 0.0788 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, fusion + Chapter 18 backend | 29.5973 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0737 | Triton (best of its configs) | 0.0736 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0737 | torch.compile | 0.0716 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0737 | cuTile | 0.1226 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1233 | hand CUDA, best fused | 0.0725 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1233 | CUDA Hammer, no fusion, v2 backend | 0.3742 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1233 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1233 | Triton (best of its configs) | 0.0832 | 1.48x | FAIL |
| C5 | diamond | 16777216 | no | 0.1233 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: output differs from float64 reference) |
| C6 | diamond | 16777216 | no | 0.1233 | cuTile | 0.1234 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2700 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2700 | CUDA Hammer, no fusion, v2 backend | 1.8122 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2700 | CUDA Hammer, fusion + Chapter 18 backend | 0.3367 | 0.80x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2700 | Triton (best of its configs) | 0.2624 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2700 | torch.compile | 0.2582 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2700 | cuTile | 0.2624 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1794 | hand CUDA, best fused | 0.1775 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1794 | CUDA Hammer, no fusion, v2 backend | 1.1261 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1794 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1794 | Triton (best of its configs) | 0.1781 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1794 | torch.compile | 0.1811 | 0.99x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1794 | cuTile | 0.3379 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2781 | hand CUDA, best fused | 0.2751 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2781 | CUDA Hammer, no fusion, v2 backend | 0.2828 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2781 | CUDA Hammer, fusion + Chapter 18 backend | 118.1630 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2781 | Triton (best of its configs) | 0.2707 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2781 | torch.compile | 0.2694 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2781 | cuTile | 0.4657 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4709 | hand CUDA, best fused | 0.2754 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4709 | CUDA Hammer, no fusion, v2 backend | 1.4379 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4709 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4709 | Triton (best of its configs) | - | - | UNDECIDED (no correct Triton (best of its configs) row: output differs from float64 reference) |
| C5 | diamond | 67108864 | yes | 0.4709 | torch.compile | - | - | UNDECIDED (no correct torch.compile row: output differs from float64 reference) |
| C6 | diamond | 67108864 | yes | 0.4709 | cuTile | 0.4718 | 1.00x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C1 | parity with hand-written fused CUDA | FAIL (1 of 4 required rows failed) |
| C2 | fusion pays (fused faster than unfused, same backend) | PASS (3 of 3 required rows) |
| C3 | the new backend pays (v2 faster than Chapter 18's, both fused) | PASS on 2 of 4 required rows; on 2 the Chapter 18 plan itself failed correctness (a v2 win by default, reported as such) |
| C4 | parity with Triton (best of its configurations) | UNDECIDED (1 of 4 required rows have no comparison) |
| C5 | parity with torch.compile | UNDECIDED (1 of 4 required rows have no comparison) |
| C6 | parity with cuTile | PASS (4 of 4 required rows) |

### torch.compile first-call (compile) time, excluded from the timings above

| workload | n | compile s |
|---|---:|---:|
| chain8 | 65536 | 0.4 |
| sumchain | 65536 | 0.3 |
| meancenter | 65536 | 0.4 |
| diamond | 65536 | 0.4 |
| chain8 | 1048576 | 0.4 |
| sumchain | 1048576 | 0.4 |
| meancenter | 1048576 | 0.4 |
| diamond | 1048576 | 0.4 |
| chain8 | 16777216 | 0.6 |
| sumchain | 16777216 | 0.5 |
| meancenter | 16777216 | 0.4 |
| diamond | 16777216 | 0.4 |
| chain8 | 67108864 | 0.5 |
| sumchain | 67108864 | 0.4 |
| meancenter | 67108864 | 0.3 |
| diamond | 67108864 | 0.4 |

### Systems that failed correctness or did not run

| workload | n | system | note |
|---|---:|---|---|
| sumchain | 16777216 | sumchain_fused_v1_n16777216 | output differs from host reference |
| diamond | 16777216 | diamond_fused_v1_n16777216 | output differs from host reference |
| sumchain | 67108864 | sumchain_fused_v1_n67108864 | output differs from host reference |
| diamond | 67108864 | diamond_fused_v1_n67108864 | output differs from host reference |
| diamond | 1048576 | torch_eager | output differs from float64 reference |
| diamond | 1048576 | triton[BLOCK=2048,warps=4] | output differs from float64 reference |
| diamond | 1048576 | triton[BLOCK=4096,warps=8] | output differs from float64 reference |
| diamond | 1048576 | triton[BLOCK=8192,warps=8] | output differs from float64 reference |
| diamond | 16777216 | torch_eager | output differs from float64 reference |
| diamond | 16777216 | torch_compile | output differs from float64 reference |
| diamond | 16777216 | triton[BLOCK=2048,warps=4] | output differs from float64 reference |
| diamond | 16777216 | triton[BLOCK=4096,warps=8] | output differs from float64 reference |
| diamond | 16777216 | triton[BLOCK=8192,warps=8] | output differs from float64 reference |
| diamond | 67108864 | torch_eager | output differs from float64 reference |
| diamond | 67108864 | torch_compile | output differs from float64 reference |
| diamond | 67108864 | triton[BLOCK=1024,warps=4] | output differs from float64 reference |
| diamond | 67108864 | triton[BLOCK=2048,warps=4] | output differs from float64 reference |
| diamond | 67108864 | triton[BLOCK=4096,warps=8] | output differs from float64 reference |
| diamond | 67108864 | triton[BLOCK=8192,warps=8] | output differs from float64 reference |

### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0187 | 114716 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0236 | 91057 | - | 79.4 |
| cutlass_tf32(fused) | tf32 | 0.0350 | 61287 | - | 53.4 |
| cublaslt_fp32(fused) | fp32 | 0.0639 | 33605 | 100.0 | 29.3 |
| cublas_sgemm+epilogue | fp32 | 0.0682 | 31477 | 93.7 | 27.4 |
| cutlass_simt_fp32(fused) | fp32 | 0.1152 | 18641 | 55.5 | 16.3 |
| hammer_t128x64 | fp32 | 0.2395 | 8967 | 26.7 | 7.8 |
| hammer_t64x64 | fp32 | 0.2400 | 8949 | 26.6 | 7.8 |
| hammer_t128x128 | fp32 | 0.2802 | 7663 | 22.8 | 6.7 |

Verdict (mechanical): best Hammer configuration (hammer_t128x64) reaches 26.7% of the best correct FP32 system and 7.8% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0525 | 327161 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0617 | 278460 | - | 85.1 |
| cutlass_tf32(fused) | tf32 | 0.0915 | 187717 | - | 57.4 |
| cublaslt_fp32(fused) | fp32 | 0.3514 | 48895 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3594 | 47803 | 97.8 | 14.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4275 | 40188 | 82.2 | 12.3 |
| hammer_t128x128 | fp32 | 0.6973 | 24636 | 50.4 | 7.5 |
| hammer_t128x64 | fp32 | 1.0399 | 16521 | 33.8 | 5.0 |
| hammer_t64x64 | fp32 | 1.0464 | 16418 | 33.6 | 5.0 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 50.4% of the best correct FP32 system and 7.5% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3512 | 391377 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.4025 | 341439 | - | 87.2 |
| cutlass_tf32(fused) | tf32 | 0.6582 | 208818 | - | 53.4 |
| cublaslt_fp32(fused) | fp32 | 2.6367 | 52125 | 100.0 | 13.3 |
| cublas_sgemm+epilogue | fp32 | 2.7140 | 50642 | 97.2 | 12.9 |
| cutlass_simt_fp32(fused) | fp32 | 3.4049 | 40365 | 77.4 | 10.3 |
| hammer_t128x128 | fp32 | 5.5059 | 24962 | 47.9 | 6.4 |
| hammer_t128x64 | fp32 | 7.9881 | 17205 | 33.0 | 4.4 |
| hammer_t64x64 | fp32 | 8.1672 | 16828 | 32.3 | 4.3 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 47.9% of the best correct FP32 system and 6.4% of the best correct system overall.


