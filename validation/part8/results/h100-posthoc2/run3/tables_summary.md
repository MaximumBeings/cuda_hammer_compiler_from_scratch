### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 592572, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 93 GB/s, n=1048576: 1116 GB/s, n=16777216: 2891 GB/s, n=67108864: 2914 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0055 | 0.0054-0.0057 | 142.9 | 154.4 | 1.00x |
| torch.compile | - | 0.0056 | 0.0055-0.0057 | 141.6 | 153.0 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0058 | 0.0056-0.0059 | 136.5 | 147.5 | 1.05x |
| hand CUDA, best fused | 1 | 0.0058 | 0.0056-0.0059 | 135.8 | 146.7 | 1.05x |
| cuTile (tile=2048) | 1 | 0.0059 | 0.0058-0.0061 | 133.6 | 144.3 | 1.07x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 143.5 | 1.08x |
| PyTorch eager | 8 | 0.0230 | 0.0227-0.0233 | 34.2 | 36.9 | 4.18x |
| hand CUDA, one kernel per op | 8 | 0.0235 | 0.0225-0.0242 | 33.5 | 36.2 | 4.27x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0249 | 0.0241-0.0256 | 31.6 | 34.1 | 4.52x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0088 | 0.0086-0.0090 | 1435.1 | 128.6 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0088 | 0.0086-0.0089 | 1435.1 | 128.6 | 1.00x |
| hand CUDA, best fused | 1 | 0.0089 | 0.0088-0.0091 | 1414.5 | 126.8 | 1.01x |
| cuTile (tile=2048) | 1 | 0.0089 | 0.0087-0.0092 | 1409.4 | 126.3 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0090 | 0.0088-0.0093 | 1404.3 | 125.9 | 1.02x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0102 | 0.0100-0.0104 | 1236.5 | 110.8 | 1.16x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0371 | 0.0365-0.0377 | 339.0 | 30.4 | 4.23x |
| PyTorch eager | 8 | 0.0389 | 0.0382-0.0395 | 323.4 | 29.0 | 4.44x |
| hand CUDA, one kernel per op | 8 | 0.0423 | 0.0417-0.0429 | 297.7 | 26.7 | 4.82x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0649 | 0.0643-0.0655 | 3100.0 | 107.2 | 1.00x |
| torch.compile | - | 0.0651 | 0.0644-0.0655 | 3093.1 | 107.0 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0652 | 0.0645-0.0657 | 3087.1 | 106.8 | 1.00x |
| hand CUDA, best fused | 1 | 0.0658 | 0.0652-0.0664 | 3060.1 | 105.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0659 | 0.0651-0.0664 | 3057.1 | 105.8 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0873 | 0.0868-0.0876 | 2305.4 | 79.8 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4640 | 0.4622-0.4652 | 433.9 | 15.0 | 7.14x |
| PyTorch eager | 8 | 0.4678 | 0.4665-0.4687 | 430.4 | 14.9 | 7.20x |
| hand CUDA, one kernel per op | 8 | 0.5214 | 0.5204-0.5224 | 386.1 | 13.4 | 8.03x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2582 | 0.2575-0.2591 | 3119.0 | 107.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2621 | 0.2613-0.2631 | 3072.4 | 105.4 | 1.02x |
| cuTile (tile=2048) | 1 | 0.2625 | 0.2615-0.2635 | 3067.5 | 105.3 | 1.02x |
| hand CUDA, best fused | 1 | 0.2700 | 0.2691-0.2708 | 2982.8 | 102.4 | 1.05x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2708 | 0.2697-0.2719 | 2974.0 | 102.1 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3356 | 0.3350-0.3362 | 2399.5 | 82.4 | 1.30x |
| PyTorch eager | 8 | 1.7987 | 1.7969-1.8002 | 447.7 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8115 | 1.8088-1.8138 | 444.6 | 15.3 | 7.02x |
| hand CUDA, one kernel per op | 8 | 2.0073 | 2.0056-2.0093 | 401.2 | 13.8 | 7.77x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0076 | 0.0074-0.0078 | 69.1 | 74.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0078 | 0.0077-0.0079 | 67.4 | 72.8 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0087 | 0.0084-0.0089 | 60.2 | 65.1 | 1.15x |
| torch.compile | - | 0.0096 | 0.0095-0.0098 | 54.5 | 58.9 | 1.27x |
| cuTile (tile=2048) | 2 | 0.0097 | 0.0094-0.0098 | 54.1 | 58.4 | 1.28x |
| hand CUDA, one kernel per op | 5 | 0.0173 | 0.0166-0.0179 | 30.3 | 32.8 | 2.28x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0178 | 0.0173-0.0189 | 29.5 | 31.8 | 2.35x |
| PyTorch eager | 5 | 0.0216 | 0.0213-0.0225 | 24.3 | 26.2 | 2.85x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1217 | 0.1215-0.1219 | 4.3 | 4.7 | 16.05x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0103 | 0.0101-0.0105 | 816.6 | 73.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0104 | 0.0102-0.0106 | 806.6 | 72.3 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0109 | 0.0108-0.0113 | 768.8 | 68.9 | 1.06x |
| torch.compile | - | 0.0112 | 0.0111-0.0115 | 746.8 | 67.0 | 1.09x |
| cuTile (tile=2048) | 2 | 0.0140 | 0.0137-0.0141 | 601.2 | 53.9 | 1.36x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0271 | 0.0265-0.0279 | 309.9 | 27.8 | 2.64x |
| PyTorch eager | 5 | 0.0284 | 0.0278-0.0300 | 295.4 | 26.5 | 2.76x |
| hand CUDA, one kernel per op | 5 | 0.0343 | 0.0337-0.0349 | 244.5 | 21.9 | 3.34x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8464 | 1.8462-1.8466 | 4.5 | 0.4 | 179.75x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0499 | 0.0497-0.0503 | 2690.4 | 93.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0508 | 0.0505-0.0515 | 2639.6 | 91.3 | 1.02x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.0513 | 0.0509-0.0520 | 2616.5 | 90.5 | 1.03x |
| torch.compile | - | 0.0523 | 0.0520-0.0531 | 2566.1 | 88.8 | 1.05x |
| cuTile (tile=2048) | 2 | 0.0905 | 0.0899-0.0911 | 1482.6 | 51.3 | 1.81x |
| PyTorch eager | 5 | 0.2866 | 0.2853-0.2882 | 468.3 | 16.2 | 5.74x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2906 | 0.2895-0.2917 | 461.8 | 16.0 | 5.83x |
| hand CUDA, one kernel per op | 5 | 0.3150 | 0.3142-0.3157 | 426.1 | 14.7 | 6.31x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1773 | 0.1767-0.1777 | 3027.6 | 103.9 | 1.00x |
| hand CUDA, best fused | 1 | 0.1810 | 0.1803-0.1814 | 2966.8 | 101.8 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1833 | 0.1827-0.1839 | 2929.5 | 100.5 | 1.03x |
| torch.compile | - | 0.1834 | 0.1828-0.1841 | 2926.9 | 100.5 | 1.03x |
| cuTile (tile=2048) | 2 | 0.3382 | 0.3372-0.3395 | 1587.4 | 54.5 | 1.91x |
| PyTorch eager | 5 | 1.0783 | 1.0768-1.0809 | 497.9 | 17.1 | 6.08x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1294 | 1.1277-1.1308 | 475.4 | 16.3 | 6.37x |
| hand CUDA, one kernel per op | 5 | 1.1975 | 1.1964-1.1985 | 448.3 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0103 | 0.0100-0.0106 | 76.1 | 82.2 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0105 | 0.0102-0.0108 | 74.7 | 80.7 | 1.02x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0108 | 0.0101-0.0113 | 73.1 | 79.0 | 1.04x |
| torch.compile | - | 0.0108 | 0.0102-0.0114 | 72.5 | 78.3 | 1.05x |
| cuTile (tile=2048) | 4 | 0.0118 | 0.0116-0.0127 | 66.6 | 72.0 | 1.14x |
| hand CUDA, one kernel per op | 4 | 0.0151 | 0.0142-0.0158 | 52.0 | 56.1 | 1.46x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0156 | 0.0147-0.0164 | 50.3 | 54.3 | 1.51x |
| PyTorch eager | 4 | 0.0265 | 0.0262-0.0268 | 29.7 | 32.1 | 2.56x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1259 | 0.1258-0.1261 | 6.2 | 6.7 | 12.18x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0132 | 0.0126-0.0138 | 955.6 | 85.7 | 1.00x |
| torch.compile | - | 0.0132 | 0.0125-0.0138 | 954.4 | 85.6 | 1.00x |
| hand CUDA, best fused | 2 | 0.0134 | 0.0131-0.0138 | 940.7 | 84.3 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0135 | 0.0133-0.0138 | 934.0 | 83.7 | 1.02x |
| cuTile (tile=2048) | 4 | 0.0169 | 0.0167-0.0177 | 744.7 | 66.8 | 1.28x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0185 | 0.0178-0.0191 | 680.3 | 61.0 | 1.40x |
| PyTorch eager | 4 | 0.0224 | 0.0217-0.0231 | 560.9 | 50.3 | 1.70x |
| hand CUDA, one kernel per op | 4 | 0.0244 | 0.0238-0.0252 | 516.0 | 46.3 | 1.85x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8550 | 1.8549-1.8552 | 6.8 | 0.6 | 140.87x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0716 | 0.0707-0.0725 | 2811.8 | 97.3 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0732 | 0.0723-0.0740 | 2751.6 | 95.2 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0737 | 0.0728-0.0743 | 2733.0 | 94.5 | 1.03x |
| hand CUDA, best fused | 2 | 0.0737 | 0.0729-0.0741 | 2733.0 | 94.5 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0791 | 0.0778-0.0801 | 2545.1 | 88.0 | 1.10x |
| PyTorch eager | 4 | 0.0899 | 0.0893-0.0907 | 2239.4 | 77.5 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0903 | 0.0894-0.0911 | 2228.6 | 77.1 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1219 | 0.1209-0.1227 | 1651.1 | 57.1 | 1.70x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5359 | 29.5355-29.5365 | 6.8 | 0.2 | 412.51x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2697 | 0.2684-0.2708 | 2986.0 | 102.5 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2699 | 0.2686-0.2712 | 2983.7 | 102.4 | 1.00x |
| hand CUDA, best fused | 2 | 0.2761 | 0.2751-0.2770 | 2916.4 | 100.1 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2790 | 0.2778-0.2800 | 2886.0 | 99.0 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2837 | 0.2826-0.2849 | 2838.8 | 97.4 | 1.05x |
| PyTorch eager | 4 | 0.3132 | 0.3123-0.3142 | 2571.4 | 88.2 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3235 | 0.3225-0.3242 | 2489.7 | 85.4 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4647 | 0.4634-0.4660 | 1732.8 | 59.5 | 1.72x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1520 | 118.1480-118.1560 | 6.8 | 0.2 | 438.09x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0100 | 0.0096-0.0103 | 78.5 | 84.8 | 1.00x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0100 | 0.0096-0.0103 | 78.5 | 84.8 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0104 | 0.0100-0.0106 | 75.9 | 81.9 | 1.04x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0107 | 0.0101-0.0113 | 73.3 | 79.1 | 1.07x |
| torch.compile | - | 0.0108 | 0.0102-0.0115 | 72.6 | 78.4 | 1.08x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0110 | 0.0108-0.0114 | 71.2 | 77.0 | 1.10x |
| cuTile (tile=2048) | 4 | 0.0117 | 0.0115-0.0125 | 67.1 | 72.5 | 1.17x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0132 | 0.0125-0.0138 | 59.7 | 64.4 | 1.32x |
| hand CUDA, one kernel per op | 8 | 0.0245 | 0.0237-0.0251 | 32.0 | 34.6 | 2.45x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0258 | 0.0251-0.0267 | 30.5 | 33.0 | 2.57x |
| PyTorch eager | 8 | 0.0306 | 0.0303-0.0310 | 25.7 | 27.8 | 3.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1275 | 0.1269-0.1281 | 6.2 | 6.7 | 12.73x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.32x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=2048,warps=4) | 3 | 0.0133 | 0.0127-0.0140 | 948.7 | 85.0 | 1.00x |
| hand CUDA, best fused | 2 | 0.0133 | 0.0131-0.0136 | 943.0 | 84.5 | 1.01x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0135 | 0.0133-0.0139 | 934.0 | 83.7 | 1.02x |
| torch.compile | - | 0.0136 | 0.0130-0.0142 | 926.3 | 83.0 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0136 | 0.0134-0.0140 | 925.2 | 82.9 | 1.03x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0144 | 0.0142-0.0148 | 875.8 | 78.5 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0170 | 0.0168-0.0178 | 739.1 | 66.3 | 1.28x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0182 | 0.0175-0.0188 | 691.1 | 62.0 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0367 | 0.0353-0.0380 | 342.5 | 30.7 | 2.77x |
| PyTorch eager | 8 | 0.0464 | 0.0451-0.0471 | 271.4 | 24.3 | 3.50x |
| hand CUDA, one kernel per op | 8 | 0.0478 | 0.0458-0.0489 | 263.4 | 23.6 | 3.60x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8587 | 1.8579-1.8593 | 6.8 | 0.6 | 140.13x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.37x the fastest external system (Triton (best of its configs)).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0704 | 0.0697-0.0708 | 2861.1 | 99.0 | 1.00x |
| torch.compile | - | 0.0717 | 0.0710-0.0727 | 2808.7 | 97.2 | 1.02x |
| hand CUDA, best fused | 2 | 0.0722 | 0.0715-0.0728 | 2790.0 | 96.5 | 1.03x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0726 | 0.0719-0.0731 | 2774.0 | 96.0 | 1.03x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0732 | 0.0722-0.0741 | 2750.4 | 95.1 | 1.04x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0732 | 0.0724-0.0739 | 2748.6 | 95.1 | 1.04x |
| cuTile (tile=2048) | 4 | 0.1231 | 0.1224-0.1240 | 1635.2 | 56.6 | 1.75x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1231 | 0.1223-0.1241 | 1635.0 | 56.6 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3764 | 0.3743-0.3778 | 534.8 | 18.5 | 5.35x |
| PyTorch eager | 8 | 0.4145 | 0.4136-0.4152 | 485.7 | 16.8 | 5.89x |
| hand CUDA, one kernel per op | 8 | 0.4374 | 0.4361-0.4388 | 460.2 | 15.9 | 6.22x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.72x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2699 | 0.2683-0.2711 | 2983.9 | 102.4 | 1.00x |
| torch.compile | - | 0.2704 | 0.2690-0.2718 | 2978.4 | 102.2 | 1.00x |
| hand CUDA, best fused | 2 | 0.2746 | 0.2737-0.2754 | 2932.7 | 100.7 | 1.02x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.2760 | 0.2750-0.2767 | 2917.8 | 100.1 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.2797 | 0.2783-0.2807 | 2879.1 | 98.8 | 1.04x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.2814 | 0.2804-0.2824 | 2861.4 | 98.2 | 1.04x |
| cuTile (tile=2048) | 4 | 0.4711 | 0.4698-0.4723 | 1709.4 | 58.7 | 1.75x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4719 | 0.4706-0.4737 | 1706.5 | 58.6 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4379 | 1.4352-1.4410 | 560.1 | 19.2 | 5.33x |
| PyTorch eager | 8 | 1.5607 | 1.5590-1.5621 | 516.0 | 17.7 | 5.78x |
| hand CUDA, one kernel per op | 8 | 1.6765 | 1.6748-1.6783 | 480.4 | 16.5 | 6.21x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.75x the fastest external system (Triton (best of its configs)).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0659 | hand CUDA, best fused | 0.0658 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0659 | CUDA Hammer, no fusion, v2 backend | 0.4640 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0659 | CUDA Hammer, fusion + Chapter 18 backend | 0.0873 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0659 | Triton (best of its configs) | 0.0649 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0659 | torch.compile | 0.0651 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0659 | cuTile | 0.0652 | 1.01x | PASS |
| C1 | sumchain | 16777216 | no | 0.0508 | hand CUDA, best fused | 0.0499 | 1.02x | PASS |
| C2 | sumchain | 16777216 | no | 0.0508 | CUDA Hammer, no fusion, v2 backend | 0.2906 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0508 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0508 | Triton (best of its configs) | 0.0513 | 0.99x | PASS |
| C5 | sumchain | 16777216 | no | 0.0508 | torch.compile | 0.0523 | 0.97x | PASS |
| C6 | sumchain | 16777216 | no | 0.0508 | cuTile | 0.0905 | 0.56x | PASS |
| C1 | meancenter | 16777216 | no | 0.0737 | hand CUDA, best fused | 0.0737 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, no fusion, v2 backend | 0.0791 | 0.93x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0737 | CUDA Hammer, fusion + Chapter 18 backend | 29.5359 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0737 | Triton (best of its configs) | 0.0732 | 1.01x | PASS |
| C5 | meancenter | 16777216 | no | 0.0737 | torch.compile | 0.0716 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0737 | cuTile | 0.1219 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1231 | hand CUDA, best fused | 0.0722 | 1.71x | FAIL |
| C2 | diamond | 16777216 | no | 0.1231 | CUDA Hammer, no fusion, v2 backend | 0.3764 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1231 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1231 | Triton (best of its configs) | 0.0732 | 1.68x | FAIL |
| C5 | diamond | 16777216 | no | 0.1231 | torch.compile | 0.0717 | 1.72x | FAIL |
| C6 | diamond | 16777216 | no | 0.1231 | cuTile | 0.1231 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2708 | hand CUDA, best fused | 0.2700 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2708 | CUDA Hammer, no fusion, v2 backend | 1.8115 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2708 | CUDA Hammer, fusion + Chapter 18 backend | 0.3356 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2708 | Triton (best of its configs) | 0.2621 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2708 | torch.compile | 0.2582 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2708 | cuTile | 0.2625 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1833 | hand CUDA, best fused | 0.1810 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1833 | CUDA Hammer, no fusion, v2 backend | 1.1294 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1833 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1833 | Triton (best of its configs) | 0.1773 | 1.03x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1833 | torch.compile | 0.1834 | 1.00x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1833 | cuTile | 0.3382 | 0.54x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2790 | hand CUDA, best fused | 0.2761 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2790 | CUDA Hammer, no fusion, v2 backend | 0.2837 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2790 | CUDA Hammer, fusion + Chapter 18 backend | 118.1520 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2790 | Triton (best of its configs) | 0.2699 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2790 | torch.compile | 0.2697 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2790 | cuTile | 0.4647 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4719 | hand CUDA, best fused | 0.2746 | 1.72x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4719 | CUDA Hammer, no fusion, v2 backend | 1.4379 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4719 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4719 | Triton (best of its configs) | 0.2699 | 1.75x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4719 | torch.compile | 0.2704 | 1.75x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4719 | cuTile | 0.4711 | 1.00x | PASS |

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
| 16777216 | no | 0.0732 | hand CUDA, best fused | 0.0722 | 1.02x | PASS |
| 16777216 | no | 0.0732 | Triton (best of its configs) | 0.0732 | 1.00x | PASS |
| 16777216 | no | 0.0732 | torch.compile | 0.0717 | 1.02x | PASS |
| 16777216 | no | 0.0732 | CUDA Hammer, fusion + v2 backend | 0.1231 | 0.59x | PASS |
| 67108864 | yes | 0.2814 | hand CUDA, best fused | 0.2746 | 1.02x | PASS |
| 67108864 | yes | 0.2814 | Triton (best of its configs) | 0.2699 | 1.04x | PASS |
| 67108864 | yes | 0.2814 | torch.compile | 0.2704 | 1.04x | PASS |
| 67108864 | yes | 0.2814 | CUDA Hammer, fusion + v2 backend | 0.4719 | 0.60x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | PASS (4 of 4 required rows) |

### C9 (post-hoc 2, registered after the post-hoc H100 run): a reverse-order output pass

Diamond only. The only change is the order in which the output kernels visit elements; every element is computed from the same inputs by the same arithmetic. The hand-CUDA twin gets the same change, so the like-for-like rows compare the same trick. C1-C8 above are unchanged. A saving that is consistent with an L2 effect is an inference from timings, not a measurement of the cache.

| n | decisive | comparison | remat_rev ms | comparison ms | ratio | role | verdict |
|---:|:-:|---|---:|---:|---:|---|---|
| 16777216 | no | remat_rev vs remat (does the order help Hammer?) | 0.0726 | 0.0732 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 16777216 | no | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.0726 | 0.0704 | 1.03x | information | information only |
| 16777216 | no | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.0726 | 0.0722 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs remat (does the order help Hammer?) | 0.2797 | 0.2814 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 67108864 | yes | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.2797 | 0.2760 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.2797 | 0.2746 | 1.02x | information | information only |

| quantity | n = 2^24 | n = 2^26 | 2^26 / 2^24 | verdict |
|---|---:|---:|---:|---|
| Hammer: t(remat) - t(remat_rev), ms | 0.0007 | 0.0017 | - | UNDECIDED (decisive gain below the registered 1.5% floor) |
| control, hand CUDA: t(hand_fused) - t(hand_fused_rev), ms | 0.0018 | -0.0014 | - | no saving at one of the sizes |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C9 (post-hoc 2) | a reverse-order output pass makes diamond remat faster, by a saving that does not grow with n | UNDECIDED (2 of 2 required checks undecided) |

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
| cublaslt_tf32(fused) | tf32 | 0.0195 | 110376 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0235 | 91429 | - | 82.8 |
| cutlass_tf32(fused) | tf32 | 0.0347 | 61908 | - | 56.1 |
| cublaslt_fp32(fused) | fp32 | 0.0632 | 33996 | 100.0 | 30.8 |
| cublas_sgemm+epilogue | fp32 | 0.0679 | 31640 | 93.1 | 28.7 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1110 | 19351 | 56.9 | 17.5 |
| cutlass_simt_fp32(fused) | fp32 | 0.1145 | 18756 | 55.2 | 17.0 |
| hammer_t128x64 | fp32 | 0.2381 | 9018 | 26.5 | 8.2 |
| hammer_t64x64 | fp32 | 0.2390 | 8984 | 26.4 | 8.1 |
| hammer_t128x128 | fp32 | 0.2746 | 7820 | 23.0 | 7.1 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.5% of the best correct FP32 system and 8.2% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 56.9% of the best correct FP32 system and 17.5% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0525 | 326962 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0627 | 274194 | - | 83.9 |
| cutlass_tf32(fused) | tf32 | 0.0898 | 191330 | - | 58.5 |
| cublaslt_fp32(fused) | fp32 | 0.3479 | 49381 | 100.0 | 15.1 |
| cublas_sgemm+epilogue | fp32 | 0.3556 | 48306 | 97.8 | 14.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4092 | 41989 | 85.0 | 12.8 |
| cutlass_simt_fp32(fused) | fp32 | 0.4217 | 40737 | 82.5 | 12.5 |
| hammer_t128x128 | fp32 | 0.6919 | 24830 | 50.3 | 7.6 |
| hammer_t128x64 | fp32 | 1.0384 | 16544 | 33.5 | 5.1 |
| hammer_t64x64 | fp32 | 1.0555 | 16276 | 33.0 | 5.0 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 50.3% of the best correct FP32 system and 7.6% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 85.0% of the best correct FP32 system and 12.8% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3480 | 394903 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3982 | 345144 | - | 87.4 |
| cutlass_tf32(fused) | tf32 | 0.6573 | 209103 | - | 53.0 |
| cublaslt_fp32(fused) | fp32 | 2.6555 | 51757 | 100.0 | 13.1 |
| cublas_sgemm+epilogue | fp32 | 2.7077 | 50758 | 98.1 | 12.9 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1871 | 43124 | 83.3 | 10.9 |
| cutlass_simt_fp32(fused) | fp32 | 3.4027 | 40391 | 78.0 | 10.2 |
| hammer_t128x128 | fp32 | 5.4743 | 25106 | 48.5 | 6.4 |
| hammer_t128x64 | fp32 | 7.9494 | 17289 | 33.4 | 4.4 |
| hammer_t64x64 | fp32 | 8.1607 | 16842 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.5% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 83.3% of the best correct FP32 system and 10.9% of the best correct system overall.


