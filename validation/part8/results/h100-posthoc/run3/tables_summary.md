### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 592737, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 90 GB/s, n=1048576: 1125 GB/s, n=16777216: 2911 GB/s, n=67108864: 2911 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0055 | 0.0054-0.0056 | 142.1 | 157.8 | 1.00x |
| torch.compile | - | 0.0056 | 0.0055-0.0058 | 141.2 | 156.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0056 | 0.0056-0.0058 | 139.6 | 155.1 | 1.02x |
| hand CUDA, best fused | 1 | 0.0056 | 0.0055-0.0058 | 139.6 | 155.1 | 1.02x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0058 | 0.0057-0.0060 | 135.0 | 150.0 | 1.05x |
| cuTile (tile=2048) | 1 | 0.0059 | 0.0058-0.0060 | 133.2 | 148.0 | 1.07x |
| hand CUDA, one kernel per op | 8 | 0.0208 | 0.0206-0.0213 | 37.8 | 41.9 | 3.76x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0217 | 0.0214-0.0222 | 36.3 | 40.3 | 3.91x |
| PyTorch eager | 8 | 0.0241 | 0.0235-0.0246 | 32.7 | 36.3 | 4.35x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0088 | 0.0086-0.0089 | 1435.1 | 127.6 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0088 | 0.0087-0.0090 | 1435.1 | 127.6 | 1.00x |
| hand CUDA, best fused | 1 | 0.0088 | 0.0086-0.0089 | 1435.1 | 127.6 | 1.00x |
| torch.compile | - | 0.0088 | 0.0086-0.0089 | 1429.9 | 127.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0088 | 0.0087-0.0090 | 1424.7 | 126.6 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0100 | 0.0100-0.0103 | 1252.3 | 111.3 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0356 | 0.0349-0.0364 | 353.3 | 31.4 | 4.06x |
| PyTorch eager | 8 | 0.0399 | 0.0393-0.0408 | 315.1 | 28.0 | 4.55x |
| hand CUDA, one kernel per op | 8 | 0.0418 | 0.0410-0.0423 | 301.3 | 26.8 | 4.76x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0646 | 0.0640-0.0652 | 3114.6 | 107.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0648 | 0.0642-0.0653 | 3106.9 | 106.7 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0652 | 0.0644-0.0657 | 3088.6 | 106.1 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0654 | 0.0646-0.0658 | 3079.5 | 105.8 | 1.01x |
| hand CUDA, best fused | 1 | 0.0655 | 0.0648-0.0660 | 3072.0 | 105.5 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0868 | 0.0864-0.0871 | 2319.0 | 79.7 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4631 | 0.4606-0.4653 | 434.7 | 14.9 | 7.16x |
| PyTorch eager | 8 | 0.4688 | 0.4673-0.4701 | 429.5 | 14.8 | 7.25x |
| hand CUDA, one kernel per op | 8 | 0.5207 | 0.5198-0.5216 | 386.7 | 13.3 | 8.05x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2581 | 0.2575-0.2589 | 3119.8 | 107.2 | 1.00x |
| cuTile (tile=2048) | 1 | 0.2621 | 0.2615-0.2630 | 3072.8 | 105.6 | 1.02x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2621 | 0.2612-0.2630 | 3072.4 | 105.6 | 1.02x |
| hand CUDA, best fused | 1 | 0.2695 | 0.2686-0.2700 | 2988.1 | 102.7 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2699 | 0.2689-0.2709 | 2984.2 | 102.5 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3352 | 0.3349-0.3357 | 2402.2 | 82.5 | 1.30x |
| PyTorch eager | 8 | 1.8008 | 1.7989-1.8024 | 447.2 | 15.4 | 6.98x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8105 | 1.8062-1.8142 | 444.8 | 15.3 | 7.01x |
| hand CUDA, one kernel per op | 8 | 2.0059 | 2.0045-2.0078 | 401.5 | 13.8 | 7.77x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0075 | 0.0074-0.0076 | 70.3 | 78.1 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0077 | 0.0076-0.0078 | 68.3 | 75.8 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0088 | 0.0086-0.0091 | 59.6 | 66.2 | 1.18x |
| cuTile (tile=2048) | 2 | 0.0096 | 0.0096-0.0099 | 54.4 | 60.5 | 1.29x |
| torch.compile | - | 0.0097 | 0.0092-0.0098 | 54.3 | 60.3 | 1.30x |
| hand CUDA, one kernel per op | 5 | 0.0165 | 0.0162-0.0173 | 31.8 | 35.3 | 2.21x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0170 | 0.0166-0.0178 | 30.8 | 34.2 | 2.28x |
| PyTorch eager | 5 | 0.0220 | 0.0215-0.0230 | 23.9 | 26.5 | 2.94x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1216 | 0.1215-0.1218 | 4.3 | 4.8 | 16.31x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0102 | 0.0100-0.0105 | 821.8 | 73.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0103 | 0.0101-0.0105 | 814.1 | 72.4 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0110 | 0.0108-0.0113 | 762.0 | 67.7 | 1.08x |
| torch.compile | - | 0.0114 | 0.0113-0.0116 | 734.3 | 65.3 | 1.12x |
| cuTile (tile=2048) | 2 | 0.0142 | 0.0140-0.0145 | 590.4 | 52.5 | 1.39x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0262 | 0.0255-0.0268 | 320.1 | 28.4 | 2.57x |
| PyTorch eager | 5 | 0.0287 | 0.0280-0.0304 | 291.9 | 25.9 | 2.82x |
| hand CUDA, one kernel per op | 5 | 0.0339 | 0.0334-0.0344 | 247.8 | 22.0 | 3.32x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8471 | 1.8469-1.8474 | 4.5 | 0.4 | 180.95x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0493 | 0.0490-0.0500 | 2723.6 | 93.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0498 | 0.0496-0.0505 | 2695.6 | 92.6 | 1.01x |
| torch.compile | - | 0.0506 | 0.0502-0.0513 | 2654.6 | 91.2 | 1.03x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0519 | 0.0514-0.0525 | 2587.5 | 88.9 | 1.05x |
| cuTile (tile=2048) | 2 | 0.0904 | 0.0899-0.0909 | 1484.7 | 51.0 | 1.83x |
| PyTorch eager | 5 | 0.2875 | 0.2861-0.2888 | 466.9 | 16.0 | 5.83x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2884 | 0.2868-0.2895 | 465.4 | 16.0 | 5.85x |
| hand CUDA, one kernel per op | 5 | 0.3144 | 0.3138-0.3154 | 426.9 | 14.7 | 6.38x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1772 | 0.1764-0.1778 | 3030.0 | 104.1 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1777 | 0.1768-0.1781 | 3021.8 | 103.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1788 | 0.1780-0.1795 | 3002.4 | 103.1 | 1.01x |
| torch.compile | - | 0.1803 | 0.1796-0.1807 | 2977.3 | 102.3 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3377 | 0.3363-0.3385 | 1589.7 | 54.6 | 1.91x |
| PyTorch eager | 5 | 1.0778 | 1.0763-1.0796 | 498.1 | 17.1 | 6.08x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1251 | 1.1203-1.1281 | 477.2 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1964 | 1.1954-1.1974 | 448.7 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0101 | 0.0100-0.0105 | 77.8 | 86.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0105 | 0.0103-0.0107 | 75.2 | 83.5 | 1.03x |
| torch.compile | - | 0.0108 | 0.0102-0.0116 | 73.0 | 81.1 | 1.06x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0112 | 0.0104-0.0119 | 70.5 | 78.3 | 1.10x |
| cuTile (tile=2048) | 4 | 0.0120 | 0.0116-0.0130 | 65.4 | 72.7 | 1.19x |
| hand CUDA, one kernel per op | 4 | 0.0148 | 0.0142-0.0154 | 53.1 | 59.0 | 1.47x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0153 | 0.0144-0.0157 | 51.3 | 57.0 | 1.52x |
| PyTorch eager | 4 | 0.0267 | 0.0263-0.0271 | 29.4 | 32.7 | 2.64x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1260 | 0.1259-0.1261 | 6.2 | 6.9 | 12.46x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0132 | 0.0130-0.0135 | 952.1 | 84.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0134 | 0.0132-0.0136 | 940.7 | 83.6 | 1.01x |
| torch.compile | - | 0.0134 | 0.0125-0.0141 | 936.2 | 83.2 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0136 | 0.0129-0.0142 | 924.1 | 82.1 | 1.03x |
| cuTile (tile=2048) | 4 | 0.0174 | 0.0170-0.0182 | 722.2 | 64.2 | 1.32x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0178 | 0.0174-0.0181 | 708.5 | 63.0 | 1.34x |
| PyTorch eager | 4 | 0.0228 | 0.0222-0.0236 | 551.9 | 49.1 | 1.73x |
| hand CUDA, one kernel per op | 4 | 0.0232 | 0.0229-0.0236 | 543.1 | 48.3 | 1.75x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8559 | 1.8556-1.8562 | 6.8 | 0.6 | 140.43x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0716 | 0.0706-0.0726 | 2809.9 | 96.5 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0730 | 0.0724-0.0735 | 2758.2 | 94.8 | 1.02x |
| hand CUDA, best fused | 2 | 0.0731 | 0.0723-0.0738 | 2754.6 | 94.6 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0733 | 0.0724-0.0744 | 2746.8 | 94.4 | 1.02x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0776 | 0.0767-0.0783 | 2595.5 | 89.2 | 1.08x |
| hand CUDA, one kernel per op | 4 | 0.0896 | 0.0889-0.0902 | 2247.8 | 77.2 | 1.25x |
| PyTorch eager | 4 | 0.0899 | 0.0891-0.0907 | 2239.0 | 76.9 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1220 | 0.1211-0.1230 | 1650.7 | 56.7 | 1.70x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5507 | 29.5486-29.5528 | 6.8 | 0.2 | 412.44x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2684 | 0.2671-0.2695 | 3000.2 | 103.1 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2704 | 0.2691-0.2717 | 2978.0 | 102.3 | 1.01x |
| hand CUDA, best fused | 2 | 0.2756 | 0.2745-0.2764 | 2922.5 | 100.4 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2768 | 0.2756-0.2778 | 2909.3 | 100.0 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2813 | 0.2798-0.2828 | 2862.3 | 98.3 | 1.05x |
| PyTorch eager | 4 | 0.3119 | 0.3111-0.3127 | 2582.0 | 88.7 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3222 | 0.3215-0.3232 | 2499.3 | 85.9 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4651 | 0.4637-0.4665 | 1731.4 | 59.5 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.2080 | 118.2010-118.2170 | 6.8 | 0.2 | 440.39x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0101 | 0.0099-0.0102 | 78.0 | 86.7 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0101 | 0.0100-0.0104 | 77.8 | 86.4 | 1.00x |
| torch.compile | - | 0.0109 | 0.0102-0.0116 | 72.2 | 80.2 | 1.08x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0111 | 0.0104-0.0117 | 71.0 | 78.9 | 1.10x |
| cuTile (tile=2048) | 4 | 0.0120 | 0.0117-0.0130 | 65.4 | 72.6 | 1.19x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0131 | 0.0123-0.0135 | 60.1 | 66.7 | 1.30x |
| hand CUDA, one kernel per op | 8 | 0.0244 | 0.0229-0.0252 | 32.2 | 35.7 | 2.43x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0246 | 0.0236-0.0259 | 31.9 | 35.5 | 2.44x |
| PyTorch eager | 8 | 0.0312 | 0.0305-0.0316 | 25.2 | 28.0 | 3.09x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1277 | 0.1269-0.1281 | 6.2 | 6.8 | 12.67x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.30x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0130 | 0.0128-0.0132 | 968.5 | 86.1 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0136 | 0.0129-0.0143 | 922.0 | 81.9 | 1.05x |
| torch.compile | - | 0.0141 | 0.0132-0.0148 | 893.7 | 79.4 | 1.08x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0142 | 0.0139-0.0145 | 885.6 | 78.7 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0173 | 0.0170-0.0181 | 726.8 | 64.6 | 1.33x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0180 | 0.0173-0.0186 | 698.4 | 62.1 | 1.39x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0369 | 0.0349-0.0378 | 340.7 | 30.3 | 2.84x |
| hand CUDA, one kernel per op | 8 | 0.0471 | 0.0455-0.0484 | 266.9 | 23.7 | 3.63x |
| PyTorch eager | 8 | 0.0480 | 0.0466-0.0487 | 262.2 | 23.3 | 3.69x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8593 | 1.8586-1.8600 | 6.8 | 0.6 | 143.11x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.39x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0717 | 0.0707-0.0725 | 2806.8 | 96.4 | 1.00x |
| hand CUDA, best fused | 2 | 0.0721 | 0.0715-0.0727 | 2793.7 | 96.0 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0725 | 0.0718-0.0731 | 2776.5 | 95.4 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0731 | 0.0722-0.0740 | 2754.6 | 94.6 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1226 | 0.1218-0.1232 | 1642.2 | 56.4 | 1.71x |
| cuTile (tile=2048) | 4 | 0.1232 | 0.1223-0.1244 | 1633.5 | 56.1 | 1.72x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3728 | 0.3702-0.3747 | 540.0 | 18.6 | 5.20x |
| PyTorch eager | 8 | 0.4153 | 0.4144-0.4160 | 484.8 | 16.7 | 5.79x |
| hand CUDA, one kernel per op | 8 | 0.4366 | 0.4353-0.4379 | 461.1 | 15.8 | 6.09x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.71x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2699 | 0.2689-0.2710 | 2983.7 | 102.5 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2703 | 0.2688-0.2715 | 2978.9 | 102.3 | 1.00x |
| hand CUDA, best fused | 2 | 0.2749 | 0.2738-0.2758 | 2929.7 | 100.7 | 1.02x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.2794 | 0.2784-0.2805 | 2882.0 | 99.0 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4703 | 0.4684-0.4718 | 1712.4 | 58.8 | 1.74x |
| cuTile (tile=2048) | 4 | 0.4712 | 0.4699-0.4726 | 1709.0 | 58.7 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4383 | 1.4337-1.4419 | 559.9 | 19.2 | 5.33x |
| PyTorch eager | 8 | 1.5603 | 1.5586-1.5616 | 516.1 | 17.7 | 5.78x |
| hand CUDA, one kernel per op | 8 | 1.6755 | 1.6732-1.6776 | 480.6 | 16.5 | 6.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.74x the fastest external system (torch.compile).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0654 | hand CUDA, best fused | 0.0655 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0654 | CUDA Hammer, no fusion, v2 backend | 0.4631 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0654 | CUDA Hammer, fusion + Chapter 18 backend | 0.0868 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0654 | Triton (best of its configs) | 0.0648 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0654 | torch.compile | 0.0646 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0654 | cuTile | 0.0652 | 1.00x | PASS |
| C1 | sumchain | 16777216 | no | 0.0498 | hand CUDA, best fused | 0.0493 | 1.01x | PASS |
| C2 | sumchain | 16777216 | no | 0.0498 | CUDA Hammer, no fusion, v2 backend | 0.2884 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0498 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0498 | Triton (best of its configs) | 0.0519 | 0.96x | PASS |
| C5 | sumchain | 16777216 | no | 0.0498 | torch.compile | 0.0506 | 0.98x | PASS |
| C6 | sumchain | 16777216 | no | 0.0498 | cuTile | 0.0904 | 0.55x | PASS |
| C1 | meancenter | 16777216 | no | 0.0730 | hand CUDA, best fused | 0.0731 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0730 | CUDA Hammer, no fusion, v2 backend | 0.0776 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0730 | CUDA Hammer, fusion + Chapter 18 backend | 29.5507 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0730 | Triton (best of its configs) | 0.0733 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0730 | torch.compile | 0.0716 | 1.02x | PASS |
| C6 | meancenter | 16777216 | no | 0.0730 | cuTile | 0.1220 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1226 | hand CUDA, best fused | 0.0721 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1226 | CUDA Hammer, no fusion, v2 backend | 0.3728 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1226 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1226 | Triton (best of its configs) | 0.0731 | 1.68x | FAIL |
| C5 | diamond | 16777216 | no | 0.1226 | torch.compile | 0.0717 | 1.71x | FAIL |
| C6 | diamond | 16777216 | no | 0.1226 | cuTile | 0.1232 | 0.99x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2699 | hand CUDA, best fused | 0.2695 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, no fusion, v2 backend | 1.8105 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2699 | CUDA Hammer, fusion + Chapter 18 backend | 0.3352 | 0.80x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2699 | Triton (best of its configs) | 0.2621 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2699 | torch.compile | 0.2581 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2699 | cuTile | 0.2621 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1788 | hand CUDA, best fused | 0.1772 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, no fusion, v2 backend | 1.1251 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1788 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1788 | Triton (best of its configs) | 0.1777 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1788 | torch.compile | 0.1803 | 0.99x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1788 | cuTile | 0.3377 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2768 | hand CUDA, best fused | 0.2756 | 1.00x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2768 | CUDA Hammer, no fusion, v2 backend | 0.2813 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2768 | CUDA Hammer, fusion + Chapter 18 backend | 118.2080 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2768 | Triton (best of its configs) | 0.2704 | 1.02x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2768 | torch.compile | 0.2684 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2768 | cuTile | 0.4651 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4703 | hand CUDA, best fused | 0.2749 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4703 | CUDA Hammer, no fusion, v2 backend | 1.4383 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4703 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4703 | Triton (best of its configs) | 0.2703 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4703 | torch.compile | 0.2699 | 1.74x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4703 | cuTile | 0.4712 | 1.00x | PASS |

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
| 16777216 | no | 0.0725 | hand CUDA, best fused | 0.0721 | 1.01x | PASS |
| 16777216 | no | 0.0725 | Triton (best of its configs) | 0.0731 | 0.99x | PASS |
| 16777216 | no | 0.0725 | torch.compile | 0.0717 | 1.01x | PASS |
| 16777216 | no | 0.0725 | CUDA Hammer, fusion + v2 backend | 0.1226 | 0.59x | PASS |
| 67108864 | yes | 0.2794 | hand CUDA, best fused | 0.2749 | 1.02x | PASS |
| 67108864 | yes | 0.2794 | Triton (best of its configs) | 0.2703 | 1.03x | PASS |
| 67108864 | yes | 0.2794 | torch.compile | 0.2699 | 1.04x | PASS |
| 67108864 | yes | 0.2794 | CUDA Hammer, fusion + v2 backend | 0.4703 | 0.59x | PASS |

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
| cublaslt_tf32(fused) | tf32 | 0.0182 | 117735 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0225 | 95461 | - | 81.1 |
| cutlass_tf32(fused) | tf32 | 0.0348 | 61794 | - | 52.5 |
| cublaslt_fp32(fused) | fp32 | 0.0636 | 33774 | 100.0 | 28.7 |
| cublas_sgemm+epilogue | fp32 | 0.0680 | 31566 | 93.5 | 26.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1110 | 19351 | 57.3 | 16.4 |
| cutlass_simt_fp32(fused) | fp32 | 0.1139 | 18851 | 55.8 | 16.0 |
| hammer_t128x64 | fp32 | 0.2389 | 8990 | 26.6 | 7.6 |
| hammer_t64x64 | fp32 | 0.2396 | 8961 | 26.5 | 7.6 |
| hammer_t128x128 | fp32 | 0.2759 | 7784 | 23.0 | 6.6 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.6% of the best correct FP32 system and 7.6% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 57.3% of the best correct FP32 system and 16.4% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0519 | 330789 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0623 | 275601 | - | 83.3 |
| cutlass_tf32(fused) | tf32 | 0.0909 | 189039 | - | 57.1 |
| cublaslt_fp32(fused) | fp32 | 0.3491 | 49218 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3559 | 48271 | 98.1 | 14.6 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4092 | 41982 | 85.3 | 12.7 |
| cutlass_simt_fp32(fused) | fp32 | 0.4252 | 40403 | 82.1 | 12.2 |
| hammer_t128x128 | fp32 | 0.6922 | 24820 | 50.4 | 7.5 |
| hammer_t128x64 | fp32 | 1.0366 | 16573 | 33.7 | 5.0 |
| hammer_t64x64 | fp32 | 1.0446 | 16446 | 33.4 | 5.0 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 50.4% of the best correct FP32 system and 7.5% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 85.3% of the best correct FP32 system and 12.7% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3483 | 394613 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3991 | 344341 | - | 87.3 |
| cutlass_tf32(fused) | tf32 | 0.6537 | 210259 | - | 53.3 |
| cublaslt_fp32(fused) | fp32 | 2.6381 | 52098 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6895 | 51103 | 98.1 | 13.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1663 | 43406 | 83.3 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3876 | 40572 | 77.9 | 10.3 |
| hammer_t128x128 | fp32 | 5.4721 | 25116 | 48.2 | 6.4 |
| hammer_t128x64 | fp32 | 7.8931 | 17412 | 33.4 | 4.4 |
| hammer_t64x64 | fp32 | 8.1337 | 16897 | 32.4 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.2% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 83.3% of the best correct FP32 system and 11.0% of the best correct system overall.


