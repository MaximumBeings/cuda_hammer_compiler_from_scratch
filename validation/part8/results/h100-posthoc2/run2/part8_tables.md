### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 596302, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 92 GB/s, n=1048576: 1070 GB/s, n=16777216: 2891 GB/s, n=67108864: 2911 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0056 | 0.0055-0.0058 | 141.2 | 154.3 | 1.00x |
| torch.compile | - | 0.0057 | 0.0055-0.0058 | 137.3 | 150.0 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0058 | 0.0057-0.0060 | 136.5 | 149.2 | 1.03x |
| hand CUDA, best fused | 1 | 0.0058 | 0.0057-0.0060 | 136.5 | 149.2 | 1.03x |
| cuTile (tile=2048) | 1 | 0.0060 | 0.0059-0.0062 | 131.4 | 143.6 | 1.07x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0060 | 0.0058-0.0062 | 131.4 | 143.6 | 1.07x |
| hand CUDA, one kernel per op | 8 | 0.0238 | 0.0233-0.0243 | 33.0 | 36.1 | 4.28x |
| PyTorch eager | 8 | 0.0249 | 0.0244-0.0254 | 31.6 | 34.6 | 4.47x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0254 | 0.0251-0.0258 | 31.0 | 33.9 | 4.56x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0089 | 0.0087-0.0090 | 1419.6 | 132.7 | 1.00x |
| torch.compile | - | 0.0089 | 0.0087-0.0091 | 1414.4 | 132.2 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0090 | 0.0087-0.0093 | 1399.3 | 130.8 | 1.01x |
| hand CUDA, best fused | 1 | 0.0090 | 0.0088-0.0092 | 1399.3 | 130.8 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0091 | 0.0089-0.0092 | 1389.5 | 129.9 | 1.02x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0102 | 0.0100-0.0104 | 1232.7 | 115.2 | 1.15x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0372 | 0.0367-0.0377 | 338.7 | 31.7 | 4.19x |
| PyTorch eager | 8 | 0.0403 | 0.0396-0.0410 | 312.3 | 29.2 | 4.55x |
| hand CUDA, one kernel per op | 8 | 0.0429 | 0.0423-0.0436 | 293.2 | 27.4 | 4.84x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0651 | 0.0644-0.0657 | 3093.1 | 107.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0651 | 0.0643-0.0656 | 3093.1 | 107.0 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0653 | 0.0645-0.0658 | 3082.5 | 106.6 | 1.00x |
| hand CUDA, best fused | 1 | 0.0659 | 0.0652-0.0664 | 3054.1 | 105.7 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0660 | 0.0653-0.0664 | 3052.6 | 105.6 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0871 | 0.0866-0.0874 | 2311.3 | 80.0 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4656 | 0.4644-0.4676 | 432.4 | 15.0 | 7.15x |
| PyTorch eager | 8 | 0.4687 | 0.4678-0.4702 | 429.5 | 14.9 | 7.20x |
| hand CUDA, one kernel per op | 8 | 0.5220 | 0.5212-0.5233 | 385.7 | 13.3 | 8.02x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2585 | 0.2578-0.2592 | 3115.5 | 107.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2622 | 0.2614-0.2631 | 3071.1 | 105.5 | 1.01x |
| cuTile (tile=2048) | 1 | 0.2625 | 0.2615-0.2633 | 3067.3 | 105.4 | 1.02x |
| hand CUDA, best fused | 1 | 0.2694 | 0.2687-0.2700 | 2989.5 | 102.7 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2708 | 0.2695-0.2716 | 2974.3 | 102.2 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3352 | 0.3348-0.3356 | 2402.5 | 82.5 | 1.30x |
| PyTorch eager | 8 | 1.8000 | 1.7982-1.8018 | 447.4 | 15.4 | 6.96x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8104 | 1.8082-1.8134 | 444.8 | 15.3 | 7.00x |
| hand CUDA, one kernel per op | 8 | 2.0072 | 2.0061-2.0080 | 401.2 | 13.8 | 7.77x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0076 | 0.0075-0.0077 | 68.6 | 74.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0077 | 0.0077-0.0080 | 67.7 | 74.0 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0091 | 0.0086-0.0093 | 57.7 | 63.0 | 1.19x |
| torch.compile | - | 0.0099 | 0.0097-0.0101 | 53.2 | 58.1 | 1.29x |
| cuTile (tile=2048) | 2 | 0.0100 | 0.0097-0.0101 | 52.7 | 57.6 | 1.30x |
| hand CUDA, one kernel per op | 5 | 0.0176 | 0.0172-0.0182 | 29.7 | 32.5 | 2.31x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0183 | 0.0179-0.0189 | 28.6 | 31.2 | 2.40x |
| PyTorch eager | 5 | 0.0228 | 0.0224-0.0246 | 22.9 | 25.1 | 2.99x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1218 | 0.1216-0.1220 | 4.3 | 4.7 | 15.93x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0104 | 0.0102-0.0107 | 809.1 | 75.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0105 | 0.0103-0.0106 | 801.7 | 74.9 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0112 | 0.0110-0.0115 | 746.8 | 69.8 | 1.08x |
| torch.compile | - | 0.0115 | 0.0113-0.0117 | 728.2 | 68.1 | 1.11x |
| cuTile (tile=2048) | 2 | 0.0142 | 0.0140-0.0144 | 589.1 | 55.1 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0273 | 0.0268-0.0280 | 307.0 | 28.7 | 2.64x |
| PyTorch eager | 5 | 0.0292 | 0.0285-0.0309 | 287.8 | 26.9 | 2.81x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0341-0.0355 | 240.9 | 22.5 | 3.36x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8493 | 1.8488-1.8496 | 4.5 | 0.4 | 178.36x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0500 | 0.0498-0.0508 | 2681.8 | 92.8 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0508 | 0.0506-0.0517 | 2641.2 | 91.4 | 1.02x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.0516 | 0.0511-0.0523 | 2601.9 | 90.0 | 1.03x |
| torch.compile | - | 0.0527 | 0.0523-0.0534 | 2546.6 | 88.1 | 1.05x |
| cuTile (tile=2048) | 2 | 0.0905 | 0.0900-0.0911 | 1483.1 | 51.3 | 1.81x |
| PyTorch eager | 5 | 0.2876 | 0.2862-0.2888 | 466.8 | 16.1 | 5.75x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2905 | 0.2894-0.2915 | 462.0 | 16.0 | 5.80x |
| hand CUDA, one kernel per op | 5 | 0.3154 | 0.3148-0.3162 | 425.6 | 14.7 | 6.30x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.1777 | 0.1770-0.1781 | 3021.0 | 103.8 | 1.00x |
| hand CUDA, best fused | 1 | 0.1809 | 0.1803-0.1816 | 2967.3 | 101.9 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1830 | 0.1826-0.1836 | 2933.6 | 100.8 | 1.03x |
| torch.compile | - | 0.1837 | 0.1830-0.1842 | 2922.6 | 100.4 | 1.03x |
| cuTile (tile=2048) | 2 | 0.3376 | 0.3363-0.3390 | 1590.5 | 54.6 | 1.90x |
| PyTorch eager | 5 | 1.0794 | 1.0775-1.0809 | 497.4 | 17.1 | 6.07x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1291 | 1.1277-1.1309 | 475.5 | 16.3 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1980 | 1.1970-1.1989 | 448.1 | 15.4 | 6.74x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0104 | 0.0100-0.0107 | 75.4 | 82.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0107 | 0.0102-0.0108 | 73.8 | 80.6 | 1.02x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0111 | 0.0106-0.0119 | 70.6 | 77.2 | 1.07x |
| torch.compile | - | 0.0114 | 0.0105-0.0119 | 69.1 | 75.5 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0123 | 0.0121-0.0130 | 63.9 | 69.8 | 1.18x |
| hand CUDA, one kernel per op | 4 | 0.0156 | 0.0145-0.0164 | 50.3 | 54.9 | 1.50x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0160 | 0.0149-0.0167 | 49.2 | 53.7 | 1.53x |
| PyTorch eager | 4 | 0.0273 | 0.0270-0.0276 | 28.8 | 31.5 | 2.61x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1263 | 0.1261-0.1265 | 6.2 | 6.8 | 12.11x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0135 | 0.0129-0.0142 | 930.7 | 87.0 | 1.00x |
| hand CUDA, best fused | 2 | 0.0137 | 0.0134-0.0141 | 920.9 | 86.1 | 1.01x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0137 | 0.0131-0.0143 | 917.7 | 85.8 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0139 | 0.0136-0.0141 | 908.1 | 84.9 | 1.02x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0172-0.0182 | 719.5 | 67.2 | 1.29x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0190 | 0.0185-0.0198 | 660.9 | 61.8 | 1.41x |
| PyTorch eager | 4 | 0.0231 | 0.0223-0.0240 | 544.6 | 50.9 | 1.71x |
| hand CUDA, one kernel per op | 4 | 0.0247 | 0.0239-0.0254 | 509.3 | 47.6 | 1.83x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8579 | 1.8575-1.8584 | 6.8 | 0.6 | 137.42x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0721 | 0.0713-0.0732 | 2791.2 | 96.6 | 1.00x |
| hand CUDA, best fused | 2 | 0.0737 | 0.0730-0.0743 | 2731.8 | 94.5 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0737 | 0.0728-0.0748 | 2730.1 | 94.4 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0740 | 0.0733-0.0746 | 2718.9 | 94.1 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0793 | 0.0783-0.0805 | 2537.9 | 87.8 | 1.10x |
| hand CUDA, one kernel per op | 4 | 0.0905 | 0.0899-0.0915 | 2225.5 | 77.0 | 1.25x |
| PyTorch eager | 4 | 0.0906 | 0.0900-0.0914 | 2222.3 | 76.9 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1221 | 0.1213-0.1232 | 1649.1 | 57.1 | 1.69x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5361 | 29.5356-29.5366 | 6.8 | 0.2 | 409.50x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2704 | 0.2689-0.2714 | 2978.6 | 102.3 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2705 | 0.2693-0.2717 | 2977.0 | 102.3 | 1.00x |
| hand CUDA, best fused | 2 | 0.2763 | 0.2752-0.2770 | 2914.7 | 100.1 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2793 | 0.2781-0.2802 | 2883.7 | 99.1 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2843 | 0.2827-0.2851 | 2832.4 | 97.3 | 1.05x |
| PyTorch eager | 4 | 0.3139 | 0.3126-0.3148 | 2565.7 | 88.1 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3235 | 0.3227-0.3246 | 2489.4 | 85.5 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4641 | 0.4628-0.4653 | 1735.2 | 59.6 | 1.72x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1540 | 118.1500-118.3230 | 6.8 | 0.2 | 437.01x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0102 | 0.0098-0.0104 | 77.0 | 84.2 | 1.00x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0102 | 0.0098-0.0104 | 77.0 | 84.2 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0104 | 0.0102-0.0106 | 75.4 | 82.4 | 1.02x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0111 | 0.0107-0.0118 | 70.6 | 77.2 | 1.09x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0112 | 0.0111-0.0114 | 70.4 | 76.9 | 1.09x |
| torch.compile | - | 0.0113 | 0.0105-0.0120 | 69.6 | 76.1 | 1.11x |
| cuTile (tile=2048) | 4 | 0.0122 | 0.0120-0.0130 | 64.3 | 70.2 | 1.20x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0134 | 0.0127-0.0139 | 58.5 | 63.9 | 1.32x |
| hand CUDA, one kernel per op | 8 | 0.0249 | 0.0238-0.0260 | 31.5 | 34.5 | 2.44x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0264 | 0.0249-0.0273 | 29.8 | 32.5 | 2.59x |
| PyTorch eager | 8 | 0.0323 | 0.0319-0.0328 | 24.3 | 26.6 | 3.17x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1277 | 0.1272-0.1284 | 6.2 | 6.7 | 12.51x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.32x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0136 | 0.0134-0.0139 | 925.2 | 86.5 | 1.00x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0138 | 0.0136-0.0140 | 912.3 | 85.3 | 1.01x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0138 | 0.0132-0.0144 | 909.2 | 85.0 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0140 | 0.0136-0.0142 | 899.8 | 84.1 | 1.03x |
| torch.compile | - | 0.0142 | 0.0135-0.0148 | 888.6 | 83.1 | 1.04x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0147 | 0.0145-0.0150 | 854.8 | 79.9 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0175 | 0.0171-0.0182 | 718.9 | 67.2 | 1.29x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0187 | 0.0179-0.0195 | 673.3 | 62.9 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0381 | 0.0365-0.0390 | 330.4 | 30.9 | 2.80x |
| PyTorch eager | 8 | 0.0480 | 0.0467-0.0487 | 262.2 | 24.5 | 3.53x |
| hand CUDA, one kernel per op | 8 | 0.0482 | 0.0469-0.0495 | 260.9 | 24.4 | 3.55x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8614 | 1.8606-1.8622 | 6.8 | 0.6 | 136.87x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.37x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0706 | 0.0699-0.0713 | 2850.7 | 98.6 | 1.00x |
| torch.compile | - | 0.0722 | 0.0714-0.0733 | 2787.5 | 96.4 | 1.02x |
| hand CUDA, best fused | 2 | 0.0723 | 0.0716-0.0729 | 2785.1 | 96.3 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0730 | 0.0722-0.0735 | 2759.4 | 95.5 | 1.03x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0734 | 0.0727-0.0738 | 2743.8 | 94.9 | 1.04x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0736 | 0.0729-0.0750 | 2734.8 | 94.6 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1232 | 0.1222-0.1242 | 1634.1 | 56.5 | 1.74x |
| cuTile (tile=2048) | 4 | 0.1234 | 0.1227-0.1243 | 1631.6 | 56.4 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3766 | 0.3749-0.3783 | 534.6 | 18.5 | 5.33x |
| PyTorch eager | 8 | 0.4155 | 0.4147-0.4163 | 484.5 | 16.8 | 5.88x |
| hand CUDA, one kernel per op | 8 | 0.4385 | 0.4371-0.4396 | 459.2 | 15.9 | 6.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.71x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2705 | 0.2692-0.2716 | 2977.5 | 102.3 | 1.00x |
| torch.compile | - | 0.2710 | 0.2698-0.2722 | 2971.5 | 102.1 | 1.00x |
| hand CUDA, best fused | 2 | 0.2748 | 0.2736-0.2755 | 2930.3 | 100.7 | 1.02x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.2763 | 0.2750-0.2771 | 2914.7 | 100.1 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.2804 | 0.2790-0.2814 | 2872.2 | 98.7 | 1.04x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.2814 | 0.2803-0.2824 | 2862.0 | 98.3 | 1.04x |
| cuTile (tile=2048) | 4 | 0.4704 | 0.4691-0.4720 | 1711.8 | 58.8 | 1.74x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4724 | 0.4709-0.4738 | 1704.7 | 58.6 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4396 | 1.4370-1.4422 | 559.4 | 19.2 | 5.32x |
| PyTorch eager | 8 | 1.5608 | 1.5588-1.5622 | 516.0 | 17.7 | 5.77x |
| hand CUDA, one kernel per op | 8 | 1.6766 | 1.6752-1.6782 | 480.3 | 16.5 | 6.20x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.75x the fastest external system (Triton (best of its configs)).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0660 | hand CUDA, best fused | 0.0659 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0660 | CUDA Hammer, no fusion, v2 backend | 0.4656 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0660 | CUDA Hammer, fusion + Chapter 18 backend | 0.0871 | 0.76x | PASS |
| C4 | chain8 | 16777216 | no | 0.0660 | Triton (best of its configs) | 0.0651 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0660 | torch.compile | 0.0651 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0660 | cuTile | 0.0653 | 1.01x | PASS |
| C1 | sumchain | 16777216 | no | 0.0508 | hand CUDA, best fused | 0.0500 | 1.02x | PASS |
| C2 | sumchain | 16777216 | no | 0.0508 | CUDA Hammer, no fusion, v2 backend | 0.2905 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0508 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0508 | Triton (best of its configs) | 0.0516 | 0.99x | PASS |
| C5 | sumchain | 16777216 | no | 0.0508 | torch.compile | 0.0527 | 0.96x | PASS |
| C6 | sumchain | 16777216 | no | 0.0508 | cuTile | 0.0905 | 0.56x | PASS |
| C1 | meancenter | 16777216 | no | 0.0740 | hand CUDA, best fused | 0.0737 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0740 | CUDA Hammer, no fusion, v2 backend | 0.0793 | 0.93x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0740 | CUDA Hammer, fusion + Chapter 18 backend | 29.5361 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0740 | Triton (best of its configs) | 0.0737 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0740 | torch.compile | 0.0721 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0740 | cuTile | 0.1221 | 0.61x | PASS |
| C1 | diamond | 16777216 | no | 0.1232 | hand CUDA, best fused | 0.0723 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, no fusion, v2 backend | 0.3766 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1232 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1232 | Triton (best of its configs) | 0.0736 | 1.67x | FAIL |
| C5 | diamond | 16777216 | no | 0.1232 | torch.compile | 0.0722 | 1.71x | FAIL |
| C6 | diamond | 16777216 | no | 0.1232 | cuTile | 0.1234 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2708 | hand CUDA, best fused | 0.2694 | 1.01x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2708 | CUDA Hammer, no fusion, v2 backend | 1.8104 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2708 | CUDA Hammer, fusion + Chapter 18 backend | 0.3352 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2708 | Triton (best of its configs) | 0.2622 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2708 | torch.compile | 0.2585 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2708 | cuTile | 0.2625 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1830 | hand CUDA, best fused | 0.1809 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1830 | CUDA Hammer, no fusion, v2 backend | 1.1291 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1830 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1830 | Triton (best of its configs) | 0.1777 | 1.03x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1830 | torch.compile | 0.1837 | 1.00x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1830 | cuTile | 0.3376 | 0.54x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2793 | hand CUDA, best fused | 0.2763 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2793 | CUDA Hammer, no fusion, v2 backend | 0.2843 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2793 | CUDA Hammer, fusion + Chapter 18 backend | 118.1540 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2793 | Triton (best of its configs) | 0.2705 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2793 | torch.compile | 0.2704 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2793 | cuTile | 0.4641 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4724 | hand CUDA, best fused | 0.2748 | 1.72x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4724 | CUDA Hammer, no fusion, v2 backend | 1.4396 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4724 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4724 | Triton (best of its configs) | 0.2705 | 1.75x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4724 | torch.compile | 0.2710 | 1.74x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4724 | cuTile | 0.4704 | 1.00x | PASS |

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
| chain8 | 65536 | 0.1 |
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
| 16777216 | no | 0.0734 | hand CUDA, best fused | 0.0723 | 1.02x | PASS |
| 16777216 | no | 0.0734 | Triton (best of its configs) | 0.0736 | 1.00x | PASS |
| 16777216 | no | 0.0734 | torch.compile | 0.0722 | 1.02x | PASS |
| 16777216 | no | 0.0734 | CUDA Hammer, fusion + v2 backend | 0.1232 | 0.60x | PASS |
| 67108864 | yes | 0.2814 | hand CUDA, best fused | 0.2748 | 1.02x | PASS |
| 67108864 | yes | 0.2814 | Triton (best of its configs) | 0.2705 | 1.04x | PASS |
| 67108864 | yes | 0.2814 | torch.compile | 0.2710 | 1.04x | PASS |
| 67108864 | yes | 0.2814 | CUDA Hammer, fusion + v2 backend | 0.4724 | 0.60x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | PASS (4 of 4 required rows) |

### C9 (post-hoc 2, registered after the post-hoc H100 run): a reverse-order output pass

Diamond only. The only change is the order in which the output kernels visit elements; every element is computed from the same inputs by the same arithmetic. The hand-CUDA twin gets the same change, so the like-for-like rows compare the same trick. C1-C8 above are unchanged. A saving that is consistent with an L2 effect is an inference from timings, not a measurement of the cache.

| n | decisive | comparison | remat_rev ms | comparison ms | ratio | role | verdict |
|---:|:-:|---|---:|---:|---:|---|---|
| 16777216 | no | remat_rev vs remat (does the order help Hammer?) | 0.0730 | 0.0734 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 16777216 | no | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.0730 | 0.0706 | 1.03x | information | information only |
| 16777216 | no | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.0730 | 0.0723 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs remat (does the order help Hammer?) | 0.2804 | 0.2814 | 1.00x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 67108864 | yes | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.2804 | 0.2763 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.2804 | 0.2748 | 1.02x | information | information only |

| quantity | n = 2^24 | n = 2^26 | 2^26 / 2^24 | verdict |
|---|---:|---:|---:|---|
| Hammer: t(remat) - t(remat_rev), ms | 0.0004 | 0.0010 | - | UNDECIDED (decisive gain below the registered 1.5% floor) |
| control, hand CUDA: t(hand_fused) - t(hand_fused_rev), ms | 0.0017 | -0.0015 | - | no saving at one of the sizes |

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
| cublaslt_tf32(fused) | tf32 | 0.0197 | 109120 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0238 | 90322 | - | 82.8 |
| cutlass_tf32(fused) | tf32 | 0.0349 | 61568 | - | 56.4 |
| cublaslt_fp32(fused) | fp32 | 0.0632 | 33996 | 100.0 | 31.2 |
| cublas_sgemm+epilogue | fp32 | 0.0678 | 31670 | 93.2 | 29.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1109 | 19356 | 56.9 | 17.7 |
| cutlass_simt_fp32(fused) | fp32 | 0.1143 | 18788 | 55.3 | 17.2 |
| hammer_t128x64 | fp32 | 0.2380 | 9025 | 26.5 | 8.3 |
| hammer_t64x64 | fp32 | 0.2393 | 8974 | 26.4 | 8.2 |
| hammer_t128x128 | fp32 | 0.2769 | 7755 | 22.8 | 7.1 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.5% of the best correct FP32 system and 8.3% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 56.9% of the best correct FP32 system and 17.7% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0524 | 328161 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0624 | 275177 | - | 83.9 |
| cutlass_tf32(fused) | tf32 | 0.0898 | 191261 | - | 58.3 |
| cublaslt_fp32(fused) | fp32 | 0.3452 | 49766 | 100.0 | 15.2 |
| cublas_sgemm+epilogue | fp32 | 0.3534 | 48608 | 97.7 | 14.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4067 | 42240 | 84.9 | 12.9 |
| cutlass_simt_fp32(fused) | fp32 | 0.4221 | 40703 | 81.8 | 12.4 |
| hammer_t128x128 | fp32 | 0.6919 | 24829 | 49.9 | 7.6 |
| hammer_t128x64 | fp32 | 1.0391 | 16533 | 33.2 | 5.0 |
| hammer_t64x64 | fp32 | 1.0540 | 16300 | 32.8 | 5.0 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 49.9% of the best correct FP32 system and 7.6% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 84.9% of the best correct FP32 system and 12.9% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3486 | 394215 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3966 | 346536 | - | 87.9 |
| cutlass_tf32(fused) | tf32 | 0.6538 | 210228 | - | 53.3 |
| cublaslt_fp32(fused) | fp32 | 2.6387 | 52086 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6941 | 51014 | 97.9 | 12.9 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1639 | 43439 | 83.4 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3856 | 40595 | 77.9 | 10.3 |
| hammer_t128x128 | fp32 | 5.4746 | 25105 | 48.2 | 6.4 |
| hammer_t128x64 | fp32 | 7.8829 | 17435 | 33.5 | 4.4 |
| hammer_t64x64 | fp32 | 8.1390 | 16886 | 32.4 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.2% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 83.4% of the best correct FP32 system and 11.0% of the best correct system overall.


