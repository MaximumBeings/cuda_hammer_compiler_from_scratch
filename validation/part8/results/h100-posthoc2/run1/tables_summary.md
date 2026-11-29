### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 596905, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 93 GB/s, n=1048576: 1111 GB/s, n=16777216: 2895 GB/s, n=67108864: 2915 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0056 | 0.0055-0.0058 | 140.4 | 150.9 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0056 | 0.0055-0.0058 | 140.4 | 150.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0058 | 0.0056-0.0059 | 135.8 | 145.9 | 1.03x |
| hand CUDA, best fused | 1 | 0.0058 | 0.0056-0.0059 | 135.0 | 145.1 | 1.04x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0059 | 0.0058-0.0061 | 132.8 | 142.7 | 1.06x |
| cuTile (tile=2048) | 1 | 0.0060 | 0.0060-0.0062 | 130.7 | 140.4 | 1.07x |
| hand CUDA, one kernel per op | 8 | 0.0221 | 0.0215-0.0228 | 35.6 | 38.2 | 3.95x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0236 | 0.0232-0.0241 | 33.3 | 35.7 | 4.22x |
| PyTorch eager | 8 | 0.0245 | 0.0240-0.0251 | 32.1 | 34.5 | 4.37x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0088 | 0.0086-0.0090 | 1422.1 | 128.0 | 1.00x |
| torch.compile | - | 0.0089 | 0.0087-0.0091 | 1414.4 | 127.3 | 1.01x |
| hand CUDA, best fused | 1 | 0.0089 | 0.0088-0.0091 | 1409.4 | 126.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0090 | 0.0088-0.0092 | 1404.3 | 126.4 | 1.01x |
| cuTile (tile=2048) | 1 | 0.0091 | 0.0087-0.0093 | 1377.3 | 124.0 | 1.03x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0101 | 0.0100-0.0103 | 1244.3 | 112.0 | 1.14x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0375 | 0.0369-0.0383 | 335.2 | 30.2 | 4.24x |
| PyTorch eager | 8 | 0.0402 | 0.0395-0.0412 | 313.3 | 28.2 | 4.54x |
| hand CUDA, one kernel per op | 8 | 0.0433 | 0.0425-0.0439 | 290.8 | 26.2 | 4.89x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (Triton (best of its configs)); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0652 | 0.0644-0.0657 | 3089.3 | 106.7 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0652 | 0.0644-0.0657 | 3088.6 | 106.7 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0652 | 0.0646-0.0659 | 3085.6 | 106.6 | 1.00x |
| hand CUDA, best fused | 1 | 0.0659 | 0.0651-0.0664 | 3057.1 | 105.6 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0660 | 0.0652-0.0664 | 3051.1 | 105.4 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0872 | 0.0866-0.0875 | 2308.8 | 79.8 | 1.34x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4651 | 0.4637-0.4666 | 432.9 | 15.0 | 7.14x |
| PyTorch eager | 8 | 0.4687 | 0.4675-0.4698 | 429.6 | 14.8 | 7.19x |
| hand CUDA, one kernel per op | 8 | 0.5224 | 0.5216-0.5233 | 385.4 | 13.3 | 8.02x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2583 | 0.2575-0.2590 | 3117.5 | 107.0 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2621 | 0.2613-0.2633 | 3072.0 | 105.4 | 1.01x |
| cuTile (tile=2048) | 1 | 0.2626 | 0.2617-0.2636 | 3066.4 | 105.2 | 1.02x |
| hand CUDA, best fused | 1 | 0.2693 | 0.2687-0.2701 | 2990.2 | 102.6 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2709 | 0.2697-0.2721 | 2972.9 | 102.0 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3360 | 0.3357-0.3366 | 2396.5 | 82.2 | 1.30x |
| PyTorch eager | 8 | 1.7991 | 1.7979-1.8009 | 447.6 | 15.4 | 6.96x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8104 | 1.8082-1.8122 | 444.8 | 15.3 | 7.01x |
| hand CUDA, one kernel per op | 8 | 2.0094 | 2.0082-2.0120 | 400.8 | 13.7 | 7.78x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0076 | 0.0076-0.0078 | 69.1 | 74.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0078 | 0.0077-0.0080 | 67.4 | 72.4 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0091 | 0.0086-0.0093 | 57.7 | 62.0 | 1.20x |
| torch.compile | - | 0.0099 | 0.0096-0.0101 | 53.2 | 57.1 | 1.30x |
| cuTile (tile=2048) | 2 | 0.0100 | 0.0097-0.0102 | 52.7 | 56.6 | 1.31x |
| hand CUDA, one kernel per op | 5 | 0.0173 | 0.0168-0.0184 | 30.3 | 32.6 | 2.28x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0181 | 0.0177-0.0191 | 29.0 | 31.2 | 2.38x |
| PyTorch eager | 5 | 0.0229 | 0.0224-0.0246 | 22.9 | 24.6 | 3.02x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1216 | 0.1215-0.1217 | 4.3 | 4.6 | 16.03x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0103 | 0.0101-0.0105 | 814.1 | 73.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0104 | 0.0103-0.0106 | 804.1 | 72.4 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0112 | 0.0111-0.0115 | 745.8 | 67.1 | 1.09x |
| torch.compile | - | 0.0115 | 0.0114-0.0121 | 730.2 | 65.7 | 1.11x |
| cuTile (tile=2048) | 2 | 0.0143 | 0.0141-0.0145 | 588.4 | 53.0 | 1.38x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0274 | 0.0268-0.0279 | 305.9 | 27.5 | 2.66x |
| PyTorch eager | 5 | 0.0288 | 0.0279-0.0301 | 291.6 | 26.3 | 2.79x |
| hand CUDA, one kernel per op | 5 | 0.0348 | 0.0343-0.0354 | 241.2 | 21.7 | 3.38x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8464 | 1.8462-1.8467 | 4.5 | 0.4 | 179.19x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0500 | 0.0498-0.0507 | 2683.5 | 92.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0509 | 0.0506-0.0516 | 2634.6 | 91.0 | 1.02x |
| torch.compile | - | 0.0514 | 0.0509-0.0521 | 2613.3 | 90.3 | 1.03x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 2 | 0.0517 | 0.0511-0.0524 | 2597.9 | 89.7 | 1.03x |
| cuTile (tile=2048) | 2 | 0.0914 | 0.0907-0.0923 | 1468.6 | 50.7 | 1.83x |
| PyTorch eager | 5 | 0.2876 | 0.2866-0.2893 | 466.7 | 16.1 | 5.75x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2901 | 0.2891-0.2913 | 462.6 | 16.0 | 5.80x |
| hand CUDA, one kernel per op | 5 | 0.3155 | 0.3148-0.3164 | 425.4 | 14.7 | 6.31x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.1783 | 0.1775-0.1793 | 3010.7 | 103.3 | 1.00x |
| hand CUDA, best fused | 1 | 0.1810 | 0.1802-0.1814 | 2966.8 | 101.8 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1828 | 0.1820-0.1835 | 2937.2 | 100.8 | 1.03x |
| torch.compile | - | 0.1849 | 0.1842-0.1856 | 2903.1 | 99.6 | 1.04x |
| cuTile (tile=2048) | 2 | 0.3372 | 0.3356-0.3389 | 1592.2 | 54.6 | 1.89x |
| PyTorch eager | 5 | 1.0793 | 1.0776-1.0808 | 497.4 | 17.1 | 6.05x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1296 | 1.1282-1.1311 | 475.3 | 16.3 | 6.33x |
| hand CUDA, one kernel per op | 5 | 1.1988 | 1.1978-1.1998 | 447.8 | 15.4 | 6.72x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0103 | 0.0101-0.0105 | 76.3 | 82.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0105 | 0.0103-0.0108 | 74.7 | 80.2 | 1.02x |
| torch.compile | - | 0.0112 | 0.0105-0.0119 | 70.4 | 75.6 | 1.08x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0112 | 0.0107-0.0119 | 70.4 | 75.6 | 1.08x |
| cuTile (tile=2048) | 4 | 0.0123 | 0.0120-0.0130 | 64.0 | 68.8 | 1.19x |
| hand CUDA, one kernel per op | 4 | 0.0154 | 0.0145-0.0163 | 51.1 | 54.9 | 1.49x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0160 | 0.0149-0.0167 | 49.2 | 52.8 | 1.55x |
| PyTorch eager | 4 | 0.0273 | 0.0269-0.0276 | 28.8 | 30.9 | 2.65x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1260 | 0.1258-0.1263 | 6.2 | 6.7 | 12.23x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0135 | 0.0129-0.0142 | 931.8 | 83.9 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0136 | 0.0133-0.0139 | 925.2 | 83.3 | 1.01x |
| hand CUDA, best fused | 2 | 0.0136 | 0.0133-0.0139 | 925.2 | 83.3 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0136 | 0.0130-0.0144 | 923.0 | 83.1 | 1.01x |
| cuTile (tile=2048) | 4 | 0.0176 | 0.0172-0.0183 | 714.9 | 64.4 | 1.30x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0189 | 0.0184-0.0196 | 665.3 | 59.9 | 1.40x |
| PyTorch eager | 4 | 0.0230 | 0.0223-0.0237 | 546.9 | 49.2 | 1.70x |
| hand CUDA, one kernel per op | 4 | 0.0246 | 0.0239-0.0253 | 512.0 | 46.1 | 1.82x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8552 | 1.8550-1.8554 | 6.8 | 0.6 | 137.38x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0718 | 0.0709-0.0728 | 2803.7 | 96.9 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0738 | 0.0726-0.0748 | 2728.9 | 94.3 | 1.03x |
| hand CUDA, best fused | 2 | 0.0738 | 0.0729-0.0743 | 2728.3 | 94.3 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0740 | 0.0733-0.0745 | 2718.9 | 93.9 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0792 | 0.0782-0.0803 | 2541.0 | 87.8 | 1.10x |
| PyTorch eager | 4 | 0.0904 | 0.0897-0.0912 | 2227.5 | 77.0 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0905 | 0.0895-0.0917 | 2223.9 | 76.8 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1225 | 0.1218-0.1234 | 1644.0 | 56.8 | 1.71x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5365 | 29.5360-29.5370 | 6.8 | 0.2 | 411.33x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2704 | 0.2691-0.2716 | 2977.9 | 102.2 | 1.00x |
| torch.compile | - | 0.2710 | 0.2694-0.2724 | 2971.9 | 102.0 | 1.00x |
| hand CUDA, best fused | 2 | 0.2763 | 0.2751-0.2772 | 2914.7 | 100.0 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2793 | 0.2781-0.2801 | 2883.3 | 98.9 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2844 | 0.2830-0.2855 | 2831.8 | 97.2 | 1.05x |
| PyTorch eager | 4 | 0.3138 | 0.3128-0.3147 | 2566.2 | 88.0 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3238 | 0.3229-0.3248 | 2487.2 | 85.3 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4644 | 0.4631-0.4654 | 1734.0 | 59.5 | 1.72x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.1540 | 118.1510-118.1580 | 6.8 | 0.2 | 436.91x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (Triton (best of its configs)).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0100 | 0.0098-0.0103 | 78.3 | 84.1 | 1.00x |
| hand CUDA, best fused | 2 | 0.0101 | 0.0099-0.0102 | 78.0 | 83.8 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0103 | 0.0101-0.0105 | 76.3 | 82.0 | 1.03x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0111 | 0.0110-0.0113 | 70.8 | 76.1 | 1.11x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0112 | 0.0105-0.0119 | 70.5 | 75.8 | 1.11x |
| torch.compile | - | 0.0114 | 0.0105-0.0119 | 69.0 | 74.2 | 1.13x |
| cuTile (tile=2048) | 4 | 0.0123 | 0.0119-0.0130 | 64.0 | 68.8 | 1.22x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0133 | 0.0126-0.0139 | 58.9 | 63.3 | 1.33x |
| hand CUDA, one kernel per op | 8 | 0.0248 | 0.0239-0.0256 | 31.7 | 34.0 | 2.47x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0260 | 0.0251-0.0268 | 30.3 | 32.5 | 2.59x |
| PyTorch eager | 8 | 0.0325 | 0.0319-0.0330 | 24.2 | 26.0 | 3.24x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1276 | 0.1269-0.1281 | 6.2 | 6.6 | 12.69x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.32x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0134 | 0.0132-0.0137 | 938.5 | 84.5 | 1.00x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0137 | 0.0135-0.0141 | 920.9 | 82.9 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0138 | 0.0130-0.0145 | 914.5 | 82.3 | 1.03x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0138 | 0.0135-0.0141 | 912.3 | 82.1 | 1.03x |
| torch.compile | - | 0.0141 | 0.0133-0.0148 | 889.6 | 80.1 | 1.05x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0146 | 0.0144-0.0148 | 860.4 | 77.5 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0176 | 0.0172-0.0184 | 713.6 | 64.2 | 1.32x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0184 | 0.0177-0.0190 | 683.9 | 61.6 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0379 | 0.0364-0.0391 | 331.8 | 29.9 | 2.83x |
| PyTorch eager | 8 | 0.0474 | 0.0468-0.0480 | 265.7 | 23.9 | 3.53x |
| hand CUDA, one kernel per op | 8 | 0.0487 | 0.0471-0.0496 | 258.2 | 23.2 | 3.63x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8588 | 1.8581-1.8596 | 6.8 | 0.6 | 138.64x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.37x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.0706 | 0.0698-0.0711 | 2852.0 | 98.5 | 1.00x |
| torch.compile | - | 0.0721 | 0.0712-0.0733 | 2791.9 | 96.4 | 1.02x |
| hand CUDA, best fused | 2 | 0.0722 | 0.0715-0.0728 | 2788.8 | 96.3 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.0730 | 0.0723-0.0736 | 2758.2 | 95.3 | 1.03x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0735 | 0.0725-0.0742 | 2740.2 | 94.7 | 1.04x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0738 | 0.0729-0.0748 | 2727.7 | 94.2 | 1.05x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1229 | 0.1220-0.1240 | 1638.4 | 56.6 | 1.74x |
| cuTile (tile=2048) | 4 | 0.1232 | 0.1224-0.1243 | 1634.1 | 56.5 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3772 | 0.3754-0.3786 | 533.7 | 18.4 | 5.34x |
| PyTorch eager | 8 | 0.4159 | 0.4149-0.4168 | 484.1 | 16.7 | 5.89x |
| hand CUDA, one kernel per op | 8 | 0.4386 | 0.4374-0.4398 | 459.0 | 15.9 | 6.21x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.70x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2703 | 0.2689-0.2714 | 2979.8 | 102.2 | 1.00x |
| torch.compile | - | 0.2716 | 0.2703-0.2727 | 2965.2 | 101.7 | 1.00x |
| hand CUDA, best fused | 2 | 0.2747 | 0.2739-0.2755 | 2931.4 | 100.6 | 1.02x |
| hand CUDA, best fused, output pass in reverse order (post-hoc 2) | 2 | 0.2762 | 0.2750-0.2770 | 2916.1 | 100.0 | 1.02x |
| CUDA Hammer, rematerialization, output pass in reverse order (post-hoc 2) | 2 | 0.2798 | 0.2787-0.2806 | 2878.1 | 98.7 | 1.04x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.2815 | 0.2804-0.2824 | 2861.1 | 98.2 | 1.04x |
| cuTile (tile=2048) | 4 | 0.4702 | 0.4688-0.4714 | 1712.8 | 58.8 | 1.74x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4723 | 0.4708-0.4739 | 1705.2 | 58.5 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4382 | 1.4349-1.4412 | 559.9 | 19.2 | 5.32x |
| PyTorch eager | 8 | 1.5615 | 1.5603-1.5632 | 515.7 | 17.7 | 5.78x |
| hand CUDA, one kernel per op | 8 | 1.6786 | 1.6766-1.6802 | 479.8 | 16.5 | 6.21x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.75x the fastest external system (Triton (best of its configs)).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0660 | hand CUDA, best fused | 0.0659 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0660 | CUDA Hammer, no fusion, v2 backend | 0.4651 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0660 | CUDA Hammer, fusion + Chapter 18 backend | 0.0872 | 0.76x | PASS |
| C4 | chain8 | 16777216 | no | 0.0660 | Triton (best of its configs) | 0.0652 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0660 | torch.compile | 0.0652 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0660 | cuTile | 0.0652 | 1.01x | PASS |
| C1 | sumchain | 16777216 | no | 0.0509 | hand CUDA, best fused | 0.0500 | 1.02x | PASS |
| C2 | sumchain | 16777216 | no | 0.0509 | CUDA Hammer, no fusion, v2 backend | 0.2901 | 0.18x | PASS |
| C3 | sumchain | 16777216 | no | 0.0509 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0509 | Triton (best of its configs) | 0.0517 | 0.99x | PASS |
| C5 | sumchain | 16777216 | no | 0.0509 | torch.compile | 0.0514 | 0.99x | PASS |
| C6 | sumchain | 16777216 | no | 0.0509 | cuTile | 0.0914 | 0.56x | PASS |
| C1 | meancenter | 16777216 | no | 0.0740 | hand CUDA, best fused | 0.0738 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0740 | CUDA Hammer, no fusion, v2 backend | 0.0792 | 0.93x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0740 | CUDA Hammer, fusion + Chapter 18 backend | 29.5365 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0740 | Triton (best of its configs) | 0.0738 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0740 | torch.compile | 0.0718 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0740 | cuTile | 0.1225 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1229 | hand CUDA, best fused | 0.0722 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1229 | CUDA Hammer, no fusion, v2 backend | 0.3772 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1229 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1229 | Triton (best of its configs) | 0.0738 | 1.66x | FAIL |
| C5 | diamond | 16777216 | no | 0.1229 | torch.compile | 0.0721 | 1.70x | FAIL |
| C6 | diamond | 16777216 | no | 0.1229 | cuTile | 0.1232 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2709 | hand CUDA, best fused | 0.2693 | 1.01x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2709 | CUDA Hammer, no fusion, v2 backend | 1.8104 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2709 | CUDA Hammer, fusion + Chapter 18 backend | 0.3360 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2709 | Triton (best of its configs) | 0.2621 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2709 | torch.compile | 0.2583 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2709 | cuTile | 0.2626 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1828 | hand CUDA, best fused | 0.1810 | 1.01x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1828 | CUDA Hammer, no fusion, v2 backend | 1.1296 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1828 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1828 | Triton (best of its configs) | 0.1783 | 1.03x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1828 | torch.compile | 0.1849 | 0.99x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1828 | cuTile | 0.3372 | 0.54x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2793 | hand CUDA, best fused | 0.2763 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2793 | CUDA Hammer, no fusion, v2 backend | 0.2844 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2793 | CUDA Hammer, fusion + Chapter 18 backend | 118.1540 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2793 | Triton (best of its configs) | 0.2704 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2793 | torch.compile | 0.2710 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2793 | cuTile | 0.4644 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4723 | hand CUDA, best fused | 0.2747 | 1.72x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4723 | CUDA Hammer, no fusion, v2 backend | 1.4382 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4723 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4723 | Triton (best of its configs) | 0.2703 | 1.75x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4723 | torch.compile | 0.2716 | 1.74x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4723 | cuTile | 0.4702 | 1.00x | PASS |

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
| chain8 | 65536 | 0.5 |
| sumchain | 65536 | 0.4 |
| meancenter | 65536 | 0.4 |
| diamond | 65536 | 0.5 |
| chain8 | 1048576 | 0.5 |
| sumchain | 1048576 | 0.4 |
| meancenter | 1048576 | 0.4 |
| diamond | 1048576 | 0.4 |
| chain8 | 16777216 | 0.6 |
| sumchain | 16777216 | 0.6 |
| meancenter | 16777216 | 0.4 |
| diamond | 16777216 | 0.4 |
| chain8 | 67108864 | 0.5 |
| sumchain | 67108864 | 0.4 |
| meancenter | 67108864 | 0.4 |
| diamond | 67108864 | 0.4 |

### C8 (post-hoc, registered after the first H100 results): rematerialization closes the diamond gap

Diamond only: the rematerialization pass changes no other workload (the generator proves each plan identical to `fused_v2`). C1-C7 above are unchanged and keep their verdicts. A pass here is evidence that the diagnosis was right, not a pre-registered win.

| n | decisive | remat ms | comparison | comparison ms | ratio | verdict |
|---:|:-:|---:|---|---:|---:|---|
| 16777216 | no | 0.0735 | hand CUDA, best fused | 0.0722 | 1.02x | PASS |
| 16777216 | no | 0.0735 | Triton (best of its configs) | 0.0738 | 1.00x | PASS |
| 16777216 | no | 0.0735 | torch.compile | 0.0721 | 1.02x | PASS |
| 16777216 | no | 0.0735 | CUDA Hammer, fusion + v2 backend | 0.1229 | 0.60x | PASS |
| 67108864 | yes | 0.2815 | hand CUDA, best fused | 0.2747 | 1.02x | PASS |
| 67108864 | yes | 0.2815 | Triton (best of its configs) | 0.2703 | 1.04x | PASS |
| 67108864 | yes | 0.2815 | torch.compile | 0.2716 | 1.04x | PASS |
| 67108864 | yes | 0.2815 | CUDA Hammer, fusion + v2 backend | 0.4723 | 0.60x | PASS |

| claim | statement | overall (decisive rows only) |
|---|---|---|
| C8 (post-hoc) | diamond with rematerialization reaches parity with hand CUDA, Triton and torch.compile and beats diamond without it | PASS (4 of 4 required rows) |

### C9 (post-hoc 2, registered after the post-hoc H100 run): a reverse-order output pass

Diamond only. The only change is the order in which the output kernels visit elements; every element is computed from the same inputs by the same arithmetic. The hand-CUDA twin gets the same change, so the like-for-like rows compare the same trick. C1-C8 above are unchanged. A saving that is consistent with an L2 effect is an inference from timings, not a measurement of the cache.

| n | decisive | comparison | remat_rev ms | comparison ms | ratio | role | verdict |
|---:|:-:|---|---:|---:|---:|---|---|
| 16777216 | no | remat_rev vs remat (does the order help Hammer?) | 0.0730 | 0.0735 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 16777216 | no | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.0730 | 0.0706 | 1.03x | information | information only |
| 16777216 | no | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.0730 | 0.0722 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs remat (does the order help Hammer?) | 0.2798 | 0.2815 | 0.99x | decides (a) | UNDECIDED (positive gain below the registered 1.5% floor) |
| 67108864 | yes | remat_rev vs hand_fused_rev (same trick in hand CUDA) | 0.2798 | 0.2762 | 1.01x | information | information only |
| 67108864 | yes | remat_rev vs the ORIGINAL hand_fused (not like for like) | 0.2798 | 0.2747 | 1.02x | information | information only |

| quantity | n = 2^24 | n = 2^26 | 2^26 / 2^24 | verdict |
|---|---:|---:|---:|---|
| Hammer: t(remat) - t(remat_rev), ms | 0.0005 | 0.0017 | - | UNDECIDED (decisive gain below the registered 1.5% floor) |
| control, hand CUDA: t(hand_fused) - t(hand_fused_rev), ms | 0.0016 | -0.0014 | - | no saving at one of the sizes |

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
| cublaslt_tf32(fused) | tf32 | 0.0196 | 109834 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0236 | 91180 | - | 83.0 |
| cutlass_tf32(fused) | tf32 | 0.0348 | 61681 | - | 56.2 |
| cublaslt_fp32(fused) | fp32 | 0.0631 | 34014 | 100.0 | 31.0 |
| cublas_sgemm+epilogue | fp32 | 0.0679 | 31625 | 93.0 | 28.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1116 | 19251 | 56.6 | 17.5 |
| cutlass_simt_fp32(fused) | fp32 | 0.1146 | 18746 | 55.1 | 17.1 |
| hammer_t128x64 | fp32 | 0.2392 | 8979 | 26.4 | 8.2 |
| hammer_t64x64 | fp32 | 0.2406 | 8925 | 26.2 | 8.1 |
| hammer_t128x128 | fp32 | 0.2792 | 7691 | 22.6 | 7.0 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.4% of the best correct FP32 system and 8.2% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 56.6% of the best correct FP32 system and 17.5% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0525 | 327161 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0623 | 275743 | - | 84.3 |
| cutlass_tf32(fused) | tf32 | 0.0907 | 189439 | - | 57.9 |
| cublaslt_fp32(fused) | fp32 | 0.3487 | 49263 | 100.0 | 15.1 |
| cublas_sgemm+epilogue | fp32 | 0.3554 | 48341 | 98.1 | 14.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4095 | 41953 | 85.2 | 12.8 |
| cutlass_simt_fp32(fused) | fp32 | 0.4245 | 40467 | 82.1 | 12.4 |
| hammer_t128x128 | fp32 | 0.6964 | 24668 | 50.1 | 7.5 |
| hammer_t128x64 | fp32 | 1.0426 | 16478 | 33.4 | 5.0 |
| hammer_t64x64 | fp32 | 1.0587 | 16227 | 32.9 | 5.0 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 50.1% of the best correct FP32 system and 7.5% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 85.2% of the best correct FP32 system and 12.8% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3481 | 394794 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3969 | 346285 | - | 87.7 |
| cutlass_tf32(fused) | tf32 | 0.6514 | 210993 | - | 53.4 |
| cublaslt_fp32(fused) | fp32 | 2.6369 | 52122 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6947 | 51003 | 97.9 | 12.9 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1641 | 43437 | 83.3 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3852 | 40600 | 77.9 | 10.3 |
| hammer_t128x128 | fp32 | 5.4742 | 25107 | 48.2 | 6.4 |
| hammer_t128x64 | fp32 | 7.9388 | 17312 | 33.2 | 4.4 |
| hammer_t64x64 | fp32 | 8.1293 | 16907 | 32.4 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.2% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 83.3% of the best correct FP32 system and 11.0% of the best correct system overall.


