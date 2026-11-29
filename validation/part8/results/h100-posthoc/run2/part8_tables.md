### Device

- CUDA harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "spin_ns": 300000, "flush": "read"}
- Python harness: NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 100, "warmup": 10, "l2_flush": true, "flush": "read", "spin_cycles": 597297, "tolerance": 2e-05, "probe_n": 2048}
- versions: {"python": "3.12.3", "torch": "2.8.0+cu128", "torch_cuda": "12.8", "triton": "3.4.0", "triton_error": null, "cutile_error": null}

Achievable bandwidth (best of three float4 copy variants in the same run; a read-only kernel can exceed it): n=65536: 94 GB/s, n=1048576: 1111 GB/s, n=16777216: 2917 GB/s, n=67108864: 2909 GB/s

### chain8 -- 8 elementwise ops (3 floats/elem is the minimum traffic)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0055 | 0.0053-0.0056 | 142.9 | 151.7 | 1.00x |
| torch.compile | - | 0.0055 | 0.0053-0.0057 | 142.1 | 150.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0057 | 0.0057-0.0059 | 137.3 | 145.8 | 1.04x |
| hand CUDA, best fused | 1 | 0.0057 | 0.0057-0.0058 | 137.3 | 145.8 | 1.04x |
| cuTile (tile=2048) | 1 | 0.0059 | 0.0057-0.0061 | 133.6 | 141.8 | 1.07x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0060 | 0.0057-0.0060 | 132.1 | 140.3 | 1.08x |
| hand CUDA, one kernel per op | 8 | 0.0225 | 0.0219-0.0233 | 35.0 | 37.2 | 4.08x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0236 | 0.0228-0.0244 | 33.3 | 35.4 | 4.28x |
| PyTorch eager | 8 | 0.0238 | 0.0233-0.0242 | 33.1 | 35.2 | 4.32x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.04x the fastest external system (Triton (best of its configs)).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| cuTile (tile=2048) | 1 | 0.0087 | 0.0085-0.0088 | 1451.0 | 130.6 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0087 | 0.0085-0.0089 | 1445.6 | 130.1 | 1.00x |
| torch.compile | - | 0.0087 | 0.0086-0.0089 | 1440.4 | 129.7 | 1.01x |
| hand CUDA, best fused | 1 | 0.0088 | 0.0087-0.0090 | 1424.7 | 128.3 | 1.02x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0089 | 0.0088-0.0091 | 1409.4 | 126.9 | 1.03x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0101 | 0.0100-0.0104 | 1240.4 | 111.7 | 1.17x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0366 | 0.0361-0.0371 | 343.4 | 30.9 | 4.23x |
| PyTorch eager | 8 | 0.0392 | 0.0385-0.0399 | 321.4 | 28.9 | 4.51x |
| hand CUDA, one kernel per op | 8 | 0.0424 | 0.0420-0.0432 | 296.5 | 26.7 | 4.89x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (cuTile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0646 | 0.0641-0.0653 | 3116.9 | 106.9 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.0648 | 0.0642-0.0653 | 3105.4 | 106.5 | 1.00x |
| cuTile (tile=2048) | 1 | 0.0652 | 0.0644-0.0656 | 3090.1 | 105.9 | 1.01x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0654 | 0.0646-0.0658 | 3079.5 | 105.6 | 1.01x |
| hand CUDA, best fused | 1 | 0.0655 | 0.0647-0.0658 | 3075.0 | 105.4 | 1.01x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.0870 | 0.0864-0.0873 | 2314.7 | 79.4 | 1.35x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.4635 | 0.4616-0.4652 | 434.4 | 14.9 | 7.18x |
| PyTorch eager | 8 | 0.4681 | 0.4669-0.4695 | 430.1 | 14.7 | 7.25x |
| hand CUDA, one kernel per op | 8 | 0.5218 | 0.5205-0.5227 | 385.8 | 13.2 | 8.08x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2580 | 0.2573-0.2589 | 3121.3 | 107.3 | 1.00x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 1 | 0.2621 | 0.2611-0.2630 | 3072.8 | 105.6 | 1.02x |
| cuTile (tile=2048) | 1 | 0.2623 | 0.2613-0.2630 | 3069.8 | 105.5 | 1.02x |
| hand CUDA, best fused | 1 | 0.2696 | 0.2685-0.2707 | 2987.4 | 102.7 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.2701 | 0.2691-0.2715 | 2981.7 | 102.5 | 1.05x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.3349 | 0.3346-0.3354 | 2404.8 | 82.7 | 1.30x |
| PyTorch eager | 8 | 1.7994 | 1.7975-1.8010 | 447.6 | 15.4 | 6.97x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.8134 | 1.8092-1.8169 | 444.1 | 15.3 | 7.03x |
| hand CUDA, one kernel per op | 8 | 2.0070 | 2.0058-2.0081 | 401.3 | 13.8 | 7.78x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile).

### sumchain -- sum(relu(a*c+a)*c) (2 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0075 | 0.0074-0.0077 | 70.0 | 74.4 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0077 | 0.0077-0.0079 | 68.0 | 72.2 | 1.03x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0088 | 0.0085-0.0090 | 59.8 | 63.5 | 1.17x |
| torch.compile | - | 0.0095 | 0.0093-0.0097 | 55.4 | 58.8 | 1.26x |
| cuTile (tile=2048) | 2 | 0.0096 | 0.0095-0.0098 | 54.8 | 58.2 | 1.28x |
| hand CUDA, one kernel per op | 5 | 0.0174 | 0.0168-0.0182 | 30.1 | 31.9 | 2.33x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0179 | 0.0175-0.0187 | 29.3 | 31.1 | 2.39x |
| PyTorch eager | 5 | 0.0215 | 0.0212-0.0233 | 24.3 | 25.9 | 2.88x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 0.1216 | 0.1216-0.1218 | 4.3 | 4.6 | 16.24x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0102 | 0.0101-0.0104 | 819.2 | 73.7 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0103 | 0.0102-0.0106 | 811.6 | 73.1 | 1.01x |
| Triton (best of its configs) (BLOCK=2048,warps=4) | 2 | 0.0110 | 0.0108-0.0112 | 762.0 | 68.6 | 1.08x |
| torch.compile | - | 0.0113 | 0.0111-0.0115 | 742.6 | 66.9 | 1.10x |
| cuTile (tile=2048) | 2 | 0.0142 | 0.0140-0.0144 | 590.4 | 53.2 | 1.39x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.0269 | 0.0262-0.0276 | 311.3 | 28.0 | 2.63x |
| PyTorch eager | 5 | 0.0280 | 0.0273-0.0298 | 299.3 | 26.9 | 2.74x |
| hand CUDA, one kernel per op | 5 | 0.0344 | 0.0339-0.0351 | 244.1 | 22.0 | 3.36x |
| CUDA Hammer, fusion + Chapter 18 backend | 1 | 1.8475 | 1.8472-1.8477 | 4.5 | 0.4 | 180.42x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.0493 | 0.0491-0.0501 | 2721.8 | 93.3 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.0499 | 0.0497-0.0501 | 2690.4 | 92.2 | 1.01x |
| torch.compile | - | 0.0505 | 0.0500-0.0512 | 2659.7 | 91.2 | 1.02x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.0516 | 0.0512-0.0523 | 2598.7 | 89.1 | 1.05x |
| cuTile (tile=2048) | 2 | 0.0901 | 0.0896-0.0907 | 1488.9 | 51.0 | 1.83x |
| PyTorch eager | 5 | 0.2870 | 0.2857-0.2889 | 467.6 | 16.0 | 5.82x |
| CUDA Hammer, no fusion, v2 backend | 5 | 0.2888 | 0.2875-0.2904 | 464.8 | 15.9 | 5.86x |
| hand CUDA, one kernel per op | 5 | 0.3151 | 0.3144-0.3158 | 425.9 | 14.6 | 6.39x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.01x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 1 | 0.1772 | 0.1764-0.1777 | 3029.5 | 104.1 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 2 | 0.1775 | 0.1768-0.1781 | 3024.6 | 104.0 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 1 | 0.1799 | 0.1790-0.1805 | 2984.2 | 102.6 | 1.02x |
| torch.compile | - | 0.1804 | 0.1796-0.1810 | 2976.5 | 102.3 | 1.02x |
| cuTile (tile=2048) | 2 | 0.3368 | 0.3355-0.3379 | 1593.9 | 54.8 | 1.90x |
| PyTorch eager | 5 | 1.0775 | 1.0757-1.0793 | 498.3 | 17.1 | 6.08x |
| CUDA Hammer, no fusion, v2 backend | 5 | 1.1261 | 1.1225-1.1290 | 476.8 | 16.4 | 6.35x |
| hand CUDA, one kernel per op | 5 | 1.1970 | 1.1961-1.1980 | 448.5 | 15.4 | 6.75x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused).

### meancenter -- y = x - mean(x) (3 floats/elem)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0101 | 0.0099-0.0104 | 77.8 | 82.6 | 1.00x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0103 | 0.0101-0.0106 | 76.1 | 80.8 | 1.02x |
| torch.compile | - | 0.0108 | 0.0100-0.0116 | 73.0 | 77.6 | 1.06x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0110 | 0.0103-0.0116 | 71.4 | 75.9 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0119 | 0.0114-0.0128 | 66.2 | 70.4 | 1.17x |
| hand CUDA, one kernel per op | 4 | 0.0151 | 0.0144-0.0156 | 52.1 | 55.3 | 1.49x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0154 | 0.0146-0.0160 | 51.1 | 54.3 | 1.52x |
| PyTorch eager | 4 | 0.0264 | 0.0260-0.0269 | 29.7 | 31.6 | 2.62x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 0.1257 | 0.1254-0.1259 | 6.3 | 6.6 | 12.43x |

Verdict (mechanical): CUDA Hammer fused ranks 2 of 7 among correct external systems plus itself; its time is 1.02x the fastest external system (hand CUDA, best fused); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0130 | 0.0123-0.0137 | 966.1 | 87.0 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0135 | 0.0127-0.0140 | 934.0 | 84.1 | 1.03x |
| hand CUDA, best fused | 2 | 0.0135 | 0.0133-0.0138 | 931.8 | 83.9 | 1.04x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0137 | 0.0133-0.0140 | 920.9 | 82.9 | 1.05x |
| cuTile (tile=2048) | 4 | 0.0171 | 0.0167-0.0180 | 734.3 | 66.1 | 1.32x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0187 | 0.0181-0.0193 | 674.5 | 60.7 | 1.43x |
| PyTorch eager | 4 | 0.0227 | 0.0219-0.0233 | 553.4 | 49.8 | 1.75x |
| hand CUDA, one kernel per op | 4 | 0.0242 | 0.0236-0.0248 | 520.1 | 46.8 | 1.86x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 1.8562 | 1.8560-1.8566 | 6.8 | 0.6 | 142.52x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.05x the fastest external system (torch.compile); the p10-p90 spreads overlap, so the ordering is within measurement noise.

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0714 | 0.0705-0.0724 | 2818.8 | 96.6 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0732 | 0.0722-0.0744 | 2748.6 | 94.2 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.0732 | 0.0725-0.0739 | 2748.6 | 94.2 | 1.03x |
| hand CUDA, best fused | 2 | 0.0733 | 0.0726-0.0739 | 2746.2 | 94.2 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.0780 | 0.0774-0.0790 | 2579.5 | 88.4 | 1.09x |
| PyTorch eager | 4 | 0.0897 | 0.0887-0.0903 | 2244.9 | 77.0 | 1.26x |
| hand CUDA, one kernel per op | 4 | 0.0900 | 0.0891-0.0909 | 2235.8 | 76.7 | 1.26x |
| cuTile (tile=2048) | 4 | 0.1216 | 0.1206-0.1225 | 1656.1 | 56.8 | 1.70x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 29.5509 | 29.5495-29.5541 | 6.8 | 0.2 | 413.74x |

Verdict (mechanical): CUDA Hammer fused ranks 3 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2682 | 0.2672-0.2694 | 3002.4 | 103.2 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.2703 | 0.2686-0.2713 | 2979.6 | 102.4 | 1.01x |
| hand CUDA, best fused | 2 | 0.2757 | 0.2748-0.2765 | 2920.8 | 100.4 | 1.03x |
| CUDA Hammer, fusion + v2 backend | 2 | 0.2775 | 0.2765-0.2783 | 2902.0 | 99.8 | 1.03x |
| CUDA Hammer, no fusion, v2 backend | 4 | 0.2820 | 0.2809-0.2838 | 2855.5 | 98.2 | 1.05x |
| PyTorch eager | 4 | 0.3116 | 0.3107-0.3125 | 2584.7 | 88.8 | 1.16x |
| hand CUDA, one kernel per op | 4 | 0.3228 | 0.3219-0.3235 | 2494.4 | 85.7 | 1.20x |
| cuTile (tile=2048) | 4 | 0.4635 | 0.4622-0.4648 | 1737.6 | 59.7 | 1.73x |
| CUDA Hammer, fusion + Chapter 18 backend | 2 | 118.2100 | 118.2020-118.2170 | 6.8 | 0.2 | 440.71x |

Verdict (mechanical): CUDA Hammer fused ranks 4 of 7 among correct external systems plus itself; its time is 1.03x the fastest external system (torch.compile).

### diamond -- Chapter 16's graph, t5 feeds both the sum and the output (3 floats/elem if t5 is recomputed, 5 if it is stored)

**n = 65536**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0099 | 0.0097-0.0101 | 79.3 | 84.2 | 1.00x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0102 | 0.0100-0.0104 | 77.3 | 82.1 | 1.03x |
| torch.compile | - | 0.0108 | 0.0100-0.0116 | 73.0 | 77.6 | 1.09x |
| Triton (best of its configs) (BLOCK=1024,warps=4) | 3 | 0.0109 | 0.0103-0.0116 | 72.4 | 76.9 | 1.10x |
| cuTile (tile=2048) | 4 | 0.0118 | 0.0114-0.0126 | 66.7 | 70.8 | 1.19x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0132 | 0.0126-0.0137 | 59.8 | 63.5 | 1.33x |
| hand CUDA, one kernel per op | 8 | 0.0245 | 0.0234-0.0264 | 32.1 | 34.1 | 2.47x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0263 | 0.0242-0.0271 | 29.9 | 31.8 | 2.65x |
| PyTorch eager | 8 | 0.0308 | 0.0304-0.0313 | 25.5 | 27.1 | 3.11x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 0.1275 | 0.1270-0.1280 | 6.2 | 6.6 | 12.85x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.33x the fastest external system (hand CUDA, best fused).

**n = 1048576**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| hand CUDA, best fused | 2 | 0.0134 | 0.0131-0.0137 | 940.7 | 84.7 | 1.00x |
| Triton (best of its configs) (BLOCK=4096,warps=8) | 3 | 0.0134 | 0.0129-0.0142 | 936.2 | 84.3 | 1.00x |
| torch.compile | - | 0.0139 | 0.0130-0.0143 | 906.0 | 81.6 | 1.04x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0146 | 0.0143-0.0151 | 862.3 | 77.6 | 1.09x |
| cuTile (tile=2048) | 4 | 0.0170 | 0.0165-0.0179 | 740.5 | 66.7 | 1.27x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.0183 | 0.0175-0.0190 | 686.2 | 61.8 | 1.37x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.0378 | 0.0362-0.0386 | 333.0 | 30.0 | 2.83x |
| PyTorch eager | 8 | 0.0470 | 0.0457-0.0478 | 267.7 | 24.1 | 3.51x |
| hand CUDA, one kernel per op | 8 | 0.0484 | 0.0466-0.0494 | 259.9 | 23.4 | 3.62x |
| CUDA Hammer, fusion + Chapter 18 backend | 3 | 1.8601 | 1.8593-1.8608 | 6.8 | 0.6 | 139.06x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.37x the fastest external system (hand CUDA, best fused).

**n = 16777216**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.0715 | 0.0705-0.0725 | 2815.0 | 96.5 | 1.00x |
| hand CUDA, best fused | 2 | 0.0724 | 0.0716-0.0729 | 2782.6 | 95.4 | 1.01x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.0726 | 0.0719-0.0732 | 2774.0 | 95.1 | 1.01x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.0729 | 0.0719-0.0739 | 2761.8 | 94.7 | 1.02x |
| cuTile (tile=2048) | 4 | 0.1228 | 0.1220-0.1237 | 1638.8 | 56.2 | 1.72x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.1228 | 0.1219-0.1235 | 1638.8 | 56.2 | 1.72x |
| CUDA Hammer, no fusion, v2 backend | 8 | 0.3733 | 0.3705-0.3754 | 539.3 | 18.5 | 5.22x |
| PyTorch eager | 8 | 0.4146 | 0.4136-0.4155 | 485.6 | 16.6 | 5.80x |
| hand CUDA, one kernel per op | 8 | 0.4376 | 0.4364-0.4386 | 460.1 | 15.8 | 6.12x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.72x the fastest external system (torch.compile).

**n = 67108864**

| system | kernels | median ms | p10-p90 ms | useful GB/s | % of copy roof | time vs fastest |
|---|---:|---:|---:|---:|---:|---:|
| torch.compile | - | 0.2699 | 0.2686-0.2709 | 2984.2 | 102.6 | 1.00x |
| Triton (best of its configs) (BLOCK=8192,warps=8) | 3 | 0.2701 | 0.2691-0.2715 | 2981.0 | 102.5 | 1.00x |
| hand CUDA, best fused | 2 | 0.2752 | 0.2742-0.2760 | 2926.3 | 100.6 | 1.02x |
| CUDA Hammer, rematerialization + fusion + v2 backend (post-hoc) | 2 | 0.2796 | 0.2787-0.2806 | 2880.4 | 99.0 | 1.04x |
| cuTile (tile=2048) | 4 | 0.4701 | 0.4686-0.4713 | 1713.1 | 58.9 | 1.74x |
| CUDA Hammer, fusion + v2 backend | 3 | 0.4711 | 0.4693-0.4728 | 1709.5 | 58.8 | 1.75x |
| CUDA Hammer, no fusion, v2 backend | 8 | 1.4364 | 1.4310-1.4399 | 560.6 | 19.3 | 5.32x |
| PyTorch eager | 8 | 1.5590 | 1.5571-1.5606 | 516.6 | 17.8 | 5.78x |
| hand CUDA, one kernel per op | 8 | 1.6765 | 1.6740-1.6791 | 480.4 | 16.5 | 6.21x |

Verdict (mechanical): CUDA Hammer fused ranks 5 of 7 among correct external systems plus itself; its time is 1.75x the fastest external system (torch.compile).

### Claims C1-C6 (mechanical)

Decisive size: n >= 67108864. Smaller sizes (n >= 2^24) are shown for information and never decide a claim. Parity means at most 1.10x the comparison system's median; an overlapping p10-p90 range makes a strict faster-than claim UNDECIDED; parity uses the stated median threshold.

| claim | workload | n | decisive | Hammer ms | comparison | comparison ms | ratio | verdict |
|---|---|---:|:-:|---:|---|---:|---:|---|
| C1 | chain8 | 16777216 | no | 0.0654 | hand CUDA, best fused | 0.0655 | 1.00x | PASS |
| C2 | chain8 | 16777216 | no | 0.0654 | CUDA Hammer, no fusion, v2 backend | 0.4635 | 0.14x | PASS |
| C3 | chain8 | 16777216 | no | 0.0654 | CUDA Hammer, fusion + Chapter 18 backend | 0.0870 | 0.75x | PASS |
| C4 | chain8 | 16777216 | no | 0.0654 | Triton (best of its configs) | 0.0648 | 1.01x | PASS |
| C5 | chain8 | 16777216 | no | 0.0654 | torch.compile | 0.0646 | 1.01x | PASS |
| C6 | chain8 | 16777216 | no | 0.0654 | cuTile | 0.0652 | 1.00x | PASS |
| C1 | sumchain | 16777216 | no | 0.0499 | hand CUDA, best fused | 0.0493 | 1.01x | PASS |
| C2 | sumchain | 16777216 | no | 0.0499 | CUDA Hammer, no fusion, v2 backend | 0.2888 | 0.17x | PASS |
| C3 | sumchain | 16777216 | no | 0.0499 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 16777216 | no | 0.0499 | Triton (best of its configs) | 0.0516 | 0.97x | PASS |
| C5 | sumchain | 16777216 | no | 0.0499 | torch.compile | 0.0505 | 0.99x | PASS |
| C6 | sumchain | 16777216 | no | 0.0499 | cuTile | 0.0901 | 0.55x | PASS |
| C1 | meancenter | 16777216 | no | 0.0732 | hand CUDA, best fused | 0.0733 | 1.00x | PASS |
| C2 | meancenter | 16777216 | no | 0.0732 | CUDA Hammer, no fusion, v2 backend | 0.0780 | 0.94x | info only: PASS |
| C3 | meancenter | 16777216 | no | 0.0732 | CUDA Hammer, fusion + Chapter 18 backend | 29.5509 | 0.00x | PASS |
| C4 | meancenter | 16777216 | no | 0.0732 | Triton (best of its configs) | 0.0732 | 1.00x | PASS |
| C5 | meancenter | 16777216 | no | 0.0732 | torch.compile | 0.0714 | 1.03x | PASS |
| C6 | meancenter | 16777216 | no | 0.0732 | cuTile | 0.1216 | 0.60x | PASS |
| C1 | diamond | 16777216 | no | 0.1228 | hand CUDA, best fused | 0.0724 | 1.70x | FAIL |
| C2 | diamond | 16777216 | no | 0.1228 | CUDA Hammer, no fusion, v2 backend | 0.3733 | 0.33x | PASS |
| C3 | diamond | 16777216 | no | 0.1228 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 16777216 | no | 0.1228 | Triton (best of its configs) | 0.0729 | 1.69x | FAIL |
| C5 | diamond | 16777216 | no | 0.1228 | torch.compile | 0.0715 | 1.72x | FAIL |
| C6 | diamond | 16777216 | no | 0.1228 | cuTile | 0.1228 | 1.00x | PASS |
| C1 | chain8 | 67108864 | yes | 0.2701 | hand CUDA, best fused | 0.2696 | 1.00x | PASS |
| C2 | chain8 | 67108864 | yes | 0.2701 | CUDA Hammer, no fusion, v2 backend | 1.8134 | 0.15x | PASS |
| C3 | chain8 | 67108864 | yes | 0.2701 | CUDA Hammer, fusion + Chapter 18 backend | 0.3349 | 0.81x | PASS |
| C4 | chain8 | 67108864 | yes | 0.2701 | Triton (best of its configs) | 0.2621 | 1.03x | PASS |
| C5 | chain8 | 67108864 | yes | 0.2701 | torch.compile | 0.2580 | 1.05x | PASS |
| C6 | chain8 | 67108864 | yes | 0.2701 | cuTile | 0.2623 | 1.03x | PASS |
| C1 | sumchain | 67108864 | yes | 0.1799 | hand CUDA, best fused | 0.1772 | 1.02x | PASS |
| C2 | sumchain | 67108864 | yes | 0.1799 | CUDA Hammer, no fusion, v2 backend | 1.1261 | 0.16x | PASS |
| C3 | sumchain | 67108864 | yes | 0.1799 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | sumchain | 67108864 | yes | 0.1799 | Triton (best of its configs) | 0.1775 | 1.01x | PASS |
| C5 | sumchain | 67108864 | yes | 0.1799 | torch.compile | 0.1804 | 1.00x | PASS |
| C6 | sumchain | 67108864 | yes | 0.1799 | cuTile | 0.3368 | 0.53x | PASS |
| C1 | meancenter | 67108864 | yes | 0.2775 | hand CUDA, best fused | 0.2757 | 1.01x | PASS |
| C2 | meancenter | 67108864 | yes | 0.2775 | CUDA Hammer, no fusion, v2 backend | 0.2820 | 0.98x | info only: PASS |
| C3 | meancenter | 67108864 | yes | 0.2775 | CUDA Hammer, fusion + Chapter 18 backend | 118.2100 | 0.00x | PASS |
| C4 | meancenter | 67108864 | yes | 0.2775 | Triton (best of its configs) | 0.2703 | 1.03x | PASS |
| C5 | meancenter | 67108864 | yes | 0.2775 | torch.compile | 0.2682 | 1.03x | PASS |
| C6 | meancenter | 67108864 | yes | 0.2775 | cuTile | 0.4635 | 0.60x | PASS |
| C1 | diamond | 67108864 | yes | 0.4711 | hand CUDA, best fused | 0.2752 | 1.71x | FAIL |
| C2 | diamond | 67108864 | yes | 0.4711 | CUDA Hammer, no fusion, v2 backend | 1.4364 | 0.33x | PASS |
| C3 | diamond | 67108864 | yes | 0.4711 | CUDA Hammer, fusion + Chapter 18 backend | - | - | V1-FAILED (Chapter 18's plan did not produce a correct result: output differs from host reference) |
| C4 | diamond | 67108864 | yes | 0.4711 | Triton (best of its configs) | 0.2701 | 1.74x | FAIL |
| C5 | diamond | 67108864 | yes | 0.4711 | torch.compile | 0.2699 | 1.75x | FAIL |
| C6 | diamond | 67108864 | yes | 0.4711 | cuTile | 0.4701 | 1.00x | PASS |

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
| 16777216 | no | 0.0726 | hand CUDA, best fused | 0.0724 | 1.00x | PASS |
| 16777216 | no | 0.0726 | Triton (best of its configs) | 0.0729 | 1.00x | PASS |
| 16777216 | no | 0.0726 | torch.compile | 0.0715 | 1.01x | PASS |
| 16777216 | no | 0.0726 | CUDA Hammer, fusion + v2 backend | 0.1228 | 0.59x | PASS |
| 67108864 | yes | 0.2796 | hand CUDA, best fused | 0.2752 | 1.02x | PASS |
| 67108864 | yes | 0.2796 | Triton (best of its configs) | 0.2701 | 1.03x | PASS |
| 67108864 | yes | 0.2796 | torch.compile | 0.2699 | 1.04x | PASS |
| 67108864 | yes | 0.2796 | CUDA Hammer, fusion + v2 backend | 0.4711 | 0.59x | PASS |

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
| cublaslt_tf32(fused) | tf32 | 0.0181 | 118358 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0223 | 96282 | - | 81.3 |
| cutlass_tf32(fused) | tf32 | 0.0346 | 62138 | - | 52.5 |
| cublaslt_fp32(fused) | fp32 | 0.0629 | 34152 | 100.0 | 28.9 |
| cublas_sgemm+epilogue | fp32 | 0.0676 | 31760 | 93.0 | 26.8 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1109 | 19356 | 56.7 | 16.4 |
| cutlass_simt_fp32(fused) | fp32 | 0.1142 | 18808 | 55.1 | 15.9 |
| hammer_t128x64 | fp32 | 0.2383 | 9013 | 26.4 | 7.6 |
| hammer_t64x64 | fp32 | 0.2390 | 8984 | 26.3 | 7.6 |
| hammer_t128x128 | fp32 | 0.2757 | 7790 | 22.8 | 6.6 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.4% of the best correct FP32 system and 7.6% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 56.7% of the best correct FP32 system and 16.4% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0516 | 332840 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0619 | 277740 | - | 83.4 |
| cutlass_tf32(fused) | tf32 | 0.0908 | 189239 | - | 56.9 |
| cublaslt_fp32(fused) | fp32 | 0.3458 | 49683 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3549 | 48410 | 97.4 | 14.5 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4077 | 42134 | 84.8 | 12.7 |
| cutlass_simt_fp32(fused) | fp32 | 0.4235 | 40564 | 81.6 | 12.2 |
| hammer_t128x128 | fp32 | 0.6923 | 24817 | 50.0 | 7.5 |
| hammer_t128x64 | fp32 | 1.0375 | 16559 | 33.3 | 5.0 |
| hammer_t64x64 | fp32 | 1.0477 | 16398 | 33.0 | 4.9 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 50.0% of the best correct FP32 system and 7.5% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 84.8% of the best correct FP32 system and 12.7% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3488 | 393998 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3986 | 344811 | - | 87.5 |
| cutlass_tf32(fused) | tf32 | 0.6560 | 209500 | - | 53.2 |
| cublaslt_fp32(fused) | fp32 | 2.6380 | 52101 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6904 | 51084 | 98.0 | 13.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1664 | 43405 | 83.3 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3832 | 40624 | 78.0 | 10.3 |
| hammer_t128x128 | fp32 | 5.4597 | 25173 | 48.3 | 6.4 |
| hammer_t128x64 | fp32 | 7.8522 | 17503 | 33.6 | 4.4 |
| hammer_t64x64 | fp32 | 8.1202 | 16926 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.3% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 83.3% of the best correct FP32 system and 11.0% of the best correct system overall.


