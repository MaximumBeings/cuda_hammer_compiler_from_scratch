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


