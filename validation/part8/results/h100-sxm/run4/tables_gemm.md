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


