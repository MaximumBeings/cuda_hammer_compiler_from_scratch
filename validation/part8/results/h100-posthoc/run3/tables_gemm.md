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


