### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0189 | 113360 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0240 | 89598 | - | 79.0 |
| cutlass_tf32(fused) | tf32 | 0.0352 | 61064 | - | 53.9 |
| cublaslt_fp32(fused) | fp32 | 0.0636 | 33757 | 100.0 | 29.8 |
| cublas_sgemm+epilogue | fp32 | 0.0682 | 31492 | 93.3 | 27.8 |
| cutlass_simt_fp32(fused) | fp32 | 0.1148 | 18704 | 55.4 | 16.5 |
| hammer_t128x64 | fp32 | 0.2381 | 9019 | 26.7 | 8.0 |
| hammer_t64x64 | fp32 | 0.2395 | 8968 | 26.6 | 7.9 |
| hammer_t128x128 | fp32 | 0.2798 | 7676 | 22.7 | 6.8 |

Verdict (mechanical): best Hammer configuration (hammer_t128x64) reaches 26.7% of the best correct FP32 system and 8.0% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0521 | 329976 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0619 | 277453 | - | 84.1 |
| cutlass_tf32(fused) | tf32 | 0.0913 | 188178 | - | 57.0 |
| cublaslt_fp32(fused) | fp32 | 0.3476 | 49422 | 100.0 | 15.0 |
| cublas_sgemm+epilogue | fp32 | 0.3571 | 48115 | 97.4 | 14.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4258 | 40345 | 81.6 | 12.2 |
| hammer_t128x128 | fp32 | 0.6933 | 24781 | 50.1 | 7.5 |
| hammer_t128x64 | fp32 | 1.0372 | 16563 | 33.5 | 5.0 |
| hammer_t64x64 | fp32 | 1.0454 | 16434 | 33.3 | 5.0 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 50.1% of the best correct FP32 system and 7.5% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3510 | 391555 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.4006 | 343076 | - | 87.6 |
| cutlass_tf32(fused) | tf32 | 0.6555 | 209674 | - | 53.5 |
| cublaslt_fp32(fused) | fp32 | 2.6374 | 52112 | 100.0 | 13.3 |
| cublas_sgemm+epilogue | fp32 | 2.6919 | 51056 | 98.0 | 13.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3777 | 40690 | 78.1 | 10.4 |
| hammer_t128x128 | fp32 | 5.4693 | 25129 | 48.2 | 6.4 |
| hammer_t128x64 | fp32 | 7.8916 | 17416 | 33.4 | 4.4 |
| hammer_t64x64 | fp32 | 8.1424 | 16879 | 32.4 | 4.3 |

Verdict (mechanical): best Hammer configuration (hammer_t128x128) reaches 48.2% of the best correct FP32 system and 6.4% of the best correct system overall.


