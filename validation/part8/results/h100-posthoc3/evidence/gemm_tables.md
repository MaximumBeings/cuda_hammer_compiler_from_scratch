### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0184 | 116711 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0235 | 91305 | - | 78.2 |
| cutlass_tf32(fused) | tf32 | 0.0348 | 61624 | - | 52.8 |
| cublaslt_fp32(fused) | fp32 | 0.0636 | 33774 | 100.0 | 28.9 |
| cublas_sgemm+epilogue | fp32 | 0.0686 | 31286 | 92.6 | 26.8 |
| hammer_v2_t64x128 (post-hoc) | fp32 | 0.0881 | 24377 | 72.2 | 20.9 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1102 | 19480 | 57.7 | 16.7 |
| cutlass_simt_fp32(fused) | fp32 | 0.1144 | 18766 | 55.6 | 16.1 |
| hammer_t128x64 | fp32 | 0.2380 | 9024 | 26.7 | 7.7 |
| hammer_t64x64 | fp32 | 0.2381 | 9019 | 26.7 | 7.7 |
| hammer_t128x128 | fp32 | 0.2779 | 7728 | 22.9 | 6.6 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.7% of the best correct FP32 system and 7.7% of the best correct system overall.

Post-hoc kernel (Chapters 41–42, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t64x128 reaches 72.2% of the best correct FP32 system and 20.9% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0517 | 332222 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0623 | 275601 | - | 83.0 |
| cutlass_tf32(fused) | tf32 | 0.0898 | 191398 | - | 57.6 |
| cublaslt_fp32(fused) | fp32 | 0.3478 | 49390 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3564 | 48202 | 97.6 | 14.5 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4097 | 41933 | 84.9 | 12.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.4258 | 40348 | 81.7 | 12.1 |
| hammer_v2_t64x128 (post-hoc) | fp32 | 0.4771 | 36012 | 72.9 | 10.8 |
| hammer_t128x128 | fp32 | 0.6920 | 24826 | 50.3 | 7.5 |
| hammer_t128x64 | fp32 | 1.0347 | 16604 | 33.6 | 5.0 |
| hammer_t64x64 | fp32 | 1.0452 | 16437 | 33.3 | 4.9 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 50.3% of the best correct FP32 system and 7.5% of the best correct system overall.

Post-hoc kernel (Chapters 41–42, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 84.9% of the best correct FP32 system and 12.6% of the best correct system overall.


**M = 2048, N = 14336, K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cutlass_tf32(fused) | tf32 | 1.1093 | 216817 | - | 100.0 |
| cublaslt_fp32(fused) | fp32 | 4.6258 | 51995 | 100.0 | 24.0 |
| cublas_sgemm+epilogue | fp32 | 4.7235 | 50919 | 97.9 | 23.5 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 5.5914 | 43016 | 82.7 | 19.8 |
| cutlass_simt_fp32(fused) | fp32 | 5.9778 | 40236 | 77.4 | 18.6 |
| hammer_v2_t64x128 (post-hoc) | fp32 | 6.4318 | 37395 | 71.9 | 17.2 |
| hammer_t128x128 | fp32 | 10.0518 | 23928 | 46.0 | 11.0 |
| hammer_t64x64 | fp32 | 14.6951 | 16367 | 31.5 | 7.5 |
| hammer_t128x64 | fp32 | 15.9344 | 15094 | 29.0 | 7.0 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 46.0% of the best correct FP32 system and 11.0% of the best correct system overall.

Post-hoc kernel (Chapters 41–42, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 82.7% of the best correct FP32 system and 19.8% of the best correct system overall.

- FAILED/NOT RUN: cublas_tf32+epilogue (sampled outputs differ from host reference)
- FAILED/NOT RUN: cublaslt_tf32(fused) (sampled outputs differ from host reference)

**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3470 | 396105 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3974 | 345838 | - | 87.3 |
| cutlass_tf32(fused) | tf32 | 0.6497 | 211533 | - | 53.4 |
| cublaslt_fp32(fused) | fp32 | 2.6373 | 52113 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6911 | 51072 | 98.0 | 12.9 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1839 | 43166 | 82.8 | 10.9 |
| cutlass_simt_fp32(fused) | fp32 | 3.3801 | 40661 | 78.0 | 10.3 |
| hammer_v2_t64x128 (post-hoc) | fp32 | 3.7116 | 37029 | 71.1 | 9.3 |
| hammer_t128x128 | fp32 | 5.4642 | 25153 | 48.3 | 6.4 |
| hammer_t128x64 | fp32 | 7.9235 | 17346 | 33.3 | 4.4 |
| hammer_t64x64 | fp32 | 8.1133 | 16940 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.3% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapters 41–42, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 82.8% of the best correct FP32 system and 10.9% of the best correct system overall.


