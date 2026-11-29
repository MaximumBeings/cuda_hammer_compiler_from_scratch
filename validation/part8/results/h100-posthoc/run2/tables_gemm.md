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


