### GEMM + bias + ReLU

- NVIDIA H100 80GB HBM3, compute capability 9.0, 132 SMs; settings {"reps": 20, "warmup": 3, "l2_flush": true}

**M = N = K = 1024**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0184 | 116914 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0226 | 95190 | - | 81.4 |
| cutlass_tf32(fused) | tf32 | 0.0348 | 61738 | - | 52.8 |
| cublaslt_fp32(fused) | fp32 | 0.0632 | 33996 | 100.0 | 29.1 |
| cublas_sgemm+epilogue | fp32 | 0.0681 | 31536 | 92.8 | 27.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.1108 | 19373 | 57.0 | 16.6 |
| cutlass_simt_fp32(fused) | fp32 | 0.1146 | 18735 | 55.1 | 16.0 |
| hammer_t128x64 | fp32 | 0.2383 | 9013 | 26.5 | 7.7 |
| hammer_t64x64 | fp32 | 0.2398 | 8954 | 26.3 | 7.7 |
| hammer_t128x128 | fp32 | 0.2771 | 7750 | 22.8 | 6.6 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x64) reaches 26.5% of the best correct FP32 system and 7.7% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 57.0% of the best correct FP32 system and 16.6% of the best correct system overall.


**M = N = K = 2048**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.0514 | 334083 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.0621 | 276738 | - | 82.8 |
| cutlass_tf32(fused) | tf32 | 0.0908 | 189172 | - | 56.6 |
| cublaslt_fp32(fused) | fp32 | 0.3455 | 49720 | 100.0 | 14.9 |
| cublas_sgemm+epilogue | fp32 | 0.3550 | 48393 | 97.3 | 14.5 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 0.4108 | 41822 | 84.1 | 12.5 |
| cutlass_simt_fp32(fused) | fp32 | 0.4240 | 40522 | 81.5 | 12.1 |
| hammer_t128x128 | fp32 | 0.6930 | 24790 | 49.9 | 7.4 |
| hammer_t128x64 | fp32 | 1.0382 | 16548 | 33.3 | 5.0 |
| hammer_t64x64 | fp32 | 1.0483 | 16389 | 33.0 | 4.9 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 49.9% of the best correct FP32 system and 7.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 84.1% of the best correct FP32 system and 12.5% of the best correct system overall.


**M = N = K = 4096**

| system | precision | median ms | GFLOP/s | % of best FP32 | % of best overall |
|---|---|---:|---:|---:|---:|
| cublaslt_tf32(fused) | tf32 | 0.3492 | 393636 | - | 100.0 |
| cublas_tf32+epilogue | tf32 | 0.3996 | 343983 | - | 87.4 |
| cutlass_tf32(fused) | tf32 | 0.6594 | 208423 | - | 52.9 |
| cublaslt_fp32(fused) | fp32 | 2.6368 | 52123 | 100.0 | 13.2 |
| cublas_sgemm+epilogue | fp32 | 2.6901 | 51090 | 98.0 | 13.0 |
| hammer_v2_t128x128 (post-hoc) | fp32 | 3.1828 | 43182 | 82.8 | 11.0 |
| cutlass_simt_fp32(fused) | fp32 | 3.3672 | 40817 | 78.3 | 10.4 |
| hammer_t128x128 | fp32 | 5.4642 | 25153 | 48.3 | 6.4 |
| hammer_t128x64 | fp32 | 7.9090 | 17378 | 33.3 | 4.4 |
| hammer_t64x64 | fp32 | 8.1215 | 16923 | 32.5 | 4.3 |

Verdict (mechanical): best Hammer configuration of the original template (hammer_t128x128) reaches 48.3% of the best correct FP32 system and 6.4% of the best correct system overall.

Post-hoc kernel (Chapter 41, written after the first H100 results; descriptive, no pass threshold): hammer_v2_t128x128 reaches 82.8% of the best correct FP32 system and 11.0% of the best correct system overall.


