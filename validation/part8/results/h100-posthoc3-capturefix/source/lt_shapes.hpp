// Chapter 42: the registered shapes of the BF16 projection experiment.   lt_shapes.hpp
//
// One model projection (Llama-3.1-8B MLP gate_proj; up_proj has the same shape), two inference regimes, one dtype.
// y[M,N] = x[M,K] * W[N,K]^T with BF16 operands, FP32 accumulation and a BF16 output. These constants are registered BEFORE any GPU run.
#pragma once

namespace ltshapes {
constexpr int K = 4096;      // hidden size
constexpr int N = 14336;     // MLP intermediate size
constexpr int M_PREFILL = 2048;   // P1: one 2048-token prompt (compute-bound)
constexpr int M_DECODE1 = 1;      // D1: one sequence (memory-bound, worst case for dispatch overhead)
constexpr int M_DECODE16 = 16;    // D2: batched decode
constexpr int kWeightBuffers = 8;                    // rotated in "warm" mode so each call finds its weights cold and its activations hot
constexpr unsigned long long kWorkspaceBytes = 32ull << 20;   // the allowance given to the library heuristic, in BOTH arms
// Arithmetic that follows from the constants (derived, not measured):
//   weights: N * K * 2 bytes = 117440512 bytes (112 MiB) per buffer
//   prefill: 2 * M * N * K   = 240518168576 floating-point operations at M = 2048
}  // namespace ltshapes
