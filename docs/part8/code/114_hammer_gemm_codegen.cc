// Chapter 39: matrix multiply with a fused epilogue -- a prototype lowering for CUDA Hammer.
// 114_hammer_gemm_codegen.cc
//
// CUDA Hammer's IR has no MatMul node, and this program does not add one. It does the part the
// compiler is genuinely good at and the part Part 3 built: the EPILOGUE. The graph below is
//
//        y = relu(acc + bias)        acc: the matmul result [M,N]   bias: [N]
//
// It goes through the book's own boundedReductionFusionPass(), which fuses the Add and the ReLU
// into one FusedElementwise node. The generator then emits a tiled shared-memory SGEMM kernel
// (a fixed template, the way TVM's TOPI templates or Triton's tl.dot treat a matmul as a unit) and
// splices the fused node's steps into the point where each thread already holds its accumulator
// in registers -- so the epilogue costs zero extra passes over C.
//
// The tile shape (BM, BN, BK, TM, TN) is the schedule the autotuner of Part 5 would search; the
// harness (113_bench_gemm.cu) times every configuration and reports all of them, not only the best.
// Everything here is plain FP32 on CUDA cores: no tensor cores. That is a stated limit, not an
// oversight, and Chapter 39 reports what it costs against cuBLAS and CUTLASS.
//
// Build: g++ -std=c++17 -O2 -I. 114_hammer_gemm_codegen.cc -o hammer_gemm_codegen
// Run:   ./hammer_gemm_codegen --out generated      (writes generated/hammer_gemm_generated.cuh)
#include "hammer_core.hpp"
#include <regex>
#include <sys/stat.h>

struct GemmConfig { std::string name; int BM, BN, BK, TM, TN; };

// The fused epilogue: returns the C++ lines and the final expression, with the accumulator named
// by accExpr and the bias read as biasExpr (both strings are supplied by the kernel template).
static std::vector<std::string> epilogueFromFusedGraph(std::string& finalExpr, std::string& graphReport) {
    Graph g;
    Value acc = g.addInput("acc");
    Value bias = g.addInput("bias");
    Value t = g.addBinary(OpKind::Add, acc, bias, "t");
    g.addUnary(OpKind::ReLU, t, "y");
    std::map<int, Shape> declared = {{acc.nodeId, Shape{{64, 64}}}, {bias.nodeId, Shape{{64}}}};
    std::map<int, Shape> shapes = inferShapes(g, declared);
    std::map<int, long long> counts;
    for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
    FusionResult fr = boundedReductionFusionPass(g, counts, 1000000);
    const Node* fused = nullptr;
    for (const auto& n : fr.graph.nodes()) if (n->op == OpKind::FusedElementwise) fused = n.get();
    if (!fused) throw std::runtime_error("epilogue did not fuse into one FusedElementwise node");
    graphReport = "graph nodes " + std::to_string(g.size()) + " -> " + std::to_string(fr.graph.size()) +
                  "; fused node '" + fused->debugName + "' has " + std::to_string(fused->fusedSteps.size()) + " steps";
    std::vector<std::string> extName;
    for (const Value& in : fused->inputs) extName.push_back(fr.graph.node(in.nodeId)->debugName);
    std::vector<std::string> lines, stepVars;
    auto operand = [&](const FusedOperand& o) -> std::string {
        if (o.kind == OperandKind::PriorStep) return stepVars[static_cast<size_t>(o.index)];
        const std::string& nm = extName[static_cast<size_t>(o.index)];
        if (nm == "acc") return "accv";
        if (nm == "bias") return "bias[gc]";
        throw std::runtime_error("unexpected epilogue input " + nm);
    };
    for (size_t s = 0; s < fused->fusedSteps.size(); ++s) {
        const FusedStep& st = fused->fusedSteps[s];
        std::string e;
        if (st.op == OpKind::ReLU) e = "fmaxf(0.0f, " + operand(st.operands[0]) + ")";
        else if (st.op == OpKind::Add) e = operand(st.operands[0]) + " + " + operand(st.operands[1]);
        else e = operand(st.operands[0]) + " * " + operand(st.operands[1]);
        std::string v = "ep" + std::to_string(s);
        lines.push_back("const float " + v + " = " + e + ";");
        stepVars.push_back(v);
    }
    finalExpr = stepVars.back();
    return lines;
}

static std::string gemmKernel(const GemmConfig& c, const std::vector<std::string>& epi, const std::string& fin) {
    const int NT = (c.BM / c.TM) * (c.BN / c.TN);
    std::string k;
    const std::string name = "hammer_gemm_" + c.name;
    k += "// config " + c.name + ": tile " + std::to_string(c.BM) + "x" + std::to_string(c.BN) + "x" + std::to_string(c.BK) +
         ", per-thread " + std::to_string(c.TM) + "x" + std::to_string(c.TN) + ", " + std::to_string(NT) + " threads/block\n";
    k += "__global__ void __launch_bounds__(" + std::to_string(NT) + ") " + name +
         "(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias, float* __restrict__ C, int M, int N, int K) {\n";
    k += "    constexpr int BM = " + std::to_string(c.BM) + ", BN = " + std::to_string(c.BN) + ", BK = " + std::to_string(c.BK) +
         ", TM = " + std::to_string(c.TM) + ", TN = " + std::to_string(c.TN) + ", NT = " + std::to_string(NT) + ";\n";
    k += "    __shared__ float As[BK][BM];\n    __shared__ float Bs[BK][BN];\n";
    k += "    const int tilesN = (N + BN - 1) / BN;\n";
    k += "    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM;\n";
    k += "    const int colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;\n";
    k += "    const int tid = threadIdx.x, tx = tid % (BN / TN), ty = tid / (BN / TN);\n";
    k += "    float acc[TM][TN];\n";
    k += "    for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;\n";
    k += "    for (int k0 = 0; k0 < K; k0 += BK) {\n";
    k += "        for (int idx = tid; idx < BM * BK; idx += NT) {\n";
    k += "            const int r = idx / BK, cc = idx % BK;\n";
    k += "            As[cc][r] = (rowBase + r < M && k0 + cc < K) ? A[static_cast<size_t>(rowBase + r) * K + k0 + cc] : 0.0f;\n";
    k += "        }\n";
    k += "        for (int idx = tid; idx < BK * BN; idx += NT) {\n";
    k += "            const int r = idx / BN, cc = idx % BN;\n";
    k += "            Bs[r][cc] = (k0 + r < K && colBase + cc < N) ? B[static_cast<size_t>(k0 + r) * N + colBase + cc] : 0.0f;\n";
    k += "        }\n";
    k += "        __syncthreads();\n";
    k += "        for (int kk = 0; kk < BK; ++kk) {\n";
    k += "            float af[TM], bf[TN];\n";
    k += "            for (int i = 0; i < TM; ++i) af[i] = As[kk][ty * TM + i];\n";
    k += "            for (int j = 0; j < TN; ++j) bf[j] = Bs[kk][tx * TN + j];\n";
    k += "            for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] += af[i] * bf[j];\n";
    k += "        }\n";
    k += "        __syncthreads();\n";
    k += "    }\n";
    k += "    // ---- fused epilogue, generated from the FusedElementwise node ----\n";
    k += "    for (int i = 0; i < TM; ++i) {\n";
    k += "        const int gr = rowBase + ty * TM + i;\n";
    k += "        for (int j = 0; j < TN; ++j) {\n";
    k += "            const int gc = colBase + tx * TN + j;\n";
    k += "            if (gr < M && gc < N) {\n";
    k += "                const float accv = acc[i][j];\n";
    for (const std::string& l : epi) k += "                " + l + "\n";
    k += "                C[static_cast<size_t>(gr) * N + gc] = " + fin + ";\n";
    k += "            }\n        }\n    }\n}\n";
    k += "inline void " + name + "_launch(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n";
    k += "    const long long blocks = static_cast<long long>((M + " + std::to_string(c.BM) + " - 1) / " + std::to_string(c.BM) + ") * ((N + " +
         std::to_string(c.BN) + " - 1) / " + std::to_string(c.BN) + ");\n";
    k += "    HAMMER_LAUNCH(" + name + ", static_cast<unsigned>(blocks), " + std::to_string(NT) + ", st, A, B, bias, C, M, N, K);\n}\n";
    return k;
}


// ---------------------------------------------------------------------------------------------
// POST-HOC kernel "v2" (Chapter 41). Written after the first H100 run showed the template above at about half of cuBLAS
// FP32. It is the same algorithm (a 128x128x8 tile, 256 threads, an 8x8 accumulator per thread, plain FP32 FFMA, no tensor cores)
// with the inefficiencies of the first template removed:
//   * 128-bit global loads (one LDG.128 per operand per thread per K tile) instead of eight scalar global loads per K tile;
//   * the transposed A tile is padded to BM+4 floats, which removes an 8-way shared-memory bank conflict on its store;
//   * the 8x8 accumulator is two 4x4 sub-tiles per axis, so every shared-memory read is a conflict-free 128-bit load;
//   * the next K tile is prefetched into registers while the current one is multiplied, and the shared tile is
//     double-buffered, so each K tile costs ONE barrier instead of two and the load latency is hidden;
//   * the K loop is unrolled.
// It needs 16-byte rows: K % 4 == 0 and N % 4 == 0 (M may be anything). For any other shape the launch function calls the
// ORIGINAL scalar t128x128 kernel unchanged, so no shape is ever slower or wrong because of this kernel.
// The fused epilogue is the same FusedElementwise node, spliced once per lane of each 128-bit store.
// ---------------------------------------------------------------------------------------------
static std::string gemmKernelV2(const std::vector<std::string>& epi, const std::string& fin) {
    const std::string name = "hammer_gemm_v2_t128x128";
    std::string k;
    k += "// config v2_t128x128 (post-hoc): tile 128x128x8, 8x8 per thread as 2x2 sub-tiles of 4x4, 256 threads/block, 128-bit loads, register prefetch + double buffer\n";
    k += "__global__ void __launch_bounds__(256, 2) " + name + "_vec(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias, float* __restrict__ C, int M, int N, int K) {\n";
    k += "    constexpr int BM = 128, BN = 128, BK = 8, PAD = 4;\n";
    k += "    __shared__ __align__(16) float As[2][BK][BM + PAD];\n    __shared__ __align__(16) float Bs[2][BK][BN];\n";
    k += "    const int tilesN = (N + BN - 1) / BN;\n";
    k += "    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM, colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;\n";
    k += "    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;\n";
    k += "    const int aRow = tid >> 1, aK = (tid & 1) * 4;          // A tile: 128 rows x 2 float4\n";
    k += "    const int bRow = tid >> 5, bCol = (tid & 31) * 4;       // B tile: 8 rows x 32 float4\n";
    k += "    const bool aRowOk = rowBase + aRow < M, bColOk = colBase + bCol < N;\n";
    k += "    const float* aPtr = A + static_cast<size_t>(aRowOk ? rowBase + aRow : 0) * K + aK;\n";
    k += "    const float* bPtr = B + static_cast<size_t>(bRow) * N + (bColOk ? colBase + bCol : 0);\n";
    k += "    float acc[8][8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i)\n#pragma unroll\n        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n";
    k += "    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n";
    k += "    float4 ra = (aRowOk && aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "    float4 rb = (bColOk && bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n";
    k += "    As[0][aK + 0][aRow] = ra.x; As[0][aK + 1][aRow] = ra.y; As[0][aK + 2][aRow] = ra.z; As[0][aK + 3][aRow] = ra.w;\n";
    k += "    *reinterpret_cast<float4*>(&Bs[0][bRow][bCol]) = rb;\n    __syncthreads();\n";
    k += "    const int tiles = (K + BK - 1) / BK;\n    int cur = 0;\n";
    k += "    for (int t = 0; t < tiles; ++t) {\n";
    k += "        const bool more = t + 1 < tiles;\n";
    k += "        if (more) {\n            const int k0 = (t + 1) * BK;\n";
    k += "            aPtr += BK; bPtr += static_cast<size_t>(BK) * N;   // advance the two operand pointers one K tile (no per-tile index arithmetic)\n";
    k += "            ra = (aRowOk && k0 + aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "            rb = (bColOk && k0 + bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n        }\n";
    k += "#pragma unroll\n        for (int kk = 0; kk < BK; ++kk) {\n";
    k += "            const float4 a0 = *reinterpret_cast<const float4*>(&As[cur][kk][ty * 4]);\n";
    k += "            const float4 a1 = *reinterpret_cast<const float4*>(&As[cur][kk][64 + ty * 4]);\n";
    k += "            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][kk][tx * 4]);\n";
    k += "            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][kk][64 + tx * 4]);\n";
    k += "            const float af[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};\n";
    k += "            const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n";
    k += "#pragma unroll\n            for (int i = 0; i < 8; ++i)\n#pragma unroll\n                for (int j = 0; j < 8; ++j) acc[i][j] += af[i] * bf[j];\n        }\n";
    k += "        if (more) {\n            const int nx = cur ^ 1;\n";
    k += "            As[nx][aK + 0][aRow] = ra.x; As[nx][aK + 1][aRow] = ra.y; As[nx][aK + 2][aRow] = ra.z; As[nx][aK + 3][aRow] = ra.w;\n";
    k += "            *reinterpret_cast<float4*>(&Bs[nx][bRow][bCol]) = rb;\n            __syncthreads();\n            cur = nx;\n        }\n    }\n";
    k += "    // ---- fused epilogue, generated from the FusedElementwise node, once per lane of each 128-bit store ----\n";
    k += "#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n";
    k += "        const int gr = rowBase + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));\n        if (gr >= M) continue;\n";
    k += "#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n";
    k += "            const int gc = colBase + h * 64 + tx * 4;\n            if (gc >= N) continue;   // N % 4 == 0: the whole float4 is in range\n";
    k += "            const float4 bv = *reinterpret_cast<const float4*>(bias + gc);\n            float4 o;\n";
    const char* lanes[4] = {"x", "y", "z", "w"};
    for (int l = 0; l < 4; ++l) {
        k += "            {\n";
        for (const std::string& line : epi) {
            std::string t = std::regex_replace(line, std::regex("\\baccv\\b"), "acc[i][h * 4 + " + std::to_string(l) + "]");
            t = std::regex_replace(t, std::regex("bias\\[gc\\]"), std::string("bv.") + lanes[l]);
            t = std::regex_replace(t, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
            k += "                " + t + "\n";
        }
        std::string f = std::regex_replace(fin, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
        k += std::string("                o.") + lanes[l] + " = " + f + ";\n            }\n";
    }
    k += "            *reinterpret_cast<float4*>(C + static_cast<size_t>(gr) * N + gc) = o;\n        }\n    }\n}\n";
    k += "// Which kernel the last v2 launch used (1 = the 128-bit kernel above, 0 = the original scalar t128x128 kernel): the CPU test prints it.\n";
    k += "static int hammer_gemm_v2_last_path = -1;\n";
    k += "inline void " + name + "_launch(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n";
    k += "    const bool aligned = ((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(B) | reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(C)) & 15u) == 0;\n    if (K % 4 == 0 && N % 4 == 0 && aligned) {\n        hammer_gemm_v2_last_path = 1;\n";
    k += "        const long long blocks = static_cast<long long>((M + 127) / 128) * ((N + 127) / 128);\n";
    k += "        HAMMER_LAUNCH(" + name + "_vec, static_cast<unsigned>(blocks), 256, st, A, B, bias, C, M, N, K);\n    } else {\n";
    k += "        hammer_gemm_v2_last_path = 0;\n        hammer_gemm_t128x128_launch(A, B, bias, C, M, N, K, st);\n    }\n}\n";
    return k;
}

// ---------------------------------------------------------------------------------------------
// Chapter 42: ONE shape-aware tile, v2_t64x128. Everything of v2 is kept (128-bit loads, padded transposed A tile, conflict-free
// 4-wide shared-memory reads, register prefetch plus double buffer, ONE barrier per K tile, the same fused epilogue); only the
// tile changes, from 128x128 to 64x128 (BM = 64, BN = 128, BK = 8). Each of the 256 threads now owns a 4x8 accumulator (rows
// ty*4..ty*4+3, columns tx*4..+3 and 64+tx*4..+3) instead of 8x8, so the block needs half the A tile: only threads 0..127 load A.
// The reason for the tile is arithmetic, not a measurement: at 1024^3 a 128x128 tile launches 64 blocks on a 132-SM GPU and a 64x128
// tile launches 128. The price is a smaller register tile (32 FFMAs per 12 shared-memory operands per K step instead of 64 per 16).
// Same dispatch rule as v2: K % 4 == 0, N % 4 == 0 and 16-byte aligned operands, otherwise the original scalar t128x128 kernel.
// ---------------------------------------------------------------------------------------------
static std::string gemmKernelV2T64(const std::vector<std::string>& epi, const std::string& fin) {
    const std::string name = "hammer_gemm_v2_t64x128";
    std::string k;
    k += "// config v2_t64x128 (Chapter 42): tile 64x128x8, 4x8 per thread, 256 threads/block, only threads 0..127 load A, 128-bit loads, register prefetch + double buffer\n";
    k += "__global__ void __launch_bounds__(256, 2) " + name + "_vec(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias, float* __restrict__ C, int M, int N, int K) {\n";
    k += "    constexpr int BM = 64, BN = 128, BK = 8, PAD = 4;\n";
    k += "    __shared__ __align__(16) float As[2][BK][BM + PAD];\n    __shared__ __align__(16) float Bs[2][BK][BN];\n";
    k += "    const int tilesN = (N + BN - 1) / BN;\n";
    k += "    const int rowBase = (static_cast<int>(blockIdx.x) / tilesN) * BM, colBase = (static_cast<int>(blockIdx.x) % tilesN) * BN;\n";
    k += "    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;\n";
    k += "    const bool aLd = tid < 128;                               // the A tile is 64 rows x 2 float4 = 128 loads\n";
    k += "    const int aRow = (tid >> 1) & 63, aK = (tid & 1) * 4;\n";
    k += "    const int bRow = tid >> 5, bCol = (tid & 31) * 4;       // B tile: 8 rows x 32 float4\n";
    k += "    const bool aRowOk = rowBase + aRow < M, bColOk = colBase + bCol < N;\n";
    k += "    const float* aPtr = A + static_cast<size_t>(aRowOk ? rowBase + aRow : 0) * K + aK;\n";
    k += "    const float* bPtr = B + static_cast<size_t>(bRow) * N + (bColOk ? colBase + bCol : 0);\n";
    k += "    float acc[4][8];\n#pragma unroll\n    for (int i = 0; i < 4; ++i)\n#pragma unroll\n        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;\n";
    k += "    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n";
    k += "    float4 ra = (aLd && aRowOk && aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "    float4 rb = (bColOk && bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n";
    k += "    if (aLd) { As[0][aK + 0][aRow] = ra.x; As[0][aK + 1][aRow] = ra.y; As[0][aK + 2][aRow] = ra.z; As[0][aK + 3][aRow] = ra.w; }\n";
    k += "    *reinterpret_cast<float4*>(&Bs[0][bRow][bCol]) = rb;\n    __syncthreads();\n";
    k += "    const int tiles = (K + BK - 1) / BK;\n    int cur = 0;\n";
    k += "    for (int t = 0; t < tiles; ++t) {\n";
    k += "        const bool more = t + 1 < tiles;\n";
    k += "        if (more) {\n            const int k0 = (t + 1) * BK;\n";
    k += "            aPtr += BK; bPtr += static_cast<size_t>(BK) * N;   // advance the two operand pointers one K tile (no per-tile index arithmetic)\n";
    k += "            ra = (aLd && aRowOk && k0 + aK < K) ? *reinterpret_cast<const float4*>(aPtr) : z;\n";
    k += "            rb = (bColOk && k0 + bRow < K) ? *reinterpret_cast<const float4*>(bPtr) : z;\n        }\n";
    k += "#pragma unroll\n        for (int kk = 0; kk < BK; ++kk) {\n";
    k += "            const float4 a0 = *reinterpret_cast<const float4*>(&As[cur][kk][ty * 4]);\n";
    k += "            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[cur][kk][tx * 4]);\n";
    k += "            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[cur][kk][64 + tx * 4]);\n";
    k += "            const float af[4] = {a0.x, a0.y, a0.z, a0.w};\n";
    k += "            const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n";
    k += "#pragma unroll\n            for (int i = 0; i < 4; ++i)\n#pragma unroll\n                for (int j = 0; j < 8; ++j) acc[i][j] += af[i] * bf[j];\n        }\n";
    k += "        if (more) {\n            const int nx = cur ^ 1;\n";
    k += "            if (aLd) { As[nx][aK + 0][aRow] = ra.x; As[nx][aK + 1][aRow] = ra.y; As[nx][aK + 2][aRow] = ra.z; As[nx][aK + 3][aRow] = ra.w; }\n";
    k += "            *reinterpret_cast<float4*>(&Bs[nx][bRow][bCol]) = rb;\n            __syncthreads();\n            cur = nx;\n        }\n    }\n";
    k += "    // ---- fused epilogue, generated from the FusedElementwise node, once per lane of each 128-bit store ----\n";
    k += "#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n";
    k += "        const int gr = rowBase + ty * 4 + i;\n        if (gr >= M) continue;\n";
    k += "#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n";
    k += "            const int gc = colBase + h * 64 + tx * 4;\n            if (gc >= N) continue;   // N % 4 == 0: the whole float4 is in range\n";
    k += "            const float4 bv = *reinterpret_cast<const float4*>(bias + gc);\n            float4 o;\n";
    const char* lanes[4] = {"x", "y", "z", "w"};
    for (int l = 0; l < 4; ++l) {
        k += "            {\n";
        for (const std::string& line : epi) {
            std::string t = std::regex_replace(line, std::regex("\\baccv\\b"), "acc[i][h * 4 + " + std::to_string(l) + "]");
            t = std::regex_replace(t, std::regex("bias\\[gc\\]"), std::string("bv.") + lanes[l]);
            t = std::regex_replace(t, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
            k += "                " + t + "\n";
        }
        std::string f = std::regex_replace(fin, std::regex("\\bep([0-9]+)\\b"), "ep$1_" + std::to_string(l));
        k += std::string("                o.") + lanes[l] + " = " + f + ";\n            }\n";
    }
    k += "            *reinterpret_cast<float4*>(C + static_cast<size_t>(gr) * N + gc) = o;\n        }\n    }\n}\n";
    k += "// Which kernel the last v2_t64x128 launch used (1 = the 64x128 128-bit kernel, 0 = the original scalar t128x128 kernel).\n";
    k += "static int hammer_gemm_v2t64_last_path = -1;\n";
    k += "inline void " + name + "_launch(const float* A, const float* B, const float* bias, float* C, int M, int N, int K, cudaStream_t st) {\n";
    k += "    const bool aligned = ((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(B) | reinterpret_cast<std::uintptr_t>(bias) | reinterpret_cast<std::uintptr_t>(C)) & 15u) == 0;\n    if (K % 4 == 0 && N % 4 == 0 && aligned) {\n        hammer_gemm_v2t64_last_path = 1;\n";
    k += "        const long long blocks = static_cast<long long>((M + 63) / 64) * ((N + 127) / 128);\n";
    k += "        HAMMER_LAUNCH(" + name + "_vec, static_cast<unsigned>(blocks), 256, st, A, B, bias, C, M, N, K);\n    } else {\n";
    k += "        hammer_gemm_v2t64_last_path = 0;\n        hammer_gemm_t128x128_launch(A, B, bias, C, M, N, K, st);\n    }\n}\n";
    return k;
}

int main(int argc, char** argv) {
    std::string outDir = "generated";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    mkdir(outDir.c_str(), 0755);
    std::string fin, report;
    std::vector<std::string> epi = epilogueFromFusedGraph(fin, report);
    std::printf("=== Chapter 39: GEMM + fused epilogue ===\nepilogue fusion: %s\n", report.c_str());
    for (const std::string& l : epi) std::printf("  %s\n", l.c_str());
    std::printf("  C[...] = %s\n\n", fin.c_str());

    std::vector<GemmConfig> cfgs = {
        {"t128x128", 128, 128, 8, 8, 8},   // 256 threads, 64 accumulators per thread
        {"t64x64",    64,  64, 8, 4, 4},   // 256 threads, 16 accumulators per thread
        {"t128x64",  128,  64, 8, 8, 4},   // 256 threads, 32 accumulators per thread
    };
    std::string src = "// GENERATED by 114_hammer_gemm_codegen.cc -- fused GEMM + epilogue kernels\n#pragma once\n#include <cstdint>\n";
    src += "#ifndef HAMMER_LAUNCH\n#define HAMMER_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)\n#endif\n\n";
    for (const GemmConfig& c : cfgs) src += gemmKernel(c, epi, fin) + "\n";
    src += gemmKernelV2(epi, fin) + "\n";
    src += gemmKernelV2T64(epi, fin) + "\n";
    src += "struct HammerGemmConfig { const char* name; void (*launch)(const float*, const float*, const float*, float*, int, int, int, cudaStream_t); int bm, bn, bk, tm, tn; };\n";
    src += "static const HammerGemmConfig hammer_gemm_configs[] = {\n";
    for (const GemmConfig& c : cfgs)
        src += "    {\"" + c.name + "\", hammer_gemm_" + c.name + "_launch, " + std::to_string(c.BM) + ", " + std::to_string(c.BN) + ", " +
               std::to_string(c.BK) + ", " + std::to_string(c.TM) + ", " + std::to_string(c.TN) + "},\n";
    src += "    {\"v2_t128x128\", hammer_gemm_v2_t128x128_launch, 128, 128, 8, 8, 8},\n";
    src += "    {\"v2_t64x128\", hammer_gemm_v2_t64x128_launch, 64, 128, 8, 4, 8},\n";
    src += "};\nstatic const int hammer_gemm_num_configs = " + std::to_string(cfgs.size() + 2) + ";\n";
    std::ofstream(outDir + "/hammer_gemm_generated.cuh") << src;
    std::printf("wrote %s/hammer_gemm_generated.cuh (%zu configurations)\n", outDir.c_str(), cfgs.size() + 2);
    return 0;
}
