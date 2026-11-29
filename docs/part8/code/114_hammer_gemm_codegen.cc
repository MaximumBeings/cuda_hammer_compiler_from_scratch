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
    std::string src = "// GENERATED by 114_hammer_gemm_codegen.cc -- fused GEMM + epilogue kernels\n#pragma once\n";
    src += "#ifndef HAMMER_LAUNCH\n#define HAMMER_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)\n#endif\n\n";
    for (const GemmConfig& c : cfgs) src += gemmKernel(c, epi, fin) + "\n";
    src += "struct HammerGemmConfig { const char* name; void (*launch)(const float*, const float*, const float*, float*, int, int, int, cudaStream_t); int bm, bn, bk, tm, tn; };\n";
    src += "static const HammerGemmConfig hammer_gemm_configs[] = {\n";
    for (const GemmConfig& c : cfgs)
        src += "    {\"" + c.name + "\", hammer_gemm_" + c.name + "_launch, " + std::to_string(c.BM) + ", " + std::to_string(c.BN) + ", " +
               std::to_string(c.BK) + ", " + std::to_string(c.TM) + ", " + std::to_string(c.TN) + "},\n";
    src += "};\nstatic const int hammer_gemm_num_configs = " + std::to_string(cfgs.size()) + ";\n";
    std::ofstream(outDir + "/hammer_gemm_generated.cuh") << src;
    std::printf("wrote %s/hammer_gemm_generated.cuh (%zu configurations)\n", outDir.c_str(), cfgs.size());
    return 0;
}
