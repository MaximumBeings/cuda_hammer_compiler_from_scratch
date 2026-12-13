// hammer_backend_v1.hpp -- the Chapter 18 CUDA backend, unchanged, for the Part 8 ablation.
//
// PROVENANCE: lines 507-623 of docs/part4/code/044_a_full_cuda_program_from_ir_to_gpu_end_to_end.cu
// (Target, readExternal, emitSteps, generateCuda{Elementwise,Reduction}Kernel, generateCudaKernelForNode),
// copied byte for byte. tools/verify_part8.py re-extracts that range and fails on any difference.
// Requires hammer_core.hpp to be included first.
#pragma once

enum class Target { Cpu, Cuda };

static std::string readExternal(Target target, int index, const std::string& idxExpr) {
    if (target == Target::Cpu) return "ext[" + std::to_string(index) + "][(" + idxExpr + ") % extCounts[" + std::to_string(index) + "]]";
    return "ext" + std::to_string(index) + "[(" + idxExpr + ") % extCount" + std::to_string(index) + "]";
}
static std::string maxExpr(Target target, const std::string& x) {
    return (target == Target::Cpu) ? ("std::max(0.0f, " + x + ")") : ("fmaxf(0.0f, " + x + ")");
}
static std::vector<std::string> emitSteps(const std::vector<FusedStep>& steps, bool isReduction,
                                           const std::string& idxExpr, Target target, std::string& finalValueExpr) {
    std::vector<std::string> lines;
    std::vector<std::string> stepVars;
    size_t stepCount = isReduction ? steps.size() - 1 : steps.size();
    auto operandExpr = [&](const FusedOperand& o) -> std::string {
        if (o.kind == OperandKind::ExternalInput) return readExternal(target, o.index, idxExpr);
        return stepVars[static_cast<size_t>(o.index)];
    };
    for (size_t s = 0; s < stepCount; ++s) {
        const FusedStep& step = steps[s];
        std::string expr;
        if (step.op == OpKind::ReLU) expr = maxExpr(target, operandExpr(step.operands[0]));
        else if (step.op == OpKind::Add) expr = operandExpr(step.operands[0]) + " + " + operandExpr(step.operands[1]);
        else expr = operandExpr(step.operands[0]) + " * " + operandExpr(step.operands[1]);
        std::string varName = "step" + std::to_string(s);
        lines.push_back("float " + varName + " = " + expr + ";");
        stepVars.push_back(varName);
    }
    if (isReduction) {
        const FusedOperand& sumOperand = steps.back().operands[0];
        finalValueExpr = (sumOperand.kind == OperandKind::ExternalInput)
                              ? readExternal(target, sumOperand.index, idxExpr)
                              : stepVars[static_cast<size_t>(sumOperand.index)];
    } else {
        finalValueExpr = stepVars.back();
    }
    return lines;
}

// ---- Section 18.1: CPU / CUDA elementwise ----
static std::string generateCpuElementwiseFunction(const std::string& funcName, const LoweredNode& lowered) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, false, "flat", Target::Cpu, finalExpr);
    std::string src = "void " + funcName + "(const std::vector<const float*>& ext, "
                       "const std::vector<long long>& extCounts, float* out, long long n) {\n";
    src += "    for (long long flat = 0; flat < n; ++flat) {\n";
    for (const std::string& line : body) src += "        " + line + "\n";
    src += "        out[flat] = " + finalExpr + ";\n";
    src += "    }\n}\n";
    return src;
}
static std::string generateCudaElementwiseKernel(const std::string& kernelName, const LoweredNode& lowered,
                                                   int numExternalInputs) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, false, "flat", Target::Cuda, finalExpr);
    std::string src = "__global__ void " + kernelName + "(";
    for (int i = 0; i < numExternalInputs; ++i) src += "const float* ext" + std::to_string(i) + ", ";
    for (int i = 0; i < numExternalInputs; ++i) src += "long long extCount" + std::to_string(i) + ", ";
    src += "float* out, long long n) {\n";
    src += "    long long flat = blockIdx.x * (long long)blockDim.x + threadIdx.x;\n";
    src += "    if (flat >= n) return;\n";
    for (const std::string& line : body) src += "    " + line + "\n";
    src += "    out[flat] = " + finalExpr + ";\n";
    src += "}\n";
    return src;
}

// ---- Section 18.2: CPU / CUDA reduction (atomicAdd(), not a race) ----
static std::string generateCpuReductionFunction(const std::string& funcName, const LoweredNode& lowered) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, true, "r", Target::Cpu, finalExpr);
    long long reduceExtent = lowered.nest.loops.back().extent;
    std::string src = "void " + funcName + "(const std::vector<const float*>& ext, "
                       "const std::vector<long long>& extCounts, float* out) {\n";
    src += "    float acc = 0.0f;\n";
    src += "    for (long long r = 0; r < " + std::to_string(reduceExtent) + "; ++r) {\n";
    for (const std::string& line : body) src += "        " + line + "\n";
    src += "        acc += " + finalExpr + ";\n";
    src += "    }\n";
    src += "    out[0] = acc;\n}\n";
    return src;
}
static std::string generateCudaReductionKernel(const std::string& kernelName, const LoweredNode& lowered,
                                                int numExternalInputs) {
    std::string finalExpr;
    std::vector<std::string> body = emitSteps(lowered.steps, true, "r", Target::Cuda, finalExpr);
    long long reduceExtent = lowered.nest.loops.back().extent;
    std::string src = "__global__ void " + kernelName + "(";
    for (int i = 0; i < numExternalInputs; ++i) src += "const float* ext" + std::to_string(i) + ", ";
    for (int i = 0; i < numExternalInputs; ++i) src += "long long extCount" + std::to_string(i) + ", ";
    src += "float* out) {\n";
    src += "    long long r = blockIdx.x * (long long)blockDim.x + threadIdx.x;\n";
    src += "    if (r >= " + std::to_string(reduceExtent) + ") return;\n";
    for (const std::string& line : body) src += "    " + line + "\n";
    src += "    atomicAdd(out, " + finalExpr + ");\n";
    src += "}\n";
    return src;
}

// ==================== Section 18.3: a WHOLE graph, dispatched per node, chained end to end ====================

// One node's op fully determines which of the two backend-pair generators
// applies -- Sum/FusedReduction go through the reduction pair (Section
// 18.2), everything else (Add/Mul/ReLU/FusedElementwise) through the
// elementwise pair (Section 18.1). Both pairs already agree on what
// "numExternalInputs" means (n->inputs.size(), the group's own materialized
// external operands), so ONE dispatch function per backend is all this
// section needs -- no new per-node-kind logic, just routing to the two
// backends' own already-built generators.
static bool isReductionNode(const Node* n) { return n->op == OpKind::Sum || n->op == OpKind::FusedReduction; }

static std::string generateCudaKernelForNode(const std::string& kernelName, const Node* n, const LoweredNode& lowered) {
    int numExt = static_cast<int>(n->inputs.size());
    return isReductionNode(n) ? generateCudaReductionKernel(kernelName, lowered, numExt)
                               : generateCudaElementwiseKernel(kernelName, lowered, numExt);
}
