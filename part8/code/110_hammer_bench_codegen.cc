// Chapter 36: An Optimized CUDA Backend -- the code generator behind every Part 8 benchmark.
// 110_hammer_bench_codegen.cc
//
// Builds four benchmark graphs with CUDA Hammer's own IR, runs them through the book's own
// boundedReductionFusionPass(), and emits CUDA source in three forms:
//
//   unfused_v2   every IR node becomes its own kernel, optimized backend (isolates codegen quality)
//   fused_v2     the fusion pass first, then the optimized backend       (the real compiler)
//   fused_v1_nN  the fusion pass first, then Chapter 18's backend unchanged, for one fixed N
//                                                                         (isolates what v2 adds)
//
// Output (all under --out DIR): one hammer_<plan>.cuh per plan and hammer_registry.cuh, which the
// benchmark harness (111_bench_cuda.cu) and the CPU-shim test (112_shim_test.cc) include.
// Nothing here measures performance; it generates text and checks fusion preserved semantics.
//
// Build: g++ -std=c++17 -O2 -I. 110_hammer_bench_codegen.cc -o hammer_bench_codegen
// Run:   ./hammer_bench_codegen --out generated [--v1-sizes 65536,1048576,16777216,67108864]
#include "hammer_core.hpp"
#include "hammer_backend_v1.hpp"
#include <functional>
#include <sys/stat.h>

// ---------------------------------------------------------------------------------------------
// Workloads. Every shape is either [N] or a scalar, so each tensor's size is "n" or "1" at run
// time, and the generated v2 code is valid for every N (the kernels take n as an argument).
// ---------------------------------------------------------------------------------------------
struct Workload {
    std::string name;
    std::vector<std::pair<std::string, bool>> inputs;  // (name, isVector)
    std::function<void(Graph&, std::map<std::string, Value>&)> build;  // last node must be named "y"
};

static std::vector<Workload> workloads() {
    std::vector<Workload> w;
    // Chapter 16's 10-node capstone graph (the "diamond": t5 feeds both the sum and y2).
    w.push_back({"diamond", {{"a", true}, {"b", false}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value a = v["a"], b = v["b"];
        Value t1 = g.addUnary(OpKind::ReLU, a, "t1");
        Value t2 = g.addBinary(OpKind::Mul, t1, b, "t2");
        Value t3 = g.addBinary(OpKind::Add, t2, b, "t3");
        Value t4 = g.addBinary(OpKind::Mul, t3, b, "t4");
        Value t5 = g.addBinary(OpKind::Add, t4, b, "t5");
        Value s = g.addUnary(OpKind::Sum, t5, "s");
        Value y2 = g.addBinary(OpKind::Mul, t5, b, "y2");
        g.addBinary(OpKind::Add, s, y2, "y");
    }});
    // A long pure-elementwise chain: 8 operations, one fused kernel is possible.
    w.push_back({"chain8", {{"a", true}, {"b", false}, {"c", true}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value a = v["a"], b = v["b"], c = v["c"];
        Value t1 = g.addBinary(OpKind::Mul, a, b, "t1");
        Value t2 = g.addBinary(OpKind::Add, t1, c, "t2");
        Value t3 = g.addUnary(OpKind::ReLU, t2, "t3");
        Value t4 = g.addBinary(OpKind::Mul, t3, b, "t4");
        Value t5 = g.addBinary(OpKind::Add, t4, c, "t5");
        Value t6 = g.addUnary(OpKind::ReLU, t5, "t6");
        Value t7 = g.addBinary(OpKind::Mul, t6, b, "t7");
        g.addBinary(OpKind::Add, t7, c, "y");
    }});
    // A reduction fed by a chain: sum(relu(a*c + a) * c) -> scalar.
    w.push_back({"sumchain", {{"a", true}, {"c", true}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value a = v["a"], c = v["c"];
        Value t1 = g.addBinary(OpKind::Mul, a, c, "t1");
        Value t2 = g.addBinary(OpKind::Add, t1, a, "t2");
        Value t3 = g.addUnary(OpKind::ReLU, t2, "t3");
        Value t4 = g.addBinary(OpKind::Mul, t3, c, "t4");
        g.addUnary(OpKind::Sum, t4, "y");
    }});
    // Mean-centering (Chapter 32's layernorm building block): y = x - mean(x).
    w.push_back({"meancenter", {{"x", true}, {"inv", false}, {"neg", false}}, [](Graph& g, std::map<std::string, Value>& v) {
        Value x = v["x"], inv = v["inv"], neg = v["neg"];
        Value s = g.addUnary(OpKind::Sum, x, "s");
        Value m = g.addBinary(OpKind::Mul, s, inv, "m");
        Value nm = g.addBinary(OpKind::Mul, m, neg, "nm");
        g.addBinary(OpKind::Add, x, nm, "y");
    }});
    return w;
}

// ---------------------------------------------------------------------------------------------
// A plan = a (possibly fused) graph, its shapes, and the element counts at one concrete N.
// ---------------------------------------------------------------------------------------------
struct Plan {
    Graph graph;
    std::map<int, long long> counts;
    std::map<int, Shape> shapes;
};

static Plan makePlan(const Workload& w, long long N, bool fuse) {
    Graph g;
    std::map<std::string, Value> in;
    std::map<int, Shape> declared;
    for (const auto& kv : w.inputs) {
        Value v = g.addInput(kv.first);
        in[kv.first] = v;
        declared[v.nodeId] = kv.second ? Shape{{static_cast<int>(N)}} : Shape{};
    }
    w.build(g, in);
    std::map<int, Shape> shapes = inferShapes(g, declared);
    std::map<int, long long> counts;
    for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
    Plan p;
    if (!fuse) { p.graph = std::move(g); p.shapes = shapes; p.counts = counts; return p; }
    FusionResult fr = boundedReductionFusionPass(g, counts, 1000000);
    for (const auto& n : fr.graph.nodes()) {
        int oldId = fr.representativeOldId.at(n->id);
        p.shapes[n->id] = shapes.at(oldId);
        p.counts[n->id] = counts.at(oldId);
    }
    p.graph = std::move(fr.graph);
    return p;
}

// Fusion must not change the answer. Evaluate original and fused graphs with the book's own
// interpreter on small deterministic inputs and compare every output element.
static bool fusionPreservesSemantics(const Workload& w, std::string& report) {
    const long long N = 64;
    std::map<std::string, std::vector<float>> inputs;
    for (const auto& kv : w.inputs) {
        std::vector<float> v(kv.second ? static_cast<size_t>(N) : 1u);
        for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(0.37f * static_cast<float>(i) + (kv.first[0] % 7)) * 0.9f;
        if (!kv.second) v[0] = 0.5f;
        inputs[kv.first] = v;
    }
    Plan plain = makePlan(w, N, false), fused = makePlan(w, N, true);
    auto A = evaluateArrays(plain.graph, inputs, plain.counts);
    auto B = evaluateArrays(fused.graph, inputs, fused.counts);
    const auto& ya = A.at("y"); const auto& yb = B.at("y");
    bool ok = ya.size() == yb.size();
    float worst = 0.0f;
    for (size_t i = 0; ok && i < ya.size(); ++i) {
        float d = std::fabs(ya[i] - yb[i]) / (1.0f + std::fabs(ya[i]));
        worst = std::max(worst, d);
        if (d > 1e-5f) ok = false;
    }
    report = "unfused nodes=" + std::to_string(plain.graph.size()) + " fused nodes=" + std::to_string(fused.graph.size()) +
             " worst relative difference=" + std::to_string(worst);
    return ok;
}

// ---------------------------------------------------------------------------------------------
// The optimized (v2) backend. Same emitSteps() idea as Chapter 18 -- one C++ expression per fused
// step -- but with five changes. Part 8 measures them TOGETHER (fused_v2 against fused_v1); it does not
// ablate them one at a time, so no chapter may attribute a speed-up to any single one of them:
//   1. grid-stride loops, so the grid is one occupancy-sized wave, not ceil(n / 256) blocks
//   2. input classes: a full-size input is read as ext[i]; a size-1 input is read ONCE before the
//      loop; only an irregular broadcast keeps the "% count" of Chapter 18
//   3. float4 loads/stores when every input is full-size and n % 4 == 0
//   4. reductions accumulate in a register, reduce in shared memory, and issue ONE atomicAdd per
//      block instead of one per element
//   5. a runtime n, so one generated kernel serves every problem size
// ---------------------------------------------------------------------------------------------
enum InputClass { FULL = 0, SCALAR = 1, GENERAL = 2 };
static const char* kLaneName[4] = {"x", "y", "z", "w"};

static std::string v2Operand(const FusedOperand& o, const std::vector<int>& cls, const std::vector<std::string>& stepVars,
                             bool vec4, int lane) {
    if (o.kind == OperandKind::PriorStep) return stepVars[static_cast<size_t>(o.index)];
    int i = o.index;
    std::string idx = std::to_string(i);
    if (cls[static_cast<size_t>(i)] == SCALAR) return "sc" + idx;
    if (vec4) return "v" + idx + "." + kLaneName[lane];
    return "e" + idx;
}

// Emits the step lines for one lane; returns the final expression.
static std::string v2Steps(const std::vector<FusedStep>& steps, bool isReduction, const std::vector<int>& cls, bool vec4,
                           int lane, std::vector<std::string>& lines) {
    std::vector<std::string> stepVars;
    std::string suffix = vec4 ? std::string("_") + kLaneName[lane] : std::string();
    size_t stepCount = isReduction ? steps.size() - 1 : steps.size();
    for (size_t s = 0; s < stepCount; ++s) {
        const FusedStep& st = steps[s];
        std::string expr;
        auto op = [&](size_t k) { return v2Operand(st.operands[k], cls, stepVars, vec4, lane); };
        if (st.op == OpKind::ReLU) expr = "fmaxf(0.0f, " + op(0) + ")";
        else if (st.op == OpKind::Add) expr = op(0) + " + " + op(1);
        else expr = op(0) + " * " + op(1);
        std::string var = "step" + std::to_string(s) + suffix;
        lines.push_back("const float " + var + " = " + expr + ";");
        stepVars.push_back(var);
    }
    if (isReduction) return v2Operand(steps.back().operands[0], cls, stepVars, vec4, lane);
    return stepVars.back();
}

static std::string v2Params(size_t numExt, const std::vector<int>& cls, bool withOut) {
    std::string s;
    for (size_t i = 0; i < numExt; ++i) s += "const float* __restrict__ ext" + std::to_string(i) + ", ";
    s += withOut ? "float* __restrict__ out, long long n" : "float* __restrict__ out, long long n";
    for (size_t i = 0; i < numExt; ++i)
        if (cls[i] == GENERAL) s += ", long long extCount" + std::to_string(i);
    return s;
}

static std::string v2Loads(const std::vector<int>& cls, bool vec4, const std::string& idx, const std::string& indent,
                           const std::vector<FusedStep>& steps, bool isReduction) {
    // Only emit loads for externals that some step reads.
    std::set<int> used;
    size_t stepCount = steps.size();
    for (size_t s = 0; s < stepCount; ++s)
        for (const FusedOperand& o : steps[s].operands)
            if (o.kind == OperandKind::ExternalInput) used.insert(o.index);
    (void)isReduction;
    std::string out;
    for (int i : used) {
        std::string k = std::to_string(i);
        if (cls[static_cast<size_t>(i)] == SCALAR) continue;
        if (cls[static_cast<size_t>(i)] == GENERAL) out += indent + "const float e" + k + " = ext" + k + "[" + idx + " % extCount" + k + "];\n";
        else if (vec4) out += indent + "const float4 v" + k + " = reinterpret_cast<const float4*>(ext" + k + ")[" + idx + "];\n";
        else out += indent + "const float e" + k + " = ext" + k + "[" + idx + "];\n";
    }
    return out;
}

static std::string v2Hoists(const std::vector<int>& cls, const std::vector<FusedStep>& steps) {
    std::set<int> used;
    for (const FusedStep& st : steps)
        for (const FusedOperand& o : st.operands)
            if (o.kind == OperandKind::ExternalInput) used.insert(o.index);
    std::string out;
    for (int i : used)
        if (cls[static_cast<size_t>(i)] == SCALAR)
            out += "    const float sc" + std::to_string(i) + " = ext" + std::to_string(i) + "[0];\n";
    return out;
}

static std::string v2ElementwiseKernel(const std::string& name, const LoweredNode& L, size_t numExt,
                                       const std::vector<int>& cls, bool vec4) {
    std::string src = "__global__ void " + name + "(" + v2Params(numExt, cls, true) + ") {\n";
    src += v2Hoists(cls, L.steps);
    src += "    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;\n";
    if (vec4) {
        src += "    const long long n4 = n >> 2;\n";
        src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {\n";
        src += v2Loads(cls, true, "i", "        ", L.steps, false);
        std::vector<std::string> lines; std::string fin[4];
        for (int lane = 0; lane < 4; ++lane) fin[lane] = v2Steps(L.steps, false, cls, true, lane, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        reinterpret_cast<float4*>(out)[i] = make_float4(" + fin[0] + ", " + fin[1] + ", " + fin[2] + ", " + fin[3] + ");\n";
    } else {
        src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {\n";
        src += v2Loads(cls, false, "i", "        ", L.steps, false);
        std::vector<std::string> lines;
        std::string fin = v2Steps(L.steps, false, cls, false, 0, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        out[i] = " + fin + ";\n";
    }
    src += "    }\n}\n";
    return src;
}

static std::string v2ReductionKernel(const std::string& name, const LoweredNode& L, size_t numExt,
                                     const std::vector<int>& cls, bool vec4) {
    std::string src = "__global__ void __launch_bounds__(256) " + name + "(" + v2Params(numExt, cls, true) + ") {\n";
    src += v2Hoists(cls, L.steps);
    src += "    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;\n";
    src += "    float acc = 0.0f;\n";
    if (vec4) {
        src += "    const long long n4 = n >> 2;\n";
        src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {\n";
        src += v2Loads(cls, true, "i", "        ", L.steps, true);
        std::vector<std::string> lines; std::string fin[4];
        for (int lane = 0; lane < 4; ++lane) fin[lane] = v2Steps(L.steps, true, cls, true, lane, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        acc += (" + fin[0] + " + " + fin[1] + ") + (" + fin[2] + " + " + fin[3] + ");\n";
    } else {
        src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {\n";
        src += v2Loads(cls, false, "i", "        ", L.steps, true);
        std::vector<std::string> lines;
        std::string fin = v2Steps(L.steps, true, cls, false, 0, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        acc += " + fin + ";\n";
    }
    src += "    }\n";
    src += "    __shared__ float sh[256];\n";
    src += "    sh[threadIdx.x] = acc;\n";
    src += "    __syncthreads();\n";
    src += "    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {\n";
    src += "        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];\n";
    src += "        __syncthreads();\n";
    src += "    }\n";
    src += "    if (threadIdx.x == 0) atomicAdd(out, sh[0]);\n";
    src += "}\n";
    return src;
}

// ---------------------------------------------------------------------------------------------
// Plan emission
// ---------------------------------------------------------------------------------------------
struct EmittedPlan {
    std::string id, workload, mode;
    long long fixedN = 0;
    int kernels = 0;
    double floatsPerElem = 0.0;
    std::vector<std::string> nodeNames;
    std::vector<int> nodeKind;     // 0 input, 2 temp, 3 output
    std::vector<int> nodeScalesN;  // 1 if the tensor has n elements, 0 if it has 1
    std::string source;
};

static bool isLeaf(const Node* n) { return n->op == OpKind::Input || n->op == OpKind::Const; }

static EmittedPlan emitPlan(const Workload& w, const std::string& mode, long long N, long long fixedN, const std::string& id) {
    const bool fuse = (mode != "unfused_v2");
    const bool v1 = (mode == "fused_v1");
    Plan p = makePlan(w, N, fuse);
    const Graph& g = p.graph;
    TopoResult topo = topologicalSort(g);
    EmittedPlan e;
    e.id = id; e.workload = w.name; e.mode = mode; e.fixedN = fixedN;

    std::map<int, int> slot;  // node id -> index into d[]
    for (size_t i = 0; i < topo.order.size(); ++i) {
        const Node* n = g.node(topo.order[i]);
        slot[n->id] = static_cast<int>(i);
        e.nodeNames.push_back(n->debugName);
        e.nodeKind.push_back(isLeaf(n) ? 0 : (n->debugName == "y" ? 3 : 2));
        long long c = p.counts.at(n->id);
        if (c != 1 && c != N) throw std::runtime_error("workload tensor is neither scalar nor [N]");
        e.nodeScalesN.push_back(c == N && N != 1 ? 1 : 0);
    }
    auto cntExpr = [&](int nodeId) -> std::string {
        if (v1) return std::to_string(p.counts.at(nodeId));
        return p.counts.at(nodeId) == 1 ? std::string("1") : std::string("n");
    };

    std::string kernels, launches;
    double floats = 0.0;
    for (int nodeId : topo.order) {
        const Node* n = g.node(nodeId);
        if (isLeaf(n)) continue;
        e.kernels++;
        const bool red = isReductionNode(n);
        LoweredNode L = lowerNode(n, p.shapes, p.counts);
        std::string kname = "k_" + id + "_" + n->debugName;
        std::string outD = "d[" + std::to_string(slot.at(nodeId)) + "]";
        std::vector<std::string> extD;
        for (const Value& in : n->inputs) extD.push_back("d[" + std::to_string(slot.at(in.nodeId)) + "]");
        // traffic model: every non-scalar input read once, plus the non-scalar output written once
        for (const Value& in : n->inputs) if (p.counts.at(in.nodeId) == N && N != 1) floats += 1.0;
        if (p.counts.at(nodeId) == N && N != 1) floats += 1.0;

        if (v1) {
            kernels += generateCudaKernelForNode(kname, n, L) + "\n";
            long long extent = red ? L.nest.loops.back().extent : p.counts.at(nodeId);
            std::string args;
            for (const auto& d : extD) args += d + ", ";
            for (const Value& in : n->inputs) args += std::to_string(p.counts.at(in.nodeId)) + ", ";
            args += outD;
            if (!red) args += ", " + std::to_string(extent);
            if (red) launches += "    cudaMemsetAsync(" + outD + ", 0, sizeof(float), st);\n";
            launches += "    HAMMER_LAUNCH(" + kname + ", static_cast<unsigned>((" + std::to_string(extent) + "LL + 255) / 256), 256, st, " + args + ");\n";
            continue;
        }

        // v2: classify every external input against the loop extent of this kernel.
        long long extent = red ? L.nest.loops.back().extent : p.counts.at(nodeId);
        std::vector<int> cls;
        bool anyGeneral = false, allFullOrScalar = true;
        for (const Value& in : n->inputs) {
            long long c = p.counts.at(in.nodeId);
            int k = (c == extent) ? FULL : (c == 1 ? SCALAR : GENERAL);
            if (extent == 1) k = (c == 1) ? FULL : GENERAL;  // a size-1 kernel reading a scalar: plain index 0
            cls.push_back(k);
            if (k == GENERAL) anyGeneral = true;
        }
        (void)allFullOrScalar;
        if (red && extent != N) throw std::runtime_error("reduction extent must equal N for these workloads");
        const bool canVec = !anyGeneral && extent == N;
        std::string ksrc = red ? v2ReductionKernel(kname + "_lane1", L, n->inputs.size(), cls, false)
                               : v2ElementwiseKernel(kname + "_lane1", L, n->inputs.size(), cls, false);
        kernels += ksrc + "\n";
        if (canVec)
            kernels += (red ? v2ReductionKernel(kname + "_lane4", L, n->inputs.size(), cls, true)
                            : v2ElementwiseKernel(kname + "_lane4", L, n->inputs.size(), cls, true)) + "\n";

        std::string cn = red ? "n" : cntExpr(nodeId);
        std::string args;
        for (const auto& d : extD) args += d + ", ";
        args += outD + ", " + cn;
        for (size_t i = 0; i < n->inputs.size(); ++i)
            if (cls[i] == GENERAL) args += ", " + cntExpr(n->inputs[i].nodeId);
        launches += "    {\n";
        if (red) launches += "        cudaMemsetAsync(" + outD + ", 0, sizeof(float), st);\n";
        launches += "        const long long cn = " + cn + ";\n";
        if (canVec) {
            launches += "        if ((cn & 3) == 0) {\n";
            launches += "            HAMMER_LAUNCH(" + kname + "_lane4, hammer_grid(" + kname + "_lane4, cn / 4), 256, st, " + args + ");\n";
            launches += "        } else {\n";
            launches += "            HAMMER_LAUNCH(" + kname + "_lane1, hammer_grid(" + kname + "_lane1, cn), 256, st, " + args + ");\n";
            launches += "        }\n";
        } else {
            launches += "        HAMMER_LAUNCH(" + kname + "_lane1, hammer_grid(" + kname + "_lane1, cn), 256, st, " + args + ");\n";
        }
        launches += "    }\n";
    }
    e.floatsPerElem = floats;
    std::string s = "// GENERATED by 110_hammer_bench_codegen.cc -- plan " + id + " (workload " + w.name + ", mode " + mode + ")\n";
    s += "// Kernels: " + std::to_string(e.kernels) + "   modelled traffic: " + std::to_string(static_cast<int>(floats)) + " floats per element\n";
    s += "#pragma once\n\n" + kernels;
    s += "inline void hammer_run_" + id + "(float** d, long long n, cudaStream_t st) {\n    (void)n;\n" + launches + "}\n";
    e.source = s;
    return e;
}

static void writeText(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << text;
}

int main(int argc, char** argv) {
    std::string outDir = "generated";
    std::vector<long long> v1Sizes = {65536, 1048576, 16777216, 67108864};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--v1-sizes" && i + 1 < argc) {
            v1Sizes.clear();
            std::stringstream ss(argv[++i]); std::string tok;
            while (std::getline(ss, tok, ',')) v1Sizes.push_back(std::stoll(tok));
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    mkdir(outDir.c_str(), 0755);
    const long long NSYM = 4096;  // symbolic size used to generate the n-independent v2 plans

    std::vector<EmittedPlan> plans;
    bool ok = true;
    std::printf("=== Chapter 36: generating Part 8 benchmark plans ===\n\n");
    for (const Workload& w : workloads()) {
        std::string report;
        bool sem = fusionPreservesSemantics(w, report);
        std::printf("[%s] fusion preserves semantics (interpreter, N=64): %s  (%s)\n", w.name.c_str(), sem ? "yes" : "NO", report.c_str());
        ok = ok && sem;
        plans.push_back(emitPlan(w, "unfused_v2", NSYM, 0, w.name + "_unfused_v2"));
        plans.push_back(emitPlan(w, "fused_v2", NSYM, 0, w.name + "_fused_v2"));
        for (long long n : v1Sizes) plans.push_back(emitPlan(w, "fused_v1", n, n, w.name + "_fused_v1_n" + std::to_string(n)));
    }
    std::string reg = "// GENERATED by 110_hammer_bench_codegen.cc -- plan registry\n#pragma once\n";
    reg += "#ifndef HAMMER_LAUNCH\n#define HAMMER_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)\n#endif\n";
    reg += "#include <map>\n";
    reg += "#ifndef HAMMER_PROBE_CAP\n#define HAMMER_PROBE_CAP() 0\n#endif\n";
    reg += "static inline int hammer_sm_count() {\n    static int v = 0;\n    if (!v) { int sm = 0; cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0); v = (sm > 0 ? sm : 1); }\n    return v;\n}\n";
    reg += "// Grid for a grid-stride kernel of 256-thread blocks: exactly one full resident wave (the occupancy the compiler\n";
    reg += "// reports for THIS kernel, times the SM count), or fewer blocks if the work does not fill it. A fixed blocks-per-SM\n";
    reg += "// cap would leave a partly filled second wave whenever registers limit residency below the cap.\n";
    reg += "template <class K> static inline unsigned hammer_grid(K kernel, long long work, int waves = 1) {\n";
    reg += "    static std::map<const void*, int> cache;\n    const void* key = reinterpret_cast<const void*>(kernel);\n";
    reg += "    auto it = cache.find(key);\n    if (it == cache.end()) { int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, 256, 0); if (nb < 1) nb = 1; it = cache.emplace(key, nb).first; }\n";
    reg += "    long long cap = static_cast<long long>(it->second) * hammer_sm_count() * waves;\n    long long b = (work + 255) / 256;\n    if (b < 1) b = 1;\n    if (b > cap) b = cap;\n    if (HAMMER_PROBE_CAP() > 0 && b > HAMMER_PROBE_CAP()) b = HAMMER_PROBE_CAP();\n    return static_cast<unsigned>(b);\n}\n\n";
    for (const EmittedPlan& e : plans) {
        writeText(outDir + "/hammer_" + e.id + ".cuh", e.source);
        reg += "#include \"hammer_" + e.id + ".cuh\"\n";
    }
    reg += "\nstruct HammerPlan {\n    const char* id; const char* workload; const char* mode; long long fixedN; int kernels; double floatsPerElem;\n";
    reg += "    int numNodes; const char* const* names; const int* kind; const int* scalesN;\n    void (*run)(float**, long long, cudaStream_t);\n};\n\n";
    for (const EmittedPlan& e : plans) {
        reg += "static const char* const hn_" + e.id + "[] = {";
        for (const auto& s : e.nodeNames) reg += "\"" + s + "\",";
        reg += "};\nstatic const int hk_" + e.id + "[] = {";
        for (int k : e.nodeKind) reg += std::to_string(k) + ",";
        reg += "};\nstatic const int hs_" + e.id + "[] = {";
        for (int k : e.nodeScalesN) reg += std::to_string(k) + ",";
        reg += "};\n";
    }
    reg += "\nstatic const HammerPlan hammer_plans[] = {\n";
    for (const EmittedPlan& e : plans) {
        reg += "    {\"" + e.id + "\", \"" + e.workload + "\", \"" + e.mode + "\", " + std::to_string(e.fixedN) + "LL, " +
               std::to_string(e.kernels) + ", " + std::to_string(e.floatsPerElem) + ", " + std::to_string(e.nodeNames.size()) +
               ", hn_" + e.id + ", hk_" + e.id + ", hs_" + e.id + ", hammer_run_" + e.id + "},\n";
    }
    reg += "};\nstatic const int hammer_num_plans = " + std::to_string(plans.size()) + ";\n";
    writeText(outDir + "/hammer_registry.cuh", reg);

    std::printf("\n%-34s %8s %8s %10s\n", "plan", "kernels", "N-fixed", "floats/elem");
    for (const EmittedPlan& e : plans)
        std::printf("%-34s %8d %8lld %10.1f\n", e.id.c_str(), e.kernels, e.fixedN, e.floatsPerElem);
    std::printf("\nwrote %zu plans to %s/\n", plans.size(), outDir.c_str());
    if (!ok) { std::printf("FAILED: fusion changed a result\n"); return 1; }
    std::printf("generation complete\n");
    return 0;
}
