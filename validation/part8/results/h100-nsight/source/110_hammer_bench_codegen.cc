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


// STRUCTURAL GUARD. hammer_core.hpp's boundedReductionFusionPass (Chapter 18, unedited) emits a single-step binary node with
// out.addBinary(op, externalInputs[0], externalInputs[1]). When both operands of that node are the SAME value, the external inputs are
// de-duplicated to ONE entry and externalInputs[1] is read out of bounds. Under -D_GLIBCXX_ASSERTIONS the generator aborts there, under
// AddressSanitizer it reports a heap-buffer-overflow, and without either it happens to read a stale value (an earlier version of this file
// asserted that stale value, which asserted undefined behaviour; it no longer does). The pattern is any binary node whose two operands are
// the same node: y = t*t with t materialised, or y = a*a with a a plain input. The generator therefore REFUSES to run the fusion pass on a
// graph that contains it. The rematerializing rewrite removes it from the cases below (the clones give the node distinct operands).
static bool hasSelfUse(const Graph& g) {
    for (const auto& n : g.nodes())
        if (n->op != OpKind::Input && n->op != OpKind::Const && n->inputs.size() == 2 && n->inputs[0].nodeId == n->inputs[1].nodeId) return true;
    return false;
}

// ---------------------------------------------------------------------------------------------
// Rematerialization (post-hoc, Part 8 Chapter 41). Chapter 16's pass materializes an elementwise result that has
// two consumers (diamond's t5: one feeds the Sum, one feeds the output), because inlining it into both would
// compute it twice. For a CHEAP cone over ONE full-size input that is the wrong trade on a memory-bound machine:
// storing t5 and reading it back costs more bytes than reading `a` again. This pass runs BEFORE the book's fusion
// pass, clones such a cone once per extra use, and leaves the unchanged boundedReductionFusionPass to fuse each copy
// into its consumer. hammer_core.hpp is untouched.
//
// Profitability, in floats of traffic per element (scalars are free):
//   materialize: read the F full-size frontier tensors once, write X, read X back k times     = F + 1 + k
//   rematerialize: every one of the k uses re-reads the frontier                               = k * F
//   clone iff k * F < F + 1 + k   (so k = 2 allows F <= 2, k >= 3 allows F <= 1), and the cone has <= 32 ops.
// Legality: Add/Mul/ReLU only; never a Sum, Input or Const; never the output "y"; full-size only.
// ---------------------------------------------------------------------------------------------
struct RematCandidate { std::string name; int uses = 0, F = 0, ops = 0; bool profitable = false, take = false; };
struct RematStats { int cones = 0, clones = 0; std::string log; std::vector<RematCandidate> cands; };

// force = true skips ONLY the profitability test (the cost rule). Every legality check (Add/Mul/ReLU only, never "y", full-size
// only, the cone-size limit and the clone budget) still applies, so a forced plan is a plan the rule might have chosen on other
// shapes, never an illegal one.
static Graph rematerializeCheapCones(const Graph& g, const std::map<int, long long>& counts, long long N,
                                     int maxConeOps, RematStats& st, bool force = false) {
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("remat: graph is not acyclic");
    std::map<int, int> consumers;  // EDGE uses, which is what boundedReductionFusionPass counts
    for (const auto& n : g.nodes()) consumers[n->id] = 0;
    for (const auto& n : g.nodes()) for (const Value& in : n->inputs) consumers[in.nodeId]++;
    auto isEw = [&](const Node* n) { return n->op == OpKind::Add || n->op == OpKind::Mul || n->op == OpKind::ReLU; };
    // cone(X): X plus every Add/Mul/ReLU input reached through single-consumer edges (what fusion would inline anyway)
    std::function<void(int, std::vector<int>&, std::set<int>&)> cone = [&](int id, std::vector<int>& nodes, std::set<int>& frontier) {
        nodes.push_back(id);
        for (const Value& in : g.node(id)->inputs) {
            const Node* p = g.node(in.nodeId);
            if (isEw(p) && consumers.at(p->id) == 1) cone(p->id, nodes, frontier); else frontier.insert(p->id);
        }
    };
    std::set<int> rematRoots;
    int cloneBudget = static_cast<int>(g.size());   // total clones may not exceed the original graph size
    for (int id : topo.order) {
        const Node* n = g.node(id);
        if (!isEw(n) || consumers.at(id) < 2 || n->debugName == "y") continue;
        if (counts.at(id) != N || N == 1) continue;   // scalar cones are never worth cloning
        std::vector<int> nodes; std::set<int> frontier; cone(id, nodes, frontier);
        int F = 0;
        for (int f : frontier) if (counts.at(f) != 1) ++F;
        const int k = consumers.at(id);
        const int cost = static_cast<int>(nodes.size()) * (k - 1);
        const bool profitable = k * F < F + 1 + k;
        const bool take = (profitable || force) && static_cast<int>(nodes.size()) <= maxConeOps && cost <= cloneBudget;
        st.cands.push_back({n->debugName, k, F, static_cast<int>(nodes.size()), profitable, take});
        st.log += "  candidate " + n->debugName + ": uses=" + std::to_string(k) + " cone ops=" + std::to_string(nodes.size()) +
                  " full-size inputs F=" + std::to_string(F) + " remat traffic " + std::to_string(k * F) + " vs materialize " +
                  std::to_string(F + 1 + k) + (take ? " -> REMAT\n" : " -> keep\n");
        if (take) { rematRoots.insert(id); st.cones++; cloneBudget -= cost; }
    }
    Graph out;
    // Reserve EVERY original name before assigning clone names: a later original node may already be named
    // t_r1, and two cloned cones may otherwise reuse the same child/suffix combination.
    std::set<std::string> allocatedNames;
    for (const auto& n : g.nodes())
        if (!allocatedNames.insert(n->debugName).second)
            throw std::runtime_error("remat: duplicate original name " + n->debugName);
    auto cloneName = [&](const std::string& base) {
        std::string name = base;
        int serial = 0;
        while (!allocatedNames.insert(name).second) name = base + "_u" + std::to_string(++serial);
        return name;
    };
    std::map<int, Value> primary;           // old id -> new value (first copy)
    std::map<int, int> usesSeen;            // remat root -> uses handed out so far
    std::function<Value(int, const std::string&)> cloneCone = [&](int id, const std::string& sfx) -> Value {
        const Node* n = g.node(id);
        if (!(isEw(n) && (consumers.at(id) == 1 || rematRoots.count(id)))) return primary.at(id);
        std::vector<Value> ins;
        for (const Value& in : n->inputs) {
            const Node* p = g.node(in.nodeId);
            ins.push_back((isEw(p) && consumers.at(p->id) == 1) ? cloneCone(p->id, sfx) : primary.at(p->id));
        }
        st.clones++;
        const std::string name = cloneName(n->debugName + sfx);
        if (n->op == OpKind::ReLU) return out.addUnary(OpKind::ReLU, ins[0], name);
        return out.addBinary(n->op, ins[0], ins[1], name);
    };
    // The ORIGINAL goes to the first use and clones to the others: if every use got a clone, the original would have
    // no consumer and the fusion pass would still emit it as a dead kernel.
    auto operandFor = [&](int oldIn) -> Value {
        if (!rematRoots.count(oldIn)) return primary.at(oldIn);
        int k = usesSeen[oldIn]++;
        if (k == 0) return primary.at(oldIn);
        return cloneCone(oldIn, "_r" + std::to_string(k));
    };
    for (int id : topo.order) {
        const Node* n = g.node(id);
        Value v;
        if (n->op == OpKind::Input) v = out.addInput(n->debugName);
        else if (n->op == OpKind::Const) v = out.addConst(n->constValue, n->debugName);
        else if (n->op == OpKind::Sum || n->op == OpKind::ReLU) v = out.addUnary(n->op, operandFor(n->inputs[0].nodeId), n->debugName);
        else if (n->op == OpKind::Add || n->op == OpKind::Mul) {
            Value l = operandFor(n->inputs[0].nodeId); Value r = operandFor(n->inputs[1].nodeId);
            v = out.addBinary(n->op, l, r, n->debugName);
        } else throw std::runtime_error("remat: unexpected fused node in input graph");
        primary[id] = v;
    }
    std::set<std::string> names;
    for (const auto& n : out.nodes()) if (!names.insert(n->debugName).second) throw std::runtime_error("remat: duplicate name " + n->debugName);
    std::map<int, int> cons2;
    for (const auto& n : out.nodes()) for (const Value& in : n->inputs) cons2[in.nodeId]++;
    for (const auto& n : out.nodes())
        if (n->op != OpKind::Input && n->op != OpKind::Const && n->debugName != "y" && cons2[n->id] == 0)
            throw std::runtime_error("remat: node " + n->debugName + " has no consumer (it would become a dead kernel)");
    return out;
}

static Plan makePlan(const Workload& w, long long N, bool fuse, bool remat = false, RematStats* rsOut = nullptr) {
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
    if (remat) {
        RematStats rs;
        Graph r = rematerializeCheapCones(g, counts, N, 32, rs);
        std::map<int, Shape> d2;
        for (const auto& n : r.nodes())
            if (n->op == OpKind::Input)
                for (const auto& kv : w.inputs) if (kv.first == n->debugName) d2[n->id] = kv.second ? Shape{{static_cast<int>(N)}} : Shape{};
        g = std::move(r);
        shapes = inferShapes(g, d2);
        counts.clear();
        for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
        if (rsOut) *rsOut = rs;
    }
    Plan p;
    if (!fuse) { p.graph = std::move(g); p.shapes = shapes; p.counts = counts; return p; }
    if (hasSelfUse(g)) { std::fprintf(stderr, "generator: refusing to fuse a graph with a binary node whose two operands are the same value (see hasSelfUse)\n"); std::exit(2); }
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


// Self-checks for the rematerialization pass, run at generation time. A held-out set of graphs the pass was NOT
// designed around, with the decision it must make, and the interpreter comparing every rewritten graph with the
// original. A wrong decision or a changed answer fails generation (the generator exits nonzero).
//
// Chapter 42 adds the three graphs whose decisions straddle the cost rule's boundary k*F == F+1+k (help, tie, lose), and for each
// of them the generator's OWN count of floats moved per element by the whole fused plan, with the rewrite (forced recompute) and
// without it (materialise). planTraffic() is that count: every fused kernel reads each distinct full-size input once and writes its
// output once if it is full-size; scalars (reduction results) are free.
static long long planTraffic(const Graph& g, const std::map<int, long long>& counts, long long N) {
    if (hasSelfUse(g)) return -1;      // the fusion pass cannot be run on this graph (see hasSelfUse)
    FusionResult fr = boundedReductionFusionPass(g, counts, 1000000);
    std::map<int, long long> c;
    for (const auto& n : fr.graph.nodes()) c[n->id] = counts.at(fr.representativeOldId.at(n->id));
    long long total = 0;
    for (const auto& n : fr.graph.nodes()) {
        if (n->op == OpKind::Input || n->op == OpKind::Const) continue;
        std::set<int> distinct;
        for (const Value& in : n->inputs) if (c.at(in.nodeId) == N) distinct.insert(in.nodeId);
        total += static_cast<long long>(distinct.size()) + (c.at(n->id) == N ? 1 : 0);
    }
    return total;
}

struct RematCase {
    std::string name; int expectCones;
    std::function<void(Graph&, std::map<std::string, Value>&)> build;
    std::vector<std::string> extra = {};   // additional FULL-SIZE inputs (d, e): the tie and lose graphs must have every input full-size
    std::string root = "";                 // the candidate whose (uses, F) is checked
    int expectK = -1, expectF = -1;
    int expectForcedCones = -1;            // cones taken when the profitability test is skipped (legality still applies)
    int trafficMaterialise = -1, trafficRecompute = -1;   // floats per element for the whole plan, without / with the rewrite
    // The fused plan of the UNREWRITTEN graph (the "materialise" arm) must also compute the right answer, EXCEPT for a graph that contains a
    // binary node with the same value on both operands: hammer_core.hpp's fusion pass reads out of bounds there (see hasSelfUse), so the
    // generator refuses to build that arm. The flag below says the case is such a graph; the case then asserts that the guard fires, that no
    // fusion pass was run on the unrewritten graph, and that the rewritten graphs (which no longer contain the pattern) are still correct.
    bool selfUseGuard = false;
    int expectClones = -1;                 // number of cloned nodes in the auto plan (a clone of a reduction would show up here)
};
static bool rematSelfChecks(std::string& report) {
    const long long N = 64;
    std::vector<RematCase> cases = {
        {"k=2, F=2: t=a*c+a feeds sum and y", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"], c = v["c"];
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, a, c, "t1"), a, "t");
            Value s = g.addUnary(OpKind::Sum, t, "s");
            g.addBinary(OpKind::Add, s, g.addBinary(OpKind::Mul, t, c, "y2"), "y"); }, {}, "t", 2, 2, 1, 7, 5},
        {"k=3, F=2: three uses of a two-input cone must be refused (the boundary k*F == F+1+k)", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"], c = v["c"];
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, a, c, "t1"), a, "t");
            Value s = g.addUnary(OpKind::Sum, t, "s");
            Value u = g.addBinary(OpKind::Mul, t, c, "u");
            Value w2 = g.addBinary(OpKind::Add, t, c, "w2");
            g.addBinary(OpKind::Add, g.addBinary(OpKind::Add, s, u, "p"), w2, "y"); }, {}, "t", 3, 2, 1},
        {"k=3, F=1: three uses of a one-input cone are recomputed", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value c = v["c"];
            Value t = g.addUnary(OpKind::ReLU, v["a"], "t");
            Value s = g.addUnary(OpKind::Sum, t, "s");
            Value u = g.addBinary(OpKind::Mul, t, c, "u");
            Value w2 = g.addBinary(OpKind::Add, t, c, "w2");
            g.addBinary(OpKind::Add, g.addBinary(OpKind::Add, s, u, "p"), w2, "y"); }, {}, "t", 3, 1, 1},
        {"tie, k=2, F=3: t=a*c+d, all inputs full-size, rule says keep (6 < 6 is false)", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, v["a"], v["c"], "t1"), v["d"], "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s"), t, "y"); }, {"d"}, "t", 2, 3, 1, 7, 7},
        {"lose, k=2, F=4: t=a*c+d*e, all inputs full-size, rule says keep (8 < 7 is false)", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, v["a"], v["c"], "t1"), g.addBinary(OpKind::Mul, v["d"], v["e"], "t2"), "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s"), t, "y"); }, {"d", "e"}, "t", 2, 4, 1, 8, 9},
        {"self-use: y = t*t", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"], b = v["b"];
            Value t = g.addBinary(OpKind::Mul, g.addUnary(OpKind::ReLU, a, "r"), b, "t");
            g.addBinary(OpKind::Mul, t, t, "y"); }, {}, "t", 2, 1, 1, -1, -1, true},
        {"clone-name collision: a live original already owns t_r1", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addUnary(OpKind::ReLU, v["a"], "t");
            Value existing = g.addUnary(OpKind::ReLU, v["a"], "t_r1");
            Value square = g.addBinary(OpKind::Mul, t, t, "square");
            g.addBinary(OpKind::Add, square, existing, "y"); }, {}, "", -1, -1, -1, -1, -1, true},
        {"the cone IS the output: nothing to clone, even when forced", 0, [](Graph& g, std::map<std::string, Value>& v) {
            g.addUnary(OpKind::ReLU, g.addBinary(OpKind::Mul, v["a"], v["b"], "t"), "y"); }, {}, "", -1, -1, 0},
        {"a shared REDUCTION is never cloned, even when forced", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value s = g.addUnary(OpKind::Sum, v["a"], "s");
            g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, v["a"], s, "u"), s, "y"); }, {}, "", -1, -1, 0},
        {"a 33-op cone is over the size limit: refused even when forced", 0, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = v["a"];
            for (int i = 0; i < 33; ++i) t = g.addBinary(OpKind::Add, t, v["c"], "c" + std::to_string(i));
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s"), t, "y"); }, {}, "c32", 2, 2, 0},
        {"a reduction feeding a cone is a frontier input, never part of the clone", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value a = v["a"];
            Value s0 = g.addUnary(OpKind::Sum, a, "s0");
            Value t = g.addBinary(OpKind::Mul, a, s0, "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s1"), t, "y"); }, {}, "t", 2, 1, 1, -1, -1, false, 1},
        {"cone feeding two Sums", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value t = g.addBinary(OpKind::Mul, g.addUnary(OpKind::ReLU, v["a"], "r"), v["b"], "t");
            g.addBinary(OpKind::Add, g.addUnary(OpKind::Sum, t, "s1"), g.addUnary(OpKind::Sum, t, "s2"), "y"); }},
        {"nested: a shared cone inside a second reduction", 1, [](Graph& g, std::map<std::string, Value>& v) {
            Value b = v["b"];
            Value t3 = g.addBinary(OpKind::Add, g.addBinary(OpKind::Mul, g.addUnary(OpKind::ReLU, v["a"], "t1"), b, "t2"), b, "t3");
            Value s = g.addUnary(OpKind::Sum, t3, "s");
            Value s2 = g.addUnary(OpKind::Sum, g.addBinary(OpKind::Mul, t3, b, "y2"), "s2");
            g.addBinary(OpKind::Add, s, s2, "y"); }},
    };
    bool ok = true;
    report.clear();
    for (const RematCase& rc : cases) {
        Graph g;
        std::map<std::string, Value> in;
        std::map<int, Shape> declared;
        std::map<std::string, std::vector<float>> inputs;
        std::vector<std::string> names = {"a", "b", "c"};
        for (const std::string& e : rc.extra) names.push_back(e);
        std::map<std::string, bool> isVec;
        for (const std::string& nm : names) {
            Value v = g.addInput(nm);
            in[nm] = v;
            const bool vec = nm != "b";     // b is the scalar input, unless a case does not use it
            isVec[nm] = vec;
            declared[v.nodeId] = vec ? Shape{{static_cast<int>(N)}} : Shape{};
            std::vector<float> d(vec ? static_cast<size_t>(N) : 1u);
            for (size_t i = 0; i < d.size(); ++i) d[i] = std::sin(0.31f * static_cast<float>(i) + nm[0]) * 0.8f;
            if (!vec) d[0] = 0.6f;
            inputs[nm] = d;
        }
        rc.build(g, in);
        std::map<int, Shape> shapes = inferShapes(g, declared);
        std::map<int, long long> counts;
        for (const auto& kv : shapes) counts[kv.first] = numElements(kv.second);
        auto A = evaluateArrays(g, inputs, counts);
        // One helper: rewrite (auto or forced), run the interpreter on the rewritten and on the fused rewritten graph, return worst difference.
        struct Outcome { RematStats rs; float worst; long long traffic; };
        auto trial = [&](bool force) {
            Outcome o; o.worst = 0.0f;
            Graph r = rematerializeCheapCones(g, counts, N, 32, o.rs, force);
            std::map<int, Shape> d2;
            for (const auto& n : r.nodes()) if (n->op == OpKind::Input) d2[n->id] = declared.at(in.at(n->debugName).nodeId);
            std::map<int, Shape> shapes2 = inferShapes(r, d2);
            std::map<int, long long> counts2;
            for (const auto& kv : shapes2) counts2[kv.first] = numElements(kv.second);
            auto B = evaluateArrays(r, inputs, counts2);
            if (hasSelfUse(r)) { o.worst = 1e9f; o.traffic = -1; return o; }   // the rewrite must remove the pattern; the fusion pass is never run on it
            FusionResult fr = boundedReductionFusionPass(r, counts2, 1000000);
            std::map<int, long long> counts3;
            for (const auto& n : fr.graph.nodes()) counts3[n->id] = counts2.at(fr.representativeOldId.at(n->id));
            auto C = evaluateArrays(fr.graph, inputs, counts3);
            for (const auto* X : {&B, &C}) {
                const auto& ya = A.at("y"); const auto& yb = X->at("y");
                if (ya.size() != yb.size()) { o.worst = 1e9f; continue; }
                for (size_t i = 0; i < ya.size(); ++i) o.worst = std::max(o.worst, std::fabs(ya[i] - yb[i]) / (1.0f + std::fabs(ya[i])));
            }
            o.traffic = planTraffic(r, counts2, N);
            return o;
        };
        const Outcome au = trial(false), fo = trial(true);
        const bool guardFires = hasSelfUse(g);
        const long long keepTraffic = planTraffic(g, counts, N);
        float keepWorst = 0.0f;
        if (!guardFires) {
            FusionResult kf = boundedReductionFusionPass(g, counts, 1000000);
            std::map<int, long long> kc;
            for (const auto& n : kf.graph.nodes()) kc[n->id] = counts.at(kf.representativeOldId.at(n->id));
            auto K = evaluateArrays(kf.graph, inputs, kc);
            const auto& ya = A.at("y"); const auto& yb = K.at("y");
            if (ya.size() != yb.size()) keepWorst = 1e9f;
            else for (size_t i = 0; i < ya.size(); ++i) keepWorst = std::max(keepWorst, std::fabs(ya[i] - yb[i]) / (1.0f + std::fabs(ya[i])));
        }
        bool right = (au.rs.cones == rc.expectCones) && au.worst <= 1e-5f && fo.worst <= 1e-5f;
        std::string detail;
        if (guardFires != rc.selfUseGuard) { right = false; detail += std::string(" the self-use guard ") + (guardFires ? "FIRED but the case does not expect it;" : "did NOT fire but the case expects it;"); }
        if (guardFires) detail += " self-use guard: the unrewritten graph has a binary node with the same operand twice, so its fusion pass was NOT run (out-of-bounds in hammer_core.hpp);";
        else if (keepWorst > 1e-5f) { right = false; detail += " the unrewritten fused plan is WRONG (worst " + std::to_string(keepWorst) + ");"; }
        if (rc.expectForcedCones >= 0 && fo.rs.cones != rc.expectForcedCones) { right = false; detail += " forced cones=" + std::to_string(fo.rs.cones) + " (expected " + std::to_string(rc.expectForcedCones) + ");"; }
        for (const RematCandidate& cd : fo.rs.cands) if (cd.take && (cd.name == "y" || cd.name == "s")) { right = false; detail += " forced pass took " + cd.name + ";"; }
        if (rc.expectClones >= 0 && au.rs.clones != rc.expectClones) { right = false; detail += " clones=" + std::to_string(au.rs.clones) + " (expected " + std::to_string(rc.expectClones) + ");"; }
        if (!rc.root.empty()) {
            const RematCandidate* cd = nullptr;
            for (const RematCandidate& x : au.rs.cands) if (x.name == rc.root) cd = &x;
            if (!cd) { right = false; detail += " no candidate " + rc.root + ";"; }
            else {
                detail += " k=" + std::to_string(cd->uses) + " F=" + std::to_string(cd->F) + " k*F=" + std::to_string(cd->uses * cd->F) + " vs F+1+k=" + std::to_string(cd->F + 1 + cd->uses) + ";";
                if (rc.expectK >= 0 && (cd->uses != rc.expectK || cd->F != rc.expectF)) { right = false; detail += " EXPECTED k=" + std::to_string(rc.expectK) + " F=" + std::to_string(rc.expectF) + ";"; }
            }
        }
        if (rc.trafficMaterialise >= 0 && !guardFires) {
            detail += " plan traffic: materialise " + std::to_string(keepTraffic) + ", recompute " + std::to_string(fo.traffic) + ";";
            if (keepTraffic != rc.trafficMaterialise || fo.traffic != rc.trafficRecompute) { right = false; detail += " EXPECTED " + std::to_string(rc.trafficMaterialise) + " and " + std::to_string(rc.trafficRecompute) + ";"; }
        }
        ok = ok && right;
        report += std::string("  ") + (right ? "ok   " : "FAIL ") + rc.name + ": cones=" + std::to_string(au.rs.cones) + " (expected " +
                  std::to_string(rc.expectCones) + "), worst difference " + std::to_string(std::max(au.worst, fo.worst)) + "," + detail + "\n";
    }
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

// rev (post-hoc, Chapter 41.9): visit the elements of a grid-stride loop in DESCENDING order, so the output kernel of a
// two-pass plan starts at the end of the input that the first pass read last (most likely still in L2). Every output element
// is still computed from exactly the same inputs by exactly the same arithmetic; only the order of the visits changes.
static std::string v2ElementwiseKernel(const std::string& name, const LoweredNode& L, size_t numExt,
                                       const std::vector<int>& cls, bool vec4, bool rev = false) {
    std::string src = "__global__ void " + name + "(" + v2Params(numExt, cls, true) + ") {\n";
    src += v2Hoists(cls, L.steps);
    src += "    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;\n";
    if (vec4) {
        src += "    const long long n4 = n >> 2;\n";
        if (rev) {
            src += "    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n4; j += stride) {\n";
            src += "        const long long i = n4 - 1 - j;\n";
        } else {
            src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {\n";
        }
        src += v2Loads(cls, true, "i", "        ", L.steps, false);
        std::vector<std::string> lines; std::string fin[4];
        for (int lane = 0; lane < 4; ++lane) fin[lane] = v2Steps(L.steps, false, cls, true, lane, lines);
        for (const std::string& l : lines) src += "        " + l + "\n";
        src += "        reinterpret_cast<float4*>(out)[i] = make_float4(" + fin[0] + ", " + fin[1] + ", " + fin[2] + ", " + fin[3] + ");\n";
    } else {
        if (rev) {
            src += "    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; j < n; j += stride) {\n";
            src += "        const long long i = n - 1 - j;\n";
        } else {
            src += "    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {\n";
        }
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
    const bool rev = (mode == "fused_v2_remat_rev");   // post-hoc: remat plan whose elementwise (output) kernels visit elements in descending order
    Plan p = makePlan(w, N, fuse, mode == "fused_v2_remat" || rev);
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
                               : v2ElementwiseKernel(kname + "_lane1", L, n->inputs.size(), cls, false, rev);
        kernels += ksrc + "\n";
        if (canVec)
            kernels += (red ? v2ReductionKernel(kname + "_lane4", L, n->inputs.size(), cls, true)
                            : v2ElementwiseKernel(kname + "_lane4", L, n->inputs.size(), cls, true, rev)) + "\n";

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
    {
        std::string rr;
        bool rok = rematSelfChecks(rr);
        std::printf("rematerialization held-out checks: %s\n%s\n", rok ? "all passed" : "FAILED", rr.c_str());
        ok = ok && rok;
    }
    for (const Workload& w : workloads()) {
        std::string report;
        bool sem = fusionPreservesSemantics(w, report);
        std::printf("[%s] fusion preserves semantics (interpreter, N=64): %s  (%s)\n", w.name.c_str(), sem ? "yes" : "NO", report.c_str());
        ok = ok && sem;
        plans.push_back(emitPlan(w, "unfused_v2", NSYM, 0, w.name + "_unfused_v2"));
        plans.push_back(emitPlan(w, "fused_v2", NSYM, 0, w.name + "_fused_v2"));
        {   // post-hoc rematerialization (Chapter 41): registered only where it changes the plan; a no-op must reproduce fused_v2 exactly
            RematStats rs;
            Plan rp = makePlan(w, NSYM, true, true, &rs);
            std::printf("[%s] rematerialization: %d cone(s), %d clone(s)\n%s", w.name.c_str(), rs.cones, rs.clones, rs.log.c_str());
            if (rs.cones > 0) {
                plans.push_back(emitPlan(w, "fused_v2_remat", NSYM, 0, w.name + "_fused_v2_remat"));
                if (w.name == "diamond") {   // Chapter 41.9: the same plan with its output kernel walking the array backwards
                    plans.push_back(emitPlan(w, "fused_v2_remat_rev", NSYM, 0, w.name + "_fused_v2_remat_rev"));
                    // Static proof that the reverse plan differs from the remat plan ONLY in its loop headers: delete the two
                    // `const long long i = ... - 1 - j;` lines, turn the two `j` headers back into `i` headers, rename the plan id,
                    // and the text must equal the remat plan's text. (Correctness tests cannot tell that a reversal was applied at all.)
                    std::string a = plans[plans.size() - 1].source, b = plans[plans.size() - 2].source;
                    auto replaceAll = [](std::string t, const std::string& from, const std::string& to) {
                        size_t p = 0; int count = 0;
                        while ((p = t.find(from, p)) != std::string::npos) { t.replace(p, from.size(), to); p += to.size(); ++count; }
                        return std::make_pair(t, count);
                    };
                    int reversals = 0;
                    auto r1 = replaceAll(a, "        const long long i = n4 - 1 - j;\n", ""); reversals += r1.second;
                    auto r2 = replaceAll(r1.first, "        const long long i = n - 1 - j;\n", ""); reversals += r2.second;
                    std::string t = r2.first;
                    for (const char* pr : {"long long j = ", "; j < ", "; j += stride"}) {
                        std::string from = pr, to = pr; to[to.find('j')] = 'i';
                        t = replaceAll(t, from, to).first;
                    }
                    t = replaceAll(t, "fused_v2_remat_rev", "fused_v2_remat").first;
                    t = replaceAll(t, "mode fused_v2_remat)", "mode fused_v2_remat)").first;
                    const bool onlyHeaders = (reversals == 2) && (t == b);
                    std::printf("[%s] reverse-order plan differs from the remat plan only in its 2 loop headers: %s\n", w.name.c_str(), onlyHeaders ? "yes" : "NO");
                    ok = ok && onlyHeaders;
                }
            }
            else {
                EmittedPlan same = emitPlan(w, "fused_v2_remat", NSYM, 0, w.name + "_fused_v2");
                std::string a = same.source, b = plans.back().source;
                auto strip = [](std::string t) { size_t p; while ((p = t.find("fused_v2_remat")) != std::string::npos) t.replace(p, 14, "fused_v2"); return t; };
                const bool identical = strip(a) == strip(b);
                std::printf("[%s] rematerialization is a no-op here; plan identical to fused_v2: %s\n", w.name.c_str(), identical ? "yes" : "NO");
                ok = ok && identical;
            }
        }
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
