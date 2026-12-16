// Appendix H: Compiler Data Structures and Algorithms Primer
// 112_hash_consing_a_graph_builder_that_never_creates_a_duplicate.cpp
//
// Section H.2 -- hash-consing: a hash table consulted at the moment a
// node is created, so that a duplicate node is never built in the first
// place.
//
// Chapter 10's commonSubexpressionEliminationPass() already contains the
// idea: its keyToExistingValue map turns "is there already a node that
// computes exactly this?" into one lookup, instead of a comparison
// against every earlier node. That pass applies the idea AFTER a graph is
// built, by rebuilding the graph. Hash-consing applies the same idea one
// step earlier, inside the builder, and costs nothing extra in code: the
// builder owns the table. This file copies Chapter 4's Value/Node/Graph,
// Chapter 4's topologicalSort() and Chapter 10's cseKey() and
// commonSubexpressionEliminationPass() unchanged, then adds a
// HashConsBuilder and runs the SAME small program through both routes.
// The two routes agree on everything except one case: Chapter 10's key
// is order-sensitive, so add(a, b) and add(b, a) stay separate there,
// while the builder below sorts the two operands of a commutative
// operation before it looks them up.
//
// Compile: g++ -std=c++17 -Wall -Wextra -O2 112_hash_consing_a_graph_builder_that_never_creates_a_duplicate.cpp -o 112_driver
// Run:     ./112_driver
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <deque>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <unordered_map>

// ==================== Value / Node / Graph (from Chapter 4, unchanged) ====================

struct Value {
    int nodeId = -1;
    int outputIndex = 0;
};

enum class OpKind { Input, Const, Add, Mul, ReLU };

static std::string opKindStr(OpKind op) {
    switch (op) {
        case OpKind::Input: return "Input";
        case OpKind::Const: return "Const";
        case OpKind::Add:   return "Add";
        case OpKind::Mul:   return "Mul";
        default:            return "ReLU";
    }
}

struct Node {
    int id;
    OpKind op;
    std::string debugName;
    std::vector<Value> inputs;
    float constValue = 0.0f;
};

class Graph {
public:
    Value addInput(const std::string& name) { return addNode(OpKind::Input, {}, name); }
    Value addConst(float v, const std::string& name) {
        Value out = addNode(OpKind::Const, {}, name);
        nodes_.back()->constValue = v;
        return out;
    }
    Value addUnary(OpKind op, Value in, const std::string& name) { return addNode(op, {in}, name); }
    Value addBinary(OpKind op, Value lhs, Value rhs, const std::string& name) {
        return addNode(op, {lhs, rhs}, name);
    }
    const Node* node(int id) const { return nodes_.at(static_cast<size_t>(id)).get(); }
    size_t size() const { return nodes_.size(); }
    const std::vector<std::unique_ptr<Node>>& nodes() const { return nodes_; }

private:
    Value addNode(OpKind op, std::vector<Value> inputs, const std::string& name) {
        auto n = std::make_unique<Node>();
        n->id = nextId_++;
        n->op = op;
        n->debugName = name;
        n->inputs = std::move(inputs);
        int id = n->id;
        nodes_.push_back(std::move(n));
        return Value{id, 0};
    }
    std::vector<std::unique_ptr<Node>> nodes_;
    int nextId_ = 0;
};

// ==================== Topological sort (from Chapter 4, unchanged) ====================

struct TopoResult {
    std::vector<int> order;
    bool ok = true;
};

static TopoResult topologicalSort(const Graph& g) {
    std::map<int, int> inDegree;
    for (const auto& n : g.nodes()) inDegree[n->id] = static_cast<int>(n->inputs.size());
    std::deque<int> ready;
    for (const auto& n : g.nodes()) {
        if (inDegree[n->id] == 0) ready.push_back(n->id);
    }
    TopoResult result;
    while (!ready.empty()) {
        int id = ready.front();
        ready.pop_front();
        result.order.push_back(id);
        for (const auto& n : g.nodes()) {
            for (const Value& in : n->inputs) {
                if (in.nodeId == id) {
                    if (--inDegree[n->id] == 0) ready.push_back(n->id);
                }
            }
        }
    }
    result.ok = (result.order.size() == g.size());
    return result;
}

// ==================== cseKey() and the CSE pass (from Chapter 10, unchanged) ====================

// The canonical key describing exactly what a node computes, in terms
// of the NEW (already-deduplicated) graph being rebuilt: an Input's key
// is its own name; a Const's key is its literal value; an Add/Mul/
// ReLU's key is its op plus the NEW ids of its own (already-processed)
// operands. Two nodes with an identical key compute, by construction,
// the identical thing -- one of them is redundant.
static std::string cseKey(const Node* n, const std::map<int, Value>& oldIdToNewValue) {
    char buf[128];
    switch (n->op) {
        case OpKind::Input:
            return "input:" + n->debugName;
        case OpKind::Const:
            snprintf(buf, sizeof(buf), "const:%.9g", n->constValue);
            return buf;
        case OpKind::ReLU: {
            Value in = oldIdToNewValue.at(n->inputs[0].nodeId);
            snprintf(buf, sizeof(buf), "relu:%d", in.nodeId);
            return buf;
        }
        default: { // Add or Mul
            Value lhs = oldIdToNewValue.at(n->inputs[0].nodeId);
            Value rhs = oldIdToNewValue.at(n->inputs[1].nodeId);
            snprintf(buf, sizeof(buf), "%s:%d,%d", n->op == OpKind::Add ? "add" : "mul", lhs.nodeId, rhs.nodeId);
            return buf;
        }
    }
}

static Graph commonSubexpressionEliminationPass(const Graph& g) {
    TopoResult topo = topologicalSort(g);
    if (!topo.ok) throw std::runtime_error("commonSubexpressionEliminationPass: input graph is not acyclic");

    Graph result;
    std::map<int, Value> oldIdToNewValue;
    std::map<std::string, Value> keyToExistingValue;  // canonical key -> the node already built for it

    for (int oldId : topo.order) {
        const Node* n = g.node(oldId);
        std::string key = cseKey(n, oldIdToNewValue);

        auto found = keyToExistingValue.find(key);
        if (found != keyToExistingValue.end()) {
            // Something already built in THIS walk computes exactly this
            // -- reuse it. oldId is remapped, but nothing new is added.
            oldIdToNewValue[oldId] = found->second;
            continue;
        }

        // First time this exact key has been seen -- actually build it.
        Value newValue;
        if (n->op == OpKind::Input) {
            newValue = result.addInput(n->debugName);
        } else if (n->op == OpKind::Const) {
            newValue = result.addConst(n->constValue, n->debugName);
        } else if (n->inputs.size() == 1) {
            newValue = result.addUnary(n->op, oldIdToNewValue.at(n->inputs[0].nodeId), n->debugName);
        } else {
            newValue = result.addBinary(n->op, oldIdToNewValue.at(n->inputs[0].nodeId),
                                         oldIdToNewValue.at(n->inputs[1].nodeId), n->debugName);
        }
        keyToExistingValue[key] = newValue;
        oldIdToNewValue[oldId] = newValue;
    }
    return result;
}

// ==================== HashConsBuilder (new in this file) ====================
//
// Wraps a Graph. Every add*() call first builds a Key from the operation
// and its operands' ids, then looks the key up. A hit returns the node
// that already exists; a miss builds the node and remembers it. Because
// every operand is itself already the unique node for its own meaning,
// the key never has to look inside an operand: comparing two operands is
// comparing two integers. That is the whole reason one lookup is enough.
//
// A Const is keyed by the 32-bit pattern of its float, so 0.0 and -0.0 are
// different keys (they behave differently under division) and two NaNs
// with the same bits are one node.

struct Key {
    int op;
    int a;
    int b;
    uint32_t bits;
    std::string inputName; // the full identity; a hash collision must never merge inputs
    bool operator==(const Key& o) const { return op == o.op && a == o.a && b == o.b && bits == o.bits && inputName == o.inputName; }
};

struct KeyHash {
    size_t operator()(const Key& k) const {
        size_t h = static_cast<size_t>(k.op);
        h = h * 1000003u ^ static_cast<size_t>(k.a + 1);
        h = h * 1000003u ^ static_cast<size_t>(k.b + 1);
        h = h * 1000003u ^ static_cast<size_t>(k.bits);
        h = h * 1000003u ^ std::hash<std::string>()(k.inputName);
        return h;
    }
};

class HashConsBuilder {
public:
    // Opt in only when all operand values are finite and FP exception effects are outside the contract.
    explicit HashConsBuilder(bool commuteFiniteOperands = false) : commuteFiniteOperands_(commuteFiniteOperands) {}
    Value addInput(const std::string& name) {
        return lookup(Key{static_cast<int>(OpKind::Input), -1, -1, 0, name},
                      [&] { return g_.addInput(name); });
    }
    Value addConst(float v, const std::string& name) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return lookup(Key{static_cast<int>(OpKind::Const), -1, -1, bits, {}}, [&] { return g_.addConst(v, name); });
    }
    Value addUnary(OpKind op, Value in, const std::string& name) {
        return lookup(Key{static_cast<int>(op), in.nodeId, -1, 0, {}}, [&] { return g_.addUnary(op, in, name); });
    }
    Value addBinary(OpKind op, Value lhs, Value rhs, const std::string& name) {
        int x = lhs.nodeId, y = rhs.nodeId;
        // The finite-operand demo opts into commutative keys. Default keys
        // preserve operand order: NaN payload selection need not commute.
        // No mode reassociates expressions or models FP exception effects.
        if (commuteFiniteOperands_ && (op == OpKind::Add || op == OpKind::Mul) && x > y) std::swap(x, y);
        return lookup(Key{static_cast<int>(op), x, y, 0, {}}, [&] { return g_.addBinary(op, lhs, rhs, name); });
    }

    const Graph& graph() const { return g_; }
    long lookups() const { return lookups_; }
    long hits() const { return hits_; }

private:
    Value lookup(const Key& k, const std::function<Value()>& build) {
        ++lookups_;
        auto it = table_.find(k);
        if (it != table_.end()) { ++hits_; return it->second; }
        Value v = build();
        table_.emplace(k, v);
        return v;
    }
    Graph g_;
    bool commuteFiniteOperands_;
    std::unordered_map<Key, Value, KeyHash> table_;
    long lookups_ = 0;
    long hits_ = 0;
};

// ==================== The program, written once, run through either builder ====================
//
// The template lets one function body drive a plain Graph and a
// HashConsBuilder, so the two routes cannot differ by accident. It
// deliberately writes the same things more than once: the constant two,
// the sum a+b, the product by two, the relu of it, and a+b spelled both
// ways. It returns the final value.

template <class B>
static Value program(B& b) {
    Value a = b.addInput("a");
    Value bb = b.addInput("b");
    Value two1 = b.addConst(2.0f, "two");
    Value two2 = b.addConst(2.0f, "two_again");
    Value p = b.addBinary(OpKind::Add, a, bb, "p");
    Value q = b.addBinary(OpKind::Add, a, bb, "q");        // exact duplicate of p
    Value r = b.addBinary(OpKind::Add, bb, a, "r");        // the same sum, operands swapped
    Value m1 = b.addBinary(OpKind::Mul, p, two1, "m1");
    Value m2 = b.addBinary(OpKind::Mul, q, two2, "m2");    // a duplicate only once p=q and two1=two2
    Value s1 = b.addUnary(OpKind::ReLU, m1, "s1");
    Value s2 = b.addUnary(OpKind::ReLU, m2, "s2");         // a duplicate only once m1=m2
    Value both = b.addBinary(OpKind::Add, s1, s2, "both");
    Value zero = b.addConst(0.0f, "zero");
    Value negZero = b.addConst(-0.0f, "negzero");          // different bits: must stay separate
    Value zz = b.addBinary(OpKind::Add, zero, negZero, "zz");
    Value rz = b.addBinary(OpKind::Add, r, zz, "rz");
    return b.addBinary(OpKind::Add, both, rz, "final");
}

// Evaluates a graph by node id and returns the value of its LAST node.
// New code: Chapter 9's evaluate() keys values by name, which does not
// work when several nodes carry the same name, as they do here.
static float evaluateLast(const Graph& g, float a, float b) {
    std::vector<float> val(g.size(), 0.0f);
    for (const auto& n : g.nodes()) {
        size_t i = static_cast<size_t>(n->id);
        switch (n->op) {
            case OpKind::Input: val[i] = (n->debugName == "a") ? a : b; break;
            case OpKind::Const: val[i] = n->constValue; break;
            case OpKind::ReLU:  val[i] = std::max(0.0f, val[static_cast<size_t>(n->inputs[0].nodeId)]); break;
            case OpKind::Add:   val[i] = val[static_cast<size_t>(n->inputs[0].nodeId)] + val[static_cast<size_t>(n->inputs[1].nodeId)]; break;
            case OpKind::Mul:   val[i] = val[static_cast<size_t>(n->inputs[0].nodeId)] * val[static_cast<size_t>(n->inputs[1].nodeId)]; break;
        }
    }
    return val.back();
}

static void printGraph(const Graph& g) {
    for (const auto& n : g.nodes()) {
        printf("    %%%d = %-5s", n->id, opKindStr(n->op).c_str());
        if (n->op == OpKind::Const) printf(" %g", static_cast<double>(n->constValue));
        for (size_t i = 0; i < n->inputs.size(); ++i) printf("%s%%%d", i ? ", " : " ", n->inputs[i].nodeId);
        printf("   // %s\n", n->debugName.c_str());
    }
}

int main() {
    printf("=== Appendix H.2: hash-consing ===\n\n");

    // Route 1: build everything, then run Chapter 10's pass.
    Graph raw;
    program(raw);
    Graph afterPass = commonSubexpressionEliminationPass(raw);

    // Route 2: hash-consing builder; no pass at all.
    HashConsBuilder hc(true); // every operand value in this demonstration is finite
    program(hc);
    const Graph& consed = hc.graph();

    printf("Part A -- the same program, three ways:\n");
    printf("  written out, no sharing:             %zu nodes\n", raw.size());
    printf("  after Chapter 10's CSE pass:         %zu nodes\n", afterPass.size());
    printf("  built by the hash-consing builder:   %zu nodes (%ld lookups, %ld hits)\n\n",
           consed.size(), hc.lookups(), hc.hits());

    printf("Part B -- what the hash-consing builder produced:\n");
    printGraph(consed);

    // Hand-derived at a=3, b=4: p=7, m=14, relu=14, both=28, r=7, zero+negzero=0,
    // rz=7, final=35. No graph code is involved in this number.
    const float expected = 35.0f;
    float v0 = evaluateLast(raw, 3.0f, 4.0f);
    float v1 = evaluateLast(afterPass, 3.0f, 4.0f);
    float v2 = evaluateLast(consed, 3.0f, 4.0f);
    printf("\nPart C -- value at a=3, b=4 (hand-derived: 35):  raw %g, after CSE pass %g, hash-consed %g\n\n",
           static_cast<double>(v0), static_cast<double>(v1), static_cast<double>(v2));

    // Part D: structural equality becomes an integer comparison. Build the
    // same 1000-deep chain twice. The second copy is entirely hits.
    HashConsBuilder chain;
    auto buildChain = [&chain]() {
        Value cur = chain.addInput("x");
        for (int i = 0; i < 1000; ++i) cur = chain.addUnary(OpKind::ReLU, cur, "r");
        return cur;
    };
    Value first = buildChain();
    size_t afterFirst = chain.graph().size();
    Value second = buildChain();
    printf("Part D -- the same 1000-deep chain built twice through one builder:\n");
    printf("  nodes after the first copy: %zu; after the second: %zu\n", afterFirst, chain.graph().size());
    printf("  lookups %ld, hits %ld; the two chains are the same node: %s\n\n", chain.lookups(), chain.hits(),
           first.nodeId == second.nodeId ? "yes" : "no");

    bool zerosSeparate = false;
    for (const auto& n : consed.nodes())
        if (n->op == OpKind::Const && n->constValue == 0.0f && std::signbit(n->constValue)) zerosSeparate = true;

    bool ok = raw.size() == 17 && afterPass.size() == 13 && consed.size() == 12
              && v0 == expected && v1 == expected && v2 == expected
              && afterFirst == 1001 && chain.graph().size() == 1001 && first.nodeId == second.nodeId
              && zerosSeparate;
    printf("self-check: %s\n", ok ? "confirmed" : "MISMATCH");
    return ok ? 0 : 1;
}
