// Appendix H: Compiler Data Structures and Algorithms Primer
// 111_graph_representations_and_topological_order_kahn_dfs_and_counted_work.cpp
//
// Section H.1 -- how a compiler stores a graph, and the three questions
// every pass asks of it: "who produces this value?", "who uses this
// value?", and "in what order may I visit the nodes?".
//
// The Value/OpKind/Node/Graph classes below are copied from Chapter 4's
// File 005/006 unchanged. Chapter 4's own topologicalSort() is copied too,
// with exactly one added line per loop that counts the (node, input) pairs
// it inspects. That count is the point of this file: the book's own
// topologicalSort() answers "who uses this value?" by rescanning EVERY
// node's input list, because a Node only stores its producers. This file
// adds the missing direction (a "users" list, built once), reruns Kahn's
// algorithm on it, and adds a depth-first alternative that walks from the
// graph's outputs. All three are checked by the same independent
// positional check File 006 used. Work is reported as COUNTED operations,
// never as a clock reading, so the output is identical on every machine.
//
// Compile: g++ -std=c++17 -Wall -Wextra -O2 111_graph_representations_and_topological_order_kahn_dfs_and_counted_work.cpp -o 111_driver
// Run:     ./111_driver
#include <cstdio>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <deque>
#include <algorithm>

// ==================== Value / Node / Graph (from Chapter 4, unchanged) ====================

struct Value {
    int nodeId = -1;
    int outputIndex = 0;
};

enum class OpKind { Input, Const, Add, Mul, ReLU };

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
    Value addUnary(OpKind op, Value in, const std::string& name) { return addNode(op, {in}, name); }
    Value addBinary(OpKind op, Value lhs, Value rhs, const std::string& name) {
        return addNode(op, {lhs, rhs}, name);
    }

    const Node* node(int id) const { return nodes_.at(static_cast<size_t>(id)).get(); }
    Node* mutableNode(int id) { return nodes_.at(static_cast<size_t>(id)).get(); }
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

// ==================== Version A: Chapter 4's own Kahn's algorithm, with a work counter ====================
//
// Identical to File 006's topologicalSort() except for `work`, which
// counts every (node, input) pair the inner loops look at.

struct TopoResult {
    std::vector<int> order;
    bool ok = true;
};

static TopoResult kahnByRescanning(const Graph& g, long& work) {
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
                ++work;
                if (in.nodeId == id) {
                    if (--inDegree[n->id] == 0) ready.push_back(n->id);
                }
            }
        }
    }
    result.ok = (result.order.size() == g.size());
    return result;
}

// ==================== Version B: a users list, built once ====================
//
// users[p] holds one entry for every input SLOT, in any node, that reads
// node p. A node that reads the same producer twice (add(t1, t1)) appears
// twice in users[t1], matching the in-degree of two it was given above.

static std::vector<std::vector<int>> buildUsers(const Graph& g, long& work) {
    std::vector<std::vector<int>> users(g.size());
    for (const auto& n : g.nodes()) {
        for (const Value& in : n->inputs) {
            ++work;
            users[static_cast<size_t>(in.nodeId)].push_back(n->id);
        }
    }
    return users;
}

static TopoResult kahnWithUsers(const Graph& g, long& work) {
    std::vector<std::vector<int>> users = buildUsers(g, work);
    std::vector<int> inDegree(g.size());
    for (const auto& n : g.nodes()) inDegree[static_cast<size_t>(n->id)] = static_cast<int>(n->inputs.size());

    std::deque<int> ready;
    for (const auto& n : g.nodes()) {
        if (inDegree[static_cast<size_t>(n->id)] == 0) ready.push_back(n->id);
    }

    TopoResult result;
    while (!ready.empty()) {
        int id = ready.front();
        ready.pop_front();
        result.order.push_back(id);
        for (int u : users[static_cast<size_t>(id)]) {
            ++work;
            if (--inDegree[static_cast<size_t>(u)] == 0) ready.push_back(u);
        }
    }
    result.ok = (result.order.size() == g.size());
    return result;
}

// ==================== Version C: depth-first, walking from the outputs ====================
//
// A node is emitted only after every producer it reads has been emitted
// (post-order over the inputs). Three colours: white = not seen, grey =
// on the current path, black = emitted. Meeting a grey node again means
// the path loops back on itself -- a cycle. The walk is iterative with an
// explicit stack, because a chain of a few hundred thousand nodes would
// overflow the call stack of a recursive version.
//
// Starting from the outputs visits only nodes some output actually
// depends on, so a node nobody reads is never emitted.

struct DfsResult {
    std::vector<int> order;
    bool ok = true;
    std::vector<int> cyclePath;   // the grey path, ending at the node that closed the loop
};

static DfsResult dfsFromOutputs(const Graph& g, const std::vector<int>& outputs, long& work) {
    enum Colour { White, Grey, Black };
    std::vector<Colour> colour(g.size(), White);
    DfsResult result;

    struct Frame { int id; size_t nextInput; };
    for (int root : outputs) {
        if (colour[static_cast<size_t>(root)] != White) continue;
        std::vector<Frame> stack;
        stack.push_back({root, 0});
        colour[static_cast<size_t>(root)] = Grey;
        while (!stack.empty()) {
            Frame& top = stack.back();
            const Node* n = g.node(top.id);
            if (top.nextInput < n->inputs.size()) {
                int p = n->inputs[top.nextInput++].nodeId;
                ++work;
                if (colour[static_cast<size_t>(p)] == White) {
                    colour[static_cast<size_t>(p)] = Grey;
                    stack.push_back({p, 0});
                } else if (colour[static_cast<size_t>(p)] == Grey) {
                    result.ok = false;
                    for (const Frame& f : stack) result.cyclePath.push_back(f.id);
                    result.cyclePath.push_back(p);
                    return result;
                }
            } else {
                colour[static_cast<size_t>(top.id)] = Black;
                result.order.push_back(top.id);
                stack.pop_back();
            }
        }
    }
    return result;
}

// Independent positional contract from File 006, with duplicate/id validation: every node must
// appear after every producer it reads, found by position lookup rather
// than by repeating either algorithm's own bookkeeping. `mustCover` says
// how many nodes the order is expected to contain.
static bool independentlyValidatesOrder(const Graph& g, const std::vector<int>& order, size_t mustCover) {
    if (order.size() != mustCover) return false;
    std::vector<int> position(g.size(), -1);
    for (size_t i = 0; i < order.size(); ++i) {
        int id = order[i];
        if (id < 0 || static_cast<size_t>(id) >= g.size() || position[static_cast<size_t>(id)] >= 0) return false;
        position[static_cast<size_t>(id)] = static_cast<int>(i);
    }
    for (int id : order) {
        for (const Value& in : g.node(id)->inputs) {
            if (in.nodeId < 0 || static_cast<size_t>(in.nodeId) >= g.size()) return false;
            int pp = position[static_cast<size_t>(in.nodeId)];
            if (pp < 0 || pp >= position[static_cast<size_t>(id)]) return false;
        }
    }
    return true;
}

static void printOrder(const char* label, const Graph& g, const std::vector<int>& order) {
    printf("  %-34s", label);
    for (int id : order) printf(" %s", g.node(id)->debugName.c_str());
    printf("\n");
}

static Graph makeChain(int n) {
    Graph g;
    Value cur = g.addInput("x");
    for (int i = 1; i < n; ++i) cur = g.addUnary(OpKind::ReLU, cur, "r");
    return g;
}

int main() {
    printf("=== Appendix H.1: graph representations and topological order ===\n\n");

    // --- Part A: the diamond, with its two branches swapped at the
    // output, plus one node nothing reads. ---
    Graph g;
    Value a  = g.addInput("a");
    Value b  = g.addInput("b");
    Value t1 = g.addBinary(OpKind::Add, a, b, "t1");
    Value t2 = g.addBinary(OpKind::Mul, t1, a, "t2");
    Value t3 = g.addUnary(OpKind::ReLU, t1, "t3");
    Value out = g.addBinary(OpKind::Add, t3, t2, "out");
    g.addBinary(OpKind::Mul, a, b, "unused");

    long wA = 0, wB = 0, wC = 0;
    TopoResult ka = kahnByRescanning(g, wA);
    TopoResult kb = kahnWithUsers(g, wB);
    DfsResult  df = dfsFromOutputs(g, {out.nodeId}, wC);

    printf("Part A -- seven nodes; `unused` is read by nobody:\n");
    printOrder("Kahn, rescanning (Chapter 4):", g, ka.order);
    printOrder("Kahn, with a users list:", g, kb.order);
    printOrder("depth-first from `out`:", g, df.order);
    bool okA = independentlyValidatesOrder(g, ka.order, g.size())
            && independentlyValidatesOrder(g, kb.order, g.size())
            && independentlyValidatesOrder(g, df.order, 6);
    printf("  all three orders independently validated: %s\n", okA ? "confirmed" : "MISMATCH");
    printf("  Kahn orders cover %zu nodes; depth-first from `out` covers %zu (it never reaches `unused`)\n\n",
           ka.order.size(), df.order.size());

    // --- Part B: counted work as the graph grows. ---
    printf("Part B -- counted work on a chain of N nodes (inputs inspected, not seconds):\n");
    printf("  %6s  %14s  %14s  %14s\n", "N", "rescanning", "users list", "depth-first");
    bool okB = true;
    long prevA = 0, prevB = 0;
    long lastRatioA = 0, lastRatioB = 0;
    for (int n : {250, 500, 1000, 2000}) {
        Graph chain = makeChain(n);
        long w1 = 0, w2 = 0, w3 = 0;
        TopoResult r1 = kahnByRescanning(chain, w1);
        TopoResult r2 = kahnWithUsers(chain, w2);
        DfsResult  r3 = dfsFromOutputs(chain, {static_cast<int>(chain.size()) - 1}, w3);
        okB = okB && independentlyValidatesOrder(chain, r1.order, chain.size())
                  && independentlyValidatesOrder(chain, r2.order, chain.size())
                  && independentlyValidatesOrder(chain, r3.order, chain.size());
        printf("  %6d  %14ld  %14ld  %14ld\n", n, w1, w2, w3);
        if (prevA) { lastRatioA = w1 / prevA; lastRatioB = w2 / prevB; }
        prevA = w1; prevB = w2;
    }
    printf("  doubling N multiplies the rescanning work by about %ld and the users-list work by about %ld\n\n",
           lastRatioA, lastRatioB);

    // --- Part C: a deliberate cycle, reached by mutating a node past the API. ---
    Graph broken;
    Value x = broken.addInput("x");
    Value y = broken.addUnary(OpKind::ReLU, x, "y");
    broken.mutableNode(x.nodeId)->inputs.push_back(y);

    long wk = 0, wd = 0;
    TopoResult kc = kahnWithUsers(broken, wk);
    DfsResult  dc = dfsFromOutputs(broken, {y.nodeId}, wd);
    printf("Part C -- x reads y and y reads x:\n");
    printf("  Kahn with a users list emitted %zu of %zu nodes and reports valid: %s\n",
           kc.order.size(), broken.size(), kc.ok ? "yes" : "no");
    printf("  depth-first reports valid: %s; grey path at the moment it noticed:", dc.ok ? "yes" : "no");
    for (int id : dc.cyclePath) printf(" %s", broken.node(id)->debugName.c_str());
    printf("\n\n");

    bool ok = okA && okB && !kc.ok && !dc.ok && kb.order == ka.order
              && lastRatioA >= 3 && lastRatioB <= 2;
    printf("self-check: %s\n", ok ? "confirmed" : "MISMATCH");
    return ok ? 0 : 1;
}
