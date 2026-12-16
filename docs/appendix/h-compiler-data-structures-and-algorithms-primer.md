# Appendix H: Compiler Data Structures and Algorithms Primer

<!-- hammer:figure:appendix-H:start -->
<figure class="chapter-figure" markdown="1">

[![Compiler Data Structures and Algorithms Primer](../images/openers/appendix-h.svg?v=0fb6599304bc)](../images/openers/appendix-h.svg?v=0fb6599304bc)

<figcaption>Appendix roadmap.</figcaption>
</figure>
<!-- hammer:figure:appendix-H:end -->

Every pass in this book leans on four ideas it never stopped to teach. A graph has to be stored so that a pass can ask who produces a value and who uses it. A node that already exists should be reused instead of built again. A set of rewrite rules has to be run until nothing changes, and someone has to decide which node to look at next. And a frontend has to decide which earlier definition a name refers to. Chapters 4, 5, 9, 10 and 11 each used one of these in passing. This appendix takes them one at a time, builds each as a small runnable C++ program on the book's own graph, and says plainly what each one costs.

!!! info "What this appendix is, and what it is not"
    This is background, not a new experiment. Everything runs on the CPU in plain C++, with no GPU, no Python and no external library. Where a program copies code from an earlier chapter it says so at the top and copies it unchanged. Cost is reported as **counted operations**, such as inputs inspected or rule attempts, never as a clock reading, so the operation counts are deterministic for these fixed examples. The four drivers also passed a local ARM64 macOS sanitizer run on December 16, 2026, reproducing the displayed output. Where a claim is argued rather than measured, the text says that too. It is not a compilers textbook: it stops at what this book's graph needs. It has nothing on dominators, register allocation or equality saturation, and the IR here has no branches, so nothing here needs a merge point.

## Appendix H's own shape

```text
+------------------------------------------------------------------+
|  Appendix H's own shape, section by section                        |
|                                                                    |
|  H.1  Graphs and Topological Order -- Chapter 4's graph stores      |
|       only each node's producers. Add a users list and the same     |
|       ordering costs a few thousand steps instead of millions;     |
|       a depth-first walk from the outputs also skips dead nodes.    |
|                                                                    |
|  H.2  Hash-Consing and Value Numbering -- Chapter 10's table, moved |
|       inside the builder so a duplicate is never created. It also   |
|       merges a+b with b+a, which Chapter 10's key does not.         |
|                                                                    |
|  H.3  Worklists and Fixpoints -- run rewrite rules to a fixed       |
|       point. Visiting order changes the work enormously and the    |
|       four strategies agree here; a swap rule never stops.         |
|                                                                    |
|  H.4  Symbol Tables, Scopes and SSA Numbering -- nested blocks,     |
|       shadowing and assignment, with every node still built once.   |
|                                                                    |
|  Each section ends with a self-check that exits non-zero if the    |
|  program's own claims fail.                                         |
+------------------------------------------------------------------+
```

## H.1 -- Graphs and Topological Order

<!-- hammer:figure:H.1:start -->
<figure class="chapter-figure" markdown="1">

[![Graphs and topological order](../images/concepts/h-01.svg?v=8a13b227850e)](../images/concepts/h-01.svg?v=8a13b227850e)

<figcaption>DFS sees reachable cycles; Kahn checks the entire graph.</figcaption>
</figure>
<!-- hammer:figure:H.1:end -->

A compiler asks three things of its graph over and over. Who produces this value? Who uses this value? In what order may I visit the nodes so that every producer comes before its users? Chapter 4's `Node` stores the answer to the first question directly, as its `inputs` list. It stores nothing for the second. When Chapter 4's `topologicalSort()` needs to know who uses a node, it scans every input of every node in the graph, and it does that scan once per node it removes. That is a perfectly good choice for a six-node diamond and a poor one for a graph of tens of thousands of nodes.

```text
 What a Node stores today (Chapter 4)     What a users list adds

   t1 = add(a, b)                           a  ->  t1, t2
   t2 = mul(t1, a)                          b  ->  t1
   t3 = relu(t1)                            t1 ->  t2, t3

   "who do I read?" is one lookup           "who reads me?" is one lookup
   "who reads me?" scans the graph          built once, in one pass over the inputs
```

The fix is to store the reverse direction too. A **users list** holds, for each node, every node that reads it, with one entry per input slot, so a node that reads the same value twice appears twice. Building it costs one pass over all inputs. After that, Kahn's algorithm, which repeatedly removes a node that has no unprocessed producers, only has to look at the users of the node it just removed.

Kahn's algorithm is one of two standard ways to order a graph. The other walks depth first. Start at an output, go down through its inputs, and emit each node on the way back up, so a node is emitted only after everything it reads. A node is marked grey while it is on the current path and black once emitted. Reaching a grey node again means the path has looped back on itself, which is a cycle, and the same walk that orders the graph therefore also detects cycles. Starting from the outputs has a second effect: a node that no output depends on is never reached, so it is never emitted.

```text
 Kahn: peel the graph from the bottom        Depth first: dive from the output

   ready: a, b                                  out
   then t1 (a and b are out)                     |-- t3 -- t1 -- a, b   emit a b t1 t3
   then t2, t3                                   |-- t2 -- (t1 done, a done)   emit t2
   then out                                      emit out

   the order is not unique: both are valid, and they differ
```

File 111 puts Chapter 4's own Kahn implementation, with one counter added, next to the users-list version and the depth-first version. All three orders are checked by the same independent check Chapter 4 used: look up each node's position and confirm that every producer sits earlier. The file runs three experiments. The first orders a diamond with one extra node nobody reads. The second counts the work on chains of growing length. The third builds a two-node cycle by reaching past the graph's API, exactly as Chapter 4's File 006 did, and shows that both Kahn and the depth-first walk reject it.

```cpp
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
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 111_graph_representations_and_topological_order_kahn_dfs_and_counted_work.cpp -o 111_driver
./111_driver
```

**Output (cloud sandbox -- real, live-executed output):**

```text
=== Appendix H.1: graph representations and topological order ===

Part A -- seven nodes; `unused` is read by nobody:
  Kahn, rescanning (Chapter 4):      a b t1 unused t2 t3 out
  Kahn, with a users list:           a b t1 unused t2 t3 out
  depth-first from `out`:            a b t1 t3 t2 out
  all three orders independently validated: confirmed
  Kahn orders cover 7 nodes; depth-first from `out` covers 6 (it never reaches `unused`)

Part B -- counted work on a chain of N nodes (inputs inspected, not seconds):
       N      rescanning      users list     depth-first
     250           62250             498             249
     500          249500             998             499
    1000          999000            1998             999
    2000         3998000            3998            1999
  doubling N multiplies the rescanning work by about 4 and the users-list work by about 2

Part C -- x reads y and y reads x:
  Kahn with a users list emitted 0 of 2 nodes and reports valid: no
  depth-first reports valid: no; grey path at the moment it noticed: y x y

self-check: confirmed
```

Part A shows that the order is not unique. The two Kahn versions agree with each other, since they process ready nodes first in, first out. The depth-first walk from `out` gives a different valid order, because it follows `t3` before `t2`, and it covers six nodes where Kahn covers seven: `unused` is never reached. That is a free dead-code signal, and it is the reason a depth-first walk from the outputs is a common first step before a pass that should ignore dead nodes (Chapter 9's `deadCodeEliminationPass()` also marks backward from the output).

Part B is the point of the file. On a chain of two hundred and fifty nodes, Chapter 4's rescanning version inspects sixty-two thousand two hundred and fifty inputs, which is exactly two hundred and fifty times two hundred and forty-nine: every removal rescans every other node. The users-list version inspects four hundred and ninety-eight. Doubling the chain multiplies the rescanning work by about four and the users-list work by about two, and at two thousand nodes the gap is four million against four thousand. This is a count of operations on one family of graphs, a chain, and it is a worst case for the rescanning version because every node has an input. It supports the shape of the argument (the rescanning version does work proportional to the nodes times the edges, the users-list version to the nodes plus the edges) and it says nothing about seconds. The depth-first walk is iterative with an explicit stack, because a recursive version on a chain of a few hundred thousand nodes would run out of call stack.

Part C shows the two cycle detectors agreeing. Kahn's algorithm emits nothing, because neither node ever reaches zero unprocessed producers. The depth-first walk stops with the grey path `y x y` in hand, which is the cycle itself.

## H.2 -- Hash-Consing and Value Numbering

<!-- hammer:figure:H.2:start -->
<figure class="chapter-figure" markdown="1">

[![Hash-consing preserves structural identity](../images/concepts/h-02.svg?v=531235cf2eaa)](../images/concepts/h-02.svg?v=531235cf2eaa)

<figcaption>Keep full input names and constant bits; commutation is an explicit opt-in.</figcaption>
</figure>
<!-- hammer:figure:H.2:end -->

Chapter 10 asked, for every node, whether something identical already existed. It answered with one lookup in a map from a structural key, such as `add:3,5`, to the node already built for it. The key is made of the operation and the ids of the operands in the NEW graph, and because those operands have already been merged with their own duplicates, the key never has to look inside them. Comparing two operands is comparing two integers.

Hash-consing is the same table, consulted one step earlier. The builder owns the table, so a node that already exists is returned instead of created. The graph never contains a duplicate to remove, and no cleanup pass is needed. When the table is applied to a straight-line block, as it is here, compilers call the technique **local value numbering**: each distinct computation gets one number, and recomputing it gets the same number back.

```text
 addBinary(Add, b, a)
      |
      +--> sort the two operand ids         (add and mul are commutative)
      |
      +--> key = { Add, a, b }  --> look up in the table
                      |                   |
                   found                not found
                      |                   |
             return the node         build it, store it, return it
             that already exists
```

Two details deserve care. The first is commutativity. Chapter 10's key keeps the operands in the order written, so `add(a, b)` and `add(b, a)` get different keys and stay separate. The builder preserves operand order by default. This finite-operand example explicitly enables commutative keys with `HashConsBuilder hc(true)`, allowing the two operand ids to be sorted and merged. This opt-in assumes finite operand values and ignores floating-point exception effects; NaN payload selection need not commute, so it is not an unrestricted bit-exact rewrite. Associativity is a different matter: `(a + b) + c` and `a + (b + c)` can differ in floating point, and nothing here relies on it. The second detail is constants. A constant is keyed by the bit pattern of its float, so `0.0` and `-0.0` are different keys, which is correct because they behave differently under division. Chapter 10's `"%.9g"` key also distinguishes these two zeros, but it can collapse distinct NaN payloads to the same text. The new builder uses full constant bits. It also keeps the complete input name in key equality: hash collisions select a bucket and never establish identity by themselves.

File 112 copies Chapter 4's graph, Chapter 4's topological sort and Chapter 10's key and pass unchanged, adds the `HashConsBuilder`, and runs one program through both routes. The program is a template, so the same function body drives a plain `Graph` and the builder and the two cannot differ by accident. It deliberately writes the constant two twice, the sum `a + b` three times (once swapped), and the product and the relu that follow from them twice.

```cpp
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
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 112_hash_consing_a_graph_builder_that_never_creates_a_duplicate.cpp -o 112_driver
./112_driver
```

**Output (cloud sandbox -- real, live-executed output):**

```text
=== Appendix H.2: hash-consing ===

Part A -- the same program, three ways:
  written out, no sharing:             17 nodes
  after Chapter 10's CSE pass:         13 nodes
  built by the hash-consing builder:   12 nodes (17 lookups, 5 hits)

Part B -- what the hash-consing builder produced:
    %0 = Input   // a
    %1 = Input   // b
    %2 = Const 2   // two
    %3 = Add   %0, %1   // p
    %4 = Mul   %3, %2   // m1
    %5 = ReLU  %4   // s1
    %6 = Add   %5, %5   // both
    %7 = Const 0   // zero
    %8 = Const -0   // negzero
    %9 = Add   %7, %8   // zz
    %10 = Add   %3, %9   // rz
    %11 = Add   %6, %10   // final

Part C -- value at a=3, b=4 (hand-derived: 35):  raw 35, after CSE pass 35, hash-consed 35

Part D -- the same 1000-deep chain built twice through one builder:
  nodes after the first copy: 1001; after the second: 1001
  lookups 2002, hits 1001; the two chains are the same node: yes

self-check: confirmed
```

The three counts in Part A come straight from the program. It writes seventeen nodes. Chapter 10's pass removes four of them, the second two, the second `a + b`, the second product and the second relu, and leaves thirteen. The builder gets to twelve, one fewer, because it also merges `b + a` with `a + b`; Chapter 10's key cannot. The builder made seventeen lookups and five of them were hits, which matches seventeen minus twelve. Part B shows that the two zeros survived as separate nodes, and Part C shows that all three graphs compute the same value, thirty-five, which was derived by hand from `a = 3` and `b = 4` before any code ran.

Part D is the sharpest demonstration. The same chain of a thousand relus is built twice through one builder. The second build is entirely hits, so the graph stays at a thousand and one nodes, and the two chains are the same node. Asking whether two expressions are structurally equal has become comparing two integers. Without hash-consing the same question needs a walk down both chains, node by node.

The one caution is that the key is only sound while operands never change. A graph that rewrites nodes in place, as the one in the next section does, has to re-key every user of a node it replaces, because the users' keys mention the old id. That is one more reason this book's passes rebuild the graph instead of editing it.

## H.3 -- Worklists and Fixpoints

<!-- hammer:figure:H.3:start -->
<figure class="chapter-figure" markdown="1">

[![A worklist propagates local changes](../images/concepts/h-03.svg?v=55672f304514)](../images/concepts/h-03.svg?v=55672f304514)

<figcaption>Prove a decreasing measure; rule-attempt counts exclude diagnostic scans.</figcaption>
</figure>
<!-- hammer:figure:H.3:end -->

A rewrite rule such as "a product by one is just its other operand" is applied until no rule applies anywhere. That state is called a **fixed point**. Chapters 9 to 11 reached it with a trick: each pass walks the graph in topological order, so when a rule fires at a node, every node that reads it is visited afterwards and already sees the result. Run each pass once and the graph is finished.

That trick depends on the visiting order matching the direction in which one rewrite enables the next. When it does not match, the simple alternative is to sweep again and again until a sweep changes nothing. A **worklist** avoids the repeated sweeps. It starts with every node in a queue. It takes a node out, tries the rules, and if a rule fires it puts back only the nodes whose rule inputs just changed, which are the readers of the node that was replaced. That is where the users list from H.1 earns its keep. For these rules, re-queueing affected readers and a rewritable replacement is sufficient. More general rules need an explicit dependency model: a rule that consults use counts or other distant state may require additional nodes to be re-queued.

```text
   queue: every Add, Mul and ReLU node
      |
      +--> take a node n, try the rules on n
              |                          |
        no rule applies            a rule fires: replace n by m
              |                          |
         take the next node        queue every reader of n, and m itself
```

Termination needs an argument, and the argument is a quantity that must go down. Each of the four rules in File 113 replaces a node by an existing node or by a fresh constant, and kills the original, so the number of live Add, Mul and ReLU nodes drops by exactly one per rewrite. A count of non-negative integers that falls on every step cannot fall forever, so the process stops, after at most as many rewrites as there were nodes. File 113 checks that the count really does fall by one on every rewrite. It then shows what happens when a rule has no such quantity: a rule that rewrites `add(a, b)` into `add(b, a)` replaces a node with an equal one, the count never falls, and the worklist never empties. The file stops it with a cap.

The four rules are folding two constants into a new constant, a product by one, a sum with negative zero, and relu applied twice. These examples assume the default round-to-nearest mode, no fast-math transformations and no observation of floating-point exception flags. Under that contract the identities preserve non-NaN values, including signed zeros; no general NaN-payload guarantee is claimed. The sum rule uses **negative** zero on purpose. For `x = -0.0`, the sum `x + 0.0` is positive zero, so `x + 0.0 -> x` changes the sign of a zero, while `x + (-0.0) -> x` does not.

!!! note "A note on Chapter 11"
    Chapter 11's rules for adding zero and multiplying by zero are the ordinary algebraic ones. In floating-point arithmetic they can change the sign of a zero result, and the multiplication rule can also differ when the other operand is an infinity or a NaN. This appendix does not change those chapters. A pass that must preserve signed zeros and non-finite behavior needs an explicit floating-point contract and stricter rules.

File 113 uses a small mutable graph so the worklist has something to work on: nodes are rewritten in place, a users list is kept, and `replaceAllUses` redirects every reader of a node to its replacement. The workload is a cascade. A constant two has one added to it K times, and then `x` is added: `y(i) = y(i-1) + 1`. Each addition can fold only after the one before it has folded, so the work flows from low ids to high ids.

```cpp
// Appendix H: Compiler Data Structures and Algorithms Primer
// 113_worklists_and_fixpoints_why_visiting_order_changes_the_work_but_not_the_answer.cpp
//
// Section H.3 -- running rewrite rules until nothing changes, and the
// data structure that makes that cheap: a worklist.
//
// Chapters 9 to 11 each wrote one pass that rebuilds the whole graph in a
// single walk, and Chapter 11's closing pipeline simply ran passes one
// after another, in a fixed order. That works because every pass walks in
// topological order, so a rewrite at one node is already visible to the
// nodes after it. This file shows what happens when that luck runs out:
// a rule set applied in an order the rules do not match. It uses a small
// MUTABLE graph (rewrite in place, with a users list, instead of
// rebuilding) because that is what a worklist needs: after a node is
// replaced, the nodes that read it are exactly the ones whose answer may
// have changed, and they must be found without scanning everything.
//
// Four strategies run the same four rewrite rules on the same graph:
// repeat full sweeps in ascending id order, repeat full sweeps in
// descending id order, and a worklist seeded ascending or descending.
// Cost is reported as COUNTED rule attempts ("visits"), never as time.
// With round-to-nearest, no fast math and unobserved FP exception flags,
// the identities preserve non-NaN values: constant folding (the same float operation,
// done early), x * 1 -> x, x + (-0.0) -> x, and relu(relu(x)) -> relu(x).
// Note the identity for addition: x + 0.0 -> x is NOT exact when x is
// -0.0 (the sum is +0.0), so the bit-exact identity element for addition
// is -0.0, not +0.0.
//
// Compile: g++ -std=c++17 -Wall -Wextra -O2 113_worklists_and_fixpoints_why_visiting_order_changes_the_work_but_not_the_answer.cpp -o 113_driver
// Run:     ./113_driver
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <deque>
#include <algorithm>

enum class OpKind { Input, Const, Add, Mul, ReLU };

struct RNode {
    OpKind op;
    std::vector<int> in;
    float c = 0.0f;
    bool alive = true;
    std::string name;
};

// A rewrite-in-place graph. `users[p]` lists the nodes that read p; entries
// for dead nodes are skipped when read. `output` is the node whose value
// the program returns, so replacing it must move the output too.
class RGraph {
public:
    int add(OpKind op, std::vector<int> in, const std::string& name, float c = 0.0f) {
        RNode n;
        n.op = op; n.in = std::move(in); n.c = c; n.name = name;
        nodes.push_back(n);
        users.emplace_back();
        int id = static_cast<int>(nodes.size()) - 1;
        for (int p : nodes[static_cast<size_t>(id)].in) users[static_cast<size_t>(p)].push_back(id);
        return id;
    }
    // Every reader of `oldId` now reads `newId`; `oldId` dies. Returns the
    // readers, which are the nodes whose rule inputs just changed.
    std::vector<int> replaceAllUses(int oldId, int newId) {
        std::vector<int> affected;
        for (int u : users[static_cast<size_t>(oldId)]) {
            if (!nodes[static_cast<size_t>(u)].alive) continue;
            for (int& slot : nodes[static_cast<size_t>(u)].in)
                if (slot == oldId) slot = newId;
            users[static_cast<size_t>(newId)].push_back(u);
            affected.push_back(u);
        }
        users[static_cast<size_t>(oldId)].clear();
        nodes[static_cast<size_t>(oldId)].alive = false;
        if (output == oldId) output = newId;
        return affected;
    }
    bool isOp(int id) const {
        OpKind k = nodes[static_cast<size_t>(id)].op;
        return k == OpKind::Add || k == OpKind::Mul || k == OpKind::ReLU;
    }
    int liveOps() const {
        int n = 0;
        for (size_t i = 0; i < nodes.size(); ++i) n += (nodes[i].alive && isOp(static_cast<int>(i))) ? 1 : 0;
        return n;
    }
    std::vector<RNode> nodes;
    std::vector<std::vector<int>> users;
    int output = -1;
};

static bool isConst(const RGraph& g, int id) { return g.nodes[static_cast<size_t>(id)].op == OpKind::Const; }
static float cval(const RGraph& g, int id) { return g.nodes[static_cast<size_t>(id)].c; }
static bool isNegZero(float v) { return v == 0.0f && std::signbit(v); }

// Tries every rule on node `id`. Returns the id that should replace it, or
// -1 when no rule applies. May append a new Const node (folding).
static int tryRewrite(RGraph& g, int id, bool swapRule) {
    const RNode n = g.nodes[static_cast<size_t>(id)];   // copy: add() may reallocate the vector
    if (n.op == OpKind::ReLU) {
        int x = n.in[0];
        if (isConst(g, x)) return g.add(OpKind::Const, {}, "fold", std::max(0.0f, cval(g, x)));
        if (g.nodes[static_cast<size_t>(x)].op == OpKind::ReLU) return x;      // relu(relu(y)) -> relu(y)
        return -1;
    }
    if (n.op == OpKind::Add || n.op == OpKind::Mul) {
        int l = n.in[0], r = n.in[1];
        if (isConst(g, l) && isConst(g, r)) {
            float v = n.op == OpKind::Add ? cval(g, l) + cval(g, r) : cval(g, l) * cval(g, r);
            return g.add(OpKind::Const, {}, "fold", v);
        }
        if (n.op == OpKind::Add) {
            if (isConst(g, r) && isNegZero(cval(g, r))) return l;
            if (isConst(g, l) && isNegZero(cval(g, l))) return r;
            if (swapRule) return g.add(OpKind::Add, {r, l}, "swapped");        // a deliberately BAD rule, used in Part C
        } else {
            if (isConst(g, r) && cval(g, r) == 1.0f) return l;
            if (isConst(g, l) && cval(g, l) == 1.0f) return r;
        }
    }
    return -1;
}

struct Stats {
    long visits = 0;      // rule attempts on a live Add/Mul/ReLU node
    long rewrites = 0;
    long sweeps = 0;
    bool converged = true;
    bool potentialAlwaysDropped = true;   // live op count fell by exactly one per rewrite
};

// `opsBefore` is the live Add/Mul/ReLU count measured BEFORE the rule ran
// (a rule may append the node it proposes, so measuring afterwards would
// hide the very growth this check exists to catch).
static void applyRewrite(RGraph& g, int id, int to, int opsBefore, Stats& st) {
    g.replaceAllUses(id, to);
    ++st.rewrites;
    if (g.liveOps() != opsBefore - 1) st.potentialAlwaysDropped = false;
}

static Stats sweepToFixpoint(RGraph& g, bool ascending, bool swapRule, long cap) {
    Stats st;
    bool changed = true;
    while (changed) {
        changed = false;
        ++st.sweeps;
        size_t n = g.nodes.size();
        for (size_t k = 0; k < n; ++k) {
            int id = static_cast<int>(ascending ? k : n - 1 - k);
            if (!g.nodes[static_cast<size_t>(id)].alive || !g.isOp(id)) continue;
            if (st.visits >= cap) { st.converged = false; return st; }
            ++st.visits;
            int opsBefore = g.liveOps();
            int to = tryRewrite(g, id, swapRule);
            if (to >= 0) { applyRewrite(g, id, to, opsBefore, st); changed = true; }
        }
    }
    return st;
}

static Stats worklist(RGraph& g, bool seedAscending, bool swapRule, long cap, size_t* leftOver = nullptr) {
    Stats st;
    std::deque<int> queue;
    std::vector<char> queued(g.nodes.size(), 0);
    auto push = [&](int id) {
        if (queued.size() < g.nodes.size()) queued.resize(g.nodes.size(), 0);
        if (g.nodes[static_cast<size_t>(id)].alive && g.isOp(id) && !queued[static_cast<size_t>(id)]) {
            queued[static_cast<size_t>(id)] = 1;
            queue.push_back(id);
        }
    };
    size_t n = g.nodes.size();
    for (size_t k = 0; k < n; ++k) push(static_cast<int>(seedAscending ? k : n - 1 - k));
    while (!queue.empty()) {
        int id = queue.front();
        queue.pop_front();
        queued[static_cast<size_t>(id)] = 0;
        if (!g.nodes[static_cast<size_t>(id)].alive) continue;
        if (st.visits >= cap) { st.converged = false; queue.push_front(id); break; }
        ++st.visits;
        int opsBefore = g.liveOps();
        int to = tryRewrite(g, id, swapRule);
        if (to < 0) continue;
        std::vector<int> affected = g.replaceAllUses(id, to);
        ++st.rewrites;
        if (g.liveOps() != opsBefore - 1) st.potentialAlwaysDropped = false;
        for (int u : affected) push(u);            // the only nodes whose rule inputs changed
        push(to);                                  // the replacement may itself be rewritable
    }
    if (leftOver) *leftOver = queue.size();
    return st;
}

// The expression reachable from `output`, as text: the canonical form used
// to compare the four final graphs.
static std::string show(const RGraph& g, int id) {
    const RNode& n = g.nodes[static_cast<size_t>(id)];
    char buf[64];
    switch (n.op) {
        case OpKind::Input: return n.name;
        case OpKind::Const: snprintf(buf, sizeof(buf), "%g", static_cast<double>(n.c)); return buf;
        case OpKind::ReLU:  return "relu(" + show(g, n.in[0]) + ")";
        case OpKind::Add:   return "add(" + show(g, n.in[0]) + ", " + show(g, n.in[1]) + ")";
        default:            return "mul(" + show(g, n.in[0]) + ", " + show(g, n.in[1]) + ")";
    }
}

static float evalAt(const RGraph& g, int id, float x) {
    const RNode& n = g.nodes[static_cast<size_t>(id)];
    switch (n.op) {
        case OpKind::Input: return x;
        case OpKind::Const: return n.c;
        case OpKind::ReLU:  return std::max(0.0f, evalAt(g, n.in[0], x));
        case OpKind::Add:   return evalAt(g, n.in[0], x) + evalAt(g, n.in[1], x);
        default:            return evalAt(g, n.in[0], x) * evalAt(g, n.in[1], x);
    }
}

// out = x + y_K, where y_0 = 2 and y_i = y_(i-1) + 1. Every y_i can fold
// only after y_(i-1) has folded: a cascade that runs from low ids to high.
// (A product by one would NOT make a cascade here: x * 1 -> x fires at
// every stage on its own, without waiting for its neighbour.)
static RGraph makeCascade(int k) {
    RGraph g;
    int x = g.add(OpKind::Input, {}, "x");
    int one = g.add(OpKind::Const, {}, "one", 1.0f);
    int y = g.add(OpKind::Const, {}, "y0", 2.0f);
    for (int i = 1; i <= k; ++i) y = g.add(OpKind::Add, {y, one}, "y");
    g.output = g.add(OpKind::Add, {x, y}, "out");
    return g;
}

int main() {
    printf("=== Appendix H.3: worklists and fixpoints ===\n\n");

    // --- Part A: four strategies, one small cascade. ---
    printf("Part A -- cascade of 4 additions of one onto the constant 2, then out = x + y4:\n");
    const char* names[4] = {"sweeps, ascending ids", "sweeps, descending ids", "worklist, seeded ascending", "worklist, seeded descending"};
    std::string finalForm[4];
    bool okA = true;
    for (int s = 0; s < 4; ++s) {
        RGraph g = makeCascade(4);
        std::string before = show(g, g.output);
        Stats st = s < 2 ? sweepToFixpoint(g, s == 0, false, 100000) : worklist(g, s == 2, false, 100000);
        finalForm[s] = show(g, g.output);
        float v = evalAt(g, g.output, 5.0f);
        printf("  %-30s visits %3ld  rewrites %ld  sweeps %ld  result: %s  (x=5 gives %g)\n", names[s], st.visits,
               st.rewrites, st.sweeps, finalForm[s].c_str(), static_cast<double>(v));
        okA = okA && st.converged && st.potentialAlwaysDropped && v == 11.0f && before != finalForm[s];
    }
    bool sameFinal = finalForm[0] == finalForm[1] && finalForm[1] == finalForm[2] && finalForm[2] == finalForm[3];
    printf("  all four strategies end in the same graph: %s\n\n", sameFinal ? "yes" : "NO");

    // --- Part B: how the work grows. ---
    printf("Part B -- counted rule attempts (visits) as the cascade lengthens:\n");
    printf("  %5s  %18s  %18s  %18s  %18s\n", "K", "sweeps ascending", "sweeps descending", "worklist ascending", "worklist descending");
    bool okB = true;
    long lastDesc = 0, lastWorklist = 0;
    for (int k : {100, 200, 400}) {
        long v[4];
        long sw[2];
        for (int s = 0; s < 4; ++s) {
            RGraph g = makeCascade(k);
            Stats st = s < 2 ? sweepToFixpoint(g, s == 0, false, 100000000) : worklist(g, s == 2, false, 100000000);
            v[s] = st.visits;
            if (s < 2) sw[s] = st.sweeps;
            okB = okB && st.converged && st.rewrites == k && show(g, g.output) == "add(x, " + std::to_string(2 + k) + ")";
        }
        printf("  %5d  %12ld (%ld)  %12ld (%ld)  %18ld  %18ld\n", k, v[0], sw[0], v[1], sw[1], v[2], v[3]);
        lastDesc = v[1];
        lastWorklist = v[3];
    }
    printf("  (numbers in brackets are full sweeps, including the last one that finds nothing to change)\n\n");

    // --- Part C: a rule that does not terminate. ---
    RGraph bad;
    int a = bad.add(OpKind::Input, {}, "a");
    int b = bad.add(OpKind::Input, {}, "b");
    bad.output = bad.add(OpKind::Add, {a, b}, "out");
    size_t left = 0;
    Stats bs = worklist(bad, true, true, 40, &left);
    printf("Part C -- add(a, b) -> add(b, a) as a rewrite rule, worklist capped at 40 visits:\n");
    printf("  visits %ld, rewrites %ld, converged: %s, nodes waiting in the worklist: %zu\n", bs.visits, bs.rewrites,
           bs.converged ? "yes" : "no", left);
    printf("  live Add/Mul/ReLU nodes: %d (it never went down), final expression %s\n\n", bad.liveOps(), show(bad, bad.output).c_str());

    bool okC = !bs.converged && bs.rewrites == 40 && bad.liveOps() == 1 && !bs.potentialAlwaysDropped;
    bool ok = okA && sameFinal && okB && okC && lastDesc > 20 * lastWorklist;
    printf("self-check: %s\n", ok ? "confirmed" : "MISMATCH");
    return ok ? 0 : 1;
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 113_worklists_and_fixpoints_why_visiting_order_changes_the_work_but_not_the_answer.cpp -o 113_driver
./113_driver
```

**Output (cloud sandbox -- real, live-executed output):**

```text
=== Appendix H.3: worklists and fixpoints ===

Part A -- cascade of 4 additions of one onto the constant 2, then out = x + y4:
  sweeps, ascending ids          visits   6  rewrites 4  sweeps 2  result: add(x, 6)  (x=5 gives 11)
  sweeps, descending ids         visits  15  rewrites 4  sweeps 5  result: add(x, 6)  (x=5 gives 11)
  worklist, seeded ascending     visits   5  rewrites 4  sweeps 0  result: add(x, 6)  (x=5 gives 11)
  worklist, seeded descending    visits   9  rewrites 4  sweeps 0  result: add(x, 6)  (x=5 gives 11)
  all four strategies end in the same graph: yes

Part B -- counted rule attempts (visits) as the cascade lengthens:
      K    sweeps ascending   sweeps descending  worklist ascending  worklist descending
    100           102 (2)          5151 (101)                 101                 201
    200           202 (2)         20301 (201)                 201                 401
    400           402 (2)         80601 (401)                 401                 801
  (numbers in brackets are full sweeps, including the last one that finds nothing to change)

Part C -- add(a, b) -> add(b, a) as a rewrite rule, worklist capped at 40 visits:
  visits 40, rewrites 40, converged: no, nodes waiting in the worklist: 1
  live Add/Mul/ReLU nodes: 1 (it never went down), final expression add(a, b)

self-check: confirmed
```

Part A runs four strategies on a cascade of four: full sweeps in ascending id order, full sweeps in descending order, and a worklist seeded either way. All four reach `add(x, 6)`, and the value at `x = 5` is eleven, which is five plus two plus four. Same answer, different work.

Part B shows how the work grows. Ascending sweeps are cheap here: two sweeps, one that does the work and one that confirms nothing is left, so about one visit per node plus a single extra visit to confirm. That is not an accident. Ids are in topological order, which is the order the cascade needs, so one sweep suffices, and this is exactly the situation Chapters 9 to 11 relied on. Descending sweeps are the opposite. Each sweep finishes only the first node that is ready, so a cascade of one hundred takes a hundred and one sweeps and five thousand one hundred and fifty-one visits, and doubling the cascade quadruples the work, about eighty thousand six hundred at four hundred. The number of worklist rule attempts stays linear in both seeding orders: one hundred and one visits ascending and two hundred and one descending for the cascade of one hundred. Its advantage is not that it beats the best sweep. It is that it does not depend on the order being right.

Two cautions. The four strategies reached the same graph on this input, which is observed, not proven; a rule set can be order-dependent in general, and a sufficient condition (every rule the same answer in whichever order they apply) has to be argued separately. Visits count rule attempts, not total instructions or seconds. Both implementations also call `liveOps()` to validate the termination measure, which scans the graph; that diagnostic overhead is deliberately excluded from the visit count. Queue operations and graph maintenance are excluded too. The experiment establishes scaling of rule attempts, not linear total running time for this instrumented implementation.

Part C is the case the termination argument exists for. The swap rule is applied forty times, the worklist still has a node waiting, the live count of operation nodes is still one, and the expression reads `add(a, b)` again. Nothing converged, and nothing was wrong with any single rewrite, because each one was individually correct.

## H.4 -- Symbol Tables, Scopes and SSA Numbering

<!-- hammer:figure:H.4:start -->
<figure class="chapter-figure" markdown="1">

[![Scopes resolve names before rebinding](../images/concepts/h-04.svg?v=190d38341829)](../images/concepts/h-04.svg?v=190d38341829)

<figcaption>Closing a scope drops local names; straight-line blocks need no phi node.</figcaption>
</figure>
<!-- hammer:figure:H.4:end -->

Chapter 5's frontend keeps one flat map from a name to the value it produced, and refuses a statement that defines a name twice. That makes its graph single-assignment by rejecting everything else, which is a sound choice for flat programs. Real source languages have nested blocks, let a block reuse a name that an outer block already has, and let a statement assign to a name that already exists. Handling that needs two things: a way to decide which definition a use refers to, and a rule for what assignment means when a graph node can never be changed after it is built.

The first is a **scope stack**: a stack of maps, innermost last. Looking up a name searches from the innermost scope outwards and stops at the first hit, which is what lets an inner declaration **shadow** an outer one. Leaving a block discards its map, so every name declared inside it vanishes. The second is the rule that makes the graph **single-assignment** in the SSA sense: an assignment never overwrites a node. It builds a new node and moves the name to it. The old node stays in the graph, and anything that read it before the assignment keeps reading it. Because each node has exactly one definition, every use is a direct edge to that definition, and a pass never has to ask which assignment reached it. That is what makes the rewrite rules of H.3 so short.

```text
 depth 1  |  x -> %5    y -> %6            innermost scope, searched first
 depth 0  |  a  b  one  x -> %3  early     outermost scope, searched last

   a use of x at depth 1 finds %5 (the inner x) and never reaches the outer x
   assigning b at depth 1 finds b at depth 0, builds a NEW node, and rebinds b there
   closing depth 1 discards y and the inner x; the outer x is untouched
```

Each definition of a name gets a fresh node name: `x`, then `x.1`, then `x.2`, and so on, whichever scope it is in. File 114 tracks them with a counter per name. The statements are `let name = op(args)` to declare, `name = op(args)` to assign, and braces for blocks, and the program validates identifiers, argument separators, arity and complete finite-number literals before accepting a statement. Names use letters, digits and underscores, beginning with a letter or underscore; dots are reserved for generated SSA suffixes. It resolves a statement's arguments before it rebinds the name, so `x = add(x, y)` reads the old `x`. A block here is straight-line code that always runs once. Choosing between two versions of a name at a point where two paths meet would need a merge node, usually called a phi, but this IR has no branches, so none is built.

```cpp
// Appendix H: Compiler Data Structures and Algorithms Primer
// 114_scoped_symbol_tables_and_ssa_numbering_for_a_frontend_with_blocks.cpp
//
// Section H.4 -- symbol tables, scopes, and what "single assignment" means
// for a frontend.
//
// Chapter 5's frontend keeps one flat std::map from a name to the Value it
// produced, and it refuses any statement that defines a name twice. That
// is a legitimate design for a flat program, and it makes the graph
// single-assignment by rejecting everything else. This file builds the
// next step up: a frontend whose programs may use nested blocks, may
// shadow a name inside a block, and may assign to a name that already
// exists. A graph node is never changed after it is built (Chapter 4's
// Graph has no way to), so an assignment cannot overwrite anything. It
// builds a NEW node and moves the name to it. That is SSA numbering, and
// the part that needs a data structure is knowing which name a use refers
// to: a stack of scopes.
//
// Statements (one per line):
//   let name = op(args)    declare a new name in the current block
//   name = op(args)        assign: rebind the nearest existing name
//   {   and   }            open and close a block
// where op is input, const, add, mul or relu, exactly as in Chapter 5.
// Blocks are straight-line: they always run, once. A block that ran or
// not depending on a value would need a merge point where two versions of
// a name meet (a "phi" node), and CUDA Hammer's IR has no branches, so
// none is built or needed here.
//
// Value/OpKind/Node/Graph are copied from Chapter 4 unchanged.
//
// Compile: g++ -std=c++17 -Wall -Wextra -O2 114_scoped_symbol_tables_and_ssa_numbering_for_a_frontend_with_blocks.cpp -o 114_driver
// Run:     ./114_driver
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cctype>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <sstream>
#include <stdexcept>
#include <algorithm>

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

// ==================== The scoped symbol table (new) ====================
//
// A stack of maps. The innermost scope is the back. Looking a name up
// searches from the innermost scope outwards and stops at the first hit,
// which is what makes an inner declaration SHADOW an outer one. Closing a
// scope discards its map, which is what makes inner names disappear.

class ScopedSymbols {
public:
    ScopedSymbols() { scopes_.emplace_back(); }
    void push() { scopes_.emplace_back(); }
    void pop() { if (scopes_.size() <= 1) throw std::runtime_error("cannot pop the root scope"); scopes_.pop_back(); }
    size_t depth() const { return scopes_.size() - 1; }

    bool declaredHere(const std::string& name) const { return scopes_.back().count(name) != 0; }
    void declare(const std::string& name, Value v) { scopes_.back()[name] = v; }

    // Finds the scope that owns `name` (innermost first); false if none does.
    bool lookup(const std::string& name, Value& out) const {
        for (size_t i = scopes_.size(); i-- > 0;) {
            auto it = scopes_[i].find(name);
            if (it != scopes_[i].end()) { out = it->second; return true; }
        }
        return false;
    }
    // Rebinds the nearest existing `name` to a new Value, in the scope that owns it.
    bool assign(const std::string& name, Value v) {
        for (size_t i = scopes_.size(); i-- > 0;) {
            auto it = scopes_[i].find(name);
            if (it != scopes_[i].end()) { it->second = v; return true; }
        }
        return false;
    }

private:
    std::vector<std::map<std::string, Value>> scopes_;
};

// ==================== The frontend (new) ====================

struct Frontend {
    Graph graph;
    ScopedSymbols symbols;
    std::map<std::string, int> definitions;   // how many nodes were ever named `name`, for SSA suffixes
    std::vector<std::string> events;          // a readable record of what each statement did
    std::vector<int> openedAtLine;            // line of every block that is still open

    // x, then x.1, x.2, ... : a fresh node name for every definition of `x`, in any scope.
    std::string ssaName(const std::string& name) {
        int k = definitions[name]++;
        return k == 0 ? name : name + "." + std::to_string(k);
    }
};

static std::vector<std::string> splitTokens(const std::string& line) {
    std::vector<std::string> toks;
    std::string cur;
    for (char c : line) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-' || c == '+') { cur += c; continue; }
        if (!cur.empty()) { toks.push_back(cur); cur.clear(); }
        if (c == '=' || c == '(' || c == ')' || c == ',' || c == '{' || c == '}') toks.push_back(std::string(1, c));
        else if (!std::isspace(static_cast<unsigned char>(c))) throw std::runtime_error(std::string("unexpected character '") + c + "'");
    }
    if (!cur.empty()) toks.push_back(cur);
    return toks;
}

static void runStatement(Frontend& fe, const std::vector<std::string>& toks, int lineNo) {
    auto fail = [&](const std::string& msg) { throw std::runtime_error("line " + std::to_string(lineNo) + ": " + msg); };
    if (toks.size() == 1 && toks[0] == "{") {
        fe.symbols.push();
        fe.openedAtLine.push_back(lineNo);
        fe.events.push_back("open block (depth " + std::to_string(fe.symbols.depth()) + ")");
        return;
    }
    if (toks.size() == 1 && toks[0] == "}") {
        if (fe.openedAtLine.empty()) fail("'}' with no block open");
        fe.symbols.pop();
        fe.openedAtLine.pop_back();
        fe.events.push_back("close block (depth " + std::to_string(fe.symbols.depth()) + "), names declared inside it are gone");
        return;
    }
    if (toks.empty()) return;
    auto identifier = [](const std::string& value) {
        if (value.empty() || !(std::isalpha(static_cast<unsigned char>(value[0])) || value[0] == '_')) return false;
        return std::all_of(value.begin() + 1, value.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; });
    };
    size_t pos = 0;
    bool isLet = toks[pos] == "let";
    if (isLet) ++pos;
    if (pos + 4 > toks.size() || toks[pos + 1] != "=" || toks[pos + 3] != "(") fail("expected [let] name = op(args)");
    std::string name = toks[pos];
    if (!identifier(name)) fail("invalid identifier " + name);
    std::string op = toks[pos + 2];
    std::vector<std::string> args;
    size_t i = pos + 4;
    if (i < toks.size() && toks[i] != ")") {
        while (true) {
            if (i >= toks.size() || toks[i] == "," || toks[i] == ")" || toks[i] == "(") fail("expected an argument");
            args.push_back(toks[i++]);
            if (i >= toks.size()) fail("missing ')'");
            if (toks[i] == ")") break;
            if (toks[i++] != ",") fail("expected ',' between arguments");
        }
    }
    if (i >= toks.size()) fail("missing ')'");
    if (i + 1 != toks.size()) fail("unexpected tokens after ')'");

    if (isLet && fe.symbols.declaredHere(name)) fail("'" + name + "' is already declared in this block");
    if (!isLet) { Value probe; if (!fe.symbols.lookup(name, probe)) fail("assignment to undeclared name '" + name + "'"); }

    auto use = [&](const std::string& n) -> Value {
        if (!identifier(n)) fail("invalid identifier " + n);
        Value v;
        if (!fe.symbols.lookup(n, v)) fail("undefined name '" + n + "'");
        return v;
    };

    // Arguments are resolved BEFORE the name is rebound, so `x = add(x, y)`
    // reads the OLD x on its right-hand side.
    std::string nodeName = fe.ssaName(name);
    Value result;
    if (op == "input") {
        if (!args.empty()) fail("'input' takes no arguments");
        result = fe.graph.addInput(nodeName);
    } else if (op == "const") {
        if (args.size() != 1) fail("'const' takes one number");
        float number = 0.0f;
        size_t consumed = 0;
        try { number = std::stof(args[0], &consumed); }
        catch (const std::exception&) { fail("invalid or out-of-range finite constant"); }
        if (consumed != args[0].size() || !std::isfinite(number)) fail("invalid or out-of-range finite constant");
        result = fe.graph.addConst(number, nodeName);
    } else if (op == "relu") {
        if (args.size() != 1) fail("'relu' takes one argument");
        result = fe.graph.addUnary(OpKind::ReLU, use(args[0]), nodeName);
    } else if (op == "add" || op == "mul") {
        if (args.size() != 2) fail("'" + op + "' takes two arguments");
        Value l = use(args[0]);
        Value r = use(args[1]);
        result = fe.graph.addBinary(op == "add" ? OpKind::Add : OpKind::Mul, l, r, nodeName);
    } else {
        fail("unknown operation '" + op + "'");
    }

    char buf[160];
    if (isLet) {
        fe.symbols.declare(name, result);
        snprintf(buf, sizeof(buf), "declare %-5s -> %%%d (%s) at depth %zu", name.c_str(), result.nodeId, nodeName.c_str(), fe.symbols.depth());
    } else {
        Value old;
        fe.symbols.lookup(name, old);
        fe.symbols.assign(name, result);
        snprintf(buf, sizeof(buf), "assign  %-5s: %%%d -> %%%d (%s); the old node still exists", name.c_str(), old.nodeId, result.nodeId, nodeName.c_str());
    }
    fe.events.push_back(buf);
}

static void runProgram(Frontend& fe, const std::string& source) {
    std::istringstream stream(source);
    std::string line;
    int lineNo = 0;
    while (std::getline(stream, line)) {
        ++lineNo;
        std::vector<std::string> toks;
        try { toks = splitTokens(line); }
        catch (const std::runtime_error& e) { throw std::runtime_error("line " + std::to_string(lineNo) + ": " + e.what()); }
        if (toks.empty()) continue;
        runStatement(fe, toks, lineNo);
    }
    if (!fe.openedAtLine.empty())
        throw std::runtime_error("block opened at line " + std::to_string(fe.openedAtLine.back()) + " is never closed");
}

static std::vector<float> evaluateAll(const Graph& g, float a, float b) {
    std::vector<float> val(g.size(), 0.0f);
    for (const auto& n : g.nodes()) {
        size_t i = static_cast<size_t>(n->id);
        auto in = [&](size_t k) { return val[static_cast<size_t>(n->inputs[k].nodeId)]; };
        switch (n->op) {
            case OpKind::Input: val[i] = (n->debugName == "a") ? a : b; break;
            case OpKind::Const: val[i] = n->constValue; break;
            case OpKind::ReLU:  val[i] = std::max(0.0f, in(0)); break;
            case OpKind::Add:   val[i] = in(0) + in(1); break;
            case OpKind::Mul:   val[i] = in(0) * in(1); break;
        }
    }
    return val;
}

static std::string tryProgram(const std::string& source) {
    Frontend fe;
    try { runProgram(fe, source); }
    catch (const std::runtime_error& e) { return e.what(); }
    return "accepted";
}

int main() {
    printf("=== Appendix H.4: scoped symbol tables and SSA numbering ===\n\n");

    // At a=3, b=4 the hand-derived values are: x = 7, early = 5; inside the
    // block the inner x is 7*1 = 7, y = 7, the inner x is reassigned to
    // 7+7 = 14, and the OUTER b is reassigned to 4+14 = 18. After the block
    // the outer x is still 7. s = 7 + 18 = 25, out = 25 + 5 = 30.
    const std::string program =
        "let a = input()\n"
        "let b = input()\n"
        "let one = const(1)\n"
        "let x = add(a, b)\n"
        "let early = add(b, one)\n"
        "{\n"
        "  let x = mul(x, one)\n"
        "  let y = relu(x)\n"
        "  x = add(x, y)\n"
        "  b = add(b, x)\n"
        "}\n"
        "let s = add(x, b)\n"
        "let out = add(s, early)\n";

    Frontend fe;
    runProgram(fe, program);

    printf("Part A -- what each statement did:\n");
    for (const std::string& e : fe.events) printf("  %s\n", e.c_str());

    printf("\nPart B -- the graph (every node is built once and never changed):\n");
    for (const auto& n : fe.graph.nodes()) {
        printf("    %%%d = %-5s", n->id, opKindStr(n->op).c_str());
        if (n->op == OpKind::Const) printf(" %g", static_cast<double>(n->constValue));
        for (size_t i = 0; i < n->inputs.size(); ++i) printf("%s%%%d", i ? ", " : " ", n->inputs[i].nodeId);
        printf("   // %s\n", n->debugName.c_str());
    }

    std::vector<float> v = evaluateAll(fe.graph, 3.0f, 4.0f);
    Value outV, xV, bV;
    fe.symbols.lookup("out", outV);
    fe.symbols.lookup("x", xV);
    fe.symbols.lookup("b", bV);
    printf("\nPart C -- at a=3, b=4 (hand-derived: out 30, outer x 7, outer b 18):\n");
    printf("  out = %g, x = %g (%s), b = %g (%s)\n", static_cast<double>(v[static_cast<size_t>(outV.nodeId)]),
           static_cast<double>(v[static_cast<size_t>(xV.nodeId)]), fe.graph.node(xV.nodeId)->debugName.c_str(),
           static_cast<double>(v[static_cast<size_t>(bV.nodeId)]), fe.graph.node(bV.nodeId)->debugName.c_str());

    printf("\nPart D -- programs the frontend must reject:\n");
    struct Bad { const char* label; const char* source; };
    const Bad bad[] = {
        {"name used after its block closed", "let a = input()\n{\n  let y = relu(a)\n}\nlet z = relu(y)\n"},
        {"declared twice in one block", "let a = input()\nlet a = input()\n"},
        {"assignment to an undeclared name", "let a = input()\nq = relu(a)\n"},
        {"block never closed", "let a = input()\n{\n  let y = relu(a)\n"},
        {"close with no open block", "let a = input()\n}\n"},
    };
    bool allRejected = true;
    for (const Bad& b : bad) {
        std::string msg = tryProgram(b.source);
        allRejected = allRejected && msg != "accepted";
        printf("  %-38s -> %s\n", b.label, msg.c_str());
    }
    // A shadowing declaration is legal in an inner block, where the same line is an error in the same block.
    std::string shadow = tryProgram("let a = input()\n{\n  let a = relu(a)\n}\n");
    printf("  %-38s -> %s\n", "redeclaring a name in an inner block", shadow.c_str());

    bool ok = v[static_cast<size_t>(outV.nodeId)] == 30.0f && v[static_cast<size_t>(xV.nodeId)] == 7.0f &&
              v[static_cast<size_t>(bV.nodeId)] == 18.0f && allRejected && shadow == "accepted" && fe.graph.size() == 11;
    printf("\nself-check: %s\n", ok ? "confirmed" : "MISMATCH");
    return ok ? 0 : 1;
}
```

```bash
g++ -std=c++17 -Wall -Wextra -O2 114_scoped_symbol_tables_and_ssa_numbering_for_a_frontend_with_blocks.cpp -o 114_driver
./114_driver
```

**Output (cloud sandbox -- real, live-executed output):**

```text
=== Appendix H.4: scoped symbol tables and SSA numbering ===

Part A -- what each statement did:
  declare a     -> %0 (a) at depth 0
  declare b     -> %1 (b) at depth 0
  declare one   -> %2 (one) at depth 0
  declare x     -> %3 (x) at depth 0
  declare early -> %4 (early) at depth 0
  open block (depth 1)
  declare x     -> %5 (x.1) at depth 1
  declare y     -> %6 (y) at depth 1
  assign  x    : %5 -> %7 (x.2); the old node still exists
  assign  b    : %1 -> %8 (b.1); the old node still exists
  close block (depth 0), names declared inside it are gone
  declare s     -> %9 (s) at depth 0
  declare out   -> %10 (out) at depth 0

Part B -- the graph (every node is built once and never changed):
    %0 = Input   // a
    %1 = Input   // b
    %2 = Const 1   // one
    %3 = Add   %0, %1   // x
    %4 = Add   %1, %2   // early
    %5 = Mul   %3, %2   // x.1
    %6 = ReLU  %5   // y
    %7 = Add   %5, %6   // x.2
    %8 = Add   %1, %7   // b.1
    %9 = Add   %3, %8   // s
    %10 = Add   %9, %4   // out

Part C -- at a=3, b=4 (hand-derived: out 30, outer x 7, outer b 18):
  out = 30, x = 7 (x), b = 18 (b.1)

Part D -- programs the frontend must reject:
  name used after its block closed       -> line 5: undefined name 'y'
  declared twice in one block            -> line 2: 'a' is already declared in this block
  assignment to an undeclared name       -> line 2: assignment to undeclared name 'q'
  block never closed                     -> block opened at line 2 is never closed
  close with no open block               -> line 2: '}' with no block open
  redeclaring a name in an inner block   -> accepted

self-check: confirmed
```

Part A is the trace. Inside the block, `let x` declares a second `x` at depth one, which is node five and is named `x.1`; the outer `x`, node three, is untouched. The assignment `x = add(x, y)` builds node seven, `x.2`, from the old inner `x`. The assignment `b = add(b, x)` finds `b` at depth zero, builds node eight and rebinds the OUTER `b`, which is why the statement after the block sees the new one. Part B prints the graph: eleven nodes, none ever modified. Node four, `early`, was built before the block and still reads the original `b`, node one, which is the single-assignment rule at work: reassigning `b` did not change what `early` computes.

Part C checks the meaning against arithmetic done by hand. At `a = 3` and `b = 4` the outer `x` is seven, the inner `x` becomes fourteen, the outer `b` becomes four plus fourteen, which is eighteen, `early` stays at five, and `out` is seven plus eighteen plus five, thirty. The graph agrees. Part D lists the programs the frontend must refuse, each with its line number, and one it must accept: redeclaring a name in an inner block is legal shadowing, while the same line in the same block is an error.

## Reading this appendix against the rest of the book

| Structure | Where the book already used it | What the appendix adds |
|---|---|---|
| Producer list only | Chapter 4's `Node::inputs`, and every pass since | A users list, and a count of what rescanning costs (H.1) |
| Kahn's algorithm | Chapter 4's `topologicalSort()` | A linear-time version, and a depth-first alternative that also finds cycles and skips dead nodes (H.1) |
| Structural key plus one table | Chapter 10's `cseKey()` and `keyToExistingValue` | The same table inside the builder, commutative merging, constants by bit pattern (H.2) |
| Single-walk passes | Chapters 9 to 11, each run once in topological order | Why one walk suffices, when it stops sufficing, and a worklist for the general case (H.3) |
| Flat symbol table | Chapter 5's `SymbolTable`, with redefinition rejected | A scope stack, shadowing, assignment as a new node, and SSA names (H.4) |

None of these structures changes a number measured elsewhere in the book. Their job is to explain why the passes in Parts 2 and 3 are written the way they are, and what a larger graph or a richer source language would ask of them.
