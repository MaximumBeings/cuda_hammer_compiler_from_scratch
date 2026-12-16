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
