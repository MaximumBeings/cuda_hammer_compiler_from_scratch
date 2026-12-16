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
