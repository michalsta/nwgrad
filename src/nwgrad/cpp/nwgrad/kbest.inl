#pragma once

// ── The k-best enumeration (kbest.hpp): bodies ──────────────────────────────────────────
//
// Included at the end of kbest.hpp (header-only use), or compiled into its own unit,
// kbest.cpp, for the Python extension (NWGRAD_KBEST_EXTERN).  Why a unit of its own: on
// Alder Lake a kernel's speed depends on where the engine code that drives it sits mod 4 KiB
// (AGENTS.md, "Code placement"), and new code in an engine unit moves that code.  Here the
// enumeration owns its aligners, only calls their public pipeline (set_problem,
// compute_viterbi, hard_grad) and reads their tables through NwKBestAccess, the one friend
// Aligner names: nothing in the engine units calls into it.
//
// ── The graph ──
// Nodes are the DP's states: affine M(i,j) / X(i,j) / Y(i,j) (the last move diagonal, a gap
// in B, a gap in A), linear H(i,j).  An edge is one move of the fill's recurrence, weighted
// as the fill computes it, in T and in the same order: M from M/X/Y(i-1,j-1) + s(i,j);
// X from M(i-1,j) - go_b - ge_b, X(i-1,j) - ge_b, Y(i-1,j) - go_b - ge_b (row i's
// penalties); Y from M(i,j-1) - go_a - ge_a, X(i,j-1) - go_a - ge_a, Y(i,j-1) - ge_a;
// H from H(i-1,j-1) + s, H(i-1,j) - ge_b, H(i,j-1) - ge_a.  The borders are leaves, as the
// fills write them: a free start (M / H = 0: the origin always, row 0 under Local or a free
// B begin, column 0 under Local or a free A begin), a charged border run (Y(0,j) / X(i,0),
// linear H(0,j) / H(i,0): the closed-form value the table holds, ONE path, the forced gap
// run from the origin, as the walks emit it), or unreachable (-inf / the integer sentinel:
// never a predecessor; decided structurally, since an integer sentinel is finite).  Local
// adds the free start inside: M(i,j) (H(i,j)) = max(its moves, 0), the 0 an empty path
// that starts at (i,j).  The sink takes every end node the fills offer: (m,n) (Global);
// row m and / or column n by the free ends (Glocal, semi-global); every interior cell's
// M / X / Y with at least one move, plus ONE empty alignment (Local: align()'s answer when
// nothing scores above 0).
//
// ── Distinct ──
// A node's state is the type of the path's last move, so a path through the graph is
// exactly (start cell, move sequence, end cell) and no two paths share all three: every
// alignment is yielded once.  Two alignments may still print the same gapped strings (the
// same residues at another offset of a repeat, Local / semi-global); their coordinates
// differ.  Local's (m+1)(n+1) empty paths are one alignment (score 0, at (0,0), as align()
// reports it); the empty paths at a semi-global end cell ((0,n), (m,0), row 0 of an empty
// A) are distinct end cells of that DP and are yielded each, as its end search offers them.
//
// ── Order and ties ──
// By score, as the DP accumulates it (T arithmetic in recurrence order: for float32 a
// from-scratch re-score of the same moves may differ in the last bits).  Ties follow the
// traceback's own preferences, recursively: at the sink the end cell first in row-major
// order (Local's empty alignment before every cell), the state M, X, Y; inside a node its
// candidates by value, then Local's free start first (the walk stops where VM <= 0), then
// (M nodes) the predecessor's own value (the walk's argmax compares VM/VX/VY before adding
// s), then the predecessor M / X / Y (linear: diagonal / up / left), then its rank there.
// Rank 1 at every node is therefore the walk's choice, and alignment #1 is align()'s.
// A tie order that is consistent with every predecessor's own order is what the
// recursion needs (a node's i-th path through u always precedes its (i+1)-th through u).
//
// ── Laziness ──
// Rank 1 of a node is read from the tables when needed and never stored; a node's
// candidate list is built the first time its second path is asked for; each next()
// extends one node chain (at most m + n nodes), so k paths hold O(k (m + n)) entries.  The
// sink keeps one candidate per end row (rescanned when taken: O(n) per path) plus the
// extended ones, never the O(m n) end nodes of Local.

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

// The one friend of Aligner (aligner.hpp): table reads, the recurrence's weights, the end
// the fill chose, and a held path for the gradient.
struct NwKBestAccess {
    template <class Al, class V>
    static typename V::value_type rat(const Al& al, const V& t, int i, int j) { return al.rat(t, i, j); }
    template <class Al> static auto subT(const Al& al, int i, int j) { return al.subT(i, j); }
    template <class Al> static auto go_a(const Al& al, int i) { return al.row_go_a(i); }
    template <class Al> static auto ge_a(const Al& al, int i) { return al.row_ge_a(i); }
    template <class Al> static auto go_b(const Al& al, int i) { return al.row_go_b(i); }
    template <class Al> static auto ge_b(const Al& al, int i) { return al.row_ge_b(i); }
    template <class Al> static int m(const Al& al) { return al.m_; }
    template <class Al> static int n(const Al& al) { return al.n_; }
    template <class Al> static int best_i(const Al& al) { return al.best_i_; }
    template <class Al> static int best_j(const Al& al) { return al.best_j_; }
    template <class Al> static int best_state(const Al& al) { return static_cast<int>(al.best_tbl_); }
    template <class Al> static auto best_score(const Al& al) { return al.viterbi_score_; }
    // The fill left score tables (not codes, not a held path).
    template <class Al> static bool holds_tables(const Al& al) {
        return !al.pointers_ && !al.hirschberg_ && !al.grid_ && al.inter_w_ == 0;
    }
    // Hand the aligner a path to replay, as a Hirschberg run leaves one (hops_ from
    // (hb_start_i_, hb_start_j_)): its path consumers (hard_grad) then count that path.
    template <class Al> static void hold_path(Al& al, int i0, int j0, const std::vector<uint8_t>& mv) {
        al.hops_.assign(mv.begin(), mv.end());
        al.hb_start_i_ = i0; al.hb_start_j_ = j0;
        al.hirschberg_ = true; al.grid_ = false;
    }
};

template <class T>
struct KBestGradBase {
    virtual ~KBestGradBase() = default;
    virtual void hard_grad(int i0, int j0, const std::vector<uint8_t>& mv, AlignParams& g) = 0;
};

template <class T>
struct KBestProblem {
    std::vector<uint8_t> a, b;
    AlignParams params;
    std::vector<uint16_t> track, gap_track;
    GapModel gm = GapModel::Affine;
    AlignMode am = AlignMode::Global;
    int sg = kSgGlocal;
    std::mutex mu;                               // grad and its cache
    std::unique_ptr<KBestGradBase<T>> grad;
    KBestProblem(const AlignParams& p) : params(p) {}
    template <class Al> void configure(Al& al) const {
        al.set_free_ends(sg);
        al.set_problem(std::span<const uint8_t>(a), std::span<const uint8_t>(b), params, 0, {},
                       std::span<const uint16_t>(track), std::span<const uint16_t>(gap_track));
    }
};

// The gradient of a path: an aligner set to the problem (never filled) replays it as a
// held path, through the Hirschberg consumers of Aligner::hard_grad.
template <class T, GapModel GM, AlignMode AM>
struct KBestGrad final : KBestGradBase<T> {
    Aligner<GM, AM, AlignBand::Full, T> al;
    DpBufferT<T> none;                           // hard_grad's buffer argument (a held path reads none)
    explicit KBestGrad(const KBestProblem<T>& p) { p.configure(al); }
    void hard_grad(int i0, int j0, const std::vector<uint8_t>& mv, AlignParams& g) override {
        NwKBestAccess::hold_path(al, i0, j0, mv);
        al.hard_grad(none, g);
    }
};

template <class T>
struct KBestRunBase {
    virtual ~KBestRunBase() = default;
    virtual bool next(KBestAlignmentT<T>& out, size_t k) = 0;
    virtual std::pair<size_t, size_t> bookkeeping() const = 0;
};

template <class T, GapModel GM, AlignMode AM>
struct KBestRun final : KBestRunBase<T> {
    using Al = Aligner<GM, AM, AlignBand::Full, T>;
    using A  = NwKBestAccess;
    using Id = uint64_t;
    static constexpr int S = GM == GapModel::Affine ? 3 : 1;
    static constexpr bool kLocal = AM == AlignMode::Local;
    enum Kind : uint8_t { kInterior, kStart, kRun, kUnreach };

    std::shared_ptr<KBestProblem<T>> prob;
    Al al;
    DpBufferT<T> buf;
    int m = 0, n = 0, sg = 0;
    bool free_row0 = false, free_col0 = false;
    Id W = 1;

    // A node's ranked paths: rank r's value and the predecessor it came through (slot) at
    // that predecessor's rank; slot -1: Local's free start inside M / H (an empty path).
    struct Entry { T val; uint32_t rank; int8_t slot; };
    // A candidate path: val its value here, raw the predecessor path's own value (M: the
    // walk compares VM/VX/VY before adding s; elsewhere = val).
    struct Cand { T val; T raw; uint32_t rank; int8_t slot; };
    struct Node { std::vector<Entry> ranked; std::vector<Cand> heap; bool done = false; };
    std::unordered_map<Id, uint32_t> index;
    std::vector<Node> nodes;
    struct Frame { uint32_t ni; Id v; uint32_t k; };
    std::vector<Frame> stack;

    // The sink's candidates: an end node at a rank (row >= 0: the untouched frontier of that
    // end row, rank 1 there; -1: a later rank; -2: Local's empty alignment).
    struct SinkC { T val; Id node; uint32_t rank; int row; bool empty; };
    std::vector<SinkC> sink;
    bool sink_built = false;
    SinkC first{}, pending{};

    explicit KBestRun(std::shared_ptr<KBestProblem<T>> p, int kernel) : prob(std::move(p)) {
        al.set_traceback(TracebackMode::Scores);
        al.set_kernel(kernel);
        prob->configure(al);
        al.compute_viterbi(buf);
        if (!A::holds_tables(al))
            throw std::logic_error("nwgrad: k-best: the fill left no score tables (internal)");
        m = A::m(al); n = A::n(al);
        sg = (AM == AlignMode::Glocal) ? prob->sg : (AM == AlignMode::Global ? 0 : kSgGlocal);
        free_row0 = kLocal || (AM == AlignMode::Glocal && (sg & kSgFreeBBegin));
        free_col0 = kLocal || (AM == AlignMode::Glocal && (sg & kSgFreeABegin));
        W = static_cast<Id>(n) + 1;
        ++nw_kbest_live_runs();
    }
    ~KBestRun() override { --nw_kbest_live_runs(); }

    Id id(int i, int j, int s) const noexcept {
        return (static_cast<Id>(i) * W + static_cast<Id>(j)) * S + static_cast<Id>(s);
    }
    void cell(Id v, int& i, int& j, int& s) const noexcept {
        s = static_cast<int>(v % S);
        const Id c = v / S;
        i = static_cast<int>(c / W); j = static_cast<int>(c % W);
    }
    Kind kind(int i, int j, int s) const noexcept {
        if (i > 0 && j > 0) return kInterior;
        if (i == 0 && j == 0) return s == 0 ? kStart : kUnreach;
        if constexpr (S == 1) return (i == 0 ? free_row0 : free_col0) ? kStart : kRun;
        else {
            const bool fr = (i == 0) ? free_row0 : free_col0;
            if (s == 0) return fr ? kStart : kUnreach;
            return (s == (i == 0 ? 2 : 1) && !fr) ? kRun : kUnreach;
        }
    }
    T tab(int i, int j, int s) const {
        if constexpr (S == 1) return A::rat(al, buf.H, i, j);
        else return s == 0 ? A::rat(al, buf.VM, i, j) : s == 1 ? A::rat(al, buf.VX, i, j) : A::rat(al, buf.VY, i, j);
    }
    static void pred(int i, int j, int s, int q, int& pi, int& pj, int& ps) noexcept {
        const int dir = (S == 3) ? s : q;   // 0 diagonal, 1 up, 2 left
        ps = (S == 3) ? q : 0;
        pi = dir == 2 ? i : i - 1;
        pj = dir == 1 ? j : j - 1;
    }
    T step(int i, int j, int s, int q, T L) const {
        if constexpr (S == 3) {
            if (s == 0) return nw_add<T>(L, A::subT(al, i, j));
            if (s == 1) {
                const T go = A::go_b(al, i), ge = A::ge_b(al, i);
                return q == 1 ? nw_sub<T>(L, ge) : nw_sub<T>(nw_sub<T>(L, go), ge);
            }
            const T go = A::go_a(al, i), ge = A::ge_a(al, i);
            return q == 2 ? nw_sub<T>(L, ge) : nw_sub<T>(nw_sub<T>(L, go), ge);
        } else {
            if (q == 0) return nw_add<T>(L, A::subT(al, i, j));
            if (q == 1) return nw_sub<T>(L, A::ge_b(al, i));
            return nw_sub<T>(L, A::ge_a(al, i));
        }
    }
    static bool before(const Cand& a, const Cand& b) noexcept {   // a ranks first
        if (a.val != b.val) return a.val > b.val;
        if ((a.slot < 0) != (b.slot < 0)) return a.slot < 0;
        if (a.raw != b.raw) return a.raw > b.raw;
        if (a.slot != b.slot) return a.slot < b.slot;
        return a.rank < b.rank;
    }
    static bool heap_less(const Cand& a, const Cand& b) noexcept { return before(b, a); }
    Cand cand(int i, int j, int s, int q, uint32_t r, T L) const {
        const T v = step(i, j, s, q, L);
        return {v, (S == 3 && s == 0) ? L : v, r, static_cast<int8_t>(q)};
    }
    // The best path through a predecessor at rank 1 (no free start); false if none.
    bool best_move(int i, int j, int s, Cand& best) const {
        bool any = false;
        for (int q = 0; q < 3; ++q) {
            int pi, pj, ps;
            pred(i, j, s, q, pi, pj, ps);
            if (kind(pi, pj, ps) == kUnreach) continue;
            const Cand c = cand(i, j, s, q, 1, tab(pi, pj, ps));
            if (!any || before(c, best)) { best = c; any = true; }
        }
        return any;
    }
    [[noreturn, gnu::cold]] static void disagree(int i, int j, int s) {
        throw std::logic_error("nwgrad: k-best: the score table disagrees with its recurrence at (" +
                               std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(s) +
                               ") (internal)");
    }
    // Rank 1 of an interior node, from the tables: the traceback walk's own step.
    Entry first_entry(int i, int j, int s) const {
        const T t = tab(i, j, s);
        if constexpr (kLocal)
            if (s == 0 && !(t > T(0))) return {t, 0, -1};   // the walk stops where VM / H <= 0
        Cand b{};
        if (!best_move(i, j, s, b) || !(b.val == t)) disagree(i, j, s);
        return {b.val, 1, b.slot};
    }
    uint32_t node_of(Id v) {
        const auto [it, fresh] = index.try_emplace(v, static_cast<uint32_t>(nodes.size()));
        if (!fresh) return it->second;
        int i, j, s;
        cell(v, i, j, s);
        Node nd;
        const Entry e = first_entry(i, j, s);
        nd.ranked.push_back(e);
        for (int q = 0; q < 3; ++q) {
            if (q == e.slot) continue;
            int pi, pj, ps;
            pred(i, j, s, q, pi, pj, ps);
            if (kind(pi, pj, ps) == kUnreach) continue;
            nd.heap.push_back(cand(i, j, s, q, 1, tab(pi, pj, ps)));
        }
        if constexpr (kLocal)
            if (s == 0 && e.slot >= 0) nd.heap.push_back({T(0), T(0), 0, -1});
        std::make_heap(nd.heap.begin(), nd.heap.end(), heap_less);
        nodes.push_back(std::move(nd));
        return it->second;
    }
    // The value of node v's rank-r path (which exists).
    T val_at(Id v, uint32_t r) const {
        if (r == 1) { int i, j, s; cell(v, i, j, s); return tab(i, j, s); }
        return nodes[index.at(v)].ranked[r - 1].val;
    }
    bool avail(Id v, uint32_t r) const {
        int i, j, s;
        cell(v, i, j, s);
        if (kind(i, j, s) != kInterior) return r == 1;
        if (r == 1) return true;
        const auto it = index.find(v);
        return it != index.end() && nodes[it->second].ranked.size() >= r;
    }
    // Make node v's rank-k path, if it has one (k <= its count + 1, as the recursion asks):
    // down the chain of (predecessor, rank + 1) requests it needs, then back up, each node
    // taking its next candidate.  Iterative: a chain is up to m + n nodes deep.
    bool ensure(Id v, uint32_t k) {
        if (k == 1) return true;
        {
            int i, j, s;
            cell(v, i, j, s);
            if (kind(i, j, s) != kInterior) return false;
        }
        stack.clear();
        Id cur = v;
        uint32_t kk = k;
        for (;;) {
            const uint32_t ni = node_of(cur);
            const Node& nd = nodes[ni];
            if (nd.ranked.size() >= kk || nd.done) break;
            if (nd.ranked.size() + 1 != kk)
                throw std::logic_error("nwgrad: k-best: a rank asked out of order (internal)");
            stack.push_back({ni, cur, kk});
            const Entry e = nd.ranked[kk - 2];
            if (e.slot < 0) break;
            int i, j, s, pi, pj, ps;
            cell(cur, i, j, s);
            pred(i, j, s, e.slot, pi, pj, ps);
            if (kind(pi, pj, ps) != kInterior) break;
            cur = id(pi, pj, ps);
            kk = e.rank + 1;
        }
        for (auto f = stack.rbegin(); f != stack.rend(); ++f) {
            Node& nd = nodes[f->ni];
            if (nd.ranked.size() >= f->k || nd.done) continue;
            const Entry e = nd.ranked[f->k - 2];
            if (e.slot >= 0) {
                int i, j, s, pi, pj, ps;
                cell(f->v, i, j, s);
                pred(i, j, s, e.slot, pi, pj, ps);
                const Id u = id(pi, pj, ps);
                if (avail(u, e.rank + 1)) {
                    nd.heap.push_back(cand(i, j, s, e.slot, e.rank + 1, val_at(u, e.rank + 1)));
                    std::push_heap(nd.heap.begin(), nd.heap.end(), heap_less);
                }
            }
            if (nd.heap.empty()) { nd.done = true; continue; }
            std::pop_heap(nd.heap.begin(), nd.heap.end(), heap_less);
            const Cand c = nd.heap.back();
            nd.heap.pop_back();
            nd.ranked.push_back({c.val, c.rank, c.slot});
        }
        return nodes[index.at(v)].ranked.size() >= k;
    }
    Entry entry(Id v, int i, int j, int s, uint32_t r) const {
        const auto it = index.find(v);
        if (it != index.end()) return nodes[it->second].ranked[r - 1];
        return first_entry(i, j, s);   // (r == 1: no list was built)
    }
    // Node v's rank-r path: its start cell and its moves from there.
    void trace(Id v, uint32_t r, int& i0, int& j0, std::vector<uint8_t>& mv) const {
        mv.clear();
        int i, j, s;
        cell(v, i, j, s);
        for (;;) {
            const Kind kd = kind(i, j, s);
            if (kd == kStart) { i0 = i; j0 = j; break; }
            if (kd == kRun) {   // the forced run from the origin
                mv.insert(mv.end(), static_cast<size_t>(i == 0 ? j : i), static_cast<uint8_t>(i == 0 ? 2 : 1));
                i0 = 0; j0 = 0;
                break;
            }
            const Entry e = entry(id(i, j, s), i, j, s, r);
            if (e.slot < 0) { i0 = i; j0 = j; break; }   // Local's free start
            mv.push_back(static_cast<uint8_t>(S == 3 ? s : e.slot));
            int pi, pj, ps;
            pred(i, j, s, e.slot, pi, pj, ps);
            i = pi; j = pj; s = ps; r = e.rank;
        }
        std::reverse(mv.begin(), mv.end());
    }

    // ── The sink ──
    static bool sink_before(const SinkC& a, const SinkC& b) noexcept {
        if (a.val != b.val) return a.val > b.val;
        if (a.empty != b.empty) return a.empty;
        if (a.node != b.node) return a.node < b.node;
        return a.rank < b.rank;
    }
    static bool sink_less(const SinkC& a, const SinkC& b) noexcept { return sink_before(b, a); }
    // End row i's columns, as the fills' end searches offer them.
    bool row_range(int i, int& lo, int& hi) const noexcept {
        if constexpr (kLocal) { lo = 1; hi = n; return i >= 1 && n >= 1; }
        else if constexpr (AM == AlignMode::Global) { lo = hi = n; return i == m; }
        else {
            if (i < m) { lo = hi = n; return (sg & kSgFreeAEnd) != 0; }
            lo = (sg & kSgFreeBEnd) ? 0 : n; hi = n;
            return true;
        }
    }
    // End node (i,j,s)'s first path at the sink (Local M / H: its best with a move).
    bool untouched(int i, int j, int s, SinkC& c) const {
        const Kind kd = kind(i, j, s);
        if (kd == kUnreach || (kLocal && kd != kInterior)) return false;
        c.node = id(i, j, s); c.row = i; c.empty = false; c.rank = 1;
        c.val = tab(i, j, s);
        if constexpr (kLocal)
            if (s == 0 && !(c.val > T(0))) {   // rank 1 is the free start: the moves' best is rank 2
                Cand b{};
                if (!best_move(i, j, s, b)) disagree(i, j, s);
                c.val = b.val; c.rank = 2;
            }
        return true;
    }
    // Row i's best untouched end node after `after` (one of the row's), if any.
    bool row_next(int i, const SinkC* after, SinkC& out) const {
        int lo, hi;
        if (!row_range(i, lo, hi)) return false;
        bool found = false;
        for (int j = lo; j <= hi; ++j)
            for (int s = 0; s < S; ++s) {
                SinkC c;
                if (!untouched(i, j, s, c)) continue;
                if (after && !sink_before(*after, c)) continue;
                if (!found || sink_before(c, out)) { out = c; found = true; }
            }
        return found;
    }
    void sink_push(const SinkC& c) {
        sink.push_back(c);
        std::push_heap(sink.begin(), sink.end(), sink_less);
    }
    SinkC sink_pop() {
        std::pop_heap(sink.begin(), sink.end(), sink_less);
        const SinkC c = sink.back();
        sink.pop_back();
        return c;
    }
    void build_sink() {
        sink_built = true;
        for (int i = 0; i <= m; ++i) {
            SinkC c;
            if (row_next(i, nullptr, c)) sink_push(c);
        }
        if constexpr (kLocal) sink_push({T(0), 0, 0, -2, true});
    }
    // After `p` was yielded: its node's next rank, and its row's next untouched end node.
    void extend(const SinkC& p) {
        if (p.empty) return;
        uint32_t r = p.rank + 1;
        if (ensure(p.node, r)) {
            bool ok = true;
            if constexpr (kLocal) {   // skip the free start: not a path to the sink
                int i, j, s;
                cell(p.node, i, j, s);
                if (s == 0 && nodes[index.at(p.node)].ranked[r - 1].slot < 0) ok = ensure(p.node, ++r);
            }
            if (ok) sink_push({val_at(p.node, r), p.node, r, -1, false});
        }
        if (p.row >= 0) {
            SinkC c;
            if (row_next(p.row, &p, c)) sink_push(c);
        }
    }
    void emit(const SinkC& c, KBestAlignmentT<T>& out, size_t k) {
        out.rank_ = k;
        out.score_ = static_cast<double>(c.val);
        out.moves_.clear();
        if (c.empty) { out.i0_ = out.j0_ = out.i1_ = out.j1_ = 0; return; }
        // (a Local M / H end at rank 2: its list, built now, the first time it is taken)
        if (!ensure(c.node, c.rank)) throw std::logic_error("nwgrad: k-best: a sink path is missing (internal)");
        int s;
        cell(c.node, out.i1_, out.j1_, s);
        trace(c.node, c.rank, out.i0_, out.j0_, out.moves_);
    }

    bool next(KBestAlignmentT<T>& out, size_t k) override {
        if (k == 1) {   // align()'s end, from the fill: nothing built
            // (alignment_end(): Global ends at (m, n), which not every fill records)
            const int bi = AM == AlignMode::Global ? m : A::best_i(al);
            const int bj = AM == AlignMode::Global ? n : A::best_j(al);
            if (kLocal && !(A::best_score(al) > T(0))) first = {T(0), 0, 0, -2, true};
            else {
                const int s = (S == 3) ? A::best_state(al) : 0;
                if (!untouched(bi, bj, s, first)) disagree(bi, bj, s);
            }
            emit(first, out, k);
            return true;
        }
        if (!sink_built) {
            build_sink();
            pending = sink_pop();
            if (pending.empty != first.empty || pending.node != first.node || pending.rank != first.rank)
                throw std::logic_error("nwgrad: k-best: the first end differs from the fill's (internal)");
        }
        extend(pending);
        if (sink.empty()) return false;
        pending = sink_pop();
        emit(pending, out, k);
        return true;
    }
    std::pair<size_t, size_t> bookkeeping() const override {
        size_t e = sink.size();
        for (const Node& nd : nodes) e += nd.ranked.size() + nd.heap.size();
        return {nodes.size(), e};
    }
};

// One of the six (gap model, mode) instantiations of X<T, GM, AM>.
template <template <class, GapModel, AlignMode> class X, class T, class Base, class... Args>
std::unique_ptr<Base> nw_kbest_make(GapModel gm, AlignMode am, Args&&... args) {
    auto mk = [&]<GapModel G, AlignMode M>() -> std::unique_ptr<Base> {
        return std::make_unique<X<T, G, M>>(std::forward<Args>(args)...);
    };
    if (gm == GapModel::Linear) {
        if (am == AlignMode::Global) return mk.template operator()<GapModel::Linear, AlignMode::Global>();
        if (am == AlignMode::Local)  return mk.template operator()<GapModel::Linear, AlignMode::Local>();
        return mk.template operator()<GapModel::Linear, AlignMode::Glocal>();
    }
    if (am == AlignMode::Global) return mk.template operator()<GapModel::Affine, AlignMode::Global>();
    if (am == AlignMode::Local)  return mk.template operator()<GapModel::Affine, AlignMode::Local>();
    return mk.template operator()<GapModel::Affine, AlignMode::Glocal>();
}

template <class T>
KBestT<T>::KBestT(std::string_view a, std::string_view b, const AlignParams& params, GapModel gm,
                  AlignMode am, int free_ends, int kernel, std::vector<uint16_t> track,
                  std::vector<uint16_t> gap_track, int band) {
    if (band != 0)
        throw std::invalid_argument("nwgrad: the k-best alignments run the full DP only (band=0); "
                                    "a guide band is not supported");
    auto p = std::make_shared<KBestProblem<T>>(params);
    const Alphabet& alpha = params.matrix.alphabet();
    p->a = alpha.encode(a);
    p->b = alpha.encode(b);
    p->track = std::move(track);
    p->gap_track = std::move(gap_track);
    p->gm = gm; p->am = am; p->sg = free_ends;
    p->grad = nw_kbest_make<KBestGrad, T, KBestGradBase<T>>(gm, am, std::as_const(*p));
    run_ = nw_kbest_make<KBestRun, T, KBestRunBase<T>>(gm, am, p, kernel);
    prob_ = std::move(p);
}
template <class T> KBestT<T>::KBestT(KBestT&&) noexcept = default;
template <class T> KBestT<T>& KBestT<T>::operator=(KBestT&&) noexcept = default;
template <class T> KBestT<T>::~KBestT() = default;

template <class T>
std::optional<KBestAlignmentT<T>> KBestT<T>::next() {
    if (done_ || !run_) return std::nullopt;
    KBestAlignmentT<T> out;
    if (!run_->next(out, yielded_ + 1)) {
        close();   // nothing more to yield: free the tables now
        return std::nullopt;
    }
    ++yielded_;
    out.prob_ = prob_;
    return out;
}
template <class T>
void KBestT<T>::close() noexcept {
    done_ = true;
    run_.reset();
}
template <class T>
std::pair<size_t, size_t> KBestT<T>::bookkeeping() const noexcept {
    return run_ ? run_->bookkeeping() : std::pair<size_t, size_t>{0, 0};
}

template <class T>
std::pair<std::string, std::string> KBestAlignmentT<T>::aligned() const {
    const std::string& sym = prob_->params.matrix.alphabet().symbols();
    std::string sa, sb;
    sa.reserve(moves_.size()); sb.reserve(moves_.size());
    size_t i = static_cast<size_t>(i0_), j = static_cast<size_t>(j0_);
    for (uint8_t k : moves_) {
        sa.push_back(k == 2 ? '-' : sym[prob_->a[i++]]);
        sb.push_back(k == 1 ? '-' : sym[prob_->b[j++]]);
    }
    return {std::move(sa), std::move(sb)};
}
template <class T>
std::pair<std::vector<int64_t>, std::vector<int64_t>> KBestAlignmentT<T>::coordinates() const {
    int64_t x = i0_, y = j0_;
    std::vector<int64_t> ci{x}, cj{y};
    for (size_t k = 0; k < moves_.size();) {
        size_t e = k;
        while (e < moves_.size() && moves_[e] == moves_[k]) ++e;
        const int64_t len = static_cast<int64_t>(e - k);
        if (moves_[k] != 2) x += len;
        if (moves_[k] != 1) y += len;
        if (e < moves_.size()) { ci.push_back(x); cj.push_back(y); }
        k = e;
    }
    ci.push_back(x); cj.push_back(y);
    return {std::move(ci), std::move(cj)};
}
template <class T>
bool KBestAlignmentT<T>::grad_ready() const {
    std::lock_guard<std::mutex> lk(prob_->mu);
    return static_cast<bool>(grad_);
}
template <class T>
AlignParams KBestAlignmentT<T>::grad() const {
    std::lock_guard<std::mutex> lk(prob_->mu);
    if (!grad_) {
        AlignParams g = AlignParams::zeros_like(prob_->params);
        prob_->grad->hard_grad(i0_, j0_, moves_, g);
        grad_ = std::make_shared<const AlignParams>(std::move(g));
    }
    return *grad_;
}
