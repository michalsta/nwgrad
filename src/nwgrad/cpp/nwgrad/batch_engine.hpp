#pragma once

// ── BatchEngine<T, GapModel, AlignMode> ─────────────────────────────────────
//
// A batch of sequence pairs of ONE problem type, with every pair's state held in flat
// arrays the batch owns.  The engine underneath SeqPairBatch, SeqPair and the streaming
// align(); see SeqPairBatchT (seq_pair_batch.hpp) for the runtime-typed façade.
//
// Why flat arrays.  A batch used to hold one SeqPair object per pair, and each object
// held two complete Aligners (Full and GuideBanded, 1776 B each): 3768 B inline and
// ~4.1 KB resident per pair, ~10 GB for 2.5 M miRNA x site pairs — of which a pair needs
// ~350 B (its codes, score, guide, gradient and flags).  Batch-wide walks (set_params,
// scores, weighted_grad) were one cache miss per pair, chasing pointers to scattered
// heap objects.  Here a pair is an index: its codes live in one array, its guide in
// another, its gradient in a third, and the Aligners exist once per WORKER thread,
// reused across pairs (set_problem() resets every per-problem field; the old
// BatchAligner already ran one Aligner per thread this way).
//
// Why one problem type.  The type is a template, so no per-pair std::variant and no
// per-pair branch on gap model or mode — and a worker's DpBuffer only ever serves one
// Aligner type.  (Mixing linear and affine pairs on one buffer is what exposed the
// DX/DY overrun fixed in e2cac6b; that fix stays, since `auto` still picks different
// fills per pair within a type.)
//
// Every per-pair operation below is a port of the SeqPair method of the same name, in
// the same order of Aligner calls: the per-pair results are bit-identical to the old
// classes; tests/cpp/test_batch_engine.cpp checks them against raw Aligners.
//
// The pairs are given once, at construction, under one AlignParams and one Viterbi
// backend; set_params() replaces the params for every pair.  Params are owned copies,
// so callers can update or release their originals without changing cached results.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <cstdlib>
#include <limits>
#include <new>
#include <type_traits>
#include <memory>
#include <mutex>
#include <span>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "align_params.hpp"
#include "aligner.hpp"
#include "batch_result.hpp"
#include "grad_mode.hpp"
#include "parallel.hpp"
#include "simd_levels.hpp"

// Every setting of a batch, its default and its validation, in one place. The engine
// owns the only copy. The setters here validate and normalize;
// BatchEngine's setters add what the engine must do on a change (soft_temperature
// invalidates soft results, n_threads resolves 0).
struct BatchSettings {
    int  n_threads = 0;                                  // 0: physical cores (resolved)
    TracebackMode traceback = TracebackMode::Default;    // fixed at construction
    int  hb_cutoff = 512;                                // Hirschberg base-case rows
    bool rowwise_full = false;                           // fill "rowwise" (own fills)
    bool inter_fill = true;                              // fill "interpair"
    SoftImpl soft_impl = SoftImpl::Scaled;
    double soft_temperature = 1.0;
    bool soft_guide_lazy = false, soft_guide_posterior = false;   // at most one set
    bool soft_f32 = true;                                // float32 batch: its soft pass in float32
    // Scheduling (own fills): see BatchEngine::run_sorted_phase_ / banded_grad_lpt_.
    bool   sorted_schedule = false;
    double reserve_frac = 0.0;
    double long_cost_ratio = 1.0;
    double weight_lo = 500.0;
    double weight_hi = 1700.0;
    bool   profile = false;
    // How a tracked batch stores its hard gradients: false, each pair's path (2 bits a
    // move, replayed on demand); true, its sparse field counts (faster to sum, ~10x the
    // memory).  See BatchEngine, "Tracked hard gradients".
    bool   track_counts = false;
    // AlignMode::Glocal: the semi-global free ends (kSgFree*, simd_levels.hpp); kSgGlocal is
    // "glocal".  The inter-pair fills are wired for kSgGlocal only: other ends run each
    // pair's own fill (inter_fill_()).
    int    free_ends = kSgGlocal;

    void set_hb_cutoff(int rows) {
        if (rows < 1) throw std::invalid_argument("nwgrad: hb_cutoff must be >= 1");
        hb_cutoff = rows;
    }
    void set_soft_temperature(double t) {
        if (!(t > 0.0 && t <= std::numeric_limits<double>::max()))
            throw std::invalid_argument("nwgrad: soft temperature must be finite and > 0, got " +
                                        std::to_string(t));
        soft_temperature = t;
    }
    void set_soft_guide(bool lazy, bool posterior) noexcept {
        soft_guide_lazy = lazy && !posterior;
        soft_guide_posterior = posterior;
    }
    void set_fill(bool rowwise, bool inter) noexcept { rowwise_full = rowwise; inter_fill = inter; }
    void set_n_threads(int n) {
        if (n < 0)
            throw std::invalid_argument("nwgrad: n_threads must be >= 0 (0: the default thread count), got " +
                                        std::to_string(n));
        n_threads = n > 0 ? n : default_thread_count();
    }
};

// The inter-pair groups of `keys` (sorted by len B, then len A, then index): tiles of up
// to `tile` groups within the ragged len-B window of the tile's shortest, each tile
// stable-sorted by (len A, len B) and cut every W; emit(s, e, filled) per group, a range
// of the reordered keys.  tile = 1 is the grouping before 2026-11-10 exactly.  A tile
// that the ragged window ends on a partial group too empty to share gives that tail back
// to the next tile.  Both planners (ensure_plan_, stream_inter_) cut through this one
// function: the soft results' last bits follow the group, and the batch and the stream
// must keep agreeing (test_batch_constructor, test_tracks_batch).
template<class Key, class LenA, class LenB, class Emit>
void inter_cut_groups(std::vector<Key>& keys, size_t W, size_t tile, LenA la, LenB lb, Emit emit) {
    const size_t tmax = tile > SIZE_MAX / W ? SIZE_MAX : tile * W;
    for (size_t s = 0; s < keys.size();) {
        size_t t = s + 1;
        while (t < keys.size() && t - s < tmax && lb(keys[t]) * 4 <= lb(keys[s]) * 5 + 16) ++t;   // ragged_ok
        if (tile > 1 && t < keys.size() && t - s > W && !inter_group_filled((t - s) % W, W))
            t = s + (t - s) / W * W;
        if (tile > 1)
            std::stable_sort(keys.begin() + s, keys.begin() + t, [&](const Key& x, const Key& y) {
                return la(x) != la(y) ? la(x) < la(y) : lb(x) < lb(y);
            });
        for (size_t g = s; g < t; g += W) {
            const size_t e = std::min(t, g + W);
            emit(g, e, inter_group_filled(e - g, W));
        }
        s = t;
    }
}

// The batch plan's key: one pair by its lengths (ensure_plan_).
// A batch-wide array the constructor must not touch.  std::vector writes every element it
// creates, on the constructing thread: per 100k miRNA pairs that was 17 MB of fresh pages
// faulted in one by one before any work started -- the code arrays (which the parallel
// encoder then overwrites), the guides (which a score-only batch never reads) and the
// gradients (which the first call's workers write).  Construction 10.6 -> 7.6 ms for a
// score-only batch, 15.5 -> 7.7 for hard gradients (nighthaven, one thread, 2026-12-31;
// AGENTS.md, "The first call").  uninit(): malloc, the contents unspecified
// until written.  zeroed(): calloc, which hands out fresh pages untouched (they read as
// zero and are faulted by whoever first writes them).  Trivial T only.
template <class T>
class LazyBuf {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    T* p_ = nullptr;
    size_t n_ = 0;
    void take_(void* q, size_t n) {
        if (!q) throw std::bad_alloc();
        std::free(p_);
        p_ = static_cast<T*>(q); n_ = n;
    }
public:
    LazyBuf() = default;
    LazyBuf(const LazyBuf&) = delete;
    LazyBuf& operator=(const LazyBuf&) = delete;
    LazyBuf(LazyBuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    LazyBuf& operator=(LazyBuf&& o) noexcept {
        if (this != &o) { std::free(p_); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    ~LazyBuf() { std::free(p_); }
    void uninit(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
        take_(std::malloc(std::max<size_t>(n, 1) * sizeof(T)), n);
    }
    void zeroed(size_t n) { take_(std::calloc(std::max<size_t>(n, 1), sizeof(T)), n); }
    T* data() noexcept { return p_; }
    const T* data() const noexcept { return p_; }
    size_t size() const noexcept { return n_; }
};
struct InterKey { size_t len_b, len_a, i; };
// Sort plan keys by (len B, len A, index): what std::sort with that comparison gives (the
// order is total, the indices distinct).  Keys arrive in index order in every plan, so two
// stable counting passes do it, by len A and then by len B.  std::sort was a sixth of a
// stored batch's first score-only call on short pairs (perf, nighthaven, 2026-12-31): 100k
// miRNA pairs, construction + first call, 27.0 -> 22.2 ms at one thread and 20.8 -> 15.3
// at six (the plan is built on one).  Keys out of index order (the int8 plan's) take a
// third pass, by index, first.  Few keys over a wide range of lengths or indices: std::sort.
// Out of line and not a template, as inter_plan_cut (below) is, and for its reason.
[[gnu::noinline]] inline void inter_sort_keys(std::vector<InterKey>& keys) {
    const size_t n = keys.size();
    size_t ma = 0, mb = 0, mi = 0;
    bool ordered = true;
    for (size_t k = 0; k < n; ++k) {
        ma = std::max(ma, keys[k].len_a); mb = std::max(mb, keys[k].len_b); mi = std::max(mi, keys[k].i);
        if (k && keys[k].i <= keys[k - 1].i) ordered = false;
    }
    if (n < 64 || ma >= 4 * n || mb >= 4 * n || (!ordered && mi >= 8 * n)) {
        std::sort(keys.begin(), keys.end(), [](const InterKey& x, const InterKey& y) {
            if (x.len_b != y.len_b) return x.len_b < y.len_b;
            if (x.len_a != y.len_a) return x.len_a < y.len_a;
            return x.i < y.i;
        });
        return;
    }
    std::vector<InterKey> tmp(n);
    std::vector<size_t> cnt;
    auto pass = [&](const std::vector<InterKey>& from, std::vector<InterKey>& to, size_t InterKey::*f, size_t mx) {
        cnt.assign(mx + 2, 0);
        for (const InterKey& k : from) ++cnt[k.*f + 1];
        for (size_t v = 1; v <= mx; ++v) cnt[v] += cnt[v - 1];
        for (const InterKey& k : from) to[cnt[k.*f]++] = k;
    };
    if (!ordered) {   // (the int8 plan's keys come in the base plan's group order)
        pass(keys, tmp, &InterKey::i, mi);
        keys.swap(tmp);
    }
    pass(keys, tmp, &InterKey::len_a, ma);
    pass(tmp, keys, &InterKey::len_b, mb);
}
// The score-only gate of one plan pass (inter_score_ok at the pass's type; ok = nullptr:
// no gate, the pass's score kernel does not run).
struct InterScoreGate {
    bool (*ok)(size_t, int, int, bool, ScoreGateMode, bool, int) noexcept;
    size_t nalpha; bool affine; ScoreGateMode mode; bool single; int level;
    bool int8;   // an integer pass: a pair of both lengths <= 127 may join an int8 group
    size_t cut_cells;   // inter_plan_cut cuts a refused group of more cells than this (SIZE_MAX: none)
    size_t big_cells = SIZE_MAX;   // ... and a PASSING group of more cells than this: one thread's share
                        // of the batch.  SIZE_MAX (never) while the pass's score gate is overridden:
                        // the override then decides alone, as the sweeps' shared arm and the plan
                        // tests expect.
    // A refused group is cut whatever its share: the pass has under two groups a thread
    // (BatchEngine::ensure_plan_; inter_few_groups, simd_levels.hpp).  Whole, such a group
    // is one task running its pairs' own fills in a row: 64 DNA L200 pairs, score only, at
    // 6 threads were 4 tasks, 95 us against 65 with a task a pair (nighthaven, 2026-12-31).
    bool few = false;
};
// The groups of one pass (T's, or the narrow NI's): tiles (inter_group_tiles), and for
// score only the score gate's old routing kept (gate: the pass's inter_score_ok, or none
// where its score kernel does not run).
// Score only (rows): score_only_ sends a group past inter_score_ok's cell cap to its
// pairs' own fills, a cap tuned on the old groups.  Tighter groups pass it more often:
// protein float32 Local score-only (U[50,300] lengths) moved 13 % -> 29 % of the
// cells onto the shared gather kernel on AVX2 and lost there (nighthaven, 2026-11-13:
// 1.038x time, 1.11x instructions at 1 thread; 1.029x / 1.08x at 6).  So the pairs
// whose OLD group fails the cap keep that group (score_only_ runs their own fills, as
// before), and only the pairs it shared are regrouped: none moves from its own fill
// to the shared one.  (The other way, a regrouped tile's tail too short for
// inter_group_filled runs its own fills, as in every regrouped plan: 2 of 400 pairs
// at 8 lanes in test_score_only_plan_keeps_the_gated_groups; nighthaven 2026-11-14,
// mixprot float32 score-only 0.92-0.95x of main's time with the fix.)
// Out of line and not a template on purpose, for both planners (ensure_plan_ and
// stream_inter_): as lambdas they instantiated inter_cut_groups (and its stable_sort) in
// every BatchEngine of the bindings TU, which sits at gcc's --param inline-unit-growth;
// the extra code moved where the inliner gave up -- Aligner::rat() went out of line in
// the narrowed int32 linear Local traceback (walk_linear_impl in run_narrow_group_):
// +3 % instructions per call on miRNA 22x50 at sse4, +1-1.5 % on DNA L100 (2026-11-17;
// nighthaven +1.5-3.6 % time).  With one copy here, run_narrow_group_ for int32 linear
// Local is instruction-identical to main's again.  `left` takes the pairs the pass
// leaves to their own fills (or, for the narrow pass, to T's plan).
// A group past the cap whose every pair is past it alone too is cut: its pairs go to
// `gated`, the pass's own fills, each a task of its own.  score_only_ ran such a group's
// own fills one after another in its one task, so a few long pairs kept a few threads
// busy (nighthaven AVX2, protein L2000 float32 Global, 24 pairs at 12 threads: 3 groups,
// 3 busy cores, 1.62x 0.7.0's time; 8 pairs at 4 threads 1.92x; 33 protein L3000 pairs
// int32 Local at 6 threads: 5 tasks, 3.3x of one thread's speed where a task a pair
// reaches 5.1x, 2026-12-16).  The fill is the same own fill (bit-identical scores).  A group with a pair under the cap stays whole (alone it would share the
// kernel), and so does an integer group with a pair the int8 tier may take: ensure_plan8_
// moves whole groups, so a split would change its routes.
// Only a group of more than half a thread's share of the batch's cells is cut
// (gate.cut_cells: (len A + 1)(len B + 1) summed over every pair of the batch, over
// 2 n_threads; never at one thread).  The workers take tasks dynamically, so the call takes at most the share plus
// its largest task: a task under half the share stretches it by under half, and those are
// left whole.  At most 2 n_threads groups qualify, so the cut adds at most 2 W n_threads
// tasks, whatever the batch's size.  Cutting every refused group cost NEON (whose caps
// refuse short pairs too: double score_affine 0) one task per pair on many short pairs
// (spot, Fedora, 2026-12-03, 8 threads: miRNA 22x50 double Local 1.05x main's time, 400
// protein pairs of 300-1000 float32 Global 1.04-1.05x; 1 thread 1.006-1.01x).
// and wloczykij at 32 threads (272 727 miRNA pairs float64: 0.62-0.77 of 0.8.0,
// 2026-12-17).  Pairs of 2^18 cells and more are cut whatever the share (below).
// How many threads' shares of the batch a passing group must exceed to be cut
// (NWGRAD_BIG_CUT_SHARES, read once; 0: never).
inline double inter_big_cut_shares() noexcept {
    static const double v = [] {
        const char* e = std::getenv("NWGRAD_BIG_CUT_SHARES");
        return e ? std::atof(e) : 1.0;
    }();
    return v;
}
[[gnu::noinline]] inline void inter_plan_cut(std::vector<InterKey>& keys, size_t W, const InterScoreGate& gate,
                                             std::vector<size_t>& elig, std::vector<std::pair<size_t, size_t>>& groups,
                                             std::vector<size_t>& left, std::vector<size_t>& gated) {
    auto la = [](const InterKey& k) { return k.len_a; };
    auto lb = [](const InterKey& k) { return k.len_b; };
    // Whether a refused group is cut into one task a pair (the rule above).
    auto cut = [&](const std::vector<InterKey>& v, size_t g, size_t e) {
        if (e - g < 2) return false;
        size_t cells = 0;
        for (size_t k = g; k < e; ++k) cells += (v[k].len_a + 1) * (v[k].len_b + 1);
        if (cells <= gate.cut_cells) return false;
        for (size_t k = g; k < e; ++k)
            if ((gate.int8 && std::max(v[k].len_a, v[k].len_b) <= 127) ||
                gate.ok(gate.nalpha, static_cast<int>(v[k].len_a), static_cast<int>(v[k].len_b), gate.affine,
                        gate.mode, gate.single, gate.level))
                return false;
        return true;
    };
    // A group that PASSES the gate but holds more cells than one thread's share of the batch
    // (gate.big_cells) is cut too: a group is one task, and a call lasts at least as long as
    // its longest task.  The threshold swept (nighthaven AVX2, tools/bench_group_cut.py: 64
    // cells a type of batch shape x size 16..640 pairs x L300-800, int16 and float32, best of
    // two rounds; speed / best arm, geomean and worst, 6 threads): never 0.86, 0.35; one
    // share 0.98, 0.87 (0.81 float32); 1.5 shares 0.98, 0.76; two 0.96, 0.58; three 0.92,
    // 0.47.  Against the build before: one share 1.20 (int16) / 1.26 (float32), worst 0.87.
    // A share counted in physical cores (12 threads on 6 cores: six groups left whole) was
    // tried: 0.98 of this at 12 threads, worst 0.72 (the mixed batch), though uniform L300
    // batches of six groups gained 1.25.  Its pairs' own fills cost ~1.4x the group's lanes (int16 affine,
    // AVX2: 11000 against 15000 Mcell/s) but spread over the threads.  Until 2026-12-27 a
    // rule about tracebacks (BatchEngine::inter_eligible_) did this by accident for int16
    // Global pairs of 513 rows and more; without either, a mixed batch (half miRNA, half
    // DNA of 300-835 residues, 320 pairs, 6 threads) ran at 0.63 of that.
    auto big = [&](const std::vector<InterKey>& v, size_t g, size_t e) {
        if (gate.big_cells == SIZE_MAX || e - g < 2) return false;
        size_t cells = 0;
        for (size_t k = g; k < e; ++k) {
            if (gate.int8 && std::max(v[k].len_a, v[k].len_b) <= 127) return false;   // (ensure_plan8_ moves whole groups)
            cells += (v[k].len_a + 1) * (v[k].len_b + 1);
        }
        const double shares = inter_big_cut_shares();
        return shares > 0.0 && static_cast<double>(cells) > shares * static_cast<double>(gate.big_cells);
    };
    const size_t tile = inter_group_tiles(keys.size(), W);
    elig.reserve(elig.size() + keys.size());
    if (gate.ok) {
        // The OLD groups (tile = 1) against the score gate.  One that fails it runs its
        // pairs' own fills: as the group it was (one task, as before), or -- where the rule
        // above cuts it, and for every long pair -- pair by pair through `gated`, each pair a
        // task of its own.  The
        // ones that pass are regrouped in tiles, or (tile = 1) are the groups as they stand.
        std::vector<InterKey> old = keys, keep;
        keep.reserve(keys.size());
        inter_cut_groups(old, W, 1, la, lb, [&](size_t g, size_t e, bool filled) {
            if (!filled) { for (size_t k = g; k < e; ++k) left.push_back(old[k].i); return; }
            size_t M = 0, n = 0;
            for (size_t k = g; k < e; ++k) { M = std::max(M, old[k].len_a); n = std::max(n, old[k].len_b); }
            if (!gate.ok(gate.nalpha, static_cast<int>(M), static_cast<int>(n), gate.affine, gate.mode,
                         gate.single, gate.level)) {
                // ... or, whatever its share, from 2^18 cells a pair: there a task a pair is the
                // faster schedule even with many groups (nighthaven AVX2, 300 pairs of L1000 at
                // 6 threads, score only, 9 reps twice, groups kept / a task a pair: 0.86-0.93,
                // DNA and protein, Local and Global, int32 and float32; 2026-12-19).
                if (M * n >= (size_t(1) << 18) || gate.few || cut(old, g, e)) {
                    for (size_t k = g; k < e; ++k) gated.push_back(old[k].i);
                    return;
                }
                groups.emplace_back(elig.size(), elig.size() + (e - g));
                for (size_t k = g; k < e; ++k) elig.push_back(old[k].i);
                return;
            }
            if (big(old, g, e)) {
                for (size_t k = g; k < e; ++k) gated.push_back(old[k].i);
                return;
            }
            if (tile > 1) { keep.insert(keep.end(), old.begin() + g, old.begin() + e); return; }
            groups.emplace_back(elig.size(), elig.size() + (e - g));
            for (size_t k = g; k < e; ++k) elig.push_back(old[k].i);
        });
        if (tile <= 1) return;
        keys.swap(keep);   // still in (len B, len A, index) order
    }
    // Groups: tiles of up to `tile` groups (inter_cut_groups; inter_group_tiles,
    // simd_levels.hpp; tile = 1: len B runs of the sorted keys, cut every W and wherever
    // len B outgrows the group's shortest); a group of mostly padding lanes runs its
    // pairs' own fills (inter_group_filled) -- `left` takes them.
    inter_cut_groups(keys, W, tile, la, lb, [&](size_t g, size_t e, bool filled) {
        if (filled) groups.emplace_back(elig.size(), elig.size() + (e - g));
        for (size_t k = g; k < e; ++k) (filled ? elig : left).push_back(keys[k].i);
    });
}

// The int8 groups of one origin (BatchEngine::ensure_plan8_): `keys` sorted, then len B
// runs cut every W8 and where BatchEngine::ragged_ok() fails.  WN > 0: the keys are pairs
// of the rows plan's narrow groups (int32 / int64; their groups fall back to the narrow
// type), and a run too empty for an int8 group goes back to narrow groups of WN where it
// fills one; else (or WN = 0) to `other`, its pairs' own fills.  Out of line and not a
// template for the reason given at inter_plan_cut: with this cut as a lambda (two inlined
// std::sort per BatchEngine instance) gcc took Aligner::rat() out of line in the narrowed
// int32 linear Local traceback (run_narrow_group_): nighthaven AVX2 int32 linear Local
// path +3.9-4.5 % instructions on DNA L100 / miRNA (2026-11-19).
[[gnu::noinline]] inline void inter8_plan_cut(std::vector<InterKey>& keys, size_t W8, size_t WN,
                                              std::vector<size_t>& elig8, std::vector<std::pair<size_t, size_t>>& groups8,
                                              std::vector<size_t>& nelig,
                                              std::vector<std::pair<size_t, size_t>>& ngroups, std::vector<size_t>& other) {
    inter_sort_keys(keys);
    for (size_t s0 = 0; s0 < keys.size();) {
        size_t e = s0 + 1;
        while (e < keys.size() && e - s0 < W8 && keys[e].len_b * 4 <= keys[s0].len_b * 5 + 16) ++e;   // BatchEngine::ragged_ok
        if (inter_group_filled(e - s0, W8)) {
            groups8.emplace_back(elig8.size(), elig8.size() + (e - s0));
            for (size_t k = s0; k < e; ++k) elig8.push_back(keys[k].i);
        } else {
            for (size_t k = s0; k < e;) {
                const size_t ke = WN > 0 ? std::min(e, k + WN) : e;
                if (WN > 0 && inter_group_filled(ke - k, WN)) {
                    ngroups.emplace_back(nelig.size(), nelig.size() + (ke - k));
                    for (size_t q = k; q < ke; ++q) nelig.push_back(keys[q].i);
                } else {
                    for (size_t q = k; q < ke; ++q) other.push_back(keys[q].i);
                }
                k = ke;
            }
        }
        s0 = e;
    }
}

template<class T, GapModel GM, AlignMode AM>
class BatchEngine {
public:
    using DpBuffer = DpBufferT<T>;
    using FullAl   = Aligner<GM, AM, AlignBand::Full, T>;
    using BandAl   = Aligner<GM, AM, AlignBand::GuideBanded, T>;
    static constexpr GapModel  gap_model  = GM;
    static constexpr AlignMode align_mode = AM;

    // ── Construction ─────────────────────────────────────────────────────────

    // No pairs: an engine for streaming align_stream() only.
    BatchEngine(BatchSettings s, GradMode gd) : s_(std::move(s)), grad_mode_(gd) {
        if constexpr (nw_is_int<T>)
            if (gd == GradMode::Soft)
                throw std::invalid_argument(
                    std::string("nwgrad: grad_mode \"soft\" (forward-backward) needs a floating-point "
                                "scalar type; this batch's is ") + nw_type_name<T>());
        s_.set_n_threads(s_.n_threads);
        FullAl probe;   // what "auto" resolves to for this problem type
        probe.set_traceback(s_.traceback);
        tb_resolved_ = probe.traceback();
    }
    BatchEngine(int n_threads, GradMode gd, TracebackMode tb = TracebackMode::Default)
        : BatchEngine(BatchSettings{n_threads, tb}, gd) {}

    // The N pairs (seqs_a[i], seqs_b[i]) under a copy of `params` (the batch owns its
    // params: a later in-place change to the caller's object does not reach it —
    // set_params() does) and Viterbi backend `kernel`.  Sequences are validated and
    // encoded here, in parallel, straight into the batch's arrays; an out-of-alphabet
    // character throws, naming it and its position.
    //
    // Tracks (see aligner.hpp, "Tracks"): `tracks` — one per pair, each the parameter set
    // of every residue of A — and `gap_tracks` — one per pair, the set of every DP row
    // 0..m for gaps in A — are optional (null: all pairs default; an EMPTY entry: that
    // pair defaults).  Defaults are as Aligner::set_problem's.  The batch is TRACKED when
    // its params have more than one set or any track is given; every pair then carries
    // both tracks (zeros / derived where not given), and set_params() must keep K.  A
    // tracked batch stores a hard gradient as the pair's PATH (2 bits per step) or, with
    // track_counts, its sparse field counts — not as K dense sets — and sums it on demand.
    BatchEngine(BatchSettings s, GradMode gd, const std::vector<std::string_view>& seqs_a,
                const std::vector<std::string_view>& seqs_b, const AlignParams& params,
                int kernel = kBackendAuto, const PairTracks& tracks = {},
                const PairTracks& gap_tracks = {})
        : BatchEngine(std::move(s), gd) {
        if (seqs_a.size() != seqs_b.size())
            throw std::invalid_argument(
                "nwgrad: seqs_a and seqs_b need equal length (got " +
                std::to_string(seqs_a.size()) + " and " + std::to_string(seqs_b.size()) + ")");
        const size_t N = seqs_a.size();
        if (tracks && tracks.size() != N)
            throw std::invalid_argument("nwgrad: tracks needs one entry per pair (got " +
                                        std::to_string(tracks.size()) + " for " + std::to_string(N) + " pairs)");
        if (gap_tracks && gap_tracks.size() != N)
            throw std::invalid_argument("nwgrad: gap_tracks needs one entry per pair (got " +
                                        std::to_string(gap_tracks.size()) + " for " + std::to_string(N) + " pairs)");
        if (N == 0) return;
        if (N > std::numeric_limits<uint32_t>::max())
            throw std::length_error("nwgrad: batch too large");
        const int K = params.num_sets();
        check_tracks_(tracks, [&](size_t k) { return seqs_a[k].size(); }, K, "track");
        check_tracks_(gap_tracks, [&](size_t k) { return seqs_a[k].size() + 1; }, K, "gap_track");

        const Alphabet& alpha = params.matrix.alphabet();
        // Offsets first (serial: a prefix sum), then encode in parallel into place.
        oa_.reserve(N + 1); ob_.reserve(N + 1);
        for (size_t i = 0; i < N; ++i) {
            oa_.push_back(oa_.back() + seqs_a[i].size());
            ob_.push_back(ob_.back() + seqs_b[i].size());
        }
        ca_.uninit(oa_.back());   // written by the encoder below, on its threads
        cb_.uninit(ob_.back());
        // Threads by the bytes to encode: call_threads_() sizes by the batch's cells through
        // size(), which is still 0 here (score_ is sized below), so this loop ran on ONE
        // thread from the day calls were sized (nighthaven, 100k miRNA pairs: construction
        // 4.9 ms at 1, 6 and 12 threads alike).
        parallel_for_(N, [&](size_t k) {
            alpha.encode_into(seqs_a[k], ca_.data() + oa_[k]);
            alpha.encode_into(seqs_b[k], cb_.data() + ob_[k]);
        }, bytes_threads_(oa_.back() + ob_.back()));
        alpha_ = &alpha;
        nn_ = static_cast<size_t>(alpha.size()) * static_cast<size_t>(alpha.size());
        nsets_ = K;
        tracked_ = K > 1 || tracks || gap_tracks;
        params_ = own_params_(params);
        kernel_ = kernel;
        score_.assign(N, 0.0);
        flags_.assign(N, 0);
        guide_.zeroed(oa_.back() + N);   // pair i: m+1 entries at oa_[i] + i
        if (tracked_) {
            tk_.assign(oa_.back(), 0);         // pair i: m entries at oa_[i]
            gk_.assign(oa_.back() + N, 0);     // pair i: m+1 entries at oa_[i] + i
            parallel_for_(N, [&](size_t i) {
                const size_t m = len_a(i);
                uint16_t* t = tk_.data() + oa_[i];
                uint16_t* g = gk_.data() + oa_[i] + i;
                const auto tr = tracks ? tracks[i] : std::span<const uint16_t>();
                const auto gt = gap_tracks ? gap_tracks[i] : std::span<const uint16_t>();
                if (!tr.empty()) std::copy(tr.begin(), tr.end(), t);
                if (!gt.empty()) {
                    std::copy(gt.begin(), gt.end(), g);
                } else {
                    g[0] = m ? t[0] : 0;
                    for (size_t r = 1; r <= m; ++r) g[r] = t[r - 1];
                }
            });
            size_grad_store_();
        } else if (grad_mode_ != GradMode::None) {
            grad_.zeroed(N * gstride());
        }
    }

    BatchEngine(const BatchEngine&)            = delete;
    BatchEngine& operator=(const BatchEngine&) = delete;
    BatchEngine(BatchEngine&&)                 = default;
    BatchEngine& operator=(BatchEngine&&)      = default;

    // ── Settings ─────────────────────────────────────────────────────────────
    // Read through settings(); change through the setters below.  The ones that change a
    // result invalidate what they change; the rest are speed knobs (bit-identical
    // results).  hb_cutoff applies to every pair from the next alignment on.

    const BatchSettings& settings() const noexcept { return s_; }
    GradMode grad_mode() const noexcept { return grad_mode_; }
    int n_threads() const noexcept { return s_.n_threads; }
    // The traceback as constructed ("auto" stays Default) and as this type resolves it.
    TracebackMode traceback() const noexcept { return s_.traceback; }
    TracebackMode traceback_resolved() const noexcept { return tb_resolved_; }
    // The traceback a pair's OWN fill takes: `auto`'s Grid refuses tracked pairs
    // (Aligner::grid_ok_), which run FullAl::grid_fallback_tb() instead — hirschberg_pmax
    // at float32, which splits past hb_cutoff.  The planners ask hb_splits with this, so
    // such a pair stays off the shared fills under every fill (fuzz_fill seeds 125, 178,
    // 234: tracked Global float32, A > 512, scores 1-2 ulps apart between the fills).
    TracebackMode own_tb_(bool tracked) const noexcept {
        if (tracked && s_.traceback == TracebackMode::Default && tb_resolved_ == TracebackMode::Grid)
            return FullAl::grid_fallback_tb();
        return tb_resolved_;
    }

    void set_n_threads(int n) { s_.set_n_threads(n); }
    // The semi-global free ends (Glocal batches; any other mode accepts kSgGlocal only, a
    // no-op).  Changes what every pair computes: drops scores, gradients, paths and guides.
    void set_free_ends(int f) {
        FullAl::check_free_ends(f);   // validates (range, mode)
        if (f == s_.free_ends) return;
        s_.free_ends = f;
        for (auto& fl : flags_) fl = 0;
    }
    int free_ends() const noexcept { return s_.free_ends; }
    // Whether the shared (inter-pair) fills run: fill="interpair" and ends they implement.
    bool inter_fill_() const noexcept {
        return s_.inter_fill && (AM != AlignMode::Glocal || s_.free_ends == kSgGlocal);
    }
    void set_hb_cutoff(int rows) { s_.set_hb_cutoff(rows); }
    void set_fill(bool rowwise, bool inter) noexcept { s_.set_fill(rowwise, inter); }
    // soft_impl changes results within tolerance only and invalidates nothing (as
    // SeqPair::set_soft_impl); a new temperature changes the soft score.
    void set_soft_impl(SoftImpl v) noexcept { s_.soft_impl = v; }
    void set_soft_f32(bool v) noexcept { s_.soft_f32 = v; forget_f32_refusals_(); }
    void set_soft_temperature(double t) {
        s_.set_soft_temperature(t);
        forget_f32_refusals_();
        if (grad_mode_ == GradMode::Soft)
            for (auto& f : flags_) f &= static_cast<uint8_t>(~(kScore | kGrad));
    }
    void set_soft_guide(bool lazy, bool posterior) noexcept { s_.set_soft_guide(lazy, posterior); }
    void set_sorted_schedule(bool v) noexcept { s_.sorted_schedule = v; }
    void set_reserve_frac(double v) noexcept { s_.reserve_frac = v; }
    void set_long_cost_ratio(double v) noexcept { s_.long_cost_ratio = v; }
    void set_weight_lo(double v) noexcept { s_.weight_lo = v; }
    void set_weight_hi(double v) noexcept { s_.weight_hi = v; }
    void set_profile(bool v) noexcept { s_.profile = v; }
    // Paths or counts for a tracked batch's hard gradients: a change drops the stored ones
    // (scores and guides stay; the next score_and_grad / banded_grad stores them anew).
    void set_track_counts(bool v) {
        if (v == s_.track_counts) return;
        s_.track_counts = v;
        if (!tracked_ || grad_mode_ != GradMode::Hard) return;
        for (auto& f : flags_) f &= static_cast<uint8_t>(~kGrad);
        reset_hard_store_();
        size_grad_store_();
    }

    struct PhaseProfile {
        double chunk_s = 0.0, reserve_s = 0.0;
        double chunk_cells = 0.0, reserve_cells = 0.0;
        long long chunk_tasks = 0, reserve_tasks = 0;
        double finish_s = 0.0;
    };
    std::vector<PhaseProfile> profile_out;   // per worker, after a profiled sorted run

    // Whether the batch is tracked, and its parameter set count K (0 when empty).
    bool tracked() const noexcept { return tracked_; }
    int num_sets() const noexcept { return nsets_; }
    // Pair i's track (len_a entries) and gap track (len_a + 1), tracked batches only.
    std::span<const uint16_t> track(size_t i) const noexcept {
        return tracked_ ? std::span<const uint16_t>(tk_.data() + oa_[i], len_a(i)) : std::span<const uint16_t>();
    }
    std::span<const uint16_t> gap_track(size_t i) const noexcept {
        return tracked_ ? std::span<const uint16_t>(gk_.data() + oa_[i] + i, len_a(i) + 1)
                        : std::span<const uint16_t>();
    }

    size_t size() const noexcept { return score_.size(); }
    bool empty() const noexcept { return score_.empty(); }
    const Alphabet& alphabet() const {
        if (!alpha_) throw std::logic_error("nwgrad: empty batch has no alphabet");
        return *alpha_;
    }

    // ── Per-pair accessors ───────────────────────────────────────────────────

    size_t len_a(size_t i) const noexcept { return oa_[i + 1] - oa_[i]; }
    size_t len_b(size_t i) const noexcept { return ob_[i + 1] - ob_[i]; }
    std::span<const uint8_t> codes_a(size_t i) const noexcept { return {ca_.data() + oa_[i], len_a(i)}; }
    std::span<const uint8_t> codes_b(size_t i) const noexcept { return {cb_.data() + ob_[i], len_b(i)}; }
    std::string seq_a(size_t i) const { return decode_(codes_a(i)); }
    std::string seq_b(size_t i) const { return decode_(codes_b(i)); }
    // The batch's params (non-empty batches) and Viterbi backend.
    const AlignParams& params() const noexcept { return params_->p; }
    int kernel() const noexcept { return kernel_; }

    bool path_valid(size_t i)  const noexcept { return flags_[i] & kPath; }
    bool score_valid(size_t i) const noexcept { return flags_[i] & kScore; }
    bool grad_valid(size_t i)  const noexcept { return flags_[i] & kGrad; }
    // A stored alignment path (aligned(), coordinates()) — kept only on request.
    bool path_stored(size_t i) const noexcept { return flags_[i] & kStored; }
    bool guide_pending(size_t i) const noexcept { return flags_[i] & kPending; }
    size_t guides_pending() const noexcept;   // how many (tests; batch_soft_defer.inl)

    double score(size_t i) const {
        if (!score_valid(i))
            throw std::logic_error(
                "nwgrad: score not valid; compute an alignment first");
        return score_[i];
    }
    // Pair i's gradient into `out` (same alphabet; K sets when tracked).
    void grad(size_t i, AlignParams& out) const {
        if (!grad_valid(i))
            throw std::logic_error("nwgrad: gradient not computed; call score_and_grad() or banded_grad() first");
        if (tracked_) {
            std::vector<double> flat(kstride_(), 0.0);
            pair_flat_grad_(i, flat.data());
            flat_to_params_(flat.data(), out);
            return;
        }
        const double* g = grad_.data() + i * gstride();
        std::memcpy(out.matrix.data(), g, nn_ * sizeof(double));
        out.gap_open_a = g[nn_]; out.gap_extend_a = g[nn_ + 1];
        out.gap_open_b = g[nn_ + 2]; out.gap_extend_b = g[nn_ + 3];
    }
    AlignParams grad(size_t i) const { AlignParams g(alphabet(), nsets_); grad(i, g); return g; }

    // The cached guide (column after each row of A), resolving a pending guide (a deferred
    // one with the rest of the batch's: resolve_caller_).
    std::vector<int> guide_j(size_t i) {
        if (!path_valid(i))
            throw std::logic_error("nwgrad: alignment not computed; call align() first");
#ifndef NWGRAD_SOFT_DEFER_EXTERN   // (the extension: soft_guide_j, see the end of the class)
        if (grad_mode_ == GradMode::Soft) soft_note_reads_(1);
        if (guide_pending(i)) resolve_caller_(i);
#endif
        if (guide_pending(i)) resolve_guide_(i, solo_work_());
        const int* g = guide_ptr_(i);
        return {g, g + len_a(i) + 1};
    }

    // The cached guide as stored: no lazy resolution (for grouping, and for tests).
    std::vector<int> guide_raw(size_t i) const {
        const int* g = guide_ptr_(i);
        return {g, g + len_a(i) + 1};
    }

    // The stored alignment as gapped strings, and as Biopython-style coordinates (see
    // SeqPair::coordinates for the format).
    std::pair<std::string, std::string> aligned(size_t i) const {
        check_stored_(i);
        const auto& ops = path_[i];
        auto [i0, j0] = path_start_(i);
        size_t cols = 0;
        for (uint32_t op : ops) cols += op & 0x3fffffffu;
        // Sized once and written by index, a run at a time: push_back per column reloaded
        // the strings' data pointers after every store (char stores alias anything).
        std::string a(cols, '-'), b(cols, '-');
        const auto ca = codes_a(i), cb = codes_b(i);
        const std::string& sym = alpha_->symbols();
        char* pa = a.data();
        char* pb = b.data();
        size_t ia = static_cast<size_t>(i0), jb = static_cast<size_t>(j0), c = 0;
        for (uint32_t op : ops) {
            const uint32_t t = op >> 30, len = op & 0x3fffffffu;
            if (t != 2) for (uint32_t k = 0; k < len; ++k) pa[c + k] = sym[ca[ia++]];
            if (t != 1) for (uint32_t k = 0; k < len; ++k) pb[c + k] = sym[cb[jb++]];
            c += len;
        }
        return {std::move(a), std::move(b)};
    }
    std::pair<std::vector<int64_t>, std::vector<int64_t>> coordinates(size_t i) const {
        check_stored_(i);
        auto [i0, j0] = path_start_(i);
        int64_t x = i0, y = j0;
        std::vector<int64_t> ci{x}, cj{y};
        const auto& ops = path_[i];
        for (size_t k = 0; k < ops.size(); ++k) {
            const uint32_t t = ops[k] >> 30, len = ops[k] & 0x3fffffffu;
            if (t != 2) x += len;
            if (t != 1) y += len;
            if (k + 1 < ops.size()) { ci.push_back(x); cj.push_back(y); }
        }
        ci.push_back(x); cj.push_back(y);
        return {std::move(ci), std::move(cj)};
    }
    // The stored alignment as a SAM CIGAR string, seq_a the query (read) and seq_b the
    // reference: M aligned, I a residue of seq_a against a gap, D a residue of seq_b
    // against a gap.  extended: = / X (equal / unequal symbols) in place of M.
    // soft_clip: the parts of seq_a outside a local alignment as leading / trailing S
    // (nothing for a global one); the reference start is coordinates()[1][0].
    std::string cigar(size_t i, bool extended = false, bool soft_clip = false) const {
        check_stored_(i);
        auto [i0, j0] = path_start_(i);
        const auto ca = codes_a(i), cb = codes_b(i);
        std::string out;
        char op_prev = 0;
        size_t run = 0;
        auto emit = [&](char op, size_t n) {
            if (!n) return;
            if (op == op_prev) { run += n; return; }
            if (run) { out += std::to_string(run); out.push_back(op_prev); }
            op_prev = op; run = n;
        };
        if (soft_clip) emit('S', static_cast<size_t>(i0));
        size_t ia = static_cast<size_t>(i0), jb = static_cast<size_t>(j0);
        for (uint32_t op : path_[i]) {
            const uint32_t t = op >> 30, len = op & 0x3fffffffu;
            if (t == 1) { emit('I', len); ia += len; }
            else if (t == 2) { emit('D', len); jb += len; }
            else if (!extended) { emit('M', len); ia += len; jb += len; }
            else
                for (uint32_t k = 0; k < len; ++k, ++ia, ++jb) emit(ca[ia] == cb[jb] ? '=' : 'X', 1);
        }
        if (soft_clip) emit('S', len_a(i) - ia);
        if (run) { out += std::to_string(run); out.push_back(op_prev); }
        return out;
    }

    // Every pair's cigar(), in pair order; raises if any pair has no stored path.
    std::vector<std::string> cigars(bool extended = false, bool soft_clip = false) const {
        std::vector<std::string> out(size());
        for (size_t i = 0; i < size(); ++i) check_stored_(i);
        parallel_for_c_(size(), [&](size_t i) { out[i] = cigar(i, extended, soft_clip); });
        return out;
    }

    // ── Batch operations ─────────────────────────────────────────────────────

    // Replace the params with a copy of `params` (same alphabet, same K).  Clears every
    // cached score, gradient and stored path; guides stay (banded_grad() bands around them).
    void set_params(const AlignParams& params) {
        if (empty()) return;
        if (&params.matrix.alphabet() != alpha_)
            throw std::invalid_argument(
                "nwgrad: set_params() cannot change the alphabet (\"" + alpha_->symbols() +
                "\" -> \"" + params.matrix.alphabet().symbols() + "\"); construct new pairs instead");
        check_sets_(params);
        params_ = own_params_(params);
        if (soft_f32_() && soft_f32_backoff_on()) { f32_backoff_(); return; }
        for (auto& f : flags_) f &= static_cast<uint8_t>(~(kScore | kGrad | kStored | kF32Refused));
    }

    // Full DP on every pair: score, guide and (unless grad_mode None) gradient, cached
    // per pair.  keep_paths: also store each pair's alignment path (aligned(),
    // coordinates()); it forces the Viterbi a lazy or posterior soft guide would skip.
    // Returns the sum of scores, in pair order (bit-reproducible whatever the schedule).
    //
    // A soft batch's call is soft_score_and_grad (batch_soft_defer.inl): see "Soft guide
    // deferral" there and at the end of this class.
    double score_and_grad(bool keep_paths = false) {
        const size_t N = size();
        if (N == 0) return 0.0;
#ifndef NWGRAD_SOFT_DEFER_EXTERN
        if (grad_mode_ == GradMode::Soft) return soft_score_and_grad(keep_paths);
#endif
        prepare_paths_(keep_paths);
        ++full_calls_;   // guides may have moved: the banded grouping is stale
        tc_begin_full_();
        if (grad_mode_ == GradMode::None && !keep_paths) score_only_();
        else if (inter_fill_())      score_and_grad_inter_(keep_paths);
        else if (s_.sorted_schedule) score_and_grad_sorted_(keep_paths);
        else                      score_and_grad_dynamic_(keep_paths);
        return sum_scores_();
    }

    // Banded re-align + gradient around every pair's cached guide (the training-loop
    // step after set_params()).  Throws if any pair has no guide yet.
    double banded_grad(int bandwidth, bool keep_paths = false) {
        const size_t N = size();
        if (N == 0) return 0.0;
        if (bandwidth <= 0)
            throw std::invalid_argument(
                "nwgrad: banded_grad() needs bandwidth > 0 (got " + std::to_string(bandwidth) +
                "); use score_and_grad() for full DP");
        for (size_t i = 0; i < N; ++i)
            if (!path_valid(i))
                throw std::logic_error(
                    "nwgrad: banded_grad() needs a guide path; run score_and_grad() first");
        prepare_paths_(keep_paths);
        tc_begin_full_();
#ifndef NWGRAD_SOFT_DEFER_EXTERN
        if (grad_mode_ == GradMode::Soft) soft_banded_prep_();
#endif
        if (inter_fill_() && !keep_paths) banded_grad_inter_(bandwidth);
        else if (s_.sorted_schedule)      banded_grad_lpt_(bandwidth, keep_paths);
        else                           banded_grad_dynamic_(bandwidth, keep_paths);
        return sum_scores_();
    }

    // Free the stored paths.  Scores, published gradients and guides stay.
    // Both also free the single-pair DP buffer (solo_), which is only a cache; drop_paths()
    // the workers' pooled buffers too.
    void drop_paths() noexcept {
        std::vector<std::vector<uint32_t>>().swap(path_);
        std::vector<std::array<int, 2>>().swap(path_end_);
        for (auto& f : flags_) f &= static_cast<uint8_t>(~kStored);
        solo_.reset();
        drop_pool_();
    }
    void drop_path(size_t i) noexcept {
        if (i < path_.size()) { std::vector<uint32_t>().swap(path_[i]); }
        flags_[i] &= static_cast<uint8_t>(~kStored);
        solo_.reset();
    }

    // One pair, on the calling thread (SeqPair's own operations).
    void score_and_grad_one(size_t i, bool keep_path) {
#ifndef NWGRAD_SOFT_DEFER_EXTERN
        if (grad_mode_ == GradMode::Soft) { soft_one_(i, keep_path); return; }
#endif
        prepare_paths_(keep_path, /*all=*/false);
        run_full_(i, solo_work_(), keep_path);
    }
    void banded_one(size_t i, int bandwidth, bool keep_path) {
        if (!path_valid(i))
            throw std::logic_error("nwgrad: call align() or score_and_grad() before banded_align()");
        prepare_paths_(keep_path, /*all=*/false);
#ifndef NWGRAD_SOFT_DEFER_EXTERN
        if (guide_pending(i)) resolve_caller_(i);
#endif
        run_banded_(i, solo_work_(), bandwidth, keep_path);
    }
    // The cached scores, in pair order.  Throws if any pair has none.
    std::vector<double> scores() const {
        for (size_t i = 0; i < size(); ++i)
            if (!score_valid(i))
                throw std::logic_error(
                    "nwgrad: score not valid; compute an alignment first");
        return score_;
    }

    // sum_i w_i * grad_i over the cached gradients, in fixed blocks of
    // WEIGHTED_GRAD_BLOCK pairs (each in pair order, the blocks in parallel, then the
    // block sums in block order): bit-reproducible, independent of n_threads, and the
    // same arithmetic, element for element, as the old per-object sum.  No product is
    // formed next to the add that consumes it (scale_into_; see hb_kernel_impl.inl's ramp).
    static constexpr size_t WEIGHTED_GRAD_BLOCK = 4096;
    AlignParams weighted_grad(const double* weights, size_t n) const {
        const Alphabet& alpha = alphabet();   // throws if empty
        if (n != size())
            throw std::invalid_argument(
                "nwgrad: weighted_grad() needs one weight per pair (got " + std::to_string(n) +
                " weights for " + std::to_string(size()) + " pairs)");
        check_all_grads_();
        return blocked_sum_(alpha, weights);
    }
    // The summed gradient (weights all 1: w*g == g exactly, so this is the plain blocked
    // sum).  Unlike the old per-thread completion-order merge, reproducible bit for bit.
    AlignParams compute_grad() const {
        const Alphabet& alpha = alphabet();   // throws if empty
        check_all_grads_();
        return blocked_sum_(alpha, nullptr);
    }
    // The cached gradients as arrays: matrices[i*n*n ..] (row-major, alphabet order) and
    // gaps[i*4 ..] (gap_open_a, gap_extend_a, gap_open_b, gap_extend_b).  Tracked: K sets
    // per pair, matrices[(i*K + k)*n*n ..] and gaps[(i*K + k)*4 ..] — zeros included.
    void grads_into(double* matrices, double* gaps) const {
        alphabet();
        check_all_grads_();
        if (tracked_) {
            const size_t K = static_cast<size_t>(nsets_);
            parallel_for_c_(size(), [&](size_t i) {
                double* mi = matrices + i * K * nn_;
                double* gi = gaps + i * K * 4;
                std::fill(mi, mi + K * nn_, 0.0);
                std::fill(gi, gi + K * 4, 0.0);
                Touched& t = touched_tls_();
                pair_grad_(i, t);
                for (size_t q = 0; q < t.n; ++q) {
                    const size_t k = t.keys[q];
                    if (k < K * nn_) mi[k] = t.vals[q]; else gi[k - K * nn_] = t.vals[q];
                }
            });
            return;
        }
        for (size_t i = 0; i < size(); ++i) {
            const double* g = grad_.data() + i * gstride();
            std::memcpy(matrices + i * nn_, g, nn_ * sizeof(double));
            std::memcpy(gaps + i * 4, g + nn_, 4 * sizeof(double));
        }
    }

    // ── Streaming align (what BatchAligner was) ─────────────────────────────
    //
    // Align `problems` under `params` and return each score plus the gradient SUMMED over
    // them, storing nothing per pair: sequences are encoded per worker as they are
    // reached, so memory stays O(threads), not O(N).  The batch's own pairs are not
    // touched; its type, grad mode, threads, soft settings, traceback and fill apply.
    // Hard: Viterbi + path counts; Soft: forward-backward only (no Viterbi); None:
    // Viterbi score.  band > 0 bands every problem (an empty guide_j gets the diagonal);
    // band == 0 with guides bands at width 0 — all problems or none must carry one.
    // A port of BatchAlignerT::align: same per-problem calls, same grouping.  The
    // gradient is merged per thread in completion order (hard counts: exact; soft: the
    // last bits may vary between runs).
    // Score-only streaming of many SHORT pairs through stored batches (2026-12-31).  The
    // streaming loops below run each type's own inter-pair score kernel and nothing
    // narrower, and they plan and encode on the calling thread: per 100k miRNA pairs at one
    // thread they took 20.5 ms (int16), 29 (int32), 32 (float32), 55 (double) and 90
    // (int64), where a stored batch has int8 groups, narrowed groups and the per-pair tiers
    // for all of them (nighthaven).  So a Full, untracked, grad_mode None call whose pairs
    // average under kStreamLongCells cells is cut, in input order, into chunks of
    // N / (4 threads) pairs -- at least kStreamChunkMin (a chunk must fill shared groups),
    // at most kStreamChunkMax (it should fit the cache) -- and each worker scores chunks as
    // private stored batches that plan for ONE thread (they have one).  Encoding, plan and
    // kernels all run on the workers; the memory in flight is a chunk a thread; a worker
    // hands its buffer pool from one chunk's batch to the next, so the DP buffers are
    // allocated once a worker and not once a chunk.
    // Hard-gradient calls over small alphabets take the same chunks (stream_chunk_mode_ok_
    // has which, and why not the rest).
    // Not taken, i.e. the loops as before: fewer chunks than threads (small calls: a stored
    // batch's fixed cost, ~10 us, is theirs to lose), and long pairs (one stored batch for
    // them read 0.65-0.72 of the loops for a dozen pairs, which the loops' own task cut
    // gives too, and 1.2-1.8 where the plan's band probe is paid per call).
    // The scores are the stored batch's, which are the streaming loops' (both are the exact
    // score-only kernels' values).  Anything thrown on the way -- a character outside the
    // alphabet, a pair past an integer type's bound -- abandons the chunks, and the loops
    // below run as they always did and raise their own error for it.
    // NWGRAD_STREAM_CHUNKS=0 turns it off.
    static constexpr size_t kStreamChunkMin = 256, kStreamChunkMax = 4096;
    static constexpr size_t kStreamLongCells = size_t{1} << 16;
    static bool stream_chunks_on_() noexcept {
        static const bool on = env_nonneg_int("NWGRAD_STREAM_CHUNKS") != 0;
        return on;
    }
    // The same from two lists of views, for a caller that has built no ProblemInstance list
    // (the Python binding: that list is 56 bytes a pair, written on the calling thread).
    // false: not taken, nothing done; the caller goes on to align_stream().
    bool stream_views(const std::vector<std::string_view>& seqs_a, const std::vector<std::string_view>& seqs_b,
                      const AlignParams& params, int kernel, BatchResult& result) const {
        const size_t N = seqs_a.size();
        if (N == 0 || seqs_b.size() != N || !stream_chunks_on_() || !stream_chunk_mode_ok_(params)) return false;
        if (alpha_ && &params.matrix.alphabet() != alpha_) return false;   // align_stream raises for it
        result.scores.assign(N, 0.0);
        return stream_chunked_(N, [&](size_t i) { return seqs_a[i]; }, [&](size_t i) { return seqs_b[i]; },
                               params, kernel, result);
    }
    // Which calls the chunks take, by what a stored batch has for them that the loops lack:
    //  - score only: every type, except int16 over more than 8 letters -- no narrower
    //    shared kernel exists for it (the int8 groups stop at 8 letters), so a chunk offers
    //    only its fixed cost: protein, chunks / loops 0.93-0.96 at 100k pairs but 1.03-1.05
    //    at 4096 (1.2 in one cell at 12 threads).
    //  - hard gradients: alphabets of up to 8 letters, one parameter set, not int16.  The
    //    sums are integer counts, exact in any order, so the result is the loops' bit for
    //    bit.  100k miRNA pairs, chunks / loops: float32 0.66-0.70, int32 0.75, double 0.38
    //    (1, 6, 12 threads); int16 0.96-1.14 (its own fill is the narrow one already).
    //    Larger alphabets LOSE: a stored batch keeps a dense gradient a pair, 3.2 KB for 20
    //    letters, that the loops never store -- protein 1.1-1.7x at one thread, 2.4-4.3x at
    //    6-12 (nighthaven, 2026-12-31).
    bool stream_chunk_mode_ok_(const AlignParams& params) const noexcept {
        constexpr bool i16 = sizeof(T) == 2 && nw_is_int<T>;
        const bool small = params.matrix.size() <= 8;
        if (grad_mode_ == GradMode::None) return !(i16 && !small);
        return grad_mode_ == GradMode::Hard && !i16 && small && params.num_sets() == 1;
    }
    template <class SA, class SB>
    bool stream_chunked_(size_t N, SA&& seq_a, SB&& seq_b, const AlignParams& params,
                         int kernel, BatchResult& result) const {
        const size_t nt = static_cast<size_t>(std::max(1, s_.n_threads));
        const size_t step = std::clamp(N / (4 * nt), kStreamChunkMin, kStreamChunkMax);
        const size_t C = (N + step - 1) / step;
        if (C < std::max<size_t>(nt, 2)) return false;
        // the average pair, from every (N / 1024)-th one: reading them all is a pass over
        // the caller's strings on this thread
        size_t total = 0, seen = 0;
        for (size_t i = 0; i < N; i += std::max<size_t>(1, N / 1024), ++seen)
            total += (seq_a(i).size() + 1) * (seq_b(i).size() + 1);
        if (total / seen >= kStreamLongCells) return false;
        BatchSettings cs = s_;
        cs.n_threads = 1;
        std::atomic<size_t> next{0};
        const bool hard = grad_mode_ == GradMode::Hard;
        AlignParams total_grad = AlignParams::zeros_like(params);
        std::mutex grad_mutex;
        auto worker = [&]() {
            std::vector<std::string_view> va, vb;
            std::vector<std::unique_ptr<Work>> pool;   // this worker's, from chunk to chunk
            AlignParams local = AlignParams::zeros_like(params);
            for (size_t c; (c = next.fetch_add(1, std::memory_order_relaxed)) < C; ) {
                const size_t s0 = c * step, e0 = std::min(N, s0 + step);
                va.clear(); vb.clear();
                for (size_t i = s0; i < e0; ++i) { va.push_back(seq_a(i)); vb.push_back(seq_b(i)); }
                BatchEngine eng(cs, grad_mode_, va, vb, params, kernel);
                eng.pool_.swap(pool);
                eng.score_and_grad(false);
                for (size_t i = s0; i < e0; ++i) result.scores[i] = eng.score(i - s0);
                if (hard) local += eng.compute_grad();   // integer counts: exact in any order
                eng.pool_.swap(pool);
            }
            if (hard) {
                std::lock_guard<std::mutex> lock(grad_mutex);
                total_grad += local;
            }
        };
        try {
            run_workers_guarded(static_cast<int>(std::min(nt, C)), worker);
        } catch (...) {
            return false;
        }
        if (hard) result.grad += total_grad;
        return true;
    }

    BatchResult align_stream(const std::vector<ProblemInstance>& problems,
                             const AlignParams& params, int band = 0,
                             int kernel = kBackendAuto, const StreamTracks& st = {}) const {
        const size_t N = problems.size();
        BatchResult result(params);
        result.scores.resize(N, 0.0);
        if (N == 0) return result;
        if (alpha_ && &params.matrix.alphabet() != alpha_)
            throw std::invalid_argument(
                "nwgrad: align() params over alphabet \"" + params.matrix.alphabet().symbols() +
                "\" in a batch over alphabet \"" + alpha_->symbols() + "\"");
        if (band < 0)
            throw std::invalid_argument("nwgrad: band must be >= 0, got " + std::to_string(band));
        // AlignBand is a compile-time parameter: one call is either all Full or all
        // GuideBanded.  A band-0 call where only SOME problems carry a guide would drop
        // the guides silently — reject it on the caller's thread.
        if (band == 0) {
            bool any_guided = false, any_unguided = false;
            for (const auto& p : problems) (p.guide_j.empty() ? any_unguided : any_guided) = true;
            if (any_guided && any_unguided)
                throw std::invalid_argument(
                    "nwgrad: mixed batch with band == 0 — some problems carry a "
                    "guide_j and others don't. All problems in one align() call "
                    "must either all supply a guide_j or none of them; split "
                    "into separate align() calls, or set band > 0 so an unguided "
                    "problem gets an automatic diagonal guide instead.");
        }
        const bool banded = band > 0 || !problems[0].guide_j.empty();
        // Tracks: checked here, on the caller's thread, naming the problem.
        const int K = params.num_sets();
        if (st.tracks && st.tracks.size() != N)
            throw std::invalid_argument("nwgrad: align() needs one track per problem");
        if (st.gap_tracks && st.gap_tracks.size() != N)
            throw std::invalid_argument("nwgrad: align() needs one gap_track per problem");
        check_tracks_(st.tracks, [&](size_t i) { return problems[i].seq_a.size(); }, K, "track");
        check_tracks_(st.gap_tracks, [&](size_t i) { return problems[i].seq_a.size() + 1; }, K, "gap_track");
        if (!banded && stream_chunk_mode_ok_(params) && !st.tracks && !st.gap_tracks && stream_chunks_on_() &&
            stream_chunked_(N, [&](size_t i) { return problems[i].seq_a; }, [&](size_t i) { return problems[i].seq_b; },
                            params, kernel, result))
            return result;
        if (inter_fill_()) {
            const int be = stream_inter_backend_(params, kernel, banded);
            if (be >= 0) {
                if (soft_f32_()) {
                    if (banded) stream_inter_<AlignBand::GuideBanded, float>(problems, params, band, kernel, result, be, st);
                    else        stream_inter_<AlignBand::Full, float>(problems, params, band, kernel, result, be, st);
                } else {
                    if (banded) stream_inter_<AlignBand::GuideBanded, double>(problems, params, band, kernel, result, be, st);
                    else        stream_inter_<AlignBand::Full, double>(problems, params, band, kernel, result, be, st);
                }
                return result;
            }
        }
        std::atomic<size_t> work_idx{0};
        std::mutex grad_mutex;
        auto worker = [&]() {
            AlignParams local_grad = AlignParams::zeros_like(params);
            if (banded) stream_loop_<AlignBand::GuideBanded>(problems, params, band, kernel, work_idx, result.scores, local_grad, st);
            else        stream_loop_<AlignBand::Full>(problems, params, band, kernel, work_idx, result.scores, local_grad, st);
            if (grad_mode_ != GradMode::None) {
                std::lock_guard<std::mutex> lock(grad_mutex);
                result.grad += local_grad;
            }
        };
        run_workers_guarded(std::min<int>(s_.n_threads, static_cast<int>(std::min<size_t>(N, 1u << 30))), worker);
        return result;
    }

private:
    // Validate and encode one sequence, naming the PAIR and which sequence on failure —
    // the aligner's own message could only name a position in an anonymous string.
    static void stream_encode_(const Alphabet& alpha, std::string_view s, std::vector<uint8_t>& out,
                               size_t pair_idx, char which) {
        out.resize(s.size());
        const size_t bad = alpha.encode_find_bad(s, out.data());
        if (bad != s.size()) {
            std::string msg = "nwgrad: pair " + std::to_string(pair_idx) + ", sequence ";
            msg += which;
            msg += ": character '";
            msg += s[bad];
            msg += "' at position " + std::to_string(bad) + " is not in alphabet \"" +
                   alpha.symbols() + "\"";
            throw std::invalid_argument(msg);
        }
    }
    template<AlignBand AB>
    void configure_stream_(Aligner<GM, AM, AB, T>& al, int kernel) const {
        al.set_kernel(kernel);
        al.set_free_ends_trusted(s_.free_ends);
        al.set_soft_impl(s_.soft_impl);
        al.set_soft_f32(s_.soft_f32);
        al.set_soft_temperature(s_.soft_temperature);
        if constexpr (AB == AlignBand::Full) {
            al.set_traceback(s_.traceback);
            al.set_hb_cutoff(s_.hb_cutoff);
            al.set_rowwise_full(s_.rowwise_full);
        }
    }
    template<AlignBand AB>
    void stream_loop_(const std::vector<ProblemInstance>& problems, const AlignParams& params,
                      int band, int kernel, std::atomic<size_t>& work_idx,
                      std::vector<double>& scores, AlignParams& local_grad, const StreamTracks& st) const {
        Aligner<GM, AM, AB, T> al;
        configure_stream_<AB>(al, kernel);
        DpBuffer buf;
        const Alphabet& alpha = params.matrix.alphabet();
        std::vector<uint8_t> a_enc, b_enc;
        const size_t N = problems.size();
        const StreamPrep pp(params);
        for (size_t idx; (idx = work_idx.fetch_add(1, std::memory_order_relaxed)) < N; )
            stream_one_(al, problems, idx, alpha, params, band, buf, a_enc, b_enc, scores, local_grad, st, pp);
    }
    // A problem's effective tracks: as given, or the defaults (all zeros; derived).
    static void effective_tracks_(std::span<const uint16_t> tk, std::span<const uint16_t> gk, size_t m,
                                  std::vector<uint16_t>& t, std::vector<uint16_t>& g) {
        if (tk.empty()) t.assign(m, 0); else t.assign(tk.begin(), tk.end());
        if (gk.empty()) {
            g.resize(m + 1);
            g[0] = m ? t[0] : 0;
            for (size_t r = 1; r <= m; ++r) g[r] = t[r - 1];
        } else {
            g.assign(gk.begin(), gk.end());
        }
    }
    // Tracked soft lane rows (InterSoftJob::rs / rw) of one problem: its stacked rows and
    // the exp'd penalties of each row at temperature T.  False when a weight overflows.
    template <class SFx>
    static bool soft_rows_of_(std::span<const uint8_t> ca, std::span<const uint16_t> tk,
                              std::span<const uint16_t> gk, const AlignParams& P, double temp,
                              std::vector<uint32_t>& rs, std::vector<SFx>& rw) {
        constexpr bool lin = GM == GapModel::Linear;
        const double it = 1.0 / temp, big = static_cast<double>(std::numeric_limits<SFx>::max());
        const uint32_t na = static_cast<uint32_t>(P.matrix.size());
        const size_t m = ca.size();
        rs.resize(m);
        for (size_t r = 0; r < m; ++r) rs[r] = static_cast<uint32_t>(tk[r]) * na + ca[r];
        rw.assign(4 * (m + 1), SFx(0));
        bool ok = true;
        double v[4];
        for (size_t r = 0; r <= m; ++r) {
            const int g = gk[r];
            v[0] = v[2] = 0.0;
            v[1] = std::exp(-P.gap(g, AlignParams::kExtendA) * it);
            if (!lin) v[0] = std::exp(-(P.gap(g, AlignParams::kOpenA) + P.gap(g, AlignParams::kExtendA)) * it);
            v[3] = 0.0;
            if (r > 0) {
                const int t = tk[r - 1];
                v[3] = std::exp(-P.gap(t, AlignParams::kExtendB) * it);
                if (!lin) v[2] = std::exp(-(P.gap(t, AlignParams::kOpenB) + P.gap(t, AlignParams::kExtendB)) * it);
            }
            for (int f = 0; f < 4; ++f) { ok &= v[f] <= big; rw[4 * r + static_cast<size_t>(f)] = static_cast<SFx>(v[f]); }
        }
        return ok;
    }
    // A per-row soft record (counts m x n, gaps 4 x (m+1)) added into a K-set gradient.
    static void add_rows_(AlignParams& g, std::span<const uint8_t> ca, std::span<const uint16_t> tk,
                          std::span<const uint16_t> gk, const double* cnt, const double* gaps) {
        const size_t na = static_cast<size_t>(g.matrix.size()), m = ca.size();
        double* blk = g.matrix.data();
        for (size_t r = 0; r < m; ++r) {
            double* d = blk + (static_cast<size_t>(tk[r]) * na + ca[r]) * na;
            for (size_t c = 0; c < na; ++c) d[c] += cnt[r * na + c];
        }
        for (size_t r = 0; r <= m; ++r) {
            g.gap_ref(gk[r], AlignParams::kOpenA) += gaps[4 * r];
            g.gap_ref(gk[r], AlignParams::kExtendA) += gaps[4 * r + 1];
            if (r > 0) {
                g.gap_ref(tk[r - 1], AlignParams::kOpenB) += gaps[4 * r + 2];
                g.gap_ref(tk[r - 1], AlignParams::kExtendB) += gaps[4 * r + 3];
            }
        }
    }
    // An integer T's params, prepared ONCE per streaming worker (nw_int_prepare: the checked
    // casts of the stack and the gaps, the bound facts) and handed to every pair's
    // set_problem() -- which otherwise prepares them per pair: 7 % of a 22 x 50 int16 DNA
    // streaming step (nighthaven, perf, 2026-10-30).  Empty (null) for a floating T.
    struct StreamPrep {
        std::vector<T> stack, gaps;
        NwIntBound<T> ib;
        const T* st() const noexcept { return nw_is_int<T> ? stack.data() : nullptr; }
        const T* gp() const noexcept { return nw_is_int<T> ? gaps.data() : nullptr; }
        const NwIntBound<T>* ibp() const noexcept { return nw_is_int<T> ? &ib : nullptr; }
        explicit StreamPrep(const AlignParams& p) {
            if constexpr (nw_is_int<T>) nw_int_prepare<T>(p, p.num_sets(), stack, gaps, ib);
        }
    };
    // One streaming problem on its own path: encode, set up, fill, score, gradient.
    template<class Al>
    void stream_one_(Al& al, const std::vector<ProblemInstance>& problems, size_t i,
                     const Alphabet& alpha, const AlignParams& params, int band, DpBuffer& buf,
                     std::vector<uint8_t>& a_enc, std::vector<uint8_t>& b_enc,
                     std::vector<double>& scores, AlignParams& local_grad, const StreamTracks& st,
                     const StreamPrep& pp) const {
        const auto& p = problems[i];
        stream_encode_(alpha, p.seq_a, a_enc, i, 'a');
        stream_encode_(alpha, p.seq_b, b_enc, i, 'b');
        al.set_problem(a_enc, b_enc, params, band, p.guide_j, st.track(i), st.gap_track(i),
                       pp.st(), pp.gp(), pp.ibp());
        if (grad_mode_ == GradMode::Hard) {
            al.compute_viterbi(buf); scores[i] = al.score(); al.hard_grad(buf, local_grad);
        } else if (grad_mode_ == GradMode::Soft) {
            al.set_soft_ckpt_shared(std::min<size_t>(static_cast<size_t>(s_.n_threads), problems.size()) >= kSoftCkptMinWorkers);
            al.compute_forward_back(buf); scores[i] = al.log_z(); al.soft_grad(buf, local_grad);
        } else {
            scores[i] = al.compute_score(buf);   // no table, no traceback (exact fill's score)
        }
    }
    // The level a shared pass would run on, or -1 (every problem its own path): the
    // scalar backend, soft_impl "log" or a banded soft call, linear Global Viterbi below
    // 4 lanes or over 8 letters, linear banded.  "Banded" includes band == 0 WITH guides
    // (GuideBanded at width 0): the shared soft pass is Full-only, and it used to be
    // admitted there — ignoring every guide and returning the unbanded log Z, so
    // fill="interpair" and fill="striped" disagreed (inherited from BatchAligner).
    // ── The shared soft pass's precision ─────────────────────────────────────
    // A float32 batch runs the inter-pair soft pass (and each pair's own) in float32 unless
    // soft_f32 is off; every other batch in double.  Lanes whose range does not fit go to
    // their own path, which for a float32 pair tries float32 and then double.
    bool soft_f32_() const noexcept { return std::is_same_v<T, float> && s_.soft_f32; }
    bool soft_fn_ok_(const LevelKernels& K) const noexcept {
        return soft_f32_() ? K.inter_soft_f != nullptr : K.inter_soft != nullptr;
    }
    int soft_lanes_of_(const LevelKernels& K) const noexcept {
        return soft_f32_() ? K.f.inter_w : K.d.inter_w;
    }
    // One group's shared soft pass in soft type SFx: the exp'd weights (once per call),
    // the kernel's scratch and the call itself, for SW lanes at a time.
    template <class SFx>
    struct SoftGroup {
        using type = SFx;
        std::vector<SFx> es;
        std::vector<SFx, AlignedAllocator<SFx>> scr;
        std::vector<SFx, AlignedAllocator<SFx>> scrb;   // InterSoftJobT::big
        std::vector<int> iscr;
        InterSoftJobT<SFx> sj{};
        bool weights(const AlignParams& P, double temp, bool lin) {
            return inter_soft_weights<SFx>(P, temp, lin, es, sj);
        }
        static int lanes(const LevelKernels& K) noexcept { return K.template of<SFx>().inter_w; }
        void run(const LevelKernels& K, int n, int Mc, int SW, const unsigned char* const* a,
                 const int* m, const unsigned char* const* b, const int* nb, int align_mode,
                 double* logz, double* counts, double* gaps, int* ok, int* gpost,
                 const uint32_t* const* rs, const SFx* const* rw) {
            const size_t need = inter_soft_scratch(n, Mc, SW);
            if (scr.size() < need) scr.resize(need);
            iscr.resize(static_cast<size_t>(Mc + 1) * SW);
            sj.a = a; sj.m = m; sj.b = b; sj.n = n; sj.M = Mc; sj.nb = nb;
            sj.align_mode = align_mode;
            sj.scratch = scr.data(); sj.iscratch = iscr.data();
            sj.logz = logz; sj.counts = counts; sj.gaps = gaps; sj.ok = ok; sj.gpost = gpost;
            sj.rs = rs; sj.rw = rw;
            sj.big = nullptr;
            // By rows: the float32 pass of a group of kSoftBigRowsMin rows or more, at
            // SSE4 / AVX2 (where it was measured; inter_soft_impl.inl, IsBigRows).
            if constexpr (std::is_same_v<SFx, float>)
            if (!rs && sj.nalpha > 8 && sj.nalpha <= 32 && Mc >= kSoftBigRowsMin &&
                (level_is_avx2(K.level) || level_is_sse4(K.level)) && soft_big_rows()) {
                const size_t nbig = inter_soft_big_scratch<SFx>(n, sj.nalpha, SW);
                if (scrb.size() < nbig) scrb.resize(nbig);
                sj.big = scrb.data();
            }
            if constexpr (std::is_same_v<SFx, float>) { FlushDenormalsScope ftz; K.template inter_soft_of<SFx>()(sj); }
            else if (soft_double_ftz()) { FlushDenormalsScope ftz; K.template inter_soft_of<SFx>()(sj); }
            else K.template inter_soft_of<SFx>()(sj);
        }
    };
    int stream_inter_backend_(const AlignParams& params, int kernel, bool banded) const {
        const int backend = (kernel == kBackendAuto) ? global_default_backend() : kernel;
        if (backend < 0) return -1;
        const LevelKernels& K = level_kernels(backend);
        if (grad_mode_ == GradMode::Soft)
            return (soft_fn_ok_(K) && soft_lanes_of_(K) > 0 && s_.soft_impl != SoftImpl::Log && !banded) ? backend : -1;
        if (inter_w_(K) <= 0) return -1;
        if (GM == GapModel::Linear &&
            (banded || (AM != AlignMode::Local && (inter_w_(K) < 4 || params.matrix.size() > 8))))
            return -1;
        return backend;
    }
    // Problems sorted by len B then len A, then grouped as the batch plan (inter_cut_groups; counting sorts: each call
    // brings new problems, nothing is cached).  The rest run their own path in the same
    // pass: empty sequences, and Full pairs the traceback would split (Hirschberg past
    // the cutoff).  A guided band-0 call is GuideBanded and stays so.
    template<AlignBand AB, class SFx>
    void stream_inter_(const std::vector<ProblemInstance>& problems, const AlignParams& params,
                       int band, int kernel, BatchResult& result, int backend, const StreamTracks& st) const {
        const size_t N = problems.size();
        const LevelKernels& K = level_kernels(backend);
        const bool soft = grad_mode_ == GradMode::Soft;
        const int W = soft ? SoftGroup<SFx>::lanes(K) : inter_w_(K);
        const TracebackMode own_tb = own_tb_(st.any());
        const bool hb_case = !soft && AB == AlignBand::Full && is_hirschberg(own_tb);
        // Score only on the shared score kernel (the Full branch below): one row per table, so
        // no byte budget.  Any other shared fill keeps W pairs' whole tables.
        const bool rows = AB == AlignBand::Full && grad_mode_ == GradMode::None && has_inter_score_(K);
        std::vector<size_t> other, elig;
        size_t maxa = 0, maxb = 0;
        // an nw_sat T: the params' bound facts, to keep pairs of the saturating regime off
        // the inter-pair fill (inter_eligible_)
        [[maybe_unused]] NwIntBound<T> sib;
        if constexpr (nw_sat<T>) { std::vector<T> st, gp; nw_int_prepare<T>(params, params.num_sets(), st, gp, sib); }
        // the band rule of the batch plan, its probe included (band_probe_; a sequence that
        // does not encode is left for the workers to report)
        [[maybe_unused]] bool band_ok = band_batch_ok_(params, st.any());
        if constexpr (AM == AlignMode::Global && std::is_floating_point_v<T> && AB == AlignBand::Full)
            if (rows && band_ok) {
                std::vector<size_t> cand;
                for (size_t i = 0; i < N; ++i) {
                    const size_t la = problems[i].seq_a.size(), lb = problems[i].seq_b.size();
                    if (la && lb && band_score_own<T>(params.matrix.size(), la, lb, GM == GapModel::Affine, backend)) cand.push_back(i);
                }
                if (!cand.empty()) {
                    std::vector<uint8_t> ea, eb;
                    try {
                        band_ok = band_probe_(cand, params, backend,
                                              [&](size_t i, std::span<const uint8_t>& a, std::span<const uint8_t>& b) {
                                                  stream_encode_(params.matrix.alphabet(), problems[i].seq_a, ea, i, 'a');
                                                  stream_encode_(params.matrix.alphabet(), problems[i].seq_b, eb, i, 'b');
                                                  a = ea; b = eb;
                                              });
                    } catch (const std::exception&) {}
                }
            }
        // the unit-cost tier's pairs run their own fill (unit_plan_min_, the batch plan's rule)
        size_t unit_min = 0, unit_hole = 0;
        if constexpr (GM == GapModel::Linear && AM == AlignMode::Global && AB == AlignBand::Full)
            if (const int bm = band_mode(); bm != 0 && !soft && !st.any() && params.num_sets() == 1 &&
                (rows || s_.traceback == TracebackMode::Default || s_.traceback == TracebackMode::Pointers ||
                 s_.traceback == TracebackMode::Grid) &&
                bitpar_unit_scores(params.matrix.data(), static_cast<std::size_t>(params.matrix.size()),
                                   params.gap_extend_a, params.gap_extend_b))
            {
                const bool sev = s_.n_threads != 1, shr = sev && threads_share_cores(s_.n_threads);
                unit_min = bm == 2 ? 1 : static_cast<size_t>(std::max(1, unit_min_len<T>(!rows, backend, sev, shr)));
                unit_hole = bm == 2 ? 0 : static_cast<size_t>(unit_path_hole<T>(!rows, backend, sev, shr));
            }
        for (size_t i = 0; i < N; ++i) {
            const size_t la = problems[i].seq_a.size(), lb = problems[i].seq_b.size();
            if (unit_min && unit_plan_takes(la, lb, unit_min, unit_hole)) { other.push_back(i); continue; }
            if (la == 0 || lb == 0 || (hb_case && hb_splits(own_tb, s_.traceback == TracebackMode::Default ? FullAl::kAutoPointerCells : 0, s_.hb_cutoff, la, lb)) ||
                (!rows &&   // the score kernel keeps rows, not tables
                 !inter_pair_fits<T>(la, lb, GM == GapModel::Affine, soft, inter_w_(K), K.d.inter_w, s_.n_threads == 1, backend,
                                    params.matrix.size() <= 8, threads_share_cores(s_.n_threads),
                                    grid_own_(la, lb, params, st.any(), soft, K.level), AM != AlignMode::Local,
                                    s_.n_threads, physical_cores_once()))) {
                other.push_back(i); continue;
            }
            if constexpr (nw_sat<T>)
                if (nw_int_bound_check<T, AM == AlignMode::Local, false>(sib, static_cast<int>(la), static_cast<int>(lb)) != 0) {
                    other.push_back(i); continue;
                }
            // the band rule of inter_eligible_ (score only)
            if constexpr (AM == AlignMode::Global && std::is_floating_point_v<T> && AB == AlignBand::Full)
                if (rows && band_ok && band_score_own<T>(params.matrix.size(), la, lb, GM == GapModel::Affine, backend)) {
                    other.push_back(i); continue;
                }
            // the linear cell gate of inter_eligible_ (hard fills only; score-only groups
            // are gated by inter_score_ok in the loop)
            if constexpr (GM == GapModel::Linear)
                if (grad_mode_ == GradMode::Hard &&
                    (la + 1) * (lb + 1) > inter_linear_cap<T, AM != AlignMode::Local>(params.matrix.size(), backend)) {
                    other.push_back(i); continue;
                }
            elig.push_back(i);
            maxa = std::max(maxa, la); maxb = std::max(maxb, lb);
        }
        auto csort = [&](auto key, size_t kmax) {   // LSD counting sort: len A, then len B
            std::vector<size_t> cnt(kmax + 2, 0), out(elig.size());
            for (size_t i : elig) ++cnt[key(i) + 1];
            for (size_t k = 1; k < cnt.size(); ++k) cnt[k] += cnt[k - 1];
            for (size_t i : elig) out[cnt[key(i)]++] = i;
            elig.swap(out);
        };
        csort([&](size_t i) { return problems[i].seq_a.size(); }, maxa);
        csort([&](size_t i) { return problems[i].seq_b.size(); }, maxb);
        std::vector<std::pair<size_t, size_t>> groups;
        {   // the batch plan's cut (inter_plan_cut, out of line): groups index the filled
            // pairs, the mostly padding ones join `other`.  Score only at several threads: the
            // stored plan's score gate and its two cuts (ensure_plan_) -- a group the score
            // gate refuses, past half a thread's share of the call's cells, is cut into a task
            // a pair, and so is a passing group past one thread's share.  Without them a
            // group was one task whatever its size, and a refused one ran its pairs' own
            // fills in a row: wloczykij, 16 threads, 16 pairs L3000 score only, streaming
            // against the stored batch: protein float32 20.2 vs 5.7 ms, DNA 6.95 vs 1.93.
            std::vector<InterKey> keys;
            keys.reserve(elig.size());
            for (size_t i : elig) keys.push_back({problems[i].seq_b.size(), problems[i].seq_a.size(), i});
            elig.clear();
            InterScoreGate gate{};
            if (rows && s_.n_threads > 1 && linear_fill_ok_(K)) {
                size_t cells = 0;
                for (size_t i = 0; i < N; ++i) cells += (problems[i].seq_a.size() + 1) * (problems[i].seq_b.size() + 1);
                const size_t na = static_cast<size_t>(params.matrix.size());
                const bool big_ok = gate_override(na <= 8 ? Gate::InterScoreSmallCells : Gate::InterScoreGatherCells) < 0;
                gate = InterScoreGate{&inter_score_ok<T>, na, GM == GapModel::Affine, score_gate_mode_(), false,
                                      K.level, false, cells / (2 * static_cast<size_t>(s_.n_threads)),
                                      big_ok ? cells / static_cast<size_t>(s_.n_threads) : SIZE_MAX};
            }
            inter_plan_cut(keys, static_cast<size_t>(W), gate, elig, groups, other, other);
        }
        // Tracked lanes (per-lane rows into the kernels): params with sets, or any track.
        const bool trk = params.num_sets() > 1 || st.any();
        std::atomic<size_t> idx{0};
        std::mutex grad_mutex;
        auto worker = [&]() {
            AlignParams local_grad = AlignParams::zeros_like(params);
            stream_inter_loop_<AB, SFx>(problems, params, band, kernel, elig, groups, other, idx,
                                   result.scores, local_grad, K, W, trk, st);
            if (grad_mode_ != GradMode::None) {
                std::lock_guard<std::mutex> lock(grad_mutex);
                result.grad += local_grad;
            }
        };
        const size_t tasks = groups.size() + other.size();
        run_workers_guarded(std::min<int>(s_.n_threads, static_cast<int>(std::max<size_t>(tasks, 1))), worker);
    }
    template<AlignBand AB, class SFx>
        void stream_inter_loop_(const std::vector<ProblemInstance>& problems, const AlignParams& params,
                            int band, int kernel, const std::vector<size_t>& elig,
                            const std::vector<std::pair<size_t, size_t>>& groups,
                            const std::vector<size_t>& other, std::atomic<size_t>& idx,
                            std::vector<double>& scores, AlignParams& local_grad,
                            const LevelKernels& K, int W, bool trk, const StreamTracks& st) const {
        using Al = Aligner<GM, AM, AB, T>;
        std::vector<Al> al(W);
        for (Al& x : al) configure_stream_<AB>(x, kernel);
        DpBuffer buf;
        const Alphabet& alpha = params.matrix.alphabet();
        std::vector<std::vector<uint8_t>> ae(W), be(W);
        std::vector<const unsigned char*> a(W), b(W);
        std::vector<int> m(W), bi(W), bj(W), blo, bhi, ulo, uhi, bri(W), brj(W), nb(W);
        std::vector<T> best(W), blkT;
        constexpr bool lin = GM == GapModel::Linear;
        const bool soft = grad_mode_ == GradMode::Soft;
        std::vector<double> slogz, scnt, sgap;
        std::vector<int> sok;
        SoftGroup<SFx> sg;
        const bool soft_ok = soft && sg.weights(params, s_.soft_temperature, lin);
        const size_t nn = static_cast<size_t>(params.matrix.size()) * params.matrix.size();
        const size_t na = static_cast<size_t>(params.matrix.size());
        if (!soft) cast_block_(params, blkT);   // params are fixed for the call: once per worker
        const StreamPrep pp(params);            // an integer T: prepared once, for every set_problem below
        // Tracked lanes: each lane's effective tracks, its TrackJob (hard / none) or soft rows.
        std::vector<std::vector<uint16_t>> lt(W), lg(W);
        std::vector<TrackJob<T>> tj(W);
        std::vector<std::vector<uint32_t>> lrs(W);
        std::vector<std::vector<SFx>> lrw(W);
        std::vector<const uint32_t*> lrsp(W);
        std::vector<const SFx*> lrwp(W);
        auto own = [&](size_t i) {
            stream_one_(al[0], problems, i, alpha, params, band, buf, ae[0], be[0], scores, local_grad, st, pp);
        };
        const size_t G = groups.size(), tasks = G + other.size();
        for (size_t t; (t = idx.fetch_add(1, std::memory_order_relaxed)) < tasks; ) {
            if (t >= G) { own(other[t - G]); continue; }
            const auto [s, e] = groups[t];
            const size_t real = e - s;
            if (soft && !soft_ok) {
                for (size_t k = s; k < e; ++k) own(elig[k]);   // weights out of range: each lane its own path
                continue;
            }
            int M = 0, n = 0;
            bool ragged = false;
            for (int l = 0; l < W; ++l) {
                const size_t lr = std::min<size_t>(l, real - 1);   // spare lanes repeat the last
                if (static_cast<size_t>(l) == lr) {
                    const size_t i = elig[s + lr];
                    stream_encode_(alpha, problems[i].seq_a, ae[l], i, 'a');
                    stream_encode_(alpha, problems[i].seq_b, be[l], i, 'b');
                    if (trk) effective_tracks_(st.track(i), st.gap_track(i), ae[l].size(), lt[l], lg[l]);
                }
                a[l] = ae[lr].data(); b[l] = be[lr].data();
                m[l] = static_cast<int>(ae[lr].size());
                nb[l] = static_cast<int>(be[lr].size());
                M = std::max(M, m[l]);
                n = std::max(n, nb[l]);
                ragged |= nb[l] != nb[0];
            }
            const size_t gstride = ragged ? static_cast<size_t>(n) + 1 : 0;
            if (soft) {
                if (trk) {
                    bool fin = true;
                    for (int l = 0; l < W; ++l) {
                        const size_t lr = std::min<size_t>(l, real - 1);
                        if (static_cast<size_t>(l) == lr)
                            fin &= soft_rows_of_(ae[l], lt[l], lg[l], params, s_.soft_temperature, lrs[l], lrw[l]);
                        lrsp[l] = lrs[lr].data(); lrwp[l] = lrw[lr].data();
                    }
                    if (!fin) { for (size_t k = s; k < e; ++k) own(elig[k]); continue; }
                }
                const size_t ccnt = trk ? static_cast<size_t>(M) * na : nn;
                const size_t cgap = trk ? 4 * (static_cast<size_t>(M) + 1) : 4;
                slogz.resize(W); scnt.resize(W * ccnt); sgap.resize(W * cgap); sok.resize(W);
                sg.run(K, n, M, W, a.data(), m.data(), b.data(), ragged ? nb.data() : nullptr,
                       (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0), slogz.data(), scnt.data(), sgap.data(),
                       sok.data(), nullptr, trk ? lrsp.data() : nullptr, trk ? lrwp.data() : nullptr);
                for (size_t l = 0; l < real; ++l) {
                    const size_t i = elig[s + l];
                    if (!sok[l]) { own(i); continue; }
                    scores[i] = slogz[l] * s_.soft_temperature;
                    if (trk) {
                        add_rows_(local_grad, ae[l], lt[l], lg[l], scnt.data() + l * ccnt, sgap.data() + l * cgap);
                        continue;
                    }
                    double* g = local_grad.matrix.data();
                    for (size_t k = 0; k < nn; ++k) g[k] += scnt[l * nn + k];
                    local_grad.gap_open_a += sgap[l * 4 + 0]; local_grad.gap_extend_a += sgap[l * 4 + 1];
                    local_grad.gap_open_b += sgap[l * 4 + 2]; local_grad.gap_extend_b += sgap[l * 4 + 3];
                }
                continue;
            }
            if constexpr (AB == AlignBand::Full) {
                if (grad_mode_ == GradMode::None && has_inter_score_(K)) {
                    if (!inter_score_ok<T>(na, M, n, GM == GapModel::Affine, score_gate_mode_(), s_.n_threads == 1, K.level)) {   // short pairs only
                        for (size_t l = 0; l < real; ++l) own(elig[s + l]);
                        continue;
                    }
                    // Score only: one row per table, no adopt / traceback.
                    InterJobT<T> job{};
                    job.a = a.data(); job.m = m.data(); job.b = b.data(); job.n = n; job.M = M;
                    job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
                    if (ragged) job.nb = nb.data();
                    set_inter_params_(job, params, blkT);
                    if (trk) {
                        for (int l = 0; l < W; ++l) {
                            const size_t lr = std::min<size_t>(l, real - 1);
                            if (static_cast<size_t>(l) == lr) {
                                al[l].set_problem(ae[l], be[l], params, band, {}, lt[l], lg[l], pp.st(), pp.gp(), pp.ibp());
                                al[l].track_job(tj[l]);
                            } else {
                                tj[l] = tj[lr];
                            }
                        }
                        job.tr = tj.data();
                    }
                    wire_inter_rows_(job, buf, static_cast<size_t>(n + 1) * W);
                    job.best = best.data();
                    run_inter_score_(K, job);
                    for (size_t l = 0; l < real; ++l) scores[elig[s + l]] = static_cast<double>(best[l]);
                    continue;
                }
            }
            if constexpr (AB == AlignBand::GuideBanded) {
                blo.assign(static_cast<size_t>(M + 1) * W, 1);
                bhi.assign(static_cast<size_t>(M + 1) * W, 0);
                ulo.assign(M + 1, n + 1); uhi.assign(M + 1, 0);
                std::fill(bri.begin(), bri.end(), 0); std::fill(brj.begin(), brj.end(), 0);
            }
            for (size_t l = 0; l < real; ++l) {
                if (trk) {
                    al[l].set_problem(ae[l], be[l], params, band, problems[elig[s + l]].guide_j, lt[l], lg[l],
                                      pp.st(), pp.gp(), pp.ibp());
                    al[l].track_job(tj[l]);
                } else {
                    al[l].set_problem(ae[l], be[l], params, band, problems[elig[s + l]].guide_j, {}, {},
                                      pp.st(), pp.gp(), pp.ibp());
                }
                if constexpr (AB == AlignBand::GuideBanded)
                    al[l].banded_lane_rows(W, static_cast<int>(l), M, blo.data(), bhi.data(),
                                           ulo.data(), uhi.data(), bri[l], brj[l]);
            }
            InterJobT<T> job{};
            job.a = a.data(); job.m = m.data(); job.b = b.data(); job.n = n; job.M = M;
            job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
            if (ragged) job.nb = nb.data();
            if (trk) {
                for (size_t l = real; l < static_cast<size_t>(W); ++l) tj[l] = tj[real - 1];
                job.tr = tj.data();
            }
            set_inter_params_(job, params, blkT);
            wire_inter_tables_(job, buf, M, n, static_cast<size_t>(W), one_table_max_(K));
            job.best = best.data(); job.best_i = bi.data(); job.best_j = bj.data();
            if constexpr (AB == AlignBand::GuideBanded) {
                job.blo = blo.data(); job.bhi = bhi.data();
                job.ulo = ulo.data(); job.uhi = uhi.data();
                job.bri = bri.data(); job.brj = brj.data();
            }
            run_inter_fill_(K, job);
            for (size_t l = 0; l < real; ++l) {
                const size_t i = elig[s + l];
                al[l].adopt_interleaved(buf, W, static_cast<int>(l), best[l], bi[l], bj[l], gstride);
                scores[i] = al[l].score();
                if (grad_mode_ == GradMode::Hard) al[l].hard_grad(buf, local_grad);
            }
        }
    }

public:
private:
    // ── Per-pair state ───────────────────────────────────────────────────────
    enum : uint8_t {
        kPath = 1,         // a guide exists (banded_grad may run)
        kScore = 2,        // score_ is current
        kGrad = 4,         // grad_ is current
        kPending = 8,      // lazy soft guide not computed yet
        kLastBanded = 16,  // the cached results came from a banded DP
        kStored = 32,      // path_ holds the current alignment
        kF32Refused = 64,  // the soft pass refused float32 under the current params,
                           // temperature and precision: later calls run it in double directly
        kLazy = 128,       // with kPending: a "lazy" soft guide, under the params current at
                           // resolution; without it a pending guide belongs to gparams_.
                           // finish_ drops it (batch_soft_defer.inl marks a soft call's pairs
                           // with it to see which ones the call finished)
    };
    void forget_f32_refusals_() noexcept {
        for (auto& f : flags_) f &= static_cast<uint8_t>(~kF32Refused);
        f32_back_.clear();
    }
    // set_params() of a float32 soft batch: clears what a params change invalidates, but a
    // pair's float32 refusal is BACKED OFF, not forgotten.  New params usually refuse the
    // same pairs (the bound is about how diffuse the pair's mass is), and a refused attempt
    // costs a good part of a pass: a training loop over a refusing batch paid it for every
    // pair at every step, 1.3-2.3x the double batch's step (nighthaven, protein L500-L2000,
    // cheap linear gaps).  Per pair, f32_back_[i] = fails << 5 | rem: a pair refused at a
    // trial keeps its mark through the next 2^fails - 1 calls of set_params() (1, 3, 7, 15,
    // 31), is tried again under the params after those, and forgets its history the first
    // time float32 holds.  Deterministic: a pair's precision depends on its own data and the
    // call history only.  Results under the mark are the double pass's.
    void f32_backoff_() {
        const uint8_t drop = static_cast<uint8_t>(~(kScore | kGrad | kStored));
        if (f32_back_.empty()) {
            bool any = false;
            for (const uint8_t f : flags_) any |= (f & kF32Refused) != 0;
            if (!any) { for (auto& f : flags_) f &= drop; return; }
            f32_back_.assign(flags_.size(), 0);
        }
        for (size_t i = 0; i < flags_.size(); ++i) {
            uint8_t f = flags_[i] & drop;
            uint8_t& b = f32_back_[i];
            if (f & kF32Refused) {
                unsigned fails = b >> 5, rem = b & 31u;
                if (rem > 0) {
                    if (--rem == 0) f &= static_cast<uint8_t>(~kF32Refused);   // the next call tries float32
                } else {                                                       // refused at a trial
                    if (fails < 5) ++fails;
                    rem = (1u << fails) - 1;
                }
                b = static_cast<uint8_t>(fails << 5 | rem);
            } else {
                b = 0;
            }
            flags_[i] = f;
        }
    }
    // A stored pair's forward-backward: float32 unless the pair refused it before
    // (kF32Refused), and a refusal remembered.  Deterministic: the pair's path depends on
    // its own data and the call history, not on which thread ran what (a batch-wide
    // refusal count once made it depend on thread timing).
    template<class Al>
    void fwdbwd_(size_t i, Al& al, DpBuffer& buf) {
        const bool f32 = soft_f32_() && !(flags_[i] & kF32Refused);
        al.set_soft_f32(f32);
        al.set_soft_ckpt_shared(std::min<size_t>(static_cast<size_t>(s_.n_threads), size()) >= kSoftCkptMinWorkers);
        al.compute_forward_back(buf);
        if (f32 && s_.soft_impl != SoftImpl::Log && !al.soft_f32_used()) flags_[i] |= kF32Refused;
    }
    // The batch's own copy of its params, with what a tracked batch prepares from it
    // once: its gap fields cast to T, 4 per set (setup_tracks_ reads them), and (float32,
    // K > 1) its whole matrix stack cast to T (the Aligner would otherwise cast K matrices
    // per pair).  Shared: the pending guides' params (gparams_) may be the current ones.
    // An integer T prepares every params ONCE here (nw_int_prepare: checked casts of
    // the whole stack and every set's gaps, and step_max), tracked or not, so a
    // non-integral parameter raises at construction / set_params() and no pair repeats
    // the checks.
    // The inter-pair fills at half the lane width (int32 -> int16, int64 -> int32; see
    // "Inter-pair groups at the narrower type" below): NI is that type, T itself where
    // there is none (unused then).
    // Floating T ("Float narrowing", aligner.hpp): a batch whose parameters are all integers
    // runs the same groups at int16, under the same rule; its preparation is OwnedParams::fp.
    static constexpr bool kFloatNarrow = std::is_floating_point_v<T>;
    static constexpr bool kNarrowInter = std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t> || kFloatNarrow;
    using NI = std::conditional_t<kFloatNarrow, std::int16_t,
                                  std::conditional_t<kNarrowInter, nw_int_narrower_t<T>, T>>;
    struct NoFloatPrep {};
    using NarrowAl = Aligner<GM, AM, AlignBand::Full, NI>;
    struct OwnedParams {
        AlignParams p;
        std::vector<T> stack, gaps;
        NwIntBound<T> ib;     // integer T: the bound facts (nw_int_prepare); step_max -1 = not prepared
        // kNarrowInter, untracked, every parameter within NI's cap: the block in NI and the
        // bound facts in NI (nprepared); otherwise empty and not prepared.
        // (mutable: floating T fills them in float_prep(), below)
        mutable std::vector<NI> nstack;
        mutable NwIntBound<NI> nib;
        // Floating T: the params as integers (int32 for Aligner::narrow_viterbi_; nstack / nib
        // at int16 for the groups, when they fit), prepared at most once, on first demand: a
        // batch that never asks (soft, tracked, a small standalone pair) pays nothing.  Thread
        // safe by the state word: a second thread arriving meanwhile gets "not ready" and its
        // pair runs unnarrowed, which is the same result.
        [[no_unique_address]] mutable std::conditional_t<kFloatNarrow, NwFloatPrep, NoFloatPrep> fp;
        const T* stack_or_null() const noexcept { return stack.empty() ? nullptr : stack.data(); }
        bool nprepared() const noexcept { return nib.prepared(); }
        // 2 ready, 3 refused, 0 / 1 not (yet) known.  `may_try`: prepare now if untried.
        int float_prep(bool may_try) const noexcept {
            if constexpr (kFloatNarrow) {
                int st = fp.state.load(std::memory_order_acquire);
                if (st != 0 || !may_try) return st;
                if (!fp.state.compare_exchange_strong(st, 1, std::memory_order_acq_rel)) return st;
                bool ok = false;
                try {
                    ok = p.num_sets() == 1 && nw_float_int_prepare(p, fp.blk, fp.gaps, fp.nb);
                    if (ok && nw_int_bound_narrow(fp.nb, nib)) {
                        nstack.resize(fp.blk.size());
                        for (size_t k = 0; k < fp.blk.size(); ++k) nstack[k] = static_cast<NI>(fp.blk[k]);
                    }
                } catch (...) { ok = false; nib = NwIntBound<NI>{}; }
                fp.state.store(ok ? 2 : 3, std::memory_order_release);
                return ok ? 2 : 3;
            } else {
                (void)may_try; return 3;
            }
        }
    };
    // Whether this batch is large enough to prepare its params (the preparation reads the
    // whole matrix: a standalone short pair would pay more than it gains).
    bool float_prep_pays_(const OwnedParams& o) const noexcept {
        const size_t nn = static_cast<size_t>(o.p.matrix.size()) * o.p.matrix.size();
        return size() != 0 && ca_.size() * cb_.size() >= kFloatNarrowCellsPerEntry * nn * size();
    }
    // Floating T with integral parameters, score only, alphabets over 8: a pair that no int16
    // group takes runs T's shared score kernel up to this many cells, and its OWN score above
    // -- the float route's integer kernels, which beat the shared floating kernel from a
    // length far below T's own gate (inter_score_ok<T>, measured against the floating own
    // kernel).  For an integer T the own score is the narrowed kernel at every size.  Own /
    // shared time, protein, 1 thread: solace AVX-512 float32 L40 0.44-0.53, L60 0.60, L80
    // 0.73-0.77, L100 0.91-0.98, L120 1.11-1.22 (L300 2.6); double L40 0.57-0.62, L60 0.87-0.93,
    // L80 1.11-1.22.  nighthaven AVX2 float32 L40 0.74-0.85 (solace), L60 0.88-0.92, L80
    // 1.13-1.22, L100 1.4-1.5; double L50 0.90-0.96, L60 1.25-1.33.  nighthaven at sse4 float32
    // L30 0.44-0.47, L40 0.50-0.53, L50 0.69-0.78, L60 0.93-1.04, L80 1.14-1.23; double L30
    // 0.81, L40 0.91-0.93, L50 1.00.  NEON unmeasured (narrowing is off there): the SSE values.
    // Re-set 2026-12-27, the own score now the int32 class's (Aligner::float_score_narrow_),
    // own / shared: AVX2 float32 L40 0.90-0.96, L50 0.91-1.04, L60 1.20-1.34 (3100 cells);
    // double L30 1.00, L40 1.09-1.18, L50 1.38-1.57 (1300); sse4 float32 L30 0.76-0.82, L40
    // 0.92-1.02, L50 1.10-1.22 (2000); double L30 1.31-1.34 affine, 1.00 linear (0).
    // solace AVX-512 (1 / 8 threads): float32 L70 0.77-0.89, L80 0.87-1.04, L100 1.04-1.25
    // (8000 cells); double L40 0.82-0.93, L50 0.81-1.05, L60 1.01-1.34 (3100).
    static size_t float_shared_score_cells_(int level) noexcept {
        if constexpr (kFloatNarrow) {
            static const int64_t env = env_nonneg_int("NWGRAD_FLOAT_SHARED_SCORE_CELLS");   // measuring
            if (env >= 0) return static_cast<size_t>(env);
#if !(defined(__aarch64__) || defined(_M_ARM64))
            if (level == static_cast<int>(SimdLevel::Avx512)) return sizeof(T) == 4 ? 8000 : 3100;
            if (level == static_cast<int>(SimdLevel::Avx2)) return sizeof(T) == 4 ? 3100 : 1300;
#endif
            (void)level;
            return sizeof(T) == 4 ? 2000 : 0;
        }
        (void)level;
        return 0;
    }
    // ... and the plan's two questions about such a pair (rows plans, alphabets over 8): may it
    // join an int16 group (only if NI's score gate would take it alone: a refused group runs
    // its pairs in a row on one worker), and, left out, does it run its own score.
    static constexpr ScoreGateMode score_gate_mode_() noexcept {   // inter_score_ok's mode
        return AM == AlignMode::Local ? ScoreGateMode::Local : AM == AlignMode::Glocal ? ScoreGateMode::Glocal : ScoreGateMode::Global;
    }
    bool float_rows_narrow_ok_(size_t i, int nbackend, bool rows) const noexcept {
        if constexpr (kFloatNarrow) {
            if (!rows || alpha_->size() <= 8) return true;
            return inter_score_ok<NI>(alpha_->size(), static_cast<int>(len_a(i)), static_cast<int>(len_b(i)),
                                      GM == GapModel::Affine, score_gate_mode_(), s_.n_threads == 1, nbackend);
        } else { (void)i; (void)nbackend; (void)rows; return true; }
    }
    bool float_rows_own_(size_t i, int level, bool rows) const noexcept {
        if constexpr (kFloatNarrow)
            return rows && (len_a(i) + 1) * (len_b(i) + 1) >
                               (alpha_->size() > 8 ? float_shared_score_cells_(level) : float_shared_small_cells_(level));
        else { (void)i; (void)level; (void)rows; return false; }
    }
    // The same question for alphabets of up to 8 letters: the cells up to which a pair the
    // int16 groups left -- too few pairs of its length to fill one, the usual case of a small
    // batch -- keeps T's shared score kernel.  Above, its own score, which narrows; before
    // this rule it ran in a floating group at any size.  Batches of 3/4 of T's lanes (no
    // int16 group forms), exact L x L, 1 thread, floating group / own fill, 2026-12-27,
    // related and unrelated alike:
    //   AVX2 float32 (6 pairs), Global and Glocal: affine L60 1.01, L80 0.76, L100 0.68, L200
    //     0.44, L300 0.36-0.39; linear L60 1.18, L80 0.85, L200 0.40.  Local leaves by its own
    //     cap from L60 (L40 1.14-1.37).  double (3 pairs): L40 0.77-0.92, L100 0.35-0.38, L200
    //     0.22.
    //   AVX-512 float32 (12 pairs): Global / Glocal affine L60 1.16, L80 0.96, L100 0.82, L200
    //     0.48, L300 0.32-0.39; linear L100 1.24, L130 0.97, L200 0.70, L300 0.37-0.53; Local
    //     affine L60 1.08, L80 0.89, L300 0.37; linear L80 1.08, L100 0.90, L300 0.40.  double
    //     (6 pairs): Global affine L40 1.02, L60 0.63, L300 0.16-0.19; linear L40 1.60, L60
    //     1.00, L80 0.80, L300 0.19-0.27; Local affine L40 0.93; linear L40 1.19, L60 0.70.
    //   SSE4 (nighthaven, 3 pairs of 4 float lanes): 0.57-0.78 at L40 in every mode, falling
    //     to 0.34.
    size_t float_shared_small_cells_(int level) const noexcept {
        if constexpr (kFloatNarrow) {
            static const int64_t env = env_nonneg_int("NWGRAD_FLOAT_SHARED_SMALL_CELLS");   // measuring
            if (env >= 0) return static_cast<size_t>(env);
            const bool aff = GM == GapModel::Affine, loc = AM == AlignMode::Local, f32 = sizeof(T) == 4;
#if !(defined(__aarch64__) || defined(_M_ARM64))
            if (level == static_cast<int>(SimdLevel::Avx512))
                return f32 ? (aff ? (loc ? 5000 : 6000) : (loc ? 8500 : 16000))
                           : (aff ? (loc ? 1000 : 2400) : (loc ? 2400 : 3000));
            if (level == static_cast<int>(SimdLevel::Avx2)) return f32 ? (loc ? 2600 : 5000) : 1000;
#endif
            (void)level; (void)aff; (void)loc; (void)f32;
            return 1000;
        }
        (void)level;
        return 0;
    }
    // Floating T with integral parameters, Global, score only, alphabets of up to 8 letters:
    // a pair past int16's quarter rule cannot join an int16 group, and used to fall through
    // to T's floating groups, while its own score still narrows (int16's saturating regime,
    // the proving tier).  DNA +2 / -3 with 5 + 2k leaves the quarter rule at ~L550: float
    // groups / own fill at L620, L1000, L1500, unrelated pairs, 1 thread: nighthaven AVX2
    // 0.46, 0.44, 0.43 (6 threads 0.43, 0.42, 0.34), solace AVX-512 0.57, 0.51, 0.49; related
    // 0.50-0.28.  x86 (AArch64 has the float route off).
    bool float_past_bound_own_(size_t i, bool rows) const noexcept {
#if !(defined(__aarch64__) || defined(_M_ARM64))
        if constexpr (kFloatNarrow && AM == AlignMode::Global)
            return rows && alpha_->size() <= 8 && !narrow_holds_(i) && own_narrow_holds_(i);
#endif
        (void)i; (void)rows; return false;
    }
    // Floating T, linear gaps: a pair the narrow groups left keeps T's shared fill where that
    // beats its own narrowed fill -- float32's 16 lanes on AVX-512, alphabets over 8, up to
    // ~L110 (solace, protein linear path, narrowed own / shared: L80 0.83, L100 0.90, L120
    // 1.03-1.04, L140 1.14; AVX2 1.29-2.5 at every length, double 1.02-3.4 at both levels).
    bool float_linear_keeps_shared_(size_t i, int level) const noexcept {
#if !(defined(__aarch64__) || defined(_M_ARM64))
        if constexpr (kFloatNarrow && GM == GapModel::Linear && sizeof(T) == 4)
            return level == static_cast<int>(SimdLevel::Avx512) && alpha_->size() > 8 &&
                   (len_a(i) + 1) * (len_b(i) + 1) <= 13000;
#endif
        (void)i; (void)level; return false;
    }
    // The verdict to hand a pair's aligner (null: none yet; the aligner decides by itself).
    const NwFloatPrep* float_prep_ptr_(const OwnedParams& o) const noexcept {
        if constexpr (kFloatNarrow) {
            if (tracked_ || !nw_float_narrow_on()) return nullptr;
            return o.float_prep(float_prep_pays_(o)) >= 2 ? &o.fp : nullptr;
        } else {
            (void)o; return nullptr;
        }
    }
    std::shared_ptr<const OwnedParams> own_params_(const AlignParams& p) const {
        auto o = std::make_shared<OwnedParams>(OwnedParams{p, {}, {}, {}, {}, {}, {}});
        if constexpr (nw_is_int<T>) {
            nw_int_prepare<T>(p, p.num_sets(), o->stack, o->gaps, o->ib);
            if constexpr (kNarrowInter)
                if (!tracked_ && p.num_sets() == 1 && nw_int_bound_narrow(o->ib, o->nib)) {
                    o->nstack.resize(o->stack.size());
                    for (size_t k = 0; k < o->stack.size(); ++k) o->nstack[k] = static_cast<NI>(o->stack[k]);
                }
            return o;
        }
        if (!tracked_) return o;   // untracked (and standalone SeqPair): no allocation
        const std::vector<double> all = p.all_gaps();
        o->gaps.assign(all.begin(), all.end());
        if constexpr (!std::is_same_v<T, double>) {
            if (p.num_sets() > 1) {
                const size_t nk = static_cast<size_t>(p.matrix.size()) * p.matrix.size() * p.num_sets();
                o->stack.assign(p.matrix.data(), p.matrix.data() + nk);
            }
        }
        return o;
    }

    BatchSettings s_;
    GradMode grad_mode_;
    TracebackMode tb_resolved_ = TracebackMode::Pointers;

    const Alphabet* alpha_ = nullptr;
    size_t nn_ = 0;
    LazyBuf<uint8_t>     ca_, cb_;          // all pairs' codes, A and B
    std::vector<size_t>  oa_{0}, ob_{0};    // pair i: [oa_[i], oa_[i+1])
    LazyBuf<int>         guide_;            // pair i: m+1 entries at oa_[i] + i
    std::vector<double>  score_;
    std::vector<uint8_t> flags_;
    std::vector<uint8_t> f32_back_;   // float32 soft batches: each pair's refusal backoff (f32_backoff_); empty until a pair refuses
    std::shared_ptr<const OwnedParams> params_;
    // The params the PENDING guides belong to, except kLazy ones (the params current at
    // resolution): the params the last full call scored -- score_only_(), or a soft call
    // under soft_guide "eager" that deferred its guides (batch_soft_defer.inl) -- so a
    // deferred guide is the one the eager path would have stored.  A shared snapshot:
    // set_params() replaces params_ with a new object and this one stays alive, unchanged.
    std::shared_ptr<const OwnedParams> gparams_;
    int kernel_ = kBackendAuto;
    LazyBuf<double>      grad_;             // pair i: gstride() doubles (matrix, 4 gaps); untracked
    // ── Tracks ──
    bool tracked_ = false;
    int  nsets_ = 0;                        // K of the params
    std::vector<uint16_t> tk_;              // tracked: pair i's track at oa_[i]
    std::vector<uint16_t> gk_;              // tracked: pair i's gap track at oa_[i] + i
    // Tracked hard gradients, in one of two stores (settings().track_counts): the summed
    // values are the same, the costs differ.
    // Paths (the default): pair i's moves, 2 bits each (0 diagonal, 1 gap in B, 2 gap in
    // A), in tp_[tpo_[i] ..], at most len_a + len_b of them (a path has no more steps),
    // the path at its END (written from the back: Aligner::hard_path_packed); tps_[i] =
    // {i0, j0, steps, off}: the start cell, the move count and the first move's index.
    // 8 bytes of padding at the end (tpath_grad_'s window).  Replayed per sum.
    std::vector<uint8_t>  tp_;
    std::vector<size_t>   tpo_{0};
    std::vector<std::array<int32_t, 4>> tps_;
    // Counts: pair i's touched fields of the flat K-set layout and their counts (gap
    // fields stand for -count), exactly as many as it has (~10-40 a miRNA pair), counted
    // in the walk (Aligner::hard_fields).  Each WRITER (a worker of one fill call, or the
    // single-pair path's Work) appends its pairs' entries to its own buffer,
    // tcw_[writer]; tcp_[i] says where pair i's are.  A whole-batch fill (score_and_grad,
    // banded_grad) starts a new generation: it recomputes every pair, so every buffer is
    // reused from empty (tcw_used_ counts the writers handed out).  Single-pair
    // recomputes append to their writer and leave the old entries dead; tc_compact_
    // drops them when they outgrow the live ones.
    // An entry is one word, key << 12 | count, while count < 4095 and key < 2^20 (K *
    // (n*n + 4) fields: 2600 sets of a 20-letter alphabet), else three: kTcEscape, key,
    // count (a one-word entry never equals kTcEscape).  Read in order, never indexed.
    static constexpr uint32_t kTcEscape = 0xFFFFFFFFu;
    static constexpr size_t kTcAhead = 16;   // pairs prefetched ahead in the sum (8-32: the same)
    // n, off: in words; esc: whether any entry is escaped (else n entries, one word each)
    struct TRef { uint32_t w = 0, n = 0, gen = 0, esc = 0; uint64_t off = 0; };
    std::deque<std::vector<uint32_t>> tcw_;    // (a deque: a buffer never moves)
    std::vector<TRef>     tcp_;
    size_t   tcw_used_ = 0;
    uint32_t tc_gen_ = 1;
    size_t   tc_dead_ = 0;   // dead entries in the single-pair writer's buffer
    // Tracked soft gradients: pair i's per-row record (Aligner::soft_record_counts / _gaps)
    // at sr_[sro_[i] ..]: len_a*n counts, then 4*(len_a+1) gap fields.
    std::vector<double>   sr_;
    std::vector<size_t>   sro_{0};
    // Stored paths (keep_paths): run-length ops, (type << 30) | length, type 0 = both
    // advance, 1 = gap in B (A advances), 2 = gap in A; and the cell the path ends at.
    std::vector<std::vector<uint32_t>> path_;
    std::vector<std::array<int, 2>>    path_end_;

    size_t gstride() const noexcept { return nn_ + 4; }
    int* guide_ptr_(size_t i) noexcept { return guide_.data() + oa_[i] + i; }
    const int* guide_ptr_(size_t i) const noexcept { return guide_.data() + oa_[i] + i; }
    double* grad_ptr_(size_t i) noexcept { return grad_.data() + i * gstride(); }

    std::string decode_(std::span<const uint8_t> c) const {
        std::string s(c.size(), '\0');
        for (size_t k = 0; k < c.size(); ++k) s[k] = alpha_->symbol_at(c[k]);
        return s;
    }
    void set_flag_(size_t i, uint8_t f, bool on) noexcept {
        flags_[i] = on ? static_cast<uint8_t>(flags_[i] | f) : static_cast<uint8_t>(flags_[i] & ~f);
    }

    void check_stored_(size_t i) const {
        if (!path_valid(i))
            throw std::logic_error("nwgrad: alignment not computed; call align() first");
        if (!path_stored(i))
            throw std::logic_error(
                "nwgrad: stored path unavailable; use align(keep_paths=True) or banded_align(keep_paths=True)");
    }
    std::pair<int, int> path_start_(size_t i) const {
        int x = path_end_[i][0], y = path_end_[i][1];
        for (uint32_t op : path_[i]) {
            const uint32_t t = op >> 30, len = op & 0x3fffffffu;
            if (t != 2) x -= static_cast<int>(len);
            if (t != 1) y -= static_cast<int>(len);
        }
        return {x, y};
    }
    void check_all_grads_() const {
        if (grad_mode_ == GradMode::None)
            throw std::logic_error("nwgrad: grad_mode is None; construct with Hard or Soft to enable gradients");
        for (size_t i = 0; i < size(); ++i)
            if (!grad_valid(i))
                throw std::logic_error("nwgrad: gradient not computed; call score_and_grad() or banded_grad() first");
    }
    void check_sets_(const AlignParams& params) const {
        if (params.num_sets() != nsets_)
            throw std::invalid_argument(
                "nwgrad: set_params() cannot change the number of parameter sets (" +
                std::to_string(nsets_) + " -> " + std::to_string(params.num_sets()) + ")");
    }
    // Every pair's track of `t` (want(k) entries each, or empty: the default) against
    // K sets: the lengths per pair (a flat buffer's are its offsets'), the values in one
    // pass over all of them; the per-pair search only names an offender.
    template <class Want>
    static void check_tracks_(const PairTracks& t, Want&& want, int K, const char* what) {
        if (!t) return;
        for (size_t k = 0; k < t.size(); ++k) {
            const auto r = t[k];
            if (!r.empty() && r.size() != want(k)) check_track_(r, want(k), K, k, what);
        }
        if (t.max_entry() < K) return;
        for (size_t k = 0; k < t.size(); ++k)
            if (!t[k].empty()) check_track_(t[k], want(k), K, k, what);
    }
    static void check_track_(std::span<const uint16_t> t, size_t want, int K, size_t pair,
                             const char* what) {
        if (t.size() != want)
            throw std::invalid_argument(
                "nwgrad: pair " + std::to_string(pair) + ": " + what + " has " + std::to_string(t.size()) +
                " entries, expected " + std::to_string(want) +
                (std::string(what) == "track" ? " (one set per residue of A)" : " (one per DP row 0..len(A))"));
        for (size_t r = 0; r < t.size(); ++r)
            if (t[r] >= K)
                throw std::invalid_argument(
                    "nwgrad: pair " + std::to_string(pair) + ": " + what + "[" + std::to_string(r) + "] = " +
                    std::to_string(t[r]) + " is not a parameter set (params has " + std::to_string(K) + ")");
    }
    // Both hard stores emptied (their memory freed).  A new generation: no counts entry,
    // nor a Work's writer, from before survives.
    void reset_hard_store_() {
        std::vector<uint8_t>().swap(tp_);
        tpo_.assign(1, 0);
        std::vector<std::array<int32_t, 4>>().swap(tps_);
        tcw_.clear();
        std::vector<TRef>().swap(tcp_);
        ++tc_gen_;
        tcw_used_ = 0;
        tc_dead_ = 0;
    }
    // A tracked batch's gradient store, sized for every pair: path or count slots (hard)
    // or record slots (soft).  Called on an empty store (construction, a reset).
    void size_grad_store_() {
        const size_t N = size();
        if (grad_mode_ == GradMode::Soft) {
            const size_t na = static_cast<size_t>(alpha_->size());
            sro_.reserve(N + 1);
            for (size_t i = 0; i < N; ++i)
                sro_.push_back(sro_.back() + len_a(i) * na + 4 * (len_a(i) + 1));
            sr_.assign(sro_.back(), 0.0);
            return;
        }
        if (grad_mode_ != GradMode::Hard) return;
        if (s_.track_counts) {
            tcp_.resize(N);
            return;
        }
        tpo_.reserve(N + 1);
        for (size_t i = 0; i < N; ++i)
            tpo_.push_back(tpo_.back() + (len_a(i) + len_b(i) + 3) / 4);
        tp_.assign(tpo_.back() + 8, 0);   // + 8: tpath_grad_ reads the moves 8 bytes at a time
        tps_.assign(N, {0, 0, 0, 0});
    }
    void store_srec_(size_t i, const std::vector<double>& cnt, const std::vector<double>& gaps) {
        double* d = sr_.data() + sro_[i];
        std::copy(cnt.begin(), cnt.end(), d);
        std::copy(gaps.begin(), gaps.end(), d + cnt.size());
    }
    // Pair i's path (and with gj its guide), packed into its slot.
    template <class Al, class Mv = NoMoves>
    void store_tpath_(size_t i, const Al& al, const DpBuffer& buf, std::vector<int>* gj, Mv&& mv = Mv{}) {
        uint8_t* d = tp_.data() + tpo_[i];
        const int cap = static_cast<int>(len_a(i) + len_b(i));
        std::memset(d, 0, (static_cast<size_t>(cap) + 3) / 4);
        int i0 = 0, j0 = 0;
        const int off = al.hard_path_packed(buf, d, cap, i0, j0, gj, mv);
        tps_[i] = {i0, j0, cap - off, off};
    }
    struct Work;   // (below: a worker's state)
    // A whole-batch hard fill begins (it recomputes every pair): a new generation, every
    // writer buffer reused from empty, and no pair's gradient valid until it is stored.
    void tc_begin_full_() {
        if (!tracked_ || grad_mode_ != GradMode::Hard || !s_.track_counts) return;
        ++tc_gen_;
        tcw_used_ = 0;
        tc_dead_ = 0;
        for (auto& f : flags_) f &= static_cast<uint8_t>(~kGrad);
    }
    static std::mutex& tc_mutex_() { static std::mutex m; return m; }
    // Work w's buffer for this generation (handed out under a lock: workers start
    // concurrently).
    std::vector<uint32_t>& tc_writer_(Work& w) {
        if (w.tcbuf && w.tcgen == tc_gen_) return *w.tcbuf;
        std::lock_guard<std::mutex> lk(tc_mutex_());
        const size_t idx = tcw_used_++;
        if (idx == tcw_.size()) tcw_.emplace_back();
        tcw_[idx].clear();
        w.tcbuf = &tcw_[idx];
        w.tcw = static_cast<uint32_t>(idx);
        w.tcgen = tc_gen_;
        return *w.tcbuf;
    }
    // Pair i's hard gradient (and with gj its guide) from the DP `al` just ran: counted
    // field by field along the traceback walk, then appended to w's buffer.
    template <class Al, class Mv = NoMoves>
    void store_tcounts_(size_t i, const Al& al, const DpBuffer& buf, std::vector<int>* gj, Work& w,
                        Mv&& mv = Mv{}) {
        Touched& t = w.tc;
        t.begin(kstride_(), 2 * (len_a(i) + len_b(i)) + 2);
        uint32_t* keys = t.keys.data();
        uint32_t* slot = t.slot.data();
        size_t nk = 0;
        al.hard_fields(buf, [&](uint32_t k) { if (slot[k]++ == 0) keys[nk++] = k; }, gj, mv);
        std::vector<uint32_t>& out = tc_writer_(w);
        const uint64_t off = out.size();
        uint32_t esc = 0;
        for (size_t q = 0; q < nk; ++q) {
            const uint32_t k = keys[q], c = slot[k];
            slot[k] = 0;
            if (c < 4095u && k < (1u << 20)) out.push_back(k << 12 | c);
            else { out.push_back(kTcEscape); out.push_back(k); out.push_back(c); esc = 1; }
        }
        TRef& r = tcp_[i];
        const bool solo = &w == solo_.get();
        if (solo && r.gen == tc_gen_ && r.w == w.tcw) tc_dead_ += r.n;   // overwritten in place
        r = {w.tcw, static_cast<uint32_t>(out.size() - off), tc_gen_, esc, off};
        if (solo && tc_dead_ > 4096 && tc_dead_ * 2 > out.size()) tc_compact_(w);
    }
    // Drop the dead entries of w's buffer (the single-pair writer's: only it overwrites).
    void tc_compact_(Work& w) {
        std::vector<uint32_t>& b = *w.tcbuf;
        std::vector<uint32_t> nb;
        nb.reserve(b.size() - tc_dead_);
        for (TRef& r : tcp_) {
            if (r.gen != tc_gen_ || r.w != w.tcw) continue;
            const uint64_t off = nb.size();
            nb.insert(nb.end(), b.begin() + static_cast<std::ptrdiff_t>(r.off),
                      b.begin() + static_cast<std::ptrdiff_t>(r.off + r.n));
            r.off = off;
        }
        b.swap(nb);
        tc_dead_ = 0;
    }
    // Pair i's hard gradient (and with gj its guide) from the DP `al` just ran, into the
    // batch's store.
    template <class Al, class Mv = NoMoves>
    void store_hard_(size_t i, const Al& al, const DpBuffer& buf, std::vector<int>* gj, Work& w,
                     Mv&& mv = Mv{}) {
        if (s_.track_counts) store_tcounts_(i, al, buf, gj, w, mv);
        else                 store_tpath_(i, al, buf, gj, mv);
    }
    // One pair's gradient, sparse: the first n entries of keys / vals are the fields it
    // touches (in first-touch order) and their values.  `slot` has one entry per field of
    // the flat K-set layout and is left all-zero again after each pair; while a pair is
    // gathered it holds a hard path's or walk's COUNT per field (tpath_grad_ / end_counts,
    // store_tcounts_), or a soft block's position + 1 at the block's first field
    // (add_block / end_blocks).
    struct Touched {
        std::vector<uint32_t> keys, slot;
        std::vector<double> vals;
        size_t n = 0;
        void begin(size_t nfields, size_t maxkeys) {
            if (slot.size() < nfields) slot.assign(nfields, 0);
            if (keys.size() < maxkeys) { keys.resize(maxkeys); vals.resize(maxkeys); }
            n = 0;
        }
        // The counts as values, negative from field `neg` on (the gap fields: the sign
        // bit set, no branch — the two kinds interleave unpredictably).
        void end_counts(uint32_t neg) {
            for (size_t q = 0; q < n; ++q) {
                const uint32_t k = keys[q];
                const double c = static_cast<double>(slot[k]);
                vals[q] = std::bit_cast<double>(std::bit_cast<uint64_t>(c) |
                                                (static_cast<uint64_t>(k >= neg) << 63));
                slot[k] = 0;
            }
        }
        // `len` values onto the fields k0.. (the layout's blocks are disjoint, and a block
        // always comes with the same k0 and len).
        void add_block(uint32_t k0, const double* v, uint32_t len) {
            uint32_t& sl = slot[k0];
            if (sl) {
                double* d = vals.data() + (sl - 1);
                for (uint32_t q = 0; q < len; ++q) d[q] += v[q];
                return;
            }
            sl = static_cast<uint32_t>(n + 1);
            for (uint32_t q = 0; q < len; ++q) { keys[n + q] = k0 + q; vals[n + q] = v[q]; }
            n += len;
        }
        void end_blocks() { for (size_t q = 0; q < n; ++q) slot[keys[q]] = 0; }
    };
    // Pair i's hard gradient from its stored path, sparse into `t`: every field of the
    // flat K-set layout it touches — the matrix stack first (set*n*n + a*n + b), then the
    // gaps (K*n*n + 4*set + field) — with the walk gradient's counts (gap fields negative).
    // `counts_only`: leave the counts in t.slot (t.keys / t.n listing them) for the caller
    // to turn into values (the weighted sum's scale_counts_), else t.vals.
    // Linear paths are replayed by row entries (tpath_grad_linear_).  On glocal miRNA
    // pairs (mostly diagonal paths) that costs more instructions than the runs below but
    // less time: weighted_grad 23.7 -> 21.3 ms per 100k pairs (cudak), the mispredicts
    // being the cost; a gate sending such paths to the runs measured 23.1.
    void tpath_grad_(size_t i, Touched& t, bool counts_only = false) const {
        if constexpr (GM == GapModel::Linear) { tpath_grad_linear_(i, t, counts_only); return; }
        const auto ca = codes_a(i), cb = codes_b(i);
        const auto tk = track(i), gk = gap_track(i);
        const size_t na = static_cast<size_t>(alpha_->size());
        const size_t gbase = static_cast<size_t>(nsets_) * nn_;
        const uint8_t* d = tp_.data() + tpo_[i];
        size_t r = static_cast<size_t>(tps_[i][0]), c = static_cast<size_t>(tps_[i][1]);
        const int steps = tps_[i][2], off = tps_[i][3];
        t.begin(kstride_(), 2 * static_cast<size_t>(steps) + 1);
        uint32_t* keys = t.keys.data();
        uint32_t* slot = t.slot.data();
        size_t n = 0;
        auto one = [&](uint32_t key, uint32_t cnt) { keys[n] = key; n += slot[key] == 0; slot[key] += cnt; };
        // By runs of one move (up to 28, from a 64-bit window): a diagonal or B-gap run
        // walks its rows (each row its own set), a run of gaps in A stays in row r (one
        // key).  A gap run's first step also opens (the open field is extend - 1); a run
        // split at 28 continues with prev == mv, so it does not open twice.
        int prev = 3;
        static_assert(std::endian::native == std::endian::little, "the window reads move k at bit 2k");
        for (int k = off, end = off + steps; k < end; ) {
            uint64_t wd;
            std::memcpy(&wd, d + (k >> 2), sizeof wd);
            wd >>= 2 * (k & 3);
            const int mv = static_cast<int>(wd & 3);
            const uint64_t x = (wd ^ (0x5555555555555555ull * static_cast<uint64_t>(mv))) & ((1ull << 56) - 1);
            const int run = std::min(x ? std::countr_zero(x) >> 1 : 28, end - k);
            if (mv == 0) {
                for (int q = 0; q < run; ++q)
                    one(static_cast<uint32_t>(static_cast<size_t>(tk[r + q]) * nn_ + ca[r + q] * na + cb[c + q]), 1);
                r += run; c += run;
            } else if (mv == 1) {
                const auto eb = [&](size_t row) {
                    return static_cast<uint32_t>(gbase + 4 * static_cast<size_t>(tk[row]) + AlignParams::kExtendB);
                };
                if (GM == GapModel::Affine && prev != 1) one(eb(r) - 1, 1);
                for (int q = 0; q < run; ++q) one(eb(r + q), 1);
                r += run;
            } else {
                const uint32_t ea = static_cast<uint32_t>(gbase + 4 * static_cast<size_t>(gk[r]) + AlignParams::kExtendA);
                if (GM == GapModel::Affine && prev != 2) one(ea - 1, 1);
                one(ea, static_cast<uint32_t>(run));
                c += run;
            }
            prev = mv;
            k += run;
        }
        t.n = n;
        if (!counts_only) t.end_counts(static_cast<uint32_t>(gbase));
    }
    // tpath_grad_ for linear gaps, by DP ROWS instead of runs: a linear path enters each
    // row it crosses exactly once, by a diagonal (one matrix key) or a gap in B (the row's
    // extend_b key), and then stays in it for h >= 0 gaps in A (one key, gap_track's
    // extend_a of that row, count h).  So the replay visits the ENTRIES — the moves that
    // are not a gap in A, found 32 at a time as set bits of the 64-bit window — and the
    // gaps in A between two entries are the distance between them.  No branch on the
    // move (the run replay mispredicted ~15 times a pair, miRNA 22 x 50); each entry's key
    // is selected arithmetically, and a row's gap-in-A key is added even when h = 0
    // (count 0, not listed unless h > 0).  The counts are the run replay's, field for
    // field (only the order in which fields are first listed differs, and every consumer
    // adds each listed field once), so the sums are bit-identical.
    // (counts_only: as tpath_grad_'s)
    void tpath_grad_linear_(size_t i, Touched& t, bool counts_only = false) const {
        const uint32_t na = static_cast<uint32_t>(alpha_->size());
        const uint32_t gbase = static_cast<uint32_t>(static_cast<size_t>(nsets_) * nn_);
        const int steps = tps_[i][2], off = tps_[i][3];
        const size_t r0 = static_cast<size_t>(tps_[i][0]);
        // row r's residue, set and gap-in-A set at *ca, *tk, *gk, advanced by one an entry
        const uint8_t*  ca = ca_.data() + oa_[i] + r0;
        const uint16_t* tk = tk_.data() + oa_[i] + r0;
        const uint16_t* gk = gk_.data() + oa_[i] + i + r0;
        static const uint8_t zero_code[1] = {0};
        const uint8_t* cb = len_b(i) ? cb_.data() + ob_[i] : zero_code;   // (read, ignored, by a gap in B)
        size_t c = static_cast<size_t>(tps_[i][1]);
        t.begin(kstride_(), 2 * static_cast<size_t>(steps) + 1);
        uint32_t* const keys = t.keys.data();
        uint32_t* kp = keys;   // the next listed key
        uint32_t* slot = t.slot.data();
        // h gaps in A in the current row (perhaps none): counted on its gap_track key
        auto gaps_a = [&](uint32_t h) {
            const uint32_t ka = gbase + 4 * static_cast<uint32_t>(*gk) + AlignParams::kExtendA;
            const uint32_t old = slot[ka];
            *kp = ka;
            kp += (old == 0) & (h != 0);
            slot[ka] = old + h;
        };
        static_assert(std::endian::native == std::endian::little, "the window reads move k at bit 2k");
        const uint8_t* d = tp_.data() + tpo_[i];
        const int end = off + steps;
        int last = off;   // the first move not yet counted
        // windows of 32 moves from byte off / 4 on (tp_'s 8 bytes of padding cover the last)
        for (int base = off & ~3; base < end; base += 32) {
            uint64_t wd;
            std::memcpy(&wd, d + (base >> 2), sizeof wd);
            const int lo = std::max(off - base, 0), hi = std::min(end - base, 32);
            const uint64_t vm = (hi == 32 ? ~0ull : (1ull << (2 * hi)) - 1) & ~((1ull << (2 * lo)) - 1);
            // a move is an entry iff it is not 2 (10b): x's field is nonzero
            const uint64_t x = wd ^ 0xAAAAAAAAAAAAAAAAull;
            uint64_t e = (x | (x >> 1)) & 0x5555555555555555ull & vm;
            while (e) {
                const int bit = std::countr_zero(e);
                const int p = base + (bit >> 1);
                const uint32_t h = static_cast<uint32_t>(p - last);   // the row's gaps in A
                gaps_a(h);
                c += h;   // (each gap in A advances along B)
                const uint32_t bg = static_cast<uint32_t>(wd >> bit) & 1u;   // 0 diagonal, 1 gap in B
                const uint32_t set = *tk;
                const uint32_t km = (set * na + *ca) * na + cb[c & (size_t(0) - static_cast<size_t>(1u - bg))];
                const uint32_t kb = gbase + 4 * set + AlignParams::kExtendB;
                const uint32_t key = km + ((kb - km) & (0u - bg));
                const uint32_t old = slot[key];
                *kp = key;
                kp += old == 0;
                slot[key] = old + 1;
                c += 1u - bg;
                ++ca; ++tk; ++gk;
                last = p + 1;
                e &= e - 1;
            }
        }
        if (steps > 0) gaps_a(static_cast<uint32_t>(end - last));
        t.n = static_cast<size_t>(kp - keys);
        if (!counts_only) t.end_counts(gbase);
    }
    // Pair i's stored hard gradient, sparse into `t`: its fields of the flat K-set layout
    // — the matrix stack first (set*n*n + a*n + b), then the gaps (K*n*n + 4*set +
    // field) — with the walk gradient's counts (gap fields negative).
    void tcount_grad_(size_t i, Touched& t) const {
        const TRef& r = tcp_[i];
        t.begin(kstride_(), r.n);   // (entries <= words)
        const uint32_t gbase = static_cast<uint32_t>(static_cast<size_t>(nsets_) * nn_);
        const uint32_t* d = tcw_[r.w].data() + r.off;
        // The value: the count, its sign bit set on the gap fields (no branch: the two
        // kinds interleave unpredictably).
        auto put = [&](size_t n, uint32_t k, uint32_t c) {
            t.keys[n] = k;
            t.vals[n] = std::bit_cast<double>(std::bit_cast<uint64_t>(static_cast<double>(c)) |
                                              (static_cast<uint64_t>(k >= gbase) << 63));
        };
        if (!r.esc) {   // every entry one word
            for (size_t q = 0; q < r.n; ++q) put(q, d[q] >> 12, d[q] & 0xFFFu);
            t.n = r.n;
            return;
        }
        size_t n = 0;
        for (size_t q = 0; q < r.n; ++n) {
            if (d[q] != kTcEscape) { put(n, d[q] >> 12, d[q] & 0xFFFu); q += 1; }
            else                   { put(n, d[q + 1], d[q + 2]); q += 3; }
        }
        t.n = n;
    }
    // The flat K-set gradient layout of tpath_grad_, tcount_grad_ and srec_grad_, to and
    // from an AlignParams.
    size_t kstride_() const noexcept { return static_cast<size_t>(nsets_) * (nn_ + 4); }
    void flat_to_params_(const double* flat, AlignParams& out) const {
        std::memcpy(out.matrix.data(), flat, static_cast<size_t>(nsets_) * nn_ * sizeof(double));
        const double* g = flat + static_cast<size_t>(nsets_) * nn_;
        for (int k = 0; k < nsets_; ++k)
            for (int f = 0; f < 4; ++f) out.gap_ref(k, f) = g[4 * static_cast<size_t>(k) + static_cast<size_t>(f)];
    }

    void prepare_paths_(bool keep, bool all = true) {
        if (!keep) {
            if (all) {   // every path is about to be stale: free them, don't just flag them
                for (auto& f : flags_) f &= static_cast<uint8_t>(~kStored);
                std::vector<std::vector<uint32_t>>().swap(path_);
                std::vector<std::array<int, 2>>().swap(path_end_);
            }
            return;
        }
        if (path_.size() != size()) { path_.resize(size()); path_end_.resize(size()); }
    }
    double sum_scores_() const {
        // Pair-index order, never completion order: the total is reproducible.
        return std::accumulate(score_.begin(), score_.end(), 0.0);
    }

    // dst[k] = s * src[k].  Out of line on purpose (see weighted_grad).
    [[gnu::noinline]] static void scale_into_(double* dst, const double* src, size_t n, double s) {
        for (size_t k = 0; k < n; ++k) dst[k] = src[k] * s;
    }
    // dst[q] = s * (the count in slot[keys[q]], negative from key `neg` on: Touched::
    // end_counts' value), and the slot zeroed: end_counts and scale_into_ in one pass, the
    // same products.  Out of line for the same reason.
    [[gnu::noinline]] static void scale_counts_(double* dst, const uint32_t* keys, uint32_t* slot, size_t n,
                                                uint32_t neg, double s) {
        for (size_t q = 0; q < n; ++q) {
            const uint32_t k = keys[q];
            const double c = static_cast<double>(slot[k]);
            dst[q] = std::bit_cast<double>(std::bit_cast<uint64_t>(c) | (static_cast<uint64_t>(k >= neg) << 63)) * s;
            slot[k] = 0;
        }
    }
    // dst row r = w[r] * src row r, for cnt rows of gs.  Out of line for the same reason.
    static constexpr size_t SUM_CHUNK = 64;
    [[gnu::noinline]] static void scale_rows_(double* dst, const double* src, size_t gs,
                                              const double* w, size_t cnt) {
        for (size_t r = 0; r < cnt; ++r) {
            const double s = w[r];
            for (size_t k = 0; k < gs; ++k) dst[r * gs + k] = src[r * gs + k] * s;
        }
    }
    // acc[k] += src row r [k] for r = 0..cnt-1, in row order.  GS > 0: gs == GS, summed in
    // a local array the compiler can keep in registers (acc may alias nothing it reads,
    // but a pointer cannot say so).
    template <size_t GS>
    static void add_rows_(double* acc, const double* src, size_t gs, size_t cnt) {
        if constexpr (GS > 0) {
            double a[GS];
            for (size_t k = 0; k < GS; ++k) a[k] = acc[k];
            for (size_t r = 0; r < cnt; ++r)
                for (size_t k = 0; k < GS; ++k) a[k] += src[r * GS + k];
            for (size_t k = 0; k < GS; ++k) acc[k] = a[k];
        } else {
            for (size_t r = 0; r < cnt; ++r)
                for (size_t k = 0; k < gs; ++k) acc[k] += src[r * gs + k];
        }
    }
    AlignParams blocked_sum_(const Alphabet& alpha, const double* weights) const {
        if (tracked_) return blocked_sum_tracked_(alpha, weights);
        const size_t n = size(), gs = gstride();
        const size_t nblocks = (n + WEIGHTED_GRAD_BLOCK - 1) / WEIGHTED_GRAD_BLOCK;
        std::vector<double> partial(nblocks * gs, 0.0);
        std::atomic<size_t> next{0};
        // Products for SUM_CHUNK pairs per out-of-line call, then the adds; at the DNA/RNA
        // gradient sizes the adds run on a fixed-size local accumulator (registers, a
        // compile-time trip).  Each acc[k] adds the same products in the same pair order.
        // One call per pair over a 20-double loop was ~0.14 ms per 20k pairs; gcc PGO got
        // 0.10 by unrolling that loop for the trip it saw.
        auto worker = [&]() {
            std::vector<double> scaled(SUM_CHUNK * gs);
            for (size_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < nblocks; ) {
                double* acc = partial.data() + b * gs;
                const size_t end = std::min(n, (b + 1) * WEIGHTED_GRAD_BLOCK);
                for (size_t i = b * WEIGHTED_GRAD_BLOCK; i < end; i += SUM_CHUNK) {
                    const size_t cnt = std::min(SUM_CHUNK, end - i);
                    const double* g = grad_.data() + i * gs;
                    if (weights) {
                        scale_rows_(scaled.data(), g, gs, weights + i, cnt);
                        g = scaled.data();
                    }
                    if (gs == 20)      add_rows_<20>(acc, g, gs, cnt);
                    else if (gs == 29) add_rows_<29>(acc, g, gs, cnt);
                    else               add_rows_<0>(acc, g, gs, cnt);
                }
            }
        };
        if (nblocks > 0)
            run_workers_guarded(std::min<int>(s_.n_threads, static_cast<int>(nblocks)), worker);
        std::vector<double> tot(gs, 0.0);
        for (size_t b = 0; b < nblocks; ++b)
            for (size_t k = 0; k < gs; ++k) tot[k] += partial[b * gs + k];
        AlignParams out(alpha);
        std::memcpy(out.matrix.data(), tot.data(), nn_ * sizeof(double));
        out.gap_open_a = tot[nn_]; out.gap_extend_a = tot[nn_ + 1];
        out.gap_open_b = tot[nn_ + 2]; out.gap_extend_b = tot[nn_ + 3];
        return out;
    }

    // Tracked: as blocked_sum_, from each pair's stored gradient (pair_grad_): per pair,
    // each field it touches gets weight * count, formed out of line, added once — exactly
    // what the dense sum adds there; the fields it does not touch would get w * 0, which
    // leaves a sum that started at +0 unchanged.  So with one set this is bit-identical
    // to the untracked sum, and with K the same arithmetic per field.
    AlignParams blocked_sum_tracked_(const Alphabet& alpha, const double* weights) const {
        const size_t n = size(), gs = kstride_();
        const size_t nblocks = (n + WEIGHTED_GRAD_BLOCK - 1) / WEIGHTED_GRAD_BLOCK;
        std::vector<double> partial(nblocks * gs, 0.0);
        std::atomic<size_t> next{0};
        const bool counts = grad_mode_ != GradMode::Soft && s_.track_counts;
        const bool paths = grad_mode_ == GradMode::Hard && !s_.track_counts;
        const uint32_t gbase = static_cast<uint32_t>(static_cast<size_t>(nsets_) * nn_);
        auto worker = [&]() {
            std::vector<double> scaled;
            Touched t;
            for (size_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < nblocks; ) {
                double* acc = partial.data() + b * gs;
                const size_t end = std::min(n, (b + 1) * WEIGHTED_GRAD_BLOCK);
                for (size_t i = b * WEIGHTED_GRAD_BLOCK; i < end; ++i) {
                    if (counts && i + kTcAhead < end) {   // the pairs' entries are scattered over the writers
                        const TRef& r = tcp_[i + kTcAhead];
                        const uint32_t* d = tcw_[r.w].data() + r.off;
                        for (uint32_t q = 0; q < r.n; q += 16) __builtin_prefetch(d + q);
                    }
                    if (paths && weights) {   // the counts scaled straight from the slots
                        tpath_grad_(i, t, true);
                        const size_t nk = t.n;
                        if (scaled.size() < nk) scaled.resize(nk);
                        scale_counts_(scaled.data(), t.keys.data(), t.slot.data(), nk, gbase, weights[i]);
                        for (size_t q = 0; q < nk; ++q) acc[t.keys[q]] += scaled[q];
                        continue;
                    }
                    pair_grad_(i, t);
                    const size_t nk = t.n;
                    if (weights) {
                        if (scaled.size() < nk) scaled.resize(nk);
                        scale_into_(scaled.data(), t.vals.data(), nk, weights[i]);
                        for (size_t q = 0; q < nk; ++q) acc[t.keys[q]] += scaled[q];
                    } else {
                        for (size_t q = 0; q < nk; ++q) acc[t.keys[q]] += t.vals[q];
                    }
                }
            }
        };
        if (nblocks > 0)
            run_workers_guarded(std::min<int>(s_.n_threads, static_cast<int>(nblocks)), worker);
        std::vector<double> tot(gs, 0.0);
        for (size_t b = 0; b < nblocks; ++b)
            for (size_t k = 0; k < gs; ++k) tot[k] += partial[b * gs + k];
        AlignParams out(alpha, nsets_);
        flat_to_params_(tot.data(), out);
        return out;
    }
    // Pair i's stored soft record, scattered into the flat K-set layout (kstride_'s):
    // row r's counts to its set's block, its gap fields to its sets — summed in row order,
    // each touched field emitted once.
    void srec_grad_(size_t i, Touched& t) const {
        const auto ca = codes_a(i);
        const auto tk = track(i), gk = gap_track(i);
        const size_t na = static_cast<size_t>(alpha_->size()), m = len_a(i);
        const size_t gbase = static_cast<size_t>(nsets_) * nn_;
        t.begin(kstride_(), m * na + 4 * (m + 1));
        const double* rec = sr_.data() + sro_[i];
        const uint32_t nau = static_cast<uint32_t>(na);
        for (size_t r = 0; r < m; ++r)   // row r's counts: its set's row of a[r]
            t.add_block(static_cast<uint32_t>((static_cast<size_t>(tk[r]) * na + ca[r]) * na), rec + r * na, nau);
        const double* g = rec + m * na;
        for (size_t r = 0; r <= m; ++r) {   // (open, extend) pairs: A's of row r, B's into it
            t.add_block(static_cast<uint32_t>(gbase + 4 * static_cast<size_t>(gk[r]) + AlignParams::kOpenA), g + 4 * r, 2);
            if (r > 0)
                t.add_block(static_cast<uint32_t>(gbase + 4 * static_cast<size_t>(tk[r - 1]) + AlignParams::kOpenB),
                            g + 4 * r + 2, 2);
        }
        t.end_blocks();
    }
    // Pair i's stored tracked gradient, sparse into `t` (keys / vals).
    void pair_grad_(size_t i, Touched& t) const {
        if (grad_mode_ == GradMode::Soft) srec_grad_(i, t);
        else if (s_.track_counts)         tcount_grad_(i, t);
        else                              tpath_grad_(i, t);
    }
    void pair_flat_grad_(size_t i, double* flat) const {
        Touched& t = touched_tls_();
        pair_grad_(i, t);
        for (size_t q = 0; q < t.n; ++q) flat[t.keys[q]] = t.vals[q];
    }
    static Touched& touched_tls_() { static thread_local Touched t; return t; }

    // ── A worker's state: one buffer, one Aligner per band, gradient scratch ─────
    struct NarrowLanes {   // a narrow inter-pair group's lanes (narrow_job_)
        std::vector<const unsigned char*> a, b;
        std::vector<int> m, nb, bi, bj;
        std::vector<NI> best;
        int M = 0, n = 0;
        bool ragged = false;
    };
    struct Work {
        DpBuffer buf;
        FullAl full;
        BandAl band;
        // narrow inter-pair groups: their tables, the lane's aligner and lanes (an empty
        // member for the types never narrowed: no aligner or buffer to build per Work)
        struct NarrowWork { DpBufferT<NI> nbuf; NarrowAl nfull; NarrowLanes nl; };
        struct NoNarrowWork {};
        [[no_unique_address]] std::conditional_t<kNarrowInter, NarrowWork, NoNarrowWork> nw;
        AlignParams g;
        std::vector<int> gj;
        std::vector<FullAl> lanes;           // tracked inter-pair: one aligner per lane
        std::vector<BandAl> blanes;
        std::vector<TrackJob<T>> tjobs;
        std::vector<std::vector<uint32_t>> srs;   // tracked inter-pair soft: per lane, rows
        std::vector<std::vector<double>> srw;     // ... and weights (InterSoftJob::rs / rw), double
        std::vector<std::vector<float>>  srwf;    // ... or float32 (a float32 batch's soft pass)
        std::vector<const uint32_t*> srsp;
        std::vector<const double*> srwp;
        std::vector<const float*>  srwfp;
        template <class SFx> auto& srw_of() noexcept {
            if constexpr (std::is_same_v<SFx, float>) return srwf; else return srw; }
        template <class SFx> auto& srwp_of() noexcept {
            if constexpr (std::is_same_v<SFx, float>) return srwfp; else return srwp; }
        // ... and each set's four weights, of params *swp: valid for one call (inter-pair
        // groups run on the call's own Works, never on the persistent solo_).
        const AlignParams* swp = nullptr;
        std::vector<double> sw;
        // The shared soft pass's scratch (forward tables of W lanes, rolling rows), kept
        // with the Work between calls.  As locals of the worker they were allocated in
        // every call, and from ~L125 a group's scratch is past the allocator's mmap
        // threshold: fresh pages every call, first-touched by all workers at once
        // (nighthaven, 256 DNA pairs L150, double: 740 minor faults a thread a call,
        // 4-6 ms of system time a call at 6 threads; the own fills, on buf, none).
        SoftGroup<double> sgd;
        SoftGroup<float>  sgf;
        std::thread::id owner;   // the thread that used this Work last (WorkLease)
        // tracked hard, counts: this Work's writer buffer (BatchEngine::tc_writer_) and its scratch
        std::vector<uint32_t>* tcbuf = nullptr;
        uint32_t tcw = 0, tcgen = 0;
        Touched tc;
        explicit Work(const BatchEngine& e) : g(e.alphabet(), e.nsets_) { configure(e); }
        // The batch's settings, (re)applied: a reused Work follows setting changes.
        void configure(const BatchEngine& e) {
            full.set_free_ends_trusted(e.s_.free_ends);
            band.set_free_ends_trusted(e.s_.free_ends);
            full.set_traceback(e.s_.traceback);
            full.set_hb_cutoff(e.s_.hb_cutoff);
            full.set_rowwise_full(e.s_.rowwise_full);
            full.set_soft_impl(e.s_.soft_impl);
            full.set_soft_f32(e.s_.soft_f32);
            full.set_soft_temperature(e.s_.soft_temperature);
            // Only the Full aligner can use pointers; the banded one needs its score
            // tables and its footprint is O(m*band) already.
            band.set_traceback(TracebackMode::Scores);
            band.set_soft_impl(e.s_.soft_impl);
            band.set_soft_f32(e.s_.soft_f32);
            band.set_soft_temperature(e.s_.soft_temperature);
        }
        // State valid for one call only, reset when a pooled Work starts a new one: swp is
        // compared by ADDRESS (a new call's params may sit where the last one's did).
        void new_call() noexcept { swp = nullptr; tcbuf = nullptr; }
    };
    // The workers' Works, kept between calls and leased one per worker per call, as
    // solo_ is for single pairs: a fresh Work per call first-touched its DP buffers (the
    // Pointers tables, the Grid lines) in every worker at once, and those page faults
    // serialize — nighthaven, 12 threads, L3000: Pointers and Grid 1.x-2x the time of a
    // warm buffer (AGENTS.md, "Grid traceback").  At most n_threads Works are pooled (the
    // same footprint a call holds anyway, now kept until drop_paths() or the batch dies).
    // (the mutex through a pointer: SeqPairBatchT moves its engine, and std::mutex cannot)
    mutable std::unique_ptr<std::mutex> pool_mu_ = std::make_unique<std::mutex>();
    mutable std::vector<std::unique_ptr<Work>> pool_;
    struct WorkLease {
        const BatchEngine& e;
        std::unique_ptr<Work> w;
        explicit WorkLease(const BatchEngine& eng) : e(eng) {
            {
                std::lock_guard<std::mutex> lock(*e.pool_mu_);
                // The Work this thread used last, if it is here: its buffers were first
                // touched by this thread (its NUMA node, and warm in its core's cache).  Any
                // other one otherwise.  wloczykij (8 nodes), 32 threads, shared soft pass,
                // 256 DNA pairs L100: any Work 1.73-1.77 ms a call, the thread's own 1.38.
                auto& P = e.pool_;
                if (!P.empty()) {
                    const std::thread::id me = std::this_thread::get_id();
                    size_t k = P.size() - 1;
                    for (size_t j = P.size(); j-- > 0; )
                        if (P[j]->owner == me) { k = j; break; }
                    w = std::move(P[k]);
                    if (k + 1 != P.size()) P[k] = std::move(P.back());
                    P.pop_back();
                }
            }
            if (w) { w->configure(e); w->new_call(); }
            else   w = std::make_unique<Work>(e);
        }
        ~WorkLease() {
            try {
                w->owner = std::this_thread::get_id();
                std::lock_guard<std::mutex> lock(*e.pool_mu_);
                e.pool_.push_back(std::move(w));
            } catch (...) {}   // a failed push frees the Work; the next call builds one
        }
        WorkLease(const WorkLease&) = delete;
        WorkLease& operator=(const WorkLease&) = delete;
        Work& operator*() const noexcept { return *w; }
    };
    void drop_pool_() const noexcept {
        if (!pool_mu_) return;   // moved from
        std::lock_guard<std::mutex> lock(*pool_mu_);
        pool_.clear();
    }
    // The calling thread's Work for single-pair operations (SeqPair's align() and
    // friends), kept between calls: a fresh one per call re-allocated the DP tables
    // every time, which the pre-0.6 SeqPair (pair-owned tables) did not — measured
    // 4-10 % per repeated call.  Same thread-safety as SeqPair had: one caller at a time.
    std::unique_ptr<Work> solo_;
    Work& solo_work_() {
        if (!solo_) solo_ = std::make_unique<Work>(*this);
        else        solo_->configure(*this);
        return *solo_;
    }

    template<class Al>
    void set_problem_(Al& al, size_t i) const {
        al.set_kernel(kernel_);
        problem_(al, i, *params_, 0, {});
    }
    // Pair i on `al` under params `o` (band, guide), with its tracks when tracked.
    template<class Al>
    [[gnu::always_inline]] inline void problem_(Al& al, size_t i, const OwnedParams& o, int band,
                                                std::vector<int>&& guide) const {
        if (tracked_) al.set_problem(codes_a(i), codes_b(i), o.p, band, std::move(guide),
                                     track(i), gap_track(i), o.stack_or_null(), o.gaps.data(), &o.ib);
        else if constexpr (nw_is_int<T>)   // the prepared stack, gaps and step_max (no tracks)
            al.set_problem(codes_a(i), codes_b(i), o.p, band, std::move(guide), {}, {},
                           o.stack_or_null(), o.gaps.data(), &o.ib);
        else {
            al.set_problem(codes_a(i), codes_b(i), o.p, band, std::move(guide));
            if constexpr (kFloatNarrow) al.set_float_int(float_prep_ptr_(o));
        }
    }
    // The hard gradient and guide of the DP `al` just ran, into pair i, in one walk —
    // the untracked sequence spelled out at each site (the code it always was).
// mv: the move sink of with_path_ (the stored path, from the same walk).
#define NWGRAD_HARD_GRAD_GUIDE(i, al, w, mv)                               \
    do {                                                                    \
        if (tracked_) { hard_grad_guide_(i, al, w, mv); }                   \
        else {                                                              \
            (w).g.zero();                                                   \
            (al).hard_grad_and_guide((w).buf, (w).g, (w).gj, mv);           \
            store_grad_(i, (w).g);                                          \
            store_guide_(i, (w).gj);                                        \
        }                                                                   \
    } while (0)
    void store_grad_(size_t i, const AlignParams& g) {
        double* d = grad_ptr_(i);
        std::memcpy(d, g.matrix.data(), nn_ * sizeof(double));
        d[nn_] = g.gap_open_a; d[nn_ + 1] = g.gap_extend_a;
        d[nn_ + 2] = g.gap_open_b; d[nn_ + 3] = g.gap_extend_b;
    }
    void store_guide_(size_t i, const std::vector<int>& gj) {
        if (gj.size() != len_a(i) + 1)
            throw std::logic_error("nwgrad: internal: guide of the wrong length");
        std::copy(gj.begin(), gj.end(), guide_ptr_(i));
    }
    // The stored path's writer: the walk's moves (last first, see NoMoves) as run-length
    // ops, written backward from `w`.  Why not the gapped strings: the path used to be
    // rendered by aligned() into two std::strings (a second traceback walk, a push_back
    // per step) and re-scanned into ops; on miRNA 22x50 int16 (SSE4, shared fill) that
    // walk and the re-scan were 31 % of the profile, more than the fill.  t / len are
    // 64-bit on purpose: a uint32 store through w can then not alias them, so they stay
    // in registers across the walk (a uint32 member would be reloaded after each store).
    struct OpsSink {
        uint32_t* w;
        uint64_t t = 3, len = 0;
        void operator()(uint8_t k) noexcept {
            if (k == t) { ++len; return; }
            if (len) *--w = static_cast<uint32_t>(t << 30 | len);
            t = k; len = 1;
        }
        uint32_t* finish() noexcept {
            if (len) *--w = static_cast<uint32_t>(t << 30 | len);
            return w;
        }
    };
    // fn(mv) runs the one traceback walk of pair i; with keep, mv is an OpsSink into
    // path_[i] (and the end cell and kStored are recorded), else NoMoves.  A path has at
    // most len_a + len_b moves, so at most that many runs.
    // Out of line: where gcc inlined it into the inter-pair worker instead (it did once the
    // tracked replay grew, 2026-12-24), fill_guide_gaps and store_grad_ went out of line in
    // its place and untracked affine batches ran +52 instructions a pair (nighthaven, AVX2).
    static constexpr size_t kPathScratch = 512;   // words on the stack; longer pairs: the heap
    template<class Al, class Fn>
    [[gnu::noinline]] void with_path_(size_t i, const Al& al, bool keep, Fn&& fn) {
        if (!keep) { fn(NoMoves{}); return; }
        // The walk writes its runs backwards into scratch, and the pair keeps exactly those:
        // sized to the bound and trimmed in place, each pair's vector was zero-filled and
        // shifted every call and held len_a + len_b words for good (288 bytes a 22 x 50
        // pair, for a path of a few words).
        auto& ops = path_[i];
        const size_t cap = len_a(i) + len_b(i);
        uint32_t small[kPathScratch];
        std::unique_ptr<uint32_t[]> big;
        uint32_t* buf = small;
        if (cap > kPathScratch) { big.reset(new uint32_t[cap]); buf = big.get(); }
        OpsSink sink{buf + cap};
        fn(sink);
        const uint32_t* b = sink.finish();
        ops.assign(b, static_cast<const uint32_t*>(buf + cap));
        const auto end = al.alignment_end();
        path_end_[i] = {end.first, end.second};
        flags_[i] |= kStored;
    }
    // The guide of the DP `al` just ran (guide_j_from_viterbi's), into pair i, and with
    // keep its path, in one walk.
    template<class Al>
    void guide_path_(size_t i, const Al& al, Work& w, bool keep) {
        with_path_(i, al, keep, [&](auto&& mv) { al.path_and_guide(w.buf, mv, w.gj); });
        store_guide_(i, w.gj);
    }
    // The hard gradient and the guide of the DP `al` just ran, into pair i, in one walk:
    // tracked, into the batch's store (store_hard_); otherwise the dense gradient.
    template<class Al, class Mv = NoMoves>
    void hard_grad_guide_(size_t i, Al& al, Work& w, Mv&& mv = Mv{}) {   // tracked
        store_hard_(i, al, w.buf, &w.gj, w, mv);
        store_guide_(i, w.gj);
    }
    // Hard or soft gradient of the DP `al` just ran, into pair i.
    template<class Al>
    void grad_with_buf_(size_t i, Al& al, Work& w) {
        if (tracked_) {
            if (grad_mode_ == GradMode::Hard) {
                store_hard_(i, al, w.buf, nullptr, w);
                return;
            }
            store_srec_(i, al.soft_record_counts(), al.soft_record_gaps());
            return;
        }
        w.g.zero();
        if (grad_mode_ == GradMode::Hard) al.hard_grad(w.buf, w.g);
        else                              al.soft_grad(w.buf, w.g);
        store_grad_(i, w.g);
    }
    // SeqPair::run_dp_with_buf: Viterbi, guide, then forward-backward for a soft pair.
    template<class Al>
    void run_dp_with_buf_(size_t i, Al& al, Work& w, bool keep) {
        al.compute_viterbi(w.buf);
        guide_path_(i, al, w, keep);
        if (grad_mode_ == GradMode::Soft) {
            fwdbwd_(i, al, w.buf);
            score_[i] = al.log_z();
        } else {
            score_[i] = al.score();
        }
    }
    // Modern fills publish all computed results together.
    void finish_(size_t i, bool banded, bool pending) {
        uint8_t f = flags_[i] & (kStored | kF32Refused);
        f |= kPath | kScore;
        if (grad_mode_ != GradMode::None) f |= kGrad;
        if (banded)  f |= kLastBanded;
        if (pending) f |= kPending;
        flags_[i] = f;
    }

    // SeqPair::score_and_grad_with_dp.
    void run_full_(size_t i, Work& w, bool keep) {
        // Publish score/gradient validity only after the whole fill succeeds. A
        // soft fill can throw after its Viterbi has already stored a new path.
        flags_[i] &= static_cast<uint8_t>(~(kScore | kGrad | kStored));
        auto& al = w.full;
        set_problem_(al, i);
        const bool lazy = s_.soft_guide_lazy && !keep, post = s_.soft_guide_posterior && !keep;
        if (grad_mode_ == GradMode::Hard) {
            al.compute_viterbi(w.buf);
            score_[i] = al.score();
            with_path_(i, al, keep, [&](auto&& mv) { NWGRAD_HARD_GRAD_GUIDE(i, al, w, mv); });
            finish_(i, false, false);
            return;
        }
        if (grad_mode_ == GradMode::Soft && (lazy || post)) {
            al.set_posterior_guide(post);
            fwdbwd_(i, al, w.buf);
            al.set_posterior_guide(false);
            score_[i] = al.log_z();
            grad_with_buf_(i, al, w);
            if (post) store_guide_(i, al.posterior_guide());
            finish_(i, false, lazy);
            return;
        }
        run_dp_with_buf_(i, al, w, keep);
        if (grad_mode_ != GradMode::None) grad_with_buf_(i, al, w);
        finish_(i, false, false);
    }

    // SeqPair::resolve_guide: the pending guide, under the params it belongs to (gparams_;
    // a lazy soft guide: the params current now).  A lazy guide (kLazy) while gparams_ is
    // set never reaches this: batch_soft_defer.inl resolves those first (soft_resolve_).
    void resolve_guide_(size_t i, Work& w) {
        if (!guide_pending(i)) return;
        w.full.set_kernel(kernel_);
        problem_(w.full, i, gparams_ ? *gparams_ : *params_, 0, {});
        w.full.compute_viterbi(w.buf);
        store_guide_(i, w.full.guide_j_from_viterbi(w.buf));
        flags_[i] &= static_cast<uint8_t>(~(kPending | kStored));
    }

    // SeqPair::banded_grad_with_dp.
    void run_banded_(size_t i, Work& w, int bandwidth, bool keep) {
        resolve_guide_(i, w);
        flags_[i] &= static_cast<uint8_t>(~(kScore | kGrad | kStored));
        auto& al = w.band;
        al.set_kernel(kernel_);
        const int* g = guide_ptr_(i);
        problem_(al, i, *params_, bandwidth, std::vector<int>(g, g + len_a(i) + 1));
        if (grad_mode_ == GradMode::Hard) {   // one traceback walk for guide and gradient
            al.compute_viterbi(w.buf);
            score_[i] = al.score();
            with_path_(i, al, keep, [&](auto&& mv) { NWGRAD_HARD_GRAD_GUIDE(i, al, w, mv); });
            finish_(i, true, false);
            return;
        }
        run_dp_with_buf_(i, al, w, keep);
        if (grad_mode_ != GradMode::None) grad_with_buf_(i, al, w);
        finish_(i, true, false);
    }

    // A soft lane's result from the inter-pair soft pass (SeqPair::SoftLane).
    struct SoftLane { double logz; const double* counts; const double* gaps;
                      const int* gpost = nullptr; int gstride = 0; };
    void apply_soft_lane_(size_t i, const SoftLane& soft) {
        score_[i] = soft.logz * s_.soft_temperature;
        if (tracked_) {   // the lane's per-row record: len_a rows of counts, len_a+1 of gaps
            const size_t m = len_a(i), na = static_cast<size_t>(alpha_->size());
            double* d = sr_.data() + sro_[i];
            std::copy(soft.counts, soft.counts + m * na, d);
            std::copy(soft.gaps, soft.gaps + 4 * (m + 1), d + m * na);
        } else {
        double* d = grad_ptr_(i);
        for (size_t k = 0; k < nn_; ++k) d[k] = soft.counts[k];
        for (size_t k = 0; k < 4; ++k) d[nn_ + k] = soft.gaps[k];
        }
        if (s_.soft_guide_posterior && soft.gpost) {
            const int m = static_cast<int>(len_a(i)), n = static_cast<int>(len_b(i));
            std::vector<int> rows(static_cast<size_t>(m) + 1);
            for (int r = 0; r <= m; ++r) rows[static_cast<size_t>(r)] = soft.gpost[static_cast<size_t>(r) * soft.gstride];
            store_guide_(i, FullAl::monotone_guide(rows.data(), m, n));
        }
    }

    // SeqPair::score_and_grad_interleaved: pair i is lane `lane` of an inter-pair fill.
    // `pre`: the lane's aligner, already set up with pair i (tracked lanes); else w.full.
    void run_interleaved_(size_t i, Work& w, int W, int lane, double best, int bi, int bj,
                          const SoftLane* soft, size_t stride, bool keep, FullAl* pre = nullptr) {
        flags_[i] &= static_cast<uint8_t>(~kStored);
        auto& al = pre ? *pre : w.full;
        if (!pre) set_problem_(al, i);
        al.adopt_interleaved(w.buf, W, lane, best, bi, bj, stride);
        score_[i] = al.score();
        if (grad_mode_ == GradMode::Hard) {   // one walk for gradient, guide and path
            with_path_(i, al, keep, [&](auto&& mv) { NWGRAD_HARD_GRAD_GUIDE(i, al, w, mv); });
        } else {
            guide_path_(i, al, w, keep);   // (before a forward-backward reuses buf)
            if (grad_mode_ == GradMode::Soft && soft) {
                apply_soft_lane_(i, *soft);
            } else if (grad_mode_ == GradMode::Soft) {
                fwdbwd_(i, al, w.buf);
                score_[i] = al.log_z();
                grad_with_buf_(i, al, w);
                finish_(i, false, false);
                return;
            }
        }
        finish_(i, false, false);
    }

    // SeqPair::score_and_grad_with_soft_lane: a soft pair whose forward-backward ran in
    // the inter-pair soft pass, with no shared Viterbi fill.  soft == nullptr: own path.
    void run_soft_lane_(size_t i, Work& w, const SoftLane* soft, bool keep) {
        if (!soft || grad_mode_ != GradMode::Soft) { run_full_(i, w, keep); return; }
        flags_[i] &= static_cast<uint8_t>(~kStored);
        const bool lazy = s_.soft_guide_lazy && !keep, post = s_.soft_guide_posterior && !keep;
        bool pending = false;
        if (lazy) pending = true;
        else if (post && soft->gpost) pending = false;   // apply_soft_lane_ sets the guide
        else {
            set_problem_(w.full, i);
            w.full.compute_viterbi(w.buf);
            guide_path_(i, w.full, w, keep);
        }
        apply_soft_lane_(i, *soft);
        finish_(i, false, pending);
    }

    // SeqPair::banded_lane_setup / banded_grad_interleaved.
    void banded_lane_setup_(size_t i, Work& w, int bandwidth, int W, int lane, int M,
                            int* blo, int* bhi, int* slo, int* shi, int& bri, int& brj) {
        const int* g = guide_ptr_(i);
        w.band.set_kernel(kernel_);
        problem_(w.band, i, *params_, bandwidth, std::vector<int>(g, g + len_a(i) + 1));
        w.band.banded_lane_rows(W, lane, M, blo, bhi, slo, shi, bri, brj);
    }
    void banded_interleaved_(size_t i, Work& w, int bandwidth, int W, int lane,
                             double best, int bi, int bj, BandAl* pre = nullptr) {
        // The lane's problem was set by banded_lane_setup_ on a fresh BandAl per lane?
        // No: one BandAl per worker, so set it again (set_problem is cheap and the
        // banded tables live in the shared buffer, untouched by set_problem).  Tracked
        // lanes have their own (`pre`), set up before the fill.
        auto& al = pre ? *pre : w.band;
        if (!pre) {
            const int* g = guide_ptr_(i);
            al.set_kernel(kernel_);
            problem_(al, i, *params_, bandwidth, std::vector<int>(g, g + len_a(i) + 1));
        }
        flags_[i] &= static_cast<uint8_t>(~kStored);
        al.adopt_interleaved(w.buf, W, lane, best, bi, bj);
        score_[i] = al.score();
        if (grad_mode_ == GradMode::Hard) {
            NWGRAD_HARD_GRAD_GUIDE(i, al, w, NoMoves{});
        } else {
            guide_path_(i, al, w, false);
        }
        finish_(i, true, false);
    }

    // ── Inter-pair plan ──────────────────────────────────────────────────────

    static int inter_w_(const LevelKernels& K) {
        const TypedKernels<T>& KT = K.template of<T>();
        return KT.inter_fill ? KT.inter_w : 0;
    }

    // The pieces of an InterJob every inter-pair fill shares (score_and_grad_inter_,
    // banded_grad_inter_, stream_inter_loop_), so the three cannot drift apart: the
    // kernels' inputs must be exactly what each pair's own fill would use.
    //   cast_block_:        the substitution block in T, as the own fill rounds it (blkT_)
    //   set_inter_params_:  block, alphabet size, the four penalties in T, gap model
    //   wire_inter_tables_ / wire_inter_rows_: size the shared tables or rows (H for linear, VM/VX/VY for affine) to
    //                       `sz` cells per table and point the job at them
    //   run_inter_fill_:    the kernel of this precision
    // (The whole matrix stack: a tracked lane reads its stacked row.)
    static void cast_block_(const AlignParams& P, std::vector<T>& blkT) {
        const size_t nbk = static_cast<size_t>(P.matrix.size()) * P.matrix.size() *
                           static_cast<size_t>(P.num_sets());
        blkT.resize(nbk);
        for (size_t k = 0; k < nbk; ++k) {
            if constexpr (nw_is_int<T>) blkT[k] = nw_int_checked<T>(P.matrix.data()[k], "substitution score");
            else                        blkT[k] = static_cast<T>(P.matrix.data()[k]);
        }
    }
    // Tracked inter-pair lanes: lane l's aligner set up with its pair (the group's last
    // pair repeated in spare lanes) and its rows in w.tjobs[l], before the fill, so the
    // fill reads every lane's own rows and the lane adopts its tables without a second
    // set_problem().  Untracked groups need none of this (they share the scalars).
    template <class Al>
    void tracked_lanes_(Work& w, std::vector<Al>& lanes, int W, size_t real,
                        const std::vector<size_t>& order, size_t s, int bandwidth = 0) {
        if (lanes.size() < static_cast<size_t>(W)) lanes.resize(static_cast<size_t>(W));
        w.tjobs.assign(static_cast<size_t>(W), TrackJob<T>{});
        for (int l = 0; l < W; ++l) {
            if (static_cast<size_t>(l) >= real) { w.tjobs[static_cast<size_t>(l)] = w.tjobs[real - 1]; continue; }
            const size_t i = order[s + static_cast<size_t>(l)];
            Al& al = lanes[static_cast<size_t>(l)];
            configure_lane_(al);
            al.set_kernel(kernel_);
            if constexpr (std::is_same_v<Al, BandAl>) {
                const int* g = guide_ptr_(i);
                problem_(al, i, *params_, bandwidth, std::vector<int>(g, g + len_a(i) + 1));
            } else {
                problem_(al, i, *params_, 0, {});
            }
            al.track_job(w.tjobs[static_cast<size_t>(l)]);
        }
    }
    // Tracked inter-pair soft: lane l's rows (its stacked rows) and weights (exp of each
    // row's penalties at the batch temperature), the group's last pair in spare lanes.
    // False when a weight overflows (the group then runs its pairs' own paths).
    template <class SFx>
    bool soft_lanes_(Work& w, int W, size_t real, const std::vector<size_t>& order, size_t s,
                     const AlignParams& P) const {
        auto& srw = w.template srw_of<SFx>(); auto& srwp = w.template srwp_of<SFx>();
        w.srs.resize(static_cast<size_t>(W)); srw.resize(static_cast<size_t>(W));
        w.srsp.assign(static_cast<size_t>(W), nullptr); srwp.assign(static_cast<size_t>(W), nullptr);
        const double it = 1.0 / s_.soft_temperature, big = static_cast<double>(std::numeric_limits<SFx>::max());
        const uint32_t na = static_cast<uint32_t>(alpha_->size());
        constexpr bool lin = GM == GapModel::Linear;
        if (w.swp != &P) {   // each set's four weights, once per params and call
            const int K = P.num_sets();
            w.sw.assign(4 * static_cast<size_t>(K), 0.0);
            for (int k = 0; k < K; ++k) {
                double* sk = w.sw.data() + 4 * static_cast<size_t>(k);
                sk[1] = std::exp(-P.gap(k, AlignParams::kExtendA) * it);
                if (!lin) sk[0] = std::exp(-(P.gap(k, AlignParams::kOpenA) + P.gap(k, AlignParams::kExtendA)) * it);
                sk[3] = std::exp(-P.gap(k, AlignParams::kExtendB) * it);
                if (!lin) sk[2] = std::exp(-(P.gap(k, AlignParams::kOpenB) + P.gap(k, AlignParams::kExtendB)) * it);
            }
            w.swp = &P;
        }
        bool ok = true;
        for (int l = 0; l < W; ++l) {
            const size_t ll = std::min<size_t>(static_cast<size_t>(l), real - 1);
            const size_t i = order[s + ll], m = len_a(i);
            auto& rs = w.srs[static_cast<size_t>(l)];
            auto& rw = srw[static_cast<size_t>(l)];
            const auto ca = codes_a(i);
            const auto tk = track(i), gk = gap_track(i);
            rs.resize(m);
            for (size_t r = 0; r < m; ++r) rs[r] = static_cast<uint32_t>(tk[r]) * na + ca[r];
            rw.resize(4 * (m + 1));
            const double* sw = w.sw.data();
            for (size_t r = 0; r <= m; ++r) {
                const size_t g = 4 * static_cast<size_t>(gk[r]);
                double v[4] = {sw[g], sw[g + 1], 0.0, 0.0};
                if (r > 0) {
                    const size_t t = 4 * static_cast<size_t>(tk[r - 1]);
                    v[2] = sw[t + 2]; v[3] = sw[t + 3];
                }
                for (int f = 0; f < 4; ++f) { ok &= v[f] <= big; rw[4 * r + static_cast<size_t>(f)] = static_cast<SFx>(v[f]); }
            }
            w.srsp[static_cast<size_t>(l)] = rs.data();
            srwp[static_cast<size_t>(l)] = rw.data();
        }
        return ok;
    }
    void configure_lane_(FullAl& al) const {
        al.set_free_ends_trusted(s_.free_ends);
        al.set_traceback(s_.traceback);
        al.set_hb_cutoff(s_.hb_cutoff);
        al.set_rowwise_full(s_.rowwise_full);
        al.set_soft_impl(s_.soft_impl);
        al.set_soft_f32(s_.soft_f32);
        al.set_soft_temperature(s_.soft_temperature);
    }
    void configure_lane_(BandAl& al) const {
        al.set_free_ends_trusted(s_.free_ends);
        al.set_traceback(TracebackMode::Scores);
        al.set_soft_impl(s_.soft_impl);
        al.set_soft_f32(s_.soft_f32);
        al.set_soft_temperature(s_.soft_temperature);
    }
    static void set_inter_params_(InterJobT<T>& job, const AlignParams& P, const std::vector<T>& blkT) {
        job.blk = blkT.data(); job.nalpha = P.matrix.size();
        job.go_a = static_cast<T>(P.gap_open_a); job.ge_a = static_cast<T>(P.gap_extend_a);
        job.go_b = static_cast<T>(P.gap_open_b); job.ge_b = static_cast<T>(P.gap_extend_b);
        job.linear = GM == GapModel::Linear ? 1 : 0;
        job.prof_max = inter_profile_max();
    }
    // cast_block_ + set_inter_params_ for the batch's params, except that a float32
    // tracked group reads their once-cast stack (OwnedParams) instead of casting K
    // matrices again.
    void block_for_(InterJobT<T>& job, std::vector<T>& blkT) const {
        const T* pp = params_->stack_or_null();
        if (!pp) cast_block_(params_->p, blkT);
        set_inter_params_(job, params_->p, blkT);
        if (pp) job.blk = pp;
    }
    // A table fill's tables for a group of W lanes, M + 1 rows of n + 1 cells.  Affine has
    // two layouts, both in buf.VM's allocation with buf.VX / buf.VY aliasing it
    // (PlacedVec::alias): ONE table of three vectors a cell (VX, VY one and two vectors on;
    // adopt_interleaved then indexes cells at 3 W) where the table is within one_max bytes
    // (inter_one_table_max_bytes, simd_levels.hpp), else three tables one after another.
    // Not for a score kernel's rows: wire_inter_rows_.
    template <class TT>
    static void wire_inter_tables_(InterJobT<TT>& job, DpBufferT<TT>& buf, int M, int n, size_t W, size_t one_max) {
        const size_t sz = static_cast<size_t>(M + 1) * (static_cast<size_t>(n) + 1) * W;
        if constexpr (GM == GapModel::Linear) {
            // Linear's one table rides in the H slot (adopt_interleaved reads buf.H).
            (void)one_max;
            if (buf.H.size() < sz) buf.H.resize(sz);
            job.VM = buf.H.data();
        } else {
            const bool one = 3 * sz * sizeof(TT) <= one_max;
            buf.inter_one = one; job.one = one;
            if (one) {
                if (buf.VM.size() < 3 * sz) buf.VM.resize(3 * sz, false);
                buf.VX.alias(buf.VM.data() + W); buf.VY.alias(buf.VM.data() + 2 * W);
            } else {
                // Three tables, in the SAME allocation as the one table: a worker whose
                // groups take both layouts in turn then warms one block of memory, not two
                // -- with separate VX / VY buffers the shared fill of groups around the
                // layout's limit ran at 15000 Mcell/s where either layout alone ran 21000-
                // 26000 (nighthaven, 6 threads, L130-L150).  The tables sit staggered in
                // their pages (inter_table_stagger): three store streams at ONE page offset
                // is the placement that was slow on Alder Lake and on Piledriver (three
                // page-aligned mappings: 1000 Mcell/s against 1360 for the same tables
                // staggered on the heap).
                const size_t r = (sz * sizeof(TT)) % 4096;
                const size_t d = inter_table_stagger((static_cast<size_t>(n) + 1) * W * sizeof(TT));
                const size_t g = ((d + 4096 - r) % 4096) / sizeof(TT);   // elements; whole vectors
                const size_t ox = sz + g, oy = 2 * (sz + g);
                if (buf.VM.size() < oy + sz) buf.VM.resize(oy + sz, false);
                buf.VX.alias(buf.VM.data() + ox); buf.VY.alias(buf.VM.data() + oy);
            }
            job.VM = buf.VM.data(); job.VX = buf.VX.data(); job.VY = buf.VY.data();
        }
    }
    // The largest group table the one-table layout takes in this batch's calls.
    size_t one_table_max_(const LevelKernels& K) const noexcept {
        return inter_one_table_max_bytes(s_.n_threads, threads_share_cores(s_.n_threads), K.level);
    }
    // The inter-pair score kernels' rows (one row a table: three separate rows for affine).
    static void wire_inter_rows_(InterJobT<T>& job, DpBuffer& buf, size_t sz) {
        if constexpr (GM == GapModel::Linear) {
            if (buf.H.size() < sz) buf.H.resize(sz);
            job.VM = buf.H.data();
        } else {
            for (auto* v : {&buf.VM, &buf.VX, &buf.VY}) if (v->size() < sz) v->resize(sz);
            job.VM = buf.VM.data(); job.VX = buf.VX.data(); job.VY = buf.VY.data();
        }
    }
    static void run_inter_fill_(const LevelKernels& K, InterJobT<T>& job) {
        K.template of<T>().inter_fill(job);
    }
    // Score only (grad_mode None, Full): the same lanes on ONE row per table, each lane's
    // score out in job.best; false when the level has no such kernel.
    static bool has_inter_score_(const LevelKernels& K) {
        return K.template of<T>().inter_score != nullptr;
    }
    static void run_inter_score_(const LevelKernels& K, InterJobT<T>& job) {
        K.template of<T>().inter_score(job);
    }
    // Linear Global takes the shared fill only from 4 lanes: below that (DNA, W=2) the own
    // fill wins (0.76x on SSE2).  Alphabets over 8 used to be excluded too, on a 1.10-1.22x
    // measured against the old baseline-compiled own fill; re-measured 2026-10-23 against the
    // leveled striped linear kernel (nighthaven AVX2, protein, inter / own): hard L20-80
    // 0.54-0.85 at 1 thread and 0.67-0.87 at 12 for every type, score-only 0.09-0.78 — so the
    // exclusion is gone, and the per-pair caps in inter_eligible_ take the bands that lose.
    bool linear_fill_ok_(const LevelKernels& K) const {
        return !(GM == GapModel::Linear && AM != AlignMode::Local && inter_w_(K) < 4);   // Glocal: Global's recurrence
    }
    // The vector backend the batch's inter-pair fills run on, or -1 (every pair its own
    // fill).
    int inter_backend_() const {
        const int backend = (kernel_ == kBackendAuto) ? global_default_backend() : kernel_;
        if (backend < 0) return -1;
        const LevelKernels& K = level_kernels(backend);
        if (inter_w_(K) <= 0) return -1;
        if (!linear_fill_ok_(K) && grad_mode_ != GradMode::Soft) return -1;
        return backend;
    }
    // Whether pair i joins an inter-pair fill on `backend` (else: its own fill).  rows: for
    // score_only_, whose shared score kernel keeps one row per table, not the tables.
    // Whether a pair's own fill is Grid below hb_cutoff (Aligner::grid_ok_'s floor for the
    // floating types, grid_float_min_rows): inter_pair_fits' one-thread budget asks.
    bool grid_own_(size_t la, size_t lb, const AlignParams& p, bool tracked, bool soft, int level) const noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            const int f = grid_float_min_rows<T>(level, GM == GapModel::Linear, AM == AlignMode::Local);
            if (f <= 0 || tracked || soft || s_.hb_cutoff != BatchSettings{}.hb_cutoff ||
                !(s_.traceback == TracebackMode::Default || s_.traceback == TracebackMode::Grid) ||
                std::min(la, lb) < static_cast<size_t>(f))
                return false;
            if constexpr (GM == GapModel::Affine)
                if (!(p.gap_open_a >= 0 && p.gap_open_b >= 0)) return false;
            if constexpr (AM == AlignMode::Local) return p.gap_extend_a >= 0 && p.gap_extend_b >= 0;
            return true;
        } else {
            (void)la; (void)lb; (void)p; (void)tracked; (void)soft; (void)level;
            return false;
        }
    }
    bool inter_eligible_(size_t i, const LevelKernels& K, bool rows, bool band_take = true) const {
        if (len_a(i) == 0 || len_b(i) == 0) return false;
        // An nw_sat pair past the quarter-range bound runs the saturating regime, which the
        // inter-pair kernels do not have: its own fill (nw_int_bound_check, aligner.hpp).
        if constexpr (nw_sat<T>)
            if (nw_int_bound_check<T, AM == AlignMode::Local, false>(params_->ib, static_cast<int>(len_a(i)), static_cast<int>(len_b(i))) != 0)
                return false;
        // The byte budget of the tables: every hard and soft fill, and a grad_mode None call
        // that keeps paths (it runs the hard fill, tables and all).
        if (!rows &&
            !inter_pair_fits<T>(len_a(i), len_b(i), GM == GapModel::Affine,
                                grad_mode_ == GradMode::Soft, inter_w_(K), K.d.inter_w, s_.n_threads == 1, K.level,
                                alpha_->size() <= 8, threads_share_cores(s_.n_threads),
                                grid_own_(len_a(i), len_b(i), params_->p, tracked_, grad_mode_ == GradMode::Soft, K.level),
                                AM != AlignMode::Local, s_.n_threads, physical_cores_once()))
            return false;
        // Linear hard fill: the shared fill gathers per lane-cell over 8 letters (the own
        // striped kernel reads a profile row) and blends on masks up to 8; its cell cap per
        // level and type, inter_linear_cap (simd_levels.hpp).
        if constexpr (GM == GapModel::Linear)
            if (grad_mode_ != GradMode::Soft &&
                (len_a(i) + 1) * (len_b(i) + 1) > inter_linear_cap<T, AM != AlignMode::Local>(alpha_->size(), K.level))
                return false;
        // Score only: a pair whose own fill runs the adaptive band leaves the shared score
        // kernel (band_score_own, simd_levels.hpp).
        if constexpr (AM == AlignMode::Global && std::is_floating_point_v<T>)
            if (rows && band_take && band_batch_ok_(params_->p, tracked_) &&
                band_score_own<T>(alpha_->size(), len_a(i), len_b(i), GM == GapModel::Affine, K.level))
                return false;
        // Hirschberg pairs past the cutoff split: no shared fill.  Score only keeps no path, so
        // the question does not arise there: until 2026-12-27 it sent int16 / int32 affine
        // Global and Glocal DNA pairs of 513 rows and more to their own score kernel (8900
        // Mcell/s on unrelated pairs, nighthaven AVX2) from groups that run them at 15000.
        // Groups of int16 lanes only.  For wider lanes the rule had been standing in for a
        // cap that AVX-512 lacks: its int32 groups run affine pairs at 8100-10400 Mcell/s,
        // under the own kernel on unrelated pairs from L900 (10950-12050) and far under the
        // band on related ones (5 % + 2 % divergent L1500: 34900), so there it stays.
        return (rows && sizeof(T) == 2) || !hb_splits(own_tb_(tracked_), s_.traceback == TracebackMode::Default ? FullAl::kAutoPointerCells : 0, s_.hb_cutoff, len_a(i), len_b(i));
    }
    // The band-first rule of a Global score-only plan (ensure_plan_): the share of the table
    // under which a pair's own band beats the int16 groups, per level; which pairs are asked;
    // and whether the batch asks at all.  Floating T: 0.20 / 0.16 (affine / linear) on AVX2,
    // 0.095 on AVX-512 (the tables are at the rule).  Integer T the same: the groups are the
    // same int16 groups and the band the same band (nighthaven AVX2, 2026-12-27, int16 and
    // int32, own Mcell/s against the groups' 15000 affine / 19800 linear, L400-L640: affine
    // 2 % + 1 % 20600-33000, 5 % + 2 % 16400-18300, 10 % + 6 % 10500-13800; linear 26100-
    // 41700, 25100-33600, 11800-16300).
    // `wide`: the groups run lanes wider than int16 (an int32 / int64 batch's own groups, an
    // int64 batch's int32 ones).  Those are 2-5x slower than the band wherever it holds at
    // all (solace AVX-512, int32 linear, shared / own: 2 % + 1 % L900 15600 / 58000, 5 % + 2 %
    // 15500 / 36600; unrelated, where it declines, 17400 / 17600).  The bound is the band's
    // speed over the groups': ~3200 Mcell/s over its share, against AVX-512 int32 groups at
    // 12400 (linear) / 8100 (affine): 0.25.  (With the band's own budget, 0.5, as the bound,
    // 10 % + 6 % divergent L320-L400 linear ran its band at 8500-10200 against 12400.)
    // Elsewhere wide groups are rare (their caps end them early) and slower still
    // (AVX2 int32 linear 6600): 0.45.
    double band_share_(int level, bool wide = false) const noexcept {
        double aff = 0.20, lin = 0.16, wid = 0.45;
#if !(defined(__aarch64__) || defined(_M_ARM64))
        if (level == static_cast<int>(SimdLevel::Avx512)) { aff = lin = 0.095; wid = 0.25; }
#else
        (void)level;
#endif
        if (wide) return wid;
        return GM == GapModel::Affine ? aff : lin;
    }
    // inter_plan_cut's cut of a passing group past one thread's share: only under the
    // compiled score gate (InterScoreGate::big).
    bool big_cut_ok_() const noexcept {
        return gate_override(alpha_->size() <= 8 ? Gate::InterScoreSmallCells : Gate::InterScoreGatherCells) < 0;
    }
    bool band_share_pair_(size_t i) const noexcept {
        const size_t mn = std::min(len_a(i), len_b(i));
        return mn != 0 && mn >= static_cast<size_t>(band_min_len());
    }
    bool band_share_on_(bool rows) const noexcept {
        return (rows || band_share_paths_()) && params_ && alpha_->size() <= 8 && band_mode() != 0 &&
               band_batch_ok_(params_->p, tracked_) && gate_override(Gate::InterScoreSmallCells) < 0;
    }
    // AArch64, linear gaps: the band-first rule for TABLE fills too (paths, hard gradients).
    // The M1's group budgets are wide (int16 12 MiB at one thread: linear pairs to ~L850), so
    // related Global pairs of 300-850 residues sat in int16 groups that the band never reaches:
    // spot, 2026-12-27, Global linear paths, 5 % + 2 % divergent, band on / off: int16 and int32
    // L600 1.00, L1000 1.00 (in groups either way), L2000 6.2-6.9 (past the budget); float32
    // (own fills at these sizes) L600 3.2, L1000 3.3.  x86's budgets end the groups near the
    // band's minimum length; affine's three tables end them at ~L500 on the M1 as well.
    // Only where the pair's own fill may take the band's path: the Pointers class.
    bool band_share_paths_() const noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
        if constexpr (GM == GapModel::Linear)
            return grad_mode_ != GradMode::Soft &&
                   (s_.traceback == TracebackMode::Default || s_.traceback == TracebackMode::Pointers ||
                    s_.traceback == TracebackMode::Grid);
#endif
        return false;
    }
    // The share of the table under which the band beats the groups: the score plans' measured
    // values, and for table fills the band's own budget (its paths ran 2.4-3x the groups' at
    // 10 % + 6 % divergence, the widest band the policy runs).
    double band_first_share_(int level, bool wide, bool rows) const noexcept {
        return rows ? band_share_(level, wide) : 0.5;
    }
    // What the adaptive band needs of the batch (Aligner::band_call_ / band_run): untracked,
    // every gap parameter it reads >= 0 (linear gaps: the extends).
    static bool band_batch_ok_(const AlignParams& p, bool tracked) noexcept {
        if (tracked) return false;
        const bool ext = p.gap_extend_a >= 0 && p.gap_extend_b >= 0;
        if constexpr (GM == GapModel::Linear) return ext;
        else return ext && p.gap_open_a >= 0 && p.gap_open_b >= 0;
    }
    // The band rule asks the band: of the pairs it would send to their own fills (`cand`),
    // a few evenly spaced ones are run through band_try under the mode's own policy, the
    // predictor neither read nor moved (BandReq::probe), and the rule applies only if at
    // least half are taken.  Unrelated pairs, which the band declines, thus keep the shared
    // score kernel (2026-12-24, AVX2: their own fills ran at 0.69-0.82 of it from L1000 /
    // L2000).  Up to 8 candidates: no probe, the rule applies (a probe is a pair's fill,
    // and so few pairs seldom fill a group anyway).  Else 1 sample per 32, at most 4.
    // `codes(i, a, b)` hands out pair i's codes.
    template<class Codes>
    // max_frac > 0: ... and only if the samples' fills covered at most that share of their
    // tables (BandReq::cells_done; the float narrow plan's question, where the alternative
    // is an int16 group of known speed) -- then asked of any number of candidates.
    static bool band_probe_(const std::vector<size_t>& cand, const AlignParams& p, int backend, Codes&& codes,
                            double max_frac = 0.0) {
        if (cand.size() <= 8 && !(max_frac > 0.0)) return true;
        const auto f = level_kernels(backend).band_try;
        if (!f) return true;
        std::vector<T> blkT;
        cast_block_(p, blkT);
        // The share question averages over more samples: one pair's share is far from the
        // batch's mean (a pair either proves at the probe's width or pays a second, wider
        // fill; with 2 samples a 5 %-divergent L640 batch, mean share 0.12, was refused).
        const size_t S = max_frac > 0.0 ? std::min<size_t>(8, std::max<size_t>(1, cand.size() / 4))
                                        : std::min<size_t>(4, std::max<size_t>(1, cand.size() / 32));
        size_t yes = 0;
        double done = 0.0, full = 0.0;
        for (size_t k = 0; k < S; ++k) {
            std::span<const uint8_t> a, b;
            codes(cand[(2 * k + 1) * cand.size() / (2 * S)], a, b);
            full += static_cast<double>(a.size()) * static_cast<double>(b.size());
            BandReq q;
            q.a = a.data(); q.m = static_cast<int>(a.size());
            q.b = b.data(); q.n = static_cast<int>(b.size());
            q.blk = blkT.data(); q.tkind = FullAl::kBandTkind; q.nalpha = p.matrix.size();   // (integer T too: 2 / 3 / 4)
            q.go_a = p.gap_open_a; q.ge_a = p.gap_extend_a; q.go_b = p.gap_open_b; q.ge_b = p.gap_extend_b;
            q.linear = GM == GapModel::Linear; q.backend = backend; q.mode = band_mode();
            q.probe = 1;
            double sc = 0;
            if (f(q, sc) == 1) ++yes;
            done += q.cells_done;
        }
        if (max_frac > 0.0 && !(done <= max_frac * full)) return false;
        return 2 * yes >= S;
    }
    // The band rule's inputs, a key of the score-only plans (floating T, Global; else 0):
    // band_global and band_min_len move no gate epoch, and set_params() may change the signs.
    int band_plan_key_() const {
        // (every type: the integer plans ask the band too, band_share_on_)
        if constexpr (AM == AlignMode::Global) {
            if (!params_ || !band_batch_ok_(params_->p, tracked_)) return 1;
            return 2 + band_mode() + 3 * std::min(band_min_len(), 1 << 20);
        } else return 0;
    }

public:
    // Ragged B: one group may mix B lengths (InterJobT::nb) — every lane is padded to the
    // longest, so a group admits a pair only while that padding stays small.
    static bool ragged_ok(size_t shortest, size_t len_b) {
        return len_b * 4 <= shortest * 5 + 16;   // <= 1.25x + 4 columns
    }
    // The inter-pair plan as the next "interpair" call runs it, rebuilt if stale:
    // {pairs in shared groups, pairs on their own fill, groups}.  For nwgrad._tuning
    // sweeps, to see where the gates routed the pairs.  (The score-only gather gate,
    // inter_score_ok, acts per group inside the call and is not reflected here, beyond the
    // refused groups inter_plan_cut sends to their pairs' own fills.)
    std::array<size_t, 3> inter_plan_counts(bool score_only = false) {
        const bool rows = score_only && grad_mode_ == GradMode::None;
        const InterPlan& P = ensure_plan_(rows, narrow_inter_on_(rows));
        return {P.elig.size() + P.nelig.size(), P.other.size(), P.groups.size() + P.ngroups.size()};
    }
    // The plan's groups at T as pair indices, in group order (nwgrad._tuning, tests); the
    // narrow groups (int32 / int64 at the narrower type) are not listed.
    std::vector<std::vector<size_t>> inter_plan_groups(bool score_only = false) {
        const InterPlan& P = ensure_plan_(score_only && grad_mode_ == GradMode::None,
                                          narrow_inter_on_(score_only && grad_mode_ == GradMode::None));
        std::vector<std::vector<size_t>> g;
        g.reserve(P.groups.size());
        for (auto [s, e] : P.groups) g.emplace_back(P.elig.begin() + s, P.elig.begin() + e);
        return g;
    }
private:
    // Whether a plan's groups should all run their pairs' own fills instead: too few of
    // them for the threads (inter_few_groups, simd_levels.hpp).  sets: the plan's (elig,
    // groups) lists; other: its own-fill pairs.
    struct GroupSet { const std::vector<size_t>* elig; const std::vector<std::pair<size_t, size_t>>* groups; };
    [[gnu::noinline]] bool few_groups_(bool rows, std::initializer_list<GroupSet> sets, const std::vector<size_t>& other) const {
        if (s_.n_threads <= 1 || !inter_few_groups_on()) return false;
        auto cells = [&](size_t i) { return static_cast<double>(len_a(i) + 1) * static_cast<double>(len_b(i) + 1); };
        double gc = 0, gmax = 0, oc = 0, omax = 0, pmax = 0;
        size_t pairs = 0, ng = 0;
        for (const GroupSet& gs : sets)
            for (const auto& [b, e] : *gs.groups) {
                double c = 0;
                for (size_t k = b; k < e; ++k) { const double x = cells((*gs.elig)[k]); c += x; pmax = std::max(pmax, x); }
                gc += c; gmax = std::max(gmax, c); pairs += e - b; ++ng;
            }
        if (ng == 0 || ng >= 2 * static_cast<size_t>(s_.n_threads)) return false;
        for (size_t i : other) { const double x = cells(i); oc += x; omax = std::max(omax, x); }
        pmax = std::max(pmax, omax);
        const double thr = static_cast<double>(std::min<size_t>(static_cast<size_t>(s_.n_threads), pairs + other.size()));
        return inter_few_groups(gc, gmax, oc, omax, pmax, thr,
                                inter_few_groups_f(static_cast<size_t>(alpha_->size()), gc / static_cast<double>(pairs), rows,
                                                   GM == GapModel::Linear));
    }
    // InterScoreGate::few: a score-only pass of `pairs` pairs has under two groups a thread.
    bool few_pass_(bool rows, size_t pairs, size_t W) const noexcept {
        return rows && s_.n_threads > 1 && inter_few_groups_on() && pairs < 2 * W * static_cast<size_t>(s_.n_threads);
    }
    struct InterPlan {
        int default_backend = -1000, hb_cutoff = -1;   // what it was built for
        unsigned gate_epoch = ~0u;                      // ... and under which gate overrides
        int threads = -1;                               // ... and n_threads (rows plans; else 0)
        int unit = -1;                                  // ... and unit_plan_min_ (the unit-cost tier's pairs)
        int unit_hole = -1;                             // ... and unit_plan_hole_
        NwIntBound<T> ib;                               // ... and bound facts (integer T)
        // ... and, a floating T's narrow plan, the int16 facts it was cut under
        [[no_unique_address]] std::conditional_t<kFloatNarrow, NwIntBound<std::int16_t>, NoFloatPrep> fnib;
        int band_key = 0;                               // ... and the band rule's inputs (rows plans)
        int backend = -1;                               // every group's vector backend
        std::vector<size_t> elig, other;
        std::vector<std::pair<size_t, size_t>> groups;   // [start, end) into elig
        // Narrow plans only: the groups that run at the narrower type NI, on nbackend.
        int nbackend = -1;
        std::vector<size_t> nelig;
        std::vector<std::pair<size_t, size_t>> ngroups;  // [start, end) into nelig
    };
    // Two plans: plan_ for the fills that keep tables (score_and_grad_inter_, the band
    // groups), plan_rows_ for score_only_ (no byte budget: its kernel keeps rows).  Both
    // only differ for grad_mode None; plan_rows_ stays empty otherwise.  nplan_ and
    // nplan_rows_: the same with the narrow groups split off (narrow_inter_on_()); the
    // band groups keep plan_ (a banded fill is not narrowed).
    InterPlan plan_, plan_rows_, nplan_, nplan_rows_;
    // (floating T) the int16 facts of two narrow plans agree
    template <class P1, class P2>
    static bool same_fnib_(const P1& x, const P2& y) noexcept {
        if constexpr (kFloatNarrow)
            return x.step_max == y.step_max && x.smax_pos == y.smax_pos && x.smax_neg == y.smax_neg &&
                   x.gain == y.gain && x.goneg == y.goneg && x.goa_pos == y.goa_pos && x.gob_pos == y.gob_pos &&
                   x.gea_pos == y.gea_pos && x.geb_pos == y.geb_pos;
        else { (void)x; (void)y; return true; }
    }
    static bool same_bound_(const NwIntBound<T>& x, const NwIntBound<T>& y) noexcept {
        return x.step_max == y.step_max && x.smax_pos == y.smax_pos && x.smax_neg == y.smax_neg &&
               x.gain == y.gain && x.goneg == y.goneg && x.goa_pos == y.goa_pos &&
               x.gob_pos == y.gob_pos && x.gea_pos == y.gea_pos && x.geb_pos == y.geb_pos;
    }

    // ── Inter-pair groups at the narrower type (int32 -> int16, int64 -> int32) ──────
    // The inter-pair counterpart of Aligner::narrow_viterbi_ / narrow_score_: an untracked
    // integer batch's pairs that pass the narrower type's QUARTER RULE (the inter-pair
    // kernels have no saturating regime) form their own groups of NI's width W_NI (twice
    // T's lanes) and run NI's inter-pair kernels; each lane is adopted by an Aligner of NI
    // (Work::nfull), whose walk gives the score, the path, the guide and the hard gradient.
    // Exact: under the quarter rule every table value of the narrow fill equals the wide
    // own fill's, so every comparison and every walk step does; the inter-pair tables are
    // bit-identical to a pair's own fill (the inter-pair contract), and the own fill is the
    // Pointers class -- which a pair joins a group only for (not a splitting Hirschberg
    // pair: the same hb_splits test as T's groups).  The gates are NI's own (byte budget,
    // linear cap, score-only cap: inter_pair_fits / inter_linear_cap / inter_score_ok at NI
    // and W_NI; no new gate).  A pair NI cannot hold, or left in an under-filled narrow
    // group, takes T's plan as before.  Off: NWGRAD_INT_NARROW=0, NWGRAD_INT_NARROW_PATHS=0
    // / =own, a tracked batch, soft (integer batches have none), the scalar backend.
    bool narrow_inter_on_(bool rows = false) const noexcept {
        if constexpr (!kNarrowInter) return false;
        else {
            if constexpr (kFloatNarrow)
                if (rows && !nw_float_narrow_rows_on()) return false;
            if (tracked_ || grad_mode_ == GradMode::Soft || !params_) return false;
            const int m = int_narrow_mode().load(std::memory_order_relaxed);
            const bool on = m >= 0 ? m != 0 : FullAl::int_narrow_env();
            if (!on || !(int_narrow_paths() & kIntNarrowInter)) return false;
            // (floating T: on the caller's thread, before the plan and the workers)
            if constexpr (kFloatNarrow)
                if (!nw_float_narrow_on() || params_->float_prep(float_prep_pays_(*params_)) != 2) return false;
            return params_->nprepared();
        }
    }
    int narrow_inter_backend_() const {
        const int backend = (kernel_ == kBackendAuto) ? global_default_backend() : kernel_;
        if (backend < 0) return -1;
        const LevelKernels& K = level_kernels(backend);
        const TypedKernels<NI>& KN = K.template of<NI>();
        if (!KN.inter_fill || KN.inter_w <= 0) return -1;
        if (GM == GapModel::Linear && AM != AlignMode::Local && KN.inter_w < 4) return -1;   // linear_fill_ok_ at NI
        return backend;
    }
    // NI holds pair i under the quarter rule (a narrow group's first condition).
    bool narrow_holds_(size_t i) const {
        const size_t la = len_a(i), lb = len_b(i);
        return la != 0 && lb != 0 &&
               nw_int_bound_check<NI, AM == AlignMode::Local, false>(params_->nib, static_cast<int>(la), static_cast<int>(lb)) == 0;
    }
    // The pair's own fill would narrow (Aligner::narrow_viterbi_'s bound: NI's plain or
    // saturating regime, wider than the quarter rule -- protein L300 at BLOSUM62 11/1 passes
    // this and not that, and went on to int32 groups of 4 lanes at 0.62 of its own fill's
    // speed on wloczykij).
    bool own_narrow_holds_(size_t i) const {
        const size_t la = len_a(i), lb = len_b(i);
        return la != 0 && lb != 0 &&
               nw_int_bound_check<NI, AM == AlignMode::Local, false>(params_->nib, static_cast<int>(la), static_cast<int>(lb)) >= 0;
    }
    // The narrow groups' score gate: NI's, but for an int64 batch whose parameters int16
    // holds the int32 caps its own int16-lane score is measured against
    // (inter_score_ok_i64own16, simd_levels.hpp).
    using ScoreGateFn_ = bool (*)(size_t, int, int, bool, ScoreGateMode, bool, int) noexcept;
    ScoreGateFn_ narrow_score_gate_() const noexcept {
        if constexpr (std::is_same_v<T, std::int64_t>) {
            NwIntBound<std::int16_t> b16;
            if (nw_int_bound_narrow(params_->nib, b16)) return &inter_score_ok_i64own16;
        }
        return &inter_score_ok<NI>;
    }
    // own_narrows: a pair left out runs its own fill, narrowed (ensure_plan_'s rule).
    bool narrow_eligible_(size_t i, const LevelKernels& K, bool rows, bool own_narrows = false) const {
        const size_t la = len_a(i), lb = len_b(i);
        if (!narrow_holds_(i)) return false;
        const int Wn = K.template of<NI>().inter_w;
        if (!rows &&
            !inter_pair_fits<NI>(la, lb, GM == GapModel::Affine, false, Wn, K.d.inter_w, s_.n_threads == 1,
                                 K.level, alpha_->size() <= 8, threads_share_cores(s_.n_threads), false,
                                 AM != AlignMode::Local))
            return false;
        // int64: the group runs at int32 lanes, the pair's own fill at int16 lanes where
        // int16 holds it (kInt64NarrowGroupKb, simd_levels.hpp).
        if constexpr (std::is_same_v<T, std::int64_t> && GM == GapModel::Affine) {
            if (!rows && own_narrows && int64_narrow_group_kb(K.level) != 0 &&
                gate_override(Gate::InterGroupBytes) < 0) {
                size_t kb = int64_narrow_group_kb(K.level);
                if (s_.n_threads != 1 && threads_share_cores(s_.n_threads)) kb = kb * kInterSmtBudget16 / 16;
                NwIntBound<std::int16_t> b16;
                if ((la + 1) * (lb + 1) * static_cast<size_t>(Wn) * 3 * sizeof(NI) > (kb << 10) &&
                    nw_int_bound_narrow(params_->nib, b16) &&
                    nw_int_bound_check<std::int16_t, AM == AlignMode::Local, false>(b16, static_cast<int>(la), static_cast<int>(lb)) >= 0)
                    return false;
            }
        } else {
            (void)own_narrows;
        }
        if constexpr (GM == GapModel::Linear)
            if ((la + 1) * (lb + 1) > inter_linear_cap<NI, AM != AlignMode::Local>(alpha_->size(), K.level))
                return false;
        // (a score-only call keeps no path: whether the pair's traceback would split says
        // nothing about its score kernel.  int16 lanes only: see inter_eligible_)
        return (rows && sizeof(NI) == 2) || !hb_splits(own_tb_(tracked_), s_.traceback == TracebackMode::Default ? FullAl::kAutoPointerCells : 0, s_.hb_cutoff, la, lb);
    }

    // Built once and reused until the default ISA changes, the Hirschberg cutoff moves or
    // a fill gate is overridden (nwgrad._tuning):
    // re-sorting 2.5M pairs every training iteration was ~0.9 s of serial work per call.
    // Groups: see the tiles below (default) -- or, with inter_group_tiles = 1, len B runs
    // of len-A-sorted pairs, cut every W and wherever len B outgrows the group's shortest
    // past ragged_ok().
    // The bound facts are part of the key for an integer T (set_params() may move a pair
    // across a bound: int16's saturating regime has no inter-pair kernel, nor has a pair
    // past NI's quarter rule a narrow group); a floating T's are never prepared.
    // The unit-cost tier (bitpar_unit.hpp; band_run): min(m, n) from which this batch's
    // pairs run their own fill, where the tier takes them, and not a shared one; 0: none do.
    // The tier's own conditions, as far as a plan can see them: Global, linear, untracked,
    // hard or none, the band on, and for a call that keeps tables a traceback of the
    // Pointers class (Aligner::band_viterbi_).
    // ... and the hole in it (unit_path_hole): pairs of more than kUnitHoleRows rows need this
    // min(len) instead.  0: none.
    int unit_plan_hole_(bool rows) const {
        if (unit_plan_min_(rows) <= 0 || band_mode() == 2) return 0;
        const int backend = (kernel_ == kBackendAuto) ? global_default_backend() : kernel_;
        return unit_path_hole<T>(!rows, backend, s_.n_threads != 1, s_.n_threads != 1 && threads_share_cores(s_.n_threads));
    }
    int unit_plan_min_(bool rows) const {
        if constexpr (GM == GapModel::Linear && AM == AlignMode::Global) {
            const int mode = band_mode();
            if (mode == 0 || tracked_ || !params_ || grad_mode_ == GradMode::Soft || params_->p.num_sets() != 1) return 0;
            if (!rows && s_.traceback != TracebackMode::Default && s_.traceback != TracebackMode::Pointers &&
                s_.traceback != TracebackMode::Grid) return 0;
            const AlignParams& p = params_->p;
            if (!bitpar_unit_scores(p.matrix.data(), static_cast<std::size_t>(alpha_->size()), p.gap_extend_a, p.gap_extend_b)) return 0;
            const int backend = (kernel_ == kBackendAuto) ? global_default_backend() : kernel_;
            if (backend < 0) return 0;   // the scalar backend: no tier
            return mode == 2 ? 1 : std::max(1, unit_min_len<T>(!rows, backend, s_.n_threads != 1, s_.n_threads != 1 && threads_share_cores(s_.n_threads)));
        } else {
            (void)rows;
            return 0;
        }
    }
    const InterPlan& ensure_plan_(bool rows = false, bool narrow = false) {
        InterPlan& dst = narrow ? (rows ? nplan_rows_ : nplan_) : (rows ? plan_rows_ : plan_);
        const int def_backend = global_default_backend();
        const unsigned epoch = gate_epoch();
        // (floating T: never prepared, so the key compares constants; skipped at compile time)
        const NwIntBound<T> ib = (nw_is_int<T> && params_) ? params_->ib : NwIntBound<T>{};
        const int threads = s_.n_threads;   // every plan depends on the thread count (cuts, budgets, groups a thread)
        const int band_key = rows ? band_plan_key_() : 0;
        const int unit = unit_plan_min_(rows);
        const int unit_hole = unit_plan_hole_(rows);
        if (dst.default_backend == def_backend && dst.hb_cutoff == s_.hb_cutoff && dst.unit == unit && dst.unit_hole == unit_hole &&
            dst.gate_epoch == epoch && dst.threads == threads && dst.band_key == band_key &&
            (!nw_is_int<T> || same_bound_(dst.ib, ib)) &&
            (!kFloatNarrow || !narrow || same_fnib_(dst.fnib, params_->nib))) return dst;
        const size_t N = size();
        InterPlan P;
        P.default_backend = def_backend; P.hb_cutoff = s_.hb_cutoff; P.gate_epoch = epoch; P.threads = threads; P.ib = ib;
        P.band_key = band_key;
        P.unit = unit; P.unit_hole = unit_hole;
        if constexpr (kFloatNarrow) if (narrow) P.fnib = params_->nib;
        const auto unit_pair = [&](size_t i) {
            return unit > 0 && unit_plan_takes(len_a(i), len_b(i), static_cast<size_t>(unit), static_cast<size_t>(unit_hole));
        };
        P.backend = inter_backend_();
        P.nbackend = narrow ? narrow_inter_backend_() : -1;
        if (P.backend < 0 && P.nbackend < 0) {
            P.other.resize(N);
            std::iota(P.other.begin(), P.other.end(), size_t{0});
            dst = std::move(P);
            return dst;
        }
        // inter_plan_cut: a refused group past half a thread's share of the batch's cells is cut
        // ... and a passing one past one thread's share.
        size_t cut = SIZE_MAX, big = SIZE_MAX;
        if (rows && threads > 1) {
            size_t cells = 0;
            for (size_t i = 0; i < N; ++i) cells += (len_a(i) + 1) * (len_b(i) + 1);
            cut = cells / (2 * static_cast<size_t>(threads));
            if (big_cut_ok_()) big = cells / static_cast<size_t>(threads);
        }
        using Key = InterKey;
        auto by_len = [](const Key& x, const Key& y) {
            if (x.len_b != y.len_b) return x.len_b < y.len_b;
            if (x.len_a != y.len_a) return x.len_a < y.len_a;
            return x.i < y.i;
        };
        std::vector<Key> keys, nkeys;
        keys.reserve(N);
        std::vector<size_t> back;   // narrow candidates the narrow groups left: T's plan
        if (P.nbackend >= 0) {
            const LevelKernels& KN = level_kernels(P.nbackend);
            std::vector<size_t> rest;
            // A table fill's pair that NI can hold but NI's gates keep out of a narrow group
            // (the byte budget, the linear cap, an under-filled group) runs its OWN fill,
            // which narrows by itself (Aligner::narrow_viterbi_): it must not fall back to
            // T's plan, whose budget -- wider, measured before the fills narrowed -- put it
            // on a shared fill of half the lanes.  Hard affine, protein, default / better
            // arm before (2026-12-16): nighthaven AVX2 1 thread int64 L160-300 2.4-3.6x
            // (int64 groups under 12 MiB where the own fill runs at int16), int32 L80-140
            // 1.36-1.51; wloczykij sse4 int32 L160-300 1.6-1.85.  Not for a score-only
            // plan (its gates are per group, unmeasured this way), nor where the own fill
            // does not narrow (NWGRAD_INT_NARROW_PATHS=inter, an explicit Scores table).
            // Affine only: with linear gaps T's shared fill is the faster one where the two
            // differ (wloczykij sse4, 2026-12-17, protein int32 path / hard, this rule on /
            // 0.8.0: L100 0.76-0.83, L300 0.84-0.89, 1 to 32 threads; AVX2, AVX-512 and NEON
            // 0.95-1.07, nothing to keep).
            // Floating T, linear too: its shared fill is the floating one (protein L100 linear
            // path, nighthaven: 1675 shared against the int16 class's own 2642).
            const bool own_narrows = !rows && (GM == GapModel::Affine || kFloatNarrow) &&
                                     (int_narrow_paths() & kIntNarrowOwnPath) &&
                                     s_.traceback != TracebackMode::Scores;
            // Floating T, Global, score only, alphabets of up to 8 letters: ask the band first.
            // A pair the int16 groups would take, long enough for the band (band_min_len),
            // runs its OWN fill -- and so the band -- when a probe of the candidates holds
            // within a share of the table under which the band beats the group; else the
            // groups take it.  Without this the groups took close pairs from the band
            // (#94, for a day).  nighthaven AVX2, DNA +2 / -3 with 4 + 2k, 1 thread, double,
            // own (band) Mcell/s and the share its fills covered, by divergence
            // (substitutions + indels) at L320 / L400 / L520 / L600; the int16 groups run
            // 15100 (affine) and 19800 (linear) at every one:
            //   affine  2 % + 1 %  16060 / 21006 / 28031 / 32568  (0.09-0.12)
            //           5 % + 2 %  15573 / 16722 / 18647 / 18890  (0.13-0.17)
            //           7 % + 3 %  10479 / 11701 / 13323 / 14891  (0.22-0.25)
            //          10 % + 6 %  10282 / 10385 / 12307 / 13589  (0.34; declined at L320-400)
            //   linear  2 % + 1 %  20140 / 24780 / 32718 / 37824  (0.09-0.12)
            //           5 % + 2 %  19917 / 23615 / 29446 / 32863  (0.11-0.12)
            //           7 % + 3 %  16711 / 18282 / 19890 / 21011  (0.15-0.20)
            //          10 % + 6 %  11298 / 13486 / 17480 / 19437  (0.27-0.29)
            // So the band wins under ~0.20 of the table (affine) and ~0.16 (linear): between
            // 5 % + 2 % (wins everywhere) and 7 % + 3 % (affine loses; linear loses at L320-400
            // and ties from L520).  The share is the mean over up to 8 sampled pairs.
            // AVX-512: the groups run 32 lanes there, 18500 (affine) / 31000 (linear) Mcell/s
            // on solace, so the band must cover less: with AVX2's bounds close pairs lost at
            // L320-L400 (2-5 % divergence, band / groups: linear 18700-24200 / 31000, affine
            // 13300 / 19400) and won only where the share is ~0.09 (2 % at L520 affine 24500 /
            // 18300, L600 linear 36700 / 31300).  The band's speed is about a constant over its
            // share (AVX-512 linear ~3300 / share, affine ~2200 / share), and 0.11 for affine still lost at 5 % L520 (15700-17600 / 19000): 0.095 for both.
            // SSE: int16's score caps end under band_min_len, so the question never comes up.
            // The integer classes take the same rule (int32 / int64 here, every integer type
            // in T's own plan below): band_share_.
            // An int64 batch's score-only pair that int32 holds never takes the batch's own
            // int64-lane groups: left without an int32-lane group (too few pairs of its length,
            // or past that plan's cap) it runs its own fill, which narrows.  AVX-512, where the
            // int64 row lets Global pairs of up to 2.5 M cells share: a mixed batch's 32 pairs
            // of ~L1000 sat in 8-lane int64 groups at 4600-4900 Mcell/s where their own fills
            // run 23000-37000 (solace, 2026-12-27; linear and affine alike: 3700-4600 against
            // 11400-17300).  Elsewhere the int64 row ends its groups at a few thousand cells
            // (AVX2 2500) or is unmeasured against today's own fills (NEON 450000).
            // An int32 batch likewise, from a size: its 16-lane int32 groups take what the
            // int16 groups left (a small batch: too few pairs of one length), and lose to the
            // pair's own int16 score from L130-L250.  12 pairs, exact L x L, 1 thread, int32
            // group / own (solace, 2026-12-27; related and unrelated alike): affine Global L130
            // 1.05, L160 0.84, L200 0.80, L300 0.65; Local 1.02, 0.81, 0.76, 0.61; linear
            // Global L200 1.23, L300 0.97; Local L200 1.06, L300 0.84.  (AVX2's int32 row ends
            // its groups at ~L60 already; its int64 groups lose only at L40, 0.38-0.54.)
            bool wide_rows_own = false;
            size_t wide_from = 0;   // cells (m+1)(n+1) above which the rule applies
#if !(defined(__aarch64__) || defined(_M_ARM64))
            if constexpr (std::is_same_v<T, std::int64_t>)
                wide_rows_own = rows && KN.level == static_cast<int>(SimdLevel::Avx512);
            else if constexpr (std::is_same_v<T, std::int32_t>) {
                wide_rows_own = rows && KN.level == static_cast<int>(SimdLevel::Avx512);
                wide_from = GM == GapModel::Affine ? 20000 : 65000;
            }
#endif
            auto wide_own = [&](size_t i) {
                return wide_rows_own && (len_a(i) + 1) * (len_b(i) + 1) > wide_from && narrow_holds_(i);
            };
            const double fshare = band_first_share_(KN.level, sizeof(NI) > 2, rows);
            bool fband = false;
            auto fband_pair = [&](size_t i) { return band_share_pair_(i); };
            if constexpr (AM == AlignMode::Global) {
                if (band_share_on_(rows)) {
                    std::vector<size_t> cand;
                    for (size_t i = 0; i < N; ++i)
                        if (!unit_pair(i) && fband_pair(i) && narrow_eligible_(i, KN, rows, own_narrows)) cand.push_back(i);
                    if (!cand.empty())
                        fband = band_probe_(cand, params_->p, P.nbackend,
                                            [&](size_t i, std::span<const uint8_t>& a, std::span<const uint8_t>& b) {
                                                a = codes_a(i); b = codes_b(i);
                                            },
                                            fshare);
                }
            }
            for (size_t i = 0; i < N; ++i) {
                if (unit_pair(i)) P.other.push_back(i);
                else if (fband && fband_pair(i) && narrow_eligible_(i, KN, rows, own_narrows)) P.other.push_back(i);
                else if (narrow_eligible_(i, KN, rows, own_narrows) && float_rows_narrow_ok_(i, P.nbackend, rows))
                    nkeys.push_back({len_b(i), len_a(i), i});
                else if (own_narrows && own_narrow_holds_(i) && !float_linear_keeps_shared_(i, KN.level)) P.other.push_back(i);
                else if (float_rows_own_(i, KN.level, rows)) P.other.push_back(i);
                else if (float_past_bound_own_(i, rows)) P.other.push_back(i);
                else if (wide_own(i)) P.other.push_back(i);
                else rest.push_back(i);
            }
            inter_sort_keys(nkeys);
            inter_plan_cut(nkeys, static_cast<size_t>(KN.template of<NI>().inter_w),
                           InterScoreGate{(rows && KN.template of<NI>().inter_score) ? narrow_score_gate_() : nullptr,
                                          static_cast<size_t>(alpha_->size()), GM == GapModel::Affine, score_gate_mode_(),
                                          s_.n_threads == 1, P.nbackend, true, cut, big,
                                          few_pass_(rows, nkeys.size(), static_cast<size_t>(KN.template of<NI>().inter_w))},
                           P.nelig, P.ngroups, (own_narrows || (wide_rows_own && wide_from == 0)) ? P.other : rest, P.other);
            // (the pairs the cut left over are asked float_rows_own_ too: an under-filled
            // int16 group's pairs otherwise fell through to T's floating groups)
            if (rows && (kFloatNarrow || wide_from != 0)) {
                size_t k = 0;
                for (size_t i : rest) {
                    if (float_rows_own_(i, KN.level, rows) || wide_own(i)) P.other.push_back(i);
                    else rest[k++] = i;
                }
                rest.resize(k);
            }
            back = std::move(rest);
        } else {
            back.resize(N);
            std::iota(back.begin(), back.end(), size_t{0});
        }
        if (P.backend < 0) {
            P.other.insert(P.other.end(), back.begin(), back.end());
            std::sort(P.other.begin(), P.other.end());
            dst = std::move(P);
            return dst;
        }
        const LevelKernels& K = level_kernels(P.backend);
        std::sort(back.begin(), back.end());
        bool band_take = true;
        if constexpr (AM == AlignMode::Global && std::is_floating_point_v<T>)
            if (rows && params_ && band_batch_ok_(params_->p, tracked_)) {
                std::vector<size_t> cand;
                for (size_t i : back)
                    if (!unit_pair(i) && len_a(i) && len_b(i) &&
                        band_score_own<T>(alpha_->size(), len_a(i), len_b(i), GM == GapModel::Affine, K.level))
                        cand.push_back(i);
                if (!cand.empty())
                    band_take = band_probe_(cand, params_->p, P.backend,
                                            [&](size_t i, std::span<const uint8_t>& a, std::span<const uint8_t>& b) {
                                                a = codes_a(i); b = codes_b(i);
                                            });
            }
        // Integer T, Global, score only: the band-first rule of the narrow plan above, for the
        // pairs T's own groups would take (int16: all of them).
        bool iband = false;
        if constexpr (AM == AlignMode::Global && nw_is_int<T>)
            if (band_share_on_(rows)) {
                std::vector<size_t> cand;
                for (size_t i : back)
                    if (!unit_pair(i) && band_share_pair_(i) && inter_eligible_(i, K, rows, band_take)) cand.push_back(i);
                if (!cand.empty())
                    iband = band_probe_(cand, params_->p, P.backend,
                                        [&](size_t i, std::span<const uint8_t>& a, std::span<const uint8_t>& b) {
                                            a = codes_a(i); b = codes_b(i);
                                        },
                                        band_first_share_(K.level, sizeof(T) > 2, rows));
            }
        for (size_t i : back) {
            if (unit_pair(i) || !inter_eligible_(i, K, rows, band_take) || (iband && band_share_pair_(i))) { P.other.push_back(i); continue; }
            keys.push_back({len_b(i), len_a(i), i});
        }
        inter_sort_keys(keys);
        inter_plan_cut(keys, static_cast<size_t>(inter_w_(K)),
                       InterScoreGate{(rows && has_inter_score_(K) && linear_fill_ok_(K)) ? &inter_score_ok<T> : nullptr,
                                      static_cast<size_t>(alpha_->size()), GM == GapModel::Affine, score_gate_mode_(),
                                      s_.n_threads == 1, P.backend, nw_is_int<T>, cut, big,
                                      few_pass_(rows, keys.size(), static_cast<size_t>(inter_w_(K)))},
                       P.elig, P.groups, P.other, P.other);
        if (few_groups_(rows, {{&P.elig, &P.groups}, {&P.nelig, &P.ngroups}}, P.other)) {
            P.other.insert(P.other.end(), P.elig.begin(), P.elig.end());
            P.other.insert(P.other.end(), P.nelig.begin(), P.nelig.end());
            P.elig.clear(); P.groups.clear(); P.nelig.clear(); P.ngroups.clear();
        }
        dst = std::move(P);
        return dst;
    }

    // fill = "interpair": each group one InterJob, then each lane's pair adopts its
    // tables for score, path and gradient; the other pairs run their own fill.  One
    // atomic counter over all tasks.  (SeqPairBatch::score_and_grad_inter_.)
    void score_and_grad_inter_(bool keep) {
        // (a type never narrowed: plan_ and no narrow groups, NG a constant 0, so the worker
        // below is main's -- nighthaven measured +1.2-1.5 % instructions on double linear
        // Global miRNA path at 4 lanes with the narrow dispatch in the loop)
        const InterPlan& PL = kNarrowInter ? ensure_plan_(false, narrow_inter_on_()) : ensure_plan_();
        const auto& elig = PL.elig;
        const auto& other = PL.other;
        const auto& groups = PL.groups;
        const size_t NG = kNarrowInter ? PL.ngroups.size() : 0;
        const size_t G = groups.size(), tasks = NG + G + other.size();
        const size_t own_chunk = claim_chunk_(other.size());
        const bool soft = grad_mode_ == GradMode::Soft;
        // A lazy-guide soft group needs no Viterbi at all, nor a posterior-guide one.
        const bool no_viterbi = soft && (s_.soft_guide_lazy || s_.soft_guide_posterior) && !keep;
        const bool want_post = soft && s_.soft_guide_posterior && !keep;
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            WorkLease lease(*this);
            Work& w = *lease;
            std::vector<const unsigned char*> a, b;
            std::vector<int> m, bi, bj, nb;
            std::vector<T> best, blkT;
            SoftGroup<double>& sgd = w.sgd; SoftGroup<float>& sgf = w.sgf;   // pooled: see Work
            std::vector<int> sok, sgp;
            std::vector<double> slogz, scnt, sgap;
            std::vector<int> cM_;   // tracked soft: each lane's chunk M (its row stride)
            Claims cl{idx, tasks, NG + G, own_chunk};
            UnitAhead ua;
            if (!soft) unit_ahead_init_(ua, false);
            for (size_t t; cl.next(t); ) {
                if constexpr (kNarrowInter) {
                    if (t < NG) { run_narrow_group_(PL, PL.ngroups[t].first, PL.ngroups[t].second, w, keep); continue; }
                    t -= NG;
                }
                if (t >= G) {
                    if (ua.unit > 0) unit_ahead_(ua, other.data(), t - G, s_.n_threads == 1 ? other.size() : cl.end - (NG + G));
                    run_full_(other[t - G], w, keep);
                    continue;
                }
                // (not a structured binding: the soft pass's lambda captures s, and clang
                // cannot capture a structured binding inside an OpenMP region)
                const size_t s = groups[t].first, e = groups[t].second;
                const size_t real = e - s;
                const LevelKernels& K = level_kernels(PL.backend);
                const int W = inter_w_(K);
                a.assign(W, nullptr); b.assign(W, nullptr); m.assign(W, 0);
                bi.assign(W, 0); bj.assign(W, 0); best.assign(W, T(0));
                int M = 0, n = 0;
                bool ragged = false;
                nb.assign(W, 0);
                for (int l = 0; l < W; ++l) {
                    // Short group: the spare lanes repeat the last pair; results dropped.
                    const size_t i = elig[s + std::min<size_t>(l, real - 1)];
                    a[l] = codes_a(i).data(); b[l] = codes_b(i).data();
                    m[l] = static_cast<int>(len_a(i));
                    nb[l] = static_cast<int>(len_b(i));
                    M = std::max(M, m[l]);
                    n = std::max(n, nb[l]);
                    ragged |= nb[l] != nb[0];
                }
                const size_t gstride_ = ragged ? static_cast<size_t>(n) + 1 : 0;
                const AlignParams& P = params();
                constexpr bool lin = GM == GapModel::Linear;
                const bool skip_fill = no_viterbi || !linear_fill_ok_(K);
                InterJobT<T> job{};
                job.a = a.data(); job.m = m.data(); job.b = b.data(); job.n = n; job.M = M;
                job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
                if (ragged) job.nb = nb.data();
                auto& buf = w.buf;
                const bool tl = tracked_ && !skip_fill;   // tracked lanes, set up before the fill
                if (tl) {
                    tracked_lanes_(w, w.lanes, W, real, elig, s);
                    job.tr = w.tjobs.data();
                }
                if (!skip_fill) {
                    block_for_(job, blkT);
                    wire_inter_tables_(job, buf, M, n, static_cast<size_t>(W), one_table_max_(K));
                    job.best = best.data(); job.best_i = bi.data(); job.best_j = bj.data();
                    run_inter_fill_(K, job);
                }
                // Soft lanes share the forward-backward too (one soft_impl, not "log",
                // one temperature — batch-wide here), when the weights fit.
                bool soft_group = soft_fn_ok_(K) && soft && s_.soft_impl != SoftImpl::Log;
                const size_t nnk = nn_;
                int SW = 0;   // the soft pass's lanes (a float32 batch's double pass: W / SW chunks)
                if (soft_group) {
                    // Tracked: outputs per lane and row; chunk c's at c*M rows (its own M
                    // is the stride inside it).
                    const size_t ccnt = tracked_ ? static_cast<size_t>(M) * alpha_->size() : nnk;
                    const size_t cgap = tracked_ ? 4 * (static_cast<size_t>(M) + 1) : 4;
                    auto run = [&](auto& sg) {
                        using SFx = typename std::remove_reference_t<decltype(sg)>::type;
                        bool fin = sg.weights(P, s_.soft_temperature, lin);
                        if (fin && tracked_) fin = soft_lanes_<SFx>(w, W, real, elig, s, P);
                        soft_group = fin;
                        if (!fin) return;
                        SW = sg.lanes(K);
                        slogz.resize(W); scnt.resize(W * ccnt); sgap.resize(W * cgap); sok.assign(W, 0);
                        cM_.assign(static_cast<size_t>(W), 0);
                        if (want_post) sgp.assign(static_cast<size_t>(M + 1) * W, 0);
                        for (int c = 0; c < W && static_cast<size_t>(c) < real; c += SW) {
                            int Mc = 0;
                            for (int l = c; l < c + SW; ++l) Mc = std::max(Mc, m[l]);
                            if (tracked_) for (int l = c; l < c + SW; ++l) cM_[static_cast<size_t>(l)] = Mc;
                            sg.run(K, n, Mc, SW, a.data() + c, m.data() + c, b.data() + c,
                                   ragged ? nb.data() + c : nullptr, job.align_mode,
                                   slogz.data() + c, scnt.data() + c * ccnt, sgap.data() + c * cgap,
                                   sok.data() + c,
                                   want_post ? sgp.data() + static_cast<size_t>(c) * (M + 1) : nullptr,
                                   tracked_ ? w.srsp.data() + c : nullptr,
                                   tracked_ ? w.template srwp_of<SFx>().data() + c : nullptr);
                        }
                        // The lanes float32 refused: remembered per pair (kF32Refused); their
                        // own path below runs double directly, as on later calls.
                        if constexpr (std::is_same_v<SFx, float>)
                            for (size_t l = 0; l < real; ++l)
                                if (!sok[l]) flags_[elig[s + l]] |= kF32Refused;
                    };
                    // The float32 pass unless every pair of the group refused float32 before
                    // (under these params, temperature and precision; kF32Refused), then the
                    // double pass directly.  A pair's path depends on its own data and the call
                    // history only, never on thread timing, and a later call repeats it: a group
                    // float32 took no lane of (every lane refused, or the weights or a lane's
                    // rows out of float32's range) reruns in double at once, all its pairs
                    // marked, so the next call's double pass gives the same results; a group
                    // float32 took some lanes of takes them again, and its refused lanes run
                    // their own path in double both times.
                    bool f32 = false;
                    if (soft_f32_() && soft_f32_fits(K.level, alpha_->size(), M, n, GM == GapModel::Linear, true))
                        for (size_t l = 0; l < real; ++l) f32 |= !(flags_[elig[s + l]] & kF32Refused);
                    if (f32) {
                        run(sgf);
                        bool took = false;
                        if (soft_group)
                            for (size_t l = 0; l < real; ++l) took |= sok[l] != 0;
                        if (!took) {
                            for (size_t l = 0; l < real; ++l) flags_[elig[s + l]] |= kF32Refused;
                            soft_group = true;
                            run(sgd);
                        }
                    } else {
                        run(sgd);
                    }
                }
                for (size_t l = 0; l < real; ++l) {
                    const size_t i = elig[s + l];
                    SoftLane lane{};
                    const bool use = soft_group && sok[l];
                    if (use && tracked_) {
                        const int c = static_cast<int>(l) / SW * SW, Mc = cM_[l];
                        const size_t na = alpha_->size();
                        lane = {slogz[l],
                                scnt.data() + static_cast<size_t>(c) * static_cast<size_t>(M) * na +
                                    (l - static_cast<size_t>(c)) * static_cast<size_t>(Mc) * na,
                                sgap.data() + static_cast<size_t>(c) * 4 * (static_cast<size_t>(M) + 1) +
                                    (l - static_cast<size_t>(c)) * 4 * (static_cast<size_t>(Mc) + 1)};
                        if (want_post) {
                            lane.gpost = sgp.data() + static_cast<size_t>(c) * (M + 1) + (l - c);
                            lane.gstride = SW;
                        }
                    } else if (use) {
                        lane = {slogz[l], scnt.data() + l * nnk, sgap.data() + l * 4};
                        if (want_post) {
                            const int c = static_cast<int>(l) / SW * SW;
                            lane.gpost = sgp.data() + static_cast<size_t>(c) * (M + 1) + (l - c);
                            lane.gstride = SW;
                        }
                    }
                    if (skip_fill) run_soft_lane_(i, w, use ? &lane : nullptr, keep);
                    else run_interleaved_(i, w, W, static_cast<int>(l), best[l], bi[l], bj[l],
                                          use ? &lane : nullptr, gstride_, keep,
                                          tl ? &w.lanes[l] : nullptr);
                }
            }
        };
        run_workers_(tasks, worker);
    }

    // The banded grouping: the plan's eligible pairs re-sorted, within each run of equal
    // (backend, len B), by where the guide runs (its column at the middle row of A, then
    // len A) — lanes whose bands overlap make the union each row computes narrow.  Speed
    // only.  Rebuilt when the plan is, or after a score_and_grad() (which recomputes
    // every guide).  Hard affine only: soft and linear pairs run their own banded path
    // in PAIR order (walking them permuted measured 5-10 % slower).
    struct BandGroups {
        size_t full_calls = static_cast<size_t>(-1);
        int default_backend = -1000, hb_cutoff = -1;
        NwIntBound<T> ib;
        std::vector<size_t> elig, other;
        std::vector<std::pair<size_t, size_t>> groups;
    };
    BandGroups band_;
    size_t full_calls_ = 0;

    void ensure_band_groups_() {
        ensure_plan_();
        if (band_.full_calls == full_calls_ && band_.default_backend == plan_.default_backend &&
            band_.hb_cutoff == plan_.hb_cutoff && same_bound_(band_.ib, plan_.ib))
            return;
        BandGroups Bg;
        Bg.full_calls = full_calls_;
        Bg.default_backend = plan_.default_backend; Bg.hb_cutoff = plan_.hb_cutoff; Bg.ib = plan_.ib;
        Bg.other = plan_.other;
        const bool shared = GM == GapModel::Affine && grad_mode_ != GradMode::Soft;
        std::vector<size_t> E;
        if (shared) E = plan_.elig;
        else Bg.other.insert(Bg.other.end(), plan_.elig.begin(), plan_.elig.end());
        std::sort(Bg.other.begin(), Bg.other.end());
        Bg.elig = E;
        struct Key { int mid, len_a; size_t i; };
        std::vector<Key> keys;
        const size_t W = E.empty() ? 0 : static_cast<size_t>(inter_w_(level_kernels(plan_.backend)));
        for (size_t s = 0; s < E.size();) {
            size_t e = s + 1;
            while (e < E.size() && len_b(E[e]) == len_b(E[s])) ++e;
            keys.clear();
            for (size_t k = s; k < e; ++k) {
                const size_t i = E[k];
                const int la = static_cast<int>(len_a(i));
                keys.push_back({guide_ptr_(i)[la / 2], la, i});
            }
            std::sort(keys.begin(), keys.end(), [](const Key& x, const Key& y) {
                if (x.mid != y.mid) return x.mid < y.mid;
                if (x.len_a != y.len_a) return x.len_a < y.len_a;
                return x.i < y.i;
            });
            for (size_t k = s; k < e; ++k) Bg.elig[k] = keys[k - s].i;
            for (size_t g = s; g < e; g += W) {
                const size_t ge = std::min(e, g + W);
                if (inter_group_filled(ge - g, W)) Bg.groups.emplace_back(g, ge);
                else Bg.other.insert(Bg.other.end(), Bg.elig.begin() + g, Bg.elig.begin() + ge);
            }
            s = e;
        }
        band_ = std::move(Bg);
    }

    // banded_grad() under fill = "interpair": each group a GuideBanded InterJob, every
    // lane around its own guide, its tables bit-identical to its own banded fill.
    // (SeqPairBatch::banded_grad_inter_.)
    void banded_grad_inter_(int bandwidth) {
        ensure_band_groups_();
        const auto& elig = band_.elig;
        const auto& other = band_.other;
        const auto& groups = band_.groups;
        const size_t G = groups.size(), tasks = G + other.size();
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            WorkLease lease(*this);
            Work& w = *lease;
            std::vector<const unsigned char*> a, b;
            std::vector<int> m, bi, bj, blo, bhi, ulo, uhi, bri, brj;
            std::vector<T> best, blkT;
            while (true) {
                const size_t t = idx.fetch_add(1, std::memory_order_relaxed);
                if (t >= tasks) break;
                if (t >= G) { run_banded_(other[t - G], w, bandwidth, false); continue; }
                const auto [s, e] = groups[t];
                const size_t real = e - s;
                const size_t i0 = elig[s];
                const LevelKernels& K = level_kernels(plan_.backend);
                const int W = inter_w_(K);
                int M = 0;
                for (size_t l = 0; l < real; ++l)
                    M = std::max(M, static_cast<int>(len_a(elig[s + l])));
                const int n = static_cast<int>(len_b(i0));
                a.assign(W, nullptr); b.assign(W, nullptr); m.assign(W, 0);
                bi.assign(W, 0); bj.assign(W, 0); best.assign(W, T(0));
                bri.assign(W, 0); brj.assign(W, 0);
                blo.assign(static_cast<size_t>(M + 1) * W, 1);
                bhi.assign(static_cast<size_t>(M + 1) * W, 0);
                ulo.assign(M + 1, n + 1); uhi.assign(M + 1, 0);
                for (int l = 0; l < W; ++l) {
                    // Spare lanes: the last pair's codes, no rows (m = 0), empty bands.
                    const size_t i = elig[s + std::min<size_t>(l, real - 1)];
                    a[l] = codes_a(i).data(); b[l] = codes_b(i).data();
                    if (static_cast<size_t>(l) >= real) continue;
                    resolve_guide_(i, w);
                    m[l] = static_cast<int>(len_a(i));
                    if (!tracked_)
                        banded_lane_setup_(i, w, bandwidth, W, l, M, blo.data(), bhi.data(),
                                           ulo.data(), uhi.data(), bri[l], brj[l]);
                }
                if (tracked_) {
                    tracked_lanes_(w, w.blanes, W, real, elig, s, bandwidth);
                    for (size_t l = 0; l < real; ++l)
                        w.blanes[l].banded_lane_rows(W, static_cast<int>(l), M, blo.data(), bhi.data(),
                                                     ulo.data(), uhi.data(), bri[l], brj[l]);
                }
                InterJobT<T> job{};
                job.a = a.data(); job.m = m.data(); job.b = b.data(); job.n = n; job.M = M;
                job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
                if (tracked_) job.tr = w.tjobs.data();
                block_for_(job, blkT);   // affine: this path runs for affine only
                wire_inter_tables_(job, w.buf, M, n, static_cast<size_t>(W), one_table_max_(K));
                job.best = best.data(); job.best_i = bi.data(); job.best_j = bj.data();
                job.blo = blo.data(); job.bhi = bhi.data();
                job.ulo = ulo.data(); job.uhi = uhi.data();
                job.bri = bri.data(); job.brj = brj.data();
                run_inter_fill_(K, job);
                for (size_t l = 0; l < real; ++l)
                    banded_interleaved_(elig[s + l], w, bandwidth, W, static_cast<int>(l),
                                        best[l], bi[l], bj[l], tracked_ ? &w.blanes[l] : nullptr);
            }
        };
        if constexpr (GM == GapModel::Affine) run_workers_(tasks, worker);
        else banded_grad_dynamic_(bandwidth, false);
    }

    // A narrow group's lanes and its job (the narrow groups' common part): every lane's
    // codes and lengths (spare lanes repeat the last pair), the params in NI.
    void narrow_job_(const InterPlan& PL, size_t s, size_t e, int W, NarrowLanes& L, InterJobT<NI>& job) const {
        const size_t real = e - s;
        L.a.assign(W, nullptr); L.b.assign(W, nullptr); L.m.assign(W, 0); L.nb.assign(W, 0);
        L.bi.assign(W, 0); L.bj.assign(W, 0); L.best.assign(W, NI(0));
        L.M = 0; L.n = 0; L.ragged = false;
        for (int l = 0; l < W; ++l) {
            const size_t i = PL.nelig[s + std::min<size_t>(static_cast<size_t>(l), real - 1)];
            L.a[l] = codes_a(i).data(); L.b[l] = codes_b(i).data();
            L.m[l] = static_cast<int>(len_a(i)); L.nb[l] = static_cast<int>(len_b(i));
            L.M = std::max(L.M, L.m[l]); L.n = std::max(L.n, L.nb[l]);
            L.ragged |= L.nb[l] != L.nb[0];
        }
        const AlignParams& P = params_->p;
        job = InterJobT<NI>{};
        job.a = L.a.data(); job.m = L.m.data(); job.b = L.b.data(); job.n = L.n; job.M = L.M;
        job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
        if (L.ragged) job.nb = L.nb.data();
        job.blk = params_->nstack.data(); job.nalpha = P.matrix.size();
        job.go_a = static_cast<NI>(P.gap_open_a); job.ge_a = static_cast<NI>(P.gap_extend_a);
        job.go_b = static_cast<NI>(P.gap_open_b); job.ge_b = static_cast<NI>(P.gap_extend_b);
        job.linear = GM == GapModel::Linear ? 1 : 0;
    }
    // ids[0..real): the lanes' pairs (score only: a narrow group's, or an int8 group's fallback; the
    // hard / path groups keep the PL form above, main's code).
    void narrow_job_ids_(const size_t* ids, size_t real, int W, NarrowLanes& L, InterJobT<NI>& job) const {
        L.a.assign(W, nullptr); L.b.assign(W, nullptr); L.m.assign(W, 0); L.nb.assign(W, 0);
        L.bi.assign(W, 0); L.bj.assign(W, 0); L.best.assign(W, NI(0));
        L.M = 0; L.n = 0; L.ragged = false;
        for (int l = 0; l < W; ++l) {
            const size_t i = ids[std::min<size_t>(static_cast<size_t>(l), real - 1)];
            L.a[l] = codes_a(i).data(); L.b[l] = codes_b(i).data();
            L.m[l] = static_cast<int>(len_a(i)); L.nb[l] = static_cast<int>(len_b(i));
            L.M = std::max(L.M, L.m[l]); L.n = std::max(L.n, L.nb[l]);
            L.ragged |= L.nb[l] != L.nb[0];
        }
        const AlignParams& P = params_->p;
        job = InterJobT<NI>{};
        job.a = L.a.data(); job.m = L.m.data(); job.b = L.b.data(); job.n = L.n; job.M = L.M;
        job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
        if (L.ragged) job.nb = L.nb.data();
        job.blk = params_->nstack.data(); job.nalpha = P.matrix.size();
        job.go_a = static_cast<NI>(P.gap_open_a); job.ge_a = static_cast<NI>(P.gap_extend_a);
        job.go_b = static_cast<NI>(P.gap_open_b); job.ge_b = static_cast<NI>(P.gap_extend_b);
        job.linear = GM == GapModel::Linear ? 1 : 0;
    }
    // A narrow group of the hard / path call (score_and_grad_inter_): the NI fill, then each
    // lane adopted by Work::nfull and walked once for gradient, guide and path -- what
    // run_interleaved_ does at T (untracked; no soft).
    void run_narrow_group_(const InterPlan& PL, size_t s, size_t e, Work& w, bool keep) {
        if constexpr (kNarrowInter) {
            const LevelKernels& K = level_kernels(PL.nbackend);
            const int W = K.template of<NI>().inter_w;
            NarrowLanes& L = w.nw.nl;
            InterJobT<NI> job;
            narrow_job_(PL, s, e, W, L, job);
            wire_inter_tables_(job, w.nw.nbuf, L.M, L.n, static_cast<size_t>(W), one_table_max_(K));
            job.best = L.best.data(); job.best_i = L.bi.data(); job.best_j = L.bj.data();
            K.template of<NI>().inter_fill(job);
            if constexpr (kFloatNarrow)
                if (FloatNarrowStats& st = float_narrow_stats(); st.on.load(std::memory_order_relaxed))
                    st.lanes.fetch_add(static_cast<long long>(e - s), std::memory_order_relaxed);
            const size_t gstride = L.ragged ? static_cast<size_t>(L.n) + 1 : 0;
            NarrowAl& al = w.nw.nfull;
            for (size_t l = 0; l < e - s; ++l) {
                const size_t i = PL.nelig[s + l];
                flags_[i] &= static_cast<uint8_t>(~(kScore | kGrad | kStored));
                al.set_problem(codes_a(i), codes_b(i), params_->p, 0, {}, {}, {},
                               params_->nstack.data(), nullptr, &params_->nib);
                al.adopt_interleaved(w.nw.nbuf, W, static_cast<int>(l), L.best[l], L.bi[l], L.bj[l], gstride);
                score_[i] = al.score();
                if (grad_mode_ == GradMode::Hard) {
                    with_path_(i, al, keep, [&](auto&& mv) {
                        w.g.zero();
                        al.hard_grad_and_guide(w.nw.nbuf, w.g, w.gj, mv);
                        store_grad_(i, w.g);
                        store_guide_(i, w.gj);
                    });
                } else {
                    with_path_(i, al, keep, [&](auto&& mv) { al.path_and_guide(w.nw.nbuf, mv, w.gj); });
                    store_guide_(i, w.gj);
                }
                finish_(i, false, false);
            }
        } else {
            (void)PL; (void)s; (void)e; (void)w; (void)keep;
        }
    }
    // A narrow group of score_only_: NI's inter-pair score kernel under NI's score-only cap
    // (inter_score_ok); false = not run here (the caller runs each pair's own score, which
    // narrows by itself: Aligner::narrow_score_).
    // ids[0..real) on nbackend's NI score kernel (a narrow group of the plan, or the
    // fallback of an int8 group made of narrow-group pairs); false: run their own fills.
    [[gnu::noinline]] bool narrow_score_group_(int nbackend, const size_t* ids, size_t real, Work& w) {
        if constexpr (kNarrowInter) {
            const LevelKernels& K = level_kernels(nbackend);
            const TypedKernels<NI>& KN = K.template of<NI>();
            if (!KN.inter_score) return false;
            const int W = KN.inter_w;
            NarrowLanes& L = w.nw.nl;
            InterJobT<NI> job;
            narrow_job_ids_(ids, real, W, L, job);
            if (!narrow_score_gate_()(alpha_->size(), L.M, L.n, GM == GapModel::Affine, score_gate_mode_(),
                                      s_.n_threads == 1, nbackend) ||
                int8_own_(nbackend, L.nb.data(), static_cast<int>(real), L.M, w.full))   // rows the int8 tier takes
                return false;
            const size_t sz = static_cast<size_t>(L.n + 1) * W;
            if constexpr (GM == GapModel::Linear) {
                if (w.nw.nbuf.H.size() < sz) w.nw.nbuf.H.resize(sz);
                job.VM = w.nw.nbuf.H.data();
            } else {
                for (auto* v : {&w.nw.nbuf.VM, &w.nw.nbuf.VX, &w.nw.nbuf.VY}) if (v->size() < sz) v->resize(sz);
                job.VM = w.nw.nbuf.VM.data(); job.VX = w.nw.nbuf.VX.data(); job.VY = w.nw.nbuf.VY.data();
            }
            job.best = L.best.data();
            KN.inter_score(job);
            if constexpr (kFloatNarrow)
                if (FloatNarrowStats& st = float_narrow_stats(); st.on.load(std::memory_order_relaxed))
                    st.lanes.fetch_add(static_cast<long long>(real), std::memory_order_relaxed);
            for (size_t l = 0; l < real; ++l) {
                const size_t i = ids[l];
                flags_[i] &= static_cast<uint8_t>(~kStored);
                score_[i] = static_cast<double>(L.best[l]);
                finish_(i, false, true);
            }
            return true;
        } else {
            (void)nbackend; (void)ids; (void)real; (void)w;
            return false;
        }
    }

    // ── Own-fill schedulers (SeqPairBatch's, unchanged in substance) ─────────

    // grad_mode None without stored paths: scores only — compute_score per pair, the
    // inter-pair score kernel for the plan's groups — and no Viterbi table or traceback.
    // The guides banded_grad() bands around become PENDING, resolved on first use under
    // the params scored here (gparams_), so they are exactly the guides the eager
    // path would have stored.  Scores are the exact optimum (the Pointers fill's score), as
    // `auto`'s Grid reports too (a float32 hirschberg_pmax pair may report a hair below).
    void score_only_() {
        gparams_ = params_;
        const size_t N = size();
        const bool inter = inter_fill_();
        // The int8 groups (inter8_kernel_impl.inl) when the call qualifies and has pairs for
        // them: then the plan is plan8_'s split of the unnarrowed plan (an int8 group beats the
        // narrower type's; the pairs left over run at T); else the narrowed plan (main's
        // inter-pair groups at the narrower type, "Inter-pair groups at the narrower type").
        const InterPlan& PB = inter ? (kNarrowInter ? ensure_plan_(true, narrow_inter_on_(true)) : ensure_plan_(true)) : plan_;
        Inter8Call c8;
        const Inter8Plan* P8 = inter ? ensure_plan8_(PB, c8) : nullptr;
        if (P8 && P8->groups8.empty()) P8 = nullptr;
        const InterPlan& PL = P8 ? P8->rest : PB;   // main's plan for every pair not in an int8 group
        const std::vector<size_t>& elig = PL.elig;
        const std::vector<size_t>& other = PL.other;
        const auto& groups = PL.groups;
        const size_t NG = (inter && kNarrowInter) ? PL.ngroups.size() : 0;
        const size_t G8 = P8 ? P8->groups8.size() : 0;
        const size_t G = inter ? groups.size() : 0;
        const size_t tasks = inter ? NG + G8 + G + other.size() : N;
        const size_t own_chunk = claim_chunk_(inter ? other.size() : N);
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            WorkLease lease(*this);
            Work& w = *lease;
            std::vector<const unsigned char*> a, b;
            std::vector<int> m, nb;
            std::vector<T> best, blkT;
            // int8 lanes that may have saturated: re-run at T (spill) or, for a group of the
            // base plan's narrow-group pairs (Inter8Plan::narrow_from), at NI as main runs them (nspill)
            std::vector<size_t> spill, nspill;
            // Predictor: skip the int8 run of a group while the fail fraction of the recent
            // groups (an average halved per group, over the lanes that failed or, run at T,
            // would have failed the int8 test -- exact from the T scores) is above the
            // break-even of the level's lane count (inter8_max_fail_).  A group whose lanes
            // cannot overflow at all (inter8_safe_) runs int8 regardless.  The estimate is
            // the batch's, shared by the workers and kept across calls (inter8_fail_q_):
            // per worker and per call, every worker of every call paid one blind int8 group,
            // which at 64 lanes (solace, 8 threads) cost 1.11-1.13 on related DNA L100 Local.
            auto fail8 = [this] { return std::atomic_ref<int>(inter8_fail_q_).load(std::memory_order_relaxed) * (1.0 / kFailQ); };
            auto note8 = [this](size_t fails, size_t real) {
                std::atomic_ref<int> q(inter8_fail_q_);
                const int f = static_cast<int>(static_cast<double>(fails) / static_cast<double>(real) * kFailQ + 0.5);
                q.store((q.load(std::memory_order_relaxed) + f) / 2, std::memory_order_relaxed);   // races only blur it
            };
            auto own = [&](size_t i) {
                flags_[i] &= static_cast<uint8_t>(~kStored);
                set_problem_(w.full, i);
                score_[i] = w.full.compute_score(w.buf);
                finish_(i, false, true);
            };
            const LevelKernels* Kp = inter ? &level_kernels(PL.backend) : nullptr;
            const double max_fail = Kp && P8 ? inter8_max_fail_(Kp->inter_w8) : 0.0;
            // NI's lane count for the narrow fallbacks (0: none in this call)
            size_t WN = 0;
            if constexpr (kNarrowInter)
                if (P8 && PL.nbackend >= 0) WN = static_cast<size_t>(level_kernels(PL.nbackend).template of<NI>().inter_w);
            // One group of `real` pairs vec[s0 .. s0 + real) on the T score kernel.
            auto run16 = [&](const std::vector<size_t>& vec, size_t s0, size_t real) {
                const size_t* ids = vec.data() + s0;
                const LevelKernels& K = *Kp;
                if (!has_inter_score_(K) || !linear_fill_ok_(K)) {
                    for (size_t l = 0; l < real; ++l) own(ids[l]);
                    return;
                }
                const int W = inter_w_(K);
                a.assign(W, nullptr); b.assign(W, nullptr); m.assign(W, 0); nb.assign(W, 0);
                best.assign(W, T(0));
                int M = 0, n = 0;
                bool ragged = false;
                for (int l = 0; l < W; ++l) {
                    const size_t i = ids[std::min<size_t>(l, real - 1)];
                    a[l] = codes_a(i).data(); b[l] = codes_b(i).data();
                    m[l] = static_cast<int>(len_a(i));
                    nb[l] = static_cast<int>(len_b(i));
                    M = std::max(M, m[l]);
                    n = std::max(n, nb[l]);
                    ragged |= nb[l] != nb[0];
                }
                // (int8_own_: a group of long rows the per-pair int8 tier would take; the
                // int8 groups' pairs, <= 127 columns, are never that long)
                if (!inter_score_ok<T>(alpha_->size(), M, n, GM == GapModel::Affine, score_gate_mode_(), s_.n_threads == 1, PL.backend) ||
                    int8_own_(PL.backend, nb.data(), static_cast<int>(real), M, w.full)) {   // short pairs only
                    for (size_t l = 0; l < real; ++l) own(ids[l]);
                    return;
                }
                InterJobT<T> job{};
                job.a = a.data(); job.m = m.data(); job.b = b.data(); job.n = n; job.M = M;
                job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
                if (ragged) job.nb = nb.data();
                if (tracked_) {
                    tracked_lanes_(w, w.lanes, W, real, vec, s0);
                    job.tr = w.tjobs.data();
                }
                block_for_(job, blkT);
                wire_inter_rows_(job, w.buf, static_cast<size_t>(n + 1) * W);
                job.best = best.data();
                run_inter_score_(K, job);
                for (size_t l = 0; l < real; ++l) {
                    const size_t i = ids[l];
                    flags_[i] &= static_cast<uint8_t>(~kStored);
                    score_[i] = static_cast<double>(best[l]);
                    finish_(i, false, true);
                }
            };
            // A narrow group NI's kernel did not take: its pairs' own scores -- or, a floating
            // T's short pairs, T's shared score kernel (float_shared_score_cells_).
            auto narrow_refused = [&](const std::vector<size_t>& vec, size_t s0, size_t real) {
                if constexpr (kFloatNarrow) {
                    const size_t cap = Kp ? float_shared_score_cells_(Kp->level) : 0;
                    size_t big = 0;
                    for (size_t l = 0; l < real; ++l) big = std::max(big, (len_a(vec[s0 + l]) + 1) * (len_b(vec[s0 + l]) + 1));
                    if (cap != 0 && big <= cap && PL.backend >= 0) {
                        const size_t W = static_cast<size_t>(inter_w_(*Kp));
                        for (size_t k = 0; k < real; k += W) run16(vec, s0 + k, std::min(W, real - k));
                        return;
                    }
                }
                for (size_t l = 0; l < real; ++l) own(vec[s0 + l]);
            };
            Claims cl{idx, tasks, inter ? NG + G8 + G : 0, own_chunk};
            UnitAhead ua;
            unit_ahead_init_(ua, true, !inter);
            for (size_t t; cl.next(t); ) {
                if (!inter) {
                    if (ua.unit > 0) unit_ahead_(ua, nullptr, t, s_.n_threads == 1 ? tasks : cl.end);
                    own(t);
                    continue;
                }
                // Groups are taken LONGEST FIRST (the plans hold them by rising length): the
                // workers take tasks as they come, so with the longest group last one worker
                // ran it alone after the others had finished (10 groups of 300-835 residues on
                // 6 threads: the call lasts 13.2 units of work that way, 10.2 this way).
                if (t < NG) {   // a narrow group (narrow_score_group_), else its pairs' own scores
                    const auto [ns, ne] = PL.ngroups[NG - 1 - t];
                    if (!narrow_score_group_(PL.nbackend, PL.nelig.data() + ns, ne - ns, w))
                        narrow_refused(PL.nelig, ns, ne - ns);
                    continue;
                }
                t -= NG;
                if (t < G8) {
                    const auto [s, e] = P8->groups8[t];
                    // A group of narrow-group pairs falls back to main's route for them, the
                    // NI kernel (int32 -> int16): at T, related DNA L100 int32 affine Local
                    // (every group predicted to overflow) read 1.84-1.89x main on solace.
                    const bool nar = WN > 0 && t >= P8->narrow_from;
                    const size_t W = nar ? WN : static_cast<size_t>(inter_w_(*Kp));
                    std::vector<size_t>& sp = nar ? nspill : spill;
                    auto back = [&](const std::vector<size_t>& vec, size_t s0, size_t real) {
                        if (!nar) { run16(vec, s0, real); return; }
                        if (!narrow_score_group_(PL.nbackend, vec.data() + s0, real, w))
                            narrow_refused(vec, s0, real);
                    };
                    const size_t* ids8 = P8->elig8.data() + s;
                    const bool safe = inter8_safe_(ids8, e - s, c8);
                    if (!safe && fail8() > max_fail) {   // predicted to overflow: main's kernel, W at a time
                        for (size_t k = s; k < e; k += W) back(P8->elig8, k, std::min(W, e - k));
                        note8(inter8_fails_(ids8, e - s, c8), e - s);
                        continue;
                    }
                    const size_t before = sp.size();
                    run8_(ids8, e - s, c8, *Kp, sp, own);
                    if (!safe) note8(sp.size() - before, e - s);
                    while (sp.size() >= W) {   // a full group of re-runs
                        back(sp, sp.size() - W, W);
                        sp.resize(sp.size() - W);
                    }
                    continue;
                }
                if (t >= G8 + G) {
                    if (ua.unit > 0)
                        unit_ahead_(ua, other.data(), t - G8 - G, s_.n_threads == 1 ? other.size() : cl.end - (NG + G8 + G));
                    own(other[t - G8 - G]);
                    continue;
                }
                const auto [s, e] = groups[G - 1 - (t - G8)];
                run16(elig, s, e - s);
            }
            // The last re-runs: a group if it fills one (inter_group_filled), else their own fills.
            if (!spill.empty()) {
                if (inter_group_filled(spill.size(), static_cast<size_t>(inter_w_(*Kp)))) run16(spill, 0, spill.size());
                else for (size_t i : spill) own(i);
            }
            if (!nspill.empty()) {
                if (!inter_group_filled(nspill.size(), WN) || !narrow_score_group_(PL.nbackend, nspill.data(), nspill.size(), w))
                    for (size_t i : nspill) own(i);
            }
        };
        run_workers_(tasks, worker);
    }

    // ── The inter-pair int8 score tier (inter8_kernel_impl.inl) ──────────────────
    // A score-only call of an integer batch first runs its short pairs in groups of
    // inter_w8 int8 lanes (twice int16's, four times int32's), proving each lane's score as
    // the striped int8 tier does (score8_kernel_impl.inl): Local exact below 127, Global /
    // Glocal exact above G - 128 with G = min(m, n) * smax_pos <= 126 required up front.
    // A lane that fails runs again at T, in a group of the T kernel's width once a worker
    // has gathered enough of them (else its own fill), so every score is the T kernel's
    // integer.  Preconditions (else the call runs as before): an integer T, untracked, at
    // most 8 letters, every substitution within [-127, 127], gaps >= 0 with go + ge <= 127
    // per side, the level's kernel present; per pair: both lengths <= 127 (the kernel's
    // lane compares are int8) and, Global / Glocal, the gain bound.  Gate inter_score_int8.
    struct Inter8Call {
        std::vector<int8_t> blk;
        int8_t go_a = 0, ge_a = 0, go_b = 0, ge_b = 0;
        int smax_pos = 0;
        int lmin = 0;   // the largest min(m, n) a pair may have (Global / Glocal gain bound)
    };
    struct Inter8Plan {
        const InterPlan* base = nullptr;   // the plan it splits, and that plan's identity
        int base_backend = -1000, base_hb = -1, base_threads = -1; unsigned base_epoch = ~0u;
        int lmin = -1;
        std::vector<size_t> elig8;
        std::vector<std::pair<size_t, size_t>> groups8;
        // groups8[narrow_from ..): pairs of the base plan's narrow groups (fallback at NI);
        // the ones before it: of its T groups or own fills (fallback at T).  An index, not a
        // per-group vector: a new member's destructor and moves grew every BatchEngine
        // instance of the bindings TU and moved gcc's inliner (see inter_plan_cut).
        size_t narrow_from = ~size_t{0};
        InterPlan rest;   // everything else: the base plan's own groups, narrow groups and others
    };
    Inter8Plan plan8_;
    // The int8 predictor's fail fraction (score_only_), in 1/kFailQ, shared by the workers
    // through std::atomic_ref (a plain int: the engine is moved, an atomic member cannot be).
    static constexpr int kFailQ = 1 << 12;
    int inter8_fail_q_ = 0;
    static int inter8_mode_() noexcept {
        const int64_t o = gate_override(Gate::InterScoreInt8);
        if (o >= 0) return o >= 2 ? 2 : static_cast<int>(o);
        static const int64_t v = env_nonneg_int("NWGRAD_INTER_INT8");
        return v < 0 ? 1 : v >= 2 ? 2 : static_cast<int>(v);
    }
    // The call's int8 parameters, or false (the tier does not apply).
    bool inter8_call_(const InterPlan& PL, Inter8Call& c) const {
        if constexpr (!nw_is_int<T> && !kFloatNarrow) { (void)PL; (void)c; return false; }
        else {
            // (floating T: only for the params float narrowing has taken -- prepared by
            // narrow_inter_on_ before the plan this call is given)
            if constexpr (kFloatNarrow)
                if (PL.nbackend < 0 || !params_ || params_->float_prep(false) != 2) return false;
            const int mode = inter8_mode_();
            if (mode == 0 || (mode == 1 && !kInter8Default)) return false;
            // SSE2 has no signed byte max, byte blend or byte shuffle: there the tier is 3.4-4.4x
            // SLOWER than the int16 groups it replaces for int16 and int32 (nighthaven, level
            // forced, us a pair, with / without: miRNA 22 x 50 Local affine 0.935 / 0.273, Global
            // 1.106 / 0.249, DNA 60 x 100 Local 2.90 / 1.35; SSE4 0.108 / 0.205).  int64 keeps it:
            // its own SSE2 groups are slower still (DNA 60 x 100 Local 2.90 / 4.91).
            if (mode == 1 && sizeof(T) < 8 && PL.backend == static_cast<int>(SimdLevel::Baseline)) return false;
            if (PL.backend < 0 || tracked_ || grad_mode_ != GradMode::None || alpha_->size() > 8) return false;
            const LevelKernels& K = level_kernels(PL.backend);
            if (!K.inter_score_i8 || !has_inter_score_(K) || !linear_fill_ok_(K)) return false;
            const AlignParams& P = params_->p;
            if (P.num_sets() != 1) return false;
            auto i8 = [](double v, int lo, int hi, int& out) {
                if (!(v >= lo && v <= hi) || v != std::floor(v)) return false;
                out = static_cast<int>(v); return true;
            };
            const size_t nn = static_cast<size_t>(P.matrix.size()) * P.matrix.size();
            c.blk.resize(nn);
            int smax = 0;
            for (size_t k = 0; k < nn; ++k) {
                int v;
                if (!i8(P.matrix.data()[k], -127, 127, v)) return false;
                c.blk[k] = static_cast<int8_t>(v);
                smax = std::max(smax, v);
            }
            constexpr bool lin = GM == GapModel::Linear;
            int goa = 0, gob = 0, gea, geb;
            if (!lin && (!i8(P.gap_open_a, 0, 127, goa) || !i8(P.gap_open_b, 0, 127, gob))) return false;
            if (!i8(P.gap_extend_a, 0, 127, gea) || !i8(P.gap_extend_b, 0, 127, geb)) return false;
            if (goa + gea > 127 || gob + geb > 127) return false;
            c.go_a = static_cast<int8_t>(goa); c.ge_a = static_cast<int8_t>(gea);
            c.go_b = static_cast<int8_t>(gob); c.ge_b = static_cast<int8_t>(geb);
            c.smax_pos = smax;
            c.lmin = (AM == AlignMode::Local || smax == 0) ? 127 : std::min(127, 126 / smax);
            return true;
        }
    }
    // Gate value 1 (the default): on in every mode.  Instructions per pair, tier on / off,
    // miRNA 22 x 50 score only, wloczykij sse4, 1 thread (A/A 0.91-1.07): int16 affine
    // Global / Local / Glocal 0.51-0.53 / 0.47-0.49 / 0.48-0.54, linear 0.48-0.61; int32
    // 0.22-0.28.  Where every lane overflows (Local match 8; Global unrelated, go 10 /
    // ge 3), the predictor keeps it at 0.99-1.015 (1.22-1.51 without one).
    // AArch64: off, as the per-pair int8 tier (kScoreInt8Default): that kernel lost to int16 on
    // spot (M1) and this one is untimed there.
    static constexpr bool kInter8Default = kInterScoreInt8Default;
    // plan8_ for this call (rebuilt when PL or the length bound changed), or nullptr.
    const Inter8Plan* ensure_plan8_(const InterPlan& PL, Inter8Call& c) {
        if (!inter8_call_(PL, c)) return nullptr;
        Inter8Plan& P = plan8_;
        if (P.base == &PL && P.base_backend == PL.default_backend && P.base_hb == PL.hb_cutoff &&
            P.base_epoch == PL.gate_epoch && P.base_threads == PL.threads && P.lmin == c.lmin &&
            (!nw_is_int<T> || same_bound_(P.rest.ib, PL.ib)) && same_fnib_(P.rest.fnib, PL.fnib)) return &P;
        P = Inter8Plan{};
        P.base = &PL; P.base_backend = PL.default_backend; P.base_hb = PL.hb_cutoff;
        P.base_epoch = PL.gate_epoch; P.base_threads = PL.threads; P.lmin = c.lmin;
        const LevelKernels& K = level_kernels(PL.backend);
        using Key = InterKey;
        std::vector<Key> k8, k8n;   // k8n: the narrow groups' pairs
        auto ok8 = [&](size_t i) {
            const size_t la = len_a(i), lb = len_b(i);
            return std::max(la, lb) <= 127 && std::min(la, lb) <= static_cast<size_t>(c.lmin);
        };
        // The pairs left out of the int8 groups take exactly the base plan's route (main's,
        // narrowing included): only WHOLE base groups whose pairs all fit int8 move, the
        // others stay as they were.  Regrouping the leftovers (the first form) moved a mixed
        // batch's long pairs off main's groups: mixmir (half miRNA, half DNA L300-500) int16
        // Local score 1.15-1.24 on nighthaven (linear +30 % instructions).
        InterPlan& R = P.rest;
        R.default_backend = PL.default_backend; R.hb_cutoff = PL.hb_cutoff; R.gate_epoch = PL.gate_epoch; R.threads = PL.threads;
        R.ib = PL.ib; R.backend = PL.backend; R.nbackend = PL.nbackend;
        if constexpr (kFloatNarrow) R.fnib = PL.fnib;
        auto take = [&](const std::vector<size_t>& elig, const std::vector<std::pair<size_t, size_t>>& groups,
                        std::vector<size_t>& relig, std::vector<std::pair<size_t, size_t>>& rgroups, std::vector<Key>& to) {
            for (const auto& [gs, ge] : groups) {
                bool all = true;
                for (size_t k = gs; k < ge && all; ++k) all = ok8(elig[k]);
                if (all) {
                    for (size_t k = gs; k < ge; ++k) to.push_back({len_b(elig[k]), len_a(elig[k]), elig[k]});
                } else {
                    rgroups.emplace_back(relig.size(), relig.size() + (ge - gs));
                    relig.insert(relig.end(), elig.begin() + static_cast<std::ptrdiff_t>(gs),
                                 elig.begin() + static_cast<std::ptrdiff_t>(ge));
                }
            }
        };
        take(PL.elig, PL.groups, R.elig, R.groups, k8);
        take(PL.nelig, PL.ngroups, R.nelig, R.ngroups, k8n);
        for (size_t i : PL.other) {
            if (ok8(i)) k8.push_back({len_b(i), len_a(i), i});
            else R.other.push_back(i);
        }
        const size_t W8 = static_cast<size_t>(K.inter_w8);
        size_t WN = 0;
        if constexpr (kNarrowInter)
            if (PL.nbackend >= 0) WN = static_cast<size_t>(level_kernels(PL.nbackend).template of<NI>().inter_w);
        inter8_plan_cut(k8, W8, 0, P.elig8, P.groups8, R.nelig, R.ngroups, R.other);
        P.narrow_from = P.groups8.size();
        inter8_plan_cut(k8n, W8, WN, P.elig8, P.groups8, R.nelig, R.ngroups, R.other);
        // Too few groups for the threads once the int8 lanes (the widest) have packed them:
        // no int8 groups, the rest is the base plan as it stands (which passed the same
        // test with its own, narrower groups, or has none).
        if (few_groups_(true, {{&P.elig8, &P.groups8}, {&R.elig, &R.groups}, {&R.nelig, &R.ngroups}}, R.other)) {
            P.elig8.clear(); P.groups8.clear(); P.narrow_from = 0;
            R.elig = PL.elig; R.groups = PL.groups; R.nelig = PL.nelig; R.ngroups = PL.ngroups; R.other = PL.other;
        }
        return &P;
    }
    // The fail fraction above which a group skips its int8 run, per int8 lane count.  An
    // int8 group costs r of the T kernel and each failed lane re-runs at about k: break-even
    // at f = (1 - r) / k.  SSE4 (16 lanes; wloczykij instructions, related DNA L100 Local,
    // the fail fraction swept by mutation): r = 0.44-0.45, f 0.07 / 0.28 / 0.39 / 0.97 read
    // 0.48-0.53 / 0.73 / 0.93 / 1.01-1.03 (k ~ 1.0-1.2): break-even ~0.45 -> 0.4 (0.3 gave
    // up the gain at f 0.28-0.39: 0.84 / 1.02).  At 64 lanes (solace AVX-512) the tier's own
    // gain is smaller (unrelated DNA L100 int16 0.89), and related DNA L100 Local read
    // 1.12-1.15 with the old 1/2 -> 0.08.  32 lanes (AVX2, nighthaven): no loss seen under
    // 1/2, unswept -> 0.3.
    static double inter8_max_fail_(int w8) noexcept {
        return w8 <= 16 ? 0.4 : w8 <= 32 ? 0.3 : 0.08;
    }
    // Local: no lane of the group can reach 127 (smax_pos * min(m, n) < 127), so its int8
    // run cannot fail -- miRNA x site at match 2 (44) never consults the predictor.
    bool inter8_safe_(const size_t* ids, size_t real, const Inter8Call& c) const {
        if (AM != AlignMode::Local) return false;
        for (size_t l = 0; l < real; ++l)
            if (static_cast<long long>(std::min(len_a(ids[l]), len_b(ids[l]))) * c.smax_pos >= 127) return false;
        return true;
    }
    // How many of ids[0..real), already scored at T, the int8 test would have refused:
    // Local a score >= 127, Global / Glocal a score <= G - 128 (exact both ways: see
    // inter8_kernel_impl.inl's head).
    size_t inter8_fails_(const size_t* ids, size_t real, const Inter8Call& c) const {
        size_t f = 0;
        for (size_t l = 0; l < real; ++l) {
            const size_t i = ids[l];
            const double v = score_[i];
            const long long g = static_cast<long long>(std::min(len_a(i), len_b(i))) * c.smax_pos;
            f += AM == AlignMode::Local ? v >= 127.0 : v <= static_cast<double>(g - 128);
        }
        return f;
    }
    // One int8 group: ids[0..real); proven lanes scored, the rest appended to `spill`.
    template <class Own>
    void run8_(const size_t* ids, size_t real, const Inter8Call& c, const LevelKernels& K,
               std::vector<size_t>& spill, Own&& own) {
        struct alignas(64) Blk { int8_t v[64]; };
        static thread_local std::vector<Blk> rows;
        static thread_local std::vector<const unsigned char*> a, b;
        static thread_local std::vector<int> m, nb;
        static thread_local std::vector<int8_t> best;
        const int W = K.inter_w8;
        a.assign(W, nullptr); b.assign(W, nullptr); m.assign(W, 0); nb.assign(W, 0); best.assign(W, 0);
        int M = 0, n = 0;
        bool ragged = false;
        for (int l = 0; l < W; ++l) {
            const size_t i = ids[std::min<size_t>(l, real - 1)];
            a[l] = codes_a(i).data(); b[l] = codes_b(i).data();
            m[l] = static_cast<int>(len_a(i));
            nb[l] = static_cast<int>(len_b(i));
            M = std::max(M, m[l]);
            n = std::max(n, nb[l]);
            ragged |= nb[l] != nb[0];
        }
        // the T kernel's own short-pair gate, at int16's caps (the int8 kernel's are unmeasured)
        if (!inter_score_ok<int16_t>(alpha_->size(), M, n, GM == GapModel::Affine, score_gate_mode_(), s_.n_threads == 1, K.level)) {
            for (size_t l = 0; l < real; ++l) own(ids[l]);
            return;
        }
        InterJobT<int8_t> job{};
        job.a = a.data(); job.m = m.data(); job.b = b.data(); job.n = n; job.M = M;
        job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
        job.linear = GM == GapModel::Linear ? 1 : 0;
        if (ragged) job.nb = nb.data();
        job.blk = c.blk.data(); job.nalpha = static_cast<int>(alpha_->size());
        job.go_a = c.go_a; job.ge_a = c.ge_a; job.go_b = c.go_b; job.ge_b = c.ge_b;
        const size_t row = (static_cast<size_t>(n + 1) * W + sizeof(Blk) - 1) / sizeof(Blk);
        if (rows.size() < 2 * row) rows.resize(2 * row);
        job.VM = rows[0].v; job.VX = rows[row].v;
        job.best = best.data();
        K.inter_score_i8(job);
        for (size_t l = 0; l < real; ++l) {
            const size_t i = ids[l];
            const int v = best[l];
            const int g = std::min(m[l], nb[l]) * c.smax_pos;
            if (AM == AlignMode::Local ? v >= 127 : v <= g - 128) { spill.push_back(i); continue; }
            flags_[i] &= static_cast<uint8_t>(~kStored);
            score_[i] = static_cast<double>(v);
            finish_(i, false, true);
        }
    }

    // A score-only group the per-pair int8 tier (Aligner::score_i8_) would take instead: its
    // own fills then.  The shared kernel holds one pair per lane of T; the int8 striped
    // kernel 16-64 cells of one pair, so for long rows it wins: solace (AVX-512) DNA L1000
    // Local int32, 48 unrelated pairs, the shared route (small alphabets have no cell cap
    // there) read 1.01 of main while fill="striped" (own fills, int8) read 0.37-0.40.  Only
    // where the tier would run (gate 1, Local, untracked, the params within its
    // preconditions, the thread's predictor not expecting an overflow) and every pair's row
    // is at least max(16, score_int8_min_segs) int8 segments: shorter groups stay shared
    // (they are what the shared kernel is for, and an int8 form of it is a separate tier).
    // The test itself is out of line (score8_own in simd_levels.cpp): this TU's inline
    // budget (see Aligner::score_i8_).
    // Not a linear group of few rows (M: its longest A; score_short_rows, simd_levels.hpp):
    // there the per-pair tier's profile and setup cost more than its 16-64 cells a step
    // win back, and the shared kernel is 1.4-2.2x faster (int64, whose groups are int32
    // lanes, keeps the tier: 0.7-1.17).
    template <class Al>
    bool int8_own_(int backend, const int* nb, int real, int M, const Al&) const {
        if constexpr (!nw_is_int<T> || AM != AlignMode::Local) {
            (void)backend; (void)nb; (void)real; (void)M; return false;
        } else {
            if (tracked_ || backend < 0 || !Al::int_narrow_env()) return false;
            if constexpr (GM == GapModel::Linear && sizeof(T) <= 4) {
                if (M <= kScoreShortRowsLinear && score_short_rows_level(backend) &&
                    gate_override(Gate::InterScoreSmallCells) < 0) return false;
            }
            const auto f = level_kernels(backend).score8_own;
            if (!f) return false;
            const NwIntBound<T>& ib = params_->ib;
            const AlignParams& p = params_->p;
            Score8Req q;
            q.nalpha = static_cast<int>(alpha_->size());
            q.go_a = p.gap_open_a; q.ge_a = p.gap_extend_a;
            q.go_b = p.gap_open_b; q.ge_b = p.gap_extend_b;
            q.smax_pos = ib.prepared() ? static_cast<long long>(ib.smax_pos) : -1;
            q.smax_neg = static_cast<long long>(ib.smax_neg);
            q.backend = backend; q.linear = GM == GapModel::Linear; q.key = Al::kScore8Key;
            q.nb = nb; q.real = real;
            return f(q);
        }
    }

    void score_and_grad_dynamic_(bool keep) {
        const size_t N = size();
        const size_t own_chunk = claim_chunk_(N);
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            WorkLease lease(*this);
            Work& w = *lease;
            Claims cl{idx, N, 0, own_chunk};
            UnitAhead ua;
            if (grad_mode_ != GradMode::Soft) unit_ahead_init_(ua, false, true);
            for (size_t i; cl.next(i); ) {
                if (ua.unit > 0) unit_ahead_(ua, nullptr, i, s_.n_threads == 1 ? N : cl.end);
                run_full_(i, w, keep);
            }
        };
        run_workers_(N, worker);
    }

    double length_weight_(double cells) const noexcept {
        if (s_.long_cost_ratio <= 1.0 || s_.weight_hi <= s_.weight_lo) return 1.0;
        const double eff = std::sqrt(cells);
        const double t = std::clamp((eff - s_.weight_lo) / (s_.weight_hi - s_.weight_lo), 0.0, 1.0);
        return 1.0 + (s_.long_cost_ratio - 1.0) * t;
    }

    // Length-sorted, equal-work chunks, one per thread, plus a reserve of the smallest
    // tasks: bounds the DP memory high-water mark at sum-over-chunks rather than
    // n_threads x the global maximum (human proteome, 16 threads: 4.9 vs 30.6 GB).  See
    // the measurements recorded at SeqPairBatch's s_.long_cost_ratio and s_.reserve_frac.
    template<typename Fn>
    void run_sorted_phase_(const std::vector<double>& cost, int nthr, Fn&& task) {
        const size_t N = cost.size();
        std::vector<size_t> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cost[a] < cost[b]; });
        const double total = std::accumulate(cost.begin(), cost.end(), 0.0);
        size_t r = 0;
        {
            const double want = total * std::clamp(s_.reserve_frac, 0.0, 0.5);
            double acc = 0.0;
            while (r < N && acc < want && r + static_cast<size_t>(nthr) < N) acc += cost[order[r++]];
        }
        double chunk_total = 0.0;
        for (size_t i = r; i < N; ++i) chunk_total += cost[order[i]];
        std::vector<size_t> bound(static_cast<size_t>(nthr) + 1, r);
        {
            double acc = 0.0;
            size_t k = 1;
            for (size_t i = r; i < N && k < static_cast<size_t>(nthr); ++i) {
                acc += cost[order[i]];
                if (acc >= chunk_total * static_cast<double>(k) / static_cast<double>(nthr))
                    bound[k++] = i + 1;
            }
            while (k <= static_cast<size_t>(nthr)) bound[k++] = N;
        }
        bound[static_cast<size_t>(nthr)] = N;
        std::atomic<int>    next_worker{0};
        std::atomic<size_t> reserve_idx{0};
        using clk = std::chrono::steady_clock;
        const bool prof = s_.profile;
        if (prof) profile_out.assign(static_cast<size_t>(nthr), PhaseProfile{});
        const auto t_start = clk::now();
        auto since = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double>(b - a).count();
        };
        auto worker = [&]() {
            const int k = next_worker.fetch_add(1, std::memory_order_relaxed);
            WorkLease lease(*this);
            Work& w = *lease;
            PhaseProfile pp;
            const auto t0 = clk::now();
            if (k < nthr) {
                // Descending within the chunk: the buffer reaches its high-water mark on
                // the first task and never reallocates afterwards.
                for (size_t p = bound[static_cast<size_t>(k) + 1]; p > bound[static_cast<size_t>(k)]; --p) {
                    task(order[p - 1], w);
                    if (prof) { pp.chunk_cells += cost[order[p - 1]]; ++pp.chunk_tasks; }
                }
            }
            const auto t1 = clk::now();
            while (true) {   // finished early: drain the reserve, largest first
                const size_t s = reserve_idx.fetch_add(1, std::memory_order_relaxed);
                if (s >= r) break;
                task(order[r - 1 - s], w);
                if (prof) { pp.reserve_cells += cost[order[r - 1 - s]]; ++pp.reserve_tasks; }
            }
            // Chunks no worker claimed (a failed thread launch): never a short sum.
            for (int k2; (k2 = next_worker.fetch_add(1, std::memory_order_relaxed)) < nthr; ) {
                for (size_t p = bound[static_cast<size_t>(k2) + 1]; p > bound[static_cast<size_t>(k2)]; --p) {
                    task(order[p - 1], w);
                    if (prof) { pp.chunk_cells += cost[order[p - 1]]; ++pp.chunk_tasks; }
                }
            }
            const auto t2 = clk::now();
            if (prof && k >= 0 && static_cast<size_t>(k) < profile_out.size()) {
                pp.chunk_s = since(t0, t1); pp.reserve_s = since(t1, t2); pp.finish_s = since(t_start, t2);
                profile_out[static_cast<size_t>(k)] = pp;
            }
        };
        run_workers_(N, worker);
    }

    void score_and_grad_sorted_(bool keep) {
        const size_t N = size();
        const int nthr = std::min<int>(s_.n_threads, static_cast<int>(N));
        std::vector<double> cost(N);
        for (size_t i = 0; i < N; ++i) {
            const double cells = static_cast<double>(len_a(i) + 1) * static_cast<double>(len_b(i) + 1);
            cost[i] = cells * length_weight_(cells);
        }
        run_sorted_phase_(cost, nthr, [&](size_t i, Work& w) { run_full_(i, w, keep); });
    }

    void banded_grad_dynamic_(int bandwidth, bool keep) {
        const size_t N = size();
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            WorkLease lease(*this);
            Work& w = *lease;
            for (size_t i; (i = idx.fetch_add(1, std::memory_order_relaxed)) < N; )
                run_banded_(i, w, bandwidth, keep);
        };
        run_workers_(N, worker);
    }

    // Longest-processing-time-first over a plain atomic counter: banded work is linear
    // in length and fits every thread at once, so the chunked scheduler would be
    // overhead (see SeqPairBatch::banded_grad_lpt_).
    void banded_grad_lpt_(int bandwidth, bool keep) {
        const size_t N = size();
        const double bw = 2.0 * static_cast<double>(bandwidth) + 1.0;
        std::vector<double> cost(N);
        for (size_t i = 0; i < N; ++i)
            cost[i] = static_cast<double>(len_a(i) + 1) * std::min(static_cast<double>(len_b(i) + 1), bw);
        std::vector<size_t> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cost[a] > cost[b]; });
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            WorkLease lease(*this);
            Work& w = *lease;
            for (size_t k; (k = idx.fetch_add(1, std::memory_order_relaxed)) < N; )
                run_banded_(order[k], w, bandwidth, keep);
        };
        run_workers_(N, worker);
    }

    // fn(i) for every i < N, on the batch's threads.  A worker claims a run of adjacent
    // indices: one a claim made the counter's cache line bounce once an item, which for
    // small items (a pair's cigar, its encoding) cost more than the items.  The run is a
    // 64th of a thread's share, so a few expensive items still spread evenly.
    static size_t for_chunk_(size_t N, int threads) noexcept {
        return std::clamp<size_t>(N / (64 * static_cast<size_t>(std::max(1, threads))), 1, 1024);
    }
    template<typename Fn>
    void parallel_for_c_(size_t N, Fn&& fn) const {
        if (N == 0) return;
        const int nt = std::min<int>(s_.n_threads, static_cast<int>(std::min<size_t>(N, 1u << 30)));
        const size_t chunk = for_chunk_(N, nt);
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            for (size_t i; (i = idx.fetch_add(chunk, std::memory_order_relaxed)) < N; )
                for (const size_t e = std::min(N, i + chunk); i < e; ++i) fn(i);
        };
        run_workers_guarded(nt, worker);
    }
    // threads: 0 = call_threads_() (the batch must be sized: it reads the pairs' lengths).
    template<typename Fn>
    void parallel_for_(size_t N, Fn&& fn, int threads = 0) {
        if (N == 0) return;
        const int nt = std::min<int>(threads > 0 ? threads : call_threads_(), static_cast<int>(std::min<size_t>(N, 1u << 30)));
        const size_t chunk = for_chunk_(N, nt);
        std::atomic<size_t> idx{0};
        auto worker = [&]() {
            for (size_t i; (i = idx.fetch_add(chunk, std::memory_order_relaxed)) < N; )
                for (const size_t e = std::min(N, i + chunk); i < e; ++i) fn(i);
        };
        run_workers_guarded(nt, worker);
    }
    // Threads for a pass over `bytes` of sequence (the constructor's encoder), by
    // call_threads_'s rule with a byte for a cell: a worker must have t * K bytes to be
    // worth waking.
    int bytes_threads_(size_t bytes) const noexcept {
        const int nt = s_.n_threads;
        if (nt <= 1 || !nw_call_threads_on()) return std::max(1, nt);
        const double K = thread_pool_enabled() ? kPoolCells : kThreadCells;
        return std::max(1, std::min(nt, static_cast<int>(std::sqrt(static_cast<double>(bytes) / K) + 0.5)));
    }
    template<typename Worker>
    void run_workers_(size_t N, Worker& worker) {
        if (N == 0) return;
        run_workers_guarded(std::min<int>(call_threads_(), static_cast<int>(std::min<size_t>(N, 1u << 30))), worker);
    }
    // Task claims.  The workers of a call take tasks off one atomic counter.  One pair a
    // claim is right for long pairs and for groups; for SHORT pairs on their own fills it
    // made neighbours' results -- scores_ (8 a cache line), flags_ (64 a line), guides --
    // be written from different cores, and the counter's own line bounce once a pair.
    // wloczykij (64 cores, 8 nodes), unit-cost L100 score-only pairs on the bit-parallel
    // tier, 32 threads against one: the same instructions a call (+6 %), 3.6x the cycles;
    // 5065 Mcell/s on one thread, 16971 on 32.  So a worker claims `chunk` ADJACENT own-fill
    // tasks at once (claim_chunk_: ~200k cells' worth, at most 64, and never more than an
    // eighth of a thread's share), and still one at a time below `own_from`, where the
    // tasks are groups.  A claim that straddles own_from (two workers racing past the last
    // group) just runs what it took: no result depends on who runs a task.
    // The unit-cost tier, several pairs a pass (simd_levels.hpp, bitpar_precompute): hands
    // the calling worker's next own-fill pairs ids[k .. kend) to one shared pass, whose
    // results their own fills then take.  kend: the end of the worker's claimed run (the
    // pairs past it may be another worker's), or of everything when it works alone.  Pairs
    // under the plan's floor are left out (their own fill would not ask the tier).  One per
    // worker; its destructor clears the cache, which matches entries by address.
    struct UnitAhead {
        size_t done = 0;
        int unit = 0, backend = -1, path = 0;
        ~UnitAhead() { if (unit > 0) bitpar_pre_clear(); }
    };
    // `own_floor`: every pair runs its own fill (no plan: fill "striped" and the like), where
    // the tier's floor is the own fill's (unit_own_min_len), not the plan's.
    void unit_ahead_init_(UnitAhead& ua, bool rows, bool own_floor = false) const {
        ua.unit = bitpar_multi_on() ? unit_plan_min_(rows) : 0;
        ua.backend = (kernel_ == kBackendAuto) ? global_default_backend() : kernel_;
        ua.path = rows ? 0 : 1;
        if (ua.backend < 0 || level_kernels(ua.backend).bitpar_multi == nullptr) ua.unit = 0;
        if (ua.unit > 0 && own_floor && band_mode() != 2) ua.unit = std::max(1, unit_own_min_len<T>(!rows, ua.backend));
    }
    // ids: the pairs' indices, or null when position x is pair x.
    void unit_ahead_(UnitAhead& ua, const size_t* ids, size_t k, size_t kend) const noexcept {
        if (ua.unit <= 0 || k < ua.done) return;
        const size_t e = std::min(kend, k + static_cast<size_t>(kBitparMultiLanes));
        const unsigned char* a[kBitparMultiLanes]; const unsigned char* b[kBitparMultiLanes];
        int m[kBitparMultiLanes], n[kBitparMultiLanes], c = 0;
        for (size_t x = k; x < e; ++x) {
            const size_t i = ids ? ids[x] : x;
            const size_t la = len_a(i), lb = len_b(i);
            if (std::min(la, lb) < static_cast<size_t>(ua.unit) || std::max(la, lb) > (size_t{1} << 20)) continue;
            a[c] = codes_a(i).data(); b[c] = codes_b(i).data();
            m[c] = static_cast<int>(la); n[c] = static_cast<int>(lb); ++c;
        }
        ua.done = e;
        bitpar_precompute(ua.backend, c, a, m, b, n, ua.path);
    }
    struct Claims {
        std::atomic<size_t>& idx;
        const size_t tasks, own_from, chunk;
        size_t cur = 0, end = 0;
        bool next(size_t& t) noexcept {
            if (cur < end) { t = cur++; return true; }
            const size_t c = chunk > 1 && idx.load(std::memory_order_relaxed) >= own_from ? chunk : 1;
            const size_t s0 = idx.fetch_add(c, std::memory_order_relaxed);
            if (s0 >= tasks) return false;
            t = s0; cur = s0 + 1; end = std::min(tasks, s0 + c);
            return true;
        }
    };
    static constexpr double kClaimCells = 200000.0;
    size_t claim_chunk_(size_t own_tasks) const noexcept {
        const size_t n = size();
        const int nt = s_.n_threads;
        if (nt <= 1 || n == 0 || !nw_claim_chunks_on()) return 1;
        const double unit = grad_mode_ == GradMode::Soft ? 10.0 : grad_mode_ == GradMode::None ? 1.0 : 2.0;
        const double avg = (static_cast<double>(oa_.back()) / static_cast<double>(n) + 1.0)
                         * (static_cast<double>(ob_.back()) / static_cast<double>(n) + 1.0) * unit;
        size_t c = static_cast<size_t>(kClaimCells / avg);
        c = std::min<size_t>({c, size_t{64}, own_tasks / (8 * static_cast<size_t>(nt))});
        return std::max<size_t>(c, 1);
    }
    // The worker count of a call: n_threads, or fewer when the batch is too small to pay for
    // them.  A started thread costs the call a fixed time (creation, wake-up, its Work's
    // lease), so a call of W cells on t threads takes about c t + W / t and is fastest at
    // t = sqrt(W / c).  c is 50-150k score-only cells' worth of time on the hosts it was
    // measured on (kThreadCells, below).  A table fill counts double, a soft pass ten
    // times.  The cells are the whole batch's (a call on part of it keeps more workers, as
    // before), summed only until they pass n_threads^2 * kThreadCells, so a large batch
    // pays a few thousand additions.  Gate `call_threads` / NWGRAD_CALL_THREADS=0: n_threads
    // always.  The plans' byte budgets keep reading n_threads as set: no route moves, and
    // results cannot (the same workers drain the same queue).
    // 50k, not the 100-150k that fits wloczykij's best counts: nighthaven starts threads
    // faster than it fills cells, and at 100k a 3 M-cell call ran on 5 of its 6 threads at
    // 0.93-0.96 of the speed of 6 (score-only and path calls, DNA and protein L130-L200).
    // Too many threads by a factor f costs (f + 1 / f) / 2, so 50k costs wloczykij ~6-15 %
    // of what it could have at its own constant, against 2-5x gained.
    // On the worker pool (parallel.hpp) a worker is woken, not started, and costs a tenth:
    // kPoolCells.  Sized / best of {50k, 20k, 10k, 5k, 2k, every thread} over 18 calls
    // (0.25-64 M cells; fills at L50-L400 and the unit-cost tier), geomean: nighthaven at
    // 3 / 6 / 12 threads 5k 0.985 / 0.992 / 0.980 (50k: 0.95 / 0.95 / 0.87; every thread:
    // 0.98); wloczykij at 8 / 32 / 64 threads 5k 0.945 / 0.885 / 0.947 (50k: 0.88 / 0.77 /
    // 0.66; every thread: 0.97 / 0.86 / 0.79).  kThreadCells stays for calls that start
    // their threads (the pool switched off).
    static constexpr double kThreadCells = 50000.0;
    static constexpr double kPoolCells = 5000.0;
    static constexpr double kTierUnit = 0.25;
    static constexpr double kTierPow = 8.0;
    int call_threads_() const noexcept {
        const int nt = s_.n_threads;
        if (nt <= 1 || !nw_call_threads_on()) return nt;
        const double unit = grad_mode_ == GradMode::Soft ? 10.0 : grad_mode_ == GradMode::None ? 1.0 : 2.0;
        const double K = thread_pool_enabled() ? kPoolCells : kThreadCells;
        const double limit = static_cast<double>(nt) * nt * K / unit;
        double cells = 0;
        const size_t n = size();
        if (unit_plan_min_(grad_mode_ == GradMode::None) > 0) {
            // A batch with unit-cost parameters is far less work than its cells say, and the
            // longer the pair the less: the bit-parallel tier's time a pair grows more slowly
            // than its cells (nighthaven, score-only, one thread: 0.33 us at L100, 2.3 at
            // L300, 9 at L1000, 34 at L3000), and up to about L100 such pairs cost a quarter
            // of a fill's cells, tier or shared int8 / int16 kernels alike.  A pair counts
            // min(kTierUnit c, kTierPow c^(5/8)) cells: the two meet at L100, and the exponent
            // is the one that put the sized count nearest the best fixed one at L300, L1000
            // and L3000 on both hosts (AGENTS.md, "Short pairs are claimed in runs").  At
            // most 1024 pairs are looked at, evenly spaced (three square roots each).
            const size_t step = n / 1024 + 1;
            size_t seen = 0;
            for (size_t i = 0; i < n; i += step, ++seen) {
                const double c = static_cast<double>(len_a(i) + 1) * static_cast<double>(len_b(i) + 1);
                const double r = std::sqrt(c);   // c^(5/8) = c^(1/2) c^(1/8)
                cells += std::min(kTierUnit * c, kTierPow * r * std::sqrt(std::sqrt(r)));
            }
            if (seen) cells *= static_cast<double>(n) / static_cast<double>(seen);
            if (cells >= limit) return nt;
        } else {
            for (size_t i = 0; i < n; ++i) {
                cells += static_cast<double>(len_a(i) + 1) * static_cast<double>(len_b(i) + 1);
                if (cells >= limit) return nt;
            }
        }
        // Rounded to nearest, not up: at 160k cells (sqrt 1.26) one thread beat two on both
        // hosts (wloczykij score-only 42 us against 74; nighthaven 8 against 17).
        const int t = static_cast<int>(std::sqrt(cells * unit / K) + 0.5);
        return std::max(1, std::min(nt, t));
    }

    // ── Soft guide deferral (batch_soft_defer.inl) ──────────────────────────────
    // Defined out of this header.  The Python extension (NWGRAD_SOFT_DEFER_EXTERN) compiles
    // them in a unit of their own, batch_soft_defer.cpp, and its engine units
    // (engine_<type>.cpp) do not see the hooks above: their code -- every hard, path and
    // score-only call, and every soft one too -- is main's, byte for byte (AGENTS.md, "Code
    // placement").  The extension's bindings call the public entry points below for a soft
    // batch instead (seq_pair_batch.hpp, nwgrad_soft_*).  A header-only build runs the
    // hooks, which call the same code.  No data members: the deferral's per-batch state
    // (soft_note_reads_) lives in that unit, so the engine's layout is main's too.
public:
    // score_and_grad / banded_grad / score_and_grad_one / banded_one / guide_j of a soft
    // batch (any other batch: those calls, unchanged).
    double soft_score_and_grad(bool keep);
    double soft_banded_grad(int bandwidth, bool keep);
    void soft_score_and_grad_one(size_t i, bool keep);
    void soft_banded_one(size_t i, int bandwidth, bool keep);
    std::vector<int> soft_guide_j(size_t i);
private:
    void soft_one_(size_t i, bool keep);
    void soft_banded_prep_();
    void resolve_caller_(size_t i);
    struct SoftCall;
    uint8_t soft_pend_(bool keep, bool read) const noexcept;
    void soft_note_reads_(size_t n) const;
    bool soft_read_streak_();
    void resolve_all_snap_();
    void resolve_groups_();
    bool resolve_group_(size_t t, Work& w);
    bool group_resolve_ok_() const noexcept;
    void soft_resolve_(size_t i, Work& w);
    bool snap_pending_(size_t i) const noexcept {
        return (flags_[i] & (kPending | kLazy)) == kPending;
    }
};
#undef NWGRAD_HARD_GRAD_GUIDE

// The extension (NWGRAD_SOFT_DEFER_EXTERN, set by CMake for nwgrad_ext) instantiates these
// in batch_soft_defer.cpp; any other includer gets them here, header-only as before.
#ifndef NWGRAD_SOFT_DEFER_EXTERN
#include "batch_soft_defer.inl"
#endif
