#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <cstdio>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "align_params.hpp"

enum class GapModel  { Linear, Affine };
enum class AlignMode { Global, Local, Glocal };
// Glocal: global in A, local in B -- "A within B".  B's leading and trailing residues are
// free (not gap moves) and every residue of A is aligned or pays a gap: the alignment may
// start at any cell of row 0 (M = 0 there; no gap moves along row 0) and ends at the best
// cell of row m, in any state (a path may end with charged gaps in A along row m).  Column
// 0 is Global's gap chain.  The soft path's ensemble is the same set of paths.
enum class AlignBand { Full,   GuideBanded };

// How the traceback recovers a cell's predecessor.
//
//   Scores    retain VM/VX/VY for the whole DP and RE-DERIVE the argmax by repeating
//             the forward pass's comparison chain.  12 B/cell (float32).
//   Pointers  record the predecessors in one byte per cell (the three states' codes
//             packed) during the fill and simply FOLLOW them; scores then need only two
//             rolling rows.  1 B/cell (3 until 2026-10-25) — and measured 1.4-2.2x faster, because the footprint is what
//             drives the page-fault cost that dominates the memory-bound regime.
//
// The two are bit-identical — same score, alignment, guide_j and gradient, ties
// included — because Pointers records exactly the argmax Scores would re-derive.
// Affine Full only; the linear and banded paths always keep their score tables.
//
//   Hirschberg  divide and conquer in O(n) memory: sweep to the middle row from both
//               ends keeping only rolling rows, join them to find where the optimal
//               path crosses, recurse on the two halves.  Nothing above the base case
//               is ever materialized, so the footprint is a few rows rather than a
//               table — ~0.9 MB for a 36,000 aa self-pair against 3.9 GB for Pointers.
//               It pays ~2x the cell work for that (each level re-sweeps its half).
//
// *** Hirschberg is NOT bit-exact with the other two, by construction. ***
//
// The join picks a midpoint argmax, and that choice cannot reproduce the backward-greedy
// M>X>Y tie-break the other two share, because the tie-break depends on the rows below
// the split — which Hirschberg has already discarded.  Where the optimum is unique the
// answers agree exactly; where alignments tie, it returns a DIFFERENT optimal path, hence
// a valid but different subgradient (path score == Viterbi score, always).  BUT: a pair
// no longer than hb_cutoff never splits, and is run AS Pointers (see run_viterbi), so it
// IS bit-exact — divergence is confined to pairs longer than hb_cutoff.  Affine Full Global
// only; explicitly asking for it on Local / linear / banded THROWS rather than silently
// running a different algorithm than requested.
//
//   Default    a per-problem SENTINEL, never stored on an Aligner: it resolves at compile
//              time to a Hirschberg mode for affine+global+full (the case Hirschberg
//              implements) and to Pointers for everything else.  This is what "traceback
//              defaults to Hirschberg" means without breaking Local/linear/banded, which
//              have no Hirschberg variant.  It resolves further on the SCALAR TYPE —
//              HirschbergPmax at T=float, Hirschberg at T=double — so the two precisions
//              do not merely differ in width, they run different carries; see kDefaultTb
//              for why.  SeqPair/SeqPairBatch leave the Aligner's own default in place
//              when handed this.
//
//   HirschbergPmax
//              Hirschberg with the VY carry computed by the CLOSED-FORM PREFIX MAX
//              (VY[c] = prefixmax_k(open[k] + k*ge_a) - (c-1)*ge_a) instead of the serial
//              `- ge_a` chain + lazy-F.  It is the one mode in this library that can
//              return a SUBOPTIMAL path, because the ramp k*ge_a is added and then
//              subtracted again and the round-trip costs a rounding proportional to the
//              column index.  Read that sentence before selecting it: no other mode here
//              trades optimality, and this one buys speed with it.  It is nonetheless the
//              DEFAULT AT T=float (see kDefaultTb) — at that precision the ramp is
//              two orders of magnitude below float32's own rounding, so the trade is
//              already paid for; at T=double it is strictly opt-in.  Everything else
//              about it is Hirschberg — same recursion, same
//              exact base case below hb_cutoff, same exact row 0 — so pairs that never
//              split are unaffected.  It remains bit-identical scalar-vs-simd across
//              every ISA level (the closed form depends only on the absolute column
//              index, not on the vector width).  See hb_kernel_impl.inl.
//
//   Grid       Pointers' result — score, path, guide, gradient, ties included — from one
//              score-only forward pass that saves a grid of rows and columns (every
//              state), then a walk back from (m, n) that re-fills, with direction codes,
//              only the blocks the path crosses, recursively down to small blocks
//              (viterbi_affine_grid).  O(k (m + n)) memory and ~1x the cell work
//              (the re-filled blocks are ~2/k of the cells per level).  Bit-identical to
//              Pointers because every re-filled cell is computed from the full fill's
//              exact values by the same expressions.  Implemented for Full, untracked,
//              every mode and scalar type, on a simd level with the kernel, and pairs
//              longer than hb_cutoff: affine with opens >= 0, linear (viterbi_linear_grid,
//              2026-11-07; Local with extends >= 0); everything else runs AS Pointers (the
//              same result by definition, so no fallback can change an answer).
enum class TracebackMode { Scores, Pointers, Hirschberg, HirschbergPmax, Grid, Default };

// How compute_forward_back() evaluates log Z and the expected counts.
//   Scaled (default): probability space with exact power-of-two row rescaling and the
//     gradient fused into the backward pass — no transcendental call per cell.  Throws
//     std::domain_error when a pair's dynamic range does not fit a double (see
//     run_fwdbwd and soft_kernel_impl.inl); it never returns a silently degraded result.
//   ScaledOrLog: Scaled, falling back per problem to Log where Scaled would throw.
//   Log: the original log-space recurrences (lse per cell).  Unlimited range, slow.
// The soft path is NOT bit-exact across modes, ISAs or compilers; it is tested with
// tolerances.  The Viterbi/hard path is unaffected by any of this.
enum class SoftImpl { Scaled, ScaledOrLog, Log };

// Reassociating reductions for the scaled soft path only (needs -fopenmp-simd, which
// the build sets; without it the pragma is ignored and the loop stays scalar).
#define NWGRAD_PRAGMA_(x) _Pragma(#x)
#define NWGRAD_SOFT_SIMD_SUM(...) NWGRAD_PRAGMA_(omp simd reduction(+:__VA_ARGS__))

// Both Hirschberg modes share the whole divide-and-conquer driver — the recursion, the
// join, the base case, the memory story — and differ only in which carry the SWEEP uses.
// Everything structural therefore asks this rather than naming one of them.
inline constexpr bool is_hirschberg(TracebackMode t) noexcept {
    return t == TracebackMode::Hirschberg || t == TracebackMode::HirschbergPmax;
}

// Where `auto` resolves to a Hirschberg mode with a pointer budget (Aligner::
// kAutoPointerBudget), a pair of up to this many cells runs as Pointers -- the same fill,
// table and traceback as traceback="pointers", so bit-exact with it -- and splits only
// above it, where the 1 B/cell code table grows past what a thread should hold.
inline constexpr std::size_t kAutoHbPointerCells = std::size_t(1) << 25;

// Whether a pair splits -- runs the Hirschberg recursion -- rather than the Pointers fill:
// every Hirschberg mode splits past hb_cutoff rows, except, under `auto` for a type with a
// pointer budget, a pair within that budget (kAutoHbPointerCells; Global double 2x that).  The aligner's dispatch
// and the batch engine's planning (which pairs may share a fill) ask the same question.
// auto_cells: the budget that applies (Aligner::kAutoPointerCells under `auto`), 0 = none.
inline constexpr bool hb_splits(TracebackMode tb, std::size_t auto_cells, int cutoff,
                                std::size_t la, std::size_t lb) noexcept {
    if (!is_hirschberg(tb) || la <= static_cast<std::size_t>(cutoff)) return false;
    return !(auto_cells != 0 && (la + 1) * (lb + 1) <= auto_cells);
}

// Which Viterbi backend fills the DP tables is a runtime field (backend_, below), one of
// the unified vocabulary in simd_levels.hpp: "scalar_fallback" (the original plain
// kernel), "auto" (defer to the global default = best simd), or a named simd level
// ("sse2"/"sse4"/"avx2"/"avx512"/"neon").  Every simd level is *bit-exact* with the scalar one —
// identical tables to the last bit — which is what lets the exact-float-equality
// tracebacks keep working unchanged; so the backend is a speed knob, never a correctness
// one.  It selects the Viterbi (hence hard_grad) path only; forward-backward and soft_grad
// are the same shared code either way.  Runtime, not a template parameter: the branch is
// taken once per compute_viterbi() and amortized over m*n cells.  Backends are encoded as
// ints (kBackendAuto / kBackendScalar / a SimdLevel index) so an aligner can store one.

// ── Utility: convert a pair of aligned strings to a guide_j vector ────────────
//
// a_aligned, b_aligned: equal-length strings with '-' for gaps.
// Returns a vector of length (m+1) where m = non-gap chars in a_aligned.
// guide_j[i] = the column j in the DP table after consuming i characters of a.
// Pass the result to Aligner::set_problem when using AlignBand::GuideBanded.
//
// When no explicit guide is given to set_problem, a proportional guide
// guide_j[i] = round(i * n / m) is used, tracking the main diagonal of the
// rectangular DP matrix.

// gj = n entries of -1: a walk's guide before it fills the rows it crosses.  noinline: one
// out-of-line call per walk, as gcc's unit budget used to leave it (a vector<int>::_M_fill_assign
// clone).  Inlined at each walk inside the inter-pair worker, the path cells (int16 linear
// Glocal, int32 linear Local, float32 linear Global) ran 1-2.5 % more instructions (AVX2).
[[gnu::noinline]] inline void nw_guide_reset(std::vector<int>& gj, size_t n) { gj.assign(n, -1); }

inline std::vector<int> guide_j_from_aligned(std::string_view a_aligned,
                                              std::string_view b_aligned) {
    if (a_aligned.size() != b_aligned.size())
        throw std::invalid_argument("aligned strings must have equal length");
    std::vector<int> gj;
    int j = 0;
    gj.push_back(j);
    for (size_t c = 0; c < a_aligned.size(); ++c) {
        bool a_gap = (a_aligned[c] == '-');
        bool b_gap = (b_aligned[c] == '-');
        if (a_gap && b_gap)
            throw std::invalid_argument("aligned strings have a column with two gaps");
        if (!a_gap && !b_gap) { ++j; gj.push_back(j); }  // match/mismatch
        else if (a_gap)         ++j;                       // gap in a: j advances
        else                    gj.push_back(j);           // gap in b: i advances
    }
    return gj;
}

// ── log-sum-exp helpers ───────────────────────────────────────────────────────

static inline double lse2(double a, double b) noexcept {
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    if (a > b) return a + std::log1p(std::exp(b - a));
    return b + std::log1p(std::exp(a - b));
}

static inline double lse3(double a, double b, double c) noexcept {
    return lse2(lse2(a, b), c);
}

// DpBuffer (the DP table storage) now lives in its own header so the leveled kernel
// TUs can include it without the whole Aligner.
#include "dp_buffer.hpp"
#include "parallel.hpp"   // nw_concurrent_workers

// Runtime per-ISA-level dispatch table for the leveled affine kernels.
#include "simd_levels.hpp"

// ── Integer scalar types: checked parameter casts and the largest step ──────────
//
// An integer T takes integral parameters only (the user quantizes; a silent truncation
// of 0.5 to 0 would be the alternative), each within +-nw_int_cap, and every problem's
// a-priori bound (m + n + 2 + 64) * step_max must fit the cap (scalar_traits.hpp);
// step_max is the largest magnitude one move can add — max |s| over the matrix stack,
// |go| + |ge| per side over the sets.  nw_int_prepare casts K sets of `p` (the whole
// stack, K*4 gaps) with those checks and reports step_max; a batch runs it once per
// params and hands the results to every pair's set_problem(), a standalone aligner
// runs it per problem.
template <class T>
T nw_int_checked(double x, const char* what) {
    static_assert(nw_is_int<T>);
    if (!(x == std::nearbyint(x)) || !(std::fabs(x) <= static_cast<double>(nw_int_cap<T>)))
        throw std::invalid_argument(
            "nwgrad: " + std::string(what) + " " + std::to_string(x) + " is not an integer within +-" +
            std::to_string(static_cast<long long>(nw_int_cap<T>)) + " (the " + nw_type_name<T>() +
            " scalar type takes integral parameters only; quantize them first)");
    return static_cast<T>(x);
}
// The parameter facts an integer T's overflow bound needs (nw_int_bound_check):
//   step_max   the largest magnitude one move can add (int32 / int64: the quarter rule)
//   smax_pos   the largest substitution score, >= 0;  smax_neg  the largest |negative| one
//   gain       the most a GAP move can gain (negative penalties; 0 otherwise)
//   goa/gob/gea/geb_pos   each gap parameter's positive part, max over the sets
//   goneg      the largest |negative open| (an intermediate (v - go) rises by it)
template <class T>
struct NwIntBound {
    T step_max = T(-1);   // -1: not prepared
    T smax_pos = T(0), smax_neg = T(0), gain = T(0), goneg = T(0);
    T goa_pos = T(0), gob_pos = T(0), gea_pos = T(0), geb_pos = T(0);
    bool prepared() const noexcept { return step_max >= T(0); }
};
template <class T>
void nw_int_prepare(const AlignParams& p, int K, std::vector<T>& stack, std::vector<T>& gaps,
                    NwIntBound<T>& ib) {
    static_assert(nw_is_int<T>);
    auto abs_t = [](T v) noexcept { return v < T(0) ? static_cast<T>(-v) : v; };
    auto pos = [](long long v) noexcept { return v > 0 ? v : 0LL; };
    const std::size_t nn = static_cast<std::size_t>(p.matrix.size()) * p.matrix.size() *
                           static_cast<std::size_t>(K);
    stack.resize(nn);
    T smax = T(0);
    long long spos = 0, sneg = 0;
    const double* src = p.matrix.data();
    for (std::size_t k = 0; k < nn; ++k) {
        const T v = nw_int_checked<T>(src[k], "substitution score");
        stack[k] = v;
        smax = std::max(smax, abs_t(v));
        spos = std::max(spos, static_cast<long long>(v));
        sneg = std::max(sneg, -static_cast<long long>(v));
    }
    gaps.resize(4 * static_cast<std::size_t>(K));
    const long long cap = static_cast<long long>(nw_int_cap<T>);
    long long gain = 0, goneg = 0, goa = 0, gob = 0, gea = 0, geb = 0;
    for (int k = 0; k < K; ++k) {
        T* g = gaps.data() + 4 * static_cast<std::size_t>(k);
        g[AlignParams::kOpenA]   = nw_int_checked<T>(p.gap(k, AlignParams::kOpenA), "gap_open_a");
        g[AlignParams::kExtendA] = nw_int_checked<T>(p.gap(k, AlignParams::kExtendA), "gap_extend_a");
        g[AlignParams::kOpenB]   = nw_int_checked<T>(p.gap(k, AlignParams::kOpenB), "gap_open_b");
        g[AlignParams::kExtendB] = nw_int_checked<T>(p.gap(k, AlignParams::kExtendB), "gap_extend_b");
        // |go| + |ge| <= 2 * cap fits a long long; clamped to the cap (the bound check
        // then refuses all but the smallest problems).
        const long long oa = g[0], ea = g[1], ob = g[2], eb = g[3];
        const long long sa = std::llabs(oa) + std::llabs(ea);
        const long long sb = std::llabs(ob) + std::llabs(eb);
        smax = std::max(smax, static_cast<T>(std::min(cap, std::max(sa, sb))));
        gain  = std::max({gain, pos(-ea), pos(-eb), pos(-(oa + ea)), pos(-(ob + eb))});
        goneg = std::max({goneg, pos(-oa), pos(-ob)});
        goa = std::max(goa, pos(oa)); gob = std::max(gob, pos(ob));
        gea = std::max(gea, pos(ea)); geb = std::max(geb, pos(eb));
    }
    ib.step_max = smax;
    ib.smax_pos = static_cast<T>(spos); ib.smax_neg = static_cast<T>(sneg);
    ib.gain = static_cast<T>(std::min(cap, gain)); ib.goneg = static_cast<T>(std::min(cap, goneg));
    ib.goa_pos = static_cast<T>(goa); ib.gob_pos = static_cast<T>(gob);
    ib.gea_pos = static_cast<T>(gea); ib.geb_pos = static_cast<T>(geb);
}

// The a-priori overflow bound of an m x n problem in an integer T (scalar_traits.hpp),
// and the regime it runs in.  Returns 0: the quarter rule holds, (m + n + 2 + 64) *
// step_max <= nw_int_cap, so the plain (wrapping) kernels run as they always did; 1 (an
// nw_sat T only): past the quarter rule but within the SATURATING regime's bound, so the
// saturating kernel variants run; a negative value: refused, -(the bound that failed).
//   The saturating regime (int16; sentinel lowest() / 2, every penalty clamping at
//   lowest()): every REACHABLE value must stay in range and every sentinel-derived value
//   below every reachable one.  With Hi = the most a path can collect (min(m, n + 64)
//   diagonal moves of smax_pos, at most m + n + 66 gap moves of `gain`), the values
//   formed are at most Hi + max(ramp, gob_pos) + goneg (ramp = (n + 64) * gea_pos: the
//   prefix-max carry's open + k * ge_a; gob_pos: a Hirschberg join's straddling sum with
//   the open refunded -- a join's forward + reverse is a real alignment's score, so at
//   most Hi; goneg: the intermediate (v - go) of a negative open) -- that must fit below
//   the top.  A reachable Global value is at
//   least the all-gap alignment's, Lo = -(goa_pos + gob_pos + m * geb_pos + (n + 64) *
//   gea_pos + smax_neg) (Local keeps the same Lo: its Hirschberg box solve and suffix
//   scan are Global sub-problems; its clamped cells are >= 0 and its negative gap cells
//   never matter), which must stay above lowest().  A guide-banded Global value's paths
//   are confined to the band, so it takes the move-count bound -(m + n + 66) * step_max.
//   Finally the sentinel, lowest() in this regime (the aligner's NINF(), nw_ninf_s in the
//   kernels): it climbs by at most Hi + max(ramp, gob_pos) + goneg (it can only come to
//   rest at lowest() below), and lowest() + that must stay below Lo.
//   `diag` (>= 0): a tighter bound on what a path's DIAGONAL moves can gain than
//   min(m, n + 64) * smax_pos -- the aligner's per-residue sum (Aligner::int_diag_gain_),
//   which the saturating regime takes where the plain product refuses the problem.
template <class T, bool Local, bool Banded>
inline int nw_int_bound_check(const NwIntBound<T>& ib, int m, int n, [[maybe_unused]] long long diag = -1) noexcept {
    if (!ib.prepared() || ib.step_max <= T(0)) return 0;
    const long long M = m, N = n, pad = nw_int_pad_cols;
    if (M + N + 2 + pad <= static_cast<long long>(nw_int_cap<T> / ib.step_max)) return 0;
    if constexpr (!nw_sat<T>) {
        return -1;
    } else {
        const long long top = std::numeric_limits<T>::max();        // 32767
        const long long sent = -static_cast<long long>(std::numeric_limits<T>::lowest());   // 32768: the regime's sentinel, lowest(), is its depth
        long long hi_diag = std::min(M, N + pad) * ib.smax_pos;
        if (diag >= 0 && diag < hi_diag) hi_diag = diag;
        const long long hi = hi_diag + (M + N + 2 + pad) * ib.gain;
        const long long ramp = (N + pad) * ib.gea_pos;
        const long long hi_top = hi + std::max(ramp, static_cast<long long>(ib.gob_pos)) + ib.goneg;
        long long lo;
        if constexpr (Banded && !Local) lo = -(M + N + 2 + pad) * ib.step_max;
        else lo = -(static_cast<long long>(ib.goa_pos) + ib.gob_pos + M * ib.geb_pos + (N + pad) * ib.gea_pos + ib.smax_neg);
        const long long hi_sent = hi + std::max(ramp, static_cast<long long>(ib.gob_pos)) + ib.goneg;
        if (hi_top > top) return -2;
        if (lo < -top) return -3;
        if (hi_sent - lo >= sent) return -4;
        return 1;
    }
}

// The per-pair scaled soft kernels at the baseline ISA (scalar_fallback, header-only
// builds, levels without their own copy).  The level TUs compile the same file again
// with their -march; see soft_kernel_impl.inl.
namespace nwgrad_soft_base {
#include "soft_kernel_impl.inl"
}

// Integer score-only at half the lane width (Aligner::narrow_score_): -1 = the
// NWGRAD_INT_NARROW env (default on), 0 / 1 forced (the tests check both).
inline std::atomic<int>& int_narrow_mode() noexcept {
    static std::atomic<int> m{-1};
    return m;
}
// ... and its sub-switch for everything beyond the own score-only fill, a mask:
// kIntNarrowOwnPath (an Aligner's Viterbi fill, which every path, guide and hard gradient
// reads: Pointers, Grid, Hirschberg / pmax, the linear fills) and kIntNarrowInter (the
// batch's inter-pair fills, hard and score-only).  -1 = the NWGRAD_INT_NARROW_PATHS env:
// unset or "1" both, "0" neither, "own" / "inter" one of them.  NWGRAD_INT_NARROW=0
// turns all of it off as well.
inline constexpr int kIntNarrowOwnPath = 1, kIntNarrowInter = 2;
inline std::atomic<int>& int_narrow_paths_mode() noexcept {
    static std::atomic<int> m{-1};
    return m;
}
// Scoped: every narrowing off (the tests that check which kernel or traceback a type's
// own fill ran -- the dense codes, the striped layout, ran_grid -- not results).
struct IntNarrowOff {
    int m0 = int_narrow_mode().exchange(0), p0 = int_narrow_paths_mode().exchange(0);
    ~IntNarrowOff() { int_narrow_mode().store(m0); int_narrow_paths_mode().store(p0); }
    IntNarrowOff() = default;
    IntNarrowOff(const IntNarrowOff&) = delete;
    IntNarrowOff& operator=(const IntNarrowOff&) = delete;
};
// Viterbi fills this thread ran narrowed (narrow_viterbi_ adoptions; a chained int64 ->
// int16 run counts twice): the tests' liveness check, a plain per-thread counter.
inline thread_local unsigned long nw_narrow_path_runs = 0;
inline int int_narrow_paths() noexcept {
    const int m = int_narrow_paths_mode().load(std::memory_order_relaxed);
    if (m >= 0) return m;
    static const int env = [] {
        const char* e = std::getenv("NWGRAD_INT_NARROW_PATHS");
        if (!e || !*e) return kIntNarrowOwnPath | kIntNarrowInter;
        const std::string_view v(e);
        if (v == "0") return 0;
        if (v == "own") return kIntNarrowOwnPath;
        if (v == "inter") return kIntNarrowInter;
        return kIntNarrowOwnPath | kIntNarrowInter;
    }();
    return env;
}

// The next narrower lane type an integer problem may run in when its bound allows:
// int32 -> int16, int64 -> int32 (void: none).  One tier per step; a problem two tiers
// down (int64 fitting int16) gets there by chaining (the narrow aligner narrows again).
// The path fills, Grid, Hirschberg and the inter-pair kernels exist for int16 / int32 /
// int64 only, so a tier below int16 (int8, score-only kernels) would be added for the
// score path alone (Aligner::narrow_score_), not here.
template <class T> struct nw_int_narrower { using type = void; };
template <> struct nw_int_narrower<std::int32_t> { using type = std::int16_t; };
template <> struct nw_int_narrower<std::int64_t> { using type = std::int32_t; };
template <class T> using nw_int_narrower_t = typename nw_int_narrower<T>::type;

// T's bound facts in the narrower N, when they fit it: every fact is bounded by step_max
// (step_max >= every |s|, every |go| + |ge|, and so every positive part, the gain and
// |negative open|), so step_max <= nw_int_cap<N> is the whole condition -- and with it
// every parameter is within N's cap, as nw_int_checked<N> would require.
template <class N, class T>
inline bool nw_int_bound_narrow(const NwIntBound<T>& ib, NwIntBound<N>& nb) noexcept {
    if (!ib.prepared() || ib.step_max > static_cast<T>(nw_int_cap<N>)) return false;
    nb.step_max = static_cast<N>(ib.step_max);
    nb.smax_pos = static_cast<N>(ib.smax_pos); nb.smax_neg = static_cast<N>(ib.smax_neg);
    nb.gain = static_cast<N>(ib.gain); nb.goneg = static_cast<N>(ib.goneg);
    nb.goa_pos = static_cast<N>(ib.goa_pos); nb.gob_pos = static_cast<N>(ib.gob_pos);
    nb.gea_pos = static_cast<N>(ib.gea_pos); nb.geb_pos = static_cast<N>(ib.geb_pos);
    return true;
}

// ── Float narrowing: a floating-point problem with integral parameters ─────────
// A float32 / double problem whose substitution scores and gap parameters are all
// integers runs its Viterbi fill as an integer aligner (Aligner::narrow_viterbi_: int32,
// which narrows again to int16 by its own rules; BatchEngine: int16 inter-pair groups).
// Exact: with integral parameters every value the floating fill forms is an integer of
// magnitude at most (m + n + 2 + 64) * step_max, exactly representable while that is
// within the type's integer range (2^24 float32, 2^53 double) -- so the floating fill's
// arithmetic is exact, every comparison is the integer fill's, and so are the direction
// codes, the walk, its ties and the score.  The sign of a zero is the one thing integers
// cannot carry: the floating fills write -(go + j * ge) on a border, which is -0 where both
// are 0.  So both extends must be > 0, the opens >= 0 and no parameter a -0.0: then no
// value the fill forms past the origin is -0 (a border is nonzero there, x + (-x) is +0, and
// -0 + s is +0 or nonzero for every s but -0), and a zero score is +0 in both.
// NWGRAD_FLOAT_INT=0 (the float route's switch: the test suites set it, so that float tests
// keep testing the floating kernels) or NWGRAD_FLOAT_NARROW=0 turns it off.
struct FloatNarrowStats { std::atomic<bool> on{false}; std::atomic<long long> runs{0}, lanes{0}; };
inline FloatNarrowStats& float_narrow_stats() noexcept { static FloatNarrowStats s; return s; }
// AArch64 too since 2026-12-27 (it had been off, untimed).  spot (M1, macOS), float32 / double
// batches with integral parameters, DNA 30-800 residues, paths and hard gradients, 1 thread,
// on / off, results identical: float32 Global affine 1.7-2.7, linear 1.4-3.3, Local 2.0-3.2;
// double Global affine 2.7-5.0, linear 3.3-7.0, Local 3.4-5.8 (L800: 1.0-1.6).  The one loss,
// related Global linear pairs of 400-800 residues (0.41-0.80: int16 groups took them from the
// band), is what BatchEngine::band_share_paths_ answers.
inline constexpr bool kFloatNarrowDefault = true;
inline bool nw_float_narrow_on() noexcept {
    static const bool on = [] {
        const int64_t v = env_nonneg_int("NWGRAD_FLOAT_NARROW");
        return env_nonneg_int("NWGRAD_FLOAT_INT") != 0 && (v < 0 ? kFloatNarrowDefault : v != 0);
    }();
    return on;
}
// The route for SCORE-ONLY calls (the narrowed own score and the rows plans' int16 groups).
// As the route, on every architecture.  (AArch64 had it behind NWGRAD_FLOAT_NARROW=1 until
// 2026-12-29: spot, M1, score-only batches with integral parameters, on / off: L40-L100
// 1.3-5.5, but linear L150-L300 0.75-0.88.  That loss was the narrowed LINEAR score kernel,
// not the route: narrow_score_as_ ran the zero-open affine kernel there on AArch64, which the
// one-row kernel beats 1.2-1.5x from L150 -- int32 batches had been paying it too.)
inline bool nw_float_narrow_rows_on() noexcept { return nw_float_narrow_on(); }
// The int32 block and bound facts of set 0 of `p`, or false (a non-integral or out-of-range
// parameter, a negative open, an extend <= 0, a -0.0).  The gaps first: a learned parameter
// set leaves at the first test.
inline bool nw_float_int_prepare(const AlignParams& p, std::vector<std::int32_t>& blk,
                                 std::vector<std::int32_t>& gaps, NwIntBound<std::int32_t>& nb) {
    constexpr double kMax = 16777216.0;   // 2^24: every parameter exact at float32 too
    auto integral = [](double v) noexcept {
        return v >= -kMax && v <= kMax && static_cast<double>(static_cast<std::int32_t>(v)) == v && !(v == 0 && std::signbit(v));
    };
    const double ga[4] = {p.gap_open_a, p.gap_extend_a, p.gap_open_b, p.gap_extend_b};
    if (!(ga[0] >= 0 && ga[2] >= 0 && ga[1] > 0 && ga[3] > 0)) return false;
    for (double v : ga) if (!integral(v)) return false;
    const std::size_t nn = static_cast<std::size_t>(p.matrix.size()) * p.matrix.size();
    const double* src = p.matrix.data();
    for (std::size_t k = 0; k < nn; ++k) if (!integral(src[k])) return false;
    nw_int_prepare<std::int32_t>(p, 1, blk, gaps, nb);   // (cannot throw now: every value is an int32)
    return true;
}
// Prepared once per params by whoever owns them (BatchEngine::OwnedParams) and handed to
// each problem (Aligner::set_float_int); state: 0 untried, 1 being prepared, 2 ready, 3 refused.
struct NwFloatPrep {
    std::atomic<int> state{0};
    std::vector<std::int32_t> blk, gaps;
    NwIntBound<std::int32_t> nb;
    NwFloatPrep() = default;
    NwFloatPrep(NwFloatPrep&& o) noexcept
        : state(o.state.load(std::memory_order_relaxed)), blk(std::move(o.blk)), gaps(std::move(o.gaps)), nb(o.nb) {}
    bool ready() const noexcept { return state.load(std::memory_order_acquire) == 2; }
};
// A problem smaller than this many cells per matrix entry does not prepare by itself (the
// preparation reads the whole matrix).
inline constexpr std::size_t kFloatNarrowCellsPerEntry = 64;
// (m + n + 2 + 64) * step_max within F's exact integers.
template <class F>
inline bool nw_float_exact(int m, int n, long long step_max) noexcept {
    const long long lim = sizeof(F) == 4 ? (1LL << 24) : (1LL << 53);
    return step_max > 0 && static_cast<long long>(m) + n + 2 + nw_int_pad_cols <= lim / step_max;
}

// ── Aligner ───────────────────────────────────────────────────────────────────
//
// Pipeline API (call in order):
//   1. set_problem(seq_a, seq_b, params[, band[, guide_j]])
//   2a. compute_viterbi()       — max-based DP; enables score(), alignment(), hard_grad()
//   2b. compute_forward_back()  — lse forward+backward; enables log_z(), soft_grad()
//   3. score() / log_z() / alignment() / hard_grad() / soft_grad()
//
// Gap model and alignment mode are fixed at compile time via template parameters.
// AlignParams carries asymmetric gap penalties: gap_{open,extend}_{a,b} where
// suffix _a applies to gaps in sequence A (Y/VY state, consuming B) and
// suffix _b applies to gaps in sequence B (X/VX state, consuming A).
//
// Each of 2a/2b/3 has an overload that accepts a DpBuffer& to use instead of
// the internal own_buf_.  These overloads do NOT touch viterbi_done_/fwdbwd_done_
// and are intended for callers that manage their own buffer lifetime (e.g. a
// per-thread DpBuffer in a batch worker).  The scalar results (score, log_z,
// best_i/j/tbl) are always written to the Aligner regardless of which buffer is used.
//
// AlignBand::Full (default): full (m+1)×(n+1) DP, no restriction.
//
// AlignBand::GuideBanded: band of half-width `band` centered on a reference alignment.
//   guide_j[i] = the column the guide visits after consuming i chars of a.
//   If guide_j is omitted (or empty), a proportional diagonal guide
//   guide_j[i] = round(i * n / m) is used.  Unlike a literal guide_j[i] = i, this
//   tracks the main diagonal of the rectangular DP, so it stays centred for
//   unequal-length sequences without requiring band >= |m-n|.
//   For a custom guide, compute it with guide_j_from_aligned(a_aligned, b_aligned);
//   the endpoint (m, n) is always in-band as long as the guide is a complete alignment.
//
// In GuideBanded mode the full (m+1)×(n+1) table is still allocated (peak memory is
// unchanged), but the per-call init fill and the DP/backward loops are all restricted
// to the band, so the work per re-alignment is O(m·band) rather than O(m·n).  Only the
// band region (plus a one-column margin and adjacent-row overlap, see band_row_span)
// is initialised to NEG_INF; band-edge reads therefore always land on an initialised
// cell and cannot corrupt max/lse operations with stale data from a previous problem.

// A tracked problem's shared query profile (one row per distinct substitution row it
// uses) is kept only while it fits in this many bytes; past it the kernels build each DP
// row's profile row as they reach it — O(n) memory, one gather pass per row, the same
// cell work as the profile when no two rows share a row.  1 MiB (an L2) by default;
// NWGRAD_TRACK_PROFILE_BYTES overrides it at load, and the tests set it to 0 to drive
// the per-row path.  Results are identical either way: it is a speed / memory knob.
inline std::atomic<size_t>& track_profile_bytes() {
    static std::atomic<size_t> v{[] {
        if (const char* e = std::getenv("NWGRAD_TRACK_PROFILE_BYTES")) {
            char* end = nullptr;
            const unsigned long long x = std::strtoull(e, &end, 10);
            if (end != e) return static_cast<size_t>(x);
        }
        return size_t(1) << 20;
    }()};
    return v;
}

// The do-nothing move sink of the traceback walks that can also report the path's moves
// (hard_grad_and_guide, hard_fields, hard_path_packed, path_and_guide): a sink is called
// with each move, 0 diagonal, 1 gap in B, 2 gap in A, LAST move first.  The batch passes
// a run-length writer when it keeps the path (BatchEngine::with_path_), so one walk gives
// the gradient or guide AND the stored path; otherwise this, which compiles away.
struct NoMoves { void operator()(uint8_t) const noexcept {} };

// set_free_ends' throws (Aligner::check_free_ends), out of line: one copy, not one per
// instantiation inlined into every configure path.
[[noreturn, gnu::cold, gnu::noinline]] inline void nw_bad_free_ends(int f) {
    if (f < 0 || f > kSgAll)
        throw std::invalid_argument("nwgrad: free_ends must be a 4-bit flag set (0..15), got " +
                                    std::to_string(f));
    throw std::invalid_argument("nwgrad: free ends apply to the semi-global modes only");
}

template<GapModel GM, AlignMode AM, AlignBand AB = AlignBand::Full, class T = double>
struct Aligner {
    // The k-best enumeration (kbest.inl, its own unit) reads the score tables, the
    // recurrence's weights and the fill's end through this, and hands hard_grad a held path.
    // A declaration only: no member, no code here.
    friend struct NwKBestAccess;

    // Viterbi-precision buffer type.  T is the scalar precision of the Viterbi /
    // hard-gradient DP: double by default, or float32 for ~2x SIMD lanes and half
    // the table footprint.  This member alias deliberately *shadows* the global
    // ::DpBuffer (= DpBufferT<double>) throughout the class body, so every DpBuffer&
    // signature below already means "the buffer at this Aligner's precision" with no
    // per-site edit.  For T=double it resolves to exactly the old type, which is what
    // keeps the double build byte-for-byte unchanged.  The forward-backward / soft
    // tables inside DpBufferT<T> are double regardless of T.
    using DpBuffer = DpBufferT<T>;

    // Not copyable: a_idx_/b_idx_ and blkT_ may point into this aligner's own vectors
    // (a_own_, b_own_, blkT_storage_), which a copy duplicates without re-aiming them.
    // Moving keeps each vector's heap buffer, so the pointers stay valid.
    Aligner() = default;
    Aligner(const Aligner&) = delete;
    Aligner& operator=(const Aligner&) = delete;
    Aligner(Aligner&&) = default;
    Aligner& operator=(Aligner&&) = default;

    // ── Public pipeline API — own internal buffer ─────────────────────────────

    // Convenience: take characters, validate and encode them against the params'
    // alphabet into aligner-owned buffers.  An out-of-alphabet character throws.
    //
    // Callers that align the same sequences repeatedly should encode once and
    // use the span overload below — SeqPair does exactly that, so a banded
    // re-alignment under a new matrix costs no re-encoding.
    void set_problem(std::string_view a, std::string_view b,
                     const AlignParams& params,
                     int band = 0,
                     std::vector<int> guide_j = {},
                     std::span<const uint16_t> track = {},
                     std::span<const uint16_t> gap_track = {}) {
        // Encode both before touching a_own_/b_own_: a bad character in B must not
        // free A's codes under the previous problem's spans.
        const Alphabet& alpha = params.matrix.alphabet();
        std::vector<uint8_t> ea = alpha.encode(a), eb = alpha.encode(b);
        a_own_ = std::move(ea);
        b_own_ = std::move(eb);
        set_problem(std::span<const uint8_t>(a_own_),
                    std::span<const uint8_t>(b_own_),
                    params, band, std::move(guide_j), track, gap_track);
    }

    // Sequences arrive already encoded to alphabet indices — the DP never sees a
    // char.  Encoding (and validation) happens once, at the boundary, in SeqPair
    // / BatchAligner.  The spans must outlive the DP calls that follow.
    //
    // Tracks (see "Tracks" below): `track` gives the parameter set of each residue of A
    // (m entries, each < params.num_sets()), `gap_track` the set of each DP row 0..m for
    // gaps in A (m+1 entries).  Either may be empty: the track then defaults to all
    // zeros, the gap track to row 0 -> track[0], row i -> track[i-1].  A problem is
    // TRACKED when params has more than one set or either track is given; an untracked
    // problem runs exactly the code it always ran.  The spans must outlive the DP calls,
    // like the sequences'.  `blkT`, when given, is params' whole matrix stack already in
    // precision T (the batch prepares it once per params); otherwise a float32 tracked
    // problem converts the stack here.
    // The untracked entry (no tracks): what it always was, except that params with more
    // than one set make the problem tracked with the default tracks.
    void set_problem(std::span<const uint8_t> a, std::span<const uint8_t> b,
                     const AlignParams& params,
                     int band = 0,
                     std::vector<int> guide_j = {}) {
        problem_common_(a, b, params, band, std::move(guide_j), params.num_sets() > 1, nullptr, nullptr);
        if (tr_) setup_tracks_({}, {}, nullptr);
        problem_set_      = true;
    }
    // `ib` (integer T, with blkT and gapsT): the params' bound facts (NwIntBound), prepared
    // by the batch with the casts; nullptr = compute them here (floating T: ignored).
    void set_problem(std::span<const uint8_t> a, std::span<const uint8_t> b,
                     const AlignParams& params, int band, std::vector<int> guide_j,
                     std::span<const uint16_t> track, std::span<const uint16_t> gap_track,
                     const T* blkT = nullptr, const T* gapsT = nullptr, const NwIntBound<T>* ib = nullptr) {
        problem_common_(a, b, params, band, std::move(guide_j),
                        params.num_sets() > 1 || !track.empty() || !gap_track.empty(), blkT, ib);
        if (tr_) setup_tracks_(track, gap_track, gapsT);
        problem_set_      = true;
    }

    // Whether the current problem is tracked (see set_problem).
    bool tracked() const noexcept { return tr_; }
    // The current tracked problem's per-row parameters for a kernel without a query
    // profile (the inter-pair fills).  Valid until the next set_problem().
    void track_job(TrackJob<T>& tj) { fill_track_job_(tj, false, 0, GM == GapModel::Linear); }

    // A tracked soft result (after compute_forward_back()): the expected counts PER DP
    // ROW — cnt[(i-1)*n + c], row i's match posteriors against letter c (its set and
    // residue are the row's), and gaps[4*i + f], row i's four gap fields (negative: the
    // gradient's sign) — from which soft_grad() scatters into the K sets.  The batch
    // stores this record per pair (it does not grow with K).
    const std::vector<double>& soft_record_counts() const noexcept { return srec_cnt_; }
    const std::vector<double>& soft_record_gaps() const noexcept { return srec_gap_; }

    // The optimal path as forward moves (0 = diagonal, 1 = gap in B, 2 = gap in A) from
    // its start cell (i0, j0), and (with gj) the guide, after compute_viterbi() — for
    // storing a path instead of its gradient (a tracked batch's hard gradients: see
    // BatchEngine).  The same walk hard_grad() takes, so the same moves.
    void hard_path_and_guide(const DpBuffer& buf, std::vector<uint8_t>& moves, int& i0, int& j0,
                             std::vector<int>* gj) const {
        moves.clear();
        if (hirschberg_) {
            moves.assign(hops_.begin(), hops_.end());
            i0 = hb_start_i_; j0 = hb_start_j_;
            if (gj) *gj = guide_j_affine_hb();
            return;
        }
        path_walk_(buf, [&](uint8_t k) { moves.push_back(k); }, i0, j0, gj);
        std::reverse(moves.begin(), moves.end());
    }
    // The same path packed 2 bits a move straight into `dst` (whose (cap+3)/4 bytes the
    // caller zeroed; cap >= the path's length, len_a + len_b serves): written from the
    // back, so it ends at move cap-1; returns the first move's index, cap - steps.
    // mv: the moves to a sink as well (see NoMoves).
    template <class Mv = NoMoves>
    int hard_path_packed(const DpBuffer& buf, uint8_t* dst, int cap, int& i0, int& j0,
                         std::vector<int>* gj, Mv&& mv = Mv{}) const {
        auto put = [dst](int pos, uint8_t k) {
            dst[pos >> 2] = static_cast<uint8_t>(dst[pos >> 2] | (k << ((pos & 3) * 2)));
        };
        if (hirschberg_) {
            const int off = cap - static_cast<int>(hops_.size());
            for (size_t q = 0; q < hops_.size(); ++q) put(off + static_cast<int>(q), hops_[q]);
            hops_moves_(mv);
            i0 = hb_start_i_; j0 = hb_start_j_;
            if (gj) *gj = guide_j_affine_hb();
            return off;
        }
        // The walk's moves go to pk_ through a PackSink (8 to a uint16_t word), then into
        // dst at once: a byte store in the walk (the old put(), an OR into dst) may alias
        // every member of this Aligner, so gcc reloaded the walk's members (rs_, tgeb_,
        // the stride, pointers_ ...) and the sink's position at every step: the tracked
        // walk ran ~35 % longer than the untracked one, which stores doubles (perf, float
        // linear global, miRNA 22 x 50, cudak).  A uint16_t store aliases none of them.
        pk_.resize(static_cast<size_t>(cap) / 8 + 1);
        PackSink<std::remove_reference_t<Mv>> sink{pk_.data(), static_cast<int64_t>(cap) - 1, 0, &mv};
        path_walk_(buf, sink, i0, j0, gj);
        const int off = static_cast<int>(sink.p + 1);
        if (off & 7) pk_[static_cast<size_t>(off) >> 3] = static_cast<uint16_t>(sink.acc << (2 * (off & 7)));
        const size_t from = 2 * (static_cast<size_t>(off) >> 3), to = (static_cast<size_t>(cap) + 3) / 4;
        static_assert(std::endian::native == std::endian::little, "pk_'s words are the packed bytes");
        if (to > from) std::memcpy(dst + from, reinterpret_cast<const uint8_t*>(pk_.data()) + from, to - from);
        return off;
    }
    // hard_path_packed's move sink: the move at position p (cap-1 first, then down) shifted
    // into acc; when p is a multiple of 8 the word of positions p..p+7 is complete (p's
    // move in its low bits: the packed layout) and goes to w[p / 8].  kLocalCopy: the
    // out-of-line walk (path_walk_ool_) runs on a copy of it, so its state stays in
    // registers rather than in the caller's frame.
    template <class Mv>
    struct PackSink {
        static constexpr bool kLocalCopy = true;
        uint16_t* w;
        int64_t   p;
        uint32_t  acc;
        Mv*       mv;
        void operator()(uint8_t k) {
            acc = (acc << 2) | k;
            if ((p & 7) == 0) { w[p >> 3] = static_cast<uint16_t>(acc); acc = 0; }
            --p;
            (*mv)(k);
        }
    };
    // The path's moves into mv (last first) and its guide into gj, after compute_viterbi():
    // guide_j_from_viterbi(buf) and the path in one walk (the same walk, so the same
    // guide), into a caller-owned gj (no allocation once it has grown).
    template <class Mv>
    void path_and_guide(const DpBuffer& buf, Mv&& mv, std::vector<int>& gj) const {
        if (hirschberg_) { hops_moves_(mv); gj = guide_j_affine_hb(); return; }
        int i0 = 0, j0 = 0;
        path_walk_(buf, mv, i0, j0, &gj);
    }
    // A held path (Hirschberg / Grid: hops_, start to end) to a move sink, last first.
    template <class Mv>
    void hops_moves_(Mv& mv) const {
        for (size_t q = hops_.size(); q-- > 0;) mv(static_cast<uint8_t>(hops_[q]));
    }
    // The walk of both: emit(k) for each move, LAST move first; the start cell into
    // (i0, j0) and the guide into gj.
    //
    // Linear Global / Glocal: out of line (path_walk_ool_), as gcc kept path_and_guide at the
    // old unit's inline limit.  Inlined into the inter-pair worker (score_and_grad_inter_'s
    // lambda) the walk took that function's register allocation: the int16 linear Glocal and
    // double linear Global path cells ran 1-2.4 % more instructions than main (AVX2), the
    // same loop with more moves around each rat() call; out of line they run 2-12 % fewer.
    // Local stays inline: there the walk is short and the path sink's run state, reached
    // through the caller's reference out of line, was loaded and stored at every move (int32
    // linear Local path +5-6 %; a local copy of the sink won back only part of it and cost
    // the Global cells their gain).  Affine stays inline: its walk (walk_affine_impl) is out
    // of line already, and the extra layer cost int32 affine Global path +0.5-1 %.
    template <class Emit>
    [[gnu::always_inline]] void path_walk_(const DpBuffer& buf, Emit&& emit, int& i0, int& j0,
                                           std::vector<int>* gj) const {
#if defined(__aarch64__) || defined(_M_ARM64)
        // aarch64: the linear Global walk stays in its caller, its loop in a function of its own
        // (walk_linear_ool_), main's shape there: out of line here, protein L100 int32 linear
        // Global path ran 1.017x main on M1 with the same instruction count.
        // Linear Glocal: the end set chosen here, each walk its own out-of-line function, so
        // glocal's is main's function (its fixed-ends loop alone).  With both walks in one
        // function (9.8 KB instead of 5.4) the M1 ran mirna int16 linear Glocal path 1.0-1.6 %
        // slower than main at the same instructions and taken branches.
        if constexpr (GM == GapModel::Linear && AM == AlignMode::Glocal) {
            if (sg_is_glocal_()) path_walk_ool_ws_<0>(buf, emit, i0, j0, gj);
            else                 path_walk_ool_ws_<1>(buf, emit, i0, j0, gj);
        } else
            path_walk_body_(buf, emit, i0, j0, gj);
    }
    template <int WS, class Emit>
    [[gnu::noinline]] void path_walk_ool_ws_(const DpBuffer& buf, Emit& emit, int& i0, int& j0,
                                             std::vector<int>* gj) const {
        if constexpr (requires { Emit::kLocalCopy; }) {   // (PackSink: see there)
            Emit e = emit;
            path_walk_body_<WS>(buf, e, i0, j0, gj);
            emit = e;
        } else {
            path_walk_body_<WS>(buf, emit, i0, j0, gj);
        }
    }
#else
        if constexpr (GM == GapModel::Linear && AM != AlignMode::Local)
            path_walk_ool_(buf, emit, i0, j0, gj);
        else
            path_walk_body_(buf, emit, i0, j0, gj);
    }
#endif
    // Affine Glocal in the floating types: the path walk is walk_affine_glocal_ (see there).  x86
    // only: aarch64 keeps walk_affine_impl, as gated on M1.  The other semi-global ends: their
    // replayed walk (walk_affine_glocal_path_).
#if defined(__aarch64__) || defined(_M_ARM64)
    static constexpr bool kPathWalkGlocalOwn_ = false;
#else
    static constexpr bool kPathWalkGlocalOwn_ = std::is_floating_point_v<T> && GM == GapModel::Affine &&
                                                AM == AlignMode::Glocal;
#endif
    template <class Emit>
    [[gnu::noinline]] void path_walk_ool_(const DpBuffer& buf, Emit& emit, int& i0, int& j0,
                                          std::vector<int>* gj) const {
        if constexpr (requires { Emit::kLocalCopy; }) {   // (PackSink: see there)
            Emit e = emit;
            path_walk_body_(buf, e, i0, j0, gj);
            emit = e;
        } else {
            path_walk_body_(buf, emit, i0, j0, gj);
        }
    }
    // WS (aarch64): the linear walk's end set, -1 = chosen in walk_linear (at run time), 0 =
    // glocal's (fixed), 1 = the runtime free ends (path_walk_ool_ws_).
#if defined(__aarch64__) || defined(_M_ARM64)
    template <int WS = -1, class Emit>
#else
    template <class Emit>
#endif
    [[gnu::always_inline]] void path_walk_body_(const DpBuffer& buf, Emit& emit, int& i0, int& j0,
                                                std::vector<int>* gj) const {
        int ci = 0, cj = 0;   // the cell the last emitted move left from
        if constexpr (GM == GapModel::Linear) {
            ci = (AM == AlignMode::Global) ? m_ : best_i_;
            cj = (AM == AlignMode::Global) ? n_ : best_j_;
            if (gj) {
                nw_guide_reset(*gj, static_cast<size_t>(m_ + 1));
                (*gj)[0] = 0;
                (*gj)[static_cast<size_t>(m_)] = n_;
                const int i_end = (AM == AlignMode::Global) ? m_ : best_i_;
                (*gj)[static_cast<size_t>(i_end)] = (AM == AlignMode::Global) ? n_ : best_j_;
            }
#if defined(__aarch64__) || defined(_M_ARM64)
            auto step = [&](int k, int i, int j) {
                emit(static_cast<uint8_t>(k));
                if (gj) {
                    if (k == 0)      (*gj)[static_cast<size_t>(i - 1)] = j - 1;
                    else if (k == 1) (*gj)[static_cast<size_t>(i - 1)] = j;
                }
                ci = (k == 2) ? i : i - 1;
                cj = (k == 1) ? j : j - 1;
            };
            if constexpr (WS >= 0) {
                if (tr_) walk_linear_impl<true, WS != 0>(buf, step);
                else     walk_linear_impl<false, WS != 0>(buf, step);
            } else
                walk_linear(buf, std::move(step));
#else   // (the same step, written in the call: a named closure changed gcc 16's x86 code)
            walk_linear(buf, [&](int k, int i, int j) {
                emit(static_cast<uint8_t>(k));
                if (gj) {
                    if (k == 0)      (*gj)[static_cast<size_t>(i - 1)] = j - 1;
                    else if (k == 1) (*gj)[static_cast<size_t>(i - 1)] = j;
                }
                ci = (k == 2) ? i : i - 1;
                cj = (k == 1) ? j : j - 1;
            });
#endif
        } else if constexpr (kPathWalkGlocalOwn_) {
            if (gj) guide_affine_init(*gj);
            int* const g = gj ? gj->data() : nullptr;
            const std::pair<int, int> end = walk_affine_glocal_path_(buf, [&emit, g](TBTable st, int i, int j, bool) {
                const uint8_t k = st == TBTable::M ? 0 : st == TBTable::X ? 1 : 2;
                emit(k);
                if (g) {
                    if (k == 0)      g[i - 1] = j - 1;
                    else if (k == 1) g[i - 1] = j;
                }
            });
            ci = end.first; cj = end.second;
        } else {
            ci = best_i_; cj = best_j_;
            if (gj) guide_affine_init(*gj);
            walk_affine(buf, [&](TBTable st, int i, int j, bool) {
                const uint8_t k = st == TBTable::M ? 0 : st == TBTable::X ? 1 : 2;
                emit(k);
                if (gj) {
                    if (k == 0)      (*gj)[static_cast<size_t>(i - 1)] = j - 1;
                    else if (k == 1) (*gj)[static_cast<size_t>(i - 1)] = j;
                }
                ci = (k == 2) ? i : i - 1;
                cj = (k == 1) ? j : j - 1;
            });
        }
        if (gj) fill_guide_gaps(*gj);
        i0 = ci; j0 = cj;
    }

    // The hard gradient as unit counts on the flat K-set layout (BatchEngine's: matrix
    // stack, then 4 gap fields per set): add(key) once per count — counts on gap fields
    // stand for -1 each — and (with gj) the guide, from one walk: the same walk, and so
    // the same path, as hard_grad() (a tracked batch's hard gradients stored as counts:
    // see BatchEngine).
    template <class Add, class Mv = NoMoves>
    void hard_fields(const DpBuffer& buf, Add&& add, std::vector<int>* gj, Mv&& mv = Mv{}) const {
        const uint32_t gbase = static_cast<uint32_t>(params_->num_sets()) * static_cast<uint32_t>(nalpha_ * nalpha_);
        auto gk = [&](int i, int f) {
            const int set = (f == AlignParams::kOpenA || f == AlignParams::kExtendA) ? gset(i) : tset(i);
            return gbase + 4 * static_cast<uint32_t>(set) + static_cast<uint32_t>(f);
        };
        auto sk = [&](int i, int j) { return static_cast<uint32_t>(sub_off(i, j)); };
        if (hirschberg_) {
            int i = hb_start_i_, j = hb_start_j_;
            unsigned char prev = 3;
            for (unsigned char op : hops_) {
                if (op == 0) { ++i; ++j; add(sk(i, j)); }
                else if (op == 1) {
                    ++i;
                    if (GM == GapModel::Affine && prev != 1) add(gk(i, AlignParams::kOpenB));
                    add(gk(i, AlignParams::kExtendB));
                } else {
                    if (GM == GapModel::Affine && prev != 2) add(gk(i, AlignParams::kOpenA));
                    add(gk(i, AlignParams::kExtendA)); ++j;
                }
                prev = op;
            }
            hops_moves_(mv);
            if (gj) *gj = guide_j_affine_hb();
            return;
        }
        if constexpr (GM == GapModel::Linear) {
            if (gj) {
                nw_guide_reset(*gj, static_cast<size_t>(m_ + 1));
                (*gj)[0] = 0;
                (*gj)[static_cast<size_t>(m_)] = n_;
                const int i_end = (AM == AlignMode::Global) ? m_ : best_i_;
                (*gj)[static_cast<size_t>(i_end)] = (AM == AlignMode::Global) ? n_ : best_j_;
            }
            walk_linear(buf, [&](int k, int i, int j) {
                mv(static_cast<uint8_t>(k));
                if (k == 0) {
                    add(sk(i, j));
                    if (gj) (*gj)[static_cast<size_t>(i - 1)] = j - 1;
                } else if (k == 1) {
                    add(gk(i, AlignParams::kExtendB));
                    if (gj) (*gj)[static_cast<size_t>(i - 1)] = j;
                } else {
                    add(gk(i, AlignParams::kExtendA));
                }
            });
        } else {
            if (gj) guide_affine_init(*gj);
            walk_affine(buf, [&](TBTable st, int i, int j, bool open) {
                mv(static_cast<uint8_t>(st == TBTable::M ? 0 : st == TBTable::X ? 1 : 2));
                if (st == TBTable::M) {
                    add(sk(i, j));
                    if (gj) (*gj)[static_cast<size_t>(i - 1)] = j - 1;
                } else if (st == TBTable::X) {
                    add(gk(i, AlignParams::kExtendB));
                    if (open) add(gk(i, AlignParams::kOpenB));
                    if (gj) (*gj)[static_cast<size_t>(i - 1)] = j;
                } else {
                    add(gk(i, AlignParams::kExtendA));
                    if (open) add(gk(i, AlignParams::kOpenA));
                }
            });
        }
        if (gj) fill_guide_gaps(*gj);
    }

    // Allocate an empty buffer shell. Must be called once before compute_viterbi()
    // / compute_forward_back() with own buffer. Buffers grow implicitly as needed.
    void alloc_buf() {
        own_buf_allocated_ = true;
    }

    // Select the DP kernel.  Scalar (the default) and Simd write bit-identical
    // tables; Simd is the vectorized one.  Affects compute_viterbi() only —
    // compute_forward_back() is shared and ignores this.
    // Set the Viterbi backend: kBackendAuto (defer to the global default), kBackendScalar
    // (scalar fallback), or a SimdLevel index.  simd_levels.hpp::parse_backend() turns the
    // string vocabulary ("scalar_fallback"/"auto"/"sse2"/"avx2"/...) into this int.
    void set_kernel(int backend) noexcept { backend_ = backend; }
    // How the traceback recovers predecessors — see TracebackMode.  Defaults to
    // Pointers (smaller and faster); set Scores when you need VM/VX/VY to survive
    // the fill, e.g. to compare tables across kernels.
    // Default resolves to this Aligner's compile-time kDefaultTb (Hirschberg for the
    // affine+global+full case, Pointers elsewhere) — so a caller can pass the sentinel
    // through without knowing the problem type.
    // Under `auto`, these types run a pair of up to kAutoHbPointerCells cells as Pointers
    // and split only above it (hb_splits): affine Global Full at T=double (exact
    // Hirschberg above the budget) and int64 (hirschberg_pmax above it), and affine Local
    // Full at T=float and the integer types (hirschberg_pmax above it).  Measured
    // 2026-10-25 with one-byte codes (AGENTS.md, "`auto` with a pointer budget"): Global
    // double, Pointers beat the exact recursion at every length and thread count within
    // the budget (nighthaven, wloczykij 64 cores); Global int64, Pointers beat pmax on both
    // fixtures; Local, Pointers beat pmax 1.5-3x on homologous pairs and lose 0-14 %
    // (float32) / 6-37 % (integers) on unrelated ones.  Since 2026-11-05 Local floating
    // T runs Grid above the budget, not pmax (kDefaultTb, run_tb_), and Local double has
    // the budget too; Global float32 / int16 / int32 keep their default past hb_cutoff
    // (Grid; pmax for the integers, which won there).
    // Local double joined 2026-11-05: its `auto` is Grid above the budget (kDefaultTb).
    static constexpr bool kAutoPointerBudget =
        GM == GapModel::Affine && AB == AlignBand::Full &&
        ((AM == AlignMode::Global && (std::is_same_v<T, double> || std::is_same_v<T, int64_t>)) ||
         AM == AlignMode::Local);
    // ... and up to how many cells (0 = no budget).  Global double 2^26: with the dense codes
    // (dense_gate_) Pointers kept beating the exact recursion to L8000 at 1 and 6 threads
    // (nighthaven 2026-10-26: Hirschberg 1.07-1.32x unrelated, 1.38-1.81x homologous); only
    // 12 threads on 6 cores (SMT) lost there (0.81 / 0.96).  Local float32 / integers keep
    // 2^25: above it pmax won on unrelated pairs by 2-5x.
    static constexpr std::size_t kAutoPointerCells =
        !kAutoPointerBudget ? 0
        : (AM == AlignMode::Global && std::is_same_v<T, double>) ? 2 * kAutoHbPointerCells
                                                                  : kAutoHbPointerCells;
    // What `auto`'s Grid runs where Grid does not apply (grid_ok_: a tracked pair, the
    // scalar backend): the batch planner must see it too, or it puts a pair this aligner
    // would split (Hirschberg past hb_cutoff) on a shared fill that computes Pointers'.
    static constexpr TracebackMode grid_fallback_tb() noexcept { return kGridFallbackTb; }
    void set_traceback(TracebackMode t) noexcept {
        tb_auto_ = (t == TracebackMode::Default);
        tb_ = tb_auto_ ? kDefaultTb : t;
    }
    TracebackMode traceback() const noexcept { return tb_; }
    // The semi-global free ends (AlignMode::Glocal only; kSgFree* bits, simd_levels.hpp):
    // kSgGlocal (the default) is "glocal", 0 is Global's DP, kSgAll "overlap".  Every
    // other mode accepts only its own fixed ends' word, kSgGlocal (a no-op), and throws on
    // anything else.  Like set_traceback: it decides what the next fill computes.
    void set_free_ends(int f) {
        check_free_ends(f);
        if constexpr (AM == AlignMode::Glocal) sg_ = f;
    }
    // The checks alone (BatchEngine::set_free_ends); the throws out of line (nw_bad_free_ends).
    static void check_free_ends(int f) {
        if (f < 0 || f > kSgAll || (AM != AlignMode::Glocal && f != kSgGlocal))
            nw_bad_free_ends(f);
    }
    int free_ends() const noexcept { return sg_; }
    // The batch engine's setter, for ends it validated already (BatchEngine::set_free_ends):
    // no checks, so outside Glocal it is no code at all -- the configure paths main had
    // (set_free_ends' throws, inlined there, grew every mode's per-lane setup).
    void set_float_int(const NwFloatPrep* fp) noexcept {
        if constexpr (std::is_floating_point_v<T>) fint_ = fp; else (void)fp;
    }
    void set_free_ends_trusted(int f) noexcept {
        if constexpr (AM == AlignMode::Glocal) sg_ = f; else (void)f;
    }
    // Whether the last Viterbi run took the Grid traceback (tests: Grid falls back to
    // Pointers silently where it does not apply, with the same result).
    // (a narrowed run's walked tables are held in Grid's form, grid_ set, but are no Grid
    // run: narrow_viterbi_ marks them in grid_end_i_, which only the Grid fills read)
    static constexpr int kWalkedNotGrid = -2;
    bool ran_grid() const noexcept { return grid_ && grid_end_i_ != kWalkedNotGrid; }
    // Tests: Grid's base-block size (cells; blocks above it are gridded again) and its fill
    // (min_seg: the striped block from that many segments, 1 = always, -1 = the scalar block).
    void set_grid_base(long long cells, int min_seg) noexcept { grid_base_cells_ = cells; grid_base_min_seg_ = min_seg; }
    long grid_striped_blocks() const noexcept { return grid_striped_blocks_; }   // striped base blocks run, ever
    // Rows per block at which the Hirschberg recursion stops splitting and solves
    // outright — see hb_cutoff_.  Unlike set_traceback this is safe to change between
    // runs: it alters how the DP divides, not what it retains.  It is a THREE-way knob
    // (base-case memory, per-block overhead, tie-break fidelity), not just a speed one:
    // at cutoff >= m no split happens at all and the result is the Pointers fill, hence
    // bit-exact — the memory win is what pays for the divergence.
    // Which direction-code format a leveled Pointers fill writes: -1 auto (the gate,
    // dense_gate_), 0 one byte a cell, 1 the dense codes (0.75 B/cell affine, 0.25 B/cell
    // linear) wherever the kernel can (not int16).  Bit-identical results either way.
    // NWGRAD_DENSE_CODES=0/1 overrides auto.
    void set_dense_codes(int mode) noexcept { dense_mode_ = mode < 0 ? -1 : (mode ? 1 : 0); }
    int dense_codes() const noexcept { return dense_mode_; }
    bool dense_written() const noexcept { return dense_; }
    // The auto gate's thresholds (dense_gate_): cells a pair from which the dense codes are
    // written, per level, gap model, mode and type; 0 = never.  Only where measured faster
    // (2026-10-26; AGENTS.md "Dense direction codes"); unmeasured levels stay off.
    // Both x86 tables re-measured 2026-10-27 on main after PR #8 (exact L x L, L700-5800):
    // each threshold sits between the last size that did not win and the first from which dense
    // won (or tied within its control) at every thread count and every size above.  (m+1)(n+1)
    // at L700 / 1000 / 1450 / 2000 / 2900 / 4000: 0.49 / 1.00 / 2.11 / 4.00 / 8.41 / 16.0 M.
    // AVX2 (nighthaven, 1 / 6 / 12 threads).  int64: affine from L2900 with the weighted pass
    // 1 (0.94-1.00; with 4*acc + k it lost 2-5 % at every size), linear not measured: off.
    static constexpr std::size_t kDenseFromCellsAvx2 = [] {
        constexpr std::size_t M1 = std::size_t(1) << 20;
        constexpr bool D = std::is_same_v<T, double>, F = std::is_same_v<T, float>;
        if constexpr (sizeof(T) < 4 || AB != AlignBand::Full) return std::size_t(0);
        else if constexpr (std::is_same_v<T, int64_t>)
            return GM == GapModel::Affine ? 6 * M1 : std::size_t(0);
        else if constexpr (GM == GapModel::Affine && AM == AlignMode::Global)
            return F ? 3 * M1 : M1 / 2;
        else if constexpr (GM == GapModel::Affine)                         // Local
            return D ? 2 * M1 : 6 * M1;
        else if constexpr (AM == AlignMode::Global)                        // linear
            return F || D ? 3 * M1 : M1 / 2;
        else                                                               // linear Local
            return D ? 3 * M1 : F ? M1 / 2 : 12 * M1;
    }();
    // AVX-512 (solace under WSL, 1 / 8 / 16 threads; measured on PR #8's head).
    static constexpr std::size_t kDenseFromCellsAvx512 = [] {
        constexpr std::size_t M1 = std::size_t(1) << 20;
        constexpr bool D = std::is_same_v<T, double>, F = std::is_same_v<T, float>;
        if constexpr (sizeof(T) < 4 || AB != AlignBand::Full) return std::size_t(0);
        else if constexpr (std::is_same_v<T, int64_t> && !(GM == GapModel::Affine && AM == AlignMode::Global))
            return std::size_t(0);                                         // unmeasured: off
        else if constexpr (GM == GapModel::Affine && AM == AlignMode::Global)
            return D ? M1 / 2 : F ? 3 * M1 : nw_is_int<T> && sizeof(T) == 4 ? 2 * M1 : M1 / 2;
        else if constexpr (GM == GapModel::Affine)                         // Local
            return D ? M1 / 2 : 6 * M1;
        else if constexpr (AM == AlignMode::Global)                        // linear
            return D ? 6 * M1 : F ? 2 * M1 : M1 / 2;
        else                                                               // linear Local
            return D ? 12 * M1 : 3 * M1;
    }();
    // sse2 / sse4 (wloczykij, Piledriver, 1 / 16 / 64 threads): dense lost 6-24 % almost
    // everywhere (gains of 2-4 % only at 64 threads, int32 affine and linear double) -- off.
    // NEON (M1, 1-8 threads): affine and linear double lost 4-18 % at every size (no memory
    // wall there); linear float32 / int32 won 7-10 % at every size measured (L1000-5800).
    // NEON (M1): linear float32 / int32 from 2^20; affine int32 and Local double from 2^18
    // (0.92-0.98 from L500), float32 from 2^22 (parity at L500, 0.95-0.98 above); affine
    // Global double off (1.00-1.05 even with the weighted pass 1); linear double off.
    static constexpr std::size_t kDenseFromCellsNeon =
        AB != AlignBand::Full ? 0
        : GM == GapModel::Linear
            ? ((std::is_same_v<T, float> || std::is_same_v<T, int32_t>) ? std::size_t(1) << 20 : 0)
        : std::is_same_v<T, int32_t> ? std::size_t(1) << 18
        : std::is_same_v<T, float>   ? std::size_t(1) << 22
        : (std::is_same_v<T, double> && AM == AlignMode::Local) ? std::size_t(1) << 18 : 0;
    void set_hb_cutoff(int rows) {
        if (rows < 1)
            throw std::invalid_argument("nwgrad: hb_cutoff must be >= 1");
        hb_cutoff_ = rows;
    }
    int hb_cutoff() const noexcept { return hb_cutoff_; }
    // Whether the retained Viterbi tables (or direction bytes) are in the striped layout
    // of a leveled kernel — i.e. one ran, not the scalar fill.  For tests' liveness checks.
    bool tables_striped() const noexcept { return tables_striped_; }
    // Whether the current integer problem runs the saturating regime (nw_int_bound_check 1).
    bool saturating() const noexcept { return sat_; }
    // The B length from which the linear Full fill takes the leveled striped kernel.
    // ... on `backend` (a level id): AVX-512's lanes move some crossovers later.
    static int linear_striped_min_n(int backend) noexcept {
        if (const int64_t o = gate_override(Gate::LinearStripedMinN); o >= 0)   // nwgrad._tuning
            return o > INT32_MAX ? INT32_MAX : static_cast<int>(o);
#if !(defined(__aarch64__) || defined(_M_ARM64))
        if (backend == static_cast<int>(SimdLevel::Avx512)) return kLinearStripedMinN512;
#endif
        (void)backend;
        return kLinearStripedMinN;
    }
    int  kernel() const noexcept { return backend_; }
    // Which simd fill the Full band uses at double precision: the striped kernel (false,
    // the default) or the row-wise one the guide-banded path uses (true).  Both write
    // tables bit-identical to the scalar fill, so this is a speed knob only.  Row-wise
    // pays no lazy-F fixpoint, which wins on short pairs (miRNA x site, ~22 x 50:
    // 1.5-1.8x, more with cheap gaps); striped wins on long ones.  Row-wise keeps
    // VM/VX/VY (24 B/cell) even under traceback Pointers, which it cannot record.
    void set_rowwise_full(bool on) noexcept { rowwise_full_ = on; }
    bool rowwise_full() const noexcept { return rowwise_full_; }

    void compute_viterbi() {
        check_problem();
        check_own_buf_allocated();
        ensure_viterbi_ptruf(own_buf_);  // Grow if needed
        run_viterbi(own_buf_);
        viterbi_done_ = any_viterbi_done_ = true;
        fwdbwd_is_newest_ = false;
    }

    void compute_forward_back() {
        check_problem();
        check_own_buf_allocated();
        if constexpr (nw_is_int<T>) throw_soft_int_();
        else {
            run_fwdbwd(own_buf_);
            fwdbwd_done_ = any_fwdbwd_done_ = true;
            fwdbwd_is_newest_ = true;
        }
    }

    // Returns the score from whichever DP ran most recently (Viterbi score or log Z),
    // regardless of which buffer was used.
    double score() const {
        if (fwdbwd_is_newest_) return log_z_;
        if (any_viterbi_done_) return static_cast<double>(viterbi_score_);
        throw std::logic_error(
            "nwgrad: call compute_viterbi() or compute_forward_back() before score()");
    }

    double log_z() const {
        if (!any_fwdbwd_done_)
            throw std::logic_error("nwgrad: call compute_forward_back() before log_z()");
        return log_z_;
    }

    std::vector<std::pair<int,int>> alignment() const {
        check_viterbi();
        if (hirschberg_) return alignment_hb();
        if constexpr (GM == GapModel::Linear) return traceback_linear(own_buf_);
        else                                   return traceback_affine(own_buf_);
    }

    std::vector<int> guide_j_from_viterbi() const {
        check_viterbi();
        return guide_j_from_viterbi(own_buf_);
    }

    // Reconstruct the gapped aligned sequences (a, b) from the Viterbi traceback.
    // Each string uses '-' for gaps and the two are of equal length.  Works for
    // both global (full-length) and local (matched sub-region only) alignment.
    std::pair<std::string, std::string> aligned() const {
        check_viterbi();
        return aligned(own_buf_);
    }

    void hard_grad(AlignParams& grad) const {
        check_viterbi();
        hard_grad(own_buf_, grad);
    }

    void soft_grad(AlignParams& grad) const {
        check_fwdbwd();
        soft_grad(own_buf_, grad);
    }

    // Release own DP table memory and reset computed-state flags.
    // The buffer shell remains allocated; set_problem() must be called for next DP run.
    void free_dp() noexcept {
        own_buf_.clear();
        problem_set_     = false;
        viterbi_done_    = false;
        fwdbwd_done_     = false;
        any_viterbi_done_ = false;
        any_fwdbwd_done_ = false;
        fwdbwd_is_newest_ = false;
    }

    // ── Extended API — caller-supplied DpBuffer ───────────────────────────────
    //
    // set_problem() must have been called first.
    // viterbi_done_ / fwdbwd_done_ are NOT touched; callers manage their own state.
    // Scalar results (viterbi_score_, log_z_, best_i_, best_j_, best_tbl_) are
    // always written to the Aligner so score() / log_z() work after these calls.

    void compute_viterbi(DpBuffer& buf) {
        check_problem();
        ensure_viterbi_ptruf(buf);  // Grow if needed (allows implicit growth from size 0)
        run_viterbi(buf);
        any_viterbi_done_ = true;
        fwdbwd_is_newest_ = false;
    }

    // ── Score only ────────────────────────────────────────────────────────────
    //
    // The optimal alignment score and nothing else: no table, no traceback, O(n) memory.
    // Bit-identical to score() after compute_viterbi() under an EXACT traceback mode
    // (Pointers / Scores — every cell is computed by the same expressions as the fill),
    // at every backend; it does not touch the Viterbi state, so path, guide and gradient
    // accessors are unaffected (and still need compute_viterbi()).  Note the float32
    // `auto` default for affine Full is hirschberg_pmax, whose path-replayed score may sit
    // a measured hair below this exact optimum (see AGENTS.md).
    //
    // Full: the leveled striped kernel (score_kernel_impl.inl) on a simd backend, a scalar
    // rolling-row copy of the fill otherwise.  Linear gaps run with zero opens, which
    // reduces the affine recurrence to the linear one exactly (v - 0 is exact, and
    // rounding is monotone, so max(a-g, b-g) == max(a,b) - g bit for bit; the borders
    // -(0 + i*ge) are -i*ge); the leveled kernel then takes the one-row form
    // (score_linear_striped: the affine kernel's values with its dead X state dropped).  GuideBanded runs the banded fill: its tables
    // are band-sized already, and it is not what score-only callers use.
    double compute_score(DpBuffer& buf) {
        check_problem();
        if constexpr (AB == AlignBand::GuideBanded) {
            compute_viterbi(buf);
            return viterbi_score_;
        } else {
            if constexpr (AM == AlignMode::Glocal)   // the other semi-global ends: out of line (sg_compute_score_)
                if (!sg_is_glocal_()) [[unlikely]] return sg_compute_score_(buf);
            return compute_score_impl_<false>(buf);
        }
    }
    // SGR: the semi-global runtime ends (only instantiated by sg_compute_score_).
    // always_inline: resolved before the IPA inliner, so compute_score is main's one body.
    template <bool SGR>
    [[gnu::always_inline]] double compute_score_impl_(DpBuffer& buf) {
        {
            const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
            if constexpr (std::is_floating_point_v<T> && !SGR && AB == AlignBand::Full) {   // float_score_narrow_
                double rf;
                if (fint_ && backend != kBackendScalar && !tr_ && float_score_narrow_(backend, rf)) return rf;
            }
            if constexpr (AM == AlignMode::Global && !SGR) {   // the adaptive band (band_score_)
                double rb;
                if (backend != kBackendScalar && band_score_(backend, rb)) return rb;
            }
            [[maybe_unused]] bool note8 = false;   // the int8 tier's predictor wants this score
            if constexpr (nw_is_int<T> && !SGR) {   // the int8 tier knows glocal's ends only
                if (backend != kBackendScalar && !tr_ && int_narrow_env()) {
                    double r8;
                    const int e = score_i8_(backend, r8);
                    if (e > 0) return r8;
                    note8 = e < 0;
                }
            }
            if (backend != kBackendScalar) {
                [[maybe_unused]] bool note16 = false;   // the int16 proving tier's predictor wants this score
                if constexpr (!SGR && nw_is_int<T>) {
                    double r;
                    if (!tr_ && int_narrow_env()) {
                        // The proving int16 lanes (score_i16p_) stand on both sides of the
                        // a-priori narrowing: BEFORE it for what they run faster than the
                        // narrowed kernel would (long linear rows of every type; int64,
                        // whose narrowing is to int32 lanes; gate 2, the tests), AFTER it
                        // for what it refused (int32 / int64 past int16's a-priori bound).
                        // Gate 1 looks only at rows of kScoreInt16pMinCols columns or more.
                        const int mode16 = score_int16p_mode(backend);
                        int e = 0;
                        if (mode16 == 2 || (mode16 == 1 && n_ >= kScoreInt16pMinCols)) {
                            e = score_i16p_(backend, mode16, true, r);
                            if (e > 0) return score8_noted_(note8, r);
                        }
                        if constexpr (!std::is_same_v<T, std::int16_t>) {
                            if (narrow_score_(backend, r)) return score16_noted_(e < 0, score8_noted_(note8, r));
                            if (e == 0 && mode16 == 1 && n_ >= kScoreInt16pMinCols) {
                                e = score_i16p_(backend, mode16, false, r);
                                if (e > 0) return score8_noted_(note8, r);
                            }
                        }
                        note16 = e < 0;
                    }
                }
                typename TypedKernels<T>::score_fn fn;   // SGR: the sg unit's
                if constexpr (SGR) fn = level_kernels(backend).template sg_of<T>().score_sg;
                else               fn = level_kernels(backend).template of<T>().score;
                if (fn) {
                    ScoreJob<T> job{}; job.sat = sat_;
                    job.a = a_idx_.data(); job.m = m_;
                    job.b = b_idx_.data(); job.n = n_;
                    job.blk = blkT_; job.nalpha = nalpha_;
                    const bool lin = GM == GapModel::Linear;
                    job.go_a = lin ? T(0) : static_cast<T>(params_->gap_open_a);
                    job.ge_a = static_cast<T>(params_->gap_extend_a);
                    job.go_b = lin ? T(0) : static_cast<T>(params_->gap_open_b);
                    job.ge_b = static_cast<T>(params_->gap_extend_b);
                    job.local = AM == AlignMode::Local ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
                    if constexpr (SGR) job.sg = sg_;
                    job.variant = score_variant_env();
#if defined(__aarch64__) || defined(_M_ARM64)
                    job.linear = lin && linear_score_one_row(backend, n_, nalpha_);
#else
                    job.linear = lin && linear_score_one_row(backend, n_);
#endif
                    job.buf = &buf;
                    if (tr_) fill_track_job_(job.tr, true, static_cast<size_t>(n_) + 16, lin);
                    fn(job);
                    return score16_noted_(note16, score8_noted_(note8, static_cast<double>(job.score)));
                }
            }
            if constexpr (GM == GapModel::Linear) return score8_noted_(note8, score_linear_scalar<SGR>(buf));
            else                                   return score8_noted_(note8, score_affine_scalar<SGR>(buf));
        }
    }
    double compute_score() {
        check_problem();
        check_own_buf_allocated();
        return compute_score(own_buf_);
    }

    // ── Score-only of a floating problem with integral params, as the int32 class runs it ──
    // The owner's verdict (fint_, "Float narrowing") says the params are integers; under
    // nw_float_exact the floating score is the integer one, so the whole call goes to an
    // Aligner<..., int32_t> (its int8 tier, the int16 kernels, the band).  The float route
    // (simd_levels.cpp) already runs integer lanes for these problems, but converts the
    // matrix and builds its job per call, which is most of a short protein pair's time.
    // nighthaven (AVX2, 1 thread, score-only, the int32 class / float32 through the route):
    // protein affine L70 1.53, L100 1.36, L140 1.25, L200 1.15, L300 1.08-1.15, L450 1.03;
    // DNA affine 1.00.  Linear, with the int32 class's narrowed linear score on the one-row
    // kernel (2026-12-27; before that it ran the affine kernel and lost to the route from
    // L200): protein L70 1.05-1.06, L200 1.16-1.17, L300 1.09, L450 1.04-1.05, L700 1.02; DNA
    // 0.97-1.01.  One cap for both gap models: cells a pair.
    static constexpr std::size_t kFloatScoreNarrowCellsAffine = 200000, kFloatScoreNarrowCellsLinear = 200000;
    [[gnu::noinline]] bool float_score_narrow_(int backend, double& out) {
        if constexpr (std::is_floating_point_v<T> && AB == AlignBand::Full) {
            if (!fint_->ready() || !nw_float_narrow_rows_on()) return false;
            const std::size_t cells = (static_cast<std::size_t>(m_) + 1) * (static_cast<std::size_t>(n_) + 1);
            if (cells > (GM == GapModel::Affine ? kFloatScoreNarrowCellsAffine : kFloatScoreNarrowCellsLinear)) return false;
            if (m_ < 1 || n_ < 1) return false;
            if (!nw_float_exact<T>(m_, n_, static_cast<long long>(fint_->nb.step_max))) return false;
            if (nw_int_bound_check<std::int32_t, AM == AlignMode::Local, false>(fint_->nb, m_, n_) < 0) return false;
            struct Scratch { Aligner<GM, AM, AlignBand::Full, std::int32_t> al; DpBufferT<std::int32_t> buf; };
            static thread_local Scratch sc;
            auto& na = sc.al;
            na.backend_ = backend_;
            (void)backend;
            if constexpr (AM == AlignMode::Glocal) na.set_free_ends_trusted(sg_);
            na.set_problem(a_idx_, b_idx_, *params_, 0, {}, {}, {}, fint_->blk.data(), nullptr, &fint_->nb);
            out = na.compute_score(sc.buf);
            return true;
        } else { (void)backend; (void)out; return false; }
    }

    // ── Score-only at half the lane width (int32 -> int16, int64 -> int32) ──────
    // An integer problem whose params and a-priori bound fit the narrower type runs that
    // type's score kernel: twice the lanes, half the rows' bytes.  Exact: the narrower
    // type's own bound (nw_int_bound_check, the quarter rule or int16's saturating
    // regime) promises every reachable value is formed exactly and no sentinel-derived
    // value wins a max, so the score is the same integer and the same double.  Needs
    // every parameter within the narrow cap, which step_max <= nw_int_cap<N> implies
    // (step_max >= every |s| and every |go| + |ge|).  Untracked problems only (a
    // tracked one's per-row gaps would need the whole stack and set casts).  The
    // narrow type's buffer is per thread (the rows grow to the longest B seen; the
    // block's cast copy is redone per problem: nalpha^2 casts).
    // NWGRAD_INT_NARROW=0 turns it off (the A/B switch); int_narrow_mode() is the
    // tests' switch (-1 = the env / default on).
    static bool int_narrow_env() {
        const int m = int_narrow_mode().load(std::memory_order_relaxed);
        if (m >= 0) return m != 0;
        static const bool on = [] {
            const char* e = std::getenv("NWGRAD_INT_NARROW");
            return !(e && e[0] == '0');
        }();
        return on;
    }
    // An int64 problem tries int16 lanes first (x86; 2026-12-27): its narrower type is int32,
    // so a problem int16 holds ran at half the lanes it could have.  nighthaven (AVX2), DNA
    // score-only own fills, one thread, Mcell/s, the int64 batch against the same pairs as an
    // int32 batch (which narrows to int16): Global linear L150 6463 vs 9159, L200 7045 vs
    // 10860; affine L200 5640 vs 8708; Local linear L200 6319 vs 9992.
    bool narrow_score_(int backend, double& out) {
        if constexpr (std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t>) {
#if !(defined(__aarch64__) || defined(_M_ARM64))
            if constexpr (std::is_same_v<T, std::int64_t>)
                if (narrow_score_as_<std::int16_t>(backend, out)) return true;
#endif
            return narrow_score_as_<nw_int_narrower_t<T>>(backend, out);
        } else {
            (void)backend; (void)out;
            return false;
        }
    }
    template <class N>
    bool narrow_score_as_(int backend, double& out) {
        if constexpr (std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t>) {
            NwIntBound<N> nb;
            if (!nw_int_bound_narrow(ib_, nb)) return false;
#if defined(__aarch64__) || defined(_M_ARM64)
            // AArch64, int32 -> int16, linear Global: not at 11-13 int16 segments a row
            // (n 81-104, 8 lanes).  spot (M1, 1 thread, DNA score-only, narrowed / int32):
            // L70 0.81, L80 0.98, L90 1.10, L100 1.04, L110 0.99, L125 0.90, L150 0.60.  Main's
            // int16 linear kernel itself runs ~32 ns a row at L100 against ~26 at L150 there
            // (main's int16 batch shows it too); the code has no switch at these lengths, so
            // this is an empirical window, not a fix of its cause.  Exact either way (the
            // narrowed and the int32 kernel give the same score); Local and affine never lost.
            // Glocal too: spot DNA L100 linear Glocal int32 score-only 1.041-1.047 narrowed.
            if constexpr (std::is_same_v<N, std::int16_t> && GM == GapModel::Linear && AM != AlignMode::Local) {
                constexpr int kSkipSegLo = 11, kSkipSegHi = 13;
                const int seg16 = (n_ + 7) / 8;
                if (seg16 >= kSkipSegLo && seg16 <= kSkipSegHi) return false;
            }
#endif
            // The per-residue bound only where int16's D/X score kernel beats what such a
            // problem ran before (the proving tier's scan, score16_kernel_impl.inl, which
            // needs no a-priori bound).  Protein L2400-L3400, BLOSUM62 11/1, this route /
            // the scan: nighthaven AVX2 Global 1.11-1.18, Local 0.94-1.00; wloczykij SSE4
            // (8 lanes) Global 0.91-0.93.  So: AVX2 Global / Glocal; AArch64 every mode (the
            // proving tier is off there: the alternative is the int32 kernel); SSE and
            // AVX-512 (unmeasured) keep the plain product and so the scan.  Paths
            // (narrow_viterbi_) take the per-residue bound at every level: they had no
            // int16 route at all.
#if defined(__aarch64__) || defined(_M_ARM64)
            constexpr bool by_residue = true;
#else
            const bool by_residue = AM != AlignMode::Local && backend == static_cast<int>(SimdLevel::Avx2);
#endif
            const int why = by_residue ? int_bound_why_<N, false>(nb)
                                       : nw_int_bound_check<N, AM == AlignMode::Local, false>(nb, m_, n_);
            if (why < 0) return false;
            const auto fn = level_kernels(backend).template of<N>().score;
            if (!fn) return false;
            struct Scratch { DpBufferT<N> buf; std::vector<N> blk; };
            static thread_local Scratch sc;
            const std::size_t nn = static_cast<std::size_t>(nalpha_) * nalpha_;
            sc.blk.resize(nn);
            for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<N>(blkT_[k]);
            ScoreJob<N> job{}; job.sat = why == 1;
            job.a = a_idx_.data(); job.m = m_;
            job.b = b_idx_.data(); job.n = n_;
            job.blk = sc.blk.data(); job.nalpha = nalpha_;
            const bool lin = GM == GapModel::Linear;
            job.go_a = lin ? N(0) : static_cast<N>(params_->gap_open_a);
            job.ge_a = static_cast<N>(params_->gap_extend_a);
            job.go_b = lin ? N(0) : static_cast<N>(params_->gap_open_b);
            job.ge_b = static_cast<N>(params_->gap_extend_b);
            job.local = AM == AlignMode::Local ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
            job.variant = score_variant_env();
            // The narrower type's own gate.  (Until 2026-12-26 this read
            // `lin && score_linear_env()`, which is false with the variable unset: every
            // narrowed linear score ran the zero-open affine kernel, 0.79-0.86 of the
            // one-row kernel's speed from ~L250 on AVX2.  The same score either way.)
            // AArch64 kept the old expression until 2026-12-29; spot (M1, one thread, int32
            // linear score-only, one-row / affine route): L125 0.98-1.21, L150 1.19-1.29, L200
            // 1.21-1.30, L300 1.22-1.34, L500 1.00-1.48, DNA and protein, every mode; L70-L100
            // 0.99-1.14.  Its skip window above stays: inside it int16's own gate picks the
            // affine route anyway.
            job.linear = lin && (Aligner<GM, AM, AB, N>::linear_score_one_row(backend, n_));
            job.buf = &sc.buf;
            fn(job);
            out = static_cast<double>(job.score);
            return true;
        } else {
            (void)backend; (void)out;
            return false;
        }
    }

    // ── Score-only in int8 lanes (any integer T; score8_kernel_impl.inl) ─────────
    // Tried first, before the half-width narrowing: four times int32's lanes.  The kernel
    // proves its own result (see the file's head): Local exact unless its maximum reached
    // 127, Global / Glocal exact when the score clears G - 128 with G = min(m, n) *
    // smax_pos <= 126 -- the a-priori part, checked here.  On `overflow` this returns
    // false and the caller runs the wider kernel, so the score is always the integer the
    // int16 / int32 kernels give.  Preconditions (else false, nothing run): untracked,
    // m, n >= 1, gap parameters >= 0 with go + ge <= 127 per side (the kernel subtracts
    // only, and opens in one saturating step), every substitution within [-127, 127].
    // All of it -- the gates, the block's int8 cast, the run, the predictor -- is one
    // out-of-line call (score8_try in simd_levels.cpp, through LevelKernels so a
    // header-only build has none): this TU holds the bindings and the engine, and is at
    // gcc 15's --param inline-unit-growth limit there; an inline tier here (and the
    // compute_score split it took) put Aligner::rat() out of line in the int16 linear
    // Global inter-pair traceback (13 -> 14 call sites; solace WSL path 1.09-1.17, sse4
    // instructions miRNA 1.063, DNA L100 1.036).
    // The predictor's state is per thread and problem type (kScore8Key).
    static constexpr int kScore8Key = score8_key(static_cast<int>(sizeof(T)), GM == GapModel::Linear,
                                                 static_cast<int>(AM));
    static double score8_noted_(bool note, double r) {
        if constexpr (nw_is_int<T>) {
            if (note) [[unlikely]] score8_pred().last[kScore8Key] = static_cast<float>(r);
        }
        return r;
    }
    // 1: the int8 score in `out`; 0: not run (the tier off, the problem not eligible, or
    // gate 2's overflow); -1: Local at gate 1, predicted to overflow or overflowed -- the
    // caller passes the wide score to score8_noted_.
    int score_i8_(int backend, double& out) {
        if constexpr (nw_is_int<T>) {
            const int mode = score_int8_mode();
            if (mode == 0 || (mode == 1 && AM != AlignMode::Local)) return 0;
            const auto f = level_kernels(backend).score8_try;
            if (!f) return 0;
            Score8Req q;
            q.a = a_idx_.data(); q.m = m_;
            q.b = b_idx_.data(); q.n = n_;
            q.blk = blkT_; q.tbytes = static_cast<int>(sizeof(T)); q.nalpha = nalpha_;
            q.go_a = params_->gap_open_a; q.ge_a = params_->gap_extend_a;
            q.go_b = params_->gap_open_b; q.ge_b = params_->gap_extend_b;
            q.smax_pos = ib_.prepared() ? static_cast<long long>(ib_.smax_pos) : -1;
            q.smax_neg = static_cast<long long>(ib_.smax_neg);
            q.backend = backend; q.mode = mode; q.am = static_cast<int>(AM);
            q.linear = GM == GapModel::Linear; q.key = kScore8Key;
            int sc;
            const int e = f(q, sc);
            out = static_cast<double>(sc);
            return e;
        } else {
            (void)backend; (void)out;
            return 0;
        }
    }

    // ── Score-only in proving int16 lanes (score16_kernel_impl.inl) ──────────────
    // The int32 / int64 problems the a-priori narrowing refuses for int16 (narrow_score_:
    // the D/X kernel's ramps and the worst-case path) run a saturating int16 kernel that
    // proves its result or reports overflow; then the wide kernel runs and its score
    // feeds the tier's predictor (score16_noted_).  One out-of-line call (score16_try in
    // simd_levels.cpp), as score_i8_.  `first`: called before the a-priori narrowing
    // (compute_score_impl_ orders the two; score16_try decides what runs there at gate 1:
    // long linear rows of any integer type, int64).
    // 1: the score in `out`; 0: not run; -1: held off or overflowed (note the wide score).
    static double score16_noted_(bool note, double r) {
        if constexpr (nw_is_int<T>) {
            if (note) [[unlikely]] score16_note(kScore8Key, AM == AlignMode::Local, r);
        }
        return r;
    }
    [[gnu::noinline]] int score_i16p_(int backend, int mode, bool first, double& out) {
        if constexpr (nw_is_int<T>) {
            const auto f = level_kernels(backend).score16_try;
            if (!f || !ib_.prepared()) return 0;
            Score8Req q;
            q.a = a_idx_.data(); q.m = m_;
            q.b = b_idx_.data(); q.n = n_;
            q.blk = blkT_; q.tbytes = static_cast<int>(sizeof(T)); q.nalpha = nalpha_;
            q.go_a = params_->gap_open_a; q.ge_a = params_->gap_extend_a;
            q.go_b = params_->gap_open_b; q.ge_b = params_->gap_extend_b;
            q.smax_pos = static_cast<long long>(ib_.smax_pos);
            q.smax_neg = static_cast<long long>(ib_.smax_neg);
            q.backend = backend; q.mode = mode; q.am = static_cast<int>(AM);
            q.linear = GM == GapModel::Linear; q.key = kScore8Key;
            q.real = first ? 1 : 0;   // (the int8 tier's group size: here "before the a-priori narrowing")
            int sc;
            const int e = f(q, sc);
            out = static_cast<double>(sc);
            return e;
        } else {
            (void)backend; (void)mode; (void)first; (void)out;
            return 0;
        }
    }

    // ── The adaptive band (Global, Full; band_try in simd_levels.cpp) ────────────
    // A Global problem with non-negative gap parameters, filled on a diagonal band whose
    // width the tier then proves sufficient (the bound and the argument are at band_try;
    // an integer problem runs in saturating int16 lanes where the score proves that too):
    // the score is the full fill's, bit for bit; the path (band_viterbi_) is the
    // Pointers class's, ties included.  On a decline nothing has changed and the caller
    // runs its own fill.  Not run: tracked problems (per-row gaps), the scalar backend, and -- for paths -- a splitting Hirschberg mode (a
    // different tie-break, and at float32 `hirschberg_pmax` a different score), Scores
    // and rowwise tables (kept for reading).  One out-of-line call, as score_i8_.
    static constexpr int kBandTkind = std::is_same_v<T, double> ? 0 : std::is_same_v<T, float> ? 1
                                    : std::is_same_v<T, std::int16_t> ? 2 : std::is_same_v<T, std::int32_t> ? 3 : 4;
    bool band_call_(int backend, double& out, std::vector<unsigned char>* hops) {
        const int mode = band_mode();
        if (mode == 0 || tr_ || m_ < 1 || n_ < 1) return false;
        // Under band_min_len only the unit-cost tier runs (linear; from its own floor)
        bool unit_only = false;
        if (mode == 1 && std::min(m_, n_) < band_min_len()) {
            if (GM != GapModel::Linear || std::min(m_, n_) < unit_own_min_len<T>(hops != nullptr, backend)) return false;
            unit_only = true;
        }
        const auto f = level_kernels(backend).band_try;
        if (!f) return false;
        BandReq q;
        q.a = a_idx_.data(); q.m = m_;
        q.b = b_idx_.data(); q.n = n_;
        q.blk = blkT_; q.tkind = kBandTkind; q.nalpha = nalpha_;
        // An int64 problem that int32 holds asks as an int32 one.  The band runs int16 lanes
        // where the values fit them and the block's own type otherwise, and 64-bit lanes are
        // the slow ones: with parameters past int16 (DNA 600 / -900, gaps 600) the int64-lane
        // band ran at 3500 Mcell/s on AVX-512 and 4900 on AVX2 where the problem with the
        // band off (narrowed to int32 by narrow_score_) ran 11500 / 5150 and the int32 class,
        // on its int32-lane band, 18700 / 9300 (solace, nighthaven, related L620, linear score,
        // 2026-12-27).  Exact: under int32's quarter rule every reachable value is the same
        // integer at either width, so the fills, the proof and the walk are the int32
        // problem's, which is this one.
        if constexpr (std::is_same_v<T, std::int64_t>) {
            NwIntBound<std::int32_t> nb;
            if (nw_int_bound_narrow(ib_, nb) && nw_int_bound_check<std::int32_t, false, false>(nb, m_, n_) == 0) {
                static thread_local std::vector<std::int32_t> blk32;
                const std::size_t nn = static_cast<std::size_t>(nalpha_) * nalpha_;
                blk32.resize(nn);
                for (std::size_t k = 0; k < nn; ++k) blk32[k] = static_cast<std::int32_t>(blkT_[k]);
                q.blk = blk32.data(); q.tkind = 3;
            }
        }
        q.go_a = params_->gap_open_a; q.ge_a = params_->gap_extend_a;
        q.go_b = params_->gap_open_b; q.ge_b = params_->gap_extend_b;
        q.linear = GM == GapModel::Linear; q.backend = backend; q.mode = mode;
        q.hops = hops;
        q.unit_only = unit_only ? 1 : 0;
        if constexpr (nw_is_int<T>) q.sat = sat_ ? 1 : 0;
        q.workers = nw_concurrent_workers;
        q.shared_core = hops && q.workers > 2 && threads_share_cores(q.workers);
        return f(q, out) == 1;
    }
    bool band_score_(int backend, double& out) {
        if constexpr (AM == AlignMode::Global && AB == AlignBand::Full) return band_call_(backend, out, nullptr);
        else { (void)backend; (void)out; return false; }
    }
    bool band_viterbi_() {
        if constexpr (AM == AlignMode::Global && AB == AlignBand::Full) {
            if (band_mode() == 0 || rowwise_full_) return false;
            if (!tb_auto_ && tb_ == TracebackMode::Scores) return false;
            const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
            if (backend == kBackendScalar) return false;
            if (path_class_() != 0) return false;
            double sc;
            if (!band_call_(backend, sc, &hops_)) return false;
            viterbi_score_ = static_cast<T>(sc);
            best_i_ = m_; best_j_ = n_;
            best_tbl_ = hops_.empty() ? TBTable::M
                      : (hops_.back() == 1 ? TBTable::X : (hops_.back() == 2 ? TBTable::Y : TBTable::M));
            tables_striped_ = false; pointers_ = false; dense_ = false; inter_w_ = 0;
            hirschberg_ = true; grid_ = true;
            grid_end_ = n_; grid_end_i_ = -1; grid_empty_ = false;
            hb_start_i_ = 0; hb_start_j_ = 0;
            return true;
        } else {
            return false;
        }
    }

    // ── The Viterbi fill at half the lane width (int32 -> int16, int64 -> int32) ──────
    // The path-producing counterpart of narrow_score_: an untracked Full integer problem
    // whose params fit the narrower type N and which passes N's own bound (the quarter
    // rule, or int16's saturating regime) runs its Viterbi fill as an Aligner<..., N> --
    // twice the lanes, half the bytes a row -- and this aligner adopts the result.  Exact:
    // under N's bound every reachable DP value of the narrow fill is the wide fill's, as
    // an integer, and no sentinel-derived value wins a max; every direction code and every
    // walk step comes from comparisons of those values in the same order, so the score,
    // the path, its ties, the guide and the hard gradient are the wide fill's.
    //   What is adopted: Pointers' direction codes (one byte or the dense 2-bit fields;
    //   type-free, swapped into `buf`, with the layout the narrow kernel chose), or the
    //   held path (Grid, Hirschberg: hops_ and its start), the end cell and state, and the
    //   score, widened.  Every consumer then walks or replays exactly what it would have.
    //   Where int16's own `auto` runs the Scores fill (auto_scores_), the narrow run does too
    //   and walks its int16 tables into a held path in Grid's form (the same walk, so the
    //   same moves, start, guide and counts as the Pointers codes; narrow_scores gate).
    //   The narrow run must take an algorithm of the same CLASS as this one's (path_class_):
    //   the Pointers class (Pointers, Grid, an unsplit Hirschberg pair -- one result,
    //   ties included) or the same splitting Hirschberg mode (a different tie-break).
    //   `auto` resolves per type (pointer budgets, int16's pmax), so where the narrow
    //   type's own choice leaves the class it is told which mode to run: Grid (Pointers'
    //   result; where Grid does not apply it runs Pointers) or this aligner's Hirschberg
    //   mode.  Linear runs the direction-code fill (explicit Pointers) where `auto` would
    //   keep the H table: H is T-typed, codes are not; the same path either way.
    // Not narrowed: tracked problems (per-row gaps), banded ones, the scalar backend
    // (the same scalar loop at either width), Scores / rowwise tables (kept for reading),
    // empty sides.  int64 fitting int16 narrows twice (the int32 aligner narrows again).
    // The narrow aligner and its buffer are per thread (the code table moves into `buf`
    // and the replaced one is kept for the next problem).  NWGRAD_INT_NARROW=0 or
    // NWGRAD_INT_NARROW_PATHS=0 / =inter turn it off (int_narrow_paths()).
    template <GapModel, AlignMode, AlignBand, class> friend struct Aligner;
    // AVX-512, a narrowed int16 run that would take Grid takes Pointers up to this many cells
    // (solace, int16 Local pointers / grid 0.57-0.73 at L1000-L1500, 1 and 8 threads; L1450
    // is 2^21 cells) -- above it the int32 run stays (unmeasured: NEEDS THE FLEET).
    static constexpr std::size_t kNarrowI16PtrCells512 = std::size_t(1) << 21;
    // The call's narrowed int16 one-byte code tables, all workers together, that may replace
    // a wide fill's dense codes (see narrow_viterbi_): 16 MiB.  NEEDS THE FLEET (one host
    // pair calibrated it).
    static constexpr std::size_t kNarrowCodeBytes = std::size_t(16) << 20;
    // 0: the Pointers class; 1: a splitting Hirschberg mode (run_tb_()); -1: this run
    // throws (an explicit Hirschberg mode with a negative penalty).  run_viterbi's dispatch.
    int path_class_() const {
        const TracebackMode rt = run_tb_();
        if (is_hirschberg(rt) && hb_splits(rt, tb_auto_ ? kAutoPointerCells : 0, hb_cutoff_, m_, n_)) {
            if (!hb_penalties_ok_()) return tb_auto_ ? 0 : -1;
            return 1;
        }
        return 0;
    }
    bool narrow_viterbi_(DpBuffer& buf) {
        // (floating T: "Float narrowing" above -- N is int32, whose own run narrows to int16)
        constexpr bool kFloatN = std::is_floating_point_v<T>;
        if constexpr (AB == AlignBand::Full && (std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t> || kFloatN)) {
            using N = std::conditional_t<kFloatN, std::int32_t, nw_int_narrower_t<T>>;
            if (tr_ || m_ == 0 || n_ == 0 || rowwise_full_ || !int_narrow_env() ||
                !(int_narrow_paths() & kIntNarrowOwnPath)) return false;
            if (!tb_auto_ && tb_ == TracebackMode::Scores) return false;
            const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
            if (backend == kBackendScalar) return false;
            struct Scratch { Aligner<GM, AM, AlignBand::Full, N> al; DpBufferT<N> buf; std::vector<N> blk, gaps; };
            Scratch& sc = nw_pooled_scratch<Scratch>();   // (kept across a batch's calls)
            NwIntBound<N> nb;
            const N* nblk = nullptr;
            if constexpr (kFloatN) {
                if (!nw_float_narrow_on()) return false;
                if (fint_) {   // the owner's verdict
                    if (!fint_->ready()) return false;
                    nb = fint_->nb; nblk = fint_->blk.data();
                } else {
                    const std::size_t nn = static_cast<std::size_t>(nalpha_) * nalpha_;
                    if (params_->num_sets() != 1 ||
                        (static_cast<std::size_t>(m_) + 1) * (static_cast<std::size_t>(n_) + 1) < kFloatNarrowCellsPerEntry * nn) return false;
                    if (!nw_float_int_prepare(*params_, sc.blk, sc.gaps, nb)) return false;
                    nblk = sc.blk.data();
                }
                if (!nw_float_exact<T>(m_, n_, static_cast<long long>(nb.step_max))) return false;
            } else {
                if (!nw_int_bound_narrow(ib_, nb)) return false;
            }
            const int cls = path_class_();
            if (cls < 0) return false;
            // Past N's a-priori bound: the proving int16 Grid, where it applies (see
            // grid_prove_ok_); else this type's own fill.
            bool prove = false;
            long long prove_gain = 0;   // Global / Glocal: the most a path can gain (the proof's G)
            if (int_bound_why_<N, false>(nb) < 0) {
                if (!grid_prove_ok_<N>(nb, backend, cls, prove_gain)) return false;
                if (!grid_prove_pred().admit(m_, n_)) return false;   // held off after a failed proof
                prove = true;
            }
            if constexpr (kFloatN) {
                if (cls != 0) return false;   // a splitting Hirschberg mode stays the floating one
                // Linear gaps past hb_cutoff where this type runs Grid: its forward already
                // runs in int16 lanes (the float route, simd_levels.cpp), which beats the integer
                // classes' own choice there, the int16 code fill (nighthaven AVX2, L1000 linear
                // path, routed / narrowed: DNA Local 5321 / 5128, protein Global 6394 / 6263).
                // Below the cutoff the narrowed run wins (protein L300 linear Local path: routed
                // Grid 2776, the int32 class 4125).
                if constexpr (GM == GapModel::Linear)
                    if (m_ > hb_cutoff_ && run_tb_() == TracebackMode::Grid && grid_ok_(level_kernels(backend))) return false;
#if !(defined(__aarch64__) || defined(_M_ARM64))
                // AVX-512, affine Local, long pairs: the floating fill stays.  float32 past
                // hb_cutoff never gained (its Pointers fill, dense codes at 16 lanes, against
                // int16's one-byte table), double lost at L2000.  solace, paths, narrowed /
                // floating, 1 and 8 threads: float32 L600 1.00 / 0.95, L1000 1.00 / 0.92, L1500
                // 0.83 / 0.83, DNA L2000 0.78 / 0.82; double L600 2.19 / 2.00, L1000 1.87 /
                // 1.76, L1500 1.04 / 1.06, DNA L2000 0.66 / 0.71.  AVX2 gains throughout
                // (nighthaven, L600-L2000: 1.17-1.47).
                if constexpr (GM == GapModel::Affine && AM == AlignMode::Local)
                    if (backend == static_cast<int>(SimdLevel::Avx512) && m_ > (sizeof(T) == 4 ? hb_cutoff_ : 1500)) return false;
#endif
            } else {
                const std::size_t nn = static_cast<std::size_t>(nalpha_) * nalpha_;
                sc.blk.resize(nn);
                for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<N>(blkT_[k]);
                nblk = sc.blk.data();
            }
            auto& na = sc.al;
            na.backend_ = backend_;
            na.hb_cutoff_ = hb_cutoff_;
            na.dense_mode_ = dense_mode_;
            na.rowwise_full_ = false;
            na.tb_ = tb_; na.tb_auto_ = tb_auto_;
            // (floating T under `auto`: the integer type's own `auto`, not this type's
            // resolved mode -- Grid, which would keep the int16 run off its Scores fill:
            // nighthaven, DNA L300 affine Global path, 3305 against the int32 class's 5607)
            if constexpr (kFloatN)
                if (tb_auto_) na.tb_ = Aligner<GM, AM, AlignBand::Full, N>::kDefaultTb;
            // int16 `auto`'s Scores fill where int16's own `auto` takes it (auto_scores_): the
            // narrow aligner walks its tables into a held path below (narrow_scores_on()).
            na.auto_scores_ok_ = GM == GapModel::Affine && sizeof(N) == 2 && narrow_scores_on();
            if constexpr (nw_sat<N>) { na.grid_prove_ = prove; na.grid_prove_failed_ = false; }
            na.set_problem(a_idx_, b_idx_, *params_, 0, {}, {}, {}, nblk, nullptr, &nb);
            if constexpr (nw_sat<N>) {
                if (prove) {
                    // Grid, one pass, whatever the narrow type's own `auto` would take; the
                    // codes come back as a held path (below).  A failed proof leaves nothing
                    // of this aligner's changed: its own fill runs.
                    na.set_traceback(TracebackMode::Grid);
                    const LevelKernels& KP = level_kernels(backend);
                    if (na.run_tb_() != TracebackMode::Grid || !na.grid_ok_(KP) || !na.grid_splits_(m_, n_)) return false;
                    na.ensure_viterbi_ptruf(sc.buf);
                    na.run_viterbi(sc.buf);
                    Score8Stats& gs = grid_prove_stats();
                    gs.runs.fetch_add(1, std::memory_order_relaxed);
                    bool failed = na.grid_prove_failed_ || !na.grid_;
                    // Global / Glocal: the score above F + G (grid_prove_ok_, (3))
                    if constexpr (AM != AlignMode::Local)
                        failed = failed || !(static_cast<long long>(na.viterbi_score_) >
                                             prove_gain + static_cast<long long>(std::numeric_limits<N>::lowest()));
                    if (failed) {
                        gs.overflows.fetch_add(1, std::memory_order_relaxed);
                        grid_prove_pred().report(m_, n_, false);
                        return false;
                    }
                    grid_prove_pred().report(m_, n_, true);
                }
            }
            if (!prove) {
            // Where this type's `auto` takes Grid, the narrow run takes Grid too (an explicit
            // request), whatever its own `auto` would: int16 Local `auto` keeps Pointers
            // within the pointer budget, and an int32 Local path narrowed onto it lost
            // (nighthaven AVX2, DNA L3000: 1.07 at 1 thread, 1.43 and 3.3x the RSS at 6;
            // explicit Grid there 0.39).  Elsewhere the narrow type's own choice stands
            // (int64 Global within its budget runs Pointers, narrowed int32 Grid).
            // (floating T: only past hb_cutoff, where the integer types take Grid too -- its
            // own `auto` is Grid from 150 / 200 rows, a floor set for the floating kernels, and
            // below the cutoff the integer type's own choice is the faster one.  Past it the
            // int16 code table lost with every core busy: solace AVX-512, 8 threads, L1000
            // affine Local float32 path 0.944 of the routed Grid; 1 thread equal.)
            if ((!kFloatN || m_ > hb_cutoff_) && cls == 0 && tb_auto_ && run_tb_() == TracebackMode::Grid &&
                grid_ok_(level_kernels(backend)))
                na.set_traceback(TracebackMode::Grid);
            if (na.path_class_() != cls) {
                if (cls == 0) na.set_traceback(GM == GapModel::Affine ? TracebackMode::Grid : TracebackMode::Pointers);
                else          na.set_traceback(run_tb_());
                if (na.path_class_() != cls) return false;
            }
            // Linear: where the narrow type's `auto` keeps the H table (linear_ptr_fill: up to
            // 2 MiB), the narrow run keeps it too and its table is walked into a held path
            // below (kScoresRoute; the H fill is 1.2-1.35x the code fill per thread).  An int32
            // run (of an int64 or floating pair) usually narrows again and comes back with
            // int16's held path; where it does not, its own H table is walked the same way.
            // narrow_scores = 0: the code fill, as before 2026-12-29.
            if constexpr (GM == GapModel::Linear)
                if (cls == 0 && !na.linear_ptr_fill() && !narrow_scores_on())
                    na.set_traceback(TracebackMode::Pointers);
            if constexpr (sizeof(N) == 2) {
                const LevelKernels& K = level_kernels(backend);
                const std::size_t cells = (static_cast<std::size_t>(m_) + 1) * (static_cast<std::size_t>(n_) + 1);
                // (linear too, since 2027-01-01: a linear Grid keeps no code table either, and
                // with the rule affine-only the cap below kept int32 linear Local / Glocal paths
                // past 16 MiB of cells -- L4100 at one thread, L1700 with six workers -- in
                // their own lanes: nighthaven AVX2, DNA L6000 linear path, int32 / the int16
                // class, Local 5570 / 10015, Glocal 7248 / 13180.  Not at AVX-512, whose int16
                // linear Grid is untimed: there linear keeps the cap.)
                auto runs_grid = [&](const auto& al) {
                    if constexpr (GM == GapModel::Linear) {
#if !(defined(__aarch64__) || defined(_M_ARM64))
                        if (backend == static_cast<int>(SimdLevel::Avx512)) return false;
#endif
                    }
                    return al.run_tb_() == TracebackMode::Grid && al.grid_ok_(K);
                };
#if !(defined(__aarch64__) || defined(_M_ARM64))
                // AVX-512: int16 Grid at 32 lanes is slow (solace: narrowed int16 Grid / int32
                // Grid 1.05-1.08 at L1000, int16 grid / pointers 1.6-1.85 at L700-L1500), so the
                // narrowed run takes int16 Pointers (the same result) within kNarrowI16PtrCells512
                // and is not narrowed above it.
                if (cls == 0 && backend == static_cast<int>(SimdLevel::Avx512) && runs_grid(na)) {
                    if (cells > kNarrowI16PtrCells512) return false;
                    na.set_traceback(TracebackMode::Pointers);
                }
#endif
                // int16 never writes the dense codes: where this type's fill would (a code
                // fill past dense_gate_), the narrowed one-byte table is the bigger one, and it
                // loses once the call's concurrent tables pass the shared cache -- so it is not
                // narrowed when workers x cells one-byte codes exceed kNarrowCodeBytes.  Measured
                // (int32 linear Global path, narrowed / int32 with its dense codes): nighthaven
                // AVX2 (18 MB L3) 1 thread wins to L3000 (0.31-0.55; 9 MB), 6 threads L2000 loses
                // 1.11-1.15 (24 MB); solace AVX-512 (24 MB L3) 1 thread L2000 0.54 (4 MB), 8
                // threads L2000 1.65-1.71 (32 MB).  16 MiB sits between the last win and the
                // first loss on both.
                if (cls == 0 && !runs_grid(na) && want_dense_()) {
                    const bool wide_codes = GM == GapModel::Linear ? linear_ptr_fill() : !runs_grid(*this);
                    const std::size_t workers = static_cast<std::size_t>(std::max(1, nw_concurrent_workers));
                    if (wide_codes && workers * cells > kNarrowCodeBytes) return false;
                }
            }
            na.ensure_viterbi_ptruf(sc.buf);
            na.run_viterbi(sc.buf);
            }   // !prove
            // Every Pointers-class fill above leaves codes or a held path, or (auto_scores_)
            // int16's striped Scores tables; anything else would not be adoptable (this
            // aligner then runs its own).
            // (affine int16 only: elsewhere no Scores route, and the code stays out of those
            // instantiations -- with it, linear int64 Local path L60-L200 ran 1.05-1.06x main
            // on cudak, with the gate off too; without it 1.00)
            constexpr bool kScoresRoute = GM == GapModel::Linear || sizeof(N) == 2;
            const bool scores = kScoresRoute && !na.pointers_ && !na.hirschberg_;
            if constexpr (GM == GapModel::Affine) {
                if (scores && (!na.tables_striped_ || na.inter_w_ != 0)) return false;
            } else {
                if (scores && na.inter_w_ != 0) return false;   // (H: striped or row-major, the walk reads either)
            }
            if constexpr (kFloatN) {
                // codes or a held path, nothing else (the int32 run's own tables are not T's)
                if (!scores && !na.pointers_ && !na.hirschberg_) return false;
                if (FloatNarrowStats& st = float_narrow_stats(); st.on.load(std::memory_order_relaxed))
                    st.runs.fetch_add(1, std::memory_order_relaxed);
            }
            viterbi_score_ = static_cast<T>(na.viterbi_score_);
            best_i_ = na.best_i_; best_j_ = na.best_j_;
            best_tbl_ = static_cast<TBTable>(static_cast<int>(na.best_tbl_));   // (one enum per instantiation)
            inter_w_ = 0;
            if constexpr (kScoresRoute) if (scores) {
                // The int16 Scores fill (auto_scores_; every other Pointers-class fill above
                // leaves codes or a held path).  Its tables are int16, so the narrow aligner
                // walks them here -- the walk every consumer would take, which picks Pointers'
                // steps, ties included (test_auto_scores.py) -- into a held path in Grid's
                // form: hops_ from the walk's start cell, grid_ for Pointers' guide convention
                // (guide_j_grid_), the end cell and state as the fill found them.  Every
                // consumer replays it (hard_grad_affine_hb, hard_fields, aligned_hb, ...).
                int i0 = 0, j0 = 0;
                na.hard_path_and_guide(sc.buf, hops_, i0, j0, nullptr);
                pointers_ = false; dense_ = false; tables_striped_ = false;
                hirschberg_ = true; grid_ = true;
                grid_end_ = best_j_; grid_end_i_ = kWalkedNotGrid; grid_empty_ = false;
                hb_start_i_ = i0; hb_start_j_ = j0;
                ++nw_narrow_path_runs;
                if (NarrowScoresStats& st = narrow_scores_stats(); st.on.load(std::memory_order_relaxed))
                    st.runs.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            pointers_ = na.pointers_; dense_ = na.dense_;
            tables_striped_ = na.tables_striped_;
            striped_seg_ = na.striped_seg_; striped_w_ = na.striped_w_; striped_rs_ = na.striped_rs_;
            hirschberg_ = na.hirschberg_; grid_ = na.grid_;
            grid_end_ = na.grid_end_; grid_end_i_ = na.grid_end_i_; grid_empty_ = na.grid_empty_;
            hb_start_i_ = na.hb_start_i_; hb_start_j_ = na.hb_start_j_;
            hops_.swap(na.hops_);
            if (pointers_) std::swap(buf.DM, sc.buf.DM);
            ++nw_narrow_path_runs;
            return true;
        } else {
            (void)buf;
            return false;
        }
    }

    // soft_guide="posterior": the next forward-backward also records, per row of A, the
    // column of greatest posterior mass; posterior_guide() turns those rows into a guide
    // (non-decreasing, in [0, n]) — a band centre without running a Viterbi.
    void set_posterior_guide(bool on) noexcept { want_post_ = on; }
    static std::vector<int> monotone_guide(const int* rows, int m, int n) {
        std::vector<int> gj(static_cast<size_t>(m) + 1);
        int run = 0;
        for (int i = 0; i <= m; ++i) {
            run = std::max(run, std::min(std::max(rows[i], 0), n));
            gj[static_cast<size_t>(i)] = run;
        }
        return gj;
    }
    std::vector<int> posterior_guide() const { return monotone_guide(post_rows_.data(), m_, n_); }

    // For a GuideBanded inter-pair fill (InterJobT::blo): this problem's rows as lane
    // `lane` of W — per row i (0..M) the computed columns [jlo, jhi] (empty past m) into
    // blo/bhi[i*W + lane], the initialised span (band_row_span, clipped to columns >= 1)
    // into slo/shi[i] — min/max-merged with the other lanes' — and the Global border
    // extents.  set_problem() first.  Full: nothing to do.
    void banded_lane_rows(int W, int lane, int M, int* blo, int* bhi, int* slo, int* shi,
                          int& bri, int& brj) const {
        if constexpr (AB == AlignBand::GuideBanded) {
            for (int i = 1; i <= M; ++i) {
                const size_t k = static_cast<size_t>(i) * W + lane;
                if (i > m_) { blo[k] = 1; bhi[k] = 0; continue; }
                blo[k] = jlo(i); bhi[k] = jhi(i);
                int lo, hi; band_row_span(i, lo, hi);
                slo[i] = std::min(slo[i], std::max(1, lo));
                shi[i] = std::max(shi[i], hi);
            }
            bri = border_rows(); brj = border_cols();
        }
    }

    // In place of compute_viterbi(buf): adopt lane `lane` of an inter-pair fill
    // (InterJob, inter_kernel_impl.inl) that left W pairs' tables interleaved in
    // buf.VM/VX/VY, this aligner's pair being that lane.  The tables are bit-identical
    // to this pair's own affine Full fill, so score(), the traceback and hard_grad()
    // behave exactly as after compute_viterbi(buf).  Local passes the lane's best cell
    // as the kernel found it; Global reads the score at (m, n).  set_problem() first.
    // `stride`: the group's row length (n+1 of its longest B) when B lengths are ragged
    // (InterJobT::nb); 0 = this problem's own n+1.
    void adopt_interleaved(const DpBuffer& buf, int W, int lane,
                           T local_best, int best_i, int best_j, size_t stride = 0) {
        check_problem();
        inter_stride_ = stride ? stride : stride_;
        tables_striped_ = false;
        pointers_       = false;
        hirschberg_     = false;
        grid_           = false;
        // (affine: one table of three vectors a cell, VX / VY aliasing VM one and two
        // vectors on -- buf.inter_one, set by the wiring -- so a cell is 3 W elements in each of them)
        inter_w_ = (buf.inter_one && GM == GapModel::Affine) ? 3 * W : W; inter_lane_ = lane;
        if constexpr (GM == GapModel::Linear) {
            // Linear: H in buf.H's slot of the interleaved fill (InterJob.linear).
            if constexpr (AM == AlignMode::Local) {
                viterbi_score_ = local_best;
                best_i_ = best_i; best_j_ = best_j;
            } else if constexpr (AM == AlignMode::Glocal) {
                glocal_end_linear_(buf);
            } else {
                viterbi_score_ = rat(buf.H, m_, n_);
            }
        } else if constexpr (AM == AlignMode::Glocal) {
            glocal_end_affine_(buf);
        } else if constexpr (AM == AlignMode::Local) {
            viterbi_score_ = local_best;
            best_i_ = best_i; best_j_ = best_j; best_tbl_ = TBTable::M;
            if (best_i > 0) {
                const T mv = rat(buf.VM, best_i, best_j), xv = rat(buf.VX, best_i, best_j),
                        yv = rat(buf.VY, best_i, best_j);
                if      (mv >= xv && mv >= yv) best_tbl_ = TBTable::M;
                else if (xv >= yv)             best_tbl_ = TBTable::X;
                else                            best_tbl_ = TBTable::Y;
            }
        } else {
            const T vm = rat(buf.VM, m_, n_), vx = rat(buf.VX, m_, n_), vy = rat(buf.VY, m_, n_);
            viterbi_score_ = std::max({vm, vx, vy});
            best_i_ = m_; best_j_ = n_;
            if      (vm >= vx && vm >= vy) best_tbl_ = TBTable::M;
            else if (vx >= vy)             best_tbl_ = TBTable::X;
            else                            best_tbl_ = TBTable::Y;
        }
        any_viterbi_done_ = true;
        fwdbwd_is_newest_ = false;
    }

    void compute_forward_back(DpBuffer& buf) {
        check_problem();
        if constexpr (nw_is_int<T>) throw_soft_int_();
        else {
            run_fwdbwd(buf);
            any_fwdbwd_done_ = true;
            fwdbwd_is_newest_ = true;
        }
    }

    std::vector<int> guide_j_from_viterbi(const DpBuffer& buf) const {
        // Hirschberg holds the path itself, so there is nothing to walk back — replay it.
        if (hirschberg_) return guide_j_affine_hb();   // the move list is gap-model free
        if constexpr (GM == GapModel::Linear) return guide_j_linear(buf);
        else                                   return guide_j_affine(buf);
    }

    // The cell the alignment ends at, (i, j) in the DP: (m, n) for Global, the best cell
    // for Local.  Every traceback walks back from it, so with the aligned strings it
    // fixes where the alignment starts too (SeqPair::coordinates).
    std::pair<int, int> alignment_end() const {
        if constexpr (AM == AlignMode::Global) return {m_, n_};   // not every fill records it
        else                                   return {best_i_, best_j_};
    }

    std::pair<std::string, std::string> aligned(const DpBuffer& buf) const {
        std::string a, b;   // (the batch stores run-length ops instead: with_path_)
        a.reserve(static_cast<size_t>(m_ + n_));
        b.reserve(static_cast<size_t>(m_ + n_));
        if (hirschberg_) { aligned_hb(a, b); return {std::move(a), std::move(b)}; }
        if constexpr (GM == GapModel::Linear) aligned_linear(buf, a, b);
        else                                   aligned_affine(buf, a, b);
        return {std::move(a), std::move(b)};
    }

    // guide_j_from_viterbi(buf) and hard_grad(buf, grad) in one traceback walk where
    // the path is walked back over the DP's own record (scores or Pointers, either gap
    // model); two walks for Hirschberg.  Same guide, same gradient either way.
    // mv: the path's moves to a sink in the same walk (see NoMoves).
    template <class Mv = NoMoves>
    void hard_grad_and_guide(const DpBuffer& buf, AlignParams& grad, std::vector<int>& gj,
                             Mv&& mv = Mv{}) const {
        if (!hirschberg_) {
            if constexpr (GM == GapModel::Affine) hard_grad_affine(buf, grad, &gj, mv);
            else                                   hard_grad_linear(buf, grad, &gj, mv);
            return;
        }
        gj = guide_j_from_viterbi(buf);
        hard_grad(buf, grad);
        hops_moves_(mv);
    }

    void hard_grad(const DpBuffer& buf, AlignParams& grad) const {
        if constexpr (GM == GapModel::Linear)
            if (hirschberg_) { hard_grad_linear_hb(grad); return; }
        if constexpr (GM == GapModel::Affine) {
            if (hirschberg_) { hard_grad_affine_hb(grad); return; }
        }
        if constexpr (GM == GapModel::Linear) hard_grad_linear(buf, grad);
        else                                   hard_grad_affine(buf, grad);
    }

    // Introspection / testing: copy a DP table into canonical (m+1)×(n+1) row-major
    // order, reading through the current layout (de-stripes when the simd Full kernel
    // left it striped).  Used by the bit-exactness test to compare across layouts.
    template <class V>
    std::vector<typename V::value_type> to_row_major(const V& t) const {
        using E = typename V::value_type;
        const size_t rm_stride = static_cast<size_t>(n_) + 1;
        // Pointers leaves the score tables unallocated; say so rather than read
        // past the end of an empty vector.
        if (t.size() < cell_index(m_, n_) + 1)
            throw std::logic_error(
                "nwgrad: DP table is empty — TracebackMode::Pointers retains predecessor "
                "codes, not score tables; use set_traceback(TracebackMode::Scores) to "
                "inspect VM/VX/VY");
        std::vector<E> out(static_cast<size_t>(m_ + 1) * rm_stride);
        for (int i = 0; i <= m_; ++i)
            for (int j = 0; j <= n_; ++j)
                out[static_cast<size_t>(i) * rm_stride + j] = rat(t, i, j);
        return out;
    }

    void soft_grad(const DpBuffer& buf, AlignParams& grad) const {
        if (tr_) { add_soft_record_(grad); return; }   // the per-row record (run_fwdbwd)
        if (soft_counts_ready_) { add_scaled_counts(grad); return; }
        if constexpr (GM == GapModel::Linear) soft_grad_linear(buf, grad);
        else                                   soft_grad_affine(buf, grad);
    }

    // See SoftImpl.  Takes effect at the next compute_forward_back().
    void set_soft_impl(SoftImpl s) noexcept { soft_impl_ = s; }
    SoftImpl soft_impl() const noexcept { return soft_impl_; }
    // Whether the most recent compute_forward_back() ran the scaled path (false: log).
    bool soft_scaled_used() const noexcept { return soft_scaled_used_; }
    // float32 T only: whether the scaled path runs in float32 (default) before double.
    // A pair whose range does not fit float32 reruns in double, silently; soft_f32_used()
    // tells which precision the most recent compute_forward_back() ended in.
    // Every run tries float32 afresh: the aligner keeps no refusal state between runs, so
    // a pair's precision depends on that pair alone.  (A batch remembers its pairs'
    // refusals itself, per pair, and turns float32 off here for a pair that refused.)
    void set_soft_f32(bool v) noexcept { soft_f32_ = v; }
    // Whether this pair's soft pass runs beside enough other worker threads (BatchEngine
    // sets it: min(threads, pairs) >= kSoftCkptMinWorkers).  The default checkpoint rule
    // needs it (soft_ckpt_rows): alone or with one neighbour, a pair streams its tables and
    // checkpointing only costs.
    void set_soft_ckpt_shared(bool v) noexcept { soft_ckpt_shared_ = v; }
    bool soft_f32() const noexcept { return soft_f32_; }
    bool soft_f32_used() const noexcept { return soft_f32_used_; }

    // Soft temperature T > 0 (default 1).  The soft path then evaluates the smoothed
    // score T·log Z(θ/T) — log_z() returns that — and its gradient with respect to θ,
    // which is the expected counts under θ/T.  T → 0 recovers the Viterbi score and
    // (on tie-free inputs) the hard counts; T = 1 is the plain log Z.
    void set_soft_temperature(double t) {
        if (!(t > 0.0 && t <= std::numeric_limits<double>::max()))
            throw std::invalid_argument("nwgrad: soft temperature must be finite and > 0, got " +
                                        std::to_string(t));
        soft_temp_ = t;
    }
    double soft_temperature() const noexcept { return soft_temp_; }

private:
    // The soft path's sentinel (always double) and the hard path's (in T; see
    // scalar_traits.hpp: -inf for floating T, lowest()/2 for an integer T).
    static constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
    // The problem's sentinel: a constant for every type but an nw_sat one, whose
    // saturating regime (sat_) has its own -- a function, so the floating types keep it
    // folded into the code (a member in its place cost the float32 score-only step 2 %).
    [[gnu::always_inline]] T NINF() const noexcept {
        if constexpr (nw_sat<T>) return sat_ ? std::numeric_limits<T>::lowest() : nw_ninf<T>;
        else return nw_ninf<T>;
    }
    // Runs f<Tr, Sat>() for this problem's track flag and integer regime: the scalar fills
    // are instantiated per regime (nw_add_s / nw_sub_s), the plain one for every T but an
    // nw_sat T past the quarter rule.
    template <class F>
    [[gnu::always_inline]] decltype(auto) sat_dispatch1_(F&& f) const {
        if constexpr (nw_sat<T>)
            if (sat_) return f.template operator()<true>();
        return f.template operator()<false>();
    }
    template <class F>
    [[gnu::always_inline]] decltype(auto) sat_dispatch_(F&& f) const {
        if constexpr (nw_sat<T>)
            if (sat_) return tr_ ? f.template operator()<true, true>() : f.template operator()<false, true>();
        return tr_ ? f.template operator()<true, false>() : f.template operator()<false, false>();
    }

    // ── Problem state ─────────────────────────────────────────────────────────
    std::span<const uint8_t> a_idx_, b_idx_;   // alphabet indices, not characters
    // Backing store for the string_view overload of set_problem(); empty when
    // the caller supplied encoded spans directly.
    std::vector<uint8_t> a_own_, b_own_;
    const AlignParams*  params_     = nullptr;
    const double*       blk_        = nullptr; // params_->matrix.data(), cached (double master)
    // The substitution block in the Viterbi precision T.  For T=double it aliases blk_
    // (zero copy); for float32 it points into blkT_storage_.  subT() reads it; sub()
    // keeps reading the double master, so the soft path is untouched by T.
    const T*            blkT_       = nullptr;
    std::vector<T>      blkT_storage_;
    int                 nalpha_     = 0;       // params_->matrix.size(), cached
    int                 band_       = 0;
    int                 m_ = 0, n_ = 0;
    size_t              stride_ = 0, sz_ = 0;
    bool                soft_ckpt_shared_ = false;   // set_soft_ckpt_shared
    std::vector<int>    guide_j_;  // used only when AB == GuideBanded

    // The body both set_problem overloads share (inlined into each: the untracked one
    // must cost what it always cost).  Leaves problem_set_ to the caller.
    [[gnu::always_inline]] inline void problem_common_(std::span<const uint8_t> a, std::span<const uint8_t> b,
                                                       const AlignParams& params, int band,
                                                       std::vector<int>&& guide_j, bool tracked,
                                                       const T* blkT, const NwIntBound<T>* ib) {
        // Invalidate first: a guide rejected below must not leave the previous
        // problem's results readable against this problem's sequences.
        problem_set_      = false;
        viterbi_done_     = false;
        fwdbwd_done_      = false;
        any_viterbi_done_ = false;
        any_fwdbwd_done_  = false;
        fwdbwd_is_newest_ = false;
        if constexpr (std::is_floating_point_v<T>) fint_ = nullptr;
        a_idx_  = a;
        b_idx_  = b;
        params_ = &params;
        blk_    = params.matrix.data();
        nalpha_ = params.matrix.size();
        tr_     = tracked;
        // The Viterbi-precision copy of the substitution block (the whole stack when
        // tracked).  T=double aliases the master (no copy); float32 converts once per
        // problem into blkT_storage_, unless the caller prepared it.
        if constexpr (std::is_same_v<T, double>) {
            (void)blkT; (void)ib;
            blkT_ = blk_;
        } else if constexpr (nw_is_int<T>) {
            // The batch prepared the stack, the gaps and step_max once per params
            // (nw_int_prepare) and hands them to every pair, tracked or not; a standalone
            // problem prepares its own (the sets it reads: K when tracked, else set 0).
            if (blkT && ib && ib->prepared()) {
                blkT_ = blkT;
                ib_ = *ib;
            } else {
                nw_int_prepare<T>(params, tr_ ? params.num_sets() : 1, blkT_storage_,
                                  int_gaps_scratch_, ib_);
                blkT_ = blkT_storage_.data();
            }
        } else {
            (void)ib;
            if (tr_ && blkT) {
                blkT_ = blkT;
            } else {
                const std::size_t nn = static_cast<std::size_t>(nalpha_) * nalpha_ *
                                       static_cast<std::size_t>(tr_ ? params.num_sets() : 1);
                blkT_storage_.resize(nn);
                for (std::size_t k = 0; k < nn; ++k)
                    blkT_storage_[k] = static_cast<T>(blk_[k]);
                blkT_ = blkT_storage_.data();
            }
        }
        band_   = band;
        m_      = static_cast<int>(a.size());
        n_      = static_cast<int>(b.size());
        stride_ = static_cast<size_t>(n_ + 1);
        sz_     = static_cast<size_t>(m_ + 1) * stride_;
        if constexpr (nw_is_int<T>) int_bound_check_();
        // Checked for Full too: the entry points pick GuideBanded only for band > 0, so
        // a negative band would otherwise slip through as a full DP.
        if (band_ < 0)
            throw std::invalid_argument(
                "nwgrad: band must be >= 0, got " + std::to_string(band_));
        // Every guide entry is in [0, n], so a band >= n already covers whole rows;
        // clamping keeps guide_j_[i] + band_ (jhi/jhi0) from overflowing int.
        if (band_ > n_) band_ = n_;
        if constexpr (AB == AlignBand::GuideBanded) {
            if (guide_j.empty()) {
                guide_j_.resize(static_cast<size_t>(m_ + 1));
                if (m_ > 0)
                    for (int i = 0; i <= m_; ++i)
                        guide_j_[i] = static_cast<int>(
                            std::llround(static_cast<double>(i) * n_ / m_));
                else
                    guide_j_[0] = 0;
            } else {
                // The band helpers index guide_j_[0..m] unchecked, so a supplied guide
                // must describe THIS problem: one entry per row, each a column of B,
                // never moving left.  guide_j_from_aligned() checks only the aligned
                // strings' own syntax, not that they spell this a and b.
                validate_guide(guide_j);
                guide_j_ = std::move(guide_j);
            }
        }
    }


    // ── Tracks ────────────────────────────────────────────────────────────────
    //
    // A tracked problem scores each DP row with the parameter set its track selects
    // (params_ holds K sets: matrix block k, gap fields gap(k, .)).  Row i (1..m)
    // consumes a[i-1]; with s = track[i-1]:
    //   * a match (i-1, j-1) -> (i, j) scores matrix s at (a[i-1], b[j-1]);
    //   * a gap in B INTO row i (vertical, the X state, consuming a[i-1]) costs set s's
    //     gap_extend_b, plus its gap_open_b when the move opens the run — so a vertical
    //     run is charged the open of the row it STARTS in and each row's own extend;
    //   * a gap in A WITHIN row i (horizontal, the Y state, consuming b) costs set
    //     gap_track[i]'s gap_open_a / gap_extend_a; row 0 (before a[0]) and row m (after
    //     a[m-1]) included.  A horizontal run lies in one row, so it has one set.
    // Nothing else changes: the recurrences are the untracked ones with each penalty
    // read from its row.  Every DP below reads its row's penalties from the arrays here
    // (in precision T, cast exactly as the untracked fill casts params_'s fields), and
    // the substitution row from the STACKED block: row rs_[i-1] = s*nalpha + a[i-1] of
    // blkT_, the K matrices back to back (params_->matrix is that stack).  The gradient
    // is K sets too, each count landing in the set its row selects.
    //
    // The Global column-0 border is a vertical run from the origin: row i holds
    // -(go_b(1) + C_i), C_i the sum of ge_b over rows 1..i.  The untracked fill writes
    // the closed form -(go_b + i*ge_b), not a running sum, so C_i is accumulated by RUNS
    // of bitwise-equal extends: C_i = i*ge when rows 1..i share one value, and
    // C_{s-1} + (i-s+1)*ge from a run's start s on.  A track whose sets all hold the same
    // values is therefore bit-identical to the untracked problem — every penalty, every
    // border, every substitution score is the same number — which the tests assert.
    bool                       tr_ = false;
    // (The tracked state proper lives at the end of the class, away from the hot members.)

    // ── Hirschberg's reverse sweeps with tracks ──────────────────────────────
    // A reverse sweep runs the recurrence MIRRORED (hb_rev, hb_kernel_impl.inl's a_step
    // < 0): it meets a vertical run at the run's LAST row first, and charges the open
    // there.  With one open for every row that was the same number; with a track it is
    // not — the run must pay the open of its FIRST row.  So the mirror is given rewritten
    // rows: open'(r) = open(r+1) and extend'(r) = extend(r) + (open(r) - open(r+1)), with
    // open(m+1) := open(m).  A run over rows s..e then pays open(e+1) + sum extend'(r)
    // = open(s) + sum extend(r) — its true cost — by telescoping, whatever it straddles
    // inside the sweep.  A run the sweep enters already open (out_x, continuing past the
    // block's corner) pays sum extend' over its rows, its true cost minus open(i1+1) for
    // the block's last row i1: one constant for every path of that sweep, which the join's
    // argmax cannot see.  The join itself refunds open(p+1), the open of the first row
    // below the cut, where the plain sum charges a straddling run twice (hb_solve).
    // Equal rows give open' = open and extend' = extend + 0 = extend exactly, so equal sets
    // stay bit-identical to the untracked sweep.  (Exact in real arithmetic; in floating
    // point the mirror's sums round differently from the forward fill's, as the untracked
    // reverse sweep's always have — Hirschberg's score is replayed from its path.)
    void hb_reverse_rows_() const {
        if (rev_ready_) return;
        const size_t m = static_cast<size_t>(m_);
        trgob_.assign(m + 1, static_cast<T>(0));
        trgeb_.assign(m + 1, static_cast<T>(0));
        for (size_t r = 1; r <= m; ++r) {
            const T go_next = (r < m) ? tgob_[r + 1] : tgob_[r];
            trgob_[r] = go_next;
            trgeb_[r] = tgeb_[r] + (tgob_[r] - go_next);
        }
        rev_ready_ = true;
    }
    // The penalties a scalar Hirschberg sweep row reads: gaps in A of DP row `hr`, the
    // vertical move into DP row `vr` (reverse: the rewritten rows).
    T hb_go_a(int hr) const noexcept { return tr_ ? tgoa_[static_cast<size_t>(hr)] : static_cast<T>(params_->gap_open_a); }
    T hb_ge_a(int hr) const noexcept { return tr_ ? tgea_[static_cast<size_t>(hr)] : static_cast<T>(params_->gap_extend_a); }
    T hb_go_b(int vr, bool rev) const noexcept {
        if (!tr_) return static_cast<T>(params_->gap_open_b);
        return (rev ? trgob_ : tgob_)[static_cast<size_t>(vr)];
    }
    T hb_ge_b(int vr, bool rev) const noexcept {
        if (!tr_) return static_cast<T>(params_->gap_extend_b);
        return (rev ? trgeb_ : tgeb_)[static_cast<size_t>(vr)];
    }

    // The per-row parameters a leveled kernel reads (TrackJob), `profile`: whether it
    // builds a query profile (rows `row_len` elements long), so whether to offer one.
    // `linear_opens_zero`: a linear problem run through an affine kernel (score only).
    void fill_track_job_(TrackJob<T>& tj, bool profile, size_t row_len, bool linear_opens_zero = false) const {
        tj.rs = rs_.data();
        tj.go_a = tgoa_.data(); tj.ge_a = tgea_.data();
        tj.go_b = tgob_.data(); tj.ge_b = tgeb_.data();
        tj.bx0 = tbx0_.data();
        if (rev_ready_) { tj.rgo_b = trgob_.data(); tj.rge_b = trgeb_.data(); }
        if (linear_opens_zero) {
            // (only ever zeros: grown, never rewritten -- it was an assign per problem)
            if (tzero_.size() < static_cast<size_t>(m_) + 1) tzero_.assign(static_cast<size_t>(m_) + 1, static_cast<T>(0));
            tj.go_a = tj.go_b = tzero_.data();
        }
        tj.ra = nullptr; tj.crow = nullptr; tj.nrow = 0;
        if (!profile) return;
        if (!compact_ready_) compact_rows_();
        if (crow_.size() * row_len * sizeof(T) <= track_profile_bytes().load(std::memory_order_relaxed)) {
            tj.ra = ra_.data(); tj.crow = crow_.data(); tj.nrow = static_cast<int>(crow_.size());
        }
    }

    // crow_: the distinct stacked rows of rs_, ascending; ra_[i]: rs_[i]'s index in crow_.
    // When the rows span a short range (a few sets: PosimiR's 22 rows of K = 25 sets span
    // < 100), by marks over that range, O(m + range); else by sorting.  Was a sort, a
    // unique and m binary searches per problem: 8-10 % of a tracked linear glocal
    // score_and_grad (per-pair striped fill, miRNA 22 x 50, cudak).
    void compact_rows_() const {
        const size_t m = rs_.size();
        ra_.resize(m);
        crow_.clear();
        if (m == 0) { compact_ready_ = true; return; }
        uint32_t lo = rs_[0], hi = rs_[0];
        for (const uint32_t v : rs_) { lo = std::min(lo, v); hi = std::max(hi, v); }
        const size_t range = static_cast<size_t>(hi - lo) + 1;
        if (range <= 4 * m + 64) {
            cmark_.assign(range, 0);
            for (const uint32_t v : rs_) cmark_[v - lo] = 1;
            for (size_t k = 0; k < range; ++k)
                if (cmark_[k]) {
                    cmark_[k] = static_cast<uint32_t>(crow_.size());
                    crow_.push_back(lo + static_cast<uint32_t>(k));
                }
            for (size_t i = 0; i < m; ++i) ra_[i] = cmark_[rs_[i] - lo];
        } else {
            crow_.assign(rs_.begin(), rs_.end());
            std::sort(crow_.begin(), crow_.end());
            crow_.erase(std::unique(crow_.begin(), crow_.end()), crow_.end());
            for (size_t i = 0; i < m; ++i)
                ra_[i] = static_cast<uint32_t>(std::lower_bound(crow_.begin(), crow_.end(), rs_[i]) - crow_.begin());
        }
        compact_ready_ = true;
    }

    // The set of DP row i (1..m) for matches and gaps in B, and of row i (0..m) for gaps in A.
    int tset(int i) const noexcept { return trk_[static_cast<size_t>(i) - 1]; }
    int gset(int i) const noexcept { return gtrk_[static_cast<size_t>(i)]; }
    // Row i's penalties in precision T, tracked or not (for the walkers and the
    // non-hot paths; the fills read the arrays directly).
    T row_go_a(int i) const noexcept { return tr_ ? tgoa_[static_cast<size_t>(i)] : static_cast<T>(params_->gap_open_a); }
    T row_ge_a(int i) const noexcept { return tr_ ? tgea_[static_cast<size_t>(i)] : static_cast<T>(params_->gap_extend_a); }
    T row_go_b(int i) const noexcept { return tr_ ? tgob_[static_cast<size_t>(i)] : static_cast<T>(params_->gap_open_b); }
    T row_ge_b(int i) const noexcept { return tr_ ? tgeb_[static_cast<size_t>(i)] : static_cast<T>(params_->gap_extend_b); }
    // The same in double, from params_ (the soft path's precision).
    double drow_go_a(int i) const noexcept { return tr_ ? params_->gap(gset(i), AlignParams::kOpenA)   : params_->gap_open_a; }
    double drow_ge_a(int i) const noexcept { return tr_ ? params_->gap(gset(i), AlignParams::kExtendA) : params_->gap_extend_a; }
    double drow_go_b(int i) const noexcept { return tr_ ? params_->gap(tset(i), AlignParams::kOpenB)   : params_->gap_open_b; }
    double drow_ge_b(int i) const noexcept { return tr_ ? params_->gap(tset(i), AlignParams::kExtendB) : params_->gap_extend_b; }

    // `gapsT`: params' gap fields already cast to T, 4 per set (the batch prepares them
    // once per params); null: read and cast here.
    void setup_tracks_(std::span<const uint16_t> track, std::span<const uint16_t> gap_track,
                       const T* gapsT = nullptr) {
        const int K = params_->num_sets();
        const size_t m = static_cast<size_t>(m_);
        if (!track.empty() && track.size() != m)
            throw std::invalid_argument(
                "nwgrad: track has " + std::to_string(track.size()) + " entries, but sequence A has " +
                std::to_string(m) + " residues (one set per residue)");
        if (!gap_track.empty() && gap_track.size() != m + 1)
            throw std::invalid_argument(
                "nwgrad: gap_track has " + std::to_string(gap_track.size()) + " entries, but sequence A of " +
                "length " + std::to_string(m) + " needs " + std::to_string(m + 1) + " (one per DP row 0..m)");
        // (the max first: a batch re-checks every pair on every fill, so keep it a
        // vectorizable pass; the loops below only find the index to report)
        uint16_t mx = 0;
        for (const uint16_t v : track) mx = std::max(mx, v);
        for (const uint16_t v : gap_track) mx = std::max(mx, v);
        if (mx >= K) {
            for (size_t k = 0; k < track.size(); ++k)
                if (track[k] >= K)
                    throw std::invalid_argument(
                        "nwgrad: track[" + std::to_string(k) + "] = " + std::to_string(track[k]) +
                        " is not a parameter set (params has " + std::to_string(K) + ")");
            for (size_t k = 0; k < gap_track.size(); ++k)
                if (gap_track[k] >= K)
                    throw std::invalid_argument(
                        "nwgrad: gap_track[" + std::to_string(k) + "] = " + std::to_string(gap_track[k]) +
                        " is not a parameter set (params has " + std::to_string(K) + ")");
        }
        if (track.empty()) { trk_own_.assign(m, 0); trk_ = trk_own_; }
        else                 trk_ = track;
        if (gap_track.empty()) {
            gtrk_own_.resize(m + 1);
            gtrk_own_[0] = m ? trk_[0] : 0;
            for (size_t i = 1; i <= m; ++i) gtrk_own_[i] = trk_[i - 1];
            gtrk_ = gtrk_own_;
        } else {
            gtrk_ = gap_track;
        }
        rs_.resize(m);
        compact_ready_ = false;
        rev_ready_ = false;
        tgoa_.resize(m + 1); tgea_.resize(m + 1); tgob_.resize(m + 1); tgeb_.resize(m + 1);
        tbx0_.resize(m + 1);
        if (gapsT) {   // (the batch's case) every per-row array in one pass: setup_tracks_ was
                       // 4-7 % of a tracked linear score_and_grad in five (cudak, miRNA 22 x 50)
            setup_rows_fused_(gapsT);
            return;
        }
        for (size_t i = 0; i < m; ++i)
            rs_[i] = static_cast<uint32_t>(trk_[i]) * static_cast<uint32_t>(nalpha_) + a_idx_[i];
        for (size_t i = 0; i <= m; ++i) {
            const int g = gtrk_[i];
            tgoa_[i] = static_cast<T>(params_->gap(g, AlignParams::kOpenA));
            tgea_[i] = static_cast<T>(params_->gap(g, AlignParams::kExtendA));
        }
        for (size_t i = 1; i <= m; ++i) {
            const int t = trk_[i - 1];
            tgob_[i] = static_cast<T>(params_->gap(t, AlignParams::kOpenB));
            tgeb_[i] = static_cast<T>(params_->gap(t, AlignParams::kExtendB));
        }
        tgob_[0] = tgeb_[0] = tbx0_[0] = static_cast<T>(0);
        // The column-0 border, by runs of bitwise-equal extends (see above).
        T csum = static_cast<T>(0);     // C_{s-1}: the sum over rows before the current run
        size_t s = 1;                   // the current run's first row
        for (size_t i = 1; i <= m; ++i) {
            if (i > 1 && std::bit_cast<nw_bits_t<T>>(tgeb_[i]) != std::bit_cast<nw_bits_t<T>>(tgeb_[i - 1])) {
                // close the run [s, i-1]
                csum = (s == 1) ? static_cast<T>(i - 1) * tgeb_[i - 1]
                                : csum + static_cast<T>(i - s) * tgeb_[i - 1];
                s = i;
            }
            const T ge = tgeb_[i];
            if constexpr (GM == GapModel::Linear) {
                tbx0_[i] = (s == 1) ? -static_cast<T>(i) * ge
                                    : -(csum + static_cast<T>(i - s + 1) * ge);
            } else {
                const T go = tgob_[1];
                tbx0_[i] = (s == 1) ? -(go + static_cast<T>(i) * ge)
                                    : -(go + (csum + static_cast<T>(i - s + 1) * ge));
            }
        }
    }

    // setup_tracks_'s per-row arrays from gapsT in one pass over the rows: the same values,
    // the same arithmetic in the same order (the border's runs of bitwise-equal extends
    // included) as its separate loops.
    void setup_rows_fused_(const T* gapsT) {
        const size_t m = static_cast<size_t>(m_);
        const uint16_t* trk = trk_.data();
        const uint16_t* gtrk = gtrk_.data();
        const uint8_t* a = a_idx_.data();
        const uint32_t na = static_cast<uint32_t>(nalpha_);
        uint32_t* rs = rs_.data();
        T* goa = tgoa_.data(); T* gea = tgea_.data(); T* gob = tgob_.data(); T* geb = tgeb_.data();
        T* bx0 = tbx0_.data();
        {
            const T* g = gapsT + 4 * static_cast<size_t>(gtrk[0]);
            goa[0] = g[AlignParams::kOpenA]; gea[0] = g[AlignParams::kExtendA];
        }
        gob[0] = geb[0] = bx0[0] = static_cast<T>(0);
        T go1 = static_cast<T>(0);
        T csum = static_cast<T>(0);     // C_{s-1}: the sum over rows before the current run
        size_t s = 1;                   // the current run's first row
        for (size_t i = 1; i <= m; ++i) {
            const uint32_t t = trk[i - 1];
            rs[i - 1] = t * na + a[i - 1];
            const T* ga = gapsT + 4 * static_cast<size_t>(gtrk[i]);
            goa[i] = ga[AlignParams::kOpenA]; gea[i] = ga[AlignParams::kExtendA];
            const T* gb = gapsT + 4 * static_cast<size_t>(t);
            const T ge = gb[AlignParams::kExtendB];
            gob[i] = gb[AlignParams::kOpenB]; geb[i] = ge;
            if (i == 1) go1 = gob[1];
            if (i > 1 && std::bit_cast<nw_bits_t<T>>(ge) != std::bit_cast<nw_bits_t<T>>(geb[i - 1])) {
                csum = (s == 1) ? static_cast<T>(i - 1) * geb[i - 1]
                                : csum + static_cast<T>(i - s) * geb[i - 1];
                s = i;
            }
            if constexpr (GM == GapModel::Linear) {
                bx0[i] = (s == 1) ? -static_cast<T>(i) * ge
                                  : -(csum + static_cast<T>(i - s + 1) * ge);
            } else {
                bx0[i] = (s == 1) ? -(go1 + static_cast<T>(i) * ge)
                                  : -(go1 + (csum + static_cast<T>(i - s + 1) * ge));
            }
        }
    }

    // ── Striped table layout ──────────────────────────────────────────────────
    // The leveled simd Viterbi (affine Full) writes VM/VX/VY in Farrar striped layout
    // to skip a per-row de-stripe copy.  When tables_striped_ is set, rat/at index those
    // tables striped (cell_index); every row-major fill clears it.  striped_seg_ and
    // striped_w_ come straight from the kernel (ViterbiJob.seg / .width); a striped row
    // is striped_seg_*striped_w_ + 1 doubles, slot 0 being column 0, at a stride of
    // striped_rs_ (ViterbiJob.rstride: the Scores and linear H kernels pad it, dp_buffer.hpp).
    bool   tables_striped_ = false;
    bool   rowwise_full_   = false;   // see set_rowwise_full()
    // Set by adopt_interleaved(): VM/VX/VY hold inter_w_ pairs' tables interleaved per
    // cell and this aligner's pair is lane inter_lane_.  0 = not interleaved; every fill
    // of this aligner's own clears it (run_viterbi).
    bool             want_post_ = false;   // soft_guide="posterior": fill post_rows_
    std::vector<int> post_rows_;
    int    inter_w_ = 0, inter_lane_ = 0;
    size_t inter_stride_ = 0;   // the interleaved tables' row length (>= stride_ if ragged)
    // Pointers mode: DM holds predecessor codes, VM/VX/VY are NOT retained.
    bool        pointers_ = false;
    // The last Pointers fill wrote the DENSE codes (dense_codes_row_bytes, simd_levels.hpp:
    // 2-bit fields, four segments a byte -- linear one plane, affine three).  dense_mode_ is
    // the request: -1 auto (dense_gate_), 0 never, 1 always (where the kernel can).
    bool        dense_ = false;
    int         dense_mode_ = -1;
    // Hirschberg mode: no tables at all survive the fill.  The recursion recovers the
    // path directly, so hops_ IS the result — every consumer (gradient, alignment,
    // guide_j) replays it instead of walking a table.  One byte per step, so a path
    // is O(m+n) where a table would be O(m·n).
    bool        hirschberg_ = false;
    std::vector<unsigned char> hops_;   // 0=M diagonal, 1=X gap-in-b, 2=Y gap-in-a
    // hops_ came from the Grid traceback (hirschberg_ is set too: every consumer replays
    // hops_), whose guide follows Pointers' convention (guide_j_affine_hb).
    bool grid_ = false;
    int  grid_end_ = 0;              // the Grid path's end column (Glocal: row m's best)
    bool grid_pick_end_ = false;     // Glocal Grid: the end column is still to be picked
    bool grid_stop_ = false;         // Local Grid: the walk has reached its start
    bool grid_find_best_ = false;    // Local Grid: the top level's forward finds the end cell
    bool grid_empty_ = false;        // Local Grid: nothing above 0 (the empty alignment)
    int  grid_end_i_ = -1;           // Local Grid, one pass: the end row the forward found
    bool grid_base_best_ = false;    // linear Local Grid, the whole problem one block: it finds the end
    // The proving int16 Grid (narrow_viterbi_): this (narrowed, Local, affine) problem is past
    // the a-priori bound and runs in the saturating regime on lane-relative ramps; the top
    // level's best cell then says whether every value fitted (grid_prove_failed_ if not).
    bool grid_prove_ = false, grid_prove_failed_ = false;
    // Local Hirschberg only: the 0-based cell where the recovered local path STARTS.
    // hops_ is a path within the sub-rectangle A[hb_start_i_..ie) x B[hb_start_j_..je),
    // so every consumer replays it from this origin rather than (0, 0).  For Global (and
    // any non-local mode) both are 0, so the consumers are byte-for-byte unchanged there.
    int         hb_start_i_ = 0, hb_start_j_ = 0;
    // Rows per block at which the recursion stops splitting and runs the Pointers fill
    // instead.  1 would be pure Hirschberg (minimum memory, maximum re-sweeping); a
    // block of `cutoff` rows costs cutoff*n direction bytes and saves a level of
    // recursion.  512 from a fleet sweep AFTER hb_base was vectorized (sse2/avx2/avx512/
    // neon × len 500..8000): with a vectorized base case the optimum jumped from 32 to
    // ~512, because a bigger base case is now cheap and it means fewer 2x-work splits.
    // 512 sits in the sweet spot on every host — pairs <= 512 don't split, so they run
    // the exact Pointers fill at full speed (0.99-1.04x pointers, bit-exact); longer
    // pairs split and win 1.4-2.7x at high thread counts by staying out of the memory
    // wall.  A much larger cutoff (2048) re-enters that wall on long pairs.
    static constexpr int kHbCutoffDefault = 512;
    int         hb_cutoff_ = kHbCutoffDefault;
    // The Aligner's OWN default, resolved at compile time from the template case: the
    // affine+global+full specialization is the one Hirschberg implements, so it defaults
    // there; every other case keeps Pointers (which the linear/banded paths ignore
    // anyway).  A default-constructed Aligner therefore never lands on a mode that would
    // throw.  The TracebackMode::Default sentinel maps to exactly this.
    //
    // The Hirschberg case defaults FURTHER, on the scalar type: at T=float the carry is
    // the closed-form prefix max, at T=double the exact serial chain.  That split is a
    // deliberate judgment about what each precision is FOR.  float32 is the throughput
    // mode — it has already accepted ~8.4e-3 of its own rounding against a double oracle,
    // and the ramp's worst measured contribution on top of that is 4.9e-4, two orders of
    // magnitude below the error the caller has already agreed to pay, in exchange for
    // 1.5-3.9x on homologous data.  T=double is chosen BY people who want exactness, so
    // it keeps the carry that has it: there the ramp would be the largest error term in
    // the computation (~9.1e-13 against the exact mode's ~1.6e-12) rather than a rounding
    // lost in the noise.  Either default is overridable per problem.
    //
    // LOCAL affine Full at T=float defaulted to HirschbergPmax too (2026-10-05; Grid above the
    // pointer budget since 2026-11-05, below), since its
    // endpoint scans took the prefix-max carry: measured (nighthaven, AVX2, float32,
    // 1000-3000 aa, 1 / 12 threads) 1.6x / 1.5-2.3x Pointers on 30%-mutated homologues
    // and 2.8-3.6x / 3.7-5x on unrelated pairs, identical totals; pairs <= hb_cutoff run
    // AS Pointers.  Local double stays Pointers (exact Local Hirschberg loses there; pmax
    // at double is opt-in by the rule above).  Linear and banded resolve to Pointers.
    //
    // An INTEGER T resolves affine Full (both modes) to HirschbergPmax outright: integer
    // arithmetic is exact and associative, so the prefix-max carry is bit-identical to the
    // serial one there (scalar_traits.hpp) and the only difference left is its speed.
    // Affine Global Full at floating T: Grid (2026-10-26) — Pointers' result at ~1-1.5x a
    // score-only pass, against 2-3.5x for the Hirschberg modes it replaced (AGENTS.md, "Grid
    // traceback").  Where Grid does not apply, `auto` runs kGridFallbackTb instead (see
    // run_viterbi), so a tracked or scalar-backend pair keeps Hirschberg's O(m+n) memory.
    //
    // Affine Glocal and Local Full at floating T: Grid too (2026-11-05, nighthaven AVX2,
    // protein L300-10000, B in unrelated flanks of L/2; AGENTS.md "Grid for Glocal and
    // Local").  Glocal picks its end in the forward kernel, one pass: from L1000 Grid ran
    // 0.33-0.67 ns/cell against Pointers' 0.72-1.31 and pmax's 1.03-2.44, 1 and 6 threads,
    // both precisions.  Local scans for its end first, two passes: Pointers stays within
    // the pointer budget (kAutoPointerCells; 1 thread it wins 1-15 %), Grid replaces pmax
    // above it (1.45-1.7x).  Their fallback is what `auto` ran before: pmax at float,
    // Pointers at double (Glocal's tracked pairs, PosimiR's, keep Pointers).
    static constexpr TracebackMode kGridFallbackTb =
        std::is_same_v<T, float> ? TracebackMode::HirschbergPmax
        : AM == AlignMode::Global ? TracebackMode::Hirschberg
                                  : TracebackMode::Pointers;
    // Local `auto` takes the one-pass Grid inside the pointer budget too (run_tb_), every
    // type; int16 from a floor per level (local_grid_min_rows).
    static constexpr bool kLocalGridAuto = true;
    // Linear Full `auto` takes Grid past hb_cutoff (run_tb_, grid_ok_; 2026-11-10), where it
    // ran Pointers (or the H table up to 2 MiB).  Instructions per cell, sse4 (wloczykij),
    // Global, 20 % mutated homologues, own fills, hard path; Grid / Pointers / old `auto` /
    // score-only: protein L1000 int32 5.68 / 13.8 / 13.8 / 4.48, float32 5.47 / 11.3 / 11.3 /
    // 4.24; L3000 int32 4.91 / 13.6, float32 4.54 / 10.8; DNA L1000 int16 3.99 / 6.70 / 5.21
    // (H) / 2.61, L3000 2.87 / 6.55; Local int32 L1000 8.31 / 18.0; Glocal float32 5.46 /
    // 10.9 (A/A Pointers 0.98-1.02).  int64 is left out: not measured, and below 8 lanes its
    // linear Pointers fill is the scalar one (linear_kernel_pays) while the grid forward runs
    // 2 or 4 lanes without a packed 64-bit max -- traceback="grid" stays available for it.
    static constexpr bool kLinearGridAuto = !(nw_is_int<T> && sizeof(T) == 8);
    // Per level, int16 only: the rows from which linear `auto` takes Grid (beyond grid_ok_'s
    // m > hb_cutoff); INT_MAX = never.  Below ~2 MiB (L ~1000 at int16) `auto` ran the H table,
    // fast at 2 bytes a cell, and Grid only overtakes it later:
    //  * AVX2 (nighthaven, PR #49 a009f6e, wall clock against main, controls 0.97-1.02): protein
    //    L600 Global / Local / Glocal 1.27 / 1.33 / 1.19 at 1 thread, 1.25-1.32 at 6; DNA L600
    //    1.15-1.26 at 6; Local L800 1.07-1.12 (DNA and protein, 1 and 6 threads); so Global /
    //    Glocal from 800 rows.  Local from 1500: at 1000 / 1200 rows Grid ran ~20 % fewer
    //    instructions but protein L1200 Local read 1.025 / 1.024 at 6 threads (control 1.001,
    //    PR #49 e498fa2) -- more memory traffic per pair with 6 workers -- so the conservative
    //    floor, pending nighthaven's L1000-1500 re-check at 1 and 6 threads.
    //    RE-CHECKED 2027-01-01, after linear Grid's 32 x 32 base blocks: Local from 1000 rows.
    //    nighthaven AVX2, paths, +-7 % lengths, Grid / table fill, 1 | 6 threads: DNA L700
    //    1.01 | 0.99, L850 1.12 | 1.08, L1000 1.17 | 1.11, L1200 1.30 | 1.26, L1400 1.37 |
    //    1.32; protein L700 0.84 | 0.90, L850 0.96 | 0.97, L1000 1.01 | 1.03, L1200 1.10 |
    //    1.10, L1400 1.20 | 1.29.  The table fill at these rows also has launch-dependent
    //    slow states that Grid has not (DNA L1000 Local paths: ~5050 Mcell/s in most launches,
    //    4630 in one of five, 3300-3800 in one of fifteen, by 30x the memory-ordering
    //    machine clears; the fleet harness read one as a 0.71 regression).
    //  * sse2 / sse4: the same floors.  Instructions alone favour Grid from L600 (wloczykij sse4,
    //    Grid / H table: Global protein 0.84 at L800, 0.82 at L1000; Local 0.83-0.84; DNA
    //    0.74-0.82), but the H fill runs at a higher IPC there and AVX2's clock shows it.
    //    Local from 700 (2027-01-01).  Grid / what `auto` ran below the floor, paths:
    //    nighthaven forced to sse4, 1 thread: DNA L550 1.12, L700 1.25, L850 1.26, L1000 1.41,
    //    L1200 1.64; protein L550 0.92, L700 0.99, L850 0.99, L1000 1.07, L1200 1.34;
    //    wloczykij (Piledriver), 1 | 8 threads: DNA L550 1.25 | 1.23, L700 1.37 | 1.34, L850
    //    1.40 | 1.46; protein L550 1.09 | 1.03, L700 1.18 | 1.23, L850 1.20 | 1.38.
    //  * AVX-512: off until solace measures it.  NEON: off (spot, a009f6e: int16 Global L1000
    //    `auto` 1.039 protein / 1.011 DNA against main's H table).
    // Every other type: hb_cutoff (int32 / float32 / double 0.23-1.00 on nighthaven).
    static int linear_grid_min_rows(int backend) noexcept {
        if constexpr (!(nw_is_int<T> && sizeof(T) == 2)) { (void)backend; return 0; }
        else {
#if defined(__aarch64__) || defined(_M_ARM64)
            (void)backend;
            return std::numeric_limits<int>::max();
#else
            if (backend == static_cast<int>(SimdLevel::Avx512)) return std::numeric_limits<int>::max();
            if (AM != AlignMode::Local) return 800;
            return level_is_sse(backend) ? 700 : 1000;
#endif
        }
    }
    // NWGRAD_LINEAR_GRID=0: linear `auto` never takes Grid (the Pointers / H fills as before;
    // an A/B switch in one binary, for measuring).
    static bool linear_grid_env() {
        static const bool on = [] {
            const char* e = std::getenv("NWGRAD_LINEAR_GRID");
            return !(e && e[0] == '0');
        }();
        return on;
    }
    static constexpr TracebackMode kDefaultTb =
        (GM == GapModel::Affine && AB == AlignBand::Full)
            ? (nw_is_int<T> ? TracebackMode::HirschbergPmax : TracebackMode::Grid)
            : TracebackMode::Pointers;
    TracebackMode tb_ = kDefaultTb;
    bool          tb_auto_ = true;   // tb_ came from "auto" (see linear_ptr_fill)
    int    striped_seg_    = 0;
    int    striped_w_      = 1;
    size_t striped_rs_     = 0;   // a striped row's stride (>= (seg+1)*W: a kernel may pad it)

    int backend_ = kBackendAuto;  // which Viterbi backend fills the tables (default: auto)

    bool problem_set_       = false;
    bool own_buf_allocated_ = false; // own buffer shell has been allocated
    bool viterbi_done_      = false; // own_buf_ has valid viterbi data
    bool fwdbwd_done_       = false; // own_buf_ has valid fwdbwd data
    bool any_viterbi_done_  = false; // viterbi scalar results are valid (either buffer)
    bool any_fwdbwd_done_   = false; // fwdbwd scalar results are valid (either buffer)
    bool fwdbwd_is_newest_  = false; // true if forward-back ran more recently than viterbi

    // ── Scalar results (written by every compute_viterbi / compute_forward_back)
    T      viterbi_score_ = T(0);   // in T; score() promotes (exact below 2^53)
    double log_z_         = 0.0;
    int    best_i_ = 0, best_j_ = 0;

    // ── Scaled soft path state ────────────────────────────────────────────────
    SoftImpl soft_impl_ = SoftImpl::Scaled;
    bool     soft_scaled_used_ = false;
    bool     soft_f32_ = true;             // float32 T: run the scaled path in float32 first
    bool     soft_f32_used_ = false;       // the most recent run was the float32 scaled pass
    bool     soft_counts_ready_ = false;   // scnt_/sg_* hold this run's gradient
    double   soft_temp_ = 1.0;
    // exp(substitution block), and the expected counts the scaled backward pass
    // accumulated (matrix: +count; gaps: -count, i.e. already the gradient's sign).
    std::vector<double> es_, scnt_, srow_;   // (srow_: the tracked profile's row scratch)
    std::vector<int> sband_;   // per-row band ranges handed to the soft kernel
    double sg_go_a_ = 0, sg_ge_a_ = 0, sg_go_b_ = 0, sg_ge_b_ = 0;
    enum class TBTable { M, X, Y };
    mutable TBTable best_tbl_ = TBTable::M;

    // ── Own DP buffer (used by the no-arg public API) ─────────────────────────
    DpBuffer own_buf_;

    // ── Tracked state (see "Tracks"): declared last, so the untracked hot members keep
    // their places and cache lines.
    std::span<const uint16_t>  trk_, gtrk_;         // m: set per residue of A; m+1: per row
    std::vector<uint16_t>      trk_own_, gtrk_own_;  // defaults, when a span was empty
    std::vector<uint32_t>      rs_;                  // m: stacked substitution row of row i at [i-1]
    // Per DP row 0..m, precision T: gaps in A within row i (open, extend); gaps in B into
    // row i (open, extend; [0] unused); the Global column-0 border of row i ([0] unused).
    std::vector<T>             tgoa_, tgea_, tgob_, tgeb_, tbx0_;
    mutable std::vector<T>     tzero_;                  // m+1 zeros: linear's opens, for the affine kernels
    mutable std::vector<T>     trgob_, trgeb_;          // Hirschberg's reverse gaps in B (hb_reverse_rows_)
    // Tracked soft: the per-row record (soft_record_counts / _gaps), and the scaled
    // kernel's per-row weights (4 per row) and exp'd profile rows.
    std::vector<double>        srec_cnt_, srec_gap_, srw_;
    std::vector<double>        dbx0_;                   // the log path's column-0 border, double
    mutable bool               rev_ready_ = false;
    // The shared query profile's rows (TrackJob::ra/crow): each distinct stacked row once.
    mutable std::vector<uint32_t> ra_, crow_;
    mutable bool               compact_ready_ = false;  // ra_/crow_ describe this problem

    // ── Precondition checks ───────────────────────────────────────────────────
    void check_problem() const {
        if (!problem_set_)
            throw std::logic_error("nwgrad: call set_problem() first");
        // Semi-global ends other than glocal's: Full band only (a guide band's end cells and
        // borders are not wired for column n / column 0 starts).
        if constexpr (AB == AlignBand::GuideBanded && AM == AlignMode::Glocal)
            if (!sg_is_glocal_())
                throw std::invalid_argument(
                    "nwgrad: guide-banded alignment supports the semi-global ends of \"glocal\" "
                    "only; align these free ends with the full DP");
    }
    void check_viterbi() const {
        check_problem();
        if (!viterbi_done_)
            throw std::logic_error("nwgrad: call compute_viterbi() first");
    }
    void check_fwdbwd() const {
        check_problem();
        if (!fwdbwd_done_)
            throw std::logic_error("nwgrad: call compute_forward_back() first");
    }

    // The soft path (forward-backward, log Z, expected counts) is a computation in
    // exp/log space: it has no integer form.  An integer T throws here, and the
    // `if constexpr` at the two call sites keeps the double-space body from being
    // instantiated against integer tables at all.
    [[noreturn]] static void throw_soft_int_() {
        throw std::invalid_argument(
            std::string("nwgrad: the soft path (forward-backward / soft gradient) needs a "
                        "floating-point scalar type; this aligner's is ") + nw_type_name<T>());
    }

    // ── Integer T: parameter checks and the overflow bound (see scalar_traits.hpp) ──
    //
    // Every parameter must be an integer within ±nw_int_cap (the user quantizes; a
    // silent truncation of 0.5 to 0 would be the alternative), and the problem's a-priori
    // bound (m+n+2) * step_max_ must not exceed the cap, step_max_ being the largest
    // magnitude any one move can add: max |s| over the block, |go| + |ge| per side.
    NwIntBound<T> ib_;
    bool sat_ = false;   // nw_sat T: this problem runs the saturating regime (past the quarter rule)
    mutable std::vector<T> int_gaps_scratch_;   // nw_int_prepare's gaps, when run here
    // The most the diagonal moves of any path of this problem can gain, by residue: a
    // path's diagonals take distinct residues of A and distinct columns of B, so they gain
    // at most min(sum_i rmax(a_i), sum_j cmax(b_j)), rmax / cmax the largest non-negative
    // score of a letter's row / column of the block (over every set).  B's sum is charged
    // the striped kernels' padding columns at the largest score, as the plain product is
    // (they score 0, nw_pad: a margin, not a need).  BLOSUM62: ~5.6 a residue against
    // smax_pos = 11.  O(K nalpha^2 + m + n), run only where the product refused.
    [[gnu::noinline, gnu::cold]] long long int_diag_gain_() const noexcept {
        const std::size_t na = static_cast<std::size_t>(nalpha_);
        const std::size_t K = (tr_ && params_) ? static_cast<std::size_t>(params_->num_sets()) : 1;
        long long rmax[256], cmax[256];
        for (std::size_t c = 0; c < na && c < 256; ++c) rmax[c] = cmax[c] = 0;
        long long top = 0;
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t c = 0; c < na; ++c)
                for (std::size_t d = 0; d < na; ++d) {
                    const long long v = static_cast<long long>(blkT_[(k * na + c) * na + d]);
                    if (v > rmax[c]) rmax[c] = v;
                    if (v > cmax[d]) cmax[d] = v;
                    if (v > top) top = v;
                }
        long long ga = 0, gb = static_cast<long long>(nw_int_pad_cols) * top;
        for (int i = 0; i < m_; ++i) ga += rmax[a_idx_[static_cast<std::size_t>(i)]];
        for (int j = 0; j < n_; ++j) gb += cmax[b_idx_[static_cast<std::size_t>(j)]];
        return std::min(ga, gb);
    }
    // nw_int_bound_check for this problem in N's lanes; a refusal for the height of the
    // values (-2, -4) is asked again with the per-residue gain.
    template <class N, bool Banded>
    int int_bound_why_(const NwIntBound<N>& nb) const noexcept {
        int why = nw_int_bound_check<N, AM == AlignMode::Local, Banded>(nb, m_, n_);
        if constexpr (nw_sat<N>) {
            if (why == -2 || why == -4)
                why = nw_int_bound_check<N, AM == AlignMode::Local, Banded>(nb, m_, n_, int_diag_gain_());
        }
        return why;
    }
    // The proving int16 Grid: may this int32 / int64 problem, refused by N's a-priori bound,
    // run its Grid traceback in N's saturating lanes and prove the result afterwards?
    // Every gap parameter >= 0, where this type itself runs Grid (one pass), at the levels
    // whose int16 Grid is the fast one (16 and 8 lanes; at 32 lanes it is not: see
    // narrow_viterbi_).
    //   Local (affine and linear): nothing clamps at the bottom (M >= 0; X, Y >= -(go + ge))
    // and the best cell bounds every value, so the proof is the best cell's distance from
    // the top (grid_solve); here only room for scores is asked (head <= 16000).
    //   Global / Glocal: values fall with the length, so the bottom clamps, and the proof is
    // another.  S a stored value, V the true one, F = lowest(), g(c) the most any path ending
    // at c can gain (at most the per-residue sum over the residues before c), G that sum over
    // the whole problem (int_diag_gain_):
    //   (1) every true value is <= g(c) <= G (borders are <= 0, only diagonals gain), so with
    //       G + head <= max() no sum of a value and a ramp clamps at the top;
    //   (2) saturating operations are monotone, so S >= V, and by induction over the moves
    //       S(c) <= max(V(c), F + g(c)): a bottom clamp leaves F, and what descends from it
    //       gains at most the diagonals' gains;
    //   (3) a cell c on an optimal path has V(c) >= score - rem(c), rem the most a path from
    //       c to the end can gain, and g(c) + rem(c) <= G (disjoint residues).  So with
    //       score > F + G: V(c) > F + g(c), hence S(c) = V(c), and any candidate of c that
    //       comes from a clamped value is <= F + g(c) < V(c) and loses strictly.
    // So every comparison the walk's codes come from is the wide fill's on the optimal path,
    // at every level of the recursion (each kernel's inputs, the saved lines, satisfy (2)),
    // and Glocal's end column is the wide fill's (row m's exact cells compare truly, the
    // others are below the score).  Eligibility: the borders fit the type and G + head <=
    // max(); afterwards narrow_viterbi_ asks score > F + G (G is returned).
    template <class N>
    bool grid_prove_ok_([[maybe_unused]] const NwIntBound<N>& nb, [[maybe_unused]] int backend, [[maybe_unused]] int cls,
                        long long& G) const noexcept {
        G = 0;
        if constexpr (nw_sat<N> && !std::is_floating_point_v<T> && AB == AlignBand::Full) {
#if defined(__aarch64__) || defined(_M_ARM64)
            return false;
#else
            if (cls != 0 || !grid_prove_on() || backend == static_cast<int>(SimdLevel::Avx512)) return false;
            if (nb.gain != N(0) || nb.goneg != N(0)) return false;          // a gap that gains
            if (!(tb_auto_ ? run_tb_() == TracebackMode::Grid : tb_ == TracebackMode::Grid)) return false;
            const LevelKernels& K = level_kernels(backend);
            if (!grid_ok_(K) || !grid_splits_(m_, n_)) return false;
            // the ramp's headroom (grid_solve's `head`, with 8 lanes at least)
            const long long gea = static_cast<long long>(nb.gea_pos), geb = static_cast<long long>(nb.geb_pos);
            const long long goa = static_cast<long long>(nb.goa_pos), gob = static_cast<long long>(nb.gob_pos);
            const long long head = (static_cast<long long>(n_) / 8 + 200) * gea + goa + gea + 1;
            if constexpr (AM == AlignMode::Local) {
                return head <= 16000 && gob + geb <= 16000;   // half the range left to scores
            } else {
                const long long top = static_cast<long long>(std::numeric_limits<N>::max());
                if ((static_cast<long long>(n_) + 1) * gea + goa > top || (static_cast<long long>(m_) + 1) * geb + gob > top) return false;
                if (head > 16000) return false;
                G = int_diag_gain_();
                return G + head <= top;
            }
#endif
        } else {
            return false;
        }
    }
    void int_bound_check_() {
        const int why = int_bound_why_<T, AB == AlignBand::GuideBanded>(ib_);
        sat_ = why == 1;
        if (why >= 0) return;
        if constexpr (nw_sat<T>)
            if (grid_prove_) { sat_ = true; return; }   // proved after the fill (grid_solve)
        const char* what = why == -1 ? "((m + n + 2 + 64 padding columns) * step exceeds the type's quarter range)"
                         : why == -2 ? "(the values a path can collect exceed the type's top)"
                         : why == -3 ? "(the values a path can lose exceed the type's bottom)"
                         : "(the range of values is too wide for the sentinel to stay below them)";
        throw std::overflow_error(
            "nwgrad: a " + std::to_string(m_) + " x " + std::to_string(n_) + " problem with a largest "
            "step of " + std::to_string(static_cast<long long>(ib_.step_max)) + " could overflow the " +
            nw_type_name<T>() + " scalar type " + what + "; use a wider type");
    }

    // Throw if own buffer shell has never been allocated.
    void check_own_buf_allocated() const {
        if (!own_buf_allocated_)
            throw std::logic_error(
                "nwgrad: own DP buffer not allocated; call alloc_buf() before compute_viterbi() / compute_forward_back()");
    }

    // Throw if external viterbi buffer has never been allocated (size is 0).
    // After initial allocation, buffers may grow implicitly as needed.
    void check_external_viterbi_ptruf(const DpBuffer& buf) const {
        bool allocated;
        if constexpr (GM == GapModel::Linear)
            allocated = (buf.H.size() > 0);
        else
            allocated = (buf.VM.size() > 0);
        if (!allocated) {
            std::string gap_model_str = (GM == GapModel::Linear) ? "linear" : "affine";
            throw std::logic_error(
                "nwgrad: external viterbi DP buffer not allocated; provide a pre-allocated buffer or allocate with buf.H.resize(sz) before compute_viterbi(buf)");
        }
    }

    // Throw if external forward-backward buffer has never been allocated (size is 0).
    // After initial allocation, buffers may grow implicitly as needed.
    void check_external_fwdbwd_buf(const DpBuffer& buf) const {
        bool allocated;
        if constexpr (GM == GapModel::Linear)
            allocated = (buf.F.size() > 0);
        else
            allocated = (buf.FM.size() > 0);
        if (!allocated) {
            std::string gap_model_str = (GM == GapModel::Linear) ? "linear" : "affine";
            throw std::logic_error(
                "nwgrad: external forward-backward DP buffer not allocated; provide a pre-allocated buffer or allocate with buf.F.resize(sz) before compute_forward_back(buf)");
        }
    }

    // Whether this run actually selects rowwise score tables. The preference
    // alone is insufficient: splitting Hirschberg and scalar kernels ignore it. Share the predicate with dispatch so those paths keep their
    // smaller memory bounds even when rowwise was requested.
    // The traceback this run takes: `auto` resolved to Grid where Grid does not apply runs
    // kGridFallbackTb.  Shared by run_viterbi and the buffer sizing (uses_rowwise_full),
    // which runs first and must see the same mode.
    // Local: see kLocalGridAuto below; otherwise a pair within the pointer budget runs
    // Pointers (Grid's result, faster there than the two-pass Grid).
    TracebackMode run_tb_() const {
        // Semi-global ends other than glocal's: Grid and the Hirschberg modes are wired for
        // glocal's end (row m) and start (row 0) only, so these run Pointers -- the exact
        // path, O(m*n) direction bytes.  Requested explicitly or by `auto` alike, as Grid
        // already falls back where it does not apply.
        // Nor do they take the `auto` upgrades below (linear auto Pointers -> Grid: the Grid
        // fill has glocal's borders; m > hb_cutoff ran it with these ends before).
        if constexpr (AM == AlignMode::Glocal)
            if (!sg_is_glocal_())
                return (tb_ == TracebackMode::Grid || is_hirschberg(tb_)) ? TracebackMode::Pointers : tb_;
        // Local affine `auto` where the ONE-PASS Grid applies (every gap parameter >= 0, so
        // the top-level forward finds the end cell itself; untracked, a simd level, m >
        // hb_cutoff: grid_ok_): Grid at every size, the pointer budget no longer consulted.
        // The budget kept Pointers because the two-pass Grid (end scan + grid) lost to it
        // (1.25x, nighthaven); one pass wins inside it: nighthaven AVX2 grid / pointers,
        // float32 L1000 0.65, L3000 0.51 (6 threads 0.66 / 0.47), int32 0.57 / 0.42 (0.60 /
        // 0.41), int64 0.51 / 0.41, memory lower; skynet sse4 see AGENTS.md ("Grid at integer
        // T").  The floor is hb_cutoff (grid_ok_: m > hb_cutoff, Pointers below), as for
        // Global.  int16 from a floor per level (local_grid_min_rows).
        if constexpr (GM == GapModel::Affine && AB == AlignBand::Full && AM == AlignMode::Local &&
                      kLocalGridAuto)
            if (tb_auto_ && (tb_ == TracebackMode::Grid || tb_ == TracebackMode::HirschbergPmax) &&
                static_cast<T>(params_->gap_extend_a) >= T(0) && static_cast<T>(params_->gap_extend_b) >= T(0)) {
                const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
                if (be != kBackendScalar && m_ >= local_grid_min_rows(be) && grid_ok_(level_kernels(be)))
                    return TracebackMode::Grid;
            }
        // Linear `auto` (Pointers, kDefaultTb) takes Grid where it applies (grid_ok_: untracked,
        // a simd level, m > hb_cutoff; Local with both extends >= 0) and kLinearGridAuto
        // allows it -- the same result; see kLinearGridAuto for the measurements.
        if constexpr (GM == GapModel::Linear && AB == AlignBand::Full && kLinearGridAuto)
            if (tb_auto_ && tb_ == TracebackMode::Pointers && linear_grid_env()) {
                const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
                if (be != kBackendScalar && m_ >= linear_grid_min_rows(be) && grid_ok_(level_kernels(be)))
                    return TracebackMode::Grid;
            }
        if constexpr (GM == GapModel::Affine && AB == AlignBand::Full && std::is_floating_point_v<T>)
            if (tb_ == TracebackMode::Grid && tb_auto_) {
                if constexpr (AM == AlignMode::Local)
                    if ((static_cast<std::size_t>(m_) + 1) * (static_cast<std::size_t>(n_) + 1) <= kAutoPointerCells)
                        return TracebackMode::Pointers;
                const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
                if (be == kBackendScalar || !grid_ok_(level_kernels(be))) return kGridFallbackTb;
            }
        // Integer T: `auto` resolves affine Full to hirschberg_pmax (kDefaultTb); a pair that
        // SPLITS (hb_splits: past hb_cutoff, and past the pointer budget where the type has
        // one -- Local and Global int64 2^25) runs Grid where it applies (2026-11-05): the
        // same score (pmax is exact for integers), Pointers' path and ties, 1.5-2.4x faster
        // than Pointers and 2.1-5.5x than pmax (skynet sse4, AGENTS.md "Grid traceback").
        // Within the budget Pointers stays; a tracked pair or the scalar backend keeps pmax.
        // The batch planners ask hb_splits of pmax, true either way, so such pairs run their
        // own fill in both cases.  int16 Global / Glocal take Grid from int16_grid_min_rows
        // (below): hb_cutoff except on AVX-512.  int16 Local takes Grid (above the budget,
        // where pmax's two endpoint scans are the cost).
        if constexpr (GM == GapModel::Affine && AB == AlignBand::Full && nw_is_int<T>)
            if (tb_auto_ && tb_ == TracebackMode::HirschbergPmax &&
                hb_splits(tb_, kAutoPointerCells, hb_cutoff_, m_, n_)) {
                const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
                if (be != kBackendScalar && m_ >= int16_grid_min_rows(be) && grid_ok_(level_kernels(be)))
                    return TracebackMode::Grid;
                // AVX-512 int16 Global under that floor: Pointers, not pmax (int16_ptr_below_grid).
                if (be != kBackendScalar && int16_ptr_below_grid(be)) return TracebackMode::Pointers;
            }
        return tb_;
    }

    bool uses_rowwise_full() const {
        if constexpr (GM == GapModel::Affine && AB == AlignBand::Full) {
            const TracebackMode tb = run_tb_();
            if (!sg_is_glocal_()) return false;   // the row-wise kernel has glocal's borders only
            if (!rowwise_full_ || hb_splits(tb, tb_auto_ ? kAutoPointerCells : 0, hb_cutoff_, m_, n_) ||
                (tb == TracebackMode::Grid && m_ > hb_cutoff_)) return false;
            const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
            return backend >= 0 && level_kernels(backend).template of<T>().banded_row_local;
        }
        return false;
    }

    // Grow external buffer to fit current problem (thread-owned path).
    // Linear Full: whether the fill keeps direction bytes (viterbi_linear_ptr) rather than
    // H.  Explicit "pointers" (and Hirschberg's short pairs) always do.  Under "auto" —
    // which resolves to pointers for linear — only a pair whose H table exceeds 2 MiB
    // does: the pointer fill is ~1.35x slower per thread, but past L2 the H table's
    // traffic dominates.  Measured (nighthaven, AVX2, double, Global, 12 threads): H
    // wins 1.6x up to L=350 (1 MB), ties at L=500 (2 MB), loses 2.4x at 700 and 3.5x
    // at 1000.  Same path either way, so this is a speed choice only.
    static constexpr size_t kLinearHTableBytes = size_t(2) << 20;
    // AVX-512, int16 Local: 1 MiB (L ~720).  solace (Tiger Lake, 1.25 MiB L2), branch
    // narrow-paths 7939230 whose linear fill is main's, Pointers / auto (H) time, DNA and
    // protein, 1 / 8 threads: L500 (0.5 MB of H) 1.03-1.19, H wins; L700 (0.99 MB) 0.98 /
    // 0.88; L1000 (2 MB) 0.60-0.72; from L1200 auto already runs Pointers (0.98-1.02).  A
    // 768 KiB cap sent L700 to Pointers and lost there (PR #55 phase 3: DNA L700 1T 1.074-
    // 1.080, instructions 1.085), so L700 stays on H; L800 (1.28 MB) and up take Pointers.
    // AVX2 on the same host keeps H to L1000 (Pointers / H 1.00-1.07), NEON too (spot:
    // main's auto 11-15 % ahead up to L1000), so they keep 2 MiB.
    // AVX-512, int16 Global: 864 KiB (L ~665).  solace (PR #49 053ebc0, whose linear fill is
    // main's, 1 thread), Pointers / main's auto (H) time, DNA / protein: L600 (0.72 MB of H)
    // 1.07-1.13, H wins; L700 (0.99 MB) 0.905-0.933 (H itself 0.975-1.01 of main); L800
    // (1.28 MB) 0.60 / 0.61; L1000 0.54 / 0.45; L1500 already Pointers.  Glocal: 2 MiB.
    static constexpr size_t kLinearHTableBytes512 =
        !std::is_same_v<T, int16_t> ? kLinearHTableBytes
        : AM == AlignMode::Local    ? size_t(1) << 20
        : AM == AlignMode::Global   ? size_t(864) << 10
                                    : kLinearHTableBytes;
    // Whether an `auto` pair's H table is past its level's cap.  The level is looked up only
    // for a table between the AVX-512 cap and the common one (int16 Local / Global past
    // 864 KiB-1 MiB); every other pair -- the short ones above all -- pays one compare, as on
    // main (PR #55 phase 3: resolving the level for every pair cost short linear int16 paths
    // +0.7-0.9 % instructions).
    // The AVX-512 test lives out of line (noinline, cold): inlined, it made gcc outline
    // compute_viterbi and the traceback's subT() in the int16 linear instantiations, +0.3-0.8 %
    // instructions on short paths (sse4 counts).
    [[gnu::noinline, gnu::cold]] bool linear_h_table_avx512_() const noexcept {
#if !(defined(__aarch64__) || defined(_M_ARM64))
        const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        return be == static_cast<int>(SimdLevel::Avx512);
#else
        return false;
#endif
    }
    bool linear_h_table_exceeds(size_t bytes) const noexcept {
        if (bytes > kLinearHTableBytes) return true;
        if constexpr (kLinearHTableBytes512 < kLinearHTableBytes)
            if (bytes > kLinearHTableBytes512) [[unlikely]] return linear_h_table_avx512_();
        return false;
    }
    bool linear_ptr_fill() const noexcept {
        if constexpr (GM != GapModel::Linear || AB != AlignBand::Full) return false;
        else {
            if (is_hirschberg(tb_) || tb_ == TracebackMode::Grid) return true;
            if (tb_ != TracebackMode::Pointers) return false;
            return !tb_auto_ || linear_h_table_exceeds(sz_ * sizeof(T));
        }
    }

    // int16 `auto`, affine Full, a pair that does not split and would run the Pointers fill:
    // the Scores fill instead (the striped score tables, read by the same walk -- the same
    // score, path, ties and gradient: test_auto_scores.py), on AVX2, AVX-512, SSE4 and NEON.  The int16 Pointers kernel is the slow one of the two at every length measured
    // (2026-12-16, own fills, path and hard gradient alike, pairs of +-10 % lengths, Scores /
    // Pointers speed): nighthaven AVX2 protein Global 1.3-1.8x at L60-L400 (1 thread: L80
    // 1.39, L130 1.61, L200 1.81, L300 1.55, L400 1.29; 6 threads: L100 1.49, L200 1.77, L400
    // 1.34), Local 1.2-1.6x, DNA 1.3-1.9x; wloczykij sse4 (Piledriver) protein 1.38-1.49 at
    // L160-L400, 1.40 at L100, DNA 1.3-1.45.  (spot, M1 NEON, 1 and 8 threads, traceback=
    // "scores" against `auto`: 1.26-1.6; the build with it on, gatesad, 2026-12-17: protein L300
    // paths 1.33-1.50x of 0.8.0 at 1 and 8 threads, L100 and the controls 1.00.)  Six bytes a cell where the codes took one, so
    // only up to hb_cutoff rows and 2^18 cells (the range measured ends at L400).  Not for a
    // tracked pair, the row-wise fill, the other semi-global ends (unmeasured).  The
    // narrowed run of an int32 / int64 pair takes it too since 2026-12-24 (narrow_viterbi_
    // walks the int16 tables into a held path; auto_scores_ok_ = 0 under narrow_scores=0,
    // the codes adopted as before).  AVX-512 (solace, 2026-12-17, protein L100-L300 and DNA L100,
    // 1 and 8 threads): 1.01-1.28x, never below.  SSE2: unmeasured, Pointers stays.
    bool auto_scores_ok_ = true;
    static constexpr std::size_t kAutoScoresCells = std::size_t(1) << 18;
    bool auto_scores_() const noexcept {
        if constexpr (std::is_same_v<T, std::int16_t> && GM == GapModel::Affine && AB == AlignBand::Full) {
            if (!tb_auto_ || !auto_scores_ok_ || tr_ || rowwise_full_ || m_ > hb_cutoff_) return false;
            if constexpr (AM == AlignMode::Glocal) if (!sg_is_glocal_()) return false;
            if ((static_cast<std::size_t>(m_) + 1) * (static_cast<std::size_t>(n_) + 1) > kAutoScoresCells) return false;
            const TracebackMode rt = run_tb_();
            if (!(is_hirschberg(rt) || rt == TracebackMode::Pointers)) return false;
            if (hb_splits(rt, kAutoPointerCells, hb_cutoff_, m_, n_)) return false;
            const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
#if defined(__aarch64__) || defined(_M_ARM64)
            return be != kBackendScalar;
#else
            return be == static_cast<int>(SimdLevel::Avx2) || be == static_cast<int>(SimdLevel::Sse4) ||
                   be == static_cast<int>(SimdLevel::Avx512);
#endif
        } else {
            return false;
        }
    }

    void ensure_viterbi_ptruf(DpBuffer& buf) const {
        if constexpr (GM == GapModel::Linear) {
            // The pointer / Hirschberg / Grid fills keep no H (they allocate their own).
            if (linear_ptr_fill() || run_tb_() == TracebackMode::Grid) return;
            if (buf.H.size() < sz_) buf.H.resize(sz_);
        } else {
            // Pointers mode never touches VM/VX/VY — it keeps two rolling rows and byte
            // codes — so allocating them here would hand back the entire footprint
            // saving before the kernel ever runs.  Measured: skipping this is the
            // difference between B costing MORE memory than A and costing ~4x less.
            // Hirschberg allocates even less: its scratch is O(n) rows sized on demand
            // inside the recursion, and the whole point is that no O(m*n) table exists.
            if constexpr (AB == AlignBand::Full)
                if ((tb_ == TracebackMode::Pointers || is_hirschberg(tb_) || tb_ == TracebackMode::Grid) &&
                    !uses_rowwise_full() && !auto_scores_()) return;
            for (auto* v : {&buf.VM, &buf.VX, &buf.VY}) if (v->size() < sz_) v->resize(sz_);
        }
    }

    void ensure_fwdbwd_buf(DpBuffer& buf) const {
        if constexpr (GM == GapModel::Linear) {
            // F and B checked separately: the scaled path grows F alone.
            if (buf.F.size() < sz_) buf.F.resize(sz_);
            if (buf.B.size() < sz_) buf.B.resize(sz_);
        } else {
            if (buf.FM.size() < sz_ || buf.BM.size() < sz_) {
                buf.FM.resize(sz_); buf.FX.resize(sz_); buf.FY.resize(sz_);
                buf.BM.resize(sz_); buf.BX.resize(sz_); buf.BY.resize(sz_);
            }
        }
    }

    // ── Cell accessors ────────────────────────────────────────────────────────
    // Every table access in the DP, the tracebacks and the gradient goes through these,
    // so switching VM/VX/VY between row-major and striped is a change to cell_index alone.
    // Striped layout MUST match the kernel in kernels_impl.inl: row size striped_seg_*
    // striped_w_ + 1, slot 0 = column 0, column j (1..n) at 1 + ((j-1)%seg)*W + (j-1)/seg.
    __attribute__((always_inline)) size_t cell_index(int i, int j) const noexcept {
        if (inter_w_) {
            // Inter-pair fill (adopt_interleaved): W pairs' tables interleaved per cell.
            return (static_cast<size_t>(i) * inter_stride_ + static_cast<size_t>(j)) *
                   static_cast<size_t>(inter_w_) + static_cast<size_t>(inter_lane_);
        }
        if (tables_striped_) {
            // rowsz = (seg+1)*W: slot 0 is column 0, slots [W, W+seg*W) are the striped
            // columns 1..n (started at W so every W-wide access lands on an aligned
            // address, given the 64-byte-aligned allocator), slots 1..W-1 pad.  Column j
            // is at W + ((j-1)%seg)*W + (j-1)/seg.  Must match kernels_impl.inl exactly.
            const size_t W = static_cast<size_t>(striped_w_);
            const size_t rowsz = striped_rs_;   // (seg+1)*W, or a kernel's padded stride
            if (j == 0) return static_cast<size_t>(i) * rowsz;
            const int jj = j - 1;
            return static_cast<size_t>(i) * rowsz + W +
                   static_cast<size_t>(jj % striped_seg_) * W +
                   static_cast<size_t>(jj / striped_seg_);
        }
        return static_cast<size_t>(i) * stride_ + static_cast<size_t>(j);
    }
    // Element-generic so they serve both the T-typed Viterbi tables (VM/VX/VY/H) and the
    // always-double soft tables (F/B/FM..BY) from one definition; the layout switch in
    // cell_index() is identical for either element type.
    template <class V> typename V::value_type& at(V& t, int i, int j) const {
        return t[cell_index(i, j)];
    }
    template <class V> typename V::value_type rat(const V& t, int i, int j) const {
        return t[cell_index(i, j)];
    }
    // The semi-global code's table reads (the runtime-ends instantiations, SGR, and the end
    // searches): the same access through its own functions, so at() / rat() keep main's
    // callers and gcc's inlining of them stays main's.  With the sg callers on rat itself,
    // gcc stopped inlining rat into the Global / Local walks (sse4 instructions, miRNA
    // float32 linear Global hard +2.6-2.9 %, int32 linear Local path +2.8-3.3 %: rat called
    // out of line, 2816 call sites against main's 2041).  rat_<false> / at_<false> are
    // always_inline (resolved before the IPA inliner): the callgraph main has.
    template <class V> typename V::value_type& at_sg_(V& t, int i, int j) const {
        return t[cell_index(i, j)];
    }
    template <class V> typename V::value_type rat_sg_(const V& t, int i, int j) const {
        return t[cell_index(i, j)];
    }
    template <bool SGR, class V> [[gnu::always_inline]] typename V::value_type& at_(V& t, int i, int j) const {
        if constexpr (SGR) return at_sg_(t, i, j); else return at(t, i, j);
    }
    template <bool SGR, class V> [[gnu::always_inline]] typename V::value_type rat_(const V& t, int i, int j) const {
        if constexpr (SGR) return rat_sg_(t, i, j); else return rat(t, i, j);
    }
    // The forward-backward tables (F/B, FM..BY) are ALWAYS row-major, whatever layout
    // the Viterbi fill left VM/VX/VY or DM/DX/DY in.  They get their own accessors so
    // the soft path never has to touch tables_striped_ / pointers_: those describe the
    // retained Viterbi state, which a traceback after compute_forward_back() still
    // reads (SeqPair's soft mode runs Viterbi, then forward-backward, then aligned()).
    // Clearing them here once made Pointers walk unallocated score tables and a
    // striped Scores walk read its tables row-major.
    double& sat(DVec& t, int i, int j) const noexcept {
        return t[static_cast<size_t>(i) * stride_ + static_cast<size_t>(j)];
    }
    double srat(const DVec& t, int i, int j) const noexcept {
        return t[static_cast<size_t>(i) * stride_ + static_cast<size_t>(j)];
    }

    // ── Substitution lookup (the DP hot path) ─────────────────────────────────
    // Offset of the (a[i-1], b[j-1]) cell in an n_alpha × n_alpha block.  DP
    // coordinates are 1-based, so i-1 / j-1 index the sequences.
    // The untracked offset, for the untracked fills' hot loops (no branch on tr_ there).
    size_t sub_off_u(int i, int j) const noexcept {
        return static_cast<size_t>(a_idx_[static_cast<size_t>(i) - 1]) *
                   static_cast<size_t>(nalpha_) +
               static_cast<size_t>(b_idx_[static_cast<size_t>(j) - 1]);
    }
    T subTu(int i, int j) const noexcept { return blkT_[sub_off_u(i, j)]; }
    // Tracked: the row is row i's stacked row (its set's block, then a[i-1]), which is
    // also the gradient's index, since a K-set gradient's matrix is the same stack.
    size_t sub_off(int i, int j) const noexcept {
        const size_t r = tr_ ? static_cast<size_t>(rs_[static_cast<size_t>(i) - 1])
                             : static_cast<size_t>(a_idx_[static_cast<size_t>(i) - 1]);
        return r * static_cast<size_t>(nalpha_) +
               static_cast<size_t>(b_idx_[static_cast<size_t>(j) - 1]);
    }

    // Substitution score for a[i-1] against b[j-1] (double master; used by the soft path).
    double sub(int i, int j) const noexcept { return blk_[sub_off(i, j)]; }

    // Substitution score in the Viterbi precision T (reads the T-converted block).  The
    // Viterbi fill and its tracebacks use this so the traceback float-equality
    // re-derivation happens in the SAME precision the forward pass rounded in — which is
    // load-bearing for bit-exactness when T=float.  For T=double it equals sub().
    T subT(int i, int j) const noexcept { return blkT_[sub_off(i, j)]; }
    // DP row i's substitution row (subT(i, j) == sub_row_(i)[b[j-1]]), for hoisting the
    // row lookup out of a column loop.
    const T* sub_row_(int i) const noexcept {
        const size_t r = tr_ ? static_cast<size_t>(rs_[static_cast<size_t>(i) - 1])
                             : static_cast<size_t>(a_idx_[static_cast<size_t>(i) - 1]);
        return blkT_ + r * static_cast<size_t>(nalpha_);
    }

    // The characters behind those indices — used only to render alignments.
    char sym_a(int i) const noexcept {
        return params_->matrix.alphabet().symbol_at(
            static_cast<int>(a_idx_[static_cast<size_t>(i) - 1]));
    }
    char sym_b(int j) const noexcept {
        return params_->matrix.alphabet().symbol_at(
            static_cast<int>(b_idx_[static_cast<size_t>(j) - 1]));
    }

    // The gradient's matrix block, checked to be over the same alphabet as the
    // params.  Checked once per grad call, not once per cell.
    double* grad_block(AlignParams& grad) const {
        if (&grad.matrix.alphabet() != &params_->matrix.alphabet())
            throw std::invalid_argument(
                "nwgrad: gradient alphabet \"" + grad.matrix.alphabet().symbols() +
                "\" does not match params alphabet \"" +
                params_->matrix.alphabet().symbols() + "\"");
        if (grad.num_sets() != params_->num_sets())
            throw std::invalid_argument(
                "nwgrad: gradient has " + std::to_string(grad.num_sets()) +
                " parameter sets, params have " + std::to_string(params_->num_sets()));
        return grad.matrix.data();
    }
    // The gradient's gap field f of the set row i charges: a gap in A (f = kOpenA /
    // kExtendA) its gap-track set, a gap in B (kOpenB / kExtendB) its track set.
    double& grad_gap(AlignParams& grad, int i, int f) const noexcept {
        if (!tr_) return grad.gap_ref(0, f);
        return grad.gap_ref((f == AlignParams::kOpenA || f == AlignParams::kExtendA) ? gset(i) : tset(i), f);
    }

    // ── Band helpers ──────────────────────────────────────────────────────────
    void validate_guide(const std::vector<int>& gj) const {
        if (gj.size() != static_cast<size_t>(m_) + 1)
            throw std::invalid_argument(
                "nwgrad: guide_j has " + std::to_string(gj.size()) +
                " entries, but sequence A of length " + std::to_string(m_) +
                " needs " + std::to_string(m_ + 1) +
                " (do the aligned strings spell the input sequences?)");
        for (size_t i = 0; i < gj.size(); ++i) {
            if (gj[i] < 0 || gj[i] > n_)
                throw std::invalid_argument(
                    "nwgrad: guide_j[" + std::to_string(i) + "] = " +
                    std::to_string(gj[i]) + " is outside [0, " +
                    std::to_string(n_) + "] for sequence B of length " +
                    std::to_string(n_));
            if (i > 0 && gj[i] < gj[i - 1])
                throw std::invalid_argument(
                    "nwgrad: guide_j decreases at row " + std::to_string(i) +
                    " (" + std::to_string(gj[i - 1]) + " -> " +
                    std::to_string(gj[i]) + ")");
        }
    }

    int jlo(int i) const noexcept {
        if constexpr (AB == AlignBand::Full) return 1;
        else                                  return std::max(1, guide_j_[i] - band_);
    }
    // Global: the last row's band always reaches n.  Every global path ends at (m, n),
    // but a guide may stop short of it — trailing gaps in A consume B residues without
    // appending an entry (guide_j_from_aligned) — and a band that misses (m, n) left the
    // score and the traceback's start reading a cell no fill had written: 0.0 instead of
    // 10.0 for the optimal path itself (band 0, "ACGTACGTAC-------" vs a 17-mer).
    int jhi(int i) const noexcept {
        if constexpr (AB == AlignBand::Full) return n_;
        else {
            if constexpr (AM == AlignMode::Global) if (i == m_) return n_;
            int hi = guide_j_[i] + band_;
            if (i < m_) hi = std::max(hi, guide_j_[i + 1] - 1 + band_);
            return std::min(n_, hi);
        }
    }
    int jlo0(int i) const noexcept {
        if constexpr (AB == AlignBand::Full) return 0;
        else                                  return std::max(0, guide_j_[i] - band_);
    }
    int jhi0(int i) const noexcept {
        if constexpr (AB == AlignBand::Full) return n_;
        else {
            if constexpr (AM == AlignMode::Global) if (i == m_) return n_;   // see jhi
            int hi = guide_j_[i] + band_;
            if (i < m_) hi = std::max(hi, guide_j_[i + 1] - 1 + band_);
            return std::min(n_, hi);
        }
    }

    int border_rows() const noexcept {
        if constexpr (AB == AlignBand::Full) return m_;
        else {
            int bi = 0;
            while (bi < m_ && guide_j_[bi + 1] <= band_) ++bi;
            return bi;
        }
    }
    int border_cols() const noexcept {
        if constexpr (AB == AlignBand::Full) return n_;
        else                                  return jhi(0);
    }

    // Inclusive column window [lo, hi] that must be initialised for row i in
    // GuideBanded mode.  It is the union of row i's band with its neighbours'
    // bands, widened by one column on each side.  The neighbour union covers the
    // cells row i±1 read from / write into row i (the recurrence reads row i-1,
    // the backward pass writes into row i-1); the one-column margin covers the
    // NEG_INF guard cell just left of each band edge, so every band-edge read
    // lands on an initialised cell rather than stale data from a previous problem.
    void band_row_span(int i, int& lo, int& hi) const noexcept {
        lo = jlo0(i); hi = jhi0(i);
        if (i > 0)  { lo = std::min(lo, jlo0(i - 1)); hi = std::max(hi, jhi0(i - 1)); }
        if (i < m_) { lo = std::min(lo, jlo0(i + 1)); hi = std::max(hi, jhi0(i + 1)); }
        lo = std::max(0,  lo - 1);
        hi = std::min(n_, hi + 1);
    }

    // GuideBanded: NEG_INF-fill only the band region (O(m·band)).  Full: no-op —
    // the linear forward tables need no pre-fill (every in-band cell is written).
    template <class V> void banded_fill(V& vec) const {
        if constexpr (AB == AlignBand::GuideBanded) {
            for (int i = 0; i <= m_; ++i) {
                int lo, hi; band_row_span(i, lo, hi);
                auto* row = vec.data() + static_cast<size_t>(i) * stride_;
                using E = typename V::value_type;   // the problem's sentinel for its own T
                std::fill(row + lo, row + hi + 1, std::is_same_v<E, T> ? static_cast<E>(NINF()) : nw_ninf<E>);
            }
        }
    }

    // Fill `vec` with `value`.  Full: the whole (m+1)×(n+1) table.  GuideBanded:
    // only the band region (O(m·band)).  Element-generic: `value` is the table's own
    // element type (NINF() for the T tables, NEG_INF for the double soft tables).
    template <class V> void band_fill(V& vec, typename V::value_type value) const {
        if constexpr (AB == AlignBand::Full) {
            std::fill(vec.begin(), vec.begin() + static_cast<ptrdiff_t>(sz_), value);
        } else {
            for (int i = 0; i <= m_; ++i) {
                int lo, hi; band_row_span(i, lo, hi);
                auto* row = vec.data() + static_cast<size_t>(i) * stride_;
                std::fill(row + lo, row + hi + 1, value);
            }
        }
    }

    // ── guide_j extraction helpers ────────────────────────────────────────────

    static void fill_guide_gaps(std::vector<int>& gj) {
        int n = static_cast<int>(gj.size());
        int lo = 0;
        while (lo < n) {
            if (gj[lo] < 0) { ++lo; continue; }
            int hi = lo + 1;
            while (hi < n && gj[hi] < 0) ++hi;
            if (hi == n) {
                for (int k = lo + 1; k < n; ++k) gj[k] = gj[lo];
                break;
            }
            for (int k = lo + 1; k < hi; ++k)
                gj[k] = gj[lo] + (gj[hi] - gj[lo]) * (k - lo) / (hi - lo);
            lo = hi;
        }
    }

    // The four linear walkers (guide_j_linear, traceback_linear, aligned_linear,
    // hard_grad_linear) re-derive each step by exact float equality, like the affine
    // ones — but unlike them they had no border guard.  Column 0 is seeded closed-form,
    // H[i][0] = -i*ge_b, which is NOT bit-equal to the stepwise H[i-1][0] - ge_b when
    // ge_b is not representable (0.1: some i differ by an ULP).  The gap-in-B test then
    // failed on the border, the walk fell through to --j, and read H[i][-1] — off the
    // row: out of bounds in a release build, an assertion under _GLIBCXX_ASSERTIONS.
    // On column 0 only an upward move remains, so `j == 0` now takes it outright, as the
    // affine walkers' "col 0: only upward moves remain" does.  (Row 0 was already safe:
    // both earlier branches need i > 0, so the else takes --j.)
    std::vector<int> guide_j_linear(const DpBuffer& buf) const {
        std::vector<int> gj(static_cast<size_t>(m_ + 1), -1);
        gj[0] = 0;
        gj[static_cast<size_t>(m_)] = n_;
        const int i0 = (AM == AlignMode::Global) ? m_ : best_i_;
        gj[static_cast<size_t>(i0)] = (AM == AlignMode::Global) ? n_ : best_j_;
        walk_linear(buf, [&](int k, int i, int j) {
            if (k == 0)      gj[static_cast<size_t>(i - 1)] = j - 1;
            else if (k == 1) gj[static_cast<size_t>(i - 1)] = j;   // gap in a: no update
        });
        fill_guide_gaps(gj);
        return gj;
    }

    // The one walk behind the four linear walkers: emit(k, i, j) for each move out of
    // (i, j) — k = 0 diagonal, 1 up (gap in B), 2 left (gap in A) — from the optimum
    // back to the start.  The move is read from the recorded code (pointers_, see
    // viterbi_linear_ptr) or re-derived by exact equality on H, in the same order the
    // fill's max chose it, so both give the same walk, ties included.
    template <class Emit>
    void walk_linear(const DpBuffer& buf, Emit&& emit) const {
#if defined(__aarch64__) || defined(_M_ARM64)
        if constexpr (AM == AlignMode::Global) {   // aarch64: the walk its own function, as main's (see path_walk_)
            if (tr_) walk_linear_ool_<true>(buf, emit);
            else     walk_linear_ool_<false>(buf, emit);
            return;
        }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
        // aarch64: glocal's own ends walk with them fixed at compile time (main's loop).  The
        // runtime free-end tests in the one walk cost M1 +5 % taken branches and 1.5-2.7 % time
        // on linear Glocal path; on x86 (gcc 16) the one walk is 2 % fewer instructions than
        // main's and the second walk would take that back.
        if constexpr (AM == AlignMode::Glocal) {
            if (sg_is_glocal_()) {
                if (tr_) walk_linear_impl<true, false>(buf, emit);
                else     walk_linear_impl<false, false>(buf, emit);
                return;
            }
        }
#endif
        if (tr_) walk_linear_impl<true>(buf, emit);
        else     walk_linear_impl<false>(buf, emit);
    }
    template <bool Tr, class Emit>
    [[gnu::noinline]] void walk_linear_ool_(const DpBuffer& buf, Emit& emit) const { walk_linear_impl<Tr>(buf, emit); }
    // The walk's diagonal H read, always inline.  gcc 15 outlined rat() there in the int16
    // Local inter-pair walk (refused for large-function-growth in the worker): a call and four
    // spills a step, dna100 int16 linear Local path +3.2 % instructions (1.08-1.10x on solace).
    // All five H reads inline instead cost more (int32 linear Local +5 %, gcc 16).
    template <class V>
    [[gnu::always_inline]] typename V::value_type hat_(const V& t, int i, int j) const {
        return t[cell_index(i, j)];
    }
    // Tr: read each row's extend (row_ge_b) rather than one hoisted value — a template
    // parameter, so the untracked walk is the code it always was.
    // Glocal: every semi-global end set walks here (no SGR instantiation, no out-of-line
    // replay), its free starts tested only where a border is reached, never per step: row 0
    // stops with a free B begin (glocal's), else its leftward chain is walked (i == 0: the
    // tests below give k = 2); column 0 stops with a free A begin -- Pointers: the fills
    // record a stop (3) there; the H walk: inside its j == 0 branch.  An out-of-line SGR walk
    // or replay handed `emit` to a call, so the locals its closure captures by reference
    // (path_walk_'s ci / cj, the guide, the path sink) lived in memory in the hot walk too:
    // int16 linear glocal path / hard +1.3-2.8 % instructions (sse4, gcc 15 and 16).
    template <bool Tr, bool SG = true, class Emit>
    void walk_linear_impl(const DpBuffer& buf, Emit& emit) const {
        int i = (AM == AlignMode::Global) ? m_ : best_i_;
        int j = (AM == AlignMode::Global) ? n_ : best_j_;
        if constexpr (!Tr) {
            // The H walk over a row-major or an inter-pair table, with everything it reads
            // held in locals: the cell's index moves by a fixed step a move (no multiply, no
            // layout test a read), the cell's value is the predecessor read of the move
            // before, and the extend, the matrix block and the codes are loaded once (emit
            // stores through pointers, so through `this` each was reloaded a step).  The same
            // tests in the same order on the same values as the loop below: the same walk.
            if (!pointers_ && !tables_striped_ && linear_h_walk()) {
                const T* const H = buf.H.data();
                const size_t w = inter_w_ ? static_cast<size_t>(inter_w_) : size_t(1);
                const size_t S = inter_w_ ? static_cast<size_t>(inter_stride_) : static_cast<size_t>(stride_);
                const size_t dL = w, dU = S * w, dD = dU + dL;
                size_t p = (static_cast<size_t>(i) * S + static_cast<size_t>(j)) * w +
                           (inter_w_ ? static_cast<size_t>(inter_lane_) : size_t(0));
                const T geb = static_cast<T>(params_->gap_extend_b);
                const T* const blk = blkT_;
                const auto* const ai = a_idx_.data();
                const auto* const bi = b_idx_.data();
                const size_t na = static_cast<size_t>(nalpha_);
                T h = H[p];
                while (true) {
                    if (i == 0 && j == 0) break;
                    if constexpr (AM == AlignMode::Glocal) if (i == 0) { if (sgt_bb_<SG>()) break; }
                    if constexpr (AM == AlignMode::Local) if (h <= 0.0) break;
                    int k;
                    T hn;
                    if (i > 0 && j > 0 &&
                        h == (hn = H[p - dD]) + blk[static_cast<size_t>(ai[i - 1]) * na + static_cast<size_t>(bi[j - 1])]) {
                        k = 0;
                    } else if (i > 0 && (j == 0 || h == H[p - dU] - geb)) {
                        if constexpr (AM == AlignMode::Glocal) if (j == 0 && sgt_ab_<SG>()) break;
                        k = 1;
                    } else {
                        k = 2;
                    }
                    emit(k, i, j);
                    if (k == 0)      { --i; --j; p -= dD; h = hn; }
                    else if (k == 1) { --i; p -= dU; h = H[p]; }
                    else             { --j; p -= dL; h = H[p]; }
                }
                return;
            }
        }
        while (true) {
            if (i == 0 && j == 0) break;
            if constexpr (AM == AlignMode::Glocal) if (i == 0) { if (sgt_bb_<SG>()) break; }   // row 0: a free start
            int k;
            if (pointers_) {
                k = dense_ ? dense_code(buf.DM, i, j, 1, 0) : dcode(buf.DM, i, j);
                if (k == 3) break;
            } else {
                if constexpr (AM == AlignMode::Local)
                    if (rat(buf.H, i, j) <= 0.0) break;
                if (i > 0 && j > 0 &&
                    rat(buf.H, i, j) == hat_(buf.H, i-1, j-1) + (Tr ? subT(i, j) : subTu(i, j)))
                    k = 0;
                else if (i > 0 && (j == 0 || rat(buf.H, i, j) == rat(buf.H, i-1, j) -
                                                 (Tr ? tgeb_[static_cast<size_t>(i)]
                                                     : static_cast<T>(params_->gap_extend_b)))) {
                    if constexpr (AM == AlignMode::Glocal) if (j == 0 && sgt_ab_<SG>()) break;   // column 0: a free start
                    k = 1;
                } else
                    k = 2;
            }
            emit(k, i, j);
            if (k == 0)      { --i; --j; }
            else if (k == 1) --i;
            else             --j;
        }
    }

    // ── The affine traceback: one walk, every consumer ───────────────────────
    //
    // Directions (Pointers, variant B) live in whatever layout the fill used -- row-major
    // from the scalar B fill, striped from the leveled B kernel -- so index them through
    // the same cell_index() the score tables use.  One copy of the striping arithmetic.
    // Affine: one byte per cell, M | X << 2 | Y << 4; linear: the move, 0..3.
    unsigned char dcode(const BVec& d, int i, int j) const noexcept {
        return d[cell_index(i, j)];
    }
    // The dense codes (dense_): plane `plane` of `planes` at (i, j); column 0 keeps the
    // one-byte format whole (linear: the move; affine: the packed M | X << 2 | Y << 4).
    unsigned char dense_code(const BVec& d, int i, int j, int planes, int plane) const noexcept {
        const unsigned char* row = d.data() +
            static_cast<size_t>(i) * dense_codes_row_bytes(striped_seg_, striped_w_, planes);
        if (j == 0) return row[0];
        const int s = (j - 1) % striped_seg_, l = (j - 1) / striped_seg_;
        return static_cast<unsigned char>(dense_code_at(row, striped_seg_, striped_w_, planes, plane, s, l));
    }
    // Whether this fill asks its Pointers kernel for the dense codes (dense_mode_, then
    // NWGRAD_DENSE_CODES, then the gate).
    bool want_dense_() const noexcept {
        if (dense_mode_ >= 0) return dense_mode_ == 1;
        static const int env = [] {
            const char* e = std::getenv("NWGRAD_DENSE_CODES");
            return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
        }();
        if (env >= 0) return env == 1;
        return dense_gate_();
    }
    // The auto choice: the dense codes from kDenseFromCells{Avx2,Neon} cells a pair, by the
    // level the fill runs at (0 = never).  On AVX2 they cost 2-13 % in cache (more shifting
    // a segment) and win once a thread's code table presses on L2 / L3 -- from a size that
    // hardly moves with the thread count, so the gate is on cells alone; on NEON the
    // answer does not depend on size (see the constants).
    bool dense_gate_() const noexcept {
        const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
#if defined(__aarch64__) || defined(_M_ARM64)
        const std::size_t from = backend >= 0 ? kDenseFromCellsNeon : 0;
#else
        const std::size_t from = backend == static_cast<int>(SimdLevel::Avx2)   ? kDenseFromCellsAvx2
                               : backend == static_cast<int>(SimdLevel::Avx512) ? kDenseFromCellsAvx512 : 0;
#endif
        return from != 0 &&
               (static_cast<std::size_t>(m_) + 1) * (static_cast<std::size_t>(n_) + 1) >= from;
    }
    // The affine cell's three codes in the one-byte packing, from whichever format holds them.
    unsigned char affine_codes(const BVec& d, int i, int j) const noexcept {
        if (!dense_) return dcode(d, i, j);
        if (j == 0) return dense_code(d, i, 0, 3, 0);
        return static_cast<unsigned char>(dense_code(d, i, j, 3, 0) | dense_code(d, i, j, 3, 1) << 2 |
                                          dense_code(d, i, j, 3, 2) << 4);
    }

    // emit(s, i, j, open) for each move out of (i, j), from the optimum back to the
    // start: s = M diagonal to (i-1, j-1), X up to (i-1, j) (gap in B), Y left to
    // (i, j-1) (gap in A); `open` is true when that gap move opens its run (the state
    // it came from is not the same gap), always false for M.  The predecessor state is
    // read from the code the fill recorded (pointers_) or re-derived from VM/VX/VY by
    // the same `>=` M>X>Y chain the fill ran, in the same T-precision penalties, so the
    // two walks take the same steps, ties included -- the property Hirschberg cannot
    // offer.  VM/VX/VY share one layout, so a move indexes its predecessor cell once
    // (cell_index costs a division in the striped layout) and reads all three there.  (This replaced six hand-written copies of the walk -- guide, gradient,
    // aligned strings and path, each over codes or scores -- whose border fixes had to
    // be made in every copy, and once were not: a missing pointers branch segfaulted.)
    //
    // Global borders: on row 0 or column 0 one move remains all the way to the origin,
    // so the rest of the path is one leading gap run, opened at its last move, out of
    // M(0,0).  It is emitted without reading the tables, because a guide band need not
    // cover the border: guide_j[0] is where the old path LEFT row 0, so after a long
    // leading gap the band misses the origin, and stepping read cells never initialised
    // for this pair (stale data from the thread's previous one: banded_grad gap-open
    // counts that changed with the thread count).  It is the walk a Full DP's border
    // values give (VY(0,k) extends from VY(0,k-1) back to (0,1), which opens), and
    // exactly the codes viterbi_affine_ptr records there.
    //
    // Local borders are free starts: the M stop ends the walk there.  The forced moves
    // below remain for a GuideBanded band narrower than the path needs: the band can
    // fail to admit any route back to the origin, leaving every predecessor at -inf.
    // The M>=X>=Y tie-break then picks M, and M steps DIAGONALLY -- so i or j goes
    // negative, cell_index() turns that into a huge size_t, and the walk reads off the
    // end of the table.  That was a segfault, not a suboptimal score (realign_banded:
    // "A"*22 vs "C"*87 at band<=32).  At a border only one move is legal; forcing it is
    // what a well-formed DP would have chosen anyway.
    template <class Emit>
    void walk_affine_sgr_(const DpBuffer& buf, Emit& emit) const {
        if (tr_) {
            if (pointers_) walk_affine_impl<true, true, true>(buf, emit);
            else           walk_affine_impl<false, true, true>(buf, emit);
        } else {
            if (pointers_) walk_affine_impl<true, false, true>(buf, emit);
            else           walk_affine_impl<false, false, true>(buf, emit);
        }
    }
    template <class Emit>
    void walk_affine(const DpBuffer& buf, Emit&& emit) const {
        if constexpr (AM == AlignMode::Glocal && AB == AlignBand::Full)   // the other semi-global ends: walked out of line
            if (!sg_is_glocal_()) [[unlikely]] { sg_walk_replay_(buf, emit); return; }   // (banded: refused)
        if (tr_) {
            if (pointers_) walk_affine_impl<true, true>(buf, emit);
            else           walk_affine_impl<false, true>(buf, emit);
        } else {
            if (pointers_) walk_affine_impl<true, false>(buf, emit);
            else           walk_affine_impl<false, false>(buf, emit);
        }
    }

    // The walk's emits other than the M move's, out of line: a Global path's last run along
    // row 0 (Y moves) or column 0 (X moves) to the origin, and each gap move.  With emit
    // (a path sink, a guide, a gradient) inlined at all five sites, gcc spilled the walk's
    // loop state to the stack (118 stack accesses in the int16 affine Global path walk vs
    // 16): the int16 / int32 affine Global and Glocal path cells ran 1.5-3.5 % more
    // instructions (sse4, mirna / dna100) once the engine units' inlining budget no longer
    // kept it out of line ("The engine units" in AGENTS.md).  All five out of line cost 5 %.
    template <class Emit>
    [[gnu::noinline]] static void emit_gap_(Emit& emit, TBTable s, int i, int j, bool open) {
        emit(s, i, j, open);
    }
    template <class Emit>
    [[gnu::noinline]] static void emit_border_run_(Emit& emit, TBTable s, int i, int j) {
        if (s == TBTable::Y) { for (; j > 0; --j) emit(TBTable::Y, 0, j, j == 1); }
        else                 { for (; i > 0; --i) emit(TBTable::X, i, 0, i == 1); }
    }

    // Tr: each move reads the penalties of its own row (a gap in B the row it enters, a
    // gap in A the row it lies in); otherwise the four are hoisted, as they always were.
    // noinline: its own function, as gcc kept it at the old unit's inline limit.  Inlined into
    // the inter-pair worker (score_and_grad_inter_'s lambda) it made that lambda spill and
    // outline rat(): float32 / double affine Local path cells +1-2 % instructions (sse4).
    template <bool Ptr, bool Tr, bool SGR = false, class Emit>
    [[gnu::noinline]] void walk_affine_impl(const DpBuffer& buf, Emit& emit) const {
        auto from_code = [](unsigned char c) {
            return c == 1 ? TBTable::X : (c == 2 ? TBTable::Y : TBTable::M);
        };
        auto argmax = [](T vm, T vx, T vy) {
            if (vm >= vx && vm >= vy) return TBTable::M;
            return vx >= vy ? TBTable::X : TBTable::Y;
        };
        T go_a = static_cast<T>(params_->gap_open_a);
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);

        int i = best_i_, j = best_j_;
        TBTable tbl = best_tbl_;
        if constexpr (!Ptr && !Tr && !SGR) {
            // Score tables in the inter-pair layout, untracked: the walk with
            // its state in locals, as walk_linear_impl's -- the tables' data pointers loaded
            // once (through buf they were reloaded a move: the path sink's stores may alias
            // them), the cell's index stepped by a fixed amount a move instead of recomputed
            // (cell_index: a layout test and two multiplies).  The same tests in the same
            // order on the same values as the loop below: the same walk, ties included.
            // Inter-pair tables only (short pairs, where the walk is 15-50 % of a path call).
            // On own fills' row-major tables it LOST: Glocal paths of 150-300 residues
            // 0.94-0.97 for the float32 and int32 classes (nighthaven, one binary, the switch
            // on / off, two runs), where the walk is a few per cent of the call -- cause not
            // found, and such cells vary between launches, so it may not be the loop itself.
            // Not Global at the SSE levels: on a Piledriver (wloczykij) Global PATHS of 60-200
            // residues read 0.92-0.97 with it (Global hard gradients 1.03-1.08, Glocal and
            // Local paths 1.06-1.33, and an Alder Lake gains on all of them from the same
            // machine code); cause not found.
            if (inter_w_ != 0 && affine_s_walk() &&
                (AM != AlignMode::Global ||
                 !level_is_sse(backend_ == kBackendAuto ? global_default_backend() : backend_))) {
                const T* const vm = buf.VM.data();
                const T* const vx = buf.VX.data();
                const T* const vy = buf.VY.data();
                const size_t w = static_cast<size_t>(inter_w_);
                const size_t S = static_cast<size_t>(inter_stride_);
                const size_t dL = w, dU = S * w, dD = dU + dL;
                size_t p = (static_cast<size_t>(i) * S + static_cast<size_t>(j)) * w + static_cast<size_t>(inter_lane_);
                while (true) {
                    if (i == 0 && j == 0) break;
                    if constexpr (AM == AlignMode::Local) {
                        if (tbl == TBTable::M) { if (vm[p] <= 0.0) break; }
                    } else {
                        if (i == 0) {
                            if constexpr (AM == AlignMode::Glocal) if (sgt_bb_<SGR>()) break;
                            emit_border_run_(emit, TBTable::Y, i, j);
                            break;
                        }
                        if (j == 0) {
                            if constexpr (AM == AlignMode::Glocal) if (sgt_ab_<SGR>()) break;
                            emit_border_run_(emit, TBTable::X, i, j);
                            break;
                        }
                    }
                    if      (i == 0) tbl = TBTable::Y;
                    else if (j == 0) tbl = TBTable::X;
                    TBTable prev;
                    if (tbl == TBTable::M) {
                        const size_t k = p - dD;
                        prev = argmax(vm[k], vx[k], vy[k]);
                        emit(TBTable::M, i, j, false);
                        --i; --j; p = k;
                    } else if (tbl == TBTable::X) {
                        const size_t k = p - dU;
                        prev = argmax(nw_sub(nw_sub(vm[k], go_b), ge_b),
                                      nw_sub(vx[k], ge_b),
                                      nw_sub(nw_sub(vy[k], go_b), ge_b));
                        emit_gap_(emit, TBTable::X, i, j, prev != TBTable::X);
                        --i; p = k;
                    } else {
                        const size_t k = p - dL;
                        prev = argmax(nw_sub(nw_sub(vm[k], go_a), ge_a),
                                      nw_sub(nw_sub(vx[k], go_a), ge_a),
                                      nw_sub(vy[k], ge_a));
                        emit_gap_(emit, TBTable::Y, i, j, prev != TBTable::Y);
                        --j; p = k;
                    }
                    tbl = prev;
                }
                return;
            }
        }
        while (true) {
            if (i == 0 && j == 0) break;
            // Ptr: the cell's packed byte, read once for whichever state the walk is in
            // (Global: past the border, which is emitted without reading the codes)
            unsigned char c = 0;
            if constexpr (AM == AlignMode::Local) {
                if constexpr (Ptr) c = affine_codes(buf.DM, i, j);
                if (tbl == TBTable::M) {
                    if constexpr (Ptr) { if ((c & 3) == 3) break; }
                    else               { if (rat_<SGR>(buf.VM, i, j) <= 0.0) break; }
                }
            } else {
                if (i == 0) {
                    if constexpr (AM == AlignMode::Glocal) if (sgt_bb_<SGR>()) break;   // row 0: a free start
                    emit_border_run_(emit, TBTable::Y, i, j);
                    break;
                }
                if (j == 0) {
                    if constexpr (AM == AlignMode::Glocal) if (sgt_ab_<SGR>()) break;   // column 0: a free start
                    emit_border_run_(emit, TBTable::X, i, j);
                    break;
                }
                if constexpr (Ptr) c = affine_codes(buf.DM, i, j);
            }
            if      (i == 0) tbl = TBTable::Y;   // row 0: only leftward moves remain
            else if (j == 0) tbl = TBTable::X;   // col 0: only upward moves remain

            TBTable prev;
            if (tbl == TBTable::M) {
                if constexpr (Ptr) prev = from_code(c & 3);
                else { const size_t k = cell_index(i-1, j-1);
                       prev = argmax(buf.VM[k], buf.VX[k], buf.VY[k]); }
                emit(TBTable::M, i, j, false);
                --i; --j;
            } else if (tbl == TBTable::X) {   // gap in B: advance i, gap_b penalties
                if constexpr (Tr) { go_b = tgob_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)]; }
                if constexpr (Ptr) prev = from_code((c >> 2) & 3);
                else { const size_t k = cell_index(i-1, j);
                       prev = argmax(nw_sub(nw_sub(buf.VM[k], go_b), ge_b),
                                     nw_sub(buf.VX[k], ge_b),
                                     nw_sub(nw_sub(buf.VY[k], go_b), ge_b)); }
                emit_gap_(emit, TBTable::X, i, j, prev != TBTable::X);
                --i;
            } else {                          // gap in A: advance j, gap_a penalties
                if constexpr (Tr) { go_a = tgoa_[static_cast<size_t>(i)]; ge_a = tgea_[static_cast<size_t>(i)]; }
                if constexpr (Ptr) prev = from_code(c >> 4);
                else { const size_t k = cell_index(i, j-1);
                       prev = argmax(nw_sub(nw_sub(buf.VM[k], go_a), ge_a),
                                     nw_sub(nw_sub(buf.VX[k], go_a), ge_a),
                                     nw_sub(buf.VY[k], ge_a)); }
                emit_gap_(emit, TBTable::Y, i, j, prev != TBTable::Y);
                --j;
            }
            tbl = prev;
        }
    }

    // The Glocal walk of path_walk_body_ in the floating types (kPathWalkGlocalOwn_): walk_affine's
    // moves, returning the start cell (where the last move left from) instead of the emit tracking it.
    // Its own function, so walk_affine_impl and every other walk compile as before.  Against
    // walk_affine_impl with path_walk_body_'s emit, sse4 instructions per pair vs main ea93737
    // (mirna / dna100): float32 Glocal path +0.8 / +0.6 % -> -3.0 / -1.7 % (gcc 15), +0.1 / +0.3 %
    // -> -3.9 / -2.0 % (gcc 16); double +0.0 / +0.1 % -> -2.2 / -1.1 % (gcc 15).  The ~600
    // instructions per dna100 pair it saves are the same at every level (the walk is scalar), so
    // a larger share at AVX-512, where gcc 15 had the cell +2.1 %.  What it saves:
    // - the score tables' data pointers held in locals (vm, vx, vy): read through buf, they were
    //   reloaded at every move, since the path sink's stores (a pointer among them) may alias them;
    // - the emit copied into a local (e), which no call sees, so its captures stay in registers;
    // - no (ci, cj) stores at every move, and the guide's data pointer captured by value.
    // Inline in the inter-pair worker, and with all of walk_affine_impl's emits inline there (main's
    // shape), it ran +1.5-2 % instead.
    template <class Emit>
    std::pair<int, int> walk_affine_glocal_path_(const DpBuffer& buf, Emit&& emit) const {
        // Its walk has glocal's ends fixed; the other semi-global ends take walk_affine's cold
        // branch (the recorded SGR walk, replayed), the start cell tracked as walk_affine's
        // callers do.  (Banded: other ends refused.)
        if constexpr (AB == AlignBand::Full)
            if (!sg_is_glocal_()) [[unlikely]] {
                int ci = best_i_, cj = best_j_;
                auto track = [&emit, &ci, &cj](TBTable st, int i, int j, bool open) {
                    emit(st, i, j, open);
                    ci = (st == TBTable::Y) ? i : i - 1;
                    cj = (st == TBTable::X) ? j : j - 1;
                };
                sg_walk_replay_(buf, track);
                return {ci, cj};
            }
        if (tr_) {
            if (pointers_) return walk_affine_glocal_<true, true>(buf, emit);
            else           return walk_affine_glocal_<false, true>(buf, emit);
        } else {
            if (pointers_) return walk_affine_glocal_<true, false>(buf, emit);
            else           return walk_affine_glocal_<false, false>(buf, emit);
        }
    }
    template <bool Ptr, bool Tr, class Emit>
    [[gnu::noinline]] std::pair<int, int> walk_affine_glocal_(const DpBuffer& buf, Emit& emit) const {
        static_assert(AM == AlignMode::Glocal);
        auto from_code = [](unsigned char c) {
            return c == 1 ? TBTable::X : (c == 2 ? TBTable::Y : TBTable::M);
        };
        auto argmax = [](T vm, T vx, T vy) {
            if (vm >= vx && vm >= vy) return TBTable::M;
            return vx >= vy ? TBTable::X : TBTable::Y;
        };
        T go_a = static_cast<T>(params_->gap_open_a);
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);

        const T* const vm = buf.VM.data();
        const T* const vx = buf.VX.data();
        const T* const vy = buf.VY.data();
        Emit e = emit;
        int i = best_i_, j = best_j_;
        TBTable tbl = best_tbl_;
        while (i != 0) {                      // row 0: a free start
            if (j == 0) { emit_border_run_(emit, TBTable::X, i, j); return {0, 0}; }   // column 0: up to the origin
            unsigned char c = 0;
            if constexpr (Ptr) c = affine_codes(buf.DM, i, j);
            TBTable prev;
            if (tbl == TBTable::M) {
                if constexpr (Ptr) prev = from_code(c & 3);
                else { const size_t k = cell_index(i-1, j-1);
                       prev = argmax(vm[k], vx[k], vy[k]); }
                e(TBTable::M, i, j, false);
                --i; --j;
            } else if (tbl == TBTable::X) {   // gap in B: advance i, gap_b penalties
                if constexpr (Tr) { go_b = tgob_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)]; }
                if constexpr (Ptr) prev = from_code((c >> 2) & 3);
                else { const size_t k = cell_index(i-1, j);
                       prev = argmax(nw_sub(nw_sub(vm[k], go_b), ge_b),
                                     nw_sub(vx[k], ge_b),
                                     nw_sub(nw_sub(vy[k], go_b), ge_b)); }
                e(TBTable::X, i, j, false);
                --i;
            } else {                          // gap in A: advance j, gap_a penalties
                if constexpr (Tr) { go_a = tgoa_[static_cast<size_t>(i)]; ge_a = tgea_[static_cast<size_t>(i)]; }
                if constexpr (Ptr) prev = from_code(c >> 4);
                else { const size_t k = cell_index(i, j-1);
                       prev = argmax(nw_sub(nw_sub(vm[k], go_a), ge_a),
                                     nw_sub(nw_sub(vx[k], go_a), ge_a),
                                     nw_sub(vy[k], ge_a)); }
                e(TBTable::Y, i, j, false);
                --j;
            }
            tbl = prev;
        }
        return {i, j};
    }

    // gj[i] = the column after consuming i residues of A: set by M and X moves (Y moves
    // stay in the row), the end cell, row 0 and row m; fill_guide_gaps interpolates the
    // rows a Local path does not cover.
    void guide_affine_init(std::vector<int>& gj) const {
        nw_guide_reset(gj, static_cast<size_t>(m_ + 1));
        gj[0] = 0;
        gj[static_cast<size_t>(m_)] = n_;
        gj[static_cast<size_t>(best_i_)] = best_j_;
    }

    std::vector<int> guide_j_affine(const DpBuffer& buf) const {
        std::vector<int> gj;
        guide_affine_init(gj);
        walk_affine(buf, [&](TBTable s, int i, int j, bool) {
            if      (s == TBTable::M) gj[static_cast<size_t>(i - 1)] = j - 1;
            else if (s == TBTable::X) gj[static_cast<size_t>(i - 1)] = j;
        });
        fill_guide_gaps(gj);
        return gj;
    }

    // gj != nullptr: also record the guide path in the same walk.  Each gap move charges
    // one extend, plus one open if it opens its run; the score subtracts penalties, so
    // the gap fields count down (see the sign convention).
    template <class Mv = NoMoves>
    void hard_grad_affine(const DpBuffer& buf, AlignParams& grad,
                          std::vector<int>* gj = nullptr, Mv&& mv = Mv{}) const {
        if (tr_) { hard_grad_affine_impl<true>(buf, grad, gj, mv); return; }
        double* gblk = grad_block(grad);
        if (gj) guide_affine_init(*gj);
        walk_affine(buf, [&](TBTable s, int i, int j, bool open) {
            mv(static_cast<uint8_t>(s == TBTable::M ? 0 : s == TBTable::X ? 1 : 2));
            if (s == TBTable::M) {
                gblk[sub_off_u(i, j)] += 1.0;
                if (gj) (*gj)[static_cast<size_t>(i - 1)] = j - 1;
            } else if (s == TBTable::X) {
                grad.gap_extend_b -= 1.0;
                if (open) grad.gap_open_b -= 1.0;
                if (gj) (*gj)[static_cast<size_t>(i - 1)] = j;
            } else {
                grad.gap_extend_a -= 1.0;
                if (open) grad.gap_open_a -= 1.0;
            }
        });
        if (gj) fill_guide_gaps(*gj);
    }
    // Tr: each count lands in its row's set (sub_off / grad_gap); otherwise the walk
    // the untracked gradient always took, with no per-step branch on tr_.
    template <bool Tr, class Mv>
    void hard_grad_affine_impl(const DpBuffer& buf, AlignParams& grad, std::vector<int>* gj,
                               Mv& mv) const {
        double* gblk = grad_block(grad);
        if (gj) guide_affine_init(*gj);
        walk_affine(buf, [&](TBTable s, int i, int j, bool open) {
            mv(static_cast<uint8_t>(s == TBTable::M ? 0 : s == TBTable::X ? 1 : 2));
            if (s == TBTable::M) {
                gblk[Tr ? sub_off(i, j) : sub_off_u(i, j)] += 1.0;
                if (gj) (*gj)[static_cast<size_t>(i - 1)] = j - 1;
            } else if (s == TBTable::X) {
                if constexpr (Tr) {
                    grad_gap(grad, i, AlignParams::kExtendB) -= 1.0;
                    if (open) grad_gap(grad, i, AlignParams::kOpenB) -= 1.0;
                } else {
                    grad.gap_extend_b -= 1.0;
                    if (open) grad.gap_open_b -= 1.0;
                }
                if (gj) (*gj)[static_cast<size_t>(i - 1)] = j;
            } else {
                if constexpr (Tr) {
                    grad_gap(grad, i, AlignParams::kExtendA) -= 1.0;
                    if (open) grad_gap(grad, i, AlignParams::kOpenA) -= 1.0;
                } else {
                    grad.gap_extend_a -= 1.0;
                    if (open) grad.gap_open_a -= 1.0;
                }
            }
        });
        if (gj) fill_guide_gaps(*gj);
    }

    void aligned_affine(const DpBuffer& buf, std::string& a, std::string& b) const {
        walk_affine(buf, [&](TBTable s, int i, int j, bool) {
            a.push_back(s == TBTable::Y ? '-' : sym_a(i));
            b.push_back(s == TBTable::X ? '-' : sym_b(j));
        });
        std::reverse(a.begin(), a.end());
        std::reverse(b.begin(), b.end());
    }

    // The aligned residue pairs (0-based), start to end.
    std::vector<std::pair<int,int>> traceback_affine(const DpBuffer& buf) const {
        std::vector<std::pair<int,int>> path;
        walk_affine(buf, [&](TBTable s, int i, int j, bool) {
            if (s == TBTable::M) path.emplace_back(i - 1, j - 1);
        });
        std::reverse(path.begin(), path.end());
        return path;
    }

    // ── Backend dispatch ──────────────────────────────────────────────────────
    //
    // The one place in the library where the scalar/simd choice exists.  The branch is
    // taken once per DP, not once per cell.  Every simd level writes tables bit-identical
    // to the scalar one, so nothing downstream can tell them apart.  The linear model has
    // no PER-PAIR simd kernel — deliberately.  Its recurrence collapses to a single carry
    // that is a pure latency chain along the row (~6 cycles/cell), and the scalar loop
    // already runs at ~9 cycles/cell against that floor; a row-wise vectorized linear
    // kernel was written, measured at 0.90x, and deleted.  So any simd backend is a legal
    // request for a linear aligner and runs the scalar fill here.  (Batches of short pairs
    // vectorize linear ACROSS pairs instead — SeqPairBatch fill="interpair", one pair per
    // lane, bit-identical — which sidesteps the chain.)
    void run_viterbi(DpBuffer& buf) {
        if constexpr (AM == AlignMode::Glocal && AB == AlignBand::Full)   // the other semi-global ends: out of line
            if (!sg_is_glocal_()) [[unlikely]] { sg_run_viterbi_(buf); return; }   // (banded: refused)
        run_viterbi_impl_<false>(buf);
    }
    // SGR: the semi-global runtime ends (Glocal with ends other than glocal's), only ever
    // instantiated by sg_run_viterbi_; SGR = false is main's dispatch.
    // always_inline: resolved before the IPA inliner, so run_viterbi is main's one body.
    template <bool SGR>
    [[gnu::always_inline]] void run_viterbi_impl_(DpBuffer& buf) {
        if constexpr (!SGR && AM == AlignMode::Global)
            if (band_viterbi_()) return;        // a Global problem a proved diagonal band holds
        if constexpr (!SGR)
            if (narrow_viterbi_(buf)) return;   // an integer problem the narrower type holds
        // `auto` resolved to Grid where Grid does not apply: this run takes the previous
        // default (kGridFallbackTb) — its memory bound — and tb_ is restored after it.
        struct TbRestore {
            TracebackMode& t; TracebackMode saved;
            ~TbRestore() { t = saved; }
        } tb_restore{tb_, tb_};
        tb_ = run_tb_();
        // Default to row-major; only the striped Full kernel (run_dispatched_affine) flips
        // this back on.  Every other fill here writes VM/VX/VY row-major.
        tables_striped_ = false;
        pointers_     = false;
        dense_        = false;
        hirschberg_   = false;
        grid_         = false;
        inter_w_      = 0;
        // Hirschberg: divide and conquer, no tables above the base case.  It is a
        // DIFFERENT algorithm with a different tie-break, not a faster spelling of the
        // same one, so an unsupported combination throws instead of falling back — a
        // silent substitution would make a benchmark of it meaningless and a gradient
        // from it unattributable.
        if (is_hirschberg(tb_)) {
            if constexpr (AB != AlignBand::Full)
                throw std::logic_error(
                    "nwgrad: traceback=\"hirschberg\" is implemented for full DP only; a "
                    "guide band already bounds memory, which is the only thing Hirschberg buys");
            else if (hb_splits(tb_, tb_auto_ ? kAutoPointerCells : 0, hb_cutoff_, m_, n_) && !hb_penalties_ok_()) {
                // A NEGATIVE gap penalty breaks the recursion (characterized 2026-10-11,
                // after the boundary-state fix):
                //  * a negative OPEN (either sequence): the join's plain form adds a prefix
                //    ending in a gap to a suffix starting in the same gap — one run, two
                //    opens — which with go < 0 OVERvalues it, and nothing stops the halves
                //    from realizing it (36 % of random Global pairs below the optimum);
                //  * Local with a negative EXTEND: a gap run that gains score makes Local
                //    degenerate, and the fill (no gap on row 0 / column 0) and the box's
                //    global solve (may open one at its corner) resolve it differently —
                //    Hirschberg scores up to ~0.1-3 ABOVE Pointers — and the simd endpoint
                //    scan lets a gap run growing through the padding lanes win, so the box
                //    overruns B (heap-buffer-overflow in hb_scan_impl).
                // Global with negative extends and opens >= 0 is correct (0 / 12000).
                // `auto` runs such a pair as Pointers (exact; only the memory differs); an
                // explicit request raises rather than return a wrong answer.
                if (!tb_auto_)
                    throw std::invalid_argument(
                        "nwgrad: traceback=\"hirschberg\" / \"hirschberg_pmax\" needs non-negative "
                        "gap penalties (got a negative one); use traceback=\"pointers\" or \"auto\"");
            }
            else if (hb_splits(tb_, tb_auto_ ? kAutoPointerCells : 0, hb_cutoff_, m_, n_)) {
                // Linear: one exact sweep for both "hirschberg" and "hirschberg_pmax" —
                // the prefix-max carry exists to remove affine's lazy-F fixpoint, and the
                // scalar linear sweep has none.
                if constexpr (GM == GapModel::Linear) { sat_dispatch1_([&]<bool Sat>() { viterbi_linear_hirschberg<Sat>(buf); }); return; }
                else if constexpr (AM == AlignMode::Local) { sat_dispatch1_([&]<bool Sat>() { viterbi_affine_hirschberg_local<Sat>(buf); }); return; }
                else if constexpr (AM == AlignMode::Glocal) { sat_dispatch1_([&]<bool Sat>() { viterbi_affine_hirschberg_glocal<Sat>(buf); }); return; }
                else { sat_dispatch1_([&]<bool Sat>() { viterbi_affine_hirschberg<Sat>(buf); }); return; }
            }
            // A pair no longer than hb_cutoff never splits, so it is run AS Pointers —
            // the same fill, table and traceback, hence bit-exact with traceback=
            // "pointers" by construction.  It used to run the Hirschberg base case
            // instead, which is the Pointers fill in spirit but not in arithmetic: its
            // borders are seeded and carried differently, so with a non-representable
            // gap_extend (0.1) it could settle a float tie on a path one ULP worse, and
            // it replayed the score from the path rather than reading the table — 27/41
            // short pairs differed from Pointers.  Same memory (the base case kept
            // a Pointers-sized table too) and the same speed (measured 0.99-1.04x).
        }
        // Variant B: direction pointers + rolling rows, 1 B/cell instead of 12/24.
        // Full affine only; the banded and linear paths keep their score tables.
        // (the pointer kernels are chosen after the backend is resolved, below: every
        // simd level has its own, and only the scalar path falls back here.)
        if constexpr (GM == GapModel::Linear) {
            // The pointer fill keeps direction bytes, not H, where linear_ptr_fill() says
            // so.  Full: the leveled striped linear kernel (kernels_linear_impl.inl) when
            // the backend has one — bit-exact with the scalar fills below, which remain
            // the scalar backend's, the banded path's and the header-only build's.
            const bool lin_ptr = linear_ptr_fill();
            if constexpr (AB == AlignBand::Full) {
                const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
                // Grid: where it applies (grid_ok_), else the Pointers fill below -- the same result.
                if (tb_ == TracebackMode::Grid && backend != kBackendScalar && grid_ok_(level_kernels(backend))) {
                    viterbi_linear_grid(buf, level_kernels(backend));
                    return;
                }
                if (backend != kBackendScalar && n_ >= linear_striped_min_n(backend)) {
                    const LevelKernels& K = level_kernels(backend);
                    if constexpr (SGR) {   // semi-global runtime ends: the level's sg fills (their own unit)
                        const SgTypedKernels<T>& KS = K.template sg_of<T>();
                        if ((lin_ptr ? KS.linear_ptr_sg : KS.linear_sg) != nullptr) {
                            run_dispatched_linear<true>(buf, K, lin_ptr);
                            return;
                        }
                    } else {
                        const TypedKernels<T>& KT = K.template of<T>();
                        if (lin_ptr ? KT.linear_ptr != nullptr : KT.linear != nullptr) {
                            run_dispatched_linear(buf, K, lin_ptr);
                            return;
                        }
                    }
                }
            }
            if (lin_ptr) { viterbi_linear_ptr<SGR>(buf); return; }
            viterbi_linear<SGR>(buf);
            return;
        }
        // Resolve this aligner's backend: auto -> the global default, then scalar or a level.
        const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        // Pointers is Full-affine only; banded/linear always keep score tables.
        // (a Hirschberg mode reaches here only for a short pair — see above)
        const bool use_ptr = (tb_ == TracebackMode::Pointers || is_hirschberg(tb_) ||
                              tb_ == TracebackMode::Grid) && (AB == AlignBand::Full) &&
                             !(!SGR && auto_scores_());   // int16 `auto`: the Scores fill
        if (backend == kBackendScalar) {
            if (use_ptr) viterbi_affine_ptr<SGR>(buf); else viterbi_affine<SGR>(buf);
            return;
        }
        // Grid: where it is implemented (grid_ok_), else Pointers below — the same result.
        if constexpr (GM == GapModel::Affine && AB == AlignBand::Full)
            if (tb_ == TracebackMode::Grid && grid_ok_(level_kernels(backend))) {
                viterbi_affine_grid(buf, level_kernels(backend));
                return;
            }

        // A simd level: its kernels.  If that level's TU was not linked (header-only
        // single-level build), every pointer is null and we fall through to scalar.
        const LevelKernels& K = level_kernels(backend);
        const TypedKernels<T>& KT = K.template of<T>();
        if constexpr (AB == AlignBand::Full) {
            // Opt-in row-wise fill (set_rowwise_full): score tables, row-major, read back
            // by the Scores traceback whatever tb_ says — the paths are identical.
            if constexpr (SGR) {   // semi-global runtime ends: the sg unit's kernels (no row-wise: glocal's borders only)
                const SgTypedKernels<T>& KS = K.template sg_of<T>();
                if (use_ptr && KS.viterbi_ptr_sg) { run_dispatched_affine<true>(buf, K, true);  return; }
                if (KS.viterbi_sg)                { run_dispatched_affine<true>(buf, K, false); return; }
                if (use_ptr) { viterbi_affine_ptr<true>(buf); return; }
                viterbi_affine<true>(buf);   // (Full only: a banded problem with these ends is refused)
                return;
            } else {
            if (uses_rowwise_full()) { viterbi_affine_simd(buf, K); return; }
            // The striped Full kernel, this level's instantiation for T.
            if (use_ptr && KT.viterbi_ptr) { run_dispatched_affine(buf, K, true);  return; }
            if (KT.viterbi)                { run_dispatched_affine(buf, K, false); return; }
            if (use_ptr) { viterbi_affine_ptr(buf); return; }   // level lacks the ptr kernel
            }
        }
        // The row-wise banded kernel (every T); a level without it falls back to the
        // scalar fill.
        if (KT.banded_row_local) { viterbi_affine_simd(buf, K); return; }
        viterbi_affine(buf);
    }

    // Build a plain ViterbiJob from Aligner state, run the dispatched (leveled) kernel,
    // and copy its scalar results back.  The kernel fills buf.VM/VX/VY in STRIPED layout
    // (table_layout == 1) and reports seg/width; rat/at then read them striped.
    template <bool SGR = false>   // SGR: the sg unit's kernels and the job's ends (sg_*_ entries only)
    void run_dispatched_affine(DpBuffer& buf, const LevelKernels& K, bool use_ptr = false) {
        ViterbiJob<T> job{}; job.sat = sat_;
        job.a = a_idx_.data(); job.m = m_;
        job.b = b_idx_.data(); job.n = n_;
        // blkT_ is the substitution block already in the Viterbi precision T (= blk_ when
        // T is double); the penalties convert to T on assignment.
        job.blk = blkT_;       job.nalpha = nalpha_;
        job.go_a = static_cast<T>(params_->gap_open_a);   job.ge_a = static_cast<T>(params_->gap_extend_a);
        job.go_b = static_cast<T>(params_->gap_open_b);   job.ge_b = static_cast<T>(params_->gap_extend_b);
        job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
        if constexpr (SGR) job.sg = sg_;
        job.align_band = 0; job.band = 0;
        job.guide_j = nullptr; job.guide_len = 0;
        job.buf = &buf;
        if (tr_) fill_track_job_(job.tr, true, static_cast<size_t>(n_) + 16);
        const TypedKernels<T>& KT = K.template of<T>();
        job.dense = (use_ptr && want_dense_()) ? 1 : 0;
        if constexpr (SGR) {   // the sg unit's
            const SgTypedKernels<T>& KS = K.template sg_of<T>();
            if (use_ptr) KS.viterbi_ptr_sg(job); else KS.viterbi_sg(job);
        } else {
            if (use_ptr) KT.viterbi_ptr(job); else KT.viterbi(job);
        }
        pointers_ = use_ptr;   // Pointers leaves codes, not score tables
        dense_ = use_ptr && job.dense;
        // Adopt the layout the kernel produced (striped for the Full striped kernel).
        if (job.table_layout == 1) {
            tables_striped_ = true;
            striped_seg_ = job.seg; striped_w_ = job.width;
            striped_rs_ = job.rstride ? job.rstride
                                      : (static_cast<size_t>(job.seg) + 1) * static_cast<size_t>(job.width);
        } else {
            tables_striped_ = false;
        }
        viterbi_score_ = job.score;
        best_i_ = job.best_i; best_j_ = job.best_j;
        best_tbl_ = (job.best_tbl == 0) ? TBTable::M
                  : (job.best_tbl == 1) ? TBTable::X : TBTable::Y;
    }

    // Below these B lengths the scalar linear fill beats the striped kernel: each row pays
    // a fixed cost (two passes, the carry's cross-lane step, the profile row) that few
    // columns cannot amortize.  Measured, striped / scalar time reaching 1.0, own fill,
    // hard, 1 thread, protein and DNA, nighthaven (AVX2) and spot (NEON) agreeing within
    // one fixture step (2026-10-23): Global n ~48 int16, ~64 int32, ~80 float32, ~96
    // double; Local ~32, ~40, ~24, ~24.  A column count, nearly independent of the ISA:
    // the 22 x 50 DNA cells fall on the same lines.  (int64 has no striped linear kernel
    // below AVX-512 at all: kernels_linear_impl.inl, linear_kernel_pays.)
    static constexpr int kLinearStripedMinN =
        (AM == AlignMode::Global)
            ? (std::is_same_v<T, int16_t> ? 48 : std::is_same_v<T, int32_t> ? 64
               : std::is_same_v<T, float> ? 80 : 96)
            : (std::is_same_v<T, int16_t> ? 32 : std::is_same_v<T, int32_t> ? 40 : 24);
    // AVX-512 (solace, Tiger Lake, gcc 15.2, 2026-10-23): the lanes double AVX2's and some
    // crossovers move a step later — striped / scalar at the shared thresholds: int16 Global
    // n 48 1.13, Local 32 1.18; float32 Local 24 1.36; int64 Local 24 1.50, 32 1.20 — each
    // winning a step later (int16 Global 64 0.79, Local 48 0.84; float32 Local 32 0.89;
    // int64 Local 48 0.88).  The rest keep the shared values (crossing at or before them).
    // Local `auto` and the one-pass Grid inside the pointer budget (run_tb_): the rows from
    // which it applies on a level, beyond grid_ok_'s m > hb_cutoff.  AVX-512 float32 only:
    // at 16 float lanes the one-pass Grid only ties Pointers at L1000 (solace, Tiger Lake,
    // 2026-11-05, `auto` vs main 1.00 at 1 thread, 1.04-1.05 at 8, controls 0.99-1.02;
    // explicit grid / pointers 0.96-1.05 at L1000, 0.64-0.88 at L3000), so it starts between
    // the tie and the win, at 2048 rows.  Every other level and type starts at hb_cutoff:
    // AVX-512 int32 / int64 0.45-0.87 and double 0.57-0.84 there, nighthaven AVX2 float32
    // L1000 0.65.  Below the floor a budgeted pair runs Pointers, as on main.
    static constexpr int kLocalGridMinRows512 = std::is_same_v<T, float> ? 2048 : 0;
    // int16, every level: from 1000 rows (was: never inside the budget, a tie at L1000 on
    // nighthaven before round 1).  Re-measured 2026-11-10, DNA Local path: nighthaven AVX2
    // auto (Pointers) / grid 1 thread 1.32 L2000, 2.75 L3000, 2.25 L4000, Grid 2.7-3x at 6
    // threads from L3000 (Pointers' code table grows with m * n); wloczykij sse4 user
    // instructions per cell, pointers / grid: DNA L1000 12.99 / 9.91, L2000 12.80 / 9.31,
    // L3000 12.76 / 6.31, protein L1000 13.06 / 10.09, L2000 12.83 / 9.45; below the floor DNA
    // L600 13.87 / 9.93, L800 13.24 / 9.91 -- fewer instructions from hb_cutoff on, but
    // Pointers' table is in cache there and instructions do not show it (nighthaven measured
    // the tie at L1000 before round 1).  1000 is the conservative floor; NEEDS THE FLEET
    // (L500-L1500, AVX2 / AVX-512 / NEON, 1 and 6 threads) to settle it, possibly lower.
    // Affine only, at compile time: run_tb_'s Local Grid clause is `if constexpr (GM ==
    // Affine ...)`, and linear has no Grid (an explicit "grid" runs Pointers), so a linear
    // int16 Local pair never reads this floor and keeps main's choice (the H table under
    // `auto`; spot NEON: it beats pointers and grid by 11-15 % up to L1000).  spot measured
    // Per level (2026-11-11): AVX2 1000 (nighthaven, above); NEON 600 (spot M1: Grid / main's
    // Pointers 0.956-0.978 at L700, 0.946-0.977 at L700-L1000 with the floor at 700, a floor
    // of 600 a further 1.4-3.5 %, a tie at L500); AVX-512 never (solace: int16 Grid at 32
    // lanes is slow -- forced grid / pointers 1.70-1.85 at L700, the branch's auto 1.6-1.8x
    // main's at L1000-L1500, DNA and protein, 1 and 8 threads; Pointers stays until the Grid
    // base block changes); sse2 / sse4 1000 (the instruction counts above favour Grid from
    // hb_cutoff, but no wall-clock below L1000: the conservative floor).  AVX2 disagrees across
    // cores: solace forced to AVX2 (Tiger Lake, 16 lanes) had Grid 1.08-1.19x Pointers at
    // L1000-L1500, 1 thread, where nighthaven (Alder Lake, the primary target) had Grid 3-9 %
    // faster at 1 and 6 threads; a level constant cannot tell them apart and a Tiger Lake runs
    // the AVX-512 level anyway, so AVX2 follows nighthaven.
    // AVX2 again, 2026-12-29 (after Grid's striped base block, #45): 600.  nighthaven, int16
    // Local affine paths, pairs within +-10 % of L, Mcell/s forced Pointers -> forced Grid,
    // 1 / 6 threads: protein L560 2966 -> 3030 / 13900 -> 13650, L650 3000 -> 3460 / 14170 ->
    // 16020, L750 2930 -> 3720 / 14310 -> 16930, L850 3090 -> 4070 / 14580 -> 18620; DNA L560
    // 3040 -> 3240 / 14350 -> 14700, L650 3060 -> 3760 / 14730 -> 17120, L750 3070 -> 4040 /
    // 14540 -> 18270, L850 3130 -> 4380 / 14790 -> 20230.  (Half of an L560 batch is under
    // hb_cutoff and runs Pointers either way.)  The same path: Grid's is Pointers'.
    static constexpr int kLocalGridMinRowsI16Avx2 = 600, kLocalGridMinRowsI16Neon = 600,
                         kLocalGridMinRowsI16Sse = 1000, kLocalGridOff = std::numeric_limits<int>::max();
    static int local_grid_min_rows(int backend) noexcept {
        int r = 0;
#if !(defined(__aarch64__) || defined(_M_ARM64))
        if (backend == static_cast<int>(SimdLevel::Avx512)) r = kLocalGridMinRows512;
#endif
        if constexpr (nw_is_int<T> && sizeof(T) == 2) {
#if defined(__aarch64__) || defined(_M_ARM64)
            r = std::max(r, kLocalGridMinRowsI16Neon);
#else
            r = backend == static_cast<int>(SimdLevel::Avx512) ? kLocalGridOff
              : backend == static_cast<int>(SimdLevel::Avx2)   ? std::max(r, kLocalGridMinRowsI16Avx2)
                                                               : std::max(r, kLocalGridMinRowsI16Sse);
#endif
        }
        (void)backend;
        return r;
    }
    // int16 Global / Glocal `auto` (run_tb_): the rows from which a splitting pair runs Grid
    // instead of hirschberg_pmax, beyond hb_splits' m > hb_cutoff.  Until 2026-11-10 they kept
    // pmax everywhere, for AVX-512 (solace, 32 int16 lanes), where Grid made `auto` 1.09-1.24x
    // slower at L1000 protein (DNA L3000 0.53x).  Every other level loses with pmax: spot (M1,
    // NEON, 1 thread) grid / pmax DNA L1000 0.912, protein L1000 0.870, DNA L3000 0.492
    // (results/spot.md "Round 2"); nighthaven AVX2 L1000 0.84-0.91; skynet-class sse4 see
    // AGENTS.md "int16 Global auto takes Grid".  So hb_cutoff there; AVX-512 below
    // (kInt16GridMinRows512).  Local: 0 (Grid past the budget, as before).
    // AVX2, Global only: from 1000 rows UNTIL 2026-12-26 (below).  nighthaven (2026-11-10, PR #55) grid / pmax DNA L600
    // 1.013 at 1 thread, 1.038 at 6 (Grid's scalar base case: 0.300 vs pmax's 0.295 ns/cell),
    // protein L600 0.83-0.85, L1000 up wins; Glocal wins everywhere (0.25-0.56), so it keeps
    // hb_cutoff.  PR #45's striped Grid base case should let this floor drop to hb_cutoff.
    // AVX-512 (solace, Tiger Lake, 1 thread, 2026-11-11, PR #55 against main's pmax `auto`):
    // Global, forced Grid (scalar base case) DNA / protein L1000 1.24 / 1.09, L1500 1.05 /
    // 0.92, L2048 1.08 / 0.96 (2048-row `auto` 1.091 / 0.972: a DNA loss), L3000 DNA 0.52 --
    // L2500 DNA 0.551 (2026-11-12) -- so Global from 2500 rows.  Glocal, forced Grid L700 / L800
    // 0.53-0.60 (auto there was still main's), L1000 0.59 / 0.53, L1500 0.54 / 0.49, L2048
    // 0.55 / 0.50, L600 0.52-0.71 (2026-11-13; L400 / L500 neutral, 0.99-1.01) -- from 600
    // rows.  PR #45's striped base case
    // moves the Global crossover to ~L1500 (0.55 / 0.54 there).
    // Re-measured 2026-12-26 (solace under Gentoo, portage frozen, main with the striped Grid
    // base case; Global affine paths, own fills, Mcell/s, 1 thread; DNA L700 / L990 / L1500 /
    // L2000 / L2400): pmax (the old `auto`) 3609 / 3967 / 3660 / 3880 / 3635; Grid 2925 / 3178
    // / 6798 / 8046 / 7546; Pointers 5780 / 5980 / 5897 / 5275 / 3786.  Protein the same shape
    // (L700 2969 / 2799 / 5732, L1500 3097 / 6038 / 5854, L2000 3376 / 7222 / 5075); 8 threads
    // the same ratios.  pmax is the slowest of the three at every length, so: Grid from
    // kInt16GridMinRows512 rows and Pointers under it (kInt16PtrBelowGrid512; an int16 problem
    // is short by its bound, so the code table is small: 1300 x 1300 is 1.7 MB).
    static constexpr int kInt16GridMinRows512 =
        !std::is_same_v<T, int16_t> ? 0
        : AM == AlignMode::Global   ? 1300
        : AM == AlignMode::Glocal   ? 600 : 0;
    static constexpr bool kInt16PtrBelowGrid512 = std::is_same_v<T, int16_t> && AM == AlignMode::Global;
    static bool int16_ptr_below_grid(int backend) noexcept {
#if !(defined(__aarch64__) || defined(_M_ARM64))
        return kInt16PtrBelowGrid512 && backend == static_cast<int>(SimdLevel::Avx512);
#else
        (void)backend; return false;
#endif
    }
    // AVX2 Global re-measured 2026-12-26, with the striped base block (PR #45) on main:
    // nighthaven, `auto` (pmax) against explicit Grid, own fills, paths, Mcell/s, 1 thread:
    // DNA 2 / -4, 4 + 2k at 10 % substitutions L550 3327 / 3857, L700 3245 / 4822, L850 3366 /
    // 5503, L990 3419 / 6326 (30 % substitutions the same); protein BLOSUM62 10 + k L550
    // 2554 / 3527, L700 2777 / 4384.  6 threads: DNA L550-L990 1.13-1.78x, protein L550-L700
    // 1.33-1.49x.  And Grid's path is Pointers', so the adaptive band may serve the pair
    // (DNA at 10 %: 8128 at L550, 10377 at L850), which a splitting Hirschberg's cannot.
    // So the floor is hb_cutoff there too.
    static constexpr int kInt16GridMinRowsAvx2 = 0;
    static int int16_grid_min_rows(int backend) noexcept {
#if !(defined(__aarch64__) || defined(_M_ARM64))
        if (backend == static_cast<int>(SimdLevel::Avx512)) return kInt16GridMinRows512;
        if (backend == static_cast<int>(SimdLevel::Avx2))   return kInt16GridMinRowsAvx2;
#endif
        (void)backend;
        return 0;
    }
    static constexpr int kLinearStripedMinN512 =
        (AM == AlignMode::Global)
            ? (std::is_same_v<T, int16_t> ? 56 : kLinearStripedMinN)
            : (std::is_same_v<T, int16_t> ? 40 : std::is_same_v<T, float> ? 30
               : std::is_same_v<T, int64_t> ? 44 : kLinearStripedMinN);

    // The leveled linear kernel (Full): H in STRIPED layout (or direction bytes in it),
    // read back through cell_index like the affine tables.  No gap opens in the job.
    template <bool SGR = false>   // SGR: the sg unit's kernels and the job's ends (sg_*_ entries only)
    void run_dispatched_linear(DpBuffer& buf, const LevelKernels& K, bool use_ptr) {
        ViterbiJob<T> job{}; job.sat = sat_;
        job.a = a_idx_.data(); job.m = m_;
        job.b = b_idx_.data(); job.n = n_;
        job.blk = blkT_;       job.nalpha = nalpha_;
        job.go_a = static_cast<T>(0); job.ge_a = static_cast<T>(params_->gap_extend_a);
        job.go_b = static_cast<T>(0); job.ge_b = static_cast<T>(params_->gap_extend_b);
        job.align_mode = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
        if constexpr (SGR) job.sg = sg_;
        job.align_band = 0; job.band = 0;
        job.guide_j = nullptr; job.guide_len = 0;
        job.buf = &buf;
        if (tr_) fill_track_job_(job.tr, true, static_cast<size_t>(n_) + 16, true);
        const TypedKernels<T>& KT = K.template of<T>();
        job.dense = (use_ptr && want_dense_()) ? 1 : 0;
        if constexpr (SGR) {   // the sg unit's
            const SgTypedKernels<T>& KS = K.template sg_of<T>();
            if (use_ptr) KS.linear_ptr_sg(job); else KS.linear_sg(job);
        } else {
            if (use_ptr) KT.linear_ptr(job); else KT.linear(job);
        }
        pointers_ = use_ptr;
        dense_ = use_ptr && job.dense;
        if (job.table_layout == 1) {
            tables_striped_ = true;
            striped_seg_ = job.seg; striped_w_ = job.width;
            striped_rs_ = job.rstride ? job.rstride
                                      : (static_cast<size_t>(job.seg) + 1) * static_cast<size_t>(job.width);
        } else {
            tables_striped_ = false;
        }
        viterbi_score_ = job.score;
        best_i_ = job.best_i; best_j_ = job.best_j;
        best_tbl_ = TBTable::M;
    }

    // ── Simd kernel — defined out-of-line in aligner_simd.hpp ─────────────────
    //
    // Declared here, defined there, and that header is included at the bottom of
    // this one so both are always visible at the point of instantiation.  The
    // vectorization machinery (query profile, lazy-F) stays out of this file
    // entirely; K supplies the row-wise leaf kernels for the active ISA level.
    void viterbi_affine_simd(DpBuffer& buf, const LevelKernels& K);

    // Substitution scores for row i, contiguous in j over [lo, hi] — a vector
    // load, not a gather.  Full mode serves a slice of the prebuilt query
    // profile; banded mode gathers the row's short span into buf.subbuf, since a
    // full-width profile would outcost the banded DP.  Defined in aligner_simd.hpp.
    void build_profile(DpBuffer& buf);
    bool rw_prof_ = false;   // tracked row-wise Full: build_profile kept a compact profile
    const T* subrow(DpBuffer& buf, int i, int lo, int hi) const;

    // ═════════════════════════════════════════════════════════════════════════
    // Viterbi — Linear gap model
    // ═════════════════════════════════════════════════════════════════════════

    // In precision T throughout, like the affine fill: the walkers below re-derive
    // each step by exact equality against this table, so they must round where it
    // rounded.  It used to add in double (sub(), the raw double gap costs) and store
    // into a float table at T=float; the walkers' double recomputation then rarely
    // matched the stored float for a non-representable cost, every test fell through
    // to "gap in A", and the returned path was not the one scored (-18.7 vs -7.9).
    // At T=double every cast here is the identity: results are unchanged bit for bit.
    template <bool SGR = false>   // SGR: the semi-global runtime ends (sg_*_ entries only)
    void viterbi_linear(DpBuffer& buf) {
        sat_dispatch_([&]<bool Tr, bool Sat>() { viterbi_linear_impl<Tr, Sat, SGR>(buf); });
    }
    // Tr: each row's penalties and substitution row from the track arrays (the same
    // expressions with the row's values, so equal sets reproduce the untracked fill).
    template <bool Tr, bool Sat, bool SGR = false>
    void viterbi_linear_impl(DpBuffer& buf) {
        banded_fill(buf.H);

        if constexpr (AM != AlignMode::Local) {
            at_<SGR>(buf.H, 0, 0) = 0.0;
            const int bi = border_rows(), bj = border_cols();
            if constexpr (Tr) {
                for (int i = 1; i <= bi; ++i) at_<SGR>(buf.H, i, 0) = tbx0_[static_cast<size_t>(i)];
                if constexpr (AM == AlignMode::Global)
                    for (int j = 1; j <= bj; ++j) at_<SGR>(buf.H, 0, j) = -static_cast<T>(j) * tgea_[0];
            } else {
                for (int i = 1; i <= bi; ++i) at_<SGR>(buf.H, i, 0) = -static_cast<T>(i) * static_cast<T>(params_->gap_extend_b);
                if constexpr (AM == AlignMode::Global)
                    for (int j = 1; j <= bj; ++j) at_<SGR>(buf.H, 0, j) = -static_cast<T>(j) * static_cast<T>(params_->gap_extend_a);
            }
            if constexpr (AM == AlignMode::Glocal) {
                if (sgt_bb_<SGR>()) {   // row 0: a free start at any column
                    for (int j = 0; j <= n_; ++j) at_<SGR>(buf.H, 0, j) = 0.0;
                } else {          // Global's chain along row 0
                    for (int j = 1; j <= bj; ++j)
                        at_<SGR>(buf.H, 0, j) = -static_cast<T>(j) * (Tr ? tgea_[0] : static_cast<T>(params_->gap_extend_a));
                }
                if (sgt_ab_<SGR>())     // column 0: a free start at any row
                    for (int i = 1; i <= m_; ++i) at_<SGR>(buf.H, i, 0) = 0.0;
            }
        } else {
            for (int i = 0; i <= m_; ++i) at_<SGR>(buf.H, i, 0) = 0.0;
            for (int j = 0; j <= n_; ++j) at_<SGR>(buf.H, 0, j) = 0.0;
        }

        best_i_ = 0; best_j_ = 0;
        T best_local = T(0);
        // Row pointers, not rat_<SGR>()/at_<SGR>(): run_viterbi cleared the layout flags, so H is
        // row-major here, and cell_index()'s layout switch inside the loop is dead weight
        // that gcc unswitches and clang does not (clang/gcc 1.77x on this fill).  The
        // gap costs and the substitution row are hoisted per row for the same reason;
        // same operands, same order, so the table is unchanged bit for bit.
        const uint8_t* bcode = b_idx_.data();
        for (int i = 1; i <= m_; ++i) {
            T ge_b_r, ge_a_r;
            const T* srow;
            if constexpr (Tr) {
                ge_b_r = tgeb_[static_cast<size_t>(i)]; ge_a_r = tgea_[static_cast<size_t>(i)];
                srow = blkT_ + static_cast<size_t>(rs_[static_cast<size_t>(i) - 1]) * static_cast<size_t>(nalpha_);
            } else {
                ge_b_r = static_cast<T>(params_->gap_extend_b);   // gap in B (advance i)
                ge_a_r = static_cast<T>(params_->gap_extend_a);   // gap in A (advance j)
                srow = blkT_ + static_cast<size_t>(a_idx_[static_cast<size_t>(i) - 1]) * static_cast<size_t>(nalpha_);
            }
            const T* hp = buf.H.data() + static_cast<size_t>(i - 1) * stride_;
            T*       hc = buf.H.data() + static_cast<size_t>(i) * stride_;
            const int j0 = jlo(i), j1 = jhi(i);
            T rowmax = static_cast<T>(0);   // Local: see local_row_best_
            [[maybe_unused]] T left = hc[j0 - 1];   // the carry in a register (integer Local)
            for (int j = j0; j <= j1; ++j) {
                T v;
                if constexpr (AM == AlignMode::Local && nw_is_int<T>) {
                    // the clamp off the left carry, the same value (see nw_opaque); the carry
                    // a local, not hc[j-1]: with the pin, clang reloaded it from the store
                    // just made (a store-forward on the chain: 0.41x gcc)
                    const T t = std::max<T>(std::max<T>(nw_add_s<Sat, T>(hp[j-1], srow[bcode[static_cast<size_t>(j) - 1]]),
                                                        nw_sub_s<Sat, T>(hp[j], ge_b_r)), static_cast<T>(0));
                    v = std::max<T>(nw_opaque(t), nw_sub_s<Sat, T>(left, ge_a_r));
                    left = v;
                    rowmax = std::max(rowmax, v);
                } else {
                    v = std::max({
                        nw_add_s<Sat, T>(hp[j-1], srow[bcode[static_cast<size_t>(j) - 1]]),
                        nw_sub_s<Sat, T>(hp[j], ge_b_r),
                        nw_sub_s<Sat, T>(hc[j-1], ge_a_r),
                    });
                    if constexpr (AM == AlignMode::Local) {
                        v = std::max(v, static_cast<T>(0));
                        rowmax = std::max(rowmax, v);
                    }
                }
                hc[j] = v;
            }
            if constexpr (AM == AlignMode::Local)
                if (rowmax > best_local) {
                    int j = j0;
                    while (!(hc[j] == rowmax)) ++j;
                    best_local = rowmax; best_i_ = i; best_j_ = j;
                }
        }

        if constexpr (AM == AlignMode::Global)      viterbi_score_ = rat_<SGR>(buf.H, m_, n_);
        else if constexpr (AM == AlignMode::Glocal) { if constexpr (SGR) sg_end_linear_(buf); else glocal_end_linear_(buf); }
        else                                        viterbi_score_ = best_local;
    }

    // TracebackMode::Pointers for linear gaps (Full band): viterbi_linear's fill, in the
    // same precision and the same order, retaining one direction byte per cell (buf.DM,
    // row-major) and two rolling rows instead of H — 1 B/cell against 4 (float32) / 8
    // (double), and no O(m*n) score table at all.  Codes: 0 diagonal, 1 up (gap in B),
    // 2 left (gap in A), 3 stop.  Bit-exact with the H walk, ties included: the max below
    // keeps the FIRST largest of (diag+s, up-ge_b, left-ge_a), exactly as std::max over
    // the initializer list does, and the H walk tests the same three in the same order by
    // equality — so both pick the first largest.  Local: stop where the clamped value is
    // <= 0 (the H walk's stop test); borders stop (Local), go up / left (Global).
    template <bool SGR = false>   // SGR: the semi-global runtime ends (sg_*_ entries only)
    void viterbi_linear_ptr(DpBuffer& buf) {
        sat_dispatch_([&]<bool Tr, bool Sat>() { viterbi_linear_ptr_impl<Tr, Sat, SGR>(buf); });
    }
    template <bool Tr, bool Sat, bool SGR = false>
    void viterbi_linear_ptr_impl(DpBuffer& buf) {
        const size_t st = stride_;
        const size_t dsz = static_cast<size_t>(m_ + 1) * st;
        if (buf.DM.size() < dsz) buf.DM.resize(dsz);
        if (buf.rM.size() < st) { buf.rM.resize(st); buf.qM.resize(st); }
        T* prev = buf.qM.data(); T* cur = buf.rM.data();
        unsigned char* D = buf.DM.data();
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        if constexpr (Tr) ge_a = tgea_[0];
        constexpr bool local = AM == AlignMode::Local;
        // row 0 a free start (Local, Glocal with a free B begin)
        const bool free0 = AM == AlignMode::Local || (AM == AlignMode::Glocal && sgt_bb_<SGR>());
        const bool free_col0 = AM == AlignMode::Glocal && sgt_ab_<SGR>();   // column 0 a free start
        const bool sg_general = AM == AlignMode::Glocal && SGR;
        prev[0] = static_cast<T>(0); D[0] = 3;
        for (int j = 1; j <= n_; ++j) {
            prev[j] = free0 ? static_cast<T>(0) : -static_cast<T>(j) * ge_a;
            D[j] = free0 ? 3 : 2;
        }
        SgEnd sge;
        if (sg_general && sgt_ae_<SGR>() && m_ > 0) sge.offer(0, n_, prev[n_], NINF(), NINF());
        int bi = 0, bj = 0;   // locals: best_i_/best_j_ are members (see below)
        const int n = n_;     // ditto: a member bound is reloaded after every byte store
        T best_local = T(0);
        const unsigned char* __restrict bcode = b_idx_.data();
        for (int i = 1; i <= m_; ++i) {
            unsigned char* __restrict d = D + static_cast<size_t>(i) * st;
            // Locals, not members: the byte stores below may alias anything, so a member
            // read in the loop (subT's blkT_/a_idx_/b_idx_) would be reloaded every cell.
            const T* __restrict prow;
            if constexpr (Tr) {
                prow = blkT_ + static_cast<size_t>(rs_[static_cast<size_t>(i) - 1]) * nalpha_;
                ge_a = tgea_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)];
            } else {
                prow = blkT_ + static_cast<size_t>(a_idx_[static_cast<size_t>(i) - 1]) * nalpha_;
            }
            const T* __restrict pv = prev;
            T* __restrict cv = cur;
            if constexpr (Tr) cv[0] = local ? static_cast<T>(0) : tbx0_[static_cast<size_t>(i)];
            else              cv[0] = local ? static_cast<T>(0) : -static_cast<T>(i) * ge_b;
            d[0] = local ? 3 : 1;
            if (free_col0) { cv[0] = static_cast<T>(0); d[0] = 3; }
            // Two passes, as gcc -O3 splits viterbi_linear's own loop: the carry-free
            // max(diag+s, up-ge_b) and its code vectorize across the row; only
            // max(t, left-ge_a) stays on the serial chain.  One fused loop (the code on
            // the carry) ran 2.6x slower than the H fill; this, ~1.6x (a third pass
            // reading the codes off the values was slower still: 2x).  The values are the
            // same std::max calls in the same order, so bit-exact.
            for (int j = 1; j <= n; ++j) {
                const T d0 = nw_add_s<Sat, T>(pv[j - 1], prow[bcode[j - 1]]);
                const T u = nw_sub_s<Sat, T>(pv[j], ge_b);
                cv[j] = std::max(d0, u);
                d[j] = static_cast<unsigned char>(d0 < u);
            }
            T left = cv[0];
            int hit = 0;
            for (int j = 1; j <= n; ++j) {
                const T t = cv[j], l = nw_sub_s<Sat, T>(left, ge_a);
                T v = std::max(t, l);
                const int tl = t < l;
                unsigned char c = static_cast<unsigned char>(d[j] + tl * (2 - d[j]));
                if constexpr (local) {
                    v = std::max(v, static_cast<T>(0));
#if defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__)
                  if constexpr (std::is_floating_point_v<T>) {
                    // gcc on AArch64 turned every form of the float stop compare into a
                    // branch around the code (out of line, mispredicted where many cells
                    // clamp to 0) and branched on the best cell too: 1.8x clang.  So: stop
                    // where v <= 0, which after the clamp (v >= 0, -0 or NaN) is "the bits
                    // without the sign are 0", an integer test; the best cell as selects,
                    // its row taken once after the row (0.53x).  x86 keeps the plain form:
                    // this one was 5-7 % slower there under both compilers.
                    using U = nw_bits_t<T>;
                    const unsigned z = static_cast<unsigned>((std::bit_cast<U>(v) << 1) == 0);
                    c = static_cast<unsigned char>(c | (3u * z));
                    const bool up = v > best_local;
                    best_local = up ? v : best_local;
                    bj = up ? j : bj;
                    hit |= static_cast<int>(up);
                  } else {   // integer T: the plain form (a `v <= 0` on an int is one compare)
                    c = static_cast<unsigned char>(c | (3u * static_cast<unsigned>(v <= static_cast<T>(0))));
                    if (v > best_local) { best_local = v; bi = i; bj = j; }
                  }
#else
                    // c is 0..2: OR-ing 3 sets the stop code without the branch gcc made
                    c = static_cast<unsigned char>(c | (3u * static_cast<unsigned>(v <= static_cast<T>(0))));
                    if (v > best_local) { best_local = v; bi = i; bj = j; }
#endif
                }
                cv[j] = v; d[j] = c;
                left = v;
            }
            if constexpr (local) bi = hit ? i : bi;   // hit stays 0 on the plain form
            if (sg_general && sgt_ae_<SGR>() && i < m_) sge.offer(i, n_, cur[n_], NINF(), NINF());
            std::swap(prev, cur);
        }
        best_i_ = bi; best_j_ = bj;
        if constexpr (AM == AlignMode::Glocal) {
            if (!sg_general) glocal_end_row_(prev);
            else {
                const T ninf = NINF();
                if (sgt_be_<SGR>()) { for (int j = 0; j <= n_; ++j) sge.offer(m_, j, prev[j], ninf, ninf); }
                else          sge.offer(m_, n_, prev[n_], ninf, ninf);
                sg_take_(sge);
            }
        }
        else viterbi_score_ = local ? best_local : prev[n_];
        pointers_ = true;
    }

    std::vector<std::pair<int,int>> traceback_linear(const DpBuffer& buf) const {
        std::vector<std::pair<int,int>> path;
        walk_linear(buf, [&](int k, int i, int j) { if (k == 0) path.emplace_back(i - 1, j - 1); });
        std::reverse(path.begin(), path.end());
        return path;
    }

    void aligned_linear(const DpBuffer& buf, std::string& a, std::string& b) const {
        walk_linear(buf, [&](int k, int i, int j) {
            if (k == 0)      { a.push_back(sym_a(i)); b.push_back(sym_b(j)); }
            else if (k == 1) { a.push_back(sym_a(i)); b.push_back('-'); }   // gap in B
            else             { a.push_back('-'); b.push_back(sym_b(j)); }   // gap in A
        });
        std::reverse(a.begin(), a.end());
        std::reverse(b.begin(), b.end());
    }

    // With gj: the guide too, from the same walk (guide_j_linear's, move for move).
    template <class Mv = NoMoves>
    void hard_grad_linear(const DpBuffer& buf, AlignParams& grad, std::vector<int>* gj = nullptr,
                          Mv&& mv = Mv{}) const {
        double* gblk = grad_block(grad);
        if (gj) {
            nw_guide_reset(*gj, static_cast<size_t>(m_ + 1));
            (*gj)[0] = 0;
            (*gj)[static_cast<size_t>(m_)] = n_;
            const int i0 = (AM == AlignMode::Global) ? m_ : best_i_;
            (*gj)[static_cast<size_t>(i0)] = (AM == AlignMode::Global) ? n_ : best_j_;
        }
        if (tr_) {
            walk_linear(buf, [&](int k, int i, int j) {
                mv(static_cast<uint8_t>(k));
                if (k == 0) {
                    gblk[sub_off(i, j)] += 1.0;
                    if (gj) (*gj)[static_cast<size_t>(i - 1)] = j - 1;
                } else if (k == 1) {
                    grad_gap(grad, i, AlignParams::kExtendB) -= 1.0;
                    if (gj) (*gj)[static_cast<size_t>(i - 1)] = j;
                } else {
                    grad_gap(grad, i, AlignParams::kExtendA) -= 1.0;
                }
            });
            if (gj) fill_guide_gaps(*gj);
            return;
        }
        walk_linear(buf, [&](int k, int i, int j) {
            mv(static_cast<uint8_t>(k));
            if (k == 0) {
                gblk[sub_off_u(i, j)] += 1.0;
                if (gj) (*gj)[static_cast<size_t>(i - 1)] = j - 1;
            } else if (k == 1) {
                grad.gap_extend_b -= 1.0;   // the score subtracts this penalty
                if (gj) (*gj)[static_cast<size_t>(i - 1)] = j;
            } else {
                grad.gap_extend_a -= 1.0;
            }
        });
        if (gj) fill_guide_gaps(*gj);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Viterbi — Affine gap model
    // ═════════════════════════════════════════════════════════════════════════

    // ── TracebackMode::Pointers: affine Viterbi, scalar reference ─────────────
    //
    // Computes the same DP as viterbi_affine() but retains, instead of three score
    // tables, one byte per cell naming the predecessor each state's forward pass chose,
    // packed `M | X << 2 | Y << 4` (buf.DM).  Scores live in two rolling rows, so the
    // retained footprint is 1 B/cell against 12 (float32) / 24 (double).
    //
    // BIT-EXACTNESS is the whole contract, and it holds for a specific reason: the
    // codes below are produced by the *identical* comparison chain the traceback
    // would otherwise re-derive from the tables — `>=` in M, X, Y order.  Change
    // one `>=` to `>` here and B silently returns a different (still valid)
    // subgradient at ties, which is exactly the defect that disqualified Hirschberg.
    //
    // DM additionally carries code 3 = "VM <= 0 at this cell", which is how Local's
    // `rat(VM,i,j) <= 0` stop survives having no VM table to consult.
    //
    // Borders are recorded too, not just the recurrence interior: the traceback
    // walks column 0 and row 0 (X at (1,0) resolves to M, at (i>1,0) to X), and
    // those cells are border-initialised, never visited by the main loop.
    template <bool SGR = false>   // SGR: the semi-global runtime ends (sg_*_ entries only)
    void viterbi_affine_ptr(DpBuffer& buf) {
        sat_dispatch_([&]<bool Tr, bool Sat>() { viterbi_affine_ptr_impl<Tr, Sat, SGR>(buf); });
    }
    template <bool Tr, bool Sat, bool SGR = false>
    void viterbi_affine_ptr_impl(DpBuffer& buf) {
        T go_a = static_cast<T>(params_->gap_open_a);
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        if constexpr (Tr) { go_a = tgoa_[0]; ge_a = tgea_[0]; }

        const std::size_t stride = stride_;   // row-major, matches cell_index()
        const std::size_t dsz    = static_cast<std::size_t>(m_ + 1) * stride;
        if (buf.DM.size() < dsz) buf.DM.resize(dsz);
        // Per vector, not keyed on rM: viterbi_linear_ptr grows only rM and qM.
        for (auto* r : {&buf.rM, &buf.rX, &buf.rY, &buf.qM, &buf.qX, &buf.qY})
            if (r->size() < stride) r->resize(stride);
        T* pM = buf.qM.data(); T* pX = buf.qX.data(); T* pY = buf.qY.data();  // row i-1
        T* cM = buf.rM.data(); T* cX = buf.rX.data(); T* cY = buf.rY.data();  // row i
        unsigned char* D = buf.DM.data();   // M | X << 2 | Y << 4 per cell

        // Same three-way argmax the traceback runs, in one place so the two cannot drift.
        // Selects between constants on one compare each (the values are finite or -inf,
        // never NaN, so vm >= max(vx, vy) is vm >= vx && vm >= vy): gcc compiled the
        // && / ?: form to branches, mispredicted on real alignments — its scalar pointer
        // fill ran 2-3x slower than clang's selects.
        auto pick = [](T vm, T vx, T vy) -> unsigned char {
            const unsigned char kxy = vx >= vy ? 1 : 2;
            return vm >= std::max(vx, vy) ? static_cast<unsigned char>(0) : kxy;
        };

        // ── row 0 ────────────────────────────────────────────────────────────
        // Glocal with row 0 charged (the semi-global ends without a free B begin): Global's row.
        const bool free_row0 = AM == AlignMode::Local || (AM == AlignMode::Glocal && sgt_bb_<SGR>());
        for (std::size_t j = 0; j <= static_cast<std::size_t>(n_); ++j) {
            if (free_row0) { pM[j] = 0; pX[j] = NINF(); pY[j] = NINF(); }
            else {
                pM[j] = (j == 0) ? static_cast<T>(0) : NINF();
                pX[j] = NINF();
                pY[j] = (j == 0) ? NINF() : -(go_a + static_cast<T>(j) * ge_a);
            }
            // row 0 is a start (M 3, X 0); Y along it extends leftward: (0,1) opens from
            // M(0,0), the rest extend Y.  Glocal: every column a start, no moves along it.
            D[j] = (j <= 1 || free_row0) ? 3 : 3 | 2 << 4;
        }
        // Semi-global: column 0 a free start (A's prefix free); column n's cells ends.
        const bool free_col0 = AM == AlignMode::Glocal && sgt_ab_<SGR>();
        const bool sg_general = AM == AlignMode::Glocal && SGR;
        SgEnd sge;
        if (sg_general && sgt_ae_<SGR>() && m_ > 0) sge.offer(0, n_, pM[n_], pX[n_], pY[n_]);

        best_i_ = 0; best_j_ = 0; best_tbl_ = TBTable::M;
        T best_local = static_cast<T>(0);

        for (int i = 1; i <= m_; ++i) {
            const std::size_t rb = static_cast<std::size_t>(i) * stride;
            const T* srow = nullptr;
            if constexpr (Tr) {
                go_a = tgoa_[static_cast<size_t>(i)]; ge_a = tgea_[static_cast<size_t>(i)];
                go_b = tgob_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)];
                srow = blkT_ + static_cast<size_t>(rs_[static_cast<size_t>(i) - 1]) * static_cast<size_t>(nalpha_);
            }
            // column 0 of this row
            if constexpr (AM == AlignMode::Local) { cM[0] = 0; cX[0] = NINF(); }
            else if constexpr (Tr) { cM[0] = NINF(); cX[0] = tbx0_[static_cast<size_t>(i)]; }
            else { cM[0] = NINF(); cX[0] = -(go_b + static_cast<T>(i) * ge_b); }
            cY[0] = NINF();
            D[rb] = (i <= 1) ? 3 : 3 | 1 << 2;   // M 3, Y 0; X: (1,0) opens from M(0,0), deeper rows extend
            if (free_col0) { cM[0] = 0; cX[0] = NINF(); D[rb] = 3; }   // a start; the walk stops here
            T rowmax = static_cast<T>(0);   // Local: see local_row_best_

            for (int j = 1; j <= n_; ++j) {
                const std::size_t k = static_cast<std::size_t>(j);
                const T dgM = pM[k-1], dgX = pX[k-1], dgY = pY[k-1];
                T m_val;
                if constexpr (Tr) m_val = nw_add_s<Sat, T>(std::max({dgM, dgX, dgY}), srow[b_idx_[k - 1]]);
                else              m_val = nw_add_s<Sat, T>(std::max({dgM, dgX, dgY}), subTu(i, j));
                unsigned char km = pick(dgM, dgX, dgY);

                const T ux = nw_sub_s<Sat>(nw_sub_s<Sat>(pM[k], go_b), ge_b), vx = nw_sub_s<Sat>(pX[k], ge_b), wx = nw_sub_s<Sat>(nw_sub_s<Sat>(pY[k], go_b), ge_b);
                const T x_val = std::max({ux, vx, wx});
                const unsigned char kx = pick(ux, vx, wx);

                const T uy = nw_sub_s<Sat>(nw_sub_s<Sat>(cM[k-1], go_a), ge_a), vy = nw_sub_s<Sat>(nw_sub_s<Sat>(cX[k-1], go_a), ge_a), wy = nw_sub_s<Sat>(cY[k-1], ge_a);
                const T y_val = std::max({uy, vy, wy});
                const unsigned char ky = pick(uy, vy, wy);

                if constexpr (AM == AlignMode::Local) {
                    m_val = std::max(m_val, static_cast<T>(0));
                    rowmax = std::max(rowmax, std::max({m_val, x_val, y_val}));
                    // traceback stops here; km is 0..2, so OR-ing 3 sets 3 (no branch: gcc
                    // branched on the sign, a coin toss on unrelated sequences)
                    km = static_cast<unsigned char>(km | (3u * static_cast<unsigned>(m_val <= static_cast<T>(0))));
                }

                cM[k] = m_val; cX[k] = x_val; cY[k] = y_val;
                D[rb + k] = static_cast<unsigned char>(km | kx << 2 | ky << 4);
            }
            if constexpr (AM == AlignMode::Local)
                if (rowmax > best_local) local_row_best_(cM, cX, cY, 1, rowmax, i, best_local);
            if constexpr (AM == AlignMode::Glocal)
                if (sg_general && sgt_ae_<SGR>() && i < m_) sge.offer(i, n_, cM[n_], cX[n_], cY[n_]);
            std::swap(pM, cM); std::swap(pX, cX); std::swap(pY, cY);
        }

        if constexpr (AM == AlignMode::Global) {
            const std::size_t k = static_cast<std::size_t>(n_);
            const T vm = pM[k], vx = pX[k], vy = pY[k];       // pM is row m_ after the swap
            viterbi_score_ = std::max({vm, vx, vy});
            best_i_ = m_; best_j_ = n_;
            if      (vm >= vx && vm >= vy) best_tbl_ = TBTable::M;
            else if (vx >= vy)             best_tbl_ = TBTable::X;
            else                            best_tbl_ = TBTable::Y;
        } else if constexpr (AM == AlignMode::Glocal) {
            if (!sg_general) glocal_end_rows_(pM, pX, pY);    // row m_ after the swap
            else { sg_offer_last_row_(sge, pM, pX, pY); sg_take_(sge); }
        } else {
            viterbi_score_ = best_local;
        }
        pointers_ = true;
    }

    // ── Hirschberg / Myers-Miller: linear space, no retained tables ───────────
    //
    // Everything below works on a SUB-RECTANGLE of the DP: rows a[i0..i1), columns
    // b[j0..j1), in the sequences' own 0-based coordinates.  Two boundary flags carry
    // the affine state across a cut, and they are the whole reason this is Myers-Miller
    // rather than plain Hirschberg:
    //
    //   in_x   the path is ALREADY inside a gap-in-b run when it enters this block, so
    //          the block's first X move extends (-ge_b) instead of opening (-go_b-ge_b).
    //   out_x  the path is still inside such a run when it leaves.
    //
    // Only X can straddle a row cut.  A Y move stays within its row, and the cut is
    // between rows, so a Y run is wholly on one side of it — which is why there is no
    // in_y/out_y.  Getting this wrong does not crash; it silently charges one extra
    // gap open per crossing, so the score comes out slightly low.  The score assertion
    // in the tests is what actually pins it.
    //
    // A block is entered in one of two states (in_x), so the DP's origin is seeded at
    // whichever of M/X is legal: M[0][0]=0 for a fresh arrival, X[0][0]=0 to continue a
    // run.  That single seed is the entire mechanism.

    // Grow a scratch row vector to hold `n` elements.
    static void hb_fit(typename DpBufferT<T>::TVec& v, std::size_t n) {
        if (v.size() < n) v.resize(n);
    }

    // The leveled striped sweep for this aligner's backend, or null to go scalar.
    // Resolved per sweep rather than cached: it is one predicated load against an
    // O(H*ncols) sweep, and caching it would have to be invalidated on set_kernel().
    // True when this aligner's sweep uses the closed-form prefix-max carry rather than
    // the exact serial one.  Only the SWEEP differs: the recursion, the join, the base
    // case and row 0 are shared, which is why this is a predicate and not a second driver.
    bool hb_pmax() const noexcept { return tb_ == TracebackMode::HirschbergPmax; }

    const LevelKernels* hb_level() const noexcept {
        const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        if (backend == kBackendScalar) return nullptr;
        const LevelKernels& K = level_kernels(backend);
        const TypedKernels<T>& KT = K.template of<T>();
        const bool have = hb_pmax() ? KT.hb_sweep_pmax != nullptr : KT.hb_sweep != nullptr;
        return have ? &K : nullptr;
    }

    // Run one half-sweep through the leveled kernel.  Forward and reverse differ only in
    // the walk direction, so they are the same call with the steps negated.
    void hb_run_level(const LevelKernels& K, DpBuffer& buf, int a_start, int a_step,
                      int b_start, int b_step, int H, int ncols, bool in_x,
                      T* oM, T* oX, T* oY) const {
        HbJob<T> job{}; job.sat = sat_;
        job.a = a_idx_.data(); job.b = b_idx_.data();
        job.blk = blkT_; job.nalpha = nalpha_;
        job.go_a = static_cast<T>(params_->gap_open_a);
        job.ge_a = static_cast<T>(params_->gap_extend_a);
        job.go_b = static_cast<T>(params_->gap_open_b);
        job.ge_b = static_cast<T>(params_->gap_extend_b);
        job.a_start = a_start; job.a_step = a_step;
        job.b_start = b_start; job.b_step = b_step;
        job.H = H; job.ncols = ncols; job.in_x = in_x ? 1 : 0;
        job.buf = &buf;
        job.outM = oM; job.outX = oX; job.outY = oY;
        if (tr_) { hb_reverse_rows_(); fill_track_job_(job.tr, false, 0); }
        const TypedKernels<T>& KT = K.template of<T>();
        if (hb_pmax()) KT.hb_sweep_pmax(job); else KT.hb_sweep(job);
    }

    // Forward sweep of rows (i0, i1], keeping two rolling rows.  On return the three
    // out-pointers hold row i1 of the block, indexed by column offset c = j - j0.
    // Costs (i1-i0)*(j1-j0) cells and O(j1-j0) memory: nothing is retained.
    //
    // Pmax = true swaps the VY carry for the closed-form prefix max — see the long note
    // in hb_kernel_impl.inl.  `rmp` then holds the gap ramp k*ge_a for k = 0..(j1-j0),
    // precomputed by the caller.  It is a LOAD and not a multiply on purpose: an
    // adjacent multiply would let the compiler contract `g + k*ge_a` into an FMA, which
    // rounds once instead of twice and would make this reference disagree with the simd
    // kernel on any -mfma level.  Row 0 stays exact in both variants.
    // Tracked: row r reads its own penalties (hb_go_a etc.) and substitution row, and the
    // pmax ramp is that row's (`rmp` then a scratch of W+1 the sweep refills per row).
    template <bool Pmax = false, bool Sat>
    void hb_fwd(int i0, int i1, int j0, int j1, bool in_x,
                T* pM, T* pX, T* pY, T* cM, T* cX, T* cY,
                T*& oM, T*& oX, T*& oY, const T* rmp = nullptr) const {
        T go_a = hb_go_a(i0), ge_a = hb_ge_a(i0);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        const int W = j1 - j0;

        // Row i0: the block's origin, then Y moves rightward along it.
        pM[0] = in_x ? NINF() : static_cast<T>(0);
        // An inherited X run (in_x) may only CONTINUE: the origin feeds nothing but the
        // first row's column-0 X (below) — see hb_solve's note on boundary states.
        pX[0] = NINF();
        pY[0] = NINF();
        for (int c = 1; c <= W; ++c) {
            pM[c] = NINF();
            pX[c] = NINF();
            pY[c] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(pM[c-1], go_a), ge_a), nw_sub_s<Sat>(nw_sub_s<Sat>(pX[c-1], go_a), ge_a), nw_sub_s<Sat>(pY[c-1], ge_a)});
        }

        T* rr = const_cast<T*>(rmp);
        for (int r = i0 + 1; r <= i1; ++r) {
            if (tr_) {
                go_a = hb_go_a(r); ge_a = hb_ge_a(r); go_b = hb_go_b(r, false); ge_b = hb_ge_b(r, false);
                if constexpr (Pmax) for (int k = 0; k <= W; ++k) rr[k] = static_cast<T>(k) * ge_a;
            }
            cM[0] = NINF();
            cX[0] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(pM[0], go_b), ge_b), nw_sub_s<Sat>(pX[0], ge_b), nw_sub_s<Sat>(nw_sub_s<Sat>(pY[0], go_b), ge_b)});
            if (in_x && r == i0 + 1) cX[0] = nw_sub_s<Sat>(static_cast<T>(0), ge_b);   // the run continues
            cY[0] = NINF();
            // The running prefix max over Q[k] = g[k] + k*ge_a, seeded with the column-0
            // border folded in as k = -1.  Unused (and cold) when Pmax is false.
            T P = nw_sub_s<Sat>(cY[0], ge_a);
            for (int c = 1; c <= W; ++c) {
                // subT is 1-based over the full sequences; row r consumes a[r-1].
                cM[c] = nw_add_s<Sat, T>(std::max({pM[c-1], pX[c-1], pY[c-1]}), tr_ ? subT(r, j0 + c) : subTu(r, j0 + c));
                cX[c] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(pM[c], go_b), ge_b), nw_sub_s<Sat>(pX[c], ge_b), nw_sub_s<Sat>(nw_sub_s<Sat>(pY[c], go_b), ge_b)});
                if constexpr (Pmax) {
                    // g[k] for k = c-1.  Max-then-subtract mirrors the kernel's `ov`
                    // exactly (subtracting a common value is order-preserving, so this is
                    // bit-identical to the three-way form the exact branch uses).
                    const T g = nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(cM[c-1], cX[c-1]), go_a), ge_a);
                    P = std::max<T>(nw_add_s<Sat>(g, rmp[c-1]), P);
                    cY[c] = nw_sub_s<Sat>(P, rmp[c-1]);
                } else {
                    cY[c] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(cM[c-1], go_a), ge_a), nw_sub_s<Sat>(nw_sub_s<Sat>(cX[c-1], go_a), ge_a), nw_sub_s<Sat>(cY[c-1], ge_a)});
                }
            }
            std::swap(pM, cM); std::swap(pX, cX); std::swap(pY, cY);
        }
        oM = pM; oX = pX; oY = pY;      // after the last swap, p holds row i1
    }

    // Reverse sweep of rows [i0, i1), the mirror image of hb_fwd: it aligns the SUFFIX
    // a[r..i1) with b[.. j1), so on return oS[c] is the best score of aligning
    // a[i0..i1) with b[(j0+c)..j1) given the block's FIRST forward move has type S.
    // out_x seeds the far end exactly as in_x seeds the near one.
    // Tracked: the mirror's rows (see hb_reverse_rows_) — reversed row r (consuming a[r])
    // holds DP row r's gaps in A and DP row r+1's rewritten vertical move.
    template <bool Pmax = false, bool Sat>
    void hb_rev(int i0, int i1, int j0, int j1, bool out_x,
                T* pM, T* pX, T* pY, T* cM, T* cX, T* cY,
                T*& oM, T*& oX, T*& oY, const T* rmp = nullptr) const {
        T go_a = hb_go_a(i1), ge_a = hb_ge_a(i1);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        const int W = j1 - j0;

        // Reversed column offset d = j1 - j, so d grows leftward from the block's end.
        pM[0] = out_x ? NINF() : static_cast<T>(0);
        // A run continuing past the corner (out_x) must ENTER it vertically: the corner
        // feeds nothing but the first reversed row's column-0 X (below).
        pX[0] = NINF();
        pY[0] = NINF();
        for (int d = 1; d <= W; ++d) {
            pM[d] = NINF();
            pX[d] = NINF();
            pY[d] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(pM[d-1], go_a), ge_a), nw_sub_s<Sat>(nw_sub_s<Sat>(pX[d-1], go_a), ge_a), nw_sub_s<Sat>(pY[d-1], ge_a)});
        }

        T* rr = const_cast<T*>(rmp);
        for (int r = i1 - 1; r >= i0; --r) {
            if (tr_) {
                go_a = hb_go_a(r); ge_a = hb_ge_a(r); go_b = hb_go_b(r + 1, true); ge_b = hb_ge_b(r + 1, true);
                if constexpr (Pmax) for (int k = 0; k <= W; ++k) rr[k] = static_cast<T>(k) * ge_a;
            }
            cM[0] = NINF();
            cX[0] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(pM[0], go_b), ge_b), nw_sub_s<Sat>(pX[0], ge_b), nw_sub_s<Sat>(nw_sub_s<Sat>(pY[0], go_b), ge_b)});
            if (out_x && r == i1 - 1) cX[0] = nw_sub_s<Sat>(static_cast<T>(0), ge_b);   // enters the corner vertically
            cY[0] = NINF();
            T P = nw_sub_s<Sat>(cY[0], ge_a);
            for (int d = 1; d <= W; ++d) {
                // Mirrored diagonal: this step pairs a[r] with b[j1-d], i.e. subT(r+1, j1-d+1).
                cM[d] = nw_add_s<Sat, T>(std::max({pM[d-1], pX[d-1], pY[d-1]}), tr_ ? subT(r + 1, j1 - d + 1) : subTu(r + 1, j1 - d + 1));
                cX[d] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(pM[d], go_b), ge_b), nw_sub_s<Sat>(pX[d], ge_b), nw_sub_s<Sat>(nw_sub_s<Sat>(pY[d], go_b), ge_b)});
                if constexpr (Pmax) {
                    const T g = nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(cM[d-1], cX[d-1]), go_a), ge_a);
                    P = std::max<T>(nw_add_s<Sat>(g, rmp[d-1]), P);
                    cY[d] = nw_sub_s<Sat>(P, rmp[d-1]);
                } else {
                    cY[d] = std::max({nw_sub_s<Sat>(nw_sub_s<Sat>(cM[d-1], go_a), ge_a), nw_sub_s<Sat>(nw_sub_s<Sat>(cX[d-1], go_a), ge_a), nw_sub_s<Sat>(cY[d-1], ge_a)});
                }
            }
            std::swap(pM, cM); std::swap(pX, cX); std::swap(pY, cY);
        }
        oM = pM; oX = pX; oY = pY;
    }

    // Base case: a block short enough to solve outright.  This is the Pointers fill,
    // restricted to the sub-rectangle and seeded by in_x/out_x, recording one direction
    // byte per cell per state and walking them back.  Appends the block's moves to hops_
    // in forward order.  Memory is 3*(rows+1)*(cols+1) bytes, bounded by hb_cutoff_.
    // The leveled base-case kernel for this backend, or null to go scalar.  Registered
    // together with hb_sweep, but checked separately so a partially-populated level table
    // cannot dispatch one without the other.
    const LevelKernels* hb_base_level() const noexcept {
        const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        if (backend == kBackendScalar) return nullptr;
        const LevelKernels& K = level_kernels(backend);
        return K.template of<T>().hb_base ? &K : nullptr;
    }

    // Vectorized base case: the striped kernel fills buf.hbD (packed codes, striped)
    // and returns seg/width + the final-cell scores; the walk-back below reads them
    // striped.  Bit-identical to the scalar fill, so which one runs is a speed choice.
    void hb_base_striped_run(const LevelKernels& K, DpBuffer& buf,
                             int i0, int i1, int j0, int j1, bool in_x, bool out_x) {
        const int H = i1 - i0, NC = j1 - j0;
        HbBaseJob<T> job{}; job.sat = sat_;
        job.a = a_idx_.data(); job.b = b_idx_.data();
        job.blk = blkT_; job.nalpha = nalpha_;
        job.go_a = static_cast<T>(params_->gap_open_a);
        job.ge_a = static_cast<T>(params_->gap_extend_a);
        job.go_b = static_cast<T>(params_->gap_open_b);
        job.ge_b = static_cast<T>(params_->gap_extend_b);
        job.a_start = i0; job.a_step = 1;      // row r=1..H consumes a[i0 + (r-1)]
        job.b_start = j0; job.b_step = 1;      // col c=1..NC pairs   b[j0 + (c-1)]
        job.H = H; job.ncols = NC; job.in_x = in_x ? 1 : 0; job.buf = &buf;
        if (tr_) fill_track_job_(job.tr, false, 0);
        K.template of<T>().hb_base(job);

        // Striped walk-back over buf.hbD.  Column c lives at slot (c==0 ? 0 : W+scol(c)).
        const int seg = job.seg, Wl = job.width;
        const std::size_t rowsz = (std::size_t)(seg + 1) * Wl;
        const std::size_t off   = (std::size_t)Wl;
        const unsigned char* D = buf.hbD.data();   // M | X << 2 | Y << 4
        auto idx = [&](int r, int c) -> std::size_t {
            return (std::size_t)r * rowsz + (c == 0 ? 0 : off + (std::size_t)((c - 1) % seg) * Wl + (c - 1) / seg);
        };
        int r = H, c = NC;
        TBTable tbl;
        if (out_x) tbl = TBTable::X;
        else tbl = (job.fM >= job.fX && job.fM >= job.fY) ? TBTable::M
                 : ((job.fX >= job.fY) ? TBTable::X : TBTable::Y);
        const std::size_t first = hops_.size();
        while (r > 0 || c > 0) {
            const unsigned char p = D[idx(r, c)];
            unsigned char code;
            if (tbl == TBTable::M)      { code = p & 3;        hops_.push_back(0); --r; --c; }
            else if (tbl == TBTable::X) { code = (p >> 2) & 3; hops_.push_back(1); --r; }
            else                        { code = p >> 4;       hops_.push_back(2); --c; }
            tbl = (code == 1) ? TBTable::X : (code == 2 ? TBTable::Y : TBTable::M);
        }
        std::reverse(hops_.begin() + static_cast<std::ptrdiff_t>(first), hops_.end());
    }

    template <bool Sat>
    void hb_base(DpBuffer& buf, int i0, int i1, int j0, int j1,
                 bool in_x, bool out_x) {
        T go_a = hb_go_a(i0), ge_a = hb_ge_a(i0);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        const int H = i1 - i0, W = j1 - j0;
        if (H == 0 && W == 0) return;
        if (const LevelKernels* K = hb_base_level()) {
            hb_base_striped_run(*K, buf, i0, i1, j0, j1, in_x, out_x);
            return;
        }

        const std::size_t stride = static_cast<std::size_t>(W) + 1;
        hb_fit_b(buf.hbD, static_cast<std::size_t>(H + 1) * stride);
        unsigned char* D = buf.hbD.data();   // M | X << 2 | Y << 4, as the striped kernel's
        auto pack = [](unsigned km, unsigned kx, unsigned ky) {
            return static_cast<unsigned char>(km | kx << 2 | ky << 4);
        };

        // Score rows: two rolling is not enough here because Y reads the current row,
        // but M/X read only the row above — the same shape as the Pointers fill.
        hb_fit(buf.hfa, stride); hb_fit(buf.hfb, stride); hb_fit(buf.hfc, stride);
        hb_fit(buf.hfd, stride); hb_fit(buf.hfe, stride); hb_fit(buf.hff, stride);
        T* pM = buf.hfa.data(); T* pX = buf.hfb.data(); T* pY = buf.hfc.data();
        T* cM = buf.hfd.data(); T* cX = buf.hfe.data(); T* cY = buf.hff.data();

        auto pick = [](T vm, T vx, T vy) -> unsigned char {
            if (vm >= vx && vm >= vy) return 0;
            return (vx >= vy) ? 1 : 2;
        };

        pM[0] = in_x ? NINF() : static_cast<T>(0);
        pX[0] = NINF();   // in_x: only the first row's column-0 X continues it
        pY[0] = NINF();
        D[0] = pack(3, 3, 3);
        for (int c = 1; c <= W; ++c) {
            pM[c] = NINF();
            pX[c] = NINF();
            const T uy = nw_sub_s<Sat>(nw_sub_s<Sat>(pM[c-1], go_a), ge_a), vy = nw_sub_s<Sat>(nw_sub_s<Sat>(pX[c-1], go_a), ge_a), wy = nw_sub_s<Sat>(pY[c-1], ge_a);
            pY[c] = std::max({uy, vy, wy});
            D[c] = pack(3, 3, pick(uy, vy, wy));
        }

        for (int r = 1; r <= H; ++r) {
            const std::size_t rb = static_cast<std::size_t>(r) * stride;
            if (tr_) {
                go_a = hb_go_a(i0 + r); ge_a = hb_ge_a(i0 + r);
                go_b = hb_go_b(i0 + r, false); ge_b = hb_ge_b(i0 + r, false);
            }
            const T ux0 = nw_sub_s<Sat>(nw_sub_s<Sat>(pM[0], go_b), ge_b), vx0 = nw_sub_s<Sat>(pX[0], ge_b), wx0 = nw_sub_s<Sat>(nw_sub_s<Sat>(pY[0], go_b), ge_b);
            cM[0] = NINF();
            cX[0] = std::max({ux0, vx0, wx0});
            cY[0] = NINF();
            D[rb] = pack(3, pick(ux0, vx0, wx0), 3);
            if (in_x && r == 1) { cX[0] = nw_sub_s<Sat>(static_cast<T>(0), ge_b); D[rb] = pack(3, 1, 3); }   // continues the run
            for (int c = 1; c <= W; ++c) {
                const T dgM = pM[c-1], dgX = pX[c-1], dgY = pY[c-1];
                cM[c] = nw_add_s<Sat, T>(std::max({dgM, dgX, dgY}), tr_ ? subT(i0 + r, j0 + c) : subTu(i0 + r, j0 + c));
                const T ux = nw_sub_s<Sat>(nw_sub_s<Sat>(pM[c], go_b), ge_b), vx = nw_sub_s<Sat>(pX[c], ge_b), wx = nw_sub_s<Sat>(nw_sub_s<Sat>(pY[c], go_b), ge_b);
                cX[c] = std::max({ux, vx, wx});
                const T uy = nw_sub_s<Sat>(nw_sub_s<Sat>(cM[c-1], go_a), ge_a), vy = nw_sub_s<Sat>(nw_sub_s<Sat>(cX[c-1], go_a), ge_a), wy = nw_sub_s<Sat>(cY[c-1], ge_a);
                cY[c] = std::max({uy, vy, wy});
                D[rb + c] = pack(pick(dgM, dgX, dgY), pick(ux, vx, wx), pick(uy, vy, wy));
            }
            std::swap(pM, cM); std::swap(pX, cX); std::swap(pY, cY);
        }

        // Where does the block end?  out_x forces X; otherwise take the best of the three.
        int r = H, c = W;
        TBTable tbl;
        if (out_x) tbl = TBTable::X;
        else {
            const T vm = pM[W], vx = pX[W], vy = pY[W];
            tbl = (vm >= vx && vm >= vy) ? TBTable::M : ((vx >= vy) ? TBTable::X : TBTable::Y);
        }

        // Walk back, emitting moves; reverse at the end since we produce them backwards.
        const std::size_t first = hops_.size();
        while (r > 0 || c > 0) {
            const unsigned char p = D[static_cast<std::size_t>(r) * stride + static_cast<std::size_t>(c)];
            unsigned char code;
            if (tbl == TBTable::M)      { code = p & 3;        hops_.push_back(0); --r; --c; }
            else if (tbl == TBTable::X) { code = (p >> 2) & 3; hops_.push_back(1); --r; }
            else                        { code = p >> 4;       hops_.push_back(2); --c; }
            tbl = (code == 1) ? TBTable::X : (code == 2 ? TBTable::Y : TBTable::M);
        }
        std::reverse(hops_.begin() + static_cast<std::ptrdiff_t>(first), hops_.end());
    }

    static void hb_fit_b(BVec& v, std::size_t n) { if (v.size() < n) v.resize(n); }

    // One half-sweep, simd if this backend has a kernel and scalar otherwise, writing its
    // final row contiguously into (oM,oX,oY).  The two are bit-identical by construction
    // — same operations, same order, same left-association — so which one runs is a
    // speed decision and never a correctness one, exactly as with the Viterbi backends.
    template <bool Sat>
    void hb_half(DpBuffer& buf, bool reverse, int i0, int i1, int j0, int j1,
                 bool flag, T* oM, T* oX, T* oY) {
        const int H = i1 - i0, NC = j1 - j0;
        if (const LevelKernels* K = hb_level()) {
            if (reverse) hb_run_level(*K, buf, i1 - 1, -1, j1 - 1, -1, H, NC, flag, oM, oX, oY);
            else         hb_run_level(*K, buf, i0,     +1, j0,     +1, H, NC, flag, oM, oX, oY);
            return;
        }
        T *sM, *sX, *sY;
        if (tr_) hb_reverse_rows_();
        if (hb_pmax()) {
            // The ramp, contiguous: rmp[k] = k*ge_a.  Same scalar multiply of the same
            // exactly-representable integer the striped kernel uses for the same absolute
            // column k, so the two agree to the bit — and built here, outside the row
            // loop, so the carry loop below contains no multiply to contract into an FMA.
            // (Tracked: hb_fwd / hb_rev rebuild it per row, before the row's loop.)
            const T ge_a = static_cast<T>(params_->gap_extend_a);
            hb_fit(buf.hramp, static_cast<std::size_t>(NC) + 1);
            T* rmp = buf.hramp.data();
            for (int k = 0; k <= NC; ++k) rmp[k] = static_cast<T>(k) * ge_a;
            if (reverse)
                hb_rev<true, Sat>(i0, i1, j0, j1, flag,
                             buf.hfa.data(), buf.hfb.data(), buf.hfc.data(),
                             buf.hfd.data(), buf.hfe.data(), buf.hff.data(), sM, sX, sY, rmp);
            else
                hb_fwd<true, Sat>(i0, i1, j0, j1, flag,
                             buf.hfa.data(), buf.hfb.data(), buf.hfc.data(),
                             buf.hfd.data(), buf.hfe.data(), buf.hff.data(), sM, sX, sY, rmp);
        } else if (reverse)
            hb_rev<false, Sat>(i0, i1, j0, j1, flag,
                   buf.hfa.data(), buf.hfb.data(), buf.hfc.data(),
                   buf.hfd.data(), buf.hfe.data(), buf.hff.data(), sM, sX, sY);
        else
            hb_fwd<false, Sat>(i0, i1, j0, j1, flag,
                   buf.hfa.data(), buf.hfb.data(), buf.hfc.data(),
                   buf.hfd.data(), buf.hfe.data(), buf.hff.data(), sM, sX, sY);
        std::copy(sM, sM + NC + 1, oM);
        std::copy(sX, sX + NC + 1, oX);
        std::copy(sY, sY + NC + 1, oY);
    }

    // The recursion.  Splits the block's rows in half, sweeps to the split row from both
    // ends, and joins the two halves to find the column the optimal path crosses at.
    template <bool Sat>
    void hb_solve(DpBuffer& buf, int i0, int i1, int j0, int j1, bool in_x, bool out_x) {
        const int H = i1 - i0, W = j1 - j0;
        if (H <= hb_cutoff_) { hb_base<Sat>(buf, i0, i1, j0, j1, in_x, out_x); return; }

        const int p = i0 + H / 2;
        const std::size_t stride = static_cast<std::size_t>(W) + 1;
        hb_fit(buf.hfa, stride); hb_fit(buf.hfb, stride); hb_fit(buf.hfc, stride);
        hb_fit(buf.hfd, stride); hb_fit(buf.hfe, stride); hb_fit(buf.hff, stride);
        hb_fit(buf.hra, stride); hb_fit(buf.hrb, stride); hb_fit(buf.hrc, stride);
        hb_fit(buf.hrd, stride); hb_fit(buf.hre, stride); hb_fit(buf.hrf, stride);
        hb_fit(buf.hsM, stride); hb_fit(buf.hsX, stride); hb_fit(buf.hsY, stride);

        // Both halves land in their own contiguous output rows — hs* for the forward,
        // hr{a,b,c} for the reverse — so the two never contend for scratch and the
        // simd and scalar paths deliver their results in the same place.
        hb_half<Sat>(buf, false, i0, p, j0, j1, in_x,
                buf.hsM.data(), buf.hsX.data(), buf.hsY.data());
        const T* FM = buf.hsM.data(); const T* FX = buf.hsX.data(); const T* FY = buf.hsY.data();

        hb_half<Sat>(buf, true, p, i1, j0, j1, out_x,
                buf.hra.data(), buf.hrb.data(), buf.hrc.data());
        const T* rM = buf.hra.data(); const T* rX = buf.hrb.data(); const T* rY = buf.hrc.data();

        // Join.  For each crossing column c the prefix ends in some state and the suffix
        // begins in some state; every combination is a legal path, so the plain sum over
        // the best of each is admissible.  The one case that is NOT a plain sum is an X
        // run straddling the cut: both halves then charge the open, so one -go_b is
        // refunded.  That refund is strictly positive, so taking the max over both forms
        // picks it automatically wherever it applies.
        //
        // Boundary states are STRICT, and must be for the join's values to be achievable:
        // in_x means the block's path LEAVES its origin by a vertical move continuing the
        // inherited run, out_x that it ENTERS its far corner by one.  The sweeps used to seed
        // the X state at the origin / corner instead, which also let the inherited state
        // feed a diagonal or a horizontal move there — so a half promised more than its
        // solver (whose base case ends strictly in X) could deliver, and the shortfall
        // compounded up the recursion: up to 4.8 below the optimum at float32, 3.5 at
        // double, on random pairs at small hb_cutoff (fixed 2026-10-09).  Now the origin /
        // corner is unreachable and the first swept row's column 0 is seeded 0 - ge_b.
        // Tracked: the open refunded is that of the first row below the cut, DP row p+1
        // (see hb_reverse_rows_).
        const T go_b = tr_ ? tgob_[static_cast<size_t>(p) + 1] : static_cast<T>(params_->gap_open_b);
        T best = NINF();
        int cstar = 0;
        bool span = false;
        for (int c = 0; c <= W; ++c) {
            const int d = W - c;                       // reverse sweep is indexed leftward
            const T f = std::max({FM[c], FX[c], FY[c]});
            const T g = std::max({rM[d], rX[d], rY[d]});
            const T plain = nw_add_s<Sat>(f, g);
            if (plain > best) { best = plain; cstar = c; span = false; }
            if (FX[c] > NINF() && rX[d] > NINF()) {
                const T joined = nw_add_s<Sat>(nw_add_s<Sat>(FX[c], rX[d]), go_b);
                if (joined > best) { best = joined; cstar = c; span = true; }
            }
        }

        const int jstar = j0 + cstar;
        hb_solve<Sat>(buf, i0, p, j0, jstar, in_x, span);
        hb_solve<Sat>(buf, p, i1, jstar, j1, span, out_x);
    }

    // Entry point: recover the whole path, then read the score back off it.  The score is
    // recomputed from the path rather than taken from the join, which is a genuine check
    // and not bookkeeping — if the affine boundary handling were wrong the two would
    // disagree, and the tests compare this score against the other tracebacks'.
    template <bool Sat>
    void viterbi_affine_hirschberg(DpBuffer& buf) {
        hops_.clear();
        hops_.reserve(static_cast<std::size_t>(m_ + n_));
        hb_solve<Sat>(buf, 0, m_, 0, n_, false, false);

        // Replay for the score.  Also fixes best_i_/best_j_/best_tbl_, which the shared
        // accessors still expect even though no table backs them here.
        //
        // Accumulate in T, not double.  The DP's own score is the path's prefix sum with
        // a rounding at every step; replaying in double instead rounds nowhere and lands
        // 1e-3 away under T=float — small, but enough to make "does Hirschberg agree with
        // pointers" untestable by exact comparison, which is the one question worth asking
        // of it.  Same precision, same order, same operations: identical paths now give
        // identical scores to the bit, so any difference that remains is a real one.
        T s = static_cast<T>(0);
        int i = 0, j = 0;
        unsigned char prev = 3;                     // 3 = no previous move
        for (unsigned char op : hops_) {
            if (op == 0) { ++i; ++j; s += subT(i, j); }
            else if (op == 1) {
                ++i;   // a gap in B is charged by the row it enters
                if (prev != 1) s -= row_go_b(i);
                s -= row_ge_b(i);
            } else {
                if (prev != 2) s -= row_go_a(i);
                s -= row_ge_a(i); ++j;
            }
            prev = op;
        }
        viterbi_score_ = s;
        best_i_ = m_; best_j_ = n_;
        best_tbl_ = hops_.empty() ? TBTable::M
                  : (hops_.back() == 1 ? TBTable::X
                     : (hops_.back() == 2 ? TBTable::Y : TBTable::M));
        hirschberg_ = true;
    }

    // ── Local (Smith-Waterman) linear space: endpoint scans + a global box ─────
    //
    // The leveled endpoint-scan kernel for this backend, or null to go scalar — the
    // twin of hb_level()/hb_base_level().
    const LevelKernels* hb_scan_level() const noexcept {
        const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        if (backend == kBackendScalar) return nullptr;
        const LevelKernels& K = level_kernels(backend);
        return K.template of<T>().hb_scan ? &K : nullptr;
    }

    // Run one endpoint scan over the sub-rectangle rows [i0, i1), cols [j0, j1): simd if
    // this backend has the kernel, scalar otherwise.  `local` picks clamped-SW (forward
    // end cell) vs unclamped global-suffix (reverse start cell); `reverse` negates the
    // walk.  Reports the best cell in BLOCK-1-based coords (row 1..H, col 1..NC) and its
    // score.  The two paths are bit-identical by construction — same recurrence, same
    // topmost/leftmost tie-break — so which runs is a speed choice, exactly as elsewhere.
    template <bool Sat>
    void hb_scan(DpBuffer& buf, bool local, bool reverse, int i0, int i1, int j0, int j1,
                 T& best, int& bi, int& bj, int glocal = 0) {
        const int H = i1 - i0, NC = j1 - j0;
        const LevelKernels* K = (glocal && (H == 0 || NC == 0)) ? nullptr : hb_scan_level();
        if (K) {
            HbScanJob<T> job{}; job.sat = sat_;
            job.a = a_idx_.data(); job.b = b_idx_.data();
            job.blk = blkT_; job.nalpha = nalpha_;
            job.go_a = static_cast<T>(params_->gap_open_a);
            job.ge_a = static_cast<T>(params_->gap_extend_a);
            job.go_b = static_cast<T>(params_->gap_open_b);
            job.ge_b = static_cast<T>(params_->gap_extend_b);
            if (reverse) { job.a_start = i1 - 1; job.a_step = -1; job.b_start = j1 - 1; job.b_step = -1; }
            else         { job.a_start = i0;     job.a_step = +1; job.b_start = j0;     job.b_step = +1; }
            job.H = H; job.ncols = NC; job.local = local ? 1 : 0;
            job.pmax = hb_pmax() ? 1 : 0;
            job.glocal = glocal;
            job.buf = &buf;
            if (tr_) { hb_reverse_rows_(); fill_track_job_(job.tr, false, 0); }
            K->template of<T>().hb_scan(job);
            best = job.best; bi = job.best_i; bj = job.best_j;
            return;
        }
        hb_scan_scalar<Sat>(buf, local, reverse, i0, i1, j0, j1, best, bi, bj, glocal);
    }

    // Scalar reference endpoint scan.  Rolling rows only; the borders and the M-clamp
    // switch on `local`, the walk direction on `reverse`.  The argmax is topmost-row /
    // leftmost-column, strict > — the SAME tie-break the simd kernel uses, so the two
    // agree to the bit (the property NWGRAD_ISA relies on).
    //
    // Glocal (`glocal` 1 / 2, `local` false): only the block's LAST row is a candidate,
    // column 0 included, the first column holding the row's maximum.  1 = the forward
    // end scan: row 0 a free start (M = 0 at every column, no Y), column 0 the charged
    // chain.  2 = the reverse start scan from the end cell (Global's borders); its last
    // row is DP row 0, where a path may only leave by a diagonal or a vertical move, so
    // the Y state is not a candidate there.
    template <bool Sat>
    void hb_scan_scalar(DpBuffer& buf, bool local, bool reverse, int i0, int i1, int j0, int j1,
                        T& best, int& bi, int& bj, int glocal = 0) {
        const int H = i1 - i0, NC = j1 - j0;
        best = static_cast<T>(0); bi = 0; bj = 0;
        if (glocal && H == 0) {   // no rows: the block's row 0 is its last
            if (glocal == 1) return;                       // the free start: 0 at column 0
            best = static_cast<T>(0); return;             // reverse: start at the end cell
        }
        if (H == 0 || (NC == 0 && !glocal)) return;
        if (tr_) hb_reverse_rows_();
        // Tracked: the rows as the leveled scan reads them (HbRows): forward, row t's
        // cells are DP row a[t]+1; reverse (the mirror), DP row a[t], with the rewritten
        // vertical moves; the block's row 0 is DP row i0 forward, i1 reverse.
        T go_a = hb_go_a(reverse ? i1 : i0), ge_a = hb_ge_a(reverse ? i1 : i0);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        const int a_start = reverse ? i1 - 1 : i0, a_step = reverse ? -1 : +1;
        const int b_start = reverse ? j1 - 1 : j0, b_step = reverse ? -1 : +1;

        const std::size_t stride = static_cast<std::size_t>(NC) + 1;
        hb_fit(buf.hfa, stride); hb_fit(buf.hfb, stride); hb_fit(buf.hfc, stride);
        hb_fit(buf.hfd, stride); hb_fit(buf.hfe, stride); hb_fit(buf.hff, stride);
        T* pM = buf.hfa.data(); T* pX = buf.hfb.data(); T* pY = buf.hfc.data();
        T* cM = buf.hfd.data(); T* cX = buf.hfe.data(); T* cY = buf.hff.data();
        // Pmax: the closed-form carry, as hb_scan_impl<..., true> (the ramp loaded, k*ge_a).
        const bool pmax = hb_pmax();
        if (pmax) hb_fit(buf.hramp, stride);
        T* rmp = buf.hramp.data();
        if (pmax) for (int k = 0; k < NC; ++k) rmp[k] = static_cast<T>(k) * ge_a;

        // Row 0.  Local: M = 0 for every column (fresh start anywhere).  Global: the
        // Y-gap-open series, so the reverse pass computes the suffixes' global alignment.
        pM[0] = static_cast<T>(0); pX[0] = NINF(); pY[0] = NINF();
        for (int c = 1; c <= NC; ++c) {
            if (local || glocal == 1) { pM[c] = static_cast<T>(0); pX[c] = NINF(); pY[c] = NINF(); }
            else {
                pM[c] = NINF(); pX[c] = NINF();
                pY[c] = std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(pM[c-1], pX[c-1]), go_a), ge_a), nw_sub_s<Sat>(pY[c-1], ge_a));
            }
        }

        T gbest = glocal ? NINF() : static_cast<T>(0); int gi = 0, gj = 0;
        for (int t = 0; t < H; ++t) {
            const int arow = a_start + t * a_step;                 // 0-based sequence row
            if (tr_) {
                const int hr = reverse ? arow : arow + 1;
                go_a = hb_go_a(hr); ge_a = hb_ge_a(hr);
                go_b = hb_go_b(arow + 1, reverse); ge_b = hb_ge_b(arow + 1, reverse);
                if (pmax) for (int k = 0; k < NC; ++k) rmp[k] = static_cast<T>(k) * ge_a;
            }
            cM[0] = local ? static_cast<T>(0) : NINF();
            cX[0] = std::max(std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(pM[0], go_b), ge_b), nw_sub_s<Sat>(pX[0], ge_b)), nw_sub_s<Sat>(nw_sub_s<Sat>(pY[0], go_b), ge_b));
            cY[0] = NINF();
            T P = nw_sub_s<Sat>(cY[0], ge_a);   // Pmax: the running prefix max, the border as its seed
            for (int c = 1; c <= NC; ++c) {
                const int bcol = b_start + (c - 1) * b_step;       // 0-based sequence col
                T m = nw_add_s<Sat, T>(std::max({pM[c-1], pX[c-1], pY[c-1]}), tr_ ? subT(arow + 1, bcol + 1) : subTu(arow + 1, bcol + 1));
                if (local) m = std::max(m, static_cast<T>(0));
                const T x = std::max(std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(pM[c], go_b), ge_b), nw_sub_s<Sat>(pX[c], ge_b)), nw_sub_s<Sat>(nw_sub_s<Sat>(pY[c], go_b), ge_b));
                T y;
                if (pmax) {
                    const T g = nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(cM[c-1], cX[c-1]), go_a), ge_a);
                    P = std::max<T>(nw_add_s<Sat>(g, rmp[c-1]), P);
                    y = nw_sub_s<Sat>(P, rmp[c-1]);
                } else {
                    y = std::max(std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(cM[c-1], go_a), ge_a), nw_sub_s<Sat>(nw_sub_s<Sat>(cX[c-1], go_a), ge_a)), nw_sub_s<Sat>(cY[c-1], ge_a));
                }
                cM[c] = m; cX[c] = x; cY[c] = y;
                if (glocal) continue;
                const T here = std::max({m, x, y});
                if (here > gbest) { gbest = here; gi = t + 1; gj = c; }
            }
            if (glocal && t == H - 1)
                for (int c = 0; c <= NC; ++c) {
                    const T here = glocal == 2 ? std::max(cM[c], cX[c]) : std::max({cM[c], cX[c], cY[c]});
                    if (here > gbest) { gbest = here; gi = t + 1; gj = c; }
                }
            std::swap(pM, cM); std::swap(pX, cX); std::swap(pY, cY);
        }
        best = gbest; bi = gi; bj = gj;
    }

    // Entry: linear-space glocal.  The forward glocal scan -> the end column je of row m
    // (the first holding the row's best, as glocal_end_* picks it) and the score S; the
    // reverse scan from (m, je) -> the start column js on row 0; then hb_solve GLOBALLY
    // aligns the box A x B[js..je), which scores exactly S (a box path leaving its corner
    // by a horizontal move is no glocal path, but it costs go_a + ge_a >= 0 more than the
    // path starting one column later, so it is optimal only when that is 0 -- and such
    // leading moves, free, are dropped).  Both scans are hb_scan's (leveled, bit-identical
    // to hb_scan_scalar); O(n) memory.
    template <bool Sat>
    void viterbi_affine_hirschberg_glocal(DpBuffer& buf) {
        hops_.clear();
        hb_start_i_ = 0; hb_start_j_ = 0;
        T s_fwd; int ie, je;
        hb_scan<Sat>(buf, false, false, 0, m_, 0, n_, s_fwd, ie, je, 1);
        T s_rev; int p, q;
        hb_scan<Sat>(buf, false, true, 0, m_, 0, je, s_rev, p, q, 2);
        int js = je - q;
        hb_solve<Sat>(buf, 0, m_, js, je, false, false);
        size_t lead = 0;
        while (lead < hops_.size() && hops_[lead] == 2) ++lead;   // free moves along row 0
        if (lead) { hops_.erase(hops_.begin(), hops_.begin() + static_cast<std::ptrdiff_t>(lead)); js += static_cast<int>(lead); }
        hb_start_i_ = 0; hb_start_j_ = js;
        T s = static_cast<T>(0);
        int i = 0, j = js;
        unsigned char prev = 3;
        for (unsigned char op : hops_) {
            if (op == 0) { ++i; ++j; s += subT(i, j); }
            else if (op == 1) { ++i; if (prev != 1) s -= row_go_b(i); s -= row_ge_b(i); }
            else              { if (prev != 2) s -= row_go_a(i); s -= row_ge_a(i); ++j; }
            prev = op;
        }
        viterbi_score_ = s;
        best_i_ = m_; best_j_ = je;
        best_tbl_ = hops_.empty() ? TBTable::M
                  : (hops_.back() == 1 ? TBTable::X
                     : (hops_.back() == 2 ? TBTable::Y : TBTable::M));
        hirschberg_ = true;
    }

    // Entry: linear-space Smith-Waterman.  Forward clamped scan -> end cell (ie, je) and
    // score S; reverse global-suffix scan over the prefix rectangle -> start (is, js);
    // then hb_solve GLOBALLY aligns the box A[is..ie) x B[js..je), which scores exactly S.
    // Everything is O(n) memory.  Below hb_cutoff the box never splits and the fill is the
    // exact Pointers one, so short local pairs are bit-exact; longer ones return a valid
    // (equal-score) but possibly different optimal path at ties, like Global Hirschberg.
    template <bool Sat>
    void viterbi_affine_hirschberg_local(DpBuffer& buf) {
        hops_.clear();
        hb_start_i_ = 0; hb_start_j_ = 0;

        T s_fwd; int ie, je;
        hb_scan<Sat>(buf, /*local=*/true, /*reverse=*/false, 0, m_, 0, n_, s_fwd, ie, je);

        // No positive-scoring local alignment: the empty alignment (score 0) is optimal.
        if (s_fwd <= static_cast<T>(0) || ie <= 0 || je <= 0) {
            viterbi_score_ = T(0);
            best_i_ = 0; best_j_ = 0; best_tbl_ = TBTable::M;
            hirschberg_ = true;
            return;
        }

        T s_rev; int p, q;
        hb_scan<Sat>(buf, /*local=*/false, /*reverse=*/true, 0, ie, 0, je, s_rev, p, q);
        const int is = ie - p, js = je - q;

        hb_solve<Sat>(buf, is, ie, js, je, false, false);
        hb_start_i_ = is; hb_start_j_ = js;

        // Replay for the score, seeded at the local start (subT is 1-based).  Same order
        // and precision as the DP, so the path's score is exact — the value the tests pin
        // against SW Pointers.
        T s = static_cast<T>(0);
        int i = is, j = js;
        unsigned char prev = 3;
        for (unsigned char op : hops_) {
            if (op == 0) { ++i; ++j; s += subT(i, j); }
            else if (op == 1) { ++i; if (prev != 1) s -= row_go_b(i); s -= row_ge_b(i); }
            else              { if (prev != 2) s -= row_go_a(i); s -= row_ge_a(i); ++j; }
            prev = op;
        }
        viterbi_score_ = s;
        best_i_ = ie; best_j_ = je;
        best_tbl_ = hops_.empty() ? TBTable::M
                  : (hops_.back() == 1 ? TBTable::X
                     : (hops_.back() == 2 ? TBTable::Y : TBTable::M));
        hirschberg_ = true;
    }

    // ── Linear gaps in linear space ─────────────────────────────────────────────
    //
    // Hirschberg for linear gaps: no gap state crosses a row cut (a gap move costs ge
    // whatever precedes it), so the join is a plain argmax of forward + reverse scores —
    // none of the affine path's boundary flags or open refunds.  Scalar sweeps (linear
    // has no simd per-pair kernel), O(n) rows; the base case is the Pointers fill on the
    // sub-rectangle, walked back into hops_.  Local: the affine path's endpoint reduction
    // — a clamped forward scan for the end (ie, je) and its score, an unclamped global-
    // suffix scan for the start, then the global solve of the box.  Like affine
    // Hirschberg it may pick a different optimal path at ties above hb_cutoff, never a
    // worse one (the score is replayed from the path); a pair <= hb_cutoff runs AS
    // Pointers (run_viterbi), bit-exact.

    // Forward sweep from (i0, j0), Global borders, to row i1: out[c] = best score of
    // A[i0..i1) x B[j0..j0+c).  Reverse (rev): from (i1, j1) back to row i0, out[d] =
    // best score of A[i0..i1) x B[j1-d..j1).
    // The leveled linear Hirschberg kernel (kernels_linear_impl.inl, lhb_striped) for a
    // loop of `ncols` columns, or null: the scalar backend, a level without it (int64
    // below 8 lanes), a header-only build, or a row too short to pay (the linear fill's
    // measured gate, kLinearStripedMinN).  Every caller keeps its scalar loop as the
    // fallback, and the two are bit-identical, so the choice moves no path.
    using lhb_fn_t = void (*)(LhbJob<T>&);
    lhb_fn_t lhb_kernel_(int ncols) const {
        const int backend = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        if (backend == kBackendScalar) return nullptr;
        if (ncols < linear_striped_min_n(backend)) return nullptr;
        return level_kernels(backend).template of<T>().lhb;
    }
    uint32_t lhb_srow_(int i) const noexcept {   // DP row i's stacked substitution row
        return static_cast<uint32_t>((sub_row_(i) - blkT_) / nalpha_);
    }
    std::vector<unsigned char> lhb_b_;
    std::vector<uint32_t> lhb_rows_;
    std::vector<T> lhb_ga_, lhb_gb_, lhb_r0_, lhb_c0_;
    int lhb_runs_ = 0;   // kernel calls, for the tests' liveness check
    // Glocal: the free ends (kSgFree*, simd_levels.hpp); the other modes ignore it.  The
    // last member, so every other one keeps main's offset (beside tb_auto_ it moved the
    // fields the walks and fills read by 4 bytes; protein L300 linear Local float32 path
    // read 1.014-1.025 on M1 on four code layouts, 2026-11-13).
    int sg_ = kSgGlocal;
    // Tracked scratch, after sg_ for the same reason (in the middle of the tracked members
    // they cost untracked float32 affine batches +0.45 % instructions on AVX2, nighthaven,
    // 2026-12-24): compact_rows_'s marks and hard_path_packed's words.
    mutable std::vector<uint32_t> cmark_;
    mutable std::vector<uint16_t> pk_;
    // Floating T: the params' integer preparation, from their owner (set_float_int, after
    // set_problem(), which clears it); null: narrow_viterbi_ prepares by itself.
    const NwFloatPrep* fint_ = nullptr;
    LhbJob<T> lhb_job_(DpBuffer& buf, int ncols, int nrows) {
        LhbJob<T> job{}; job.sat = sat_;
        job.b = lhb_b_.data(); job.n = ncols;
        job.blk = blkT_; job.nalpha = nalpha_;
        job.srow = lhb_rows_.data(); job.h = nrows;
        job.ga = lhb_ga_.data(); job.gb = lhb_gb_.data();
        job.row0 = lhb_r0_.data(); job.col0 = lhb_c0_.data();
        job.by_symbol = (!tr_ && nrows >= nalpha_) ? 1 : 0;
        job.buf = &buf;
        return job;
    }
public:
    int lhb_kernel_runs() const noexcept { return lhb_runs_; }
private:

    // free0: the block's row 0 a free start (0 at every column: Glocal's forward scan).
    template <bool Sat>
    void lhb_sweep(DpBuffer& buf, bool rev, int i0, int i1, int j0, int j1, T* out, bool free0 = false) {
        const int W = j1 - j0;
        if (const lhb_fn_t fn = lhb_kernel_(W); fn && i1 > i0 && W > 0) {
            // the scalar sweep's arrays, in its order and with its expressions
            const int Hh = i1 - i0;
            lhb_b_.resize(static_cast<size_t>(W));
            for (int c = 1; c <= W; ++c)
                lhb_b_[static_cast<size_t>(c) - 1] = rev ? b_idx_[static_cast<size_t>(j1 - c)]
                                                         : b_idx_[static_cast<size_t>(j0 + c - 1)];
            lhb_rows_.resize(static_cast<size_t>(Hh));
            lhb_ga_.resize(static_cast<size_t>(Hh)); lhb_gb_.resize(static_cast<size_t>(Hh));
            T ga = hb_ge_a(rev ? i1 : i0), gb = static_cast<T>(params_->gap_extend_b);
            lhb_r0_.resize(static_cast<size_t>(W) + 1); lhb_c0_.resize(static_cast<size_t>(Hh) + 1);
            lhb_r0_[0] = static_cast<T>(0);
            for (int c = 1; c <= W; ++c) lhb_r0_[static_cast<size_t>(c)] = free0 ? static_cast<T>(0) : nw_sub_s<Sat>(lhb_r0_[static_cast<size_t>(c) - 1], ga);
            lhb_c0_[0] = lhb_r0_[0];
            for (int r = 1; r <= Hh; ++r) {
                const int i = rev ? i1 - r + 1 : i0 + r;
                if (tr_) { gb = tgeb_[static_cast<size_t>(i)]; ga = hb_ge_a(rev ? i - 1 : i); }
                lhb_rows_[static_cast<size_t>(r) - 1] = lhb_srow_(i);
                lhb_ga_[static_cast<size_t>(r) - 1] = ga; lhb_gb_[static_cast<size_t>(r) - 1] = gb;
                lhb_c0_[static_cast<size_t>(r)] = nw_sub_s<Sat>(lhb_c0_[static_cast<size_t>(r) - 1], gb);
            }
            LhbJob<T> job = lhb_job_(buf, W, Hh);
            job.out = out;
            fn(job);
            ++lhb_runs_;
            return;
        }
        hb_fit(buf.hfa, static_cast<std::size_t>(W) + 1);
        T* row = buf.hfa.data();
        // Tracked: no opens in linear, so the mirror needs no rewritten rows — only the
        // row of each gap in A: forward DP row i, reverse (the suffix from row i-1) row i-1.
        T ge_a = hb_ge_a(rev ? i1 : i0);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        row[0] = static_cast<T>(0);
        for (int c = 1; c <= W; ++c) row[c] = free0 ? static_cast<T>(0) : nw_sub_s<Sat>(row[c - 1], ge_a);
        // The direction and the substitution row are resolved outside the column loop
        // (gcc unswitched them, clang did not: clang/gcc 1.65x); the same arithmetic.
        auto sweep = [&](auto step) {
            constexpr int S = decltype(step)::value;
            for (int r = 1; r <= i1 - i0; ++r) {
                const int i = S < 0 ? i1 - r + 1 : i0 + r;   // 1-based DP row of A[i-1]
                if (tr_) { ge_b = tgeb_[static_cast<size_t>(i)]; ge_a = hb_ge_a(S < 0 ? i - 1 : i); }
                const T* srow = sub_row_(i);
                // B code of column c: forward b[j0 + c - 1], reverse b[j1 - c].
                const uint8_t* bc = b_idx_.data();
                const int jb = S < 0 ? j1 : j0 - 1;
                const T gb = ge_b, ga = ge_a;
                T diag = row[0];
                row[0] = nw_sub_s<Sat>(row[0], gb);
                // The left neighbour rides in a register: clang re-loaded row[c-1] just
                // stored, a store-forward on the serial chain.
                T left = row[0];
                for (int c = 1; c <= W; ++c) {
                    T v = nw_add_s<Sat>(diag, srow[bc[jb + S * c]]);
                    const T u = nw_sub_s<Sat>(row[c], gb), l = nw_sub_s<Sat>(left, ga);
                    if (v < u) v = u;
                    if (v < l) v = l;
                    diag = row[c];
                    row[c] = v;
                    left = v;
                }
            }
        };
        if (rev) sweep(std::integral_constant<int, -1>{});
        else     sweep(std::integral_constant<int, 1>{});
        std::copy(row, row + W + 1, out);
    }

    // Base case: Pointers on the sub-rectangle, Global borders, walked back from
    // (i1, j1) to (i0, j0); the moves appended to hops_ in forward order.
    template <bool Sat>
    void lhb_base(DpBuffer& buf, int i0, int i1, int j0, int j1) {
        const int H = i1 - i0, W = j1 - j0;
        if (const lhb_fn_t fn = lhb_kernel_(W); fn && H > 0 && W > 0) {
            lhb_b_.resize(static_cast<size_t>(W));
            for (int c = 1; c <= W; ++c) lhb_b_[static_cast<size_t>(c) - 1] = b_idx_[static_cast<size_t>(j0 + c - 1)];
            lhb_rows_.resize(static_cast<size_t>(H));
            lhb_ga_.resize(static_cast<size_t>(H)); lhb_gb_.resize(static_cast<size_t>(H));
            T ga = hb_ge_a(i0), gb = static_cast<T>(params_->gap_extend_b);
            lhb_r0_.resize(static_cast<size_t>(W) + 1); lhb_c0_.resize(static_cast<size_t>(H) + 1);
            lhb_r0_[0] = static_cast<T>(0);
            for (int c = 1; c <= W; ++c) lhb_r0_[static_cast<size_t>(c)] = nw_sub_s<Sat>(lhb_r0_[static_cast<size_t>(c) - 1], ga);
            lhb_c0_[0] = lhb_r0_[0];
            for (int r = 1; r <= H; ++r) {
                if (tr_) { ga = tgea_[static_cast<size_t>(i0 + r)]; gb = tgeb_[static_cast<size_t>(i0 + r)]; }
                lhb_rows_[static_cast<size_t>(r) - 1] = lhb_srow_(i0 + r);
                lhb_ga_[static_cast<size_t>(r) - 1] = ga; lhb_gb_[static_cast<size_t>(r) - 1] = gb;
                lhb_c0_[static_cast<size_t>(r)] = nw_sub_s<Sat>(lhb_c0_[static_cast<size_t>(r) - 1], gb);
            }
            // rowsz = (seg + 1) * lanes <= W + 2 * 64 for every level's lane count
            const std::size_t cap = (static_cast<std::size_t>(H) + 1) * (static_cast<std::size_t>(W) + 130);
            if (buf.hbD.size() < cap) buf.hbD.resize(cap);
            LhbJob<T> job = lhb_job_(buf, W, H);
            job.codes = buf.hbD.data();
            fn(job);
            ++lhb_runs_;
            const std::size_t lw = static_cast<std::size_t>(job.width), sg = static_cast<std::size_t>(job.seg);
            const std::size_t rs = (sg + 1) * lw;
            auto at = [&](int r, int c) -> std::size_t {
                if (c == 0) return static_cast<std::size_t>(r) * rs;
                const std::size_t cc = static_cast<std::size_t>(c) - 1;
                return static_cast<std::size_t>(r) * rs + lw + (cc % sg) * lw + cc / sg;
            };
            const unsigned char* D = buf.hbD.data();
            const std::size_t at0 = hops_.size();
            int r = H, c = W;
            while (r > 0 || c > 0) {
                const unsigned char k = D[at(r, c)];
                hops_.push_back(k);
                if (k == 0) { --r; --c; } else if (k == 1) --r; else --c;
            }
            std::reverse(hops_.begin() + static_cast<std::ptrdiff_t>(at0), hops_.end());
            return;
        }
        const std::size_t st = static_cast<std::size_t>(W) + 1;
        if (buf.DM.size() < (static_cast<std::size_t>(H) + 1) * st)
            buf.DM.resize((static_cast<std::size_t>(H) + 1) * st);
        hb_fit(buf.hfa, st); hb_fit(buf.hfb, st);
        T* prev = buf.hfa.data(); T* cur = buf.hfb.data();
        unsigned char* D = buf.DM.data();
        T ge_a = hb_ge_a(i0);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        prev[0] = static_cast<T>(0);
        for (int c = 1; c <= W; ++c) { prev[c] = nw_sub_s<Sat>(prev[c - 1], ge_a); D[c] = 2; }
        for (int r = 1; r <= H; ++r) {
            unsigned char* d = D + static_cast<std::size_t>(r) * st;
            if (tr_) { ge_a = tgea_[static_cast<size_t>(i0 + r)]; ge_b = tgeb_[static_cast<size_t>(i0 + r)]; }
            cur[0] = nw_sub_s<Sat>(prev[0], ge_b); d[0] = 1;
            const T* srow = sub_row_(i0 + r);
            const uint8_t* bc = b_idx_.data();
            const T gb = ge_b, ga = ge_a;
            T left = cur[0];   // in a register, as in lhb_sweep
            for (int c = 1; c <= W; ++c) {
                T v = nw_add_s<Sat>(prev[c - 1], srow[bc[j0 + c - 1]]);
                unsigned char k = 0;
                const T u = nw_sub_s<Sat>(prev[c], gb), l = nw_sub_s<Sat>(left, ga);
                if (v < u) { v = u; k = 1; }
                if (v < l) { v = l; k = 2; }
                cur[c] = v; d[c] = k; left = v;
            }
            std::swap(prev, cur);
        }
        const std::size_t at = hops_.size();
        int r = H, c = W;
        while (r > 0 || c > 0) {
            const unsigned char k = D[static_cast<std::size_t>(r) * st + c];
            hops_.push_back(k);
            if (k == 0) { --r; --c; } else if (k == 1) --r; else --c;
        }
        std::reverse(hops_.begin() + static_cast<std::ptrdiff_t>(at), hops_.end());
    }

    template <bool Sat>
    void lhb_solve(DpBuffer& buf, int i0, int i1, int j0, int j1) {
        const int H = i1 - i0, W = j1 - j0;
        if (H <= hb_cutoff_) { lhb_base<Sat>(buf, i0, i1, j0, j1); return; }
        const int p = i0 + H / 2;
        hb_fit(buf.hsM, static_cast<std::size_t>(W) + 1);
        hb_fit(buf.hra, static_cast<std::size_t>(W) + 1);
        lhb_sweep<Sat>(buf, false, i0, p, j0, j1, buf.hsM.data());
        lhb_sweep<Sat>(buf, true, p, i1, j0, j1, buf.hra.data());
        const T* F = buf.hsM.data(); const T* R = buf.hra.data();
        T best = NINF();
        int cstar = 0;
        for (int c = 0; c <= W; ++c) {
            const T v = nw_add_s<Sat>(F[c], R[W - c]);
            if (v > best) { best = v; cstar = c; }
        }
        lhb_solve<Sat>(buf, i0, p, j0, j0 + cstar);
        lhb_solve<Sat>(buf, p, i1, j0 + cstar, j1);
    }

    template <bool Sat>
    void viterbi_linear_hirschberg(DpBuffer& buf) {
        hops_.clear();
        hb_start_i_ = 0; hb_start_j_ = 0;
        int i_end = m_, j_end = n_;
        // Tracked: row i's own extends (ga(i): gaps in A within DP row i; gb(i): into it).
        const T ge_a0 = static_cast<T>(params_->gap_extend_a);
        const T ge_b0 = static_cast<T>(params_->gap_extend_b);
        auto ga = [&](int i) { return tr_ ? tgea_[static_cast<size_t>(i)] : ge_a0; };
        auto gb = [&](int i) { return tr_ ? tgeb_[static_cast<size_t>(i)] : ge_b0; };
        if constexpr (AM == AlignMode::Local) {
            // Forward clamped scan: the best cell, first row then first column (strict >,
            // as viterbi_linear chooses it).
            hb_fit(buf.hfa, static_cast<std::size_t>(n_) + 1);
            T* row = buf.hfa.data();
            std::fill(row, row + n_ + 1, static_cast<T>(0));
            T best = static_cast<T>(0); int ie = 0, je = 0;
            const lhb_fn_t fscan = lhb_kernel_(n_);
            if (fscan && m_ > 0 && n_ > 0) {
                lhb_b_.assign(b_idx_.begin(), b_idx_.begin() + n_);
                lhb_rows_.resize(static_cast<size_t>(m_));
                lhb_ga_.resize(static_cast<size_t>(m_)); lhb_gb_.resize(static_cast<size_t>(m_));
                for (int i = 1; i <= m_; ++i) {
                    lhb_rows_[static_cast<size_t>(i) - 1] = lhb_srow_(i);
                    lhb_ga_[static_cast<size_t>(i) - 1] = ga(i); lhb_gb_[static_cast<size_t>(i) - 1] = gb(i);
                }
                lhb_r0_.assign(static_cast<size_t>(n_) + 1, static_cast<T>(0));
                lhb_c0_.assign(static_cast<size_t>(m_) + 1, static_cast<T>(0));
                LhbJob<T> job = lhb_job_(buf, n_, m_);
                job.clamp = 1; job.argmax = 1;
                job.best = static_cast<T>(0); job.bi = 0; job.bj = 0;
                fscan(job);
                ++lhb_runs_;
                best = job.best; ie = job.bi; je = job.bj;
            }
            for (int i = 1; i <= (fscan && m_ > 0 && n_ > 0 ? 0 : m_); ++i) {
                T diag = row[0];
                const T ge_a = ga(i), ge_b = gb(i);
                for (int j = 1; j <= n_; ++j) {
                    T v = nw_add_s<Sat, T>(diag, tr_ ? subT(i, j) : subTu(i, j));
                    const T u = nw_sub_s<Sat>(row[j], ge_b), l = nw_sub_s<Sat>(row[j - 1], ge_a);
                    if (v < u) v = u;
                    if constexpr (nw_is_int<T>) {   // the clamp off the left carry (see nw_opaque)
                        v = nw_opaque(std::max<T>(v, static_cast<T>(0)));
                        if (v < l) v = l;
                    } else {
                        if (v < l) v = l;
                        v = std::max(v, static_cast<T>(0));
                    }
                    diag = row[j];
                    row[j] = v;
                    if (v > best) { best = v; ie = i; je = j; }
                }
            }
            if (!(best > static_cast<T>(0))) {
                viterbi_score_ = T(0); best_i_ = 0; best_j_ = 0; hirschberg_ = true; return;
            }
            // Unclamped global-suffix scan over [0, ie) x [0, je): the start maximizing
            // the box's global score (any argmax scores the local optimum).
            hb_fit(buf.hfb, static_cast<std::size_t>(je) + 1);
            T* g = buf.hfb.data();                       // g[q] = score from (p, q) to (ie, je)
            g[je] = static_cast<T>(0);
            for (int q = je - 1; q >= 0; --q) g[q] = nw_sub_s<Sat>(g[q + 1], ga(ie));
            T sbest = g[0]; int is = ie, js = 0;
            for (int q = 0; q <= je; ++q) if (g[q] > sbest) { sbest = g[q]; js = q; }
            // Leveled: the suffix scan is a reverse sweep in mirrored coordinates (row r =
            // DP row pi = ie - r, column c = je - q), its row 0 the g just computed; the
            // scalar argmax order (rows pi descending; in each, q = je first, then q
            // descending; strict >) is the kernel's (rows ascending, column 0 first, then
            // columns ascending), seeded with row 0's best.
            const lhb_fn_t rscan = lhb_kernel_(je);
            const bool rk = rscan && ie > 0 && je > 0;
            if (rk) {
                lhb_b_.resize(static_cast<size_t>(je));
                for (int c = 1; c <= je; ++c) lhb_b_[static_cast<size_t>(c) - 1] = b_idx_[static_cast<size_t>(je - c)];
                lhb_rows_.resize(static_cast<size_t>(ie));
                lhb_ga_.resize(static_cast<size_t>(ie)); lhb_gb_.resize(static_cast<size_t>(ie));
                lhb_r0_.resize(static_cast<size_t>(je) + 1); lhb_c0_.resize(static_cast<size_t>(ie) + 1);
                for (int c = 0; c <= je; ++c) lhb_r0_[static_cast<size_t>(c)] = g[je - c];
                lhb_c0_[0] = g[je];
                for (int r = 1; r <= ie; ++r) {
                    const int pi = ie - r;
                    lhb_rows_[static_cast<size_t>(r) - 1] = lhb_srow_(pi + 1);
                    lhb_ga_[static_cast<size_t>(r) - 1] = ga(pi); lhb_gb_[static_cast<size_t>(r) - 1] = gb(pi + 1);
                    lhb_c0_[static_cast<size_t>(r)] = nw_sub_s<Sat>(lhb_c0_[static_cast<size_t>(r) - 1], gb(pi + 1));
                }
                LhbJob<T> job = lhb_job_(buf, je, ie);
                job.argmax = 2;
                job.best = sbest; job.bi = 0; job.bj = je - js;
                rscan(job);
                ++lhb_runs_;
                sbest = job.best; is = ie - job.bi; js = je - job.bj;
            }
            for (int pi = (rk ? -1 : ie - 1); pi >= 0; --pi) {
                // the suffix from DP row pi: its first move down is into row pi+1, its
                // gaps in A lie in row pi
                const T ge_a = ga(pi), ge_b = gb(pi + 1);
                T diag = g[je];
                g[je] = nw_sub_s<Sat>(g[je], ge_b);
                if (g[je] > sbest) { sbest = g[je]; is = pi; js = je; }
                for (int q = je - 1; q >= 0; --q) {
                    T v = nw_add_s<Sat, T>(diag, tr_ ? subT(pi + 1, q + 1) : subTu(pi + 1, q + 1));
                    const T u = nw_sub_s<Sat>(g[q], ge_b), l = nw_sub_s<Sat>(g[q + 1], ge_a);
                    if (v < u) v = u;
                    if (v < l) v = l;
                    diag = g[q];
                    g[q] = v;
                    if (v > sbest) { sbest = v; is = pi; js = q; }
                }
            }
            hb_start_i_ = is; hb_start_j_ = js;
            i_end = ie; j_end = je;
            lhb_solve<Sat>(buf, is, ie, js, je);
        } else if constexpr (AM == AlignMode::Glocal) {
            // The end: row m of a forward sweep from a free row 0, its first best column.
            hb_fit(buf.hsM, static_cast<std::size_t>(n_) + 1);
            T* F = buf.hsM.data();
            lhb_sweep<Sat>(buf, false, 0, m_, 0, n_, F, /*free0=*/true);
            int je = 0;
            for (int c = 1; c <= n_; ++c) if (F[c] > F[je]) je = c;
            // The start: the best suffix from (0, q) to (m, je) whose first move is not
            // along row 0 -- a diagonal or a vertical move into row 1, then any path.
            int js = je;
            if (m_ > 0) {
                hb_fit(buf.hra, static_cast<std::size_t>(je) + 1);
                T* R = buf.hra.data();                     // R[d]: from (1, je - d) to (m, je)
                lhb_sweep<Sat>(buf, true, 1, m_, 0, je, R);
                const T gb1 = gb(1);
                T sbest = nw_sub_s<Sat>(R[0], gb1);        // q = je: down only
                for (int q = je - 1; q >= 0; --q) {
                    T v = nw_add_s<Sat, T>(R[je - q - 1], tr_ ? subT(1, q + 1) : subTu(1, q + 1));
                    const T u = nw_sub_s<Sat>(R[je - q], gb1);
                    if (v < u) v = u;
                    if (v > sbest) { sbest = v; js = q; }
                }
            }
            lhb_solve<Sat>(buf, 0, m_, js, je);
            size_t lead = 0;   // free leading moves along row 0 (ge_a = 0): not glocal moves
            while (lead < hops_.size() && hops_[lead] == 2) ++lead;
            if (lead) { hops_.erase(hops_.begin(), hops_.begin() + static_cast<std::ptrdiff_t>(lead)); js += static_cast<int>(lead); }
            hb_start_i_ = 0; hb_start_j_ = js;
            i_end = m_; j_end = je;
        } else {
            lhb_solve<Sat>(buf, 0, m_, 0, n_);
        }
        // Replay for the score, in T and in path order (the tests compare it exactly).
        T sc = static_cast<T>(0);
        int i = hb_start_i_, j = hb_start_j_;
        for (unsigned char op : hops_) {
            if (op == 0)      { ++i; ++j; sc += subT(i, j); }
            else if (op == 1) { ++i; sc -= gb(i); }
            else              { sc -= ga(i); ++j; }
        }
        viterbi_score_ = sc;
        best_i_ = i_end; best_j_ = j_end;
        hirschberg_ = true;
    }

    void hard_grad_linear_hb(AlignParams& grad) const {
        double* gblk = grad_block(grad);
        int i = hb_start_i_, j = hb_start_j_;
        for (unsigned char op : hops_) {
            if (op == 0)      { ++i; ++j; gblk[sub_off(i, j)] += 1.0; }
            else if (op == 1) { ++i; grad_gap(grad, i, AlignParams::kExtendB) -= 1.0; }
            else              { ++j; grad_gap(grad, i, AlignParams::kExtendA) -= 1.0; }
        }
    }

    // ── Consumers of a Hirschberg path ────────────────────────────────────────
    // Each mirrors its table-walking twin, but replays hops_ forward instead of
    // walking predecessors backward.  Same emissions, same gradient convention.

    void hard_grad_affine_hb(AlignParams& grad) const {
        double* gblk = grad_block(grad);
        int i = hb_start_i_, j = hb_start_j_;   // local: the path starts at (is, js), not the origin
        unsigned char prev = 3;
        for (unsigned char op : hops_) {
            if (op == 0) { ++i; ++j; gblk[sub_off(i, j)] += 1.0; }
            else if (op == 1) {
                ++i;   // charged by the row it enters
                if (prev != 1) grad_gap(grad, i, AlignParams::kOpenB) -= 1.0;
                grad_gap(grad, i, AlignParams::kExtendB) -= 1.0;
            } else {
                if (prev != 2) grad_gap(grad, i, AlignParams::kOpenA) -= 1.0;
                grad_gap(grad, i, AlignParams::kExtendA) -= 1.0; ++j;
            }
            prev = op;
        }
    }

    std::vector<std::pair<int,int>> alignment_hb() const {
        // Emit the 0-based sequence position of each matched pair BEFORE advancing —
        // the same convention traceback_affine uses (it emits i-1,j-1 from 1-based DP
        // coords), so alignment() agrees across tracebacks and with pairs_from_gapped().
        std::vector<std::pair<int,int>> path;
        int i = hb_start_i_, j = hb_start_j_;
        for (unsigned char op : hops_) {
            if (op == 0)      { path.emplace_back(i, j); ++i; ++j; }
            else if (op == 1) { ++i; }
            else              { ++j; }
        }
        return path;
    }

    void aligned_hb(std::string& a, std::string& b) const {
        a.clear(); b.clear();
        int i = hb_start_i_, j = hb_start_j_;
        for (unsigned char op : hops_) {
            if (op == 0)      { ++i; ++j; a.push_back(sym_a(i)); b.push_back(sym_b(j)); }
            else if (op == 1) { ++i; a.push_back(sym_a(i)); b.push_back('-'); }
            else              { ++j; a.push_back('-');      b.push_back(sym_b(j)); }
        }
    }

    std::vector<int> guide_j_affine_hb() const {
        if (grid_) return guide_j_grid_();
        std::vector<int> gj(static_cast<std::size_t>(m_ + 1), -1);
        gj[0] = 0;
        // Local: the path covers only rows [is, ie); seed the start anchor and let the
        // rows outside it interpolate (fill_guide_gaps), exactly as guide_j_affine does
        // from its local traceback.  For Global (is=js=0) this is the original walk.
        int i = hb_start_i_, j = hb_start_j_;
        gj[static_cast<std::size_t>(i)] = j;
        for (unsigned char op : hops_) {
            if (op == 0)      { ++i; ++j; gj[static_cast<std::size_t>(i)] = j; }
            else if (op == 1) { ++i;      gj[static_cast<std::size_t>(i)] = j; }
            else              { ++j; }
        }
        gj[static_cast<std::size_t>(m_)] = n_;
        fill_guide_gaps(gj);
        return gj;
    }

    // The guide of a Grid path, in Pointers' convention (guide_j_affine): gj[i] is the
    // column where the path LEAVES row i (an M or X move out of it), not where it enters.
    std::vector<int> guide_j_grid_() const {
        std::vector<int> gj;
        guide_affine_init(gj);
        int i = hb_start_i_, j = hb_start_j_;   // Glocal: the path's start column on row 0
        for (unsigned char op : hops_) {
            if (op == 0)      { gj[static_cast<std::size_t>(i)] = j; ++i; ++j; }
            else if (op == 1) { gj[static_cast<std::size_t>(i)] = j; ++i; }
            else              { ++j; }
        }
        fill_guide_gaps(gj);
        return gj;
    }

    // ── TracebackMode::Grid: grid-checkpoint traceback (see the TracebackMode note) ──
    //
    // grid_solve(rect, entry cell) walks the optimal path back from the entry cell (i, j)
    // in state st until it reaches the rectangle's top row or left column.  Nothing below
    // or right of the entry cell can be on the path, so the rectangle is [r0, i] x [c0, j].
    // Above the base size it runs the leveled grid kernel (grid_kernel_impl.inl) over the
    // rectangle, saving every R-th row and segment-aligned columns, and hands each block
    // the path crosses to grid_solve one level down, with the saved lines as its borders;
    // a base rectangle is re-filled by the scalar Pointers fill (viterbi_affine_ptr's
    // expressions) and walked.  Each re-filled cell is the full fill's value, so each code
    // is the full fill's code and the walk takes Pointers' steps, ties included.
    // Tuning (measured on the prototype, tools/gridgrad): kGridK lines per dimension, base
    // blocks of kGridBase cells; memory ~ kGridK (m + n) * 3 values over all levels.
    static constexpr int  kGridK = 32;
    // Linear: 32 * 32.  Its base block is the SCALAR fill (grid_base_linear), and with
    // kGridK lines a level the blocks on the path hold 2 / kGridK of the level's cells
    // whatever its size: 6 % of all cells filled scalar while a top-level block is under the
    // base size (to 2048 rows at 64 * 64), against a second, striped level over those blocks
    // and 8 x 8 scalar blocks below it.  nighthaven (AVX2), 2026-12-31, traceback grid, 1
    // thread, 1024 / 4096 cells: int16 and int32 1500 rows 1.15-1.30, 2000 rows 1.26-1.41, 2500
    // rows 1.03-1.07; float32 1.06-1.18 / 1.03-1.24 / 0.97-1.02; double 1.00-1.11 / 1.03-1.14;
    // 0.98-1.02 elsewhere (300-4500 rows; DNA and protein).  256 cells: more at 1000 rows for
    // integers (1.00-1.16) but 0.84-0.94 for float32 at 520-1000.  Affine (a striped base
    // block) LOSES with smaller blocks: int16 0.85-0.92 at 1500-2000 rows, floats 0.96-0.98.
    static constexpr long long kGridBase = GM == GapModel::Linear ? 32 * 32 : 64 * 64;   // long long: `long` is 32-bit on Windows (LLP64)
    static constexpr int  kGridMin = 8;      // rows / columns per block, at least
    static constexpr int  kGridDepth = 64;   // recursion levels (never reached: ~log_k(m))
    // values a saved cell holds: M, X, Y (affine); H (linear, viterbi_linear_grid)
    static constexpr std::size_t kGridStates = GM == GapModel::Linear ? 1 : 3;
    // The striped base block from this many segments of W lanes (fewer: the scalar block).
    static constexpr int  kGridBaseMinSeg = 2;
    // NWGRAD_GRID_K=<k>: lines per dimension per level (measuring; default kGridK)
    static int grid_k_() {
        static const int v = [] {
            const char* e = std::getenv("NWGRAD_GRID_K");
            const int x = e ? std::atoi(e) : 0;
            return x >= 2 ? x : kGridK;
        }();
        return v;
    }
    // NWGRAD_GRID_BASE_CELLS=<n>: the base block's cells (measuring; default kGridBase)
    static long long grid_base_cells_env_() {
        static const long long v = [] {
            const char* e = std::getenv("NWGRAD_GRID_BASE_CELLS");
            const long long x = e ? std::atoll(e) : 0;
            return x > 0 ? x : kGridBase;
        }();
        return v;
    }
    long long grid_base_cells_ = grid_base_cells_env_();     // set_grid_base (tests: small blocks)
    long grid_striped_blocks_ = 0;
    int grid_base_w_ = 0;                       // the striped block's W, once known (per problem)
    int grid_base_min_seg_ = grid_base_min_seg_env_();   // -1: scalar always
    // NWGRAD_GRID_BASE: unset = the switch above, "scalar" = the scalar block always,
    // "striped" = the striped block at any width (one segment up) -- for measuring.
    static int grid_base_min_seg_env_() {
        static const int v = [] {
            const char* e = std::getenv("NWGRAD_GRID_BASE");
            if (!e) return kGridBaseMinSeg;
            const std::string_view s(e);
            return s == "scalar" ? -1 : s == "striped" ? 1 : kGridBaseMinSeg;
        }();
        return v;
    }

    struct GridLine {                        // value(s, idx) = p[s*ss + idx*es]
        const T* p; std::size_t ss, es;
        T operator()(int s, int idx) const noexcept {
            return p[static_cast<std::size_t>(s) * ss + static_cast<std::size_t>(idx) * es];
        }
        GridLine shifted(int d) const noexcept {
            return {p + static_cast<std::ptrdiff_t>(d) * static_cast<std::ptrdiff_t>(es), ss, es};
        }
    };

    bool grid_ok_(const LevelKernels& K) const noexcept {
        if (!K.template of<T>().grid_fwd || tr_ || n_ == 0) return false;
        if (m_ <= hb_cutoff_) {
            // The floating types' own floor under the default cutoff (grid_float_min_rows,
            // simd_levels.hpp): rows and columns both, as measured on square pairs.
            if constexpr (std::is_floating_point_v<T>) {
                const int f = grid_float_min_rows<T>(K.level, GM == GapModel::Linear, AM == AlignMode::Local);
                if (f <= 0 || hb_cutoff_ != kHbCutoffDefault || m_ < f || n_ < f) return false;
            } else return false;
        }
        if constexpr (GM == GapModel::Linear) {
            // Linear (viterbi_linear_grid): no opens.  Local needs both extends >= 0 (NaN:
            // false), the one-pass end cell's condition (grid_linear_fwd_impl); a Local run
            // with a gaining gap is degenerate, and runs as Pointers.
            if constexpr (AM == AlignMode::Local)
                return static_cast<T>(params_->gap_extend_a) >= T(0) && static_cast<T>(params_->gap_extend_b) >= T(0);
            return true;
        }
        return static_cast<T>(params_->gap_open_a) >= T(0) && static_cast<T>(params_->gap_open_b) >= T(0);
    }

    void viterbi_affine_grid(DpBuffer& buf, const LevelKernels& K) {
        const T go_a = static_cast<T>(params_->gap_open_a), ge_a = static_cast<T>(params_->gap_extend_a);
        const T go_b = static_cast<T>(params_->gap_open_b), ge_b = static_cast<T>(params_->gap_extend_b);
        // the borders, as viterbi_affine_ptr leaves row 0 and column 0 (M, X, Y); Glocal:
        // every column of row 0 a start (M 0), column 0 Global's
        const std::size_t n1 = static_cast<std::size_t>(n_) + 1, m1 = static_cast<std::size_t>(m_) + 1;
        buf.gtop.resize(3 * n1); buf.gleft.resize(3 * m1);
        constexpr bool gl = AM == AlignMode::Glocal, lc = AM == AlignMode::Local;
        const T ninf = NINF();   // the regime's sentinel (an integer T has no -inf)
        for (std::size_t j = 0; j < n1; ++j) {
            buf.gtop[j] = (j == 0 || gl || lc) ? T(0) : ninf;
            buf.gtop[n1 + j] = ninf;
            buf.gtop[2 * n1 + j] = (j == 0 || gl || lc) ? ninf : -(go_a + static_cast<T>(j) * ge_a);
        }
        for (std::size_t i = 0; i < m1; ++i) {   // Local: column 0 a start too
            buf.gleft[i] = (i == 0 || lc) ? T(0) : ninf;
            buf.gleft[m1 + i] = (i == 0 || lc) ? ninf : -(go_b + static_cast<T>(i) * ge_b);
            buf.gleft[2 * m1 + i] = ninf;
        }
        if (buf.glv.size() < static_cast<std::size_t>(kGridDepth)) buf.glv.resize(kGridDepth);   // never again: grid_solve holds references
        hops_.clear();
        hops_.reserve(static_cast<std::size_t>(m_ + n_));
        int i = m_, j = n_, st = -1;
        grid_end_ = n_;
        grid_pick_end_ = AM == AlignMode::Glocal;   // the end column comes from row m
        grid_stop_ = false;
        grid_base_w_ = 0;
        grid_find_best_ = false; grid_empty_ = false; grid_end_i_ = -1;
        if constexpr (AM == AlignMode::Local) {
            // Every gap parameter >= 0 and a top level above the base size: the top level's
            // forward pass finds the end cell itself (GridFwdJob::find_best, one pass; see
            // grid_kernel_impl.inl).  Otherwise the exact end scan first.
            const bool one_pass = ge_a >= T(0) && ge_b >= T(0) && grid_splits_(m_, n_);
            if (one_pass) grid_find_best_ = true;
            else {
                // The end cell: the exact forward scan (no pmax) keeps viterbi_affine_ptr's rule
                // -- the topmost row, then the leftmost column, strict >, over max(M, X, Y) --
                // and its values are the fill's, so (ie, je) is Pointers' end cell.
                T s; int ie, je;
                sat_dispatch1_([&]<bool Sat>() { hb_scan<Sat>(buf, true, false, 0, m_, 0, n_, s, ie, je); });
                if (!(s > static_cast<T>(0)) || ie <= 0 || je <= 0) {   // the empty alignment
                    viterbi_score_ = static_cast<T>(0);
                    best_i_ = 0; best_j_ = 0; best_tbl_ = TBTable::M;
                    hb_start_i_ = 0; hb_start_j_ = 0;
                    hirschberg_ = true; grid_ = true;
                    return;
                }
                i = ie; j = je; grid_end_ = je;
            }
        }
        int end_i = i;
        grid_solve(buf, K, 0, 0, GridLine{buf.gtop.data(), n1, 1}, GridLine{buf.gleft.data(), m1, 1},
                   0, i, j, st);
        if constexpr (AM == AlignMode::Local) {
            if (grid_empty_) {   // the one-pass end search found nothing above 0: the empty alignment
                hops_.clear();
                viterbi_score_ = static_cast<T>(0);
                best_i_ = 0; best_j_ = 0; best_tbl_ = TBTable::M;
                hb_start_i_ = 0; hb_start_j_ = 0;
                hirschberg_ = true; grid_ = true;
                return;
            }
            if (grid_end_i_ >= 0) end_i = grid_end_i_;
        }
        if (st < 0) {   // Glocal ending in column 0 (no block walked): the border cell (m, 0)
            const T vm = buf.gleft[m_], vx = buf.gleft[m1 + m_], vy = buf.gleft[2 * m1 + m_];
            viterbi_score_ = std::max({vm, vx, vy});
            best_tbl_ = (vm >= vx && vm >= vy) ? TBTable::M : (vx >= vy ? TBTable::X : TBTable::Y);
        }
        // the borders: forced moves, as walk_affine's (Glocal: row 0 is a start, no moves
        // along it)
        hb_start_i_ = 0; hb_start_j_ = 0;
        if constexpr (AM == AlignMode::Local) { hb_start_i_ = i; hb_start_j_ = j; }   // the start cell
        else {
            if constexpr (AM == AlignMode::Glocal) { if (i == 0) hb_start_j_ = j; }
            else for (; i == 0 && j > 0; --j) hops_.push_back(2);
            for (; j == 0 && i > 0; --i) hops_.push_back(1);
        }
        std::reverse(hops_.begin(), hops_.end());
        best_i_ = end_i; best_j_ = grid_end_;
        hirschberg_ = true;
        grid_ = true;
    }

    // A rectangle of h x w cells runs the grid kernel (else the base block).
    bool grid_splits_(int h, int w) const noexcept {
        return !(static_cast<long long>(h) * w <= grid_base_cells_ || h < 2 * kGridMin || w < 2 * kGridMin);
    }

    void grid_solve(DpBuffer& buf, const LevelKernels& K, int r0, int c0, const GridLine& top,
                    const GridLine& left, int depth, int& i, int& j, int& st) {
        const int r1 = i, c1 = j, h = r1 - r0, w = c1 - c0;
        if (!grid_splits_(h, w) || depth + 1 >= kGridDepth) {
            if constexpr (GM == GapModel::Linear) grid_base_linear(buf, r0, r1, c0, c1, top, left, i, j, st);
            else                                  grid_base(buf, K, r0, r1, c0, c1, top, left, i, j, st);
            return;
        }
        auto& L = buf.glv[static_cast<std::size_t>(depth)];
        const int gk = grid_k_();
        const int R = std::max(kGridMin, (h + gk - 1) / gk);
        GridFwdJob<T> J{};
        J.a = a_idx_.data(); J.b = b_idx_.data(); J.blk = blkT_; J.nalpha = nalpha_;
        J.go_a = static_cast<T>(params_->gap_open_a); J.ge_a = static_cast<T>(params_->gap_extend_a);
        J.go_b = static_cast<T>(params_->gap_open_b); J.ge_b = static_cast<T>(params_->gap_extend_b);
        J.r0 = r0; J.r1 = r1; J.c0 = c0; J.c1 = c1;
        J.top = top.p; J.top_ss = top.ss; J.top_es = top.es;
        J.left = left.p; J.left_ss = left.ss; J.left_es = left.es;
        J.R = R; J.spacing = std::max(kGridMin, (w + gk - 1) / gk);
        J.rows = &L.rows; J.cols = &L.cols; J.colid = &L.colid; J.buf = &buf;
        if (grid_pick_end_) J.last = &buf.glast;   // Glocal, top level: row m comes back
        J.local = AM == AlignMode::Local ? 1 : 0;
        J.sat = sat_;
        J.find_best = grid_find_best_ ? 1 : 0;
        J.linear = GM == GapModel::Linear ? 1 : 0;
        if constexpr (GM == GapModel::Linear) { J.go_a = T(0); J.go_b = T(0); }
        if constexpr (nw_sat<T>) J.lane_ramp = grid_prove_;
        K.template of<T>().grid_fwd(J);
        const int W = J.W, q = J.q;
        if constexpr (nw_sat<T> && AM == AlignMode::Local) {
            // (linear gaps: the same with no opens -- go_a is 0 in the job -- and H >= 0)
            // The proof (Local, every gap parameter >= 0, so no value but a diagonal's
            // gains): the best M cell is exact or the type's top, every other value is at
            // most it, and the largest sum any kernel of this run forms is a value plus its
            // ramp -- a lane's here, a rectangle's in the levels below, whose rectangles are
            // no wider than a lane of this one (the kernel saves at least one column set, the
            // last at each lane's final segment).  So with the best cell under the top by that
            // ramp nothing clamped, and every value is the wide fill's.  Nothing clamps at
            // the bottom: a Local value is >= -(go + ge), the sentinel-derived ones stay below.
            if (grid_prove_ && grid_find_best_) {
                const long long seg = (static_cast<long long>(w) + W - 1) / W;
                const long long head = (seg + 4 * W + 64) * static_cast<long long>(J.ge_a) +
                                       static_cast<long long>(J.go_a) + static_cast<long long>(J.ge_a) + 1;
                if (static_cast<long long>(J.best) > static_cast<long long>(std::numeric_limits<T>::max()) - head) {
                    grid_prove_failed_ = true;
                    grid_find_best_ = false; grid_empty_ = true; grid_stop_ = true;
                    return;
                }
            }
        }
        if (grid_find_best_) {   // Local, top level, one pass: the walk starts at the best cell
            grid_find_best_ = false;
            if (!(J.best > static_cast<T>(0))) { grid_empty_ = true; grid_stop_ = true; return; }
            i = J.best_i; j = J.best_j; grid_end_ = J.best_j; grid_end_i_ = J.best_i;
        }
        if (grid_pick_end_) {   // glocal_end_rows_'s rule: the first column holding row m's best
            const T* lr = buf.glast.data();
            int bj = c0;
            T best = GM == GapModel::Linear ? left(0, h) : std::max({left(0, h), left(1, h), left(2, h)});
            for (int jj = 1; jj <= w; ++jj) if (lr[jj] > best) { best = lr[jj]; bj = c0 + jj; }
            j = bj; grid_end_ = bj; grid_pick_end_ = false;
        }
        L.gcols.clear();
        L.gcols.push_back({c0, -1});                     // the rectangle's left line
        for (int t = 0; t < q * W; ++t)
            if (L.colid[static_cast<std::size_t>(t)] >= 0) L.gcols.push_back({L.colid[static_cast<std::size_t>(t)], t});
        std::sort(L.gcols.begin(), L.gcols.end());
        while (i > r0 && j > c0 && !grid_stop_) {
            const int br0 = r0 + ((i - r0 - 1) / R) * R;   // the band holding row i
            auto it = std::lower_bound(L.gcols.begin(), L.gcols.end(), std::make_pair(j, -2));
            --it;                                           // the last line left of column j
            const int bc0 = it->first, tl = it->second;
            const GridLine ctop = br0 == r0
                ? top.shifted(bc0 - c0)
                : GridLine{L.rows.data() + static_cast<std::size_t>((br0 - r0) / R - 1) * kGridStates * static_cast<std::size_t>(w + 1),
                           static_cast<std::size_t>(w + 1), 1}.shifted(bc0 - c0);
            const GridLine cleft = tl < 0
                ? left.shifted(br0 - r0)
                : GridLine{L.cols.data() + static_cast<std::size_t>(tl / W) * kGridStates * static_cast<std::size_t>(h + 1) * W + static_cast<std::size_t>(tl % W),
                           static_cast<std::size_t>(h + 1) * W, static_cast<std::size_t>(W)}.shifted(br0 - r0);
            grid_solve(buf, K, br0, bc0, ctop, cleft, depth + 1, i, j, st);
        }
    }

    // The base block: the Pointers fill over [r0, r1] x [c0, c1] from its borders, then the
    // walk from (i, j) until the top row or the left column.  The leveled striped fill
    // (grid_base_striped, grid_kernel_impl.inl) from kGridBaseMinSeg segments, else the
    // scalar one below (viterbi_affine_ptr's expressions; also the reference the striped
    // fill is tested against).  A linear Grid would add its own pair here, one state.
    void grid_base(DpBuffer& buf, const LevelKernels& K, int r0, int r1, int c0, int c1,
                   const GridLine& top, const GridLine& left, int& i, int& j, int& st) {
        if (grid_base_striped_(buf, K, r0, r1, c0, c1, top, left, i, j, st)) return;
        grid_base_scalar_(buf, r0, r1, c0, c1, top, left, i, j, st);
    }

    // The striped block (GridBaseJob); false when it declines (narrow, or no kernel).
    bool grid_base_striped_(DpBuffer& buf, const LevelKernels& K, int r0, int r1, int c0, int c1,
                            const GridLine& top, const GridLine& left, int& i, int& j, int& st) {
        const auto fn = K.template of<T>().grid_base;
        if (!fn || grid_base_min_seg_ < 0) return false;
        // Declined widths skip the call: at L3000 most base blocks are a few columns wide
        // (the second level's lines), one segment at int16, and need no job built.  W comes
        // from the problem's first call (grid_base_w_, reset per problem: the level may
        // change).  No row gate: striped from 1 / 4 / 8 / 16 rows measured within 1 % at
        // L3000 and 4-6 % worse from 16 rows at L1000 (wloczykij sse4, instructions).
        if (grid_base_w_ > 0 && (c1 - c0 + grid_base_w_ - 1) / grid_base_w_ < grid_base_min_seg_) return false;
        GridBaseJob<T> J{};
        J.a = a_idx_.data(); J.b = b_idx_.data(); J.blk = blkT_; J.nalpha = nalpha_;
        J.go_a = static_cast<T>(params_->gap_open_a); J.ge_a = static_cast<T>(params_->gap_extend_a);
        J.go_b = static_cast<T>(params_->gap_open_b); J.ge_b = static_cast<T>(params_->gap_extend_b);
        J.r0 = r0; J.r1 = r1; J.c0 = c0; J.c1 = c1;
        J.top = top.p; J.top_ss = top.ss; J.top_es = top.es;
        J.left = left.p; J.left_ss = left.ss; J.left_es = left.es;
        J.buf = &buf;
        J.local = AM == AlignMode::Local ? 1 : 0;
        J.sat = sat_;
        J.min_seg = grid_base_min_seg_;
        if (st < 0) J.last = &buf.glast3;   // the end cell's row (Glocal: its column too)
        fn(J);
        grid_base_w_ = J.W;
        if (!J.done) return false;
        ++grid_striped_blocks_;
        const int W = J.W, seg = J.seg;
        const std::size_t sw = static_cast<std::size_t>(seg) * static_cast<std::size_t>(W);
        if (st < 0) {
            const std::size_t w1 = static_cast<std::size_t>(c1 - c0) + 1;
            const T* lr = buf.glast3.data();
            if (grid_pick_end_) {   // Glocal, the whole problem one block: row m's first best column
                int bj = c0; T best = std::max({lr[0], lr[w1], lr[2 * w1]});
                for (int jj = c0 + 1; jj <= c1; ++jj) {
                    const std::size_t c = static_cast<std::size_t>(jj - c0);
                    const T v = std::max({lr[c], lr[w1 + c], lr[2 * w1 + c]});
                    if (v > best) { best = v; bj = jj; }
                }
                j = bj; grid_end_ = bj; grid_pick_end_ = false;
            }
            // the end cell (m, n): its argmax and the score, as viterbi_affine_ptr
            const std::size_t c = static_cast<std::size_t>(j - c0);
            const T vm = lr[c], vx = lr[w1 + c], vy = lr[2 * w1 + c];
            viterbi_score_ = std::max({vm, vx, vy});
            st = (vm >= vx && vm >= vy) ? 0 : (vx >= vy ? 1 : 2);
            best_tbl_ = st == 0 ? TBTable::M : (st == 1 ? TBTable::X : TBTable::Y);
        }
        const unsigned char* D = buf.gD.data();
        while (i > r0 && j > c0) {
            const int c = j - c0 - 1;
            const unsigned char code = D[static_cast<std::size_t>(i - r0 - 1) * sw
                                         + static_cast<std::size_t>(c % seg) * W + static_cast<std::size_t>(c / seg)];
            if (AM == AlignMode::Local && st == 0 && (code & 3) == 3) { grid_stop_ = true; break; }   // a start
            hops_.push_back(static_cast<unsigned char>(st));
            if (st == 0)      { st = code & 3; --i; --j; }
            else if (st == 1) { st = (code >> 2) & 3; --i; }
            else              { st = (code >> 4) & 3; --j; }
        }
        return true;
    }

    // The scalar block: viterbi_affine_ptr's fill and pick.
    void grid_base_scalar_(DpBuffer& buf, int r0, int r1, int c0, int c1, const GridLine& top,
                           const GridLine& left, int& i, int& j, int& st) {
        const T go_a = static_cast<T>(params_->gap_open_a), ge_a = static_cast<T>(params_->gap_extend_a);
        const T go_b = static_cast<T>(params_->gap_open_b), ge_b = static_cast<T>(params_->gap_extend_b);
        const std::size_t bw = static_cast<std::size_t>(c1 - c0) + 1, sz = (static_cast<std::size_t>(r1 - r0) + 1) * bw;
        if (buf.gbM.size() < sz) {
            buf.gbM.resize(sz); buf.gbX.resize(sz); buf.gbY.resize(sz);
            buf.gdM.resize(sz); buf.gdX.resize(sz); buf.gdY.resize(sz);
        }
        T* bM = buf.gbM.data(); T* bX = buf.gbX.data(); T* bY = buf.gbY.data();
        unsigned char* dM = buf.gdM.data(); unsigned char* dX = buf.gdX.data(); unsigned char* dY = buf.gdY.data();
        auto at = [&](int ii, int jj) {
            return static_cast<std::size_t>(ii - r0) * bw + static_cast<std::size_t>(jj - c0);
        };
        auto pick = [](T vm, T vx, T vy) -> unsigned char {   // viterbi_affine_ptr's
            const unsigned char kxy = vx >= vy ? 1 : 2;
            return vm >= std::max(vx, vy) ? static_cast<unsigned char>(0) : kxy;
        };
        for (int jj = c0; jj <= c1; ++jj) {
            const std::size_t k = at(r0, jj);
            bM[k] = top(0, jj - c0); bX[k] = top(1, jj - c0); bY[k] = top(2, jj - c0);
        }
        for (int ii = r0 + 1; ii <= r1; ++ii) {
            const std::size_t k0 = at(ii, c0);
            bM[k0] = left(0, ii - r0); bX[k0] = left(1, ii - r0); bY[k0] = left(2, ii - r0);
            for (int jj = c0 + 1; jj <= c1; ++jj) {
                const std::size_t k = at(ii, jj), up = k - bw, dg = up - 1, lf = k - 1;
                const T dgM = bM[dg], dgX = bX[dg], dgY = bY[dg];
                bM[k] = nw_add<T>(std::max({dgM, dgX, dgY}), subTu(ii, jj));
                dM[k] = pick(dgM, dgX, dgY);
                if constexpr (AM == AlignMode::Local)   // viterbi_affine_ptr's clamp: a start
                    if (bM[k] <= static_cast<T>(0)) { bM[k] = std::max(bM[k], static_cast<T>(0)); dM[k] = 3; }
                const T ux = nw_sub(nw_sub(bM[up], go_b), ge_b), vx = nw_sub(bX[up], ge_b), wx = nw_sub(nw_sub(bY[up], go_b), ge_b);
                bX[k] = std::max({ux, vx, wx}); dX[k] = pick(ux, vx, wx);
                const T uy = nw_sub(nw_sub(bM[lf], go_a), ge_a), vy = nw_sub(nw_sub(bX[lf], go_a), ge_a), wy = nw_sub(bY[lf], ge_a);
                bY[k] = std::max({uy, vy, wy}); dY[k] = pick(uy, vy, wy);
            }
        }
        if (grid_pick_end_) {   // Glocal, the whole problem one block: row m's first best column
            int bj = c0; T best = std::max({bM[at(i, c0)], bX[at(i, c0)], bY[at(i, c0)]});
            for (int jj = c0 + 1; jj <= c1; ++jj) {
                const std::size_t k = at(i, jj);
                const T v = std::max({bM[k], bX[k], bY[k]});
                if (v > best) { best = v; bj = jj; }
            }
            j = bj; grid_end_ = bj; grid_pick_end_ = false;
        }
        if (st < 0) {   // the end cell (m, n): its argmax and the score, as viterbi_affine_ptr
            const std::size_t k = at(i, j);
            const T vm = bM[k], vx = bX[k], vy = bY[k];
            viterbi_score_ = std::max({vm, vx, vy});
            st = (vm >= vx && vm >= vy) ? 0 : (vx >= vy ? 1 : 2);
            best_tbl_ = st == 0 ? TBTable::M : (st == 1 ? TBTable::X : TBTable::Y);
        }
        while (i > r0 && j > c0) {
            const std::size_t k = at(i, j);
            if (AM == AlignMode::Local && st == 0 && dM[k] == 3) { grid_stop_ = true; break; }   // a start
            hops_.push_back(static_cast<unsigned char>(st));
            if (st == 0)      { st = dM[k]; --i; --j; }
            else if (st == 1) { st = dX[k]; --i; }
            else              { st = dY[k]; --j; }
        }
    }

    // ── TracebackMode::Grid for linear gaps (2026-11-07) ──
    //
    // The affine Grid's recursion (grid_solve) over one state: the forward pass is the
    // dedicated linear score kernel's recurrence (grid_linear_fwd_impl, GridFwdJob::linear),
    // the lines hold H, and a base block re-fills linear Pointers' codes from them
    // (grid_base_linear).  Linear Pointers' result -- score bits, path, ties, guide, gradient --
    // because every re-filled cell is the full fill's value by the same expressions, so it
    // gets the same code.  The path goes to hops_ (hirschberg_ / grid_ set), so every consumer
    // replays it: the gradient by hard_grad_linear_hb (the same counts), the guide by
    // guide_j_grid_ (Pointers' convention: the column where the path leaves each row).
    // Ends: Global (m, n); Glocal the first column holding row m's max of H, from the top
    // level's last row (or the base block, when the problem is one); Local the forward's best
    // cell (both extends >= 0, grid_ok_; or the base block's scan), linear Pointers' rule.
    void viterbi_linear_grid(DpBuffer& buf, const LevelKernels& K) {
        const T ge_a = static_cast<T>(params_->gap_extend_a), ge_b = static_cast<T>(params_->gap_extend_b);
        // the borders as the linear Pointers fills leave row 0 and column 0 (striped_linear_full,
        // viterbi_linear_ptr): Global -j*ge_a / -i*ge_b; Local 0 on both; Glocal row 0 = 0
        const std::size_t n1 = static_cast<std::size_t>(n_) + 1, m1 = static_cast<std::size_t>(m_) + 1;
        buf.gtop.resize(n1); buf.gleft.resize(m1);
        constexpr bool gl = AM == AlignMode::Glocal, lc = AM == AlignMode::Local;
        for (std::size_t j = 0; j < n1; ++j)
            buf.gtop[j] = (j == 0 || gl || lc) ? T(0) : -static_cast<T>(j) * ge_a;
        for (std::size_t i = 0; i < m1; ++i)
            buf.gleft[i] = (i == 0 || lc) ? T(0) : -static_cast<T>(i) * ge_b;
        if (buf.glv.size() < static_cast<std::size_t>(kGridDepth)) buf.glv.resize(kGridDepth);
        hops_.clear();
        hops_.reserve(static_cast<std::size_t>(m_ + n_));
        int i = m_, j = n_, st = -1;   // st < 0: the score not yet read (the first base block reads it)
        grid_end_ = n_;
        grid_pick_end_ = gl;
        grid_stop_ = false;
        grid_empty_ = false; grid_end_i_ = -1;
        grid_find_best_ = lc && grid_splits_(m_, n_);   // the top level's forward finds the end
        grid_base_best_ = lc && !grid_find_best_;      // else the one base block scans for it
        grid_solve(buf, K, 0, 0, GridLine{buf.gtop.data(), 0, 1}, GridLine{buf.gleft.data(), 0, 1},
                   0, i, j, st);
        best_tbl_ = TBTable::M;
        if constexpr (lc) {
            if (grid_empty_) {   // nothing above 0: the empty alignment
                hops_.clear();
                viterbi_score_ = static_cast<T>(0);
                best_i_ = 0; best_j_ = 0;
                hb_start_i_ = 0; hb_start_j_ = 0;
                hirschberg_ = true; grid_ = true;
                return;
            }
        }
        if (st < 0) viterbi_score_ = buf.gleft[static_cast<std::size_t>(m_)];   // Glocal ending in column 0
        hb_start_i_ = 0; hb_start_j_ = 0;
        if constexpr (lc) { hb_start_i_ = i; hb_start_j_ = j; }   // the start cell (a code 3, or a border)
        else {
            if constexpr (gl) { if (i == 0) hb_start_j_ = j; }   // row 0: a free start
            else for (; i == 0 && j > 0; --j) hops_.push_back(2);
            for (; j == 0 && i > 0; --i) hops_.push_back(1);
        }
        std::reverse(hops_.begin(), hops_.end());
        best_i_ = lc ? grid_end_i_ : m_; best_j_ = grid_end_;
        hirschberg_ = true;
        grid_ = true;
    }

    // The linear base block: linear Pointers' values (viterbi_linear_ptr's expressions) over
    // [r0, r1] x [c0, c1] from its borders, then the walk from (i, j) until the top row or the
    // left column (Local: or a start).  The fill keeps values only, in viterbi_linear_ptr's
    // two passes (the carry-free max(diag + s, up - ge_b) vectorizes across the row; only
    // max(t, left - ge_a) is serial); the walk re-derives each code on the path from the same
    // values by the same expressions -- 0 diagonal, 1 up where u > d strictly, 2 left where
    // left - ge_a strictly exceeds max(d, u), Local 3 where the clamped value is <= 0 -- so
    // it reads linear Pointers' codes without the fill storing any.  Scalar: at kGridK = 32 the
    // blocks are ~R x 31 columns (L1000: 32 x 31), below the striped linear kernel's
    // crossover (kLinearStripedMinN: 40-96 columns), so a striped sub-rectangle fill
    // (lhb_striped has that interface: borders in, codes out) would not pay here.
    void grid_base_linear(DpBuffer& buf, int r0, int r1, int c0, int c1, const GridLine& top,
                          const GridLine& left, int& i, int& j, int& st) {
        const T ge_a = static_cast<T>(params_->gap_extend_a), ge_b = static_cast<T>(params_->gap_extend_b);
        const std::size_t bw = static_cast<std::size_t>(c1 - c0) + 1, sz = (static_cast<std::size_t>(r1 - r0) + 1) * bw;
        if (buf.gbH.size() < sz) buf.gbH.resize(sz);
        T* const bH = buf.gbH.data();
        auto at = [&](int ii, int jj) {
            return static_cast<std::size_t>(ii - r0) * bw + static_cast<std::size_t>(jj - c0);
        };
        constexpr bool lc = AM == AlignMode::Local;
        const unsigned char* const bc = b_idx_.data() + c0;   // column c0 + c reads bc[c - 1]
        const int w = c1 - c0;
        for (int c = 0; c <= w; ++c) bH[c] = top(0, c);
        for (int ii = r0 + 1; ii <= r1; ++ii) {
            T* __restrict cv = bH + at(ii, c0);
            const T* __restrict pv = cv - bw;
            const T* __restrict prow = blkT_ + static_cast<std::size_t>(a_idx_[static_cast<std::size_t>(ii) - 1]) * nalpha_;
            cv[0] = left(0, ii - r0);
            for (int c = 1; c <= w; ++c)
                cv[c] = std::max(nw_add<T>(pv[c - 1], prow[bc[c - 1]]), nw_sub<T>(pv[c], ge_b));
            T lf = cv[0];
            for (int c = 1; c <= w; ++c) {
                T v = std::max(cv[c], nw_sub<T>(lf, ge_a));
                if constexpr (lc) v = std::max(v, static_cast<T>(0));
                cv[c] = v; lf = v;
            }
        }
        if (grid_pick_end_) {   // Glocal, the whole problem one block: row m's first best column
            int bj = c0; T best = bH[at(i, c0)];
            for (int jj = c0 + 1; jj <= c1; ++jj) if (bH[at(i, jj)] > best) { best = bH[at(i, jj)]; bj = jj; }
            j = bj; grid_end_ = bj; grid_pick_end_ = false;
        }
        if (grid_base_best_) {   // Local, the whole problem one block: the best cell, rows then columns, strict >
            grid_base_best_ = false;
            T best = static_cast<T>(0); int bi = 0, bj = 0;
            for (int ii = r0 + 1; ii <= r1; ++ii)
                for (int jj = c0 + 1; jj <= c1; ++jj)
                    if (bH[at(ii, jj)] > best) { best = bH[at(ii, jj)]; bi = ii; bj = jj; }
            if (!(best > static_cast<T>(0))) { grid_empty_ = true; grid_stop_ = true; return; }
            i = bi; j = bj; grid_end_ = bj; grid_end_i_ = bi;
        }
        if (st < 0) { viterbi_score_ = bH[at(i, j)]; st = 0; }   // the end cell's value, as the fill's
        while (i > r0 && j > c0) {
            const std::size_t k = at(i, j);
            if constexpr (lc) if (bH[k] <= static_cast<T>(0)) { grid_stop_ = true; break; }   // a start (code 3)
            const T d0 = nw_add<T>(bH[k - bw - 1], subTu(i, j));
            const T u = nw_sub<T>(bH[k - bw], ge_b);
            const T l = nw_sub<T>(bH[k - 1], ge_a);
            const unsigned char c = std::max(d0, u) < l ? 2 : static_cast<unsigned char>(d0 < u);
            hops_.push_back(c);
            if (c == 0)      { --i; --j; }
            else if (c == 1) --i;
            else             --j;
        }
    }

    // ── Score only, scalar: viterbi_affine / viterbi_linear on rolling rows ──
    // The same expressions in the same order (Full band), so the value at every cell —
    // and the score — is bit-identical to the fill's; only the tables are gone.
    // Hirschberg needs every gap penalty it uses >= 0 (NaN fails too); see run_viterbi.
    bool hb_penalties_ok_() const noexcept {
        if (tr_) {   // every row's (the rows this problem uses)
            bool ok = true;
            for (size_t r = 0; r <= static_cast<size_t>(m_); ++r) {
                ok &= tgea_[r] >= static_cast<T>(0);
                if constexpr (GM == GapModel::Affine) ok &= tgoa_[r] >= static_cast<T>(0);
                if (r > 0) {
                    ok &= tgeb_[r] >= static_cast<T>(0);
                    if constexpr (GM == GapModel::Affine) ok &= tgob_[r] >= static_cast<T>(0);
                }
            }
            return ok;
        }
        const AlignParams& p = *params_;
        const bool ext = p.gap_extend_a >= 0.0 && p.gap_extend_b >= 0.0;
        if constexpr (GM == GapModel::Linear) return ext;
        else return ext && p.gap_open_a >= 0.0 && p.gap_open_b >= 0.0;
    }
    // NWGRAD_SCORE_VARIANT: unset = auto (0), "twopass" (1), "fused3" (2) — for measuring.
    static int score_variant_env() {
        static const int v = [] {
            const char* e = std::getenv("NWGRAD_SCORE_VARIANT");
            if (!e) return 0;
            const std::string_view s(e);
            return s == "twopass" ? 1 : s == "fused3" ? 2 : 0;
        }();
        return v;
    }

    // NWGRAD_SCORE_LINEAR: unset = the per-level gate (linear_score_one_row), "affine" =
    // always the affine D/X kernel with zero opens (the form before score_linear_striped),
    // "onerow" = always score_linear_striped -- for measuring both in one binary.
    // 0 / 1 / 2 = gate / affine / onerow.
    static int score_linear_env() {
        static const int v = [] {
            const char* e = std::getenv("NWGRAD_SCORE_LINEAR");
            if (!e) return 0;
            const std::string_view s(e);
            return s == "affine" ? 1 : s == "onerow" ? 2 : 0;
        }();
        return v;
    }
    // Linear score-only: the B lengths [lo, hi] at which the zero-open affine kernel beats
    // the one-row kernel (score_linear_striped) on a level; elsewhere one-row.  Both give the
    // same score bit for bit, so this moves speed only.  NEON (spot, M1, 1 thread, 2026-11-10,
    // results/spot.md "Round 2", affine-route time / one-row time, 20 %-mutated L x L pairs
    // and miRNA 22 x 50, control 0.995-1.019):
    // - int16 Global, n 81-104 (11-13 segments of 8 lanes): L100 DNA / protein 0.940 / 0.945;
    //   L70 1.21-1.23 and L150 1.32-1.34 win, as int16 Local does at every length.
    // - double Global n < 80: L50 0.921 / 0.987, L70 0.891 / 0.963, miRNA 22 x 50 0.92;
    //   L100 1.07-1.09.  double Local n < 60: L50 0.912 / 0.946, miRNA 0.92; L70 1.08-1.09.
    // - float32 Local n 81-104, alphabets of up to 8 letters only (kLinScoreAffineF32MaxAlpha,
    //   the small-alphabet test of the fill gates): L100 DNA 0.940 (L70 DNA 0.984 and L150
    //   1.07-1.09 stay one-row).  Protein keeps one-row: L70-L100 1.00-1.04 for one-row, and
    //   routed (47fbe3c) protein float32 Local L90 lost 1.037 (control 1.000; spot,
    //   results/spot.md "PR55 gate-fixes 47fbe3c").  float32 Global is flat (1.00-1.04).
    //   The int16 and double windows won on protein as well (int16 L100 0.945; double
    //   Global L50 / L70 0.987 / 0.963, Local L50 0.946): every alphabet.
    // Glocal takes Global's windows (unmeasured).  x86: one-row at every length; see
    // AGENTS.md "Linear score-only gate" for the sse4 counts (AVX2 / AVX-512 pending).
    struct NSpan { int lo, hi; };
    static constexpr NSpan kLinScoreAffineNeon =
        std::is_same_v<T, int16_t> ? (AM == AlignMode::Local ? NSpan{1, 0} : NSpan{81, 104})
        : std::is_same_v<T, float> ? (AM == AlignMode::Local ? NSpan{81, 104} : NSpan{1, 0})
        : std::is_same_v<T, double> ? (AM == AlignMode::Local ? NSpan{0, 59} : NSpan{0, 79})
                                    : NSpan{1, 0};
    static constexpr size_t kLinScoreAffineF32MaxAlpha = 8;
    // nalpha: passed on AArch64 only (the x86 call is unchanged, so are its objects).
    static bool linear_score_one_row(int backend, int n, size_t nalpha = 0) noexcept {
        if (const int e = score_linear_env()) return e == 2;
        (void)backend;
#if defined(__aarch64__) || defined(_M_ARM64)
        if constexpr (std::is_same_v<T, float> && AM == AlignMode::Local)
            if (nalpha > kLinScoreAffineF32MaxAlpha) return true;
        return !(n >= kLinScoreAffineNeon.lo && n <= kLinScoreAffineNeon.hi);
#else
        (void)n; (void)nalpha;
        return true;
#endif
    }

    template <bool SGR = false>   // SGR: the semi-global runtime ends (sg_*_ entries only)
    double score_affine_scalar(DpBuffer& buf) const {
        return sat_dispatch_([&]<bool Tr, bool Sat>() { return score_affine_scalar_impl<Tr, Sat, SGR>(buf); });
    }
    template <bool Tr, bool Sat, bool SGR = false>
    double score_affine_scalar_impl(DpBuffer& buf) const {
        T go_a = static_cast<T>(params_->gap_open_a);
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        if constexpr (Tr) { go_a = tgoa_[0]; ge_a = tgea_[0]; }
        const std::size_t w = static_cast<std::size_t>(n_) + 1;
        for (auto* v : {&buf.rM, &buf.rX, &buf.rY, &buf.qM, &buf.qX, &buf.qY})
            if (v->size() < w) v->resize(w);
        T* pM = buf.qM.data(); T* pX = buf.qX.data(); T* pY = buf.qY.data();
        T* cM = buf.rM.data(); T* cX = buf.rX.data(); T* cY = buf.rY.data();
        constexpr bool local = AM == AlignMode::Local;
        const T ninf = NINF();
        // row 0 a free start: Local, Glocal with a free B begin (sg_bb_)
        const bool free0 = AM == AlignMode::Local || (AM == AlignMode::Glocal && sgt_bb_<SGR>());
        const bool free_col0 = AM == AlignMode::Glocal && sgt_ab_<SGR>();
        const bool col_end = AM == AlignMode::Glocal && sgt_ae_<SGR>();
        pM[0] = static_cast<T>(0); pX[0] = ninf; pY[0] = ninf;
        for (int j = 1; j <= n_; ++j) {
            pM[j] = free0 ? static_cast<T>(0) : ninf;
            pX[j] = ninf;
            pY[j] = free0 ? ninf : -(go_a + static_cast<T>(j) * ge_a);
        }
        // Semi-global free A end: the best of column n over rows 0..m-1 (row m below)
        T colbest = col_end && m_ > 0 ? std::max({pM[n_], pX[n_], pY[n_]}) : ninf;
        T best = static_cast<T>(0);
        for (int i = 1; i <= m_; ++i) {
            const T* sub;
            if constexpr (Tr) {
                go_a = tgoa_[static_cast<size_t>(i)]; ge_a = tgea_[static_cast<size_t>(i)];
                go_b = tgob_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)];
                cX[0] = local ? ninf : tbx0_[static_cast<size_t>(i)];
                sub = blkT_ + static_cast<std::size_t>(rs_[static_cast<size_t>(i) - 1]) * nalpha_;
            } else {
                cX[0] = local ? ninf : -(go_b + static_cast<T>(i) * ge_b);
                sub = blkT_ + static_cast<std::size_t>(a_idx_[i - 1]) * nalpha_;
            }
            cM[0] = local ? static_cast<T>(0) : ninf;
            cY[0] = ninf;
            if (free_col0) { cM[0] = static_cast<T>(0); cX[0] = ninf; }
            // The left cell (j-1) rides in registers: read back from cM/cX/cY (which may
            // alias the p rows as far as the compiler knows), clang re-loaded the values
            // it had just stored, a store-forward on the Y chain.
            T lM = cM[0], lX = cX[0], lY = cY[0];
            const uint8_t* bcode = b_idx_.data();
            for (int j = 1; j <= n_; ++j) {
                T m_val = nw_add_s<Sat, T>(std::max({pM[j-1], pX[j-1], pY[j-1]}), sub[bcode[j - 1]]);
                // The open from max(M, Y) / max(M, X) first: (v - go) - ge is monotone in v,
                // so this is the three-way max's value exactly (the inter-pair kernels' form),
                // and it leaves clang's SLP vectorizer no isomorphic pairs to pack onto the
                // Y chain (it did, with shuffles: 2.3x gcc on scalar Global).
                const T x_val = std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(pM[j], pY[j]), go_b), ge_b), nw_sub_s<Sat>(pX[j], ge_b));
                const T y_val = std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(lM, lX), go_a), ge_a), nw_sub_s<Sat>(lY, ge_a));
                if constexpr (local) {
                    m_val = std::max(m_val, static_cast<T>(0));
                    best = std::max(best, std::max({m_val, x_val, y_val}));
                }
                cM[j] = m_val; cX[j] = x_val; cY[j] = y_val;
                lM = m_val; lX = x_val; lY = y_val;
            }
            if (col_end && i < m_) colbest = std::max(colbest, std::max({cM[n_], cX[n_], cY[n_]}));
            std::swap(pM, cM); std::swap(pX, cX); std::swap(pY, cY);
        }
        if constexpr (local) return static_cast<double>(best);
        else if constexpr (AM == AlignMode::Glocal) {   // the ends: row m (free B end) or (m, n), column n
            T b = std::max({pM[n_], pX[n_], pY[n_]});
            if (sgt_be_<SGR>()) for (int j = 0; j < n_; ++j) b = std::max(b, std::max({pM[j], pX[j], pY[j]}));
            return static_cast<double>(std::max(b, colbest));
        }
        else return static_cast<double>(std::max({pM[n_], pX[n_], pY[n_]}));
    }

    template <bool SGR = false>   // SGR: the semi-global runtime ends (sg_*_ entries only)
    double score_linear_scalar(DpBuffer& buf) const {
        return sat_dispatch_([&]<bool Tr, bool Sat>() { return score_linear_scalar_impl<Tr, Sat, SGR>(buf); });
    }
    template <bool Tr, bool Sat, bool SGR = false>
    double score_linear_scalar_impl(DpBuffer& buf) const {
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T ge_b = static_cast<T>(params_->gap_extend_b);
        if constexpr (Tr) ge_a = tgea_[0];
        const std::size_t w = static_cast<std::size_t>(n_) + 1;
        if (buf.rM.size() < w) buf.rM.resize(w);
        if (buf.qM.size() < w) buf.qM.resize(w);
        T* prev = buf.qM.data(); T* cur = buf.rM.data();
        constexpr bool local = AM == AlignMode::Local;
        const bool free0 = AM == AlignMode::Local || (AM == AlignMode::Glocal && sgt_bb_<SGR>());
        const bool free_col0 = AM == AlignMode::Glocal && sgt_ab_<SGR>();
        const bool col_end = AM == AlignMode::Glocal && sgt_ae_<SGR>();
        prev[0] = static_cast<T>(0);
        for (int j = 1; j <= n_; ++j) prev[j] = free0 ? static_cast<T>(0) : -static_cast<T>(j) * ge_a;
        T colbest = col_end && m_ > 0 ? prev[n_] : NINF();   // semi-global: column n, rows < m
        double best = 0.0;
        for (int i = 1; i <= m_; ++i) {
            const T* sub;
            if constexpr (Tr) {
                ge_a = tgea_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)];
                cur[0] = local ? static_cast<T>(0) : tbx0_[static_cast<size_t>(i)];
                sub = blkT_ + static_cast<std::size_t>(rs_[static_cast<size_t>(i) - 1]) * nalpha_;
            } else {
                cur[0] = local ? static_cast<T>(0) : -static_cast<T>(i) * ge_b;
                sub = blkT_ + static_cast<std::size_t>(a_idx_[i - 1]) * nalpha_;
            }
            if (free_col0) cur[0] = static_cast<T>(0);
            T left = cur[0];   // in a register, as in score_affine_scalar_impl
            const uint8_t* bcode = b_idx_.data();
            T rowmax = static_cast<T>(0);
            for (int j = 1; j <= n_; ++j) {
                T v;
                if constexpr (local && nw_is_int<T>) {   // the clamp off the left carry (see nw_opaque)
                    const T t = std::max<T>(std::max<T>(nw_add_s<Sat, T>(prev[j-1], sub[bcode[j - 1]]), nw_sub_s<Sat, T>(prev[j], ge_b)), static_cast<T>(0));
                    v = std::max<T>(nw_opaque(t), nw_sub_s<Sat, T>(left, ge_a));
                    rowmax = std::max(rowmax, v);
                } else {
                    v = std::max({nw_add_s<Sat, T>(prev[j-1], sub[bcode[j - 1]]), nw_sub_s<Sat, T>(prev[j], ge_b), nw_sub_s<Sat, T>(left, ge_a)});
                    if constexpr (local) {
                        v = std::max(v, static_cast<T>(0));
                        rowmax = std::max(rowmax, v);
                    }
                }
                cur[j] = v;
                left = v;
            }
            if constexpr (local) if (rowmax > best) best = rowmax;
            if (col_end && i < m_) colbest = std::max(colbest, cur[n_]);
            std::swap(prev, cur);
        }
        if constexpr (AM == AlignMode::Glocal) {   // the ends: row m (free B end) or (m, n), column n
            T b = prev[n_];
            if (sgt_be_<SGR>()) for (int j = 0; j < n_; ++j) b = std::max(b, prev[j]);
            return static_cast<double>(std::max(b, colbest));
        }
        return local ? best : static_cast<double>(prev[n_]);
    }

    // Local fills: the best cell of row i, found AFTER the row.  The fill keeps only a
    // running rowmax = max over the row of max(M, X, Y) (one maxsd per cell, no branch);
    // when it beats best_local, the first column from j0 holding it is exactly the cell
    // the old in-loop strict-`>` scan stopped at (an equal later cell never replaced it),
    // and the table is picked by the same M>X>Y rule.  In the loop, gcc compiled that
    // scan to compare-and-branch per cell, mispredicted on unrelated sequences.
    template <class V>
    void local_row_best_(const V* cM, const V* cX, const V* cY, int j0, V rowmax, int i,
                         V& best_local) {
        int j = j0;
        while (!(std::max({cM[j], cX[j], cY[j]}) == rowmax)) ++j;
        const V m_val = cM[j], x_val = cX[j], y_val = cY[j];
        best_local = rowmax; best_i_ = i; best_j_ = j;
        if      (m_val >= x_val && m_val >= y_val) best_tbl_ = TBTable::M;
        else if (x_val >= y_val)                    best_tbl_ = TBTable::X;
        else                                         best_tbl_ = TBTable::Y;
    }

    template <bool SGR = false>   // SGR: the semi-global runtime ends (sg_*_ entries only)
    void viterbi_affine(DpBuffer& buf) {
        sat_dispatch_([&]<bool Tr, bool Sat>() { viterbi_affine_impl<Tr, Sat, SGR>(buf); });
    }
    template <bool Tr, bool Sat, bool SGR = false>
    void viterbi_affine_impl(DpBuffer& buf) {
        band_fill(buf.VM, NINF());
        band_fill(buf.VX, NINF());
        band_fill(buf.VY, NINF());

        // Gap penalties in the Viterbi precision T.  Converting once, up front, is what
        // makes this scalar fill bit-exact with the T-typed simd kernel: both then do
        // (v - go) - ge in T with the same left association, so their VM/VX/VY tables
        // agree to the last bit (which the argmax tracebacks below depend on).
        // Tracked: the same, per row (the arrays hold the same casts).
        T go_a = static_cast<T>(params_->gap_open_a);
        T ge_a = static_cast<T>(params_->gap_extend_a);
        T go_b = static_cast<T>(params_->gap_open_b);
        T ge_b = static_cast<T>(params_->gap_extend_b);

        if constexpr (AM != AlignMode::Local) {
            at_<SGR>(buf.VM, 0, 0) = static_cast<T>(0);
            const int bi = border_rows(), bj = border_cols();
            if constexpr (Tr) {
                for (int i = 1; i <= bi; ++i) at_<SGR>(buf.VX, i, 0) = tbx0_[static_cast<size_t>(i)];
                if constexpr (AM == AlignMode::Global)
                    for (int j = 1; j <= bj; ++j) at_<SGR>(buf.VY, 0, j) = -(tgoa_[0] + static_cast<T>(j) * tgea_[0]);
            } else {
            // VX along column 0: all gaps in B (consuming A), uses gap_b params
            for (int i = 1; i <= bi; ++i)
                at_<SGR>(buf.VX, i, 0) = -(go_b + static_cast<T>(i) * ge_b);
            // VY along row 0: all gaps in A (consuming B), uses gap_a params
            if constexpr (AM == AlignMode::Global)
                for (int j = 1; j <= bj; ++j)
                    at_<SGR>(buf.VY, 0, j) = -(go_a + static_cast<T>(j) * ge_a);
            }
            if constexpr (AM == AlignMode::Glocal) {
                if (sgt_bb_<SGR>()) {   // row 0: a free start at any column
                    for (int j = 0; j <= n_; ++j) at_<SGR>(buf.VM, 0, j) = static_cast<T>(0);
                } else {          // Global's Y chain along row 0
                    for (int j = 1; j <= bj; ++j)
                        at_<SGR>(buf.VY, 0, j) = Tr ? -(tgoa_[0] + static_cast<T>(j) * tgea_[0])
                                              : -(go_a + static_cast<T>(j) * ge_a);
                }
                if (sgt_ab_<SGR>())     // column 0: a free start at any row, no X chain
                    for (int i = 1; i <= m_; ++i) { at_<SGR>(buf.VM, i, 0) = static_cast<T>(0); at_<SGR>(buf.VX, i, 0) = NINF(); }
            }
        } else {
            for (int i = 0; i <= m_; ++i) at_<SGR>(buf.VM, i, 0) = static_cast<T>(0);
            for (int j = 0; j <= n_; ++j) at_<SGR>(buf.VM, 0, j) = static_cast<T>(0);
        }

        best_i_ = 0; best_j_ = 0; best_tbl_ = TBTable::M;
        T best_local = static_cast<T>(0);

        // Row pointers, not rat_<SGR>()/at_<SGR>(): run_viterbi cleared the layout flags, so the
        // tables are row-major here, and cell_index()'s layout switch inside the loop is
        // dead weight that gcc unswitches and clang does not.  The left cell rides in
        // registers (clang re-loaded the cells it had just stored), the substitution row
        // is hoisted per row.  Same operands, same order: the tables are unchanged.
        const uint8_t* bcode = b_idx_.data();
        for (int i = 1; i <= m_; ++i) {
            const T* srow;
            if constexpr (Tr) {
                go_a = tgoa_[static_cast<size_t>(i)]; ge_a = tgea_[static_cast<size_t>(i)];
                go_b = tgob_[static_cast<size_t>(i)]; ge_b = tgeb_[static_cast<size_t>(i)];
                srow = blkT_ + static_cast<size_t>(rs_[static_cast<size_t>(i) - 1]) * static_cast<size_t>(nalpha_);
            } else {
                srow = blkT_ + static_cast<size_t>(a_idx_[static_cast<size_t>(i) - 1]) * static_cast<size_t>(nalpha_);
            }
            const size_t rp = static_cast<size_t>(i - 1) * stride_, rc = static_cast<size_t>(i) * stride_;
            const T* pM = buf.VM.data() + rp; const T* pX = buf.VX.data() + rp; const T* pY = buf.VY.data() + rp;
            T* cM = buf.VM.data() + rc; T* cX = buf.VX.data() + rc; T* cY = buf.VY.data() + rc;
            const int j0 = jlo(i), j1 = jhi(i);
            if (j0 > j1) continue;   // an empty band row reads nothing (as before)
            T lM = cM[j0 - 1], lX = cX[j0 - 1], lY = cY[j0 - 1];
            T rowmax = static_cast<T>(0);   // Local: see local_row_best_
            for (int j = j0; j <= j1; ++j) {
                T diag  = std::max({pM[j-1], pX[j-1], pY[j-1]});
                T m_val = nw_add_s<Sat, T>(diag, srow[bcode[static_cast<size_t>(j) - 1]]);
                // X state: gap in B (advance i), uses gap_b params.  Y: gap in A, gap_a.
                // The open from the max of the two opening states first: (v - go) - ge is
                // monotone in v, so the value is the three-way max's exactly (the
                // inter-pair kernels' form), and clang's SLP vectorizer finds no isomorphic
                // subtraction pairs to pack onto the Y chain (it did, with shuffles).
                T x_val = std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(pM[j], pY[j]), go_b), ge_b), nw_sub_s<Sat>(pX[j], ge_b));
                T y_val = std::max(nw_sub_s<Sat>(nw_sub_s<Sat>(std::max(lM, lX), go_a), ge_a), nw_sub_s<Sat>(lY, ge_a));

                if constexpr (AM == AlignMode::Local) {
                    m_val = std::max(m_val, static_cast<T>(0));
                    rowmax = std::max(rowmax, std::max({m_val, x_val, y_val}));
                }

                cM[j] = m_val; cX[j] = x_val; cY[j] = y_val;
                lM = m_val; lX = x_val; lY = y_val;
            }
            if constexpr (AM == AlignMode::Local)
                if (rowmax > best_local) local_row_best_(cM, cX, cY, j0, rowmax, i, best_local);
        }

        if constexpr (AM == AlignMode::Global) {
            T vm = rat_<SGR>(buf.VM, m_, n_), vx = rat_<SGR>(buf.VX, m_, n_), vy = rat_<SGR>(buf.VY, m_, n_);
            viterbi_score_ = std::max({vm, vx, vy});
            best_i_ = m_; best_j_ = n_;
            if      (vm >= vx && vm >= vy) best_tbl_ = TBTable::M;
            else if (vx >= vy)             best_tbl_ = TBTable::X;
            else                            best_tbl_ = TBTable::Y;
        } else if constexpr (AM == AlignMode::Glocal) {
            if constexpr (SGR) sg_end_affine_(buf); else glocal_end_affine_(buf);
        } else {
            viterbi_score_ = best_local;
        }
    }

    // Glocal: the alignment ends at the best cell of row m -- the FIRST column holding the
    // row's maximum (strict >, from the row's first column; the state by M > X > Y, as
    // the other fills pick it).  Over the retained tables (any layout: rat), or the fill's
    // last rolling row(s).
    void glocal_end_affine_(const DpBuffer& buf) {
        const int j0 = jlo0(m_), j1 = jhi0(m_);
        auto v3 = [&](int j) { return std::max({rat(buf.VM, m_, j), rat(buf.VX, m_, j), rat(buf.VY, m_, j)}); };
        int bj = j0; T best = v3(j0);
        for (int j = j0 + 1; j <= j1; ++j) { const T v = v3(j); if (v > best) { best = v; bj = j; } }
        viterbi_score_ = best; best_i_ = m_; best_j_ = bj;
        const T vm = rat(buf.VM, m_, bj), vx = rat(buf.VX, m_, bj), vy = rat(buf.VY, m_, bj);
        if      (vm >= vx && vm >= vy) best_tbl_ = TBTable::M;
        else if (vx >= vy)             best_tbl_ = TBTable::X;
        else                            best_tbl_ = TBTable::Y;
    }
    void glocal_end_linear_(const DpBuffer& buf) {
        const int j0 = jlo0(m_), j1 = jhi0(m_);
        int bj = j0; T best = rat(buf.H, m_, j0);
        for (int j = j0 + 1; j <= j1; ++j) { const T v = rat(buf.H, m_, j); if (v > best) { best = v; bj = j; } }
        viterbi_score_ = best; best_i_ = m_; best_j_ = bj; best_tbl_ = TBTable::M;
    }
    void glocal_end_rows_(const T* rM, const T* rX, const T* rY) {   // Full: columns 0..n
        int bj = 0; T best = std::max({rM[0], rX[0], rY[0]});
        for (int j = 1; j <= n_; ++j) { const T v = std::max({rM[j], rX[j], rY[j]}); if (v > best) { best = v; bj = j; } }
        viterbi_score_ = best; best_i_ = m_; best_j_ = bj;
        const T vm = rM[bj], vx = rX[bj], vy = rY[bj];
        if      (vm >= vx && vm >= vy) best_tbl_ = TBTable::M;
        else if (vx >= vy)             best_tbl_ = TBTable::X;
        else                            best_tbl_ = TBTable::Y;
    }
    void glocal_end_row_(const T* r) {
        int bj = 0; T best = r[0];
        for (int j = 1; j <= n_; ++j) if (r[j] > best) { best = r[j]; bj = j; }
        viterbi_score_ = best; best_i_ = m_; best_j_ = bj; best_tbl_ = TBTable::M;
    }

    // ── Semi-global ends (sg_, kSgFree*) ───────────────────────────────────────
    // The candidates are offered in row-major order and the first of the maxima wins
    // (strict >), the state by M > X > Y: column n's cells of rows 0..m-1 (free A end),
    // then row m -- every column (free B end) or just (m, n).  With sg_ == kSgGlocal that
    // is exactly glocal_end_rows_ / glocal_end_affine_ (row m, the first column holding
    // its best); with no flag, Global's (m, n).
    bool sg_ab_() const noexcept { return AM == AlignMode::Glocal && (sg_ & kSgFreeABegin); }
    bool sg_ae_() const noexcept { return AM == AlignMode::Glocal && (sg_ & kSgFreeAEnd); }
    bool sg_bb_() const noexcept { return AM == AlignMode::Glocal && (sg_ & kSgFreeBBegin); }
    bool sg_be_() const noexcept { return AM == AlignMode::Glocal && (sg_ & kSgFreeBEnd); }
    bool sg_is_glocal_() const noexcept { return AM != AlignMode::Glocal || sg_ == kSgGlocal; }
    // ── The runtime-ends (SGR) code: reached through one out-of-line entry ──────────────
    // Every path for ends other than glocal's leaves the hot functions through one call to an
    // entry below, defined after the class; every SGR instantiation (the fills, walks, score
    // paths and end searches with SGR = true) is made from these entries, compiled with the
    // rest of the engine (engine_<type>.cpp).  Kept as calls so the SGR code is no part of the
    // Global / Local / glocal functions: in the old bindings unit, at gcc's inlining limit,
    // even cold in-unit trampolines (4ff2b30) made gcc re-decide inlining across the Glocal
    // engine (int16 linear glocal path +3.3 % instructions on nighthaven).
    void sg_run_viterbi_(DpBuffer& buf);                 // run_viterbi, SGR
    double sg_compute_score_(DpBuffer& buf);             // compute_score (Full), SGR
    // The affine SGR walk (walk_affine_impl<SGR>), recorded into a per-thread buffer that
    // walk_affine's cold branch replays into the caller's emit, last move first as the walk
    // emits them.  The replay is inlined there and flattened (emit and all it calls inlined
    // too): a closure that reaches an out-of-line call -- emit handed to a cold trampoline
    // (4ff2b30), or called out of line from the cold branch -- takes the address of every
    // local it captures by reference, which then lives in memory in the hot walk as well.
    // (The linear walk takes every end set itself, at the borders: walk_linear_impl.)
    struct SgStep { int i, j, k; TBTable t; bool open; };
    const std::vector<SgStep>& sg_walk_record_(const DpBuffer& buf) const;
    template <class Emit>
    [[gnu::always_inline, gnu::flatten]] void sg_walk_replay_(const DpBuffer& buf, Emit& emit) const {
        for (const SgStep& s : sg_walk_record_(buf)) {
            if constexpr (GM == GapModel::Linear) emit(s.k, s.i, s.j);
            else                                  emit(s.t, s.i, s.j, s.open);
        }
    }
    // The ends as the fills and walks read them: SGR (runtime ends, other than glocal's) the
    // flags, else glocal's fixed at compile time.  The flags read at every step / row cost
    // the glocal linear path 2-3 % on NEON (M1: miRNA, DNA L100) against main's constants.
    template <bool SGR> bool sgt_ab_() const noexcept { if constexpr (SGR) return sg_ab_(); else return false; }
    template <bool SGR> bool sgt_ae_() const noexcept { if constexpr (SGR) return sg_ae_(); else return false; }
    template <bool SGR> bool sgt_bb_() const noexcept { if constexpr (SGR) return sg_bb_(); else return AM == AlignMode::Glocal; }
    template <bool SGR> bool sgt_be_() const noexcept { if constexpr (SGR) return sg_be_(); else return AM == AlignMode::Glocal; }
    struct SgEnd {
        T best{}; int i = -1, j = 0; TBTable t = TBTable::M;
        void offer(int ci, int cj, T vm, T vx, T vy) noexcept {
            const T v = std::max({vm, vx, vy});
            if (i >= 0 && !(v > best)) return;
            best = v; i = ci; j = cj;
            t = (vm >= vx && vm >= vy) ? TBTable::M : (vx >= vy ? TBTable::X : TBTable::Y);
        }
    };
    void sg_take_(const SgEnd& e) noexcept {
        viterbi_score_ = e.best; best_i_ = e.i; best_j_ = e.j; best_tbl_ = e.t;
    }
    // Row m's candidates from its (Full, row-major) rows rM/rX/rY, columns 0..n.
    void sg_offer_last_row_(SgEnd& e, const T* rM, const T* rX, const T* rY) const noexcept {
        if (sg_be_()) { for (int j = 0; j <= n_; ++j) e.offer(m_, j, rM[j], rX[j], rY[j]); }
        else          e.offer(m_, n_, rM[n_], rX[n_], rY[n_]);
    }
    // Over the retained tables (any layout: rat).  Full band only (a banded problem with
    // other ends than glocal's is refused: check_problem).
    void sg_end_affine_(const DpBuffer& buf) {   // (SGR fills only)
        if (sg_is_glocal_()) { glocal_end_affine_(buf); return; }
        SgEnd e;
        if (sg_ae_())
            for (int i = 0; i < m_; ++i) e.offer(i, n_, rat_sg_(buf.VM, i, n_), rat_sg_(buf.VX, i, n_), rat_sg_(buf.VY, i, n_));
        auto cell = [&](int j) { e.offer(m_, j, rat_sg_(buf.VM, m_, j), rat_sg_(buf.VX, m_, j), rat_sg_(buf.VY, m_, j)); };
        if (sg_be_()) { for (int j = 0; j <= n_; ++j) cell(j); }
        else          cell(n_);
        sg_take_(e);
    }
    // Every end cell once (the soft path's Z and backward seeds): row m's band (a free B
    // end) or (m, n), and column n of rows 0..m-1 (a free A end; Full band only).
    template <class F>
    void sg_for_end_cells_(F&& f) const {
        if (sg_be_()) { for (int j = jlo0(m_); j <= jhi0(m_); ++j) f(m_, j); }
        else          f(m_, n_);
        if (sg_ae_()) for (int i = 0; i < m_; ++i) f(i, n_);
    }
    void sg_end_linear_(const DpBuffer& buf) {   // (SGR fills only)
        if (sg_is_glocal_()) { glocal_end_linear_(buf); return; }
        SgEnd e; const T ninf = NINF();
        if (sg_ae_())
            for (int i = 0; i < m_; ++i) e.offer(i, n_, rat_sg_(buf.H, i, n_), ninf, ninf);
        if (sg_be_()) { for (int j = 0; j <= n_; ++j) e.offer(m_, j, rat_sg_(buf.H, m_, j), ninf, ninf); }
        else          e.offer(m_, n_, rat_sg_(buf.H, m_, n_), ninf, ninf);
        sg_take_(e);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Forward-backward — Linear gap model
    // ═════════════════════════════════════════════════════════════════════════

    void fwdbwd_linear(DpBuffer& buf) {
        // ── Forward ──
        banded_fill(buf.F);

        if constexpr (AM != AlignMode::Local) {
            sat(buf.F, 0, 0) = 0.0;
            const int bi = border_rows(), bj = border_cols();
            if (tr_) build_dbx0_();
            for (int i = 1; i <= bi; ++i)
                sat(buf.F, i, 0) = tr_ ? dbx0_[static_cast<size_t>(i)] : -static_cast<double>(i) * params_->gap_extend_b;
            if constexpr (AM == AlignMode::Global)
                for (int j = 1; j <= bj; ++j)
                    sat(buf.F, 0, j) = -static_cast<double>(j) * drow_ge_a(0);
            if constexpr (AM == AlignMode::Glocal) {
                if (sg_bb_()) { for (int j = 0; j <= n_; ++j) sat(buf.F, 0, j) = 0.0; }   // row 0: a free start
                else for (int j = 1; j <= bj; ++j) sat(buf.F, 0, j) = -static_cast<double>(j) * drow_ge_a(0);
                if (sg_ab_()) for (int i = 1; i <= m_; ++i) sat(buf.F, i, 0) = 0.0;          // column 0: a free start
            }
        } else {
            for (int i = 0; i <= m_; ++i) sat(buf.F, i, 0) = 0.0;
            for (int j = 0; j <= n_; ++j) sat(buf.F, 0, j) = 0.0;
        }

        for (int i = 1; i <= m_; ++i) {
            for (int j = jlo(i); j <= jhi(i); ++j) {
                double v = lse3(
                    srat(buf.F, i-1, j-1) + sub(i, j),
                    srat(buf.F, i-1, j)   - drow_ge_b(i),
                    srat(buf.F, i,   j-1) - drow_ge_a(i)
                );
                if constexpr (AM == AlignMode::Local) v = lse2(v, 0.0);
                sat(buf.F, i, j) = v;
            }
        }

        if constexpr (AM == AlignMode::Global) {
            log_z_ = srat(buf.F, m_, n_);
        } else if constexpr (AM == AlignMode::Glocal) {   // the end cells (sg_end_cell_)
            log_z_ = NEG_INF;
            sg_for_end_cells_([&](int i, int j) { log_z_ = lse2(log_z_, srat(buf.F, i, j)); });
        } else {
            log_z_ = NEG_INF;
            for (int i = 0; i <= m_; ++i)
                for (int j = jlo0(i); j <= jhi0(i); ++j)
                    log_z_ = lse2(log_z_, srat(buf.F, i, j));
        }

        // ── Backward ──
        if constexpr (AM == AlignMode::Global) {
            band_fill(buf.B, NEG_INF);
            sat(buf.B, m_, n_) = 0.0;
        } else if constexpr (AM == AlignMode::Glocal) {
            band_fill(buf.B, NEG_INF);
            sg_for_end_cells_([&](int i, int j) { sat(buf.B, i, j) = 0.0; });
        } else {
            band_fill(buf.B, 0.0);
        }

        for (int i = m_; i >= 0; --i) {
            for (int j = jhi0(i); j >= jlo0(i); --j) {
                double bval = srat(buf.B, i, j);
                if (bval == NEG_INF) continue;
                if (i > 0 && j > 0)
                    sat(buf.B,i-1,j-1) = lse2(srat(buf.B,i-1,j-1),
                                              bval + sub(i, j));
                if (i > 0)
                    sat(buf.B,i-1,j)   = lse2(srat(buf.B,i-1,j),   bval - drow_ge_b(i));
                if (j > 0)
                    sat(buf.B,i,j-1)   = lse2(srat(buf.B,i,j-1),   bval - drow_ge_a(i));
            }
        }
    }

    // Local borders are constants (a free start), not gap moves: the forward pass sets
    // F(i,0) = F(0,j) = 0 rather than deriving them from a neighbour minus a gap cost,
    // so a gap transition INTO a border cell does not exist and must not be counted,
    // even though the backward pass leaves finite values there.  Global borders really
    // are charged gap runs, so there the border targets stay in.
    // Glocal's row 0 is such a border too (a free start; FY / F there is -inf or 0 by
    // fiat, not a gap move), while its column 0 is Global's charged chain: so the gap
    // targets are counted from column kGapTargetMinJ (gaps in B: Local 1) and from row
    // kGapTargetMinI (gaps in A: Local and Glocal 1).
    // The semi-global ends move them per problem: a free A begin makes column 0 a free
    // start (gaps in B from column 1), a charged row 0 (no free B begin) holds real gap
    // moves in A (from row 0).  Glocal's ends give the constants it always had.
    static constexpr int kGapTargetMinJ0 = (AM == AlignMode::Local) ? 1 : 0;
    static constexpr int kGapTargetMinI0 = (AM == AlignMode::Global) ? 0 : 1;
    int gap_min_j_() const noexcept { return (AM == AlignMode::Glocal && sg_ab_()) ? 1 : kGapTargetMinJ0; }
    int gap_min_i_() const noexcept { return (AM == AlignMode::Glocal && !sg_bb_()) ? 0 : kGapTargetMinI0; }

    void soft_grad_linear(const DpBuffer& buf, AlignParams& grad) const {
        double* gblk = grad_block(grad);
        // Matrix gradient: match steps (i-1,j-1) → (i,j)
        for (int i = 1; i <= m_; ++i) {
            for (int j = jlo(i); j <= jhi(i); ++j) {
                double bval = srat(buf.B, i, j);
                if (bval == NEG_INF) continue;
                double log_p = srat(buf.F, i-1, j-1)
                               + sub(i, j)
                               + bval - log_z_;
                gblk[sub_off(i, j)] += std::exp(log_p);
            }
        }

        // gap_extend_b: B-gap steps (i-1,j) → (i,j), cost = -gap_extend_b
        for (int i = 1; i <= m_; ++i) {
            for (int j = std::max(gap_min_j_(), jlo0(i)); j <= jhi0(i); ++j) {
                double bval = srat(buf.B, i, j);
                if (bval == NEG_INF) continue;
                double fval = srat(buf.F, i-1, j);
                if (fval == NEG_INF) continue;
                grad.gap_extend_b -= std::exp(fval - params_->gap_extend_b + bval - log_z_);
            }
        }

        // gap_extend_a: A-gap steps (i,j-1) → (i,j), cost = -gap_extend_a
        for (int i = gap_min_i_(); i <= m_; ++i) {
            for (int j = std::max(1, jlo0(i)); j <= jhi0(i); ++j) {
                double bval = srat(buf.B, i, j);
                if (bval == NEG_INF) continue;
                double fval = srat(buf.F, i, j-1);
                if (fval == NEG_INF) continue;
                grad.gap_extend_a -= std::exp(fval - params_->gap_extend_a + bval - log_z_);
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Forward-backward — Affine gap model
    // ═════════════════════════════════════════════════════════════════════════

    void fwdbwd_affine(DpBuffer& buf) {
        // ── Forward ──
        band_fill(buf.FM, NEG_INF);
        band_fill(buf.FX, NEG_INF);
        band_fill(buf.FY, NEG_INF);

        if constexpr (AM != AlignMode::Local) {
            sat(buf.FM, 0, 0) = 0.0;
            const int bi = border_rows(), bj = border_cols();
            if (tr_) build_dbx0_();
            for (int i = 1; i <= bi; ++i)
                sat(buf.FX, i, 0) = tr_ ? dbx0_[static_cast<size_t>(i)]
                                        : -(params_->gap_open_b + static_cast<double>(i) * params_->gap_extend_b);
            if constexpr (AM == AlignMode::Global)
                for (int j = 1; j <= bj; ++j)
                    sat(buf.FY, 0, j) = -(drow_go_a(0) + static_cast<double>(j) * drow_ge_a(0));
            if constexpr (AM == AlignMode::Glocal) {
                if (sg_bb_()) { for (int j = 0; j <= n_; ++j) sat(buf.FM, 0, j) = 0.0; }   // row 0: a free start
                else for (int j = 1; j <= bj; ++j)
                    sat(buf.FY, 0, j) = -(drow_go_a(0) + static_cast<double>(j) * drow_ge_a(0));
                if (sg_ab_())   // column 0: a free start
                    for (int i = 1; i <= m_; ++i) { sat(buf.FM, i, 0) = 0.0; sat(buf.FX, i, 0) = NEG_INF; }
            }
        } else {
            for (int i = 0; i <= m_; ++i) sat(buf.FM, i, 0) = 0.0;
            for (int j = 0; j <= n_; ++j) sat(buf.FM, 0, j) = 0.0;
        }

        for (int i = 1; i <= m_; ++i) {
            for (int j = jlo(i); j <= jhi(i); ++j) {
                double diag  = lse3(srat(buf.FM,i-1,j-1), srat(buf.FX,i-1,j-1), srat(buf.FY,i-1,j-1));
                double m_val = diag + sub(i, j);
                const double gob = drow_go_b(i), geb = drow_ge_b(i), goa = drow_go_a(i), gea = drow_ge_a(i);
                double x_val = lse3(
                    srat(buf.FM,i-1,j) - gob - geb,
                    srat(buf.FX,i-1,j)       - geb,
                    srat(buf.FY,i-1,j) - gob - geb);
                double y_val = lse3(
                    srat(buf.FM,i,j-1) - goa - gea,
                    srat(buf.FX,i,j-1) - goa - gea,
                    srat(buf.FY,i,j-1)       - gea);
                if constexpr (AM == AlignMode::Local) m_val = lse2(m_val, 0.0);
                sat(buf.FM, i, j) = m_val; sat(buf.FX, i, j) = x_val; sat(buf.FY, i, j) = y_val;
            }
        }

        if constexpr (AM == AlignMode::Global) {
            log_z_ = lse3(srat(buf.FM,m_,n_), srat(buf.FX,m_,n_), srat(buf.FY,m_,n_));
        } else if constexpr (AM == AlignMode::Glocal) {   // the end cells (sg_end_cell_)
            log_z_ = NEG_INF;
            sg_for_end_cells_([&](int i, int j) {
                log_z_ = lse2(log_z_, lse3(srat(buf.FM,i,j), srat(buf.FX,i,j), srat(buf.FY,i,j)));
            });
        } else {
            log_z_ = NEG_INF;
            for (int i = 0; i <= m_; ++i)
                for (int j = jlo0(i); j <= jhi0(i); ++j)
                    log_z_ = lse2(log_z_, lse3(srat(buf.FM,i,j), srat(buf.FX,i,j), srat(buf.FY,i,j)));
        }

        // ── Backward ──
        if constexpr (AM == AlignMode::Global) {
            band_fill(buf.BM, NEG_INF);
            band_fill(buf.BX, NEG_INF);
            band_fill(buf.BY, NEG_INF);
            sat(buf.BM,m_,n_) = 0.0; sat(buf.BX,m_,n_) = 0.0; sat(buf.BY,m_,n_) = 0.0;
        } else if constexpr (AM == AlignMode::Glocal) {
            band_fill(buf.BM, NEG_INF);
            band_fill(buf.BX, NEG_INF);
            band_fill(buf.BY, NEG_INF);
            sg_for_end_cells_([&](int i, int j) { sat(buf.BM,i,j) = 0.0; sat(buf.BX,i,j) = 0.0; sat(buf.BY,i,j) = 0.0; });
        } else {
            band_fill(buf.BM, 0.0);
            band_fill(buf.BX, 0.0);
            band_fill(buf.BY, 0.0);
        }

        for (int i = m_; i >= 0; --i) {
            for (int j = jhi0(i); j >= jlo0(i); --j) {
                double bm = srat(buf.BM,i,j), bx = srat(buf.BX,i,j), by = srat(buf.BY,i,j);

                if (bm != NEG_INF && i > 0 && j > 0) {
                    double contrib = bm + sub(i, j);
                    sat(buf.BM,i-1,j-1) = lse2(srat(buf.BM,i-1,j-1), contrib);
                    sat(buf.BX,i-1,j-1) = lse2(srat(buf.BX,i-1,j-1), contrib);
                    sat(buf.BY,i-1,j-1) = lse2(srat(buf.BY,i-1,j-1), contrib);
                }
                // X state (gap in B) contribution to predecessors at (i-1,j)
                if (bx != NEG_INF && i > 0) {
                    const double gob = drow_go_b(i), geb = drow_ge_b(i);
                    sat(buf.BM,i-1,j) = lse2(srat(buf.BM,i-1,j), bx - gob - geb);
                    sat(buf.BX,i-1,j) = lse2(srat(buf.BX,i-1,j), bx - geb);
                    sat(buf.BY,i-1,j) = lse2(srat(buf.BY,i-1,j), bx - gob - geb);
                }
                // Y state (gap in A) contribution to predecessors at (i,j-1)
                if (by != NEG_INF && j > 0) {
                    const double goa = drow_go_a(i), gea = drow_ge_a(i);
                    sat(buf.BM,i,j-1) = lse2(srat(buf.BM,i,j-1), by - goa - gea);
                    sat(buf.BX,i,j-1) = lse2(srat(buf.BX,i,j-1), by - goa - gea);
                    sat(buf.BY,i,j-1) = lse2(srat(buf.BY,i,j-1), by - gea);
                }
            }
        }
    }

    void soft_grad_affine(const DpBuffer& buf, AlignParams& grad) const {
        double* gblk = grad_block(grad);
        // Matrix gradient: match steps
        for (int i = 1; i <= m_; ++i) {
            for (int j = jlo(i); j <= jhi(i); ++j) {
                double bm = srat(buf.BM, i, j);
                if (bm == NEG_INF) continue;
                double pred  = lse3(srat(buf.FM,i-1,j-1), srat(buf.FX,i-1,j-1), srat(buf.FY,i-1,j-1));
                double log_p = pred + sub(i, j) + bm - log_z_;
                gblk[sub_off(i, j)] += std::exp(log_p);
            }
        }

        // gap_extend_b: expected # of X-state steps (gap in B)
        for (int i = 1; i <= m_; ++i) {
            for (int j = jlo0(i); j <= jhi0(i); ++j) {
                double fx = srat(buf.FX, i, j), bx = srat(buf.BX, i, j);
                if (fx == NEG_INF || bx == NEG_INF) continue;
                grad.gap_extend_b -= std::exp(fx + bx - log_z_);
            }
        }

        // gap_extend_a: expected # of Y-state steps (gap in A)
        for (int i = 0; i <= m_; ++i) {
            for (int j = std::max(1, jlo0(i)); j <= jhi0(i); ++j) {
                double fy = srat(buf.FY, i, j), by = srat(buf.BY, i, j);
                if (fy == NEG_INF || by == NEG_INF) continue;
                grad.gap_extend_a -= std::exp(fy + by - log_z_);
            }
        }

        // gap_open_b: expected # of B-gap openings (M→X or Y→X transitions).  Local
        // border X cells are unreachable (FX = -inf there), so no opening lands on one.
        for (int i = 1; i <= m_; ++i) {
            for (int j = std::max(gap_min_j_(), jlo0(i)); j <= jhi0(i); ++j) {
                double bx = srat(buf.BX, i, j);
                if (bx == NEG_INF) continue;
                double fm = srat(buf.FM, i-1, j), fy_prev = srat(buf.FY, i-1, j);
                double log_open = lse2(fm, fy_prev)
                                  - params_->gap_open_b - params_->gap_extend_b
                                  + bx - log_z_;
                if (log_open > -700) grad.gap_open_b -= std::exp(log_open);
            }
        }

        // gap_open_a: expected # of A-gap openings (M→Y or X→Y transitions)
        for (int i = gap_min_i_(); i <= m_; ++i) {
            for (int j = std::max(1, jlo0(i)); j <= jhi0(i); ++j) {
                double by = srat(buf.BY, i, j);
                if (by == NEG_INF) continue;
                double fm = srat(buf.FM, i, j-1), fx_prev = srat(buf.FX, i, j-1);
                double log_open = lse2(fm, fx_prev)
                                  - params_->gap_open_a - params_->gap_extend_a
                                  + by - log_z_;
                if (log_open > -700) grad.gap_open_a -= std::exp(log_open);
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Forward-backward — scaled probability space (SoftImpl::Scaled)
    // ═════════════════════════════════════════════════════════════════════════
    //
    // The same recurrences as fwdbwd_linear/fwdbwd_affine with exp() applied: every
    // log-space lse becomes a +, every +score a ×exp(score), so a cell costs only
    // multiply-adds.  exp() runs |Σ|² + 4 times per problem, log() once.
    //
    // Range.  Each forward row i is stored times 2^-S[i] (S[i] cumulative; the factor
    // is a power of two, so rescaling is exact; the row max lands in [1, 2)), each
    // backward row times 2^-T[i], and Z = 2^ze · zr.  Posteriors are then
    // F̂·B̂ · 2^(S+T-ze)/zr, an ldexp — no exp.
    //
    // All terms are non-negative, so normal values carry full relative precision, and
    // the only error is MASS LOST to the bottom of the double range: a term that went
    // subnormal or to 0 (a deep cell, a weight like exp(-100), a local free start
    // 2^-S).  Any lost term is below DBL_MIN in its row's scaled units (times 2^-k if
    // the rescale scaled the row UP), and mass lost at a cell moves any posterior —
    // and Z — by at most its own posterior, F_lost·B/Z = lost · B̂ · 2^(S+T-ze)/zr.
    // With B̂ (or F̂) at most 2 after rescaling, each row's possible damage is bounded
    // by quantities already in hand, so the run sums that bound and fails (returns
    // false) when it exceeds 2^-45 (kSpLossTol), or when a weight or a row overflows.  The
    // bound is rigorous, not a heuristic: a pair passes exactly when nothing that was
    // lost could matter at the tolerance.  What fails in practice: a row whose forward
    // and backward mass sit ~1000 binary orders apart (extreme score ranges, very low
    // temperature), or a step score beyond ~+709 (exp overflows).  SoftImpl decides
    // whether that throws or falls back to the log path.

    void run_fwdbwd(DpBuffer& buf) {
        soft_counts_ready_ = false;

        soft_f32_used_ = false;
        if (soft_impl_ != SoftImpl::Log) {
            bool ok = false;
            // float32 pairs: the float32 scaled pass first; a pair whose weights or lost-mass
            // bound do not fit float32 (a step score past ~88 nats, or very low T) reruns
            // in double before SoftImpl decides anything.
            // No refusal state is carried between runs (a shared count made a batch's
            // precision per pair depend on thread timing); a batch skips the attempt for the
            // pairs that refused it before, by turning soft_f32 off for them.
            // Short pairs on the wide levels run double directly (soft_f32_fits).
            if constexpr (std::is_same_v<T, float>)
                if (soft_f32_ && soft_f32_fits((backend_ == kBackendAuto) ? global_default_backend() : backend_,
                                               static_cast<size_t>(nalpha_), m_, n_,
                                               GM == GapModel::Linear, false))
                    ok = fwdbwd_scaled<float>(buf);
            if (!ok) ok = fwdbwd_scaled<double>(buf);
            if (ok) {
                soft_scaled_used_ = soft_counts_ready_ = true;
                log_z_ *= soft_temp_;
                return;
            }
            if (soft_impl_ == SoftImpl::Scaled)
                throw std::domain_error(
                    "nwgrad: soft path: this pair's dynamic range does not fit the scaled "
                    "probability-space forward-backward (lengths " + std::to_string(m_) +
                    " x " + std::to_string(n_) + "; mass lost to underflow could move the "
                    "result by more than 2^-45, or a step score exceeds ~709 so exp() "
                    "overflows — typically a very low temperature or extreme scores). "
                    "Use soft_impl=\"scaled_or_log\" (falls back per pair) or \"log\".");
        }
        soft_scaled_used_ = false;
        ensure_fwdbwd_buf(buf);
        if (soft_temp_ == 1.0) {
            if constexpr (GM == GapModel::Linear) fwdbwd_linear(buf);
            else                                   fwdbwd_affine(buf);
            if (want_post_) posterior_rows_log(buf);
            if (tr_) soft_record_log_(buf);   // tracked: the per-row record, now
            return;   // soft_grad() sweeps the tables lazily, as it always has
        }
        // T != 1: run the log path on θ/T, and sweep the gradient NOW, while params_ and
        // log_z_ still describe θ/T; the counts are kept like the scaled path's.
        const AlignParams* orig = params_;
        const double* orig_blk = blk_;
        const AlignParams tp = (*orig) * (1.0 / soft_temp_);
        params_ = &tp;
        blk_ = tp.matrix.data();
        try {
            if (tr_) {   // the per-row record, of theta/T
                if constexpr (GM == GapModel::Linear) fwdbwd_linear(buf); else fwdbwd_affine(buf);
                if (want_post_) posterior_rows_log(buf);
                soft_record_log_(buf);
                params_ = orig; blk_ = orig_blk;
                log_z_ *= soft_temp_;
                soft_counts_ready_ = true;
                return;
            }
            AlignParams g = AlignParams::zeros_like(tp);
            if constexpr (GM == GapModel::Linear) { fwdbwd_linear(buf); soft_grad_linear(buf, g); }
            else                                   { fwdbwd_affine(buf); soft_grad_affine(buf, g); }
            if (want_post_) posterior_rows_log(buf);
            const size_t nn = static_cast<size_t>(nalpha_) * nalpha_;
            scnt_.assign(g.matrix.data(), g.matrix.data() + nn);
            sg_go_a_ = g.gap_open_a; sg_ge_a_ = g.gap_extend_a;
            sg_go_b_ = g.gap_open_b; sg_ge_b_ = g.gap_extend_b;
        } catch (...) { params_ = orig; blk_ = orig_blk; throw; }
        params_ = orig;
        blk_ = orig_blk;
        log_z_ *= soft_temp_;
        soft_counts_ready_ = true;
    }

    void add_soft_record_(AlignParams& grad) const {
        double* gblk = grad_block(grad);
        const size_t na = static_cast<size_t>(nalpha_);
        for (int i = 1; i <= m_; ++i) {
            double* dst = gblk + static_cast<size_t>(rs_[static_cast<size_t>(i) - 1]) * na;
            const double* src = srec_cnt_.data() + static_cast<size_t>(i - 1) * na;
            for (size_t c = 0; c < na; ++c) dst[c] += src[c];
        }
        for (int i = 0; i <= m_; ++i) {
            const double* g = srec_gap_.data() + 4 * static_cast<size_t>(i);
            grad.gap_ref(gset(i), AlignParams::kOpenA) += g[0];
            grad.gap_ref(gset(i), AlignParams::kExtendA) += g[1];
            if (i > 0) {
                grad.gap_ref(tset(i), AlignParams::kOpenB) += g[2];
                grad.gap_ref(tset(i), AlignParams::kExtendB) += g[3];
            }
        }
    }
    // The tracked log path's record, from the forward/backward tables of params_ (theta,
    // or theta/T): soft_grad_linear / soft_grad_affine's sums, kept per row.
    void soft_record_log_(const DpBuffer& buf) {
        const size_t na = static_cast<size_t>(nalpha_);
        srec_cnt_.assign(static_cast<size_t>(m_) * na, 0.0);
        srec_gap_.assign(4 * (static_cast<size_t>(m_) + 1), 0.0);
        double* G = srec_gap_.data();
        if constexpr (GM == GapModel::Linear) {
            for (int i = 1; i <= m_; ++i)
                for (int j = jlo(i); j <= jhi(i); ++j) {
                    const double bval = srat(buf.B, i, j);
                    if (bval == NEG_INF) continue;
                    srec_cnt_[static_cast<size_t>(i - 1) * na + b_idx_[static_cast<size_t>(j) - 1]] +=
                        std::exp(srat(buf.F, i - 1, j - 1) + sub(i, j) + bval - log_z_);
                }
            for (int i = 1; i <= m_; ++i)
                for (int j = std::max(gap_min_j_(), jlo0(i)); j <= jhi0(i); ++j) {
                    const double bval = srat(buf.B, i, j), fval = srat(buf.F, i - 1, j);
                    if (bval == NEG_INF || fval == NEG_INF) continue;
                    G[4 * i + 3] -= std::exp(fval - drow_ge_b(i) + bval - log_z_);
                }
            for (int i = gap_min_i_(); i <= m_; ++i)
                for (int j = std::max(1, jlo0(i)); j <= jhi0(i); ++j) {
                    const double bval = srat(buf.B, i, j), fval = srat(buf.F, i, j - 1);
                    if (bval == NEG_INF || fval == NEG_INF) continue;
                    G[4 * i + 1] -= std::exp(fval - drow_ge_a(i) + bval - log_z_);
                }
        } else {
            for (int i = 1; i <= m_; ++i)
                for (int j = jlo(i); j <= jhi(i); ++j) {
                    const double bm = srat(buf.BM, i, j);
                    if (bm == NEG_INF) continue;
                    const double pred = lse3(srat(buf.FM, i-1, j-1), srat(buf.FX, i-1, j-1), srat(buf.FY, i-1, j-1));
                    srec_cnt_[static_cast<size_t>(i - 1) * na + b_idx_[static_cast<size_t>(j) - 1]] +=
                        std::exp(pred + sub(i, j) + bm - log_z_);
                }
            for (int i = 1; i <= m_; ++i)
                for (int j = jlo0(i); j <= jhi0(i); ++j) {
                    const double fx = srat(buf.FX, i, j), bx = srat(buf.BX, i, j);
                    if (fx == NEG_INF || bx == NEG_INF) continue;
                    G[4 * i + 3] -= std::exp(fx + bx - log_z_);
                }
            for (int i = 0; i <= m_; ++i)
                for (int j = std::max(1, jlo0(i)); j <= jhi0(i); ++j) {
                    const double fy = srat(buf.FY, i, j), by = srat(buf.BY, i, j);
                    if (fy == NEG_INF || by == NEG_INF) continue;
                    G[4 * i + 1] -= std::exp(fy + by - log_z_);
                }
            for (int i = 1; i <= m_; ++i)
                for (int j = std::max(gap_min_j_(), jlo0(i)); j <= jhi0(i); ++j) {
                    const double bx = srat(buf.BX, i, j);
                    if (bx == NEG_INF) continue;
                    const double lo = lse2(srat(buf.FM, i-1, j), srat(buf.FY, i-1, j))
                                      - drow_go_b(i) - drow_ge_b(i) + bx - log_z_;
                    if (lo > -700) G[4 * i + 2] -= std::exp(lo);
                }
            for (int i = gap_min_i_(); i <= m_; ++i)
                for (int j = std::max(1, jlo0(i)); j <= jhi0(i); ++j) {
                    const double by = srat(buf.BY, i, j);
                    if (by == NEG_INF) continue;
                    const double lo = lse2(srat(buf.FM, i, j-1), srat(buf.FX, i, j-1))
                                      - drow_go_a(i) - drow_ge_a(i) + by - log_z_;
                    if (lo > -700) G[4 * i] -= std::exp(lo);
                }
        }
    }
    // The log path's Global column-0 border (tracked), in double: -(go_b(1) + C_i), C_i
    // the sum of ge_b over rows 1..i (linear: -C_i), by the T-precision rule's runs.
    void build_dbx0_() {
        const size_t m = static_cast<size_t>(m_);
        dbx0_.assign(m + 1, 0.0);
        double csum = 0.0; size_t s0 = 1;
        for (size_t i = 1; i <= m; ++i) {
            const double ge = drow_ge_b(static_cast<int>(i));
            if (i > 1 && std::bit_cast<uint64_t>(ge) != std::bit_cast<uint64_t>(drow_ge_b(static_cast<int>(i) - 1))) {
                csum = (s0 == 1) ? static_cast<double>(i - 1) * drow_ge_b(static_cast<int>(i) - 1)
                                 : csum + static_cast<double>(i - s0) * drow_ge_b(static_cast<int>(i) - 1);
                s0 = i;
            }
            const double C = (s0 == 1) ? static_cast<double>(i) * ge : csum + static_cast<double>(i - s0 + 1) * ge;
            if constexpr (GM == GapModel::Linear) dbx0_[i] = -C;
            else                                   dbx0_[i] = -(drow_go_b(1) + C);
        }
    }

    void add_scaled_counts(AlignParams& grad) const {
        double* gblk = grad_block(grad);
        const size_t nn = static_cast<size_t>(nalpha_) * nalpha_;
        for (size_t k = 0; k < nn; ++k) gblk[k] += scnt_[k];
        grad.gap_open_a   += sg_go_a_;
        grad.gap_extend_a += sg_ge_a_;
        grad.gap_open_b   += sg_go_b_;
        grad.gap_extend_b += sg_ge_b_;
    }

    // Weights only need to be finite: a weight that underflows is lost mass, which
    // the per-row bound accounts for.
    // A weight out of the soft type's range (big = its max): exp overflowed it.
    static bool weight_bad(double w, double big) noexcept { return !(w <= big); }
    // exp of the substitution block; false if any weight is out of range.
    bool prepare_scaled(double big) {
        const size_t nn = static_cast<size_t>(nalpha_) * nalpha_;
        es_.resize(nn);
        scnt_.assign(nn, 0.0);
        sg_go_a_ = sg_ge_a_ = sg_go_b_ = sg_ge_b_ = 0.0;
        bool bad = false;
        const double it = 1.0 / soft_temp_;
        for (size_t k = 0; k < nn; ++k) { es_[k] = std::exp(blk_[k] * it); bad |= weight_bad(es_[k], big); }
        return !bad;
    }

    // Query profile: prof[a·w + j] = exp(score(a, b[j-1]) / T) for j = 1..n, 0 at j = 0
    // and j = n+1, so a row reads its substitution weights contiguously.
    template <class SF>
    const SF* build_profile(DpBuffer& buf, size_t w) {
        const size_t na = static_cast<size_t>(nalpha_);
        auto& qp = buf.template soft<SF>().qp;
        qp.assign(na * w, SF(0));
        SF* P = qp.data();
        for (size_t a = 0; a < na; ++a) {
            const double* er = es_.data() + a * na;
            SF* pr = P + a * w;
            for (int j = 1; j <= n_; ++j) pr[j] = static_cast<SF>(er[b_idx_[static_cast<size_t>(j) - 1]]);
        }
        return P;
    }

    // soft_guide="posterior" on the log path: row i's column of greatest EXIT mass (see
    // SoftPairJob::gpost), from the full log tables (first on ties, over the band) — as
    // the scaled kernels.  Each row is taken relative to its largest posterior.
    void posterior_rows_log(const DpBuffer& buf) {
        post_rows_.assign(static_cast<size_t>(m_) + 1, 0);
        std::vector<double> lp, ly;
        for (int i = 0; i <= m_; ++i) {
            const double lea = -drow_ge_a(i);   // log ea (params_ is theta/T here)
            const int lo = jlo0(i), hi = jhi0(i);
            if (lo > hi) continue;
            lp.assign(static_cast<size_t>(hi - lo + 2), NEG_INF);
            ly.assign(static_cast<size_t>(hi - lo + 2), NEG_INF);
            double rmax = NEG_INF;
            for (int j = lo; j <= hi; ++j) {
                double v, y;
                if constexpr (GM == GapModel::Linear) {
                    v = srat(buf.F, i, j) + srat(buf.B, i, j);
                    y = (j < hi) ? srat(buf.F, i, j) + lea + srat(buf.B, i, j + 1) : NEG_INF;
                } else {
                    v = lse3(srat(buf.FM, i, j) + srat(buf.BM, i, j),
                             srat(buf.FX, i, j) + srat(buf.BX, i, j),
                             srat(buf.FY, i, j) + srat(buf.BY, i, j));
                    y = (j < hi) ? srat(buf.FY, i, j + 1) + srat(buf.BY, i, j + 1) : NEG_INF;
                }
                lp[static_cast<size_t>(j - lo)] = v; ly[static_cast<size_t>(j - lo)] = y;
                rmax = std::max(rmax, v);
            }
            double bv = -1.0; int bj = lo;
            for (int j = lo; j <= hi; ++j) {
                const double e = std::exp(lp[static_cast<size_t>(j - lo)] - rmax) -
                                 std::exp(ly[static_cast<size_t>(j - lo)] - rmax);
                if (e > bv) { bv = e; bj = j; }
            }
            post_rows_[static_cast<size_t>(i)] = bj;
        }
    }

    // Rows per block of the checkpointed forward (0: the full tables; soft_kernel_impl.inl,
    // "Checkpoints").  The soft_ckpt_rows gate, else NWGRAD_SOFT_CKPT_ROWS, forces k (k >= 1;
    // 0: the full tables; the gate off: one block of every row).  Otherwise a pair
    // checkpoints when its forward tables reach soft_ckpt_min_bytes -- that override, when
    // set, at any thread count; by default kSoftCkptMinBytes and only when the pair runs
    // beside at least kSoftCkptMinWorkers - 1 other workers (soft_ckpt_shared_) -- with k from soft_ckpt_auto_rows.
    template <class SF>
    int soft_ckpt_rows() const noexcept {
        const int64_t o = gate_override(Gate::SoftCkptRows);
        const int64_t r = o >= 0 ? o : soft_ckpt_env_rows();
        const int64_t mm = std::max(m_, 1);
        if (r >= 0) return static_cast<int>(std::min(r, mm));
        const size_t states = (GM == GapModel::Linear) ? 1 : 3;
        const int64_t ob = gate_override(Gate::SoftCkptMinBytes);
        if (ob < 0 && !(kSoftCkptByDefault && soft_ckpt_shared_)) return 0;   // the default: x86-64, >= 4 workers
        if (states * sz_ * sizeof(SF) < gate_value(Gate::SoftCkptMinBytes, kSoftCkptMinBytes)) return 0;
        return static_cast<int>(std::min<int64_t>(soft_ckpt_auto_rows(m_), mm));
    }
    // k = ceil(sqrt(m)), at most 32: the block (k+1 rows) and the checkpoints (m/k rows) about
    // equal, the least memory.  The time barely depends on k: skynet, L4000, 8 threads, k = 12
    // / 32 / 64 within noise, k = 4 1.3x slower; nighthaven, 6 threads, k = 16 / 32 / sqrt(m)
    // equal and 64 slower (64 rows of a long pair's block crowd the shared cache), hence the cap.
    static int soft_ckpt_auto_rows(int m) noexcept {
        return std::clamp(static_cast<int>(std::ceil(std::sqrt(static_cast<double>(m)))), 1, 32);
    }

    // Both gap models: build the SoftPairJob and run the per-pair kernel of this
    // aligner's backend (soft_kernel_impl.inl; the baseline copy when the backend is
    // scalar_fallback or its level has none).  False: out of range (see run_fwdbwd).
    template <class SF>
    bool fwdbwd_scaled(DpBuffer& buf) {
        constexpr bool lin = (GM == GapModel::Linear);
        const double it = 1.0 / soft_temp_;
        constexpr double big = static_cast<double>(std::numeric_limits<SF>::max());
        SoftPairJobT<SF> J{};
        auto& sc = buf.template soft<SF>();
        const size_t w = static_cast<size_t>(n_) + 2;
        if (tr_) {
            // Tracked: each row's weights, and a profile row per DP row (its stacked row,
            // exp'd: nalpha exps a row, not per cell); counts and gaps per row.
            const size_t na = static_cast<size_t>(nalpha_), m = static_cast<size_t>(m_);
            srw_.assign(4 * (m + 1), 0.0);
            bool bad = false;
            for (int i = 0; i <= m_; ++i) {
                double* r = srw_.data() + 4 * static_cast<size_t>(i);
                r[1] = std::exp(-drow_ge_a(i) * it);
                if (!lin) r[0] = std::exp(-(drow_go_a(i) + drow_ge_a(i)) * it);
                bad |= weight_bad(r[0], big) || weight_bad(r[1], big);
                if (i > 0) {
                    r[3] = std::exp(-drow_ge_b(i) * it);
                    if (!lin) r[2] = std::exp(-(drow_go_b(i) + drow_ge_b(i)) * it);
                    bad |= weight_bad(r[2], big) || weight_bad(r[3], big);
                }
            }
            sc.qp.assign(m * w, SF(0));
            srow_.resize(na);
            for (size_t i = 0; i < m; ++i) {
                const double* br = blk_ + static_cast<size_t>(rs_[i]) * na;
                for (size_t c = 0; c < na; ++c) { srow_[c] = std::exp(br[c] * it); bad |= weight_bad(srow_[c], big); }
                SF* pr = sc.qp.data() + i * w;
                for (int j = 1; j <= n_; ++j) pr[j] = static_cast<SF>(srow_[b_idx_[static_cast<size_t>(j) - 1]]);
            }
            if (bad) return false;
            scnt_.assign(m * na, 0.0);
            srec_gap_.assign(4 * (m + 1), 0.0);
            sc.rw.resize(4 * (m + 1));
            for (size_t k = 0; k < 4 * (m + 1); ++k) sc.rw[k] = static_cast<SF>(srw_[k]);
            J.rw = sc.rw.data();
            J.grow = srec_gap_.data();
        } else {
            if (!prepare_scaled(big)) return false;
        }
        if (want_post_) { post_rows_.assign(static_cast<size_t>(m_) + 1, 0); J.gpost = post_rows_.data(); }
        if (!tr_) {
            const double ea = std::exp(-params_->gap_extend_a * it);
            const double eb = std::exp(-params_->gap_extend_b * it);
            double oa = 0.0, ob = 0.0;
            if (!lin) {
                oa = std::exp(-(params_->gap_open_a + params_->gap_extend_a) * it);
                ob = std::exp(-(params_->gap_open_b + params_->gap_extend_b) * it);
                if (weight_bad(oa, big) || weight_bad(ob, big)) return false;
            }
            if (weight_bad(ea, big) || weight_bad(eb, big)) return false;
            J.ea = static_cast<SF>(ea); J.eb = static_cast<SF>(eb);
            J.oa = static_cast<SF>(oa); J.ob = static_cast<SF>(ob);
        }
        const int ck = soft_ckpt_rows<SF>();
        // Checkpointed: the tables are a block of ck+1 rows, plus the checkpoints.
        const size_t tsz = ck ? (static_cast<size_t>(ck) + 1) * stride_ : sz_;
        if constexpr (lin) { if (sc.F.size() < tsz) sc.F.resize(tsz); }
        else for (auto* v : {&sc.FM, &sc.FX, &sc.FY}) if (v->size() < tsz) v->resize(tsz);
        for (auto* r : {&sc.r0, &sc.r1, &sc.r2, &sc.r3, &sc.r4, &sc.r5})
            if (r->size() < w) r->resize(w);
        size_t nck = 0;   // checkpoint rows per state
        if (ck) {
            nck = m_ ? (static_cast<size_t>(m_) + ck - 1) / ck : 1;
            const size_t need = nck * stride_ * (lin ? 1 : 4);
            if (sc.CK.size() < need) sc.CK.resize(need);
            if constexpr (!lin) for (auto* r : {&sc.q0, &sc.q1}) if (r->size() < w) r->resize(w);
            if (soft_ckpt_env_check()) { sc.ckh.assign(static_cast<size_t>(m_) + 1, 0); J.ckh = sc.ckh.data(); }
        }
        const size_t mm = static_cast<size_t>(m_) + 1;
        sband_.resize(6 * mm);
        int* bl = sband_.data();
        for (int i = 0; i <= m_; ++i) {
            bl[i] = jlo(i); bl[mm + i] = jhi(i); bl[2 * mm + i] = jlo0(i); bl[3 * mm + i] = jhi0(i);
            int lo, hi;
            if constexpr (AB == AlignBand::Full) { lo = 0; hi = n_; } else band_row_span(i, lo, hi);
            bl[4 * mm + i] = lo; bl[5 * mm + i] = hi;
        }
        buf.sexp.resize(mm);
        sc.rs.resize(mm); sc.mf.resize(mm);
        sc.srow.resize(static_cast<size_t>(nalpha_));
        J.m = m_; J.n = n_; J.nalpha = nalpha_;
        J.a = a_idx_.data(); J.b = b_idx_.data();
        J.P = tr_ ? sc.qp.data() : build_profile<SF>(buf, w);
        J.local = (AM == AlignMode::Local) ? 1 : (AM == AlignMode::Glocal ? 2 : 0);
        if constexpr (AM == AlignMode::Glocal) J.sg = sg_;   // (the job defaults to kSgGlocal)
        J.full = (AB == AlignBand::Full) ? 1 : 0;
        J.bi = border_rows(); J.bj = border_cols();
        J.jlo = bl; J.jhi = bl + mm; J.jlo0 = bl + 2 * mm; J.jhi0 = bl + 3 * mm;
        J.slo = bl + 4 * mm; J.shi = bl + 5 * mm;
        J.stride = stride_;
        if constexpr (lin) J.FM = sc.F.data();
        else { J.FM = sc.FM.data(); J.FX = sc.FX.data(); J.FY = sc.FY.data(); }
        if (ck) {
            J.ck = ck;
            SF* C = sc.CK.data();
            const size_t cs = nck * stride_;
            J.cM = C;
            if constexpr (!lin) { J.cX = C + cs; J.cY = C + 2 * cs; J.cT = C + 3 * cs; J.q0 = sc.q0.data(); J.q1 = sc.q1.data(); }
        }
        J.r0 = sc.r0.data(); J.r1 = sc.r1.data(); J.r2 = sc.r2.data();
        J.r3 = sc.r3.data(); J.r4 = sc.r4.data(); J.r5 = sc.r5.data();
        J.S = buf.sexp.data(); J.rowsum = sc.rs.data(); J.fmax = sc.mf.data();
        J.scnt = scnt_.data(); J.srow = sc.srow.data();
        using fn_t = std::conditional_t<std::is_same_v<SF, float>, soft_pair_fn_f, soft_pair_fn>;
        fn_t fn = nwgrad_soft_base::soft_pair_entry<SF>(lin);
        const int be = (backend_ == kBackendAuto) ? global_default_backend() : backend_;
        if (be >= 0) {
            const LevelKernels& K = level_kernels(be);
            auto f = K.template soft_pair_of<SF>(lin);
            if (f) fn = f;
        }
        if constexpr (std::is_same_v<SF, float>) { FlushDenormalsScope ftz; fn(J); }
        else if (soft_double_ftz()) { FlushDenormalsScope ftz; fn(J); }
        else fn(J);
        if (std::getenv("NWGRAD_SOFT_DEBUG"))
            std::fprintf(stderr, "soft<%s> m=%d n=%d ck=%d ok=%d loss=%.3e tol=%.3e logz=%.6f resc_fwd=%d\n",
                         std::is_same_v<SF, float> ? "float" : "double", m_, n_, ck, J.ok, J.loss,
                         SoftRange<SF>::tol, J.log_z,
                         [&] { int c = 0; for (int i = 1; i <= m_; ++i) c += J.S[i] != J.S[i - 1]; return c; }());
        if (J.ck_bad)
            throw std::logic_error("nwgrad: soft path: " + std::to_string(J.ck_bad) +
                                   " recomputed forward rows differ from the first pass (NWGRAD_SOFT_CKPT_CHECK)");
        if (!J.ok) return false;
        log_z_ = J.log_z;
        sg_go_a_ = J.g_oa; sg_ge_a_ = J.g_ea; sg_go_b_ = J.g_ob; sg_ge_b_ = J.g_eb;
        if (tr_) srec_cnt_.swap(scnt_);   // per row: the record (srec_gap_ filled by the kernel)
        soft_f32_used_ = std::is_same_v<SF, float>;
        return true;
    }
};

// ── The semi-global runtime-ends entries (see Aligner::sg_run_viterbi_) ─────────────
// Ordinary (implicitly instantiated) members, compiled where the engine is (the engine
// units).  Only AlignBand::Full: a guide band with these ends is refused (check_problem).
template<GapModel GM, AlignMode AM, AlignBand AB, class T>
void Aligner<GM, AM, AB, T>::sg_run_viterbi_(DpBuffer& buf) {
    if constexpr (AM == AlignMode::Glocal && AB == AlignBand::Full) run_viterbi_impl_<true>(buf);
    else (void)buf;
}
template<GapModel GM, AlignMode AM, AlignBand AB, class T>
double Aligner<GM, AM, AB, T>::sg_compute_score_(DpBuffer& buf) {
    if constexpr (AM == AlignMode::Glocal && AB == AlignBand::Full) return compute_score_impl_<true>(buf);
    else { (void)buf; return 0.0; }
}
template<GapModel GM, AlignMode AM, AlignBand AB, class T>
const std::vector<typename Aligner<GM, AM, AB, T>::SgStep>&
Aligner<GM, AM, AB, T>::sg_walk_record_(const DpBuffer& buf) const {
    thread_local std::vector<SgStep> rec;
    rec.clear();
    if constexpr (AM == AlignMode::Glocal && AB == AlignBand::Full && GM == GapModel::Affine) {
        auto em = [&](TBTable t, int i, int j, bool open) { rec.push_back({i, j, 0, t, open}); };
        walk_affine_sgr_(buf, em);
    } else {   // (the linear walk takes every end set itself: walk_linear_impl)
        (void)buf;
    }
    return rec;
}

// The inter-pair soft pass's weights (InterSoftJob es/oa/ea/ob/eb, linear) for `P` at
// temperature T: exp(score / T), exp(-(go+ge)/T), exp(-ge/T).  False when one overflows
// — the pairs then run their own path (which raises or falls back per soft_impl).
// Shared by SeqPairBatch and BatchAligner so both batch the same weights.
template <class SF>
inline bool inter_soft_weights(const AlignParams& P, double T, bool lin,
                               std::vector<SF>& es, InterSoftJobT<SF>& sj) {
    constexpr double big = static_cast<double>(std::numeric_limits<SF>::max());
    const double it = 1.0 / T;
    // (The whole matrix stack: a tracked lane reads its stacked row; K = 1 otherwise.)
    const size_t nn = static_cast<size_t>(P.matrix.size()) * P.matrix.size() *
                      static_cast<size_t>(P.num_sets());
    es.resize(nn);
    bool fin = true;
    for (size_t k = 0; k < nn; ++k) {
        const double v = std::exp(P.matrix.data()[k] * it);
        fin &= v <= big; es[k] = static_cast<SF>(v);
    }
    const double oa = std::exp(-(P.gap_open_a + P.gap_extend_a) * it);
    const double ea = std::exp(-P.gap_extend_a * it);
    const double ob = std::exp(-(P.gap_open_b + P.gap_extend_b) * it);
    const double eb = std::exp(-P.gap_extend_b * it);
    sj.oa = static_cast<SF>(oa); sj.ea = static_cast<SF>(ea);
    sj.ob = static_cast<SF>(ob); sj.eb = static_cast<SF>(eb);
    sj.linear = lin ? 1 : 0;
    sj.es = es.data(); sj.nalpha = P.matrix.size();
    return fin && ea <= big && eb <= big && (lin || (oa <= big && ob <= big));
}

// The Simd kernel's out-of-line definitions.  Included last, once Aligner is a
// complete type, so every instantiation sees both kernels.
#define NWGRAD_ALIGNER_HPP_INCLUDED 1
#include "aligner_simd.hpp"
