// ── register_level_*: the one place the LevelKernels struct is assembled ───────
//
// Compiled at the x86-64 baseline (no -mavx2/-mavx512), unlike the level_*.cpp TUs.
// This is deliberate and load-bearing: the level TUs' static registrars call this at
// load on EVERY CPU, so the struct build + store must be baseline-legal code.  Were
// this inline in the header, it would be compiled into each level TU with that TU's
// -march and could emit an AVX512 broadcast (vpbroadcastd) for the zero-init — which
// SIGILLs at load on a CPU without AVX512.  See the note on the declaration in
// simd_levels.hpp.

#include <cstring>
#include <cmath>
#include <limits>
#include "simd_levels.hpp"
#include "dp_buffer.hpp"   // the float route's integer score buffers (float_int_score)
#include "int16_sat_bound.hpp"
#include "parallel.hpp"   // nw_concurrent_workers

// A floating type's score kernel is registered behind the float route (below, at
// float_int_score); every other type's as it is.
template <class T> typename TypedKernels<T>::score_fn float_route_wrap(int level, typename TypedKernels<T>::score_fn raw);
// ... and its direction-code fills and Grid kernels behind the float route for paths
// (below, at "THE FLOAT ROUTE FOR PATHS").
template <class T> typename TypedKernels<T>::viterbi_fn float_ptr_wrap(int level, typename TypedKernels<T>::viterbi_fn raw, bool linear);
template <class T> typename TypedKernels<T>::grid_fn float_grid_wrap(int level, typename TypedKernels<T>::grid_fn raw);
template <class T> typename TypedKernels<T>::gridbase_fn float_gridbase_wrap(int level, typename TypedKernels<T>::gridbase_fn raw);

template <class T>
void register_level_typed(SimdLevel l,
                          typename TypedKernels<T>::viterbi_fn viterbi,
                          typename TypedKernels<T>::viterbi_fn viterbi_ptr,
                          typename TypedKernels<T>::viterbi_fn linear,
                          typename TypedKernels<T>::viterbi_fn linear_ptr,
                          void (*lhb)(LhbJob<T>&),
                          banded_row_fn_t<T> banded_row_global, banded_row_fn_t<T> banded_row_local,
                          typename TypedKernels<T>::hb_fn hb_sweep,
                          typename TypedKernels<T>::hb_fn hb_sweep_pmax,
                          typename TypedKernels<T>::hbbase_fn hb_base,
                          typename TypedKernels<T>::hbscan_fn hb_scan,
                          typename TypedKernels<T>::score_fn score) {
    TypedKernels<T>& k = level_table()[(int)l].template of<T>();
    k.viterbi           = viterbi;
    k.viterbi_ptr       = float_ptr_wrap<T>(static_cast<int>(l), viterbi_ptr, false);
    k.linear            = linear;
    k.linear_ptr        = float_ptr_wrap<T>(static_cast<int>(l), linear_ptr, true);
    k.lhb               = lhb;
    k.banded_row_global = banded_row_global;
    k.banded_row_local  = banded_row_local;
    k.hb_sweep          = hb_sweep;
    k.hb_sweep_pmax     = hb_sweep_pmax;
    k.hb_base           = hb_base;
    k.hb_scan           = hb_scan;
    k.score             = float_route_wrap<T>(static_cast<int>(l), score);
}

template <class T>
void register_level_sg(SimdLevel l, typename TypedKernels<T>::viterbi_fn linear_sg,
                       typename TypedKernels<T>::viterbi_fn linear_ptr_sg,
                       typename TypedKernels<T>::viterbi_fn viterbi_sg,
                       typename TypedKernels<T>::viterbi_fn viterbi_ptr_sg,
                       typename TypedKernels<T>::score_fn score_sg) {
    SgTypedKernels<T>& k = level_table()[(int)l].template sg_of<T>();
    k.linear_sg      = linear_sg;
    k.linear_ptr_sg  = linear_ptr_sg;
    k.viterbi_sg     = viterbi_sg;
    k.viterbi_ptr_sg = viterbi_ptr_sg;
    k.score_sg       = score_sg;
}

template <class T>
void register_level_inter(SimdLevel l, typename TypedKernels<T>::inter_fn inter_fill,
                          typename TypedKernels<T>::inter_fn inter_score, int inter_w) {
    TypedKernels<T>& k = level_table()[(int)l].template of<T>();
    k.inter_fill  = inter_fill;
    k.inter_score = inter_score;
    k.inter_w     = inter_w;
}

template <class T>
void register_level_grid(SimdLevel l, typename TypedKernels<T>::grid_fn grid_fwd,
                         typename TypedKernels<T>::gridbase_fn grid_base) {
    level_table()[(int)l].template of<T>().grid_fwd = float_grid_wrap<T>(static_cast<int>(l), grid_fwd);
    level_table()[(int)l].template of<T>().grid_base = float_gridbase_wrap<T>(static_cast<int>(l), grid_base);
}

template <class T>
void register_level_profile(SimdLevel l, typename TypedKernels<T>::profile_fn profile_build) {
    level_table()[(int)l].template of<T>().profile_build = profile_build;
}

#define NWGRAD_INSTANTIATE_REGISTER(T) \
    template void register_level_typed<T>(SimdLevel, TypedKernels<T>::viterbi_fn, \
        TypedKernels<T>::viterbi_fn, TypedKernels<T>::viterbi_fn, TypedKernels<T>::viterbi_fn, \
        void (*)(LhbJob<T>&), banded_row_fn_t<T>, banded_row_fn_t<T>, \
        TypedKernels<T>::hb_fn, TypedKernels<T>::hb_fn, TypedKernels<T>::hbbase_fn, \
        TypedKernels<T>::hbscan_fn, TypedKernels<T>::score_fn); \
    template void register_level_sg<T>(SimdLevel, TypedKernels<T>::viterbi_fn, \
        TypedKernels<T>::viterbi_fn, TypedKernels<T>::viterbi_fn, TypedKernels<T>::viterbi_fn, \
        TypedKernels<T>::score_fn); \
    template void register_level_inter<T>(SimdLevel, TypedKernels<T>::inter_fn, \
        TypedKernels<T>::inter_fn, int); \
    template void register_level_grid<T>(SimdLevel, TypedKernels<T>::grid_fn, TypedKernels<T>::gridbase_fn); \
    template void register_level_profile<T>(SimdLevel, TypedKernels<T>::profile_fn);
NWGRAD_INSTANTIATE_REGISTER(double)
NWGRAD_INSTANTIATE_REGISTER(float)
NWGRAD_INSTANTIATE_REGISTER(int16_t)
NWGRAD_INSTANTIATE_REGISTER(int32_t)
NWGRAD_INSTANTIATE_REGISTER(int64_t)
#undef NWGRAD_INSTANTIATE_REGISTER

// ── The int8 score tier's gates (Aligner::score_i8_, BatchEngine::int8_own_) ─────
// Out of line, here, for the bindings / engine TU's inline budget (see Score8Req).  AlignMode
// values: 0 Global, 1 Local, 2 Glocal.
namespace {
constexpr int kScore8Local = 1;

// The predictor's cap: score8_try runs a Local problem in int8 only while the thread's previous
// problem of its type scored below it.  127 = "would have overflowed".  At 16 lanes (SSE2 /
// SSE4 / NEON) affine Local is capped at 64: there an int8 run pays only on low scores
// (wloczykij sse4, DNA L100 affine Local score, int8 run / int16 instructions: unrelated
// (scores ~12) 0.47, 40 % mutated (median 40) 0.63, 30 % (72) 0.83, 20 % (114) 1.00; an
// overflowing run costs 1.1x an int16 run before the int16 re-run), so the 127 cap cost 20 %
// mutated pairs 1.22x (median 114, 27 % >= 127; wall 1.25x) and 10 % mutated 1.04x.  Replaying
// those score sequences through that cost model: cap 64 -> 1.000 / 1.001, 30 % 0.94, unrelated
// 0.53; cap 96 still 1.046 at 20 %.  Linear's one-row int8 kernel gained at every rate there
// (0.69-0.86 at scores 20-90), and 32 / 64 lanes take L100 only past score_int8_min_segs: 127.
inline float score8_pred_cap(int lanes, bool linear) noexcept {
    return (lanes < 32 && !linear) ? 64.0f : 127.0f;
}

int score8_try_impl(const Score8Req& q, int& score) {
    const int mode = q.mode;
    if (q.m < 1 || q.n < 1) return 0;
    if (mode == 1) {   // the row length the level's lanes need (score_int8_min_segs), first:
        const int W = score_int8_lanes(q.backend);   // short pairs leave here, before any other test
        if ((q.n + W - 1) / W < score_int8_min_segs(W, q.linear != 0, q.nalpha)) return 0;
    }
    const score8_fn fn = level_kernels(q.backend).score_i8;
    if (!fn || q.smax_pos < 0) return 0;
    if (q.smax_pos > 127 || q.smax_neg > 127) return 0;
    const long long goa = q.linear ? 0 : static_cast<long long>(q.go_a);
    const long long gob = q.linear ? 0 : static_cast<long long>(q.go_b);
    const long long gea = static_cast<long long>(q.ge_a);
    const long long geb = static_cast<long long>(q.ge_b);
    if (goa < 0 || gob < 0 || gea < 0 || geb < 0 || goa + gea > 127 || gob + geb > 127) return 0;
    const long long gain = static_cast<long long>(std::min(q.m, q.n)) * q.smax_pos;
    if (q.am != kScore8Local && gain > 126) return 0;
    // Predictor: a Local run that overflows is wasted (up to the row that reached
    // 127), and related pairs overflow in runs -- protein L100 30 %-mutated Local
    // cost 2.0x the int16 instructions trying every pair (skynet sse4); a geometric
    // back-off (skip 1, 3, ... 63 after an overflow) still left 1.01-1.03.  The
    // wide kernel's score says exactly whether int8 would have held (Local: score
    // < 127), so the thread tries int8 only when its previous Local problem of this
    // type scored below 127: an all-overflowing batch pays one wasted run per
    // thread, an i.i.d. mix p(1-p) of its pairs.
    Score8Pred& pr = score8_pred();
    if (mode == 1 && pr.last[q.key] >= score8_pred_cap(score_int8_lanes(q.backend), q.linear != 0)) return -1;
    // Per-thread scratch: the int8 block (cast per problem) and the kernel's rows.
    struct Scratch { std::vector<int8_t> blk, rows; };
    static thread_local Scratch sc;
    const std::size_t nn = static_cast<std::size_t>(q.nalpha) * q.nalpha;
    sc.blk.resize(nn);
    switch (q.tbytes) {
    case 2: { const auto* s = static_cast<const int16_t*>(q.blk);
              for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<int8_t>(s[k]); } break;
    case 4: { const auto* s = static_cast<const int32_t*>(q.blk);
              for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<int8_t>(s[k]); } break;
    default: { const auto* s = static_cast<const int64_t*>(q.blk);
              for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<int8_t>(s[k]); } break;
    }
    Score8Job job{};
    job.a = q.a; job.m = q.m;
    job.b = q.b; job.n = q.n;
    job.blk = sc.blk.data(); job.nalpha = q.nalpha;
    job.go_a = static_cast<int8_t>(goa); job.ge_a = static_cast<int8_t>(gea);
    job.go_b = static_cast<int8_t>(gob); job.ge_b = static_cast<int8_t>(geb);
    job.local = q.am;
    job.linear = q.linear ? 1 : 0;
    job.gain = static_cast<int>(std::min<long long>(gain, 126));
    job.scratch = &sc.rows;
    fn(job);
    Score8Stats& st = score8_stats();
    if (st.on.load(std::memory_order_relaxed)) {
        st.runs.fetch_add(1, std::memory_order_relaxed);
        if (job.overflow) st.overflows.fetch_add(1, std::memory_order_relaxed);
    }
    if (job.overflow) return mode == 2 ? 0 : -1;   // gate 2: every problem tried
    pr.last[q.key] = static_cast<float>(job.score);
    score = job.score;
    return 1;
}

bool score8_own_impl(const Score8Req& q) {
    {   // the row lengths first: a group of short rows (the shared kernel's own case) leaves here
        const int W = score_int8_lanes(q.backend);
        const int segs = std::max(16, score_int8_min_segs(W, q.linear != 0, q.nalpha));
        for (int l = 0; l < q.real; ++l)
            if ((q.nb[l] + W - 1) / W < segs) return false;
    }
    if (score_int8_mode() != 1) return false;
    if (!level_kernels(q.backend).score_i8 ||
        score8_pred().last[q.key] >= score8_pred_cap(score_int8_lanes(q.backend), q.linear != 0)) return false;
    if (q.smax_pos < 0 || q.smax_pos > 127 || q.smax_neg > 127) return false;
    const double goa = q.linear ? 0.0 : q.go_a, gob = q.linear ? 0.0 : q.go_b;
    return goa >= 0 && gob >= 0 && q.ge_a >= 0 && q.ge_b >= 0 &&
           goa + q.ge_a <= 127 && gob + q.ge_b <= 127;
}

// ── The int16 proving tier's gates and run (Aligner::score_i16p_) ─────────────────
// The int8 tier's request (Score8Req; mode = score_int16p_mode).  The gain bound G: a
// path's diagonal moves take distinct residues of A and distinct residues of B, so they
// gain at most min(sum_i rmax(a_i), sum_j cmax(b_j)), rmax / cmax the largest
// non-negative score in a residue's row / column of the block -- for related proteins
// about half of min(m, n) * smax_pos, which is what brings BLOSUM62 at L3000 under 32766.
// Process-wide, per problem type: the plain kernel last failed where the rebased one then
// proved the score, so the type's next problems go to the rebased kernel at once.  The
// predictor (Score16Pred) is per thread and a batch call's workers are fresh threads:
// without this every worker of every call paid the plain kernel's failed run first
// (nighthaven, 6 threads, protein L10000 Local: 21700 Mcell/s against 43300 for Global).
// Cleared when a problem so routed turns out to have fitted the plain kernel.
static std::atomic<unsigned char>& score16_rb_first(int key) noexcept {
    static std::atomic<unsigned char> v[18];
    return v[key];
}

int score16_try_impl(const Score8Req& q, int& score) {
    const int mode = q.mode;
    if (q.m < 1 || q.n < 1) return 0;
    const int W = score_int16_lanes(q.backend);
    if (mode == 1) {   // gate 1: what runs where (q.real: before the a-priori narrowing)
        const int segs = (q.n + W - 1) / W;
        if (q.real) {
            // (int64 ahead of the narrowing: from twice the segments at 32 lanes -- AVX-512,
            // solace, 2026-12-17, protein L1000 affine int64, 32 segments: 0.83-0.84 of the
            // narrowed int16 run it displaced, Global and Local, 1 and 8 threads; L3000 1.65.)
            const int first64 = W >= 32 ? 2 * kScoreInt16pMinSegs : kScoreInt16pMinSegs;
            // Local affine at 16 lanes (AVX2), every integer type, rows of 1500 columns or
            // more: the scan ahead of the narrowed (saturating) D/X kernel.  nighthaven,
            // int16 class, 1 thread, Mcell/s D/X -> scan: protein L1200 9424 -> 9329, L1500
            // 9492 -> 9797, L1800 9433 -> 10015, L2200 9494 -> 10439, L3000 9397 -> 11052;
            // DNA L1200 9504 -> 9808, L1500 9577 -> 10342, L2200 9567 -> 10982, L4000 9462
            // -> 11714 (2027-01-01, after the scan's Local pass lost its saturating
            // subtractions).  Global and Glocal lose there (0.74-0.89 at L1000-L3000), and
            // so does Local at 8 lanes (wloczykij sse4: 0.88-0.97 at L1200-L4000); 32
            // lanes and NEON unmeasured.
            const bool local_first = !q.linear && q.am == kScore8Local && W == 16 && q.n >= kScoreInt16pLocalAffineFirstCols;
            if (!local_first && (q.linear ? segs < kScoreInt16pLinearFirstSegs : (q.tbytes != 8 || segs < first64))) return 0;
        } else if (segs < kScoreInt16pMinSegs) return 0;
    }
    const score16_fn fn = level_kernels(q.backend).score_i16p;
    if (!fn || q.smax_pos < 0 || q.nalpha > 256) return 0;
    if (q.smax_pos > 32767 || q.smax_neg > 32767) return 0;
    const long long goa = q.linear ? 0 : static_cast<long long>(q.go_a);
    const long long gob = q.linear ? 0 : static_cast<long long>(q.go_b);
    const long long gea = static_cast<long long>(q.ge_a);
    const long long geb = static_cast<long long>(q.ge_b);
    if (goa < 0 || gob < 0 || gea < 0 || geb < 0 || goa + gea > 32767 || gob + geb > 32767) return 0;
    // Per-thread scratch: the int16 block (cast per problem), the kernel's rows.
    struct Scratch { std::vector<int16_t> blk, rows; };
    static thread_local Scratch sc;
    const int na = q.nalpha;
    const std::size_t nn = static_cast<std::size_t>(na) * na;
    sc.blk.resize(nn);
    if (q.tbytes == 2) { const auto* s = static_cast<const int16_t*>(q.blk);
                         for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = s[k]; }
    else if (q.tbytes == 4) { const auto* s = static_cast<const int32_t*>(q.blk);
                         for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<int16_t>(s[k]); }
    else if (q.tbytes == 8) { const auto* s = static_cast<const int64_t*>(q.blk);
                         for (std::size_t k = 0; k < nn; ++k) sc.blk[k] = static_cast<int16_t>(s[k]); }
    else return 0;
    long long rmax[256], cmax[256];
    for (int c = 0; c < na; ++c) rmax[c] = cmax[c] = 0;
    for (int c = 0; c < na; ++c)
        for (int d = 0; d < na; ++d) {
            const long long v = sc.blk[static_cast<std::size_t>(c) * na + d];
            if (v > rmax[c]) rmax[c] = v;
            if (v > cmax[d]) cmax[d] = v;
        }
    long long ga = 0, gb = 0, rtop = 0;
    for (int i = 0; i < q.m; ++i) { ga += rmax[q.a[i]]; rtop = std::max(rtop, rmax[q.a[i]]); }
    for (int j = 0; j < q.n; ++j) gb += cmax[q.b[j]];
    const long long gain = std::min(ga, gb);
    const bool local = q.am == kScore8Local;
    // The rebased scan (score16_rebase_impl.inl) takes what the plain kernels cannot hold:
    // Global / Glocal with G > 32766, and whatever the predictor expects to overflow.
    // NWGRAD_INT16P_REBASE: 0 never (the tier as it was), 1 (default) those, 2 every
    // problem it can run (the tests); NWGRAD_INT16P_REBASE_ROWS: rows a block may hold (64).
    // Linear gaps run it with zero opens -- except Local at int16 / int32, where the wide
    // one-row linear kernel is as fast (nighthaven, AVX2, protein L10000 / L20000 linear
    // Local int32: 0.95-0.96 with it; linear Global / Glocal 1.04-1.31, int64 2.1-2.4).
    static const int64_t rb_env = env_nonneg_int("NWGRAD_INT16P_REBASE");
    static const int64_t rb_rows_env = env_nonneg_int("NWGRAD_INT16P_REBASE_ROWS");
    const int rb_mode = rb_env < 0 ? 1 : static_cast<int>(std::min<int64_t>(rb_env, 2));
    const int rb_rows = rb_rows_env > 0 ? static_cast<int>(std::min<int64_t>(rb_rows_env, 1 << 20)) : 64;
    const score16_fn fnr = level_kernels(q.backend).score_i16r;
    const bool rb_ok = rb_mode > 0 && fnr && rtop <= 8191 &&
                       static_cast<long long>((q.n + W - 1) / W) * gea <= 32767 &&
                       (!q.linear || rb_mode == 2 || !local || q.tbytes == 8);
    bool rebase = rb_mode == 2 && rb_ok;
    if (!local && gain > 32766) {
        if (!rb_ok) return 0;
        rebase = true;
    }
    Score16Pred& pr = score16_pred();
    if (mode == 1) {
        // Local with G < 32767 cannot overflow at all; else the last problem's rate decides.
        const double r = pr.rate[q.key];
        const bool hold = local ? (gain >= 32767 && r * static_cast<double>(gain) >= 32767.0 * 0.97)
                                : r * (static_cast<double>(q.m) + q.n) >= 32768.0 * 0.97;
        pr.g = static_cast<float>(gain); pr.len = static_cast<float>(q.m) + static_cast<float>(q.n);
        if (hold && !rebase) {
            if (!rb_ok) return -1;
            rebase = true;
        }
        if (!rebase && rb_ok && score16_rb_first(q.key).load(std::memory_order_relaxed)) rebase = true;
        if (rebase && rb_mode != 2 && pr.rb_skip[q.key]) { --pr.rb_skip[q.key]; return -1; }
    }
    Score16Job job{};
    job.a = q.a; job.m = q.m;
    job.b = q.b; job.n = q.n;
    job.blk = sc.blk.data(); job.nalpha = na;
    job.go_a = static_cast<int16_t>(goa); job.ge_a = static_cast<int16_t>(gea);
    job.go_b = static_cast<int16_t>(gob); job.ge_b = static_cast<int16_t>(geb);
    job.local = q.am;
    job.linear = q.linear ? 1 : 0;
    job.gain = static_cast<int>(std::min<long long>(gain, 32766));
    {   // NWGRAD_INT16P_LAZYF=1: lazy-F for affine too (the A/B switch; the tests run both)
        static const int64_t lazy = env_nonneg_int("NWGRAD_INT16P_LAZYF");
        job.variant = lazy == 1 ? 1 : 0;
    }
    job.scratch = &sc.rows;
    Score8Stats& st = score16_stats();
    const auto count = [&] {
        if (st.on.load(std::memory_order_relaxed)) {
            st.runs.fetch_add(1, std::memory_order_relaxed);
            if (job.overflow) st.overflows.fetch_add(1, std::memory_order_relaxed);
        }
    };
    bool plain_failed = false;
    if (!rebase) {
        fn(job);
        count();
        if (job.overflow && rb_ok) rebase = plain_failed = true;   // the plain kernel could not hold it: the rebased one may
    }
    if (rebase) {
        job.rebase = rb_rows;
        job.gain = static_cast<int>(std::min<long long>(gb, std::numeric_limits<int>::max()));   // B's side of its bound
        job.overflow = 0;
        fnr(job);
        count();
        if (mode == 1) {
            if (job.overflow) pr.rb_skip[q.key] = pr.rb_pen[q.key] = static_cast<unsigned char>(std::min(2 * pr.rb_pen[q.key] + 1, 255));
            else              pr.rb_pen[q.key] = 0;
            if (rb_mode != 2 && !job.overflow) {
                // Would the plain kernel have held this one (with a margin)?
                const bool fits = local ? job.score < 29000
                                        : (gain <= 32766 && static_cast<long long>(job.score) > gain - 29000);
                if (plain_failed) score16_rb_first(q.key).store(1, std::memory_order_relaxed);
                else if (fits)    score16_rb_first(q.key).store(0, std::memory_order_relaxed);
            }
        }
    }
    if (job.overflow) return mode == 2 ? 0 : -1;
    if (mode == 1) score16_note(q.key, local, static_cast<double>(job.score));
    score = job.score;
    return 1;
}
}   // namespace

// ── Floating problems with integral parameters: the integer score kernels ─────────
// A float32 / double score-only problem whose substitution scores and gap parameters are
// all integers runs the INTEGER score kernels and returns their score converted back.
// Exact, bit for bit: while every value a path can reach, (m + n + 2 + 64) * step_max, is
// below 2^24 (float32) / 2^53 (double), the floating kernel's own arithmetic is exact
// integer arithmetic, so it computes the same integer; the integer kernels compute it by
// their own bounds or proofs.  A zero score is left to the floating kernel (the sign of a
// zero is its own).  The route sits in the kernel TABLE: a floating type's `score` slot
// holds float_route<F, level>, which tries this and else calls the level's own kernel --
// so neither the engine nor any level unit changed.  A learned (non-integral) matrix
// leaves at the first test or two.
//   A  the int16 kernel under its a-priori bound: the quarter rule (plain regime) or the
//      saturating regime's (nw_int16_sat_regime_ok);
//   B  else the proving int16 lanes (score16_try: plain or rebased), with a back-off of
//      its own per thread and problem type after a failed proof -- and BEFORE the
//      saturating regime for long linear rows, as the integer engine orders them;
//   C  else the int32 kernel (its quarter rule always holds under the bounds above).
// Alphabets over 8 letters need 2000 cells: below, the int16 profile's 24 rows cost more
// than the cells (nighthaven, protein 30 x 30, own fills: 1.01-1.33; 60 x 60 0.61-0.76;
// DNA 22 x 50 and 30 x 30 0.45-0.68).
// Not routed: tracked problems, negative gap parameters, the runtime semi-global ends
// (their own table), NWGRAD_SCORE_VARIANT's measuring forms.  NWGRAD_FLOAT_INT=0 turns
// it off (the A/B switch).
namespace {
inline bool float_int_on() noexcept {
    static const int64_t v = env_nonneg_int("NWGRAD_FLOAT_INT");
    return v != 0;
}
template <class F>
typename TypedKernels<F>::score_fn& float_raw_score(int level) noexcept {
    static typename TypedKernels<F>::score_fn t[4] = {};
    return t[level];
}
struct FloatIntScratch {
    std::vector<int32_t> b32; std::vector<int16_t> b16;
    DpBufferT<int16_t> buf16; DpBufferT<int32_t> buf32;
    unsigned char skip[6] = {}, pen[6] = {};   // B's back-off, per (linear, mode)
};
template <class N, class F>
N float_int_kernel(typename TypedKernels<N>::score_fn fn, const ScoreJob<F>& job, const N* blk,
                   long long goa, long long gea, long long gob, long long geb, bool lin, DpBufferT<N>& buf,
                   bool sat = false) {
    ScoreJob<N> j{}; j.sat = sat;
    j.a = job.a; j.m = job.m;
    j.b = job.b; j.n = job.n;
    j.blk = blk; j.nalpha = job.nalpha;
    j.go_a = static_cast<N>(goa); j.ge_a = static_cast<N>(gea);
    j.go_b = static_cast<N>(gob); j.ge_b = static_cast<N>(geb);
    j.local = job.local;
    j.variant = 0;
    j.linear = lin ? 1 : 0;
    j.buf = &buf;
    fn(j);
    return j.score;
}
template <class F>
bool float_int_score(ScoreJob<F>& job, int level) {
    if (job.tr.on() || job.variant != 0 || job.m < 1 || job.n < 1) return false;
    if (job.local == 2 && job.sg != kSgGlocal) return false;
    if (job.nalpha > 8 && static_cast<long long>(job.m) * job.n < 2000) return false;
    const double dgoa = job.go_a, dgea = job.ge_a, dgob = job.go_b, dgeb = job.ge_b;
    constexpr double kMax = 1e9;
    if (!(dgea >= 0 && dgeb >= 0 && dgoa >= 0 && dgob >= 0 && dgea <= kMax && dgeb <= kMax && dgoa <= kMax && dgob <= kMax)) return false;
    // (in range: a round trip through int32 instead of std::floor, a libm call at this unit's baseline)
    if (static_cast<double>(static_cast<int32_t>(dgea)) != dgea || static_cast<double>(static_cast<int32_t>(dgeb)) != dgeb ||
        static_cast<double>(static_cast<int32_t>(dgoa)) != dgoa || static_cast<double>(static_cast<int32_t>(dgob)) != dgob) return false;
    static thread_local FloatIntScratch sc;
    const int na = job.nalpha;
    const std::size_t nn = static_cast<std::size_t>(na) * na;
    if (sc.b32.size() < nn) sc.b32.resize(nn);
    long long spos = 0, sneg = 0;
    for (std::size_t k = 0; k < nn; ++k) {
        const F x = job.blk[k];
        if (!(x >= F(-kMax) && x <= F(kMax))) return false;   // (NaN and infinities too)
        const int32_t v = static_cast<int32_t>(x);
        if (static_cast<F>(v) != x) return false;
        sc.b32[k] = v;
        spos = std::max<long long>(spos, v); sneg = std::max<long long>(sneg, -static_cast<long long>(v));
    }
    const long long goa = static_cast<long long>(dgoa), gea = static_cast<long long>(dgea);
    const long long gob = static_cast<long long>(dgob), geb = static_cast<long long>(dgeb);
    const long long step = std::max({spos, sneg, goa + gea, gob + geb});
    if (step <= 0) return false;
    const long long len = static_cast<long long>(job.m) + job.n + 2 + nw_int_pad_cols;
    const long long exact = sizeof(F) == 4 ? (1LL << 24) : (1LL << 53);
    if (len > (exact - 1) / step) return false;                                    // the floating kernel itself exact
    if (len > static_cast<long long>(nw_int_cap<int32_t>) / step) return false;    // C's quarter rule
    const bool lin = goa == 0 && gob == 0;
    const LevelKernels& K = level_kernels(level);
    const auto fn32 = K.template of<int32_t>().score;
    if (!fn32) return false;
    long long score = 0;
    bool have = false, note = false, note8 = false;
    const int key16 = score8_key(4, lin, job.local);
    // The int8 tier first, under the integer engine's own policy (score8_try: gate 1 = Local
    // only, rows of score_int8_min_segs, its per-thread predictor; the result proved or
    // refused).  The predictor's slot is int32's for this gap model and mode: the wide score
    // noted below is the same integer whichever class computed it.
    if (const int mode8 = score_int8_mode(); K.score8_try && mode8 != 0 && (mode8 == 2 || job.local == kScore8Local)) {
        Score8Req q;
        q.a = job.a; q.m = job.m;
        q.b = job.b; q.n = job.n;
        q.blk = sc.b32.data(); q.tbytes = 4; q.nalpha = na;
        q.go_a = dgoa; q.ge_a = dgea; q.go_b = dgob; q.ge_b = dgeb;
        q.smax_pos = spos; q.smax_neg = sneg;
        q.backend = level; q.mode = mode8; q.am = job.local; q.linear = lin ? 1 : 0; q.key = key16;
        int s8 = 0;
        const int e = K.score8_try(q, s8);
        if (e > 0) { score = s8; have = true; }
        else note8 = e < 0;
    }
    const auto fn16 = K.template of<int16_t>().score;
    const bool plain16 = fn16 && len <= static_cast<long long>(nw_int_cap<int16_t>) / step;
    // (an int16 problem's parameters never exceed nw_int_cap<int16_t>: the int16 kernels have seen no larger)
    const bool sat16 = fn16 && !plain16 && step <= static_cast<long long>(nw_int_cap<int16_t>) &&
                       nw_int16_sat_regime_ok(job.m, job.n, spos, sneg, goa, gea, gob, geb);
    const int W16 = score_int16_lanes(level);
    const int segs16 = (job.n + W16 - 1) / W16;
    const int mode16 = score_int16p_mode(level);
    const bool prove = K.score16_try && mode16 != 0 && !plain16;
    const auto run16 = [&](bool sat) {
        if (sc.b16.size() < nn) sc.b16.resize(nn);
        for (std::size_t k = 0; k < nn; ++k) sc.b16[k] = static_cast<int16_t>(sc.b32[k]);
        score = float_int_kernel<int16_t, F>(fn16, job, sc.b16.data(), goa, gea, gob, geb, lin, sc.buf16, sat);
        have = true;
    };
    const auto run_proof = [&] {
        const int slot = (lin ? 3 : 0) + job.local;
        if (sc.skip[slot]) { --sc.skip[slot]; return; }
        Score8Req q;
        q.a = job.a; q.m = job.m;
        q.b = job.b; q.n = job.n;
        q.blk = sc.b32.data(); q.tbytes = 4; q.nalpha = na;
        q.go_a = dgoa; q.ge_a = dgea; q.go_b = dgob; q.ge_b = dgeb;
        q.smax_pos = spos; q.smax_neg = sneg;
        q.backend = level; q.am = job.local; q.linear = lin ? 1 : 0; q.key = key16;
        q.real = 0;
        // Long rows take the tier's own predictor (gate 1); short ones run it outright.
        q.mode = (mode16 == 1 && segs16 >= kScoreInt16pMinSegs) ? 1 : 2;
        int s16 = 0;
        const int e = K.score16_try(q, s16);
        if (e > 0) { score = s16; have = true; sc.pen[slot] = 0; }
        else {
            note = e < 0;
            sc.skip[slot] = sc.pen[slot] = static_cast<unsigned char>(std::min(2 * sc.pen[slot] + 1, 255));
        }
    };
    if (have) {}
    else if (plain16) run16(false);
    else {
        // (48 segments, not the integer engine's 64: nighthaven, AVX2, L1000 = 63 segments,
        // linear Local / Glocal, the proving kernel against the saturating one: DNA 14900 /
        // 19400 against 11700 / 13400 Mcell/s, protein Glocal 14900 against 13500.)
        const bool proof_first = prove && lin && segs16 >= 48;
        if (proof_first) run_proof();
        if (!have && sat16) run16(true);
        if (!have && prove && !proof_first) run_proof();
    }
    if (!have) {
        // AArch64, float32, affine: int32 lanes are as many as float32's (4), and the float
        // kernel is the faster one wherever its lazy-F has little to do.  spot (M1), on / off:
        // related protein L3000-L10000 1.2-1.6, but DNA L5000-L10000 0.82-0.96 (Local, Glocal)
        // and unrelated protein L3000 Local 0.78.  Linear rows (1.22-1.43) and double
        // (1.4-2.8) keep int32.
#if defined(__aarch64__) || defined(_M_ARM64)
        if (sizeof(F) == 4 && !lin) return false;
#endif
        score = float_int_kernel<int32_t, F>(fn32, job, sc.b32.data(), goa, gea, gob, geb, lin, sc.buf32);
        if (note) score16_note(key16, job.local == kScore8Local, static_cast<double>(score));
    }
    if (note8) score8_pred().last[key16] = static_cast<float>(score);   // (what Aligner::score8_noted_ does)
    if (score == 0) return false;
    job.score = static_cast<F>(score);
    if (FloatRouteStats& fs = float_route_stats(); fs.on.load(std::memory_order_relaxed)) fs.score.fetch_add(1, std::memory_order_relaxed);
    return true;
}
template <class F, int LV>
void float_route(ScoreJob<F>& job) {
    if (float_int_on() && float_int_score(job, LV)) return;
    float_raw_score<F>(LV)(job);
}
}   // namespace
template <class T>
typename TypedKernels<T>::score_fn float_route_wrap(int level, typename TypedKernels<T>::score_fn raw) {
    if constexpr (std::is_floating_point_v<T>) {
        if (!raw) return raw;
        float_raw_score<T>(level) = raw;
        switch (level) {
            case 0: return &float_route<T, 0>;
            case 1: return &float_route<T, 1>;
            case 2: return &float_route<T, 2>;
            default: return &float_route<T, 3>;
        }
    } else {
        (void)level;
        return raw;
    }
}

// ── THE FLOAT ROUTE FOR PATHS ─────────────────────────────────────────────────────
// The same argument as float_int_score, for the fills that leave a path: a float32 /
// double problem whose parameters are all integers, inside the range where the floating
// kernel's own arithmetic is exact, has the integer kernels' values in every reachable
// cell -- so every comparison, direction code, tie and end cell is theirs too.  Three kinds
// of slot sit behind a wrapper here, and neither the engine nor a level unit changed:
//   viterbi_ptr / linear_ptr   the direction-code fills.  The integer kernel writes the
//       codes into a per-thread integer buffer, whose table is then swapped into the
//       caller's (bytes: type-free), with the layout the integer kernel chose (lanes,
//       segments, dense or one byte) -- what Aligner::narrow_viterbi_ does for int32.
//   grid_fwd      Grid's forward pass.  The caller's top row and left column (floating)
//       are converted to integers, the saved rows and columns converted back.
//   grid_base     Grid's base block: borders converted in, the packed codes swapped out,
//       the last row converted back.
// The conversions map the unreachable value both ways: a floating -inf becomes the integer
// sentinel of the regime (lowest() / 2, or lowest() in int16's saturating regime), and an
// integer below every reachable value becomes -inf again.  The two sets are separated by
// the bounds themselves: under the quarter rule a reachable value is within the cap of
// zero and a sentinel-derived one within the cap of the sentinel (threshold -cap); in the
// saturating regime a reachable value is at least Lo, the all-gap alignment's, and a
// sentinel-derived one below it (nw_int16_sat_regime_ok's last term; threshold Lo).  So the
// lines the floating aligner holds are the lines its own kernel would have written, and
// whatever reads them next (a wrapper again, the aligner's scalar block, an end search)
// sees the same values.  A sub-rectangle's cells are cells of the prefix problem
// r1 x c1, whose bounds are used.
// Kept out, for the sign of a zero (an integer has one zero): a -0.0 among the parameters,
// and a side whose gaps cost nothing (go == 0 and ge == 0: its border -(go + k * ge) is
// -0.0 and survives subtracting +0).  With every extend positive a -0 cannot survive one
// DP step.  Also out: tracked problems, bands, empty sides, alphabets over 8 letters
// under 2000 cells.  The integer type: int16 where its quarter rule or saturating regime
// holds (not for a dense-code request, which int16 does not write; not for Grid at
// AVX-512, where int16's 32 lanes lose to int32: solace, AGENTS.md "Narrowing"), else
// int32.  NWGRAD_FLOAT_INT=0 turns it off with the score route.
namespace {
template <class F>
struct FloatPathRaw {
    typename TypedKernels<F>::viterbi_fn viterbi_ptr = nullptr, linear_ptr = nullptr;
    typename TypedKernels<F>::grid_fn grid_fwd = nullptr;
    typename TypedKernels<F>::gridbase_fn grid_base = nullptr;
};
template <class F> FloatPathRaw<F>& float_path_raw(int level) noexcept { static FloatPathRaw<F> t[4]; return t[level]; }

// The parameters of the last floating problem this thread asked about, as integers
// (compared by content: the same block serves every call of a Grid run).
template <class F>
struct FloatIntFacts {
    std::vector<F> key; F g[4] = {}; int nalpha = -1; bool ok = false;
    std::vector<int32_t> b32; std::vector<int16_t> b16;
    long long spos = 0, sneg = 0, goa = 0, gea = 0, gob = 0, geb = 0, step = 0;
};
template <class F>
const FloatIntFacts<F>& float_int_facts(const F* blk, int nalpha, F go_a, F ge_a, F go_b, F ge_b) {
    static thread_local FloatIntFacts<F> f;
    static const FloatIntFacts<F> none{};            // ok = false
    static thread_local std::size_t bad_k = 0;       // where the last non-integral score sat
    const std::size_t nn = static_cast<std::size_t>(nalpha) * nalpha;
    // A learned matrix leaves here in a few instructions: the gaps, then the element that
    // failed last time, read from the block as it is now (so no cached verdict is trusted:
    // a non-integral element is a proof by itself).  Grid asks once per kernel call, and a
    // whole-block compare per call cost protein L300 double hard gradients 2.2-2.8 %.
    constexpr double kMax = 1e9;
    const double g[4] = {static_cast<double>(go_a), static_cast<double>(ge_a), static_cast<double>(go_b), static_cast<double>(ge_b)};
    // (integrality by a round trip through int32, in range: std::floor is a libm call at the
    //  x86-64 baseline this unit is compiled for)
    for (double x : g)
        if (!(x >= 0 && x <= kMax) || static_cast<double>(static_cast<int32_t>(x)) != x || std::signbit(x)) return none;
    if ((g[0] == 0 && g[1] == 0) || (g[2] == 0 && g[3] == 0)) return none;   // a free gap side: its border is -0.0
    // The block's first scores before any thread-local is touched (a TLS access in a shared
    // object is a call): a learned matrix almost always leaves here.
    for (std::size_t k = 0, e = std::min<std::size_t>(nn, 4); k < e; ++k) {
        const F x = blk[k];
        if (!(x >= F(-kMax) && x <= F(kMax)) || static_cast<F>(static_cast<int32_t>(x)) != x) return none;
    }
    if (bad_k < nn) {
        const F x = blk[bad_k];
        if (!(x >= F(-kMax) && x <= F(kMax)) || static_cast<F>(static_cast<int32_t>(x)) != x) return none;   // (NaN, infinities too)
    }
    if (f.nalpha == nalpha && f.g[0] == go_a && f.g[1] == ge_a && f.g[2] == go_b && f.g[3] == ge_b &&
        std::memcmp(f.key.data(), blk, nn * sizeof(F)) == 0) return f;
    f.nalpha = nalpha; f.g[0] = go_a; f.g[1] = ge_a; f.g[2] = go_b; f.g[3] = ge_b;
    f.key.assign(blk, blk + nn);
    f.ok = false;
    f.b32.resize(nn); f.b16.resize(nn);
    long long spos = 0, sneg = 0;
    for (std::size_t k = 0; k < nn; ++k) {
        const F x = blk[k];
        if (!(x >= F(-kMax) && x <= F(kMax))) { bad_k = k; return f; }        // (NaN and infinities too)
        const int32_t v = static_cast<int32_t>(x);
        if (static_cast<F>(v) != x || (v == 0 && std::signbit(x))) { bad_k = k; return f; }
        f.b32[k] = v;
        f.b16[k] = static_cast<int16_t>(std::clamp<int32_t>(v, -32767, 32767));   // (read only when step <= int16's cap)
        spos = std::max<long long>(spos, v); sneg = std::max<long long>(sneg, -static_cast<long long>(v));
    }
    f.spos = spos; f.sneg = sneg;
    f.goa = static_cast<long long>(g[0]); f.gea = static_cast<long long>(g[1]);
    f.gob = static_cast<long long>(g[2]); f.geb = static_cast<long long>(g[3]);
    f.step = std::max({spos, sneg, f.goa + f.gea, f.gob + f.geb});
    f.ok = f.step > 0;
    return f;
}
// The integer regime of an m x n (prefix) problem: 0 none, 1 int16 plain, 2 int16
// saturating, 3 int32.  `lo`: every reachable value is >= lo, every sentinel-derived one
// below it.
template <class F>
int float_int_regime(const FloatIntFacts<F>& f, long long m, long long n, bool allow16, long long& lo) {
    const long long len = m + n + 2 + nw_int_pad_cols;
    const long long exact = sizeof(F) == 4 ? (1LL << 24) : (1LL << 53);
    if (len > (exact - 1) / f.step) return 0;
    if (allow16) {
        if (len <= static_cast<long long>(nw_int_cap<int16_t>) / f.step) { lo = -static_cast<long long>(nw_int_cap<int16_t>); return 1; }
        if (f.step <= static_cast<long long>(nw_int_cap<int16_t>) &&
            nw_int16_sat_regime_ok(m, n, f.spos, f.sneg, f.goa, f.gea, f.gob, f.geb)) {
            lo = -(f.goa + f.gob + m * f.geb + (n + nw_int_pad_cols) * f.gea + f.sneg);
            return 2;
        }
    }
    if (len <= static_cast<long long>(nw_int_cap<int32_t>) / f.step) { lo = -static_cast<long long>(nw_int_cap<int32_t>); return 3; }
    return 0;
}
template <class N>
struct FloatPathScratch {
    DpBufferT<N> buf;
    std::vector<N> top, left;
    typename DpBufferT<N>::GVec rows, cols, last;
};
template <class N> FloatPathScratch<N>& float_path_scratch() { return nw_pooled_scratch<FloatPathScratch<N>>(); }
template <class N, class F>
inline void fi_line_in(std::vector<N>& out, const F* p, std::size_t ss, std::size_t es, int states, std::size_t len, N ninf) {
    out.resize(static_cast<std::size_t>(states) * len);
    for (int st = 0; st < states; ++st) {
        const F* src = p + static_cast<std::size_t>(st) * ss;
        N* dst = out.data() + static_cast<std::size_t>(st) * len;
        for (std::size_t k = 0; k < len; ++k) { const F v = src[k * es]; dst[k] = v < F(-1e30) ? ninf : static_cast<N>(v); }
    }
}
template <class N, class F, class VN, class VF>
inline void fi_line_out(VF& out, const VN& in, long long lo) {
    out.resize(in.size());
    const N tl = static_cast<N>(lo);
    const F ninf = -std::numeric_limits<F>::infinity();
    const N* src = in.data(); F* dst = out.data();
    const std::size_t n = in.size();
    for (std::size_t k = 0; k < n; ++k) dst[k] = src[k] < tl ? ninf : static_cast<F>(src[k]);
}

template <class N, class F>
void fi_run_ptr(ViterbiJob<F>& J, const FloatIntFacts<F>& f, bool sat, typename TypedKernels<N>::viterbi_fn fn) {
    FloatPathScratch<N>& s = float_path_scratch<N>();
    ViterbiJob<N> I{}; I.sat = sat;
    I.a = J.a; I.m = J.m; I.b = J.b; I.n = J.n;
    I.blk = sizeof(N) == 2 ? reinterpret_cast<const N*>(f.b16.data()) : reinterpret_cast<const N*>(f.b32.data());
    I.nalpha = J.nalpha;
    I.go_a = static_cast<N>(J.go_a); I.ge_a = static_cast<N>(J.ge_a);
    I.go_b = static_cast<N>(J.go_b); I.ge_b = static_cast<N>(J.ge_b);
    I.align_mode = J.align_mode; I.align_band = 0; I.band = 0;
    I.guide_j = nullptr; I.guide_len = 0;
    I.buf = &s.buf;
    I.dense = J.dense; I.sg = J.sg;
    // The integer kernel writes into the CALLER's code table (swapped in for the run): the
    // caller's buffer is pooled across calls, this thread's scratch is not (a batch call's
    // workers are fresh threads), and a table allocated and first-touched per call is the
    // cost AGENTS.md records under "pooled worker buffers".
    std::swap(J.buf->DM, s.buf.DM);
    fn(I);
    std::swap(J.buf->DM, s.buf.DM);
    J.score = static_cast<F>(I.score);
    J.best_i = I.best_i; J.best_j = I.best_j; J.best_tbl = I.best_tbl;
    J.table_layout = I.table_layout; J.seg = I.seg; J.width = I.width; J.rstride = I.rstride;
    J.dense = I.dense;
}
template <class F>
bool float_int_ptr(ViterbiJob<F>& J, int level, bool linear) {
    if (J.tr.on() || J.align_band != 0 || J.m < 1 || J.n < 1) return false;
    if (J.align_mode == 2 && J.sg != kSgGlocal) return false;
    if (J.nalpha > 8 && static_cast<long long>(J.m) * J.n < 2000) return false;
    const FloatIntFacts<F>& f = float_int_facts(J.blk, J.nalpha, J.go_a, J.ge_a, J.go_b, J.ge_b);
    if (!f.ok) return false;
    const LevelKernels& K = level_kernels(level);
    const auto fn16 = linear ? K.template of<int16_t>().linear_ptr : K.template of<int16_t>().viterbi_ptr;
    const auto fn32 = linear ? K.template of<int32_t>().linear_ptr : K.template of<int32_t>().viterbi_ptr;
    long long lo = 0;
    int rg = float_int_regime(f, J.m, J.n, fn16 != nullptr && !J.dense, lo);
    if (rg == 0 || (rg == 3 && !fn32)) return false;
    if (rg == 3) fi_run_ptr<int32_t, F>(J, f, false, fn32);
    else         fi_run_ptr<int16_t, F>(J, f, rg == 2, fn16);
    if (FloatRouteStats& fs = float_route_stats(); fs.on.load(std::memory_order_relaxed)) fs.ptr.fetch_add(1, std::memory_order_relaxed);
    return true;
}
template <class F, int LV, bool Lin>
void float_ptr_route(ViterbiJob<F>& J) {
    if (float_int_on() && float_int_ptr(J, LV, Lin)) return;
    if (Lin) float_path_raw<F>(LV).linear_ptr(J); else float_path_raw<F>(LV).viterbi_ptr(J);
}

template <class N, class F>
void fi_run_grid(GridFwdJob<F>& J, const FloatIntFacts<F>& f, bool sat, long long lo, typename TypedKernels<N>::grid_fn fn) {
    FloatPathScratch<N>& s = float_path_scratch<N>();
    const std::size_t h = static_cast<std::size_t>(J.r1 - J.r0), w = static_cast<std::size_t>(J.c1 - J.c0);
    const int S = J.linear ? 1 : 3;
    const N ninf = sat ? std::numeric_limits<N>::lowest() : nw_ninf<N>;
    fi_line_in<N, F>(s.top, J.top, J.top_ss, J.top_es, S, w + 1, ninf);
    fi_line_in<N, F>(s.left, J.left, J.left_ss, J.left_es, S, h + 1, ninf);
    GridFwdJob<N> I{}; I.sat = sat;
    I.a = J.a; I.b = J.b;
    I.blk = sizeof(N) == 2 ? reinterpret_cast<const N*>(f.b16.data()) : reinterpret_cast<const N*>(f.b32.data());
    I.nalpha = J.nalpha;
    I.go_a = static_cast<N>(J.go_a); I.ge_a = static_cast<N>(J.ge_a);
    I.go_b = static_cast<N>(J.go_b); I.ge_b = static_cast<N>(J.ge_b);
    I.r0 = J.r0; I.r1 = J.r1; I.c0 = J.c0; I.c1 = J.c1;
    I.top = s.top.data(); I.top_ss = w + 1; I.top_es = 1;
    I.left = s.left.data(); I.left_ss = h + 1; I.left_es = 1;
    I.R = J.R; I.spacing = J.spacing;
    I.rows = &s.rows; I.cols = &s.cols; I.colid = J.colid; I.buf = &s.buf;
    I.last = J.last ? &s.last : nullptr;
    I.local = J.local; I.find_best = J.find_best; I.linear = J.linear;
    fn(I);
    J.W = I.W; J.q = I.q;
    if (FloatRouteStats& fs = float_route_stats(); fs.on.load(std::memory_order_relaxed)) fs.grid.fetch_add(1, std::memory_order_relaxed);
    fi_line_out<N, F>(*J.rows, s.rows, lo);
    fi_line_out<N, F>(*J.cols, s.cols, lo);
    if (J.last) fi_line_out<N, F>(*J.last, s.last, lo);
    J.best = static_cast<F>(I.best); J.best_i = I.best_i; J.best_j = I.best_j;
}
// (Grid's jobs carry no problem size: the rectangle's far corner bounds every cell in it.)
template <class F, class JobT>
int float_int_grid_regime(const JobT& J, int level, bool have16, bool have32, bool linear, const FloatIntFacts<F>*& fp, long long& lo) {
    if (J.r1 < 1 || J.c1 < 1) return 0;
    const FloatIntFacts<F>& f = float_int_facts(J.blk, J.nalpha, J.go_a, J.ge_a, J.go_b, J.ge_b);
    if (!f.ok) return 0;
    fp = &f;
    // int16 lanes at AVX-512 too.  (Kept out at first, on the int16 class's own record there:
    // its Grid loses to hirschberg_pmax below ~1500 rows.  But what the route replaces is the
    // FLOATING Grid, 1.0-1.5 Gcell/s for float32 at protein L600-L3000 on solace, against
    // int16 Grid's 2.8-8.2.)
    (void)level;
    const int rg = float_int_regime(f, J.r1, J.c1, have16, lo);
    // float32 gains nothing from int32 lanes in Grid (the same width, and the lines'
    // conversions on top): nighthaven AVX2, protein L3000 (past int16's regimes), hard
    // gradient, routed / not: affine 0.89-0.98, linear Local 0.90.  Double does (1.36-1.92).
    if (rg == 3 && (!have32 || sizeof(F) == 4)) return 0;
    // Double, affine, int32 lanes: the gain does not survive many workers (nighthaven, 6
    // cores, protein L3000 / L5000 hard gradient, routed / not at 1, 2, 3, 4, 6 workers:
    // 1.45 / 1.46, 1.40 / 1.29, 1.20 / 1.20, 1.06 / 1.14, 0.91 / 1.00 -- the lines exist
    // twice, in int32 and in double, and the conversions stream them).  Linear keeps it
    // (one state: 1.74-1.97 at 6 workers).
    if (rg == 3 && !linear && nw_concurrent_workers > 2) return 0;
    return rg;
}
template <class F, int LV>
void float_grid_route(GridFwdJob<F>& J) {
    if (float_int_on()) {
        const LevelKernels& K = level_kernels(LV);
        const auto fn16 = K.template of<int16_t>().grid_fwd;
        const auto fn32 = K.template of<int32_t>().grid_fwd;
        const FloatIntFacts<F>* f = nullptr; long long lo = 0;
        const int rg = float_int_grid_regime<F>(J, LV, fn16 != nullptr, fn32 != nullptr, J.linear != 0, f, lo);
        if (rg == 3) { fi_run_grid<int32_t, F>(J, *f, false, lo, fn32); return; }
        if (rg != 0) { fi_run_grid<int16_t, F>(J, *f, rg == 2, lo, fn16); return; }
    }
    float_path_raw<F>(LV).grid_fwd(J);
}

template <class N, class F>
void fi_run_gridbase(GridBaseJob<F>& J, const FloatIntFacts<F>& f, bool sat, long long lo, typename TypedKernels<N>::gridbase_fn fn) {
    FloatPathScratch<N>& s = float_path_scratch<N>();
    const std::size_t h = static_cast<std::size_t>(J.r1 - J.r0), w = static_cast<std::size_t>(J.c1 - J.c0);
    const N ninf = sat ? std::numeric_limits<N>::lowest() : nw_ninf<N>;
    fi_line_in<N, F>(s.top, J.top, J.top_ss, J.top_es, 3, w + 1, ninf);
    fi_line_in<N, F>(s.left, J.left, J.left_ss, J.left_es, 3, h + 1, ninf);
    GridBaseJob<N> I{}; I.sat = sat;
    I.a = J.a; I.b = J.b;
    I.blk = sizeof(N) == 2 ? reinterpret_cast<const N*>(f.b16.data()) : reinterpret_cast<const N*>(f.b32.data());
    I.nalpha = J.nalpha;
    I.go_a = static_cast<N>(J.go_a); I.ge_a = static_cast<N>(J.ge_a);
    I.go_b = static_cast<N>(J.go_b); I.ge_b = static_cast<N>(J.ge_b);
    I.r0 = J.r0; I.r1 = J.r1; I.c0 = J.c0; I.c1 = J.c1;
    I.top = s.top.data(); I.top_ss = w + 1; I.top_es = 1;
    I.left = s.left.data(); I.left_ss = h + 1; I.left_es = 1;
    I.buf = &s.buf;
    I.local = J.local; I.min_seg = J.min_seg;
    I.last = J.last ? &s.last : nullptr;
    std::swap(J.buf->gD, s.buf.gD);   // (the caller's code block, as the code table above)
    fn(I);
    std::swap(J.buf->gD, s.buf.gD);
    J.done = I.done; J.W = I.W; J.seg = I.seg;
    if (!I.done) return;            // too narrow for the striped block: the aligner's scalar one runs
    if (FloatRouteStats& fs = float_route_stats(); fs.on.load(std::memory_order_relaxed)) fs.gridbase.fetch_add(1, std::memory_order_relaxed);
    if (J.last) fi_line_out<N, F>(*J.last, s.last, lo);
}
template <class F, int LV>
void float_gridbase_route(GridBaseJob<F>& J) {
    if (float_int_on()) {
        const LevelKernels& K = level_kernels(LV);
        const auto fn16 = K.template of<int16_t>().grid_base;
        const auto fn32 = K.template of<int32_t>().grid_base;
        const FloatIntFacts<F>* f = nullptr; long long lo = 0;
        const int rg = float_int_grid_regime<F>(J, LV, fn16 != nullptr, fn32 != nullptr, false, f, lo);
        if (rg == 3) { fi_run_gridbase<int32_t, F>(J, *f, false, lo, fn32); return; }
        if (rg != 0) { fi_run_gridbase<int16_t, F>(J, *f, rg == 2, lo, fn16); return; }
    }
    float_path_raw<F>(LV).grid_base(J);
}
}   // namespace
template <class T>
typename TypedKernels<T>::viterbi_fn float_ptr_wrap(int level, typename TypedKernels<T>::viterbi_fn raw, bool linear) {
    if constexpr (std::is_floating_point_v<T>) {
        if (!raw) return raw;
        (linear ? float_path_raw<T>(level).linear_ptr : float_path_raw<T>(level).viterbi_ptr) = raw;
        switch (level) {
            case 0: return linear ? &float_ptr_route<T, 0, true> : &float_ptr_route<T, 0, false>;
            case 1: return linear ? &float_ptr_route<T, 1, true> : &float_ptr_route<T, 1, false>;
            case 2: return linear ? &float_ptr_route<T, 2, true> : &float_ptr_route<T, 2, false>;
            default: return linear ? &float_ptr_route<T, 3, true> : &float_ptr_route<T, 3, false>;
        }
    } else {
        (void)level; (void)linear;
        return raw;
    }
}
template <class T>
typename TypedKernels<T>::grid_fn float_grid_wrap(int level, typename TypedKernels<T>::grid_fn raw) {
    if constexpr (std::is_floating_point_v<T>) {
        if (!raw) return raw;
        float_path_raw<T>(level).grid_fwd = raw;
        switch (level) {
            case 0: return &float_grid_route<T, 0>;
            case 1: return &float_grid_route<T, 1>;
            case 2: return &float_grid_route<T, 2>;
            default: return &float_grid_route<T, 3>;
        }
    } else {
        (void)level;
        return raw;
    }
}
template <class T>
typename TypedKernels<T>::gridbase_fn float_gridbase_wrap(int level, typename TypedKernels<T>::gridbase_fn raw) {
    if constexpr (std::is_floating_point_v<T>) {
        if (!raw) return raw;
        float_path_raw<T>(level).grid_base = raw;
        switch (level) {
            case 0: return &float_gridbase_route<T, 0>;
            case 1: return &float_gridbase_route<T, 1>;
            case 2: return &float_gridbase_route<T, 2>;
            default: return &float_gridbase_route<T, 3>;
        }
    } else {
        (void)level;
        return raw;
    }
}

void register_level_common(SimdLevel l, int row_block, score8_fn score_i8) {
    LevelKernels& k = level_table()[(int)l];
    k.score_i8  = score_i8;
    k.score8_try = &score8_try_impl;
    k.score8_own = &score8_own_impl;
    k.level     = static_cast<int>(l);
    k.row_block = row_block;
}
void register_level_score16(SimdLevel l, score16_fn score_i16p) {
    LevelKernels& k = level_table()[(int)l];
    k.score_i16p  = score_i16p;
    k.score16_try = &score16_try_impl;
}
void register_level_inter8(SimdLevel l, void (*inter_score_i8)(InterJobT<int8_t>&), int inter_w8) {
    LevelKernels& k = level_table()[(int)l];
    k.inter_score_i8 = inter_score_i8;
    k.inter_w8       = inter_w8;
}
void register_level_soft(SimdLevel l, inter_soft_fn inter_soft,
                         soft_pair_fn soft_pair_linear, soft_pair_fn soft_pair_affine,
                         inter_soft_fn_f inter_soft_f, soft_pair_fn_f soft_pair_linear_f,
                         soft_pair_fn_f soft_pair_affine_f) {
    LevelKernels& k = level_table()[(int)l];
    k.inter_soft         = inter_soft;
    k.soft_pair_linear   = soft_pair_linear;
    k.soft_pair_affine   = soft_pair_affine;
    k.inter_soft_f       = inter_soft_f;
    k.soft_pair_linear_f = soft_pair_linear_f;
    k.soft_pair_affine_f = soft_pair_affine_f;
}

// ── The adaptive band: an exact Global fill on a proved diagonal band ─────────────
//
// Out of line, here, as the int8 tier's gates (the engine units' inline budget).  The
// kernel (band_kernel_impl.inl) fills the diagonals k = j - i in
//     [min(0, D) - w, max(0, D) + w],   D = n - m,
// and this proves the half-width w sufficient.
//
// THE BOUND.  A Global path from (0, 0) to (m, n) starts on diagonal 0 and ends on D.
// Let it make q diagonal moves, h horizontal ones (gaps in A, the Y state: go_a, ge_a)
// and v vertical ones (gaps in B, the X state: go_b, ge_b); h = n - q, v = m - q.  If it
// visits a diagonal outside the band it reaches max(0, D) + w + 1 or min(0, D) - w - 1;
// either way (h - v = D) it has
//     h >= max(0, D) + w + 1,   v >= max(0, -D) + w + 1,   so  q <= K(w) = min(m, n) - w - 1,
// and at least one run of each kind.  With every gap parameter >= 0 its gaps cost at
// least  go_a + ge_a (n - q) + go_b + ge_b (m - q)  (one open per kind is the least a
// path with gaps of that kind pays; the extends are exact).  Its q diagonal moves pair q
// distinct residues of A with q distinct residues of B, so they gain at most
// TopA(q), the sum of the q largest ra_i, ra_i = max over the letters c present in B of
// s(a_i, c), and likewise at most TopB(q).  Hence a path that leaves the band and makes q
// diagonal moves scores at most
//     g(q) = min(TopA(q), TopB(q)) - go_a - go_b - ge_a (n - q) - ge_b (m - q),
// and ANY path that leaves the band at most  U(w) = max over 0 <= q <= K(w) of g(q),
// which does not grow with w.  (K(w) < 0: no path leaves the band.)
//
// THE PROOF OF A WIDTH.  A band fill's score is the best of the paths inside its band:
// a lower bound s on the optimum, whatever its width.  Take
//     w1 = the least w with U(w) + E < s.
// Every path outside band w1 then scores below s, hence below the optimum, so the fill
// of band w1 (or any wider) holds every optimal path: its score is the optimum, and --
// the inequality being strict -- every cell and state on an optimal path holds the full
// fill's value, every other in-band value is no greater than the full fill's.  A walk
// that picks predecessors by the full walk's comparisons in the full walk's order
// therefore picks the full walk's: the Pointers-class path, ties included.
// So: one narrow fill for s (the probe), one fill at w1 (none if the probe was already
// that wide), never a third to "check".  A poor s only makes w1 wider, never wrong.
//
// E, FLOATING TYPES.  The fill evaluates a path by rounded additions in the path's own
// order, and rounding is monotone, so a fill's score is the largest of its paths'
// evaluated scores.  An evaluated score differs from the real sum by at most the
// accumulated rounding, E0 = (2 (m + n) + 6) u Vmax (two rounded operations a move, a
// border's closed form, each off by at most u = eps / 2 of a magnitude <= Vmax =
// (m + n + 2) * the largest |parameter|).  g is summed in double from the T-typed
// parameters, off by no more than as much again for T = double.  E = (4 (m + n) + 16)
// eps Vmax covers both with a factor to spare.  When every parameter is an integer and
// Vmax is below the type's exact-integer range (2^24, 2^53) nothing rounds and E = 0;
// likewise for the integer types (declined past 2^52, where double would round).
//
// INT16 LANES.  An integer problem first runs the same fills in SATURATING int16 lanes
// (twice int32's lanes, four times int64's) when Gpos, the most any path can gain (the
// positive parts of the per-letter bests, summed, the smaller of A's and B's), is at most
// 32766 and every parameter fits int16.  The int8 tier's argument (score8_kernel_impl.inl)
// at int16: every operation is monotone and clamps only at the bottom (nothing reaches
// the top: no value exceeds Gpos), so a stored value S and the exact V satisfy
// V <= S <= max(V, -32768 + Gpos).  A score S > Gpos - 32768 is therefore exact -- and a
// valid lower bound for the width above.  For a path the walk's comparisons must come out
// as the exact fill's: every cell and state on an optimal path holds V >= s - Gpos, so
// with s - Gpos > Gpos - 32768 those are exact and exceed every clamped value, and an
// off-path candidate (S <= max(V, -32768 + Gpos)) still loses or ties exactly as V does.
// A score that fails its test re-runs in T's own lanes (an int16 problem in the
// saturating regime has none: declined).
namespace {

// The predictor: per problem type (scalar type, gap model), process-wide -- a batch call's
// workers are fresh threads, so per-thread state forgot every call's lesson (nighthaven,
// protein L1000 Global, 6 threads: every call re-probed, 0.96 of the tier-off speed).
// After a decline the next 1, 3, 7, ... 255 problems of the type skip the tier; a proof
// clears it.  While the last verdict is a decline only ONE worker at a time may try
// (`busy`): with the skip run out, every worker saw 0 at once and all of them probed
// (nighthaven, protein L1000 Global score, a probe there costing half a pair: tries 3.5 %
// of the pairs at 1 thread, 12 % at 6; 0.974 and 0.93 of the tier-off speed).  The
// counters race benignly: they only decide whether a problem tries.
struct BandPred { std::atomic<unsigned char> fails[10], skip[10], busy[10]; };
inline BandPred& band_pred() noexcept { static BandPred p{}; return p; }

template <class T> constexpr int band_tkind() {
    return std::is_same_v<T, double> ? 0 : std::is_same_v<T, float> ? 1 : std::is_same_v<T, int16_t> ? 2
         : std::is_same_v<T, int32_t> ? 3 : 4;
}

template <class T>
struct BandScratch {
    std::vector<unsigned char> ar, b, codes;
    std::vector<T> rows;
    std::vector<double> g;
    // kept between a batch's calls (nw_pooled_scratch) unless the code table grew large
    bool pool_keep() const noexcept { return codes.capacity() <= (std::size_t(32) << 20); }
};

// ── The unit-cost tier, several pairs a pass (simd_levels.hpp has the contract) ──
namespace {
struct BitparPreEntry {
    const unsigned char* a = nullptr; const unsigned char* b = nullptr;
    int m = 0, n = 0, w = 0, path = 0;
    long long d = 0, blocks = 0;
    std::vector<unsigned char> hops;
};
struct BitparPre {
    BitparMulti g;
    BitparPreEntry e[kBitparMultiLanes];
    int ne = 0;
    double rate = -1;       // the last group's largest (d - |D|) / min(m, n); < 0: none yet
};
BitparPre& bitpar_pre() { static thread_local BitparPre p; return p; }
// The entry of this problem, if a pass proved it (and carries its path when one is asked).
bool bitpar_pre_take(const unsigned char* a, int m, const unsigned char* b, int n, std::vector<unsigned char>* hops,
                     long long& d, int& w, long long& blocks) {
    BitparPre& P = bitpar_pre();
    for (int k = 0; k < P.ne; ++k) {
        BitparPreEntry& e = P.e[k];
        if (e.a != a || e.b != b || e.m != m || e.n != n) continue;
        if (hops && !e.path) return false;
        d = e.d; w = e.w; blocks += e.blocks;
        if (hops) hops->swap(e.hops);
        e.a = nullptr;                      // taken
        if (BitparMultiStats& st = bitpar_multi_stats(); st.on.load(std::memory_order_relaxed))
            st.hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}
}  // namespace

template <class T>
int band_run(BandReq& q, double& score) {
    const int m = q.m, n = q.n, mode = q.mode;
    if (m < 1 || n < 1) return 0;
    const int mn = std::min(m, n);
    const band_fn_t<T> fn = level_kernels(q.backend).template band_of<T>();
    if (!fn) return 0;
    const double goa = q.linear ? 0.0 : q.go_a, gob = q.linear ? 0.0 : q.go_b;
    const double gea = q.ge_a, geb = q.ge_b;
    if (!(goa >= 0 && gob >= 0 && gea >= 0 && geb >= 0)) return 0;
    const T tgoa = static_cast<T>(goa), tgob = static_cast<T>(gob), tgea = static_cast<T>(gea), tgeb = static_cast<T>(geb);
    // The unit-cost tier (bitpar_unit.hpp): a linear problem whose scores are an affine
    // image of the edit distance -- one match score M and one mismatch score X over the
    // whole matrix, one gap cost G, 2 (M - X) == 2 G + M, everything an integer the type
    // holds exactly -- has  score = M (m + n) / 2 - (M - X) d,  d from the bit-parallel
    // kernel: exact, never declined, and outside the predictor (it neither reads nor
    // moves it).  Paths: the kernel's trace, walked in the linear Pointers walk's order
    // (bitpar_unit.hpp, "THE PATH"): score ties are distance ties (the map is exact).
    if (q.linear && bitpar_unit_scores(static_cast<const T*>(q.blk), static_cast<std::size_t>(q.nalpha), gea, geb)) {
        const T* ublk = static_cast<const T*>(q.blk);
        const double M = static_cast<double>(ublk[0]), X = static_cast<double>(ublk[1]), G = gea, c = M - X;
        const double Lu = static_cast<double>(m) + n;
        const double amx = std::max({std::abs(M), std::abs(X), G});
        const double exact = std::is_same_v<T, float> ? 16777216.0 : 4503599627370496.0;
        bool ok = (Lu + 2) * amx < exact;
        if (ok) {
            static thread_local BitparScratch bp;
            const bitpar_pass_fn lv = level_kernels(q.backend).bitpar;
            int wp = 0; long long blocks = 0;
            bool walked = true;
            long long d;
            if (!bitpar_pre_take(q.a, m, q.b, n, q.hops, d, wp, blocks))
                d = bitpar_distance(bp, q.a, m, q.b, n, lv ? lv : &bitpar_band_scalar, &wp, &blocks, q.hops, &walked);
            const double s = M * Lu / 2 - c * static_cast<double>(d);
            ok = walked;
            if constexpr (std::is_same_v<T, int16_t>) {
                // The saturating regime: the fill's result is the exact one only above
                // Gpos - 32768 (see INT16 LANES; twice Gpos for a path's comparisons);
                // Gpos <= max(M, 0) min(m, n).
                if (q.sat) {
                    const double gp = std::max(M, 0.0) * std::min(m, n);
                    ok = ok && gp <= 32766.0 && s > (q.hops ? 2.0 : 1.0) * gp - 32768.0;
                }
            }
            if (ok) {
                q.cells_done += static_cast<double>(blocks) * 64;
                BandStats& ust = band_stats();
                if (ust.on.load(std::memory_order_relaxed)) {
                    ust.bitpar.fetch_add(1, std::memory_order_relaxed);
                    ust.tries.fetch_add(1, std::memory_order_relaxed);
                    ust.proved.fetch_add(1, std::memory_order_relaxed);
                    ust.full_cells.fetch_add(static_cast<long long>(m) * n, std::memory_order_relaxed);
                    ust.band_cells.fetch_add(blocks * 64, std::memory_order_relaxed);
                    ust.last_w.store(wp, std::memory_order_relaxed);
                }
                score = s;
                return 1;
            }
            if (q.hops) q.hops->clear();
        }
    }
    if (q.unit_only) return 0;
    const int key = band_tkind<T>() * 2 + (q.linear ? 1 : 0);
    BandPred& pr = band_pred();
    struct Busy {   // the one try allowed while the type's last verdict is a decline
        std::atomic<unsigned char>* b = nullptr;
        ~Busy() { if (b) b->store(0, std::memory_order_relaxed); }
    } busy;
    const bool pred = mode == 1 && !q.probe;
    if (pred) {
        const unsigned char sk = pr.skip[key].load(std::memory_order_relaxed);
        if (sk > 0) { pr.skip[key].store(static_cast<unsigned char>(sk - 1), std::memory_order_relaxed); return 0; }
        if (pr.fails[key].load(std::memory_order_relaxed) > 0) {
            if (pr.busy[key].exchange(1, std::memory_order_relaxed)) return 0;
            busy.b = &pr.busy[key];
        }
    }
    const int D = n - m;
    const double full_cells = static_cast<double>(m) * n;
    // The cells of band w against the table's: the band holds about (hi - lo + 1) / 2
    // slots on each of m + n anti-diagonals.
    auto frac = [&](int w) {
        return (2.0 * w + std::abs(D) + 1) * 0.5 * (static_cast<double>(m) + n) / full_cells;
    };
    double max_frac = mode == 2 ? 1e300 : band_max_pct() / 100.0;
    // The probe's half-width: wide enough to follow the drift of scattered indels
    // (a random walk: ~sqrt(L)), narrow enough to cost a few percent of the table.
    const int wcap = std::max(m, n) + 1;
    int w = std::min(wcap, std::max(8, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(mn))))));
    BandStats& st = band_stats();
    const bool counting = st.on.load(std::memory_order_relaxed);
    auto decline = [&]() {
        if (pred) {
            unsigned char f = pr.fails[key].load(std::memory_order_relaxed);
            if (f < 8) ++f;
            pr.fails[key].store(f, std::memory_order_relaxed);
            pr.skip[key].store(static_cast<unsigned char>((1u << f) - 1), std::memory_order_relaxed);   // 1, 3, ... 255
        }
        if (counting) st.declined.fetch_add(1, std::memory_order_relaxed);
        return 0;
    };
    if (counting) {
        st.tries.fetch_add(1, std::memory_order_relaxed);
        st.full_cells.fetch_add(static_cast<long long>(full_cells), std::memory_order_relaxed);
    }


    BandScratch<T>& sc = nw_pooled_scratch<BandScratch<T>>();
    const T* blk = static_cast<const T*>(q.blk);
    const std::size_t N = static_cast<std::size_t>(q.nalpha);
    // Letter counts; the codes, A reversed, both padded by a vector (64 lanes at most).
    constexpr std::size_t kPad = 64;
    long long ca[256] = {}, cb[256] = {};
    // (padded in FRONT too: the kernel's vectors sit on a fixed grid and may start up to a
    //  vector before a row's first cell)
    sc.ar.assign(static_cast<std::size_t>(m) + 2 * kPad, 0);
    sc.b.assign(static_cast<std::size_t>(n) + 2 * kPad, 0);
    for (int i = 0; i < m; ++i) { const unsigned char c = q.a[i]; ++ca[c]; sc.ar[kPad + static_cast<std::size_t>(m - 1 - i)] = c; }
    for (int j = 0; j < n; ++j) { const unsigned char c = q.b[j]; ++cb[c]; sc.b[kPad + static_cast<std::size_t>(j)] = c; }
    // The parameters' facts: per-letter best partners, the largest magnitude, whether
    // everything is an integer, whether the matrix is match / mismatch on these letters.
    double ra[256], rb[256];
    double amax = std::max(goa + gea, gob + geb);
    bool integral = goa == std::floor(goa) && gob == std::floor(gob) && gea == std::floor(gea) && geb == std::floor(geb);
    bool have_match = false, have_mis = false, two_valued = true;
    T s_match = T(0), s_mis = T(0);
    for (std::size_t c = 0; c < N; ++c) { ra[c] = -1e300; rb[c] = -1e300; }
    for (std::size_t c = 0; c < N; ++c) {
        if (!ca[c]) continue;
        for (std::size_t d = 0; d < N; ++d) {
            if (!cb[d]) continue;
            const T tv = blk[c * N + d];
            const double v = static_cast<double>(tv);
            if (!(std::abs(v) <= 1e300)) return decline();   // inf or NaN: no bound
            ra[c] = std::max(ra[c], v);
            rb[d] = std::max(rb[d], v);
            amax = std::max(amax, std::abs(v));
            integral = integral && v == std::floor(v);
            if (c == d) { if (!have_match) { have_match = true; s_match = tv; } else if (tv != s_match) two_valued = false; }
            else        { if (!have_mis)   { have_mis = true;   s_mis = tv; }   else if (tv != s_mis)   two_valued = false; }
        }
    }
    if (!(amax <= 1e300)) return decline();
    const double L = static_cast<double>(m) + n;
    const double vmax = (L + 2) * amax;
    double E = 0.0;
    // Floating T with integral parameters inside the type's exact integers: T's own lanes
    // then compute exact integers, so INTEGER lanes compute the same values, hence the same
    // comparisons, codes and score (the float route's argument; float_int_score above).
    // The fills below run int16 saturating lanes where the score proves them, else int32
    // lanes; the widths' proof is unchanged (E = 0 either way).  A zero score is taken
    // again in T's lanes at the end: its sign is theirs.
    bool fint = false;
    if constexpr (std::is_floating_point_v<T>) {
        const double exact = std::is_same_v<T, float> ? 16777216.0 : 9007199254740992.0;
        if (!(integral && vmax < exact))
            E = (4 * L + 16) * static_cast<double>(std::numeric_limits<T>::epsilon()) * vmax;
        else
            fint = float_int_on();
    } else {
        if (!(vmax < 4503599627370496.0)) return decline();
    }
    // g(q), q = 0 .. mn: letters by falling best partner, taken count by count.
    sc.g.resize(static_cast<std::size_t>(mn) + 1);
    {
        const double c0 = -goa - gob - gea * n - geb * m, slope = gea + geb;
        auto tops = [&](const long long* cnt, const double* r, bool first) {
            int order[256]; int k = 0;
            for (std::size_t c = 0; c < N; ++c) if (cnt[c]) order[k++] = static_cast<int>(c);
            std::sort(order, order + k, [&](int x, int y) { return r[x] > r[y]; });
            double top = 0.0; int qq = 0;
            if (first) sc.g[0] = c0;
            for (int o = 0; o < k && qq < mn; ++o)
                for (long long r2 = 0; r2 < cnt[order[o]] && qq < mn; ++r2) {
                    top += r[order[o]]; ++qq;
                    const double v = top + c0 + slope * qq;
                    if (first) sc.g[static_cast<std::size_t>(qq)] = v;
                    else sc.g[static_cast<std::size_t>(qq)] = std::min(sc.g[static_cast<std::size_t>(qq)], v);
                }
        };
        tops(ca, ra, true);
        tops(cb, rb, false);
    }
    // The least w with U(w) + E < s: U(w) is the running maximum of g over q <= mn - w - 1,
    // so w1 = mn - (the first q with g(q) + E >= s), 0 when there is none below mn.
    auto width_for = [&](double s) {
        int qf = mn;
        for (int qq = 0; qq < mn; ++qq)
            if (!(sc.g[static_cast<std::size_t>(qq)] + E < s)) { qf = qq; break; }
        return mn - qf;
    };

    // Integers: saturating int16 lanes where the score proves the run (see above the
    // namespace: "INT16 LANES").  Gpos: the most any path gains.
    bool sat16 = false;
    bool fint32 = false;    // floating T, integral parameters: int32 lanes (their quarter rule holds)
    double gpos = 0.0;
    if (std::is_integral_v<T> || fint) {
        double ga = 0.0, gb = 0.0;
        for (std::size_t c = 0; c < N; ++c) {
            if (ca[c]) ga += static_cast<double>(ca[c]) * std::max(ra[c], 0.0);
            if (cb[c]) gb += static_cast<double>(cb[c]) * std::max(rb[c], 0.0);
        }
        gpos = std::min(ga, gb);
        sat16 = gpos <= 32766.0 && amax <= 32767.0 && level_kernels(q.backend).band_i16 != nullptr &&
                (sizeof(T) > 2 || q.sat);
        if (fint) {
            fint32 = (L + 2 + 64) * amax <= static_cast<double>(nw_int_cap<int32_t>) &&
                     level_kernels(q.backend).band_i32 != nullptr;
            fint = sat16 || fint32;
        }
    }
    if (std::is_same_v<T, int16_t> && q.sat && !sat16) return decline();   // the plain kernel cannot run it

    struct Ends { unsigned char* codes; std::size_t cstride; int lo; int end_state; };
    Ends ends{nullptr, 0, 0, 0};
    // How the kernel gets its substitution scores: compared codes (a match / mismatch
    // matrix on these letters), a profile row per letter of A (up to 8), or looked up.
    unsigned char la[8]; int nla = 0, nla_all = 0;
    for (std::size_t c = 0; c < N; ++c) if (ca[c]) { if (nla < 8) la[nla++] = static_cast<unsigned char>(c); ++nla_all; }
    const int subk = (two_valued && have_match && have_mis) ? 1 : (nla_all <= 8 ? 2 : 0);
    if (subk == 0 && mode != 2) max_frac *= band_lookup_pct(q.backend, q.linear != 0, q.hops != nullptr, mn) / 100.0;
    // (Not for a floating T with integral parameters, though its score-only fallback is now
    //  the float route's integer kernel: tried, and on wloczykij (sse4) DNA L1000 affine
    //  Global score fell from 2972 to 2468 Mcell/s, the declined pairs landing on the tier
    //  and the predictor then skipping the band for the L10000 pairs behind them.  The
    //  floating types keep exactly the band decisions they had.)
    if (std::is_integral_v<T> && !q.linear && mn < band_affine_int_long(q.backend, q.hops != nullptr) && mode != 2)
        max_frac *= kBandAffineIntPctOfMax / 100.0;
    // The probe must be cheap against what it can save: at most half the budget, a quarter
    // when its scores are looked up one by one (that band cell runs 3-5x slower; gathered,
    // ~2x, and the quarter kept every protein L1000 pair off the band: its probe is 7 % of
    // the table).
    if (frac(w) > ((subk == 0 && !band_gather_rules(q.backend, q.linear != 0, q.hops != nullptr, mn)) ? 0.25 : 0.5) * max_frac) return decline();
    // One fill of band ww with kernel type K (K = T, or int16_t saturating); the score as a double.
    auto fill_k = [&]<class K>(int ww, bool codes, bool sat) -> double {
        static thread_local std::vector<K> rows, kblk, kprof;
        const K* bk;
        if constexpr (std::is_same_v<K, T>) bk = blk;
        else {
            kblk.resize(N * N);
            // (int16 lanes: |score| <= 32767 on the letters present, the clamp only meets
            //  letters that are not; int32 lanes, a floating T's: integers within their range)
            const double klim = std::is_same_v<K, int16_t> ? 32767.0 : static_cast<double>(nw_int_cap<int32_t>);
            for (std::size_t k = 0; k < N * N; ++k) {
                const double v = static_cast<double>(blk[k]);
                kblk[k] = static_cast<K>(v == v ? std::clamp<double>(v, -klim, klim) : 0.0);
            }
            bk = kblk.data();
        }
        BandJob<K> job{};
        job.ar = sc.ar.data() + kPad; job.m = m;
        job.b = sc.b.data() + kPad; job.n = n;
        job.blk = bk; job.nalpha = q.nalpha;
        job.go_a = static_cast<K>(goa); job.ge_a = static_cast<K>(gea);
        job.go_b = static_cast<K>(gob); job.ge_b = static_cast<K>(geb);
        job.linear = q.linear ? 1 : 0;
        job.sat = sat ? 1 : 0;
        job.sub = subk;
        job.s_match = static_cast<K>(s_match); job.s_mis = static_cast<K>(s_mis);
        if (subk == 2) {   // a profile row per letter of A
            const std::size_t ps = static_cast<std::size_t>(n) + kPad;
            kprof.assign(ps * static_cast<std::size_t>(nla) + kPad, K(0));   // (kPad in front, as the codes)
            for (int k = 0; k < nla; ++k) {
                const K* row = bk + static_cast<std::size_t>(la[k]) * N;
                K* pr = kprof.data() + kPad + ps * static_cast<std::size_t>(k);
                for (int j = 0; j < n; ++j) pr[j] = row[q.b[j]];
                job.prof_code[k] = la[k];
            }
            job.prof = kprof.data() + kPad; job.prof_stride = ps; job.nprof = nla;
        }
        job.scratch = &rows;
        const int wr = std::max(1, std::min(ww, wcap));
        job.lo = std::min(0, D) - wr; job.hi = std::max(0, D) + wr;
        if (codes) {
            const std::size_t wd = static_cast<std::size_t>((job.hi - job.lo) / 2 + 1);
            job.cstride = wd + kPad;
            const std::size_t need = (static_cast<std::size_t>(m) + n + 1) * job.cstride + kPad;
            if (std::is_floating_point_v<T> && mode != 2 && q.workers <= 1 && need > kBandFloatCodeBytes * 4) return -1e300;
            if (sc.codes.size() < need) sc.codes.resize(need);
            job.codes = sc.codes.data();
            const int ntm = band_nt_mode();
            job.nt = ntm >= 0 ? ntm
                              : (q.workers >= 3 && job.cstride >= kBandNtMinRow &&
                                 need * static_cast<std::size_t>(q.workers) > kBandNtBytes);
        } else {
            job.codes = nullptr; job.cstride = 0;
        }
        const int rmode = band_rows_mode();
        job.rows = rmode == 3 ? 1 : rmode;
        job.want_hash = rmode == 3;
        level_kernels(q.backend).template band_of<K>()(job);
        if (rmode == 3) {   // the same fill in the original rows: every stored row must agree
            const unsigned long long h1 = job.hash;
            const K s1 = job.score;
            const int e1 = job.end_state;
            job.rows = 2; job.hash = 0;
            level_kernels(q.backend).template band_of<K>()(job);
            if (job.hash != h1 || std::memcmp(&s1, &job.score, sizeof(K)) != 0 || e1 != job.end_state)
                throw std::logic_error("band kernel: the grid rows differ from the original rows");
            st.checked.fetch_add(1, std::memory_order_relaxed);
        }
        q.cells_done += frac(wr) * full_cells;
        if (counting) {
            st.fills.fetch_add(1, std::memory_order_relaxed);
            st.band_cells.fetch_add(static_cast<long long>(frac(wr) * full_cells), std::memory_order_relaxed);
        }
        ends = Ends{job.codes, job.cstride, job.lo, job.end_state};
        return static_cast<double>(job.score);
    };
    // A fill whose result is exact: int16 lanes when the score clears the test, else T's own.
    auto fill = [&](int ww, bool codes) -> double {
        if (sat16) {
            const double s16 = fill_k.template operator()<int16_t>(ww, codes, true);
            if (s16 > (codes ? 2.0 : 1.0) * gpos - 32768.0) return s16;
            if (std::is_same_v<T, int16_t>) return -1e300;   // (a saturating-regime int16 problem: no plain run)
            sat16 = false;                                  // this problem's scores sit too low: wider lanes from here on
        }
        if constexpr (std::is_floating_point_v<T>) {
            if (fint32) return fill_k.template operator()<int32_t>(ww, codes, false);
        }
        return fill_k.template operator()<T>(ww, codes, false);
    };
    (void)tgoa; (void)tgob; (void)tgea; (void)tgeb; (void)fn;

    const bool want_path = q.hops != nullptr;
    double spent = 0.0, sfin = 0.0;
    int w_final = -1;
    for (;;) {
        const double s = fill(w, false);
        if (s == -1e300) return decline();
        spent += frac(w);
        sfin = s;
        const int w1 = width_for(s);
        if (w1 <= w) { w_final = w1; if (want_path) sfin = fill(w1, true); break; }
        if (w1 >= wcap && mode != 2) return decline();
        // A path's code table past the cache with several workers: the band's share is capped
        // by what still wins there (band_path_max_frac, simd_levels.hpp).
        double lim = max_frac;
        if (want_path && mode != 2 &&
            frac(w1) * full_cells * static_cast<double>(std::max(1, q.workers)) > static_cast<double>(kBandCodeCacheBytes))
            lim = std::min(lim, band_path_max_frac(q.linear != 0, std::is_integral_v<T> ? 2 : sizeof(T) == 8 ? 1 : 0, q.workers, q.shared_core != 0));
        if (want_path && mode != 2 && std::is_integral_v<T> && !q.linear && mn >= kBandAffineIntNarrowFrom && mn < kBandAffineIntNarrowLong)
            lim = std::min(lim, band_affine_int_narrow_frac(q.workers));
        if (spent + frac(w1) <= lim) { w_final = w1; sfin = fill(w1, want_path); break; }
        // The lower bound may be the probe's fault (a band too narrow for the true path):
        // one wider probe, if it is still cheap; otherwise the full fill.
        if (4 * w < w1 && spent + frac(4 * w) <= 0.25 * max_frac) { w *= 4; continue; }
        return decline();
    }
    if (sfin == -1e300) return decline();
    if (fint && sfin == 0.0) {   // the sign of a zero is the floating lanes' own
        sat16 = fint32 = false;
        sfin = fill(w_final, want_path);
        if (sfin == -1e300) return decline();
    } else if (fint) {
        if (FloatRouteStats& fs = float_route_stats(); fs.on.load(std::memory_order_relaxed)) fs.band.fetch_add(1, std::memory_order_relaxed);
    }
    if (counting) {
        st.proved.fetch_add(1, std::memory_order_relaxed);
        st.last_w.store(w_final, std::memory_order_relaxed);
    }
    if (pred) pr.fails[key].store(0, std::memory_order_relaxed);
    score = sfin;
    if (want_path) {
        // The walk of walk_affine / the linear code walk over the band's bytes.
        std::vector<unsigned char>& hops = *q.hops;
        hops.clear();
        hops.reserve(static_cast<std::size_t>(m) + n);
        const int lo = ends.lo;
        int i = m, j = n, stt = ends.end_state;
        while (i > 0 || j > 0) {
            if (i == 0) { hops.insert(hops.end(), static_cast<std::size_t>(j), 2); break; }
            if (j == 0) { hops.insert(hops.end(), static_cast<std::size_t>(i), 1); break; }
            const int t = i + j, p = (t - lo) & 1;
            const unsigned char c = ends.codes[static_cast<std::size_t>(t) * ends.cstride +
                                              static_cast<std::size_t>((j - i - lo - p) / 2)];
            if (q.linear) {
                hops.push_back(c);
                if (c == 0) { --i; --j; } else if (c == 1) --i; else --j;
            } else {
                hops.push_back(static_cast<unsigned char>(stt));
                if (stt == 0)      { stt = c & 3; --i; --j; }
                else if (stt == 1) { stt = (c >> 2) & 3; --i; }
                else               { stt = c >> 4; --j; }
            }
        }
        std::reverse(hops.begin(), hops.end());
    }
    return 1;
}

int band_try_impl(BandReq& q, double& score) {
    switch (q.tkind) {
    case 0: return band_run<double>(q, score);
    case 1: return band_run<float>(q, score);
    case 2: return band_run<int16_t>(q, score);
    case 3: return band_run<int32_t>(q, score);
    default: return band_run<int64_t>(q, score);
    }
}
}   // namespace

// (the engine units reach these through g_bitpar_pre_hooks, set below)
static void bitpar_pre_clear_impl() noexcept {
    BitparPre& P = bitpar_pre();
    for (int k = 0; k < P.ne; ++k) P.e[k].a = nullptr;
    P.ne = 0;
}
static void bitpar_precompute_impl(int backend, int cnt, const unsigned char* const* a, const int* m,
                                   const unsigned char* const* b, const int* n, int path) noexcept {
    bitpar_pre_clear_impl();
    if (cnt < 2 || backend < 0 || !bitpar_multi_on()) return;
    const LevelKernels& K = level_kernels(backend);
    const bitpar_multi_fn f = K.bitpar_multi;
    const int lanes = std::min(K.bitpar_multi_lanes, kBitparMultiLanes);
    if (!f || lanes < 2) return;
    BitparPre& P = bitpar_pre();
    BitparMultiStats& st = bitpar_multi_stats();
    const bool count = st.on.load(std::memory_order_relaxed);
    static const std::size_t kZero = 0;
    try {
        int i = 0;
        while (i < cnt && P.ne < kBitparMultiLanes) {
            // a group: consecutive pairs while their blocks fit the lanes (a pair that would
            // fill more than half of them gains nothing here and ends the group)
            BitparMulti& g = P.g;
            int id[kBitparMultiLanes];
            g.np = 0;
            int used = 0, nmax = 0;
            while (i < cnt && P.ne + g.np < kBitparMultiLanes) {
                const int nb = (m[i] + 63) / 64;
                if (m[i] < 1 || n[i] < 1 || 2 * nb > lanes) { if (g.np == 0) ++i; break; }
                if (used + nb > lanes) break;
                g.lane0[g.np] = used; g.m[g.np] = m[i]; g.n[g.np] = n[i]; id[g.np] = i;
                used += nb; nmax = std::max(nmax, n[i]);
                ++g.np; ++i;
            }
            if (g.np < 2) continue;         // one pair alone: its own pass is the same work
            double rmax = -1;
            for (int p = 0; p < g.np; ++p) {
                const int mm = g.m[p], nn = g.n[p], mn = std::min(mm, nn), wcap = std::max(mm, nn);
                int w = std::max(32, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(mn)))));
                if (P.rate >= 0) w = std::max(8, static_cast<int>(std::ceil(P.rate * mn * 0.5625)) + 2);
                g.w[p] = std::min(w, wcap);
                bitpar_prepare(g.sc[p], a[id[p]], mm, b[id[p]], nn, nmax - nn + lanes, false);
            }
            f(g, path ? 1 : 0);
            if (count) {
                st.groups.fetch_add(1, std::memory_order_relaxed);
                st.pairs.fetch_add(g.np, std::memory_order_relaxed);
            }
            for (int p = 0; p < g.np; ++p) {
                const int mm = g.m[p], nn = g.n[p];
                const long long aD = std::abs(static_cast<long long>(nn) - mm);
                rmax = std::max(rmax, static_cast<double>(g.d[p] - aD) / std::min(mm, nn));
                if (!(g.d[p] <= aD + 2LL * g.w[p] || g.w[p] >= std::max(mm, nn))) continue;   // not proved: runs alone
                BitparPreEntry& e = P.e[P.ne];
                e.hops.clear();
                if (path && !bitpar_walk(bitpar_multi_trace(g, p, &kZero), a[id[p]], mm, b[id[p]], nn, e.hops)) continue;
                e.a = a[id[p]]; e.b = b[id[p]]; e.m = mm; e.n = nn; e.w = g.w[p]; e.path = path ? 1 : 0;
                e.d = g.d[p]; e.blocks = g.steps[p];
                ++P.ne;
                if (count) st.proved.fetch_add(1, std::memory_order_relaxed);
            }
            P.rate = rmax;
        }
    } catch (...) { bitpar_pre_clear_impl(); }
}
namespace {
[[maybe_unused]] const bool g_bitpar_pre_registered = [] {
    g_bitpar_pre_hooks.run = &bitpar_precompute_impl;
    g_bitpar_pre_hooks.clear = &bitpar_pre_clear_impl;
    return true;
}();
}   // namespace

void band_pred_reset() noexcept {
    BandPred& p = band_pred();
    for (auto& x : p.fails) x.store(0, std::memory_order_relaxed);
    for (auto& x : p.skip) x.store(0, std::memory_order_relaxed);
    for (auto& x : p.busy) x.store(0, std::memory_order_relaxed);
}
void register_level_score16r(SimdLevel l, score16_fn f) { level_table()[(int)l].score_i16r = f; }
void register_level_bitpar_multi(SimdLevel l, bitpar_multi_fn f, int lanes) {
    LevelKernels& k = level_table()[(int)l];
    k.bitpar_multi = f; k.bitpar_multi_lanes = lanes;
}
void register_level_band(SimdLevel l, band_fn_t<double> d, band_fn_t<float> f, band_fn_t<int16_t> i16,
                         band_fn_t<int32_t> i32, band_fn_t<int64_t> i64, bitpar_pass_fn bitpar) {
    LevelKernels& k = level_table()[(int)l];
    k.band_d = d; k.band_f = f; k.band_i16 = i16; k.band_i32 = i32; k.band_i64 = i64;
    k.bitpar = bitpar;
    k.band_try = &band_try_impl;
}
