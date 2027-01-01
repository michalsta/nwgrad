// ── TracebackMode::Grid: Pointers' result, bit for bit ───────────────────────────
//
// Grid's contract is identity with traceback=Pointers — score (every bit), path, guide,
// aligned strings and hard gradient, ties included — on every backend, both floating
// precisions.  Pairs above hb_cutoff take the grid (a small cutoff here, so the recursion
// and its block borders are exercised at modest lengths); the rest, and every case Grid
// does not implement (tracks, negative opens, linear Local with a negative extend, scalar
// backend), run as Pointers, which this checks too.  Linear gaps since 2026-11-07 (below).  Integer T (every mode, int16 in both regimes) since 2026-11-05.  Random problems mix ties (small-integer
// matrices and gaps), non-representable extends (0.1) and planted homology (long gap
// runs).  NWGRAD_GRID_FUZZ=<n> scales the iteration count.

#include "catch.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "align_params.hpp"
#include "aligner.hpp"
#include "simd_levels.hpp"

namespace {

std::vector<int> grid_backends() {
    std::vector<int> v{kBackendScalar};
    for (SimdLevel l : detect_available_levels()) v.push_back(static_cast<int>(l));
    return v;
}

long grid_iters(long dflt) {
    const char* e = std::getenv("NWGRAD_GRID_FUZZ");
    return e ? std::atol(e) : dflt;
}

// SimdLevel::Avx512 exists on x86 builds only (the ARM64 job has no such enumerator).
bool is_avx512(int kern) {
#if !(defined(__aarch64__) || defined(_M_ARM64))
    return kern == static_cast<int>(SimdLevel::Avx512);
#else
    (void)kern;
    return false;
#endif
}

bool same_bits(double x, double y) {
    if (x == 0.0 && y == 0.0) return true;
    return std::memcmp(&x, &y, sizeof x) == 0;
}

const char* kAA = "ACDEFGHIKLMNPQRSTVWY";

// base_cells > 0: Grid's base-block size and fill (Aligner::set_grid_base; min_seg 1 = the
// striped block at any width, -1 = the scalar block); striped counts the striped blocks run.
template <GapModel GM, AlignMode AM, class T>
void check_grid(const std::string& a, const std::string& b, const AlignParams& p, int kern,
                int cutoff, long& n_grid, long long base_cells = 0, int min_seg = 2,
                long* striped = nullptr) {
    auto run = [&](TracebackMode tb, Aligner<GM, AM, AlignBand::Full, T>& al) {
        al.alloc_buf();
        al.set_kernel(kern);
        al.set_traceback(tb);
        al.set_hb_cutoff(cutoff);
        if (base_cells > 0) al.set_grid_base(base_cells, min_seg);
        al.set_problem(a, b, p);
        al.compute_viterbi();
    };
    Aligner<GM, AM, AlignBand::Full, T> ref, got;
    run(TracebackMode::Pointers, ref);
    run(TracebackMode::Grid, got);
    REQUIRE(same_bits(got.score(), ref.score()));
    REQUIRE(got.alignment() == ref.alignment());
    REQUIRE(got.guide_j_from_viterbi() == ref.guide_j_from_viterbi());
    REQUIRE(got.aligned() == ref.aligned());
    AlignParams gr = p * 0.0, gg = p * 0.0;
    ref.hard_grad(gr);
    got.hard_grad(gg);
    REQUIRE(gg.gap_open_a == gr.gap_open_a);
    REQUIRE(gg.gap_extend_a == gr.gap_extend_a);
    REQUIRE(gg.gap_open_b == gr.gap_open_b);
    REQUIRE(gg.gap_extend_b == gr.gap_extend_b);
    for (std::size_t k = 0; k < 400; ++k) REQUIRE(gg.matrix.data()[k] == gr.matrix.data()[k]);
    if (got.ran_grid()) ++n_grid;
    if (striped) *striped += got.grid_striped_blocks();
}

AlignParams random_params(std::mt19937& rng, int scheme) {
    std::array<double, 400> src{};
    std::uniform_int_distribution<int> sc(-4, 6);
    std::uniform_real_distribution<double> sr(-4, 6);
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            src[i * 20 + j] = scheme == 2 ? sr(rng) : (scheme == 0 ? (i == j ? 2.0 : -1.0) : sc(rng));
    AlignParams p(SubstMatrix(src.data()));
    if (scheme == 2) { p.gap_open_a = 3.1; p.gap_extend_a = 0.1; p.gap_open_b = 2.7; p.gap_extend_b = 0.3; }
    else if (scheme == 1) { p.gap_open_a = 0; p.gap_extend_a = 1; p.gap_open_b = 2; p.gap_extend_b = 0; }
    else { p.gap_open_a = 3; p.gap_extend_a = 1; p.gap_open_b = 2; p.gap_extend_b = 1; }
    return p;
}

std::pair<std::string, std::string> random_pair(std::mt19937& rng, int maxlen) {
    std::uniform_int_distribution<int> L(0, maxlen), aa(0, 19), coin(0, 99);
    std::string A, B;
    const int ma = L(rng);
    for (int i = 0; i < ma; ++i) A += kAA[aa(rng)];
    if (coin(rng) < 70) {   // planted homology: substitutions and indels
        for (char c : A) {
            const int r = coin(rng);
            if (r < 5) continue;
            if (r < 10) B += kAA[aa(rng)];
            B += coin(rng) < 30 ? kAA[aa(rng)] : c;
        }
    } else {
        const int nb = L(rng);
        for (int i = 0; i < nb; ++i) B += kAA[aa(rng)];
    }
    return {A, B};
}

}  // namespace

TEST_CASE("Grid traceback is bit-identical to Pointers (affine Global)", "[grid][traceback]") {
    std::mt19937 rng(20261026);
    const long iters = grid_iters(60);
    long n_grid = 0;
    std::uniform_int_distribution<int> cut(1, 40);
    for (long t = 0; t < iters; ++t) {
        const AlignParams p = random_params(rng, static_cast<int>(t % 3));
        auto [A, B] = random_pair(rng, t % 10 == 0 ? 1200 : 400);
        const int cutoff = cut(rng);
        for (int kern : grid_backends()) {
            check_grid<GapModel::Affine, AlignMode::Global, double>(A, B, p, kern, cutoff, n_grid);
            check_grid<GapModel::Affine, AlignMode::Global, float>(A, B, p, kern, cutoff, n_grid);
        }
    }
    REQUIRE(n_grid > 0);
}

TEST_CASE("Grid traceback is bit-identical to Pointers (affine Glocal)", "[grid][traceback]") {
    // Row 0 a start at every column, the end at row m's first best column (from the top
    // level's last row, or the base block when the problem is one); the walk stops on row 0.
    std::mt19937 rng(20261104);
    const long iters = grid_iters(60);
    long n_grid = 0;
    std::uniform_int_distribution<int> cut(1, 40);
    for (long t = 0; t < iters; ++t) {
        const AlignParams p = random_params(rng, static_cast<int>(t % 3));
        auto [A, B] = random_pair(rng, t % 10 == 0 ? 1200 : 400);
        if (t % 7 == 3) B = B.substr(0, B.size() / 8);   // short B: the end column near 0
        const int cutoff = cut(rng);
        for (int kern : grid_backends()) {
            check_grid<GapModel::Affine, AlignMode::Glocal, double>(A, B, p, kern, cutoff, n_grid);
            check_grid<GapModel::Affine, AlignMode::Glocal, float>(A, B, p, kern, cutoff, n_grid);
        }
    }
    REQUIRE(n_grid > 0);
}

TEST_CASE("Grid traceback is bit-identical to Pointers (affine Local)", "[grid][traceback]") {
    // The end cell from the exact forward scan, M clamped at 0 in the grid kernel and the
    // base fill, the walk stopped at a start (code 3); unrelated pairs often score <= 0
    // (the empty alignment) or end near a border.
    std::mt19937 rng(20261105);
    const long iters = grid_iters(60);
    long n_grid = 0;
    std::uniform_int_distribution<int> cut(1, 40);
    for (long t = 0; t < iters; ++t) {
        const AlignParams p = random_params(rng, static_cast<int>(t % 3));
        auto [A, B] = random_pair(rng, t % 10 == 0 ? 1200 : 400);
        if (t % 5 == 2) {   // homology in the middle of unrelated flanks
            std::uniform_int_distribution<int> aa(0, 19), L(0, 150);
            std::string f1, f2, f3, f4;
            for (int k = L(rng); k > 0; --k) f1 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f2 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f3 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f4 += kAA[aa(rng)];
            A = f1 + A + f2; B = f3 + B + f4;
        }
        const int cutoff = cut(rng);
        for (int kern : grid_backends()) {
            check_grid<GapModel::Affine, AlignMode::Local, double>(A, B, p, kern, cutoff, n_grid);
            check_grid<GapModel::Affine, AlignMode::Local, float>(A, B, p, kern, cutoff, n_grid);
        }
    }
    REQUIRE(n_grid > 0);
}

// Integral parameters (the integer types take no other); scheme 3: BLOSUM-like range with
// large opens, which puts int16 past the quarter rule (the saturating regime) at ~L300.
AlignParams random_int_params(std::mt19937& rng, int scheme) {
    std::array<double, 400> src{};
    std::uniform_int_distribution<int> sc(-4, 6), sb(-4, 11);
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < 20; ++j)
            src[i * 20 + j] = scheme == 0 ? (i == j ? 2.0 : -1.0) : (scheme == 3 ? sb(rng) : sc(rng));
    AlignParams p(SubstMatrix(src.data()));
    if (scheme == 1)      { p.gap_open_a = 0; p.gap_extend_a = 1; p.gap_open_b = 2; p.gap_extend_b = 0; }
    else if (scheme == 3) { p.gap_open_a = 11; p.gap_extend_a = 1; p.gap_open_b = 10; p.gap_extend_b = 2; }
    else                  { p.gap_open_a = 3; p.gap_extend_a = 1; p.gap_open_b = 2; p.gap_extend_b = 1; }
    return p;
}

// Integer T (2026-11-05): the fused prefix-max forward (int16 / int32 from 4 lanes), the exact
// lazy-F below 4 lanes (int64 at 128 bits), int16 in both regimes; every mode.
template <AlignMode AM>
void grid_int_round(std::uint32_t seed, long iters) {
    std::mt19937 rng(seed);
    long ng[3] = {0, 0, 0};   // int32, int64, int16
    std::uniform_int_distribution<int> cut(1, 40);
    for (long t = 0; t < iters; ++t) {
        auto [A, B] = random_pair(rng, t % 10 == 0 ? 1000 : 400);
        const int cutoff = cut(rng);
        const int scheme = static_cast<int>(t % 4);
        const AlignParams p = random_int_params(rng, scheme == 2 ? 0 : scheme);
        for (int kern : grid_backends()) {
            check_grid<GapModel::Affine, AM, int32_t>(A, B, p, kern, cutoff, ng[0]);
            check_grid<GapModel::Affine, AM, int64_t>(A, B, p, kern, cutoff, ng[1]);
            if (A.size() + B.size() < 1400 || scheme == 0)   // within int16's bound
                check_grid<GapModel::Affine, AM, int16_t>(A, B, p, kern, cutoff, ng[2]);
        }
    }
    for (long c : ng) REQUIRE(c > 0);   // each type took the grid on some pair
}

TEST_CASE("Grid traceback is bit-identical to Pointers (integer T, every mode)", "[grid][traceback]") {
    grid_int_round<AlignMode::Global>(20261107, grid_iters(30));
    grid_int_round<AlignMode::Local>(20261108, grid_iters(30));
    grid_int_round<AlignMode::Glocal>(20261109, grid_iters(20));
}

TEST_CASE("Grid traceback runs as Pointers where it is not implemented", "[grid][traceback]") {
    IntNarrowOff narrow_off;   // checks the type's own kernel routing (narrowing tested in test_integer)
    std::mt19937 rng(7);
    long n_grid = 0;
    for (int t = 0; t < 12; ++t) {
        AlignParams p = random_params(rng, t % 3);
        auto [A, B] = random_pair(rng, 300);
        for (int kern : grid_backends()) {
            AlignParams r = p;   // linear Local with a gaining gap: degenerate, not gridded
            r.gap_extend_a = -0.5;
            check_grid<GapModel::Linear, AlignMode::Local, double>(A, B, r, kern, 8, n_grid);
            AlignParams ri = random_int_params(rng, 0);
            ri.gap_extend_b = -1;
            check_grid<GapModel::Linear, AlignMode::Local, int32_t>(A, B, ri, kern, 8, n_grid);
            AlignParams q = p;   // a negative open: the D/X form does not apply
            q.gap_open_a = -0.5;
            check_grid<GapModel::Affine, AlignMode::Global, double>(A, B, q, kern, 8, n_grid);
        }
    }
    REQUIRE(n_grid == 0);
}

TEST_CASE("auto takes Grid for Glocal, and for Local above the pointer budget", "[grid][traceback]") {
    IntNarrowOff narrow_off;   // checks the type's own kernel routing (narrowing tested in test_integer)
    // kDefaultTb (2026-11-05): Glocal past hb_cutoff (512 rows) runs Grid on every simd level (the
    // scalar backend falls back, pmax / Pointers); Local runs Pointers within
    // kAutoPointerCells and Grid above it.  Every run is Pointers' result.
    std::mt19937 rng(20261106);
    const AlignParams p = random_params(rng, 0);
    auto run = [&](auto& al, TracebackMode tb, int kern, const std::string& a, const std::string& b) {
        al.alloc_buf();
        al.set_kernel(kern);
        al.set_traceback(tb);
        al.set_problem(a, b, p);
        al.compute_viterbi();
    };
    std::uniform_int_distribution<int> aa(0, 19);
    std::string A, B;
    for (int i = 0; i < 800; ++i) A += kAA[aa(rng)];
    for (int i = 0; i < 1200; ++i) B += kAA[aa(rng)];
    for (int kern : grid_backends()) {
        Aligner<GapModel::Affine, AlignMode::Glocal, AlignBand::Full, float> gf, rf;
        Aligner<GapModel::Affine, AlignMode::Glocal, AlignBand::Full, double> gd, rd;
        run(gf, TracebackMode::Default, kern, A, B); run(rf, TracebackMode::Pointers, kern, A, B);
        run(gd, TracebackMode::Default, kern, A, B); run(rd, TracebackMode::Pointers, kern, A, B);
        REQUIRE(gf.ran_grid() == (kern != kBackendScalar));
        REQUIRE(gd.ran_grid() == (kern != kBackendScalar));
        REQUIRE(same_bits(gd.score(), rd.score()));
        REQUIRE(gd.alignment() == rd.alignment());
        if (kern != kBackendScalar) {   // the scalar fallback is pmax at float32
            REQUIRE(same_bits(gf.score(), rf.score()));
            REQUIRE(gf.alignment() == rf.alignment());
        }
        // Local within the budget: the one-pass Grid (every gap parameter >= 0), Pointers' result;
        // float32 on AVX-512 only from 2048 rows (kLocalGridMinRows512), so 800 rows: Pointers
        Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, float> lf, lfp;
        run(lf, TracebackMode::Default, kern, A, B); run(lfp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(lf.ran_grid() == (kern != kBackendScalar && !is_avx512(kern)));
        REQUIRE(same_bits(lf.score(), lfp.score()));
        REQUIRE(lf.alignment() == lfp.alignment());
        Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, double> ld;
        run(ld, TracebackMode::Default, kern, A, B);
        REQUIRE(ld.ran_grid() == (kern != kBackendScalar));
    }
    // above 2^25 cells, on the best level only (a 5900 x 5900 Pointers reference)
    const auto levels = detect_available_levels();
    if (levels.empty()) return;
    const int kern = static_cast<int>(levels.back());
    std::string LA, LB;
    for (int i = 0; i < 5900; ++i) LA += kAA[aa(rng)];
    for (char c : LA) LB += aa(rng) < 6 ? kAA[aa(rng)] : c;
    Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, float> lg, lp;
    run(lg, TracebackMode::Default, kern, LA, LB);
    run(lp, TracebackMode::Pointers, kern, LA, LB);
    REQUIRE(lg.ran_grid());
    REQUIRE(same_bits(lg.score(), lp.score()));
    REQUIRE(lg.alignment() == lp.alignment());
}

TEST_CASE("auto takes Grid for integer T where it splits", "[grid][traceback]") {
    IntNarrowOff narrow_off;   // checks the type's own kernel routing (narrowing tested in test_integer)
    // run_tb_ (2026-11-05): integer `auto` is hirschberg_pmax; a pair that splits (past
    // hb_cutoff = 512 rows; Global int32 and Glocal have no pointer budget, Global int64 has
    // 2^25) runs Grid on a simd level, Pointers within the budget; int16 Global / Glocal too
    // (AVX-512 Global from 2500 rows, Glocal from 600); Local takes Grid past hb_cutoff at every
    // size (int16 from a floor per level).
    std::mt19937 rng(20261110);
    const AlignParams p = random_int_params(rng, 0);
    auto run = [&](auto& al, TracebackMode tb, int kern, const std::string& a, const std::string& b) {
        al.alloc_buf();
        al.set_kernel(kern);
        al.set_traceback(tb);
        al.set_problem(a, b, p);
        al.compute_viterbi();
    };
    std::uniform_int_distribution<int> aa(0, 19);
    std::string A, B;
    for (int i = 0; i < 800; ++i) A += kAA[aa(rng)];
    for (char c : A) B += aa(rng) < 5 ? kAA[aa(rng)] : c;
    for (int kern : grid_backends()) {
        const bool simd = kern != kBackendScalar;
        Aligner<GapModel::Affine, AlignMode::Global, AlignBand::Full, int32_t> g, gp;
        run(g, TracebackMode::Default, kern, A, B); run(gp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(g.ran_grid() == simd);
        REQUIRE(g.score() == gp.score());
        if (simd) REQUIRE(g.alignment() == gp.alignment());
        Aligner<GapModel::Affine, AlignMode::Glocal, AlignBand::Full, int32_t> c, cp;
        run(c, TracebackMode::Default, kern, A, B); run(cp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(c.ran_grid() == simd);
        if (simd) REQUIRE(c.alignment() == cp.alignment());
        // int16 Global / Glocal (2026-11-10): Grid past hb_cutoff, except AVX-512: Glocal keeps
        // hirschberg_pmax below 600 rows, and Global runs Pointers below 1300 rows (2026-12-26;
        // until then pmax below 2500) and Grid from there.  (AVX2 Global kept pmax below 1000
        // rows until 2026-12-26.)  These pairs have 800, so Glocal takes Grid on every simd
        // level and Global on all but AVX-512 -- where it is Pointers: the same alignment.
        const bool c16grid = simd;
        const bool g16grid = simd && !is_avx512(kern);
        Aligner<GapModel::Affine, AlignMode::Global, AlignBand::Full, int16_t> g16, g16p;
        {
            // The adaptive band off for this run: it takes a Pointers-class Global pair of this
            // length and leaves its path as Grid does (ran_grid() true), which would hide the
            // AVX-512 rule (CI's AVX-512 runner, 2026-12-26).
            struct BandOff {
                int64_t was = band_gates()[0].exchange(0, std::memory_order_relaxed);
                ~BandOff() { band_gates()[0].store(was, std::memory_order_relaxed); }
            } band_off;
            run(g16, TracebackMode::Default, kern, A, B);
        }
        run(g16p, TracebackMode::Pointers, kern, A, B);
        REQUIRE(g16.ran_grid() == g16grid);
        REQUIRE(g16.score() == g16p.score());
        if (simd) REQUIRE(g16.alignment() == g16p.alignment());
        Aligner<GapModel::Affine, AlignMode::Glocal, AlignBand::Full, int16_t> c16, c16p;
        run(c16, TracebackMode::Default, kern, A, B); run(c16p, TracebackMode::Pointers, kern, A, B);
        REQUIRE(c16.ran_grid() == c16grid);
        if (c16grid) REQUIRE(c16.alignment() == c16p.alignment());
        Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, int32_t> l, lp;
        run(l, TracebackMode::Default, kern, A, B); run(lp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(l.ran_grid() == simd);   // Local: the one-pass Grid inside the budget too
        if (simd) REQUIRE(l.alignment() == lp.alignment());
        Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, int16_t> l16;
        run(l16, TracebackMode::Default, kern, A, B);
        // int16 Local: Grid from a floor per level (local_grid_min_rows): NEON and AVX2 600,
        // sse 1000, AVX-512 never; 800 rows here, 1100 below
#if defined(__aarch64__) || defined(_M_ARM64)
        const bool g800 = simd, g1100 = simd;
#else
        const bool g800 = simd && kern == static_cast<int>(SimdLevel::Avx2),
                   g1100 = simd && kern != static_cast<int>(SimdLevel::Avx512);
#endif
        REQUIRE(l16.ran_grid() == g800);
        {   // ... and from it, Grid: Pointers' result
            const std::string A2 = A + A.substr(0, 300), B2 = B + B.substr(0, 300);
            Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, int16_t> m16, m16p;
            run(m16, TracebackMode::Default, kern, A2, B2); run(m16p, TracebackMode::Pointers, kern, A2, B2);
            REQUIRE(m16.ran_grid() == g1100);
            REQUIRE(m16.score() == m16p.score());
            REQUIRE(m16.alignment() == m16p.alignment());
        }
        Aligner<GapModel::Affine, AlignMode::Global, AlignBand::Full, int64_t> g64;
        run(g64, TracebackMode::Default, kern, A, B);
        REQUIRE_FALSE(g64.ran_grid());
    }
}

// ── Linear gaps (2026-11-07): Grid over H (viterbi_linear_grid), bit-identical to the linear
// Pointers fill (striped or scalar) -- score bits, path, ties, guide, aligned strings,
// gradient -- in every mode, every scalar type, every backend (the scalar one runs as
// Pointers).  Floating: ties (small-integer matrices), 0.1 / 0.3 extends, a zero extend,
// negative extends (Global / Glocal; Local with one is not gridded, above); integer: int16
// in both regimes, int32, int64 (the fused prefix-max forward from 4 lanes, lazy-F below).
// Block edge cases: cutoff 1, one-column and narrow B, short A, the whole problem one base
// block (Local's end from the base block's scan, Glocal's from its last row).
namespace {

AlignParams random_linear_params(std::mt19937& rng, int scheme, bool allow_negative) {
    AlignParams p = random_params(rng, scheme % 3);
    if (scheme == 3) { p.gap_extend_a = 0.0; p.gap_extend_b = 0.7; }
    if (scheme == 4 && allow_negative) { p.gap_extend_a = -0.25; p.gap_extend_b = 0.5; }
    if (scheme == 5 && allow_negative) { p.gap_extend_a = 1.5; p.gap_extend_b = -0.1; }
    return p;
}

std::pair<std::string, std::string> linear_edge_pair(std::mt19937& rng, long t, int maxlen) {
    auto [A, B] = random_pair(rng, t % 10 == 0 ? 3 * maxlen : maxlen);
    std::uniform_int_distribution<int> aa(0, 19), L(0, 150);
    switch (t % 9) {
        case 1: B = B.substr(0, std::min<std::size_t>(B.size(), 1)); break;   // one column
        case 2: B = B.substr(0, B.size() / 9); break;                          // narrow B
        case 3: A = A.substr(0, A.size() / 7); break;                          // short A
        case 4: {                                                               // homology inside flanks
            std::string f1, f2, f3, f4;
            for (int k = L(rng); k > 0; --k) f1 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f2 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f3 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f4 += kAA[aa(rng)];
            A = f1 + A + f2; B = f3 + B + f4;
            break;
        }
        default: break;
    }
    return {A, B};
}

template <AlignMode AM>
void grid_linear_float_round(std::uint32_t seed, long iters) {
    std::mt19937 rng(seed);
    long ng = 0;
    std::uniform_int_distribution<int> cut(1, 60);
    for (long t = 0; t < iters; ++t) {
        const AlignParams p = random_linear_params(rng, static_cast<int>(t % 6), AM != AlignMode::Local);
        auto [A, B] = linear_edge_pair(rng, t, 400);
        const int cutoff = t % 4 == 0 ? 1 : cut(rng);
        for (int kern : grid_backends()) {
            check_grid<GapModel::Linear, AM, double>(A, B, p, kern, cutoff, ng);
            check_grid<GapModel::Linear, AM, float>(A, B, p, kern, cutoff, ng);
        }
    }
    REQUIRE(ng > 0);
}

template <AlignMode AM>
void grid_linear_int_round(std::uint32_t seed, long iters) {
    std::mt19937 rng(seed);
    long ng[3] = {0, 0, 0};   // int32, int64, int16
    std::uniform_int_distribution<int> cut(1, 60);
    for (long t = 0; t < iters; ++t) {
        auto [A, B] = linear_edge_pair(rng, t, 350);
        const int cutoff = t % 4 == 0 ? 1 : cut(rng);
        const int scheme = static_cast<int>(t % 5);
        AlignParams p = random_int_params(rng, scheme == 3 ? 3 : (scheme == 4 ? 0 : scheme));
        if (scheme == 4) { p.gap_extend_a = 0; p.gap_extend_b = 3; }
        if (scheme == 2 && AM != AlignMode::Local) { p.gap_extend_a = -1; p.gap_extend_b = 2; }
        for (int kern : grid_backends()) {
            check_grid<GapModel::Linear, AM, int32_t>(A, B, p, kern, cutoff, ng[0]);
            check_grid<GapModel::Linear, AM, int64_t>(A, B, p, kern, cutoff, ng[1]);
            if (A.size() + B.size() < 1400 || scheme == 0)
                check_grid<GapModel::Linear, AM, int16_t>(A, B, p, kern, cutoff, ng[2]);
        }
    }
    for (long c : ng) REQUIRE(c > 0);
}

}  // namespace

TEST_CASE("Grid traceback is bit-identical to Pointers (linear, floating T)", "[grid][traceback][linear]") {
    grid_linear_float_round<AlignMode::Global>(20261111, grid_iters(40));
    grid_linear_float_round<AlignMode::Local>(20261112, grid_iters(40));
    grid_linear_float_round<AlignMode::Glocal>(20261113, grid_iters(40));
}

TEST_CASE("Grid traceback is bit-identical to Pointers (linear, integer T)", "[grid][traceback][linear]") {
    grid_linear_int_round<AlignMode::Global>(20261114, grid_iters(30));
    grid_linear_int_round<AlignMode::Local>(20261115, grid_iters(30));
    grid_linear_int_round<AlignMode::Glocal>(20261116, grid_iters(30));
}

TEST_CASE("Grid traceback, linear: int16 in the saturating regime", "[grid][traceback][linear]") {
    // BLOSUM-like range with large values (scheme 3) at L400-900: past the quarter rule, so
    // the saturating kernels run (the fill and the grid forward alike).
    std::mt19937 rng(20261117);
    long ng = 0;
    for (long t = 0; t < grid_iters(12); ++t) {
        const AlignParams p = random_int_params(rng, 3);
        std::uniform_int_distribution<int> aa(0, 19), L(400, 900);
        std::string A, B;
        for (int k = L(rng); k > 0; --k) A += kAA[aa(rng)];
        for (char c : A) B += aa(rng) < 4 ? kAA[aa(rng)] : c;
        for (int kern : grid_backends()) {
            check_grid<GapModel::Linear, AlignMode::Global, int16_t>(A, B, p, kern, 16, ng);
            check_grid<GapModel::Linear, AlignMode::Local, int16_t>(A, B, p, kern, 16, ng);
            check_grid<GapModel::Linear, AlignMode::Glocal, int16_t>(A, B, p, kern, 16, ng);
        }
    }
    REQUIRE(ng > 0);
}

TEST_CASE("auto takes Grid for linear gaps past hb_cutoff", "[grid][traceback][linear]") {
    // run_tb_ (kLinearGridAuto): linear `auto` (Pointers) runs Grid on a simd level past
    // hb_cutoff (512 rows); the H / Pointers fill below it and on the scalar backend.
    std::mt19937 rng(20261118);
    const AlignParams p = random_int_params(rng, 0);
    auto run = [&](auto& al, TracebackMode tb, int kern, const std::string& a, const std::string& b) {
        al.alloc_buf();
        al.set_kernel(kern);
        al.set_traceback(tb);
        al.set_problem(a, b, p);
        al.compute_viterbi();
    };
    std::uniform_int_distribution<int> aa(0, 19);
    std::string A, B;
    for (int i = 0; i < 800; ++i) A += kAA[aa(rng)];
    for (char c : A) B += aa(rng) < 5 ? kAA[aa(rng)] : c;
    const std::string S = A.substr(0, 300);
    std::string A2, B2;   // 1100 rows: past int16 Local's floor
    for (int i = 0; i < 1100; ++i) A2 += kAA[aa(rng)];
    for (char c : A2) B2 += aa(rng) < 5 ? kAA[aa(rng)] : c;
    for (int kern : grid_backends()) {
        const bool simd = kern != kBackendScalar;
        Aligner<GapModel::Linear, AlignMode::Global, AlignBand::Full, float> g, gp, sh;
        run(g, TracebackMode::Default, kern, A, B); run(gp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(g.ran_grid() == simd);
        REQUIRE(same_bits(g.score(), gp.score()));
        REQUIRE(g.alignment() == gp.alignment());
        run(sh, TracebackMode::Default, kern, S, B);
        REQUIRE_FALSE(sh.ran_grid());
        Aligner<GapModel::Linear, AlignMode::Local, AlignBand::Full, int32_t> l, lp;
        run(l, TracebackMode::Default, kern, A, B); run(lp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(l.ran_grid() == simd);
        REQUIRE(l.score() == lp.score());
        REQUIRE(l.alignment() == lp.alignment());
        // int16: per-level floors (linear_grid_min_rows): x86 below AVX-512 Global from 800 rows,
        // Local from 1000 (AVX2) or 700 (sse2 / sse4); A has 800 rows, A2 1100
        Aligner<GapModel::Linear, AlignMode::Global, AlignBand::Full, int16_t> g16, g16s;
        Aligner<GapModel::Linear, AlignMode::Local, AlignBand::Full, int16_t> l16;
        run(g16, TracebackMode::Default, kern, A, B);
        run(g16s, TracebackMode::Default, kern, A.substr(0, 700), B);
        run(l16, TracebackMode::Default, kern, A, B);
#if defined(__aarch64__) || defined(_M_ARM64)
        REQUIRE_FALSE(g16.ran_grid());
#else
        REQUIRE(g16.ran_grid() == (simd && !is_avx512(kern)));
#endif
        REQUIRE_FALSE(g16s.ran_grid());
        REQUIRE(l16.ran_grid() == (simd && level_is_sse(kern)));
        Aligner<GapModel::Linear, AlignMode::Local, AlignBand::Full, int16_t> l16s;
        run(l16s, TracebackMode::Default, kern, A.substr(0, 600), B);
        REQUIRE_FALSE(l16s.ran_grid());
        Aligner<GapModel::Linear, AlignMode::Local, AlignBand::Full, int16_t> l16b, l16p;
        run(l16b, TracebackMode::Default, kern, A2, B2); run(l16p, TracebackMode::Pointers, kern, A2, B2);
#if defined(__aarch64__) || defined(_M_ARM64)
        REQUIRE_FALSE(l16b.ran_grid());
#else
        REQUIRE(l16b.ran_grid() == (simd && !is_avx512(kern)));
#endif
        REQUIRE(l16b.score() == l16p.score());
        REQUIRE(l16b.alignment() == l16p.alignment());
        Aligner<GapModel::Linear, AlignMode::Glocal, AlignBand::Full, double> c, cp;
        run(c, TracebackMode::Default, kern, A, B); run(cp, TracebackMode::Pointers, kern, A, B);
        REQUIRE(c.ran_grid() == simd);
        REQUIRE(c.alignment() == cp.alignment());
    }
}

// The striped base block (grid_base_striped, 2026-11-07) against Pointers, at its edges:
// base blocks of 1..64 cells (so most blocks are partial, many one row or one column
// tall: the walk cuts each to its entry cell) and the default 4096; B from 1 column to a
// few vectors (one segment, a partial last segment, padding lanes); the end cell in the
// first or last block (Local: homology at either end of unrelated flanks; Glocal: B
// short); the striped block forced at every width (min_seg 1) and the scalar block
// (min_seg -1), which stays the reference.  Every type, every mode.
template <AlignMode AM, class T>
void grid_base_edges(std::uint32_t seed, long iters, bool ints) {
    // Counts this type's own striped blocks: int32 / int64 path narrowing (#44) would run
    // them in the narrowed int16 aligner instead (on NEON, most of these problems).
    IntNarrowOff narrow_off;   // checks the type's own kernel routing (narrowing tested in test_integer)
    std::mt19937 rng(seed);
    long n_grid = 0, striped = 0, scalar_striped = 0;
    const long long cells[] = {1, 2, 7, 16, 64, 300, 4096};
    std::uniform_int_distribution<int> aa(0, 19), coin(0, 99), cut(1, 24);
    for (long t = 0; t < iters; ++t) {
        const AlignParams p = ints ? random_int_params(rng, static_cast<int>(t % 3) == 2 ? 0 : static_cast<int>(t % 3))
                                   : random_params(rng, static_cast<int>(t % 3));
        auto [A, B] = random_pair(rng, 160);
        const int shape = static_cast<int>(t % 6);
        if (shape == 0) B = B.substr(0, std::min<std::size_t>(B.size(), 1 + t % 40));   // narrow: 1..40 columns
        if (shape == 1) A = A.substr(0, std::min<std::size_t>(A.size(), 1 + t % 40));   // short A
        if (shape == 2 || shape == 3) {   // homology at the start (shape 2) or the end (3) of unrelated flanks
            std::uniform_int_distribution<int> L(20, 120);
            std::string f1, f2;
            for (int k = L(rng); k > 0; --k) f1 += kAA[aa(rng)];
            for (int k = L(rng); k > 0; --k) f2 += kAA[aa(rng)];
            if (shape == 2) { A = A + f1; B = B + f2; } else { A = f1 + A; B = f2 + B; }
        }
        if (A.empty() || B.empty()) continue;
        const int cutoff = cut(rng);
        const long long bc = cells[t % 7];
        for (int kern : grid_backends()) {
            check_grid<GapModel::Affine, AM, T>(A, B, p, kern, cutoff, n_grid, bc, 1, &striped);
            check_grid<GapModel::Affine, AM, T>(A, B, p, kern, cutoff, n_grid, bc, -1, &scalar_striped);
        }
    }
    REQUIRE(n_grid > 0);
    REQUIRE(striped > 0);
    REQUIRE(scalar_striped == 0);
}

TEST_CASE("Grid's striped base block is Pointers' at block edges (every type and mode)", "[grid][traceback]") {
    const long it = grid_iters(30);
    grid_base_edges<AlignMode::Global, double>(1, it, false);
    grid_base_edges<AlignMode::Global, float>(2, it, false);
    grid_base_edges<AlignMode::Local, double>(3, it, false);
    grid_base_edges<AlignMode::Local, float>(4, it, false);
    grid_base_edges<AlignMode::Glocal, double>(5, it, false);
    grid_base_edges<AlignMode::Glocal, float>(6, it, false);
    grid_base_edges<AlignMode::Global, int32_t>(7, it, true);
    grid_base_edges<AlignMode::Global, int64_t>(8, it, true);
    grid_base_edges<AlignMode::Global, int16_t>(9, it, true);
    grid_base_edges<AlignMode::Local, int32_t>(10, it, true);
    grid_base_edges<AlignMode::Local, int64_t>(11, it, true);
    grid_base_edges<AlignMode::Local, int16_t>(12, it, true);
    grid_base_edges<AlignMode::Glocal, int32_t>(13, it, true);
    grid_base_edges<AlignMode::Glocal, int64_t>(14, it, true);
    grid_base_edges<AlignMode::Glocal, int16_t>(15, it, true);
}

TEST_CASE("Grid's striped base block, int16 in the saturating regime", "[grid][traceback]") {
    // scheme 3 (large opens, BLOSUM-like range) past the quarter rule from ~L300
    std::mt19937 rng(20261107);
    long n_grid = 0, striped = 0;
    for (long t = 0; t < grid_iters(10); ++t) {
        const AlignParams p = random_int_params(rng, 3);
        auto [A, B] = random_pair(rng, 650);
        if (A.size() < 300) continue;
        for (int kern : grid_backends()) {
            check_grid<GapModel::Affine, AlignMode::Global, int16_t>(A, B, p, kern, 16, n_grid, 64, 1, &striped);
            check_grid<GapModel::Affine, AlignMode::Local, int16_t>(A, B, p, kern, 16, n_grid, 64, 1, &striped);
            check_grid<GapModel::Affine, AlignMode::Glocal, int16_t>(A, B, p, kern, 16, n_grid, 64, 1, &striped);
        }
    }
    REQUIRE(striped > 0);
}

TEST_CASE("The proving int16 Grid: Local affine paths past int16's a-priori bound", "[grid][traceback][prove]") {
    // An int32 / int64 Local affine problem that int16's bound refuses runs its Grid in
    // saturating int16 lanes on lane-relative ramps and proves the result from the best
    // cell (Aligner::narrow_viterbi_); a failed proof runs the wide fill.  Either way the
    // result is Pointers'.  The scale sweeps the scores across int16's top, so proofs
    // both hold and fail; the counters say that both happened where the tier exists.
    std::mt19937 rng(20270101);
    std::uniform_int_distribution<int> pick(0, 5);
    const int scales[6] = {9, 14, 22, 30, 45, 70};
    grid_prove_stats().runs.store(0); grid_prove_stats().overflows.store(0);
    grid_prove_pred().clear();
    long n_grid = 0, n_simd = 0;
    for (long t = 0; t < grid_iters(24); ++t) {
        const int f = scales[pick(rng)];
        std::array<double, 400> src{};
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j) src[i * 20 + j] = (i == j ? 2.0 : -1.0) * f;
        AlignParams p(SubstMatrix(src.data()));
        p.gap_open_a = 3 * f; p.gap_extend_a = (t % 3 == 0) ? 0 : f; p.gap_open_b = 2 * f; p.gap_extend_b = f;
        auto [A, B] = random_pair(rng, 700);
        if (A.size() < 350 || B.size() < 350) continue;
        if (t % 4 == 1) { A = "WWWWW" + A + A.substr(0, 200); B = B + "YYYY" + B.substr(0, 150); }   // repeats: ties
        if (t % 5 == 2) B = A;   // a self-pair: 2 f a residue, past int16's top from f = 30 or so
        for (int kern : grid_backends()) {
            if (kern != kBackendScalar && !is_avx512(kern)) ++n_simd;
            check_grid<GapModel::Affine, AlignMode::Local, int32_t>(A, B, p, kern, 16, n_grid);
            check_grid<GapModel::Affine, AlignMode::Local, int64_t>(A, B, p, kern, 16, n_grid);
            check_grid<GapModel::Affine, AlignMode::Local, int32_t>(A, B, p, kern, 16, n_grid, 64, 1);
        }
    }
#if !(defined(__aarch64__) || defined(_M_ARM64))
    if (n_simd > 0) {
        REQUIRE(grid_prove_stats().runs.load() > 0);
        REQUIRE(grid_prove_stats().overflows.load() > 0);
        REQUIRE(grid_prove_stats().overflows.load() < grid_prove_stats().runs.load());
    }
#endif
}

TEST_CASE("The proving int16 Grid, linear gaps", "[grid][traceback][prove][linear]") {
    // The same for linear gaps (grid_linear_fwd_int's lane-relative ramp; no opens, H >= 0).
    std::mt19937 rng(20270102);
    std::uniform_int_distribution<int> pick(0, 5);
    const int scales[6] = {9, 14, 22, 30, 45, 70};
    grid_prove_stats().runs.store(0); grid_prove_stats().overflows.store(0);
    grid_prove_pred().clear();
    long n_grid = 0, n_simd = 0;
    for (long t = 0; t < grid_iters(24); ++t) {
        const int f = scales[pick(rng)];
        std::array<double, 400> src{};
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j) src[i * 20 + j] = (i == j ? 2.0 : -1.0) * f;
        AlignParams p(SubstMatrix(src.data()));
        p.gap_open_a = 0; p.gap_extend_a = (t % 3 == 0) ? 0 : 2 * f; p.gap_open_b = 0; p.gap_extend_b = f;
        auto [A, B] = random_pair(rng, 700);
        if (A.size() < 350 || B.size() < 350) continue;
        if (t % 4 == 1) { A = "WWWWW" + A + A.substr(0, 200); B = B + "YYYY" + B.substr(0, 150); }
        if (t % 5 == 2) B = A;
        for (int kern : grid_backends()) {
            if (kern != kBackendScalar && !is_avx512(kern)) ++n_simd;
            check_grid<GapModel::Linear, AlignMode::Local, int32_t>(A, B, p, kern, 16, n_grid);
            check_grid<GapModel::Linear, AlignMode::Local, int64_t>(A, B, p, kern, 16, n_grid);
        }
    }
#if !(defined(__aarch64__) || defined(_M_ARM64))
    if (n_simd > 0) {
        REQUIRE(grid_prove_stats().runs.load() > 0);
        REQUIRE(grid_prove_stats().overflows.load() > 0);
        REQUIRE(grid_prove_stats().overflows.load() < grid_prove_stats().runs.load());
    }
#endif
}

TEST_CASE("The proving int16 Grid, Global and Glocal", "[grid][traceback][prove]") {
    // Global / Glocal: the bottom clamps, and the proof is the score's height above
    // lowest() + G (Aligner::grid_prove_ok_).  Unrelated pairs with harsh mismatches score
    // far below zero and fail it; related ones pass.  Affine and linear gaps.
    std::mt19937 rng(20270103);
    std::uniform_int_distribution<int> pick(0, 4), coin(0, 99), aa(0, 19);
    const int scales[5] = {3, 6, 9, 14, 20};
    grid_prove_stats().runs.store(0); grid_prove_stats().overflows.store(0);
    grid_prove_pred().clear();
    long n_grid = 0, n_simd = 0;
    for (long t = 0; t < grid_iters(30); ++t) {
        const int f = scales[pick(rng)];
        const double mis = (t % 3 == 1) ? -9.0 : -1.0;   // harsh mismatches: unrelated pairs sink
        std::array<double, 400> src{};
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j) src[i * 20 + j] = (i == j ? 2.0 : mis) * f;
        AlignParams p(SubstMatrix(src.data()));
        p.gap_open_a = 3 * f; p.gap_extend_a = (t % 4 == 0) ? 0 : f; p.gap_open_b = 2 * f; p.gap_extend_b = f;
        AlignParams pl = p;
        pl.gap_open_a = 0; pl.gap_open_b = 0; pl.gap_extend_a = f; pl.gap_extend_b = 2 * f;
        auto [A, B] = random_pair(rng, 700);
        if (A.size() < 350 || B.size() < 350) continue;
        if (t % 5 == 3) { B.clear(); for (std::size_t i = 0; i < A.size(); ++i) B += kAA[aa(rng)]; }   // unrelated
        if (t % 6 == 2) A = A + A.substr(0, 180);                                                       // a long end gap
        // A path that truly sinks below lowest(): unrelated sequences, a match worth 1, a
        // mismatch that is never taken and extends of 40 and 45, so the optimum is all gaps,
        // about -(40 + 45) * 500 = -42500, while the borders (45 * 501, 40 * 501) and G (500)
        // fit the type.  The problem is eligible, every int16 value along that path is
        // clamped, and only the proof sends it to the wide fill: a build that accepts every
        // proof returns a clamped score here.
        if (t % 6 == 4) {
            std::array<double, 400> deep{};
            for (int i = 0; i < 20; ++i)
                for (int j = 0; j < 20; ++j) deep[i * 20 + j] = i == j ? 1.0 : -200.0;
            AlignParams pd(SubstMatrix(deep.data()));
            pd.gap_open_a = 3; pd.gap_extend_a = 40; pd.gap_open_b = 2; pd.gap_extend_b = 45;
            AlignParams pdl = pd;
            pdl.gap_open_a = 0; pdl.gap_open_b = 0;
            std::string DA, DB;
            for (int i = 0; i < 500; ++i) { DA += kAA[i % 10]; DB += kAA[10 + (i * 7) % 10]; }   // no letter in common
            for (int kern : grid_backends()) {
                check_grid<GapModel::Affine, AlignMode::Global, int32_t>(DA, DB, pd, kern, 16, n_grid);
                check_grid<GapModel::Affine, AlignMode::Glocal, int32_t>(DA, DB, pd, kern, 16, n_grid);
                check_grid<GapModel::Linear, AlignMode::Global, int32_t>(DA, DB, pdl, kern, 16, n_grid);
                check_grid<GapModel::Linear, AlignMode::Glocal, int32_t>(DA, DB, pdl, kern, 16, n_grid);
            }
        }
        for (int kern : grid_backends()) {
            if (kern != kBackendScalar && !is_avx512(kern)) ++n_simd;
            check_grid<GapModel::Affine, AlignMode::Global, int32_t>(A, B, p, kern, 16, n_grid);
            check_grid<GapModel::Affine, AlignMode::Glocal, int32_t>(A, B, p, kern, 16, n_grid);
            check_grid<GapModel::Affine, AlignMode::Glocal, int64_t>(A, B, p, kern, 16, n_grid);
            check_grid<GapModel::Linear, AlignMode::Global, int32_t>(A, B, pl, kern, 16, n_grid);
            check_grid<GapModel::Linear, AlignMode::Glocal, int32_t>(A, B, pl, kern, 16, n_grid);
        }
    }
#if !(defined(__aarch64__) || defined(_M_ARM64))
    if (n_simd > 0) {
        REQUIRE(grid_prove_stats().runs.load() > 0);
        REQUIRE(grid_prove_stats().overflows.load() > 0);
        REQUIRE(grid_prove_stats().overflows.load() < grid_prove_stats().runs.load());
    }
#endif
}

TEST_CASE("floating auto takes Grid below hb_cutoff from the level's floor", "[grid][traceback]") {
    // grid_float_min_rows (simd_levels.hpp): under the default cutoff an affine float pair of at
    // least that many rows and columns runs Grid; below it, with a non-default cutoff, or where
    // the level has no floor, Pointers as before.  Every run is Pointers' result.
    std::mt19937 rng(20261225);
    const AlignParams p = random_params(rng, 0);
    std::uniform_int_distribution<int> aa(0, 19);
    auto seq = [&](int n) { std::string s; for (int i = 0; i < n; ++i) s += kAA[aa(rng)]; return s; };
    auto check = [&]<class AL>(int kern, const std::string& a, const std::string& b, int cutoff, bool expect) {
        AL g, r;
        for (auto* al : {&g, &r}) {
            al->alloc_buf();
            al->set_kernel(kern);
            al->set_traceback(al == &g ? TracebackMode::Default : TracebackMode::Pointers);
            if (cutoff) al->set_hb_cutoff(cutoff);
            al->set_problem(a, b, p);
            al->compute_viterbi();
        }
        // (with float narrowing on, these integral parameters hand the fill to an integer
        // aligner, whose own `auto` decides: the routing is then not this type's to assert)
        if (!nw_float_narrow_on()) REQUIRE(g.ran_grid() == expect);
        REQUIRE(same_bits(g.score(), r.score()));
        REQUIRE(g.alignment() == r.alignment());
        REQUIRE(g.aligned() == r.aligned());
        REQUIRE(g.guide_j_from_viterbi() == r.guide_j_from_viterbi());
    };
    const std::string A = seq(300), B = seq(340), S = seq(90), N = seq(120);
    for (int kern : grid_backends()) {
        if (kern == kBackendScalar) continue;
        const int ff = grid_float_min_rows<float>(kern), fd = grid_float_min_rows<double>(kern);
        using GF = Aligner<GapModel::Affine, AlignMode::Global, AlignBand::Full, float>;
        using GD = Aligner<GapModel::Affine, AlignMode::Global, AlignBand::Full, double>;
        using LD = Aligner<GapModel::Affine, AlignMode::Local, AlignBand::Full, double>;
        using CD = Aligner<GapModel::Affine, AlignMode::Glocal, AlignBand::Full, double>;
        check.template operator()<GF>(kern, A, B, 0, ff > 0 && ff <= 300);
        check.template operator()<GD>(kern, A, B, 0, fd > 0 && fd <= 300);
        check.template operator()<LD>(kern, A, B, 0, fd > 0 && fd <= 300);
        check.template operator()<CD>(kern, A, B, 0, fd > 0 && fd <= 300);
        check.template operator()<GD>(kern, S, B, 0, false);     // too few rows
        check.template operator()<GD>(kern, A, N, 0, false);     // too few columns
        check.template operator()<GD>(kern, A, B, 400, false);   // a chosen cutoff decides alone
        check.template operator()<GD>(kern, A, B, 100, true);    // (and admits Grid past it, as always)
        // linear gaps: double from its own floors, float32 Local only
        using LGD = Aligner<GapModel::Linear, AlignMode::Global, AlignBand::Full, double>;
        using LLD = Aligner<GapModel::Linear, AlignMode::Local, AlignBand::Full, double>;
        using LGF = Aligner<GapModel::Linear, AlignMode::Global, AlignBand::Full, float>;
        using LLF = Aligner<GapModel::Linear, AlignMode::Local, AlignBand::Full, float>;
        auto lin = [&](bool dbl, bool local) { return dbl ? grid_float_min_rows<double>(kern, true, local) : grid_float_min_rows<float>(kern, true, local); };
        check.template operator()<LGD>(kern, A, B, 0, lin(true, false) > 0 && lin(true, false) <= 300);
        check.template operator()<LLD>(kern, A, B, 0, lin(true, true) > 0 && lin(true, true) <= 300);
        check.template operator()<LGF>(kern, A, B, 0, lin(false, false) > 0 && lin(false, false) <= 300);
        check.template operator()<LLF>(kern, A, B, 0, lin(false, true) > 0 && lin(false, true) <= 300);
    }
}
