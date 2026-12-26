// ── Score only (Aligner::compute_score): bit-identical to the exact fill ─────────
//
// compute_score() keeps rolling rows instead of tables and returns the optimal score.
// Its contract is bit-identity (but for the sign of a zero score) with score() after
// compute_viterbi() under an exact
// traceback mode (Pointers and Scores both checked) — at every backend the CPU offers,
// both precisions, Global and Local, affine and linear (linear through its own one-row
// kernel, score_linear_striped; NWGRAD_SCORE_LINEAR=affine runs the zero-open affine one).
// Random problems mix ties (small-integer matrices and gaps), non-representable extends
// (0.1), empty sequences and planted homology (long gap runs for lazy-F to carry across
// lanes).  NWGRAD_SCORE_FUZZ=<n> scales the iteration count
// (the fleet runs use it); NWGRAD_SCORE_VARIANT=twopass checks the unfused kernel.

#include "catch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>

#include "align_params.hpp"
#include "aligner.hpp"
#include "simd_levels.hpp"

namespace {

std::vector<int> score_backends() {
    std::vector<int> v{kBackendScalar};
    for (SimdLevel l : detect_available_levels()) v.push_back(static_cast<int>(l));
    return v;
}

long fuzz_iters(long dflt) {
    const char* e = std::getenv("NWGRAD_SCORE_FUZZ");
    return e ? std::atol(e) : dflt;
}

// Bit-identical except possibly the sign of a zero: +0 and -0 can come out of different
// but equal-valued expression trees (a zero gap extend of either sign meets the borders'
// -(go + i*ge) / -i*ge and max's first-of-equals choice), and nothing downstream can tell
// them apart.  Every other bit is compared.
bool same_bits(double x, double y) {
    if (x == 0.0 && y == 0.0) return true;
    return std::memcmp(&x, &y, sizeof x) == 0;
}

template <GapModel GM, AlignMode AM, class T>
void check_one(const std::string& a, const std::string& b, const AlignParams& p, int kern,
               long& n_checked) {
    for (TracebackMode tb : {TracebackMode::Pointers, TracebackMode::Scores}) {
        Aligner<GM, AM, AlignBand::Full, T> ref;
        ref.set_kernel(kern);
        ref.set_traceback(tb);
        DpBufferT<T> rbuf;
        ref.set_problem(a, b, p);
        ref.compute_viterbi(rbuf);
        const double want = ref.score();

        Aligner<GM, AM, AlignBand::Full, T> al;
        al.set_kernel(kern);
        DpBufferT<T> buf;
        al.set_problem(a, b, p);
        const double got = al.compute_score(buf);
        INFO("a=" << a << " b=" << b << " kern=" << kern << " tb=" << static_cast<int>(tb)
             << " T=" << sizeof(T) << " GM=" << static_cast<int>(GM)
             << " AM=" << static_cast<int>(AM) << " want=" << want << " got=" << got
             << " gaps " << p.gap_open_a << "/" << p.gap_extend_a << " " << p.gap_open_b << "/" << p.gap_extend_b
             << " diag " << p.matrix.at(0, 0) << "," << p.matrix.at(1, 1) << " off " << p.matrix.at(0, 1)
             << "," << p.matrix.at(1, 0) << "," << p.matrix.at(2, 3));
        if (!same_bits(got, want)) {   // diagnose: who agrees with the scalar fill?
            Aligner<GM, AM, AlignBand::Full, T> sf, ss;
            sf.set_kernel(kBackendScalar); sf.set_traceback(tb); ss.set_kernel(kBackendScalar);
            DpBufferT<T> b1, b2;
            sf.set_problem(a, b, p); sf.compute_viterbi(b1);
            ss.set_problem(a, b, p);
            UNSCOPED_INFO("scalar fill " << sf.score() << " scalar score " << ss.compute_score(b2));
        }
        REQUIRE(same_bits(got, want));
        ++n_checked;
    }
}

template <class T>
void check_all(const std::string& a, const std::string& b, const AlignParams& p, int kern,
               long& n) {
    check_one<GapModel::Affine, AlignMode::Global, T>(a, b, p, kern, n);
    check_one<GapModel::Affine, AlignMode::Local,  T>(a, b, p, kern, n);
    check_one<GapModel::Linear, AlignMode::Global, T>(a, b, p, kern, n);
    check_one<GapModel::Linear, AlignMode::Local,  T>(a, b, p, kern, n);
}

}  // namespace

TEST_CASE("compute_score is bit-identical to the exact fill's score", "[score]") {
    std::mt19937_64 rng(20261008);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const Alphabet* alphas[2] = {&Alphabet::dna(), &Alphabet::protein()};
    const std::vector<int> kerns = score_backends();
    const long iters = fuzz_iters(300);
    long n_checked = 0;
    for (long it = 0; it < iters; ++it) {
        const Alphabet& A = *alphas[ri(0, 2) == 0];
        const int na = A.size();
        AlignParams p(A);
        const int style = ri(0, 2);   // 0 integer (ties), 1 real, 2 integer + 0.1 extends
        for (int x = 0; x < na; ++x)
            for (int y = 0; y < na; ++y)
                p.matrix.at(x, y) = style == 1
                    ? std::uniform_real_distribution<double>(-2, 3)(rng)
                    : static_cast<double>(x == y ? ri(1, 3) : ri(-2, 1));
        auto gap = [&](bool ext) {
            if (style == 1) return std::uniform_real_distribution<double>(0, ext ? 1.5 : 4)(rng);
            if (style == 2 && ext) return 0.1 * ri(1, 9);
            return static_cast<double>(ri(0, ext ? 2 : 4));
        };
        p.gap_open_a = gap(false); p.gap_extend_a = gap(true);
        p.gap_open_b = gap(false); p.gap_extend_b = gap(true);
        if (ri(0, 3) == 0) {   // learned params can go negative: open, extend or both
            if (ri(0, 1)) p.gap_open_a = -p.gap_open_a;
            if (ri(0, 1)) p.gap_open_b = -p.gap_open_b;
            if (ri(0, 2) == 0) p.gap_extend_a = -0.5 * p.gap_extend_a;
            if (ri(0, 2) == 0) p.gap_extend_b = -0.5 * p.gap_extend_b;
        }
        auto seq = [&](int len) {
            std::string s;
            for (int k = 0; k < len; ++k) s.push_back(A.symbols()[ri(0, na - 1)]);
            return s;
        };
        // lengths: some empty / tiny, most up to ~90 (several segments at every width),
        // a few long enough for many lazy-F rounds
        auto len = [&] {
            const int r = ri(0, 19);
            if (r == 0) return ri(0, 2);
            if (r == 1) return ri(150, 400);
            return ri(1, 90);
        };
        std::string a = seq(len()), b = seq(len());
        if (ri(0, 2) == 0 && !a.empty()) {   // planted homology: b = a with indels
            b = a;
            for (int k = ri(1, 6); k > 0 && !b.empty(); --k) {
                if (ri(0, 1)) b.erase(ri(0, (int)b.size() - 1), ri(1, 8));
                else          b.insert(ri(0, (int)b.size()), seq(ri(1, 8)));
            }
        }
        const int kern = kerns[ri(0, (int)kerns.size() - 1)];
        check_all<double>(a, b, p, kern, n_checked);
        check_all<float>(a, b, p, kern, n_checked);
    }
    INFO(n_checked);
    REQUIRE(n_checked == iters * 2 * 4 * 2);
}

// Integer T: compute_score against the same T's exact fill and against double's, for
// int16 / int32 / int64 with integral params (negative opens and extends included),
// lengths to ~1500 (int16's saturating regime, many segments, padding over several
// lanes), and with the narrow-lane score (int32 -> int16, int64 -> int32) forced on
// and off.  A problem the type refuses (overflow bound) is skipped.
template <GapModel GM, AlignMode AM, class T>
bool int_one(const std::string& a, const std::string& b, const AlignParams& p, int kern,
             double& got_out) {
    Aligner<GM, AM, AlignBand::Full, T> ref, al;
    try { ref.set_problem(a, b, p); } catch (const std::overflow_error&) { return false; }
    ref.set_kernel(kern); ref.set_traceback(TracebackMode::Pointers);
    DpBufferT<T> rbuf; ref.compute_viterbi(rbuf);
    const double want = ref.score();
    Aligner<GM, AM, AlignBand::Full, double> dref;
    dref.set_kernel(kBackendScalar); dref.set_traceback(TracebackMode::Pointers);
    DpBufferT<double> dbuf; dref.set_problem(a, b, p); dref.compute_viterbi(dbuf);
    // narrow 0: off; 1: half-width only (the int8 tier off); 2: the int8 tier, then half-width.
    for (int narrow : {0, 1, 2}) {
        int_narrow_mode().store(narrow ? 1 : 0);
        set_gate_override(Gate::ScoreInt8, narrow == 2 ? 2 : 0);
        al.set_kernel(kern); al.set_problem(a, b, p);
        DpBufferT<T> buf;
        const double got = al.compute_score(buf);
        INFO("a=" << a << " b=" << b << " kern=" << kern << " T=" << sizeof(T) << " narrow=" << narrow
             << " GM=" << static_cast<int>(GM) << " AM=" << static_cast<int>(AM) << " want=" << want
             << " double=" << dref.score() << " got=" << got << " gaps " << p.gap_open_a << "/"
             << p.gap_extend_a << " " << p.gap_open_b << "/" << p.gap_extend_b);
        REQUIRE(got == want);
        REQUIRE(got == dref.score());
        got_out = got;
    }
    int_narrow_mode().store(-1);
    set_gate_override(Gate::ScoreInt8, -1);
    return true;
}

TEST_CASE("integer compute_score equals the integer and double fills", "[score][integer]") {
    std::mt19937_64 rng(20261105);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const Alphabet* alphas[2] = {&Alphabet::dna(), &Alphabet::protein()};
    const std::vector<int> kerns = score_backends();
    const long iters = fuzz_iters(300) / 2 + 1;
    long n_checked = 0, n_refused = 0;
    for (long it = 0; it < iters; ++it) {
        const Alphabet& A = *alphas[ri(0, 2) == 0];
        const int na = A.size();
        AlignParams p(A);
        const int big = ri(0, 3) == 0;   // scores large enough to refuse int16 at length
        for (int x = 0; x < na; ++x)
            for (int y = 0; y < na; ++y)
                p.matrix.at(x, y) = static_cast<double>(x == y ? ri(1, big ? 12 : 4) : ri(big ? -8 : -3, 1));
        auto gap = [&](bool ext) { return static_cast<double>(ri(0, ext ? 3 : big ? 14 : 6)); };
        p.gap_open_a = gap(false); p.gap_extend_a = gap(true);
        p.gap_open_b = gap(false); p.gap_extend_b = gap(true);
        if (ri(0, 3) == 0) {
            if (ri(0, 1)) p.gap_open_a = -p.gap_open_a;
            if (ri(0, 1)) p.gap_open_b = -p.gap_open_b;
            if (ri(0, 2) == 0) p.gap_extend_a = -std::floor(0.5 * p.gap_extend_a);
            if (ri(0, 2) == 0) p.gap_extend_b = -std::floor(0.5 * p.gap_extend_b);
        }
        auto seq = [&](int len) {
            std::string s;
            for (int k = 0; k < len; ++k) s.push_back(A.symbols()[ri(0, na - 1)]);
            return s;
        };
        auto len = [&] {
            const int r = ri(0, 39);
            if (r == 0) return ri(0, 2);
            if (r <= 2) return ri(150, 400);
            if (r == 3) return ri(800, 1500);
            return ri(1, 90);
        };
        std::string a = seq(len()), b = seq(len());
        if (ri(0, 2) == 0 && !a.empty()) {
            b = a;
            for (int k = ri(1, 6); k > 0 && !b.empty(); --k) {
                if (ri(0, 1)) b.erase(ri(0, (int)b.size() - 1), ri(1, 8));
                else          b.insert(ri(0, (int)b.size()), seq(ri(1, 8)));
            }
        }
        if ((long)a.size() * (long)b.size() > 400000 && ri(0, 1)) b.resize(b.size() / 4);
        const int kern = kerns[ri(0, (int)kerns.size() - 1)];
        double g;
        auto all = [&](auto tag) {
            using T = typename decltype(tag)::type;
            for (int k = 0; k < 6; ++k) {
                bool ok;
                if      (k == 0) ok = int_one<GapModel::Affine, AlignMode::Global, T>(a, b, p, kern, g);
                else if (k == 1) ok = int_one<GapModel::Affine, AlignMode::Local,  T>(a, b, p, kern, g);
                else if (k == 2) ok = int_one<GapModel::Linear, AlignMode::Global, T>(a, b, p, kern, g);
                else if (k == 3) ok = int_one<GapModel::Linear, AlignMode::Local,  T>(a, b, p, kern, g);
                else if (k == 4) ok = int_one<GapModel::Affine, AlignMode::Glocal, T>(a, b, p, kern, g);
                else             ok = int_one<GapModel::Linear, AlignMode::Glocal, T>(a, b, p, kern, g);
                (ok ? n_checked : n_refused)++;
            }
        };
        all(std::type_identity<int16_t>{});
        all(std::type_identity<int32_t>{});
        all(std::type_identity<int64_t>{});
    }
    INFO(n_checked << " checked, " << n_refused << " refused");
    REQUIRE(n_checked > iters * 6 * 2);
}

// The int8 tier (score8_kernel_impl.inl) at its boundaries: parameters at the int8 limits,
// Local scores straddling 127 (planted homology of every length), Global / Glocal straddling
// the G - 128 test and the G <= 126 precondition.  Every result against the int16 exact fill
// (Pointers) and double's; the stats must show int8 runs that held and runs that overflowed,
// so neither branch passes vacuously.
TEST_CASE("int8 score tier: exact at its boundaries", "[score][integer][int8]") {
    std::mt19937_64 rng(20261107);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const Alphabet* alphas[2] = {&Alphabet::dna(), &Alphabet::protein()};
    const std::vector<int> kerns = score_backends();
    const long iters = fuzz_iters(300) / 2 + 1;
    Score8Stats& st = score8_stats();
    st.runs = 0; st.overflows = 0; st.on = true;
    long n_checked = 0;
    for (long it = 0; it < iters; ++it) {
        const Alphabet& A = *alphas[ri(0, 2) == 0];
        const int na = A.size();
        AlignParams p(A);
        const int style = ri(0, 3);   // 0: small, 1: large scores, 2: extremes (+-127), 3: wide range
        for (int x = 0; x < na; ++x)
            for (int y = 0; y < na; ++y) {
                int v;
                if (style == 0)      v = x == y ? ri(1, 5) : ri(-4, 1);
                else if (style == 1) v = x == y ? ri(5, 30) : ri(-30, 3);
                else if (style == 2) v = x == y ? (ri(0, 3) ? 127 : ri(1, 127)) : (ri(0, 1) ? -127 : ri(-127, 0));
                else                 v = ri(-127, 127);
                p.matrix.at(x, y) = v;
            }
        auto gap = [&](bool ext) {
            if (style == 2 && ri(0, 1)) return static_cast<double>(ext ? ri(0, 127) : ri(0, 127));
            return static_cast<double>(ri(0, ext ? 4 : 15));
        };
        p.gap_open_a = gap(false); p.gap_extend_a = gap(true);
        p.gap_open_b = gap(false); p.gap_extend_b = gap(true);
        if (ri(0, 4) == 0) { p.gap_open_b = p.gap_open_a; p.gap_extend_b = p.gap_extend_a; }
        auto seq = [&](int len) {
            std::string s;
            for (int k = 0; k < len; ++k) s.push_back(A.symbols()[ri(0, na - 1)]);
            return s;
        };
        const int r = ri(0, 9);
        const int la = r == 0 ? ri(1, 4) : r < 6 ? ri(5, 70) : ri(70, 300);
        std::string a = seq(la), b;
        if (ri(0, 1)) {   // planted homology: Local scores of every size
            b = a;
            for (int k = ri(0, 6); k > 0 && !b.empty(); --k) {
                const int q = ri(0, 2);
                if (q == 0)      b.erase(ri(0, (int)b.size() - 1), ri(1, 5));
                else if (q == 1) b.insert(ri(0, (int)b.size()), seq(ri(1, 5)));
                else             b[ri(0, (int)b.size() - 1)] = A.symbols()[ri(0, na - 1)];
            }
            if (ri(0, 1)) b = seq(ri(0, 20)) + b + seq(ri(0, 20));
            if (b.empty()) b = seq(1);
        } else {
            b = seq(ri(1, 300));
        }
        const int kern = kerns[ri(0, (int)kerns.size() - 1)];
        double g;
        auto all = [&](auto tag) {
            using T = typename decltype(tag)::type;
            bool ok = true;
            ok &= int_one<GapModel::Affine, AlignMode::Global, T>(a, b, p, kern, g);
            ok &= int_one<GapModel::Affine, AlignMode::Local,  T>(a, b, p, kern, g);
            ok &= int_one<GapModel::Linear, AlignMode::Global, T>(a, b, p, kern, g);
            ok &= int_one<GapModel::Linear, AlignMode::Local,  T>(a, b, p, kern, g);
            ok &= int_one<GapModel::Affine, AlignMode::Glocal, T>(a, b, p, kern, g);
            ok &= int_one<GapModel::Linear, AlignMode::Glocal, T>(a, b, p, kern, g);
            n_checked += ok;
        };
        all(std::type_identity<int16_t>{});
        all(std::type_identity<int32_t>{});
    }
    st.on = false;
    INFO(n_checked << " checked; int8 runs " << st.runs << ", overflowed " << st.overflows);
    REQUIRE(n_checked > iters);
    if (std::find_if(kerns.begin(), kerns.end(), [](int k) { return k != kBackendScalar; }) != kerns.end()) {
        REQUIRE(st.overflows > 0);
        REQUIRE(st.runs - st.overflows > 0);
    }
}

TEST_CASE("compute_score: edge shapes at every backend", "[score]") {
    AlignParams p(Alphabet::dna());
    for (int x = 0; x < 4; ++x)
        for (int y = 0; y < 4; ++y) p.matrix.at(x, y) = x == y ? 2.0 : -1.0;
    p.gap_open_a = 3.0; p.gap_extend_a = 0.1; p.gap_open_b = 2.5; p.gap_extend_b = 0.7;
    long n = 0;
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"", ""}, {"A", ""}, {"", "A"}, {"ACGT", ""}, {"", "ACGTACGT"}, {"A", "A"},
        {"A", "C"}, {"ACGTACGTACGTACGTACGT", "A"}, {"A", "ACGTACGTACGTACGTACGTACGTACGTACGT"},
        // one residue past each multiple of the common lane counts, both sides
        {std::string(17, 'A'), std::string(33, 'A')}, {std::string(65, 'C'), std::string(9, 'C')},
        {"ACGTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTACGT", "ACGTACGT"},
    };
    for (int kern : score_backends())
        for (const auto& [a, b] : cases) {
            check_all<double>(a, b, p, kern, n);
            check_all<float>(a, b, p, kern, n);
        }
    REQUIRE(n == static_cast<long>(score_backends().size() * cases.size() * 16));
}

TEST_CASE("compute_score leaves the Viterbi state alone", "[score]") {
    AlignParams p(Alphabet::dna());
    for (int x = 0; x < 4; ++x) p.matrix.at(x, x) = 1.0;
    p.gap_open_a = p.gap_open_b = 1.0; p.gap_extend_a = p.gap_extend_b = 0.5;
    Aligner<GapModel::Affine, AlignMode::Global> al;
    al.alloc_buf();
    al.set_problem("ACGT", "ACGT", p);
    REQUIRE_THROWS(al.score());                 // nothing computed yet ...
    const double s = al.compute_score();
    REQUIRE(s == 4.0);
    REQUIRE_THROWS(al.score());                 // ... and score-only leaves no Viterbi state
    REQUIRE_THROWS(al.aligned());
    al.compute_viterbi();
    REQUIRE(al.score() == s);
}

// ── Inter-pair score only: every lane bit-identical to its pair's compute_score ──
namespace {

template <class T, GapModel GM, AlignMode AM>
void inter_check(const LevelKernels& K, int W, std::mt19937_64& rng, const Alphabet& A,
                 const AlignParams& p, bool ragged, long& n_checked) {
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const int na = A.size();
    const int n = ri(0, 70);
    std::vector<std::vector<unsigned char>> as(W), bs(W);
    std::vector<int> ms(W), nbs(W);
    for (int l = 0; l < W; ++l) {
        ms[l] = ri(0, 40);
        nbs[l] = ragged ? ri(std::max(0, n - 12), n) : n;
        for (int k = 0; k < ms[l]; ++k) as[l].push_back(static_cast<unsigned char>(ri(0, na - 1)));
        for (int k = 0; k < nbs[l]; ++k) bs[l].push_back(static_cast<unsigned char>(ri(0, na - 1)));
        if (ri(0, 2) == 0)   // a homologous lane: B starts with A
            for (int k = 0; k < std::min(ms[l], nbs[l]); ++k) bs[l][k] = as[l][k];
    }
    std::vector<const unsigned char*> ap(W), bp(W);
    for (int l = 0; l < W; ++l) { ap[l] = as[l].data(); bp[l] = bs[l].data(); }
    std::vector<T> blk(static_cast<size_t>(na) * na);
    for (int x = 0; x < na; ++x)
        for (int y = 0; y < na; ++y) blk[x * na + y] = static_cast<T>(p.matrix.at(x, y));
    const bool lin = GM == GapModel::Linear;
    InterJobT<T> J{};
    J.a = ap.data(); J.m = ms.data(); J.b = bp.data(); J.n = n;
    J.M = *std::max_element(ms.begin(), ms.end());
    J.blk = blk.data(); J.nalpha = na;
    J.go_a = lin ? T(0) : static_cast<T>(p.gap_open_a); J.ge_a = static_cast<T>(p.gap_extend_a);
    J.go_b = lin ? T(0) : static_cast<T>(p.gap_open_b); J.ge_b = static_cast<T>(p.gap_extend_b);
    J.align_mode = AM == AlignMode::Local; J.linear = lin;
    // The kernel stores whole vectors (32 / 64 bytes at AVX2 / AVX-512), which the compiler
    // may emit as ALIGNED moves: the rows need the DP buffers' 64-byte allocator, as every
    // library caller gives them (std::vector's 16 bytes faulted on nighthaven, AVX2).
    using AV = std::vector<T, AlignedAllocator<T, 64>>;
    AV vm(static_cast<size_t>(n + 1) * W), vx(vm.size()), vy(vm.size());
    std::vector<T> best(W);
    J.VM = vm.data(); J.VX = vx.data(); J.VY = vy.data(); J.best = best.data();
    if (ragged) J.nb = nbs.data();
    K.template of<T>().inter_score(J);
    for (int l = 0; l < W; ++l) {
        Aligner<GM, AM, AlignBand::Full, T> al;
        al.set_kernel(kBackendScalar);
        DpBufferT<T> buf;
        al.set_problem(std::span<const uint8_t>(as[l]), std::span<const uint8_t>(bs[l]), p);
        const double want = al.compute_score(buf);
        INFO("lane " << l << " m=" << ms[l] << " nb=" << nbs[l] << " n=" << n << " T=" << sizeof(T)
             << " GM=" << (int)GM << " AM=" << (int)AM << " ragged=" << ragged
             << " want=" << want << " got=" << static_cast<double>(best[l])
             << " gaps " << p.gap_open_a << "/" << p.gap_extend_a << " " << p.gap_open_b << "/" << p.gap_extend_b
             << " a=" << (ms[l] ? (int)as[l][0] : -1) << " b0=" << (nbs[l] ? (int)bs[l][0] : -1));
        REQUIRE(same_bits(static_cast<double>(best[l]), want));
        ++n_checked;
    }
}

}  // namespace

TEST_CASE("inter-pair score: every lane equals its pair's compute_score", "[score][interpair]") {
    std::mt19937_64 rng(77);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const long iters = fuzz_iters(300);
    long n_checked = 0, n_levels = 0;
    for (SimdLevel lv : detect_available_levels()) {
        const LevelKernels& K = level_kernels(static_cast<int>(lv));
        if (!K.d.inter_score || !K.f.inter_score) continue;
        ++n_levels;
        for (long it = 0; it < iters; ++it) {
            const Alphabet& A = ri(0, 2) == 0 ? Alphabet::protein() : Alphabet::dna();
            AlignParams p(A);
            const bool real = ri(0, 1);
            for (int x = 0; x < A.size(); ++x)
                for (int y = 0; y < A.size(); ++y)
                    p.matrix.at(x, y) = real ? std::uniform_real_distribution<double>(-2, 3)(rng)
                                             : static_cast<double>(x == y ? ri(1, 3) : ri(-2, 1));
            p.gap_open_a = real ? 2.7 : ri(0, 4); p.gap_extend_a = real ? 0.1 * ri(1, 9) : ri(0, 2);
            p.gap_open_b = real ? 1.9 : ri(0, 4); p.gap_extend_b = real ? 0.3 : ri(0, 2);
            switch (ri(0, 5)) {   // negative penalties take the general / not-M-only forms
                case 0: p.gap_open_a = -p.gap_open_a; break;
                case 1: p.gap_extend_b = -0.5 * p.gap_extend_b; break;
                case 2: p.gap_open_b = -p.gap_open_b; p.gap_extend_a = -0.3 * p.gap_extend_a; break;
                default: break;
            }
            const bool rag = ri(0, 2) == 0;
            inter_check<double, GapModel::Affine, AlignMode::Global>(K, K.d.inter_w, rng, A, p, rag, n_checked);
            inter_check<double, GapModel::Affine, AlignMode::Local >(K, K.d.inter_w, rng, A, p, rag, n_checked);
            inter_check<double, GapModel::Linear, AlignMode::Global>(K, K.d.inter_w, rng, A, p, rag, n_checked);
            inter_check<double, GapModel::Linear, AlignMode::Local >(K, K.d.inter_w, rng, A, p, rag, n_checked);
            inter_check<float,  GapModel::Affine, AlignMode::Global>(K, K.f.inter_w, rng, A, p, rag, n_checked);
            inter_check<float,  GapModel::Affine, AlignMode::Local >(K, K.f.inter_w, rng, A, p, rag, n_checked);
            inter_check<float,  GapModel::Linear, AlignMode::Global>(K, K.f.inter_w, rng, A, p, rag, n_checked);
            inter_check<float,  GapModel::Linear, AlignMode::Local >(K, K.f.inter_w, rng, A, p, rag, n_checked);
        }
    }
    INFO(n_levels << " levels, " << n_checked << " lanes");
    REQUIRE(n_levels > 0);
}

// ── Linear gaps: the one-row kernel (score_linear_striped) at every scalar type ──
// The float / double fuzz above runs Global and Local untracked; this sweep adds the
// integer types (int16 in both regimes: scale 10 pushes pairs past ~L100 out of the
// quarter rule into the saturating one), Glocal and tracked rows (K = 2 sets, a random
// track and gap track), each against the scalar Scores fill, which is the oracle.
namespace {

template <class T, AlignMode AM>
void lin_check(const std::string& a, const std::string& b, const AlignParams& p,
               std::span<const uint16_t> trk, std::span<const uint16_t> gtrk, int kern,
               long& n_checked, long& n_sat) {
    Aligner<GapModel::Linear, AM, AlignBand::Full, T> ref;
    ref.set_kernel(kBackendScalar);
    ref.set_traceback(TracebackMode::Scores);
    DpBufferT<T> rbuf;
    try {
        ref.set_problem(a, b, p, 0, {}, trk, gtrk);
    } catch (const std::overflow_error&) {
        return;   // an int16 pair past even the saturating bound: refused alike everywhere
    }
    ref.compute_viterbi(rbuf);
    const double want = ref.score();
    Aligner<GapModel::Linear, AM, AlignBand::Full, T> al;
    al.set_kernel(kern);
    DpBufferT<T> buf;
    al.set_problem(a, b, p, 0, {}, trk, gtrk);
    const double got = al.compute_score(buf);
    INFO("a=" << a << " b=" << b << " kern=" << kern << " T=" << sizeof(T)
         << (std::is_floating_point_v<T> ? "f" : "i") << " AM=" << static_cast<int>(AM)
         << " tracked=" << !trk.empty() << " want=" << want << " got=" << got
         << " ge " << p.gap_extend_a << "/" << p.gap_extend_b);
    REQUIRE(same_bits(got, want));
    ++n_checked;
    if constexpr (std::is_same_v<T, int16_t>) n_sat += a.size() + b.size() > 200;
}

template <class T>
void lin_check_modes(const std::string& a, const std::string& b, const AlignParams& p,
                     std::span<const uint16_t> trk, std::span<const uint16_t> gtrk, int kern,
                     long& n, long& ns) {
    lin_check<T, AlignMode::Global>(a, b, p, trk, gtrk, kern, n, ns);
    lin_check<T, AlignMode::Local >(a, b, p, trk, gtrk, kern, n, ns);
    lin_check<T, AlignMode::Glocal>(a, b, p, trk, gtrk, kern, n, ns);
}

}  // namespace

TEST_CASE("compute_score, linear gaps: every type, mode and tracks", "[score][linear]") {
    std::mt19937_64 rng(20261105);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const Alphabet* alphas[2] = {&Alphabet::dna(), &Alphabet::protein()};
    const std::vector<int> kerns = score_backends();
    const long iters = std::max(1L, fuzz_iters(300) / 2);
    long n_checked = 0, n_sat = 0;
    for (long it = 0; it < iters; ++it) {
        const Alphabet& A = *alphas[ri(0, 2) == 0];
        const int na = A.size();
        const int K = ri(0, 2) == 0 ? 2 : 1;
        const bool real = ri(0, 3) == 0;           // floating types only
        const int scale = ri(0, 1) ? 10 : 1;
        std::vector<double> mats(static_cast<size_t>(K * na * na)), gaps(static_cast<size_t>(4 * K));
        for (int k = 0; k < K; ++k) {
            for (int x = 0; x < na; ++x)
                for (int y = 0; y < na; ++y)
                    mats[static_cast<size_t>((k * na + x) * na + y)] = real
                        ? std::uniform_real_distribution<double>(-2, 3)(rng)
                        : scale * static_cast<double>(x == y ? ri(1, 3) : ri(-2, 1));
            for (int f = 0; f < 4; ++f) {
                double g = real ? std::uniform_real_distribution<double>(0, 1.5)(rng)
                                : scale * static_cast<double>(ri(0, 2));
                if ((f & 1) && ri(0, 5) == 0) g = -(real ? 0.5 * g : static_cast<double>(ri(0, scale)));
                gaps[static_cast<size_t>(4 * k + f)] = g;
            }
        }
        const AlignParams p(SubstMatrix(mats.data(), A, K), gaps.data());
        auto seq = [&](int len) {
            std::string s;
            for (int k = 0; k < len; ++k) s.push_back(A.symbols()[ri(0, na - 1)]);
            return s;
        };
        auto len = [&] {
            const int r = ri(0, 19);
            if (r == 0) return ri(0, 2);
            if (r <= 3) return ri(150, 400);
            return ri(1, 90);
        };
        std::string a = seq(len()), b = seq(len());
        if (ri(0, 2) == 0 && !a.empty()) {   // planted homology: b = a with indels
            b = a;
            for (int k = ri(1, 6); k > 0 && !b.empty(); --k) {
                if (ri(0, 1)) b.erase(ri(0, (int)b.size() - 1), ri(1, 8));
                else          b.insert(ri(0, (int)b.size()), seq(ri(1, 8)));
            }
        }
        std::vector<uint16_t> trk, gtrk;
        if (K > 1) {
            for (size_t k = 0; k < a.size(); ++k) trk.push_back(static_cast<uint16_t>(ri(0, K - 1)));
            if (ri(0, 1)) for (size_t k = 0; k <= a.size(); ++k) gtrk.push_back(static_cast<uint16_t>(ri(0, K - 1)));
        }
        const int kern = kerns[ri(0, (int)kerns.size() - 1)];
        lin_check_modes<double>(a, b, p, trk, gtrk, kern, n_checked, n_sat);
        lin_check_modes<float >(a, b, p, trk, gtrk, kern, n_checked, n_sat);
        if (!real) {
            lin_check_modes<int16_t>(a, b, p, trk, gtrk, kern, n_checked, n_sat);
            lin_check_modes<int32_t>(a, b, p, trk, gtrk, kern, n_checked, n_sat);
            lin_check_modes<int64_t>(a, b, p, trk, gtrk, kern, n_checked, n_sat);
        }
    }
    INFO(n_checked << " checked, " << n_sat << " long int16");
    REQUIRE(n_checked > iters * 6);
    REQUIRE(n_sat > 0);
}

// The int16 proving tier (score16_kernel_impl.inl, Aligner::score_i16p_) at its boundaries:
// int32 / int64 problems with parameters up to the int16 limits, Local scores straddling
// 32767, Global / Glocal straddling the G - 32768 test and the G <= 32766 precondition, the
// tier forced (score_int16 = 2: before the a-priori narrowing, any row length), at its
// default and off.  Every result against the same T's exact fill (Pointers) and double's;
// the stats must show runs that held and runs that failed the proof.
template <GapModel GM, AlignMode AM, class T>
void int16p_one(const std::string& a, const std::string& b, const AlignParams& p, int kern, long& n) {
    Aligner<GM, AM, AlignBand::Full, T> ref, al;
    try { ref.set_problem(a, b, p); } catch (const std::overflow_error&) { return; }
    ref.set_kernel(kern); ref.set_traceback(TracebackMode::Pointers);
    DpBufferT<T> rbuf; ref.compute_viterbi(rbuf);
    const double want = ref.score();
    Aligner<GM, AM, AlignBand::Full, double> dref;
    dref.set_kernel(kBackendScalar); dref.set_traceback(TracebackMode::Pointers);
    DpBufferT<double> dbuf; dref.set_problem(a, b, p); dref.compute_viterbi(dbuf);
    set_gate_override(Gate::ScoreInt8, 0);
    for (int gate : {2, -1, 0}) {
        score_int16p_gate().store(gate);
        al.set_kernel(kern); al.set_problem(a, b, p);
        DpBufferT<T> buf;
        const double got = al.compute_score(buf);
        INFO("a=" << a << " b=" << b << " kern=" << kern << " T=" << sizeof(T) << " gate=" << gate
             << " GM=" << static_cast<int>(GM) << " AM=" << static_cast<int>(AM) << " want=" << want
             << " double=" << dref.score() << " got=" << got << " gaps " << p.gap_open_a << "/"
             << p.gap_extend_a << " " << p.gap_open_b << "/" << p.gap_extend_b);
        REQUIRE(got == want);
        REQUIRE(got == dref.score());
    }
    score_int16p_gate().store(-1);
    set_gate_override(Gate::ScoreInt8, -1);
    ++n;
}

TEST_CASE("int16 proving score tier: exact at its boundaries", "[score][integer][int16p]") {
    std::mt19937_64 rng(20261216);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const Alphabet* alphas[2] = {&Alphabet::dna(), &Alphabet::protein()};
    const std::vector<int> kerns = score_backends();
    const long iters = fuzz_iters(300) / 2 + 1;
    Score8Stats& st = score16_stats();
    st.runs = 0; st.overflows = 0; st.on = true;
    long n_checked = 0;
    for (long it = 0; it < iters; ++it) {
        const Alphabet& A = *alphas[ri(0, 2) == 0];
        const int na = A.size();
        AlignParams p(A);
        const int style = ri(0, 3);   // 0: small, 1: hundreds a step, 2: extremes (+-32767), 3: wide range
        const int sc = style == 1 ? ri(20, 400) : 1;
        for (int x = 0; x < na; ++x)
            for (int y = 0; y < na; ++y) {
                int v;
                if (style == 0)      v = x == y ? ri(1, 5) : ri(-4, 1);
                else if (style == 1) v = sc * (x == y ? ri(1, 6) : ri(-6, 1));
                else if (style == 2) v = x == y ? (ri(0, 3) ? 32767 : ri(1, 32767)) : (ri(0, 1) ? -32767 : ri(-32767, 0));
                else                 v = ri(-3000, 3000);
                p.matrix.at(x, y) = v;
            }
        auto gap = [&](bool ext) {
            if (style == 2 && ri(0, 1)) return static_cast<double>(ri(0, 16383));
            return static_cast<double>(sc * ri(0, ext ? 4 : 15));
        };
        p.gap_open_a = gap(false); p.gap_extend_a = gap(true);
        p.gap_open_b = gap(false); p.gap_extend_b = gap(true);
        if (ri(0, 4) == 0) { p.gap_open_b = p.gap_open_a; p.gap_extend_b = p.gap_extend_a; }
        auto seq = [&](int len) {
            std::string s;
            for (int k = 0; k < len; ++k) s.push_back(A.symbols()[ri(0, na - 1)]);
            return s;
        };
        const int r = ri(0, 9);
        const int la = r == 0 ? ri(1, 4) : r < 6 ? ri(5, 70) : ri(70, 400);
        std::string a = seq(la), b;
        if (ri(0, 1)) {   // planted homology: Local scores of every size
            b = a;
            for (int k = ri(0, 6); k > 0 && !b.empty(); --k) {
                const int q = ri(0, 2);
                if (q == 0)      b.erase(ri(0, (int)b.size() - 1), ri(1, 5));
                else if (q == 1) b.insert(ri(0, (int)b.size()), seq(ri(1, 5)));
                else             b[ri(0, (int)b.size() - 1)] = A.symbols()[ri(0, na - 1)];
            }
            if (ri(0, 1)) b = seq(ri(0, 20)) + b + seq(ri(0, 20));
            if (b.empty()) b = seq(1);
        } else {
            b = seq(ri(1, 400));
        }
        const int kern = kerns[ri(0, (int)kerns.size() - 1)];
        auto all = [&](auto tag) {
            using T = typename decltype(tag)::type;
            int16p_one<GapModel::Affine, AlignMode::Global, T>(a, b, p, kern, n_checked);
            int16p_one<GapModel::Affine, AlignMode::Local,  T>(a, b, p, kern, n_checked);
            int16p_one<GapModel::Linear, AlignMode::Global, T>(a, b, p, kern, n_checked);
            int16p_one<GapModel::Linear, AlignMode::Local,  T>(a, b, p, kern, n_checked);
            int16p_one<GapModel::Affine, AlignMode::Glocal, T>(a, b, p, kern, n_checked);
            int16p_one<GapModel::Linear, AlignMode::Glocal, T>(a, b, p, kern, n_checked);
        };
        all(std::type_identity<int32_t>{});
        all(std::type_identity<int64_t>{});
    }
    st.on = false;
    INFO(n_checked << " checked; int16 proving runs " << st.runs << ", failed the proof " << st.overflows);
    REQUIRE(n_checked > iters);
    if (std::find_if(kerns.begin(), kerns.end(), [](int k) { return k != kBackendScalar; }) != kerns.end()) {
        REQUIRE(st.runs.load() > st.overflows.load());
        REQUIRE(st.overflows.load() > 0);
    }
}


// ── The float route: integral parameters ──────────────────────────────────────────
// With NWGRAD_FLOAT_INT=1 (the cpp_tests_float_route_* ctest entries; off by default in
// this suite, main.cpp) a float32 / double compute_score with integral parameters runs
// the integer score kernels; either way it must be the same type's fill's score.  Lengths
// and parameters cover each branch of the route: int16 under the quarter rule, int16's
// saturating regime, the proving tier, int32, and the cases it must decline (a
// non-integral score, a negative gap, values past the type's exact integers).
TEST_CASE("float score-only with integral parameters equals the floating fill", "[score][floatroute]") {
    std::mt19937_64 rng(4242);
    auto ri = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const long iters = fuzz_iters(60);   // (160 at first: 11 s of the suite's 32, and this case runs in two ctest entries)
    long n = 0;
    Score8Stats& st = score16_stats();
    st.on.store(true); st.runs.store(0);
    for (long it = 0; it < iters; ++it) {
        const bool prot = ri(0, 3) == 0;
        const Alphabet& A = prot ? Alphabet::protein() : Alphabet::dna();
        const std::string sym = prot ? "ACDEFGHIKLMNPQRSTVWY" : "ACGT";
        const int na = static_cast<int>(sym.size());
        static const int kScales[] = {1, 1, 1, 3, 20, 400, 30000};
        const int scale = kScales[ri(0, 6)];
        AlignParams p(A);
        for (int x = 0; x < na; ++x)
            for (int y = 0; y < na; ++y) p.matrix.at(x, y) = static_cast<double>(scale) * (x == y ? ri(0, 11) : ri(-6, 3));
        p.gap_open_a = scale * ri(0, 12); p.gap_extend_a = scale * ri(0, 3);
        p.gap_open_b = ri(0, 1) ? p.gap_open_a : scale * ri(0, 12);
        p.gap_extend_b = ri(0, 1) ? p.gap_extend_a : scale * ri(0, 3);
        const int kind = ri(0, 11);
        if (kind == 0) p.matrix.at(ri(0, na - 1), ri(0, na - 1)) += 0.5;
        else if (kind == 1) p.gap_extend_a += 0.25;
        else if (kind == 2) p.gap_open_b = -p.gap_open_b;
        static const int kLens[] = {1, 3, 20, 60, 150, 400, 900, 2200};
        const int m = kLens[ri(0, it % 8 == 0 ? 7 : 6)];
        const int nb = std::max(1, ri(0, 3) ? m + ri(-m / 8, m / 8) : ri(1, 2 * m));
        std::string a(m, 'A'), b(nb, 'A');
        for (auto& c : a) c = sym[ri(0, na - 1)];
        for (int j = 0; j < nb; ++j) b[j] = (ri(0, 9) < 7) ? a[j % m] : sym[ri(0, na - 1)];
        for (int kern : score_backends()) {
            if (kern == kBackendScalar && m > 400) continue;
            check_all<float>(a, b, p, kern, n);
            check_all<double>(a, b, p, kern, n);
            check_one<GapModel::Affine, AlignMode::Glocal, float>(a, b, p, kern, n);
            check_one<GapModel::Linear, AlignMode::Glocal, double>(a, b, p, kern, n);
        }
    }
    REQUIRE(n > 0);
    const char* e = std::getenv("NWGRAD_FLOAT_INT");
    const bool route_on = e && e[0] == '1';
#if defined(__x86_64__) || defined(_M_X64)
    // Liveness: with the route on, some of these float problems ran the proving int16 tier.
    bool simd = false;
    for (int kern : score_backends()) simd = simd || kern != kBackendScalar;
    if (route_on && simd && score_int16p_mode(global_default_backend()) != 0) REQUIRE(st.runs.load() > 0);
    if (!route_on) REQUIRE(st.runs.load() == 0);
#else
    (void)route_on;
#endif
    st.on.store(false);
}
