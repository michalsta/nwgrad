// The k-best enumeration (kbest.hpp), header-only: the path count of a mode, #1 against the
// aligner's own traceback (path, score, gradient), the order, and distinctness.  The Python
// suite (tests/Python/test_kbest.py) checks every mode and type against an exhaustive oracle.
#include "catch.hpp"
#include "kbest.hpp"

#include <set>

namespace {
AlignParams kb_params(double go) {
    AlignParams p(Alphabet::dna());
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) p.matrix.at(i, j) = i == j ? 2 : -1;
    p.gap_open_a = p.gap_open_b = go;
    p.gap_extend_a = p.gap_extend_b = 1;
    return p;
}
// Delannoy(m, n): the global paths of an m x n DP.
long delannoy(int m, int n) {
    if (m == 0 || n == 0) return 1;
    return delannoy(m - 1, n) + delannoy(m, n - 1) + delannoy(m - 1, n - 1);
}
template <class T, GapModel GM, AlignMode AM>
void check_first(const std::string& a, const std::string& b, const AlignParams& p) {
    Aligner<GM, AM, AlignBand::Full, T> al;
    DpBufferT<T> buf;
    al.set_traceback(TracebackMode::Pointers);
    al.set_problem(a, b, p);
    al.compute_viterbi(buf);
    AlignParams g = AlignParams::zeros_like(p);
    al.hard_grad(buf, g);
    KBestT<T> kb(a, b, p, static_cast<int>(GM), static_cast<int>(AM));
    const auto first = kb.next();
    REQUIRE(first);
    REQUIRE(first->score() == al.score());
    REQUIRE(first->aligned() == al.aligned(buf));
    const AlignParams fg = first->grad();
    REQUIRE(fg.matrix.data()[0] == g.matrix.data()[0]);
    for (int k = 0; k < 16; ++k) REQUIRE(fg.matrix.data()[k] == g.matrix.data()[k]);
    REQUIRE(fg.gap_open_a == g.gap_open_a);
    REQUIRE(fg.gap_extend_a == g.gap_extend_a);
    REQUIRE(fg.gap_open_b == g.gap_open_b);
    REQUIRE(fg.gap_extend_b == g.gap_extend_b);
}
}  // namespace

TEST_CASE("k-best: every global path once, best first", "[kbest]") {
    for (double go : {0.0, 2.0}) {
        const AlignParams p = kb_params(go);
        for (auto gm : {GapModel::Linear, GapModel::Affine}) {
            KBestT<double> kb("ACG", "AGTC", p, static_cast<int>(gm), static_cast<int>(AlignMode::Global));
            std::set<std::pair<std::pair<int, int>, std::vector<uint8_t>>> seen;
            double last = 1e300;
            size_t k = 0;
            while (auto x = kb.next()) {
                ++k;
                REQUIRE(x->rank() == k);
                REQUIRE(x->score() <= last);
                last = x->score();
                REQUIRE(seen.insert({x->start(), x->moves()}).second);
            }
            REQUIRE(static_cast<long>(k) == delannoy(3, 4));
            REQUIRE(kb.exhausted());
        }
    }
}

TEST_CASE("k-best: #1 is the traceback's path, with its gradient", "[kbest]") {
    const AlignParams p = kb_params(2.0);
    for (const auto& [a, b] : std::vector<std::pair<std::string, std::string>>{
             {"ACGTACGA", "AGTTACA"}, {"AAAA", "AA"}, {"CG", "GGCGTA"}}) {
        check_first<double, GapModel::Affine, AlignMode::Global>(a, b, p);
        check_first<double, GapModel::Affine, AlignMode::Local>(a, b, p);
        check_first<double, GapModel::Affine, AlignMode::Glocal>(a, b, p);
        check_first<float, GapModel::Linear, AlignMode::Global>(a, b, p);
        check_first<float, GapModel::Linear, AlignMode::Local>(a, b, p);
        check_first<int32_t, GapModel::Linear, AlignMode::Glocal>(a, b, p);
    }
}

TEST_CASE("k-best: a guide band is refused", "[kbest]") {
    REQUIRE_THROWS_AS(KBestT<double>("AC", "AG", kb_params(1.0), static_cast<int>(GapModel::Affine), static_cast<int>(AlignMode::Global),
                                     kSgGlocal, kBackendAuto, {}, {}, 2),
                      std::invalid_argument);
}
