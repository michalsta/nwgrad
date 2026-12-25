// ── The unit-cost tier's kernels (bitpar_unit.hpp, bitpar_kernel_impl.inl) ────────
//
// The scalar pass and every level's vector pass against a plain edit-distance table:
// the proved distance, the traced path against the table's walk in the linear Pointers
// order (diagonal before up before left), and -- at any half-width, proved or not --
// the vector pass's words against the scalar pass's, bit for bit.  Lengths around the
// block and group boundaries, alphabets of 1 to 5 letters, related / unrelated /
// lopsided pairs.

#include "catch.hpp"

#include <algorithm>
#include <random>
#include <vector>

#include "simd_levels.hpp"

namespace {

using Seq = std::vector<unsigned char>;

std::vector<std::vector<int>> table(const Seq& a, const Seq& b) {
    const int m = static_cast<int>(a.size()), n = static_cast<int>(b.size());
    std::vector<std::vector<int>> D(static_cast<size_t>(m) + 1, std::vector<int>(static_cast<size_t>(n) + 1));
    for (int j = 0; j <= n; ++j) D[0][static_cast<size_t>(j)] = j;
    for (int i = 1; i <= m; ++i) {
        D[static_cast<size_t>(i)][0] = i;
        for (int j = 1; j <= n; ++j)
            D[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                std::min({D[static_cast<size_t>(i - 1)][static_cast<size_t>(j - 1)] + (a[static_cast<size_t>(i - 1)] != b[static_cast<size_t>(j - 1)]),
                          D[static_cast<size_t>(i - 1)][static_cast<size_t>(j)] + 1, D[static_cast<size_t>(i)][static_cast<size_t>(j - 1)] + 1});
    }
    return D;
}

std::vector<unsigned char> walk(const std::vector<std::vector<int>>& D, const Seq& a, const Seq& b) {
    std::vector<unsigned char> h;
    size_t i = a.size(), j = b.size();
    while (i > 0 && j > 0) {
        if (D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1])) { h.push_back(0); --i; --j; }
        else if (D[i][j] == D[i - 1][j] + 1) { h.push_back(1); --i; }
        else { h.push_back(2); --j; }
    }
    h.insert(h.end(), i, 1);
    h.insert(h.end(), j, 2);
    std::reverse(h.begin(), h.end());
    return h;
}

void draw(std::mt19937& g, int maxlen, Seq& a, Seq& b) {
    const unsigned al = 1 + g() % 5;
    auto letter = [&] { return static_cast<unsigned char>((g() % al) * 37 % 256); };
    a.resize(1 + g() % static_cast<unsigned>(maxlen));
    for (auto& x : a) x = letter();
    b.clear();
    const unsigned kind = g() % 4;
    if (kind == 0) {
        b.resize(1 + g() % static_cast<unsigned>(maxlen));
        for (auto& x : b) x = letter();
    } else {
        const unsigned ps = g() % 30, pi = g() % 15;
        for (unsigned char c : a) {
            const unsigned r = g() % 200;
            if (r < pi) continue;
            if (r < 2 * pi) for (unsigned k = 1 + g() % (kind == 3 ? 80 : 5); k > 0; --k) b.push_back(letter());
            b.push_back(g() % 100 < ps ? letter() : c);
        }
        if (kind == 2) for (unsigned k = g() % 200; k > 0; --k) b.push_back(letter());
        if (b.empty()) b.push_back(0);
    }
}

}   // namespace

TEST_CASE("Unit-cost tier: distance, path and words at every level", "[bitpar]") {
    std::vector<bitpar_pass_fn> passes{&bitpar_band_scalar};
    for (SimdLevel lv : detect_available_levels())
        if (const bitpar_pass_fn f = level_kernels(static_cast<int>(lv)).bitpar) passes.push_back(f);
    REQUIRE(passes.size() >= 2);
    std::mt19937 g(20261224);
    BitparScratch s, s2;
    std::vector<unsigned char> hops;
    const int fixed[][2] = {{1, 1}, {1, 200}, {200, 1}, {64, 64}, {65, 64}, {64, 65}, {128, 129}, {129, 127}, {256, 257},
                            {511, 513}, {512, 512}, {1025, 1023}};
    long long bad = 0;
    for (int it = 0; it < 4000; ++it) {
        Seq a, b;
        draw(g, it % 20 == 0 ? 1400 : 260, a, b);
        if (it < static_cast<int>(sizeof fixed / sizeof fixed[0])) {
            a.resize(static_cast<size_t>(fixed[it][0])); b.resize(static_cast<size_t>(fixed[it][1]));
            for (auto& x : a) x = static_cast<unsigned char>(g() % 3);
            for (auto& x : b) x = static_cast<unsigned char>(g() % 3);
        }
        const int m = static_cast<int>(a.size()), n = static_cast<int>(b.size());
        const auto D = table(a, b);
        const long long want = D[static_cast<size_t>(m)][static_cast<size_t>(n)];
        const auto ref = walk(D, a, b);
        for (size_t k = 0; k < passes.size(); ++k) {
            bool walked = false;
            const long long d = bitpar_distance(s, a.data(), m, b.data(), n, passes[k], nullptr, nullptr, &hops, &walked);
            if (d != want || !walked || hops != ref) ++bad;
            if (k == 0) continue;
            const int w = static_cast<int>(g() % static_cast<unsigned>(std::max(m, n) + 2));   // any width: the same words
            bitpar_prepare(s, a.data(), m, b.data(), n);
            bitpar_prepare(s2, a.data(), m, b.data(), n);
            const long long x = bitpar_band_scalar(s, m, n, w, nullptr, 0), y = passes[k](s2, m, n, w, nullptr, 0);
            if (x != y || x < want) ++bad;
            for (int r = 0; r < s.nb; ++r)
                if (s.pv[static_cast<size_t>(r)] != s2.pv[static_cast<size_t>(r)] || s.mv[static_cast<size_t>(r)] != s2.mv[static_cast<size_t>(r)]) { ++bad; break; }
        }
    }
    CHECK(bad == 0);
}
