// The unit-cost tier: Global edit distance in bit-parallel blocks (Myers 1999 in
// Hyyro's block form, banded as edlib's), 64 cells of a column a word operation.
//
// Used by band_run (simd_levels.cpp) for Global linear problems whose scores are an
// affine image of the edit distance: a match / mismatch matrix (M on equal codes, X
// otherwise) and one gap cost G for both sequences with  2 (M - X) == 2 G + M.  Give
// every letter M / 2: a diagonal move then costs 0 (match) or c = M - X (mismatch), a gap
// c as well, so  score = M (m + n) / 2 - c * d,  d the edit distance.
//
// BLOCKS.  Block r holds rows 64 r + 1 .. 64 r + 64 of A as two words: the rows whose
// vertical delta H(i, j) - H(i - 1, j) is +1 (pv) and -1 (mv).  A step takes a block
// from column j - 1 to column j, given the match mask of b_j on its rows and the
// horizontal delta entering from the block above, and yields the one leaving below.
//
// THE BAND.  A pass of half-width w runs block r on the columns where its rows meet the
// diagonals j - i in [lo, hi] = [min(0, D) - w, max(0, D) + w], D = n - m:
//     cs(r) = max(1, 64 r + 1 + lo)  ..  ce(r) = min(n, 64 r + 64 + hi).
// A block starts from the vertical run below its upper neighbour (pv all ones), and a
// block whose upper neighbour has ended (or the first: the border H(0, j) = j) takes +1
// from above: the row over it rising by one a column, a horizontal run.  Both are real
// paths, so every value a pass holds is the cost of some real path -- no less than the
// true distance -- and a cell whose optimal path lies in the band holds exactly that.
// The result d_w is thus an upper bound on the distance, exact when every path of cost
// <= d_w lies in the band: a path that reaches a diagonal e beyond [min(0, D), max(0, D)]
// makes at least |D| + 2 e gap moves, so
//     d_w <= |D| + 2 w   proves   d_w == d.
// bitpar_distance() widens until that holds: after a pass with result d_w the width
// ceil((d_w - |D|) / 2) is always enough (the distance is at most d_w): two passes, a
// narrow one for the bound and the one that proves it.
//
// THE VALUE.  Nothing is summed while the blocks run.  Top(r), the value over block r at
// its last column: Top(0) = ce(0); the bottom of block r there is Top(r) + |pv| - |mv|
// (its final words), and the row rises by one a column from then on, so
//     Top(r + 1) = Top(r) + |pv_r| - |mv_r| + ce(r + 1) - ce(r);
// the last block ends at column n and counts its rows up to m.
//
// Two kernels run a pass: the scalar one here (column by column; the reference, and
// what a level without a vector form runs), and the level's vector kernel
// (bitpar_kernel_impl.inl: consecutive blocks in 64-bit lanes on a skewed diagonal).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

inline constexpr int kBitparPad = 32;   // lanes a vector kernel may overrun on either side

struct BitparScratch {
    std::vector<std::uint64_t> peq;     // (nb + pad) rows of ns words: the match mask of slot s on block r at [r * ns + s]
    std::vector<std::uint64_t> pv, mv;  // nb + pad
    std::vector<unsigned char> bs;      // b's slots: column j at [kBitparPad + j], zero (no match) around
    std::vector<unsigned char> hbuf;    // the vector kernels' horizontal deltas between block groups
    int slot[256];                      // slot 0: a letter A lacks
    int nb = 0, ns = 1;
};

using bitpar_pass_fn = long long (*)(BitparScratch&, int m, int n, int w, long long* blocks);

inline void bitpar_prepare(BitparScratch& s, const unsigned char* a, int m, const unsigned char* b, int n) {
    const int nb = (m + 63) / 64;
    s.nb = nb;
    int ns = 1;
    for (int c = 0; c < 256; ++c) s.slot[c] = 0;
    for (int i = 0; i < m; ++i)
        if (!s.slot[a[i]]) s.slot[a[i]] = ns++;
    s.ns = ns;
    const std::size_t rows = static_cast<std::size_t>(nb) + kBitparPad;
    s.peq.assign(rows * static_cast<std::size_t>(ns), 0);
    for (int i = 0; i < m; ++i)
        s.peq[static_cast<std::size_t>(i >> 6) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(s.slot[a[i]])]
            |= std::uint64_t(1) << (i & 63);
    s.pv.resize(rows);
    s.mv.resize(rows);
    s.bs.assign(static_cast<std::size_t>(n) + 2 * kBitparPad + 2, 0);
    for (int j = 0; j < n; ++j) s.bs[static_cast<std::size_t>(kBitparPad + 1 + j)] = static_cast<unsigned char>(s.slot[b[j]]);
}

// H(m, n) from the blocks' final words (see "THE VALUE").
inline long long bitpar_value(const BitparScratch& s, int m, int n, long long hi) {
    const int nb = s.nb;
    long long top = 0, prev = 0;
    for (int r = 0;; ++r) {
        const long long ce = std::min<long long>(n, 64LL * r + 64 + hi);
        top += ce - prev; prev = ce;
        if (r == nb - 1) {
            const int rem = m - 64 * (nb - 1);  // rows of the last block that are A's: 1 .. 64
            const std::uint64_t in = rem == 64 ? ~std::uint64_t(0) : (std::uint64_t(1) << rem) - 1;
            return top + __builtin_popcountll(s.pv[static_cast<std::size_t>(r)] & in)
                       - __builtin_popcountll(s.mv[static_cast<std::size_t>(r)] & in);
        }
        top += __builtin_popcountll(s.pv[static_cast<std::size_t>(r)]) - __builtin_popcountll(s.mv[static_cast<std::size_t>(r)]);
    }
}

// One pass, column by column (the reference kernel).
inline long long bitpar_band_scalar(BitparScratch& s, int m, int n, int w, long long* blocks) {
    const int nb = s.nb, ns = s.ns;
    const int D = n - m;
    const long long hi = static_cast<long long>(std::max(0, D)) + w, lo = static_cast<long long>(std::min(0, D)) - w;
    std::uint64_t* const pv = s.pv.data();
    std::uint64_t* const mv = s.mv.data();
    const std::uint64_t* const peq = s.peq.data();
    const unsigned char* const bs = s.bs.data() + kBitparPad;
    for (int r = 0; r < nb; ++r) { pv[r] = ~std::uint64_t(0); mv[r] = 0; }
    long long steps = 0;
    int first = 0, last = 0;            // blocks first .. last - 1 run in this column
    for (int j = 1; j <= n; ++j) {
        while (first < nb && 64LL * first + 64 + hi < j) ++first;
        while (last < nb && 64LL * last + 1 + lo <= j) ++last;
        const std::size_t sl = bs[j];
        std::uint64_t hp = 1, hm = 0;   // the horizontal delta entering the first block from above: +1
        for (int r = first; r < last; ++r) {
            std::uint64_t Eq = peq[static_cast<std::size_t>(r) * static_cast<std::size_t>(ns) + sl];
            const std::uint64_t Pv = pv[r], Mv = mv[r];
            const std::uint64_t Xv = Eq | Mv;
            Eq |= hm;
            const std::uint64_t Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
            std::uint64_t Ph = Mv | ~(Xh | Pv);
            std::uint64_t Mh = Pv & Xh;
            const std::uint64_t op = Ph >> 63, om = Mh >> 63;
            Ph = (Ph << 1) | hp;
            Mh = (Mh << 1) | hm;
            pv[r] = Mh | ~(Xv | Ph);
            mv[r] = Ph & Xv;
            hp = op; hm = om;
        }
        steps += last - first;
    }
    if (blocks) *blocks += steps;
    return bitpar_value(s, m, n, hi);
}

// The Global edit distance of a (m >= 1) and b (n >= 1), proved (see the head of the file).
// `w_out`: the half-width of the pass that proved it.
inline long long bitpar_distance(BitparScratch& s, const unsigned char* a, int m, const unsigned char* b, int n,
                                 bitpar_pass_fn pass, int* w_out = nullptr, long long* blocks = nullptr) {
    bitpar_prepare(s, a, m, b, n);
    const long long aD = std::abs(static_cast<long long>(n) - m);
    const int wcap = std::max(m, n);
    int w = std::min(wcap, std::max(32, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::min(m, n)))))));
    for (;;) {
        const long long d = pass(s, m, n, w, blocks);
        if (d <= aD + 2LL * w || w >= wcap) { if (w_out) *w_out = w; return d; }
        w = static_cast<int>(std::min<long long>((d - aD + 1) / 2, wcap));
    }
}
