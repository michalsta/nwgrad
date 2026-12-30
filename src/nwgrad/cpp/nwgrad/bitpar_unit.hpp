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
// THE PATH.  A pass can leave two bits a cell it ran (`trace`): DG, the diagonal move is
// optimal, D(i, j) == D(i - 1, j - 1) + [a_i != b_j]; UP, the vertical one is,
// D(i, j) == D(i - 1, j) + 1 (pv itself).  With dd = D(i, j) - D(i - 1, j - 1), 0 or 1,
// and D0 = Xh | Mv the rows where dd == 0 (Hyyro), DG = Eq | ~D0: a match always has
// dd == 0, a mismatch is optimal when dd == 1.  When neither bit is set the horizontal
// move is optimal.  bitpar_walk() reads them in the linear Pointers walk's order
// (diagonal before up before left), so on a band that holds every optimal path -- any
// w >= (d - |D|) / 2, by the bound above -- it returns that walk's path, ties included:
// a cell on an optimal path holds the true distance, a neighbour's value is a real
// path's cost (no less than its true distance), so a move a bit calls optimal IS
// optimal, and every truly optimal predecessor lies on an optimal path, in the band,
// with its true value.
//
// Two kernels run a pass: the scalar one here (column by column; the reference, and
// what a level without a vector form runs), and the level's vector kernel
// (bitpar_kernel_impl.inl: consecutive blocks in 64-bit lanes on a skewed diagonal).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "dp_buffer.hpp"

// Where the kernels' arrays sit in their 4 KiB pages (cache lines 0 .. 63; PlacedVec): the
// masks, pv, mv, the column stream, the group buffer, the trace.  NWGRAD_BP_LINES=a,b,c,d,e,f
// overrides them (measuring), -1 leaves an array where the allocator put it.
inline int bitpar_line(int k) noexcept {
    static const struct Lines {
        int v[6] = {0, 12, 24, 36, 44, 52};
        Lines() {
            if (const char* e = std::getenv("NWGRAD_BP_LINES")) {
                for (int i = 0; i < 6 && *e; ++i) {
                    char* end = nullptr;
                    const long x = std::strtol(e, &end, 10);
                    if (end == e) break;
                    v[i] = x < 0 ? -1 : static_cast<int>(x % 64);
                    e = (*end == ',') ? end + 1 : end;
                }
            }
        }
    } L;
    return L.v[k];
}
template <class T> inline void bitpar_fill(PlacedVec<T>& v, std::size_t n, T x) {
    v.resize(n, false);
    std::fill_n(v.data(), n, x);
}

inline constexpr int kBitparPad = 32;   // lanes a vector kernel may overrun on either side

struct BitparScratch {
    // The arrays are PLACED (bitpar_line): from malloc their positions relative to one
    // another followed the heap's history, and some relations cost the banded kernel 37 %
    // (AGENTS.md, "The unit-cost kernel's arrays are placed").
    PlacedVec<std::uint64_t> peq;       // (nb + pad) rows of ns words: the match mask of slot s on block r at [r * ns + s]
    PlacedVec<std::uint64_t> pv, mv;    // nb + pad
    PlacedVec<unsigned char> bs;        // b's slots: column j at [kBitparPad + j], zero (no match) around
    PlacedVec<unsigned char> hbuf;      // the vector kernels' horizontal deltas between block groups
    BitparScratch() { place(0); }
    // `shift`: lines added to each array's place (a multi-pair pass's pairs: apart from each other)
    void place(int shift) noexcept {
        PlacedVec<std::uint64_t>* w[4] = {&peq, &pv, &mv, &tr};
        const int kw[4] = {0, 1, 2, 5};
        for (int i = 0; i < 4; ++i) { const int l = bitpar_line(kw[i]); w[i]->place(l < 0 ? -1 : (l + shift) % 64); }
        PlacedVec<unsigned char>* b[2] = {&bs, &hbuf};
        for (int i = 0; i < 2; ++i) { const int l = bitpar_line(3 + i); b[i]->place(l < 0 ? -1 : (l + shift) % 64); }
    }
    // The trace of the last pass run with `trace`: blocks in groups of tr_B; group g's
    // trips from tr_t0[g], 2 tr_B words a trip at tr_base[g] (DG of each lane, then UP);
    // block r = g tr_B + l runs column j on trip j + l.
    PlacedVec<std::uint64_t> tr;
    std::vector<std::size_t> tr_base;
    std::vector<long long> tr_t0;
    int tr_B = 1;
    long long tr_lo = 0, tr_hi = 0;     // the traced pass's diagonals
    int slot[256] = {};                 // slot 0: a letter A lacks (bitpar_prepare zeroes what the last problem set)
    unsigned char used[256];            // the letters the last problem gave a slot
    int nused = 0;
    int nb = 0, ns = 1;
    double rate = -1;                   // the last problem's (d - |D|) / min(m, n); < 0: none yet (bitpar_distance)
};

using bitpar_pass_fn = long long (*)(BitparScratch&, int m, int n, int w, long long* blocks, int trace);

// `extra`: more zero slots after column n (bitpar_multi: a lane reads its pair's column
// stream for as many trips as the group's longest pair runs).
inline void bitpar_prepare(BitparScratch& s, const unsigned char* a, int m, const unsigned char* b, int n, int extra = 0,
                           bool pad_rows = true) {
    // `pad_rows`: zero mask rows after the last block, for the lanes of a vector pass that
    // lie past it (one problem's pass; a multi-pair pass points idle lanes elsewhere).
    const int nb = (m + 63) / 64;
    s.nb = nb;
    int ns = 1;
    for (int k = 0; k < s.nused; ++k) s.slot[s.used[k]] = 0;    // the last problem's letters
    s.nused = 0;
    for (int i = 0; i < m; ++i)
        if (!s.slot[a[i]]) { s.slot[a[i]] = ns++; s.used[s.nused++] = a[i]; }
    s.ns = ns;
    const std::size_t rows = static_cast<std::size_t>(nb) + (pad_rows ? kBitparPad : 0);
    bitpar_fill(s.peq, rows * static_cast<std::size_t>(ns), std::uint64_t(0));
    for (int i = 0; i < m; ++i)
        s.peq[static_cast<std::size_t>(i >> 6) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(s.slot[a[i]])]
            |= std::uint64_t(1) << (i & 63);
    s.pv.resize(static_cast<std::size_t>(nb) + kBitparPad, false);
    s.mv.resize(static_cast<std::size_t>(nb) + kBitparPad, false);
    bitpar_fill(s.bs, static_cast<std::size_t>(n) + static_cast<std::size_t>(extra) + 2 * kBitparPad + 2, static_cast<unsigned char>(0));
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
inline long long bitpar_band_scalar(BitparScratch& s, int m, int n, int w, long long* blocks, int trace) {
    const int nb = s.nb, ns = s.ns;
    const int D = n - m;
    const long long hi = static_cast<long long>(std::max(0, D)) + w, lo = static_cast<long long>(std::min(0, D)) - w;
    std::uint64_t* const pv = s.pv.data();
    std::uint64_t* const mv = s.mv.data();
    const std::uint64_t* const peq = s.peq.data();
    const unsigned char* const bs = s.bs.data() + kBitparPad;
    for (int r = 0; r < nb; ++r) { pv[r] = ~std::uint64_t(0); mv[r] = 0; }
    std::uint64_t* tr = nullptr;
    if (trace) {                        // a group a block: its trips are its columns
        s.tr_B = 1; s.tr_lo = lo; s.tr_hi = hi;
        s.tr_base.resize(static_cast<std::size_t>(nb)); s.tr_t0.resize(static_cast<std::size_t>(nb));
        std::size_t tot = 0;
        for (int r = 0; r < nb; ++r) {
            const long long cs = std::max<long long>(1, 64LL * r + 1 + lo), ce = std::min<long long>(n, 64LL * r + 64 + hi);
            s.tr_base[static_cast<std::size_t>(r)] = tot; s.tr_t0[static_cast<std::size_t>(r)] = cs;
            tot += 2 * static_cast<std::size_t>(ce - cs + 1);
        }
        if (s.tr.size() < tot) s.tr.resize(tot, false);
        tr = s.tr.data();
    }
    long long steps = 0;
    int first = 0, last = 0;            // blocks first .. last - 1 run in this column
    for (int j = 1; j <= n; ++j) {
        while (first < nb && 64LL * first + 64 + hi < j) ++first;
        while (last < nb && 64LL * last + 1 + lo <= j) ++last;
        const std::size_t sl = bs[j];
        std::uint64_t hp = 1, hm = 0;   // the horizontal delta entering the first block from above: +1
        for (int r = first; r < last; ++r) {
            std::uint64_t Eq = peq[static_cast<std::size_t>(r) * static_cast<std::size_t>(ns) + sl];
            const std::uint64_t Eq0 = Eq;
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
            if (tr) {
                std::uint64_t* const o = tr + s.tr_base[static_cast<std::size_t>(r)] +
                                         2 * static_cast<std::size_t>(j - s.tr_t0[static_cast<std::size_t>(r)]);
                o[0] = Eq0 | ~(Xh | Mv);
                o[1] = pv[r];
            }
        }
        steps += last - first;
    }
    if (blocks) *blocks += steps;
    return bitpar_value(s, m, n, hi);
}

// The path of the last traced pass, start to end: 0 a diagonal move, 1 a vertical one
// (a gap in B), 2 a horizontal one (a gap in A) -- band_run's linear hops.  False if the
// walk leaves the columns a block ran (never, on a band that holds every optimal path).
// Where a traced pass left its words.  Blocks in groups of `div`; group g's trips from
// t0[g], 2 B words a trip at base[g]; block r = g div + l runs column j on trip j + l, its
// DG word at lane lane0 + l of the trip and its UP word B words on.  One problem's pass:
// div == B, lane0 == 0.  A pair of a multi-pair pass (BitparMulti): one group, its blocks
// in lanes lane0 .. of B.
struct BitparTrace {
    const std::uint64_t* tr;
    const std::size_t* base;
    const long long* t0;
    std::size_t div, B, lane0;
    long long lo, hi;                   // the traced pass's diagonals
};
inline bool bitpar_walk(const BitparTrace& s, const unsigned char* a, int m, const unsigned char* b, int n,
                        std::vector<unsigned char>& hops) {
    // The walk runs end to start and the path is wanted start to end: the moves are
    // written from the back of an m + n buffer, and the unused front is dropped once.
    //
    // A MATCH NEEDS NO TRACE.  DG = Eq | ~D0 (above), so the diagonal bit is set at every
    // cell where a_i == b_j, and the walk asks DG first: at a match it moves diagonally
    // whatever the other bits say.  So runs of matches are read off the sequences, eight
    // residues a step, and the trace only where the residues differ -- the same moves in
    // the same order.  The buffer is zeroed first (0 = a diagonal move), so a run of
    // matches writes nothing.
    //
    // At a mismatch, everything about the cell's trace words but the column is fixed
    // inside a block of 64 rows, so it is worked out when the block changes (a 64-bit
    // division by tr_B), not at every move.
    const std::size_t cap = static_cast<std::size_t>(m) + static_cast<std::size_t>(n);
    hops.assign(cap, 0);
    unsigned char* const h = hops.data();
    std::size_t pos = cap;
    const std::size_t TB = s.B;
    const std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(2 * TB);
    const std::uint64_t* const tr = s.tr;
    int i = m, j = n;
    long long rc = -1, jlo = 0, jhi = 0;   // the block the cached values belong to
    std::ptrdiff_t off0 = 0;
    while (i > 0 && j > 0) {
        // the run of matches ending at (i, j)
        while (i >= 8 && j >= 8) {
            std::uint64_t wa, wb;
            std::memcpy(&wa, a + i - 8, 8); std::memcpy(&wb, b + j - 8, 8);
            const std::uint64_t x = wa ^ wb;
            if (x == 0) { i -= 8; j -= 8; pos -= 8; continue; }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            const int k = __builtin_ctzll(x) >> 3;      // the last residue is the lowest byte
#else
            const int k = __builtin_clzll(x) >> 3;      // the last residue is the highest byte
#endif
            i -= k; j -= k; pos -= static_cast<std::size_t>(k);
            break;
        }
        while (i > 0 && j > 0 && a[i - 1] == b[j - 1]) { --i; --j; --pos; }
        if (i == 0 || j == 0) break;
        // a mismatch: the trace decides
        const long long r = (i - 1) >> 6;
        if (r != rc) {
            rc = r;
            const std::size_t g = static_cast<std::size_t>(r) / s.div, l = static_cast<std::size_t>(r) - g * s.div;
            jlo = 64 * r + 1 + s.lo; jhi = 64 * r + 64 + s.hi;   // the columns block r ran
            // column j's words: DG at tr[off0 + j * stride], UP TB words on (an offset, not a
            // pointer: before j is added it may lie ahead of the array)
            off0 = static_cast<std::ptrdiff_t>(s.base[g])
                 + (static_cast<std::ptrdiff_t>(l) - static_cast<std::ptrdiff_t>(s.t0[g])) * stride
                 + static_cast<std::ptrdiff_t>(s.lane0 + l);
        }
        if (j < jlo || j > jhi) return false;
        const std::uint64_t* const q = tr + (off0 + static_cast<std::ptrdiff_t>(j) * stride);
        const int bit = (i - 1) & 63;
        if ((q[0] >> bit) & 1) { --pos; --i; --j; }
        else if ((q[TB] >> bit) & 1) { h[--pos] = 1; --i; }
        else { h[--pos] = 2; --j; }
    }
    for (; i > 0; --i) h[--pos] = 1;
    for (; j > 0; --j) h[--pos] = 2;
    if (pos) hops.erase(hops.begin(), hops.begin() + static_cast<std::ptrdiff_t>(pos));
    return true;
}
inline bool bitpar_walk(const BitparScratch& s, const unsigned char* a, int m, const unsigned char* b, int n,
                        std::vector<unsigned char>& hops) {
    const std::size_t B = static_cast<std::size_t>(s.tr_B);
    return bitpar_walk(BitparTrace{s.tr.data(), s.tr_base.data(), s.tr_t0.data(), B, B, 0, s.tr_lo, s.tr_hi}, a, m, b, n, hops);
}

// SEVERAL PAIRS A PASS.  A short pair leaves most of a vector's lanes idle (L100: two
// blocks, in the four or eight lanes of one or two AVX2 vectors), and each trip waits on
// the step's own carry chain whatever the lanes hold.  So a pass can carry other pairs'
// blocks in the lanes one pair does not use: pair p's blocks sit in lanes lane0[p] ..,
// skewed among themselves as one problem's are; its first block takes +1 from above (the
// border) instead of the lane before it; every lane reads its own pair's match masks and
// column stream, and runs its own columns (its pair's band and length).  The words a pair's
// lanes hold are bitpar_band_scalar's for that pair alone, bit for bit, so its value and
// its trace are read as one problem's.  The level's kernel: bitpar_kernel_impl.inl
// (bitpar_multi_level); the caller: bitpar_precompute (simd_levels.cpp).
inline constexpr int kBitparMultiLanes = 16;    // two vectors of eight at most
struct BitparMulti {
    BitparScratch sc[kBitparMultiLanes];        // the pairs, prepared (bitpar_prepare with `extra`)
    int np = 0;                                 // pairs in the group; their blocks fill lanes 0 ..
    int m[kBitparMultiLanes], n[kBitparMultiLanes], w[kBitparMultiLanes], lane0[kBitparMultiLanes];
    long long d[kBitparMultiLanes];             // out: each pair's value at its width
    long long steps[kBitparMultiLanes];         // out: block steps
    PlacedVec<std::uint64_t> tr;                // out, with `trace`: 2 B words a trip from trip t0
    BitparMulti() {
        for (int p = 0; p < kBitparMultiLanes; ++p) sc[p].place(5 * p + 3);   // apart from each other, and from a single pass's
        const int l = bitpar_line(5);
        tr.place(l < 0 ? -1 : l);
    }
    std::size_t tr_B = 1;
    long long tr_t0 = 1;
    std::vector<std::uint64_t> zrow;            // an idle lane's masks and stream: zeros
    std::vector<unsigned char> zbs;
};
using bitpar_multi_fn = void (*)(BitparMulti&, int trace);
// The trace of pair p of a traced multi-pair pass.
inline BitparTrace bitpar_multi_trace(const BitparMulti& g, int p, const std::size_t* zero) {
    const int D = g.n[p] - g.m[p];
    return BitparTrace{g.tr.data(), zero, &g.tr_t0, ~std::size_t(0), g.tr_B, static_cast<std::size_t>(g.lane0[p]),
                       static_cast<long long>(std::min(0, D)) - g.w[p], static_cast<long long>(std::max(0, D)) + g.w[p]};
}

// The Global edit distance of a (m >= 1) and b (n >= 1), proved (see the head of the file).
// `w_out`: the half-width of the pass that proved it.  With `hops`: the path too (THE
// PATH), false in `walked` if its walk failed (never expected; the caller then runs its
// own fill).
// The first width: sqrt(min(m, n)) (at least 32) on a thread's first problem; after that
// the last problem's excess (d - |D|) per residue, plus an eighth (BitparScratch::rate):
// a batch of like pairs then proves in ONE pass.  A pass that does not prove gives the
// width of one that must (d_w - |D| <= 2 w' for w' = ceil((d_w - |D|) / 2), and a wider
// band's distance is no larger).  The trace rides on the pass expected to prove -- a
// predicted first pass, any second one -- and any band of at least ceil((d - |D|) / 2)
// holds every optimal path, so the path does not depend on which pass carried it; only
// a first pass that proves unpredicted is followed by a traced one, at that least width.
// The width moves time only: distance and path are the same at every prediction.
inline long long bitpar_distance(BitparScratch& s, const unsigned char* a, int m, const unsigned char* b, int n,
                                 bitpar_pass_fn pass, int* w_out = nullptr, long long* blocks = nullptr,
                                 std::vector<unsigned char>* hops = nullptr, bool* walked = nullptr) {
    bitpar_prepare(s, a, m, b, n);
    const long long aD = std::abs(static_cast<long long>(n) - m);
    const int wcap = std::max(m, n), mn = std::min(m, n);
    const bool pred = s.rate >= 0;
    int w = std::max(32, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(mn)))));
    if (pred) w = std::max(8, static_cast<int>(std::ceil(s.rate * mn * 0.5625)) + 2);
    w = std::min(w, wcap);
    long long d;
    bool traced = false;
    for (int it = 0;; ++it) {
        const bool tr = hops && (pred || it > 0);
        d = pass(s, m, n, w, blocks, tr ? 1 : 0);
        if (d <= aD + 2LL * w || w >= wcap) { traced = tr; break; }
        w = static_cast<int>(std::min<long long>((d - aD + 1) / 2, wcap));
    }
    s.rate = static_cast<double>(d - aD) / mn;
    if (w_out) *w_out = w;
    if (hops) {
        bool ok = true;
        if (!traced) {
            const int wt = static_cast<int>(std::min<long long>((d - aD + 1) / 2, wcap));
            ok = pass(s, m, n, wt, blocks, 1) == d;
        }
        ok = ok && bitpar_walk(s, a, m, b, n, *hops);
        if (walked) *walked = ok;
    }
    return d;
}
