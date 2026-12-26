// ── int16 score-only with a proof, REBASED: the scan kernel past the int16 range ───
//
// #include'd once per ISA level inside the level namespace (level_common.inc, the band
// unit: the last unit of the layout, so that these kernels move no other unit's code).
//
// score16_scan (score16_kernel_impl.inl) keeps every value as it is, so it serves only
// problems whose values fit int16 as they stand: Global / Glocal with a gain bound
// G <= 32766, Local with a score < 32767.  BLOSUM62 leaves that at ~L5800 (Global), DNA
// 2 / -4 at ~L16000.  But the recurrence is shift-invariant: subtracting one constant from
// every value of a row (H and the X carried to the next row) subtracts it from every later
// value.  So this kernel keeps a BASE B (true value = stored value + B) and moves it every
// few dozen rows so that the row's largest value sits just under the top of the range.
// What must fit int16 is then the SPREAD of values within a row, not their size.
//
// Blocks.  Rows are cut into blocks of at most job.rebase rows (64) whose residues can
// gain at most kRbGain together (g = the sum of rmax(a_i) over the block, rmax(c) the
// largest non-negative score in letter c's row of the matrix; only a diagonal move gains,
// and the one into row i gains at most rmax(a_i)), and over which the row maximum can
// fall by at most kRbDrop (a row's largest value is at most min(go_b + ge_b, the largest
// mismatch) under the previous row's: its cell has a vertical and, short of the last
// column, a diagonal successor) -- so that the base follows a falling score as well as a
// rising one (harsh penalties under small matches: without it a block of 64 rows could
// sink below the range it was placed in).  Before a block's first row the previous row's
// largest stored H (padding and the column-0 border included) is moved to kRbTop - g, by a
// saturating subtraction of one constant from the H and X rows.  Hence
//   (top)  no value of the block exceeds kRbTop: NO add ever saturates at the top.
// (X <= H of the same column, F <= H of the same row, the borders decline.)
//
// The proof.  S the stored value read in true units (S + B), V the exact one.  Every
// operation is a saturating add / subtract or a max, all monotone, and by (top) the only
// saturation is at the bottom, which RAISES a value: S(c) >= V(c) everywhere.  A value
// that was raised (or derives from one) is bounded: with
//   L(0) = B_0 - 32768,   L(r) = max(L(r-1) + rmax(a_r), B_r - 32768)
// (B_r the base of row r's block), S(c) <= max(V(c), L(r)) for every cell c of row r --
// a bottom clamp in row r yields exactly B_r - 32768, a value bounded by L(r-1) gains at
// most rmax(a_r) on its way into row r and nothing along it, and a rebase's own clamps
// are the new block's B - 32768.  L never decreases.  The same value is also bounded from
// B's side: its path's diagonals take distinct residues of B, so it gains at most
// GB = sum_j cmax(b_j) in all (job.gain, the caller's), and with Bmax the largest base so
// far, S(c) <= max(V(c), Bmax - 32768 + GB).  The kernel tests against the smaller of the
// two, L*(m) = min(L(m), Bmax - 32768 + GB) -- what lets a Global pair of very different
// lengths through, whose rows keep "gaining" on A's side long after B is used up.  So:
//   * Global: the end cell's S > L*(m)  =>  S <= V, hence S == V.
//   * Glocal: the largest S of row m > L*(m): that cell is exact and every other V <= S.
//   * Local: the largest S over all rows > L*(m) >= L*(its row): the same argument.  (The
//     free start, true 0, is stored as 0 - B clamped: an over-estimate bounded by L.)
// Else `overflow`, and the caller runs the wide kernel: the score is always the int32 /
// int64 kernel's integer.
//
// Preconditions (the caller's): those of score16_entry's scan (gaps >= 0, go + ge <= 32767
// a side, seg * ge_a <= 32767, substitutions within int16) and every rmax <= kRbRowGain.

#ifndef NWGRAD_LEVEL_NS
#  error "score16_rebase_impl.inl must be included inside a level namespace by a level TU"
#endif

#include "score16_simd.inl"

inline constexpr int kRbTop = 32765;       // the largest stored value a block may reach
inline constexpr int kRbGain = 4096;       // a block's gain budget (rows are added while they fit)
inline constexpr int kRbDrop = 8192;       // ... and how far its row maximum may fall
inline constexpr int kRbRowGain = 8191;    // the largest rmax a problem may have (score16_rebase_max_row_gain)

template <bool Local, bool Glocal, bool Sym>
static void score16_rebase(Score16Job& job) {
    using V = stdx::native_simd<int16_t>;
    constexpr int W = static_cast<int>(V::size());
    constexpr int16_t NINF = std::numeric_limits<int16_t>::lowest();
    const int m = job.m, n = job.n, nalpha = job.nalpha;
    const int seg = (n + W - 1) / W;
    const std::size_t sw = static_cast<std::size_t>(seg) * W;
    const unsigned char* a = job.a;
    const unsigned char* b = job.b;
    const int max_rows = job.rebase > 0 ? job.rebase : 1;

    std::vector<int16_t>& sc = *job.scratch;
    const std::size_t need = static_cast<std::size_t>(nalpha + 3) * sw + 64;
    if (sc.size() < need) sc.resize(need);
    int16_t* base = reinterpret_cast<int16_t*>((reinterpret_cast<std::uintptr_t>(sc.data()) + 63) & ~std::uintptr_t(63));
    int16_t* prof = base;
    int16_t* Hp = prof + static_cast<std::size_t>(nalpha) * sw;
    int16_t* Hc = Hp + sw;
    int16_t* X = Hc + sw;

    bool used[256] = {};
    int rmax[256] = {};
    int worst = 0;            // the largest mismatch penalty of a used row
    for (int i = 0; i < m; ++i) used[a[i]] = true;
    for (int c = 0; c < nalpha; ++c) {
        if (!used[c]) continue;
        const int16_t* row = job.blk + static_cast<std::size_t>(c) * nalpha;
        for (int d = 0; d < nalpha; ++d) { rmax[c] = std::max(rmax[c], int(row[d])); worst = std::max(worst, -int(row[d])); }
        if (rmax[c] > kRbRowGain) { job.overflow = 1; job.score = 0; return; }
        int16_t* p = prof + static_cast<std::size_t>(c) * sw;
        for (int s = 0; s < seg; ++s)
            for (int l = 0; l < W; ++l) {
                const int j = l * seg + s;
                p[static_cast<std::size_t>(s) * W + l] = j < n ? row[b[j]] : int16_t(0);
            }
    }
    const int goe_a = int(job.go_a) + job.ge_a, goe_b = int(job.go_b) + job.ge_b;
    auto sat16 = [](int v) { return static_cast<int16_t>(std::max(v, -32768)); };

    // The block starting at row i0: its end (exclusive) and its gain.
    const int drop = std::min(goe_b, worst);            // a row's maximum falls by at most this
    const int drop_rows = drop > 0 ? std::max(1, kRbDrop / drop) : max_rows;
    const int cap_rows = std::min(max_rows, drop_rows);
    auto block = [&](int i0, int& i1) {
        int g = 0, r = i0;
        while (r <= m && r - i0 < cap_rows && (r == i0 || g + rmax[a[r - 1]] <= kRbGain)) g += rmax[a[r - 1]], ++r;
        i1 = r;
        return g;
    };
    int next;                                           // the next block's first row
    long long B = -static_cast<long long>(kRbTop - block(1, next));   // row 0's largest true value is 0
    long long L = B - 32768;
    long long Bmax = B;                                 // the largest base so far
    // A true value in the current base (never above the top: see (top)).
    auto stv = [&](long long t) {
        return static_cast<int16_t>(std::clamp<long long>(t - B, -32768, 32767));
    };
    auto h0t = [&](int i) -> long long {                // column 0 of row i, true
        if (Local || i == 0) return 0;
        return -(static_cast<long long>(job.go_b) + static_cast<long long>(i) * job.ge_b);
    };
    for (int s = 0; s < seg; ++s)
        for (int l = 0; l < W; ++l) {
            const int j = l * seg + s;   // column j + 1
            const std::size_t k = static_cast<std::size_t>(s) * W + l;
            if constexpr (Local || Glocal) Hp[k] = stv(0);
            else Hp[k] = j < n ? stv(-(static_cast<long long>(job.go_a) + static_cast<long long>(j + 1) * job.ge_a)) : NINF;
            X[k] = sat16(int(Hp[k]) - goe_b);
        }

    const V vgoeA(static_cast<int16_t>(goe_a)), vgeA(job.ge_a);
    const V vgoeB(static_cast<int16_t>(goe_b)), vgeB(job.ge_b);
    const V vhop(static_cast<int16_t>(seg * int(job.ge_a)));   // <= 32767: the caller's test
    const V vninf(NINF);
    V vzero(stv(0));          // Local: the free start in the current base
    V vmax = vninf;           // Local: the block's largest H
    long long best = std::numeric_limits<long long>::lowest();   // Local: over the finished blocks, true
    const auto ld = [](const int16_t* p) { V v; v.copy_from(p, stdx::vector_aligned); return v; };
    const auto st = [](int16_t* p, const V& v) { v.copy_to(p, stdx::vector_aligned); };
    const auto hmax = [](const V& v) { int r = v[0]; for (int l = 1; l < W; ++l) r = std::max(r, int(v[l])); return r; };

    for (int i = 1; i <= m; ++i) {
        if (i == next) {
            // Rebase: the previous row's largest stored value goes to kRbTop - (this block's gain).
            V hm = vninf;
            for (int s = 0; s < seg; ++s) hm = stdx::max(hm, ld(Hp + static_cast<std::size_t>(s) * W));
            const int ms = std::max(hmax(hm), int(stv(h0t(i - 1))));
            if constexpr (Local) { best = std::max(best, hmax(vmax) + B); vmax = vninf; }
            long long c = static_cast<long long>(ms) - (kRbTop - block(i, next));
            B += c;
            while (c != 0) {
                const long long step = std::clamp<long long>(c, -32767, 32767);
                const V vs(static_cast<int16_t>(step));
                for (int s = 0; s < seg; ++s) {
                    const std::size_t k = static_cast<std::size_t>(s) * W;
                    st(Hp + k, i16p_subs(ld(Hp + k), vs));
                    st(X + k, i16p_subs(ld(X + k), vs));
                }
                c -= step;
            }
            L = std::max(L, B - 32768);
            Bmax = std::max(Bmax, B);
            vzero = V(stv(0));
        }
        L += rmax[a[i - 1]];
        const int16_t* P = prof + static_cast<std::size_t>(a[i - 1]) * sw;
        const int16_t left = stv(h0t(i));
        V vH = i16p_shift_in(ld(Hp + static_cast<std::size_t>(seg - 1) * W), stv(h0t(i - 1)));
        V vT = vninf;   // each lane's own F, running down its segments
        for (int s = 0; s < seg; ++s) {
            const std::size_t k = static_cast<std::size_t>(s) * W;
            V h = i16p_adds(vH, ld(P + k));
            vH = ld(Hp + k);
            h = stdx::max(h, ld(X + k));
            if constexpr (Local) h = stdx::max(h, vzero);
            st(Hc + k, h);
            vT = stdx::max(i16p_subs(vT, vgeA), i16p_subs(h, vgoeA));
        }
        // The F entering each lane's first segment.
        V vC = i16p_shift_in(vT, sat16(int(left) - goe_a));
        for (int q = 1; q < W; ++q) vC = stdx::max(vC, i16p_shift_in(i16p_subs(vC, vhop), NINF));
        V vF = vC;
        for (int s = 0; s < seg; ++s) {
            const std::size_t k = static_cast<std::size_t>(s) * W;
            const V h = stdx::max(ld(Hc + k), vF);
            st(Hc + k, h);
            if constexpr (Local) vmax = stdx::max(vmax, h);
            const V hoB = i16p_subs(h, vgoeB);
            const V hoA = Sym ? hoB : i16p_subs(h, vgoeA);
            st(X + k, stdx::max(i16p_subs(ld(X + k), vgeB), hoB));
            vF = stdx::max(i16p_subs(vF, vgeA), hoA);
        }
        std::swap(Hp, Hc);
    }

    long long score;
    if constexpr (Local) {
        score = std::max(best, hmax(vmax) + B);
    } else if constexpr (Glocal) {
        int sm = stv(h0t(m));
        for (int s = 0; s < seg; ++s)
            for (int l = 0; l < W; ++l)
                if (l * seg + s < n) sm = std::max(sm, int(Hp[static_cast<std::size_t>(s) * W + l]));
        score = sm + B;
    } else {
        const int j = n - 1;
        score = Hp[static_cast<std::size_t>(j % seg) * W + j / seg] + B;
    }
    const bool fits = score > std::numeric_limits<int>::lowest() && score < std::numeric_limits<int>::max();
    L = std::min(L, Bmax - 32768 + static_cast<long long>(job.gain));   // B's side of the bound
    job.overflow = (score > L && fits) ? 0 : 1;
    job.score = fits ? static_cast<int>(score) : 0;
}

// The registered entry (LevelKernels::score_i16r): job.rebase = the most rows a block may
// hold (> 0); job.gain = GB, the sum of cmax(b_j) (>= 0, capped at INT_MAX).  Linear gaps
// run it with zero opens.
static void score16_rebase_entry(Score16Job& job) {
    const bool sym = job.go_a == job.go_b && job.ge_a == job.ge_b;
    if (job.local == 1)      { if (sym) score16_rebase<true, false, true>(job);  else score16_rebase<true, false, false>(job); }
    else if (job.local == 2) { if (sym) score16_rebase<false, true, true>(job);  else score16_rebase<false, true, false>(job); }
    else                     { if (sym) score16_rebase<false, false, true>(job); else score16_rebase<false, false, false>(job); }
}
