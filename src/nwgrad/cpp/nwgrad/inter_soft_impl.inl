// ── Inter-pair soft (scaled forward-backward), one instantiation per ISA level ──
//
// Included by level_common.inc after inter_kernel_impl.inl (uses IW, ivd, ivl, ivmax,
// ivsel).  See InterSoftJob in simd_levels.hpp for the contract.
//
// The soft counterpart of inter_fill_entry: W pairs at once, one per vector lane, all
// sharing B's length n, Full band.  Per lane it is exactly Aligner's scaled path
// (soft_pair_affine in soft_kernel_impl.inl: probability space, power-of-two row rescaling, gradient fused
// into the backward pass, the same lost-mass bound), so it is tolerance-equal to that
// path, not bit-equal: the soft path is not bit-exact by design.  Per-lane differences:
// each lane rescales by its own exponent (one scalar ilogb per lane per row), and a lane
// whose A is shorter than the group's longest carries zero backward mass in the rows
// past its end, so those rows contribute nothing.  The match counts are accumulated per
// B letter through lane masks (no scatter); nalpha <= 8, as for the Viterbi fill.

#ifndef NWGRAD_LEVEL_NS
#  error "inter_soft_impl.inl is included from a level TU (level_common.inc); not standalone"
#endif

// FMA contraction, for THESE functions only.  The build compiles everything with
// -ffp-contract=off because the Viterbi/hard kernels' bit-exactness across levels
// depends on it; the soft path is tolerance-tested and may fuse (so on avx2/avx512/neon
// each a*b + c here is one rounding, on sse2 two).  gcc: the optimize attribute on the
// function; clang: the scoped pragma at the top of the body (clang ignores the
// attribute).  Lambdas inside are separate functions and keep the global setting.
#if defined(__clang__)
#  define NWGRAD_SOFT_FMA_FN
#  define NWGRAD_SOFT_FMA_BODY _Pragma("clang fp contract(fast)")
#elif defined(__GNUC__) && defined(__aarch64__)
// gcc on AArch64 also unrolls: it ran the per-lane scalar loops (the protein weight
// gather, the match-count scatter) one element per trip, where clang unrolls them.
#  define NWGRAD_SOFT_FMA_FN __attribute__((optimize("fp-contract=fast", "unroll-loops")))
#  define NWGRAD_SOFT_FMA_BODY
#elif defined(__GNUC__)
#  define NWGRAD_SOFT_FMA_FN __attribute__((optimize("fp-contract=fast")))
#  define NWGRAD_SOFT_FMA_BODY
#else
#  define NWGRAD_SOFT_FMA_FN
#  define NWGRAD_SOFT_FMA_BODY
#endif

// Ragged B (J.nb, Rag): a lane's columns past its own length get no letter (weight 0)
// and every forward and backward cell there is masked to 0, so they add nothing to
// its row sums, maxima or gradient sums; Global starts its backward at (m, n_l) and
// reads Z there.  Rag = false compiles none of it.
// No thread_local scratch in these kernels: every buffer is carved from the caller's
// J.scratch (inter_soft_scratch).  With static thread_local std::vectors here, every
// inter-pair soft call aborted on macOS (spot, M1, gcc 16.2: gcc implements thread_local
// there as emulated TLS), whether the vectors were declared in the kernels or behind
// accessor functions; one such run first grew to 5.6 GB.  Linux was unaffected.  The
// mechanism is unproven — removing the thread_locals is what was verified.

// One instantiation per soft type SF (double: the original; float: twice the lanes, half
// the scratch), the lane types from IVT<SF> -- free function templates, as the hard
// kernels: wrapped in a class template the double instantiation kept an accumulator on
// the stack in its column loop, 12 % more cycles for the same instructions (gcc 16, sse4).
// Outputs (log Z, counts, gaps) stay double.
#define NWGRAD_IS_LANES using ivd = typename IVT<SF>::v; using ivl = typename IVT<SF>::l; constexpr int IW = IVT<SF>::W; (void)IW

// The letter masks IW columns at a time (below): off on AArch64, where gcc builds the byte
// transpose lane by lane (as InterCommon's kMaskBlocks).
#if defined(__ARM_NEON)
inline constexpr bool kSoftMaskBlocks = false;
#else
inline constexpr bool kSoftMaskBlocks = true;
#endif
// The flushed products of a FINISHED row, counted from the stored rows and tables (as
// soft_kernel_impl.inl's sp_count_*, per lane): run by the float32 kernels only, for a
// row whose worst case (simd_levels.hpp, sp_loss_products_max) could eat into the
// tolerance.  lbv: the b of a flushed F̂·P intermediate; lcv: the flushed two-factor
// products (the four gap products and the match product).
// isp_ldexp(x, e) == std::ldexp(x, e), bit for bit: a product with an exact power of two rounds
// once, as ldexp does (and flushes as it does under FTZ/DAZ), and the power is built from its
// bits -- libc's scalbn was a call per row (~1-3 % of the per-pair float32 linear pass at
// AVX2, 2026-11-02).  Outside the normal exponent range, std::ldexp itself.
template <class SF>
static inline SF isp_ldexp(SF x, int e) noexcept {
    if constexpr (std::is_same_v<SF, float>) {
        if (e >= -126 && e <= 127) return x * std::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23);
    } else {
        if (e >= -1022 && e <= 1023) return x * std::bit_cast<double>(static_cast<uint64_t>(e + 1023) << 52);
    }
    return std::ldexp(x, e);
}
template <class SF>
static inline typename IVT<SF>::v is_flushed(typename IVT<SF>::v p, typename IVT<SF>::v a, typename IVT<SF>::v b) noexcept {
    NWGRAD_IS_LANES;
    const ivd z = {}, one = z + SF(1);
    return ivsel((p == z) & (a > z) & (b > z), one, z);
}
template <class SF>
static inline void is_count_affine(const typename IVT<SF>::v* fM, const typename IVT<SF>::v* fX, const typename IVT<SF>::v* fY,
                                   const typename IVT<SF>::v* qM, const typename IVT<SF>::v* qX, const typename IVT<SF>::v* qY,
                                   const typename IVT<SF>::v* Ec, const typename IVT<SF>::v* cM, const typename IVT<SF>::v* cX,
                                   const typename IVT<SF>::v* cY, int n, typename IVT<SF>::v& lbv, typename IVT<SF>::v& lcv) noexcept {
    NWGRAD_IS_LANES;
    const ivd z = {};
    for (int j = n; j >= 1; --j) {
        const ivd mv = cM[j], xv = cX[j], y = cY[j];
        const ivd ax = fX[j], ay = fY[j], ao = fM[j - 1] + fX[j - 1], aob = qM[j] + qY[j];
        lcv += is_flushed<SF>(ax * xv, ax, xv) + is_flushed<SF>(ay * y, ay, y) + is_flushed<SF>(ao * y, ao, y) + is_flushed<SF>(aob * xv, aob, xv);
        const ivd qs = qM[j - 1] + qX[j - 1] + qY[j - 1], t1 = qs * Ec[j];
        lbv += ivsel((qs > z) & (t1 == z), mv, z);
        lcv += is_flushed<SF>(t1 * mv, t1, mv);
    }
}
template <class SF>
static inline void is_count_linear(const typename IVT<SF>::v* f, const typename IVT<SF>::v* q, const typename IVT<SF>::v* Ec,
                                   const typename IVT<SF>::v* cur, int n, int kmin, bool prev,
                                   typename IVT<SF>::v& lbv, typename IVT<SF>::v& lcv) noexcept {
    NWGRAD_IS_LANES;
    const ivd z = {};
    for (int j = n; j >= 0; --j) {
        const ivd b = cur[j];
        if (j >= 1) lcv += is_flushed<SF>(f[j - 1] * b, f[j - 1], b);
        if (prev) {
            if (j >= kmin) lcv += is_flushed<SF>(q[j] * b, q[j], b);
            if (j >= 1) {
                const ivd t1 = q[j - 1] * Ec[j];
                lbv += ivsel((q[j - 1] > z) & (t1 == z), b, z);
                lcv += is_flushed<SF>(t1 * b, t1, b);
            }
        }
    }
}

// Tracked lanes (J.rs): weight f (0 oa, 1 ea, 2 ob, 3 eb) of DP row i, per lane — each
// lane's own row, clamped to its last row past its A (rows it computes and ignores).
template <class SF>
static inline typename IVT<SF>::v isj_w(const InterSoftJobT<SF>& J, int i, int f) noexcept {
NWGRAD_IS_LANES;
return ivlanes<ivd, IW>([&](int l) {
    const int r = i <= J.m[l] ? i : J.m[l];
    return J.rw[l][4 * r + f];
});
}
// The row of J.es lane l reads at DP row i (tracked: its stacked row; row 0 past its A).
template <bool Tr, class SF>
static inline size_t isj_row(const InterSoftJobT<SF>& J, int l, int i) noexcept {
if (i > J.m[l]) return 0;
if constexpr (Tr) return J.rs[l][i - 1];
else              return J.a[l][i - 1];
}


// ---------------------------------------------------------------------------------------
// Alphabets over 8 letters BY ROWS (J.big: untracked lanes, up to 32 letters).
// The kernels below gathered each row's weights lane-cell by lane-cell (fill_E: a byte
// load, an indexed load and a strided store per cell) and, after each backward row, added
// the row's match posteriors into the counts through B's letters (gr[b[j]] += t[j] * f: a
// keyed scalar add into memory per cell): on protein L60, float32, AVX2 those two loops
// held ~15 % and ~22 % of the affine kernel's samples (nighthaven, perf, 2026-12-31).
// With the extra scratch (inter_soft_big_scratch):
//  - Q, a per-letter weight profile, built once a group as the hard kernels' is
//    (InterCommon::build_profile_by_letter): the lanes' B codes end to end, one row lookup
//    per letter any lane's A uses.  A row's weights are then IW contiguous profile rows
//    transposed into the column vectors.
//  - R, the match posteriors summed per (lane, letter of A) ALONG j: a row's t vectors are
//    transposed back into lane rows and added, times the row's factor, to the lane's row
//    for its letter -- vector adds, in double as the counts are.  Only at the end does each
//    lane's R go through B's letters into the counts: one keyed add per (letter, column)
//    instead of one per (row, column).
// The sums are the same terms in another order: within the soft path's tolerances (it is
// not bit-exact by contract).  Without J.big, tracked, or past 32 letters: the old loops.
template <class SF>
struct IsBigRows {
    SF* Q = nullptr;        // letter u's block of IW * np weights, lane l at + l * np
    double* R = nullptr;    // row (l * nalpha + c) of np: lane l, A letter c
    int* lu = nullptr;      // letter -> its block of Q
    uint32_t am[IVT<SF>::W];   // per lane: the letters its A holds
    int np = 0;             // n rounded up to whole blocks of IW columns
};
template <class SF, bool Rag>
[[gnu::noinline]] static bool is_big_setup(const InterSoftJobT<SF>& J, IsBigRows<SF>& G) noexcept {
    NWGRAD_IS_LANES;
    const int na = J.nalpha, n = J.n;
    if (!J.big || na > 32) return false;
    const int np = (n + IW - 1) / IW * IW;
    const size_t blk = static_cast<size_t>(IW) * np;
    G.np = np;
    G.R = reinterpret_cast<double*>(J.big);
    G.Q = reinterpret_cast<SF*>(G.R + static_cast<size_t>(IW) * na * np);
    unsigned char* idx = reinterpret_cast<unsigned char*>(G.Q + static_cast<size_t>(na) * blk);
    G.lu = reinterpret_cast<int*>(idx + (blk + 63) / 64 * 64);
    uint32_t uni = 0;
    for (int l = 0; l < IW; ++l) {
        uint32_t mk = 0;
        const unsigned char* al = J.a[l];
        for (int i = 0; i < J.m[l]; ++i) mk |= uint32_t(1) << al[i];
        G.am[l] = mk;
        uni |= mk;
        if (J.m[l] < J.M) uni |= 1u;   // the rows past a shorter A read letter 0's weights
        const int nl = Rag ? J.nb[l] : n;
        unsigned char* d = idx + static_cast<size_t>(l) * np;
        if (nl > 0) std::memcpy(d, J.b[l], static_cast<size_t>(nl));   // an empty B may be a null pointer
        if (np > nl) std::memset(d + nl, 0, static_cast<size_t>(np - nl));
        for (int c = 0; c < na; ++c)
            if ((mk >> c) & 1u) std::memset(G.R + (static_cast<size_t>(l) * na + c) * np, 0, static_cast<size_t>(np) * sizeof(double));
    }
    int u = 0;
    for (int c = 0; c < na; ++c) {
        G.lu[c] = -1;
        if (!((uni >> c) & 1u)) continue;
        SF* q = G.Q + static_cast<size_t>(u) * blk;
        striped_profile_row_idx(q, J.es + static_cast<size_t>(c) * na, idx, blk, na);
        for (int l = 0; l < IW; ++l) {   // past a lane's B: weight 0, as fill_E pads
            const int nl = Rag ? J.nb[l] : n;
            for (int j = nl; j < np; ++j) q[static_cast<size_t>(l) * np + j] = 0;
        }
        G.lu[c] = u++;
    }
    return true;
}
// Row i's weights E[1..n] (E[0], E[n+1] are the caller's).
template <class SF>
[[gnu::noinline]] static void is_big_fill_E(const InterSoftJobT<SF>& J, const IsBigRows<SF>& G, int i,
                                            typename IVT<SF>::v* E) noexcept {
    NWGRAD_IS_LANES;
    const int n = J.n, np = G.np;
    const size_t blk = static_cast<size_t>(IW) * np;
    const SF* src[IW];
    for (int l = 0; l < IW; ++l)
        src[l] = G.Q + static_cast<size_t>(G.lu[isj_row<false>(J, l, i)]) * blk + static_cast<size_t>(l) * np;
    ivd* const e = E + 1;
    for (int jb = 0; jb < n; jb += IW) {
        ivd r[IW];
        for (int l = 0; l < IW; ++l) std::memcpy(&r[l], src[l] + jb, sizeof(ivd));
        ivtranspose<ivd, IW>(r);
        const int cnt = n - jb < IW ? n - jb : IW;   // the last block: nothing past column n
        for (int t = 0; t < cnt; ++t) e[jb + t] = r[t];
    }
}
template <class SF, std::size_t... K>
[[gnu::always_inline]] static inline void is_big_acc_half(double* d, typename IVT<SF>::v r, double f,
                                                          std::index_sequence<K...>) noexcept {
    constexpr int H = sizeof...(K);
    typedef SF sh __attribute__((vector_size(H * sizeof(SF))));
    typedef double dh __attribute__((vector_size(H * sizeof(double))));
    const sh lo = __builtin_shufflevector(r, r, static_cast<int>(K)...);
    const sh hi = __builtin_shufflevector(r, r, static_cast<int>(H + K)...);
    dh a, b;
    std::memcpy(&a, d, sizeof(dh)); std::memcpy(&b, d + H, sizeof(dh));
    a += __builtin_convertvector(lo, dh) * f;
    b += __builtin_convertvector(hi, dh) * f;
    std::memcpy(d, &a, sizeof(dh)); std::memcpy(d + H, &b, sizeof(dh));
}
// Row i's match posteriors (trow[1..n], pre-rescale; f[l] the lane's factor) into R.
template <class SF>
[[gnu::noinline]] static void is_big_add_row(const InterSoftJobT<SF>& J, const IsBigRows<SF>& G, int i,
                                             const typename IVT<SF>::v* trow, const double* f) noexcept {
    NWGRAD_IS_LANES;
    const int n = J.n, np = G.np, na = J.nalpha;
    double* dst[IW];
    for (int l = 0; l < IW; ++l)
        dst[l] = (i <= J.m[l]) ? G.R + (static_cast<size_t>(l) * na + J.a[l][i - 1]) * np : nullptr;
    const ivd z = {};
    for (int jb = 0; jb < n; jb += IW) {
        ivd r[IW];
        for (int t = 0; t < IW; ++t) r[t] = (jb + t < n) ? trow[1 + jb + t] : z;
        ivtranspose<ivd, IW>(r);
        for (int l = 0; l < IW; ++l) {
            if (!dst[l]) continue;
            // IW doubles are two registers: in halves (as one 2 * IW-double vector gcc split
            // the convert and the add into pieces through the stack, 1.5x the old time).
            is_big_acc_half<SF>(dst[l] + jb, r[l], f[l], std::make_index_sequence<IW / 2>{});
        }
    }
}
// R through each lane's B letters into the counts.
template <class SF, bool Rag>
[[gnu::noinline]] static void is_big_finish(const InterSoftJobT<SF>& J, const IsBigRows<SF>& G) noexcept {
    NWGRAD_IS_LANES;
    const int na = J.nalpha, n = J.n, np = G.np;
    const size_t nn = static_cast<size_t>(na) * na;
    for (int l = 0; l < IW; ++l) {
        const unsigned char* bl = J.b[l];
        const size_t nl = static_cast<size_t>(Rag ? J.nb[l] : n);
        for (int c = 0; c < na; ++c) {
            if (!((G.am[l] >> c) & 1u)) continue;
            double* gr = J.counts + l * nn + static_cast<size_t>(c) * na;
            const double* rr = G.R + (static_cast<size_t>(l) * na + c) * np;
            for (size_t j = 0; j < nl; ++j) gr[bl[j]] += rr[j];
        }
    }
}

// Tr: tracked lanes (J.rs, J.rw) — each lane's rows and weights its own, and every
// output per row (InterSoftJob).
template <class SF, bool Rag, bool Tr = false>
NWGRAD_SOFT_FMA_FN static void inter_soft_affine(InterSoftJobT<SF>& J) noexcept {
NWGRAD_SOFT_FMA_BODY
NWGRAD_IS_LANES;
const int n = J.n, M = J.M, na = J.nalpha;
// Row strides, in vectors: the forward tables' (n + 1 columns) and the weights' / rolling
// rows' (n + 2).  With 32-byte vectors (AVX2) both are rounded up to an even count, i.e.
// rows of whole 64-byte lines (inter_soft_scratch allows the extra vector a row).  With a
// stride of an odd number of 32-byte vectors, successive rows begin at alternating halves
// of a line, and the pass ran 8-19 % slower: nighthaven, same instructions (25.5 a cell),
// 8.0 against 7.1 cycles, twice the store-buffer stalls (resource_stalls.sb 2.4 against 1.1
// a cell).  So every EVEN B length was the slow one (n + 1 odd), and odd lengths lost 8 % at
// 100 rows to the other stride.  Padded: double 22 x 50 555 -> 638 Mcell/s, 100 x 100
// 460 -> 538; float32 830 -> 889, 786 -> 898; with a busy core elsewhere and at 6 threads
// the same.  Mechanism beyond the counters: not identified.
// NOT at 128 bits (4 vectors a line): rounding to 4 gained 1-6 % on an Alder Lake forced to
// sse4 and LOST up to 30 % on a Piledriver (wloczykij) wherever the stride became a
// multiple of 256 bytes (n = 60-62: 0.70-0.76; n = 94: 0.92) -- rows a multiple of four
// lines apart collide in its 4-way 16 KB L1 (cf. spread_rows, dp_buffer.hpp).  At 512 bits
// every stride is whole lines already.  The linear pass (one table) showed nothing either
// way and keeps its strides.
constexpr int kLineVecs = sizeof(ivd) == 32 ? 2 : 1;
const int st = (n + 1 + kLineVecs - 1) / kLineVecs * kLineVecs;
const int w2 = (n + 2 + kLineVecs - 1) / kLineVecs * kLineVecs;
// Glocal (align_mode 2): row 0 a free start (Local's row 0), column 0 Global's chain,
// no free start inside, Z = row m's sum, the backward seeded along row m.
const bool local = J.align_mode == 1, glocal = J.align_mode == 2;
const int kmin = (local || glocal) ? 1 : 0;   // Aligner::kGapTargetMinI (rows)
const int kmin0 = local ? 1 : 0;              // kGapTargetMinJ (column 0)
const ivd z = {}, one = z + SF(1);
ivd oa = z + J.oa, ea = z + J.ea, ob = z + J.ob, eb = z + J.eb;
if constexpr (Tr) { oa = isj_w(J, 0, 0); ea = isj_w(J, 0, 1); }
const SF DMIN = std::numeric_limits<SF>::min();
const SF DMAX = std::numeric_limits<SF>::max();

ivd* FM = reinterpret_cast<ivd*>(J.scratch);
ivd* FX = FM + static_cast<size_t>(M + 1) * st;
ivd* FY = FX + static_cast<size_t>(M + 1) * st;
ivd* ER = FY + static_cast<size_t>(M + 1) * st;      // (M+1) rows of w2: weights per row
ivd* cM = ER + static_cast<size_t>(M + 1) * w2;
ivd* cX = cM + w2; ivd* cY = cX + w2; ivd* nM = cY + w2; ivd* nX = nM + w2;
ivd* tq = nX + w2; ivd* tq2 = tq + w2;
ivd* rs = tq2 + w2;                      // M+1 row sums (Local log Z)
ivd* mf = rs + (M + 1);                  // M+1 forward row maxima (stored units)
int* S = J.iscratch;                     // (M+1)*IW forward exponents

// Lane masks: column j's B residue == c.
// Alphabets over 8 letters (big): no letter masks — each row's weights are gathered
// per lane (fill_E) and the match contributions kept per cell (trow), added into the
// counts per lane after the row.  nm = the letters accumulated through masks.
const bool big = na > 8;
const int nm = big ? 0 : na;
// The tail of the scratch (inter_soft_scratch: 11 rows past mf): letter masks (8
// rows max), ragged column masks (2), the gathered match row (1).
ivl* eqm = reinterpret_cast<ivl*>(mf + (M + 1));
ivl* cokv = eqm + static_cast<size_t>(w2) * 8;
ivl* endv = cokv + w2;
ivd* trow = reinterpret_cast<ivd*>(endv + w2);
(void)trow;
// Alphabets over 8 letters by rows (IsBigRows above), where the caller gave the scratch.
// Float lanes only (the caller gives J.big to no other pass): the double kernels broke even
// or lost with it, and stay free of its code.
constexpr bool kBigRows = !Tr && sizeof(SF) == sizeof(float);
IsBigRows<SF> BG;
bool bigrows = false;
if constexpr (kBigRows) { if (big) bigrows = is_big_setup<SF, Rag>(J, BG); }
double fbig[IW];
(void)fbig;
{
    int jb = 1;   // the first column not built yet
    if constexpr (kSoftMaskBlocks && IW >= 4) {
        // IW columns at a time: each lane's IW residues in one load, the block transposed in
        // registers (as InterCommon's bit masks), a compare per letter.  Whole blocks inside
        // every lane's B only; the rest lane by lane.  (The lane-by-lane build was 3 % of a
        // 22 x 50 float32 soft step's instructions at AVX2.)
        typedef unsigned char u8v __attribute__((vector_size(IW)));
        int nmin = n;
        if constexpr (Rag) for (int l = 0; l < IW; ++l) nmin = std::min(nmin, J.nb[l]);
        if (nm > 0)
        for (; jb + IW - 1 <= nmin; jb += IW) {
            u8v r[IW];
            for (int l = 0; l < IW; ++l) std::memcpy(&r[l], J.b[l] + (jb - 1), IW);
            ivtranspose<u8v, IW>(r);
            for (int t = 0; t < IW; ++t) {
                const ivl wv = __builtin_convertvector(r[t], ivl);
                ivl* e = eqm + static_cast<size_t>(jb + t) * na;
                for (int c = 0; c < nm; ++c) e[c] = (wv == c);
            }
        }
    }
    for (int j = jb; j <= n; ++j)
        for (int c = 0; c < nm; ++c) {
            ivl v;
            for (int l = 0; l < IW; ++l)
                v[l] = ((!Rag || j <= J.nb[l]) && J.b[l][j - 1] == c) ? -1 : 0;
            eqm[static_cast<size_t>(j) * na + c] = v;
        }
}
// Ragged: cok[j] = lanes whose B reaches column j; endc[j] = lanes whose B ends there.
const ivl* cok = nullptr; const ivl* endc = nullptr;
if constexpr (Rag) {
    for (int j = 0; j < w2; ++j)
        for (int l = 0; l < IW; ++l) {
            cokv[j][l] = j <= J.nb[l] ? -1 : 0;
            endv[j][l] = j == J.nb[l] ? -1 : 0;
        }
    cok = cokv; endc = endv;
}
(void)cok; (void)endc;
// ER[i][j] = exp(score(a_l[i-1], b_l[j-1]) / T) per lane; [0] = [n+1] = 0.  Built
// once per row in the forward pass, read again by the backward pass.
auto fill_E = [&](int i) {
    ivd* E = ER + static_cast<size_t>(i) * w2;
    E[0] = z; E[n + 1] = z;
    if (big) {
        if constexpr (kBigRows) { if (bigrows) { is_big_fill_E<SF>(J, BG, i, E); return; } }
        for (int l = 0; l < IW; ++l) {
            const SF* pr = J.es + isj_row<Tr>(J, l, i) * na;
            const unsigned char* bl = J.b[l];
            const int nl = Rag ? J.nb[l] : n;
            // Through a SF* into lane l, size_t-indexed: with ivd[j][l] and an int j,
            // gcc on AArch64 zero-extended j per element and spilled the unrolled indices.
            SF* el = reinterpret_cast<SF*>(E + 1) + l;
            for (size_t j = 0; j < static_cast<size_t>(nl); ++j) el[j * IW] = pr[bl[j]];
            for (int j = nl + 1; j <= n; ++j) E[j][l] = 0.0;
        }
        return;
    }
    ivd P[8];
    size_t ro[IW];   // each lane's row once; the vectors built in registers
    for (int l = 0; l < IW; ++l) ro[l] = isj_row<Tr>(J, l, i) * na;
    for (int c = 0; c < na; ++c)
        P[c] = ivlanes<ivd, IW>([&](int l) { return J.es[ro[l] + c]; });
    // The letter loop with a compile-time trip count for DNA/RNA (na = 4): clang left
    // the runtime-na loop rolled, P[] on the stack (10 instructions a letter).
    auto cols = [&](auto NAc) {
        constexpr int NA = decltype(NAc)::value;
        const int nn = NA > 0 ? NA : na;
        for (int j = 1; j <= n; ++j) {
            ivd s = z;
            const ivl* mk = eqm + static_cast<size_t>(j) * nn;
            for (int c = 0; c < nn; ++c) s = (ivd)((ivl)s | (ivl)ivand0(mk[c], P[c]));   // one letter a lane
            E[j] = s;
        }
    };
    if (na == 4) cols(std::integral_constant<int, 4>{});
    else         cols(std::integral_constant<int, 0>{});
};
// LAZY rescale.  A lane is rescaled only when its row max leaves [2^-256, 2^256]
// (or is exactly 0: nothing to do); kv[l] receives the exponent removed (0 when
// none), mx (in/out) the lane max in stored units after any rescale.  The lost-mass
// bound below uses those actual maxima, so skipping rescales costs no rigour.
int kv[IW];
bool bad[IW];
for (int l = 0; l < IW; ++l) bad[l] = false;
// mx by value, returned: taken by reference its address escaped whenever clang did not
// inline the lambda, and the row loops' running max then lived on the stack (a compare
// and a masked store per column, ~30 % of the DNA soft pass; clang PGO inlined it).
auto rescale = [&](ivd* r0, ivd* r1, ivd* r2, ivd* tot, ivd mx) -> ivd {
    ivd sc;
    bool any = false;
    for (int l = 0; l < IW; ++l) {
        int k = 0;
        const SF v = mx[l];
        if (!(v <= DMAX)) bad[l] = true;
        else if (v > 0.0 && (v > SoftRange<SF>::win || v < SF(1) / SoftRange<SF>::win)) k = std::ilogb(v);
        kv[l] = k;
        any |= (k != 0);
    }
    if (!any) return mx;
    for (int l = 0; l < IW; ++l) sc[l] = isp_ldexp(SF(1), -kv[l]);
    for (int j = 0; j <= n; ++j) { r0[j] *= sc; r1[j] *= sc; r2[j] *= sc; }
    if (tot) for (int j = 0; j <= n; ++j) tot[j] *= sc;
    return mx * sc;
};

// ── Forward ──
for (int j = 0; j <= n; ++j) { FM[j] = z; FX[j] = z; FY[j] = z; }
if (local || glocal) { for (int j = 0; j <= n; ++j) FM[j] = one; }
else {
    FM[0] = one;
    if (n >= 1) FY[1] = oa;
    for (int j = 2; j <= n; ++j) FY[j] = FY[j - 1] * ea;
}
if constexpr (Rag)
    for (int j = 0; j <= n; ++j) { FM[j] = ivand0(cok[j], FM[j]); FY[j] = ivand0(cok[j], FY[j]); }
for (int l = 0; l < IW; ++l) S[l] = 0;
{
    ivd s = z, mx = z;
    for (int j = 0; j <= n; ++j) { tq[j] = FM[j] + FX[j] + FY[j]; s += tq[j]; mx = ivmax(mx, tq[j]); }
    rs[0] = s; mf[0] = mx;
}
for (int i = 1; i <= M; ++i) {
    fill_E(i);
    const ivd* E = ER + static_cast<size_t>(i) * w2;
    const size_t ro = static_cast<size_t>(i) * st;
    ivd* rM = FM + ro; ivd* rX = FX + ro; ivd* rY = FY + ro;
    const ivd* pM = rM - st; const ivd* pX = rX - st; const ivd* pY = rY - st;
    ivd fr = z;
    if (local) for (int l = 0; l < IW; ++l) fr[l] = isp_ldexp(SF(1), -S[(i - 1) * IW + l]);
    if constexpr (Tr) { oa = isj_w(J, i, 0); ea = isj_w(J, i, 1); ob = isj_w(J, i, 2); eb = isj_w(J, i, 3); }
    ivd lm, lx, ly;
    if (local) { lm = fr; lx = z; ly = z; }
    else       { lm = z; ly = z; lx = (pM[0] + pY[0]) * ob + pX[0] * eb; }
    rM[0] = lm; rX[0] = lx; rY[0] = ly;
    ivd t0 = lm + lx + ly;
    tq2[0] = t0;
    ivd s = t0, mx = t0;
    // One fused column loop: the Y carry's latency hides under the M/X work.
    for (int j = 1; j <= n; ++j) {
        ivd mv = tq[j - 1] * E[j] + fr;
        ivd xv = (pM[j] + pY[j]) * ob + pX[j] * eb;
        ivd yv = (lm + lx) * oa + ly * ea;
        if constexpr (Rag) { mv = ivand0(cok[j], mv); xv = ivand0(cok[j], xv); yv = ivand0(cok[j], yv); }
        rM[j] = mv; rX[j] = xv; rY[j] = yv;
        lm = mv; lx = xv; ly = yv;
        const ivd t = mv + xv + yv;
        tq2[j] = t; s += t; mx = ivmax(mx, t);
    }
    std::swap(tq, tq2);
    mx = rescale(rM, rX, rY, tq, mx);
    for (int l = 0; l < IW; ++l) {
        S[i * IW + l] = S[(i - 1) * IW + l] + kv[l];
        if (kv[l]) s[l] = isp_ldexp(s[l], -kv[l]);
    }
    rs[i] = s; mf[i] = mx;
}

// ── Z = 2^ze · zr per lane ──
int ze[IW];
double izr[IW];
for (int l = 0; l < IW; ++l) {
    const int ml = J.m[l];
    double zr;
    if (glocal) {
        ze[l] = S[ml * IW + l];
        zr = rs[ml][l];
    } else if (!local) {
        const size_t o = static_cast<size_t>(ml) * st + (Rag ? J.nb[l] : n);
        ze[l] = S[ml * IW + l];
        zr = FM[o][l] + FX[o][l] + FY[o][l];
    } else {
        int e = S[l];
        for (int i = 1; i <= ml; ++i) e = std::max(e, S[i * IW + l]);
        ze[l] = e;
        zr = 0.0;
        for (int i = 0; i <= ml; ++i) zr += isp_ldexp(rs[i][l], S[i * IW + l] - e);
    }
    if (!(zr > 0.0) || !(zr <= static_cast<double>(DMAX))) { bad[l] = true; zr = 1.0; }
    // Normalize zr into [1, 2) so 1/zr and the ldexp factors stay in range.
    const int kz = std::ilogb(zr);
    zr = isp_ldexp(zr, -kz); ze[l] += kz;
    izr[l] = 1.0 / zr;
    J.logz[l] = std::log(zr) + ze[l] * 0.69314718055994530942;
}

// ── Backward, gradient fused ──
for (int j = 0; j < w2; ++j) { cM[j] = z; cX[j] = z; cY[j] = z; nM[j] = z; nX[j] = z; }
int Tn[IW];
double loss[IW], lossu[IW], g_oa[IW], g_ea[IW], g_ob[IW], g_eb[IW];   // lossu: the lost mass in units of MIN
for (int l = 0; l < IW; ++l) { Tn[l] = 0; loss[l] = lossu[l] = g_oa[l] = g_ea[l] = g_ob[l] = g_eb[l] = 0.0; }
const size_t nn = static_cast<size_t>(na) * na;
// Tracked: per lane and row (counts M*na, gaps (M+1)*4 per lane).
const size_t cstride = Tr ? static_cast<size_t>(M) * na : nn;
for (int l = 0; l < IW; ++l)
    for (size_t k = 0; k < cstride; ++k) J.counts[l * cstride + k] = 0.0;
if constexpr (Tr)
    for (size_t k = 0; k < static_cast<size_t>(IW) * (M + 1) * 4; ++k) J.gaps[k] = 0.0;

for (int i = M; i >= 0; --i) {
    ivl top;
    ivd init = z;
    for (int l = 0; l < IW; ++l) {
        top[l] = (i == J.m[l]) ? -1 : 0;
        if ((local && i <= J.m[l]) || (glocal && i == J.m[l])) init[l] = isp_ldexp(SF(1), -Tn[l]);
    }
    const ivd* En = (i < M) ? ER + static_cast<size_t>(i + 1) * w2 : nullptr;
    const size_t ro = static_cast<size_t>(i) * st;
    const ivd* fM = FM + ro; const ivd* fX = FX + ro; const ivd* fY = FY + ro;
    ivd obn = ob, ebn = eb;   // the move down into row i+1 (Tr: that row's)
    if constexpr (Tr) {
        oa = isj_w(J, i, 0); ea = isj_w(J, i, 1); ob = isj_w(J, i, 2); eb = isj_w(J, i, 3);
        if (i < M) { obn = isj_w(J, i + 1, 2); ebn = isj_w(J, i + 1, 3); }
    }
    const ivd* qM = fM - st; const ivd* qX = fX - st; const ivd* qY = fY - st;
    const ivd* Ec = ER + static_cast<size_t>(i) * w2;
    // ONE fused descending pass per row: carry-free part, the Y carry, the M/X gap
    // terms, AND every gradient sum.  The sums are linear in this row's backward
    // values, so they are taken before any rescale and the (rare) rescale is
    // applied to them afterwards.
    ivd c = z, mx = z;
    ivd sx = z, sy = z, so = z, sob = z, acc[8];
    for (int cc = 0; cc < nm; ++cc) acc[cc] = z;
    // soft_guide="posterior": each lane's row argmax of the posterior; the loop runs
    // right to left, so >= keeps the leftmost (as the per-pair kernel's first >).
    const bool post = J.gpost != nullptr;
    ivd pbv = z - SF(1), pbj = z, pyn = z;   // pyn: the Y posterior at j+1 (exit mass)
    // The cell, with what is fixed along a row a compile-time flag (Pc: the posterior guide
    // is wanted; Lc: j == n).  As runtime tests inside the column loop they kept the guide's
    // running vectors live through it, and gcc then held two of the four letter sums on the
    // stack (a load, an add and a store per column each, at AVX2's 16 registers).
    // always_inline, every one of these lambdas: left out of line (gcc did so with cellc, for
    // its cold callers), a closure's by-reference captures have their addresses taken and
    // live in memory in the hot loop too.
    using CT = std::true_type; using CF = std::false_type;
    auto cellc = [&](int j, auto Pc, auto Lc) __attribute__((always_inline)) {
        const ivd d = (En ? En[j + 1] * nM[j + 1] : z) + init;
        const ivd v = nX[j];
        ivd b1 = d + v * obn, b2 = d + v * ebn;
        if constexpr (Rag) {
            if (!local && !glocal) { const ivl e = top & endc[j]; b1 = ivsel(e, one, b1); b2 = ivsel(e, one, b2); }
        } else if constexpr (decltype(Lc)::value) {
            if (!local && !glocal) { b1 = ivsel(top, one, b1); b2 = ivsel(top, one, b2); }
        }
        const ivd h = c * oa;
        ivd y = b1 + ea * c;
        ivd mv = b1 + h, xv = b2 + h;
        if constexpr (Rag) { mv = ivand0(cok[j], mv); xv = ivand0(cok[j], xv); y = ivand0(cok[j], y); }
        cM[j] = mv; cX[j] = xv; cY[j] = y;
        c = y;
        mx = ivmax(mx, mv + xv + y);
        if constexpr (decltype(Pc)::value) {
            const ivd py = fY[j] * y;
            const ivd pv = fM[j] * mv + fX[j] * xv + py - pyn;
            pyn = py;
            const ivl up = pv >= pbv;
            pbv = ivsel(up, pv, pbv);
            pbj = ivsel(up, z + static_cast<SF>(j), pbj);
        }
        return std::make_pair(mv, xv);
    };
    auto cell = [&](int j) __attribute__((always_inline)) {   // the flags at run time: column 0, and row 0's columns
        if (post) return j == n ? cellc(j, CT{}, CT{}) : cellc(j, CT{}, CF{});
        return j == n ? cellc(j, CF{}, CT{}) : cellc(j, CF{}, CF{});
    };
    if (i >= 1) {
        // The per-letter sums at a compile-time trip count for nm = 4 (DNA/RNA), so
        // acc[0..3] can live in registers; with a runtime nm both compilers kept the
        // loop rolled over acc[] in memory, in the hottest loop of the pass.
        auto cols = [&](auto NMc, auto Pc) __attribute__((always_inline)) {
        constexpr int NM = decltype(NMc)::value;
        const int k = NM >= 0 ? NM : nm;
        auto col = [&](int j, auto Lc) __attribute__((always_inline)) {
            const auto [mv, xv] = cellc(j, Pc, Lc);
            const ivd y = c;
                sx += fX[j] * xv;
                sy += fY[j] * y;
                so += (fM[j - 1] + fX[j - 1]) * y;
                sob += (qM[j] + qY[j]) * xv;
                const ivd t = (qM[j - 1] + qX[j - 1] + qY[j - 1]) * Ec[j] * mv;
                if constexpr (NM < 0) { if (big) trow[j] = t; }   // (4 letters: never big)
                const ivl* mk = eqm + static_cast<size_t>(j) * k;
                for (int cc = 0; cc < k; ++cc) acc[cc] += ivand0(mk[cc], t);
        };
        if (n >= 1) col(n, CT{});
        for (int j = n - 1; j >= 1; --j) col(j, CF{});
        };
        using N4 = std::integral_constant<int, 4>; using NR = std::integral_constant<int, -1>;
        if (nm == 4) { if (post) cols(N4{}, CT{}); else cols(N4{}, CF{}); }
        else         { if (post) cols(NR{}, CT{}); else cols(NR{}, CF{}); }
        const auto [mv0, xv0] = cell(0);
        (void)mv0;
        sx += fX[0] * xv0;
        if (kmin0 == 0) sob += (qM[0] + qY[0]) * xv0;
    } else {
        for (int j = n; j >= 1; --j) {
            cell(j);
            const ivd y = c;
            sy += fY[j] * y;
            so += (fM[j - 1] + fX[j - 1]) * y;
        }
        cell(0);
    }
    // The gradient products' flushes (simd_levels.hpp, sp_loss_products_max): the worst
    // case from this pass's row max, or the exact count from the finished row where that
    // would eat into the tolerance.  In the pre-rescale units with their posterior
    // factors (Tn), as the per-pair kernel: both fills decide alike.
    double lossp[IW];
    for (int l = 0; l < IW; ++l) lossp[l] = 0.0;
    if constexpr (std::is_same_v<SF, float> && NWGRAD_SP_COUNT_F32) {
        bool need = false;
        double gh0[IW], gv0[IW];
        for (int l = 0; l < IW; ++l) {
            gh0[l] = gv0[l] = 0.0;
            if (i > J.m[l]) continue;
            gh0[l] = isp_ldexp(izr[l], S[i * IW + l] + Tn[l] - ze[l]);
            if (i >= 1) gv0[l] = isp_ldexp(izr[l], S[(i - 1) * IW + l] + Tn[l] - ze[l]);
            lossp[l] = sp_loss_products_max<SF>(n + 1, 5, mx[l], gh0[l], gv0[l]);
            need |= !(loss[l] + lossu[l] * static_cast<double>(DMIN) + lossp[l] <= kSpCountBudget * SoftRange<SF>::tol);
        }
        if (need) {
            ivd lbv = z, lcv = z;
            if (i >= 1) is_count_affine<SF>(fM, fX, fY, qM, qX, qY, Ec, cM, cX, cY, n, lbv, lcv);
            for (int l = 0; l < IW; ++l)
                lossp[l] = (i > J.m[l]) ? 0.0 : sp_loss_products<SF>(lbv[l], lcv[l], gh0[l], gv0[l]);
        }
    }
    if (post)
        for (int l = 0; l < IW; ++l) J.gpost[static_cast<size_t>(i) * IW + l] = static_cast<int>(pbj[l]);
    mx = rescale(cM, cX, cY, nullptr, mx);
    for (int l = 0; l < IW; ++l)
        if (kv[l]) {
            const SF f = isp_ldexp(SF(1), -kv[l]);
            sx[l] *= f; sy[l] *= f; so[l] *= f; sob[l] *= f;
            for (int cc = 0; cc < nm; ++cc) acc[cc][l] *= f;
        }

    ivd gh, gv = z;
    int Ti[IW];
    for (int l = 0; l < IW; ++l) {
        Ti[l] = Tn[l] + kv[l];
        if (i > J.m[l]) { gh[l] = 0.0; continue; }
        gh[l] = isp_ldexp(izr[l], S[i * IW + l] + Ti[l] - ze[l]);
        if (i >= 1) gv[l] = isp_ldexp(izr[l], S[(i - 1) * IW + l] + Ti[l] - ze[l]);
        if (!(gh[l] <= DMAX) || !(gv[l] <= DMAX)) bad[l] = true;
        // Lost mass: below DMIN per term in stored units (times 2^-k where a
        // rescale scaled the row UP); its posterior effect is bounded by the other
        // direction's actual row max times the row's posterior factor.
        const int kf = i > 0 ? S[i * IW + l] - S[(i - 1) * IW + l] : 0, kb = kv[l];
        const double lf = kf < 0 ? isp_ldexp(1.0, -kf) : 1.0;
        const double lb = kb < 0 ? isp_ldexp(1.0, -kb) : 1.0;
        // 32 terms per cell: sp_loss's kSpTermsAffine (both fills must agree).
        // In units of DMIN (lossu): with DMIN in the product it went subnormal in double
        // whenever Z was large (a microcode assist per row on x86; soft_kernel_impl.inl's sp_loss).
        lossu[l] += 32.0 * (n + 1) * (lf * mx[l] + lb * mf[i][l]) * gh[l];
        loss[l] += lossp[l];   // the gradient products' flushes (above)
    }
    for (int l = 0; l < IW; ++l) {
        if (i > J.m[l]) continue;
        const SF oal = Tr ? oa[l] : J.oa, obl = Tr ? ob[l] : J.ob;
        g_eb[l] += sx[l] * gh[l];
        g_ea[l] += sy[l] * gh[l];
        if (i >= kmin) g_oa[l] += so[l] * oal * gh[l];
        if constexpr (Tr) {
            double* gw = J.gaps + (static_cast<size_t>(l) * (M + 1) + i) * 4;
            gw[3] = -(sx[l] * gh[l]);
            gw[1] = -(sy[l] * gh[l]);
            if (i >= kmin) gw[0] = -(so[l] * oal * gh[l]);
            if (i >= 1) gw[2] = -(sob[l] * obl * gv[l]);
        }
        if (i >= 1) {
            g_ob[l] += sob[l] * obl * gv[l];
            double* gr = Tr ? J.counts + l * cstride + static_cast<size_t>(i - 1) * na
                            : J.counts + l * nn + static_cast<size_t>(J.a[l][i - 1]) * na;
            if (big) {
                // trow holds pre-rescale values: apply this row's rescale factor here.
                const double f = isp_ldexp(gv[l], -kv[l]);
                const unsigned char* bl = J.b[l];
                const int nl = Rag ? J.nb[l] : n;
                const SF* tl = reinterpret_cast<const SF*>(trow + 1) + l;   // as fill_E
                if (bigrows) fbig[l] = f;
                else for (size_t j = 0; j < static_cast<size_t>(nl); ++j) gr[bl[j]] += tl[j * IW] * f;
            }
            for (int cc = 0; cc < nm; ++cc) gr[cc] += acc[cc][l] * gv[l];
        }
    }
    if constexpr (kBigRows) { if (bigrows && i >= 1) is_big_add_row<SF>(J, BG, i, trow, fbig); }
    for (int l = 0; l < IW; ++l) Tn[l] = (i > J.m[l]) ? 0 : Ti[l];
    std::swap(cM, nM); std::swap(cX, nX);
}
if constexpr (kBigRows) { if (bigrows) is_big_finish<SF, Rag>(J, BG); }
for (int l = 0; l < IW; ++l) {
    J.ok[l] = (!bad[l] && loss[l] + lossu[l] * static_cast<double>(DMIN) <= SoftRange<SF>::tol) ? 1 : 0;
    if constexpr (Tr) continue;
    J.gaps[l * 4 + 0] = -g_oa[l];
    J.gaps[l * 4 + 1] = -g_ea[l];
    J.gaps[l * 4 + 2] = -g_ob[l];
    J.gaps[l * 4 + 3] = -g_eb[l];
}
}

// Linear gaps: one table, F(i,j) = F(i-1,j-1)·E + F(i-1,j)·eb + F(i,j-1)·ea (+ Local's
// free start).  Per lane soft_pair_linear (soft_kernel_impl.inl); the same fused column
// loops, lazy rescale and lost-mass bound as inter_soft_affine.  Gap opens are 0.
template <class SF, bool Rag, bool Tr = false>
NWGRAD_SOFT_FMA_FN static void inter_soft_linear(InterSoftJobT<SF>& J) noexcept {
NWGRAD_SOFT_FMA_BODY
NWGRAD_IS_LANES;
const int n = J.n, M = J.M, st = n + 1, na = J.nalpha, w2 = n + 2;
const bool local = J.align_mode == 1, glocal = J.align_mode == 2;   // as inter_soft_affine
const int kmin = (local || glocal) ? 1 : 0, kmin0 = local ? 1 : 0;
const ivd z = {}, one = z + SF(1);
ivd ea = z + J.ea, eb = z + J.eb;
if constexpr (Tr) ea = isj_w(J, 0, 1);
const SF DMIN = std::numeric_limits<SF>::min();
const SF DMAX = std::numeric_limits<SF>::max();

ivd* F = reinterpret_cast<ivd*>(J.scratch);
ivd* ER = F + static_cast<size_t>(M + 1) * st;
ivd* cur = ER + static_cast<size_t>(M + 1) * w2;
ivd* nxt = cur + w2;
ivd* rs = nxt + w2;
ivd* mf = rs + (M + 1);
int* S = J.iscratch;

// Alphabets over 8 letters (big): no letter masks — each row's weights are gathered
// per lane (fill_E) and the match contributions kept per cell (trow), added into the
// counts per lane after the row.  nm = the letters accumulated through masks.
const bool big = na > 8;
const int nm = big ? 0 : na;
// The tail of the scratch (inter_soft_scratch: 11 rows past mf): letter masks (8
// rows max), ragged column masks (2), the gathered match row (1).
ivl* eqm = reinterpret_cast<ivl*>(mf + (M + 1));
ivl* cokv = eqm + static_cast<size_t>(w2) * 8;
ivl* endv = cokv + w2;
ivd* trow = reinterpret_cast<ivd*>(endv + w2);
(void)trow;
// Alphabets over 8 letters by rows (IsBigRows above), where the caller gave the scratch.
// Float lanes only (the caller gives J.big to no other pass): the double kernels broke even
// or lost with it, and stay free of its code.
constexpr bool kBigRows = !Tr && sizeof(SF) == sizeof(float);
IsBigRows<SF> BG;
bool bigrows = false;
if constexpr (kBigRows) { if (big) bigrows = is_big_setup<SF, Rag>(J, BG); }
double fbig[IW];
(void)fbig;
{
    int jb = 1;   // the first column not built yet
    if constexpr (kSoftMaskBlocks && IW >= 4) {
        // IW columns at a time: each lane's IW residues in one load, the block transposed in
        // registers (as InterCommon's bit masks), a compare per letter.  Whole blocks inside
        // every lane's B only; the rest lane by lane.  (The lane-by-lane build was 3 % of a
        // 22 x 50 float32 soft step's instructions at AVX2.)
        typedef unsigned char u8v __attribute__((vector_size(IW)));
        int nmin = n;
        if constexpr (Rag) for (int l = 0; l < IW; ++l) nmin = std::min(nmin, J.nb[l]);
        if (nm > 0)
        for (; jb + IW - 1 <= nmin; jb += IW) {
            u8v r[IW];
            for (int l = 0; l < IW; ++l) std::memcpy(&r[l], J.b[l] + (jb - 1), IW);
            ivtranspose<u8v, IW>(r);
            for (int t = 0; t < IW; ++t) {
                const ivl wv = __builtin_convertvector(r[t], ivl);
                ivl* e = eqm + static_cast<size_t>(jb + t) * na;
                for (int c = 0; c < nm; ++c) e[c] = (wv == c);
            }
        }
    }
    for (int j = jb; j <= n; ++j)
        for (int c = 0; c < nm; ++c) {
            ivl v;
            for (int l = 0; l < IW; ++l)
                v[l] = ((!Rag || j <= J.nb[l]) && J.b[l][j - 1] == c) ? -1 : 0;
            eqm[static_cast<size_t>(j) * na + c] = v;
        }
}
// Ragged: cok[j] = lanes whose B reaches column j; endc[j] = lanes whose B ends there.
const ivl* cok = nullptr; const ivl* endc = nullptr;
if constexpr (Rag) {
    for (int j = 0; j < w2; ++j)
        for (int l = 0; l < IW; ++l) {
            cokv[j][l] = j <= J.nb[l] ? -1 : 0;
            endv[j][l] = j == J.nb[l] ? -1 : 0;
        }
    cok = cokv; endc = endv;
}
(void)cok; (void)endc;
auto fill_E = [&](int i) {
    ivd* E = ER + static_cast<size_t>(i) * w2;
    E[0] = z; E[n + 1] = z;
    if (big) {
        if constexpr (kBigRows) { if (bigrows) { is_big_fill_E<SF>(J, BG, i, E); return; } }
        for (int l = 0; l < IW; ++l) {
            const SF* pr = J.es + isj_row<Tr>(J, l, i) * na;
            const unsigned char* bl = J.b[l];
            const int nl = Rag ? J.nb[l] : n;
            // Through a SF* into lane l, size_t-indexed: with ivd[j][l] and an int j,
            // gcc on AArch64 zero-extended j per element and spilled the unrolled indices.
            SF* el = reinterpret_cast<SF*>(E + 1) + l;
            for (size_t j = 0; j < static_cast<size_t>(nl); ++j) el[j * IW] = pr[bl[j]];
            for (int j = nl + 1; j <= n; ++j) E[j][l] = 0.0;
        }
        return;
    }
    ivd P[8];
    size_t ro[IW];   // each lane's row once; the vectors built in registers
    for (int l = 0; l < IW; ++l) ro[l] = isj_row<Tr>(J, l, i) * na;
    for (int c = 0; c < na; ++c)
        P[c] = ivlanes<ivd, IW>([&](int l) { return J.es[ro[l] + c]; });
    auto cols = [&](auto NAc) {   // na = 4 at a compile-time trip count (see the affine fill_E)
        constexpr int NA = decltype(NAc)::value;
        const int nn = NA > 0 ? NA : na;
        for (int j = 1; j <= n; ++j) {
            ivd sv = z;
            const ivl* mk = eqm + static_cast<size_t>(j) * nn;
            for (int c = 0; c < nn; ++c) sv = (ivd)((ivl)sv | (ivl)ivand0(mk[c], P[c]));   // one letter a lane
            E[j] = sv;
        }
    };
    if (na == 4) cols(std::integral_constant<int, 4>{});
    else         cols(std::integral_constant<int, 0>{});
};
int kv[IW];
bool bad[IW];
for (int l = 0; l < IW; ++l) bad[l] = false;
auto rescale = [&](ivd* r, ivd mx) -> ivd {   // mx by value: see the affine kernel
    ivd sc;
    bool any = false;
    for (int l = 0; l < IW; ++l) {
        int k = 0;
        const SF v = mx[l];
        if (!(v <= DMAX)) bad[l] = true;
        else if (v > 0.0 && (v > SoftRange<SF>::win || v < SF(1) / SoftRange<SF>::win)) k = std::ilogb(v);
        kv[l] = k;
        any |= (k != 0);
    }
    if (!any) return mx;
    for (int l = 0; l < IW; ++l) sc[l] = isp_ldexp(SF(1), -kv[l]);
    for (int j = 0; j <= n; ++j) r[j] *= sc;
    return mx * sc;
};

// ── Forward ──
if (local || glocal) { for (int j = 0; j <= n; ++j) F[j] = one; }
else { F[0] = one; for (int j = 1; j <= n; ++j) F[j] = F[j - 1] * ea; }
if constexpr (Rag) for (int j = 0; j <= n; ++j) F[j] = ivand0(cok[j], F[j]);
for (int l = 0; l < IW; ++l) S[l] = 0;
{
    ivd sv = z, mx = z;
    for (int j = 0; j <= n; ++j) { sv += F[j]; mx = ivmax(mx, F[j]); }
    rs[0] = sv; mf[0] = mx;
}
for (int i = 1; i <= M; ++i) {
    fill_E(i);
    const ivd* E = ER + static_cast<size_t>(i) * w2;
    ivd* r = F + static_cast<size_t>(i) * st;
    const ivd* p = r - st;
    if constexpr (Tr) { ea = isj_w(J, i, 1); eb = isj_w(J, i, 3); }
    ivd fr = z;
    if (local) for (int l = 0; l < IW; ++l) fr[l] = isp_ldexp(SF(1), -S[(i - 1) * IW + l]);
    ivd lv = local ? fr : p[0] * eb;
    r[0] = lv;
    ivd sv = lv, mx = lv;
    for (int j = 1; j <= n; ++j) {
        lv = p[j - 1] * E[j] + p[j] * eb + fr + lv * ea;
        if constexpr (Rag) lv = ivand0(cok[j], lv);
        r[j] = lv; sv += lv; mx = ivmax(mx, lv);
    }
    mx = rescale(r, mx);
    for (int l = 0; l < IW; ++l) {
        S[i * IW + l] = S[(i - 1) * IW + l] + kv[l];
        if (kv[l]) sv[l] = isp_ldexp(sv[l], -kv[l]);
    }
    rs[i] = sv; mf[i] = mx;
}

int ze[IW];
double izr[IW];
for (int l = 0; l < IW; ++l) {
    const int ml = J.m[l];
    double zr;
    if (glocal) {
        ze[l] = S[ml * IW + l];
        zr = rs[ml][l];
    } else if (!local) {
        ze[l] = S[ml * IW + l];
        zr = F[static_cast<size_t>(ml) * st + (Rag ? J.nb[l] : n)][l];
    } else {
        int e = S[l];
        for (int i = 1; i <= ml; ++i) e = std::max(e, S[i * IW + l]);
        ze[l] = e;
        zr = 0.0;
        for (int i = 0; i <= ml; ++i) zr += isp_ldexp(rs[i][l], S[i * IW + l] - e);
    }
    if (!(zr > 0.0) || !(zr <= static_cast<double>(DMAX))) { bad[l] = true; zr = 1.0; }
    const int kz = std::ilogb(zr);
    zr = isp_ldexp(zr, -kz); ze[l] += kz;
    izr[l] = 1.0 / zr;
    J.logz[l] = std::log(zr) + ze[l] * 0.69314718055994530942;
}

// ── Backward, gradient fused ──
for (int j = 0; j < w2; ++j) { cur[j] = z; nxt[j] = z; }
int Tn[IW];
double loss[IW], lossu[IW], g_ea[IW], g_eb[IW];   // as inter_soft_affine
for (int l = 0; l < IW; ++l) { Tn[l] = 0; loss[l] = lossu[l] = g_ea[l] = g_eb[l] = 0.0; }
const size_t nn = static_cast<size_t>(na) * na;
const size_t cstride = Tr ? static_cast<size_t>(M) * na : nn;
for (int l = 0; l < IW; ++l)
    for (size_t k = 0; k < cstride; ++k) J.counts[l * cstride + k] = 0.0;
if constexpr (Tr)
    for (size_t k = 0; k < static_cast<size_t>(IW) * (M + 1) * 4; ++k) J.gaps[k] = 0.0;

for (int i = M; i >= 0; --i) {
    ivl top;
    ivd init = z;
    for (int l = 0; l < IW; ++l) {
        top[l] = (i == J.m[l]) ? -1 : 0;
        if ((local && i <= J.m[l]) || (glocal && i == J.m[l])) init[l] = isp_ldexp(SF(1), -Tn[l]);
    }
    const ivd* En = (i < M) ? ER + static_cast<size_t>(i + 1) * w2 : nullptr;
    const ivd* f = F + static_cast<size_t>(i) * st;
    const ivd* q = f - st;
    ivd ebn = eb;   // the move down into row i+1 (Tr: that row's)
    if constexpr (Tr) { ea = isj_w(J, i, 1); eb = isj_w(J, i, 3); if (i < M) ebn = isj_w(J, i + 1, 3); }
    const ivd* Ec = ER + static_cast<size_t>(i) * w2;
    ivd c = z, mx = z, sa = z, sb = z, acc[8];
    for (int cc = 0; cc < nm; ++cc) acc[cc] = z;
    const bool post = J.gpost != nullptr;   // as in inter_soft_affine
    ivd pbv = z - SF(1), pbj = z;
    // nm = 4 at a compile-time trip count, and what is fixed along the row a compile-time
    // flag (Pc: the posterior guide; Lc: j == n; Zc: j == 0): see inter_soft_affine.
    using CT = std::true_type; using CF = std::false_type;
    auto cols = [&](auto NMc, auto Pc) __attribute__((always_inline)) {
    constexpr int NM = decltype(NMc)::value;
    const int k = NM >= 0 ? NM : nm;
    auto col = [&](int j, auto Lc, auto Zc) __attribute__((always_inline)) {
        constexpr bool Z = decltype(Zc)::value;   // column 0: no move into it along the row
        const ivd bn = c;   // B at j+1 (exit mass)
        ivd b = (En ? En[j + 1] * nxt[j + 1] : z) + nxt[j] * ebn + init + ea * c;
        if constexpr (Rag) {
            if (!local && !glocal) b = ivsel(top & endc[j], one, b);
            b = ivand0(cok[j], b);
        } else if constexpr (decltype(Lc)::value) {
            if (!local && !glocal) b = ivsel(top, one, b);
        }
        cur[j] = b; c = b;
        mx = ivmax(mx, b);
        if constexpr (decltype(Pc)::value) {
            const ivd pv = f[j] * (b - ea * bn);
            const ivl up = pv >= pbv;
            pbv = ivsel(up, pv, pbv);
            pbj = ivsel(up, z + static_cast<SF>(j), pbj);
        }
        if constexpr (!Z) sa += f[j - 1] * b;
        if (i >= 1) {
            if constexpr (Z) { if (kmin0 == 0) sb += q[j] * b; }
            else sb += q[j] * b;   // (kmin0 <= 1 <= j)
            if constexpr (!Z) {
                const ivd t = q[j - 1] * Ec[j] * b;
                if constexpr (NM < 0) { if (big) trow[j] = t; }   // (4 letters: never big)
                const ivl* mk = eqm + static_cast<size_t>(j) * k;
                for (int cc = 0; cc < k; ++cc) acc[cc] += ivand0(mk[cc], t);
            }
        }
    };
    if (n == 0) col(0, CT{}, CT{});
    else {
        col(n, CT{}, CF{});
        for (int j = n - 1; j >= 1; --j) col(j, CF{}, CF{});
        col(0, CF{}, CT{});
    }
    };
    using N4 = std::integral_constant<int, 4>; using NR = std::integral_constant<int, -1>;
    if (nm == 4) { if (post) cols(N4{}, CT{}); else cols(N4{}, CF{}); }
    else         { if (post) cols(NR{}, CT{}); else cols(NR{}, CF{}); }
    // The gradient products' flushes (simd_levels.hpp, sp_loss_products_max): the worst
    // case from this pass's row max, or the exact count from the finished row where that
    // would eat into the tolerance.  In the pre-rescale units with their posterior
    // factors (Tn), as the per-pair kernel: both fills decide alike.
    double lossp[IW];
    for (int l = 0; l < IW; ++l) lossp[l] = 0.0;
    if constexpr (std::is_same_v<SF, float> && NWGRAD_SP_COUNT_F32) {
        bool need = false;
        double gh0[IW], gv0[IW];
        for (int l = 0; l < IW; ++l) {
            gh0[l] = gv0[l] = 0.0;
            if (i > J.m[l]) continue;
            gh0[l] = isp_ldexp(izr[l], S[i * IW + l] + Tn[l] - ze[l]);
            if (i >= 1) gv0[l] = isp_ldexp(izr[l], S[(i - 1) * IW + l] + Tn[l] - ze[l]);
            lossp[l] = sp_loss_products_max<SF>(n + 1, 3, mx[l], gh0[l], gv0[l]);
            need |= !(loss[l] + lossu[l] * static_cast<double>(DMIN) + lossp[l] <= kSpCountBudget * SoftRange<SF>::tol);
        }
        if (need) {
            ivd lbv = z, lcv = z;
            is_count_linear<SF>(f, q, Ec, cur, n, kmin0, i >= 1, lbv, lcv);
            for (int l = 0; l < IW; ++l)
                lossp[l] = (i > J.m[l]) ? 0.0 : sp_loss_products<SF>(lbv[l], lcv[l], gh0[l], gv0[l]);
        }
    }
    if (post)
        for (int l = 0; l < IW; ++l) J.gpost[static_cast<size_t>(i) * IW + l] = static_cast<int>(pbj[l]);
    mx = rescale(cur, mx);
    for (int l = 0; l < IW; ++l)
        if (kv[l]) {
            const SF fct = isp_ldexp(SF(1), -kv[l]);
            sa[l] *= fct; sb[l] *= fct;
            for (int cc = 0; cc < nm; ++cc) acc[cc][l] *= fct;
        }
    for (int l = 0; l < IW; ++l) {
        const int Ti = Tn[l] + kv[l];
        if (i > J.m[l]) { Tn[l] = 0; continue; }
        const SF gh = isp_ldexp(izr[l], S[i * IW + l] + Ti - ze[l]);
        const SF gv = i >= 1 ? isp_ldexp(izr[l], S[(i - 1) * IW + l] + Ti - ze[l]) : 0.0;
        if (!(gh <= DMAX) || !(gv <= DMAX)) bad[l] = true;
        const int kf = i > 0 ? S[i * IW + l] - S[(i - 1) * IW + l] : 0, kb = kv[l];
        const double lf = kf < 0 ? isp_ldexp(1.0, -kf) : 1.0;
        const double lb = kb < 0 ? isp_ldexp(1.0, -kb) : 1.0;
        // 16 terms per cell: sp_loss's kSpTermsLinear (both fills must agree).
        lossu[l] += 16.0 * (n + 1) * (lf * mx[l] + lb * mf[i][l]) * gh;   // units of DMIN, as inter_soft_affine
        loss[l] += lossp[l];   // the gradient products' flushes (above)
        const SF eal = Tr ? ea[l] : J.ea, ebl = Tr ? eb[l] : J.eb;
        if (i >= kmin) g_ea[l] += sa[l] * eal * gh;
        if constexpr (Tr) {
            double* gw = J.gaps + (static_cast<size_t>(l) * (M + 1) + i) * 4;
            if (i >= kmin) gw[1] = -(sa[l] * eal * gh);
            if (i >= 1) gw[3] = -(sb[l] * ebl * gv);
        }
        if (i >= 1) {
            g_eb[l] += sb[l] * ebl * gv;
            double* gr = Tr ? J.counts + l * cstride + static_cast<size_t>(i - 1) * na
                            : J.counts + l * nn + static_cast<size_t>(J.a[l][i - 1]) * na;
            if (big) {
                const SF f = isp_ldexp(gv, -kv[l]);
                const unsigned char* bl = J.b[l];
                const int nl = Rag ? J.nb[l] : n;
                const SF* tl = reinterpret_cast<const SF*>(trow + 1) + l;   // as fill_E
                if (bigrows) fbig[l] = f;
                else for (size_t j = 0; j < static_cast<size_t>(nl); ++j) gr[bl[j]] += tl[j * IW] * f;
            }
            for (int cc = 0; cc < nm; ++cc) gr[cc] += acc[cc][l] * gv;
        }
        Tn[l] = Ti;
    }
    if constexpr (kBigRows) { if (bigrows && i >= 1) is_big_add_row<SF>(J, BG, i, trow, fbig); }
    std::swap(cur, nxt);
}
if constexpr (kBigRows) { if (bigrows) is_big_finish<SF, Rag>(J, BG); }
for (int l = 0; l < IW; ++l) {
    J.ok[l] = (!bad[l] && loss[l] + lossu[l] * static_cast<double>(DMIN) <= SoftRange<SF>::tol) ? 1 : 0;
    if constexpr (Tr) continue;
    J.gaps[l * 4 + 0] = 0.0;
    J.gaps[l * 4 + 1] = -g_ea[l];
    J.gaps[l * 4 + 2] = 0.0;
    J.gaps[l * 4 + 3] = -g_eb[l];
}
}

template <class SF, bool Tr>
static void inter_soft_tr(InterSoftJobT<SF>& J) noexcept {
    if (J.nb) { if (J.linear) inter_soft_linear<SF, true, Tr>(J);  else inter_soft_affine<SF, true, Tr>(J); }
    else      { if (J.linear) inter_soft_linear<SF, false, Tr>(J); else inter_soft_affine<SF, false, Tr>(J); }
}
template <class SF>
static void inter_soft_entry_t(InterSoftJobT<SF>& J) noexcept { if (J.rs) inter_soft_tr<SF, true>(J); else inter_soft_tr<SF, false>(J); }
static void inter_soft_entry(InterSoftJob& J) noexcept { inter_soft_entry_t<double>(J); }
static void inter_soft_entry_f(InterSoftJobF& J) noexcept { inter_soft_entry_t<float>(J); }
#undef NWGRAD_IS_LANES
