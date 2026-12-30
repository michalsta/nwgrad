// ── The unit-cost tier's vector kernel (bitpar_unit.hpp has the method) ───────────
//
// #include'd once per ISA level inside the level namespace (level_common.inc, the band
// unit).  A pass of bitpar_band_scalar's, with consecutive BLOCKS in the 64-bit lanes
// of NV vectors, B = NV * W blocks a group.  A block waits for the block above it in
// its column and for itself in the column before, so the lanes run a skewed diagonal:
// trip t takes lane l (block r0 + l) through column t - l.
//   - (pv, mv) of the group stay in registers for the whole sweep of its columns.
//   - The horizontal delta a lane sends down is the next lane's input one trip later:
//     the two delta vectors move up a lane a trip (the level's lane shift; across the
//     NV vectors too).  Lane 0 takes the delta the group above left for its column in
//     `hbuf` (one byte a column: +1 before anything is written, which is the border's
//     and an ended block's), the last lane leaves its own there, B - 1 columns behind
//     the reads.
//   - A lane runs its block's columns only (cs .. ce, bitpar_unit.hpp): outside them
//     its words are held by a mask, and an ended lane sends +1 down.  The lanes' starts
//     and ends cut the sweep into at most 2 B + 1 stretches with fixed masks; the stretch
//     with every lane running takes the loop without them.
// The words a pass leaves are bitpar_band_scalar's, bit for bit (the same blocks on the
// same columns with the same inputs), so the value is read off them the same way.
//
// 64-bit lanes on every level: 2 (SSE2, NEON), 4 (AVX2), 8 (AVX-512).  The lane shift
// has no std::simd spelling, so the handful of operations is written per ISA.

#ifndef NWGRAD_BITPAR_STANDALONE
#  ifndef NWGRAD_LEVEL_NS
#    error "bitpar_kernel_impl.inl must be included inside a level namespace by a level TU"
#  endif
#endif

#if defined(NWGRAD_BITPAR_GENERIC_W)
// Plain arrays (tests of the lane logic at any W; not a shipped path).
struct BpV {
    static constexpr int W = NWGRAD_BITPAR_GENERIC_W;
    std::uint64_t v[W];
    static BpV zero() { BpV r; for (auto& x : r.v) x = 0; return r; }
    static BpV ones() { BpV r; for (auto& x : r.v) x = ~std::uint64_t(0); return r; }
    static BpV load(const std::uint64_t* p) { BpV r; for (int k = 0; k < W; ++k) r.v[k] = p[k]; return r; }
    void store(std::uint64_t* p) const { for (int k = 0; k < W; ++k) p[k] = v[k]; }
    template <class F> static BpV gen(F&& f) { BpV r; for (int k = 0; k < W; ++k) r.v[k] = f(k); return r; }
    friend BpV operator|(BpV a, BpV b) { for (int k = 0; k < W; ++k) a.v[k] |= b.v[k]; return a; }
    friend BpV operator&(BpV a, BpV b) { for (int k = 0; k < W; ++k) a.v[k] &= b.v[k]; return a; }
    friend BpV operator^(BpV a, BpV b) { for (int k = 0; k < W; ++k) a.v[k] ^= b.v[k]; return a; }
    friend BpV operator+(BpV a, BpV b) { for (int k = 0; k < W; ++k) a.v[k] += b.v[k]; return a; }
    static BpV andnot(BpV a, BpV b) { for (int k = 0; k < W; ++k) a.v[k] = ~a.v[k] & b.v[k]; return a; }   // ~a & b
    BpV shl1() const { BpV r; for (int k = 0; k < W; ++k) r.v[k] = v[k] << 1; return r; }
    BpV shr63() const { BpV r; for (int k = 0; k < W; ++k) r.v[k] = v[k] >> 63; return r; }
    std::uint64_t top() const { return v[W - 1]; }
    // Lanes up by one; lane 0 from a word / from the top lane of `below`.
    BpV up(std::uint64_t in) const { BpV r; r.v[0] = in; for (int k = 1; k < W; ++k) r.v[k] = v[k - 1]; return r; }
    BpV up(const BpV& below) const { return up(below.v[W - 1]); }
};
#elif defined(__AVX512F__)
struct BpV {
    static constexpr int W = 8;
    __m512i v;
    static BpV zero() { return {_mm512_setzero_si512()}; }
    static BpV ones() { return {_mm512_set1_epi64(-1)}; }
    static BpV load(const std::uint64_t* p) { return {_mm512_loadu_si512(p)}; }
    void store(std::uint64_t* p) const { _mm512_storeu_si512(p, v); }
    template <class F> static BpV gen(F&& f) {
        return {_mm512_set_epi64(static_cast<long long>(f(7)), static_cast<long long>(f(6)), static_cast<long long>(f(5)),
                                 static_cast<long long>(f(4)), static_cast<long long>(f(3)), static_cast<long long>(f(2)),
                                 static_cast<long long>(f(1)), static_cast<long long>(f(0)))};
    }
    friend BpV operator|(BpV a, BpV b) { return {_mm512_or_si512(a.v, b.v)}; }
    friend BpV operator&(BpV a, BpV b) { return {_mm512_and_si512(a.v, b.v)}; }
    friend BpV operator^(BpV a, BpV b) { return {_mm512_xor_si512(a.v, b.v)}; }
    friend BpV operator+(BpV a, BpV b) { return {_mm512_add_epi64(a.v, b.v)}; }
    static BpV andnot(BpV a, BpV b) { return {_mm512_andnot_si512(a.v, b.v)}; }
    BpV shl1() const { return {_mm512_slli_epi64(v, 1)}; }
    BpV shr63() const { return {_mm512_srli_epi64(v, 63)}; }
    std::uint64_t top() const { return static_cast<std::uint64_t>(_mm_extract_epi64(_mm512_extracti32x4_epi32(v, 3), 1)); }
    BpV up(std::uint64_t in) const {
        return {_mm512_alignr_epi64(v, _mm512_maskz_set1_epi64(0x80, static_cast<long long>(in)), 7)};
    }
    BpV up(const BpV& below) const { return {_mm512_alignr_epi64(v, below.v, 7)}; }
};
#elif defined(__AVX2__)
struct BpV {
    static constexpr int W = 4;
    __m256i v;
    static BpV zero() { return {_mm256_setzero_si256()}; }
    static BpV ones() { return {_mm256_set1_epi64x(-1)}; }
    static BpV load(const std::uint64_t* p) { return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))}; }
    void store(std::uint64_t* p) const { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
    template <class F> static BpV gen(F&& f) {
        return {_mm256_set_epi64x(static_cast<long long>(f(3)), static_cast<long long>(f(2)),
                                  static_cast<long long>(f(1)), static_cast<long long>(f(0)))};
    }
    friend BpV operator|(BpV a, BpV b) { return {_mm256_or_si256(a.v, b.v)}; }
    friend BpV operator&(BpV a, BpV b) { return {_mm256_and_si256(a.v, b.v)}; }
    friend BpV operator^(BpV a, BpV b) { return {_mm256_xor_si256(a.v, b.v)}; }
    friend BpV operator+(BpV a, BpV b) { return {_mm256_add_epi64(a.v, b.v)}; }
    static BpV andnot(BpV a, BpV b) { return {_mm256_andnot_si256(a.v, b.v)}; }
    BpV shl1() const { return {_mm256_slli_epi64(v, 1)}; }
    BpV shr63() const { return {_mm256_srli_epi64(v, 63)}; }
    std::uint64_t top() const { return static_cast<std::uint64_t>(_mm_extract_epi64(_mm256_extracti128_si256(v, 1), 1)); }
    BpV up(std::uint64_t in) const {
        return {_mm256_blend_epi32(_mm256_permute4x64_epi64(v, 0x90),
                                   _mm256_castsi128_si256(_mm_cvtsi64_si128(static_cast<long long>(in))), 0x03)};
    }
    BpV up(const BpV& below) const {
        return {_mm256_blend_epi32(_mm256_permute4x64_epi64(v, 0x90), _mm256_permute4x64_epi64(below.v, 0xFF), 0x03)};
    }
};
#elif defined(__SSE2__)
struct BpV {
    static constexpr int W = 2;
    __m128i v;
    static BpV zero() { return {_mm_setzero_si128()}; }
    static BpV ones() { return {_mm_set1_epi32(-1)}; }
    static BpV load(const std::uint64_t* p) { return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))}; }
    void store(std::uint64_t* p) const { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
    template <class F> static BpV gen(F&& f) {
        return {_mm_unpacklo_epi64(_mm_cvtsi64_si128(static_cast<long long>(f(0))), _mm_cvtsi64_si128(static_cast<long long>(f(1))))};
    }
    friend BpV operator|(BpV a, BpV b) { return {_mm_or_si128(a.v, b.v)}; }
    friend BpV operator&(BpV a, BpV b) { return {_mm_and_si128(a.v, b.v)}; }
    friend BpV operator^(BpV a, BpV b) { return {_mm_xor_si128(a.v, b.v)}; }
    friend BpV operator+(BpV a, BpV b) { return {_mm_add_epi64(a.v, b.v)}; }
    static BpV andnot(BpV a, BpV b) { return {_mm_andnot_si128(a.v, b.v)}; }
    BpV shl1() const { return {_mm_slli_epi64(v, 1)}; }
    BpV shr63() const { return {_mm_srli_epi64(v, 63)}; }
    std::uint64_t top() const { return static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(v, v))); }
    BpV up(std::uint64_t in) const { return {_mm_unpacklo_epi64(_mm_cvtsi64_si128(static_cast<long long>(in)), v)}; }
    BpV up(const BpV& below) const { return {_mm_unpacklo_epi64(_mm_unpackhi_epi64(below.v, below.v), v)}; }
};
#elif defined(__ARM_NEON)
struct BpV {
    static constexpr int W = 2;
    uint64x2_t v;
    static BpV zero() { return {vdupq_n_u64(0)}; }
    static BpV ones() { return {vdupq_n_u64(~std::uint64_t(0))}; }
    static BpV load(const std::uint64_t* p) { return {vld1q_u64(p)}; }
    void store(std::uint64_t* p) const { vst1q_u64(p, v); }
    template <class F> static BpV gen(F&& f) { return {vcombine_u64(vcreate_u64(f(0)), vcreate_u64(f(1)))}; }
    friend BpV operator|(BpV a, BpV b) { return {vorrq_u64(a.v, b.v)}; }
    friend BpV operator&(BpV a, BpV b) { return {vandq_u64(a.v, b.v)}; }
    friend BpV operator^(BpV a, BpV b) { return {veorq_u64(a.v, b.v)}; }
    friend BpV operator+(BpV a, BpV b) { return {vaddq_u64(a.v, b.v)}; }
    static BpV andnot(BpV a, BpV b) { return {vbicq_u64(b.v, a.v)}; }
    BpV shl1() const { return {vshlq_n_u64(v, 1)}; }
    BpV shr63() const { return {vshrq_n_u64(v, 63)}; }
    std::uint64_t top() const { return vgetq_lane_u64(v, 1); }
    BpV up(std::uint64_t in) const { return {vcombine_u64(vcreate_u64(in), vget_low_u64(v))}; }
    BpV up(const BpV& below) const { return {vcombine_u64(vget_high_u64(below.v), vget_low_u64(v))}; }
};
#else
#  define NWGRAD_BITPAR_NO_VECTOR 1
#endif

#ifndef NWGRAD_BITPAR_NO_VECTOR
template <int NV>
static long long bitpar_band_vec(::BitparScratch& s, int m, int n, int w, long long* blocks, int trace) {
    constexpr int W = BpV::W, B = NV * W;
    static_assert(B <= ::kBitparPad);
    const int nb = s.nb;
    const std::size_t ns = static_cast<std::size_t>(s.ns);
    const int D = n - m;
    const long long hi = static_cast<long long>(std::max(0, D)) + w, lo = static_cast<long long>(std::min(0, D)) - w;
    std::uint64_t* const pv = s.pv.data();
    std::uint64_t* const mv = s.mv.data();
    const std::uint64_t* const peq = s.peq.data();
    const unsigned char* const bs = s.bs.data() + ::kBitparPad;
    for (int r = 0; r < nb + B; ++r) { pv[r] = ~std::uint64_t(0); mv[r] = 0; }
    ::bitpar_fill(s.hbuf, static_cast<std::size_t>(n) + 2 * ::kBitparPad + 2, static_cast<unsigned char>(1));
    unsigned char* const hb = s.hbuf.data() + ::kBitparPad;
    const BpV ONE = BpV::gen([](int) { return std::uint64_t(1); });
    long long steps = 0;
    constexpr long long kNever = (1LL << 60);
    std::uint64_t* trw = nullptr;       // the trace (bitpar_unit.hpp, "THE PATH"): 2 B words a trip
    if (trace) {
        s.tr_B = B; s.tr_lo = lo; s.tr_hi = hi;
        const std::size_t ng = static_cast<std::size_t>((nb + B - 1) / B);
        s.tr_base.resize(ng); s.tr_t0.resize(ng);
        std::size_t tot = 0;
        for (std::size_t g = 0; g < ng; ++g) {
            const long long r0 = static_cast<long long>(g) * B, rl = std::min<long long>(nb, r0 + B) - 1;
            const long long t0 = std::max<long long>(1, 64 * r0 + 1 + lo);
            const long long t1 = std::min<long long>(n, 64 * rl + 64 + hi) + (rl - r0);
            s.tr_base[g] = tot; s.tr_t0[g] = t0;
            tot += static_cast<std::size_t>(t1 - t0 + 1) * 2 * B;
        }
        if (s.tr.size() < tot) s.tr.resize(tot, false);
        trw = s.tr.data();
    }

    for (int r0 = 0; r0 < nb; r0 += B) {
        const int nbk = std::min(B, nb - r0);
        long long st[B], en[B];             // lane l runs on trips st[l] .. en[l]
        for (int l = 0; l < B; ++l) {
            if (l < nbk) {
                const long long r = r0 + l;
                st[l] = std::max<long long>(1, 64 * r + 1 + lo) + l;
                en[l] = std::min<long long>(n, 64 * r + 64 + hi) + l;
                steps += en[l] - st[l] + 1;
            } else { st[l] = kNever; en[l] = kNever; }
        }
        const long long t0 = st[0], t1 = en[nbk - 1];
        long long ev[2 * B + 1]; int nev = 0;
        for (int l = 0; l < nbk; ++l) {
            if (st[l] > t0 && st[l] <= t1) ev[nev++] = st[l];
            if (en[l] + 1 > t0 && en[l] + 1 <= t1) ev[nev++] = en[l] + 1;
        }
        ev[nev++] = t1 + 1;
        std::sort(ev, ev + nev);
        const std::uint64_t* row[B];
        for (int l = 0; l < B; ++l) row[l] = peq + static_cast<std::size_t>(r0 + l) * ns;

        BpV P[NV], M[NV], CP[NV], CM[NV];
        for (int v = 0; v < NV; ++v) {
            P[v] = BpV::load(pv + r0 + v * W); M[v] = BpV::load(mv + r0 + v * W);
            CP[v] = BpV::zero(); CM[v] = BpV::zero();
        }
        {
            const std::uint64_t c = hb[t0];
            CP[0] = CP[0].up(c & 1); CM[0] = CM[0].up(c >> 1);
        }
        // The trips ta .. tb - 1, the lanes' masks fixed: ACT all ones on a running lane,
        // END all ones on an ended one.
        std::uint64_t* const trg = trw ? trw + s.tr_base[static_cast<std::size_t>(r0 / B)] : nullptr;
        auto run = [&](long long ta, long long tb, bool all, bool tr, const BpV* ACT, const BpV* END) __attribute__((always_inline)) {
            for (long long t = ta; t < tb; ++t) {
                BpV OP[NV], OM[NV];
                for (int v = 0; v < NV; ++v) {
                    const unsigned char* const bt = bs + t - v * W;
                    const std::uint64_t* const* const rw = row + v * W;
                    BpV Eq = BpV::gen([&](int k) __attribute__((always_inline)) { return rw[k][bt[-k]]; });
                    const BpV Pv = P[v], Mv = M[v];
                    const BpV Xv = Eq | Mv;
                    const BpV Eq0 = Eq;
                    Eq = Eq | CM[v];
                    const BpV Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
                    BpV Ph = Mv | BpV::andnot(Xh | Pv, BpV::ones());
                    BpV Mh = Pv & Xh;
                    BpV op = Ph.shr63(), om = Mh.shr63();
                    Ph = Ph.shl1() | CP[v];
                    Mh = Mh.shl1() | CM[v];
                    const BpV Pn = Mh | BpV::andnot(Xv | Ph, BpV::ones());
                    const BpV Mn = Ph & Xv;
                    if (all) { P[v] = Pn; M[v] = Mn; }
                    else {
                        P[v] = Pv ^ ((Pv ^ Pn) & ACT[v]);
                        M[v] = Mv ^ ((Mv ^ Mn) & ACT[v]);
                        op = op | (END[v] & ONE);
                        om = BpV::andnot(END[v], om);
                    }
                    OP[v] = op; OM[v] = om;
                    if (tr) {
                        std::uint64_t* const o = trg + static_cast<std::size_t>(t - t0) * 2 * B + v * W;
                        (Eq0 | BpV::andnot(Xh | Mv, BpV::ones())).store(o);
                        P[v].store(o + B);
                    }
                }
                hb[t - (B - 1)] = static_cast<unsigned char>(OP[NV - 1].top() | (OM[NV - 1].top() << 1));
                const std::uint64_t c = hb[t + 1];
                for (int v = NV - 1; v > 0; --v) { CP[v] = OP[v].up(OP[v - 1]); CM[v] = OM[v].up(OM[v - 1]); }
                CP[0] = OP[0].up(c & 1); CM[0] = OM[0].up(c >> 1);
            }
        };
        long long ta = t0;
        for (int e = 0; e < nev; ++e) {
            const long long tb = ev[e];
            if (tb <= ta) continue;
            bool all = true;
            std::uint64_t am[B], em[B];
            for (int l = 0; l < B; ++l) {
                const bool a = st[l] <= ta && ta <= en[l];
                am[l] = a ? ~std::uint64_t(0) : 0;
                em[l] = ta > en[l] ? ~std::uint64_t(0) : 0;
                all = all && a;
            }
            if (all) {
                if (trg) run(ta, tb, true, true, nullptr, nullptr);
                else run(ta, tb, true, false, nullptr, nullptr);
            } else {
                BpV ACT[NV], END[NV];
                for (int v = 0; v < NV; ++v) { ACT[v] = BpV::load(am + v * W); END[v] = BpV::load(em + v * W); }
                if (trg) run(ta, tb, false, true, ACT, END);
                else run(ta, tb, false, false, ACT, END);
            }
            ta = tb;
        }
        for (int v = 0; v < NV; ++v) { P[v].store(pv + r0 + v * W); M[v].store(mv + r0 + v * W); }
    }
    if (blocks) *blocks += steps;
    return ::bitpar_value(s, m, n, hi);
}

// The level's pass: two vectors a group when the band is wide enough to keep their
// lanes busy (a lane idles while its block is outside the band: lane l runs 65 l
// columns behind lane 0 in band terms), else one.
static long long bitpar_band_level(::BitparScratch& s, int m, int n, int w, long long* blocks, int trace) {
    const long long span = 2LL * w + std::abs(static_cast<long long>(n) - m) + 64;   // a block's columns
    if (span >= 65LL * 4 * BpV::W) return bitpar_band_vec<2>(s, m, n, w, blocks, trace);
    return bitpar_band_vec<1>(s, m, n, w, blocks, trace);
}

// Several pairs a pass (bitpar_unit.hpp, "SEVERAL PAIRS A PASS"): bitpar_band_vec's trips
// with the lanes shared out among the group's pairs.  What differs from one problem's pass:
// each lane has its own mask rows and its own column stream (its pair's); a pair's first
// lane takes +1 from above every trip (HEAD) where a lane otherwise takes what the lane
// before it sent; there is one group, so nothing passes through `hbuf`.  Trip t takes the
// block in lane lane0 + q of a pair through that pair's column t - q.
template <int NV>
static void bitpar_multi_vec(::BitparMulti& g, int trace) {
    constexpr int W = BpV::W, B = NV * W;
    static_assert(B <= ::kBitparPad && B <= ::kBitparMultiLanes);
    constexpr long long kNever = (1LL << 60);
    const BpV ONE = BpV::gen([](int) { return std::uint64_t(1); });
    long long st[B], en[B];             // lane l runs on trips st[l] .. en[l]
    const std::uint64_t* row[B];        // its block's masks by slot
    const unsigned char* bl[B];         // its pair's column stream, bl[l][t] the slot of trip t
    std::uint64_t head[B];
    long long tmax = 1;
    std::size_t nsmax = 1;
    for (int p = 0; p < g.np; ++p) nsmax = std::max(nsmax, static_cast<std::size_t>(g.sc[p].ns));
    for (int l = 0; l < B; ++l) { st[l] = kNever; en[l] = kNever; head[l] = 0; row[l] = nullptr; bl[l] = nullptr; }
    int used = 0;
    for (int p = 0; p < g.np; ++p) {
        ::BitparScratch& sc = g.sc[p];
        const int m = g.m[p], n = g.n[p], D = n - m;
        const long long hi = static_cast<long long>(std::max(0, D)) + g.w[p], lo = static_cast<long long>(std::min(0, D)) - g.w[p];
        g.steps[p] = 0;
        for (int q = 0; q < sc.nb; ++q) {
            const int l = g.lane0[p] + q;
            st[l] = std::max<long long>(1, 64LL * q + 1 + lo) + q;
            en[l] = std::min<long long>(n, 64LL * q + 64 + hi) + q;
            g.steps[p] += en[l] - st[l] + 1;
            tmax = std::max(tmax, en[l]);
            row[l] = sc.peq.data() + static_cast<std::size_t>(q) * static_cast<std::size_t>(sc.ns);
            bl[l] = sc.bs.data() + ::kBitparPad - q;
            head[l] = q == 0 ? ~std::uint64_t(0) : 0;
        }
        used = std::max(used, g.lane0[p] + sc.nb);
    }
    // idle lanes: zero masks, a zero stream (never active; their loads must still land)
    if (g.zrow.size() < nsmax) g.zrow.assign(nsmax, 0);
    if (g.zbs.size() < static_cast<std::size_t>(tmax) + 2 * ::kBitparPad + 2) g.zbs.assign(static_cast<std::size_t>(tmax) + 2 * ::kBitparPad + 2, 0);
    for (int l = 0; l < B; ++l)
        if (!row[l]) { row[l] = g.zrow.data(); bl[l] = g.zbs.data() + ::kBitparPad; }
    const long long t0 = 1, t1 = tmax;
    long long ev[2 * B + 1]; int nev = 0;
    for (int l = 0; l < B; ++l) {
        if (st[l] == kNever) continue;
        if (st[l] > t0 && st[l] <= t1) ev[nev++] = st[l];
        if (en[l] + 1 > t0 && en[l] + 1 <= t1) ev[nev++] = en[l] + 1;
    }
    ev[nev++] = t1 + 1;
    std::sort(ev, ev + nev);
    std::uint64_t* trg = nullptr;
    if (trace) {
        g.tr_B = B; g.tr_t0 = t0;
        const std::size_t tot = static_cast<std::size_t>(t1 - t0 + 1) * 2 * B;
        if (g.tr.size() < tot) g.tr.resize(tot, false);
        trg = g.tr.data();
    }
    BpV P[NV], M[NV], CP[NV], CM[NV], HEAD[NV];
    for (int v = 0; v < NV; ++v) {
        P[v] = BpV::ones(); M[v] = BpV::zero();
        HEAD[v] = BpV::load(head + v * W);
        CP[v] = HEAD[v] & ONE; CM[v] = BpV::zero();
    }
    auto run = [&](long long ta, long long tb, bool all, bool tr, const BpV* ACT, const BpV* END) __attribute__((always_inline)) {
        for (long long t = ta; t < tb; ++t) {
            BpV OP[NV], OM[NV];
            for (int v = 0; v < NV; ++v) {
                const std::uint64_t* const* const rw = row + v * W;
                const unsigned char* const* const bw = bl + v * W;
                BpV Eq = BpV::gen([&](int k) __attribute__((always_inline)) { return rw[k][bw[k][t]]; });
                const BpV Pv = P[v], Mv = M[v];
                const BpV Xv = Eq | Mv;
                const BpV Eq0 = Eq;
                Eq = Eq | CM[v];
                const BpV Xh = (((Eq & Pv) + Pv) ^ Pv) | Eq;
                BpV Ph = Mv | BpV::andnot(Xh | Pv, BpV::ones());
                BpV Mh = Pv & Xh;
                BpV op = Ph.shr63(), om = Mh.shr63();
                Ph = Ph.shl1() | CP[v];
                Mh = Mh.shl1() | CM[v];
                const BpV Pn = Mh | BpV::andnot(Xv | Ph, BpV::ones());
                const BpV Mn = Ph & Xv;
                if (all) { P[v] = Pn; M[v] = Mn; }
                else {
                    P[v] = Pv ^ ((Pv ^ Pn) & ACT[v]);
                    M[v] = Mv ^ ((Mv ^ Mn) & ACT[v]);
                    op = op | (END[v] & ONE);
                    om = BpV::andnot(END[v], om);
                }
                OP[v] = op; OM[v] = om;
                if (tr) {
                    std::uint64_t* const o = trg + static_cast<std::size_t>(t - t0) * 2 * B + v * W;
                    (Eq0 | BpV::andnot(Xh | Mv, BpV::ones())).store(o);
                    P[v].store(o + B);
                }
            }
            for (int v = NV - 1; v > 0; --v) { CP[v] = OP[v].up(OP[v - 1]); CM[v] = OM[v].up(OM[v - 1]); }
            CP[0] = OP[0].up(std::uint64_t(1)); CM[0] = OM[0].up(std::uint64_t(0));
            for (int v = 0; v < NV; ++v) {      // a pair's first block: the border's +1
                CP[v] = BpV::andnot(HEAD[v], CP[v]) | (HEAD[v] & ONE);
                CM[v] = BpV::andnot(HEAD[v], CM[v]);
            }
        }
    };
    long long ta = t0;
    for (int e = 0; e < nev; ++e) {
        const long long tb = ev[e];
        if (tb <= ta) continue;
        bool all = true;
        std::uint64_t am[B], em[B];
        for (int l = 0; l < B; ++l) {
            const bool a = st[l] != kNever && st[l] <= ta && ta <= en[l];
            am[l] = a ? ~std::uint64_t(0) : 0;
            em[l] = (st[l] != kNever && ta > en[l]) ? ~std::uint64_t(0) : 0;
            all = all && a;
        }
        if (all) {
            if (trg) run(ta, tb, true, true, nullptr, nullptr);
            else run(ta, tb, true, false, nullptr, nullptr);
        } else {
            BpV ACT[NV], END[NV];
            for (int v = 0; v < NV; ++v) { ACT[v] = BpV::load(am + v * W); END[v] = BpV::load(em + v * W); }
            if (trg) run(ta, tb, false, true, ACT, END);
            else run(ta, tb, false, false, ACT, END);
        }
        ta = tb;
    }
    std::uint64_t pf[B], mf[B];
    for (int v = 0; v < NV; ++v) { P[v].store(pf + v * W); M[v].store(mf + v * W); }
    for (int p = 0; p < g.np; ++p) {
        ::BitparScratch& sc = g.sc[p];
        for (int q = 0; q < sc.nb; ++q) { sc.pv[static_cast<std::size_t>(q)] = pf[g.lane0[p] + q]; sc.mv[static_cast<std::size_t>(q)] = mf[g.lane0[p] + q]; }
        const int D = g.n[p] - g.m[p];
        g.d[p] = ::bitpar_value(sc, g.m[p], g.n[p], static_cast<long long>(std::max(0, D)) + g.w[p]);
    }
    (void)used;
}
// The level's multi-pair pass: the group's lanes fit one vector, or take two.
static void bitpar_multi_level(::BitparMulti& g, int trace) {
    int lanes = 0;
    for (int p = 0; p < g.np; ++p) lanes = std::max(lanes, g.lane0[p] + g.sc[p].nb);
    if (lanes <= BpV::W) bitpar_multi_vec<1>(g, trace);
    else bitpar_multi_vec<2>(g, trace);
}
inline constexpr int kBitparMultiLevelLanes = 2 * BpV::W;
#endif
