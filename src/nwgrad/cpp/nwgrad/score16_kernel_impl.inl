// ── int16 score-only with a proof: the saturating 16-bit tier ───────────────────
//
// #include'd once per ISA level inside the level namespace (level_common.inc, the typed
// unit), after score8_kernel_impl.inl.  The int8 tier's kernel (score8_kernel_impl.inl:
// Farrar's striped recurrence with lazy-F, every operation a saturating add / subtract
// or a max) at int16 lanes, for the int32 / int64 problems the int16 type's A-PRIORI
// bound refuses (nw_int_bound_check<int16_t>: the D/X score kernel's open + k * ge
// ramps and the worst-case path, min(m, n) * smax_pos, leave int16 at ~L2300 for
// BLOSUM62 11/1 and at ~L4000 for DNA 2/-4 4/2) but whose ACTUAL values fit.  This
// kernel forms no ramp, and it proves its own result a posteriori, by the int8 tier's
// argument with 127 / -128 read as 32767 / -32768:
//   * Local: the maximum over every H < 32767 => exact; else `overflow`.
//   * Global / Glocal: S(c) <= max(V(c), -32768 + G) and S(c) >= V(c), G an upper bound
//     on what any path's diagonal moves gain (the caller's, <= 32766: so nothing reaches
//     the top); a score S > G - 32768 is exact, else `overflow`.
// (S: the stored value, V: the exact one.  The full argument is at the head of
// score8_kernel_impl.inl; it uses nothing of the lane width.)  The caller
// (score16_try, simd_levels.cpp) falls back to the wide kernel on `overflow`, so the
// score is always the int32 / int64 kernel's integer.  Gap parameters >= 0 only.

#ifndef NWGRAD_LEVEL_NS
#  error "score16_kernel_impl.inl must be included inside a level namespace by a level TU"
#endif

// Saturating int16 add / subtract on native_simd<int16_t>: one packed instruction per
// width (paddsw / psubsw, vpaddsw, sqadd / sqsub), lane by lane where there is none.
template <class V>
[[gnu::always_inline]] static inline V i16p_adds(const V& a, const V& b) {
#if defined(__AVX512BW__)
    if constexpr (V::size() == 32) return V(_mm512_adds_epi16(static_cast<__m512i>(a), static_cast<__m512i>(b)));
#endif
#if defined(__AVX2__)
    if constexpr (V::size() == 16) return V(_mm256_adds_epi16(static_cast<__m256i>(a), static_cast<__m256i>(b)));
#endif
#if defined(__SSE2__)
    if constexpr (V::size() == 8) return V(_mm_adds_epi16(static_cast<__m128i>(a), static_cast<__m128i>(b)));
#endif
#if defined(__ARM_NEON)
    if constexpr (V::size() == 8) return V(vqaddq_s16(static_cast<int16x8_t>(a), static_cast<int16x8_t>(b)));
#endif
    return V([&](int q) { return static_cast<int16_t>(std::clamp(int(a[q]) + int(b[q]), -32768, 32767)); });
}
template <class V>
[[gnu::always_inline]] static inline V i16p_subs(const V& a, const V& b) {
#if defined(__AVX512BW__)
    if constexpr (V::size() == 32) return V(_mm512_subs_epi16(static_cast<__m512i>(a), static_cast<__m512i>(b)));
#endif
#if defined(__AVX2__)
    if constexpr (V::size() == 16) return V(_mm256_subs_epi16(static_cast<__m256i>(a), static_cast<__m256i>(b)));
#endif
#if defined(__SSE2__)
    if constexpr (V::size() == 8) return V(_mm_subs_epi16(static_cast<__m128i>(a), static_cast<__m128i>(b)));
#endif
#if defined(__ARM_NEON)
    if constexpr (V::size() == 8) return V(vqsubq_s16(static_cast<int16x8_t>(a), static_cast<int16x8_t>(b)));
#endif
    return V([&](int q) { return static_cast<int16_t>(std::clamp(int(a[q]) - int(b[q]), -32768, 32767)); });
}
// [b, x0, ..., x_{W-2}]: the striped carry from the previous lane's last segment.
template <class V>
[[gnu::always_inline]] static inline V i16p_shift_in(const V& x, int16_t b) {
#if defined(__AVX512BW__)
    if constexpr (V::size() == 32) {
        // 128-bit lane k of t = lane k-1 of x (lane 0 zero), then a two-byte alignr per lane.
        const __m512i xi = static_cast<__m512i>(x);
        const __m512i t = _mm512_alignr_epi64(xi, _mm512_setzero_si512(), 6);
        const __m512i r = _mm512_alignr_epi8(xi, t, 14);
        return V(_mm512_mask_blend_epi16(__mmask32(1), r, _mm512_set1_epi16(b)));
    }
#endif
#if defined(__AVX2__)
    if constexpr (V::size() == 16) {
        const __m256i xi = static_cast<__m256i>(x);
        const __m256i t = _mm256_permute2x128_si256(xi, xi, 0x08);   // [0 | x.low]
        const __m256i r = _mm256_alignr_epi8(xi, t, 14);              // lane 0 is 0
        return V(_mm256_or_si256(r, _mm256_zextsi128_si256(_mm_cvtsi32_si128(static_cast<uint16_t>(b)))));
    }
#endif
#if defined(__SSE2__)
    if constexpr (V::size() == 8)
        return V(_mm_or_si128(_mm_slli_si128(static_cast<__m128i>(x), 2), _mm_cvtsi32_si128(static_cast<uint16_t>(b))));
#endif
#if defined(__ARM_NEON)
    if constexpr (V::size() == 8) return V(vextq_s16(vdupq_n_s16(b), static_cast<int16x8_t>(x), 7));
#endif
    return V([&](int q) { return q == 0 ? b : x[q - 1]; });
}
// Any lane a > b (AVX-512 through the mask intrinsic, as the int8 tier's).
template <class V>
[[gnu::always_inline]] static inline bool i16p_any_gt(const V& a, const V& b) {
#if defined(__AVX512BW__)
    if constexpr (V::size() == 32) return _mm512_cmpgt_epi16_mask(static_cast<__m512i>(a), static_cast<__m512i>(b)) != 0;
    else
#endif
    return stdx::any_of(a > b);
}

// Local, Glocal (Local false), Linear (go = 0: one row H, no X row), Sym (go_a == go_b,
// ge_a == ge_b: one open per cell serves both directions).
template <bool Local, bool Glocal, bool Linear, bool Sym>
static void score16_striped(Score16Job& job) {
    using V = stdx::native_simd<int16_t>;
    constexpr int W = static_cast<int>(V::size());
    constexpr int16_t NINF = std::numeric_limits<int16_t>::lowest();
    const int m = job.m, n = job.n, nalpha = job.nalpha;
    const int seg = (n + W - 1) / W;
    const std::size_t sw = static_cast<std::size_t>(seg) * W;
    const unsigned char* a = job.a;
    const unsigned char* b = job.b;

    // Scratch, 64-byte aligned: the profile rows of the codes A uses, then H (previous,
    // current) and X.
    std::vector<int16_t>& sc = *job.scratch;
    const std::size_t need = static_cast<std::size_t>(nalpha + 3) * sw + 64;
    if (sc.size() < need) sc.resize(need);
    int16_t* base = reinterpret_cast<int16_t*>((reinterpret_cast<std::uintptr_t>(sc.data()) + 63) & ~std::uintptr_t(63));
    int16_t* prof = base;
    int16_t* Hp = prof + static_cast<std::size_t>(nalpha) * sw;
    int16_t* Hc = Hp + sw;
    int16_t* X = Hc + sw;

    bool used[256] = {};
    for (int i = 0; i < m; ++i) used[a[i]] = true;
    for (int c = 0; c < nalpha; ++c) {
        if (!used[c]) continue;
        const int16_t* row = job.blk + static_cast<std::size_t>(c) * nalpha;
        int16_t* p = prof + static_cast<std::size_t>(c) * sw;
        for (int s = 0; s < seg; ++s)
            for (int l = 0; l < W; ++l) {
                const int j = l * seg + s;
                p[static_cast<std::size_t>(s) * W + l] = j < n ? row[b[j]] : int16_t(0);
            }
    }
    const int goe_a = int(job.go_a) + job.ge_a, goe_b = int(job.go_b) + job.ge_b;
    auto sat16 = [](int v) { return static_cast<int16_t>(std::max(v, -32768)); };
    // Column 0: H(i, 0).  Global / Glocal the gap run down column 0, Local 0.
    auto h0 = [&](int i) -> int16_t {
        if (Local || i == 0) return 0;
        return sat16(-(int(job.go_b) + i * int(job.ge_b)));
    };
    // Row 0: Global the gap run along it (padding: the sentinel -- it feeds no real cell),
    // Local / Glocal a free start (0).  The X row holds the NEXT row's X, so it starts as
    // X(1, j) = max(X(0, j) - ge_b, H(0, j) - goe_b) with X(0, j) the sentinel.
    for (int s = 0; s < seg; ++s)
        for (int l = 0; l < W; ++l) {
            const int j = l * seg + s;   // column j + 1
            const std::size_t k = static_cast<std::size_t>(s) * W + l;
            if constexpr (Local || Glocal) Hp[k] = 0;
            else Hp[k] = j < n ? sat16(-(int(job.go_a) + (j + 1) * int(job.ge_a))) : NINF;
            if constexpr (!Linear) X[k] = sat16(int(Hp[k]) - goe_b);
        }

    const V vgoeA(static_cast<int16_t>(goe_a)), vgeA(job.ge_a);
    const V vgoeB(static_cast<int16_t>(goe_b)), vgeB(job.ge_b);
    const V vzero(int16_t(0)), vninf(NINF), vtop(int16_t(32766));
    V vmax(int16_t(0));   // Local: the running maximum of H
    const auto ld = [](const int16_t* p) { V v; v.copy_from(p, stdx::vector_aligned); return v; };
    const auto st = [](int16_t* p, const V& v) { v.copy_to(p, stdx::vector_aligned); };

    for (int i = 1; i <= m; ++i) {
        const int16_t* P = prof + static_cast<std::size_t>(a[i - 1]) * sw;
        const int16_t left = h0(i);
        V vH = i16p_shift_in(ld(Hp + static_cast<std::size_t>(seg - 1) * W), h0(i - 1));
        // F into column 1 from column 0; the other lanes' first segment waits for lazy-F.
        V vF = i16p_shift_in(vninf, Linear ? sat16(int(left) - job.ge_a) : sat16(int(left) - goe_a));
        for (int s = 0; s < seg; ++s) {
            const std::size_t k = static_cast<std::size_t>(s) * W;
            const V up = ld(Hp + k);
            V h = i16p_adds(vH, ld(P + k));
            if constexpr (Local) h = stdx::max(h, vzero);
            if constexpr (Linear) {
                h = stdx::max(h, i16p_subs(up, vgeB));
                h = stdx::max(h, vF);
                st(Hc + k, h);
                if constexpr (Local) vmax = stdx::max(vmax, h);
                vF = i16p_subs(h, vgeA);   // h >= vF, so max(vF - ge, h - ge) is h - ge
            } else {
                V x = ld(X + k);
                h = stdx::max(h, x);
                h = stdx::max(h, vF);
                st(Hc + k, h);
                if constexpr (Local) vmax = stdx::max(vmax, h);
                const V hoB = i16p_subs(h, vgoeB);
                const V hoA = Sym ? hoB : i16p_subs(h, vgoeA);
                st(X + k, stdx::max(i16p_subs(x, vgeB), hoB));
                vF = stdx::max(i16p_subs(vF, vgeA), hoA);
            }
            vH = up;
        }
        // Lazy-F: carry F across the lane boundaries until no lane improves.
        vF = i16p_shift_in(vF, NINF);
        for (int pass = 0; pass < W; ++pass) {
            for (int s = 0; s < seg; ++s) {
                const std::size_t k = static_cast<std::size_t>(s) * W;
                const V hold = ld(Hc + k);
                const V h = stdx::max(hold, vF);
                st(Hc + k, h);
                if constexpr (Local) vmax = stdx::max(vmax, h);
                if constexpr (!Linear) st(X + k, stdx::max(ld(X + k), i16p_subs(h, vgoeB)));
                const V fn = i16p_subs(vF, vgeA);
                if (!i16p_any_gt(fn, Linear ? i16p_subs(hold, vgeA) : i16p_subs(hold, vgoeA))) goto row_done;
                vF = fn;
            }
            vF = i16p_shift_in(vF, NINF);
        }
    row_done:
        std::swap(Hp, Hc);
        if constexpr (Local) {
            if (i16p_any_gt(vmax, vtop)) { job.overflow = 1; job.score = 32767; return; }
        }
    }

    int score;
    if constexpr (Local) {
        score = 0;
        for (int l = 0; l < W; ++l) score = std::max(score, int(vmax[l]));
        job.overflow = 0;
    } else {
        if constexpr (Glocal) {
            score = h0(m);
            for (int s = 0; s < seg; ++s)
                for (int l = 0; l < W; ++l)
                    if (l * seg + s < n) score = std::max(score, int(Hp[static_cast<std::size_t>(s) * W + l]));
        } else {
            const int j = n - 1;
            score = Hp[static_cast<std::size_t>(j % seg) * W + j / seg];
        }
        job.overflow = score > job.gain - 32768 ? 0 : 1;
    }
    job.score = score;
}

// The affine kernel: the same recurrence without lazy-F -- the prefix scan (Rognes' /
// parasail's "scan" form).  Lazy-F is a data-dependent fixpoint, and with a small extend
// under a large open (BLOSUM62 11 + k) the carried F stays above H - goe along most of a
// row, so every row re-walks its segments once per lane boundary (protein L3000: 2300
// Mcell/s against the int32 D/X kernel's 3800 on AVX2).  Here a row is two fixed passes:
//   pass 1  Ht = max(H(diag) + s, X) (Local: and 0) per segment -- H without the
//           horizontal state -- and each lane's own running F over its segments, so its
//           last value T(l) is what lane l alone hands to lane l + 1;
//   carry   C(l), the F entering lane l's first segment: C(0) from column 0, C(l) =
//           max(T(l-1), C(l-1) - seg * ge) -- W - 1 steps on one vector;
//   pass 2  F from C down the segments, H = max(Ht, F), the next row's X.
// F over Ht alone is F over H (an open out of F loses to F's own extension, go >= 0).
// Every operation is still a saturating add / subtract or a max and only the diagonal
// adds, so the proof at the file's head stands as written; seg * ge_a must fit int16
// (the caller's test: one exact-or-clamped subtraction per lane hop), else the lazy-F
// kernel runs.  No ramp is formed (the D/X kernel's open + k * ge), which is what keeps
// DNA at L10000 in range.
template <bool Local, bool Glocal, bool Sym>
static void score16_scan(Score16Job& job) {
    using V = stdx::native_simd<int16_t>;
    constexpr int W = static_cast<int>(V::size());
    constexpr int16_t NINF = std::numeric_limits<int16_t>::lowest();
    const int m = job.m, n = job.n, nalpha = job.nalpha;
    const int seg = (n + W - 1) / W;
    const std::size_t sw = static_cast<std::size_t>(seg) * W;
    const unsigned char* a = job.a;
    const unsigned char* b = job.b;

    std::vector<int16_t>& sc = *job.scratch;
    const std::size_t need = static_cast<std::size_t>(nalpha + 3) * sw + 64;
    if (sc.size() < need) sc.resize(need);
    int16_t* base = reinterpret_cast<int16_t*>((reinterpret_cast<std::uintptr_t>(sc.data()) + 63) & ~std::uintptr_t(63));
    int16_t* prof = base;
    int16_t* Hp = prof + static_cast<std::size_t>(nalpha) * sw;
    int16_t* Hc = Hp + sw;
    int16_t* X = Hc + sw;

    bool used[256] = {};
    for (int i = 0; i < m; ++i) used[a[i]] = true;
    for (int c = 0; c < nalpha; ++c) {
        if (!used[c]) continue;
        const int16_t* row = job.blk + static_cast<std::size_t>(c) * nalpha;
        int16_t* p = prof + static_cast<std::size_t>(c) * sw;
        for (int s = 0; s < seg; ++s)
            for (int l = 0; l < W; ++l) {
                const int j = l * seg + s;
                p[static_cast<std::size_t>(s) * W + l] = j < n ? row[b[j]] : int16_t(0);
            }
    }
    const int goe_a = int(job.go_a) + job.ge_a, goe_b = int(job.go_b) + job.ge_b;
    auto sat16 = [](int v) { return static_cast<int16_t>(std::max(v, -32768)); };
    auto h0 = [&](int i) -> int16_t {
        if (Local || i == 0) return 0;
        return sat16(-(int(job.go_b) + i * int(job.ge_b)));
    };
    for (int s = 0; s < seg; ++s)
        for (int l = 0; l < W; ++l) {
            const int j = l * seg + s;   // column j + 1
            const std::size_t k = static_cast<std::size_t>(s) * W + l;
            if constexpr (Local || Glocal) Hp[k] = 0;
            else Hp[k] = j < n ? sat16(-(int(job.go_a) + (j + 1) * int(job.ge_a))) : NINF;
            X[k] = sat16(int(Hp[k]) - goe_b);
        }

    const V vgoeA(static_cast<int16_t>(goe_a)), vgeA(job.ge_a);
    const V vgoeB(static_cast<int16_t>(goe_b)), vgeB(job.ge_b);
    const V vhop(static_cast<int16_t>(seg * int(job.ge_a)));   // <= 32767: the caller's test
    const V vzero(int16_t(0)), vninf(NINF), vtop(int16_t(32766));
    V vmax(int16_t(0));   // Local: the running maximum of H
    const auto ld = [](const int16_t* p) { V v; v.copy_from(p, stdx::vector_aligned); return v; };
    const auto st = [](int16_t* p, const V& v) { v.copy_to(p, stdx::vector_aligned); };

    for (int i = 1; i <= m; ++i) {
        const int16_t* P = prof + static_cast<std::size_t>(a[i - 1]) * sw;
        const int16_t left = h0(i);
        V vH = i16p_shift_in(ld(Hp + static_cast<std::size_t>(seg - 1) * W), h0(i - 1));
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
        if constexpr (Local) {
            if (i16p_any_gt(vmax, vtop)) { job.overflow = 1; job.score = 32767; return; }
        }
    }

    int score;
    if constexpr (Local) {
        score = 0;
        for (int l = 0; l < W; ++l) score = std::max(score, int(vmax[l]));
        job.overflow = 0;
    } else {
        if constexpr (Glocal) {
            score = h0(m);
            for (int s = 0; s < seg; ++s)
                for (int l = 0; l < W; ++l)
                    if (l * seg + s < n) score = std::max(score, int(Hp[static_cast<std::size_t>(s) * W + l]));
        } else {
            const int j = n - 1;
            score = Hp[static_cast<std::size_t>(j % seg) * W + j / seg];
        }
        job.overflow = score > job.gain - 32768 ? 0 : 1;
    }
    job.score = score;
}

template <bool Local, bool Glocal>
[[gnu::always_inline]] static inline void score16_gm(Score16Job& job) {
    constexpr int W = static_cast<int>(stdx::native_simd<int16_t>::size());
    const bool sym = job.go_a == job.go_b && job.ge_a == job.ge_b;
    const bool scan = static_cast<long long>((job.n + W - 1) / W) * job.ge_a <= 32767 && job.variant != 1;
    if (job.linear)        score16_striped<Local, Glocal, true, false>(job);
    else if (scan && sym)  score16_scan<Local, Glocal, true>(job);
    else if (scan)         score16_scan<Local, Glocal, false>(job);
    else if (sym)          score16_striped<Local, Glocal, false, true>(job);
    else                   score16_striped<Local, Glocal, false, false>(job);
}
// The registered entry (LevelKernels::score_i16p).  Preconditions (the caller's): m, n >= 1,
// every gap parameter >= 0 with go + ge <= 32767 per side (linear: go = 0), every
// substitution score within [-32767, 32767], Global / Glocal job.gain (an upper bound on
// what any path's diagonals gain) <= 32766.
static void score16_entry(Score16Job& job) {
    if (job.local == 1)      score16_gm<true, false>(job);
    else if (job.local == 2) score16_gm<false, true>(job);
    else                     score16_gm<false, false>(job);
}
