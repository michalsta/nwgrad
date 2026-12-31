// ── The diagonal band, filled along anti-diagonals (Global, Full; the adaptive band) ──
//
// #include'd once per ISA level inside the level namespace (level_common.inc, the band
// unit: level_<name>_band.cpp).  The Global recurrence restricted to the diagonals
// k = j - i in [lo, hi] (lo <= min(0, n - m), hi >= max(0, n - m)); every cell outside
// reads as the sentinel.  The caller (band_try / band_path in simd_levels.cpp) proves
// that no path leaving the band reaches the score found, so the score -- and, in the
// code variant, every direction byte the walk reads -- is the full fill's.
//
// Layout.  Anti-diagonal t = i + j holds the cells k = lo + 2e + p, p = (t - lo) & 1,
// in slot e.  A cell's three predecessors sit one or two anti-diagonals back, at fixed
// offsets:
//     (i-1, j-1)  anti-diagonal t-2, slot e
//     (i,   j-1)  anti-diagonal t-1, slot e - 1 + p      (the horizontal move, Y)
//     (i-1, j  )  anti-diagonal t-1, slot e + p          (the vertical move, X)
// so no cell depends on another of its own vector: no lazy-F, no prefix scan, no carry,
// and the operations per cell are the scalar fill's, in its order -- bit-identical for
// every T, floating included.  Along a slot run i falls and j rises, so the codes come
// from A REVERSED (job.ar[x] = a[m - 1 - x]) and B forward, both contiguous.
//
// Substitution scores: job.sub == 1 compares the two code vectors and blends the match /
// mismatch score (a matrix with one diagonal and one off-diagonal value); 2 (few letters
// in A) blends, per letter of A, that letter's profile row along B (contiguous in j);
// 0 looks the slot run's scores up into a row first, scalar (the anti-diagonal walks A
// and B at once, so no single profile row is contiguous along it).
//
// Score only keeps D = max(M, X, Y) and X, Y of two anti-diagonals: the D/X form of
// score_kernel_impl.inl (both opens >= 0, the caller's precondition: an open from the
// state's own table is dominated by its extension, so opening from D gives the value of
// opening from max(M, Y) / max(M, X), bit for bit).  The code variant keeps M, X, Y apart
// and records Pointers' byte, M | X << 2 | Y << 4, from the same comparison chain
// (pick_code_mx, as kernels_pointers_impl.inl): Aligner::viterbi_affine_ptr is the
// reference.  Linear: one table; the code is viterbi_linear_ptr's (0 diagonal, 1 up,
// 2 left; diagonal before up before left on ties).
//
// Slots outside the table (i or j out of range) and outside the band hold the sentinel
// where a later cell reads them: the two slots on either side of each anti-diagonal's
// run are rewritten after it (a run moves by at most one slot a step, and a read reaches
// one slot past a run, two anti-diagonals later at most).  The vector loop overruns its
// run's top by up to W - 1 slots; those are never read before they are rewritten.
// Integers: every value an overrun slot can take is formed from sentinels and earlier
// values by the recurrence's own steps, so the quarter rule (scalar_traits.hpp) covers it
// as it covers the full fill's unreachable cells.  Sat (int16): every add and subtract
// clamps at the bottom and the sentinel is lowest(); the caller proves the result from
// the score (band_try: the int8 tier's argument at int16).

#ifndef NWGRAD_LEVEL_NS
#  error "band_kernel_impl.inl must be included inside a level namespace by a level TU"
#endif

// where(a == b, dst) = val and where(a < b, dst) = val.  Under clang at AVX-512 the
// std::simd mask of a 64-bit lane does not compile (kernels_impl.inl, "AVX-512/clang
// std::simd mask workaround"): those go through its avx512d_* substitutes.
// The row forms' helpers and the row lambda are forced inline in optimized builds only.
// Unoptimized (the sanitizer jobs build Debug), forcing them made one function of every
// row form of every kernel: gcc's ASan + UBSan compile of one level's unit went from 83 s
// and 1.0 GB to over ten minutes and 5 GB, and CI's runners died in the build step.
// Likewise the row's form (P1, Steady, Reg, Grid): template arguments when optimizing, six
// instantiations of the row a kernel; unoptimized, plain arguments of ONE body, the same
// statements under runtime tests, so the sanitizers run every form and compile it once.
#if defined(__OPTIMIZE__)
#  define NWGRAD_BAND_FORCE_INLINE [[gnu::always_inline]]
#  define NWGRAD_BAND_FORCE_INLINE_L __attribute__((always_inline))
#  define NWGRAD_BAND_ROW_SIG <bool P1, bool Steady, bool Reg, bool Grid>()
#  define NWGRAD_BAND_ROW(r, p1, steady, reg, grid) r.template operator()<p1, steady, reg, grid>()
#  define NWGRAD_BAND_IF(c) if constexpr (c)
#else
#  define NWGRAD_BAND_FORCE_INLINE
#  define NWGRAD_BAND_FORCE_INLINE_L
#  define NWGRAD_BAND_ROW_SIG (const bool P1, const bool Steady, const bool Reg, const bool Grid)
#  define NWGRAD_BAND_ROW(r, p1, steady, reg, grid) r(p1, steady, reg, grid)
#  define NWGRAD_BAND_IF(c) if (c)
#endif

template <class V>
NWGRAD_BAND_FORCE_INLINE static inline void band_set_eq(V& dst, const V& a, const V& b, const V& val) {
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
    if constexpr (sizeof(typename V::value_type) == 8) dst = avx512d_blend(avx512d_eq(a, b), dst, val);
    else stdx::where(a == b, dst) = val;
#else
    stdx::where(a == b, dst) = val;
#endif
}
template <class V>
NWGRAD_BAND_FORCE_INLINE static inline void band_set_lt(V& dst, const V& a, const V& b, const V& val) {
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
    if constexpr (sizeof(typename V::value_type) == 8) dst = avx512d_blend(avx512d_gt(b, a), dst, val);
    else stdx::where(a < b, dst) = val;
#else
    stdx::where(a < b, dst) = val;
#endif
}

// ── The previous anti-diagonal, one slot down or up, without a second load ──────────
// A step reads the row of t - 1 at two alignments (slots e and e - 1, or e + 1 and e).  As
// two loads, the offset one straddled two of the stores the step before had just made,
// which no store can forward: the load waits until both have left the store buffer.  With
// a narrow band (a probe is sqrt(L) wide: two or three vectors a row) those stores are a
// dozen instructions old, so nearly every row waited: nighthaven, AVX2, DNA L1200, per
// band cell, 0.23 ns (linear) / 0.32 (affine) at 6 % of the table against 0.06 / 0.09 with
// a band wide enough for the stores to have retired; ld_blocks.store_forward 2.4e8 a run.
// So every load and store is on one grid (vector k at slots kW .. kW + W - 1, whatever the
// row's first slot), where a load meets exactly one earlier store, and the offset view is a
// window of two neighbouring vectors, formed in registers: the same elements, so the same
// values.  Lanes outside the row are set to the sentinel before the store (they were scalar
// stores after it, which blocked the next load the same way).
template <class T, int Bytes> struct BandNV;
#define NWGRAD_BNV(T, B) template <> struct BandNV<T, B> { typedef T type __attribute__((vector_size(B))); };
NWGRAD_BNV(int16_t, 16) NWGRAD_BNV(int16_t, 32) NWGRAD_BNV(int16_t, 64)
NWGRAD_BNV(int32_t, 16) NWGRAD_BNV(int32_t, 32) NWGRAD_BNV(int32_t, 64)
NWGRAD_BNV(int64_t, 16) NWGRAD_BNV(int64_t, 32) NWGRAD_BNV(int64_t, 64)
NWGRAD_BNV(float, 16) NWGRAD_BNV(float, 32) NWGRAD_BNV(float, 64)
NWGRAD_BNV(double, 16) NWGRAD_BNV(double, 32) NWGRAD_BNV(double, 64)
#undef NWGRAD_BNV
#if !defined(NWGRAD_BAND_SHIFT_LOADS) && defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define NWGRAD_BAND_SHIFT_REG 1
#endif
#endif
#ifdef NWGRAD_BAND_SHIFT_REG
// Lanes Off .. Off + W - 1 of the pair (a, b): one contiguous window (AVX2 vperm2i128 +
// vpalignr, AVX-512 valign / vpermt2w, NEON ext).
template <class NV, int Off, std::size_t... I>
NWGRAD_BAND_FORCE_INLINE static inline NV band_window_(NV a, NV b, std::index_sequence<I...>) {
    return __builtin_shufflevector(a, b, (Off + static_cast<int>(I))...);
}
#endif
// The row at slots e - 1 .. e + W - 2: prev = slots e - W .., cur = slots e .. (at = &row[e]).
template <class V>
NWGRAD_BAND_FORCE_INLINE static inline V band_down1(const V& prev, const V& cur, const typename V::value_type* at) {
#ifdef NWGRAD_BAND_SHIFT_REG
    using T = typename V::value_type;
    constexpr int W = static_cast<int>(V::size());
    using NV = typename BandNV<T, static_cast<int>(sizeof(T)) * W>::type;
    (void)at;
    return V(band_window_<NV, W - 1>(static_cast<NV>(prev), static_cast<NV>(cur), std::make_index_sequence<V::size()>{}));
#else
    (void)prev; (void)cur;
    V v; v.copy_from(at - 1, stdx::element_aligned); return v;
#endif
}
// The row at slots e + 1 .. e + W: cur = slots e .., next = slots e + W ..
template <class V>
NWGRAD_BAND_FORCE_INLINE static inline V band_up1(const V& cur, const V& next, const typename V::value_type* at) {
#ifdef NWGRAD_BAND_SHIFT_REG
    using T = typename V::value_type;
    constexpr int W = static_cast<int>(V::size());
    using NV = typename BandNV<T, static_cast<int>(sizeof(T)) * W>::type;
    (void)at;
    return V(band_window_<NV, 1>(static_cast<NV>(cur), static_cast<NV>(next), std::make_index_sequence<V::size()>{}));
#else
    (void)cur; (void)next;
    V v; v.copy_from(at + 1, stdx::element_aligned); return v;
#endif
}

// pick_code_mx (kernels_pointers_impl.inl), with the same substitute.
template <class V>
[[gnu::always_inline]] static inline V band_pick(const V& mx, const V& m, const V& x, const V& y,
                                                 const V& vzero, const V& vone, const V& vtwo) {
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
    if constexpr (sizeof(typename V::value_type) == 8) {
        V k = avx512d_blend(avx512d_ge(x, y), vtwo, vone);
        return avx512d_blend(avx512d_eq(mx, m), k, vzero);
    } else {
        return pick_code_mx(mx, m, x, y, vzero, vone, vtwo);
    }
#else
    return pick_code_mx(mx, m, x, y, vzero, vone, vtwo);
#endif
}

// The code store.  NT (x86-64, BandJob::nt, 8 lanes or more): non-temporal, 8 bytes at a time -- one
// sequential stream along the anti-diagonal's row, so the write-combining buffers fill whole
// lines and the table is written without being read first (no RFO).  For tables past the
// cache with several workers, where the fill is bound by memory bandwidth (band_run).
template <class T, int W, bool NT>
[[gnu::always_inline]] static inline void band_store_codes(const stdx::native_simd<T>& c, unsigned char* dst) {
#if defined(__x86_64__) && defined(__SSE2__)
    if constexpr (NT && W >= 8 && W % 8 == 0) {
        alignas(64) unsigned char tmp[W];
        store_codes<T, W>(c, tmp);
        for (int k = 0; k < W; k += 8) {
            long long v;
            std::memcpy(&v, tmp + k, 8);
            _mm_stream_si64(reinterpret_cast<long long*>(dst + k), v);
        }
        return;
    }
#endif
    store_codes<T, W>(c, dst);
}

// Sub 0's scores, gathered (AVX2 and up).  The scalar lookup costs three loads and a store
// a cell against ~0.2 cycles for the rest of the cell, so it was the looked-up band's cost
// (protein: 3-5x a compared cell).  `tab` is the block re-laid at a power-of-two row
// stride (index (a << sh) | b) in 4-byte entries for 2- and 4-byte lanes and 8-byte
// entries for 8-byte ones; 16 / 8 / 4 cells a step, the tail scalar from the same table.
// Values are loaded, never computed: bit-identical.
#if defined(__AVX2__)
#define NWGRAD_BAND_GATHER 1
template <class T>
[[gnu::always_inline]] static inline void band_gather_scores(T* dst, const unsigned char* a, const unsigned char* b,
                                                             int cnt, const unsigned char* tab, int sh) {
    const __m128i vsh = _mm_cvtsi32_si128(sh);
    const auto idx8 = [&](int e) {
        const __m256i ia = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + e)));
        const __m256i ib = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + e)));
        return _mm256_or_si256(_mm256_sll_epi32(ia, vsh), ib);
    };
    int e = 0;
    if constexpr (sizeof(T) == 2) {
        const int* t32 = reinterpret_cast<const int*>(tab);
        for (; e + 16 <= cnt; e += 16) {
            const __m256i g0 = _mm256_i32gather_epi32(t32, idx8(e), 4);
            const __m256i g1 = _mm256_i32gather_epi32(t32, idx8(e + 8), 4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + e),
                                _mm256_permute4x64_epi64(_mm256_packs_epi32(g0, g1), 0xD8));
        }
        for (; e < cnt; ++e) {
            int v; std::memcpy(&v, tab + 4 * ((static_cast<std::size_t>(a[e]) << sh) | b[e]), 4);
            dst[e] = static_cast<T>(v);
        }
    } else if constexpr (sizeof(T) == 4) {
        const int* t32 = reinterpret_cast<const int*>(tab);
        for (; e + 8 <= cnt; e += 8)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + e), _mm256_i32gather_epi32(t32, idx8(e), 4));
        for (; e < cnt; ++e) std::memcpy(dst + e, tab + 4 * ((static_cast<std::size_t>(a[e]) << sh) | b[e]), 4);
    } else {
        const long long* t64 = reinterpret_cast<const long long*>(tab);
        for (; e + 4 <= cnt; e += 4) {
            int a4, b4; std::memcpy(&a4, a + e, 4); std::memcpy(&b4, b + e, 4);
            const __m128i ix = _mm_or_si128(_mm_sll_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(a4)), vsh),
                                            _mm_cvtepu8_epi32(_mm_cvtsi32_si128(b4)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + e), _mm256_i32gather_epi64(t64, ix, 8));
        }
        for (; e < cnt; ++e) std::memcpy(dst + e, tab + 8 * ((static_cast<std::size_t>(a[e]) << sh) | b[e]), 8);
    }
}
#endif

template <class T, bool Linear, bool Codes, int Sub, bool Sat, bool NT = false>
static void band_antidiag(BandJob<T>& job) {
    using V = stdx::native_simd<T>;
    constexpr int W = static_cast<int>(V::size());
    constexpr T NINF = nw_ninf_s<T, Sat>;
    constexpr int PADL = W;     // vector -1 of a row (the grid's sentinel vector below slot 0)
    const int m = job.m, n = job.n, lo = job.lo, hi = job.hi;
    const int Wd = (hi - lo) / 2 + 1;
    const std::size_t rowsz = static_cast<std::size_t>(PADL + Wd + 2 * W + 2);   // .. and one past the last
    // Rows: three generations of each kept table (the oldest is the one being written),
    // then the looked-up scores.
    constexpr int kTables = Linear ? 1 : 3;
    const std::size_t need = rowsz * (3 * kTables + 1) + 2 * W;
    std::vector<T>& sc = *job.scratch;
    // (Sub 0 with the gather: its table behind the rows, in T units)
    [[maybe_unused]] int gsh = 0;
    [[maybe_unused]] std::size_t gelems = 0;
#ifdef NWGRAD_BAND_GATHER
    if constexpr (Sub == 0) {
        while ((std::size_t(1) << gsh) < static_cast<std::size_t>(job.nalpha)) ++gsh;
        const std::size_t ebytes = sizeof(T) == 8 ? 8 : 4;
        gelems = ((static_cast<std::size_t>(job.nalpha) << gsh) * ebytes + sizeof(T) - 1) / sizeof(T) + 64;
    }
#endif
    if (sc.size() < need + gelems) sc.resize(need + gelems);
    std::fill(sc.begin(), sc.begin() + static_cast<std::ptrdiff_t>(rowsz * 3 * kTables), NINF);
    // The looked-up scores start at zero: the vector loop reads up to W - 1 slots past a
    // run, and the scratch is reused -- a stale sentinel there (an earlier problem's table
    // row) added to a sentinel overflowed int16 in those never-read lanes (UBSan).
    std::fill(sc.begin() + static_cast<std::ptrdiff_t>(rowsz * 3 * kTables), sc.begin() + static_cast<std::ptrdiff_t>(need), T(0));
    T* base = sc.data() + PADL;
    // g[q][tb]: generation q (0 = t being written, 1 = t-1, 2 = t-2) of table tb
    // (affine score only: D, X, Y; affine codes: M, X, Y; linear: H).
    T* g[3][3];
    for (int q = 0; q < 3; ++q)
        for (int tb = 0; tb < kTables; ++tb)
            g[q][tb] = base + rowsz * static_cast<std::size_t>(q * kTables + tb);
    T* sbuf = base + rowsz * static_cast<std::size_t>(3 * kTables);
#ifdef NWGRAD_BAND_GATHER
    [[maybe_unused]] unsigned char* gtab = nullptr;
    if constexpr (Sub == 0) {
        gtab = reinterpret_cast<unsigned char*>(sc.data() + need);
        const std::size_t na = static_cast<std::size_t>(job.nalpha);
        for (std::size_t c = 0; c < na; ++c)
            for (std::size_t d = 0; d < na; ++d) {
                const T v = job.blk[c * na + d];
                unsigned char* at = gtab + (sizeof(T) == 8 ? 8 : 4) * ((c << gsh) | d);
                if constexpr (sizeof(T) == 2) { const int w = static_cast<int>(v); std::memcpy(at, &w, 4); }
                else std::memcpy(at, &v, sizeof(T));
            }
    }
#endif

    const T go_a = job.go_a, ge_a = job.ge_a, go_b = job.go_b, ge_b = job.ge_b;
    const V vgoA(go_a), vgeA(ge_a), vgoB(go_b), vgeB(ge_b);
    const V vmatch(job.s_match), vmis(job.s_mis);
    [[maybe_unused]] const V vzero(T(0)), vone(T(1)), vtwo(T(2)), v4(T(4)), v8(T(8)), v16(T(16)), v32(T(32));
    const unsigned char* ar = job.ar;
    const unsigned char* bb = job.b;
    [[maybe_unused]] const T* blk = job.blk;
    [[maybe_unused]] const std::size_t nalpha = static_cast<std::size_t>(job.nalpha);
    // Sub 2: one profile row per letter of A (job.prof, row k for code job.prof_code[k]).
    [[maybe_unused]] const T* prof = job.prof;
    [[maybe_unused]] const std::size_t pstride = job.prof_stride;
    [[maybe_unused]] const int nprof = job.nprof;
    [[maybe_unused]] V vcode[8];
    if constexpr (Sub == 2) for (int k = 0; k < 8; ++k) vcode[k] = V(static_cast<T>(job.prof_code[k]));
    const auto ld = [](const T* p) { V v; v.copy_from(p, stdx::element_aligned); return v; };
    const auto st = [](T* p, const V& v) { v.copy_to(p, stdx::element_aligned); };
    const auto ldc = [](const unsigned char* p) { V v; v.copy_from(p, stdx::element_aligned); return v; };
    const V viota([](int i) { return static_cast<T>(i); });
    const V vninf(NINF);

    // A border cell's value, as the scalar fills form it; the saturating regime clamps it
    // at the bottom, as every other value.
    const auto border = [](T go, T ge, int t) -> T {
        if constexpr (Sat) {
            const long long v = -(static_cast<long long>(go) + static_cast<long long>(t) * ge);
            return static_cast<T>(std::max<long long>(v, std::numeric_limits<T>::lowest()));
        } else {
            return static_cast<T>(-(go + static_cast<T>(t) * ge));
        }
    };
    // Anti-diagonal 0: the cell (0, 0), into generation 1 (the first step writes 0, reads 1 and 2).
    {
        const int p = (0 - lo) & 1;
        const int e = (0 - lo - p) / 2;
        g[1][0][e] = T(0);   // D, M or H; X and Y stay the sentinel
        if constexpr (Codes) job.codes[static_cast<std::size_t>(e)] = 3;
    }

    // STEADY rows: the whole band, no border cell (kmin == lo, kmax == hi, t past both
    // borders' cells).  Nearly every row of a narrow band is one, and a narrow row is two or
    // three vectors, so what a row costs is its bookkeeping: there the row's extent is two
    // constants (by parity) and the first vector needs no trimming.
    const int tS = std::max(hi, -lo) + 1, tE = std::min(2 * m + lo, 2 * n - hi);
    // The grid rows with register windows: where they measured faster, which is 256-bit
    // vectors of 16- / 32-bit lanes, up to this many vectors a row.  nighthaven (AVX2),
    // 2 %-substituted DNA pairs, time / the original rows: int16 lanes, 3 vectors a row
    // (L1200) linear 0.83, affine 0.87, paths 0.80-0.86; 5 vectors (L5000) 0.78 / 0.91; 11
    // vectors 0.93 / 0.98; float32 lanes, 5 vectors, 0.93 / 0.86, paths 0.81.  Slower, so
    // left on the original rows: double lanes (9 vectors: linear 1.05, affine 1.13) and both
    // SSE levels (128-bit: L1200 1.03-1.19 at sse4, 1.10-1.28 at sse2; L5000 1.25 / 1.30).
    // AVX-512 and NEON: not timed, the original rows.  job.rows forces either form
    // (NWGRAD_BAND_ROWS, simd_levels.hpp).
#if defined(NWGRAD_BAND_SHIFT_REG) && defined(__AVX2__) && !defined(__AVX512F__)
    const bool reg_auto = sizeof(T) < 8 && W >= 8 && (Wd + W - 1) / W <= (Linear ? 16 : 10);
#else
    const bool reg_auto = false;
#endif
    const bool reg = job.rows == 1 || (job.rows == 0 && reg_auto);
    // job.want_hash: every row as stored -- its cells, the two sentinels either side, its
    // codes -- which both forms must write alike (band_rows_mode).
    unsigned long long hsh = 0;
    const auto hmix = [&hsh](unsigned long long v) { hsh = (hsh ^ v) * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull; };
    const auto hval = [&hmix](T v) { unsigned long long u = 0; std::memcpy(&u, &v, sizeof(T)); hmix(u); };
    for (int t = 1; t <= m + n; ++t) {
        const int p = (t - lo) & 1;
        const bool steady = t >= tS && t <= tE;
        int e_lo = 0, e_hi = (hi - lo - p) >> 1;
        if (!steady) {
            const int kmin = std::max({lo, -t, t - 2 * m});
            const int kmax = std::min({hi, t, 2 * n - t});
            e_lo = (kmin - lo - p + 1) >> 1;
            e_hi = (kmax - lo - p) >> 1;
        }
        const int i0 = (t - lo - p) / 2;        // i = i0 - e
        const int j0 = (t + lo + p) >> 1;       // j = j0 + e
        int el = e_lo, eh = e_hi;
        const bool top = !steady && e_hi >= e_lo && i0 - e_hi == 0;    // the cell (0, t)
        const bool left = !steady && e_hi >= e_lo && j0 + e_lo == 0;   // the cell (t, 0)
        if (top) --eh;
        if (left) ++el;
        const unsigned char* arow = ar + (m - i0);           // code of a_i at arow[e]
        const unsigned char* brow = bb + (j0 - 1);           // code of b_j at brow[e]
        unsigned char* crow = Codes ? job.codes + static_cast<std::size_t>(t) * job.cstride : nullptr;
        if constexpr (Sub == 0) {
#ifdef NWGRAD_BAND_GATHER
            if (eh >= el) band_gather_scores<T>(sbuf + el, arow + el, brow + el, eh - el + 1, gtab, gsh);
#else
            for (int e = el; e <= eh; ++e)
                sbuf[e] = blk[static_cast<std::size_t>(arow[e]) * nalpha + brow[e]];
#endif
        }
        // Vectors kb .. ke of the grid hold the row's cells el .. eh.
        const int kb_row = el / W, ke = eh / W;
        const V cut_lo(static_cast<T>(el - kb_row * W)), cut_hi(static_cast<T>(eh - ke * W));
        // Three forms of a row.  Grid, Reg: vectors on the grid, the offset view of t - 1 a
        // window of two of them (the steady rows of a narrow band).  Grid alone: the same
        // stores, the offset view loaded (that band's other rows).  Neither: vectors from the
        // row's first cell, running past its last (a wide band: its stores have long retired
        // when the next row loads them, and the trimming costs its rows ~10 %).
        const auto row = [&] NWGRAD_BAND_ROW_SIG NWGRAD_BAND_FORCE_INLINE_L {
        const int kb = Steady ? 0 : kb_row;
        const int e0 = Grid ? kb * W : el, e1 = Grid ? ke * W : eh;
        V cur[3], nbr[3];   // of t - 1: vector k, and its neighbour (k - 1 when p = 0, k + 1 when p = 1)
        NWGRAD_BAND_IF(Reg)
        for (int tb = 0; tb < kTables; ++tb) {
            NWGRAD_BAND_IF(P1) cur[tb] = ld(g[1][tb] + kb * W);
            else              nbr[tb] = ld(g[1][tb] + (kb - 1) * W);
        }
        for (int e = e0; e <= e1; e += W) {
            V atv[3], ath[3];   // the rows of t - 1 at e + voff and at e + hoff
            for (int tb = 0; tb < kTables; ++tb) {
                NWGRAD_BAND_IF(!Reg) {
                    atv[tb] = ld(g[1][tb] + e + (P1 ? 1 : 0));
                    ath[tb] = ld(g[1][tb] + e + (P1 ? 0 : -1));
                } else NWGRAD_BAND_IF(P1) {   // voff 1, hoff 0
                    nbr[tb] = ld(g[1][tb] + e + W);
                    atv[tb] = band_up1(cur[tb], nbr[tb], g[1][tb] + e);
                    ath[tb] = cur[tb];
                } else {              // voff 0, hoff -1
                    cur[tb] = ld(g[1][tb] + e);
                    atv[tb] = cur[tb];
                    ath[tb] = band_down1(nbr[tb], cur[tb], g[1][tb] + e);
                }
            }
            // Lanes outside el .. eh take the sentinel (band_set_lt: where a < b).
            const auto trim = [&]([[maybe_unused]] V& v) NWGRAD_BAND_FORCE_INLINE_L {
                NWGRAD_BAND_IF(Grid) {
                    NWGRAD_BAND_IF(!Steady) if (e == e0) band_set_lt(v, viota, cut_lo, vninf);
                    if (e == e1) band_set_lt(v, cut_hi, viota, vninf);
                }
            };
            V s;
            if constexpr (Sub == 1) {
                s = vmis;
                band_set_eq(s, ldc(arow + e), ldc(brow + e), vmatch);
            } else if constexpr (Sub == 2) {
                const V av = ldc(arow + e);
                s = ld(prof + (j0 - 1) + e);
                for (int k = 1; k < nprof; ++k)
                    band_set_eq(s, av, vcode[k], ld(prof + static_cast<std::size_t>(k) * pstride + (j0 - 1) + e));
            } else {
                s = ld(sbuf + e);
            }
            if constexpr (Linear) {
                const V d0 = vadd<Sat>(ld(g[2][0] + e), s);
                const V u = vsub<Sat>(atv[0], vgeB);
                const V l = vsub<Sat>(ath[0], vgeA);
                const V tu = stdx::max(d0, u);
                V h = stdx::max(tu, l);
                trim(h);
                st(g[0][0] + e, h);
                if constexpr (Codes) {
                    V c = vzero;
                    band_set_lt(c, d0, u, vone);
                    band_set_lt(c, tu, l, vtwo);
                    band_store_codes<T, W, NT>(c, crow + e);
                }
            } else if constexpr (!Codes) {
                const V mv = vadd<Sat>(ld(g[2][0] + e), s);
                V x = stdx::max(vsub<Sat>(vsub<Sat>(atv[0], vgoB), vgeB), vsub<Sat>(atv[1], vgeB));
                V y = stdx::max(vsub<Sat>(vsub<Sat>(ath[0], vgoA), vgeA), vsub<Sat>(ath[2], vgeA));
                V d = stdx::max(stdx::max(mv, x), y);
                trim(x); trim(y); trim(d);
                st(g[0][1] + e, x);
                st(g[0][2] + e, y);
                st(g[0][0] + e, d);
            } else {
                const V dM = ld(g[2][0] + e), dX = ld(g[2][1] + e), dY = ld(g[2][2] + e);
                const V dmx = stdx::max(stdx::max(dM, dX), dY);
                V mv = vadd<Sat>(dmx, s);
                const V km = band_pick(dmx, dM, dX, dY, vzero, vone, vtwo);
                const V ux = vsub<Sat>(vsub<Sat>(atv[0], vgoB), vgeB);
                const V vx = vsub<Sat>(atv[1], vgeB);
                const V wx = vsub<Sat>(vsub<Sat>(atv[2], vgoB), vgeB);
                V x = stdx::max(stdx::max(ux, vx), wx);
                const V kx = band_pick(x, ux, vx, wx, vzero, v4, v8);
                const V uy = vsub<Sat>(vsub<Sat>(ath[0], vgoA), vgeA);
                const V vy = vsub<Sat>(vsub<Sat>(ath[1], vgoA), vgeA);
                const V wy = vsub<Sat>(ath[2], vgeA);
                V y = stdx::max(stdx::max(uy, vy), wy);
                const V ky = band_pick(y, uy, vy, wy, vzero, v16, v32);
                trim(mv); trim(x); trim(y);
                st(g[0][0] + e, mv);
                st(g[0][1] + e, x);
                st(g[0][2] + e, y);
                band_store_codes<T, W, NT>(km + kx + ky, crow + e);
            }
            NWGRAD_BAND_IF(Reg)
            for (int tb = 0; tb < kTables; ++tb) {
                NWGRAD_BAND_IF(P1) cur[tb] = nbr[tb];
                else              nbr[tb] = cur[tb];
            }
        }
        };
        if (!reg) {
            if (p) NWGRAD_BAND_ROW(row, true, false, false, false);
            else   NWGRAD_BAND_ROW(row, false, false, false, false);
            for (int tb = 0; tb < kTables; ++tb) {
                T* r = g[0][tb];
                r[e_lo - 2] = NINF; r[e_lo - 1] = NINF;
                r[e_hi + 1] = NINF; r[e_hi + 2] = NINF;
            }
        } else if (steady) {
            if (p) NWGRAD_BAND_ROW(row, true, true, true, true);
            else   NWGRAD_BAND_ROW(row, false, true, true, true);
            // (vector -1 holds sentinels in every generation: nothing but sentinels is ever stored there)
            if (e_hi + 2 >= (ke + 1) * W)
                for (int tb = 0; tb < kTables; ++tb) st(g[0][tb] + (ke + 1) * W, vninf);
        } else if (eh >= el) {
            if (p) NWGRAD_BAND_ROW(row, true, false, false, true);
            else   NWGRAD_BAND_ROW(row, false, false, false, true);
            // The two sentinels below e_lo and above e_hi that no stored vector covered.
            for (int tb = 0; tb < kTables; ++tb) {
                if (e_lo - 2 < kb_row * W) st(g[0][tb] + (kb_row - 1) * W, vninf);
                if (e_hi + 2 >= (ke + 1) * W) st(g[0][tb] + (ke + 1) * W, vninf);
            }
        } else {
            for (int tb = 0; tb < kTables; ++tb) {
                T* r = g[0][tb];
                r[e_lo - 2] = NINF; r[e_lo - 1] = NINF;
                r[e_hi + 1] = NINF; r[e_hi + 2] = NINF;
            }
        }
        // The border cells, as the scalar fills write them.
        if (top) {
            const T yb = border(go_a, ge_a, t);
            if constexpr (Linear) g[0][0][e_hi] = yb;
            else if constexpr (!Codes) { g[0][0][e_hi] = yb; g[0][1][e_hi] = NINF; g[0][2][e_hi] = yb; }
            else { g[0][0][e_hi] = NINF; g[0][1][e_hi] = NINF; g[0][2][e_hi] = yb; }
        }
        if (left) {
            const T xb = border(go_b, ge_b, t);
            if constexpr (Linear) g[0][0][e_lo] = xb;
            else if constexpr (!Codes) { g[0][0][e_lo] = xb; g[0][1][e_lo] = xb; g[0][2][e_lo] = NINF; }
            else { g[0][0][e_lo] = NINF; g[0][1][e_lo] = xb; g[0][2][e_lo] = NINF; }
        }
        if (job.want_hash) [[unlikely]] {
            for (int tb = 0; tb < kTables; ++tb)
                for (int e = e_lo - 2; e <= e_hi + 2; ++e) hval(g[0][tb][e]);
            if constexpr (Codes) for (int e = el; e <= eh; ++e) hmix(crow[e]);
        }
        for (int tb = 0; tb < kTables; ++tb) {
            T* r = g[2][tb]; g[2][tb] = g[1][tb]; g[1][tb] = g[0][tb]; g[0][tb] = r;
        }
    }

#if defined(__x86_64__) && defined(__SSE2__)
    if constexpr (NT) _mm_sfence();
#endif
    job.hash = hsh;
    // The cell (m, n), in generation 1 now.
    const int t = m + n, p = (t - lo) & 1;
    const int e = ((n - m) - lo - p) / 2;
    if constexpr (Linear) {
        job.score = g[1][0][e];
        job.end_state = 0;
    } else if constexpr (!Codes) {
        job.score = g[1][0][e];
        job.end_state = 0;
    } else {
        const T vm = g[1][0][e], vx = g[1][1][e], vy = g[1][2][e];
        job.score = std::max({vm, vx, vy});
        job.end_state = (vm >= vx && vm >= vy) ? 0 : (vx >= vy ? 1 : 2);
    }
}

template <class T, bool Sat, bool Linear, bool Codes>
[[gnu::always_inline]] static inline void band_dispatch_sub(BandJob<T>& job) {
#if defined(__x86_64__) && defined(__SSE2__)
    if constexpr (Codes && stdx::native_simd<T>::size() >= 8)
        if (job.nt) {
            if (job.sub == 1)      band_antidiag<T, Linear, true, 1, Sat, true>(job);
            else if (job.sub == 2) band_antidiag<T, Linear, true, 2, Sat, true>(job);
            else                   band_antidiag<T, Linear, true, 0, Sat, true>(job);
            return;
        }
#endif
    if (job.sub == 1)      band_antidiag<T, Linear, Codes, 1, Sat>(job);
    else if (job.sub == 2) band_antidiag<T, Linear, Codes, 2, Sat>(job);
    else                   band_antidiag<T, Linear, Codes, 0, Sat>(job);
}
template <class T, bool Sat>
[[gnu::always_inline]] static inline void band_dispatch(BandJob<T>& job) {
    const bool codes = job.codes != nullptr;
    if (job.linear) { if (codes) band_dispatch_sub<T, Sat, true, true>(job);  else band_dispatch_sub<T, Sat, true, false>(job); }
    else            { if (codes) band_dispatch_sub<T, Sat, false, true>(job); else band_dispatch_sub<T, Sat, false, false>(job); }
}
// The registered entry (TypedKernels<T>::band).  Preconditions (the caller's): m, n >= 1,
// lo <= min(0, n - m) - 1, hi >= max(0, n - m) + 1, every gap parameter >= 0 (linear:
// go = 0), finite parameters; job.sat (int16 only) selects the saturating regime, whose
// result the caller must prove by the score it returns (band_try), else the plain integer
// regime under the quarter rule; job.ar and job.b readable for native_simd<T>::size()
// bytes past their ends; job.codes (code variant) holds (m + n + 1) rows of job.cstride
// >= (hi - lo) / 2 + 1 + size() bytes.
template <class T>
static void band_entry(BandJob<T>& job) {
    if constexpr (nw_sat<T>) { if (job.sat) { band_dispatch<T, true>(job); return; } }
    band_dispatch<T, false>(job);
}
