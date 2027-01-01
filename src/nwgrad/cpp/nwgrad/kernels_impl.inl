// ── Leveled affine Viterbi kernels ────────────────────────────────────────────
//
// This file is #include'd once per ISA level, inside that level's namespace, by a
// level TU that has already `#include <experimental/simd>` and the common headers
// (so `stdx`, DpBufferT, ViterbiJob are all visible in the global namespace).  Compiled
// with that level's real -march flag, so `stdx::native_simd<T>` here is the right
// width: for T=double 2 (sse2/neon), 4 (avx2), 8 (avx512); for T=float it is doubled
// (4 / 8 / 16), which is the whole point of the float32 precision — twice the lanes.
//
// THE ODR RULE: no std::simd type leaves this file.  Every entry takes plain data
// (ViterbiJob<T>) and uses std::simd on locals only.  Distinct native width per level
// keeps the std::simd instantiations from COMDAT-folding across the level TUs.
//
// The striped kernel covers affine Full (Global + Local — Local adds M-clamp-to-0 and
// an argmax) and is instantiated once per precision T (double and float).  GuideBanded
// still falls through to the row-wise kernel.  The striped forward writes VM/VX/VY in
// Farrar striped layout directly (no de-stripe copy); aligner.hpp's cell_index() reads
// the same layout, so the traceback/hard_grad see the tables the fill wrote.

#ifndef NWGRAD_LEVEL_NS
#  error "kernels_impl.inl must be included inside a level namespace by a level TU"
#endif

// ── AVX-512/clang std::simd mask workaround (T=double only), shared ──────────
// libstdc++'s <experimental/simd> mask path fails to COMPILE under clang at AVX-512
// width for T=double — its 512-bit mask reduction (_MaskImplX86Mixin::_S_to_bits)
// asserts the vector's 64-bit lane type is `long` (GCC's canonical 8-byte int), but
// clang canonicalizes it `long long`, so `static_assert(is_same_v<long long, long>)`
// fires (experimental/bits/simd_x86.h:4232) — a fixed mismatch in each compiler's
// type model, unaffected by clang or libstdc++ version (checked clang 18-22,
// libstdc++ 13-15 and current GCC trunk simd_x86.h — none guard this path). Below
// this file's own early-exit workaround (a reduction to bool) are two more general
// substitutes for `stdx::where(cond, dest) = value` compare-and-select, used by
// kernels_pointers_impl.inl and hb_kernel_impl.inl (both #include'd after this file,
// so these are visible there). T=float is untouched — its 32-bit lane type is `int`
// on both compilers, so the std::simd form still compiles. -DNWGRAD_STD_SIMD_AVX512_MASK_OK
// forces the std::simd form back if a future clang/libstdc++ pairing compiles it.
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
static inline __mmask8 avx512d_ge(stdx::native_simd<double> a, stdx::native_simd<double> b) {
    alignas(64) double aa[8], bb[8];
    a.copy_to(aa, stdx::element_aligned);
    b.copy_to(bb, stdx::element_aligned);
    return _mm512_cmp_pd_mask(_mm512_load_pd(aa), _mm512_load_pd(bb), _CMP_GE_OQ);
}
static inline __mmask8 avx512d_gt(stdx::native_simd<double> a, stdx::native_simd<double> b) {
    alignas(64) double aa[8], bb[8];
    a.copy_to(aa, stdx::element_aligned);
    b.copy_to(bb, stdx::element_aligned);
    return _mm512_cmp_pd_mask(_mm512_load_pd(aa), _mm512_load_pd(bb), _CMP_GT_OQ);
}
// Same semantics as `stdx::where(mask, dest) = value`: lanes where the mask bit is
// set take `value`, the rest keep `dest`.
static inline stdx::native_simd<double> avx512d_blend(__mmask8 k, stdx::native_simd<double> dest,
                                                       stdx::native_simd<double> value) {
    alignas(64) double da[8], va[8], out[8];
    dest.copy_to(da, stdx::element_aligned);
    value.copy_to(va, stdx::element_aligned);
    _mm512_store_pd(out, _mm512_mask_blend_pd(k, _mm512_load_pd(da), _mm512_load_pd(va)));
    stdx::native_simd<double> res;
    res.copy_from(out, stdx::element_aligned);
    return res;
}
// The int64 lane hits the same assertion (its mask is the same 64-bit lane type), so the
// same three helpers exist for it over the epi64 intrinsics.
static inline __mmask8 avx512d_ge(stdx::native_simd<int64_t> a, stdx::native_simd<int64_t> b) {
    alignas(64) int64_t aa[8], bb[8];
    a.copy_to(aa, stdx::element_aligned);
    b.copy_to(bb, stdx::element_aligned);
    return _mm512_cmpge_epi64_mask(_mm512_load_si512(aa), _mm512_load_si512(bb));
}
static inline __mmask8 avx512d_gt(stdx::native_simd<int64_t> a, stdx::native_simd<int64_t> b) {
    alignas(64) int64_t aa[8], bb[8];
    a.copy_to(aa, stdx::element_aligned);
    b.copy_to(bb, stdx::element_aligned);
    return _mm512_cmpgt_epi64_mask(_mm512_load_si512(aa), _mm512_load_si512(bb));
}
static inline stdx::native_simd<int64_t> avx512d_blend(__mmask8 k, stdx::native_simd<int64_t> dest,
                                                        stdx::native_simd<int64_t> value) {
    alignas(64) int64_t da[8], va[8], out[8];
    dest.copy_to(da, stdx::element_aligned);
    value.copy_to(va, stdx::element_aligned);
    _mm512_store_si512(out, _mm512_mask_blend_epi64(k, _mm512_load_si512(da), _mm512_load_si512(va)));
    stdx::native_simd<int64_t> res;
    res.copy_from(out, stdx::element_aligned);
    return res;
}
static inline __mmask8 avx512d_eq(stdx::native_simd<double> a, stdx::native_simd<double> b) {
    alignas(64) double aa[8], bb[8];
    a.copy_to(aa, stdx::element_aligned);
    b.copy_to(bb, stdx::element_aligned);
    return _mm512_cmp_pd_mask(_mm512_load_pd(aa), _mm512_load_pd(bb), _CMP_EQ_OQ);
}
static inline __mmask8 avx512d_eq(stdx::native_simd<int64_t> a, stdx::native_simd<int64_t> b) {
    alignas(64) int64_t aa[8], bb[8];
    a.copy_to(aa, stdx::element_aligned);
    b.copy_to(bb, stdx::element_aligned);
    return _mm512_cmpeq_epi64_mask(_mm512_load_si512(aa), _mm512_load_si512(bb));
}
// The lazy-F early exit (any lane of F above v), for both 8-byte lane types.
template <class V>
static inline bool avx512d_any_gt(const V& F, const V& v) { return avx512d_gt(F, v) != 0; }
#endif

// ── Saturating vector add / subtract for the nw_sat types (int16), plain otherwise ──
// The packed saturating instructions cost what the plain ones do (vpaddsw / vpsubsw,
// sqadd / sqsub), so every arithmetic site of the integer kernels goes through these;
// scalar_traits.hpp's nw_add / nw_sub are the scalar twins, and the scalar fills use them,
// so a table is the same bits at every level.  std::simd (V a std::experimental::simd)
// and the GCC vector types (ivadd / ivsub, inter_kernel_impl.inl) both.
template <bool Sat, class V>
[[gnu::always_inline]] static inline V vsub(const V& a, const V& b) {
    using T = typename V::value_type;
    if constexpr (Sat && nw_sat<T>) {
#if defined(__AVX512BW__)
        if constexpr (V::size() == 32) return V((__v32hi)_mm512_subs_epi16((__m512i)static_cast<__v32hi>(a), (__m512i)static_cast<__v32hi>(b)));
#endif
#if defined(__AVX2__)
        if constexpr (V::size() == 16) return V((__v16hi)_mm256_subs_epi16((__m256i)static_cast<__v16hi>(a), (__m256i)static_cast<__v16hi>(b)));
#endif
#if defined(__SSE2__)
        if constexpr (V::size() == 8) return V((__v8hi)_mm_subs_epi16((__m128i)static_cast<__v8hi>(a), (__m128i)static_cast<__v8hi>(b)));
#endif
#if defined(__ARM_NEON)
        if constexpr (V::size() == 8) return V(vqsubq_s16(static_cast<int16x8_t>(a), static_cast<int16x8_t>(b)));
#endif
        // no packed form at this width: lane by lane
        return V([&](int q) { return nw_sub<T>(a[q], b[q]); });
    } else {
        return a - b;
    }
}
template <bool Sat, class V>
[[gnu::always_inline]] static inline V vadd(const V& a, const V& b) {
    using T = typename V::value_type;
    if constexpr (Sat && nw_sat<T>) {
#if defined(__AVX512BW__)
        if constexpr (V::size() == 32) return V((__v32hi)_mm512_adds_epi16((__m512i)static_cast<__v32hi>(a), (__m512i)static_cast<__v32hi>(b)));
#endif
#if defined(__AVX2__)
        if constexpr (V::size() == 16) return V((__v16hi)_mm256_adds_epi16((__m256i)static_cast<__v16hi>(a), (__m256i)static_cast<__v16hi>(b)));
#endif
#if defined(__SSE2__)
        if constexpr (V::size() == 8) return V((__v8hi)_mm_adds_epi16((__m128i)static_cast<__v8hi>(a), (__m128i)static_cast<__v8hi>(b)));
#endif
#if defined(__ARM_NEON)
        if constexpr (V::size() == 8) return V(vqaddq_s16(static_cast<int16x8_t>(a), static_cast<int16x8_t>(b)));
#endif
        return V([&](int q) { return nw_add<T>(a[q], b[q]); });
    } else {
        return a + b;
    }
}
// ── Local: the best cell of one striped row, vectorized ──────────────────────
// Exactly the scalar scan in column order (max(M,X,Y), strict `>` against the running
// best, M>X>Y for the table): each lane keeps its largest value and the FIRST segment
// that reached it (strict `>`; columns grow with s within a lane), and the first lane
// holding the row's maximum is the leftmost column (lane order is column order).  The
// scalar form compiled under gcc to compare-and-branch on every cell, mispredicted
// (~30% of a Local Pointers fill).  pad[k] = 0 for a real column, -inf for padding: with
// a negative gap extend a Y run GAINS score into the padding, so it must be masked.
template <class T, bool Sat = false>
static inline void striped_row_best(const T* cM, const T* cX, const T* cY, const T* pad,
                                    int seg, int i, T& best, int& bi, int& bj, int& btbl) {
    using vt = stdx::native_simd<T>;
    constexpr int W = (int)vt::size();
    vt lmax(nw_ninf_s<T, Sat>), ls(T(0));
    // The segment index as a vector, carried and incremented — NOT `vt(T(s))` in the loop:
    // for 64-bit lanes at AVX-512 gcc lowered that broadcast to eight merge-masked
    // `vpbroadcastq`, one per lane and each dependent on the last, an 8-deep chain per
    // segment that the blend then waited on; the Local int64 Pointers fill spent 46 % of
    // its time here (perf, solace, gcc 15.2), 72 vs clang's 43 µs a pair at L200.
    vt vs(T(0));
    const vt one(T(1));
    for (int s = 0; s < seg; ++s, vs += one) {
        const std::size_t o = (std::size_t)s * W;
        vt vm, vx, vy, vp;
        vm.copy_from(cM + o, stdx::element_aligned);
        vx.copy_from(cX + o, stdx::element_aligned);
        vy.copy_from(cY + o, stdx::element_aligned);
        vp.copy_from(pad + o, stdx::element_aligned);
        const vt h = vadd<Sat>(stdx::max(stdx::max(vm, vx), vy), vp);
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
        if constexpr (sizeof(T) == 8) ls = avx512d_blend(avx512d_gt(h, lmax), ls, vs);
        else                                      stdx::where(h > lmax, ls) = vs;
#else
        stdx::where(h > lmax, ls) = vs;
#endif
        lmax = stdx::max(lmax, h);
    }
    T rmax;
    int l;
    // (clang + AVX-512: the 64-bit lane's equality mask hits the libstdc++ assertion the
    // file's workaround describes; int64 keeps the scalar reduction there.)
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
    constexpr bool vec_reduce = nw_is_int<T> && sizeof(T) != 8;
#else
    constexpr bool vec_reduce = nw_is_int<T>;
#endif
    if constexpr (vec_reduce) {
        // A vector reduction and a mask search (gcc extracted the 16 int16 lanes one by
        // one, ~5 % of the Pointers kernel's time).  Exact for integers; floating T keeps
        // the scalar loop, whose std::max keeps the FIRST of two equal values and so the
        // sign of a zero the reduction might swap.
        rmax = stdx::hmax(lmax);
        if (!(rmax > best)) return;
        l = stdx::find_first_set(lmax == rmax);
    } else {
        rmax = lmax[0];
        for (int q = 1; q < W; ++q) rmax = std::max(rmax, T(lmax[q]));
        if (!(rmax > best)) return;
        l = 0;
        while (!(lmax[l] == rmax)) ++l;
    }
    const int s = (int)ls[l];
    const std::size_t k = (std::size_t)s * W + (std::size_t)l;
    const T mm = cM[k], xx = cX[k], yy = cY[k];
    best = rmax; bi = i; bj = l * seg + s + 1;
    btbl = (mm >= xx && mm >= yy) ? 0 : ((xx >= yy) ? 1 : 2);
}

// The semi-global end of a kernel run with runtime free ends (SGX: Glocal, SG < 0): the
// candidates offered in row-major order, the first of the maxima winning (strict >), the
// state by M > X > Y.  rows(ci, rM, rX, rY): row ci's candidates from its rows (slot 0 =
// column 0, the striped columns from off): column n for a row < m (a free A end), row m
// whole (a free B end; column 0, then the striped columns) or (m, n).  A struct, not lambdas
// in the kernel, and declared only in the SGX instantiations (SgPickFor): the kernels of
// the fixed ends (Global, Local, glocal's) stay main's code, whose register allocation the
// lambdas had moved (Global Pointers +4 % instructions, wloczykij sse4, 2026-11-10).
template <class T, bool Sat>
struct SgPick {
    int sg, m, n, seg; std::size_t off, coln; const T* pad;
    T* best; int* bi; int* bj; int* bt; bool have = false;
    void offer(int ci, int cj, T vm, T vx, T vy) noexcept {
        const T v = std::max(std::max(vm, vx), vy);
        if (have && !(v > *best)) return;
        have = true; *best = v; *bi = ci; *bj = cj;
        *bt = (vm >= vx && vm >= vy) ? 0 : ((vx >= vy) ? 1 : 2);
    }
    void row(int ci, const T* rM, const T* rX, const T* rY) noexcept {
        if (ci < m) { if (sg & kSgFreeAEnd) offer(ci, n, rM[coln], rX[coln], rY[coln]); return; }
        if (!(sg & kSgFreeBEnd)) { offer(m, n, rM[coln], rX[coln], rY[coln]); return; }
        offer(m, 0, rM[0], rX[0], rY[0]);
        if (seg > 0) striped_row_best<T, Sat>(rM + off, rX + off, rY + off, pad, seg, ci, *best, *bi, *bj, *bt);
    }
};
struct SgNoPick { template <class... A> void row(A&&...) noexcept {} };
template <bool SGX, class T, bool Sat> using SgPickFor = std::conditional_t<SGX, SgPick<T, Sat>, SgNoPick>;

// pad[s*W + l] = 0 for a real column (l*seg + s + 1 <= n), -inf for padding.
// The same mask into a row the caller owns (a spread_rows row: dp_buffer.hpp).
template <class T, bool Sat = false>
static inline const T* striped_pad_into(T* v, int n, int seg, int W) {
    for (int l = 0; l < W; ++l)
        for (int s = 0; s < seg; ++s)
            v[(std::size_t)s * W + l] = (l * seg + s + 1 <= n) ? T(0) : nw_ninf_s<T, Sat>;
    return v;
}

template <bool Sat = false, class V>
static inline const typename V::value_type* striped_pad(V& v, int n, int seg, int W) {
    const std::size_t sw = (std::size_t)seg * W;
    if (v.size() < sw) v.resize(sw);
    return striped_pad_into<typename V::value_type, Sat>(v.data(), n, seg, W);
}

using vd = stdx::native_simd<double>;
static constexpr int KW = (int)vd::size();     // native double-lane count (row_kernel uses it)
static constexpr double K_NINF = -std::numeric_limits<double>::infinity();

// The segment-boundary lane shift: [b, x0, x1, ..., x(W-2)].  Written as a std::simd
// generator, gcc lowers it at AVX2 width to partial reloads of x through memory at an
// 8-byte offset (vmovupd 8(%r), vmovhpd, vinsertf128) -- in the lazy-F rounds right
// after the carry stored that very vector -- where clang permutes it in a register
// (vpermpd + blend).  The intrinsic form gets gcc the same; at AVX-512 it is one valign
// (gcc 0.84-0.98 on the striped arms, clang unchanged).  A pure lane move, so the result
// is identical; SSE2/SSE4/NEON (W=2) keep the generator.
// The integer types (int16/int32/int64) take the same treatment: gcc assembled the
// generator form lane by lane (vpinsrw / vpinsrd / vpunpck sequences) at AVX2.
// The open penalty (v - go) - ge, with goe = go + ge precomputed by the caller.  A
// floating T keeps the left-associated form the scalar recurrence uses (bit-exactness).
// An integer T takes v - goe: the same value in wrapping arithmetic, which is what the
// vector lanes do.  gcc does not make that rewrite itself (signed overflow is UB, and
// go + ge could overflow where the original did not), so it paid two subtractions per
// open on the carry; clang folds them.  (-fwrapv lets gcc fold them too, but costs it
// 10-20 % on the inter-pair kernels: sse4, cudak, 2026-10-27.)
template <bool Sat = false, class V>
[[gnu::always_inline]] static inline V open_pen(const V& v, const V& go, const V& ge, const V& goe) {
    if constexpr (std::is_integral_v<typename V::value_type>) { (void)go; (void)ge; return vsub<Sat>(v, goe); }
    else { (void)goe; return (v - go) - ge; }
}
template <class V>
[[gnu::always_inline]] static inline V lane_shift_in(V x, typename V::value_type b) {
    using T [[maybe_unused]] = typename V::value_type;   // unused at the W=2 levels
#if defined(__AVX512F__)
    // One valignq / valignd: (x : splat(b)) shifted right by W-1 lanes is [b, x0..x_{W-2}].
    if constexpr (std::is_same_v<T, double> && V::size() == 8) {
        const __m512i r = _mm512_alignr_epi64(_mm512_castpd_si512(static_cast<__m512d>(x)),
                                              _mm512_castpd_si512(_mm512_set1_pd(b)), 7);
        return V(_mm512_castsi512_pd(r));
    } else if constexpr (std::is_same_v<T, float> && V::size() == 16) {
        const __m512i r = _mm512_alignr_epi32(_mm512_castps_si512(static_cast<__m512>(x)),
                                              _mm512_castps_si512(_mm512_set1_ps(b)), 15);
        return V(_mm512_castsi512_ps(r));
    } else if constexpr (std::is_same_v<T, int64_t> && V::size() == 8) {
        using NV = __v8di;
        const __m512i r = _mm512_alignr_epi64((__m512i)static_cast<NV>(x), _mm512_set1_epi64(b), 7);
        return V((NV)r);
    } else if constexpr (std::is_same_v<T, int32_t> && V::size() == 16) {
        using NV = __v16si;
        const __m512i r = _mm512_alignr_epi32((__m512i)static_cast<NV>(x), _mm512_set1_epi32(b), 15);
        return V((NV)r);
    } else if constexpr (std::is_same_v<T, int16_t> && V::size() == 32) {
#if defined(__AVX512BW__)
        using NV = __v32hi;
        const __m512i idx = _mm512_set_epi16(30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
                                             14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0);
        __m512i r = _mm512_permutexvar_epi16(idx, (__m512i)static_cast<NV>(x));
        r = _mm512_mask_blend_epi16(__mmask32(1), r, _mm512_set1_epi16(b));
        return V((NV)r);
#else
        return V([&](int q) { return q == 0 ? b : x[q - 1]; });
#endif
    } else
#elif defined(__AVX2__)
    if constexpr (std::is_same_v<T, double> && V::size() == 4) {
        const __m256d r = _mm256_permute4x64_pd(static_cast<__m256d>(x), 0x90);
        return V(_mm256_blend_pd(r, _mm256_set1_pd(b), 1));
    } else if constexpr (std::is_same_v<T, float> && V::size() == 8) {
        const __m256 r = _mm256_permutevar8x32_ps(static_cast<__m256>(x),
                                                  _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
        return V(_mm256_blend_ps(r, _mm256_set1_ps(b), 1));
    } else if constexpr (std::is_same_v<T, int64_t> && V::size() == 4) {
        using NV = __v4di;
        const __m256i r = _mm256_permute4x64_epi64((__m256i)static_cast<NV>(x), 0x90);
        return V((NV)_mm256_blend_epi32(r, _mm256_set1_epi64x(b), 0x3));
    } else if constexpr (std::is_same_v<T, int32_t> && V::size() == 8) {
        using NV = __v8si;
        const __m256i r = _mm256_permutevar8x32_epi32((__m256i)static_cast<NV>(x),
                                                      _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
        return V((NV)_mm256_blend_epi32(r, _mm256_set1_epi32(b), 1));
    } else if constexpr (std::is_same_v<T, int16_t> && V::size() == 16) {
        // A 2-byte shift across the whole register: alignr works within 128-bit halves,
        // so feed it the low half moved up (and zero below), then insert the border.
        using NV = __v16hi;
        const __m256i xi = (__m256i)static_cast<NV>(x);
        const __m256i t = _mm256_permute2x128_si256(xi, xi, 0x08);   // [0 | x.low]
        const __m256i r = _mm256_alignr_epi8(xi, t, 14);
        return V((NV)_mm256_insert_epi16(r, b, 0));
    } else
#endif
    return V([&](int q) { return q == 0 ? b : x[q - 1]; });
}

// ── The gap ramp k*ge_a, striped: slot (s, l) carries the ABSOLUTE column index k =
// l*seg + s times ge_a (the prefix-max carries below and in hb_kernel_impl.inl).  A
// scalar loop, loaded and never multiplied in a hot loop (no FMA for floating T; for an
// integer T the product is exact anyway).
template <class T>
static inline void hb_ramp(T* rmp, T ge_a, int seg, int W) {
    for (int l = 0; l < W; ++l)
        for (int s = 0; s < seg; ++s)
            rmp[(std::size_t)s * W + l] = static_cast<T>(l * seg + s) * ge_a;
}

// ── Integer T: the VY carry as an EXACT prefix max, no lazy-F ─────────────────────
//
// VY[c] = max over k <= c-1 of (open[k] + k*ge_a) minus (c-1)*ge_a (hb_sweep_striped_pmax,
// hb_kernel_impl.inl), with the column-0 border folded in as the seed bY - ge_a.  In
// floating point the ramp's round trip costs a rounding, which is why that carry is a
// sibling mode there; in integer arithmetic it is exact, so every striped integer kernel
// takes it in place of the serial chain + lazy-F fixpoint: fixed work per row (a lane-
// local prefix max, W scalar maxes across the lanes, one parallel pass) instead of up to W
// data-dependent correction rounds — which grow with the lane count, and int16 has 4x
// double's lanes.  Bit-identical to the chain by construction (tested against the double
// oracle at every level).  `ov` holds the opens per segment slot, read one segment back as
// the chain reads them (the lane shift at s == 0 with the border's open); the ramp k*ge_a
// is formed in a register (a lane base l*seg*ge_a, plus ge_a a segment: exact in integers,
// and never past the ramp's last value), not read from a row — one stream fewer, which
// moved the L1 capacity edge of the kernels that run it (nighthaven AVX2, int32: linear H
// fill 0.79-0.90 of the row-ramp time over L1600-2400, Scores L2030 0.75, Pointers L1000
// 0.90-0.93, 0.98-1.02 inside L1); Y lands in cY (+off), and P (the prefix maxima) rides in
// cY between the two passes.
// Codes (`ok`, `yc` non-null): the Y code is the open's (ok, shifted like ov) when the
// open at column c-1 is at least the prefix before it — Q[c-1] >= max(seed, Q[0..c-2]) —
// else 2 (extension): exactly `O >= ext` of the chain, since ext = that prefix - (c-1)*ge.
// Loads and stores of a std::simd through the GCC vector type of its width.  gcc lowered
// `copy_to` of an INTEGER simd (vector_aligned or not) to a memcpy through the value's
// address: the loop-carried prefix max below was kept on the stack and copied into the
// row through two general-purpose registers per vector (40 % of the sse4 int32 carry,
// the score kernel at 1.6x its lazy-F time).  A store through the native vector type is
// one instruction under both compilers.  (The types are spelled per width: gcc drops a
// dependent `vector_size` in an alias template to the scalar.)
template <class T, int Bytes> struct NVecOf;
#define NWGRAD_NV(T, B) template <> struct NVecOf<T, B> { typedef T type __attribute__((vector_size(B))); };
NWGRAD_NV(int16_t, 16) NWGRAD_NV(int16_t, 32) NWGRAD_NV(int16_t, 64)
NWGRAD_NV(int32_t, 16) NWGRAD_NV(int32_t, 32) NWGRAD_NV(int32_t, 64)
NWGRAD_NV(int64_t, 16) NWGRAD_NV(int64_t, 32) NWGRAD_NV(int64_t, 64)
#undef NWGRAD_NV
template <class V> [[gnu::always_inline]] static inline V nv_load(const typename V::value_type* p) {
    using NV = typename NVecOf<typename V::value_type, (int)(sizeof(typename V::value_type) * V::size())>::type;
    return V(*reinterpret_cast<const NV*>(p));
}
template <class V> [[gnu::always_inline]] static inline void nv_store(typename V::value_type* p, const V& x) {
    using NV = typename NVecOf<typename V::value_type, (int)(sizeof(typename V::value_type) * V::size())>::type;
    *reinterpret_cast<NV*>(p) = static_cast<NV>(x);
}

// x moved K lanes up, the low K lanes filled from f.  f is a SPLAT at every call, so the fill
// is taken from f's TOP lanes (f[W-K+I]), which spells the shuffle as one contiguous window
// of the pair (f, x): AArch64 `ext`, AVX2 `vperm2i128` + `vpalignr`.  Filling from f[I] (the
// same values) compiled under gcc 16 on NEON to a two-register `tbl` whose operands went
// through the stack, three round trips in the carry, and an index load per row (int16 1.015-
// 1.026 of the scalar scan on the M1; 0.906-0.950 this way).
template <class NV, int W, int K, std::size_t... I>
[[gnu::always_inline]] static inline NV nv_shift_up_(NV x, NV f, std::index_sequence<I...>) {
    return __builtin_shufflevector(x, f, (I < (std::size_t)K ? 2 * W - K + (int)I : (int)I - K)...);
}
template <class NV, int W, int K>
[[gnu::always_inline]] static inline NV nv_shift_up(NV x, NV f) {
    return nv_shift_up_<NV, W, K>(x, f, std::make_index_sequence<W>{});
}
// The carry-in of every lane: cin[l] = max(seed, P[0..l-1]), an exclusive prefix max across
// the lanes.  In registers, log2(W) shift + max steps, where the scalar form stored P,
// walked the lanes through a cmov chain and read cin back as one vector from W narrow
// stores (a load no store can forward).  Integer max is exact and associative, so the
// lanes carry the same values either way.  Time / scalar form (2026-10-25, medians of 9,
// controls 0.98-1.02): nighthaven AVX2 0.84-0.95 at L100-300 (int16 / int32 Scores,
// Pointers, linear), 0.97-1.01 at L1000; solace AVX-512 0.73-0.90, L1000 0.99; spot NEON
// (M1, g++-16) 0.85-0.98, int16 Scores 0.91-0.95.
// NWGRAD_SCALAR_LANE_SCAN forces the scalar form.
#if !defined(NWGRAD_SCALAR_LANE_SCAN) && defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define NWGRAD_LANE_SCAN_REG 1
#endif
#endif
template <class vd, int W, bool Sat = false>
[[gnu::always_inline]] static inline vd int_lane_carry_in(const vd& P, typename vd::value_type seed) {
    using T = typename vd::value_type;
#ifdef NWGRAD_LANE_SCAN_REG
    using NV = typename NVecOf<T, (int)(sizeof(T) * W)>::type;
    const NV ninf = static_cast<NV>(vd(nw_ninf_s<T, Sat>));
    NV x = static_cast<NV>(P);
    auto mx = [](NV a, NV b) __attribute__((always_inline)) { return a > b ? a : b; };
    x = mx(x, nv_shift_up<NV, W, 1>(x, ninf));
    if constexpr (W > 2)  x = mx(x, nv_shift_up<NV, W, 2>(x, ninf));
    if constexpr (W > 4)  x = mx(x, nv_shift_up<NV, W, 4>(x, ninf));
    if constexpr (W > 8)  x = mx(x, nv_shift_up<NV, W, 8>(x, ninf));
    if constexpr (W > 16) x = mx(x, nv_shift_up<NV, W, 16>(x, ninf));
    static_assert(W <= 32, "int_lane_carry_in: more lanes than steps");
    const NV vs = static_cast<NV>(vd(seed));
    return vd(mx(nv_shift_up<NV, W, 1>(x, vs), vs));
#else
    alignas(64) T tot[64], cin[64];
    P.copy_to(tot, stdx::element_aligned);
    T run = seed;
    for (int l = 0; l < W; ++l) { cin[l] = run; run = std::max(run, tot[l]); }
    vd vcin; vcin.copy_from(cin, stdx::element_aligned);
    return vcin;
#endif
}

// Where the ramp is LOADED from a row instead of formed in registers: int16 at 16 lanes
// (AVX2), in the GLOBAL striped Scores kernel only.  nighthaven, with the lane scan, row /
// register: Global Scores L100 0.975, L140 0.943, L200 0.910; flat or worse everywhere else
// tried — Local Scores 1.002, Pointers 0.98-0.99 (in the noise), linear H fill 1.007-1.014,
// int16 at 32 lanes (AVX-512) 0.98-1.04, int32 (AVX2) 1.02-1.04, NEON 1.006-1.007.  int16
// rows are short by the overflow bound (BLOSUM62 11/1: ~L300), so the extra stream never
// meets the L1 capacity edge that put the ramp in registers (int32 L1600+).
template <class T, int W> inline constexpr bool int_row_ramp = sizeof(T) == 2 && W == 16;
// The ramp row of one kernel call, rebuilt only when ge_a or the segment count changes
// (tracked rows, Hirschberg blocks).  hb_ramp's striped layout: slot (s, l) = (l*seg + s)*ge_a.
template <class T> struct IntRampRow {
    typename DpBufferT<T>::TVec& v;
    T ge = T(0);
    int seg = -1;
    const T* get(T ge_a, int sg, int W) {
        if (sg != seg || ge_a != ge) {
            const std::size_t need = (std::size_t)sg * W;
            if (v.size() < need) v.resize(need);
            hb_ramp(v.data(), ge_a, sg, W);
            ge = ge_a; seg = sg;
        }
        return v.data();
    }
};

// Always inlined: gcc outlined it as a constant-propagated clone in every integer score
// kernel (a call, its own frame and the lane arrays per row), where it then cost more
// than the kernel body around it.  RowRamp: the ramp loaded from `rr`'s row (int_row_ramp).
// Ext: the code recorded for an extension (the Pointers kernels pass 32, Y's field of the
// packed byte already shifted, the open codes in `ok` then 0 / 16; dense codes 2).
template <class T, int W, bool RowRamp = false, int Ext = 2, bool Sat = false>
[[gnu::always_inline]] static inline void int_pmax_carry(const T* ov, const T* ok, T nbOpen, T nbOpenK,
                                  T bY, T ge_a, int seg, T* cY, T* yc, T* qbuf,
                                  IntRampRow<T>* rr = nullptr) {
    using vd = stdx::native_simd<T>;
    [[maybe_unused]] const T* rmp = nullptr;
    if constexpr (RowRamp) rmp = rr->get(ge_a, seg, W);
    const vd vtwo(static_cast<T>(Ext));
    const vd vge(ge_a);
    const vd rbase([&](int l) { return static_cast<T>(static_cast<T>(l * seg) * ge_a); });
    vd rq = rbase;                          // k*ge_a for k = l*seg + s
    vd P(nw_ninf_s<T, Sat>);
    for (int s = 0; s < seg; ++s) {
        vd O;
        if (s == 0) {
            vd lo; lo = nv_load<vd>(ov + (std::size_t)(seg - 1) * W);
            O = lane_shift_in(lo, nbOpen);
        } else {
            O = nv_load<vd>(ov + (std::size_t)(s - 1) * W);
        }
        vd Q;
        if constexpr (RowRamp) { Q = vadd<Sat>(O, nv_load<vd>(rmp + (std::size_t)s * W)); }
        else                   { Q = vadd<Sat>(O, rq); rq += vge; }
        if (yc) nv_store(qbuf + (std::size_t)s * W, Q);
        P = stdx::max(Q, P);
        nv_store(cY + (std::size_t)s * W, P);
    }
    rq = rbase;
    const vd vcin = int_lane_carry_in<vd, W, Sat>(P, nw_sub<T>(bY, ge_a));
    vd before = vcin;                       // the prefix before this segment's open
    // Two ramps a step apart, each advanced by 2*ge_a: this pass has no other loop-carried
    // value, and one ramp's add chain bound it on NEON (2-cycle integer add: 1.04-1.07x the
    // row ramp on the M1; an x86 add is 1 cycle, under the loop's throughput).
    const vd vge2 = vge + vge;
    vd rq1 = rq + vge;
    auto step = [&](int s, const vd& r) __attribute__((always_inline)) {
        vd p; p = nv_load<vd>(cY + (std::size_t)s * W);
        const vd pc = stdx::max(p, vcin);
        nv_store(cY + (std::size_t)s * W, vsub<Sat>(pc, r));
        if (yc) {
            vd OK, q;
            if (s == 0) {
                vd lk; lk = nv_load<vd>(ok + (std::size_t)(seg - 1) * W);
                OK = lane_shift_in(lk, nbOpenK);
            } else {
                OK = nv_load<vd>(ok + (std::size_t)(s - 1) * W);
            }
            q = nv_load<vd>(qbuf + (std::size_t)s * W);
            vd ky = OK;                           // strict: q >= before keeps the open
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
            if constexpr (sizeof(T) == 8) ky = avx512d_blend(avx512d_gt(before, q), ky, vtwo);
            else                          stdx::where(before > q, ky) = vtwo;
#else
            stdx::where(before > q, ky) = vtwo;
#endif
            nv_store(yc + (std::size_t)s * W, ky);
            before = pc;
        }
    };
    if constexpr (RowRamp) {
        for (int s = 0; s < seg; ++s) step(s, nv_load<vd>(rmp + (std::size_t)s * W));
    } else {
        int s = 0;
        for (; s + 1 < seg; s += 2) { step(s, rq); step(s + 1, rq1); rq += vge2; rq1 += vge2; }
        if (s < seg) step(s, rq);
    }
}

// An empty asm on a value: the compiler must treat it as opaque.  gcc re-associates a
// max of maxes (max is exact, so it may), and in the two-segment gap carry it turned the
// off-chain max(P, chain) back into max(max(chain, a), b) -- two maxes on the
// loop-carried chain again (nighthaven, gcc 16: the carry's gain fell from ~30% to ~12%).
// clang keeps the order written, so gcc only (x86 and AArch64).
#ifndef NWGRAD_CARRY_PIN_DEFINED
#  define NWGRAD_CARRY_PIN_DEFINED
#  if defined(__GNUC__) && !defined(__clang__)
#    define NWGRAD_ALWAYS_INLINE_LAMBDA __attribute__((always_inline))
#  else
#    define NWGRAD_ALWAYS_INLINE_LAMBDA
#  endif
#endif
template <class V>
static inline V carry_pin(V v) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
    using T = typename V::value_type;
    constexpr std::size_t B = V::size() * sizeof(T);
    if constexpr (std::is_same_v<T, float> && B == 16) {
        __m128 r = static_cast<__m128>(v); __asm__("" : "+v"(r)); return V(r);
    } else if constexpr (std::is_same_v<T, double> && B == 16) {
        __m128d r = static_cast<__m128d>(v); __asm__("" : "+v"(r)); return V(r);
#  if defined(__AVX__)
    } else if constexpr (std::is_same_v<T, float> && B == 32) {
        __m256 r = static_cast<__m256>(v); __asm__("" : "+v"(r)); return V(r);
    } else if constexpr (std::is_same_v<T, double> && B == 32) {
        __m256d r = static_cast<__m256d>(v); __asm__("" : "+v"(r)); return V(r);
#  endif
#  if defined(__AVX512F__)
    } else if constexpr (std::is_same_v<T, float> && B == 64) {
        __m512 r = static_cast<__m512>(v); __asm__("" : "+v"(r)); return V(r);
    } else if constexpr (std::is_same_v<T, double> && B == 64) {
        __m512d r = static_cast<__m512d>(v); __asm__("" : "+v"(r)); return V(r);
#  endif
    } else if constexpr (std::is_integral_v<T> && B == 16) {   // the integer score kernel's pass 2
        __m128i r = static_cast<__m128i>(v); __asm__("" : "+v"(r)); return V(r);
#  if defined(__AVX__)
    } else if constexpr (std::is_integral_v<T> && B == 32) {
        __m256i r = static_cast<__m256i>(v); __asm__("" : "+v"(r)); return V(r);
#  endif
#  if defined(__AVX512F__)
    } else if constexpr (std::is_integral_v<T> && B == 64) {
        __m512i r = static_cast<__m512i>(v); __asm__("" : "+v"(r)); return V(r);
#  endif
    }
#elif defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__)
    // gcc does the same on AArch64: without the pin the two-segment carry compiled to
    // max(max(t2, Oin - g), O) -- two fmaxnm on the chain (spot, Homebrew gcc 16).
    using T = typename V::value_type;
    if constexpr (std::is_same_v<T, float> && V::size() == 4) {
        float32x4_t r = static_cast<float32x4_t>(v); __asm__("" : "+w"(r)); return V(r);
    } else if constexpr (std::is_same_v<T, double> && V::size() == 2) {
        float64x2_t r = static_cast<float64x2_t>(v); __asm__("" : "+w"(r)); return V(r);
    }
#endif
    return v;
}

// Lazy-F's carry into the next segment, after the cell got v = max(c, F).  Floating T:
// F - ge, not v - ge.  The row satisfies c(s+1) >= c(s) - ge in every lane (its carry pass
// computed it so, and a raised cell is always followed by a visit to the next), so where
// c(s) won, c(s) - ge <= c(s+1) and neither form exceeds c(s+1): the same stored maxima,
// the same per-lane F > v masks (Pointers' revised codes included) and the same exit; the
// loop-carried chain loses its max.  Integer T keeps v - ge: its sentinel stepped by - ge
// once per segment could wrap.  (Measured: AGENTS.md, "The gap carry, shortened".)
template <bool Sat = false, class V>
static inline V lazy_f_next(const V& F, const V& v, const V& ge) {
    if constexpr (std::is_floating_point_v<typename V::value_type>) return F - ge;
    else                                                             return vsub<Sat>(v, ge);
}

// The fills' carry pass along a row: Y(s) = max(O(s), Y(s-1) - ge), O(s) from load_o(s),
// each cell handed to put(s, O, ext, v) with ext = Y(s-1) - ge (for the codes).  Floating T
// steps two segments per dependent step: rounding is monotone, so max(a, b) - g ==
// max(a - g, b - g) bit for bit, Y(s+1) = max(max(O(s+1), O(s) - g), (Y(s-1) - g) - g) and
// the code's ext(s+1) = max(O(s) - g, (Y(s-1) - g) - g) -- the same values and codes, two
// subtractions and ONE max on the chain per two segments (was two of each); the off-chain max
// is pinned against gcc's re-association.  Integer T keeps one segment per step (it reaches
// here only below 4 lanes; the identity holds, but its sentinel arithmetic is left as it was).
#if defined(__GNUC__)
#  define NWGRAD_FORCE_INLINE inline __attribute__((always_inline))
#else
#  define NWGRAD_FORCE_INLINE inline
#endif
// The callers feed it opens recomputed from the rows they sit beside (load_o), not rows pass
// 1 stored: both together measured 0.71-0.95 of the stored-opens form on AVX2 and 0.76-0.86
// for the linear fills (AGENTS.md, "Merging the shortened carry").
template <bool Sat, class V, class LoadO, class Put>
static NWGRAD_FORCE_INLINE V carry_pass(int seg, V prev, const V& ge, LoadO&& load_o, Put&& put) {
    int s = 0;
    if constexpr (std::is_floating_point_v<typename V::value_type>) {
        for (; s + 1 < seg; s += 2) {
            const V O0 = load_o(s), O1 = load_o(s + 1);
            const V t = vsub<Sat>(prev, ge);                              // chain
            const V O0g = vsub<Sat>(O0, ge);
            const V v0 = stdx::max(O0, t);
            const V t2 = vsub<Sat>(t, ge);                                // chain
            const V v1 = stdx::max(carry_pin(stdx::max(O1, O0g)), t2);   // chain: one max
            put(s, O0, t, v0);
            put(s + 1, O1, stdx::max(O0g, t2), v1);
            prev = v1;
        }
    }
    for (; s < seg; ++s) {
        const V O = load_o(s);
        const V ext = vsub<Sat>(prev, ge);
        const V v = stdx::max(O, ext);
        put(s, O, ext, v);
        prev = v;
    }
    return prev;
}

// ── Tracked rows: the striped query profile ───────────────────────────────────
// One striped profile row: prof[s*W + l] = row[b[col(l,s)-1]], padding -> nw_pad.
template <class T>
static inline void striped_profile_row(T* dst, const T* row, const unsigned char* b,
                                       int n, int seg, int W) {
    const T padv = nw_pad<T>;   // -inf, or 0 for an integer T (scalar_traits.hpp)
    for (int l = 0; l < W; ++l)
        for (int s = 0; s < seg; ++s) {
            const int j = l * seg + s + 1;
            dst[(std::size_t)s * W + l] = (j <= n) ? row[b[j - 1]] : padv;
        }
}
// Many rows at once: the striped order's symbol per slot, idx[s*W + l] = b[col(l,s)-1],
// is computed ONCE, and each row is then one contiguous, branch-free lookup pass; the
// padding slots (columns n+1..seg*W, fewer than W, at the tail of the last lanes) read
// symbol 0 and are overwritten after.  The same values as striped_profile_row.  The
// per-row form above walked each lane with a W-strided store, a bounds test and the
// b[] gather per element (9 instructions/element under gcc), and at protein L100 the
// build was a third of the score-only kernel's time.
static inline void striped_profile_index(unsigned char* idx, const unsigned char* b,
                                         int n, int seg, int W) {
    for (int l = 0; l < W; ++l)
        for (int s = 0; s < seg; ++s) {
            const int j = l * seg + s + 1;
            idx[(std::size_t)s * W + l] = (j <= n) ? b[j - 1] : 0;
        }
}
// The row lookup dst[k] = row[idx[k]] as vector permutes, per level, for the alphabets a
// register-resident table covers.  Each returns how many leading slots it wrote (a whole
// number of vectors, or all sw where a masked tail exists); the caller finishes the rest
// with the scalar loop, which is also the whole build for every other type, alphabet and
// level (SSE2 has no byte shuffle).  The lookup moves bit patterns, never values, so the
// bytes are the scalar loop's by construction (a float's NaN or -0 included).
//
// int16, up to 32 symbols (SSSE3 / AVX2 / NEON): the row is split into its low and high
// byte planes (two 16-entry byte tables each); 16 / 32 symbol indices at a time select
// from them (pshufb / tbl: a 16-entry table per 128-bit lane, so two shuffles and an OR
// per plane on x86, where an index + 0x70 sets bit 7 -- a zero lane -- for symbols >= 16
// and an index - 16 does so for symbols < 16; one tbl2 on NEON) and the planes are
// interleaved back into words.  The scalar form (one byte load, one word load and one
// word store per slot, ~4 instructions) was 18 % of the int16 L200 score-only time on
// AVX2 (nighthaven, perf, 2026-10-30).
// int32 / float32, up to 32 symbols: the same with four byte planes, interleaved by two
// rounds of unpacks (x86) or one vst4 (NEON, whose vld4 also splits the row into its
// planes).  The whole build (24 rows, the slot index and the padding included) fell from
// 17.9k to 9.9k instructions at L100 and 53.1k to 25.0k at L300 (sse4, wloczykij,
// 2026-11-10); protein score-only int32 / float32 -2.5-3 % of all instructions at L100.
// AVX-512 (F + BW + VL, the level's flags): whole-element two-table permutes, a word /
// dword / qword index zero-extended from the slot's byte -- vpermt2w (64 symbols at
// once), vpermt2d (32), vpermt2q (16; two and a blend on bit 4 for up to 32) -- and a
// masked tail.  int64 / double below AVX-512 keep the scalar loop: eight byte planes
// cost as many instructions as the loop they would replace.
#if (defined(__SSSE3__) || defined(__ARM_NEON)) && !defined(NWGRAD_SCALAR_PROFILE_BUILD)
#define NWGRAD_PROFILE_SHUFFLE 1
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#define NWGRAD_PROFILE_AVX512 1
#endif
// Byte-shuffle control that moves a 16-byte window's top (nalpha - 16) bytes down to its
// bottom and zeroes the rest: kLookupDown + (32 - nalpha), for 16 <= nalpha <= 32.
alignas(16) static const unsigned char kLookupDown[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
static inline std::size_t striped_lookup_i16(std::int16_t* dst, const std::int16_t* row,
                                             const unsigned char* idx, int nalpha, std::size_t sw) {
    std::size_t k = 0;
#if defined(NWGRAD_PROFILE_AVX512)
    if (nalpha <= 64) {
        alignas(64) std::int16_t tab[64] = {};
        std::memcpy(tab, row, (std::size_t)nalpha * sizeof(std::int16_t));
        const __m512i t0 = _mm512_load_si512((const void*)tab), t1 = _mm512_load_si512((const void*)(tab + 32));
        for (; k + 32 <= sw; k += 32) {
            const __m512i ix = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(idx + k)));
            _mm512_storeu_si512((void*)(dst + k), _mm512_permutex2var_epi16(t0, ix, t1));
        }
        if (k < sw) {
            const __mmask32 m = (__mmask32)((1u << (sw - k)) - 1u);
            const __m512i ix = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(m, idx + k));
            _mm512_mask_storeu_epi16((void*)(dst + k), m, _mm512_permutex2var_epi16(t0, ix, t1));
        }
        return sw;
    }
#endif
    if (nalpha > 32) return 0;
    // The byte planes, 32 entries each (symbols past nalpha are never indexed), kept in
    // REGISTERS from 16 symbols up: entries 0-15 from the row, entries 16.. from the row's
    // last 16 (an overlapping window: nothing is read past the row) moved down into place
    // by one byte shuffle.  Built byte by byte on the stack and loaded 16 at a time, no
    // store could forward to the plane loads, and that stall, four times a row, was 20 %
    // of the build's samples (nighthaven, perf, protein L100 int16, 2026-12-31); a copy of
    // the row into a zeroed table, split from there, stalled the same way and cost
    // Piledriver 9-29 % of an own-fill protein score (wloczykij).  Under 16 symbols (DNA):
    // the byte loop, as before.
    alignas(16) unsigned char lo[32], hi[32];
    if (nalpha < 16) {
        for (int c = 0; c < 32; ++c) {
            const std::uint16_t v = c < nalpha ? static_cast<std::uint16_t>(row[c]) : 0;
            lo[c] = static_cast<unsigned char>(v & 0xFF);
            hi[c] = static_cast<unsigned char>(v >> 8);
        }
    }
#if defined(__SSSE3__)
    __m128i loA, loB, hiA, hiB;
    if (nalpha >= 16) {
        const __m128i m = _mm_set1_epi16(0x00FF);
        const __m128i a0 = _mm_loadu_si128((const __m128i*)row), a1 = _mm_loadu_si128((const __m128i*)(row + 8));
        const __m128i w0 = _mm_loadu_si128((const __m128i*)(row + nalpha - 16));
        const __m128i w1 = _mm_loadu_si128((const __m128i*)(row + nalpha - 8));
        const __m128i down = _mm_loadu_si128((const __m128i*)(kLookupDown + (32 - nalpha)));
        loA = _mm_packus_epi16(_mm_and_si128(a0, m), _mm_and_si128(a1, m));
        hiA = _mm_packus_epi16(_mm_srli_epi16(a0, 8), _mm_srli_epi16(a1, 8));
        loB = _mm_shuffle_epi8(_mm_packus_epi16(_mm_and_si128(w0, m), _mm_and_si128(w1, m)), down);
        hiB = _mm_shuffle_epi8(_mm_packus_epi16(_mm_srli_epi16(w0, 8), _mm_srli_epi16(w1, 8)), down);
    } else {
        loA = _mm_load_si128((const __m128i*)lo); loB = _mm_load_si128((const __m128i*)(lo + 16));
        hiA = _mm_load_si128((const __m128i*)hi); hiB = _mm_load_si128((const __m128i*)(hi + 16));
    }
#if defined(__AVX2__)
    {
        const __m256i loA2 = _mm256_broadcastsi128_si256(loA), loB2 = _mm256_broadcastsi128_si256(loB);
        const __m256i hiA2 = _mm256_broadcastsi128_si256(hiA), hiB2 = _mm256_broadcastsi128_si256(hiB);
        const __m256i c70 = _mm256_set1_epi8(0x70), c16 = _mm256_set1_epi8(16);
        for (; k + 32 <= sw; k += 32) {
            const __m256i ix = _mm256_loadu_si256((const __m256i*)(idx + k));
            const __m256i ia = _mm256_add_epi8(ix, c70), ib = _mm256_sub_epi8(ix, c16);
            const __m256i l = _mm256_or_si256(_mm256_shuffle_epi8(loA2, ia), _mm256_shuffle_epi8(loB2, ib));
            const __m256i h = _mm256_or_si256(_mm256_shuffle_epi8(hiA2, ia), _mm256_shuffle_epi8(hiB2, ib));
            const __m256i w0 = _mm256_unpacklo_epi8(l, h);   // words 0-7 | 16-23
            const __m256i w1 = _mm256_unpackhi_epi8(l, h);   // words 8-15 | 24-31
            _mm256_storeu_si256((__m256i*)(dst + k), _mm256_permute2x128_si256(w0, w1, 0x20));
            _mm256_storeu_si256((__m256i*)(dst + k + 16), _mm256_permute2x128_si256(w0, w1, 0x31));
        }
    }
#endif
    {
        const __m128i c70 = _mm_set1_epi8(0x70), c16 = _mm_set1_epi8(16);
        for (; k + 16 <= sw; k += 16) {
            const __m128i ix = _mm_loadu_si128((const __m128i*)(idx + k));
            const __m128i ia = _mm_add_epi8(ix, c70), ib = _mm_sub_epi8(ix, c16);
            const __m128i l = _mm_or_si128(_mm_shuffle_epi8(loA, ia), _mm_shuffle_epi8(loB, ib));
            const __m128i h = _mm_or_si128(_mm_shuffle_epi8(hiA, ia), _mm_shuffle_epi8(hiB, ib));
            _mm_storeu_si128((__m128i*)(dst + k), _mm_unpacklo_epi8(l, h));
            _mm_storeu_si128((__m128i*)(dst + k + 8), _mm_unpackhi_epi8(l, h));
        }
    }
#elif defined(__ARM_NEON)
    {
        uint8x16x2_t lt, ht;
        if (nalpha >= 16) {
            const uint16x8_t a0 = vreinterpretq_u16_s16(vld1q_s16(row)), a1 = vreinterpretq_u16_s16(vld1q_s16(row + 8));
            const uint16x8_t w0 = vreinterpretq_u16_s16(vld1q_s16(row + nalpha - 16));
            const uint16x8_t w1 = vreinterpretq_u16_s16(vld1q_s16(row + nalpha - 8));
            const uint8x16_t down = vld1q_u8(kLookupDown + (32 - nalpha));   // 0x80: out of range, a zero
            lt.val[0] = vcombine_u8(vmovn_u16(a0), vmovn_u16(a1));
            ht.val[0] = vcombine_u8(vshrn_n_u16(a0, 8), vshrn_n_u16(a1, 8));
            lt.val[1] = vqtbl1q_u8(vcombine_u8(vmovn_u16(w0), vmovn_u16(w1)), down);
            ht.val[1] = vqtbl1q_u8(vcombine_u8(vshrn_n_u16(w0, 8), vshrn_n_u16(w1, 8)), down);
        } else {
            lt.val[0] = vld1q_u8(lo); lt.val[1] = vld1q_u8(lo + 16);
            ht.val[0] = vld1q_u8(hi); ht.val[1] = vld1q_u8(hi + 16);
        }
        for (; k + 16 <= sw; k += 16) {
            const uint8x16_t ix = vld1q_u8(idx + k);
            const uint8x16_t l = vqtbl2q_u8(lt, ix), h = vqtbl2q_u8(ht, ix);
            vst1q_u8((std::uint8_t*)(dst + k), vzip1q_u8(l, h));
            vst1q_u8((std::uint8_t*)(dst + k + 8), vzip2q_u8(l, h));
        }
    }
#endif
    return k;
}
// 4-byte elements (int32 / float32), as bit patterns.
static inline std::size_t striped_lookup_b32(void* dstv, const void* row, const unsigned char* idx,
                                             int nalpha, std::size_t sw) {
    if (nalpha > 32) return 0;
    std::uint32_t* dst = static_cast<std::uint32_t*>(dstv);
    alignas(64) std::uint32_t tab[32] = {};
#if defined(NWGRAD_PROFILE_AVX512)
    std::memcpy(tab, row, (std::size_t)nalpha * 4);
#else
    if (nalpha < 16) std::memcpy(tab, row, (std::size_t)nalpha * 4);
#endif
    std::size_t k = 0;
#if defined(NWGRAD_PROFILE_AVX512)
    {
        const __m512i t0 = _mm512_load_si512((const void*)tab), t1 = _mm512_load_si512((const void*)(tab + 16));
        for (; k + 16 <= sw; k += 16) {
            const __m512i ix = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(idx + k)));
            _mm512_storeu_si512((void*)(dst + k), _mm512_permutex2var_epi32(t0, ix, t1));
        }
        if (k < sw) {
            const __mmask16 m = (__mmask16)((1u << (sw - k)) - 1u);
            const __m512i ix = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(m, idx + k));
            _mm512_mask_storeu_epi32((void*)(dst + k), m, _mm512_permutex2var_epi32(t0, ix, t1));
        }
        return sw;
    }
#elif defined(__SSSE3__)
    // The planes: P[p][h] = byte p of entries 16h..16h+15.  A shuffle groups each 4-entry
    // block's bytes by plane (dword p = byte p of the 4 entries), a 4 x 4 dword transpose
    // gathers the 16 entries'.
    __m128i P[4][2];
    {
        const __m128i tm = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        // From 16 symbols the planes come straight from the row, never through `tab`
        // (striped_lookup_i16 has the measurements): entries 0-15, and the row's last 16
        // moved down into place as entries 16.. by one more byte shuffle a plane.
        const bool direct = nalpha >= 16;
        const std::uint32_t* const src[2] = {direct ? static_cast<const std::uint32_t*>(row) : tab,
                                             direct ? static_cast<const std::uint32_t*>(row) + (nalpha - 16) : tab + 16};
        for (int h = 0; h < 2; ++h) {
            const __m128i x0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src[h])), tm);
            const __m128i x1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src[h] + 4)), tm);
            const __m128i x2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src[h] + 8)), tm);
            const __m128i x3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src[h] + 12)), tm);
            const __m128i u0 = _mm_unpacklo_epi32(x0, x1), u1 = _mm_unpacklo_epi32(x2, x3);
            const __m128i u2 = _mm_unpackhi_epi32(x0, x1), u3 = _mm_unpackhi_epi32(x2, x3);
            P[0][h] = _mm_unpacklo_epi64(u0, u1);
            P[1][h] = _mm_unpackhi_epi64(u0, u1);
            P[2][h] = _mm_unpacklo_epi64(u2, u3);
            P[3][h] = _mm_unpackhi_epi64(u2, u3);
        }
        if (direct) {
            const __m128i down = _mm_loadu_si128((const __m128i*)(kLookupDown + (32 - nalpha)));
            for (int p = 0; p < 4; ++p) P[p][1] = _mm_shuffle_epi8(P[p][1], down);
        }
    }
#if defined(__AVX2__)
    {
        __m256i A[4], B[4];
        for (int p = 0; p < 4; ++p) {
            A[p] = _mm256_broadcastsi128_si256(P[p][0]);
            B[p] = _mm256_broadcastsi128_si256(P[p][1]);
        }
        const __m256i c70 = _mm256_set1_epi8(0x70), c16 = _mm256_set1_epi8(16);
        for (; k + 32 <= sw; k += 32) {
            const __m256i ix = _mm256_loadu_si256((const __m256i*)(idx + k));
            const __m256i ia = _mm256_add_epi8(ix, c70), ib = _mm256_sub_epi8(ix, c16);
            __m256i q[4];
            for (int p = 0; p < 4; ++p)
                q[p] = _mm256_or_si256(_mm256_shuffle_epi8(A[p], ia), _mm256_shuffle_epi8(B[p], ib));
            const __m256i a = _mm256_unpacklo_epi8(q[0], q[1]), b = _mm256_unpackhi_epi8(q[0], q[1]);
            const __m256i c = _mm256_unpacklo_epi8(q[2], q[3]), d = _mm256_unpackhi_epi8(q[2], q[3]);
            const __m256i e0 = _mm256_unpacklo_epi16(a, c);   // slots 0-3 | 16-19
            const __m256i e1 = _mm256_unpackhi_epi16(a, c);   // 4-7 | 20-23
            const __m256i e2 = _mm256_unpacklo_epi16(b, d);   // 8-11 | 24-27
            const __m256i e3 = _mm256_unpackhi_epi16(b, d);   // 12-15 | 28-31
            _mm256_storeu_si256((__m256i*)(dst + k), _mm256_permute2x128_si256(e0, e1, 0x20));
            _mm256_storeu_si256((__m256i*)(dst + k + 8), _mm256_permute2x128_si256(e2, e3, 0x20));
            _mm256_storeu_si256((__m256i*)(dst + k + 16), _mm256_permute2x128_si256(e0, e1, 0x31));
            _mm256_storeu_si256((__m256i*)(dst + k + 24), _mm256_permute2x128_si256(e2, e3, 0x31));
        }
    }
#endif
    {
        const __m128i c70 = _mm_set1_epi8(0x70), c16 = _mm_set1_epi8(16);
        for (; k + 16 <= sw; k += 16) {
            const __m128i ix = _mm_loadu_si128((const __m128i*)(idx + k));
            const __m128i ia = _mm_add_epi8(ix, c70), ib = _mm_sub_epi8(ix, c16);
            __m128i q[4];
            for (int p = 0; p < 4; ++p)
                q[p] = _mm_or_si128(_mm_shuffle_epi8(P[p][0], ia), _mm_shuffle_epi8(P[p][1], ib));
            const __m128i a = _mm_unpacklo_epi8(q[0], q[1]), b = _mm_unpackhi_epi8(q[0], q[1]);
            const __m128i c = _mm_unpacklo_epi8(q[2], q[3]), d = _mm_unpackhi_epi8(q[2], q[3]);
            _mm_storeu_si128((__m128i*)(dst + k), _mm_unpacklo_epi16(a, c));
            _mm_storeu_si128((__m128i*)(dst + k + 4), _mm_unpackhi_epi16(a, c));
            _mm_storeu_si128((__m128i*)(dst + k + 8), _mm_unpacklo_epi16(b, d));
            _mm_storeu_si128((__m128i*)(dst + k + 12), _mm_unpackhi_epi16(b, d));
        }
    }
#elif defined(__ARM_NEON)
    {
        const bool direct = nalpha >= 16;   // as on x86: straight from the row
        const std::uint8_t* const r8 = static_cast<const std::uint8_t*>(row);
        const uint8x16x4_t lo = vld4q_u8(direct ? r8 : (const std::uint8_t*)tab);   // lo.val[p]: byte p, entries 0-15
        uint8x16x4_t hi = vld4q_u8(direct ? r8 + 4 * (nalpha - 16) : (const std::uint8_t*)(tab + 16));   // entries 16-31
        if (direct) {
            const uint8x16_t down = vld1q_u8(kLookupDown + (32 - nalpha));   // 0x80: out of range, a zero
            for (int p = 0; p < 4; ++p) hi.val[p] = vqtbl1q_u8(hi.val[p], down);
        }
        const uint8x16x2_t t0 = {lo.val[0], hi.val[0]}, t1 = {lo.val[1], hi.val[1]};
        const uint8x16x2_t t2 = {lo.val[2], hi.val[2]}, t3 = {lo.val[3], hi.val[3]};
        for (; k + 16 <= sw; k += 16) {
            const uint8x16_t ix = vld1q_u8(idx + k);
            uint8x16x4_t o;
            o.val[0] = vqtbl2q_u8(t0, ix);
            o.val[1] = vqtbl2q_u8(t1, ix);
            o.val[2] = vqtbl2q_u8(t2, ix);
            o.val[3] = vqtbl2q_u8(t3, ix);
            vst4q_u8((std::uint8_t*)(dst + k), o);
        }
    }
#endif
    return k;
}
// 8-byte elements (int64 / double), AVX-512 only.
static inline std::size_t striped_lookup_b64(void* dstv, const void* row, const unsigned char* idx,
                                             int nalpha, std::size_t sw) {
#if defined(NWGRAD_PROFILE_AVX512)
    if (nalpha > 32) return 0;
    std::uint64_t* dst = static_cast<std::uint64_t*>(dstv);
    alignas(64) std::uint64_t tab[32] = {};
    std::memcpy(tab, row, (std::size_t)nalpha * 8);
    const __m512i t0 = _mm512_load_si512((const void*)tab), t1 = _mm512_load_si512((const void*)(tab + 8));
    const __m512i t2 = _mm512_load_si512((const void*)(tab + 16)), t3 = _mm512_load_si512((const void*)(tab + 24));
    const __m512i c16 = _mm512_set1_epi64(16);
    const bool two = nalpha > 16;
    auto look = [&](__m512i ix) {   // vpermt2q reads index bits 0-3; bit 4 picks the table pair
        const __m512i v = _mm512_permutex2var_epi64(t0, ix, t1);
        if (!two) return v;
        return _mm512_mask_blend_epi64(_mm512_test_epi64_mask(ix, c16), v, _mm512_permutex2var_epi64(t2, ix, t3));
    };
    std::size_t k = 0;
    for (; k + 8 <= sw; k += 8)
        _mm512_storeu_si512((void*)(dst + k), look(_mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i*)(idx + k)))));
    if (k < sw) {
        const __mmask8 m = (__mmask8)((1u << (sw - k)) - 1u);
        _mm512_mask_storeu_epi64((void*)(dst + k), m, look(_mm512_cvtepu8_epi64(_mm_maskz_loadu_epi8(m, idx + k))));
    }
    return sw;
#else
    (void)dstv; (void)row; (void)idx; (void)nalpha; (void)sw;
    return 0;
#endif
}
#endif
// One profile row from the slot index: dst[k] = row[idx[k]] for k < sw (the padding slots
// included; striped_profile_build overwrites them after).
template <class T>
static inline void striped_profile_row_idx(T* dst, const T* row, const unsigned char* idx,
                                           std::size_t sw, int nalpha) {
    std::size_t k = 0;
#ifdef NWGRAD_PROFILE_SHUFFLE
    if constexpr (std::is_same_v<T, std::int16_t>)
        k = striped_lookup_i16(dst, row, idx, nalpha, sw);
    else if constexpr (sizeof(T) == 4)
        k = striped_lookup_b32(dst, row, idx, nalpha, sw);
    else if constexpr (sizeof(T) == 8)
        k = striped_lookup_b64(dst, row, idx, nalpha, sw);
#else
    (void)nalpha;
#endif
    for (; k < sw; ++k) dst[k] = row[idx[k]];
}
// The padding slots (columns n+1..seg*W, fewer than W) of `nrow` consecutive rows: each
// slot's position is computed once, not once per row (a division and a modulo each).
// int16, whose rows were already shuffles: the build 7.8k -> 7.1k instructions at L100.
template <class T>
static inline void striped_profile_pad(T* prof, int nrow, int n, int seg, int W) {
    const std::size_t sw = (std::size_t)seg * W;
    for (int j = n + 1; j <= seg * W; ++j) {
        const std::size_t slot = (std::size_t)((j - 1) % seg) * W + (std::size_t)((j - 1) / seg);
        for (int c = 0; c < nrow; ++c) prof[(std::size_t)c * sw + slot] = nw_pad<T>;
    }
}
// The profile rows a striped fill reads (see TrackJob): Tr with tr.ra builds one per
// compact symbol; Tr without it builds none here (striped_row_profile builds each DP
// row's as the fill reaches it, into the single row reserved); untracked, one per
// alphabet symbol — exactly the loop the untracked kernels always ran.  The slot index
// lives past the rows, in `prof`'s own tail (sw bytes).
// Not inlined: a separate function in every measured profile; inlined into a kernel's
// entry (as gcc chose once its row lookup grew the shuffle form) it cost the float32
// score-only step 3 % (nighthaven, perf: the build's symbol gone, the kernel 3 % longer).
template <class T, bool Tr>
[[gnu::noinline]] static void striped_profile_build(typename DpBufferT<T>::TVec& prof, const T* blk,
                                         int nalpha, const unsigned char* b, int n, int seg, int W,
                                         const TrackJob<T>& tr) {
    const std::size_t sw = (std::size_t)seg * W;
    const std::size_t idx_elems = (sw + sizeof(T) - 1) / sizeof(T);
    if constexpr (Tr) {
        if (tr.ra) {
            const std::size_t need = (std::size_t)tr.nrow * sw;
            if (prof.size() < need + idx_elems) prof.resize(need + idx_elems);
            unsigned char* idx = reinterpret_cast<unsigned char*>(prof.data() + need);
            striped_profile_index(idx, b, n, seg, W);
            for (int c = 0; c < tr.nrow; ++c)
                striped_profile_row_idx(prof.data() + (std::size_t)c * sw,
                                        blk + (std::size_t)tr.crow[c] * nalpha, idx, sw, nalpha);
            striped_profile_pad(prof.data(), tr.nrow, n, seg, W);
        } else if (prof.size() < sw) {
            prof.resize(sw);
        }
    } else {
        (void)tr;
        const std::size_t need = (std::size_t)nalpha * sw;
        if (prof.size() < need + idx_elems) prof.resize(need + idx_elems);
        unsigned char* idx = reinterpret_cast<unsigned char*>(prof.data() + need);
        striped_profile_index(idx, b, n, seg, W);
        for (int c = 0; c < nalpha; ++c)
            striped_profile_row_idx(prof.data() + (std::size_t)c * sw, blk + (std::size_t)c * nalpha,
                                    idx, sw, nalpha);
        striped_profile_pad(prof.data(), nalpha, n, seg, W);
    }
}
// Test hook (TypedKernels::profile_build): the build above into dst, every row
// (crow null) or the tracked rows crow[0..nrow).  test_profile_build.cpp checks it against
// the definition at every level.
template <class T>
static void profile_build_entry(T* dst, const T* blk, int nalpha, const unsigned char* b, int n,
                                int seg, int W, const std::uint32_t* crow, int nrow) {
    typename DpBufferT<T>::TVec prof;
    const std::size_t sw = (std::size_t)seg * W;
    if (crow) {
        TrackJob<T> tr{};
        tr.ra = crow;   // non-null: the compact-profile form
        tr.crow = crow;
        tr.nrow = nrow;
        striped_profile_build<T, true>(prof, blk, nalpha, b, n, seg, W, tr);
    } else {
        striped_profile_build<T, false>(prof, blk, nalpha, b, n, seg, W, TrackJob<T>{});
        nrow = nalpha;
    }
    std::memcpy(dst, prof.data(), (std::size_t)nrow * sw * sizeof(T));
}
// DP row i's profile row (1-based i).
template <class T, bool Tr>
static inline const T* striped_row_profile(T* prof, const T* blk, int nalpha, const unsigned char* a,
                                           const unsigned char* b, int n, int seg, int W, int i,
                                           const TrackJob<T>& tr) {
    const std::size_t sw = (std::size_t)seg * W;
    if constexpr (Tr) {
        if (tr.ra) return prof + (std::size_t)tr.ra[i - 1] * sw;
        striped_profile_row(prof, blk + (std::size_t)tr.rs[i - 1] * nalpha, b, n, seg, W);
        return prof;
    } else {
        (void)blk; (void)nalpha; (void)b; (void)n; (void)W; (void)tr;
        return prof + (std::size_t)a[i - 1] * sw;
    }
}

// ── striped affine forward, Full (Global if !Local, else Local) ───────────────
// Templated on the Viterbi precision T (double or float32).  vd / W / the -inf
// sentinel are all local to T here, shadowing the file-scope double versions above.
// Tr: a tracked problem (job.tr) — each row's penalties, border and profile row from
// the track arrays, in the same expressions, so equal sets give the untracked tables.
// Glocal (Local false): row 0 a free start (M = 0 at every column, no Y series), column 0
// Global's chain, no clamp, and the end the best cell of row m in any state -- column 0
// first, then the striped columns in column order with strict > (the scalar fill's scan).
// That is job.sg == kSgGlocal; the other semi-global ends (simd_levels.hpp, kSgFree*): a
// free B begin is that row 0, else Global's; a free A begin makes column 0 a free start
// (M = 0, no X chain), else Global's chain; the ends are offered in row-major order, the
// first of the maxima winning (column n's cell after each row i < m with a free A end, then
// row m whole with a free B end, else (m, n)) -- one scalar read per row, the cell already
// in the row's striped slots.
template <class T, bool Local, bool Tr = false, bool Sat = false, bool Glocal = false, int SG = kSgGlocal>
static void striped_affine_full(ViterbiJob<T>& job) {
    using vd = stdx::native_simd<T>;
    const int W = (int)vd::size();                       // native T-lane count for this level
    const T K_NINF = nw_ninf_s<T, Sat>;

    const int m = job.m, n = job.n;
    const int nalpha = job.nalpha;
    T go_a = job.go_a, ge_a = job.ge_a, go_b = job.go_b, ge_b = job.ge_b;
    const TrackJob<T>& tr = job.tr;
    if constexpr (Tr) { go_a = tr.go_a[0]; ge_a = tr.ge_a[0]; }   // row 0's gaps in A
    const T* blk = job.blk;
    const unsigned char* a = job.a;
    const unsigned char* b = job.b;
    DpBufferT<T>& buf = *job.buf;
    [[maybe_unused]] IntRampRow<T> irr{buf.iramp};   // int_row_ramp's row

    const int seg = (n + W - 1) / W;
    const std::size_t sw = (std::size_t)seg * W;
    // VM/VX/VY hold the tables in STRIPED layout — one row of (seg+1)*W scalars
    // per i, written in place, so the traceback/hard-gradient read them striped with no
    // per-row de-stripe copy.  Slot 0 is column 0 (the gap border); slots [W, W+sw) are
    // the striped columns 1..n (started at W so every W-wide access is aligned given the
    // 64-byte allocator — see dp_buffer.hpp), column j at W + ((j-1)%seg)*W + (j-1)/seg;
    // slots 1..W-1 pad.  aligner.hpp's cell_index() computes the identical index — the
    // two must stay in lockstep.
    // On a narrow L1D (table_spread, dp_buffer.hpp) the row STRIDE is padded past (seg+1)*W
    // (spread_stride) and the three tables start at chosen lines of a 4 KB page
    // (table_lines), so rows i and i-1 of VM, VX and VY sit in six distinct L1 sets:
    // unplaced, a 4-way L1D thrashed (wloczykij int32 Local L1020 3.5x its neighbours).  The
    // stride reaches the aligner as job.rstride.
    const bool spread = table_spread();
    const std::size_t rowsz = spread ? spread_stride<T>((std::size_t)(seg + 1) * W, 2)
                                     : (std::size_t)(seg + 1) * W;
    const std::size_t off   = (std::size_t)W;   // striped columns start here (col 0 at 0)
    if (buf.sopenv.size() < sw)     buf.sopenv.resize(sw);
    const std::size_t vsz = (std::size_t)(m + 1) * rowsz;
    {
        if (spread) {
            const TableLines tl = table_lines(rowsz * sizeof(T) / 64);
            buf.VM.place(0); buf.VX.place(tl.a); buf.VY.place(tl.b);
        } else {
            buf.VM.place(-1); buf.VX.place(-1); buf.VY.place(-1);
        }
    }
    // Per vector, never keyed on one (see kernels_pointers_impl.inl): a fill that grows
    // only part of a group must not leave the rest short for the next one.  resize() also
    // applies the placement, so it runs even when the size suffices.  Nothing is kept: this
    // fill writes every cell it or the walk reads (PlacedVec::resize).
    for (auto* v : {&buf.VM, &buf.VX, &buf.VY}) v->resize(std::max(v->size(), vsz), false);
    // striped slot within a row (offset past slot 0) for DP column j in 1..n
    auto scol = [seg](int j) -> std::size_t {
        return (std::size_t)((j - 1) % seg) * W + (j - 1) / seg;
    };

    // striped query profile: prof[c][s*W+l] = score(c, b[col(l,s)-1]), padding -> NINF
    striped_profile_build<T, Tr>(buf.sprof, blk, nalpha, b, n, seg, W, tr);

    T* ov = buf.sopenv.data();

    // The semi-global ends (Glocal only; see above).
    // SG: the ends fixed at compile time (kSgGlocal: glocal's, main's code); -1 runtime (SGX).
    constexpr bool SGX = Glocal && SG < 0;
    const int sg = !Glocal ? 0 : (SGX ? job.sg : SG);
    const bool sg_ab = Glocal && (sg & kSgFreeABegin), sg_bb = Glocal && (sg & kSgFreeBBegin);

    // ── row 0, written striped straight into the tables (slot 0 = column 0) ──
    // This doubles as the previous row for i = 1 (read at buf.VM row 0 + off).  Global:
    // VM = NINF, VY = the Y-gap-open series; Local: VM = 0 everywhere.
    {
        T* z0M = buf.VM.data(); T* z0X = buf.VX.data(); T* z0Y = buf.VY.data();
        z0M[0] = 0; z0X[0] = K_NINF; z0Y[0] = K_NINF;                   // column 0
        for (std::size_t k = 0; k < sw; ++k) {                          // columns 1..n default NINF
            z0M[off + k] = K_NINF; z0X[off + k] = K_NINF; z0Y[off + k] = K_NINF;
        }
        for (int l = 0; l < W; ++l)
            for (int s = 0; s < seg; ++s) {
                const int j = l * seg + s + 1;
                if (j <= n) {
                    const std::size_t k = (std::size_t)s * W + l;
                    if (Local || sg_bb) z0M[off + k] = 0;
                    else                z0Y[off + k] = -(go_a + j * ge_a);
                }
            }
    }

    vd vgo_a(go_a), vge_a(ge_a), vgo_b(go_b), vge_b(ge_b);
    const vd vzero(static_cast<T>(0));
    // column-0 border of the previous row
    T bM = 0, bX = K_NINF, bY = K_NINF;

    T best_local = 0; int best_i = 0, best_j = 0, best_tbl = 0;
    const T* pad = (Local || Glocal) ? striped_pad<Sat>(buf.spad, n, seg, W) : nullptr;
    if constexpr (Glocal && !SGX) { best_local = 0; best_i = 0; best_j = 0; best_tbl = 0; }   // m == 0: row 0, (0, 0)
    [[maybe_unused]] SgPickFor<SGX, T, Sat> pick{};
    if constexpr (SGX) {
        pick = SgPick<T, Sat>{sg, m, n, seg, off, (n == 0) ? 0 : off + scol(n), pad,
                              &best_local, &best_i, &best_j, &best_tbl};
        pick.row(0, buf.VM.data(), buf.VX.data(), buf.VY.data());   // row 0 (row m when m == 0)
    }

    for (int i = 1; i <= m; ++i) {
        if constexpr (Tr) {
            go_a = tr.go_a[i]; ge_a = tr.ge_a[i]; go_b = tr.go_b[i]; ge_b = tr.ge_b[i];
            vgo_a = vd(go_a); vge_a = vd(ge_a); vgo_b = vd(go_b); vge_b = vd(ge_b);
        }
        // column-0 border of this row (a semi-global free A begin: Local's)
        const T nbM = (Local || sg_ab) ? T(0) : K_NINF;
        T nbX;
        if constexpr (Tr) nbX = (Local || sg_ab) ? K_NINF : tr.bx0[i];
        else              nbX = (Local || sg_ab) ? K_NINF : -(go_b + i * ge_b);
        const T nbOpen = nw_sub(nw_sub(std::max(nbM, nbX), go_a), ge_a);
        const T* sub = striped_row_profile<T, Tr>(buf.sprof.data(), blk, nalpha, a, b, n, seg, W, i, tr);

        // this row and the previous row, striped, written in place in the tables
        T* cM = buf.VM.data() + (std::size_t)i * rowsz + off;
        T* cX = buf.VX.data() + (std::size_t)i * rowsz + off;
        T* cY = buf.VY.data() + (std::size_t)i * rowsz + off;
        const T* pM = buf.VM.data() + (std::size_t)(i - 1) * rowsz + off;
        const T* pX = buf.VX.data() + (std::size_t)(i - 1) * rowsz + off;
        const T* pY = buf.VY.data() + (std::size_t)(i - 1) * rowsz + off;
        // column 0 border of this row (slot 0)
        buf.VM.data()[(std::size_t)i * rowsz] = nbM;
        buf.VX.data()[(std::size_t)i * rowsz] = nbX;
        buf.VY.data()[(std::size_t)i * rowsz] = K_NINF;

        if (seg > 0) {
            // ── carry-free: VM (diagonal, clamped to 0 for Local), VX (same column) ──
            // The diagonal predecessors: the previous iteration's up vectors, rotated in
            // registers (each previous-row vector loaded once, not twice); at s = 0 the last
            // segment, shifted one lane in.
            vd dM(K_NINF), dX(K_NINF), dY(K_NINF);
            if (seg > 0) {
                vd lM, lX, lY;
                lM.copy_from(pM + (std::size_t)(seg - 1) * W, stdx::element_aligned);
                lX.copy_from(pX + (std::size_t)(seg - 1) * W, stdx::element_aligned);
                lY.copy_from(pY + (std::size_t)(seg - 1) * W, stdx::element_aligned);
                dM = lane_shift_in(lM, bM);
                dX = lane_shift_in(lX, bX);
                dY = lane_shift_in(lY, bY);
            }
            for (int s = 0; s < seg; ++s) {
                vd sb; sb.copy_from(sub + (std::size_t)s * W, stdx::element_aligned);
                vd vmv = vadd<Sat>(stdx::max(stdx::max(dM, dX), dY), sb);
                if constexpr (Local) vmv = stdx::max(vmv, vzero);
                vmv.copy_to(cM + (std::size_t)s * W, stdx::element_aligned);

                vd uM, uX, uY;
                uM.copy_from(pM + (std::size_t)s * W, stdx::element_aligned);
                uX.copy_from(pX + (std::size_t)s * W, stdx::element_aligned);
                uY.copy_from(pY + (std::size_t)s * W, stdx::element_aligned);
                dM = uM; dX = uX; dY = uY;   // the next segment's diagonal
                vd vxv = stdx::max(stdx::max(vsub<Sat>(vsub<Sat>(uM, vgo_b), vge_b), vsub<Sat>(uX, vge_b)), vsub<Sat>(vsub<Sat>(uY, vgo_b), vge_b));
                vxv.copy_to(cX + (std::size_t)s * W, stdx::element_aligned);
                // The opens stay a row of their own here (buf.sopenv), unlike
                // the Pointers / Hirschberg / linear kernels, which recompute them from M and X:
                // this kernel's cM / cX / cY are rows of whole tables, which on a wide-L1 host
                // (table_spread() off) share one 4 KB offset, and a carry loading cM[s-1] /
                // cX[s-1] right after storing cY[s-1] hit the store-to-load 4 KB alias on every
                // segment -- 2.05-2.26x the time (nighthaven AVX2, double, 1 thread, 2026-10-25).
                (vsub<Sat>(vsub<Sat>(stdx::max(vmv, vxv), vgo_a), vge_a)).copy_to(ov + (std::size_t)s * W, stdx::element_aligned);
            }

            // ── the carry: VY, same-lane striped chain + lazy-F (integer T: the exact
            // prefix max, int_pmax_carry) ──
            if constexpr (nw_is_int<T> && W >= 4) {
                int_pmax_carry<T, W, int_row_ramp<T, W> && !Local, 2, Sat>(ov, nullptr, nbOpen, T(0), bY,
                                     ge_a, seg, cY, nullptr, nullptr, &irr);
            } else {
            vd prev([&](int q) { return q == 0 ? bY : K_NINF; });
            prev = carry_pass<Sat>(seg, prev, vge_a,
                [&](int s) NWGRAD_ALWAYS_INLINE_LAMBDA {
                    vd O;
                    if (s == 0) {
                        vd lo; lo.copy_from(ov + (std::size_t)(seg - 1) * W, stdx::element_aligned);
                        O = lane_shift_in(lo, nbOpen);
                    } else {
                        O.copy_from(ov + (std::size_t)(s - 1) * W, stdx::element_aligned);
                    }
                    return O;
                },
                [&](int s, const vd&, const vd&, const vd& v) NWGRAD_ALWAYS_INLINE_LAMBDA {
                    v.copy_to(cY + (std::size_t)s * W, stdx::element_aligned);
                });
            for (int r = 0; r < W; ++r) {
                vd last; last.copy_from(cY + (std::size_t)(seg - 1) * W, stdx::element_aligned);
                vd F = lane_shift_in(last, bY);
                F = vsub<Sat>(F, vge_a);
                bool changed = false;
                for (int s = 0; s < seg; ++s) {
                    vd v; v.copy_from(cY + (std::size_t)s * W, stdx::element_aligned);
                    // Lazy-F early-exit: stop once no lane of F exceeds v.  This is the
                    // ONLY std::simd *mask* operation in the whole kernel, and libstdc++'s
                    // <experimental/simd> fails to COMPILE it under clang at AVX-512 width
                    // *for T=double*.  Its 512-bit mask path (_MaskImplX86Mixin::_S_to_bits)
                    // asserts the vector's 64-bit integer lane type equals
                    // __int_for_sizeof_t<8> == `long` (GCC's canonical 8-byte int), but clang
                    // canonicalizes that lane as `long long`, so
                    // `static_assert(is_same_v<long long, long>)` fires
                    // (experimental/bits/simd_x86.h:4232).  The `long` vs `long long` choice
                    // is a fixed property of each compiler's type model, so it reproduces on
                    // clang 18-22 / libstdc++ 13-15 and no version bump or flag clears it.
                    // The T=float mask uses a 32-bit lane (__int_for_sizeof_t<4> == `int`,
                    // which both compilers agree on), so only the double instantiation needs
                    // the swap; float stays on the std::simd form.  Only this mask path is
                    // affected — every other op here compiles under clang.  Bit-exact:
                    // `_CMP_GT_OQ` matches std::simd's ordered `>` and this is only an
                    // early-exit gate.  -DNWGRAD_STD_SIMD_AVX512_MASK_OK forces the std::simd
                    // form back if a future clang compiles it.
#if defined(__clang__) && defined(__AVX512F__) && !defined(NWGRAD_STD_SIMD_AVX512_MASK_OK)
                    if constexpr (sizeof(T) == 8) { if (!avx512d_any_gt(F, v)) break; }
                    else { if (!stdx::any_of(F > v)) break; }
#else
                    if (!stdx::any_of(F > v)) break;
#endif
                    v = stdx::max(v, F);
                    v.copy_to(cY + (std::size_t)s * W, stdx::element_aligned);
                    F = lazy_f_next<Sat>(F, v, vge_a);
                    changed = true;
                }
                if (!changed) break;
            }
            }   // integer / floating carry

            // ── Local: argmax over this row, j ascending, reading the striped cells,
            // with the scalar kernel's M>X>Y tie-break and strict > (bit-exact path) ──
            if constexpr (Local)
                striped_row_best<T, Sat>(cM, cX, cY, pad, seg, i, best_local, best_i, best_j, best_tbl);
        }
        if constexpr (Glocal && !SGX)
            if (i == m) {   // the end: column 0 first (M > X > Y), then the striped columns
                best_local = std::max(nbM, nbX); best_i = m; best_j = 0; best_tbl = (nbM >= nbX) ? 0 : 1;
                if (seg > 0) striped_row_best<T, Sat>(cM, cX, cY, pad, seg, i, best_local, best_i, best_j, best_tbl);
            }
        if constexpr (SGX)
            if (i == m || (sg & kSgFreeAEnd)) {   // the end: column n of rows < m, row m
                const std::size_t rb = (std::size_t)i * rowsz;
                pick.row(i, buf.VM.data() + rb, buf.VX.data() + rb, buf.VY.data() + rb);
            }
        bM = nbM; bX = nbX; bY = K_NINF;
    }

    if constexpr (Local || Glocal) {
        job.score = best_local;
        job.best_i = best_i; job.best_j = best_j; job.best_tbl = best_tbl;
    } else {
        // final cell (m, n), striped; column 0 (slot 0) when n == 0 (empty B)
        const std::size_t fn = (n == 0) ? 0 : off + scol(n);
        const T fm = buf.VM[(std::size_t)m * rowsz + fn];
        const T fx = buf.VX[(std::size_t)m * rowsz + fn];
        const T fy = buf.VY[(std::size_t)m * rowsz + fn];
        job.score = std::max({fm, fx, fy});
        job.best_i = m; job.best_j = n;
        job.best_tbl = (fm >= fx && fm >= fy) ? 0 : ((fx >= fy) ? 1 : 2);
    }
    job.table_layout = 1;   // striped (seg/width below tell the traceback how to index)
    job.seg = seg;
    job.width = W;
    job.rstride = rowsz;
}

// The registered entry for a level, per precision: dispatch Full by mode.  GuideBanded
// is not handled here (the caller routes it to the row-wise kernel).
template <class T, bool Sat, int SGE = kSgGlocal>
static void striped_full_entry_impl(ViterbiJob<T>& job) {
    const bool glocal = job.align_mode == 2;   // 0 Global, 1 Local, 2 Glocal
    if (job.tr.on()) {
        if (glocal)              striped_affine_full<T, false, true, Sat, true, SGE>(job);
        else if (job.align_mode) striped_affine_full<T, true, true, Sat>(job);
        else                     striped_affine_full<T, false, true, Sat>(job);
        return;
    }
    if (glocal)              striped_affine_full<T, false, false, Sat, true, SGE>(job);
    else if (job.align_mode) striped_affine_full<T, true, false, Sat>(job);
    else                     striped_affine_full<T, false, false, Sat>(job);
}
// job.sat (an nw_sat type past the quarter-range bound): the saturating variant.
template <class T>
static void striped_full_entry(ViterbiJob<T>& job) {
    if constexpr (nw_sat<T>) { if (job.sat) { striped_full_entry_impl<T, true>(job); return; } }
    striped_full_entry_impl<T, false>(job);
}
// The semi-global runtime ends (job.sg != kSgGlocal; Glocal only): the SG = -1 kernels,
// instantiated only in the level's sg unit (level_<name>_sg.cpp, NWGRAD_LEVEL_SG_TU): beside
// the fixed-end kernels they moved gcc's inlining in this unit (level_common.inc).
template <class T>
static void striped_full_sg_entry(ViterbiJob<T>& job) {
    if constexpr (nw_sat<T>) { if (job.sat) { striped_full_entry_impl<T, true, -1>(job); return; } }
    striped_full_entry_impl<T, false, -1>(job);
}
