// ── Saturating int16 lane helpers of the proving int16 kernels ─────────────────────
//
// #include'd inside a level namespace by score16_kernel_impl.inl (the typed unit) and by
// score16_rebase_impl.inl (the band unit): the same text in both, so the typed unit's
// kernels compile exactly as when these lines stood in score16_kernel_impl.inl.

#ifndef NWGRAD_LEVEL_NS
#  error "score16_simd.inl must be included inside a level namespace by a level TU"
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
