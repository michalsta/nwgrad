// The int16 SATURATING regime's a-priori bound, for a caller that holds only the facts
// of an untracked problem with non-negative gap parameters (the float route,
// simd_levels.cpp: float_int_score).  It is nw_int_bound_check<int16_t, *, false>
// (aligner.hpp) with gain = goneg = 0 and one parameter set -- the derivation is there.
// A copy, because the baseline unit must not include the aligner; kept honest by
// tests/cpp/test_integer.cpp ("the float route's int16 bound is the aligner's"), which
// compares the two on random facts.  Call it only after the quarter rule failed.
#pragma once
#include <algorithm>
#include "scalar_traits.hpp"

// spos / sneg: the largest substitution score / the largest |negative| one (>= 0);
// goa, gea, gob, geb >= 0 (linear: opens 0).
inline bool nw_int16_sat_regime_ok(long long m, long long n, long long spos, long long sneg,
                                   long long goa, long long gea, long long gob, long long geb) noexcept {
    const long long pad = nw_int_pad_cols, top = 32767, sent = 32768;
    const long long hi = std::min(m, n + pad) * spos;
    const long long ramp = (n + pad) * gea;
    const long long hi_top = hi + std::max(ramp, gob);
    const long long lo = -(goa + gob + m * geb + (n + pad) * gea + sneg);
    return hi_top <= top && lo >= -top && hi_top - lo < sent;
}
