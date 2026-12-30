// ── Shared body of a level translation unit ───────────────────────────────────
//
// Each level_<name>.cpp defines NWGRAD_LVL_NAME (the namespace) and NWGRAD_LVL_ENUM
// (the SimdLevel), then #include's this.  CMake compiles each with that level's real
// -march flag, so stdx::native_simd here has the level's native width — the whole
// reason for the per-TU scheme (a #pragma cannot widen std::simd; only a compile flag
// defining __AVX2__ etc. can).
//
// The registrar runs at load and only takes function addresses — it executes no
// wide-ISA instructions, so linking (say) the avx512 TU into a binary that also runs
// on a non-avx512 CPU is safe; the kernel bodies run only when the CPU selects the
// level (verified).

#include <experimental/simd>
#if defined(NWGRAD_LEVEL_BAND_TU)   // bitpar_kernel_impl.inl spells its lane shift per ISA
#  if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#    include <immintrin.h>
#  elif defined(__aarch64__) || defined(__ARM_NEON)
#    include <arm_neon.h>
#  endif
#endif
#if defined(__aarch64__)
#  include <arm_neon.h>    // carry_pin's AArch64 form (kernels_impl.inl); nw_stdx::max below
#endif
// The kernels spell std::simd as stdx::, and stdx is nw_stdx: std::experimental re-exported
// whole, plus, under clang on AArch64 only, its own max for float and double vectors.
// libstdc++'s simd max is `a > b ? a : b` inside [[gnu::optimize("finite-math-only,
// no-signed-zeros")]].  gcc honours the attribute and emits one FMAXNM; clang ignores it,
// keeps the select's exact NaN / signed-zero semantics and emits FCMGT + BSL, two
// dependent instructions on every max chain of every floating kernel (spot, M1: clang
// 0.80-0.87x gcc on every float cell, integers level, which have an exact SMAX).  The
// overload emits the FMAXNM gcc already ships, so the two builds agree.  Qualified lookup
// finds this max first; every other name comes through the using-directive.
namespace nw_stdx {
using namespace std::experimental;
#if defined(__aarch64__) && defined(__clang__)
template <class T, class A>
[[gnu::always_inline]] inline simd<T, A> max(const simd<T, A>& a, const simd<T, A>& b) noexcept {
    if constexpr (std::is_same_v<T, float> && simd<T, A>::size() == 4)
        return simd<T, A>(vmaxnmq_f32(static_cast<float32x4_t>(a), static_cast<float32x4_t>(b)));
    else if constexpr (std::is_same_v<T, double> && simd<T, A>::size() == 2)
        return simd<T, A>(vmaxnmq_f64(static_cast<float64x2_t>(a), static_cast<float64x2_t>(b)));
    else
        return std::experimental::max(a, b);
}
#endif
}
namespace stdx = nw_stdx;

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

// For the AVX-512 mask-op workaround in kernels_impl.inl (clang + libstdc++ std::simd
// bug).  Guarded identically to the workaround, and at global scope — intrinsics must
// not be pulled into a namespace.  See the long note at that site.
#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>   // lane_shift_in / store_codes intrinsic forms at every level
#endif

#include "dp_buffer.hpp"
#include "simd_levels.hpp"

#define NWGRAD_LEVEL_NS NWGRAD_LVL_NAME
namespace NWGRAD_LVL_NAME {
#include "kernels_impl.inl"       // striped affine Full kernel (defines KW)
#include "kernels_pointers_impl.inl"  // same kernel, recording predecessor pointers
#include "kernels_linear_impl.inl"    // striped LINEAR Full: H table, or direction bytes
#include "hb_kernel_impl.inl"     // Hirschberg linear-space sweep (striped, no tables)
#include "row_kernel_impl.inl"    // row-wise banded leaf kernels (uses KW)
#include "inter_kernel_impl.inl"  // inter-pair affine Full fill (uses KW)
#include "score_kernel_impl.inl"  // score only: rolling rows, no table
#include "grid_kernel_impl.inl"   // TracebackMode::Grid's forward pass (score recurrence + grid lines)
#if defined(NWGRAD_LEVEL_INTER_TU)
#include "inter8_kernel_impl.inl" // inter-pair score only in saturating int8 lanes (the inter unit only)
#endif
#if !defined(NWGRAD_LEVEL_INTER_TU) && !defined(NWGRAD_LEVEL_SOFT_TU) && !defined(NWGRAD_LEVEL_BAND_TU)
#include "score8_kernel_impl.inl" // score only in saturating int8 lanes (the typed unit only)
#include "score16_kernel_impl.inl" // score only in proving int16 lanes (the typed unit only)
#endif
#if defined(NWGRAD_LEVEL_BAND_TU)
// The adaptive band's anti-diagonal kernels (level_<name>_band.cpp defines
// NWGRAD_LEVEL_BAND_TU): a unit of their own, as the inter-pair and semi-global kernels,
// so that they enter no other kernel's inlining decisions.
#include "band_kernel_impl.inl"
#include "bitpar_kernel_impl.inl" // the unit-cost tier's pass in 64-bit lanes
#include "score16_rebase_impl.inl" // the proving int16 scan with a moving base (here: the layout's last unit)
#endif
// The inter-pair hard kernels likewise (level_<name>_inter.cpp defines NWGRAD_LEVEL_INTER_TU):
// with the lookup form a template parameter (inter_kernel_impl.inl, Lv) their instances
// tripled, and in this unit gcc then inlined less into the striped kernels beside them
// (striped_linear_ptr_entry<short> 4620 -> 3929 instructions, sse4; int16 linear Local
// path +1.5 % instructions on the own fill, skynet 2026-11-05).
#ifdef NWGRAD_LEVEL_SOFT_TU
// The soft kernels compile in a TU of their own per level (level_<name>_soft.cpp defines
// NWGRAD_LEVEL_SOFT_TU and a distinct namespace): gcc's inlining budget is per unit
// (--param inline-unit-growth), and with the float32 soft kernels beside the double ones
// in the hard kernels' unit it stopped inlining in the hard inter-pair fill, whose rows
// then ran 2.9x slower (2026-11-01).  The hard templates above are not instantiated here.
#include "inter_soft_impl.inl"    // inter-pair soft pass (uses the above's IW/ivd)
#include "soft_kernel_impl.inl"   // per-pair scaled forward-backward
#endif
}
#undef NWGRAD_LEVEL_NS

// NWGRAD_LEVEL_PART (the C++ test build only, CMakeLists.txt NWGRAD_TEST_LEVEL_PARTS): a bit
// mask selecting which instantiations this compile of the unit registers, so a big level unit
// can be compiled as several smaller ones whose union is the whole unit.  Bits 0-4 are the
// value types double, float, int16, int32, int64; bit 5 the type-free entries (int8 score
// only, int8 inter-pair, the row block).  The kernels are function templates with internal
// linkage, instantiated only through the addresses taken below, so a part compiles only its
// own types' kernels.  Not defined (the extension, the wheels, every benchmark build): the
// whole unit, exactly as before.  The soft unit ignores it; the test build compiles it and
// the small inter unit whole.
#if defined(NWGRAD_LEVEL_PART)
#  define NWGRAD_LVL_PART_HAS(bit) ((NWGRAD_LEVEL_PART >> (bit)) & 1)
#else
#  define NWGRAD_LVL_PART_HAS(bit) 1
#endif

namespace {
struct NwgradLevelRegistrar {
    // Pass bare function addresses (scalar `lea`s), never a locally-built struct: this
    // constructor runs at static init on every CPU, and in a -mavx512 TU a local struct
    // zero-init would emit an AVX512 broadcast that SIGILLs on non-AVX512 hardware.
    // register_level_* assemble the structs in baseline code (simd_levels.cpp).
    template <class T>
    static void typed() {
        register_level_typed<T>(NWGRAD_LVL_ENUM,
                                &NWGRAD_LVL_NAME::striped_full_entry<T>,      // affine Full: G+L
                                &NWGRAD_LVL_NAME::striped_full_ptr_entry<T>,  // TracebackMode::Pointers
                                NWGRAD_LVL_NAME::linear_kernel_pays<T>()       // linear Full: H table
                                    ? &NWGRAD_LVL_NAME::striped_linear_entry<T> : nullptr,
                                NWGRAD_LVL_NAME::linear_kernel_pays<T>()       // linear Full: direction bytes
                                    ? &NWGRAD_LVL_NAME::striped_linear_ptr_entry<T> : nullptr,
                                NWGRAD_LVL_NAME::linear_kernel_pays<T>()       // linear Hirschberg
                                    ? &NWGRAD_LVL_NAME::lhb_striped<T> : nullptr,
                                &NWGRAD_LVL_NAME::banded_row_global<T>,       // affine GuideBanded: whole-row
                                &NWGRAD_LVL_NAME::banded_row_local<T>,
                                &NWGRAD_LVL_NAME::hb_sweep_entry<T>,          // Hirschberg sweep
                                &NWGRAD_LVL_NAME::hb_sweep_pmax_entry<T>,     // prefix-max carry sweep
                                &NWGRAD_LVL_NAME::hb_base_entry<T>,           // Hirschberg base case
                                &NWGRAD_LVL_NAME::hb_scan_entry<T>,           // Hirschberg local endpoint scan
                                &NWGRAD_LVL_NAME::score_entry<T>);            // score only
        register_level_grid<T>(NWGRAD_LVL_ENUM, NWGRAD_LVL_NAME::grid_fwd_ptr<T>(),
                               &NWGRAD_LVL_NAME::grid_base_entry<T>);
        register_level_profile<T>(NWGRAD_LVL_ENUM, &NWGRAD_LVL_NAME::profile_build_entry<T>);
    }
    // The semi-global kernels with runtime ends (SG = -1: linear, affine Scores / Pointers,
    // score only): their own unit, as the inter-pair kernels, because instantiated beside
    // the fixed-end kernels they moved gcc's inlining there (Local linear Pointers +5 % in
    // the kernel, +1.8 % on the path; glocal affine +3 %; wloczykij sse4, 2026-11-10).
    template <class T>
    static void sg() {
        register_level_sg<T>(NWGRAD_LVL_ENUM,
                             NWGRAD_LVL_NAME::linear_kernel_pays<T>() ? &NWGRAD_LVL_NAME::striped_linear_sg_entry<T> : nullptr,
                             NWGRAD_LVL_NAME::linear_kernel_pays<T>() ? &NWGRAD_LVL_NAME::striped_linear_ptr_sg_entry<T> : nullptr,
                             &NWGRAD_LVL_NAME::striped_full_sg_entry<T>,
                             &NWGRAD_LVL_NAME::striped_full_ptr_sg_entry<T>,
                             &NWGRAD_LVL_NAME::score_sg_entry<T>);
    }
    template <class T>
    static void inter() {
        register_level_inter<T>(NWGRAD_LVL_ENUM,
                                &NWGRAD_LVL_NAME::inter_fill_entry<T>,        // inter-pair Full fill
                                &NWGRAD_LVL_NAME::inter_score_entry<T>,       // inter-pair score only
                                NWGRAD_LVL_NAME::IVT<T>::W);
    }
    NwgradLevelRegistrar() {
#if defined(NWGRAD_LEVEL_SG_TU)
#  if NWGRAD_LVL_PART_HAS(0)
        sg<double>();
#  endif
#  if NWGRAD_LVL_PART_HAS(1)
        sg<float>();
#  endif
#  if NWGRAD_LVL_PART_HAS(2)
        sg<int16_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(3)
        sg<int32_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(4)
        sg<int64_t>();
#  endif
#elif defined(NWGRAD_LEVEL_INTER_TU)
#  if NWGRAD_LVL_PART_HAS(0)
        inter<double>();
#  endif
#  if NWGRAD_LVL_PART_HAS(1)
        inter<float>();
#  endif
#  if NWGRAD_LVL_PART_HAS(2)
        inter<int16_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(3)
        inter<int32_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(4)
        inter<int64_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(5)
        register_level_inter8(NWGRAD_LVL_ENUM, &NWGRAD_LVL_NAME::inter8_score_entry, NWGRAD_LVL_NAME::I8W);
#  endif
#elif defined(NWGRAD_LEVEL_BAND_TU)
        register_level_band(NWGRAD_LVL_ENUM, &NWGRAD_LVL_NAME::band_entry<double>, &NWGRAD_LVL_NAME::band_entry<float>,
                            &NWGRAD_LVL_NAME::band_entry<int16_t>, &NWGRAD_LVL_NAME::band_entry<int32_t>,
                            &NWGRAD_LVL_NAME::band_entry<int64_t>,
#  ifdef NWGRAD_BITPAR_NO_VECTOR
                            nullptr);
#  else
                            &NWGRAD_LVL_NAME::bitpar_band_level);
        register_level_bitpar_multi(NWGRAD_LVL_ENUM, &NWGRAD_LVL_NAME::bitpar_multi_level, NWGRAD_LVL_NAME::kBitparMultiLevelLanes);
#  endif
        register_level_score16r(NWGRAD_LVL_ENUM, &NWGRAD_LVL_NAME::score16_rebase_entry);
#elif defined(NWGRAD_LEVEL_SOFT_TU)
        register_level_soft(NWGRAD_LVL_ENUM,
                            &NWGRAD_LVL_NAME::inter_soft_entry,     // inter-pair soft pass, double
                            &NWGRAD_LVL_NAME::soft_pair_linear,     // per-pair soft, linear
                            &NWGRAD_LVL_NAME::soft_pair_affine,     // per-pair soft, affine
                            &NWGRAD_LVL_NAME::inter_soft_entry_f,   // ... the three in float32
                            &NWGRAD_LVL_NAME::soft_pair_linear_f,
                            &NWGRAD_LVL_NAME::soft_pair_affine_f);
#else
#  if NWGRAD_LVL_PART_HAS(0)
        typed<double>();
#  endif
#  if NWGRAD_LVL_PART_HAS(1)
        typed<float>();
#  endif
#  if NWGRAD_LVL_PART_HAS(2)
        typed<int16_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(3)
        typed<int32_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(4)
        typed<int64_t>();
#  endif
#  if NWGRAD_LVL_PART_HAS(5)
        register_level_common(NWGRAD_LVL_ENUM, NWGRAD_LVL_NAME::ROW_BLOCK, &NWGRAD_LVL_NAME::score8_entry);
        register_level_score16(NWGRAD_LVL_ENUM, &NWGRAD_LVL_NAME::score16_entry);
#  endif
#endif
    }
};
const NwgradLevelRegistrar nwgrad_level_registrar_instance;
}
