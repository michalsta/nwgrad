// The score-only gate of the shared kernels (inter_score_ok, simd_levels.hpp): floating
// lanes over small alphabets, Local and Glocal, are kept by the ROW LENGTH (len B) on AVX2
// (score_row_cap), not by the cells; every other case keeps its cell caps, and Glocal
// Global's.  The level is an argument of the predicate, so this runs on any x86 host.
#include "catch.hpp"

#include <cstddef>
#include <cstdint>

#include "simd_levels.hpp"

#if !(defined(__aarch64__) || defined(_M_ARM64))

namespace {
template <class T>
bool ok(int M, int n, bool affine, ScoreGateMode mode, SimdLevel lv = SimdLevel::Avx2, std::size_t nalpha = 4) {
    return inter_score_ok<T>(nalpha, M, n, affine, mode, true, static_cast<int>(lv)) &&
           inter_score_ok<T>(nalpha, M, n, affine, mode, false, static_cast<int>(lv));
}
template <class T>
bool no(int M, int n, bool affine, ScoreGateMode mode, SimdLevel lv = SimdLevel::Avx2, std::size_t nalpha = 4) {
    return !inter_score_ok<T>(nalpha, M, n, affine, mode, true, static_cast<int>(lv)) &&
           !inter_score_ok<T>(nalpha, M, n, affine, mode, false, static_cast<int>(lv));
}
}  // namespace

TEST_CASE("score gate: float Local / Glocal follow the row length on AVX2", "[gate]") {
    const auto L = ScoreGateMode::Local, G = ScoreGateMode::Glocal;
    struct Row { bool f32, affine; ScoreGateMode mode; int ncap; std::size_t ccap; };
    const Row rows[] = {
        {true, true, L, 400, 80000},  {true, false, L, 125, 0}, {true, true, G, 400, 0},  {true, false, G, 250, 0},
        {false, true, L, 85, 0},      {false, false, L, 60, 0}, {false, true, G, 125, 0}, {false, false, G, 175, 20000},
    };
    for (const Row& r : rows) {
        CAPTURE(r.f32, r.affine, static_cast<int>(r.mode), r.ncap);
        auto yes = [&](int M, int n) { return r.f32 ? ok<float>(M, n, r.affine, r.mode) : ok<double>(M, n, r.affine, r.mode); };
        auto not_ = [&](int M, int n) { return r.f32 ? no<float>(M, n, r.affine, r.mode) : no<double>(M, n, r.affine, r.mode); };
        // few rows: the row length alone, on both sides of the cap and far past it
        CHECK(yes(22, 20));
        CHECK(yes(22, r.ncap));
        CHECK(not_(22, r.ncap + 1));
        CHECK(not_(22, 1000));
        CHECK(not_(22, 5000));
        // many rows of a short B stay shared, up to the cell cap where one stands beside
        if (r.ccap == 0) {
            CHECK(yes(3000, r.ncap));
        } else {
            const int M = static_cast<int>(r.ccap / static_cast<std::size_t>(r.ncap + 1)) - 1;   // (M + 1)(ncap + 1) <= ccap
            CHECK(yes(M, r.ncap));
            CHECK(not_(M + 1, r.ncap));
        }
    }
}

TEST_CASE("score gate: the SSE levels' row caps", "[gate]") {
    const auto L = ScoreGateMode::Local, G = ScoreGateMode::Glocal;
    for (SimdLevel lv : {SimdLevel::Baseline, SimdLevel::Sse4}) {
        CAPTURE(static_cast<int>(lv));
        CHECK(ok<float>(22, 250, true, L, lv));   CHECK(no<float>(22, 251, true, L, lv));   CHECK(no<float>(150, 150, true, L, lv));
        CHECK(ok<float>(22, 85, false, L, lv));   CHECK(no<float>(22, 86, false, L, lv));   CHECK(no<float>(100, 80, false, L, lv));
        CHECK(ok<float>(3000, 400, true, G, lv)); CHECK(no<float>(22, 401, true, G, lv));
        CHECK(ok<float>(100, 250, false, G, lv)); CHECK(no<float>(22, 251, false, G, lv));  CHECK(no<float>(200, 200, false, G, lv));
        CHECK(ok<double>(22, 125, true, G, lv));  CHECK(no<double>(22, 126, true, G, lv));  CHECK(no<double>(100, 100, true, G, lv));
        CHECK(no<double>(22, 1000, true, G, lv));
    }
}

TEST_CASE("score gate: what the row rule leaves alone", "[gate]") {
    const auto L = ScoreGateMode::Local, G = ScoreGateMode::Glocal, N = ScoreGateMode::Global;
    // Global: the cell caps (float32 affine 220000 on AVX2), with no row rule ...
    CHECK(ok<float>(22, 5000, true, N));
    CHECK(no<float>(600, 600, true, N));
    CHECK(no<float>(600, 1200, true, N));          // twice: not wide
    // ... but a WIDE float32 affine pair shares at any size, either way round (AVX2 only)
    CHECK(ok<float>(100, 5000, true, N));
    CHECK(ok<float>(600, 1201, true, N));
    CHECK(ok<float>(5000, 700, true, N));
    // the other floating cases: a wide pair's own cell cap
    CHECK(ok<float>(100, 300, false, N));   CHECK(no<float>(100, 500, false, N));   CHECK(no<float>(100, 5000, false, N));
    CHECK(ok<double>(48, 500, true, N));    CHECK(no<double>(100, 700, true, N));   CHECK(ok<double>(22, 5000, true, N));
    CHECK(ok<double>(5000, 32, true, N));   CHECK(no<double>(33, 5000, true, N));
    CHECK(ok<double>(22, 300, false, N));   CHECK(no<double>(22, 500, false, N));
    CHECK(no<float>(100, 5000, true, N, SimdLevel::Sse4));
    CHECK(no<float>(100, 5000, true, N, SimdLevel::Avx2, 20));
    CHECK(!band_score_own<float>(4, 700, 5000, true, static_cast<int>(SimdLevel::Avx2)));
    CHECK(band_score_own<float>(4, 700, 5000, true, static_cast<int>(SimdLevel::Avx2)) ==
          band_score_own<float>(4, 5000, 700, true, static_cast<int>(SimdLevel::Avx2)));
    CHECK(!band_score_own<double>(4, 700, 5000, true, static_cast<int>(SimdLevel::Avx2)));
    // integer lanes: the band rule does not look at the shape
    CHECK(band_score_own<std::int32_t>(4, 700, 5000, true, static_cast<int>(SimdLevel::Avx2)) ==
          band_score_own<std::int32_t>(4, 700, 800, true, static_cast<int>(SimdLevel::Avx2)));
    // integer lanes: cells, Glocal as Global
    for (bool affine : {true, false})
        for (int M : {22, 100, 400})
            for (int n : {50, 300, 1000, 4000}) {
                CAPTURE(affine, M, n);
                CHECK(inter_score_ok<std::int32_t>(4, M, n, affine, G, true, static_cast<int>(SimdLevel::Avx2)) ==
                      inter_score_ok<std::int32_t>(4, M, n, affine, N, true, static_cast<int>(SimdLevel::Avx2)));
                CHECK(inter_score_ok<std::int16_t>(4, M, n, affine, G, false, static_cast<int>(SimdLevel::Avx2)) ==
                      inter_score_ok<std::int16_t>(4, M, n, affine, N, false, static_cast<int>(SimdLevel::Avx2)));
            }
    // AVX-512: no row rule (Glocal reads Global's caps; Local its cells)
    for (SimdLevel lv : {SimdLevel::Avx512})
        for (bool affine : {true, false})
            for (int n : {50, 300, 1000, 4000}) {
                CAPTURE(static_cast<int>(lv), affine, n);
                CHECK(inter_score_ok<float>(4, 22, n, affine, G, true, static_cast<int>(lv)) ==
                      inter_score_ok<float>(4, 22, n, affine, N, true, static_cast<int>(lv)));
                CHECK(inter_score_ok<double>(4, 22, n, affine, G, true, static_cast<int>(lv)) ==
                      inter_score_ok<double>(4, 22, n, affine, N, true, static_cast<int>(lv)));
            }
    // alphabets over 8: the gather caps, as before (a protein float Glocal pair of a short B
    // and many rows is not shared by the row rule)
    CHECK(no<float>(3000, 300, true, G, SimdLevel::Avx2, 20));
    CHECK(no<float>(3000, 100, true, L, SimdLevel::Avx2, 20));
}
#endif
