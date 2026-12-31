#define CATCH_CONFIG_MAIN
#include "catch.hpp"

// The float route (simd_levels.cpp, float_int_score) sends float32 / double score-only
// problems with integral parameters to the INTEGER kernels.  Most fixtures here have
// integral parameters, so with it on the floating score kernels would go untested: the
// suite runs with it off unless the environment says otherwise (the cpp_tests_float_route_*
// ctest entries set NWGRAD_FLOAT_INT=1 and run the [score] cases through the route).
#include <cstdlib>
namespace {
const int nw_float_route_default_off = [] {
#if defined(_WIN32)
    if (!std::getenv("NWGRAD_FLOAT_INT")) _putenv_s("NWGRAD_FLOAT_INT", "0");
#else
    setenv("NWGRAD_FLOAT_INT", "0", 0);
#endif
    return 0;
}();
// Few groups for the threads (BatchEngine::few_groups_): a small batch at several threads
// runs its pairs' own fills.  The fixtures here are small and many run several threads,
// so with the rule on the shared kernels would go untested and nothing would fail: off
// unless the environment says otherwise (the Python suite is covered by its
// inter_min_fill override; tests/Python/test_few_groups.py tests the rule).
const int nw_few_groups_default_off = [] {
#if defined(_WIN32)
    if (!std::getenv("NWGRAD_FEW_GROUPS")) _putenv_s("NWGRAD_FEW_GROUPS", "0");
#else
    setenv("NWGRAD_FEW_GROUPS", "0", 0);
#endif
    return 0;
}();
}   // namespace
