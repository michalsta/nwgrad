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
}   // namespace
