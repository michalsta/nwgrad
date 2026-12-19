// The standard and system headers the old library (tests/oldwalk/oldwalk.cmake) includes,
// at global scope: each old unit is #include'd inside namespace oldnw, where its own
// #include of these must find them already included (their guards make it a no-op)
// rather than declare std inside oldnw.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <experimental/simd>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__linux__)
#  include <sys/mman.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#endif
