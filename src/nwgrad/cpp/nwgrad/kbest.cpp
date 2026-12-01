// The k-best enumeration (kbest.hpp, kbest_core.inl, kbest.inl), compiled for the extension in a
// unit of its own, linked LAST (tools/gen_text_ld.py); only the bindings call it.
//
// Its Aligner is its OWN: aligner.hpp and the enumeration core are compiled inside an anonymous
// namespace, so every Aligner function this unit instantiates has internal linkage and lives in
// this unit's block.  Shared (COMDAT) copies were not enough: wherever gcc inlined differently
// here than in the engine units, this unit referenced an out-of-line engine function that main's
// link drops as unused, the linker kept the engine unit's copy (the first wins), and the engine
// code after it moved (aarch64: Aligner<Linear, Local, Full, int16_t>::int_bound_check_ in
// engine_i64, 306 functions moved mod 4096).  The headers below stay global and are included
// FIRST, so their include guards make the copies inside the namespace no-ops: the standard
// library, the params and alphabets (the interface's types, the interned alphabet registry), the
// DP buffer, the level dispatch table (the fills run the real leveled kernels) and the thread
// helpers.  Only what aligner.hpp itself defines (the enums, Aligner, its helpers, the baseline
// soft kernels, the row-wise simd fill) is private here.
#define NWGRAD_KBEST_UNIT 1

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "align_params.hpp"
#include "dp_buffer.hpp"
#include "parallel.hpp"
#include "simd_levels.hpp"
#include "kbest.hpp"   // the interface (NWGRAD_KBEST_EXTERN: declarations only)

namespace {
#include "aligner.hpp"
#include "kbest_core.inl"
}  // namespace

#include "kbest.inl"

template class KBestT<float>;
template class KBestT<double>;
template class KBestT<int16_t>;
template class KBestT<int32_t>;
template class KBestT<int64_t>;
template class KBestAlignmentT<float>;
template class KBestAlignmentT<double>;
template class KBestAlignmentT<int16_t>;
template class KBestAlignmentT<int32_t>;
template class KBestAlignmentT<int64_t>;
