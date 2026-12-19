// The sse4 level's adaptive-band kernels, in their own TU (see level_common.inc,
// NWGRAD_LEVEL_BAND_TU).
#define NWGRAD_LEVEL_BAND_TU 1
#define NWGRAD_LVL_NAME lvl_sse4_band
#define NWGRAD_LVL_ENUM SimdLevel::Sse4
#include "level_common.inc"
