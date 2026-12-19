// The avx2 level's adaptive-band kernels, in their own TU (see level_common.inc,
// NWGRAD_LEVEL_BAND_TU).
#define NWGRAD_LEVEL_BAND_TU 1
#define NWGRAD_LVL_NAME lvl_avx2_band
#define NWGRAD_LVL_ENUM SimdLevel::Avx2
#include "level_common.inc"
