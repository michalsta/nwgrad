// The avx512 level's adaptive-band kernels, in their own TU (see level_common.inc,
// NWGRAD_LEVEL_BAND_TU).
#define NWGRAD_LEVEL_BAND_TU 1
#define NWGRAD_LVL_NAME lvl_avx512_band
#define NWGRAD_LVL_ENUM SimdLevel::Avx512
#include "level_common.inc"
