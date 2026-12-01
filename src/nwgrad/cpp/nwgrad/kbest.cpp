// The k-best enumeration (kbest.hpp / kbest.inl), compiled for the extension in a unit of
// its own, linked LAST (tools/gen_text_ld.py): only the bindings call it, and every engine
// function it instantiates too is taken from the engine units (the first copy wins), so
// their code and layout are what they would be without it (AGENTS.md, "Code placement").
#define NWGRAD_KBEST_UNIT 1
#include "kbest.hpp"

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
