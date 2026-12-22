// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file x86_64/u32_min.impl.hpp
/// u32_min: no x86-specific path today: scalar bodies.
/// Included by simd/u32_min.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/u32_min.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>
#include "simd/features.hpp"

namespace sextant::tree::coders {

/// Overwrite lanes whose valid_mask bit is 0 with the 0xFFFFFFFF sentinel.
inline void u32_mask_sentinel32(uint32_t* v, uint32_t valid_mask) {
    for (uint32_t j = 0; j < 32; ++j)
        if (!((valid_mask >> j) & 1u)) v[j] = 0xFFFFFFFFu;
}

inline uint32_t u32_min32(const uint32_t* v) {
    uint32_t m = 0xFFFFFFFFu;
    for (uint32_t j = 0; j < 32; ++j) m = std::min(m, v[j]);
    return m;
}

inline uint32_t u32_min16(const uint32_t* v) {
    uint32_t m = 0xFFFFFFFFu;
    for (uint32_t j = 0; j < 16; ++j) m = std::min(m, v[j]);
    return m;
}
}  // namespace sextant::tree::coders
