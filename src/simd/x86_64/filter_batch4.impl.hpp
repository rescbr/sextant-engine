// Split from the former src/tree/filter_scan.hpp (one implementation per arch).
#pragma once
/// @file x86_64/filter_batch4.impl.hpp
/// filter_batch4: no x86-specific path today: defers to the caller's scalar
/// loop (see AGENTS.md "SIMD placement" for the microbench-before-adding rule).
/// Included by simd/filter_batch4.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/filter_batch4.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>

#include "simd/features.hpp"

namespace sextant::simd {

/// Compare 4 consecutive int32 values (`vals`) against (pv, pv2) and return
/// a 4-bit mask (bit j set = candidate j passes). `op_code`: 0 Eq, 1 Lt,
/// 2 Le, 3 Gt, 4 Ge, 5 Between. Returns false when the host kernel does not
/// implement the op: the caller then evaluates its own scalar fallback.
inline bool cmp_mask_batch4_i32(const int32_t* vals, uint32_t op_code,
                                int32_t pv, int32_t pv2, uint32_t& mask) {
    (void)vals; (void)op_code; (void)pv; (void)pv2; (void)mask;
    return false;
}

}  // namespace sextant::simd
