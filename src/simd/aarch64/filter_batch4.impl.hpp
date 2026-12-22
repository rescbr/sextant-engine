// Split from the former src/tree/filter_scan.hpp (one implementation per arch).
#pragma once
/// @file aarch64/filter_batch4.impl.hpp
/// filter_batch4: NEON implementation.
/// Included by simd/filter_batch4.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/filter_batch4.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>

#include "simd/features.hpp"

namespace sextant::simd {

/// Compare 4 consecutive int32 values (`vals`) against (pv, pv2) and return
/// a 4-bit mask (bit j set = candidate j passes). `op_code`: 0 Eq, 1 Lt,
/// 2 Le, 3 Gt, 4 Ge, 5 Between. Returns false when the host kernel does not
/// implement the op (NotEq / In / NotIn, or no kernel for this arch): the
/// caller then evaluates its own scalar fallback.
inline bool cmp_mask_batch4_i32(const int32_t* vals, uint32_t op_code,
                                int32_t pv, int32_t pv2, uint32_t& mask) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    const int32x4_t v = vld1q_s32(vals);
    // NEON comparisons return uint32x4_t lane masks directly — no
    // reinterpret needed (gcc rejects the s32 reinterpret clang accepted).
    uint32x4_t cmp;
    switch (op_code) {
        case 0:
            cmp = vceqq_s32(v, vdupq_n_s32(pv)); break;
        case 1:
            cmp = vcltq_s32(v, vdupq_n_s32(pv)); break;
        case 2:
            cmp = vcleq_s32(v, vdupq_n_s32(pv)); break;
        case 3:
            cmp = vcgtq_s32(v, vdupq_n_s32(pv)); break;
        case 4:
            cmp = vcgeq_s32(v, vdupq_n_s32(pv)); break;
        case 5: {
            const uint32x4_t ge_lo = vcgeq_s32(v, vdupq_n_s32(pv));
            const uint32x4_t le_hi = vcleq_s32(v, vdupq_n_s32(pv2));
            cmp = vandq_u32(ge_lo, le_hi);
            break;
        }
        default:
            // NotEq / In / NotIn: the caller evaluates its scalar fallback.
            return false;
    }
    // Extract 4-bit mask: each lane is 0xFFFFFFFF (pass) or 0 (fail).
    // Take the MSB of each lane → narrow to 4 bits.
    uint32_t words[4];
    vst1q_u32(words, cmp);
    mask = 0;
    for (uint32_t j = 0; j < 4; ++j)
        if (words[j]) mask |= (1u << j);
    return true;
#else
    (void)vals; (void)op_code; (void)pv; (void)pv2; (void)mask;
    return false;
#endif
}

}  // namespace sextant::simd
