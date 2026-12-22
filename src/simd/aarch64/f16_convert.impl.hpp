// Split from the former src/util/fp16.hpp (one implementation per arch).
#pragma once
/// @file aarch64/f16_convert.impl.hpp
/// f16_convert: NEON implementation (FCVT); scalar fallback without NEON.
/// Included by simd/f16_convert.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/f16_convert.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>

#include "simd/features.hpp"

namespace sextant {

/// Cast `n` FP32 values at `src` to `dst` (FP16). `n` need not be a multiple
/// of the SIMD width; the tail is handled element-by-element.
inline void cast_fp32_to_fp16(const float* src, float16_t* dst, size_t n) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    // vcvt_f16_f32 converts a 4-lane FP32 vector to a 4-lane FP16 vector
    // (single instruction, FCVT).
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(src + i);
        vst1_f16(dst + i, vcvt_f16_f32(v));
    }
    for (; i < n; i++) {
        dst[i] = static_cast<float16_t>(src[i]);
    }
#else
// Scalar fallback — no SIMD FP16 cast available. This is a real perf
// regression (~8× slower than the SIMD paths). If you see this, add
// -mf16c (x86) or build for an arm64 target.
#warning "FP32→FP16 cast using scalar fallback; add -mf16c or target arm64"
    for (size_t i = 0; i < n; i++) {
        dst[i] = static_cast<float16_t>(src[i]);
    }
#endif
}

/// Cast `n` FP16 values at `src` to `dst` (FP32). SIMD paths mirror
/// cast_fp32_to_fp16 above (F16C VCVTPH2PS / NEON FCVT).
inline void cast_fp16_to_fp32(const float16_t* src, float* dst, size_t n) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vcvt_f32_f16(vld1_f16(src + i));
        vst1q_f32(dst + i, v);
    }
    for (; i < n; i++) {
        dst[i] = static_cast<float>(src[i]);
    }
#else
    for (size_t i = 0; i < n; i++) {
        dst[i] = static_cast<float>(src[i]);
    }
#endif
}

}  // namespace sextant
