// Split from the former src/util/fp16.hpp (one implementation per arch).
#pragma once
/// @file scalar/f16_convert.ref.hpp
/// f16_convert: scalar reference implementation (with a #warning: ~8x slower than the SIMD paths).
/// Included by simd/f16_convert.hpp — do not include directly.
#include "simd/features.hpp"

namespace sextant {

/// Cast `n` FP32 values at `src` to `dst` (FP16). `n` need not be a multiple
/// of the SIMD width; the tail is handled element-by-element.
inline void cast_fp32_to_fp16(const float* src, float16_t* dst, size_t n) {
// Scalar fallback — no SIMD FP16 cast available. This is a real perf
// regression (~8× slower than the SIMD paths). If you see this, add
// -mf16c (x86) or build for an arm64 target.
#warning "FP32→FP16 cast using scalar fallback; add -mf16c or target arm64"
    for (size_t i = 0; i < n; i++) {
        dst[i] = static_cast<float16_t>(src[i]);
    }
}

/// Cast `n` FP16 values at `src` to `dst` (FP32). SIMD paths mirror
/// cast_fp32_to_fp16 above (F16C VCVTPH2PS / NEON FCVT).
inline void cast_fp16_to_fp32(const float16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = static_cast<float>(src[i]);
    }
}

}  // namespace sextant
