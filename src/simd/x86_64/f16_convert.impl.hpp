// Split from the former src/util/fp16.hpp (one implementation per arch).
#pragma once
/// @file x86_64/f16_convert.impl.hpp
/// f16_convert: x86-64 F16C implementation (VCVTPS2PH / VCVTPH2PS); scalar fallback (with a #warning) without F16C.
/// Included by simd/f16_convert.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/f16_convert.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>

#include "simd/features.hpp"

namespace sextant {

/// Cast `n` FP32 values at `src` to `dst` (FP16). `n` need not be a multiple
/// of the SIMD width; the tail is handled element-by-element.
inline void cast_fp32_to_fp16(const float* src, float16_t* dst, size_t n) {
#if defined(__F16C__)
    // _mm256_cvtps_ph converts 8 FP32 → 8 FP16 in one instruction (VCVTPS2PH).
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    if (i + 4 <= n) {
        __m128 v = _mm_loadu_ps(src + i);
        __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), h);
        i += 4;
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
#if defined(__F16C__)
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + i));
        __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
    if (i + 4 <= n) {
        __m128i h = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(src + i));
        __m128 v = _mm_cvtph_ps(h);
        _mm_storeu_ps(dst + i, v);
        i += 4;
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
