// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file x86_64/lut_dot4.impl.hpp
/// lut_dot4: AVX2 implementation (4 scalar gathers per segment); scalar fallback without AVX2.
/// Included by simd/lut_dot4.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/lut_dot4.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>
#include "simd/features.hpp"

namespace sextant::simd {

/// Gather-limited LUT row-dot for 4 candidates at once: 4 independent load
/// streams keep both load ports busy (the add is free). `row_at(s)` is the
/// per-segment LUT row (caller decides which table / anchor offset);
/// `read_code(code, s)` extracts the candidate's centroid id.
template <class ReadCode, class RowAt>
inline void lut_dot4(uint32_t m, const uint8_t* const code[4],
                     ReadCode read_code, RowAt row_at, float out[4]) {
#if defined(SEXTANT_HAS_AVX2)
    __m256 vacc = _mm256_setzero_ps();
    for (uint32_t s = 0; s < m; s++) {
        const float* row = row_at(s);
        // Load 4 values into low lanes of a 256-bit vector.
        __m128 v128 = _mm_set_ps(
            row[read_code(code[3], s)],
            row[read_code(code[2], s)],
            row[read_code(code[1], s)],
            row[read_code(code[0], s)]);
        vacc = _mm256_add_ps(vacc, _mm256_castps128_ps256(v128));
    }
    // Extract 4 floats from the low 128 bits.
    __m128 lo = _mm256_castps256_ps128(vacc);
    _mm_storeu_ps(out, lo);
#else
    // Scalar reference implementation.
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (uint32_t s = 0; s < m; s++) {
        const float* row = row_at(s);
        d0 += row[read_code(code[0], s)];
        d1 += row[read_code(code[1], s)];
        d2 += row[read_code(code[2], s)];
        d3 += row[read_code(code[3], s)];
    }
    out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
#endif
}

}  // namespace sextant::simd
