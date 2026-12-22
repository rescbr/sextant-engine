// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file scalar/lut_dot4.ref.hpp
/// lut_dot4: scalar reference implementation.
/// Included by simd/lut_dot4.hpp — do not include directly.
#include "simd/features.hpp"

namespace sextant::simd {

/// Gather-limited LUT row-dot for 4 candidates at once: 4 independent load
/// streams keep both load ports busy (the add is free). `row_at(s)` is the
/// per-segment LUT row (caller decides which table / anchor offset);
/// `read_code(code, s)` extracts the candidate's centroid id.
template <class ReadCode, class RowAt>
inline void lut_dot4(uint32_t m, const uint8_t* const code[4],
                     ReadCode read_code, RowAt row_at, float out[4]) {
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
}

}  // namespace sextant::simd
