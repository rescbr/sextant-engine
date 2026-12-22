// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file aarch64/lut_dot4.impl.hpp
/// lut_dot4: NEON implementation, plus a dormant SVE2 gather path.
/// Included by simd/lut_dot4.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/lut_dot4.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
// SVE2 detection is disabled: arm_sve.h has compatibility issues on some
// clang 18 / Linux distros. SEXTANT_HAS_SVE is therefore never defined today
// and the SVE branch below is dormant; NEON is always available on aarch64.
// Re-enable by defining SEXTANT_HAS_SVE in simd/features.hpp.
#if defined(SEXTANT_HAS_SVE)
#include <arm_sve.h>
#endif
#include "simd/features.hpp"

namespace sextant::simd {

/// Gather-limited LUT row-dot for 4 candidates at once: 4 independent load
/// streams keep both load ports busy (the add is free). `row_at(s)` is the
/// per-segment LUT row (caller decides which table / anchor offset);
/// `read_code(code, s)` extracts the candidate's centroid id.
template <class ReadCode, class RowAt>
inline void lut_dot4(uint32_t m, const uint8_t* const code[4],
                     ReadCode read_code, RowAt row_at, float out[4]) {
#if defined(SEXTANT_HAS_SVE)
    // SVE2 gather-load path — only on SVE2 hardware (Neoverse V2 / GCP Axion).
    // Apple M4 has NEON but NOT SVE, so this branch is never selected on M4.
    // We process exactly 4 candidates; predicate activates the first 4 lanes.
    const svbool_t pg4 = svwhilelt_b32_u32(0u, 4u);
    svfloat32_t vacc = svdup_f32(0.0f);
    for (uint32_t s = 0; s < m; s++) {
        const float* row = row_at(s);
        // Code byte per candidate at segment s → element index into `row`.
        uint32_t idx[4] = {
            read_code(code[0], s),
            read_code(code[1], s),
            read_code(code[2], s),
            read_code(code[3], s)
        };
        svuint32_t sidx = svld1_u32(pg4, idx);
        // Gather-load 4 floats from row[idx[0..3]] (indices are element offsets).
        svfloat32_t vals = svld1_gather_u32index_f32(pg4, row, sidx);
        // _z: zero inactive lanes before adding → safe with any vector length.
        vacc = svadd_f32_z(pg4, vacc, vals);
    }
    svst1_f32(pg4, out, vacc);
#elif defined(SEXTANT_HAS_NEON)
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (uint32_t s = 0; s < m; s++) {
        const float* row = row_at(s);
        float vals[4] = {
            row[read_code(code[0], s)],
            row[read_code(code[1], s)],
            row[read_code(code[2], s)],
            row[read_code(code[3], s)]
        };
        vacc = vaddq_f32(vacc, vld1q_f32(vals));
    }
    out[0] = vgetq_lane_f32(vacc, 0);
    out[1] = vgetq_lane_f32(vacc, 1);
    out[2] = vgetq_lane_f32(vacc, 2);
    out[3] = vgetq_lane_f32(vacc, 3);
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
