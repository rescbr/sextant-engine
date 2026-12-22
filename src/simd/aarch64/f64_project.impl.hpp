// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file aarch64/f64_project.impl.hpp
/// f64_project: NEON 2-wide f64 FMLA implementation.
/// Included by simd/f64_project.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/lut_dot4.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
#include "simd/features.hpp"
#include <cstdint>

namespace sextant::simd {

/// PCA projection rows [first, last): Y[i*p + j] = sum_d (x[i][d] - mean[d]) * omegaT[j*dim + d],
/// accumulated in f64. Threaded by the caller (row writes are disjoint).
inline void project_rows_f64(const float* samples, uint64_t first, uint64_t last,
                             uint32_t dim, uint32_t p,
                             const double* mean, const double* omegaT, double* Y) {
    // 2-wide f64 FMLA over d. NOTE: this reorders the
    // accumulation (pairwise, then horizontal add), so the
    // projection is NOT bit-identical to the old scalar
    // form — but it is deterministic (fixed rounding order,
    // same every run); variance-explained matches at log
    // precision. Tail handled scalar.
    const uint32_t d2 = dim / 2 * 2;
    for (uint64_t i = first; i < last; ++i) {
        const float* xi = samples + i * dim;
        for (uint32_t j = 0; j < p; j++) {
            const double* wj = &omegaT[static_cast<size_t>(j) * dim];
            float64x2_t acc = vdupq_n_f64(0.0);
            for (uint32_t d = 0; d < d2; d += 2) {
                const float64x2_t x = vcvt_f64_f32(
                    vld1_f32(xi + d));
                const float64x2_t m = vld1q_f64(&mean[d]);
                acc = vfmaq_f64(acc, vsubq_f64(x, m),
                                vld1q_f64(wj + d));
            }
            double a = vaddvq_f64(acc);
            for (uint32_t d = d2; d < dim; d++)
                a += (static_cast<double>(xi[d]) - mean[d]) * wj[d];
            Y[i * p + j] = a;
        }
    }
}

}  // namespace sextant::simd
