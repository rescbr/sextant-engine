// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file scalar/f64_project.ref.hpp
/// f64_project: scalar reference implementation (x86 uses this today).
/// Included by simd/f64_project.hpp — do not include directly.
#include "simd/features.hpp"
#include <cstdint>

namespace sextant::simd {

/// PCA projection rows [first, last): Y[i*p + j] = sum_d (x[i][d] - mean[d]) * omegaT[j*dim + d],
/// accumulated in f64. Threaded by the caller (row writes are disjoint).
inline void project_rows_f64(const float* samples, uint64_t first, uint64_t last,
                             uint32_t dim, uint32_t p,
                             const double* mean, const double* omegaT, double* Y) {
    for (uint64_t i = first; i < last; ++i) {
        const float* xi = samples + i * dim;
        for (uint32_t j = 0; j < p; j++) {
            const double* wj = &omegaT[static_cast<size_t>(j) * dim];
            double acc = 0.0;
            for (uint32_t d = 0; d < dim; d++)
                acc += (static_cast<double>(xi[d]) - mean[d]) * wj[d];
            Y[i * p + j] = acc;
        }
    }
}

}  // namespace sextant::simd
