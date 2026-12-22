// Split from the former src/tree/coders/local_scalar_bind.cpp (one implementation per arch).
#pragma once
/// @file scalar/scalar_bind.ref.hpp
/// scalar_bind: scalar reference implementation (fallback and test oracle).
/// Included by simd/scalar_bind.hpp — do not include directly.
#include "simd/features.hpp"
#include <cmath>

namespace sextant::tree {

inline void lsc_bind_leaf_compute(LscBindIO& io) {
    io.rr_a = 0.f;
    float amax = 1e-12f;
    for (uint32_t d = 0; d < io.dim; ++d) {
        const float u = io.q[d] - io.lo_f[d];
        io.a_uni[d] = io.q[d] * io.st_f[d];
        io.rr_a += u * u;
        io.c0 += io.q[d] * io.lo_f[d];
        io.rr_b[d] = -2.f * u * io.st_f[d];
        io.rr_c[d] = io.st_f[d] * io.st_f[d];
        amax = std::max(amax, std::fabs(io.a_uni[d]));
    }
    const float i8_scale = 127.0f / amax;
    io.i8_inv = 1.0f / i8_scale;
    if (io.i8_mode) {
        for (uint32_t d = 0; d < io.dim; ++d) {
            float qv = io.a_uni[d] * i8_scale;
            const int8_t hi = static_cast<int8_t>(qv >= 0.f
                ? (qv + 0.5f >= 127.f ? 127.f : qv + 0.5f)
                : (qv - 0.5f <= -127.f ? -127.f : qv - 0.5f));
            io.a8[d] = hi;
            if (io.i8_mode >= 2) {
                const float r = qv - static_cast<float>(hi);
                io.a8_lo[d] = static_cast<int8_t>(r >= 0.f
                    ? r * 127.f + 0.5f : r * 127.f - 0.5f);
            }
        }
    }
}
}  // namespace sextant::tree
