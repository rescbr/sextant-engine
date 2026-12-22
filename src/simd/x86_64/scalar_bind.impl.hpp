// Split from the former src/tree/coders/local_scalar_bind.cpp (one implementation per arch).
#pragma once
/// @file x86_64/scalar_bind.impl.hpp
/// scalar_bind: AVX-512 (VNNI/VL/BW) implementation; scalar fallback when the ISA subset is missing.
/// Included by simd/scalar_bind.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/scalar_bind.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>

#include "simd/features.hpp"
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) \
    && defined(__AVX512BW__)
#define LSC_HAS_AVX512 1
#endif

#include <cmath>

namespace sextant::tree {

inline void lsc_bind_leaf_compute(LscBindIO& io) {
#if defined(LSC_HAS_AVX512)
    // One pass over the padded ruler: a_uni, the quadratic rerank tables
    // and all three reductions (Σu², Σq·lo, max|a_uni|). Padded lanes
    // contribute exact zeros (q/lo/st are zero-tailed), so no tail path.
    {
        const __m512 neg2 = _mm512_set1_ps(-2.f);
        const __m512 sgnbit = _mm512_set1_ps(-0.f);
        __m512 acc_u = _mm512_setzero_ps();
        __m512 acc_c0 = _mm512_setzero_ps();
        __m512 acc_am = _mm512_set1_ps(1e-12f);
        for (uint32_t d = 0; d < io.padded; d += 16) {
            const __m512 l = _mm512_loadu_ps(io.lo_f + d);
            const __m512 st = _mm512_loadu_ps(io.st_f + d);
            const __m512 qv = _mm512_loadu_ps(io.q + d);
            const __m512 au = _mm512_mul_ps(qv, st);
            const __m512 u = _mm512_sub_ps(qv, l);
            _mm512_storeu_ps(io.a_uni + d, au);
            _mm512_storeu_ps(io.rr_b + d,
                             _mm512_mul_ps(_mm512_mul_ps(neg2, u), st));
            _mm512_storeu_ps(io.rr_c + d, _mm512_mul_ps(st, st));
            acc_u = _mm512_fmadd_ps(u, u, acc_u);
            acc_c0 = _mm512_fmadd_ps(qv, l, acc_c0);
            acc_am = _mm512_max_ps(acc_am, _mm512_andnot_ps(sgnbit, au));
        }
        io.rr_a = _mm512_reduce_add_ps(acc_u);
        io.c0 = _mm512_reduce_add_ps(acc_c0);
        const float amax = _mm512_reduce_max_ps(acc_am);
        const float i8_scale = 127.0f / amax;
        io.i8_inv = 1.0f / i8_scale;
        // Branchless int8 rounding: hi = clamp(q ± 0.5) truncated, lo =
        // trunc((q − hi)·127 ± 0.5) — same float ops as the scalar
        // fallback, clamped with min/max instead of branches. A padded 0
        // round-trips to 0, so the tail stays harmless.
        if (io.i8_mode) {
            const __m512 scale = _mm512_set1_ps(i8_scale);
            const __m512 half = _mm512_set1_ps(0.5f);
            const __m512 hi127 = _mm512_set1_ps(127.f);
            const __m512 lo127 = _mm512_set1_ps(-127.f);
            const __m512 c127 = _mm512_set1_ps(127.f);
            for (uint32_t d = 0; d < io.padded; d += 16) {
                const __m512 qv = _mm512_mul_ps(
                    _mm512_loadu_ps(io.a_uni + d), scale);
                const __m512 h05 = _mm512_or_ps(
                    half, _mm512_and_ps(qv, sgnbit));
                const __m512 hi = _mm512_min_ps(
                    _mm512_max_ps(_mm512_add_ps(qv, h05), lo127), hi127);
                const __m128i hi8 = _mm512_cvtsepi32_epi8(
                    _mm512_cvttps_epi32(hi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(io.a8 + d), hi8);
                if (io.i8_mode >= 2) {
                    const __m512 r = _mm512_sub_ps(
                        qv, _mm512_cvtepi32_ps(_mm512_cvttps_epi32(hi)));
                    const __m512 rl = _mm512_add_ps(
                        _mm512_mul_ps(r, c127),
                        _mm512_or_ps(half, _mm512_and_ps(r, sgnbit)));
                    _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(io.a8_lo + d),
                        _mm512_cvtsepi32_epi8(_mm512_cvttps_epi32(rl)));
                }
            }
        }
    }
#else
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
#endif
}
}  // namespace sextant::tree
