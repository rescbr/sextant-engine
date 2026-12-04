/// @file local_scalar_bind.cpp
/// LocalScalarCoder per-(query,leaf) prep kernel (was a scalar loop in
/// bind_leaf; profiled at ~10% of the local_scalar search gap). AVX-512 /
/// NEON paths over padded buffers with a scalar fallback. See
/// local_scalar_bind.hpp for the contract.

#include "local_scalar_bind.hpp"

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) \
    && defined(__AVX512BW__)
#define LSC_HAS_AVX512 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#define LSC_HAS_NEON 1
#include <arm_neon.h>
#endif

#include <cmath>

namespace sextant::tree {

void lsc_bind_leaf_compute(LscBindIO& io) {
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
#elif defined(LSC_HAS_NEON)
    {
        const float32x4_t neg2 = vdupq_n_f32(-2.f);
        const float32x4_t emin = vdupq_n_f32(1e-12f);
        float32x4_t au0 = emin, au1 = emin, au2 = emin, au3 = emin;
        float32x4_t acc_u = vdupq_n_f32(0), acc_c0 = vdupq_n_f32(0);
        for (uint32_t d = 0; d < io.padded; d += 16) {
            const float32x4_t l0 = vld1q_f32(io.lo_f + d);
            const float32x4_t l1 = vld1q_f32(io.lo_f + d + 4);
            const float32x4_t l2 = vld1q_f32(io.lo_f + d + 8);
            const float32x4_t l3 = vld1q_f32(io.lo_f + d + 12);
            const float32x4_t s0 = vld1q_f32(io.st_f + d);
            const float32x4_t s1 = vld1q_f32(io.st_f + d + 4);
            const float32x4_t s2 = vld1q_f32(io.st_f + d + 8);
            const float32x4_t s3 = vld1q_f32(io.st_f + d + 12);
            const float32x4_t q0 = vld1q_f32(io.q + d);
            const float32x4_t q1 = vld1q_f32(io.q + d + 4);
            const float32x4_t q2 = vld1q_f32(io.q + d + 8);
            const float32x4_t q3 = vld1q_f32(io.q + d + 12);
            const float32x4_t a0 = vmulq_f32(q0, s0);
            const float32x4_t a1 = vmulq_f32(q1, s1);
            const float32x4_t a2 = vmulq_f32(q2, s2);
            const float32x4_t a3 = vmulq_f32(q3, s3);
            vst1q_f32(io.a_uni + d, a0);
            vst1q_f32(io.a_uni + d + 4, a1);
            vst1q_f32(io.a_uni + d + 8, a2);
            vst1q_f32(io.a_uni + d + 12, a3);
            const float32x4_t u0 = vsubq_f32(q0, l0);
            const float32x4_t u1 = vsubq_f32(q1, l1);
            const float32x4_t u2 = vsubq_f32(q2, l2);
            const float32x4_t u3 = vsubq_f32(q3, l3);
            vst1q_f32(io.rr_b + d, vmulq_f32(vmulq_f32(neg2, u0), s0));
            vst1q_f32(io.rr_b + d + 4, vmulq_f32(vmulq_f32(neg2, u1), s1));
            vst1q_f32(io.rr_b + d + 8, vmulq_f32(vmulq_f32(neg2, u2), s2));
            vst1q_f32(io.rr_b + d + 12, vmulq_f32(vmulq_f32(neg2, u3), s3));
            vst1q_f32(io.rr_c + d, vmulq_f32(s0, s0));
            vst1q_f32(io.rr_c + d + 4, vmulq_f32(s1, s1));
            vst1q_f32(io.rr_c + d + 8, vmulq_f32(s2, s2));
            vst1q_f32(io.rr_c + d + 12, vmulq_f32(s3, s3));
            acc_u = vfmaq_f32(acc_u, u0, u0);
            acc_u = vfmaq_f32(acc_u, u1, u1);
            acc_u = vfmaq_f32(acc_u, u2, u2);
            acc_u = vfmaq_f32(acc_u, u3, u3);
            acc_c0 = vfmaq_f32(acc_c0, q0, l0);
            acc_c0 = vfmaq_f32(acc_c0, q1, l1);
            acc_c0 = vfmaq_f32(acc_c0, q2, l2);
            acc_c0 = vfmaq_f32(acc_c0, q3, l3);
            au0 = vmaxq_f32(au0, vabsq_f32(a0));
            au1 = vmaxq_f32(au1, vabsq_f32(a1));
            au2 = vmaxq_f32(au2, vabsq_f32(a2));
            au3 = vmaxq_f32(au3, vabsq_f32(a3));
        }
        io.rr_a = vaddvq_f32(acc_u);
        io.c0 = vaddvq_f32(acc_c0);
        const float32x4_t mx =
            vmaxq_f32(vmaxq_f32(au0, au1), vmaxq_f32(au2, au3));
        const float amax = vmaxvq_f32(mx);
        const float i8_scale = 127.0f / amax;
        io.i8_inv = 1.0f / i8_scale;
        if (io.i8_mode) {
            const float32x4_t scale = vdupq_n_f32(i8_scale);
            const float32x4_t half = vdupq_n_f32(0.5f);
            const float32x4_t hi127 = vdupq_n_f32(127.f);
            const float32x4_t lo127 = vdupq_n_f32(-127.f);
            const float32x4_t c127 = vdupq_n_f32(127.f);
            const uint32x4_t sgn = vdupq_n_u32(0x80000000);
            for (uint32_t d = 0; d < io.padded; d += 16) {
                const float32x4_t qv0 =
                    vmulq_f32(vld1q_f32(io.a_uni + d), scale);
                const float32x4_t qv1 =
                    vmulq_f32(vld1q_f32(io.a_uni + d + 4), scale);
                const float32x4_t qv2 =
                    vmulq_f32(vld1q_f32(io.a_uni + d + 8), scale);
                const float32x4_t qv3 =
                    vmulq_f32(vld1q_f32(io.a_uni + d + 12), scale);
                const float32x4_t h0 = vorrq_f32(
                    half, vandq_u32(vreinterpretq_u32_f32(qv0), sgn));
                const float32x4_t h1 = vorrq_f32(
                    half, vandq_u32(vreinterpretq_u32_f32(qv1), sgn));
                const float32x4_t h2 = vorrq_f32(
                    half, vandq_u32(vreinterpretq_u32_f32(qv2), sgn));
                const float32x4_t h3 = vorrq_f32(
                    half, vandq_u32(vreinterpretq_u32_f32(qv3), sgn));
                // hi = clamp(q ± 0.5), truncated (FCVTZS) — the NEON min/max
                // clamp matches the scalar ternaries exactly.
                const float32x4_t f0 = vminq_f32(
                    vmaxq_f32(vaddq_f32(qv0, h0), lo127), hi127);
                const float32x4_t f1 = vminq_f32(
                    vmaxq_f32(vaddq_f32(qv1, h1), lo127), hi127);
                const float32x4_t f2 = vminq_f32(
                    vmaxq_f32(vaddq_f32(qv2, h2), lo127), hi127);
                const float32x4_t f3 = vminq_f32(
                    vmaxq_f32(vaddq_f32(qv3, h3), lo127), hi127);
                const int16x8_t hi16a = vcombine_s16(
                    vmovn_s32(vcvtq_s32_f32(f0)),
                    vmovn_s32(vcvtq_s32_f32(f1)));
                const int16x8_t hi16b = vcombine_s16(
                    vmovn_s32(vcvtq_s32_f32(f2)),
                    vmovn_s32(vcvtq_s32_f32(f3)));
                vst1q_s8(io.a8 + d,
                         vcombine_s8(vmovn_s16(hi16a), vmovn_s16(hi16b)));
                if (io.i8_mode >= 2) {
                    // lo = trunc((q − hi)·127 ± 0.5); r = q − (float)hi.
                    const float32x4_t r0 = vsubq_f32(
                        qv0, vcvtq_f32_s32(vcvtq_s32_f32(f0)));
                    const float32x4_t r1 = vsubq_f32(
                        qv1, vcvtq_f32_s32(vcvtq_s32_f32(f1)));
                    const float32x4_t r2 = vsubq_f32(
                        qv2, vcvtq_f32_s32(vcvtq_s32_f32(f2)));
                    const float32x4_t r3 = vsubq_f32(
                        qv3, vcvtq_f32_s32(vcvtq_s32_f32(f3)));
                    const float32x4_t g0 = vaddq_f32(
                        vmulq_f32(r0, c127),
                        vorrq_f32(half, vandq_u32(
                            vreinterpretq_u32_f32(r0), sgn)));
                    const float32x4_t g1 = vaddq_f32(
                        vmulq_f32(r1, c127),
                        vorrq_f32(half, vandq_u32(
                            vreinterpretq_u32_f32(r1), sgn)));
                    const float32x4_t g2 = vaddq_f32(
                        vmulq_f32(r2, c127),
                        vorrq_f32(half, vandq_u32(
                            vreinterpretq_u32_f32(r2), sgn)));
                    const float32x4_t g3 = vaddq_f32(
                        vmulq_f32(r3, c127),
                        vorrq_f32(half, vandq_u32(
                            vreinterpretq_u32_f32(r3), sgn)));
                    const int16x8_t lo16a = vcombine_s16(
                        vmovn_s32(vcvtq_s32_f32(g0)),
                        vmovn_s32(vcvtq_s32_f32(g1)));
                    const int16x8_t lo16b = vcombine_s16(
                        vmovn_s32(vcvtq_s32_f32(g2)),
                        vmovn_s32(vcvtq_s32_f32(g3)));
                    vst1q_s8(io.a8_lo + d,
                             vcombine_s8(vmovn_s16(lo16a),
                                         vmovn_s16(lo16b)));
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
