// Split from the former src/simd_kernels.hpp (one implementation per arch).
#pragma once
/// @file aarch64/scalar_u4.impl.hpp
/// scalar_u4: AArch64 (NEON, optional SVE) implementations.
/// Included by simd/scalar_u4.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/scalar_u4.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
#include "simd/features.hpp"

namespace sextant {
namespace simd {

// ---------------------------------------------------------------------------
// Scalar Lloyd-Max decode-dot kernels
// ---------------------------------------------------------------------------
// Compute dot(query, decode(code)) where code is packed 4-bit nibbles
// (2 per byte, dim/2 bytes total) and decode maps each nibble to a float
// level via a per-dim lookup table (levels[d*K + nibble]).
//
// Three tiers:
// 1. SVE2: float gather via svld1_gather_u32index_f32. c4a (Neoverse-V2).
//    Precision: ~82% recall (float). Hardware-prefetched gather.
// 2. SME: float matrix multiply via fmopa. Apple M4 only.
//    Precision: ~82% recall (float).
//
// All tiers produce a float dot product. For IP metric, higher = closer.
// For L2sq, the caller wraps with the norm decomposition.

/// Float decode-dot (NEON, no I8MM). Returns float dot.
/// Uses vtbl to decode nibbles, widens to float, FMA with query.
/// Float decode-dot (NEON, no I8MM). Returns float dot.
/// Uses vtbl to decode nibbles, widens to float, FMA with query.
inline float scalar_dot_u4_float(const float* query,
                                  const float* levels,
                                  const uint8_t* code,
                                  uint32_t dim, uint32_t K) {
#if defined(SEXTANT_HAS_NEON)
    // Process 4 dims at a time. Each dim's 16 float levels = 64 bytes = 4 NEON regs.
    // Too many registers for 4 dims simultaneously. Process 1 dim at a time
    // but use NEON for the final multiply-accumulate.
    //
    // For each dim d:
    //   1. Extract nibble from code
    //   2. Load 16 float levels for this dim into 4 NEON regs (or use scalar load)
    //   3. Select the level via vtbl on bytes, or scalar load
    //   4. FMA: acc += query[d] * level
    //
    // The level table load (64 bytes per dim) is sequential through levels[]
    // → cache-friendly after first access. The scalar level lookup (levels[d*K+nibble])
    // is an L1 hit (the 64-byte row fits one cache line).
    //
    // NEON optimization: accumulate into a float32x4_t, processing 4 dims
    // with 4 scalar lookups + 4 vfm_lane operations.
    float32x4_t acc = vdupq_n_f32(0.0f);

    // Process 4 dims at a time; round down to a multiple of 4 to avoid
    // overreading `query` (dim floats) and `code` (dim/2 bytes). Tail
    // dims (dim%4 != 0) are handled scalar below.
    const uint32_t d4 = (dim / 4) * 4;
    for (uint32_t d = 0; d < d4; d += 4) {
        // Extract 4 nibbles (safe: d+4 <= d4 <= dim)
        uint8_t b0 = code[d / 2];      // dims d, d+1
        uint8_t b1 = code[d / 2 + 1];  // dims d+2, d+3
        float v0 = levels[d * K + (b0 & 0x0F)];
        float v1 = levels[(d+1) * K + ((b0 >> 4) & 0x0F)];
        float v2 = levels[(d+2) * K + (b1 & 0x0F)];
        float v3 = levels[(d+3) * K + ((b1 >> 4) & 0x0F)];

        float32x4_t q = vld1q_f32(query + d);
        float decoded[4] = {v0, v1, v2, v3};
        float32x4_t dv = vld1q_f32(decoded);
        acc = vfmaq_f32(acc, q, dv);
    }
    float s = vaddvq_f32(acc);
    // Tail dims (dim%4 != 0): scalar, no overread.
    for (uint32_t d = d4; d < dim; ++d) {
        uint8_t byte = code[d / 2];
        uint8_t nib = (d % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        s += query[d] * levels[d * K + nib];
    }
    return s;
#else
    float acc = 0.0f;
    for (uint32_t d = 0; d < dim; d += 2) {
        uint8_t byte = code[d / 2];
        acc += query[d] * levels[d * K + (byte & 0x0F)];
        if (d + 1 < dim)
            acc += query[d + 1] * levels[(d+1) * K + ((byte >> 4) & 0x0F)];
    }
    return acc;
#endif
}

// ---------------------------------------------------------------------------
// Batched decode-dot for scalar_lloydmax main scan.
// ---------------------------------------------------------------------------
// dot(query, decode(code[i])) for i in [0, count). `codes` is row-major:
// vector i at codes + i*code_size bytes. `code` is packed 4-bit nibbles
// (2 dims/byte). `out` must hold `count` floats.
//
// SVE2 path: per-vector gather-FMA (svld1_gather_u32index_f32), fast on
// Neoverse-V2. NEON path: per-vector scalar_dot_u4_float — guarantees
// bit-identical dots to the original hand-unrolled scan (same d4-loop +
// tail structure), so the heap contents are byte-identical on M4.

/// NEON batch decode-dot: out[i] = dot(query, decode(codes + i*code_size)).
///
/// Processes 4 vectors concurrently, sharing the per-tile query load across
/// them (4 independent float32x4_t accumulators). Each vector's accumulation
/// order is identical to scalar_dot_u4_float (lane-wise NEON FMA across the
/// d4 tiles, then vaddvq, then scalar tail), so the output is bit-identical to
/// a per-vector scalar_dot_u4_float loop — and to the original hand-unrolled
/// scan on M4. The only shared work is reloading query[d..d+3] once per tile
/// instead of once per vector, which recovers the query-load amortization.
inline void scalar_dot_u4_float_batch(const float* query,
                                       const float* levels,
                                       const uint8_t* codes, uint32_t count,
                                       uint32_t dim, uint32_t K,
                                       uint32_t code_size, float* out) {
#if defined(SEXTANT_HAS_NEON)
    const uint32_t d4 = (dim / 4) * 4;
    uint32_t i = 0;
    // Full batches of 4 vectors: 4 independent accumulators, shared query load.
    for (; i + 3 < count; i += 4) {
        const uint8_t* cp[4] = {
            codes + static_cast<uint64_t>(i)     * code_size,
            codes + static_cast<uint64_t>(i + 1) * code_size,
            codes + static_cast<uint64_t>(i + 2) * code_size,
            codes + static_cast<uint64_t>(i + 3) * code_size,
        };
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (uint32_t d = 0; d < d4; d += 4) {
            const float32x4_t q = vld1q_f32(query + d);
            auto tile = [&](const uint8_t* code, float32x4_t& acc) {
                const uint8_t b0 = code[d / 2];
                const uint8_t b1 = code[d / 2 + 1];
                float decoded[4] = {
                    levels[d * K + (b0 & 0x0F)],
                    levels[(d + 1) * K + ((b0 >> 4) & 0x0F)],
                    levels[(d + 2) * K + (b1 & 0x0F)],
                    levels[(d + 3) * K + ((b1 >> 4) & 0x0F)],
                };
                const float32x4_t dv = vld1q_f32(decoded);
                acc = vfmaq_f32(acc, q, dv);
            };
            tile(cp[0], a0);
            tile(cp[1], a1);
            tile(cp[2], a2);
            tile(cp[3], a3);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        // Tail dims (dim%4 != 0): scalar per vector, identical to
        // scalar_dot_u4_float.
        for (uint32_t d = d4; d < dim; ++d) {
            const float qd = query[d];
            auto tail = [&](const uint8_t* code, float& s) {
                const uint8_t byte = code[d / 2];
                const uint8_t nib = (d % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
                s += qd * levels[d * K + nib];
            };
            tail(cp[0], s0);
            tail(cp[1], s1);
            tail(cp[2], s2);
            tail(cp[3], s3);
        }
        out[i]     = s0;
        out[i + 1] = s1;
        out[i + 2] = s2;
        out[i + 3] = s3;
    }
    // Tail vectors (count not multiple of 4): per-vector scalar_dot_u4_float.
    for (; i < count; ++i) {
        const uint8_t* code = codes + static_cast<uint64_t>(i) * code_size;
        out[i] = scalar_dot_u4_float(query, levels, code, dim, K);
    }
#else
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* code = codes + static_cast<uint64_t>(i) * code_size;
        out[i] = scalar_dot_u4_float(query, levels, code, dim, K);
    }
#endif
}

}  // namespace simd
}  // namespace sextant
