// Split from the former src/simd_kernels.hpp (one implementation per arch).
#pragma once
/// @file x86_64/scalar_u4.impl.hpp
/// scalar_u4: x86-64 (AVX2 / AVX-512 / F16C) implementations.
/// Included by simd/scalar_u4.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/scalar_u4.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>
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
#if defined(__AVX512F__)
    // AVX-512 analog of the SVE2 gather kernel: scalar nibble decode into
    // an index buffer, then one 16-lane hardware gather (_mm512_i32gather_ps)
    // + FMA per tile. The gather is cache-serviced but avoids the per-dim
    // dependent scalar load of the reference loop.
    __m512 vacc = _mm512_setzero_ps();
    uint32_t idx_buf[16];
    uint32_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t dd = d + i;
            const uint8_t byte = code[dd >> 1];
            const uint32_t nib = (dd & 1u) ? (byte >> 4) : (byte & 0x0F);
            idx_buf[i] = dd * K + nib;
        }
        const __m512 idx = _mm512_loadu_si512(
            reinterpret_cast<const __m512i*>(idx_buf));
        const __m512 q = _mm512_loadu_ps(query + d);
        const __m512 lv = _mm512_i32gather_ps(idx, levels, 4);
        vacc = _mm512_fmadd_ps(q, lv, vacc);
    }
    float s = _mm512_reduce_add_ps(vacc);
    for (; d < dim; ++d) {
        const uint8_t byte = code[d >> 1];
        const uint8_t nib = (d & 1u) ? (byte >> 4) : (byte & 0x0F);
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
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* code = codes + static_cast<uint64_t>(i) * code_size;
        out[i] = scalar_dot_u4_float(query, levels, code, dim, K);
    }
}

}  // namespace simd
}  // namespace sextant
