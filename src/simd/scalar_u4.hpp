#pragma once
/// @file scalar_u4.hpp
/// 4-bit scalar-quantizer decode-dot kernels (AVX-512 gather, NEON, SVE2 TU).
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/scalar_u4.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/scalar_u4.impl.hpp"
#else
#include "simd/scalar/scalar_u4.ref.hpp"
#endif

namespace sextant {
namespace simd {

/// SVE2 float gather decode-dot: one vector. Returns float dot.
/// Uses svld1_gather_u32index_f32 for hardware-prefetched LUT lookup.
/// Only available on SVE2 hardware (Neoverse-V2 / c4a). Not on Apple M4.
///
/// Dispatches at compile time: when the SVE2 TU was compiled in
/// (SEXTANT_HAS_SVE2_KERNEL, set by meson when simd_target == 'sve2'),
/// calls scalar_dot_u4_sve2_impl (src/simd/sve2_kernels.cpp). Otherwise
/// falls back to the NEON kernel above. No indirect call.
inline float scalar_dot_u4_sve2(const float* query,
                                  const float* levels,
                                  const uint8_t* code,
                                  uint32_t dim, uint32_t K) {
#if defined(SEXTANT_HAS_SVE2_KERNEL)
    return scalar_dot_u4_sve2_impl(query, levels, code, dim, K);
#else
    // No SVE2 TU compiled in (non-SVE2 hardware, e.g. Apple M4). Use the
    // NEON decode-dot, which is available on all AArch64.
    return scalar_dot_u4_float(query, levels, code, dim, K);
#endif
}

/// Batch decode-dot dispatcher. On SVE2 hardware routes to the SVE2 gather
/// kernel; otherwise to the NEON per-vector loop. No indirect call.
inline void scalar_dot_u4_batch(const float* query,
                                  const float* levels,
                                  const uint8_t* codes, uint32_t count,
                                  uint32_t dim, uint32_t K, uint32_t code_size,
                                  float* out) {
#if defined(SEXTANT_HAS_SVE2_KERNEL)
    scalar_dot_u4_sve2_batch(query, levels, codes, count, dim, K, code_size, out);
#else
    scalar_dot_u4_float_batch(query, levels, codes, count, dim, K, code_size, out);
#endif
}

}  // namespace simd
}  // namespace sextant
