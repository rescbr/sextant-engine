#pragma once
/// @file features.hpp
/// Compile-time feature detection shared by every src/simd family. No
/// intrinsics are included here: each per-arch implementation file includes
/// its own intrinsic header (<immintrin.h>, <arm_neon.h>, <arm_sve.h>).
///
/// SEXTANT_SIMD_ARCH_* selects which implementation file a family API header
/// includes (x86_64 -> aarch64 -> scalar). A selected implementation keeps its
/// own finer guards (SEXTANT_HAS_AVX2, __F16C__, __AVX512F__, ...) and falls
/// back to its scalar twin when a feature is missing, exactly as the old
/// single-header ladders did.

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <limits>
#include <algorithm>
#include <sextant/types.hpp>

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_NEON) || defined(__ARM_NEON__)
#define SEXTANT_HAS_NEON 1
#define SEXTANT_SIMD_ARCH_AARCH64 1
#elif defined(__AVX2__)
#define SEXTANT_HAS_AVX2 1
#define SEXTANT_SIMD_ARCH_X86 1
#endif

// ---------------------------------------------------------------------------
// Scalar flat-nibble scan kernels (src/simd/scalar_scan*.hpp).
// ---------------------------------------------------------------------------
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) \
    && defined(__AVX512BW__)
#define SEXTANT_HAS_AVX512_SCAN 1
#elif defined(__ARM_FEATURE_DOTPROD)
// NEON DotProd scan path (SDOT) for the i8 dot kernels below. Guarded by
// __ARM_FEATURE_DOTPROD (NOT by the meson simd_target string): a 'neon'
// -march=native machine without FEAT_DOTPROD still compiles → _ref.
// FEAT_I8MM (USDOT) is an inner refinement for the shaped g-table dot;
// i8mm without dotprod is not a real configuration, so the outer guard is
// dotprod alone.
//
// SVE2 analysis (why there is no sve2_dots4 in src/simd/sve2_kernels.cpp):
// this kernel does NO table gather — the SVE2 win in scalar_dot_u4_sve2 is
// the svld1_gather; here the cost is nibble unpack + 4-way byte dots, both
// of which SVE2 svdot does at exactly NEON SDOT throughput per 128 bits.
// Neoverse-V2 (c4a) runs SVE at 2×128-bit, so svdot at VL=256 would need
// 32 nibble lanes unpacked per chunk (4× the vzip work) for the same dot
// throughput the NEON loop already gets with unrolled 128-bit vectors —
// no vector-width or gather advantage for THIS kernel. Engine TUs build
// with -march=native, so sve2 builds get this NEON path directly; the
// explicitly -march=armv8-a+sve2 sve2 TU never includes this header.
#define SEXTANT_HAS_NEON_DOTSCAN 1
#endif
// The per-arch implementation files include their own intrinsic header; the
// ladders above only detect the feature subset.
