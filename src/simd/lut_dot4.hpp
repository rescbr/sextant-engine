// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file lut_dot4.hpp
/// Four-candidate PQ LUT row-dot shared by PqQuantizer::code_distance_batch4
/// and PqQuantizer::lut_distance_batch4 (previously two copies of the same
/// SVE2 / NEON / AVX2 / scalar ladder). API header: no intrinsics here.

#include "simd/features.hpp"

#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/lut_dot4.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/lut_dot4.impl.hpp"
#else
#include "simd/scalar/lut_dot4.ref.hpp"
#endif
