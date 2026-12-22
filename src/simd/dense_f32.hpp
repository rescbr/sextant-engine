#pragma once
/// @file dense_f32.hpp
/// FP32 dense distance/dot kernels (NEON, AVX2) plus batched scan variants.
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/dense_f32.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/dense_f32.impl.hpp"
#else
#include "simd/scalar/dense_f32.ref.hpp"
#endif
