// Split from the former src/util/fp16.hpp (one implementation per arch).
#pragma once
/// @file f16_convert.hpp
/// FP32 <-> FP16 block conversion kernels (F16C on x86-64, FCVT on NEON,
/// scalar fallback). Pure elementwise round-to-nearest-even casts.
/// API header: no intrinsics here. Selects the host implementation.
/// Engine code includes this via util/fp16.hpp.

#include "simd/features.hpp"

#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/f16_convert.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/f16_convert.impl.hpp"
#else
#include "simd/scalar/f16_convert.ref.hpp"
#endif
