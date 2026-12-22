#pragma once
/// @file pq_lut.hpp
/// PQ LUT helpers: matvec/GEMV, LUT quantizers, scaled argmin.
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/pq_lut.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/pq_lut.impl.hpp"
#else
#include "simd/scalar/pq_lut.ref.hpp"
#endif
