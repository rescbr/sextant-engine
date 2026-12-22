#pragma once
/// @file dense_f16.hpp
/// FP16 dense distance kernels (FHM on AArch64, F16C on x86-64).
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/dense_f16.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/dense_f16.impl.hpp"
#else
#include "simd/scalar/dense_f16.ref.hpp"
#endif
