// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file scalar_scan.hpp
/// Scalar flat-nibble scan kernels shared by scalar_lm / local_scalar coders
/// (i8 dot-product scans, Lloyd-Max arith scan, fused rerank distance).
/// Included at file scope by tree/coders/coder_util.hpp.
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/scalar_scan.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/scalar_scan.impl.hpp"
#else
#include "simd/scalar/scalar_scan.scalar.hpp"
#endif
