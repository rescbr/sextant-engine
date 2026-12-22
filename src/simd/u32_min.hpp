// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file u32_min.hpp
/// /// Small fixed-width u32 helpers (sentinel masking, min-reduction) used by the
/// FastScan block (de)interleave code.
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/u32_min.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/u32_min.impl.hpp"
#else
#include "simd/scalar/u32_min.ref.hpp"
#endif
