#pragma once
/// @file pq4_scan.hpp
/// PQ4 / FastScan block scan kernels.
/// API header: no intrinsics here. Selects the host implementation.
#include "simd/features.hpp"
#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/pq4_scan.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/pq4_scan.impl.hpp"
#else
#include "simd/scalar/pq4_scan.ref.hpp"
#endif
