// Split from the former src/quant/pq_quantizer.cpp (one implementation per arch).
#pragma once
/// @file f64_project.hpp
/// f64 PCA projection kernel used by PqQuantizer training. No x86-specific
/// path today: x86-64 selects the scalar twin. API header: no intrinsics here.

#include "simd/features.hpp"

#if defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/f64_project.impl.hpp"
#else
#include "simd/scalar/f64_project.ref.hpp"
#endif
