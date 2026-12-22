// Split from the former src/tree/filter_scan.hpp (one implementation per arch).
#pragma once
/// @file filter_batch4.hpp
/// Vectorized 4-candidate int32 predicate compare used by the filter scan
/// (src/tree/filter_scan.hpp). API header: no intrinsics here. Selects the
/// host implementation. Tree-independent on purpose: the caller maps its
/// PredicateOp to the integer op_code.

#include "simd/features.hpp"

#if defined(SEXTANT_SIMD_ARCH_X86)
#include "simd/x86_64/filter_batch4.impl.hpp"
#elif defined(SEXTANT_SIMD_ARCH_AARCH64)
#include "simd/aarch64/filter_batch4.impl.hpp"
#else
#include "simd/scalar/filter_batch4.ref.hpp"
#endif
