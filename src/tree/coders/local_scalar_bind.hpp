#pragma once

/// @file local_scalar_bind.hpp
/// Per-(query,leaf) prep kernel for the local_scalar family. The kernel and
/// LscBindIO live in src/simd/scalar_bind.hpp (per-arch implementations under
/// src/simd/{x86_64,aarch64,scalar}/); this header keeps the coder-facing
/// include path.

#include "simd/scalar_bind.hpp"
