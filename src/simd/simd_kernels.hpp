#pragma once
/// @file simd/simd_kernels.hpp
/// Hand-written SIMD distance/dot kernels used across the engine, benchmark,
/// and tools. Consolidated here so every site gets the same optimized paths.
///
/// Why not NumKong for these? NumKong's `_f32` kernels (nk_sqeuclidean_f32,
/// nk_dot_f32, nk_dots_packed_f32) accumulate in f64 (output `nk_f64_t`) for
/// bit-for-bit reference matching. On NEON f64 is 2-wide vs f32's 4-wide —
/// half the throughput. For ranking and LUT construction, f32 precision is
/// more than sufficient. These kernels accumulate in f32 and are ~2-3× faster
/// than NumKong's f64-accumulating equivalents at the shapes we care about
/// (dim=768 FP32, sub_dim=8 PQ, 1×K×sub_dim matvec).
///
/// Ports: NEON today (Apple Silicon, c4a Axion Neoverse-V2 in AArch64 mode).
/// SVE and AVX2 variants follow the same shape; add when profiling on those
/// targets shows the NEON path is the bottleneck (V2 has SVE2 — 4-wide f32
/// with predicate; AVX2 has 8-wide f32).

///
/// Layout: every kernel family has an API header in src/simd/ (no intrinsics)
/// and one implementation per architecture in src/simd/x86_64/, src/simd/aarch64/
/// plus a portable scalar twin in src/simd/scalar/. See AGENTS.md "SIMD
/// placement". Include this umbrella (or a single family header) as
/// "simd/simd_kernels.hpp".

#include "simd/features.hpp"
#include "simd/dense_f16.hpp"
#include "simd/dense_f32.hpp"
#include "simd/scalar_u4.hpp"
#include "simd/pq_lut.hpp"
#include "simd/pq4_scan.hpp"
#include "simd/f16_convert.hpp"
#include "simd/lut_dot4.hpp"
#include "simd/f64_project.hpp"
#include "simd/filter_batch4.hpp"
