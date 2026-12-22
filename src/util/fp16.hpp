#pragma once

/// @file fp16.hpp
///
/// The conversion kernels live in src/simd/f16_convert.hpp (per-arch
/// implementations under src/simd/{x86_64,aarch64,scalar}/); this header is
/// the engine-wide include path for cast_fp32_to_fp16 / cast_fp16_to_fp32.
/// SIMD-accelerated FP32 → FP16 array conversion.
///
/// Used at build time (encode pass, partitioned shard copy, entry-point
/// k-means centroid snap) where we cast large streams of FP32 vectors to
/// FP16 for the FP16 prune. The scalar fallback
/// (per-element `static_cast<float16_t>`) maxes one core at ~2 GB/s and is
/// audible as coil whine on laptops; the SIMD paths hit ~16 GB/s.
///
/// These are pure elementwise casts with no inter-element dependencies —
/// the easiest possible SIMD target. Round-to-nearest-even matches the
/// hardware instruction semantics on both platforms.
///
/// Platform support:
///   - ARM NEON (`vcvt_f16_f32`): defined whenever `<arm_neon.h>` is usable,
///     which is every arm64 target. Always available on our GCP Axion build.
///   - x86 F16C (`_mm256_cvtps_ph`): available on every Intel/AMD server
///     since Haswell (2013) / Piledriver (2012). Detected via `__F16C__`
///     which is defined by `-mf16c` OR by `-march=native` on any modern CPU.
///     gcp_bench.sh passes `-mf16c` explicitly on amd64.
///   - Scalar fallback: only on truly ancient x86 without F16C, or if
///     someone explicitly passes `-mno-f16c`. This is a perf regression;
///     the #warning in the scalar twin flags it at build time.

#include "simd/f16_convert.hpp"
