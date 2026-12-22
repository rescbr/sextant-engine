// Split from the former src/simd_kernels.hpp (one implementation per arch).
#pragma once
/// @file aarch64/dense_f32.impl.hpp
/// dense_f32: AArch64 (NEON, optional SVE) implementations.
/// Included by simd/dense_f32.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/dense_f32.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
#include "simd/features.hpp"

namespace sextant {
namespace simd {

// ---------------------------------------------------------------------------
// FP32 kernels (NEON FMA 4-wide / AVX2 FMA 8-wide)
// ---------------------------------------------------------------------------

/// L2-squared distance between two FP32 vectors. NEON FMA (4-wide) or AVX2
/// FMA (8-wide). Used by the FP32 build mode (SEXTANT_FP32_BUILD=1) where
/// exact distances are preferred over PQ LUT for graph construction, and by
/// the rerank paths in the benchmark and estimator. f32-accumulated — ~2× the
/// throughput of NumKong's f64-accumulating `nk_sqeuclidean_f32`.
inline float l2sq_f32(const float* a, const float* b, uint32_t dim) {
#if defined(SEXTANT_HAS_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        float32x4_t diff = vsubq_f32(va, vb);
        acc = vfmaq_f32(acc, diff, diff);
    }
    float r = vaddvq_f32(acc);
    for (; i < dim; i++) { float diff = a[i] - b[i]; r += diff * diff; }
    return r;
#else
    float r = 0.0f;
    for (uint32_t i = 0; i < dim; i++) { float diff = a[i] - b[i]; r += diff * diff; }
    return r;
#endif
}

/// Inner product (dot product) between two FP32 vectors. The IP counterpart to
/// `l2sq_f32`: same FMA structure, without the subtract. Used by rerank and the
/// FP32 build mode when the configured metric is InnerProduct. f32-accumulated
/// — ~2× the throughput of NumKong's f64-accumulating `nk_dot_f32`.
inline float dot_f32(const float* a, const float* b, uint32_t dim) {
#if defined(SEXTANT_HAS_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        acc = vfmaq_f32(acc, va, vb);
    }
    float r = vaddvq_f32(acc);
    for (; i < dim; i++) { r += a[i] * b[i]; }
    return r;
#else
    float r = 0.0f;
    for (uint32_t i = 0; i < dim; i++) { r += a[i] * b[i]; }
    return r;
#endif
}

/// Scale a float array in-place by a scalar. NEON: vmulq_n_f32 (4-wide),
/// AVX2: _mm256_mul_ps (8-wide), scalar fallback. Padded to full SIMD width
/// on the tail to avoid scalar remainder loops — same pad strategy as
/// l2sq_f16_fhm_.
inline void scale_f32(float* data, float scale, uint32_t dim) {
#if defined(SEXTANT_HAS_NEON)
    float32x4_t vs = vdupq_n_f32(scale);
    uint32_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t v = vld1q_f32(data + i);
        vst1q_f32(data + i, vmulq_f32(v, vs));
    }
    for (; i < dim; i++) { data[i] *= scale; }
#else
    for (uint32_t i = 0; i < dim; i++) { data[i] *= scale; }
#endif
}

/// L2-normalize a single row in-place to unit length. Uses dot_f32 for the
/// norm² computation (SIMD). Skips zero vectors (norm_sq == 0) to avoid div-by-0.
inline void normalize_row_f32(float* vec, uint32_t dim) {
    float norm_sq = dot_f32(vec, vec, dim);
    if (norm_sq > 0.0f) {
        scale_f32(vec, 1.0f / std::sqrt(norm_sq), dim);
    }
}

/// Dispatch helper: distance between two FP32 vectors under a metric.
/// Returns a value ordered consistently with a min-heap (L2sq: ascending;
/// IP: negated, so "smaller" = higher dot product = nearer).
inline float dist_f32(MetricKind metric, const float* a, const float* b, uint32_t dim) {
    switch (metric) {
    case MetricKind::InnerProduct:
        return -dot_f32(a, b, dim);
    case MetricKind::L2Sq:
    default:
        return l2sq_f32(a, b, dim);
    }
}

// ---------------------------------------------------------------------------
// Batched FP32 scan kernels (ACCUMULATING leaf brute-force)
// ---------------------------------------------------------------------------
// One query vs N contiguous vectors. Returns N distances in `out`.
// Vectors are row-major: vector j is at vectors[j * dim].
// `out` must hold at least `n` floats.
//
// For IP: out[j] = -dot(query, vectors[j])  (negated → min-heap ordering)
// For L2Sq: out[j] = ||query - vectors[j]||²
//
// These are the ACCUMULATING-leaf hot path (n ≤ N_train ~1000, dim=768).
// The query is loaded once per vector iteration — no redundant loads across
// the dim loop (the query register is reused as the inner accumulator steps).
// The outer loop processes one vector at a time; FMA latency is hidden by the
// independent per-vector accumulator chains.

/// Batch dot-product scan. out[j] = dot(query, vectors[j * dim]).
/// Not negated — caller applies sign convention as needed.
inline void dot_f32_batch(const float* query, const float* vectors,
                          uint32_t n, uint32_t dim, float* out) {
#if defined(SEXTANT_HAS_NEON)
    for (uint32_t j = 0; j < n; ++j) {
        const float* vec = vectors + static_cast<uint64_t>(j) * dim;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t i = 0;
        for (; i + 4 <= dim; i += 4) {
            float32x4_t vq = vld1q_f32(query + i);
            float32x4_t vv = vld1q_f32(vec + i);
            acc = vfmaq_f32(acc, vq, vv);
        }
        float r = vaddvq_f32(acc);
        for (; i < dim; ++i) { r += query[i] * vec[i]; }
        out[j] = r;
    }
#else
    for (uint32_t j = 0; j < n; ++j) {
        const float* vec = vectors + static_cast<uint64_t>(j) * dim;
        float r = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) { r += query[i] * vec[i]; }
        out[j] = r;
    }
#endif
}

/// Batch L2-squared scan. out[j] = ||query - vectors[j * dim]||².
inline void l2sq_f32_batch(const float* query, const float* vectors,
                           uint32_t n, uint32_t dim, float* out) {
#if defined(SEXTANT_HAS_NEON)
    for (uint32_t j = 0; j < n; ++j) {
        const float* vec = vectors + static_cast<uint64_t>(j) * dim;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t i = 0;
        for (; i + 4 <= dim; i += 4) {
            float32x4_t vq = vld1q_f32(query + i);
            float32x4_t vv = vld1q_f32(vec + i);
            float32x4_t diff = vsubq_f32(vq, vv);
            acc = vfmaq_f32(acc, diff, diff);
        }
        float r = vaddvq_f32(acc);
        for (; i < dim; ++i) { float d = query[i] - vec[i]; r += d * d; }
        out[j] = r;
    }
#else
    for (uint32_t j = 0; j < n; ++j) {
        const float* vec = vectors + static_cast<uint64_t>(j) * dim;
        float r = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) { float d = query[i] - vec[i]; r += d * d; }
        out[j] = r;
    }
#endif
}

/// Dispatch helper: batch distance scan under a metric.
/// IP returns negated dots (min-heap ordering); L2sq returns squared distances.
inline void dist_f32_batch(MetricKind metric, const float* query,
                           const float* vectors, uint32_t n, uint32_t dim,
                           float* out) {
    switch (metric) {
    case MetricKind::InnerProduct: {
        dot_f32_batch(query, vectors, n, dim, out);
        for (uint32_t j = 0; j < n; ++j) { out[j] = -out[j]; }
        break;
    }
    case MetricKind::L2Sq:
    default:
        l2sq_f32_batch(query, vectors, n, dim, out);
        break;
    }
}

}  // namespace simd
}  // namespace sextant
