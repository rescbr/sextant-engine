// Split from the former src/simd_kernels.hpp (one implementation per arch).
#pragma once
/// @file aarch64/pq_lut.impl.hpp
/// pq_lut: AArch64 (NEON, optional SVE) implementations.
/// Included by simd/pq_lut.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/pq_lut.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
#include "simd/features.hpp"

namespace sextant {
namespace simd {

// ---------------------------------------------------------------------------
// PQ matvec: one query-sub vs K centroids of depth sub_dim (f32-accumulated)
// ---------------------------------------------------------------------------

/// Compute `out[c] = <query, centroids[c]>` for c in 0..K, f32-accumulated.
/// `query` points to `sub_dim` floats. `centroids` is row-major K × sub_dim.
/// `out` is K floats. K must be > 0; sub_dim must be > 0.
///
/// Used by `PqQuantizer::preprocess_query_as` to build the PQ LUT in m matvecs
/// instead of m*K per-entry NumKong calls. ~3× faster than the original
/// per-entry path and ~1.8× faster than `nk_dots_packed_f32` (which
/// accumulates in f64) at K=256, sub_dim=8.
///
/// The implementations trade off ILP vs register pressure for the shallow
/// depths (sub_dim 4-16) typical of PQ. At sub_dim=8, K=256: 2 fmla per
/// centroid, 64 batches of 4 centroids using 4 independent FMA chains.
///
/// Note: `gemv_f32` below subsumes this at n=1; keep both until a microbench
/// at K=256/sub_dim=8 confirms gemv_f32(n=1) matches this specialized path.
inline void pq_matvec_f32(const float* query, const float* centroids,
                          float* out, uint32_t K, uint32_t sub_dim) {
#if defined(SEXTANT_HAS_NEON)
    if (sub_dim == 8 && (K % 4) == 0) {
        // Fast path: depth 8 (4 lanes × 2 stages), 4-centroid batches.
        // 4 independent FMA chains hide latency; 2 query loads amortized
        // across 4×2 centroid loads per batch.
        const float32x4_t q0 = vld1q_f32(query);
        const float32x4_t q1 = vld1q_f32(query + 4);
        uint32_t c = 0;
        for (; c + 4 <= K; c += 4) {
            const float* cen0 = centroids + (c + 0) * 8;
            const float* cen1 = centroids + (c + 1) * 8;
            const float* cen2 = centroids + (c + 2) * 8;
            const float* cen3 = centroids + (c + 3) * 8;
            float32x4_t c0_lo = vld1q_f32(cen0);
            float32x4_t c1_lo = vld1q_f32(cen1);
            float32x4_t c2_lo = vld1q_f32(cen2);
            float32x4_t c3_lo = vld1q_f32(cen3);
            float32x4_t acc0 = vmulq_f32(q0, c0_lo);
            float32x4_t acc1 = vmulq_f32(q0, c1_lo);
            float32x4_t acc2 = vmulq_f32(q0, c2_lo);
            float32x4_t acc3 = vmulq_f32(q0, c3_lo);
            float32x4_t c0_hi = vld1q_f32(cen0 + 4);
            float32x4_t c1_hi = vld1q_f32(cen1 + 4);
            float32x4_t c2_hi = vld1q_f32(cen2 + 4);
            float32x4_t c3_hi = vld1q_f32(cen3 + 4);
            acc0 = vfmaq_f32(acc0, q1, c0_hi);
            acc1 = vfmaq_f32(acc1, q1, c1_hi);
            acc2 = vfmaq_f32(acc2, q1, c2_hi);
            acc3 = vfmaq_f32(acc3, q1, c3_hi);
            out[c + 0] = vaddvq_f32(acc0);
            out[c + 1] = vaddvq_f32(acc1);
            out[c + 2] = vaddvq_f32(acc2);
            out[c + 3] = vaddvq_f32(acc3);
        }
        return;
    }
#endif
    // Scalar fallback (any sub_dim or K; no SIMD or shape mismatch).
    for (uint32_t c = 0; c < K; c++) {
        const float* cen = centroids + c * sub_dim;
        float acc = 0.0f;
        for (uint32_t d = 0; d < sub_dim; d++) acc += query[d] * cen[d];
        out[c] = acc;
    }
}

// ---------------------------------------------------------------------------
// General GEMV: dots[n × k] = A[n×depth] × B[k×depth]ᵀ (f32-accumulated)
// ---------------------------------------------------------------------------
//
// Used by k-means assignment (PQ training: depth=8; entry-point k-means:
// depth=768). Replaces the per-pair l2sq_f32 inner loop with the standard
// ||a||² + ||b||² − 2<a,b> decomposition: precompute row-norms once, use
// GEMV for the <a,b> matrix, then argmin over (row_norm + col_norm − 2·dot).
// ~5-10× faster than the per-pair l2sq path on the assignment step.
//
// Shape contract:
//   - A is row-major n × depth.
//   - B is row-major k × depth (must have padded rows up to k_simd; see below).
//   - dots is row-major n × k (caller-allocated; written, not read).
//   - k_simd = k rounded up to the SIMD batch width. The caller MUST pass
//     k_simd, allocate dots with n × k_simd floats, and allocate B with
//     k_simd × depth floats (padding extra rows with zeros). dots columns
//     [k, k_simd) are written but the caller must NOT read them. Precedent:
//     zero-pad tails in l2sq_f16_fhm_ (line 69) and the batch4 remainder
//     path in lut_distance_batch4.
//
// Padding strategy: round k up rather than scalar-fallback the tail. Same
// SIMD cost as the aligned case; the extra outputs are computed but discarded.
//
// Fast paths:
//   - depth = 8: 4-centroid batches, 2-stage FMA chains (the pq_matvec shape).
//     Hottest path — PQ training at sub_dim=8.
//   - depth = 4*L (L ≥ 2): L vector loads per centroid, ILP across 4
//     centroids. Covers depth=16, 32, ..., and depth=768 (entry-points).
//   - general depth (depth % 4 != 0): SIMD over the aligned prefix, scalar
//     tail over the last 1-3 elements.

inline void gemv_f32(const float* A, uint32_t n,
                     const float* B, uint32_t k, uint32_t k_simd,
                     uint32_t depth, float* dots) {
    // Trivial cases.
    if (n == 0 || k_simd == 0 || depth == 0) return;

#if defined(SEXTANT_HAS_NEON)
    constexpr uint32_t kBatch = 4;  // 4 centroids per batch (4-wide F32 NEON)
    if (depth == 8) {
        // Hot path: PQ training at sub_dim=8. 2 NEON loads/centroid, 2-stage
        // FMA. Identical shape to pq_matvec_f32's fast path but batched over n.
        for (uint32_t i = 0; i < n; i++) {
            const float* a = A + i * 8;
            float* out = dots + i * k_simd;
            const float32x4_t a0 = vld1q_f32(a);
            const float32x4_t a1 = vld1q_f32(a + 4);
            uint32_t c = 0;
            for (; c + kBatch <= k_simd; c += kBatch) {
                const float* b0 = B + (c + 0) * 8;
                const float* b1 = B + (c + 1) * 8;
                const float* b2 = B + (c + 2) * 8;
                const float* b3 = B + (c + 3) * 8;
                float32x4_t acc0 = vmulq_f32(a0, vld1q_f32(b0));
                float32x4_t acc1 = vmulq_f32(a0, vld1q_f32(b1));
                float32x4_t acc2 = vmulq_f32(a0, vld1q_f32(b2));
                float32x4_t acc3 = vmulq_f32(a0, vld1q_f32(b3));
                acc0 = vfmaq_f32(acc0, a1, vld1q_f32(b0 + 4));
                acc1 = vfmaq_f32(acc1, a1, vld1q_f32(b1 + 4));
                acc2 = vfmaq_f32(acc2, a1, vld1q_f32(b2 + 4));
                acc3 = vfmaq_f32(acc3, a1, vld1q_f32(b3 + 4));
                out[c + 0] = vaddvq_f32(acc0);
                out[c + 1] = vaddvq_f32(acc1);
                out[c + 2] = vaddvq_f32(acc2);
                out[c + 3] = vaddvq_f32(acc3);
            }
        }
        return;
    }
    // General-depth NEON path: depth must be a multiple of 4 (true for the
    // entry-point case dim=768; if not, falls through to scalar below). Process
    // depth/4 FMA stages per centroid, 4-centroid batches for ILP.
    if ((depth % 4) == 0) {
        const uint32_t nvec = depth / 4;
        for (uint32_t i = 0; i < n; i++) {
            const float* a = A + i * depth;
            float* out = dots + i * k_simd;
            uint32_t c = 0;
            for (; c + kBatch <= k_simd; c += kBatch) {
                const float* b0 = B + (c + 0) * depth;
                const float* b1 = B + (c + 1) * depth;
                const float* b2 = B + (c + 2) * depth;
                const float* b3 = B + (c + 3) * depth;
                float32x4_t acc0 = vmulq_f32(vld1q_f32(a + 0),
                                             vld1q_f32(b0 + 0));
                float32x4_t acc1 = vmulq_f32(vld1q_f32(a + 0),
                                             vld1q_f32(b1 + 0));
                float32x4_t acc2 = vmulq_f32(vld1q_f32(a + 0),
                                             vld1q_f32(b2 + 0));
                float32x4_t acc3 = vmulq_f32(vld1q_f32(a + 0),
                                             vld1q_f32(b3 + 0));
                for (uint32_t v = 1; v < nvec; v++) {
                    const float32x4_t av = vld1q_f32(a + v * 4);
                    acc0 = vfmaq_f32(acc0, av, vld1q_f32(b0 + v * 4));
                    acc1 = vfmaq_f32(acc1, av, vld1q_f32(b1 + v * 4));
                    acc2 = vfmaq_f32(acc2, av, vld1q_f32(b2 + v * 4));
                    acc3 = vfmaq_f32(acc3, av, vld1q_f32(b3 + v * 4));
                }
                out[c + 0] = vaddvq_f32(acc0);
                out[c + 1] = vaddvq_f32(acc1);
                out[c + 2] = vaddvq_f32(acc2);
                out[c + 3] = vaddvq_f32(acc3);
            }
        }
        return;
    }
#endif
    // Scalar fallback (no SIMD, or depth % 4 != 0 with no SIMD path).
    // Still pads to k_simd so the caller's contract holds.
    for (uint32_t i = 0; i < n; i++) {
        const float* a = A + i * depth;
        float* out = dots + i * k_simd;
        for (uint32_t c = 0; c < k_simd; c++) {
            const float* b = B + c * depth;
            float acc = 0.0f;
            for (uint32_t d = 0; d < depth; d++) acc += a[d] * b[d];
            out[c] = acc;
        }
    }
}

/// Helper: round k up to the SIMD batch width for gemv_f32. The caller uses
/// this to size the dots buffer and the padded centroids matrix.
constexpr uint32_t gemv_k_simd(uint32_t k) {
#if defined(SEXTANT_HAS_NEON)
    constexpr uint32_t kBatch = 4;
#else
    constexpr uint32_t kBatch = 1;
#endif
    return ((k + kBatch - 1) / kBatch) * kBatch;
}

/// Per-row argmin of `(scale[c] - 2*row[c])` over c in [0,k), for each of
/// `n` rows. Writes the argmin index to `assign[i]` and increments
/// `changed` when the new argmin differs from the incoming `assign[i]`.
///
/// Used by k-means assignment after gemv_f32: the full distance is
/// `||a||² + scale[c] - 2*row[c]`, and since ||a||² is constant per row it
/// doesn't affect the argmin. `scale` is ||centroids[c||² (the ||b||² term).
///
/// `dots` is row-major n × k_simd (the gemv_f32 output); only the first `k`
/// columns of each row are read. Reads `assign[i]` (previous iteration's
/// assignment) and writes the new one.
///
/// SIMD argmin strategy: walk 4 lanes (NEON) or 8 (AVX2) at a time,
/// tracking both the running min value and its lane index per batch.
/// Ties broken by lower index (strict < compare → first-wins).
inline void argmin_scaled(uint32_t n, uint32_t k, uint32_t k_simd,
                          const float* scale,
                          const float* dots,
                          uint32_t* assign, uint64_t& changed) {
    (void)k;  // k_simd is used; the caller ensures k ≤ k_simd.

    // SIMD path requires k_simd to be aligned to the batch width. This is
    // always true for callers using gemv_k_simd() to size k_simd, but we
    // guard defensively — if misaligned, fall through to scalar.
#if defined(SEXTANT_HAS_NEON)
    constexpr uint32_t kBatch = 4;
    if (k_simd % kBatch == 0) {
        const float32x4_t two = vdupq_n_f32(2.0f);
        const uint32x4_t lane_idx = {0, 1, 2, 3};
        for (uint32_t i = 0; i < n; i++) {
            const float* row = dots + i * k_simd;
            float32x4_t best_val =
                vdupq_n_f32(std::numeric_limits<float>::infinity());
            uint32x4_t best_idx = vdupq_n_u32(0);
            uint32_t base = 0;
            for (uint32_t c = 0; c < k_simd; c += kBatch, base += kBatch) {
                float32x4_t s = vld1q_f32(scale + c);
                float32x4_t r = vld1q_f32(row + c);
                float32x4_t vals = vsubq_f32(s, vmulq_f32(two, r));
                uint32x4_t idx = vaddq_u32(vdupq_n_u32(base), lane_idx);
                // BUGFIX (2026-09-07): the zero-padded tail columns [k,
                // k_simd) evaluate to 0 - 2*0 = 0, which won the argmin
                // whenever every real column was positive — points were
                // assigned to nonexistent centroids. Poison padded lanes
                // with +inf so they can never win.
                if (c + kBatch > k) {
                    alignas(16) uint32_t idx_buf[4];
                    vst1q_u32(idx_buf, idx);
                    alignas(16) float vals_buf0[4];
                    vst1q_f32(vals_buf0, vals);
                    for (int t = 0; t < 4; t++)
                        if (idx_buf[t] >= k)
                            vals_buf0[t] =
                                std::numeric_limits<float>::infinity();
                    vals = vld1q_f32(vals_buf0);
                }
                // Compare + select across 4 lanes. vcltq_f32/vbslq_*/vreinterpretq_*
                // mask-type signatures drift across NEON/SVE-enabled toolchains
                // (clang-18 + -march=armv9-a types vcltq_f32's result as
                // float32x4_t instead of ACLE's uint32x4_t, and rejects the
                // vbslq_f32(uint32x4_t,...) form that Mac clang accepts). Use
                // scalar conditionals via lane-extract — this is a 4-lane
                // reduce called O(K/4) times; the scalar cost is negligible
                // vs the FMA loop body. Read the comparison via vshrn (the
                // upper 16 bits hold the mask, portably typed as uint16x4_t).
                alignas(16) float vals_buf[4];
                alignas(16) float best_buf[4];
                alignas(16) uint32_t idx_buf[4];
                alignas(16) uint32_t bestidx_buf[4];
                vst1q_f32(vals_buf, vals);
                vst1q_f32(best_buf, best_val);
                vst1q_u32(idx_buf, idx);
                vst1q_u32(bestidx_buf, best_idx);
                for (int i = 0; i < 4; i++) {
                    if (vals_buf[i] < best_buf[i]) {
                        best_buf[i] = vals_buf[i];
                        bestidx_buf[i] = idx_buf[i];
                    }
                }
                best_val = vld1q_f32(best_buf);
                best_idx = vld1q_u32(bestidx_buf);
            }
            // Horizontal reduce of 4 lanes.
            float l0 = vgetq_lane_f32(best_val, 0);
            float l1 = vgetq_lane_f32(best_val, 1);
            float l2 = vgetq_lane_f32(best_val, 2);
            float l3 = vgetq_lane_f32(best_val, 3);
            uint32_t i0 = vgetq_lane_u32(best_idx, 0);
            uint32_t i1 = vgetq_lane_u32(best_idx, 1);
            uint32_t i2 = vgetq_lane_u32(best_idx, 2);
            uint32_t i3 = vgetq_lane_u32(best_idx, 3);
            float m_lo = (l0 <= l1) ? l0 : l1;
            uint32_t im_lo = (l0 <= l1) ? i0 : i1;
            float m_hi = (l2 <= l3) ? l2 : l3;
            uint32_t im_hi = (l2 <= l3) ? i2 : i3;
            uint32_t im = (m_lo <= m_hi) ? im_lo : im_hi;
            if (im != assign[i]) {
                assign[i] = im;
                changed++;
            }
        }
        return;
    }
#else
    // No SIMD backend. k_simd is used in the scalar stride below.
#endif
    // Scalar fallback. Reached when:
    //   - no SIMD backend compiled in, OR
    //   - SIMD backend present but k_simd is misaligned (shouldn't happen
    //     for callers using gemv_k_simd() — included for robustness).
    const float two = 2.0f;
    for (uint32_t i = 0; i < n; i++) {
        const float* row = dots + i * k_simd;
        float best = std::numeric_limits<float>::infinity();
        uint32_t best_c = 0;
        for (uint32_t c = 0; c < k; c++) {
            const float v = scale[c] - two * row[c];
            if (v < best) { best = v; best_c = c; }
        }
        if (best_c != assign[i]) {
            assign[i] = best_c;
            changed++;
        }
    }
}

/// Quantize a float LUT (`[m][K]` row-major) to uint8 with a per-query-global
///
/// Math (forward):
///   min_s     = min over c of lut_f32[s][c]               (per segment)
///   max_span  = max over s,c of (lut_f32[s][c] - min_s)   (global)
///   A         = clamp(255 / max_span, 0, 65535 / (m * 255))  // avoid u16 overflow
///   B         = sum over s of min_s                       (offset)
///   lut8[s][c] = round((lut_f32[s][c] - min_s) * A)       (in [0, 255])
///
/// Inverse (per final distance):  dist_f32 ≈ (uint16_acc / A) + B.
/// Callers comparing argmin over a single LUT can use the raw uint16
/// accumulator directly — the /A +B is monotonic, so doesn't affect ranking.
///
/// `scale_out` receives A, `offset_out` receives B. Caller must size `lut8`
/// to m × K bytes. `seg_min` is caller-allocated scratch of `m` floats
/// (per-segment minima, internal to this function).
inline void quantize_lut_u8_scaled(const float* lut_f32,
                            uint32_t m, uint32_t K,
                            uint8_t* lut8,
                             float* scale_out,
                             float* offset_out,
                             float* seg_min) {
    // Per-segment min, plus global max_span.
    float max_span = 0.0f;
    for (uint32_t s = 0; s < m; s++) {
        const float* row = lut_f32 + s * K;
        float mn = row[0];
        for (uint32_t c = 1; c < K; c++) {
            if (row[c] < mn) mn = row[c];
        }
        seg_min[s] = mn;
        for (uint32_t c = 0; c < K; c++) {
            const float span = row[c] - mn;
            if (span > max_span) max_span = span;
        }
    }

    // A = 255 / max_span, clamped so the m × 255 × A accumulator fits the
    // kernel's u32 accumulators (fastscan_block16 widens u8→u16→u32 per
    // segment, summing m terms of ≤ 255 × A each). u32 headroom is ample
    // (4.29e9 / (m*255) ≈ 88k at m=192); the historical u16 cap (65535/(m*255)
    // ≈ 1.34 at m=192) was for an older u16-accumulator kernel and crushed
    // 8-bit LUTs to all-zero (their per-segment spans are ~100× smaller than
    // 4-bit's). When max_span is 0 (degenerate LUT, e.g. untrained), A=0.
    float A = 0.0f;
    if (max_span > 0.0f) {
        A = 255.0f / max_span;
        const float A_cap = 4294967295.0f / (float(m) * 255.0f);
        if (A > A_cap) A = A_cap;
    }

    // B = sum of per-segment mins.
    float B = 0.0f;
    for (uint32_t s = 0; s < m; s++) B += seg_min[s];

    // Quantize each entry.
    for (uint32_t s = 0; s < m; s++) {
        const float* src_row = lut_f32 + s * K;
        uint8_t* dst_row = lut8 + s * K;
        const float mn = seg_min[s];
        for (uint32_t c = 0; c < K; c++) {
            float q = (src_row[c] - mn) * A;
            // Round-to-nearest, clamp to [0, 255].
            int qi = (int)(q + 0.5f);
            if (qi < 0)   qi = 0;
            if (qi > 255) qi = 255;
            dst_row[c] = (uint8_t)qi;
        }
    }

    *scale_out  = A;
    *offset_out = B;
}

/// Quantize a float LUT (`[m][K]` row-major) to UINT4 values stored in a
/// `uint8_t` array (each byte holds one 4-bit value in its low nibble; high
/// nibble 0). Used by the 4-bit FastScan path's LUT builder.
///
/// See `quantize_lut_u4_compander` — the production u4 LUT quantizer
/// (two knee settings, both measured 2026-09-07 on cohere-1M).
/// K ≤ 16 (2^4); ONE scale across all segments; per-segment min
/// subtracted; the kernel's u16 accumulators are safe up to per-lane
/// m×15 ≪ 65535 (headroom to ~1.5M at m=192 before u32 overflow — do NOT
/// scale entries beyond 15). Output `lut4[s*K + c]` ∈ [0, 15], one 4-bit
/// value per byte; `*scale_out` receives A; `seg_min` is caller scratch.
/// Companding u4 LUT quantizer: A = a_num / max_span, entries clamped to
/// [0,15]. `a_num` tunes the compander's knee (empirically settled
/// 2026-09-07 on cohere-1M; both directions measured):
///
///   a_num = 255 (default) — min-focused: the bottom 15/255 ≈ 5.9% of each
///     segment's span carries all 16 levels (the near-min region that
///     decides top-W ranking); the far tail saturates harmlessly. For
///     WITHIN-LUT ranking (global PQ: one LUT per query). A whole-span map
///     measured worse there (pq4m192 recall .755 -> .483).
///
///   a_num = 15 — whole-span affine: coarser at the decisive end but
///     exactly invertible (d_hat = raw/A + sum(seg_min)). Required when the
///     consumer ranks ACROSS LUTs with different offsets (saturated keys
///     understate distances); measured .800 vs .576 on the retired per-leaf
///     LUT family.
///
/// Properties: K ≤ 16 (2^4); ONE scale across all segments; per-segment
/// min subtracted; the kernel's u16 accumulators are safe up to per-lane
/// m×15 ≪ 65535 (headroom to ~1.5M at m=192 before u32 overflow — do NOT
/// scale entries beyond 15). Output `lut4[s*K + c]` ∈ [0, 15], one 4-bit
/// value per byte; `*scale_out` receives A; `seg_min` is caller scratch.
inline void quantize_lut_u4_compander(const float* lut_f32,
                                      uint32_t m, uint32_t K,
                                      uint8_t* lut4,
                                      float* scale_out,
                                      float* seg_min,
                                      float a_num = 255.0f) {
    // Per-segment min, plus global max_span.
    float max_span = 0.0f;
    for (uint32_t s = 0; s < m; s++) {
        const float* row = lut_f32 + s * K;
        float mn = row[0];
        for (uint32_t c = 1; c < K; c++) {
            if (row[c] < mn) mn = row[c];
        }
        seg_min[s] = mn;
        for (uint32_t c = 0; c < K; c++) {
            const float span = row[c] - mn;
            if (span > max_span) max_span = span;
        }
    }

    const float A = (max_span > 0.0f) ? a_num / max_span : 0.0f;

    for (uint32_t s = 0; s < m; s++) {
        const float* src_row = lut_f32 + s * K;
        uint8_t* dst_row = lut4 + s * K;
        const float mn = seg_min[s];
        for (uint32_t c = 0; c < K; c++) {
            const int q4 = (int)((src_row[c] - mn) * A + 0.5f);
            dst_row[c] = (uint8_t)std::max(0, std::min(15, q4));
        }
    }

    if (scale_out) *scale_out = A;
}

/// Quantize a float LUT to uint8 for the pq4_block32 kernel. The kernel uses
/// vqtbl1q_u8 (byte-indexed table lookup), so LUT entries are already 8 bits
/// wide in hardware — the u4 variant artificially clamps to 4 bits. Using the
/// full 0-255 range gives 16× finer distance resolution at zero speed cost
/// (same kernel, same code layout, same uint16 accumulation path).
///
/// Accumulation headroom: M segments × max 255 per segment. At M=192:
/// 192 × 255 = 48,960 < 65,535 (uint16 max). Safe.
///
/// Output: `lut8[s*K + c]` ∈ [0, 255]. `*scale_out` receives A.
/// `seg_min` is caller-allocated scratch of `m` floats.
inline void quantize_lut_u8(const float* lut_f32,
                            uint32_t m, uint32_t K,
                            uint8_t* lut8,
                            float* scale_out,
                            float* seg_min) {
    float max_span = 0.0f;
    for (uint32_t s = 0; s < m; s++) {
        const float* row = lut_f32 + s * K;
        float mn = row[0];
        for (uint32_t c = 1; c < K; c++) {
            if (row[c] < mn) mn = row[c];
        }
        seg_min[s] = mn;
        for (uint32_t c = 0; c < K; c++) {
            const float span = row[c] - mn;
            if (span > max_span) max_span = span;
        }
    }

    const float A = (max_span > 0.0f) ? 255.0f / max_span : 0.0f;

    for (uint32_t s = 0; s < m; s++) {
        const float* src_row = lut_f32 + s * K;
        uint8_t* dst_row = lut8 + s * K;
        const float mn = seg_min[s];
        for (uint32_t c = 0; c < K; c++) {
            const int q8 = (int)((src_row[c] - mn) * A + 0.5f);
            dst_row[c] = (uint8_t)std::max(0, std::min(255, q8));
        }
    }

    if (scale_out) *scale_out = A;
}

}  // namespace simd
}  // namespace sextant
