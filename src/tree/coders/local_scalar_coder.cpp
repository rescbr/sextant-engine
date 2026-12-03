#include "local_scalar_coder.hpp"

#include "coder_util.hpp"
#include "simd_kernels.hpp"
#include "util/fp16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace sextant::tree {

using coders::lloyd_split_f32;
using coders::scalar_expand_codes;
using coders::scalar_scan_leaf;
using coders::scalar_scan_leaf_batch;
using coders::ScalarScanCtx;

// Per-(query,leaf) scan context. a_uni / a8 / a8_lo / c0 are PER-LEAF
// mutable state — each parallel worker owns its own Setup (see the
// per-worker a_buf note in the old search()).
struct LocalScalarCoder::Setup : public ScanSetup {
    std::vector<float> a_uni;      // padded to the 16-dim kernel width
    float c0 = 0.f;
    std::vector<float> query_copy;
    std::vector<int8_t> a8, a8_lo;
    float i8_inv = 0.f;
    int i8_mode = 0;
};

LocalScalarCoder::LocalScalarCoder(const CoderParams& params)
    : params_(params) {}

// --- static kernels (verbatim moves) ---

void LocalScalarCoder::fit_local_scalar_levels(const float* vecs,
                                               uint32_t count, uint16_t dim,
                                               float16_t* lo,
                                               float16_t* steps) {
    std::vector<float> mean(dim, 0.f), var(dim, 0.f);
    for (uint32_t i = 0; i < count; ++i)
        for (uint16_t d = 0; d < dim; ++d)
            mean[d] += vecs[static_cast<size_t>(i) * dim + d];
    for (uint16_t d = 0; d < dim; ++d) mean[d] /= count;
    for (uint32_t i = 0; i < count; ++i)
        for (uint16_t d = 0; d < dim; ++d) {
            const float e = vecs[static_cast<size_t>(i) * dim + d] - mean[d];
            var[d] += e * e;
        }
    std::vector<float> mn(dim, 1e30f), mx(dim, -1e30f);
    for (uint32_t i = 0; i < count; ++i)
        for (uint16_t d = 0; d < dim; ++d) {
            const float v = vecs[static_cast<size_t>(i) * dim + d];
            mn[d] = std::min(mn[d], v);
            mx[d] = std::max(mx[d], v);
        }
    for (uint16_t d = 0; d < dim; ++d) {
        const float sd = std::sqrt(var[d] / count);
        // Pure σ-loaded ruler (mean ± 2.7σ). Do NOT expand to min/max.
        float lo_f = mean[d] - 2.7f * sd, hi_f = mean[d] + 2.7f * sd;
        if (hi_f - lo_f <= 0.f) { lo_f = mn[d]; hi_f = mx[d]; }
        const float step = std::max((hi_f - lo_f) / 15.0f, 1e-8f);
        lo[d] = float16_t(lo_f - 0.5f * step);
        steps[d] = float16_t(step);
    }
}

void LocalScalarCoder::encode_one(const float* x, uint16_t dim,
                                  const float16_t* lo, const float16_t* steps,
                                  uint8_t* code, float16_t* bias_out,
                                  bool normsq_bias) {
    double sx = 0, sxh = 0;
    for (uint16_t d = 0; d < dim; ++d) {
        const float lo_d = static_cast<float>(lo[d]);
        const float st_d = static_cast<float>(steps[d]);
        const float t = (x[d] - lo_d) / st_d + 0.5f;
        // Degenerate levels (zero/negative step, NaN data — e.g. the
        // abort-path builds) must not reach the int cast: NaN/±inf → int
        // is UB. Saturate instead; the clamp below then no-ops.
        int c = std::isnan(t) ? 0
              : t >= 15.f    ? 15
              : t <= 0.f     ? 0
                             : static_cast<int>(t);
        c = std::clamp(c, 0, 15);
        const float r = lo_d + st_d * c;
        sx += static_cast<double>(x[d]) * x[d];
        sxh += static_cast<double>(r) * r;
        code[d / 2] = static_cast<uint8_t>(
            (d % 2 == 0)
                ? ((code[d / 2] & 0xF0u) | (c & 0x0Fu))
                : ((code[d / 2] & 0x0Fu) | ((c & 0x0Fu) << 4)));
    }
    if (bias_out) {
        if (normsq_bias) {
            // L2 serving: bias is ||x_hat||^2 so the sweep ranks by
            // ||x_hat||^2 - 2 q.x_hat = ||q - x_hat||^2 - ||q||^2 — the
            // decoded distance minus the query constant (exact ADC
            // ordering, robust to code saturation). Clamp to fp16 max.
            *bias_out = float16_t(std::min(sxh, 65504.0));
        } else {
            const float nx = static_cast<float>(std::sqrt(sx));
            const float nxh = static_cast<float>(
                std::sqrt(std::max(sxh, 1e-30)));
            *bias_out = float16_t(nx / nxh);
        }
    }
}

void LocalScalarCoder::decode_one_with_levels(const float16_t* lo,
                                              const float16_t* steps,
                                              const uint8_t* code,
                                              uint16_t dim, float* out) {
    for (uint16_t d = 0; d < dim; ++d) {
        const uint8_t byte = code[d / 2];
        const uint32_t c = (d % 2 == 0) ? (byte & 0xF) : (byte >> 4);
        out[d] = static_cast<float>(lo[d]) + static_cast<float>(steps[d]) * c;
    }
}

// --- layout ---

LeafGeometry LocalScalarCoder::geometry(const TreeLeafHeader* h) const {
    const uint32_t cs = (params_.dim + 1) / 2;
    LeafGeometry g;
    g.codes_offset = lsc_codes_offset(h->summary_size, params_.dim);
    g.rowids_offset = g.codes_offset + static_cast<uint64_t>(h->count) * cs +
        scalar_bias_bytes(h->count, params_.has_ip_bias);
    g.filter_offset =
        g.rowids_offset + static_cast<uint64_t>(h->count) * sizeof(RowId);
    g.extent_bytes = g.rowids_offset +
        static_cast<uint64_t>(h->count) * sizeof(RowId);
    return g;
}

uint64_t LocalScalarCoder::extent_bytes(uint32_t count, uint32_t summary_size,
                                        uint64_t filter_cols_bytes) const {
    // [header][summary][lo][steps][codes][ip_biases?][row_ids][filters]
    const uint32_t cs = (params_.dim + 1) / 2;
    return lsc_codes_offset(summary_size, params_.dim) +
           static_cast<uint64_t>(count) * cs +
           scalar_bias_bytes(count, params_.has_ip_bias) +
           static_cast<uint64_t>(count) * sizeof(RowId) + filter_cols_bytes;
}

uint32_t LocalScalarCoder::code_size() const {
    return (params_.dim + 1) / 2;
}

// --- build ---

void LocalScalarCoder::train(const float*, uint32_t) {
    // No global state: levels are fitted per leaf at flush time.
}

bool LocalScalarCoder::serialize_global(std::vector<uint8_t>&) const {
    return false;
}

bool LocalScalarCoder::deserialize_global(const uint8_t*, uint64_t) {
    return false;
}

void LocalScalarCoder::encode(const float*, uint8_t*, float*) {
    // Emission keeps the raw FP16 vectors; encoding happens per leaf at
    // flush time.
}

uint64_t LocalScalarCoder::flush_leaf(const LeafFlushInput& in,
                                      uint8_t* leaf_out) {
    const uint16_t dim = params_.dim;
    const uint32_t cs = code_size();
    // Fit per-leaf uniform levels from the raw FP16 vectors, then encode —
    // or, under gate-0b anchoring, reuse the matched previous-generation
    // leaf's ruler verbatim (the grid does not depend on this build's input).
    std::vector<float16_t> lo(dim), steps(dim);
    if (in.anchor_leaf) {
        const auto* alh = reinterpret_cast<const TreeLeafHeader*>(in.anchor_leaf);
        std::memcpy(lo.data(),
                    in.anchor_leaf + lsc_levels_offset(alh->summary_size),
                    dim * sizeof(float16_t));
        std::memcpy(steps.data(),
                    in.anchor_leaf + lsc_levels_offset(alh->summary_size) +
                        static_cast<uint64_t>(dim) * sizeof(float16_t),
                    dim * sizeof(float16_t));
    } else {
        std::vector<float> f32vecs(static_cast<size_t>(in.count) * dim);
        for (size_t i = 0; i < f32vecs.size(); ++i)
            f32vecs[i] = static_cast<float>(in.fp16_vecs[i]);
        fit_local_scalar_levels(f32vecs.data(), in.count, dim, lo.data(),
                                steps.data());
    }
    std::vector<uint8_t> codes(static_cast<size_t>(in.count) * cs, 0);
    std::vector<float16_t> biases(
        params_.has_ip_bias ? in.count : 0);
    std::vector<float> x(dim);
    for (uint32_t i = 0; i < in.count; ++i) {
        const float16_t* fv = in.fp16_vecs + static_cast<size_t>(i) * dim;
        for (uint16_t d = 0; d < dim; ++d) x[d] = static_cast<float>(fv[d]);
        encode_one(x.data(), dim, lo.data(), steps.data(),
                   codes.data() + static_cast<size_t>(i) * cs,
                   params_.has_ip_bias ? &biases[i] : nullptr,
                   params_.bias_is_normsq);
    }
    auto* lh = reinterpret_cast<TreeLeafHeader*>(leaf_out);
    lh->leaf_state = static_cast<uint8_t>(LeafState::CodedLocalScalar);
    std::memcpy(leaf_out + lsc_levels_offset(in.summary_size), lo.data(),
                dim * sizeof(float16_t));
    std::memcpy(leaf_out + lsc_levels_offset(in.summary_size) +
                    static_cast<uint64_t>(dim) * sizeof(float16_t),
                steps.data(), dim * sizeof(float16_t));
    uint8_t* codes_out = leaf_out + lsc_codes_offset(in.summary_size, dim);
    std::memcpy(codes_out, codes.data(),
                static_cast<size_t>(in.count) * cs);
    if (params_.has_ip_bias) {
        std::memcpy(codes_out + static_cast<uint64_t>(in.count) * cs,
                    biases.data(),
                    static_cast<size_t>(in.count) * sizeof(float16_t));
    }
    return lsc_codes_offset(in.summary_size, dim) +
           static_cast<uint64_t>(in.count) * cs +
           scalar_bias_bytes(in.count, params_.has_ip_bias);
}

// --- gate-0b: encode(decode(c)) idempotency against the leaf's own ruler ---

void LocalScalarCoder::encode_with_leaf(const uint8_t* leaf, const float* vec,
                                        uint8_t* code_out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const float16_t* lo16 = reinterpret_cast<const float16_t*>(
        leaf + lsc_levels_offset(lh->summary_size));
    const float16_t* st16 = lo16 + params_.dim;
    encode_one(vec, params_.dim, lo16, st16, code_out, nullptr, false);
}

float LocalScalarCoder::roundtrip_margin(const uint8_t* leaf,
                                         const uint8_t* before,
                                         const uint8_t* after,
                                         const float* vec) const {
    // Ruler c = round((x - lo) / step): the decision boundaries sit at
    // lo + step·(c ± 0.5). Margin = min over changed dims of |x_d - boundary|.
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const float16_t* lo16 = reinterpret_cast<const float16_t*>(
        leaf + lsc_levels_offset(lh->summary_size));
    const float16_t* st16 = lo16 + params_.dim;
    float best = 0.f;
    for (uint16_t d = 0; d < params_.dim; ++d) {
        const uint8_t byte = before[d / 2];
        const uint32_t cb = (d % 2 == 0) ? (byte & 0xF) : (byte >> 4);
        const uint8_t byte_a = after[d / 2];
        const uint32_t ca = (d % 2 == 0) ? (byte_a & 0xF) : (byte_a >> 4);
        if (cb == ca) continue;
        const float lo_d = static_cast<float>(lo16[d]);
        const float st_d = static_cast<float>(st16[d]);
        float m = std::numeric_limits<float>::max();
        if (cb > 0) m = std::min(m, std::fabs(vec[d] - (lo_d + st_d * (cb - 0.5f))));
        if (cb < 15) m = std::min(m, std::fabs(vec[d] - (lo_d + st_d * (cb + 0.5f))));
        best = std::max(best, m == std::numeric_limits<float>::max() ? 0.f : m);
    }
    return best;
}

// --- search ---

std::unique_ptr<ScanSetup> LocalScalarCoder::scan_setup(const float* query) {
    auto s = std::make_unique<Setup>();
    s->query_copy.assign(query, query + params_.dim);
    const uint32_t padded = (params_.dim + 15) / 16 * 16;
    s->a_uni.assign(padded, 0.f);
    s->i8_mode = 0;
#if defined(__ARM_FEATURE_DOTPROD) || defined(SEXTANT_HAS_AVX512_SCAN)
    {
        const int ov = scan_detail::scan_i8_override();
        if (ov > 0) s->i8_mode = ov;
        else if (ov < 0 && params_.scan_i8_mode > 0)
            s->i8_mode = params_.scan_i8_mode;
#if defined(SEXTANT_HAS_AVX512_SCAN)
        // VNNI default on x86 AVX512, mirroring scalar_lm_coder (audit
        // F9: the asymmetry left local_scalar on the float kernel by
        // default). Override 0 still selects float FMA.
        else s->i8_mode = 1;
#endif
    }
#endif
    return s;
}

void LocalScalarCoder::bind_leaf(ScanSetup& setup, const uint8_t* leaf) const {
    auto& s = static_cast<Setup&>(setup);
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const uint16_t dim = params_.dim;
    const float* query = s.query_copy.data();
    const float16_t* lo16 = reinterpret_cast<const float16_t*>(
        leaf + lsc_levels_offset(lh->summary_size));
    const float16_t* st16 = lo16 + dim;
    s.c0 = 0.f;  // local sets its own per-leaf c0 (NOT the global one)
    for (uint32_t d = 0; d < dim; ++d) {
        s.a_uni[d] = query[d] * static_cast<float>(st16[d]);
        s.c0 += query[d] * static_cast<float>(lo16[d]);
    }
    if (s.i8_mode) {
        const uint32_t padded8 = (dim + 15) / 16 * 16;
        if (s.a8.size() < padded8) s.a8.assign(padded8, 0);
        if (s.i8_mode >= 2 && s.a8_lo.size() < padded8)
            s.a8_lo.assign(padded8, 0);
        float amax = 1e-12f;
        for (uint32_t d = 0; d < dim; ++d)
            amax = std::max(amax, std::fabs(s.a_uni[d]));
        const float i8_scale = 127.0f / amax;
        s.i8_inv = 1.0f / i8_scale;
        for (uint32_t d = 0; d < dim; ++d) {
            float q = s.a_uni[d] * i8_scale;
            const int8_t hi = static_cast<int8_t>(q >= 0.f
                ? (q + 0.5f >= 127.f ? 127.f : q + 0.5f)
                : (q - 0.5f <= -127.f ? -127.f : q - 0.5f));
            s.a8[d] = hi;
            if (s.i8_mode >= 2) {
                const float r = q - static_cast<float>(hi);
                s.a8_lo[d] = static_cast<int8_t>(r >= 0.f
                    ? r * 127.f + 0.5f : r * 127.f - 0.5f);
            }
        }
    }
}

ScalarScanCtx LocalScalarCoder::make_scan_ctx(const ScanSetup& setup,
                                              const uint8_t* leaf) const {
    const auto& s = static_cast<const Setup&>(setup);
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const uint32_t count = lh->count;
    ScalarScanCtx c;
    c.codes = leaf + lsc_codes_offset(lh->summary_size, params_.dim);
    c.count = count;
    c.cs = code_size();
    // IP queries scan with a per-leaf bias block appended after the codes
    // (reconstruction shrinkage correction); it is always used when present.
    c.ip_bias = (params_.has_ip_bias
               ? reinterpret_cast<const float16_t*>(
                     c.codes + static_cast<uint64_t>(count) * c.cs)
               : nullptr);
    c.bias_is_normsq = params_.bias_is_normsq;
    c.a_uni = s.a_uni.data();
    c.c0 = s.c0;
    c.query = s.query_copy.data();
    c.dim = params_.dim;
    c.i8_mode = s.i8_mode;
    c.a8 = s.a8.data();
    c.a8_lo = s.a8_lo.data();
    c.i8_inv = s.i8_inv;
    c.slm_arith = true;   // local levels are always arithmetic (uniform)
    c.slm_shaped = false;
    c.K = 16;
    return c;
}

void LocalScalarCoder::scan_leaf(const ScanSetup& setup, const uint8_t* leaf,
                                 RawScanHeap& heap) {
    ScalarScanCtx c = make_scan_ctx(setup, leaf);
    scalar_scan_leaf(c, heap);
}

void LocalScalarCoder::scan_leaf_batch(const ScanSetup* const setups[4],
                                       const uint8_t* leaf,
                                       RawScanHeap* const heaps[4],
                                       uint32_t n) {
    ScalarScanCtx ctxs[4];
    const ScalarScanCtx* c4[4];
    for (uint32_t q = 0; q < n; ++q) {
        ctxs[q] = make_scan_ctx(*setups[q], leaf);
        c4[q] = &ctxs[q];
    }
    // The kernel touches all 4 ctx slots: pad with the last valid one
    // (its pad-row dots are computed but never pushed).
    for (uint32_t q = n; q < 4; ++q) c4[q] = c4[n - 1];
    scalar_scan_leaf_batch(c4, n, heaps);
}

uint32_t LocalScalarCoder::expand_leaf_codes(const uint8_t* leaf,
                                             uint8_t* out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    if (lh->count == 0) return 0;
    // Local levels are always arithmetic-uniform: expansion bakes the
    // identity map (raw nibbles).
    return scalar_expand_codes(
        leaf + lsc_codes_offset(lh->summary_size, params_.dim), lh->count,
        code_size(), params_.dim, false, nullptr, out);
}

void LocalScalarCoder::scan_leaf_batch_expanded(
        const ScanSetup* const setups[4], const uint8_t* leaf,
        const uint8_t* expanded_codes, uint32_t expanded_stride,
        RawScanHeap* const heaps[4], uint32_t n) {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    if (lh->count == 0) return;
    for (uint32_t q = 0; q < n; ++q) {
        const auto& s = static_cast<const Setup&>(*setups[q]);
        if (!s.i8_mode) {
            scan_leaf_batch(setups, leaf, heaps, n);
            return;
        }
    }
    ScalarScanCtx ctxs[4];
    const ScalarScanCtx* c4[4];
    for (uint32_t q = 0; q < n; ++q) {
        ctxs[q] = make_scan_ctx(*setups[q], leaf);
        ctxs[q].codes = expanded_codes;
        ctxs[q].cs = expanded_stride;
        ctxs[q].expanded = true;
        c4[q] = &ctxs[q];
    }
    for (uint32_t q = n; q < 4; ++q) c4[q] = c4[n - 1];
    scalar_scan_leaf_batch(c4, n, heaps);
}

float LocalScalarCoder::rerank(const float* query, const uint8_t* leaf,
                               uint32_t local_idx, float* scratch_decoded) {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const uint16_t dim = params_.dim;
    const float16_t* lo16 = reinterpret_cast<const float16_t*>(
        leaf + lsc_levels_offset(lh->summary_size));
    const float16_t* st16 = lo16 + dim;
    const uint8_t* code = leaf + lsc_codes_offset(lh->summary_size, dim) +
        static_cast<uint64_t>(local_idx) * ((dim + 1) / 2);
    // Per-vector IP bias, same correction as the scan.
    float16_t ls_bias = 1.f;
    if (params_.metric == MetricKind::InnerProduct && lh->count > 0) {
        const float16_t* biases = reinterpret_cast<const float16_t*>(
            leaf + lsc_codes_offset(lh->summary_size, dim) +
            static_cast<uint64_t>(lh->count) * ((dim + 1) / 2));
        ls_bias = biases[local_idx];
    }
    std::vector<float> decoded(dim);
    decode_one_with_levels(lo16, st16, code, dim, decoded.data());
    // Fold the per-vector IP bias into the decoded vector so the generic dot
    // below carries the correction (IP only; bias == 1 otherwise).
    if (ls_bias != float16_t(1.f)) {
        const float b = static_cast<float>(ls_bias);
        for (uint16_t d = 0; d < dim; ++d) decoded[d] *= b;
    }
    if (scratch_decoded)
        std::memcpy(scratch_decoded, decoded.data(), dim * sizeof(float));
    return (params_.metric == MetricKind::InnerProduct)
        ? -simd::dot_f32(query, decoded.data(), dim)
        : simd::l2sq_f32(query, decoded.data(), dim);
}

// --- mutation ---

void LocalScalarCoder::decode_one(const uint8_t* leaf, uint32_t local_idx,
                                  float* out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const float16_t* lo16 = reinterpret_cast<const float16_t*>(
        leaf + lsc_levels_offset(lh->summary_size));
    const float16_t* st16 = lo16 + params_.dim;
    const uint8_t* code = leaf +
        lsc_codes_offset(lh->summary_size, params_.dim) +
        static_cast<uint64_t>(local_idx) * code_size();
    decode_one_with_levels(lo16, st16, code, params_.dim, out);
}

void LocalScalarCoder::extract_codes(const uint8_t* leaf, uint32_t count,
                                     uint8_t* codes) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    std::memcpy(codes,
                leaf + lsc_codes_offset(lh->summary_size, params_.dim),
                static_cast<size_t>(count) * code_size());
}

LeafCoder::SplitPlan LocalScalarCoder::plan_split(const uint8_t*,
                                                  const uint8_t* codes,
                                                  const float* vecs,
                                                  uint32_t count, uint32_t) {
    (void)codes;
    SplitPlan plan;
    lloyd_split_f32(vecs, count, params_.dim, plan.group0, plan.group1,
                    plan.cent0_fp16, plan.cent1_fp16);
    return plan;
}

void LocalScalarCoder::encode_group(const GroupEncodeInput& in,
                                    uint8_t* leaf_out) {
    const uint16_t dim = params_.dim;
    const uint32_t cs = code_size();
    // Refit uniform levels per half, re-encode (the one re-fit point).
    std::vector<float16_t> lo(dim), st(dim);
    fit_local_scalar_levels(in.vecs, in.count, dim, lo.data(), st.data());
    uint8_t* ncb = leaf_out + lsc_codes_offset(in.summary_size, dim);
    for (uint32_t i = 0; i < in.count; ++i) {
        encode_one(in.vecs + static_cast<size_t>(i) * dim, dim, lo.data(),
                   st.data(), ncb + static_cast<uint64_t>(i) * cs, nullptr);
    }
    if (params_.has_ip_bias && in.src_biases) {
        float16_t* nbias = reinterpret_cast<float16_t*>(
            ncb + static_cast<uint64_t>(in.count) * cs);
        std::memcpy(nbias, in.src_biases,
                    static_cast<size_t>(in.count) * sizeof(float16_t));
    }
    // Byte-copy: the bias block can place row_ids at a 4-mod-8 offset,
    // so a typed RowId* here is UB (misaligned store).
    std::memcpy(leaf_out + lsc_codes_offset(in.summary_size, dim) +
                    static_cast<uint64_t>(in.count) * cs +
                    scalar_bias_bytes(in.count, params_.has_ip_bias),
                in.row_ids, static_cast<size_t>(in.count) * sizeof(RowId));
    auto* lh = reinterpret_cast<TreeLeafHeader*>(leaf_out);
    lh->leaf_state = static_cast<uint8_t>(LeafState::CodedLocalScalar);
    std::memcpy(leaf_out + lsc_levels_offset(in.summary_size), lo.data(),
                dim * sizeof(float16_t));
    std::memcpy(leaf_out + lsc_levels_offset(in.summary_size) +
                    static_cast<uint64_t>(dim) * sizeof(float16_t),
                st.data(), dim * sizeof(float16_t));
}

void LocalScalarCoder::append_encode(const AppendInput& in) {
    const auto* olh = reinterpret_cast<const TreeLeafHeader*>(in.old_leaf);
    const uint16_t dim = params_.dim;
    const uint32_t cs = code_size();
    const uint64_t codes_off = lsc_codes_offset(olh->summary_size, dim);
    // Preserve the leaf's levels (frozen — insert never refits).
    std::memcpy(in.new_leaf + lsc_levels_offset(olh->summary_size),
                in.old_leaf + lsc_levels_offset(olh->summary_size),
                codes_off - lsc_levels_offset(olh->summary_size));
    const float16_t* lo16 = reinterpret_cast<const float16_t*>(
        in.old_leaf + lsc_levels_offset(olh->summary_size));
    const float16_t* st16 = lo16 + dim;
    uint8_t* ncb = in.new_leaf + codes_off;
    std::memcpy(ncb, in.old_leaf + codes_off,
                static_cast<size_t>(in.old_count) * cs);
    float16_t* nbias = nullptr;
    if (params_.has_ip_bias) {
        nbias = reinterpret_cast<float16_t*>(
            ncb + static_cast<uint64_t>(in.new_count) * cs);
        std::memcpy(nbias,
                    in.old_leaf + codes_off +
                        static_cast<uint64_t>(in.old_count) * cs,
                    static_cast<size_t>(in.old_count) * sizeof(float16_t));
    }
    for (uint32_t ai = 0; ai < in.n_vecs; ++ai)
        encode_one(in.vecs[ai], dim, lo16, st16,
                   ncb + static_cast<uint64_t>(in.old_count + ai) * cs,
                   nbias ? &nbias[in.old_count + ai] : nullptr,
                   params_.bias_is_normsq);
}

}  // namespace sextant::tree
