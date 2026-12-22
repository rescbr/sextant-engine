#include "scalar_lm_coder.hpp"

#include "coder_util.hpp"
#include "quant/scalar_lloydmax_quantizer.hpp"
#include "simd/simd_kernels.hpp"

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

struct ScalarLmCoder::Setup : public ScanSetup {
    // Per-query global-ruler transform (a_d = q_d·step_d, zero-padded to the
    // 16-dim kernel width) + additive constant c0 = Σ q_d·lo_d.
    std::vector<float> a_uni;
    float c0 = 0.f;
    std::vector<float> query_copy;
    // i8 SDOT operands (mode 1/2).
    std::vector<int8_t> a8, a8_lo;
    float i8_inv = 0.f;
    int i8_mode = 0;
    // Fused arithmetic rerank (uniform/shape, 4-bit, L2sq):
    // dist = rr_a + Σ rr_b[d]·gu8[c_d] + Σ rr_c[d]·gu8[c_d]²
    // with gu8 the same u8 shape table the scan kernel shuffles (identity
    // nibbles for uniform). Empty arrays = not usable (fallback path).
    bool rr_ready = false;
    float rr_a = 0.f;
    std::vector<float> rr_b, rr_c;   // zero-padded to 16-dim width
    std::vector<uint8_t> rr_gu8;     // 16-byte pshufb table
    std::vector<float> rr_g;         // K floats (scalar tail)
};

ScalarLmCoder::ScalarLmCoder(LevelPolicy policy, const CoderParams& params)
    : policy_(policy), params_(params),
      quantizer_(std::make_unique<ScalarLloydMaxQuantizer>(
          params.metric, params.dim, params.pq_bits)) {}

ScalarLmCoder::~ScalarLmCoder() = default;

std::string ScalarLmCoder::family_name() const {
    switch (policy_) {
        case LevelPolicy::Uniform: return "scalar_uniform";
        case LevelPolicy::Shape: return "scalar_shape";
        default: return "scalar_lloydmax";
    }
}

LeafGeometry ScalarLmCoder::geometry(const TreeLeafHeader* h) const {
    const uint32_t cs = quantizer_->code_size();
    LeafGeometry g;
    g.codes_offset = leaf_codes_offset(h->summary_size);
    g.rowids_offset = scalar_rowids_offset(h->summary_size, h->count, cs,
                                           params_.has_ip_bias);
    g.filter_offset =
        g.rowids_offset + static_cast<uint64_t>(h->count) * sizeof(RowId);
    g.extent_bytes = g.rowids_offset +
        static_cast<uint64_t>(h->count) * sizeof(RowId);
    return g;
}

uint64_t ScalarLmCoder::extent_bytes(uint32_t count, uint32_t summary_size,
                                     uint64_t filter_cols_bytes) const {
    // Flat packed-nibble layout: [header][summary][codes][ip_biases?]
    // [row_ids][filters].
    const uint64_t codes_bytes =
        static_cast<uint64_t>(count) * quantizer_->code_size();
    const uint64_t bias_bytes = scalar_bias_bytes(count, params_.has_ip_bias);
    const uint64_t rowids_bytes =
        static_cast<uint64_t>(count) * sizeof(RowId);
    return leaf_codes_offset(summary_size) + codes_bytes + bias_bytes +
           rowids_bytes + filter_cols_bytes;
}

uint32_t ScalarLmCoder::code_size() const {
    return quantizer_->code_size();
}

void ScalarLmCoder::set_train_threads(uint32_t t) {
    quantizer_->set_train_threads(t);
}

void ScalarLmCoder::train(const float* sample, uint32_t n) {
    switch (policy_) {
        case LevelPolicy::Uniform: quantizer_->train_uniform(sample, n); break;
        case LevelPolicy::Shape: quantizer_->train_shape(sample, n); break;
        default: quantizer_->train(sample, n); break;
    }
}

bool ScalarLmCoder::train_from_histogram(const MarginalHistogram& h) {
    switch (policy_) {
        case LevelPolicy::Shape:
            quantizer_->train_shape_from_histogram(h);
            break;
        case LevelPolicy::LloydMax:
            quantizer_->train_from_histogram(h);
            break;
        default:
            // scalar_uniform's σ-ruler needs mean/variance, which a
            // two-moment accumulation would give — not wired (not a
            // candidate for the codes-only regime).
            return false;
    }
    return true;
}

bool ScalarLmCoder::serialize_global(std::vector<uint8_t>& out) const {
    quantizer_->serialize(out);
    return true;
}

bool ScalarLmCoder::deserialize_global(const uint8_t* data, uint64_t size) {
    quantizer_->deserialize(data, static_cast<size_t>(size));
    return true;
}

void ScalarLmCoder::encode(const float* vec, uint8_t* code_out,
                           float* ip_bias_out) {
    quantizer_->encode(vec, code_out);
    if (ip_bias_out) {
        std::vector<float> dec(params_.dim);
        quantizer_->decode(code_out, dec.data());
        double sxh = 0;
        for (uint16_t d = 0; d < params_.dim; ++d) {
            sxh += static_cast<double>(dec[d]) * dec[d];
        }
        if (params_.bias_is_normsq) {
            // L2 serving: bias is ||x_hat||^2 — sweep ranks by decoded
            // distance minus the query constant (see ScalarScanCtx).
            *ip_bias_out = float16_t(std::min(sxh, 65504.0));
        } else {
            // bias = ||x||/||x_hat||: cancels the per-vector reconstruction
            // norm shrinkage in the IP scan ordering.
            double sx = 0;
            for (uint16_t d = 0; d < params_.dim; ++d) {
                sx += static_cast<double>(vec[d]) * vec[d];
            }
            const float nx = static_cast<float>(std::sqrt(sx));
            const float nxh = static_cast<float>(
                std::sqrt(std::max(sxh, 1e-30)));
            *ip_bias_out = float16_t(nx / nxh);
        }
    }
}

uint64_t ScalarLmCoder::flush_leaf(const LeafFlushInput& in,
                                   uint8_t* leaf_out) {
    const uint32_t cs = quantizer_->code_size();
    uint8_t* codes_out = leaf_out + leaf_codes_offset(in.summary_size);
    std::memcpy(codes_out, in.codes,
                static_cast<size_t>(in.count) * cs);
    if (params_.has_ip_bias && in.ip_biases) {
        std::memcpy(codes_out + static_cast<uint64_t>(in.count) * cs,
                    in.ip_biases,
                    static_cast<size_t>(in.count) * sizeof(float16_t));
    }
    return scalar_rowids_offset(in.summary_size, in.count, cs,
                                params_.has_ip_bias);
}

// --- gate-0b: encode(decode(c)) idempotency + global-grid anchoring ---

void ScalarLmCoder::encode_with_leaf(const uint8_t*, const float* vec,
                                     uint8_t* code_out) const {
    // The grid is GLOBAL (one level table per tree), so the leaf plays no
    // role: this is exactly the build's encode() path.
    quantizer_->encode(vec, code_out);
}

float ScalarLmCoder::roundtrip_margin(const uint8_t*, const uint8_t* before,
                                      const uint8_t* after,
                                      const float* vec) const {
    // Per dim d the decoded coordinate IS a level value; the distance to the
    // nearest boundary that would flip its code is |level - boundary|. For
    // scalar_shape the levels are rebuilt from (lo, step, f), so the decoded
    // value need not be bit-identical to levels_[d*K+c] — report the
    // smallest |vec[d] - bounds[d][i]| over the dims whose nibble changed.
    const uint32_t K = quantizer_->K();
    const uint16_t dim = params_.dim;
    const bool b4 = quantizer_->bits() == 4;
    const float* bd = quantizer_->bounds();
    float best = 0.f;
    for (uint16_t d = 0; d < dim; ++d) {
        const uint32_t cb = b4 ? ((d % 2 == 0) ? (before[d / 2] & 0xF)
                                               : (before[d / 2] >> 4))
                               : before[d];
        const uint32_t ca = b4 ? ((d % 2 == 0) ? (after[d / 2] & 0xF)
                                               : (after[d / 2] >> 4))
                               : after[d];
        if (cb == ca) continue;
        // Nearest boundary to the decoded coordinate among the two that
        // bracket the ORIGINAL code's level.
        const float* bdd = bd + static_cast<size_t>(d) * (K - 1);
        float m = std::numeric_limits<float>::max();
        if (cb > 0) m = std::min(m, std::fabs(vec[d] - bdd[cb - 1]));
        if (cb < K - 1) m = std::min(m, std::fabs(vec[d] - bdd[cb]));
        best = std::max(best, m == std::numeric_limits<float>::max() ? 0.f : m);
    }
    return best;
}

bool ScalarLmCoder::anchor_global_quantizer(const LeafCoder& prev) {
    const auto* p = dynamic_cast<const ScalarLmCoder*>(&prev);
    if (!p || p->quantizer_->K() != quantizer_->K() ||
        p->params_.dim != params_.dim)
        return false;
    std::vector<uint8_t> blob;
    p->quantizer_->serialize(blob);
    quantizer_->deserialize(blob.data(), blob.size());
    return true;
}

std::unique_ptr<ScanSetup> ScalarLmCoder::scan_setup(const float* query) {
    auto s = std::make_unique<Setup>();
    s->query_copy.assign(query, query + params_.dim);
    const uint32_t dim = params_.dim;
    const bool slm_arith = quantizer_->arithmetic_scan();
    [[maybe_unused]] const bool slm_shaped = slm_arith && !quantizer_->is_uniform();
    if (slm_arith) {
        // Zero-pad a_uni to the 16-dim kernel width: tail dims read garbage
        // nibbles but multiply by 0. c0 = Σ q_d·lo_d — NOT droppable once the
        // per-vector IP bias multiplies the score.
        const uint32_t padded = (dim + 15) / 16 * 16;
        s->a_uni.assign(padded, 0.f);
        const float* steps = quantizer_->steps();
        const float* levels0 = quantizer_->levels();
        for (uint32_t d = 0; d < dim; ++d) {
            s->a_uni[d] = query[d] * steps[d];
            s->c0 += query[d] * levels0[d];
        }
        // Fused rerank tables (L2sq, 4-bit): level_d[k] = L0_d + step_d·g[k]
        // with L0_d = levels[d·K] (lo + step·g[0]) and g = f − f[0] for
        // shape (u8-quantized at the scan's own scale), identity for
        // uniform. A/B/C absorb the table scale.
        const uint32_t K = quantizer_->K();
        if (K == 16 && params_.metric == MetricKind::L2Sq) {
            const bool shaped = !quantizer_->is_uniform();
            const float* f = shaped ? quantizer_->shape() : nullptr;
            s->rr_g.assign(K, 0.f);
            s->rr_gu8.assign(K, 0);
            float sg = 1.f;  // g = gu8 / sg
            if (shaped) {
                float gmin = f[0], gmax = f[0];
                for (uint32_t k = 0; k < K; ++k) {
                    gmin = std::min(gmin, f[k]);
                    gmax = std::max(gmax, f[k]);
                }
                sg = gmax > gmin ? 255.f / (gmax - gmin) : 1.f;
            }
            for (uint32_t k = 0; k < K; ++k) {
                // Match the scan's table exactly: shape_u8 is the affine
                // u8 map of f; identity nibbles for uniform.
                const float gu = shaped
                    ? static_cast<float>(quantizer_->shape_u8()[k])
                    : static_cast<float>(k);
                s->rr_g[k] = gu / sg;
                s->rr_gu8[k] = static_cast<uint8_t>(gu);
            }
            const uint32_t padded = (dim + 15) / 16 * 16;
            s->rr_b.assign(padded, 0.f);
            s->rr_c.assign(padded, 0.f);
            for (uint32_t d = 0; d < dim; ++d) {
                const float u = query[d] - levels0[d * K];
                const float gscale = 1.f / sg;
                s->rr_a += u * u;
                s->rr_b[d] = -2.f * u * steps[d] * gscale;
                s->rr_c[d] = steps[d] * steps[d] * gscale * gscale;
            }
            s->rr_ready = true;
        }
    }
    // i8 scan-kernel selection: thread-local override, else the coder
    // param, else the AVX512 VNNI default below.
    s->i8_mode = 0;
#if defined(__ARM_FEATURE_DOTPROD) || defined(SEXTANT_HAS_AVX512_SCAN)
    if (slm_arith) {  // uniform AND shared-shape (kernel shuffles fu8)
        const int ov = scan_detail::scan_i8_override();
        if (ov > 0) s->i8_mode = ov;
        else if (ov == 0) {}  // explicit float FMA requested
        else if (params_.scan_i8_mode > 0)
            s->i8_mode = params_.scan_i8_mode;
#if defined(SEXTANT_HAS_AVX512_SCAN)
        // VNNI default on x86 AVX512: +33% scan throughput at f=0.05,
        // +62% at f=0.25, recall identical to 4 decimals (cohere-10m
        // shape; the float fused rerank corrects the shortlist anyway).
        // Override 0 selects the float kernel.
        else s->i8_mode = 1;
#elif defined(__ARM_FEATURE_DOTPROD)
        // Same auto-default on DotProd ARM (measured on Neoverse-V2,
        // 2026-09-17, identical index files): culturaX-2.9M f=0.1
        // 60.6 -> 273.6 QPS; f=1.0 6.25 -> 67.5 QPS; cohere-10M f=0.1
        // 24.0 -> 164.0 QPS; f=1.0 2.51 -> 30.4 QPS. Recall unchanged
        // (the SDOT nibble kernel is integer-exact for the unshaped
        // path and the shaped path runs through the g-mapped tables —
        // same values the float kernel sees).
        else s->i8_mode = 1;
#endif
    }
#endif
    // i8 operand prep: a8[d] = clamp(round(a_d · s)), s = 127/amax.
    if (s->i8_mode) {
        const uint32_t dim = params_.dim;
        const uint32_t padded8 = (dim + 15) / 16 * 16;
        s->a8.assign(padded8, 0);
        if (s->i8_mode >= 2) s->a8_lo.assign(padded8, 0);
        float amax = 1e-12f;
        for (uint32_t d = 0; d < dim; ++d)
            amax = std::max(amax, std::fabs(s->a_uni[d]));
        const float i8_scale = 127.0f / amax;
        s->i8_inv = 1.0f / i8_scale;
        for (uint32_t d = 0; d < dim; ++d) {
            float q = s->a_uni[d] * i8_scale;
            const int8_t hi = static_cast<int8_t>(q >= 0.f
                ? (q + 0.5f >= 127.f ? 127.f : q + 0.5f)
                : (q - 0.5f <= -127.f ? -127.f : q - 0.5f));
            s->a8[d] = hi;
            if (s->i8_mode >= 2) {
                const float r = q - static_cast<float>(hi);
                s->a8_lo[d] = static_cast<int8_t>(r >= 0.f
                    ? r * 127.f + 0.5f : r * 127.f - 0.5f);
            }
        }
        // Shared-shape affine correction: the kernel multiplies by
        // fu8[k] = round((f[k]-fmin)·S), so the true dot contribution
        // Σ a_d·f[c_d] = fmin·Σa_d + (1/S)·Σ a_d·fu8[c_d]. Fold fmin·Σa_d
        // into c0 and 1/S into i8_inv.
        if (slm_shaped) {
            const uint32_t K = quantizer_->K();
            const float* f = quantizer_->shape();
            float fmin = f[0], fmax = f[0];
            for (uint32_t k = 0; k < K; ++k) {
                fmin = std::min(fmin, f[k]);
                fmax = std::max(fmax, f[k]);
            }
            const float S = fmax > fmin ? 255.f / (fmax - fmin) : 1.f;
            float sum_a = 0.f;
            for (uint32_t d = 0; d < params_.dim; ++d)
                sum_a += s->a_uni[d];
            s->c0 += fmin * sum_a;
            s->i8_inv /= S;
        }
    }
    return s;
}

void ScalarLmCoder::bind_leaf(ScanSetup&, const uint8_t*) const {}

ScalarScanCtx ScalarLmCoder::make_scan_ctx(const ScanSetup& setup,
                                            const uint8_t* leaf) const {
    const auto& s = static_cast<const Setup&>(setup);
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const uint32_t count = lh->count;
    ScalarScanCtx c;
    c.codes = leaf + leaf_codes_offset(lh->summary_size);
    c.count = count;
    c.cs = quantizer_->code_size();
    // Bias block appended after the codes: IP keeps the reconstruction
    // shrinkage ratio, L2 carries ||x||^2 (bias_is_normsq). Always used
    // when present.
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
    c.slm_arith = quantizer_->arithmetic_scan();
    c.slm_shaped = c.slm_arith && !quantizer_->is_uniform();
    c.levels = quantizer_->levels();
    c.K = quantizer_->K();
    c.shape_u8 = quantizer_->shape_u8();
    c.shape_f32 = quantizer_->shape();
    return c;
}

void ScalarLmCoder::scan_leaf(const ScanSetup& setup, const uint8_t* leaf,
                              RawScanHeap& heap) {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    if (lh->count == 0) return;
    scalar_scan_leaf(make_scan_ctx(setup, leaf), heap);
}

void ScalarLmCoder::scan_leaf_batch(const ScanSetup* const setups[4],
                                    const uint8_t* leaf,
                                    RawScanHeap* const heaps[4], uint32_t n) {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    if (lh->count == 0) return;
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

uint32_t ScalarLmCoder::expand_leaf_codes(const uint8_t* leaf,
                                          uint8_t* out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    if (lh->count == 0) return 0;
    const bool shaped =
        quantizer_->arithmetic_scan() && !quantizer_->is_uniform();
    return scalar_expand_codes(
        leaf + leaf_codes_offset(lh->summary_size), lh->count,
        quantizer_->code_size(), params_.dim, shaped,
        shaped ? quantizer_->shape_u8() : nullptr, out);
}

void ScalarLmCoder::scan_leaf_batch_expanded(
        const ScanSetup* const setups[4], const uint8_t* leaf,
        const uint8_t* expanded_codes, uint32_t expanded_stride,
        RawScanHeap* const heaps[4], uint32_t n) {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    if (lh->count == 0) return;
    // The expanded kernel is i8-only; any non-i8 setup (or shape mismatch
    // vs the baked g-map) takes the packed path — identical results.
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
        // Swap in the staged rows; ip_bias keeps addressing the PACKED
        // leaf (make_scan_ctx computed it before this override).
        ctxs[q].codes = expanded_codes;
        ctxs[q].cs = expanded_stride;
        ctxs[q].expanded = true;
        c4[q] = &ctxs[q];
    }
    for (uint32_t q = n; q < 4; ++q) c4[q] = c4[n - 1];
    scalar_scan_leaf_batch(c4, n, heaps);
}

float ScalarLmCoder::rerank(const float* query, const ScanSetup& setup,
                            const uint8_t* leaf, uint32_t local_idx,
                            float* scratch_decoded) {
    // Arithmetic families (uniform/shape, 4-bit, L2sq): fused shuffle-dot
    // rerank from per-query tables — no decode gather (profiled at 20% of
    // batch CPU as decode+l2sq before this path).
    const auto& s = static_cast<const Setup&>(setup);
    if (s.rr_ready) {
        const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
        const uint32_t cs = quantizer_->code_size();
        const uint8_t* code_ptr =
            leaf + leaf_codes_offset(lh->summary_size) +
            static_cast<uint64_t>(local_idx) * cs;
        return coders::scalar_arith_dist1(code_ptr, params_.dim, cs,
                                          s.rr_a, s.rr_b.data(),
                                          s.rr_c.data(), s.rr_gu8.data(),
                                          s.rr_g.data());
    }
    return rerank(query, leaf, local_idx, scratch_decoded);
}

float ScalarLmCoder::rerank(const float* query, const uint8_t* leaf,
                            uint32_t local_idx, float* scratch_decoded) {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    const uint32_t slm_cs = quantizer_->code_size();
    const uint8_t* code_ptr = leaf + leaf_codes_offset(lh->summary_size) +
        static_cast<uint64_t>(local_idx) * slm_cs;
    if (params_.metric == MetricKind::InnerProduct) {
        // Dispatcher: SVE2 gather-dot on c4a, NEON decode-dot elsewhere.
        float dot = simd::scalar_dot_u4_sve2(
            query, quantizer_->levels(), code_ptr, params_.dim,
            quantizer_->K());
        // Apply the leaf's per-vector IP bias (same correction as the scan).
        if (lh->count > 0) {
            const float16_t* bias = reinterpret_cast<const float16_t*>(
                leaf + leaf_codes_offset(lh->summary_size) +
                static_cast<uint64_t>(lh->count) * slm_cs);
            dot *= static_cast<float>(bias[local_idx]);
        }
        return -dot;
    }
    std::vector<float> dec(params_.dim);
    quantizer_->decode(code_ptr, dec.data());
    if (scratch_decoded)
        std::memcpy(scratch_decoded, dec.data(), params_.dim * sizeof(float));
    return simd::l2sq_f32(query, dec.data(), params_.dim);
}

void ScalarLmCoder::decode_one(const uint8_t* leaf, uint32_t local_idx,
                               float* out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    quantizer_->decode(
        leaf + leaf_codes_offset(lh->summary_size) +
            static_cast<uint64_t>(local_idx) * quantizer_->code_size(),
        out);
}

void ScalarLmCoder::extract_codes(const uint8_t* leaf, uint32_t count,
                                  uint8_t* codes) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf);
    std::memcpy(codes, leaf + leaf_codes_offset(lh->summary_size),
                static_cast<size_t>(count) * quantizer_->code_size());
}

LeafCoder::SplitPlan ScalarLmCoder::plan_split(const uint8_t*,
                                               const uint8_t* codes,
                                               const float* vecs,
                                               uint32_t count, uint32_t) {
    (void)codes;  // vecs are pre-decoded by the caller (split_leaf_)
    SplitPlan plan;
    lloyd_split_f32(vecs, count, params_.dim, plan.group0, plan.group1,
                    plan.cent0_fp16, plan.cent1_fp16);
    return plan;
}

void ScalarLmCoder::encode_group(const GroupEncodeInput& in,
                                 uint8_t* leaf_out) {
    // Flat packed-nibble layout: codes, then IP biases (InnerProduct only),
    // then row_ids. No blocks.
    const uint32_t cs = quantizer_->code_size();
    uint8_t* ncb = leaf_out + leaf_codes_offset(in.summary_size);
    std::memcpy(ncb, in.src_codes, static_cast<size_t>(in.count) * cs);
    if (params_.has_ip_bias && in.src_biases) {
        float16_t* nbias = reinterpret_cast<float16_t*>(
            ncb + static_cast<uint64_t>(in.count) * cs);
        std::memcpy(nbias, in.src_biases,
                    static_cast<size_t>(in.count) * sizeof(float16_t));
    }
    // Byte-copy: the bias block can place row_ids at a 4-mod-8 offset,
    // so a typed RowId* here is UB (misaligned store).
    std::memcpy(leaf_out + scalar_rowids_offset(in.summary_size, in.count,
                                               cs, params_.has_ip_bias),
                in.row_ids, static_cast<size_t>(in.count) * sizeof(RowId));
}

void ScalarLmCoder::compact(const uint8_t* leaf_in, const uint32_t* keep_idx,
                            uint32_t keep_count, uint8_t* leaf_out) {
    // Flat packed-nibble layout: a code row is a plain gather; the frozen
    // global quantizer state is untouched (gate 0b bit-exactness).
    const auto* olh = reinterpret_cast<const TreeLeafHeader*>(leaf_in);
    const uint32_t cs = quantizer_->code_size();
    const uint32_t summary_size = olh->summary_size;
    uint8_t* ncb = leaf_out + leaf_codes_offset(summary_size);
    const uint8_t* ocb = leaf_in + leaf_codes_offset(summary_size);
    for (uint32_t i = 0; i < keep_count; ++i)
        std::memcpy(ncb + static_cast<uint64_t>(i) * cs,
                    ocb + static_cast<uint64_t>(keep_idx[i]) * cs, cs);
    if (params_.has_ip_bias) {
        float16_t* nbias = reinterpret_cast<float16_t*>(
            ncb + static_cast<uint64_t>(keep_count) * cs);
        const float16_t* obias = reinterpret_cast<const float16_t*>(
            ocb + static_cast<uint64_t>(olh->count) * cs);
        for (uint32_t i = 0; i < keep_count; ++i)
            nbias[i] = obias[keep_idx[i]];
    }
}

void ScalarLmCoder::append_encode(const AppendInput& in) {
    const auto* olh = reinterpret_cast<const TreeLeafHeader*>(in.old_leaf);
    const uint32_t cs = quantizer_->code_size();
    uint8_t* ncb = in.new_leaf + leaf_codes_offset(olh->summary_size);
    std::memcpy(ncb, in.old_leaf + leaf_codes_offset(olh->summary_size),
                static_cast<size_t>(in.old_count) * cs);
    float16_t* nbias = nullptr;
    if (params_.has_ip_bias) {
        nbias = reinterpret_cast<float16_t*>(
            ncb + static_cast<uint64_t>(in.new_count) * cs);
        std::memcpy(nbias,
                    in.old_leaf + leaf_codes_offset(olh->summary_size) +
                        static_cast<uint64_t>(in.old_count) * cs,
                    static_cast<size_t>(in.old_count) * sizeof(float16_t));
    }
    std::vector<float> dec(params_.has_ip_bias ? params_.dim : 0);
    for (uint32_t ai = 0; ai < in.n_vecs; ++ai) {
        uint8_t* dst = ncb + static_cast<uint64_t>(in.old_count + ai) * cs;
        quantizer_->encode(in.vecs[ai], dst);
        if (params_.has_ip_bias) {
            quantizer_->decode(dst, dec.data());
            const float* xv = in.vecs[ai];
            double sxh = 0;
            for (uint16_t d = 0; d < params_.dim; ++d) {
                sxh += static_cast<double>(dec[d]) * dec[d];
            }
            if (params_.bias_is_normsq) {
                nbias[in.old_count + ai] =
                    float16_t(std::min(sxh, 65504.0));
            } else {
                double sx = 0;
                for (uint16_t d = 0; d < params_.dim; ++d) {
                    sx += static_cast<double>(xv[d]) * xv[d];
                }
                const float nx = static_cast<float>(std::sqrt(sx));
                const float nxh = static_cast<float>(
                    std::sqrt(std::max(sxh, 1e-30)));
                nbias[in.old_count + ai] = float16_t(nx / nxh);
            }
        }
    }
}

}  // namespace sextant::tree
