#include "plane.hpp"

#include "sextant/types.hpp"
#include "util/fp16.hpp"
#include "simd_kernels.hpp"

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace sextant::tree {

namespace {

constexpr uint32_t kPlaneMagic = 0x314C5053u;  // 'SPL1'
constexpr uint32_t kPlaneVersion = 1;
constexpr uint32_t kVecsPerBlock = 32;
constexpr uint8_t kFlagAlpha = 1;
constexpr uint8_t kFlagV2Layout = 2;

#pragma pack(push, 1)
struct PlaneHeaderDisk {
    uint32_t magic;
    uint32_t version;
    uint8_t  encoding;
    uint8_t  flags;      // bit0: alpha present; bit1: v2 layout (blocks in leaf extents)
    uint16_t rank;
    uint32_t dim;
    uint64_t basis_off, basis_bytes;
    uint64_t mean_off, mean_bytes;
    uint64_t codebook_off, codebook_bytes;
    uint64_t alpha_off, alpha_bytes;
    uint64_t blocks_off, blocks_bytes;
    uint64_t n_blocks;
    uint64_t reserved[3];  // fill to 128 bytes
};
#pragma pack(pop)
static_assert(sizeof(PlaneHeaderDisk) == 128, "plane header must be 128 B");

uint32_t fs_segments(PlaneEncoding enc, uint16_t rank) {
    return enc == PlaneEncoding::B1G ? rank / 4 : rank;
}

uint32_t block_bytes_for(const PlaneMeta& m) {
    // Both encodings are FastScan [m][16] nibble-interleaved:
    // u4lm m = rank, b1g m = rank/4 (sign nibbles). 64/16 B per vec.
    if (m.encoding == PlaneEncoding::B1G) return (m.rank / 4) * 16;
    return m.rank * 16;
}

}  // namespace

uint32_t PlaneMeta::bytes_per_vec() const {
    switch (encoding) {
        case PlaneEncoding::U4LM:    return (rank * 4 + 7) / 8;
        case PlaneEncoding::B1G:     return (rank + 7) / 8;
        case PlaneEncoding::U4LM_PV: return (rank * 4 + 7) / 8 + 2;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// PlaneWriter
// ---------------------------------------------------------------------------

void PlaneWriter::train(const float* base, uint32_t n, uint32_t dim,
                        const Config& cfg) {
    meta_ = PlaneMeta{};
    meta_.encoding = cfg.encoding;
    meta_.rank = cfg.rank;
    meta_.dim = dim;
    cfg_ = cfg;
    block_bytes_ = block_bytes_for(meta_);

    const uint32_t R = cfg.rank;
    const uint32_t SAMPLE = std::min<uint32_t>(cfg.train_rows, n);
    // Spread-sampled training rows (clustered-order prefixes train on a
    // single cluster — the dbpedia lesson: -12pp containment).
    const uint32_t stride = std::max(1u, n / SAMPLE);

    mean_.assign(dim, 0.0);
    for (uint32_t i = 0; i < SAMPLE; ++i)
        for (uint32_t d = 0; d < dim; ++d)
            mean_[d] += base[static_cast<size_t>(i) * stride * dim + d] / SAMPLE;
    std::vector<double> cov(static_cast<size_t>(dim) * dim, 0.0);
    for (uint32_t i = 0; i < SAMPLE; ++i) {
        const float* v = &base[static_cast<size_t>(i) * stride * dim];
        for (uint32_t r = 0; r < dim; ++r) {
            const double vr = v[r] - mean_[r];
            for (uint32_t c = r; c < dim; ++c)
                cov[static_cast<size_t>(r) * dim + c] +=
                    vr * (v[c] - mean_[c]) / SAMPLE;
        }
    }
    for (uint32_t r = 0; r < dim; ++r)
        for (uint32_t c = 0; c < r; ++c)
            cov[static_cast<size_t>(r) * dim + c] =
                cov[static_cast<size_t>(c) * dim + r];

    std::vector<std::vector<double>> basis(R);
    std::vector<double> resid = cov;
    for (uint32_t e = 0; e < R; ++e) {
        std::vector<double> v(dim, 1.0 / std::sqrt((double)dim));
        for (int it = 0; it < 40; ++it) {
            std::vector<double> w(dim, 0.0);
            for (uint32_t r = 0; r < dim; ++r) {
                double acc = 0;
                for (uint32_t c = 0; c < dim; ++c)
                    acc += resid[static_cast<size_t>(r) * dim + c] * v[c];
                w[r] = acc;
            }
            double nrm = 1e-30;
            for (uint32_t d = 0; d < dim; ++d) nrm += w[d] * w[d];
            nrm = std::sqrt(nrm);
            for (uint32_t d = 0; d < dim; ++d) v[d] = w[d] / nrm;
        }
        basis[e] = v;
        double lambda = 0;
        for (uint32_t r = 0; r < dim; ++r)
            for (uint32_t c = 0; c < dim; ++c)
                lambda += v[r] * resid[static_cast<size_t>(r) * dim + c] * v[c];
        for (uint32_t r = 0; r < dim; ++r)
            for (uint32_t c = 0; c < dim; ++c)
                resid[static_cast<size_t>(r) * dim + c] -= lambda * v[r] * v[c];
    }

    basis_t_.assign(static_cast<size_t>(dim) * R, 0.0f);
    for (uint32_t d = 0; d < dim; ++d)
        for (uint32_t e = 0; e < R; ++e)
            basis_t_[static_cast<size_t>(d) * R + e] =
                static_cast<float>(basis[e][d]);

    // --- codebook training on the projected sample ---
    std::vector<float> proj(static_cast<size_t>(SAMPLE) * R);
    for (uint32_t i = 0; i < SAMPLE; ++i) {
        const float* v = &base[static_cast<size_t>(i) * stride * dim];
        float* out = &proj[static_cast<size_t>(i) * R];
        for (uint32_t e = 0; e < R; ++e) out[e] = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const float vd = v[d] - static_cast<float>(mean_[d]);
            const float* brow = &basis_t_[static_cast<size_t>(d) * R];
            for (uint32_t e = 0; e < R; ++e) out[e] += vd * brow[e];
        }
    }
    std::vector<float> vmin(R, std::numeric_limits<float>::max());
    std::vector<float> vmax(R, std::numeric_limits<float>::lowest());
    std::vector<double> vabs(R, 0.0);
    for (uint32_t i = 0; i < SAMPLE; ++i)
        for (uint32_t e = 0; e < R; ++e) {
            const float x = proj[static_cast<size_t>(i) * R + e];
            vmin[e] = std::min(vmin[e], x);
            vmax[e] = std::max(vmax[e], x);
            vabs[e] += std::fabs(x);
        }
    for (uint32_t e = 0; e < R; ++e) vabs[e] /= SAMPLE;

    if (meta_.encoding == PlaneEncoding::B1G) {
        codebook_.assign(R, 0.0f);
        for (uint32_t e = 0; e < R; ++e)
            codebook_[e] = static_cast<float>(vabs[e]);
        return;
    }

    // Lloyd-Max per-dim (histogram iteration), u4lm / u4lm_pv.
    const uint32_t LV = 16;
    codebook_.assign(static_cast<size_t>(R) * LV, 0.0f);
    const int HB = static_cast<int>(cfg.lm_hist_bins);
    std::vector<float> hist(static_cast<size_t>(HB) * R, 0.0f);
    for (uint32_t e = 0; e < R; ++e) {
        const float lo = vmin[e], hi = vmax[e];
        const float span = std::max(1e-9f, hi - lo);
        for (uint32_t i = 0; i < SAMPLE; ++i) {
            const float t =
                (proj[static_cast<size_t>(i) * R + e] - lo) / span;
            const int b = static_cast<int>(t * HB);
            hist[static_cast<size_t>(e) * HB + std::clamp(b, 0, HB - 1)] += 1;
        }
    }
    for (uint32_t e = 0; e < R; ++e) {
        float* cent = &codebook_[static_cast<size_t>(e) * LV];
        const float lo = vmin[e], hi = vmax[e];
        for (uint32_t c = 0; c < LV; ++c)
            cent[c] = lo + (c + 0.5f) * (hi - lo) / LV;
        for (uint32_t it = 0; it < cfg.lm_iters; ++it) {
            double cs[LV], cw[LV];
            std::memset(cs, 0, sizeof(cs));
            std::memset(cw, 0, sizeof(cw));
            for (int b = 0; b < HB; ++b) {
                const float w = hist[static_cast<size_t>(e) * HB + b];
                if (w <= 0) continue;
                const float x = lo + (b + 0.5f) * (hi - lo) / HB;
                uint32_t best = 0;
                float bd = std::numeric_limits<float>::max();
                for (uint32_t c = 0; c < LV; ++c) {
                    const float d = std::fabs(x - cent[c]);
                    if (d < bd) { bd = d; best = c; }
                }
                cs[best] += static_cast<double>(w) * x;
                cw[best] += static_cast<double>(w);
            }
            for (uint32_t c = 0; c < LV; ++c)
                if (cw[c] > 0) cent[c] = static_cast<float>(cs[c] / cw[c]);
        }
    }
}

uint32_t PlaneWriter::encode_dim_(float v, uint32_t e) const {
    if (meta_.encoding == PlaneEncoding::B1G) return v >= 0 ? 1 : 0;
    const float* cent = &codebook_[static_cast<size_t>(e) * 16];
    uint32_t best = 0;
    float bd = std::numeric_limits<float>::max();
    for (uint32_t c = 0; c < 16; ++c) {
        const float d = std::fabs(v - cent[c]);
        if (d < bd) { bd = d; best = c; }
    }
    return best;
}

float PlaneWriter::decode_dim_(uint32_t code, uint32_t e) const {
    if (meta_.encoding == PlaneEncoding::B1G)
        return (code ? codebook_[e] : -codebook_[e]);
    return codebook_[static_cast<size_t>(e) * 16 + code];
}

void PlaneWriter::prepare(uint32_t n_leaves) { leaves_.resize(n_leaves); }

void PlaneWriter::transfer_leaf(uint32_t cluster, uint32_t leaf_id) {
    if (spill_fd_ >= 0) {
        // Spill mode (layout-v1 streaming build): append the flushed leaf's
        // blocks (+ pv alphas) to the temp file and free the staging state
        // immediately — RAM stays O(one in-flight cluster) instead of
        // Θ(n_leaves) blocks until finalize. Records arrive in strictly
        // increasing leaf_id order (flush order), so finalize reads them
        // back in one sequential pass.
        if (cluster >= stage_.size())
            throw std::runtime_error(
                "plane: spill transfer of unstaged cluster");
        LeafState& ls = stage_[cluster];
        const uint32_t n_blocks = ls.n_blocks;
        const uint32_t n_alphas =
            static_cast<uint32_t>(ls.alphas.size());
        spill_put(&leaf_id, sizeof(leaf_id));
        spill_put(&n_blocks, sizeof(n_blocks));
        spill_put(&n_alphas, sizeof(n_alphas));
        spill_put(ls.blocks.data(),
                  static_cast<size_t>(n_blocks) * block_bytes_);
        spill_put(ls.alphas.data(),
                  static_cast<size_t>(n_alphas) * sizeof(float16_t));
        ++spill_n_recs_;
        ls = LeafState{};  // free the RAM now
        return;
    }
    if (leaf_id >= leaves_.size()) leaves_.resize(leaf_id + 1);
    // Swap the cluster's accumulated blocks into the global leaf slot;
    // the cluster staging slot receives the fresh (empty) state that was
    // at leaf_id. Cluster staging lives OUTSIDE leaves_ so global ids in
    // 0..k_root-1 cannot clobber other clusters' in-flight blocks.
    if (cluster < stage_.size())
        std::swap(stage_[cluster], leaves_[leaf_id]);
}

void PlaneWriter::project(const float* vec, float* pr) const {
    const uint32_t R = meta_.rank;
    for (uint32_t e = 0; e < R; ++e) pr[e] = 0;
    for (uint32_t d = 0; d < meta_.dim; ++d) {
        const float vd = vec[d] - static_cast<float>(mean_[d]);
        const float* brow = &basis_t_[static_cast<size_t>(d) * R];
        for (uint32_t e = 0; e < R; ++e) pr[e] += vd * brow[e];
    }
}

void PlaneWriter::encode_from_proj(uint32_t leaf_id, uint32_t slot,
                                   const float* pr) {
    // In-build encoding does not know the final leaf count up front
    // (leaves appear as buffers flush) — grow on demand.
    if (leaf_id >= leaves_.size()) leaves_.resize(leaf_id + 1);
    encode_into_(leaves_[leaf_id], slot, pr);
}

void PlaneWriter::encode_staged(uint32_t cluster, uint32_t slot,
                                const float* pr) {
    if (cluster >= stage_.size()) stage_.resize(cluster + 1);
    encode_into_(stage_[cluster], slot, pr);
}

void PlaneWriter::encode_row_raw(uint8_t* blocks, uint32_t slot,
                                 const float* pr) {
    if (meta_.encoding != PlaneEncoding::B1G)
        throw std::runtime_error(
            "plane: encode_row_raw supports the b1g encoding only");
    const uint32_t block = slot / kVecsPerBlock;
    const uint32_t lane = slot % kVecsPerBlock;
    uint8_t* blk = blocks + static_cast<size_t>(block) * block_bytes_;
    const uint8_t nbi = static_cast<uint8_t>(lane % 16);
    const bool hi = lane >= 16;
    for (uint32_t g = 0; g < meta_.rank / 4; ++g) {
        uint8_t nib = 0;
        for (uint32_t t = 0; t < 4; ++t)
            if (pr[4 * g + t] >= 0) nib |= static_cast<uint8_t>(1u << t);
        if (hi) blk[g * 16 + nbi] = static_cast<uint8_t>(
            (blk[g * 16 + nbi] & 0x0Fu) | (nib << 4));
        else    blk[g * 16 + nbi] = static_cast<uint8_t>(
            (blk[g * 16 + nbi] & 0xF0u) | nib);
    }
}

void PlaneWriter::adopt(const PlaneIndex& prev) {
    const PlaneMeta& m = prev.meta_;
    if (m.encoding != PlaneEncoding::B1G)
        throw std::runtime_error("plane: adopt() supports the b1g encoding only");
    meta_ = m;
    cfg_ = Config{};
    cfg_.encoding = m.encoding;
    cfg_.rank = m.rank;
    block_bytes_ = block_bytes_for(meta_);
    // basis_t_ is [dim][rank] in both classes; the b1g codebook is one
    // abs-mean scale per rank dim. Copied as stored (f32), so the header the
    // writer serializes is byte-identical to the previous generation's.
    basis_t_.assign(prev.basis_t_, prev.basis_t_ + size_t(m.dim) * m.rank);
    mean_.assign(prev.mean_, prev.mean_ + m.dim);
    codebook_.assign(prev.codebook_, prev.codebook_ + m.rank);
}

void PlaneWriter::encode_nibs(const float* pr, uint8_t* nibs_out) const {
    if (meta_.encoding != PlaneEncoding::B1G)
        throw std::runtime_error("plane: encode_nibs() is b1g only");
    for (uint32_t g = 0; g < meta_.rank / 4; ++g) {
        uint8_t nib = 0;
        for (uint32_t t = 0; t < 4; ++t)
            if (pr[4 * g + t] >= 0) nib |= static_cast<uint8_t>(1u << t);
        nibs_out[g] = nib;
    }
}

void PlaneWriter::encode_staged_nibs(uint32_t cluster, uint32_t slot,
                                    const uint8_t* nibs) {
    if (meta_.encoding != PlaneEncoding::B1G)
        throw std::runtime_error("plane: carried rows are b1g only");
    if (cluster >= stage_.size()) stage_.resize(cluster + 1);
    LeafState& ls = stage_[cluster];
    const uint32_t block = slot / kVecsPerBlock;
    const uint32_t lane = slot % kVecsPerBlock;
    if (ls.n_blocks <= block) {
        ls.n_blocks = block + 1;
        ls.blocks.resize(static_cast<size_t>(ls.n_blocks) * block_bytes_, 0);
    }
    uint8_t* blk = &ls.blocks[static_cast<size_t>(block) * block_bytes_];
    const uint8_t nbi = static_cast<uint8_t>(lane % 16);
    const bool hi = lane >= 16;
    for (uint32_t g = 0; g < meta_.rank / 4; ++g) {
        if (hi) blk[g * 16 + nbi] = static_cast<uint8_t>(
            (blk[g * 16 + nbi] & 0x0Fu) | (nibs[g] << 4));
        else    blk[g * 16 + nbi] = static_cast<uint8_t>(
            (blk[g * 16 + nbi] & 0xF0u) | nibs[g]);
    }
}

void PlaneWriter::encode_into_(PlaneWriter::LeafState& ls, uint32_t slot,
                               const float* pr) {
    const uint32_t block = slot / kVecsPerBlock;
    const uint32_t lane = slot % kVecsPerBlock;
    if (ls.n_blocks <= block) {
        ls.n_blocks = block + 1;
        ls.blocks.resize(static_cast<size_t>(ls.n_blocks) * block_bytes_, 0);
    }

    uint8_t* blk = &ls.blocks[static_cast<size_t>(block) * block_bytes_];
    const uint8_t nbi = static_cast<uint8_t>(lane % 16);
    const bool hi = lane >= 16;
    if (meta_.encoding == PlaneEncoding::B1G) {
        // b1g IS 4-bit PQ over sign groups: each nibble packs 4 sign
        // bits (dims 4g..4g+3 of group g), so the FastScan [m][16]
        // interleave with m = rank/4 applies and the pq4_scan_many
        // kernel scores b1g blocks verbatim. Same 16 B/vec.
        for (uint32_t g = 0; g < meta_.rank / 4; ++g) {
            uint8_t nib = 0;
            for (uint32_t t = 0; t < 4; ++t)
                if (pr[4 * g + t] >= 0) nib |= static_cast<uint8_t>(1u << t);
            if (hi) blk[g * 16 + nbi] = static_cast<uint8_t>(
                (blk[g * 16 + nbi] & 0x0Fu) | (nib << 4));
            else    blk[g * 16 + nbi] = static_cast<uint8_t>(
                (blk[g * 16 + nbi] & 0xF0u) | nib);
        }
    } else {
        // u4lm: FastScan [m][16] nibble interleave (same as leaf codes):
        // lane j < 16 -> low nibble of blk[s*16 + j], j >= 16 -> high.
        for (uint32_t s = 0; s < meta_.rank; ++s) {
            const uint8_t nib =
                static_cast<uint8_t>(encode_dim_(pr[s], s));
            if (hi) blk[s * 16 + nbi] = static_cast<uint8_t>(
                (blk[s * 16 + nbi] & 0x0Fu) | (nib << 4));
            else    blk[s * 16 + nbi] = static_cast<uint8_t>(
                (blk[s * 16 + nbi] & 0xF0u) | nib);
        }
    }

    if (meta_.encoding == PlaneEncoding::U4LM_PV) {
        // Least-squares renorm alpha, computed NOW by decoding back this
        // slot's just-written nibbles — the same accumulation order over s
        // and the same doubles as the old finalize()-time proj pass, so
        // the stored fp16 bytes are identical, without retaining the
        // rank-float projection (512 B/vec) per staged row.
        const uint8_t* blkr =
            &ls.blocks[static_cast<size_t>(block) * block_bytes_];
        const uint8_t nbi2 = static_cast<uint8_t>(lane % 16);
        double dvc = 0, dcc = 0;
        for (uint32_t s = 0; s < meta_.rank; ++s) {
            const uint32_t code = (lane >= 16)
                ? static_cast<uint32_t>(blkr[s * 16 + nbi2] >> 4)
                : static_cast<uint32_t>(blkr[s * 16 + nbi2] & 0xFu);
            const float dc = decode_dim_(code, s);
            dvc += static_cast<double>(pr[s]) * dc;
            dcc += static_cast<double>(dc) * dc;
        }
        const float a = dcc > 1e-12
            ? static_cast<float>(dvc / dcc) : 1.0f;
        if (ls.alphas.size() < static_cast<size_t>(slot + 1))
            ls.alphas.resize(static_cast<size_t>(slot + 1));
        ls.alphas[slot] = static_cast<float16_t>(a);
    }
}

void PlaneWriter::encode_member(uint32_t leaf_id, uint32_t slot,
                                const float* vec, float* proj_out) {
    static thread_local std::vector<float> pr;
    pr.resize(meta_.rank);
    project(vec, pr.data());
    if (proj_out) std::memcpy(proj_out, pr.data(),
                              meta_.rank * sizeof(float));
    encode_from_proj(leaf_id, slot, pr.data());
}

std::vector<uint8_t> PlaneWriter::finalize(
    const std::vector<uint32_t>& leaf_counts) {
    if (spill_fd_ < 0 && leaves_.size() != leaf_counts.size())
        throw std::runtime_error("plane: leaf_counts != prepared leaves");
    const uint32_t R = meta_.rank;
    const bool pv = meta_.encoding == PlaneEncoding::U4LM_PV;

    uint64_t n_blocks = 0;
    for (uint32_t c : leaf_counts)
        n_blocks += (c + kVecsPerBlock - 1) / kVecsPerBlock;

    const size_t header = sizeof(PlaneHeaderDisk);
    const uint64_t basis_bytes = static_cast<uint64_t>(meta_.dim) * R * 4;
    const uint64_t mean_bytes = static_cast<uint64_t>(meta_.dim) * 4;
    const uint64_t cb_bytes = static_cast<uint64_t>(codebook_.size()) * 4;
    uint64_t alpha_bytes = 0;
    if (pv)
        for (uint32_t c : leaf_counts) alpha_bytes +=
            static_cast<uint64_t>(c) * 2;
    const uint64_t blocks_bytes = n_blocks * block_bytes_;

    std::vector<uint8_t> blob(static_cast<size_t>(
        header + basis_bytes + mean_bytes + cb_bytes + alpha_bytes +
        blocks_bytes), 0);

    auto* h = reinterpret_cast<PlaneHeaderDisk*>(blob.data());
    h->magic = kPlaneMagic;
    h->version = kPlaneVersion;
    h->encoding = static_cast<uint8_t>(meta_.encoding);
    h->flags = pv ? kFlagAlpha : 0;
    h->rank = static_cast<uint16_t>(R);
    h->dim = meta_.dim;
    h->basis_off = header;  h->basis_bytes = basis_bytes;
    h->mean_off = header + basis_bytes;  h->mean_bytes = mean_bytes;
    h->codebook_off = h->mean_off + mean_bytes;  h->codebook_bytes = cb_bytes;
    h->alpha_off = h->codebook_off + cb_bytes;  h->alpha_bytes = alpha_bytes;
    h->blocks_off = h->alpha_off + alpha_bytes;  h->blocks_bytes = blocks_bytes;
    h->n_blocks = n_blocks;

    std::memcpy(blob.data() + h->basis_off, basis_t_.data(), basis_bytes);
    std::memcpy(blob.data() + h->mean_off, mean_.data(), mean_bytes);
    std::memcpy(blob.data() + h->codebook_off, codebook_.data(), cb_bytes);

    if (spill_fd_ >= 0) {
        // Layout-v1 spill mode: fill the blocks/alpha regions by replaying
        // the spill records (leaf_id order == blob order, one sequential
        // pass), then retire the temp file.
        finalize_from_spill(blob.data(), leaf_counts, h->blocks_off,
                           h->alpha_off);
        spill_close();
        return blob;
    }

    uint8_t* alpha_cur = blob.data() + h->alpha_off;
    uint8_t* blocks_cur = blob.data() + h->blocks_off;
    for (uint32_t l = 0; l < leaf_counts.size(); ++l) {
        const LeafState& ls = leaves_[l];
        const uint32_t nb =
            (leaf_counts[l] + kVecsPerBlock - 1) / kVecsPerBlock;
        if (ls.n_blocks >= nb) {
            std::memcpy(blocks_cur, ls.blocks.data(),
                        static_cast<size_t>(nb) * block_bytes_);
        }
        blocks_cur += static_cast<size_t>(nb) * block_bytes_;
        if (!pv) continue;
        // Alphas were computed at encode time (decode-back of the slot's
        // nibbles — identical math to the old finalize proj pass).
        if (ls.alphas.size() < leaf_counts[l])
            throw std::runtime_error("plane: alphas shorter than leaf count");
        std::memcpy(alpha_cur, ls.alphas.data(),
                    static_cast<size_t>(leaf_counts[l]) * 2);
        alpha_cur += static_cast<size_t>(leaf_counts[l]) * 2;
    }
    return blob;
}

std::vector<uint8_t> PlaneWriter::finalize_header_only() {
    const uint32_t R = meta_.rank;
    const size_t header = sizeof(PlaneHeaderDisk);
    const uint64_t basis_bytes = static_cast<uint64_t>(meta_.dim) * R * 4;
    const uint64_t mean_bytes = static_cast<uint64_t>(meta_.dim) * 4;
    const uint64_t cb_bytes = static_cast<uint64_t>(codebook_.size()) * 4;

    std::vector<uint8_t> blob(static_cast<size_t>(
        header + basis_bytes + mean_bytes + cb_bytes), 0);
    auto* h = reinterpret_cast<PlaneHeaderDisk*>(blob.data());
    h->magic = kPlaneMagic;
    h->version = kPlaneVersion;
    h->encoding = static_cast<uint8_t>(meta_.encoding);
    h->flags = kFlagV2Layout;  // no blob alpha either — per-leaf in extents
    h->rank = static_cast<uint16_t>(R);
    h->dim = meta_.dim;
    h->basis_off = header;  h->basis_bytes = basis_bytes;
    h->mean_off = header + basis_bytes;  h->mean_bytes = mean_bytes;
    h->codebook_off = h->mean_off + mean_bytes;  h->codebook_bytes = cb_bytes;
    h->alpha_off = 0;  h->alpha_bytes = 0;
    h->blocks_off = h->codebook_off + cb_bytes;  // == blob size
    h->blocks_bytes = 0;
    h->n_blocks = 0;
    std::memcpy(blob.data() + h->basis_off, basis_t_.data(), basis_bytes);
    std::memcpy(blob.data() + h->mean_off, mean_.data(), mean_bytes);
    std::memcpy(blob.data() + h->codebook_off, codebook_.data(), cb_bytes);
    return blob;
}

std::vector<uint8_t> PlaneWriter::detach_leaf_blocks(uint32_t cluster,
                                                     uint32_t count) {
    if (cluster >= stage_.size())
        throw std::runtime_error("plane: detach of unstaged cluster");
    LeafState& ls = stage_[cluster];
    const uint32_t nb =
        (count + kVecsPerBlock - 1) / kVecsPerBlock;
    if (ls.blocks.size() < static_cast<size_t>(nb) * block_bytes_)
        throw std::runtime_error("plane: staging shorter than leaf count");

    const bool pv = meta_.encoding == PlaneEncoding::U4LM_PV;
    std::vector<uint8_t> out(static_cast<size_t>(nb) * block_bytes_ +
                             (pv ? static_cast<size_t>(count) * 2 : 0));
    std::memcpy(out.data(), ls.blocks.data(),
                static_cast<size_t>(nb) * block_bytes_);

    if (pv) {
        // Alphas were computed at encode time (decode-back of the slot's
        // nibbles — identical math to the previous recompute against the
        // detached bytes, which are byte-identical to ls.blocks).
        if (ls.alphas.size() < count)
            throw std::runtime_error(
                "plane: staging alphas shorter than leaf count");
        std::memcpy(out.data() + static_cast<size_t>(nb) * block_bytes_,
                    ls.alphas.data(), static_cast<size_t>(count) * 2);
    }
    ls = LeafState{};  // staging resets: slots are leaf-local
    return out;
}

// ---------------------------------------------------------------------------
// PlaneWriter leaf-block spill (layout v1)
// ---------------------------------------------------------------------------

PlaneWriter::~PlaneWriter() { spill_close(); }

void PlaneWriter::enable_spill(const std::string& temp_path) {
    spill_close();
    spill_fd_ = ::open(temp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (spill_fd_ < 0)
        throw std::runtime_error("plane: cannot open spill file " +
                                 temp_path);
    // Unlink while open: the stage can never outlive the writer, even on
    // exception or crash (POSIX semantics).
    ::unlink(temp_path.c_str());
    spill_wbuf_.resize(1u << 20);
    spill_wpos_ = 0;
    spill_wused_ = 0;
    spill_n_recs_ = 0;
}

void PlaneWriter::spill_put(const void* p, size_t n) {
    if (spill_fd_ < 0)
        throw std::runtime_error("plane: spill write without a spill file");
    const uint8_t* src = static_cast<const uint8_t*>(p);
    while (n) {
        const size_t room = spill_wbuf_.size() - spill_wused_;
        if (room == 0) {
            spill_flush();
            continue;
        }
        const size_t c = std::min(room, n);
        std::memcpy(spill_wbuf_.data() + spill_wused_, src, c);
        spill_wused_ += c;
        src += c;
        n -= c;
    }
}

void PlaneWriter::spill_flush() {
    if (spill_fd_ < 0 || spill_wused_ == 0) return;
    size_t off = 0;
    while (off < spill_wused_) {
        const ssize_t w = ::pwrite(spill_fd_, spill_wbuf_.data() + off,
                                   spill_wused_ - off,
                                   static_cast<off_t>(spill_wpos_ + off));
        if (w <= 0)
            throw std::runtime_error("plane: short spill write");
        off += static_cast<size_t>(w);
    }
    spill_wpos_ += spill_wused_;
    spill_wused_ = 0;
}

void PlaneWriter::spill_close() {
    if (spill_fd_ < 0) return;
    try {
        spill_flush();
    } catch (...) {
        // Destructor path: best effort.
    }
    ::close(spill_fd_);
    spill_fd_ = -1;
    spill_wbuf_.clear();
    spill_wbuf_.shrink_to_fit();
    spill_wused_ = 0;
}

void PlaneWriter::finalize_from_spill(
    uint8_t* blob, const std::vector<uint32_t>& leaf_counts,
    uint64_t blocks_off, uint64_t alpha_off) {
    const bool pv = meta_.encoding == PlaneEncoding::U4LM_PV;
    spill_flush();

    // Per-leaf blob run offsets (records are in increasing leaf_id order
    // and the blob's runs are in leaf order, so replay is one sequential
    // pass).
    std::vector<uint64_t> blocks_prefix(leaf_counts.size() + 1, 0);
    std::vector<uint64_t> alpha_prefix(leaf_counts.size() + 1, 0);
    for (size_t l = 0; l < leaf_counts.size(); ++l) {
        blocks_prefix[l + 1] = blocks_prefix[l] +
            ((leaf_counts[l] + kVecsPerBlock - 1) / kVecsPerBlock) *
            block_bytes_;
        alpha_prefix[l + 1] = alpha_prefix[l] +
            (pv ? static_cast<uint64_t>(leaf_counts[l]) * 2 : 0);
    }

    std::vector<uint8_t> rec;
    auto pread_all = [&](void* dst, size_t n, uint64_t at) {
        auto* d = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < n) {
            const ssize_t r = ::pread(spill_fd_, d + got, n - got,
                                      static_cast<off_t>(at + got));
            if (r <= 0)
                throw std::runtime_error(
                    "plane: short spill read at offset " +
                    std::to_string(at));
            got += static_cast<size_t>(r);
        }
    };

    uint64_t pos = 0;
    uint32_t expected = 0;
    for (uint32_t r = 0; r < spill_n_recs_; ++r) {
        uint8_t hdr[12];
        pread_all(hdr, sizeof(hdr), pos);
        pos += sizeof(hdr);
        uint32_t leaf_id, n_blocks, n_alphas;
        std::memcpy(&leaf_id, hdr, 4);
        std::memcpy(&n_blocks, hdr + 4, 4);
        std::memcpy(&n_alphas, hdr + 8, 4);
        if (leaf_id != expected)
            throw std::runtime_error(
                "plane: spill records out of leaf order");
        if (leaf_id >= leaf_counts.size())
            throw std::runtime_error("plane: spill leaf beyond leaf_counts");
        const size_t bb = static_cast<size_t>(n_blocks) * block_bytes_;
        const size_t ab = static_cast<size_t>(n_alphas) * 2;
        const uint32_t nb =
            (leaf_counts[leaf_id] + kVecsPerBlock - 1) / kVecsPerBlock;
        if (n_blocks < nb || (!pv && n_alphas != 0) ||
            (pv && n_alphas < leaf_counts[leaf_id]))
            throw std::runtime_error(
                "plane: spill record shorter than leaf count");
        if (rec.size() < bb + ab) rec.resize(bb + ab);
        pread_all(rec.data(), bb + ab, pos);
        pos += bb + ab;
        std::memcpy(blob + blocks_off + blocks_prefix[leaf_id],
                    rec.data(), bb);
        if (pv)
            std::memcpy(blob + alpha_off + alpha_prefix[leaf_id],
                        rec.data() + bb,
                        static_cast<size_t>(leaf_counts[leaf_id]) * 2);
        ++expected;
    }
    if (expected != leaf_counts.size())
        throw std::runtime_error(
            "plane: spill holds fewer leaves than leaf_counts");
}

// ---------------------------------------------------------------------------
// PlaneIndex
// ---------------------------------------------------------------------------

bool parse_plane_header(const uint8_t* data, size_t len, PlaneMeta* meta,
                        uint64_t* blocks_bytes, uint64_t* codebook_bytes,
                        uint64_t* alpha_bytes,
                        uint8_t* flags) {
    if (len < sizeof(PlaneHeaderDisk)) return false;
    PlaneHeaderDisk h;
    std::memcpy(&h, data, sizeof(h));
    if (h.magic != kPlaneMagic || h.version != kPlaneVersion) return false;
    if (h.encoding == 0 || h.encoding > 3) return false;
    if (h.rank == 0) return false;
    if (meta) {
        meta->encoding = static_cast<PlaneEncoding>(h.encoding);
        meta->rank = h.rank;
        meta->dim = h.dim;
    }
    if (blocks_bytes) *blocks_bytes = h.blocks_bytes;
    if (codebook_bytes) *codebook_bytes = h.codebook_bytes;
    if (alpha_bytes) *alpha_bytes = h.alpha_bytes;
    if (flags) *flags = h.flags;
    return true;
}

std::unique_ptr<PlaneIndex> PlaneIndex::parse(const uint8_t* data,
                                              size_t len,
                                              bool require_blocks) {
    PlaneHeaderDisk h;
    if (len < sizeof(h)) return nullptr;
    std::memcpy(&h, data, sizeof(h));
    if (h.magic != kPlaneMagic || h.version != kPlaneVersion) return nullptr;
    auto p = std::unique_ptr<PlaneIndex>(new PlaneIndex());

    p->meta_.encoding = static_cast<PlaneEncoding>(h.encoding);
    p->meta_.rank = h.rank;
    p->meta_.dim = h.dim;
    p->block_bytes_ = block_bytes_for(p->meta_);
    p->v2_ = (h.flags & kFlagV2Layout) != 0;

    const auto in_range = [&](uint64_t off, uint64_t bytes) {
        return off >= sizeof(h) && off + bytes <= len;
    };
    if (h.basis_bytes != static_cast<uint64_t>(h.dim) * h.rank * 4 ||
        h.mean_bytes != static_cast<uint64_t>(h.dim) * 4 ||
        h.codebook_bytes != ((p->meta_.encoding == PlaneEncoding::B1G)
            ? static_cast<uint64_t>(h.rank) * 4
            : static_cast<uint64_t>(h.rank) * 16 * 4))
        return nullptr;
    if (p->v2_) {
        // Header-only blob: no blocks region, no alpha (both live in the
        // leaf extents). Everything else validates as v1.
        if (h.blocks_off != h.codebook_off + h.codebook_bytes ||
            h.blocks_bytes != 0 || h.n_blocks != 0 || h.alpha_bytes != 0)
            return nullptr;
    } else if (h.blocks_bytes != h.n_blocks * p->block_bytes_) {
        return nullptr;
    }
    if (!in_range(h.basis_off, h.basis_bytes) ||
        !in_range(h.mean_off, h.mean_bytes) ||
        !in_range(h.codebook_off, h.codebook_bytes) ||
        // Header-only buffers (the index reads the header pages and the
        // blocks separately) skip the blocks/alpha range check.
        (require_blocks && !p->v2_ && !in_range(h.blocks_off, h.blocks_bytes)))
        return nullptr;
    if (p->meta_.encoding == PlaneEncoding::U4LM_PV) {
        if (p->v2_) {
            // per-member alphas ride the leaf extents (after the blocks)
            p->alpha_ = nullptr;
        } else {
            if (require_blocks && !in_range(h.alpha_off, h.alpha_bytes)) return nullptr;
            p->alpha_ = reinterpret_cast<const uint16_t*>(data + h.alpha_off);
            p->alpha_off_ = h.alpha_off;
        }
    } else if (h.alpha_bytes != 0) {
        return nullptr;
    }

    // Own the header region: the index reads it once at open through the
    // access layer and releases the read buffer.
    uint64_t hdr_end = sizeof(h);
    hdr_end = std::max(hdr_end, h.basis_off + h.basis_bytes);
    hdr_end = std::max(hdr_end, h.mean_off + h.mean_bytes);
    hdr_end = std::max(hdr_end, h.codebook_off + h.codebook_bytes);
    if (hdr_end > len) return nullptr;
    p->header_.assign(data, data + hdr_end);
    const uint8_t* own = p->header_.data();
    p->basis_t_ = reinterpret_cast<const float*>(own + h.basis_off);
    p->mean_ = reinterpret_cast<const float*>(own + h.mean_off);
    p->codebook_ = reinterpret_cast<const float*>(own + h.codebook_off);
    p->blocks_ = data + h.blocks_off;   // valid only for a fully resident blob
    p->blocks_off_ = h.blocks_off;
    return p;
}

bool plane_header_pages(const uint8_t* page0, uint32_t& pages_out) {
    PlaneMeta meta;
    uint64_t codebook_bytes = 0;
    if (!parse_plane_header(page0, kPageSize, &meta, nullptr, &codebook_bytes))
        return false;
    PlaneHeaderDisk h;
    std::memcpy(&h, page0, sizeof(h));
    uint64_t end = sizeof(h);
    end = std::max(end, h.basis_off + h.basis_bytes);
    end = std::max(end, h.mean_off + h.mean_bytes);
    end = std::max(end, h.codebook_off + h.codebook_bytes);
    pages_out = static_cast<uint32_t>((end + kPageSize - 1) / kPageSize);
    return true;
}

void PlaneIndex::bind(const std::vector<uint32_t>& leaf_counts) {
    const size_t n = leaf_counts.size();
    block_off_.assign(n, 0);
    block_cnt_.assign(n, 0);
    leaf_cnt_.assign(leaf_counts.begin(), leaf_counts.end());
    uint64_t off = 0;
    for (size_t l = 0; l < n; ++l) {
        block_cnt_[l] = (leaf_counts[l] + kVecsPerBlock - 1) / kVecsPerBlock;
        block_off_[l] = off;
        off += static_cast<uint64_t>(block_cnt_[l]) * block_bytes_;
    }
}

void PlaneIndex::project_query(const float* q, float* proj_out) const {
    const uint32_t R = meta_.rank;
    for (uint32_t e = 0; e < R; ++e) proj_out[e] = 0;
    for (uint32_t d = 0; d < meta_.dim; ++d) {
        const float qd = q[d] - mean_[d];
        const float* brow = &basis_t_[static_cast<size_t>(d) * R];
        for (uint32_t e = 0; e < R; ++e) proj_out[e] += qd * brow[e];
    }
}

void PlaneIndex::build_lut(const float* proj, float* lut) const {
    const uint32_t R = meta_.rank;
    for (uint32_t s = 0; s < R; ++s) {
        const float* cent = &codebook_[static_cast<size_t>(s) * 16];
        for (uint32_t c = 0; c < 16; ++c)
            lut[static_cast<size_t>(s) * 16 + c] = proj[s] * cent[c];
    }
}

void PlaneIndex::build_sign_ctx(const float* proj, float* w_out,
                                uint32_t* qbits_out) const {
    // w_out doubles as the byte-LUT staging area is NOT used; see
    // build_b1_lut. Kept: fills per-dim weights (used by diagnostics).
    const uint32_t R = meta_.rank;
    for (uint32_t e = 0; e < R; ++e) {
        w_out[e] = proj[e] * codebook_[e];
        qbits_out[e] = proj[e] >= 0 ? 0xFFFFFFFFu : 0u;
    }
}

void PlaneIndex::build_b1_lut(const float* proj, float* lut) const {
    // Nibble LUT (f32, exact): segment g covers dims 4g..4g+3;
    // lut[g*16+c] = sum over t of (proj*w) * (+1 if bit t of c else -1).
    const uint32_t G = meta_.rank / 4;
    for (uint32_t g = 0; g < G; ++g)
        for (uint32_t c = 0; c < 16; ++c) {
            float acc = 0;
            for (uint32_t t = 0; t < 4; ++t) {
                const float w =
                    proj[4 * g + t] * codebook_[4 * g + t];
                acc += ((c >> t) & 1u) ? w : -w;
            }
            lut[static_cast<size_t>(g) * 16 + c] = acc;
        }
}

void PlaneIndex::build_b1_lut8(const float* proj, uint8_t* lut8,
                               float* scale, float* offset,
                               float* seg_min) const {
    // u8-quantized nibble LUT for the shared FastScan kernel
    // (ranking-monotone per query; same argument as u4lm's lut8).
    std::vector<float> f32(static_cast<size_t>(meta_.rank / 4) * 16);
    build_b1_lut(proj, f32.data());
    sextant::simd::quantize_lut_u8_scaled(
        f32.data(), meta_.rank / 4, 16, lut8, scale, offset, seg_min);
}

float PlaneIndex::scan_leaf_max_u4_(uint32_t leaf_id,
                                    const float* lut) const {
    const uint32_t R = meta_.rank;
    const uint8_t* blk = blocks_ + block_off_[leaf_id];
    const uint32_t nb = block_cnt_[leaf_id];
    const uint32_t count = leaf_cnt_[leaf_id];
    const bool pv = alpha_ != nullptr;
    float best = -std::numeric_limits<float>::max();
    uint32_t idx = 0;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* bl = blk + static_cast<size_t>(b) * block_bytes_;
        const uint32_t valid =
            std::min(kVecsPerBlock, count - b * kVecsPerBlock);
        for (uint32_t lane = 0; lane < valid; ++lane, ++idx) {
            const uint8_t nbi = static_cast<uint8_t>(lane % 16);
            const uint32_t hi = lane >= 16 ? 4u : 0u;
            float s = 0;
            for (uint32_t s2 = 0; s2 < R; ++s2) {
                const uint8_t byte = bl[s2 * 16 + nbi];
                s += lut[static_cast<size_t>(s2) * 16 +
                         ((byte >> hi) & 0xFu)];
            }
            if (pv) {
                float16_t h16;
                std::memcpy(&h16, &alpha_[idx], 2);
                s *= static_cast<float>(h16);
            }
            best = std::max(best, s);
        }
    }
    return best;
}

float PlaneIndex::scan_leaf_max_b1_(uint32_t leaf_id, const float* lut)
    const {
    // f32 nibble scan (exact; diagnostics + selftest). The hot path is
    // scan_leaf_max_u8 with the shared FastScan kernel.
    const uint32_t G = meta_.rank / 4;
    const uint8_t* blk = blocks_ + block_off_[leaf_id];
    const uint32_t nb = block_cnt_[leaf_id];
    const uint32_t count = leaf_cnt_[leaf_id];
    float best = -std::numeric_limits<float>::max();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* bl = blk + static_cast<size_t>(b) * block_bytes_;
        const uint32_t valid =
            std::min(kVecsPerBlock, count - b * kVecsPerBlock);
        for (uint32_t lane = 0; lane < valid; ++lane) {
            const uint8_t nbi = static_cast<uint8_t>(lane % 16);
            const uint32_t hi = lane >= 16 ? 4u : 0u;
            float sc = 0;
            for (uint32_t g = 0; g < G; ++g) {
                const uint8_t byte = bl[g * 16 + nbi];
                sc += lut[static_cast<size_t>(g) * 16 +
                          ((byte >> hi) & 0xFu)];
            }
            best = std::max(best, sc);
        }
    }
    return best;
}

float PlaneIndex::scan_leaf_max(uint32_t leaf_id, const float* lut,
                                const float* w, const uint32_t* qbits) const {
    if (meta_.encoding == PlaneEncoding::B1G)
        return scan_leaf_max_b1_(leaf_id, w);  // w = nibble LUT staging
    return scan_leaf_max_u4_(leaf_id, lut);
}

void PlaneIndex::build_lut8(const float* proj, uint8_t* lut8, float* scale,
                            float* offset, float* seg_min) const {
    // u8-quantized LUT: affine per segment, monotone within one query's
    // ranking (see quantize_lut_u8_scaled). U4LM only (the pv alpha
    // multiply needs f32 lanes).
    std::vector<float> f32(static_cast<size_t>(meta_.rank) * 16);
    build_lut(proj, f32.data());
    sextant::simd::quantize_lut_u8_scaled(f32.data(), meta_.rank, 16, lut8,
                                 scale, offset, seg_min);
}

float PlaneIndex::scan_leaf_max_u8(uint32_t leaf_id,
                                   const uint8_t* lut8, float shift) const {
    return scan_leaf_max_u8_at(leaf_id, blocks_ + block_off_[leaf_id],
                               lut8, shift);
}

float PlaneIndex::scan_leaf_max_u8_at(uint32_t leaf_id,
                                     const uint8_t* blk,
                                     const uint8_t* lut8,
                                     float shift,
                                     const uint16_t* alpha_override) const {
    // Correct kernel: pq4_scan_many (per-block u32 sums in memory, LUT
    // cache-hot). A register-accumulator "fused" variant was attempted
    // and REVERTED: per-member accumulation can't span block pairs
    // (every pair's lane0 aliases the same u16 lanes — all even blocks
    // sum together), and 512-bit unpacklo/hi operate per-256-bit-half,
    // so the 128-bit FastScan lane model does not lift to 512-bit
    // pair-processing. Measured dead ends, see plane-round7 memory.
    const uint32_t nb = block_cnt_[leaf_id];
    const uint32_t count = leaf_cnt_[leaf_id];
    const uint32_t m = fs_segments(meta_.encoding, meta_.rank);
    static thread_local std::vector<uint32_t> sums, masks;
    sums.resize(static_cast<size_t>(nb) * 32);
    masks.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t valid =
            std::min(32u, count - b * kVecsPerBlock);
        masks[b] = valid == 32 ? 0xFFFFFFFFu : (1u << valid) - 1u;
    }
    sextant::simd::pq4_scan_many(blk, nb, lut8, m, masks.data(),
                                 sums.data());
    const uint16_t* alpha = alpha_override ? alpha_override : alpha_;
    constexpr uint32_t kSentinel = 0xFFFFFFFFu;
    if (alpha == nullptr) {
        uint32_t best = 0;
        for (uint32_t b = 0; b < nb; ++b)
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t v = sums[static_cast<size_t>(b) * 32 + j];
                if (v != kSentinel) best = std::max(best, v);
            }
        return static_cast<float>(best);
    }
    float best = -std::numeric_limits<float>::max();
    uint32_t idx = 0;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t valid =
            std::min(kVecsPerBlock, count - b * kVecsPerBlock);
        for (uint32_t j = 0; j < valid; ++j, ++idx) {
            float16_t h16;
            std::memcpy(&h16, &alpha[idx], 2);
            const float a = static_cast<float>(h16);
            best = std::max(
                best, a * (static_cast<float>(
                            sums[static_cast<size_t>(b) * 32 + j]) +
                           shift));
        }
    }
    return best;
}


void PlaneIndex::scan_leaf_max_u8_q(uint32_t leaf_id,
                                    const uint8_t* const* luts, uint32_t Q,
                                    const float* shifts, float* out) const {
    // Query tiling REVERTED to per-query calls (the tiled register
    // kernel was unsound — see scan_leaf_max_u8's note). API kept.
    for (uint32_t q = 0; q < Q; ++q)
        out[q] = scan_leaf_max_u8(leaf_id, luts[q],
                                  shifts ? shifts[q] : 0.0f);
}

uint64_t PlaneIndex::leaf_block_offset(uint32_t leaf_id) const {
    return block_off_[leaf_id];
}
bool PlaneIndex::debug_row_nibs(const uint8_t* blob, size_t blob_len,
                                uint32_t leaf_id, uint32_t slot,
                                uint8_t* out) const {
    if (v2_ || meta_.encoding != PlaneEncoding::B1G || !blob) return false;
    if (leaf_id >= leaf_cnt_.size() || slot >= leaf_cnt_[leaf_id]) return false;
    const uint64_t off = blocks_off_ + block_off_[leaf_id] +
        static_cast<uint64_t>(slot / kVecsPerBlock) * block_bytes_;
    if (off + block_bytes_ > blob_len) return false;
    const uint8_t* blk = blob + off;
    const uint8_t nbi = static_cast<uint8_t>((slot % kVecsPerBlock) % 16);
    const bool hi = (slot % kVecsPerBlock) >= 16;
    for (uint32_t g = 0; g < meta_.rank / 4; ++g) {
        const uint8_t b = blk[g * 16 + nbi];
        out[g] = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
    }
    return true;
}

uint32_t PlaneIndex::leaf_block_count(uint32_t leaf_id) const {
    return block_cnt_[leaf_id];
}

}  // namespace sextant::tree
