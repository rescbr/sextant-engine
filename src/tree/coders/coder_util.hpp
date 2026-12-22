#pragma once

/// @file coder_util.hpp
/// Shared leaf-coder helpers: FastScan block (de)interleave, the f32 Lloyd
/// split loop, ScalarScanCtx and the scalar_scan_* dispatchers. The SIMD
/// kernels themselves live in src/simd/ (scalar_scan, u32_min families),
/// included here at file scope.

#include "../leaf_coder.hpp"
#include "../tree_nodes.hpp"
#include "simd/simd_kernels.hpp"
#include "simd/scalar_scan.hpp"
#include "simd/u32_min.hpp"
#include "util/fp16.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sextant::tree::coders {

/// Extract a standard packed PQ code from a leaf's FastScan block layout
/// (moved verbatim from ivf_tree_index.cpp).
inline void extract_code_from_leaf(const uint8_t* leaf_ptr, uint32_t local_idx,
                                   uint32_t summary_size, uint16_t m4,
                                   uint8_t pq_bits, uint32_t codes_per_block,
                                   uint32_t block_bytes, uint8_t* out,
                                   uint64_t codes_base_offset = 0) {
    const uint32_t block = local_idx / codes_per_block;
    const uint32_t slot  = local_idx % codes_per_block;
    const uint64_t base_off = (codes_base_offset > 0)
        ? codes_base_offset : leaf_codes_offset(summary_size);
    const uint8_t* codes_base = leaf_ptr + base_off;
    const uint8_t* blk = codes_base + static_cast<uint64_t>(block) * block_bytes;

    if (pq_bits == 8) {
        // 16 vectors/block; segment s code at blk[s * 16 + slot].
        const uint32_t byte_idx = slot;
        for (uint16_t s = 0; s < m4; ++s) out[s] = blk[s * 16 + byte_idx];
    } else {
        // 32 vectors/block; slot < 16 uses lo nibble, slot >= 16 uses hi.
        const uint32_t byte_idx = slot % 16;
        const bool is_hi = (slot >= 16);
        for (uint16_t s = 0; s < m4; ++s) {
            const uint8_t nib = is_hi
                ? static_cast<uint8_t>(blk[s * 16 + byte_idx] >> 4)
                : static_cast<uint8_t>(blk[s * 16 + byte_idx] & 0x0F);
            const uint32_t byte_off = s / 2;
            const uint8_t shift = static_cast<uint8_t>((s % 2) * 4);
            out[byte_off] = static_cast<uint8_t>(
                ((s % 2 == 0) ? (out[byte_off] & 0xF0u) : (out[byte_off] & 0x0Fu))
                | (nib << shift));
        }
    }
}

/// Interleave one compact code into a FastScan block at lane `j` (the
/// inverse of extract_code_from_leaf; the loop body of the old flush /
/// split / insert block writers).
inline void write_code_to_fs_block(uint8_t* blk, uint32_t j, uint16_t m4,
                                   uint8_t pq_bits, uint32_t code_size,
                                   const uint8_t* code) {
    if (pq_bits == 4) {
        const uint8_t nbi = j % 16;
        const bool hi = (j >= 16);
        for (uint16_t s = 0; s < m4; ++s) {
            uint8_t nib = (s / 2 < code_size)
                ? ((s % 2 == 0) ? (code[s / 2] & 0x0F) : (code[s / 2] >> 4)) : 0;
            if (hi) blk[s * 16 + nbi] |= static_cast<uint8_t>(nib << 4);
            else    blk[s * 16 + nbi] |= nib;
        }
    } else {
        for (uint16_t s = 0; s < m4; ++s)
            blk[s * 16 + j] = (s < code_size) ? code[s] : 0;
    }
}

/// The f32 Lloyd (K=2) split loop shared by scalar_lm /
/// local_scalar (moved verbatim from split_leaf_). Produces the two groups
/// and the two FP16 centroids.
inline void lloyd_split_f32(const float* vecs, uint32_t count, uint16_t dim,
                            std::vector<uint32_t>& group0,
                            std::vector<uint32_t>& group1,
                            std::vector<float16_t>& cent0_fp16,
                            std::vector<float16_t>& cent1_fp16) {
    // Seeds: first vector, then the farthest vector from it.
    auto l2 = [&](uint32_t a, uint32_t b) {
        float s = 0.f;
        for (uint16_t d = 0; d < dim; ++d) {
            const float diff = vecs[static_cast<size_t>(a) * dim + d] -
                               vecs[static_cast<size_t>(b) * dim + d];
            s += diff * diff;
        }
        return s;
    };
    uint32_t s1 = 0;
    float best = -1.f;
    for (uint32_t i = 1; i < count; ++i) {
        const float d = l2(0, i);
        if (d > best) { best = d; s1 = i; }
    }
    std::vector<float> c0(vecs, vecs + dim);
    std::vector<float> c1(vecs + static_cast<size_t>(s1) * dim,
                          vecs + static_cast<size_t>(s1 + 1) * dim);
    std::vector<uint8_t> assign(count, 0);
    for (int iter = 0; iter < 10; ++iter) {
        bool changed = false;
        for (uint32_t i = 0; i < count; ++i) {
            const float* v = vecs + static_cast<size_t>(i) * dim;
            float d0 = 0.f, d1 = 0.f;
            for (uint16_t d = 0; d < dim; ++d) {
                const float e0 = v[d] - c0[d];
                const float e1 = v[d] - c1[d];
                d0 += e0 * e0;
                d1 += e1 * e1;
            }
            const uint8_t a = (d0 <= d1) ? 0 : 1;
            if (a != assign[i]) { assign[i] = a; changed = true; }
        }
        // Recompute centroids.
        std::fill(c0.begin(), c0.end(), 0.f);
        std::fill(c1.begin(), c1.end(), 0.f);
        uint32_t n0 = 0, n1 = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const float* v = vecs + static_cast<size_t>(i) * dim;
            auto& c = assign[i] ? c1 : c0;
            (assign[i] ? n1 : n0)++;
            for (uint16_t d = 0; d < dim; ++d) c[d] += v[d];
        }
        if (n0 > 0) for (uint16_t d = 0; d < dim; ++d) c0[d] /= static_cast<float>(n0);
        if (n1 > 0) for (uint16_t d = 0; d < dim; ++d) c1[d] /= static_cast<float>(n1);
        if (!changed && iter > 0) break;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (assign[i] == 0) group0.push_back(i);
        else group1.push_back(i);
    }
    cent0_fp16.resize(dim);
    cent1_fp16.resize(dim);
    cast_fp32_to_fp16(c0.data(), cent0_fp16.data(), dim);
    cast_fp32_to_fp16(c1.data(), cent1_fp16.data(), dim);
}

inline void scalar_scan_i8(const ScalarScanCtx& c, RawScanHeap& heap) {
    const uint32_t cs = c.cs;
    static thread_local std::vector<uint8_t> pad_row_buf;
    if (pad_row_buf.size() < cs) pad_row_buf.assign(cs, 0);
    const uint8_t* pad_row = pad_row_buf.data();
    static thread_local detail::ScalarCandBuf cbuf;
    for (uint32_t i = 0; i < c.count; i += 4) {
        const auto r = detail::scalar_rows(c, i, pad_row);
        float dots[4];
        scalar_i8_dots4(c, r.cp, dots);
        detail::scalar_cand_push4(cbuf, c, i, r.nv, dots);
    }
    detail::scalar_cand_flush(cbuf, heap);
}

inline void scalar_scan_arith(const ScalarScanCtx& c, RawScanHeap& heap) {
    const uint32_t cs = c.cs;
    static thread_local std::vector<uint8_t> pad_row_buf;
    if (pad_row_buf.size() < cs) pad_row_buf.assign(cs, 0);
    const uint8_t* pad_row = pad_row_buf.data();
    static thread_local detail::ScalarCandBuf cbuf;
    for (uint32_t i = 0; i < c.count; i += 4) {
        const auto r = detail::scalar_rows(c, i, pad_row);
        float dots[4];
        scalar_arith_dots4(c, r.cp, dots);
        detail::scalar_cand_push4(cbuf, c, i, r.nv, dots);
    }
    detail::scalar_cand_flush(cbuf, heap);
}

inline void scalar_scan_gather(const ScalarScanCtx& c, RawScanHeap& heap) {
    static thread_local detail::ScalarCandBuf cbuf;
    const uint32_t dim = c.dim;
    const uint32_t cs = c.cs;
    const uint32_t d4 = dim / 4 * 4;
    static thread_local std::vector<uint8_t> pad_row_buf;
    if (pad_row_buf.size() < cs) pad_row_buf.assign(cs, 0);
    const uint8_t* pad_row = pad_row_buf.data();
    // Lloyd-Max gather kernel: batch-4, amortized query loads.
    const float* levels = c.levels;
    const uint32_t K = c.K;
    const float* query = c.query;
    for (uint32_t i = 0; i < c.count; i += 4) {
        const auto r = detail::scalar_rows(c, i, pad_row);
        float dots[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < d4; d += 4) {
            float q4[4] = {query[d], query[d+1], query[d+2], query[d+3]};
            for (uint32_t v = 0; v < 4; ++v) {
                uint8_t b0 = r.cp[v][d/2], b1 = r.cp[v][d/2+1];
                dots[v] += q4[0]*levels[d*K+(b0&0xF)]
                         + q4[1]*levels[(d+1)*K+((b0>>4)&0xF)]
                         + q4[2]*levels[(d+2)*K+(b1&0xF)]
                         + q4[3]*levels[(d+3)*K+((b1>>4)&0xF)];
            }
        }
        for (uint32_t d = d4; d < dim; ++d) {
            for (uint32_t v = 0; v < 4; ++v) {
                uint8_t byte = r.cp[v][d/2];
                uint8_t nib = (d % 2 == 0) ? (byte & 0xF) : (byte >> 4);
                dots[v] += query[d] * levels[d*K + nib];
            }
        }
        detail::scalar_cand_push4(cbuf, c, i, r.nv, dots);
    }
    detail::scalar_cand_flush(cbuf, heap);
}

inline void scalar_scan_leaf(const ScalarScanCtx& c, RawScanHeap& heap) {
    if (c.i8_mode) scalar_scan_i8(c, heap);
    else if (c.slm_arith) scalar_scan_arith(c, heap);
    else scalar_scan_gather(c, heap);
}

/// Multi-query i8 scan: ONE pass over the leaf's code rows serving up to 4
/// query contexts (same leaf → same codes/count/cs). Per query the
/// candidate push/flush sequence is identical to scalar_scan_i8 (all rows
/// pushed, one flush), and the buffered admission is arrival-order
/// independent anyway — heaps end up bit-identical to per-query scans.
inline void scalar_scan_i8_batch(const ScalarScanCtx* const c4[4],
                                 uint32_t qn, RawScanHeap* const heaps[4]) {
    const ScalarScanCtx& c0 = *c4[0];
    static thread_local std::vector<uint8_t> pad_row_buf;
    if (pad_row_buf.size() < c0.cs) pad_row_buf.assign(c0.cs, 0);
    // Reused per-worker buffers (capacity persists across leaves, like the
    // single-query kernel's thread-local cbuf).
    static thread_local detail::ScalarCandBuf cbufs[4];
    for (uint32_t q = 0; q < qn; ++q) cbufs[q].reset();
    const bool expanded = c0.expanded;
    for (uint32_t i = 0; i < c0.count; i += 4) {
        const auto r = detail::scalar_rows(c0, i, pad_row_buf.data());
        float dots[4][4];
        if (expanded)
            scalar_i8_dots4_q4_expanded(c4, r.cp, dots);
        else
            scalar_i8_dots4_q4(c4, r.cp, dots);
        for (uint32_t q = 0; q < qn; ++q)
            detail::scalar_cand_push4(cbufs[q], *c4[q], i, r.nv, dots[q]);
    }
    for (uint32_t q = 0; q < qn; ++q)
        detail::scalar_cand_flush(cbufs[q], *heaps[q]);
}

/// Batched dispatch for up to 4 query contexts on one leaf. Uses the
/// shared-unpack i8 kernel when every context agrees on i8_mode and
/// slm_shaped (the normal case — one coder, one leaf); otherwise falls
/// back to per-query scalar_scan_leaf (zero behavior change either way).
inline void scalar_scan_leaf_batch(const ScalarScanCtx* const c4[4],
                                   uint32_t qn, RawScanHeap* const heaps[4]) {
    if (qn > 0 && c4[0]->i8_mode) {
        bool uniform = true;
        for (uint32_t q = 0; q < qn; ++q)
            if (!c4[q]->i8_mode ||
                c4[q]->slm_shaped != c4[0]->slm_shaped) uniform = false;
        if (uniform) {
            scalar_scan_i8_batch(c4, qn, heaps);
            return;
        }
    }
    for (uint32_t q = 0; q < qn; ++q)
        scalar_scan_leaf(*c4[q], *heaps[q]);
}

/// Order-preserving u32 encoding of a float score (the old heap path's
/// dist_bits trick, factored for reuse).
inline uint32_t f32_to_dist_key(float dist) {
    uint32_t bits;
    std::memcpy(&bits, &dist, sizeof(bits));
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

}  // namespace sextant::tree::coders
