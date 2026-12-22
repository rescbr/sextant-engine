#pragma once
/// @file scalar_scan_ctx.hpp
/// ScalarScanCtx and the portable scan helpers shared by the scalar_lm and
/// local_scalar leaf coders. Portable: no intrinsics (the kernels that consume
/// the context live in src/simd/scalar_scan*.hpp).
///
/// Dependency note: this is the ONE simd family whose kernels take a tree
/// type, so src/simd/scalar_scan*.hpp includes this header. Nothing under
/// tree/ may include those kernel headers from inside a namespace.

#include "../leaf_coder.hpp"
#include "../tree_nodes.hpp"
#include "util/fp16.hpp"

// ===========================================================================
// Scalar flat-nibble scan kernel (shared by scalar_lm / local_scalar).
// Moved verbatim from ivf_tree_index.cpp's scan_one_leaf; the family state
// that used to live in captured locals rides on ScalarScanCtx.
// ===========================================================================

namespace sextant::tree::coders {

struct ScalarScanCtx {
    // Leaf state
    const uint8_t* codes = nullptr;   // flat code rows
    uint32_t count = 0;
    uint32_t cs = 0;                  // bytes per code row
    // Sweep-local expanded staging (ARM value): when true, `codes` points
    // at PRE-EXPANDED 1-byte-per-dim rows (g-map already baked by
    // scalar_expand_codes, tail lanes zero) and `cs` is the expanded row
    // stride. Only the i8 kernels honor it; ip_bias keeps pointing into
    // the PACKED leaf (it is addressed separately from codes).
    bool expanded = false;
    const float16_t* ip_bias = nullptr;  // count entries or null
    // L2 serving: ip_bias entries hold ||x_hat|^2 and the score is combined
    // as bias - 2*score (= ||q - x_hat||^2 minus the query constant) instead
    // of the IP metric's multiplicative -(score * bias).
    bool bias_is_normsq = false;
    // Query transform (arith kernels)
    const float* a_uni = nullptr;     // padded to 16 dims
    float c0 = 0.f;
    const float* query = nullptr;     // raw query (LM gather kernel)
    uint16_t dim = 0;
    // Kernel selection
    int i8_mode = 0;                  // 0/1/2
    const int8_t* a8 = nullptr;       // i8 operands (mode >= 1 / 2)
    const int8_t* a8_lo = nullptr;
    float i8_inv = 0.f;
    bool slm_arith = true;
    bool slm_shaped = false;
    // Lloyd-Max gather kernel inputs
    const float* levels = nullptr;    // row-major K/dim
    uint32_t K = 16;
    // Shared-shape tables
    const uint8_t* shape_u8 = nullptr;  // NEON TBL (16 bytes)
    const float* shape_f32 = nullptr;   // scalar fallback
};

/// Scan one scalar leaf into `heap` (bounded top-W max-heap). The zero
/// code row used by tail batches is a thread-local scratch (per-worker, so
/// parallel leaf scans never share mutable state).
///
/// The three kernels are separate functions ON PURPOSE: one body holding
/// all three blew up register pressure (accumulator spills around the
/// fmla/zip loop cost ~20% on the arith path).
namespace detail {

struct ScalarRowPtrs {
    const uint8_t* cp[4];
    uint32_t nv = 0;
};

inline ScalarRowPtrs scalar_rows(const ScalarScanCtx& c, uint32_t i,
                                 const uint8_t* pad_row) {
    ScalarRowPtrs r;
    r.nv = std::min(4u, c.count - i);
    for (uint32_t v = 0; v < r.nv; ++v)
        r.cp[v] = c.codes + (uint64_t)(i + v) * c.cs;
    for (uint32_t v = r.nv; v < 4; ++v) r.cp[v] = pad_row;
    return r;
}

inline void scalar_heap_push4(RawScanHeap& heap, const ScalarScanCtx& c,
                              const uint32_t i, const uint32_t nv,
                              const float* dots) {
    // Heap push — real vectors only (padding never enters).
    for (uint32_t v = 0; v < nv; ++v) {
        const float score = dots[v] + c.c0;
        float dist;
        if (c.ip_bias) {
            const float b = static_cast<float>(c.ip_bias[i + v]);
            dist = c.bias_is_normsq ? (b - 2.f * score) : -(score * b);
        } else {
            dist = -score;
        }
        const uint32_t pq_dist = f32_to_dist_key(dist);
        if (!heap_full(heap)) {
            heap_push(heap, pq_dist, i + v);
        } else if (heap_should_replace(heap, pq_dist, i + v)) {
            heap_replace_top(heap, pq_dist, i + v);
        }
    }
}

/// Buffered top-W admission (replaces the per-candidate heap branch).
/// Candidates buffer per LEAF (raw f32 dists); the flush vectorizes the
/// monotone f32->u32 key transform + threshold filter (AVX-512) and only
/// the survivors (~W out of thousands once the heap fills) touch the
/// branchy heap. Bit-exact with the incremental path: heaps are
/// sentinel-prefilled, so the bounded survivor set is the W smallest by
/// heap_entry_less INDEPENDENT of arrival order (see heap_init).
struct ScalarCandBuf {
    std::vector<float> dist;
    std::vector<uint32_t> idx;
    void reset() { dist.clear(); idx.clear(); }
};

inline void scalar_cand_push4(ScalarCandBuf& b, const ScalarScanCtx& c,
                              const uint32_t i, const uint32_t nv,
                              const float* dots) {
    for (uint32_t v = 0; v < nv; ++v) {
        const float score = dots[v] + c.c0;
        float dist;
        if (c.ip_bias) {
            const float b = static_cast<float>(c.ip_bias[i + v]);
            dist = c.bias_is_normsq ? (b - 2.f * score) : -(score * b);
        } else {
            dist = -score;
        }
        b.dist.push_back(dist);
        b.idx.push_back(i + v);
    }
}

}  // namespace detail

}  // namespace sextant::tree::coders
