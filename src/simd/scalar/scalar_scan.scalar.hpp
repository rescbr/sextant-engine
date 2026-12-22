// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file scalar/scalar_scan.scalar.hpp
/// scalar_scan: scalar-only build: the kernel entry points bound to the
/// scalar reference kernels.
/// Included by simd/scalar_scan.hpp — do not include directly.
#include "simd/features.hpp"
#include "tree/coders/scalar_scan_ctx.hpp"
#include "simd/scalar/scalar_scan.ref.hpp"

namespace sextant::tree::coders {

namespace detail {

inline void scalar_cand_flush(ScalarCandBuf& b, RawScanHeap& heap) {
    const size_t n = b.dist.size();
    if (!heap_full(heap)) {
        // Cold start: fill (front is the sentinel 0xFFFFFFFF until full).
        for (size_t j = 0; j < n; ++j)
            heap_push(heap, f32_to_dist_key(b.dist[j]), b.idx[j]);
        b.reset();
        return;
    }
    // Threshold taken once: the max-heap front only DECREASES during the
    // flush, so a stale threshold merely admits a few candidates the
    // guarded replace then rejects.
    const uint32_t thr [[maybe_unused]] = heap_front(heap);
    for (size_t j = 0; j < n; ++j) {
        const uint32_t key = f32_to_dist_key(b.dist[j]);
        if (heap_should_replace(heap, key, b.idx[j]))
            heap_replace_top(heap, key, b.idx[j]);
    }
    b.reset();
}
}  // namespace detail

/// Expand packed 4-bit flat-nibble code rows into 1-byte-per-dim rows,
/// baking the shaped g-table (when `shaped`) at expand time. Tail lanes
/// (dims >= dim up to the 16-dim padded width) are written as ZERO — the
/// same value the packed kernels mask in — so expanded kernels need no
/// tail handling. Returns the expanded row stride (= dim padded to 16).
/// Bit-exact twin of the packed nibble decode: a zeroed nibble INDEX
/// reads g_tbl[0] (need not be 0), so the tail mask applies AFTER the tbl
/// lookup, exactly like neon_row_nibbles_tail consumers.
inline uint32_t scalar_expand_codes(const uint8_t* codes, uint32_t count,
                                    uint32_t cs, uint32_t dim, bool shaped,
                                    const uint8_t* shape_u8, uint8_t* out) {
    const uint32_t padded = (dim + 15) / 16 * 16;
    for (uint32_t r = 0; r < count; ++r, codes += cs, out += padded) {
        for (uint32_t d = 0; d < padded; ++d) {
            uint8_t g = 0;
            if (d < dim) {
                const uint8_t byte = codes[d / 2];
                const uint8_t nib = (d % 2 == 0) ? (byte & 0xF)
                                                 : (byte >> 4);
                g = shaped ? shape_u8[nib] : nib;
            }
            out[d] = g;
        }
    }
    return padded;
}

inline void scalar_i8_dots4(const ScalarScanCtx& c,
                            const uint8_t* const* cp, float dots[4]) {
    scalar_i8_dots4_ref(c, cp, dots);
}

/// 4-QUERY batched i8 kernel: one nibble unpack per 16-dim chunk shared by
/// 4 query contexts (same leaf → same dim/cs), one dpbusd chain per query
/// against its own a8 broadcast. Per query, the accumulator sequence is
/// IDENTICAL to scalar_i8_dots4 (same nibs values, same dpbusd order), so
/// dots[q][v] is bit-identical to a per-query scalar_i8_dots4 call.
inline void scalar_i8_dots4_q4(const ScalarScanCtx* const c4[4],
                               const uint8_t* const* cp,
                               float dots[4][4]) {
    for (uint32_t q = 0; q < 4; ++q)
        scalar_i8_dots4_ref(*c4[q], cp, dots[q]);
}

/// 4-QUERY batched i8 kernel over PRE-EXPANDED rows (see ScalarScanCtx::
/// expanded / scalar_expand_codes): codes are 1 byte/dim with the g-map
/// baked and tail lanes zero, so this is a pure dot stream — no nibble
/// unpack, no tbl, no tail masking. ARM-only value (x86 Zen5 measured the
/// expanded layout SLOWER: dpbusd is load-bound and the unpack is already
/// amortized over 4 queries); kept portable via a scalar twin so the
/// bit-exactness tests run on any host.
inline void scalar_i8_dots4_q4_expanded(const ScalarScanCtx* const c4[4],
                                        const uint8_t* const* cp,
                                        float dots[4][4]) {
    // Portable scalar twin — mirrors scalar_i8_dots4_ref's exact float
    // epilogue; expanded tail lanes are zero so looping dim-only is exact.
    for (uint32_t q = 0; q < 4; ++q) {
        const ScalarScanCtx& cq = *c4[q];
        const int8_t* a8 = cq.a8;
        const int8_t* a8_lo = cq.i8_mode >= 2 ? cq.a8_lo : nullptr;
        for (uint32_t v = 0; v < 4; ++v) {
            int64_t acc = 0, acc_lo = 0;
            for (uint32_t d = 0; d < cq.dim; ++d) {
                const int64_t g = cp[v][d];
                acc += static_cast<int64_t>(a8[d]) * g;
                if (a8_lo) acc_lo += static_cast<int64_t>(a8_lo[d]) * g;
            }
            dots[q][v] =
                (static_cast<float>(acc)
                 + (a8_lo ? static_cast<float>(acc_lo) / 127.0f : 0.0f))
                * cq.i8_inv;
        }
    }
}

inline void scalar_arith_dots4(const ScalarScanCtx& c,
                               const uint8_t* const* cp, float dots[4]) {
    scalar_arith_dots4_ref(c, cp, dots);
}

/// Fused decode+L2² rerank for arithmetic (uniform / shared-shape) 4-bit
/// rows: with level_d[k] = L0_d + step_d·g[k] (g = identity for uniform,
/// the u8-quantized shared-shape offsets otherwise — the SAME table/scale
/// the scan kernel uses),
///   ||q - level(c)||² = A + Σ B_d·g[c_d] + Σ C_d·g[c_d]²
/// A/B/C are per-query constants (levels are global), so rerank is one
/// shuffle-dot pass instead of a 768-dim gather decode + l2sq.
/// `b`/`c` must be zero-padded to the 16-dim kernel width.
inline float scalar_arith_dist1(const uint8_t* row, uint32_t dim, uint32_t cs,
                                float a, const float* b, const float* c,
                                const uint8_t* gu8, const float* g) {
    // gf must be the RAW u8 table value (gu8[nib]) — the 1/sg scale is
    // already folded into b/c by the setup. Using g[nib] (= gu8/sg) here
    // divided by sg a SECOND time (found on c4a: scalar_shape rerank
    // distances ~470x off; the fallback never runs under AVX-512, so x86
    // never saw it). Uniform (sg=1) was unaffected.
    float dist = a;
    for (uint32_t d = 0; d < dim; ++d) {
        const uint8_t byte = row[d / 2];
        const uint8_t nib = (d % 2 == 0) ? (byte & 0xF)
                                         : ((byte >> 4) & 0xF);
        const float gf = static_cast<float>(gu8[nib]);
        dist += b[d] * gf + c[d] * gf * gf;
    }
    return dist;
}

}  // namespace sextant::tree::coders
