// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file aarch64/scalar_scan.impl.hpp
/// scalar_scan: NEON DotProd/I8MM implementations; falls back to the scalar twins when FEAT_DOTPROD is missing.
/// Included by simd/scalar_scan.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/scalar_scan.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
#include "simd/features.hpp"
#include "tree/coders/scalar_scan_ctx.hpp"
#include "simd/scalar/scalar_scan.ref.hpp"

namespace sextant::tree::coders {

#if defined(SEXTANT_HAS_NEON_DOTSCAN)
/// 16 nibbles of one 16-dim chunk of row `v`, dim-ordered, as uint8x16_t.
/// 8 code bytes hold 16 dims: uint8x8 zip interleaves the lo/hi nibbles of
/// bytes 0-3 into dims 0-7 (val[0]) and bytes 4-7 into dims 8-15 (val[1]).
inline uint8x16_t neon_row_nibbles(const uint8_t* row, uint32_t d) {
    const uint8x8_t b = vld1_u8(row + d / 2);
    const uint8x8_t lo = vand_u8(b, vdup_n_u8(0x0F));
    const uint8x8_t hi = vshr_n_u8(b, 4);
    const uint8x8x2_t z = vzip_u8(lo, hi);
    return vcombine_u8(z.val[0], z.val[1]);
}

/// Tail chunk (rem = dim % 16 ∈ 1..15): the (rem+1)/2 real bytes are
/// copied into a zeroed 8-byte scratch (zero-pad, the house FHM-remainder
/// pattern) and expanded like neon_row_nibbles — dims beyond the copy are
/// naturally zero, EXCEPT the odd-dim high nibble of the last byte, which
/// the byte copy alone would leave live. The lane mask returned by
/// neon_tail_mask zeroes it (and must be applied AFTER the shaped g-table
/// lookup: a zeroed nibble INDEX maps to g_tbl[0], which need not be 0).
inline uint8x16_t neon_row_nibbles_tail(const uint8_t* row, uint32_t d,
                                        uint32_t rem, uint8_t scratch[8]) {
    const uint32_t nbytes = (rem + 1) / 2;   // 1..8
    memset(scratch, 0, 8);
    memcpy(scratch, row + d / 2, nbytes);
    const uint8x8_t b = vld1_u8(scratch);
    const uint8x8_t lo = vand_u8(b, vdup_n_u8(0x0F));
    const uint8x8_t hi = vshr_n_u8(b, 4);
    const uint8x8x2_t z = vzip_u8(lo, hi);
    return vcombine_u8(z.val[0], z.val[1]);
}

/// 0xFF for the leading `rem` (1..15) nibble lanes, 0 beyond.
inline uint8x16_t neon_tail_mask(uint32_t rem) {
    static const uint8_t iota16[16] = {0,  1,  2,  3,  4,  5,  6,  7,
                                       8,  9,  10, 11, 12, 13, 14, 15};
    return vcltq_u8(vld1q_u8(iota16),
                    vdupq_n_u8(static_cast<uint8_t>(rem)));
}

/// acc += Σ_j nib[j]·a[j] as i32 (SDOT). Unshaped nibbles are 0..15, i.e.
/// POSITIVE s8 lanes, so the signed×signed SDOT reproduces the exact
/// integer product the AVX-512 dpbusd computes — no bias trick needed.
inline int32x4_t neon_nibdot_s32(int32x4_t acc, uint8x16_t nib, int8x16_t a) {
    return vdotq_s32(acc, vreinterpretq_s8_u8(nib), a);
}

/// acc += Σ_j g[j]·a[j], g unsigned 0..255 (shaped g-table output).
/// With FEAT_I8MM: USDOT (u8×s8→i32) — the exact analog of dpbusd,
/// single instruction, exact.
/// Without i8mm (dotprod-only cores, e.g. Neoverse-N1): the exact
/// two-SDOT bias split
///     g = (g & 0x7F) + 128·(g >> 7)
///     Σ a·g = SDOT(a, g&0x7F) + 128·SDOT(a, g>>7)
/// g>>7 ∈ {0,1} is a positive s8 lane; the <<7 scale is exact in i32 and
/// every per-lane sum stays far below i32 overflow, so the split is exact.
inline int32x4_t neon_gdot_s32(int32x4_t acc, uint8x16_t g, int8x16_t a) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return vusdotq_s32(acc, g, a);
#else
    const int8x16_t gl = vreinterpretq_s8_u8(vandq_u8(g, vdupq_n_u8(0x7F)));
    const int8x16_t gh = vreinterpretq_s8_u8(vshrq_n_u8(g, 7));
    const int32x4_t lo = vdotq_s32(acc, gl, a);
    const int32x4_t hi = vdotq_s32(vdupq_n_s32(0), gh, a);
    return vaddq_s32(lo, vshlq_n_s32(hi, 7));
#endif
}

/// Horizontal fold + the shared float epilogue. The i32 lane sums and the
/// vaddvq reduction are EXACT integers (integer addition is associative,
/// so lane order is irrelevant), and float(i32) rounds the same value the
/// _ref twin's float(i64) rounds — bit-identical for any magnitude.
inline float neon_i8_finish(int32x4_t s, int32x4_t s_lo, bool has_lo,
                            float inv) {
    const int32_t t = vaddvq_s32(s);
    float lo = 0.0f;
    if (has_lo)
        lo = static_cast<float>(vaddvq_s32(s_lo)) / 127.0f;
    return (static_cast<float>(t) + lo) * inv;
}
#endif  // NEON DOTPROD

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
#if defined(SEXTANT_HAS_NEON_DOTSCAN)
    const uint32_t d16i = dim / 16 * 16;
    const uint8x16_t g_tbl = shaped
        ? vld1q_u8(shape_u8) : vdupq_n_u8(0);
    for (uint32_t r = 0; r < count; ++r, codes += cs, out += padded) {
        for (uint32_t d = 0; d < d16i; d += 16) {
            uint8x16_t nib = neon_row_nibbles(codes, d);
            if (shaped) nib = vqtbl1q_u8(g_tbl, nib);
            vst1q_u8(out + d, nib);
        }
        if (d16i < dim) {
            const uint32_t rem = dim - d16i;
            uint8_t scratch[8];
            uint8x16_t nib =
                neon_row_nibbles_tail(codes, d16i, rem, scratch);
            if (shaped) nib = vqtbl1q_u8(g_tbl, nib);  // mask AFTER tbl
            vst1q_u8(out + d16i, vandq_u8(nib, neon_tail_mask(rem)));
        }
    }
#else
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
#endif
    return padded;
}

inline void scalar_i8_dots4(const ScalarScanCtx& c,
                            const uint8_t* const* cp, float dots[4]) {
#if defined(SEXTANT_HAS_NEON_DOTSCAN)
    // NEON SDOT/USDOT. One 128-bit vector per row; 16 dims per chunk = one
    // vdotq per (row, chunk). ALL accumulation stays integer — the tail
    // chunk's nibbles are zero-masked so it folds into the SAME i32
    // accumulators and the float epilogue runs exactly once, matching the
    // _ref expression bit-for-bit for ANY dim (the AVX-512 single kernel's
    // scalar float tail above is last-ulp-off on non-multiple-of-16 dims;
    // this path is exact everywhere).
    const uint32_t dim = c.dim;
    const uint32_t cs = c.cs;
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16i = fully_padded ? padded : dim / 16 * 16;
    const int8_t* a8p = c.a8;                       // zero-padded to `padded`
    const int8_t* a8lop = c.i8_mode >= 2 ? c.a8_lo : nullptr;
    const bool shaped = c.slm_shaped;
    // Shaped: nibbles map through the 16-entry u8 f table (vqtbl1q — the
    // exact 16-entry TBL analog of pshufb) before the dot; the affine f
    // correction is folded into c0/i8_inv at setup time, as on AVX-512.
    const uint8x16_t g_tbl = shaped
        ? vld1q_u8(c.shape_u8) : vdupq_n_u8(0);
    int32x4_t acc[4] = {vdupq_n_s32(0), vdupq_n_s32(0),
                        vdupq_n_s32(0), vdupq_n_s32(0)};
    int32x4_t acclo[4] = {vdupq_n_s32(0), vdupq_n_s32(0),
                          vdupq_n_s32(0), vdupq_n_s32(0)};
    for (uint32_t d = 0; d < d16i; d += 16) {
        const int8x16_t a = vld1q_s8(a8p + d);
        const int8x16_t al = a8lop ? vld1q_s8(a8lop + d) : vdupq_n_s8(0);
        for (uint32_t v = 0; v < 4; ++v) {
            uint8x16_t nib = neon_row_nibbles(cp[v], d);
            // Unshaped nibbles (0..15) dot directly via SDOT; shaped map
            // through g first and dot via USDOT / the bias split.
            acc[v] = shaped
                ? neon_gdot_s32(acc[v], vqtbl1q_u8(g_tbl, nib), a)
                : neon_nibdot_s32(acc[v], nib, a);
            if (a8lop)
                acclo[v] = shaped
                    ? neon_gdot_s32(acclo[v], vqtbl1q_u8(g_tbl, nib), al)
                    : neon_nibdot_s32(acclo[v], nib, al);
        }
    }
    if (!fully_padded) {
        // Tail chunk (rem = 1..15): zero-masked nibbles + the zero-padded
        // a8/a8_lo tail lanes fold into the same integer accumulators.
        const uint32_t rem = dim - d16i;
        const uint8x16_t m = neon_tail_mask(rem);
        uint8_t scratch[4][8];
        const int8x16_t a = vld1q_s8(a8p + d16i);
        const int8x16_t al = a8lop ? vld1q_s8(a8lop + d16i) : vdupq_n_s8(0);
        for (uint32_t v = 0; v < 4; ++v) {
            uint8x16_t nib = neon_row_nibbles_tail(cp[v], d16i, rem,
                                                  scratch[v]);
            if (shaped) nib = vqtbl1q_u8(g_tbl, nib);  // mask AFTER tbl
            nib = vandq_u8(nib, m);
            acc[v] = shaped
                ? neon_gdot_s32(acc[v], nib, a)
                : neon_nibdot_s32(acc[v], nib, a);
            if (a8lop)
                acclo[v] = shaped
                    ? neon_gdot_s32(acclo[v], nib, al)
                    : neon_nibdot_s32(acclo[v], nib, al);
        }
    }
    for (uint32_t v = 0; v < 4; ++v)
        dots[v] = neon_i8_finish(acc[v], acclo[v], a8lop != nullptr,
                                 c.i8_inv);
    return;
#endif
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
#if defined(SEXTANT_HAS_NEON_DOTSCAN)
    // 4-QUERY batched NEON kernel: one nibble unpack per (row, chunk) shared
    // by all 4 queries (same leaf → same dim/cs/shape), 4 independent
    // accumulator sets for ILP. Per (query, row) the integer lane order is
    // IDENTICAL to scalar_i8_dots4 above (same nibble expansion, same vdotq
    // sequence), so dots[q][v] is bit-identical to a per-query
    // scalar_i8_dots4 call — and the integer-only tail keeps that exact for
    // non-multiple-of-16 dims as well.
    const ScalarScanCtx& c0 = *c4[0];
    const uint32_t dim = c0.dim;
    const uint32_t cs = c0.cs;
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16i = fully_padded ? padded : dim / 16 * 16;
    const bool shaped = c0.slm_shaped;
    const uint8x16_t g_tbl = shaped
        ? vld1q_u8(c0.shape_u8) : vdupq_n_u8(0);
    int32x4_t acc[4][4], acclo[4][4];   // [query][row]
    for (uint32_t q = 0; q < 4; ++q)
        for (uint32_t v = 0; v < 4; ++v) {
            acc[q][v] = vdupq_n_s32(0);
            acclo[q][v] = vdupq_n_s32(0);
        }
    for (uint32_t d = 0; d < d16i; d += 16) {
        uint8x16_t nib[4];              // unpack ONCE per row, shared
        for (uint32_t v = 0; v < 4; ++v) {
            nib[v] = neon_row_nibbles(cp[v], d);
            if (shaped) nib[v] = vqtbl1q_u8(g_tbl, nib[v]);
        }
        for (uint32_t q = 0; q < 4; ++q) {
            const ScalarScanCtx& cq = *c4[q];
            const int8x16_t a = vld1q_s8(cq.a8 + d);
            const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
            const int8x16_t al = lo ? vld1q_s8(cq.a8_lo + d) : vdupq_n_s8(0);
            for (uint32_t v = 0; v < 4; ++v) {
                acc[q][v] = shaped
                    ? neon_gdot_s32(acc[q][v], nib[v], a)
                    : neon_nibdot_s32(acc[q][v], nib[v], a);
                if (lo)
                    acclo[q][v] = shaped
                        ? neon_gdot_s32(acclo[q][v], nib[v], al)
                        : neon_nibdot_s32(acclo[q][v], nib[v], al);
            }
        }
    }
    // (A 2-chunk even/odd-accumulator unroll was tried here and REVERTED:
    // measured 64.6 vs 67.5 QPS on c4a/V2 culturaX f=1.0 — the [4][4]
    // accumulator arrays already sit at the 32-q-register budget and the
    // doubled chains spill. The AVX-512 unroll +6% does not carry over.)
    if (!fully_padded) {
        // Zero-masked tail chunk shared by all queries; a8/a8_lo tails are
        // zero-padded buffers, so the full 16-lane loads are safe.
        const uint32_t rem = dim - d16i;           // 1..15
        const uint8x16_t m = neon_tail_mask(rem);
        uint8_t scratch[4][8];
        uint8x16_t nib[4];
        for (uint32_t v = 0; v < 4; ++v) {
            nib[v] = neon_row_nibbles_tail(cp[v], d16i, rem, scratch[v]);
            if (shaped) nib[v] = vqtbl1q_u8(g_tbl, nib[v]);  // then mask
            nib[v] = vandq_u8(nib[v], m);
        }
        for (uint32_t q = 0; q < 4; ++q) {
            const ScalarScanCtx& cq = *c4[q];
            const int8x16_t a = vld1q_s8(cq.a8 + d16i);
            const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
            const int8x16_t al = lo ? vld1q_s8(cq.a8_lo + d16i)
                                    : vdupq_n_s8(0);
            for (uint32_t v = 0; v < 4; ++v) {
                acc[q][v] = shaped
                    ? neon_gdot_s32(acc[q][v], nib[v], a)
                    : neon_nibdot_s32(acc[q][v], nib[v], a);
                if (lo)
                    acclo[q][v] = shaped
                        ? neon_gdot_s32(acclo[q][v], nib[v], al)
                        : neon_nibdot_s32(acclo[q][v], nib[v], al);
            }
        }
    }
    for (uint32_t q = 0; q < 4; ++q) {
        const ScalarScanCtx& cq = *c4[q];
        const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
        for (uint32_t v = 0; v < 4; ++v)
            dots[q][v] = neon_i8_finish(acc[q][v], acclo[q][v], lo,
                                        cq.i8_inv);
    }
    return;
#endif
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
#if defined(SEXTANT_HAS_NEON_DOTSCAN)
    const ScalarScanCtx& c0 = *c4[0];
    const uint32_t dim = c0.dim;
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool shaped = c0.slm_shaped;
    int32x4_t acc[4][4], acclo[4][4];   // [query][row]
    for (uint32_t q = 0; q < 4; ++q)
        for (uint32_t v = 0; v < 4; ++v) {
            acc[q][v] = vdupq_n_s32(0);
            acclo[q][v] = vdupq_n_s32(0);
        }
    for (uint32_t d = 0; d < padded; d += 16) {
        uint8x16_t g[4];               // load ONCE per row, shared
        for (uint32_t v = 0; v < 4; ++v) g[v] = vld1q_u8(cp[v] + d);
        for (uint32_t q = 0; q < 4; ++q) {
            const ScalarScanCtx& cq = *c4[q];
            const int8x16_t a = vld1q_s8(cq.a8 + d);
            const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
            const int8x16_t al = lo ? vld1q_s8(cq.a8_lo + d) : vdupq_n_s8(0);
            for (uint32_t v = 0; v < 4; ++v) {
                acc[q][v] = shaped
                    ? neon_gdot_s32(acc[q][v], g[v], a)
                    : neon_nibdot_s32(acc[q][v], g[v], a);
                if (lo)
                    acclo[q][v] = shaped
                        ? neon_gdot_s32(acclo[q][v], g[v], al)
                        : neon_nibdot_s32(acclo[q][v], g[v], al);
            }
        }
    }
    for (uint32_t q = 0; q < 4; ++q) {
        const ScalarScanCtx& cq = *c4[q];
        const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
        for (uint32_t v = 0; v < 4; ++v)
            dots[q][v] = neon_i8_finish(acc[q][v], acclo[q][v], lo,
                                        cq.i8_inv);
    }
    return;
#endif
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
#if defined(__ARM_NEON) || defined(__aarch64__)
    // NEON float-FMA rerank: 16 dims/chunk, same structure as the AVX-512
    // branch (g-mapped nibbles -> FMA with b/c). b/c are zero-padded to
    // `padded` by the setup, so tail lanes contribute exact zeros — only
    // the (rare) not-fully-padded tail runs scalar, as on x86. Fused FMA
    // may differ from the pure-scalar fallback in the last ulp (the same
    // is true of the AVX-512 branch); integer scan distances are exact.
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16 = fully_padded ? padded : dim / 16 * 16;
    const uint8x16_t g_tbl = vld1q_u8(gu8);
    const uint8x16_t m15 = vdupq_n_u8(0x0F);
    float32x4_t acc1 = vdupq_n_f32(0);
    float32x4_t acc2 = vdupq_n_f32(0);
    for (uint32_t d = 0; d < d16; d += 16) {
        // 8 code bytes hold dims d..d+15 (even dim = lo nibble, odd = hi).
        const uint8x16_t bx =
            vcombine_u8(vld1_u8(row + d / 2), vdup_n_u8(0));
        const uint8x16_t nib = vzip1q_u8(vandq_u8(bx, m15),
                                         vshrq_n_u8(bx, 4));
        const uint8x16_t gf8 = vqtbl1q_u8(g_tbl, nib);
        // u8x16 -> f32x4 lanes, twice per 8 dims.
        const uint16x8_t g16lo = vmovl_u8(vget_low_u8(gf8));
        const uint16x8_t g16hi = vmovl_u8(vget_high_u8(gf8));
        const float32x4_t gf0 = vcvtq_f32_s32(vreinterpretq_s32_u32(
            vmovl_u16(vget_low_u16(g16lo))));
        const float32x4_t gf1 = vcvtq_f32_s32(vreinterpretq_s32_u32(
            vmovl_u16(vget_high_u16(g16lo))));
        const float32x4_t gf2 = vcvtq_f32_s32(vreinterpretq_s32_u32(
            vmovl_u16(vget_low_u16(g16hi))));
        const float32x4_t gf3 = vcvtq_f32_s32(vreinterpretq_s32_u32(
            vmovl_u16(vget_high_u16(g16hi))));
        const float* bp = b + d;
        const float* cp = c + d;
        acc1 = vfmaq_f32(acc1, gf0, vld1q_f32(bp));
        acc1 = vfmaq_f32(acc1, gf1, vld1q_f32(bp + 4));
        acc1 = vfmaq_f32(acc1, gf2, vld1q_f32(bp + 8));
        acc1 = vfmaq_f32(acc1, gf3, vld1q_f32(bp + 12));
        acc2 = vfmaq_f32(acc2, gf0, vmulq_f32(gf0, vld1q_f32(cp)));
        acc2 = vfmaq_f32(acc2, gf1, vmulq_f32(gf1, vld1q_f32(cp + 4)));
        acc2 = vfmaq_f32(acc2, gf2, vmulq_f32(gf2, vld1q_f32(cp + 8)));
        acc2 = vfmaq_f32(acc2, gf3, vmulq_f32(gf3, vld1q_f32(cp + 12)));
    }
    float dist = a + vaddvq_f32(acc1) + vaddvq_f32(acc2);
    if (!fully_padded) {
        for (uint32_t d = d16; d < dim; ++d) {
            const uint8_t byte = row[d / 2];
            const uint8_t nib = (d % 2 == 0) ? (byte & 0xF)
                                             : ((byte >> 4) & 0xF);
            const float gf = static_cast<float>(gu8[nib]);
            dist += b[d] * gf + c[d] * gf * gf;
        }
    }
    return dist;
#else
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
#endif
}

}  // namespace sextant::tree::coders
