// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file x86_64/scalar_scan.impl.hpp
/// scalar_scan: AVX-512 (VNNI/VL/BW) implementations; falls back to the scalar twins when the ISA subset is missing.
/// Included by simd/scalar_scan.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_X86)
#error "x86_64/scalar_scan.impl.hpp is only includable on x86_64"
#endif
#include <immintrin.h>
#include "simd/features.hpp"
#include "tree/coders/scalar_scan_ctx.hpp"
#include "simd/scalar/scalar_scan.ref.hpp"

namespace sextant::tree::coders {

#if defined(SEXTANT_HAS_AVX512_SCAN)
/// 16 nibbles of one 16-dim chunk of row `v`, dim-ordered, as __m128i.
inline __m128i avx512_row_nibbles(const uint8_t* row, uint32_t d) {
    const __m128i b = _mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(row + d / 2));
    const __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4),
                                     _mm_set1_epi8(0x0F));
    // 8 code bytes hold 16 dims. Dims 0-7 come from bytes 0-3, dims 8-15
    // from bytes 4-7 (bytes 8-15 of the register are zero padding).
    const __m128i lo_hi4 = _mm_srli_si128(lo, 4);
    const __m128i hi_hi4 = _mm_srli_si128(hi, 4);
    return _mm_unpacklo_epi64(_mm_unpacklo_epi8(lo, hi),
                              _mm_unpacklo_epi8(lo_hi4, hi_hi4));
}

/// Signed 8-bit a8 (16 dims) dotted with the row's nibbles, exact, via the
/// unsigned-VNNI bias identity. Returns the 16 per-dim products as i32.
/// All 4 rows' nibbles for one 16-dim chunk, row v in 128-bit quarter v.
inline __m512i avx512_nibbles4(const uint8_t* const* cp, uint32_t d) {
    const __m128i n0 = avx512_row_nibbles(cp[0], d);
    const __m128i n1 = avx512_row_nibbles(cp[1], d);
    const __m128i n2 = avx512_row_nibbles(cp[2], d);
    const __m128i n3 = avx512_row_nibbles(cp[3], d);
    return _mm512_inserti32x4(
        _mm512_inserti32x4(
            _mm512_inserti32x4(_mm512_castsi128_si512(n0), n1, 1),
            n2, 2),
        n3, 3);
}
#endif  // AVX512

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
#if defined(__AVX512F__)
    const __m512i sgn = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512i bits = _mm512_castps_si512(
            _mm512_loadu_ps(&b.dist[j]));
        const __m512i keys = _mm512_xor_si512(
            bits, _mm512_or_si512(_mm512_srai_epi32(bits, 31), sgn));
        // Strictly-smaller lanes take the guarded replace; EQUAL keys
        // need the (dist, slot, idx) tie-break, so route them through
        // the scalar check too (rare).
        uint32_t k16[16];
        _mm512_storeu_si512(k16, keys);
        __mmask16 m = _mm512_cmplt_epu32_mask(
            keys, _mm512_set1_epi32(thr));
        while (m) {
            const int l = __builtin_ctz(m);
            m &= m - 1;
            heap_replace_top(heap, k16[l], b.idx[j + l]);
        }
        m = _mm512_cmpeq_epu32_mask(keys, _mm512_set1_epi32(thr));
        while (m) {
            const int l = __builtin_ctz(m);
            m &= m - 1;
            if (heap_should_replace(heap, k16[l], b.idx[j + l]))
                heap_replace_top(heap, k16[l], b.idx[j + l]);
        }
    }
    for (; j < n; ++j) {
        const uint32_t key = f32_to_dist_key(b.dist[j]);
        if (heap_should_replace(heap, key, b.idx[j]))
            heap_replace_top(heap, key, b.idx[j]);
    }
#else
    for (size_t j = 0; j < n; ++j) {
        const uint32_t key = f32_to_dist_key(b.dist[j]);
        if (heap_should_replace(heap, key, b.idx[j]))
            heap_replace_top(heap, key, b.idx[j]);
    }
#endif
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
#if defined(SEXTANT_HAS_AVX512_SCAN)
    const uint32_t dim = c.dim;
    const uint32_t cs = c.cs;
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16i = fully_padded ? padded : dim / 16 * 16;
    const int8_t* a8p = c.a8;
    const int8_t* a8lop = c.i8_mode >= 2 ? c.a8_lo : nullptr;
    // Shared-shape: nibbles map through the u8 f table (pshufb per
    // 128-bit lane) before the dpbusd — the affine f correction
    // (fmin·Σa_d, 1/S) is folded into c0/i8_inv at setup time.
    // dpbusd operand roles: FIRST unsigned, SECOND signed. The g-mapped
    // nibbles (0..255) take the unsigned slot; a8 (int8) broadcasts take
    // the signed slot — the product is then EXACT, no bias correction.
    const __m512i g_tbl = c.slm_shaped
        ? _mm512_broadcast_i32x4(_mm_loadu_si128(
              reinterpret_cast<const __m128i*>(c.shape_u8)))
        : _mm512_setzero_si512();
    __m512i acc = _mm512_setzero_si512();   // quarter v: row v lane sums
    __m512i acclo = _mm512_setzero_si512();
    for (uint32_t d = 0; d < d16i; d += 16) {
        __m512i nibs = avx512_nibbles4(cp, d);
        if (c.slm_shaped) nibs = _mm512_shuffle_epi8(g_tbl, nibs);
        const __m128i a128 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(a8p + d));
        acc = _mm512_dpbusd_epi32(acc, nibs,
                                  _mm512_broadcast_i32x4(a128));
        if (a8lop) {
            const __m128i alo128 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(a8lop + d));
            acclo = _mm512_dpbusd_epi32(acclo, nibs,
                                        _mm512_broadcast_i32x4(alo128));
        }
    }
    alignas(64) int32_t lanes[16];
    alignas(64) int32_t lanes_lo[16];
    _mm512_store_si512(reinterpret_cast<__m512i*>(lanes), acc);
    if (a8lop)
        _mm512_store_si512(reinterpret_cast<__m512i*>(lanes_lo), acclo);
    for (uint32_t v = 0; v < 4; ++v) {
        int64_t s = int64_t(lanes[v * 4]) + lanes[v * 4 + 1] +
                    lanes[v * 4 + 2] + lanes[v * 4 + 3];
        float lo = 0.0f;
        if (a8lop) {
            int64_t sl = int64_t(lanes_lo[v * 4]) + lanes_lo[v * 4 + 1] +
                         lanes_lo[v * 4 + 2] + lanes_lo[v * 4 + 3];
            lo = static_cast<float>(sl) / 127.0f;
        }
        dots[v] = (static_cast<float>(s) + lo) * c.i8_inv;
    }
    if (!fully_padded) {
        for (uint32_t d = d16i; d < dim; ++d) {
            const float a8d = static_cast<float>(a8p[d]) +
                (a8lop ? static_cast<float>(a8lop[d]) / 127.0f : 0.0f);
            for (uint32_t v = 0; v < 4; ++v) {
                const uint8_t byte = cp[v][d / 2];
                const uint8_t nib = (d % 2 == 0) ? (byte & 0xF)
                                                 : ((byte >> 4) & 0xF);
                const uint8_t g = c.slm_shaped ? c.shape_u8[nib] : nib;
                dots[v] += a8d * g * c.i8_inv;
            }
        }
    }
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
#if defined(SEXTANT_HAS_AVX512_SCAN)
    const ScalarScanCtx& c0 = *c4[0];
    const uint32_t dim = c0.dim;
    const uint32_t cs = c0.cs;
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16i = fully_padded ? padded : dim / 16 * 16;
    const __m512i g_tbl = c0.slm_shaped
        ? _mm512_broadcast_i32x4(_mm_loadu_si128(
              reinterpret_cast<const __m128i*>(c0.shape_u8)))
        : _mm512_setzero_si512();
    __m512i acc[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(),
                      _mm512_setzero_si512(), _mm512_setzero_si512()};
    __m512i acclo[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(),
                        _mm512_setzero_si512(), _mm512_setzero_si512()};
    // 2-chunk unroll: even/odd accumulator halves break the per-query
    // dpbusd dependency chain (latency ~2x its issue slot on Zen5) and
    // overlap the next chunk's nibble unpack with the current dots.
    // Integer accumulation reassociates exactly — bit-identical results.
    __m512i acc1[4] = {acc[0], acc[1], acc[2], acc[3]};
    __m512i acclo1[4] = {acclo[0], acclo[1], acclo[2], acclo[3]};
    uint32_t d = 0;
    for (; d + 32 <= d16i; d += 32) {
        __m512i nibs = avx512_nibbles4(cp, d);  // unpack ONCE, shared
        __m512i nibs1 = avx512_nibbles4(cp, d + 16);
        if (c0.slm_shaped) {
            nibs = _mm512_shuffle_epi8(g_tbl, nibs);
            nibs1 = _mm512_shuffle_epi8(g_tbl, nibs1);
        }
        for (uint32_t q = 0; q < 4; ++q) {
            const ScalarScanCtx& cq = *c4[q];
            const __m128i a128 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(cq.a8 + d));
            const __m128i a1281 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(cq.a8 + d + 16));
            acc[q] = _mm512_dpbusd_epi32(
                acc[q], nibs, _mm512_broadcast_i32x4(a128));
            acc1[q] = _mm512_dpbusd_epi32(
                acc1[q], nibs1, _mm512_broadcast_i32x4(a1281));
            if (cq.i8_mode >= 2 && cq.a8_lo) {
                const __m128i alo128 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(cq.a8_lo + d));
                const __m128i alo1281 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(cq.a8_lo + d + 16));
                acclo[q] = _mm512_dpbusd_epi32(
                    acclo[q], nibs, _mm512_broadcast_i32x4(alo128));
                acclo1[q] = _mm512_dpbusd_epi32(
                    acclo1[q], nibs1, _mm512_broadcast_i32x4(alo1281));
            }
        }
    }
    for (; d < d16i; d += 16) {
        __m512i nibs = avx512_nibbles4(cp, d);  // unpack ONCE, shared
        if (c0.slm_shaped) nibs = _mm512_shuffle_epi8(g_tbl, nibs);
        for (uint32_t q = 0; q < 4; ++q) {
            const ScalarScanCtx& cq = *c4[q];
            const __m128i a128 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(cq.a8 + d));
            acc[q] = _mm512_dpbusd_epi32(
                acc[q], nibs, _mm512_broadcast_i32x4(a128));
            if (cq.i8_mode >= 2 && cq.a8_lo) {
                const __m128i alo128 = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(cq.a8_lo + d));
                acclo[q] = _mm512_dpbusd_epi32(
                    acclo[q], nibs, _mm512_broadcast_i32x4(alo128));
            }
        }
    }
    for (uint32_t q = 0; q < 4; ++q) {
        acc[q] = _mm512_add_epi32(acc[q], acc1[q]);
        acclo[q] = _mm512_add_epi32(acclo[q], acclo1[q]);
    }
    // Epilogue: fold each 128-bit lane's four dwords into the row-v total
    // with SIMD shuffles only (row v lives in lane v). Single store; the
    // four row totals are read from the folded lanes.
    alignas(64) int32_t sums[16];
    alignas(64) int32_t sums_lo[16];
    for (uint32_t q = 0; q < 4; ++q) {
        const ScalarScanCtx& cq = *c4[q];
        const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
        __m512i t = _mm512_add_epi32(acc[q], _mm512_shuffle_epi32(
                                         acc[q], _MM_SHUFFLE(2, 3, 0, 1)));
        t = _mm512_add_epi32(t, _mm512_shuffle_epi32(
                                 t, _MM_SHUFFLE(1, 0, 3, 2)));
        __m512i u = t;
        if (lo) {
            u = _mm512_add_epi32(
                acclo[q], _mm512_shuffle_epi32(acclo[q],
                                               _MM_SHUFFLE(2, 3, 0, 1)));
            u = _mm512_add_epi32(u, _mm512_shuffle_epi32(
                                     u, _MM_SHUFFLE(1, 0, 3, 2)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(sums_lo), u);
        }
        _mm512_store_si512(reinterpret_cast<__m512i*>(sums), t);
        if (lo) {
            const __m128 f = _mm_add_ps(
                _mm_cvtepi32_ps(_mm_setr_epi32(sums[0], sums[4], sums[8],
                                               sums[12])),
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_setr_epi32(
                              sums_lo[0], sums_lo[4], sums_lo[8],
                              sums_lo[12])),
                           _mm_set1_ps(1.0f / 127.0f)));
            _mm_storeu_ps(&dots[q][0], _mm_mul_ps(f, _mm_set1_ps(cq.i8_inv)));
        } else {
            const __m128 f = _mm_mul_ps(
                _mm_cvtepi32_ps(_mm_setr_epi32(sums[0], sums[4], sums[8],
                                               sums[12])),
                _mm_set1_ps(cq.i8_inv));
            _mm_storeu_ps(&dots[q][0], f);
        }
    }
    if (!fully_padded) {
        // SIMD tail: masked loads build zero-padded rows; zero nibbles
        // contribute nothing to dpbusd, so the padded chunk is exact.
        const uint32_t rem = dim - d16i;           // 1..15 dims
        const uint32_t nbytes = (rem + 1) / 2;     // 1..8 bytes
        auto row_masked = [&](const uint8_t* row) {
            const __m128i b = _mm_maskz_loadu_epi8(
                static_cast<__mmask16>((1u << nbytes) - 1u),
                row + d16i / 2);
            const __m128i m = _mm_set1_epi8(0x0F);
            const __m128i l = _mm_and_si128(b, m);
            const __m128i h = _mm_and_si128(_mm_srli_epi16(b, 4), m);
            const __m128i l4 = _mm_srli_si128(l, 4);
            const __m128i h4 = _mm_srli_si128(h, 4);
            return _mm_unpacklo_epi64(_mm_unpacklo_epi8(l, h),
                                      _mm_unpacklo_epi8(l4, h4));
        };
        const __m512i nibs = _mm512_inserti32x4(
            _mm512_inserti32x4(
                _mm512_inserti32x4(
                    _mm512_castsi128_si512(row_masked(cp[0])),
                    row_masked(cp[1]), 1),
                row_masked(cp[2]), 2),
            row_masked(cp[3]), 3);
        const __m512i nibs_g =
            c0.slm_shaped ? _mm512_shuffle_epi8(g_tbl, nibs) : nibs;
        // __mmask16, NOT __mmask8: rem is 9..14 for real tail dims (cs =
        // ceil(dim/2) makes rem=15 fully-padded), and an 8-bit mask
        // silently zeroed a8 lanes 8..15, dropping tail dims 8..14.
        // Caught by test_dots4_kernel (q4-vs-ref diverged for rem >= 9).
        const __mmask16 ma = static_cast<__mmask16>((1u << rem) - 1u);
        auto fold = [](__m512i v) {
            __m512i t = _mm512_add_epi32(
                v, _mm512_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm512_add_epi32(
                t, _mm512_shuffle_epi32(t, _MM_SHUFFLE(1, 0, 3, 2)));
        };
        for (uint32_t q = 0; q < 4; ++q) {
            const ScalarScanCtx& cq = *c4[q];
            const bool lo = cq.i8_mode >= 2 && cq.a8_lo;
            const __m128i a128 = _mm_maskz_loadu_epi8(ma, cq.a8 + d16i);
            __m512i tq = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(), nibs_g,
                _mm512_broadcast_i32x4(a128));
            __m512i ulo = tq;
            if (lo) {
                const __m128i alo = _mm_maskz_loadu_epi8(ma,
                                                         cq.a8_lo + d16i);
                ulo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), nibs_g,
                                          _mm512_broadcast_i32x4(alo));
            }
            _mm512_store_si512(reinterpret_cast<__m512i*>(sums), fold(tq));
            if (lo) _mm512_store_si512(reinterpret_cast<__m512i*>(sums_lo),
                                       fold(ulo));
            const __m128 f0 = _mm_cvtepi32_ps(
                _mm_setr_epi32(sums[0], sums[4], sums[8], sums[12]));
            const __m128 f = lo
                ? _mm_add_ps(f0, _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_setr_epi32(
                        sums_lo[0], sums_lo[4], sums_lo[8], sums_lo[12])),
                    _mm_set1_ps(1.0f / 127.0f)))
                : f0;
            _mm_storeu_ps(&dots[q][0], _mm_add_ps(
                _mm_loadu_ps(&dots[q][0]),
                _mm_mul_ps(f, _mm_set1_ps(cq.i8_inv))));
        }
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
#if defined(SEXTANT_HAS_AVX512_SCAN)
    const uint32_t dim = c.dim;
    const uint32_t cs = c.cs;
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16 = fully_padded ? padded : dim / 16 * 16;
    const __m128i f_tbl = c.slm_shaped
        ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.shape_u8))
        : _mm_setzero_si128();
    const float* ftbl = c.shape_f32;
    __m512 acc[4];
    for (uint32_t v = 0; v < 4; ++v) acc[v] = _mm512_setzero_ps();
    for (uint32_t d = 0; d < d16; d += 16) {
        const __m512 a = _mm512_loadu_ps(c.a_uni + d);
        for (uint32_t v = 0; v < 4; ++v) {
            __m128i n = avx512_row_nibbles(cp[v], d);
            if (c.slm_shaped) n = _mm_shuffle_epi8(f_tbl, n);
            const __m512 nf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n));
            acc[v] = _mm512_fmadd_ps(nf, a, acc[v]);
        }
    }
    for (uint32_t v = 0; v < 4; ++v) dots[v] = _mm512_reduce_add_ps(acc[v]);
    if (!fully_padded) {
        for (uint32_t d = d16; d < dim; ++d) {
            for (uint32_t v = 0; v < 4; ++v) {
                const uint8_t byte = cp[v][d / 2];
                const uint8_t nib = (d % 2 == 0) ? (byte & 0xF)
                                                 : ((byte >> 4) & 0xF);
                dots[v] += c.a_uni[d] *
                    (c.slm_shaped ? ftbl[nib] : float(nib));
            }
        }
    }
    return;
#endif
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
#if defined(SEXTANT_HAS_AVX512_SCAN)
    const uint32_t padded = (dim + 15) / 16 * 16;
    const bool fully_padded = padded / 2 <= cs;
    const uint32_t d16 = fully_padded ? padded : dim / 16 * 16;
    const __m128i g_tbl = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(gu8));
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    for (uint32_t d = 0; d < d16; d += 16) {
        const __m512 bb = _mm512_loadu_ps(b + d);
        const __m512 cc = _mm512_loadu_ps(c + d);
        __m128i n = avx512_row_nibbles(row, d);
        n = _mm_shuffle_epi8(g_tbl, n);
        const __m512 gf =
            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(n));
        acc1 = _mm512_fmadd_ps(gf, bb, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_mul_ps(gf, gf), cc, acc2);
    }
    float dist = a + _mm512_reduce_add_ps(acc1) + _mm512_reduce_add_ps(acc2);
    if (!fully_padded) {
        for (uint32_t d = d16; d < dim; ++d) {
            const uint8_t byte = row[d / 2];
            const uint8_t nib = (d % 2 == 0) ? (byte & 0xF)
                                             : ((byte >> 4) & 0xF);
            const float gf = g[nib];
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
