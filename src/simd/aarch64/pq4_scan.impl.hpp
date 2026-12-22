// Split from the former src/simd_kernels.hpp (one implementation per arch).
#pragma once
/// @file aarch64/pq4_scan.impl.hpp
/// pq4_scan: AArch64 (NEON, optional SVE) implementations.
/// Included by simd/pq4_scan.hpp — do not include directly.
#if !defined(SEXTANT_SIMD_ARCH_AARCH64)
#error "aarch64/pq4_scan.impl.hpp is only includable on aarch64"
#endif
#include <arm_neon.h>
#include "simd/features.hpp"

namespace sextant {
namespace simd {

// ---------------------------------------------------------------------------
// PQ-FastScan: 4-bank split-table shuffle kernel for 8-bit PQ codes.
// ---------------------------------------------------------------------------
//
// Replaces the per-code gather (`lut_distance_batch4`) with a NEON shuffle
// that processes 16 codes per inner-loop iteration with zero gather. The 256-
// entry uint8 LUT row is split into 4 banks of 64 bytes (each bank = one
// `uint8x16x4_t` table-quad = 4 NEON registers concatenated); four
// `vqtbl4q_u8` calls with `code>>6` bank-routing cover all 256 codes exactly.
//
// Technique: Quicker-ADC (André et al., arXiv:1812.09162 §3.2), ported from
// AVX512-VBMI `vpermi2b` (7-bit / 128-byte) to NEON `vqtbl4q_u8` (6-bit /
// 64-byte). See `docs/fastscan_research_2026-07-25.md` for the feasibility
// analysis that selected this over alternatives (4-bit PQ, nibble-split,
// UDOT low-rank — all rejected).
//
// Why this beats gather: the existing gather path spends ~86% of cycles on
// scalar index arithmetic (`s*K + code[s]` per code per segment — see
// `docs/lut_distance_simd_findings.md`). The shuffle kernel computes the
// index *as* the `tbl` argument, collapsing that overhead. Measured 2.6×
// over scalar gather on Mac NEON pre-plan; V2 model predicts ~4× (V2's
// `vqtbl4q` V01-pipe throughput is higher than Apple's for the 4-reg form).
//
// ITERATION ORDER IS SEGMENT-MAJOR. The natural "for each block, sum across
// segments" order reloads the 4 table-quads (16 NEON regs) for every block,
// and at graph-search batch sizes (16-1024 codes) the LUT-load cost dominates
// the shuffle savings (microbench: only 1.26× in that order). The fix is
// FAISS/ScaNN's iteration order: outer loop over segments (load the segment's
// 4 table-quads once), inner loop over all blocks (look up that one segment's
// contribution for every block against the hot tables). Per-block partial
// sums live in a caller-allocated scratch buffer; after the m-segment outer
// loop, partial sums are the final uint16 accumulator values.
//
// This requires the caller to materialize the block list upfront (which the
// search path already does — up to 1024 neighbors pinned via one pin_codes
// call before batching). The per-block `fastscan_block16` variant below is
// retained for tests/small batches but should not be on the hot path.

/// Segment-major FastScan over many 16-code blocks against one LUT.
///
/// For each of `m` segments: load that segment's 4 table-quads once, then
/// shuffle-lookup every block's 16 codes against the hot tables, widening
/// and accumulating into per-block uint32 partial sums.
///
/// Shape contract:
///   - `blocks`: `n_blocks × m × 16` bytes, segment-major within each block.
///     Block `b`, segment `s`, code `j` is at `blocks[(b*m + s)*16 + j]`.
///   - `lut8`: `[m][256]` uint8 LUT (one per query; reused across all blocks).
///   - `partial_sums`: `n_blocks × 16` uint32, caller-allocated scratch,
///     zeroed on entry, holds final per-block distances on return. Lane
///     `(b, j)` is the distance for block `b`'s j-th code.
///   - `valid_masks`: `n_blocks` uint16 values, bit `j` set ⇒ lane `j` of
///     block `b` is a real code; cleared ⇒ padding. Invalid lanes receive
///     0xFFFFFFFF in the output (never argmin-winners).
inline void fastscan_many(const uint8_t* blocks, uint32_t n_blocks,
                          const uint8_t* lut8, uint32_t m,
                          const uint16_t* valid_masks,
                          uint32_t* partial_sums) {
#if defined(SEXTANT_HAS_NEON)
    // Zero the partial sums.
    std::memset(partial_sums, 0, size_t(n_blocks) * 16 * sizeof(uint32_t));

    // Segment-major outer loop: one segment's tables live in registers
    // across ALL blocks. This is the key difference from the per-block
    // variant — LUT loads amortise over n_blocks, not over m.
    for (uint32_t s = 0; s < m; s++) {
        const uint8_t* lut_row = lut8 + s * 256;

        // Load this segment's 4 table-quads (16 NEON regs). Live for the
        // entire inner block loop.
        uint8x16x4_t T0, T1, T2, T3;
        for (int r = 0; r < 4; r++) {
            T0.val[r] = vld1q_u8(lut_row +  0 + r * 16);
            T1.val[r] = vld1q_u8(lut_row + 64 + r * 16);
            T2.val[r] = vld1q_u8(lut_row + 128 + r * 16);
            T3.val[r] = vld1q_u8(lut_row + 192 + r * 16);
        }
        const uint8x16_t oob = vdupq_n_u8(0xFF);

        uint32_t b = 0;
        // 2-block batch: amortises the per-block address-compute and lets
        // the shuffle pipeline stay full.
        for (; b + 1 < n_blocks; b += 2) {
            const uint8_t* blk0 = blocks + (size_t)b * m * 16 + s * 16;
            const uint8_t* blk1 = blocks + (size_t)(b + 1) * m * 16 + s * 16;
            const uint8x16_t c0 = vld1q_u8(blk0);
            const uint8x16_t c1 = vld1q_u8(blk1);

            const uint8x16_t i0 = vandq_u8(c0, vdupq_n_u8(63));
            const uint8x16_t b0 = vshrq_n_u8(c0, 6);
            const uint8x16_t i1 = vandq_u8(c1, vdupq_n_u8(63));
            const uint8x16_t b1 = vshrq_n_u8(c1, 6);

            // 4-bank lookup for each block.
            uint8x16_t r0 = vdupq_n_u8(0);
            uint8x16_t r1 = vdupq_n_u8(0);
            for (uint8_t bk = 0; bk < 4; bk++) {
                const uint8x16_t bk_v = vdupq_n_u8(bk);
                const uint8x16_t m0 = vceqq_u8(b0, bk_v);
                const uint8x16_t m1 = vceqq_u8(b1, bk_v);
                const uint8x16_t idx0 = vbslq_u8(m0, i0, oob);
                const uint8x16_t idx1 = vbslq_u8(m1, i1, oob);
                const uint8x16_t t0 = (bk == 0) ? vqtbl4q_u8(T0, idx0)
                                      : (bk == 1) ? vqtbl4q_u8(T1, idx0)
                                      : (bk == 2) ? vqtbl4q_u8(T2, idx0)
                                                  : vqtbl4q_u8(T3, idx0);
                const uint8x16_t t1 = (bk == 0) ? vqtbl4q_u8(T0, idx1)
                                      : (bk == 1) ? vqtbl4q_u8(T1, idx1)
                                      : (bk == 2) ? vqtbl4q_u8(T2, idx1)
                                                  : vqtbl4q_u8(T3, idx1);
                r0 = vorrq_u8(r0, t0);
                r1 = vorrq_u8(r1, t1);
            }

            // Widen u8 → u16 → u32 and accumulate into partial_sums.
            uint32_t* psum0 = partial_sums + (size_t)b * 16;
            uint32_t* psum1 = partial_sums + (size_t)(b + 1) * 16;
            const uint32x4_t p00 = vld1q_u32(psum0 +  0);
            const uint32x4_t p01 = vld1q_u32(psum0 +  4);
            const uint32x4_t p02 = vld1q_u32(psum0 +  8);
            const uint32x4_t p03 = vld1q_u32(psum0 + 12);
            const uint32x4_t p10 = vld1q_u32(psum1 +  0);
            const uint32x4_t p11 = vld1q_u32(psum1 +  4);
            const uint32x4_t p12 = vld1q_u32(psum1 +  8);
            const uint32x4_t p13 = vld1q_u32(psum1 + 12);

            const uint16x8_t lo0 = vmovl_u8(vget_low_u8(r0));
            const uint16x8_t hi0 = vmovl_u8(vget_high_u8(r0));
            const uint16x8_t lo1 = vmovl_u8(vget_low_u8(r1));
            const uint16x8_t hi1 = vmovl_u8(vget_high_u8(r1));

            vst1q_u32(psum0 +  0, vaddw_u16(p00, vget_low_u16(lo0)));
            vst1q_u32(psum0 +  4, vaddw_u16(p01, vget_high_u16(lo0)));
            vst1q_u32(psum0 +  8, vaddw_u16(p02, vget_low_u16(hi0)));
            vst1q_u32(psum0 + 12, vaddw_u16(p03, vget_high_u16(hi0)));
            vst1q_u32(psum1 +  0, vaddw_u16(p10, vget_low_u16(lo1)));
            vst1q_u32(psum1 +  4, vaddw_u16(p11, vget_high_u16(lo1)));
            vst1q_u32(psum1 +  8, vaddw_u16(p12, vget_low_u16(hi1)));
            vst1q_u32(psum1 + 12, vaddw_u16(p13, vget_high_u16(hi1)));
        }
        // Tail block.
        if (b < n_blocks) {
            const uint8_t* blk = blocks + (size_t)b * m * 16 + s * 16;
            const uint8x16_t c = vld1q_u8(blk);
            const uint8x16_t i = vandq_u8(c, vdupq_n_u8(63));
            const uint8x16_t bk_v = vshrq_n_u8(c, 6);
            uint8x16_t r = vdupq_n_u8(0);
            for (uint8_t bk = 0; bk < 4; bk++) {
                const uint8x16_t m_v = vceqq_u8(bk_v, vdupq_n_u8(bk));
                const uint8x16_t idx = vbslq_u8(m_v, i, oob);
                const uint8x16_t t = (bk == 0) ? vqtbl4q_u8(T0, idx)
                                      : (bk == 1) ? vqtbl4q_u8(T1, idx)
                                      : (bk == 2) ? vqtbl4q_u8(T2, idx)
                                                  : vqtbl4q_u8(T3, idx);
                r = vorrq_u8(r, t);
            }
            uint32_t* psum = partial_sums + (size_t)b * 16;
            const uint32x4_t p0 = vld1q_u32(psum +  0);
            const uint32x4_t p1 = vld1q_u32(psum +  4);
            const uint32x4_t p2 = vld1q_u32(psum +  8);
            const uint32x4_t p3 = vld1q_u32(psum + 12);
            const uint16x8_t lo = vmovl_u8(vget_low_u8(r));
            const uint16x8_t hi = vmovl_u8(vget_high_u8(r));
            vst1q_u32(psum +  0, vaddw_u16(p0, vget_low_u16(lo)));
            vst1q_u32(psum +  4, vaddw_u16(p1, vget_high_u16(lo)));
            vst1q_u32(psum +  8, vaddw_u16(p2, vget_low_u16(hi)));
            vst1q_u32(psum + 12, vaddw_u16(p3, vget_high_u16(hi)));
        }
    }

    // Apply validity masks: invalid lanes → 0xFFFFFFFF (max u32).
    const uint32x4_t invalid = vdupq_n_u32(0xFFFFFFFFu);
    for (uint32_t b = 0; b < n_blocks; b++) {
        const uint16_t m_lo = valid_masks[b];
        uint32_t* psum = partial_sums + (size_t)b * 16;
        alignas(16) uint32_t mask_q[4][4];
        for (int q = 0; q < 4; q++) {
            for (int lane = 0; lane < 4; lane++) {
                const uint32_t bit = (q * 4 + lane);
                mask_q[q][lane] = (m_lo >> bit) & 1u ? 0xFFFFFFFFu : 0;
            }
        }
        const uint32x4_t vm0 = vld1q_u32(mask_q[0]);
        const uint32x4_t vm1 = vld1q_u32(mask_q[1]);
        const uint32x4_t vm2 = vld1q_u32(mask_q[2]);
        const uint32x4_t vm3 = vld1q_u32(mask_q[3]);
        vst1q_u32(psum +  0, vbslq_u32(vm0, vld1q_u32(psum +  0), invalid));
        vst1q_u32(psum +  4, vbslq_u32(vm1, vld1q_u32(psum +  4), invalid));
        vst1q_u32(psum +  8, vbslq_u32(vm2, vld1q_u32(psum +  8), invalid));
        vst1q_u32(psum + 12, vbslq_u32(vm3, vld1q_u32(psum + 12), invalid));
    }
#else
    // Scalar fallback — correctness only.
    std::memset(partial_sums, 0, size_t(n_blocks) * 16 * sizeof(uint32_t));
    for (uint32_t b = 0; b < n_blocks; b++) {
        for (uint32_t s = 0; s < m; s++) {
            const uint8_t* lut_row = lut8 + s * 256;
            const uint8_t* code_row = blocks + (size_t)b * m * 16 + s * 16;
            for (uint32_t j = 0; j < 16; j++) {
                partial_sums[(size_t)b * 16 + j] += lut_row[code_row[j]];
            }
        }
        for (uint32_t j = 0; j < 16; j++) {
            if (!((valid_masks[b] >> j) & 1u)) {
                partial_sums[(size_t)b * 16 + j] = 0xFFFFFFFFu;
            }
        }
    }
#endif
}

/// Single-block FastScan — retained for tests and small batches. Loads the
/// LUT table-quads per segment (no cross-block amortisation); do NOT use on
/// the hot path. The segment-major `fastscan_many` above is the production
/// kernel. At graph-search batch sizes this per-block variant measured only
/// 1.26× over gather (LUT-load bound); `fastscan_many` removes that cost.
inline void fastscan_block16(const uint8_t* code_block,
                             const uint8_t* lut8,
                             uint32_t m,
                             uint16_t valid_mask,
                             uint32_t out[16]) {
#if defined(SEXTANT_HAS_NEON)
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    uint32x4_t acc2 = vdupq_n_u32(0);
    uint32x4_t acc3 = vdupq_n_u32(0);

    for (uint32_t s = 0; s < m; s++) {
        const uint8_t* code_row = code_block + s * 16;
        const uint8_t* lut_row  = lut8 + s * 256;

        const uint8x16_t c16 = vld1q_u8(code_row);
        const uint8x16_t i16 = vandq_u8(c16, vdupq_n_u8(63));
        const uint8x16_t b16 = vshrq_n_u8(c16, 6);

        uint8x16x4_t T0, T1, T2, T3;
        const uint8_t* row_base = lut_row;
        for (int r = 0; r < 4; r++) {
            T0.val[r] = vld1q_u8(row_base +  0*16 + r*16);
            T1.val[r] = vld1q_u8(row_base + 64    + r*16);
            T2.val[r] = vld1q_u8(row_base + 128   + r*16);
            T3.val[r] = vld1q_u8(row_base + 192   + r*16);
        }

        const uint8x16_t oob = vdupq_n_u8(0xFF);
        uint8x16_t res = vdupq_n_u8(0);
        for (uint8_t bk = 0; bk < 4; bk++) {
            const uint8x16_t bank_cmp = vceqq_u8(b16, vdupq_n_u8(bk));
            const uint8x16_t idx = vbslq_u8(bank_cmp, i16, oob);
            const uint8x16_t r = (bk == 0) ? vqtbl4q_u8(T0, idx)
                                  : (bk == 1) ? vqtbl4q_u8(T1, idx)
                                  : (bk == 2) ? vqtbl4q_u8(T2, idx)
                                              : vqtbl4q_u8(T3, idx);
            res = vorrq_u8(res, r);
        }

        const uint16x8_t lo16 = vmovl_u8(vget_low_u8(res));
        const uint16x8_t hi16 = vmovl_u8(vget_high_u8(res));
        acc0 = vaddw_u16(acc0, vget_low_u16(lo16));
        acc1 = vaddw_u16(acc1, vget_high_u16(lo16));
        acc2 = vaddw_u16(acc2, vget_low_u16(hi16));
        acc3 = vaddw_u16(acc3, vget_high_u16(hi16));
    }

    const uint32x4_t invalid = vdupq_n_u32(0xFFFFFFFFu);
    const uint16_t m_lo = valid_mask;
    alignas(16) uint32_t mask_q0[4] = {
        (m_lo & 0x0001) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0002) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0004) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0008) ? 0xFFFFFFFFu : 0,
    };
    alignas(16) uint32_t mask_q1[4] = {
        (m_lo & 0x0010) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0020) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0040) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0080) ? 0xFFFFFFFFu : 0,
    };
    alignas(16) uint32_t mask_q2[4] = {
        (m_lo & 0x0100) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0200) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0400) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x0800) ? 0xFFFFFFFFu : 0,
    };
    alignas(16) uint32_t mask_q3[4] = {
        (m_lo & 0x1000) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x2000) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x4000) ? 0xFFFFFFFFu : 0,
        (m_lo & 0x8000) ? 0xFFFFFFFFu : 0,
    };
    const uint32x4_t vm0 = vld1q_u32(mask_q0);
    const uint32x4_t vm1 = vld1q_u32(mask_q1);
    const uint32x4_t vm2 = vld1q_u32(mask_q2);
    const uint32x4_t vm3 = vld1q_u32(mask_q3);
    acc0 = vbslq_u32(vm0, acc0, invalid);
    acc1 = vbslq_u32(vm1, acc1, invalid);
    acc2 = vbslq_u32(vm2, acc2, invalid);
    acc3 = vbslq_u32(vm3, acc3, invalid);

    vst1q_u32(out +  0, acc0);
    vst1q_u32(out +  4, acc1);
    vst1q_u32(out +  8, acc2);
    vst1q_u32(out + 12, acc3);
#else
    // Scalar fallback — correctness only, not optimised.
    for (uint32_t j = 0; j < 16; j++) {
        if (!((valid_mask >> j) & 1u)) {
            out[j] = 0xFFFFFFFFu;
            continue;
        }
        uint32_t acc = 0;
        for (uint32_t s = 0; s < m; s++) {
            const uint8_t code = code_block[s * 16 + j];
            acc += lut8[s * 256 + code];
        }
        out[j] = acc;
    }
#endif
}

// ---------------------------------------------------------------------------
// PQ-FastScan (4-bit): NEON `vqtbl1q_u8` kernel for 4-bit PQ codes.
// ---------------------------------------------------------------------------
//
// Production path for IVF-list-scan (Option A). Replaces the 8-bit
// `fastscan_many` (which was rejected for graph-search: too few codes/batch
// and 256-byte LUT loads dominate). The 4-bit kernel's 16-byte LUT row fits
// entirely in one NEON register, so one `vqtbl1q_u8` per nibble-half suffices
// — no 4-bank split, no LUT-load amortisation games. Measured ~330 M codes/s
// on Mac, flat across batch sizes 1-8192 blocks (3 KB LUT fits L1 trivially).
//
// Layout (load-bearing — DO NOT modify without re-validating recall):
//   - `code_block`: `[m][16]` bytes, segment-major within the block.
//     For segment s, byte k (0≤k<16) packs TWO vectors' s-th nibbles:
//       low  nibble of byte k = vector (b*32 + k)        (the "lo" lanes)
//       high nibble of byte k = vector (b*32 + 16 + k)   (the "hi" lanes)
//     The final partial block is zero-padded (those lanes are masked out by
//     `valid_mask`). NOTE: NOT (2k, 2k+1) — that would deinterleave the
//     kernel's output order. This is the FAISS `perm0` permutation.
//   - `lut4`: `[m][16]` uint8 (one row per segment; 16 entries = 2^4 centroids).
//   - `out`: 32 uint32 distances. Lanes 0..15 = lo nibbles (vectors 0..15),
//     lanes 16..31 = hi nibbles (vectors 16..31).
//
// LUT quantization (see quantize_lut_u4_compander; the
// production default is the min-focused compander, A = 255/max_span with
// clamp [0,15] — empirically better for within-LUT ranking than the
// whole-span 15/max_span the 2026-07-25 spike validated):
//   - Per-segment min subtracted; one GLOBAL scale.
//   - The kernel accumulates into uint16 *internally* (safe: per-lane max =
//     m×15, e.g. 2880 at m=192) and widens to uint32 only at extraction.
//     (Historical note: a much larger scale with a u8-width range once made
//     near-every entry collapse → recall 0.0006; the m×15 envelope is the
//     hard ceiling.)
//   - Offset (sum of per-segment mins) is dropped by the compander default
//     — valid for argmin only; the affine variant exposes it via the
//     builder.

/// Single-block 4-bit FastScan kernel — 32 codes/block.
///
/// Promoted from `scripts/spike_pq4_recall.cpp` (recall 0.9919 @ 1298 QPS on
/// arxiv100k); the inner loop was then optimized to the **8-chain** pattern
/// (two sets of 4 accumulator chains, alternating per segment). The original
/// 4-chain baseline is at the hardware limit on Apple Silicon (no ILP gain),
/// but Neoverse-V2 (c4a) has a longer pipeline and benefits measurably from
/// the doubled ILP — 181 M codes/s (8chain) vs 160 M codes/s (baseline) on
/// V2, vs 336 vs 342 on Apple Silicon (within noise). See
/// `scripts/bench_kernel.cpp` for the microbench.
///
/// The 8-chain pattern: process two consecutive segments per iteration, one
/// into the a0 accumulator set, one into a1. Two independent 4-deep chains
/// per set → 8 chains total → the OoO execution unit has more parallelism to
/// hide the vaddq_u16 latency. Total ops unchanged; only scheduling differs.
inline void pq4_block32(const uint8_t* code_block, const uint8_t* lut4,
                        uint32_t m, uint32_t out[32]) {
#if defined(SEXTANT_HAS_NEON)
    // Two accumulator sets (8 chains total). Each set has the 4 quartets:
    // lo_a/lo_b = low-nibble lanes (vectors 0..7 / 8..15),
    // hi_a/hi_b = high-nibble lanes (vectors 16..23 / 24..31).
    uint16x8_t a0_lo_a = vdupq_n_u16(0), a1_lo_a = vdupq_n_u16(0);
    uint16x8_t a0_lo_b = vdupq_n_u16(0), a1_lo_b = vdupq_n_u16(0);
    uint16x8_t a0_hi_a = vdupq_n_u16(0), a1_hi_a = vdupq_n_u16(0);
    uint16x8_t a0_hi_b = vdupq_n_u16(0), a1_hi_b = vdupq_n_u16(0);
    const uint8x16_t mask4 = vdupq_n_u8(0x0F);

    // Process 2 segments per iteration; one into a0, one into a1.
    const uint32_t m_round2 = (m / 2) * 2;
    uint32_t s = 0;
    for (; s < m_round2; s += 2) {
        // Even segment → a0.
        {
            const uint8x16_t lut_v = vld1q_u8(lut4 + s * 16);
            const uint8x16_t c = vld1q_u8(code_block + s * 16);
            const uint8x16_t clo = vandq_u8(c, mask4);
            const uint8x16_t chi = vshrq_n_u8(c, 4);
            const uint8x16_t rlo = vqtbl1q_u8(lut_v, clo);
            const uint8x16_t rhi = vqtbl1q_u8(lut_v, chi);
            a0_lo_a = vaddq_u16(a0_lo_a, vmovl_u8(vget_low_u8(rlo)));
            a0_lo_b = vaddq_u16(a0_lo_b, vmovl_u8(vget_high_u8(rlo)));
            a0_hi_a = vaddq_u16(a0_hi_a, vmovl_u8(vget_low_u8(rhi)));
            a0_hi_b = vaddq_u16(a0_hi_b, vmovl_u8(vget_high_u8(rhi)));
        }
        // Odd segment → a1.
        {
            const uint8x16_t lut_v = vld1q_u8(lut4 + (s + 1) * 16);
            const uint8x16_t c = vld1q_u8(code_block + (s + 1) * 16);
            const uint8x16_t clo = vandq_u8(c, mask4);
            const uint8x16_t chi = vshrq_n_u8(c, 4);
            const uint8x16_t rlo = vqtbl1q_u8(lut_v, clo);
            const uint8x16_t rhi = vqtbl1q_u8(lut_v, chi);
            a1_lo_a = vaddq_u16(a1_lo_a, vmovl_u8(vget_low_u8(rlo)));
            a1_lo_b = vaddq_u16(a1_lo_b, vmovl_u8(vget_high_u8(rlo)));
            a1_hi_a = vaddq_u16(a1_hi_a, vmovl_u8(vget_low_u8(rhi)));
            a1_hi_b = vaddq_u16(a1_hi_b, vmovl_u8(vget_high_u8(rhi)));
        }
    }
    // Tail segment (if m is odd).
    if (s < m) {
        const uint8x16_t lut_v = vld1q_u8(lut4 + s * 16);
        const uint8x16_t c = vld1q_u8(code_block + s * 16);
        const uint8x16_t clo = vandq_u8(c, mask4);
        const uint8x16_t chi = vshrq_n_u8(c, 4);
        const uint8x16_t rlo = vqtbl1q_u8(lut_v, clo);
        const uint8x16_t rhi = vqtbl1q_u8(lut_v, chi);
        a0_lo_a = vaddq_u16(a0_lo_a, vmovl_u8(vget_low_u8(rlo)));
        a0_lo_b = vaddq_u16(a0_lo_b, vmovl_u8(vget_high_u8(rlo)));
        a0_hi_a = vaddq_u16(a0_hi_a, vmovl_u8(vget_low_u8(rhi)));
        a0_hi_b = vaddq_u16(a0_hi_b, vmovl_u8(vget_high_u8(rhi)));
    }
    // Merge a0 + a1 into the final 4 accumulators.
    const uint16x8_t acc_lo_a = vaddq_u16(a0_lo_a, a1_lo_a);
    const uint16x8_t acc_lo_b = vaddq_u16(a0_lo_b, a1_lo_b);
    const uint16x8_t acc_hi_a = vaddq_u16(a0_hi_a, a1_hi_a);
    const uint16x8_t acc_hi_b = vaddq_u16(a0_hi_b, a1_hi_b);
    // u32 extraction (u16 internal accum is safe: per-lane max = m×15 ≪ 65535).
    vst1q_u32(out +  0, vmovl_u16(vget_low_u16 (acc_lo_a)));
    vst1q_u32(out +  4, vmovl_u16(vget_high_u16(acc_lo_a)));
    vst1q_u32(out +  8, vmovl_u16(vget_low_u16 (acc_lo_b)));
    vst1q_u32(out + 12, vmovl_u16(vget_high_u16(acc_lo_b)));
    vst1q_u32(out + 16, vmovl_u16(vget_low_u16 (acc_hi_a)));
    vst1q_u32(out + 20, vmovl_u16(vget_high_u16(acc_hi_a)));
    vst1q_u32(out + 24, vmovl_u16(vget_low_u16 (acc_hi_b)));
    vst1q_u32(out + 28, vmovl_u16(vget_high_u16(acc_hi_b)));
#else
    for (uint32_t j = 0; j < 16; j++) out[j] = 0;
    for (uint32_t j = 0; j < 16; j++) out[16 + j] = 0;
    for (uint32_t s = 0; s < m; s++) {
        const uint8_t* codes = code_block + s * 16;
        const uint8_t* row   = lut4 + s * 16;
        for (uint32_t j = 0; j < 16; j++) {
            out[j]      += row[codes[j] & 0x0F];
            out[16 + j] += row[codes[j] >> 4];
        }
    }
#endif
}

/// Multi-block 4-bit FastScan. Scans `n_blocks` blocks against one LUT, writing
/// `n_blocks × 32` uint32 distances into `partial_sums`, then applies
/// `valid_masks` to mask out padding lanes (invalid lanes → 0xFFFFFFFF).
///
/// `blocks`: `n_blocks × m × 16` bytes, segment-major within each block (the
///   same layout as `pq4_block32`'s `code_block`, concatenated).
/// `lut4`: `m × 16` uint8 LUT (one per query; reused across all blocks).
/// `valid_masks`: `n_blocks` uint32 values. For block b, bit j (0≤j<32) set ⇒
///   lane j is a real vector; cleared ⇒ padding. Lane j maps to vector
///   `b*32 + j` (lo lanes 0..15, hi lanes 16..31 — matches `pq4_block32`).
/// `partial_sums`: `n_blocks × 32` uint32, caller-allocated.
///
/// The 32-bit (not 16-bit) mask width lets a full block use 0xFFFFFFFF; the
/// tail block sets only the real-vector bits.
inline void pq4_scan_many(const uint8_t* blocks, uint32_t n_blocks,
                          const uint8_t* lut4, uint32_t m,
                          const uint32_t* valid_masks,
                          uint32_t* partial_sums) {
    for (uint32_t b = 0; b < n_blocks; b++) {
        const uint8_t* blk = blocks + (size_t)b * m * 16;
        uint32_t* out = partial_sums + (size_t)b * 32;
        pq4_block32(blk, lut4, m, out);
        // Mask out padding lanes in the tail block. 0xFFFFFFFF is larger than
        // any real distance (max real = m × 15 ≤ 3840), so masked lanes never
        // win argmin. Full blocks pass valid_mask = 0xFFFFFFFF (no-op).
        const uint32_t mask = valid_masks[b];
        for (uint32_t j = 0; j < 32; j++) {
            if (!((mask >> j) & 1u)) {
                out[j] = 0xFFFFFFFFu;
            }
        }
    }
}

}  // namespace simd
}  // namespace sextant
