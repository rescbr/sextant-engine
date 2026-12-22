// Split from the former src/simd_kernels (one implementation per arch).
#pragma once
/// @file scalar/pq4_scan.ref.hpp
/// pq4_scan: portable scalar reference implementations (fallback and test oracle).
/// Included by simd/pq4_scan.hpp — do not include directly.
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
