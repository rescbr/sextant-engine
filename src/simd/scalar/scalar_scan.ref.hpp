// Split from the former src/tree/coders/coder_util.hpp (one implementation per arch).
#pragma once
/// @file scalar/scalar_scan.ref.hpp
/// scalar_scan: portable scalar reference kernels (fallback and test oracle).
/// Included by simd/scalar_scan.hpp — do not include directly.
#include "simd/features.hpp"
#include "tree/coders/scalar_scan_ctx.hpp"

namespace sextant::tree::coders {

// ---------------------------------------------------------------------------
// Arch-dispatched dot kernels for the scalar scan family.
//
// Each computes dots[4] for one batch of up to 4 code rows (cp[4]; a zero
// pad row is supplied for v >= nv — pad dots are computed but never pushed).
// A `_ref` scalar twin is always compiled so tests can cross-validate the
// SIMD path against it in the same binary.
//
// i8 kernel semantics (mirrors the NEON DOTPROD path): dots[v] =
// (S + w_lo * S_lo) * i8_inv where S = sum_d a8[d]*nib_d and
// S_lo = sum_d a8_lo[d]*nib_d are exact integer sums, w_lo = 1/127 in dual
// mode. AVX-512 VNNI is unsigned-only; the signed a8 x unsigned-nibble dot
// uses sum(a*c) = dpbusd(a^0x80, c) - 128*dpbusd(ones, c)  (a^0x80 == a+128
// mod 256, so the bias term removes exactly).
//
// NEON (SEXTANT_HAS_NEON_DOTSCAN): unshaped nibbles are positive s8 lanes
// so plain SDOT is already the exact product; shaped uses USDOT under
// FEAT_I8MM or the exact two-SDOT bias split otherwise (see neon_gdot_s32).
// All accumulation is integer, and the zero-masked tail folds into the same
// i32 accumulators, so every NEON path is bit-identical to the _ref twin
// for ANY dim (integer sums are associative; float() runs once on the exact
// total).
//
// arith kernel semantics: dots[v] = sum_d a_uni[d] * f[nib_d] where f is
// the 16-byte shared-shape table (u8) or the identity (nib as float).
// a_uni is zero-padded to the 16-dim kernel width by scan_setup.
// ---------------------------------------------------------------------------

inline void scalar_i8_dots4_ref(const ScalarScanCtx& c,
                                const uint8_t* const* cp, float dots[4]) {
    const uint32_t dim = c.dim;
    const int8_t* a8 = c.a8;
    const int8_t* a8_lo = c.i8_mode >= 2 ? c.a8_lo : nullptr;
    for (uint32_t v = 0; v < 4; ++v) {
        int64_t acc = 0, acc_lo = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const uint8_t byte = cp[v][d / 2];
            const uint32_t nib = (d % 2 == 0) ? (byte & 0xF) : (byte >> 4);
            const int64_t g = c.slm_shaped ? c.shape_u8[nib]
                                           : static_cast<int64_t>(nib);
            acc += static_cast<int64_t>(a8[d]) * g;
            if (a8_lo) acc_lo += static_cast<int64_t>(a8_lo[d]) * g;
        }
        dots[v] = (static_cast<float>(acc)
                   + (a8_lo ? static_cast<float>(acc_lo) / 127.0f : 0.0f))
                  * c.i8_inv;
    }
}

inline void scalar_arith_dots4_ref(const ScalarScanCtx& c,
                                   const uint8_t* const* cp, float dots[4]) {
    const uint32_t dim = c.dim;
    const float* a_uni = c.a_uni;
    const float* ftbl = c.shape_f32;
    for (uint32_t v = 0; v < 4; ++v) {
        float acc = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const uint8_t byte = cp[v][d / 2];
            const uint32_t nib = (d % 2 == 0) ? (byte & 0xF) : (byte >> 4);
            acc += a_uni[d] * (c.slm_shaped ? ftbl[nib] : float(nib));
        }
        dots[v] = acc;
    }
}

}  // namespace sextant::tree::coders
