#pragma once

/// @file local_scalar_bind.hpp
/// Per-(query,leaf) prep kernel for the local_scalar family, factored out
/// of LocalScalarCoder::bind_leaf so the SIMD paths live in their own TU.

#include <cstdint>

namespace sextant::tree {

/// One vectorized pass over the padded (zero-tail, 16-dim width) buffers:
/// a_uni = q·step, the fused quadratic rerank tables (rr_a / rr_b / rr_c —
/// dist = rr_a + Σ rr_b[d]·g + rr_c[d]·g², g = raw nibble), c0 = Σ q·lo,
/// max|a_uni| and the branchless int8 a8/a8_lo quantization. Elementwise
/// steps are bit-identical to the scalar fallback; only the rr_a / c0
/// reduction order differs.
struct LscBindIO {
    uint32_t dim;
    uint32_t padded;
    int i8_mode;
    const float* q;      // padded query (zero tail)
    const float* lo_f;   // padded fp32 ruler lo (zero tail)
    const float* st_f;   // padded fp32 ruler steps (zero tail)
    float* a_uni;        // padded out
    float* rr_b;         // padded out
    float* rr_c;         // padded out
    int8_t* a8;          // padded out
    int8_t* a8_lo;       // padded out (i8_mode >= 2 only)
    float rr_a;          // out
    float c0;            // out
    float i8_inv;        // out
};

void lsc_bind_leaf_compute(LscBindIO& io);

}  // namespace sextant::tree
