#pragma once

/// @file moment_accumulator.hpp
/// `(n, Σx, Σxxᵀ)` of ORIGINAL vectors for one index (fp64).
///
/// The reversible statistics behind a PCA refit (quantization-base D.7,
/// carried-state model §B.3): covariance = Σxxᵀ/n − μμᵀ feeds
/// `compute_pca_rotation_from_moments`, so the routing basis is never fitted
/// on reconstructions. Per INDEX only — a per-leaf accumulator is
/// dim²·8 B ≈ 4.7 MB at d = 768, which does not scale with the leaf count.
/// The matrix is stored as the packed upper triangle (2.4 MB at d = 768);
/// `covariance()` expands it. fp64 accumulation: add/subtract are inverse
/// operations up to rounding, and merges are order-independent up to
/// rounding.

#include <sextant/types.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace sextant {

class MomentAccumulator {
public:
    explicit MomentAccumulator(Dim dim);

    Dim dim() const { return dim_; }
    uint64_t n() const { return n_; }
    bool empty() const { return n_ == 0; }

    /// One vector. `x` has `dim()` floats.
    void add(const float* x);
    /// Remove one vector (exact inverse of `add` up to fp64 rounding).
    void subtract(const float* x);

    /// `n` row-major vectors, `threads` thread-local accumulators merged at
    /// the end (deterministic merge order; thread-local fp64 partials).
    void add_block(const float* rows, uint64_t n, uint32_t threads = 1);

    /// Fold another accumulator of the same dimension into this one.
    void merge(const MomentAccumulator& other);

    const double* sum_x() const { return sx_.data(); }  // dim
    /// Σxxᵀ expanded to a full symmetric dim × dim matrix.
    void sum_xx(std::vector<double>& out) const;
    /// Σxxᵀ/n − μμᵀ (full symmetric dim × dim). Empty when `empty()`.
    std::vector<double> covariance() const;
    std::vector<double> mean() const;

    /// SQMM v1 file: dim, n, Σx, packed Σxxᵀ (fp64).
    void save(const std::string& path) const;
    static MomentAccumulator load(const std::string& path);

private:
    Dim dim_;
    uint64_t n_ = 0;
    std::vector<double> sx_;    // dim
    std::vector<double> sxx_;   // packed upper triangle, row a from a: dim - a entries

    void add_one(const float* x, double sign);
};

}  // namespace sextant
