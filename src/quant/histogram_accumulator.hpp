#pragma once

/// @file histogram_accumulator.hpp
/// Reversible per-dimension histograms of ORIGINAL values, and the drift
/// test computed on them (quantization-base D.7).
///
/// `HistogramAccumulator`: per-dim uniform bins over fixed edges, SIGNED
/// (int64) counts, so a batch can be added at ingest and subtracted again
/// when its rows are deleted/compacted away. `to_marginal()` feeds the
/// existing histogram fits of the scalar quantizers
/// (`train_from_histogram` / `train_shape_from_histogram`). The grid fit
/// needs only these marginals (0c-D: recon −1 %, recall within 0.03 pp at
/// 64 bins), so nothing has to be fitted on reconstructions.
///
/// `drift_score`: QuantTree-style change detection on an equal-probability
/// binning of every dimension, with the threshold calibrated on the
/// reference itself (two same-size histograms of ONE distribution).

#include "sextant/types.hpp"
#include "quant/scalar_lloydmax_quantizer.hpp"  // MarginalHistogram, ScalarLloydMaxQuantizer

#include <cstdint>
#include <string>
#include <vector>

namespace sextant {

class HistogramAccumulator {
public:
    /// `dim` dims × `bins` uniform bins; edges must be set (set_edges /
    /// copy_edges_of) before values are added.
    HistogramAccumulator(uint32_t dim, uint32_t bins);
    /// Copy of an existing marginal histogram (same edges and counts).
    explicit HistogramAccumulator(const MarginalHistogram& h);
    /// Edges from the exact [min, max] of `n` row-major vectors.
    static HistogramAccumulator fitted(const float* rows, uint64_t n, uint32_t dim,
                                       uint32_t bins, uint32_t threads = 1);

    uint32_t dim() const { return dim_; }
    uint32_t bins() const { return bins_; }
    bool has_edges() const { return !edges_.empty(); }
    const float* edges() const { return edges_.data(); }   // dim × {lo, hi}
    const int64_t* counts() const { return counts_.data(); }  // dim × bins
    int64_t count(uint32_t d, uint32_t b) const {
        return counts_[static_cast<size_t>(d) * bins_ + b];
    }
    /// Σ counts = rows added − rows subtracted.
    int64_t total() const { return total_; }

    /// Per-dim {lo, hi}; values outside clamp into the first/last bin.
    void set_edges(const float* edges_dim_lo_hi);
    /// Take the binning (edges and bin count) of another accumulator.
    void copy_edges_of(const HistogramAccumulator& o);
    uint32_t bin_of(uint32_t d, float x) const;

    void add(const float* x);
    void subtract(const float* x);
    void add_block(const float* rows, uint64_t n, uint32_t threads = 1);
    void subtract_block(const float* rows, uint64_t n, uint32_t threads = 1);
    void merge(const HistogramAccumulator& other);

    /// View for the histogram fitters. Throws when a bin is negative
    /// (more rows subtracted than added).
    MarginalHistogram to_marginal() const;

    /// SQGH v1 (the `--hist-out` format): dim × {lo, hi} f32, dim × bins u64.
    void save(const std::string& path) const;
    static HistogramAccumulator load(const std::string& path);

private:
    uint32_t dim_, bins_;
    int64_t total_ = 0;
    std::vector<float> edges_;     // dim × 2
    std::vector<double> lo_, inv_w_;
    std::vector<int64_t> counts_;  // dim × bins
    mutable std::vector<uint64_t> u64_;  // to_marginal() buffer

    void one(const float* x, int64_t sign);
    void block(const float* rows, uint64_t n, uint32_t threads, int64_t sign);
};

/// Result of `drift_score`.
struct DriftResult {
    double chi2 = 0.0;       ///< Σ over dims of Σ_b (o_b − e_b)²/e_b
    double null_mean = 0.0;  ///< mean of the calibrated null
    double null_sd = 0.0;    ///< sd of the calibrated null
    double n_reference = 0;  ///< values per dim in `reference` (0 when untested)
    double threshold = 0.0;  ///< largest null draw (α ≈ 1/(null_rounds+1))
    uint64_t n_recent = 0;   ///< values per dim in `recent` (0 when untested)
    double z = 0.0;          ///< (chi2 − null_mean) / null_sd
    bool fired = false;      ///< chi2 > threshold
    uint32_t bins = 0;       ///< equal-probability bins per dim
    uint32_t dims_tested = 0;  ///< dims with a non-degenerate reference
    uint64_t df = 0;         ///< dims_tested × (bins − 1)
};

/// QuantTree-style change detection on per-dimension marginals.
///
/// `reference` defines, per dim, `bins` equal-probability bins (quantile
/// edges, interpolated inside its uniform bins). `recent` is binned onto them
/// (its uniform bins are intersected with the quantile bins; mass outside the
/// reference range lands in the edge bins). Statistic: χ² of `recent` against
/// equal probability, summed over dims. Against edges ESTIMATED from a sample
/// the null mean is not df but about (1 + m/n_ref)·df, so the threshold is
/// calibrated, not looked up: `null_rounds` times, two samples of the
/// reference's piecewise-uniform model are drawn — n_ref rows and m rows,
/// the real sizes — the first defines the bins and the second is tested:
/// the whole procedure on one distribution.
/// Threshold = the largest draw (false-alarm rate about 1/(null_rounds+1)). Dims whose reference has
/// zero range or no values are skipped. Throws on dim mismatch.
/// Expected squared error per VALUE of encoding a corpus whose per-dim
/// marginals are `h` with grid `g` (nearest-level assignment, saturation at
/// the edge levels), under the histogram's piecewise-uniform model. Both
/// inputs are ingest-time statistics, so this is the grid cost of a drift
/// WITHOUT encoding anything: `expected_distortion(G_cur, H_X)` versus
/// `expected_distortion(G_X, H_X)` is the error a refit would remove. Throws
/// on dim mismatch.
double expected_distortion(const ScalarLloydMaxQuantizer& g, const MarginalHistogram& h);

DriftResult drift_score(const MarginalHistogram& reference,
                        const MarginalHistogram& recent,
                        uint32_t bins = 64, uint32_t null_rounds = 64,
                        uint64_t seed = 42);

}  // namespace sextant
