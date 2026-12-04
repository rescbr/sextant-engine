#include "quant/histogram_accumulator.hpp"

#include "sextant/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <thread>

namespace sextant {

namespace {
constexpr uint32_t kHistMagic = 0x47485353;  // "SQHG"
constexpr uint32_t kHistVersion = 1;
}  // namespace

HistogramAccumulator::HistogramAccumulator(uint32_t dim, uint32_t bins)
    : dim_(dim), bins_(bins) {
    if (dim_ == 0 || bins_ < 2) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator: need dim >= 1 and bins >= 2");
    }
    counts_.assign(size_t(dim_) * bins_, 0);
}

HistogramAccumulator::HistogramAccumulator(const MarginalHistogram& h)
    : HistogramAccumulator(h.dim, h.bins) {
    if (!h.edges || !h.counts) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator: marginal histogram has no data");
    }
    edges_.assign(h.edges, h.edges + size_t(dim_) * 2);
    lo_.resize(dim_);
    inv_w_.resize(dim_);
    // Rows = the count of any one dim (every row lands in one bin per dim).
    for (uint32_t b = 0; b < bins_; ++b) total_ += static_cast<int64_t>(h.counts[b]);
    for (uint32_t d = 0; d < dim_; ++d) {
        lo_[d] = h.edges[2 * d];
        const double w = (double(h.edges[2 * d + 1]) - lo_[d]) / bins_;
        inv_w_[d] = w > 0 ? 1.0 / w : 0.0;
    }
    for (size_t i = 0; i < counts_.size(); ++i)
        counts_[i] = static_cast<int64_t>(h.counts[i]);
}

HistogramAccumulator HistogramAccumulator::fitted(const float* rows, uint64_t n,
                                                  uint32_t dim, uint32_t bins,
                                                  uint32_t threads) {
    HistogramAccumulator h(dim, bins);
    if (n == 0) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::fitted: need n >= 1");
    }
    std::vector<float> edges(size_t(dim) * 2);
    for (uint32_t d = 0; d < dim; ++d) {
        edges[2 * d] = rows[d];
        edges[2 * d + 1] = rows[d];
    }
    for (uint64_t i = 1; i < n; ++i)
        for (uint32_t d = 0; d < dim; ++d) {
            const float x = rows[i * dim + d];
            edges[2 * d] = std::min(edges[2 * d], x);
            edges[2 * d + 1] = std::max(edges[2 * d + 1], x);
        }
    h.set_edges(edges.data());
    h.add_block(rows, n, threads);
    return h;
}

void HistogramAccumulator::set_edges(const float* e) {
    edges_.assign(e, e + size_t(dim_) * 2);
    lo_.resize(dim_);
    inv_w_.resize(dim_);
    for (uint32_t d = 0; d < dim_; ++d) {
        lo_[d] = edges_[2 * d];
        const double w = (double(edges_[2 * d + 1]) - lo_[d]) / bins_;
        inv_w_[d] = w > 0 ? 1.0 / w : 0.0;
    }
}

void HistogramAccumulator::copy_edges_of(const HistogramAccumulator& o) {
    if (o.dim_ != dim_ || o.bins_ != bins_) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::copy_edges_of: dim/bins mismatch");
    }
    edges_ = o.edges_;
    lo_ = o.lo_;
    inv_w_ = o.inv_w_;
}

uint32_t HistogramAccumulator::bin_of(uint32_t d, float x) const {
    const double b = (double(x) - lo_[d]) * inv_w_[d];
    return b <= 0.0 ? 0u
         : b >= double(bins_ - 1) ? bins_ - 1
                                  : static_cast<uint32_t>(b);
}

void HistogramAccumulator::one(const float* x, int64_t sign) {
    for (uint32_t d = 0; d < dim_; ++d)
        counts_[size_t(d) * bins_ + bin_of(d, x[d])] += sign;
    total_ += sign;
}

void HistogramAccumulator::add(const float* x) {
    if (!has_edges()) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::add: edges not set");
    }
    one(x, 1);
}

void HistogramAccumulator::subtract(const float* x) {
    if (!has_edges()) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::subtract: edges not set");
    }
    one(x, -1);
}

void HistogramAccumulator::block(const float* rows, uint64_t n, uint32_t threads,
                                 int64_t sign) {
    if (!has_edges()) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator: edges not set (set_edges first)");
    }
    if (threads <= 1 || n < 2) {
        for (uint64_t i = 0; i < n; ++i) one(rows + size_t(i) * dim_, sign);
        return;
    }
    const uint32_t nt = static_cast<uint32_t>(std::min<uint64_t>(threads, n));
    std::vector<HistogramAccumulator> parts;
    parts.reserve(nt);
    for (uint32_t t = 0; t < nt; ++t) {
        parts.emplace_back(dim_, bins_);
        parts.back().copy_edges_of(*this);
    }
    std::vector<std::thread> ts;
    const uint64_t per = (n + nt - 1) / nt;
    for (uint32_t t = 0; t < nt; ++t) {
        const uint64_t a = t * per, b = std::min(n, a + per);
        if (a >= b) break;
        ts.emplace_back([&, a, b, t] {
            for (uint64_t i = a; i < b; ++i)
                parts[t].one(rows + size_t(i) * dim_, sign);
        });
    }
    for (auto& th : ts) th.join();
    for (const auto& p : parts) merge(p);
}

void HistogramAccumulator::add_block(const float* rows, uint64_t n, uint32_t threads) {
    block(rows, n, threads, 1);
}

void HistogramAccumulator::subtract_block(const float* rows, uint64_t n,
                                          uint32_t threads) {
    block(rows, n, threads, -1);
}

void HistogramAccumulator::merge(const HistogramAccumulator& other) {
    if (other.dim_ != dim_ || other.bins_ != bins_ || !other.has_edges() ||
        !std::equal(edges_.begin(), edges_.end(), other.edges_.begin())) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::merge: dim, bins or edges differ");
    }
    for (size_t i = 0; i < counts_.size(); ++i) counts_[i] += other.counts_[i];
    total_ += other.total_;
}

MarginalHistogram HistogramAccumulator::to_marginal() const {
    if (!has_edges()) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::to_marginal: edges not set");
    }
    u64_.resize(counts_.size());
    for (size_t i = 0; i < counts_.size(); ++i) {
        if (counts_[i] < 0) {
            throw Error(ErrorCode::InvalidParam,
                        "HistogramAccumulator::to_marginal: negative bin (more "
                        "rows subtracted than added)");
        }
        u64_[i] = static_cast<uint64_t>(counts_[i]);
    }
    return MarginalHistogram{dim_, bins_, edges_.data(), u64_.data()};
}

void HistogramAccumulator::save(const std::string& path) const {
    if (!has_edges()) {
        throw Error(ErrorCode::InvalidParam,
                    "HistogramAccumulator::save: edges not set");
    }
    to_marginal();  // fills the u64 view buffer written below (also rejects negatives)
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw Error(ErrorCode::IoError, "cannot create histogram " + path);
    uint64_t values = 0;
    for (size_t i = 0; i < u64_.size(); ++i) values += u64_[i];
    f.write(reinterpret_cast<const char*>(&kHistMagic), 4);
    f.write(reinterpret_cast<const char*>(&kHistVersion), 4);
    f.write(reinterpret_cast<const char*>(&dim_), 4);
    f.write(reinterpret_cast<const char*>(&bins_), 4);
    f.write(reinterpret_cast<const char*>(&values), 8);
    f.write(reinterpret_cast<const char*>(edges_.data()),
            std::streamsize(edges_.size()) * 4);
    f.write(reinterpret_cast<const char*>(u64_.data()),
            std::streamsize(u64_.size()) * 8);
    f.flush();
    if (!f) throw Error(ErrorCode::IoError, "short write on histogram " + path);
}

HistogramAccumulator HistogramAccumulator::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw Error(ErrorCode::IoError, "cannot open histogram " + path);
    uint32_t magic = 0, version = 0, dim = 0, bins = 0;
    uint64_t values = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&dim), 4);
    f.read(reinterpret_cast<char*>(&bins), 4);
    f.read(reinterpret_cast<char*>(&values), 8);
    if (!f || magic != kHistMagic || version != kHistVersion || dim == 0 || bins < 2) {
        throw Error(ErrorCode::CorruptIndex,
                    "not an SQHG v1 marginal histogram: " + path);
    }
    std::vector<float> edges(size_t(dim) * 2);
    std::vector<uint64_t> counts(size_t(dim) * bins);
    f.read(reinterpret_cast<char*>(edges.data()),
           std::streamsize(edges.size()) * 4);
    f.read(reinterpret_cast<char*>(counts.data()),
           std::streamsize(counts.size()) * 8);
    if (!f) throw Error(ErrorCode::CorruptIndex, "truncated histogram " + path);
    const MarginalHistogram h{dim, bins, edges.data(), counts.data()};
    return HistogramAccumulator(h);
}

// ---------------------------------------------------------------------------
// Grid cost on a histogram
// ---------------------------------------------------------------------------
double expected_distortion(const ScalarLloydMaxQuantizer& g, const MarginalHistogram& h) {
    if (g.dim() != h.dim) {
        throw Error(ErrorCode::InvalidParam,
                    "expected_distortion: grid and histogram have different dims");
    }
    const uint32_t K = g.K();
    double total = 0.0;
    uint64_t n = 0;
    for (uint32_t d = 0; d < h.dim; ++d) {
        const double lo = h.edges[2 * d];
        const double w = (double(h.edges[2 * d + 1]) - lo) / h.bins;
        const float* lv = g.levels() + size_t(d) * K;
        const float* bd = g.bounds() + size_t(d) * (K - 1);
        for (uint32_t b = 0; b < h.bins; ++b) {
            const uint64_t c = h.counts[size_t(d) * h.bins + b];
            if (!c) continue;
            n += c;
            if (!(w > 0)) {  // all mass at one point
                const double e = lo - lv[std::upper_bound(bd, bd + (K - 1), float(lo)) - bd];
                total += double(c) * e * e;
                continue;
            }
            const double a = lo + b * w, e = a + w;
            double pos = a;
            uint32_t idx = uint32_t(std::upper_bound(bd, bd + (K - 1), float(pos)) - bd);
            while (pos < e) {
                const double next = idx < K - 1 ? std::min(e, double(bd[idx])) : e;
                const double l = lv[idx];
                // ∫ (x − l)² dx over [pos, next), times the bin's density c/w
                total += double(c) / w *
                         (std::pow(next - l, 3.0) - std::pow(pos - l, 3.0)) / 3.0;
                pos = next;
                if (idx < K - 1 && next >= double(bd[idx])) ++idx;
            }
        }
    }
    return n ? total / double(n) : 0.0;
}

// ---------------------------------------------------------------------------
// Drift test
// ---------------------------------------------------------------------------
namespace {

struct UniformBins {
    const uint64_t* counts;
    uint32_t nb;
    double lo, w;  // bin k = [lo + k·w, lo + (k+1)·w)
};

/// Quantile edges at i/bins of a histogram (interpolated inside its uniform
/// bins). qe[0] = −inf, qe[bins] = +inf. Requires Σ counts > 0 and w > 0.
std::vector<double> quantile_edges(const UniformBins& h, uint32_t bins) {
    uint64_t n = 0;
    for (uint32_t b = 0; b < h.nb; ++b) n += h.counts[b];
    std::vector<double> qe(bins + 1);
    qe[0] = -std::numeric_limits<double>::infinity();
    qe[bins] = std::numeric_limits<double>::infinity();
    uint64_t cum = 0;  // mass below bin j
    uint32_t j = 0;
    for (uint32_t i = 1; i < bins; ++i) {
        const double t = double(n) * i / bins;
        while (j < h.nb && double(cum + h.counts[j]) <= t) { cum += h.counts[j]; ++j; }
        if (j >= h.nb) { qe[i] = h.lo + double(h.nb) * h.w; continue; }
        const double frac = (t - double(cum)) / double(h.counts[j]);  // counts[j] > 0 here
        qe[i] = h.lo + (j + std::clamp(frac, 0.0, 1.0)) * h.w;
    }
    return qe;
}

/// Mass of a uniform-binned histogram inside each [qe[i], qe[i+1]).
std::vector<double> map_to_edges(const UniformBins& h, const std::vector<double>& qe) {
    const uint32_t bins = uint32_t(qe.size()) - 1;
    std::vector<double> o(bins, 0.0);
    uint32_t i = 0;
    for (uint32_t k = 0; k < h.nb; ++k) {
        if (!h.counts[k]) continue;
        const double a = h.lo + k * h.w, b = a + h.w;
        while (i + 1 < bins && qe[i + 1] <= a) ++i;
        double pos = a;
        uint32_t ii = i;
        while (ii + 1 < bins && qe[ii + 1] < b) {
            o[ii] += double(h.counts[k]) * (qe[ii + 1] - pos) / h.w;
            pos = qe[ii + 1];
            ++ii;
        }
        o[ii] += double(h.counts[k]) * (b - pos) / h.w;
    }
    return o;
}

/// χ² of `tested` against equal probability on the bins of `qe`.
double chi2_on(const std::vector<double>& o) {
    double m = 0.0;
    for (double v : o) m += v;
    if (m <= 0) return 0.0;
    const double e = m / double(o.size());
    double s = 0.0;
    for (double v : o) { const double d = v - e; s += d * d / e; }
    return s;
}

/// m multinomial draws over `nb` bins with probabilities p_b.
std::vector<uint64_t> multinomial(uint32_t nb, uint64_t m, const std::vector<double>& p,
                                  std::mt19937_64& rng) {
    std::vector<uint64_t> h(nb, 0);
    double left_p = 1.0;
    uint64_t left = m;
    for (uint32_t i = 0; i < nb && left > 0; ++i) {
        if (i == nb - 1 || left_p <= 0) { h[i] = left; break; }
        const double q = std::clamp(p[i] / left_p, 0.0, 1.0);
        std::binomial_distribution<uint64_t> bd(left, q);
        h[i] = bd(rng);
        left -= h[i];
        left_p -= p[i];
    }
    return h;
}

}  // namespace

DriftResult drift_score(const MarginalHistogram& reference,
                        const MarginalHistogram& recent,
                        uint32_t bins, uint32_t null_rounds, uint64_t seed) {
    if (reference.dim != recent.dim) {
        throw Error(ErrorCode::InvalidParam,
                    "drift_score: reference and recent have different dims");
    }
    if (bins < 2 || null_rounds < 1) {
        throw Error(ErrorCode::InvalidParam,
                    "drift_score: need bins >= 2 and null_rounds >= 1");
    }
    const uint32_t dim = reference.dim;
    const uint32_t nt = std::max(1u, std::min<uint32_t>(
                               std::thread::hardware_concurrency(), dim));
    std::vector<double> chi2_part(nt, 0.0);
    std::vector<double> null_part(size_t(nt) * null_rounds, 0.0);
    std::vector<uint32_t> dims_part(nt, 0);
    std::vector<uint64_t> m_part(nt, 0), nref_part(nt, 0);
    const auto work = [&](uint32_t t) {
        for (uint32_t d = t; d < dim; d += nt) {
            const UniformBins ref{reference.counts + size_t(d) * reference.bins,
                                  reference.bins, reference.edges[2 * d],
                                  (double(reference.edges[2 * d + 1]) -
                                   double(reference.edges[2 * d])) / reference.bins};
            uint64_t nref = 0;
            for (uint32_t b = 0; b < ref.nb; ++b) nref += ref.counts[b];
            if (nref == 0 || !(ref.w > 0)) continue;  // constant/empty dim
            nref_part[t] = std::max(nref_part[t], nref);
            const UniformBins rec{recent.counts + size_t(d) * recent.bins, recent.bins,
                                  recent.edges[2 * d],
                                  (double(recent.edges[2 * d + 1]) -
                                   double(recent.edges[2 * d])) / recent.bins};
            uint64_t m = 0;
            for (uint32_t b = 0; b < rec.nb; ++b) m += rec.counts[b];
            if (m == 0) continue;
            ++dims_part[t];
            m_part[t] = std::max(m_part[t], m);
            const std::vector<double> o = map_to_edges(rec, quantile_edges(ref, bins));
            chi2_part[t] += chi2_on(o);

            // Null (QuantTree): the SAME procedure on two samples of ONE
            // distribution — the reference's piecewise-uniform model — of the
            // real sizes: the first (n_ref rows) defines the bins, the second
            // (m rows) is tested. The calibration therefore includes the
            // edge-estimation noise (null mean ≈ (1 + m/n_ref)·df up to the
            // coarse-bin reduction). Deterministic per (dim, round).
            std::vector<double> p(ref.nb);
            for (uint32_t b = 0; b < ref.nb; ++b) p[b] = double(ref.counts[b]) / double(nref);
            const double w = ref.w;
            for (uint32_t r = 0; r < null_rounds; ++r) {
                std::mt19937_64 rng(seed * 1000003ull + uint64_t(d) * 131ull + r);
                const auto ha = multinomial(ref.nb, nref, p, rng);
                const auto hb = multinomial(ref.nb, m, p, rng);
                const UniformBins ua{ha.data(), ref.nb, ref.lo, w};
                const UniformBins ub{hb.data(), ref.nb, ref.lo, w};
                null_part[size_t(t) * null_rounds + r] +=
                    chi2_on(map_to_edges(ub, quantile_edges(ua, bins)));
            }
        }
    };
    std::vector<std::thread> ts;
    for (uint32_t t = 1; t < nt; ++t) ts.emplace_back(work, t);
    work(0);
    for (auto& th : ts) th.join();

    DriftResult res;
    res.bins = bins;
    for (uint32_t t = 0; t < nt; ++t) {
        res.chi2 += chi2_part[t];
        res.dims_tested += dims_part[t];
        res.n_recent = std::max<uint64_t>(res.n_recent, m_part[t]);
        res.n_reference = std::max<uint64_t>(res.n_reference, nref_part[t]);
    }
    res.df = uint64_t(res.dims_tested) * (bins - 1);
    std::vector<double> nulls(null_rounds, 0.0);
    for (uint32_t r = 0; r < null_rounds; ++r)
        for (uint32_t t = 0; t < nt; ++t) nulls[r] += null_part[size_t(t) * null_rounds + r];
    double s1 = 0.0, s2 = 0.0;
    res.threshold = 0.0;
    for (double v : nulls) {
        s1 += v;
        s2 += v * v;
        res.threshold = std::max(res.threshold, v);
    }
    const double nr = double(null_rounds);
    res.null_mean = s1 / nr;
    res.null_sd = std::sqrt(std::max(0.0, s2 / nr - res.null_mean * res.null_mean));
    res.z = res.null_sd > 0 ? (res.chi2 - res.null_mean) / res.null_sd : 0.0;
    res.fired = res.chi2 > res.threshold;
    return res;
}

}  // namespace sextant
