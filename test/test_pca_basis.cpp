// test_pca_basis.cpp — the exact routing PCA basis (quantization-base.md
// §C.0 / exact-pca-handoff.md).
//
// The default build mode is an exact top-32 PCA from moments of the whole
// build input (`MomentAccumulator` + `compute_pca_rotation_from_moments`,
// exact Jacobi), replacing the randomized sketch of the 20k sample. These
// tests pin the math on a synthetic corpus with a KNOWN spectrum:
//
//   1. principal angle of returned basis row i to true eigenvector i
//      < 0.5 deg for the top 32; eigenvalues match within 2 %;
//   2. Rayleigh quotients of the returned rows match the eigenvalues
//      within 1 % (returned directions really are covariance directions);
//   3. thread-count determinism of the moment accumulation (1 vs 8 threads
//      give the same basis; a fixed thread count is bit-identical);
//   4. end-to-end: a default `build_streaming_pca` stores THIS basis
//      (checked against the opened tree's PCA projection) and the captured
//      variance share is pinned to the analytic top-32 share within 1 %.

#include <gtest/gtest.h>

#include "tree/ivf_tree_index.hpp"
#include "fbin_source.hpp"
#include "quant/moment_accumulator.hpp"
#include "quant/pq_quantizer.hpp"
#include "sextant/config.hpp"
#include "sextant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace sextant {
namespace {

// ---------------------------------------------------------------------------
// Synthetic corpus with a known spectrum.
//
// X = Z · diag(sqrt(w)) · Qᵀ, Z standard normal (n × d), Q a fixed random
// orthogonal matrix. The population covariance is Q·diag(w)·Qᵀ, so the true
// eigenvectors are the COLUMNS of Q with eigenvalues w. With a geometric
// spectrum r = 3 the sample-fluctuation angle of eigenvector i is about
// sqrt(w_{i+1} / (n·(w_i − w_{i+1}))) = sqrt(r/(r-1)/n) rad ≈ 0.11 deg at n=600k,
// comfortably inside the 0.5 deg gate.
// ---------------------------------------------------------------------------
constexpr uint32_t kDim = 40;
constexpr uint32_t kTop = 32;
constexpr uint64_t kN = 600'000;
constexpr double kRatio = 1.9;  // w_i / w_{i+1}

std::vector<double> true_eigvals() {
    std::vector<double> w(kDim);
    for (uint32_t i = 0; i < kDim; ++i)
        w[i] = std::pow(kRatio, static_cast<double>(kDim - 1 - i));
    return w;
}

// Fixed random orthogonal Q (independent columns = rows of Qᵀ), via
// Gram-Schmidt on a seeded Gaussian matrix. Deterministic across platforms
// with the same libstdc++; the tests only need Q to be orthogonal, and
// orthogonality is re-checked at runtime.
std::vector<double> true_rotation_T() {
    std::mt19937_64 rng(1234);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<double> q(size_t(kDim) * kDim);
    for (auto& v : q) v = g(rng);
    // Modified Gram-Schmidt on the ROWS of q; row i is the i-th true
    // eigenvector (we generate the eigenvector matrix already transposed).
    for (uint32_t i = 0; i < kDim; ++i) {
        double* qi = &q[size_t(i) * kDim];
        for (uint32_t j = 0; j < i; ++j) {
            const double* qj = &q[size_t(j) * kDim];
            double dot = 0.0;
            for (uint32_t d = 0; d < kDim; ++d) dot += qi[d] * qj[d];
            for (uint32_t d = 0; d < kDim; ++d) qi[d] -= dot * qj[d];
        }
        double n2 = 0.0;
        for (uint32_t d = 0; d < kDim; ++d) n2 += qi[d] * qi[d];
        const double inv = 1.0 / std::sqrt(n2);
        for (uint32_t d = 0; d < kDim; ++d) qi[d] *= inv;
    }
    return q;
}

// Angle (degrees) between two dim-vectors; 90 if either is degenerate.
double principal_angle_deg(const float* a, const float* b, uint32_t dim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        dot += double(a[d]) * double(b[d]);
        na += double(a[d]) * double(a[d]);
        nb += double(b[d]) * double(b[d]);
    }
    if (na <= 0.0 || nb <= 0.0) return 90.0;
    const double c = std::fabs(dot) / std::sqrt(na * nb);
    return std::acos(std::clamp(c, -1.0, 1.0)) * 180.0 / M_PI;
}

double principal_angle_deg(const float* a, const double* b, uint32_t dim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        dot += double(a[d]) * b[d];
        na += double(a[d]) * double(a[d]);
        nb += b[d] * b[d];
    }
    if (na <= 0.0 || nb <= 0.0) return 90.0;
    const double c = std::fabs(dot) / std::sqrt(na * nb);
    return std::acos(std::clamp(c, -1.0, 1.0)) * 180.0 / M_PI;
}

struct SpectrumFixture {
    uint64_t n = kN;
    uint32_t dim = kDim;
    std::vector<float> data;  // n × dim fp32
    std::vector<double> rot;  // dim × dim, row i = true eigenvector i
    std::vector<double> w;    // true eigenvalues, descending

    static SpectrumFixture make(uint64_t n = kN) {
        SpectrumFixture f;
        f.n = n;
        f.w = true_eigvals();
        f.rot = true_rotation_T();
        std::mt19937_64 rng(4321);
        std::normal_distribution<double> g(0.0, 1.0);
        f.data.assign(size_t(f.n) * kDim, 0.0f);
        std::vector<double> z(kDim);
        for (uint64_t i = 0; i < f.n; ++i) {
            for (uint32_t d = 0; d < kDim; ++d)
                z[d] = g(rng) * std::sqrt(f.w[d]);
            float* x = &f.data[size_t(i) * kDim];
            // x = Qᵀ · (sqrt(w) ∘ z): x_c = Σ_d rot[d][c]·z[d]
            for (uint32_t c = 0; c < kDim; ++c) {
                double acc = 0.0;
                for (uint32_t d = 0; d < kDim; ++d)
                    acc += f.rot[size_t(d) * kDim + c] * z[d];
                x[c] = static_cast<float>(acc);
            }
        }
        return f;
    }
};

}  // namespace

namespace {

// Exact PCA of a fixture via an independently accumulated (serial, plain
// loop) moment set — exercises compute_pca_rotation_from_moments, NOT the
// build path under test.
std::vector<float> exact_pca(const SpectrumFixture& f,
                             std::vector<double>* eigvals = nullptr) {
    std::vector<double> sx(kDim, 0.0), sxx(size_t(kDim) * kDim, 0.0);
    for (uint64_t i = 0; i < f.n; ++i) {
        const float* x = &f.data[size_t(i) * kDim];
        for (uint32_t a = 0; a < kDim; ++a) {
            sx[a] += x[a];
            for (uint32_t b = 0; b < kDim; ++b)
                sxx[size_t(a) * kDim + b] += double(x[a]) * double(x[b]);
        }
    }
    return compute_pca_rotation_from_moments(sx.data(), sxx.data(), f.n,
                                             kDim, eigvals);
}

// Exact PCA from an already-built accumulator.
std::vector<float> exact_from(const MomentAccumulator& m) {
    std::vector<double> sxx;
    m.sum_xx(sxx);
    return compute_pca_rotation_from_moments(m.sum_x(), sxx.data(), m.n(),
                                             m.dim());
}

}  // namespace

// --- 1. Principal angles + eigenvalues against the KNOWN spectrum ---------
TEST(PcaBasis, PrincipalAnglesAndEigenvalues) {
    SpectrumFixture f = SpectrumFixture::make();
    std::vector<double> eigvals;
    std::vector<float> rot = exact_pca(f, &eigvals);
    ASSERT_EQ(size_t(kDim) * kDim, rot.size());
    ASSERT_EQ(kDim, eigvals.size());

    // Top-32 principal angles < 0.5 deg (rows of rot are sorted desc).
    for (uint32_t k = 0; k < kTop; ++k) {
        const double ang = principal_angle_deg(&rot[size_t(k) * kDim],
                                               &f.rot[size_t(k) * kDim], kDim);
        EXPECT_LT(ang, 0.5) << "basis row " << k << " angle " << ang << " deg";
    }
    // Eigenvalues match the analytic spectrum within 2 % for the top 32
    // (below that the values sink into the fp64 rounding noise of the
    // moment sums — a 1.9^31 dynamic range — and are only sanity-checked).
    const double scale = f.w.front();  // normalize to avoid fp range issues
    for (uint32_t k = 0; k < kDim; ++k) {
        if (k < kTop) {
            EXPECT_NEAR(eigvals[k] / scale, f.w[k] / scale,
                        0.02 * f.w[k] / scale) << "eigval " << k;
        } else {
            EXPECT_GE(eigvals[k], 0.0) << "eigval " << k;
        }
        if (k > 0)
            EXPECT_GE(eigvals[k - 1], eigvals[k]) << "order at " << k;
    }
}

// --- 2. Rayleigh quotients of the returned basis --------------------------
TEST(PcaBasis, RayleighQuotients) {
    SpectrumFixture f = SpectrumFixture::make();
    std::vector<double> eigvals;
    std::vector<float> rot = exact_pca(f, &eigvals);

    // Sample covariance in double, serially.
    std::vector<double> mean(kDim, 0.0);
    for (uint64_t i = 0; i < f.n; ++i)
        for (uint32_t d = 0; d < kDim; ++d)
            mean[d] += f.data[size_t(i) * kDim + d];
    for (auto& m : mean) m /= double(f.n);

    // Rayleigh quotient of basis row k: r·C·r (r = returned row).
    // C·r via the normal-equations form with double accumulation, done in
    // one streaming pass per row (48 rows — cheap).
    for (uint32_t k = 0; k < kTop; ++k) {
        const float* r = &rot[size_t(k) * kDim];
        std::vector<double> cr(kDim, 0.0);
        double rn = 0.0;
        for (uint64_t i = 0; i < f.n; ++i) {
            const float* x = &f.data[size_t(i) * kDim];
            double xc = 0.0;  // r·x_c terms accumulated on the fly below
            // accumulate r·x once, then C·r needs x·xᵀ·r — do the full pass:
            (void)xc;
            double xr = 0.0;
            for (uint32_t d = 0; d < kDim; ++d)
                xr += (double(x[d]) - mean[d]) * double(r[d]);
            for (uint32_t d = 0; d < kDim; ++d)
                cr[d] += (double(x[d]) - mean[d]) * xr;
        }
        double rq = 0.0;
        for (uint32_t d = 0; d < kDim; ++d) rq += double(r[d]) * cr[d];
        for (uint32_t d = 0; d < kDim; ++d) rn += double(r[d]) * double(r[d]);
        const double rayleigh = rq / rn / double(f.n);
        // Within 1 % of the returned eigenvalue (the direction is a true
        // stationary point of the Rayleigh quotient).
        EXPECT_NEAR(rayleigh, eigvals[k], 0.01 * std::fabs(eigvals[k]))
            << "Rayleigh quotient row " << k;
    }
}

// --- 3. Thread-count determinism of the moment accumulation ---------------
TEST(PcaBasis, ThreadDeterminism) {
    SpectrumFixture f = SpectrumFixture::make(60'000);  // smaller: fast
    MomentAccumulator m1(kDim), m8(kDim), m8b(kDim);
    m1.add_block(f.data.data(), f.n, 1);
    m8.add_block(f.data.data(), f.n, 8);
    m8b.add_block(f.data.data(), f.n, 8);

    // Fixed thread count: bit-identical accumulation.
    EXPECT_EQ(m1.n(), m8.n());
    EXPECT_EQ(0, std::memcmp(m8.sum_x(), m8b.sum_x(),
                             kDim * sizeof(double)));
    {
        std::vector<double> a, b;
        m8.sum_xx(a);
        m8b.sum_xx(b);
        EXPECT_EQ(a, b);
    }
    // 1 vs 8 threads: different summation order, but the SAME basis to
    // within fp round-off (angles << the 0.5 deg gate).
    std::vector<float> r1 = exact_from(m1), r8 = exact_from(m8);
    for (uint32_t k = 0; k < kTop; ++k) {
        const double ang = principal_angle_deg(&r1[size_t(k) * kDim],
                                               &r8[size_t(k) * kDim], kDim);
        EXPECT_LT(ang, 1e-3) << "thread-order angle row " << k;
    }
}

// --- 4. End-to-end: the DEFAULT build stores this basis -------------------
TEST(PcaBasis, DefaultBuildUsesExactBasis) {
    SpectrumFixture f = SpectrumFixture::make(40'000);
    // Write the corpus as a temp fbin.
    std::string tmpl = std::string(::getenv("TMPDIR") != nullptr ? ::getenv("TMPDIR") : "/tmp") +
                       "/sextant_pca_basis_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    ASSERT_GE(fd, 0);
    ::close(fd);
    std::string fbin(buf.data());
    ::unlink(fbin.c_str());
    fbin += ".fbin";
    {
        std::ofstream out(fbin, std::ios::binary);
        const int32_t hdr[2] = {int32_t(f.n), int32_t(kDim)};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(f.data.data()),
                  std::streamsize(f.data.size()) * sizeof(float));
    }
    std::string tree = fbin + ".tree";

    tree::IVFTreeIndex::BuildConfig cfg;  // ALL defaults: local_scalar + exact PCA
    cfg.params.quantizer_type = "local_scalar";
    cfg.k_root = 8;
    cfg.leaf_capacity = 4000;
    cfg.num_threads = 4;
    {
        FbinSource s(fbin);
        auto br = tree::IVFTreeIndex::build_streaming_pca(s, tree, cfg);
        (void)br;
    }
    auto idx = tree::IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);

    // The stored basis must be the exact top-k of the whole corpus.
    std::vector<double> eigvals;
    std::vector<float> exact = exact_pca(f, &eigvals);
    const uint32_t stored_k = idx->pca_dims_view();
    ASSERT_EQ(32u, stored_k);
    const float* stored = idx->pca_proj_view();
    double worst = 0.0;
    for (uint32_t k = 0; k < stored_k; ++k) {
        worst = std::max(worst,
            principal_angle_deg(stored + size_t(k) * kDim,
                                &exact[size_t(k) * kDim], kDim));
    }
    EXPECT_LT(worst, 1e-3) << "stored basis vs exact, worst angle " << worst;

    // Captured-variance regression: NOTE this spectrum is deliberately
    // gappy (that is what keeps the 0.5 deg gate tight), so the top-32
    // share is near 1 and this check is a drift PIN (layout / accumulation
    // / eigenvalue-order regressions move it), not a sensitivity claim.
    // The share of the corpus variance the
    // stored basis captures must match the analytic top-32 share within 1 %.
    double share_true = 0.0, total_true = 0.0;
    for (uint32_t k = 0; k < kDim; ++k) {
        total_true += f.w[k];
        if (k < kTop) share_true += f.w[k];
    }
    share_true /= total_true;
    std::vector<double> mean(kDim, 0.0);
    for (uint64_t i = 0; i < f.n; ++i)
        for (uint32_t d = 0; d < kDim; ++d)
            mean[d] += f.data[size_t(i) * kDim + d];
    for (auto& m : mean) m /= double(f.n);
    double cap = 0.0, tot = 0.0;
    for (uint64_t i = 0; i < f.n; ++i) {
        const float* x = &f.data[size_t(i) * kDim];
        for (uint32_t k = 0; k < stored_k; ++k) {
            double acc = 0.0;
            const float* r = stored + size_t(k) * kDim;
            for (uint32_t d = 0; d < kDim; ++d)
                acc += double(r[d]) * (double(x[d]) - mean[d]);
            cap += acc * acc;
        }
        for (uint32_t d = 0; d < kDim; ++d) {
            const double xc = double(x[d]) - mean[d];
            tot += xc * xc;
        }
    }
    const double share = cap / tot;
    EXPECT_NEAR(share, share_true, 0.01 * share_true)
        << "captured variance share drifted (got " << share << ", want "
        << share_true << ")";

    std::filesystem::remove(fbin);
    std::filesystem::remove(tree);
}
}
