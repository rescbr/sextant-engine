// spike_moments_pca: E3a — is the routing PCA basis derived from the
// moments (n, Σx, Σxxᵀ) of ALL originals at least as good as today's
// 20k-sample fit? Offline half: principal angles between the top-32
// subspaces, per-component overlaps, eigenvalue spectra.
//
// usage: spike_moments_pca <base.fbin> <moments.sqmm> [n_sample=20000]
//   (the sample is the first n_sample rows — the build's training rows)
#include "../src/quant/moment_accumulator.hpp"
#include "../src/quant/pq_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace sextant;

namespace {

// Jacobi eigen decomposition of a small symmetric matrix (row-major, n×n).
void jacobi(std::vector<double> a, uint32_t n, std::vector<double>& vals,
            std::vector<double>& vecs /* columns = eigenvectors */) {
    vecs.assign(size_t(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) vecs[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < n; ++p)
            for (uint32_t q = p + 1; q < n; ++q) off += std::fabs(a[p * n + q]);
        if (off < 1e-14 * double(n)) break;
        for (uint32_t p = 0; p + 1 < n; ++p)
            for (uint32_t q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = std::copysign(1.0, theta) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double vkp = vecs[k * n + p], vkq = vecs[k * n + q];
                    vecs[k * n + p] = c * vkp - s * vkq;
                    vecs[k * n + q] = s * vkp + c * vkq;
                }
            }
    }
    vals.resize(n);
    for (uint32_t i = 0; i < n; ++i) vals[i] = a[i * n + i];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <base.fbin> <moments.sqmm> [n_sample]\n", argv[0]);
        return 1;
    }
    const uint64_t n_sample = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 20000;

    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::fprintf(stderr, "open %s failed\n", argv[1]); return 1; }
    uint32_t hdr[2];
    if (std::fread(hdr, 4, 2, f) != 2) return 1;
    const uint32_t dim = hdr[1];
    std::vector<float> sample(size_t(n_sample) * dim);
    if (std::fread(sample.data(), 4, sample.size(), f) != sample.size()) {
        std::fprintf(stderr, "short base\n");
        return 1;
    }
    std::fclose(f);

    const MomentAccumulator mom = MomentAccumulator::load(argv[2]);
    if (mom.dim() != dim) { std::fprintf(stderr, "dim mismatch\n"); return 1; }
    std::vector<double> sxx;
    mom.sum_xx(sxx);
    const std::vector<double> mean = mom.mean();

    std::vector<double> eig_s, eig_m;
    const std::vector<float> R_s = compute_pca_rotation_public(
        sample.data(), n_sample, dim, &eig_s);
    const std::vector<float> R_m = compute_pca_rotation_from_moments(
        mom.sum_x(), sxx.data(), mom.n(), dim, &eig_m);
    if (R_s.empty() || R_m.empty()) { std::fprintf(stderr, "degenerate\n"); return 1; }

    // Sample covariance (same estimator as the build's sample fit).
    std::vector<double> cov_s(size_t(dim) * dim, 0.0);
    {
        std::vector<double> ms(dim, 0.0);
        for (uint64_t i = 0; i < n_sample; ++i)
            for (uint32_t d = 0; d < dim; ++d) ms[d] += sample[i * dim + d];
        for (uint32_t d = 0; d < dim; ++d) ms[d] /= double(n_sample);
        for (uint64_t i = 0; i < n_sample; ++i)
            for (uint32_t a = 0; a < dim; ++a) {
                const double da = sample[i * dim + a] - ms[a];
                for (uint32_t b = a; b < dim; ++b)
                    cov_s[a * dim + b] += da * (sample[i * dim + b] - ms[b]);
            }
        const double inv = 1.0 / double(n_sample - 1);
        for (uint32_t a = 0; a < dim; ++a)
            for (uint32_t b = a; b < dim; ++b) {
                cov_s[a * dim + b] *= inv;
                cov_s[b * dim + a] = cov_s[a * dim + b];
            }
    }
    const std::vector<double> cov_m = mom.covariance();
    // Energy of a basis' top-32 rows inside a covariance.
    auto captured = [&](const std::vector<float>& R, const std::vector<double>& cov) {
        double e = 0.0;
        for (uint32_t r = 0; r < 32; ++r)
            for (uint32_t a = 0; a < dim; ++a) {
                double acc = 0.0;
                for (uint32_t b = 0; b < dim; ++b) acc += cov[a * dim + b] * R[r * dim + b];
                e += R[r * dim + a] * acc;
            }
        return e;
    };
    double trace_s = 0.0, trace_m = 0.0;
    for (uint32_t a = 0; a < dim; ++a) { trace_s += cov_s[a * dim + a]; trace_m += cov_m[a * dim + a]; }

    // Eigenvalue spectra as RAYLEIGH shares on the sample covariance (the
    // randomized sample fit's `eigvals_out` is not on the covariance's scale:
    // its YᵀY carries the norm of the un-orthonormalized random projection).
    std::printf("moments: n=%llu dim=%u\n", (unsigned long long)mom.n(), dim);
    std::printf("# spectrum: k, cumulative variance share on the sample covariance: sample basis, moments basis\n");
    std::vector<double> rs, rm;
    double cs = 0.0, cm = 0.0;
    for (uint32_t k = 0; k < dim; ++k) {
        double vs = 0.0, vm = 0.0;
        for (uint32_t a = 0; a < dim; ++a) {
            double as = 0.0, am = 0.0;
            for (uint32_t b = 0; b < dim; ++b) {
                as += cov_s[a * dim + b] * R_s[k * dim + b];
                am += cov_s[a * dim + b] * R_m[k * dim + b];
            }
            vs += R_s[k * dim + a] * as;
            vm += R_m[k * dim + a] * am;
        }
        rs.push_back(vs);
        rm.push_back(vm);
        cs += vs;
        cm += vm;
        if (k < 8 || k == 15 || k == 31 || k == 63 || k == 127 || k == dim - 1)
            std::printf("%u\t%.5f\t%.5f\n", k + 1, cs / trace_s, cm / trace_s);
    }
    std::printf("eigenvalues (sample cov): moments basis lambda0 %.5e lambda1 %.5e (ratio %.1f); "
                "sample basis row0 Rayleigh %.5e row1 %.5e; trace %.5f vs %.5f\n",
                rm[0], rm[1], rm[0] / rm[1], rs[0], rs[1], trace_m, trace_s);
    std::printf("sample basis rows are NOT sorted by variance on their own covariance? "
                "first-8 Rayleigh:\n");
    for (uint32_t k = 0; k < 8; ++k) std::printf("  s%u %.5f  m%u %.5f\n", k, rs[k] / trace_s, k, rm[k] / trace_s);
    std::printf("top-32 variance captured: sample basis on sample cov %.5f, on moments cov %.5f; "
                "moments basis on moments cov %.5f, on sample cov %.5f\n",
                captured(R_s, cov_s) / trace_s, captured(R_s, cov_m) / trace_m,
                captured(R_m, cov_m) / trace_m, captured(R_m, cov_s) / trace_s);

    // Principal angles between the top-32 subspaces: singular values of
    // R_s32 · R_m32ᵀ (squared = eigenvalues of M Mᵀ).
    std::vector<double> M(size_t(32) * 32);
    for (uint32_t i = 0; i < 32; ++i)
        for (uint32_t j = 0; j < 32; ++j) {
            double acc = 0.0;
            for (uint32_t d = 0; d < dim; ++d) acc += R_s[i * dim + d] * R_m[j * dim + d];
            M[i * 32 + j] = acc;
        }
    std::vector<double> G(size_t(32) * 32);
    for (uint32_t i = 0; i < 32; ++i)
        for (uint32_t j = 0; j < 32; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < 32; ++k) acc += M[i * 32 + k] * M[j * 32 + k];
            G[i * 32 + j] = acc;
        }
    std::vector<double> ev, evec;
    jacobi(G, 32, ev, evec);
    std::vector<double> sv;
    for (double v : ev) sv.push_back(std::sqrt(std::clamp(v, 0.0, 1.0)));
    std::sort(sv.begin(), sv.end(), std::greater<double>());
    std::printf("# principal angles top-32 (deg), i, sample-vs-moments\n");
    for (uint32_t i = 0; i < 32; ++i) {
        const double deg = std::acos(std::min(1.0, sv[i])) * 180.0 / M_PI;
        if (i < 8 || i == 15 || i == 31) std::printf("%u\t%.3f\n", i + 1, deg);
    }
    double mean_deg = 0.0;
    for (uint32_t i = 0; i < 32; ++i) mean_deg += std::acos(std::min(1.0, sv[i])) * 180.0 / M_PI;
    std::printf("mean principal angle over 32: %.3f deg; max %.3f deg\n", mean_deg / 32.0,
                std::acos(std::min(1.0, sv[31])) * 180.0 / M_PI);
    // Per-component alignment |<s_i, m_i>| and the component-wise sign-agnostic overlap.
    std::printf("# per-component |cos| s_i·m_i (first 8)\n");
    for (uint32_t i = 0; i < 8; ++i) {
        double acc = 0.0;
        for (uint32_t d = 0; d < dim; ++d) acc += R_s[i * dim + d] * R_m[i * dim + d];
        std::printf("%u\t%.5f\n", i + 1, std::fabs(acc));
    }
    (void)mean;
    return 0;
}
