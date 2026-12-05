// pca_sqmm_dump: load an SQMM v1 moments file and print the exact PCA
// (compute_pca_rotation_from_moments, engine's default routing basis) as
// raw fp64 to stdout: dim eigvals (descending), then dim×dim eigenvectors
// row-major (row i = eigenvector i). Input path = argv[1].
// Used by scripts/verify_pca_basis.py (numpy reference check).
#include "quant/moment_accumulator.hpp"
#include "quant/pq_quantizer.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: pca_sqmm_dump <moments.sqmm>\n");
        return 2;
    }
    try {
        const auto m = sextant::MomentAccumulator::load(argv[1]);
        std::vector<double> sxx;
        m.sum_xx(sxx);
        std::vector<double> eigvals;
        std::vector<float> rot = sextant::compute_pca_rotation_from_moments(
            m.sum_x(), sxx.data(), m.n(), m.dim(), &eigvals);
        const uint32_t d = m.dim();
        std::fwrite(eigvals.data(), 8, d, stdout);
        std::vector<double> rot64(size_t(d) * d);
        for (size_t i = 0; i < rot64.size(); ++i) rot64[i] = rot[i];
        std::fwrite(rot64.data(), 8, rot64.size(), stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pca_sqmm_dump: %s\n", e.what());
        return 1;
    }
}
