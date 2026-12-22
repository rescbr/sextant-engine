// spike_adapt: adaptation from original-domain statistics (D.7), offline.
//
// No tree. Codes live in memory; originals are available only at "ingest".
// Corpora arrive as waves: A (t0), then B, C, ... Each later corpus is a
// drift arm: another language set, a later embedding model, another period.
//
// Per wave, for the SINGLE-GRID design:
//   FROZEN   encode X with the grid in force → share of values outside the
//            grid, recon error, within-X recall (the cost of not adapting)
//   TRIGGER  drift_score(H_ref, H_X) on the ingest histogram (QuantTree-style
//            null); the false-alarm rate is measured once on A's own stream
//   REFIT    G_new from H_ref + H_X (same edges, exact merge). X is encoded
//            with G_new. A's rows are re-encoded ONCE from their CURRENT
//            reconstruction and anchored; at wave 1 A's error against the
//            ORIGINALS is checked versus the per-dim bound (Δ_old+Δ_new)/2
//   STABILITY three more anchored generations of A must be a fixed point
// The COHORT alternative: every corpus keeps its own grid (rows carry a grid
// id) → within-X recall with G_X and the number of live grids.
//
// Recall = decoded-L2 ranking over the WHOLE group against the exact GT
// top-100 (brute force), recall@10 — within-source only.
//
// usage: spike_adapt <A.fbin> <Aq.fbin> <B.fbin> <Bq.fbin> [<C> <Cq> ...]
//          [--bins 64] [--policy shape|lm] [--threads 16] [--wide 1.0]
//          [--max-rows N] [--null-rounds 64] [--fa-windows 40]
//   --wide: the index's fixed bin range = A's [min,max] scaled around its
//           centre by this factor (1.0 = exactly A's range, as today).
#include "../src/quant/histogram_accumulator.hpp"
#include "../src/quant/scalar_lloydmax_quantizer.hpp"
#include "simd/simd_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace sextant;

namespace {

constexpr uint32_t KREC = 10, KGT = 100;

void die(const char* msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

template <class F>
void par(uint64_t n, uint32_t threads, F fn) {
    std::vector<std::thread> ts;
    const uint64_t per = (n + threads - 1) / threads;
    for (uint32_t t = 0; t < threads; ++t) {
        const uint64_t a = t * per, b = std::min(n, a + per);
        if (a >= b) break;
        ts.emplace_back([=] { for (uint64_t i = a; i < b; ++i) fn(i); });
    }
    for (auto& th : ts) th.join();
}

struct Top {
    float d[KGT];
    uint32_t id[KGT];
    uint32_t cnt = 0;
    void offer(float nd, uint32_t nid) {
        if (cnt == KGT && nd >= d[KGT - 1]) return;
        uint32_t p = cnt < KGT ? cnt++ : KGT - 1;
        while (p > 0 && d[p - 1] > nd) { d[p] = d[p - 1]; id[p] = id[p - 1]; --p; }
        d[p] = nd;
        id[p] = nid;
    }
};

std::vector<float> load_fbin(const char* path, uint64_t max_rows, uint32_t& dim, uint32_t& n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(1); }
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, f) != 2) die("short fbin header");
    n = hdr[0];
    dim = hdr[1];
    if (max_rows && n > max_rows) n = uint32_t(max_rows);
    std::vector<float> v(size_t(n) * dim);
    if (fread(v.data(), 4, v.size(), f) != v.size()) die("short fbin");
    fclose(f);
    return v;
}

/// Exact top-KGT ids of every query among `rows` (brute force).
std::vector<uint32_t> top_ids(const float* q, uint32_t nq, const float* rows, uint64_t n,
                              uint32_t dim, uint32_t threads) {
    std::vector<Top> tops(nq);
    const uint32_t R = 16384;
    std::vector<float> dists(size_t(threads) * R);
    const uint32_t per = (nq + threads - 1) / threads;
    for (uint64_t row0 = 0; row0 < n; row0 += R) {
        const uint32_t rows_n = uint32_t(std::min<uint64_t>(R, n - row0));
        std::vector<std::thread> ts;
        for (uint32_t t = 0; t < threads; ++t) {
            const uint32_t q0 = t * per, q1 = std::min(nq, q0 + per);
            if (q0 >= q1) break;
            ts.emplace_back([&, t, q0, q1, row0, rows_n] {
                float* my = &dists[size_t(t) * R];
                for (uint32_t qi = q0; qi < q1; ++qi) {
                    sextant::simd::l2sq_f32_batch(&q[size_t(qi) * dim],
                                                  &rows[size_t(row0) * dim], rows_n, dim, my);
                    Top& top = tops[qi];
                    for (uint32_t r = 0; r < rows_n; ++r) top.offer(my[r], uint32_t(row0 + r));
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    std::vector<uint32_t> ids(size_t(nq) * KGT);
    for (uint32_t qi = 0; qi < nq; ++qi)
        for (uint32_t a = 0; a < KGT; ++a) ids[size_t(qi) * KGT + a] = tops[qi].id[a];
    return ids;
}

/// Recall@KREC of the decoded ranking against the GT ids (nq × gt_k).
double grade(const std::vector<uint32_t>& ranked, const std::vector<uint32_t>& gt, uint32_t nq,
             double* se) {
    double m = 0;
    std::vector<double> per(nq);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        uint32_t hits = 0;
        for (uint32_t a = 0; a < KREC; ++a)
            for (uint32_t b = 0; b < KREC; ++b)
                hits += ranked[size_t(qi) * KGT + a] == gt[size_t(qi) * KGT + b];
        per[qi] = double(hits) / KREC;
        m += per[qi];
    }
    m /= double(nq);
    double s = 0;
    for (double x : per) s += (x - m) * (x - m);
    *se = std::sqrt(s / double(nq)) / std::sqrt(double(nq));
    return m;
}

std::vector<float> encode_all(const ScalarLloydMaxQuantizer& g, const float* rows, uint64_t n,
                              uint32_t dim, uint32_t threads, double* outside) {
    const uint32_t K = g.K();
    std::vector<float> out(size_t(n) * dim);
    std::atomic<uint64_t> out_cnt{0};
    par(n, threads, [&](uint64_t i) {
        const float* x = &rows[size_t(i) * dim];
        float* o = &out[size_t(i) * dim];
        uint64_t local = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const float* bd = g.bounds() + size_t(d) * (K - 1);
            const float* lv = g.levels() + size_t(d) * K;
            const uint32_t idx = uint32_t(std::upper_bound(bd, bd + (K - 1), x[d]) - bd);
            o[d] = lv[idx];
            local += (x[d] < lv[0] || x[d] > lv[K - 1]);
        }
        out_cnt += local;
    });
    if (outside) *outside = double(out_cnt.load()) / (double(n) * dim);
    return out;
}

/// Mean over rows of ||a − b||².
double mse(const std::vector<float>& a, const std::vector<float>& b, uint32_t dim) {
    double s = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += double(a[i] - b[i]) * (a[i] - b[i]);
    return n ? s / double(n / dim) : 0.0;
}

/// Share of values that differ between two reconstructions of the same rows.
double differing(const std::vector<float>& a, const std::vector<float>& b) {
    uint64_t c = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) c += a[i] != b[i];
    return n ? double(c) / double(n) : 0.0;
}

/// Level index of v in dim d.
inline uint32_t level_idx(const ScalarLloydMaxQuantizer& g, uint32_t d, float v) {
    const uint32_t K = g.K();
    const float* bd = g.bounds() + size_t(d) * (K - 1);
    return uint32_t(std::upper_bound(bd, bd + (K - 1), v) - bd);
}

/// Largest distance from a point of level `idx`'s cell to that level: the
/// Δ/2 of the one-shot bound. Cells of a non-uniform grid are asymmetric, so
/// this is the longer half-cell.
inline float cell_reach(const ScalarLloydMaxQuantizer& g, uint32_t d, uint32_t idx) {
    const uint32_t K = g.K();
    if (K < 2) return 0.f;
    const float* lv = g.levels() + size_t(d) * K;
    float r = 0.f;
    if (idx > 0) r = std::max(r, 0.5f * (lv[idx] - lv[idx - 1]));
    if (idx + 1 < K) r = std::max(r, 0.5f * (lv[idx + 1] - lv[idx]));
    return r;
}

/// Indices (not levels) of every value: code churn between grids.
std::vector<uint8_t> encode_idx(const ScalarLloydMaxQuantizer& g, const float* rows, uint64_t n,
                                uint32_t dim, uint32_t threads) {
    std::vector<uint8_t> out(size_t(n) * dim);
    par(n, threads, [&](uint64_t i) {
        for (uint32_t d = 0; d < dim; ++d)
            out[size_t(i) * dim + d] = uint8_t(level_idx(g, d, rows[size_t(i) * dim + d]));
    });
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    uint32_t bins = 64, threads = 16, null_rounds = 64, fa_windows = 40;
    bool lm = false;
    double wide = 1.0;
    uint64_t max_rows = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--bins") bins = uint32_t(atoi(next().c_str()));
        else if (a == "--threads") threads = uint32_t(atoi(next().c_str()));
        else if (a == "--null-rounds") null_rounds = uint32_t(atoi(next().c_str()));
        else if (a == "--fa-windows") fa_windows = uint32_t(atoi(next().c_str()));
        else if (a == "--policy") lm = next() == "lm";
        else if (a == "--wide") wide = atof(next().c_str());
        else if (a == "--max-rows") max_rows = strtoull(next().c_str(), nullptr, 10);
        else pos.push_back(a);
    }
    if (pos.size() < 4 || pos.size() % 2) {
        fprintf(stderr, "usage: %s <A> <Aq> <B> <Bq> [<C> <Cq> ...] [options]\n", argv[0]);
        return 1;
    }
    struct Corpus {
        std::vector<float> rows, q;
        uint32_t n = 0, nq = 0;
        std::vector<uint32_t> gt;
    };
    const size_t ncorp = pos.size() / 2;
    std::vector<Corpus> C(ncorp);
    uint32_t dim = 0;
    for (size_t w = 0; w < ncorp; ++w) {
        uint32_t d = 0, dq = 0;
        C[w].rows = load_fbin(pos[2 * w].c_str(), max_rows, d, C[w].n);
        C[w].q = load_fbin(pos[2 * w + 1].c_str(), 0, dq, C[w].nq);
        if (w == 0) dim = d;
        if (d != dim || dq != dim || C[w].n < 2 || C[w].nq == 0) die("dim mismatch / empty corpus");
    }
    Corpus& A = C[0];
    fprintf(stderr, "dim=%u policy=%s bins=%u wide=%.2f threads=%u; corpora:", dim,
            lm ? "lm" : "shape", bins, wide, threads);
    for (const auto& c : C) fprintf(stderr, " %u/%uq", c.n, c.nq);
    fprintf(stderr, "\n");
    for (size_t w = 0; w < ncorp; ++w) {
        C[w].gt = top_ids(C[w].q.data(), C[w].nq, C[w].rows.data(), C[w].n, dim, threads);
        fprintf(stderr, "exact GT wave %zu done\n", w);
    }

    // The index's fixed binning: A's [min, max] per dim, optionally widened.
    HistogramAccumulator HA = HistogramAccumulator::fitted(A.rows.data(), A.n, dim, bins, threads);
    if (wide != 1.0) {
        std::vector<float> edges(HA.edges(), HA.edges() + size_t(dim) * 2);
        for (uint32_t d = 0; d < dim; ++d) {
            const double c = 0.5 * (double(edges[2 * d]) + edges[2 * d + 1]);
            const double h = 0.5 * double(edges[2 * d + 1] - edges[2 * d]) * wide;
            edges[2 * d] = float(c - h);
            edges[2 * d + 1] = float(c + h);
        }
        HistogramAccumulator wA(dim, bins);
        wA.set_edges(edges.data());
        wA.add_block(A.rows.data(), A.n, threads);
        HA = std::move(wA);
    }
    auto fit = [&](const HistogramAccumulator& h) {
        auto g = std::make_unique<ScalarLloydMaxQuantizer>(MetricKind::L2Sq, dim, 4);
        g->set_train_threads(threads);
        if (lm) g->train_from_histogram(h.to_marginal());
        else g->train_shape_from_histogram(h.to_marginal());
        return g;
    };
    auto recall_of = [&](const Corpus& c, const std::vector<float>& recon, double* se) {
        return grade(top_ids(c.q.data(), c.nq, recon.data(), c.n, dim, threads), c.gt, c.nq, se);
    };
    printf("# wave\tcorp\tstage\terr_A\trecall_A\terr_X\trecall_X\toutside_X\tchi2\tz\tfired"
            "\tbound_viol\tbound_maxratio\ta_sat_A\ta_code_churn\tstab_diff\trecall_X_cohort\tlive_grids\n");

    // ---- t0: G_A from H_A; encode A ----
    const auto GA = fit(HA);
    const std::vector<float> reconA1 = encode_all(*GA, A.rows.data(), A.n, dim, threads, nullptr);
    std::vector<float> reconA = reconA1;
    double seA;
    const double recA1 = recall_of(A, reconA, &seA);
    printf("0\tA\tt0\t%.5f\t%.4f\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t1\n",
           mse(reconA, A.rows, dim), recA1);

    // ---- false alarms on A's own stream ----
    // m-row windows against a reference of n/2 rows of A, three ways:
    //   INGEST-ORDER  reference = first half in file order, windows = the
    //                 second half, consecutive (the real ingest stream)
    //   HALF-RANDOM   same reference, windows = random subsets of the second
    //                 half (isolates the half-to-half shift)
    //   EXCHANGEABLE  reference = random half, windows = random subsets of
    //                 the other half (the test's false-alarm rate when the
    //                 stream really is stationary)
    {
        const uint32_t half = A.n / 2;
        const uint64_t m = std::min<uint64_t>(C[1].n, uint64_t(half / 2));
        std::vector<uint32_t> perm(A.n);
        std::iota(perm.begin(), perm.end(), 0u);
        std::mt19937_64 rng(42);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<float> buf(size_t(half) * dim);
        HistogramAccumulator Href(dim, bins);
        Href.copy_edges_of(HA);
        const char* names[3] = {"INGEST-ORDER", "HALF-RANDOM", "EXCHANGEABLE"};
        for (int mode = 0; mode < 3; ++mode) {
            Href = HistogramAccumulator(dim, bins);
            Href.copy_edges_of(HA);
            if (mode < 2) {
                Href.add_block(A.rows.data(), half, threads);
            } else {
                par(half, threads, [&](uint64_t j) {
                    std::copy_n(&A.rows[size_t(perm[j]) * dim], dim, &buf[size_t(j) * dim]);
                });
                Href.add_block(buf.data(), half, threads);
            }
            uint32_t fired = 0, windows = 0;
            double max_z = -1e9, min_z = 1e9, err_ratio = 0, outside_ref = 0, analytic_ratio = 0;
            for (uint32_t i = 0; i < fa_windows; ++i) {
                const uint64_t start = uint64_t(i) * m;
                if (start + m > half) break;
                HistogramAccumulator Hw(dim, bins);
                Hw.copy_edges_of(HA);
                if (mode == 0) {
                    Hw.add_block(A.rows.data() + size_t(half + start) * dim, m, threads);
                } else {
                    const uint32_t off = mode == 1 ? uint32_t(start) : uint32_t(half + start);
                    par(m, threads, [&](uint64_t j) {
                        // HALF-RANDOM draws from the second half only;
                        // EXCHANGEABLE from the rows the reference did not use.
                        const uint32_t r = perm[size_t(off + j)];
                        const uint32_t row = mode == 1 ? half + r % half : r;
                        std::copy_n(&A.rows[size_t(row) * dim], dim, &buf[size_t(j) * dim]);
                    });
                    Hw.add_block(buf.data(), m, threads);
                }
                const DriftResult r = drift_score(Href.to_marginal(), Hw.to_marginal(), 64,
                                                  null_rounds);
                fired += r.fired;
                max_z = std::max(max_z, r.z);
                min_z = std::min(min_z, r.z);
                ++windows;
                // Effect size in the grid's own terms: recon error of the
                // window's rows under the reference's grid vs their own grid.
                const auto gref = fit(Href);
                const auto gwin = fit(Hw);
                analytic_ratio = expected_distortion(*gref, Hw.to_marginal()) /
                                 std::max(expected_distortion(*gwin, Hw.to_marginal()), 1e-12);
                std::vector<float> wr(size_t(m) * dim);
                if (mode == 0) {
                    std::copy_n(A.rows.data() + size_t(half + start) * dim, size_t(m) * dim, wr.begin());
                } else {
                    for (uint64_t j = 0; j < m; ++j) {
                        const uint32_t r2 = perm[size_t((mode == 1 ? start : half + start) + j)];
                        const uint32_t row = mode == 1 ? half + r2 % half : r2;
                        std::copy_n(&A.rows[size_t(row) * dim], dim, &wr[size_t(j) * dim]);
                    }
                }
                double out_ref = 0;
                const std::vector<float> rr = encode_all(*gref, wr.data(), m, dim, threads, &out_ref);
                const std::vector<float> ro = encode_all(*gwin, wr.data(), m, dim, threads, nullptr);
                err_ratio = mse(rr, wr, dim) / std::max(mse(ro, wr, dim), 1e-12);
                outside_ref = out_ref;
            }
            printf("# false-alarm on A, %s windows: %u/%u fired (window=%llu rows, "
                   "reference=%u rows, z in [%.2f, %.2f]; last window under the reference "
                   "grid: err x%.3f (histogram model x%.3f), outside %.4f)\n",
                   names[mode], fired, windows, (unsigned long long)m, half,
                   windows ? min_z : 0.0, windows ? max_z : 0.0, err_ratio, analytic_ratio,
                   outside_ref);
        }
    }

    // ---- waves ----
    HistogramAccumulator Hcur(dim, bins);
    Hcur.copy_edges_of(HA);
    Hcur.add_block(A.rows.data(), A.n, threads);
    auto Gcur = fit(Hcur);  // same fit as GA (same histogram)
    for (size_t w = 1; w < ncorp; ++w) {
        const Corpus& X = C[w];
        const std::string tag = std::to_string(w);
        double se;
        // FROZEN
        {
            double out = 0;
            const std::vector<float> r = encode_all(*Gcur, X.rows.data(), X.n, dim, threads, &out);
            printf("%s\t%s\tFROZEN\t\t\t%.5f\t%.4f\t%.5f\n", tag.c_str(), tag.c_str(),
                   mse(r, X.rows, dim), recall_of(X, r, &se), out);
        }
        // TRIGGER
        HistogramAccumulator HX(dim, bins);
        HX.copy_edges_of(HA);
        HX.add_block(X.rows.data(), X.n, threads);
        const DriftResult dr = drift_score(Hcur.to_marginal(), HX.to_marginal(), 64, null_rounds);
        // REFIT (single grid) + one-shot re-encode of A from its reconstruction
        HistogramAccumulator Hnew(dim, bins);
        Hnew.copy_edges_of(HA);
        Hnew.merge(Hcur);
        Hnew.merge(HX);
        auto Gnew = fit(Hnew);
        const std::vector<float> recA_prev = reconA;
        reconA = encode_all(*Gnew, recA_prev.data(), A.n, dim, threads, nullptr);
        // Code churn of A at the re-encode: same input (A's reconstruction),
        // old grid vs new grid.
        const std::vector<uint8_t> ia_old = encode_idx(*Gcur, recA_prev.data(), A.n, dim, threads);
        const std::vector<uint8_t> ia_new = encode_idx(*Gnew, recA_prev.data(), A.n, dim, threads);
        uint64_t churn = 0;
        for (size_t j = 0; j < ia_old.size(); ++j) churn += ia_old[j] != ia_new[j];
        const double a_diff = ia_old.size() ? double(churn) / double(ia_old.size()) : 0.0;
        // One-shot bound (wave 1): |x − x̂₂| ≤ reach_A + reach_new per dim for
        // every value that was inside G_A's range (reach = the longer
        // half-cell, so this is (Δ₁+Δ₂)/2). Saturated values are counted
        // apart: the bound does not cover clipping.
        double viol = 0, maxratio = 0, sat = 0;
        if (w == 1) {
            uint64_t v = 0, in = 0, satn = 0;
            const uint32_t K = GA->K();
            for (uint32_t i = 0; i < A.n; ++i)
                for (uint32_t d = 0; d < dim; ++d) {
                    const size_t j = size_t(i) * dim + d;
                    const float* lv = GA->levels() + size_t(d) * K;
                    if (A.rows[j] < lv[0] || A.rows[j] > lv[K - 1]) { ++satn; continue; }
                    const uint32_t k1 = level_idx(*GA, d, reconA1[j]);
                    const double bound = cell_reach(*GA, d, k1) +
                                         cell_reach(*Gnew, d, level_idx(*Gnew, d, reconA1[j]));
                    const double err = std::fabs(double(A.rows[j]) - reconA[j]);
                    ++in;
                    v += err > bound * (1.0 + 1e-6);
                    maxratio = std::max(maxratio, err / bound);
                }
            viol = in ? double(v) / double(in) : 0.0;
            sat = double(satn) / (double(A.n) * dim);
        }
        double stab = 0;
        for (int it = 0; it < 3; ++it) {
            const std::vector<float> r = encode_all(*Gnew, reconA.data(), A.n, dim, threads, nullptr);
            stab = std::max(stab, differing(r, reconA));
            reconA = r;
        }
        {
            double out = 0;
            const std::vector<float> r = encode_all(*Gnew, X.rows.data(), X.n, dim, threads, &out);
            printf("%s\t%s\tREFIT\t%.5f\t%.4f\t%.5f\t%.4f\t%.5f\t%.0f\t%.2f\t%d\t%.5f\t%.3f\t%.5f\t%.5f\t%.6f"
                   "\t\t%zu\n",
                   tag.c_str(), tag.c_str(), mse(reconA, A.rows, dim), recall_of(A, reconA, &seA),
                   mse(r, X.rows, dim), recall_of(X, r, &se), out, dr.chi2, dr.z, dr.fired ? 1 : 0,
                   viol, maxratio, sat, a_diff, stab, w + 1);
        }
        // COHORT: X keeps its own grid (A keeps the grid it had at t0)
        {
            const HistogramAccumulator HXown =
                HistogramAccumulator::fitted(X.rows.data(), X.n, dim, bins, threads);
            const auto GX = fit(HXown);
            const std::vector<float> r = encode_all(*GX, X.rows.data(), X.n, dim, threads, nullptr);
            const double rec_c = recall_of(X, r, &se);
            printf("%s\t%s\tCOHORT\t%.5f\t%.4f\t%.5f\t%.4f\t\t\t\t\t\t\t\t\t\t%.4f\t%zu\n",
                   tag.c_str(), tag.c_str(), mse(reconA1, A.rows, dim), recA1,
                   mse(r, X.rows, dim), rec_c, rec_c, w + 1);
        }
        Hcur = std::move(Hnew);
        Gcur = std::move(Gnew);
    }
    return 0;
}
