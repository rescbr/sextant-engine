// spike_frontier: bytes/recall frontier of scalar codes below 384 B (D.9).
//
// Question: at equal decoded-ranking recall@10, how few bytes per row can
// scalar codes use? Codes = k kept raw dims x bits, level policy uniform-
// loaded or shared-shape (ScalarLloydMaxQuantizer, fitted on all 768 dims of
// the training sample — the per-dim quantizers are independent, so the grid
// of a dim subset is the full grid restricted to it).
//
// Ceiling metric (same family as spike_decoded_ceiling): decoded-L2 ranking
// of the true top-100 (containment bound), recall@10 graded against the GT
// top-10. Dropped dims decode to 0, which adds q_d^2 to every row — ranking-
// neutral — so "zeros" is the plain subset distance; "+E" adds the row's
// dropped-dim energy (a 4 B/row residual norm) to the decoded distance.
//
// Dimension selection rules:
//   secmom  keep the k dims with the largest E[x_d^2] (whole corpus)
//   discrim keep the k dims whose removal flips most close-candidate pairs
//           (method of 2609.09854: pairs among each query's 50 nearest true
//           candidates, pool = the GT top-100 rows)
// Flip rate per config: fraction of those pairs whose exact/quantized order
// disagrees, all pairs and the hardest fifth (smallest |exact margin|).
//
// usage: spike_frontier <base.fbin> <query.fbin> <gt.gtmm> [threads=16]
//          [n_train=20000] [--full k bits uniform|shape secmom|discrim]
//        --full: full decoded ranking over ALL rows (not the containment
//        bound) for one config; bytes/row = k*bits/8.
#include "../src/quant/scalar_lloydmax_quantizer.hpp"
#include "simd/simd_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace sextant;

namespace {

constexpr uint32_t KREC = 10;
constexpr uint32_t TOPP = 50;  // close candidates per query for the flip audit

void die(const char* msg) {
    fprintf(stderr, "%s\n", msg);
    exit(1);
}

struct Header {
    FILE* f = nullptr;
    uint32_t n = 0, dim = 0;
};

void open_fbin(Header& h, const char* path) {
    h.f = fopen(path, "rb");
    if (!h.f) { fprintf(stderr, "open %s failed\n", path); exit(1); }
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, h.f) != 2) die("short fbin header");
    h.n = hdr[0];
    h.dim = hdr[1];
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

struct Gt {
    uint32_t nq = 0, k = 0;
    std::vector<uint32_t> ids;
};

Gt load_gt(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(1); }
    Gt gt;
    uint32_t hdr[3];
    if (fread(hdr, 4, 3, f) != 3 || hdr[0] != 0x4D4D5447u) die("bad gtmm magic");
    char metric = 0;
    if (fread(&metric, 1, 1, f) != 1) die("bad gtmm");
    gt.nq = hdr[1];
    gt.k = hdr[2];
    gt.ids.resize(size_t(gt.nq) * gt.k);
    std::vector<float> dists(gt.k);
    for (uint32_t qi = 0; qi < gt.nq; ++qi) {
        if (fread(&gt.ids[size_t(qi) * gt.k], 4, gt.k, f) != gt.k ||
            fread(dists.data(), 4, gt.k, f) != gt.k)
            die("truncated gtmm");
    }
    fclose(f);
    return gt;
}

struct Top {
    float d[KREC];
    uint32_t id[KREC];
    uint32_t cnt = 0;
    void offer(float nd, uint32_t nid) {
        if (cnt == KREC && nd >= d[KREC - 1]) return;
        uint32_t p = cnt < KREC ? cnt++ : KREC - 1;
        while (p > 0 && d[p - 1] > nd) { d[p] = d[p - 1]; id[p] = id[p - 1]; --p; }
        d[p] = nd;
        id[p] = nid;
    }
};

inline uint32_t nearest(const float* bounds, uint32_t nb, float x) {
    return uint32_t(std::upper_bound(bounds, bounds + nb, x) - bounds);
}

inline float l2_pool(const float* a, const float* b, uint32_t dim) {
    float s = 0;
    for (uint32_t d = 0; d < dim; ++d) {
        const float t = a[d] - b[d];
        s += t * t;
    }
    return s;
}

double mean_se(const std::vector<double>& v, double& se) {
    double m = 0;
    for (double x : v) m += x;
    m /= double(v.size());
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    se = std::sqrt(s / double(v.size())) / std::sqrt(double(v.size()));
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <base> <query> <gt> [threads] [n_train] [--full k bits policy rule]\n", argv[0]);
        return 1;
    }
    const uint32_t nthreads = argc > 4 ? uint32_t(atoi(argv[4])) : 16;
    const uint64_t n_train = argc > 5 ? uint64_t(atoll(argv[5])) : 20000;
    int fa = -1;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--full") && i + 4 < argc) fa = i;

    Header base, query;
    open_fbin(base, argv[1]);
    open_fbin(query, argv[2]);
    const uint32_t dim = base.dim, nq = query.n;
    if (query.dim != dim) die("dim mismatch");
    std::vector<float> q(size_t(nq) * dim);
    if (fread(q.data(), 4, q.size(), query.f) != q.size()) die("short query file");
    fclose(query.f);
    const Gt gt = load_gt(argv[3]);
    if (gt.nq != nq) die("gt nq != query count");
    const uint64_t ntr = std::min<uint64_t>(n_train, base.n);
    fprintf(stderr, "base %u x %u, %u queries, gt_k=%u, train=%llu, threads=%u\n",
            base.n, dim, nq, gt.k, (unsigned long long)ntr, nthreads);

    // Pool = the distinct GT top-100 rows; slot_of maps row id -> pool slot.
    std::vector<uint32_t> pool_ids(gt.ids.begin(), gt.ids.end());
    std::sort(pool_ids.begin(), pool_ids.end());
    pool_ids.erase(std::unique(pool_ids.begin(), pool_ids.end()), pool_ids.end());
    const uint64_t npool = pool_ids.size();
    std::vector<int64_t> slot_of(base.n, -1);
    for (uint64_t i = 0; i < npool; ++i) slot_of[pool_ids[i]] = int64_t(i);

    // ---- One streaming pass: per-dim moments of the whole corpus, pool rows,
    // training sample (first n_train rows, as the engine's reservoir prefix). ----
    std::vector<double> ps1(size_t(nthreads) * dim, 0.0), ps2(size_t(nthreads) * dim, 0.0);
    std::vector<float> pool(size_t(npool) * dim), train(size_t(ntr) * dim);
    {
        const uint32_t R = 16384;
        std::vector<float> buf(size_t(R) * dim);
        uint64_t row = 0;
        while (row < base.n) {
            const uint32_t rows = uint32_t(std::min<uint64_t>(R, base.n - row));
            if (fread(buf.data(), 4, size_t(rows) * dim, base.f) != size_t(rows) * dim) die("short base");
            par(rows, nthreads, [&](uint64_t r) {
                const float* v = &buf[size_t(r) * dim];
                double* s1 = &ps1[size_t(r % nthreads) * dim];
                double* s2 = &ps2[size_t(r % nthreads) * dim];
                for (uint32_t d = 0; d < dim; ++d) {
                    s1[d] += v[d];
                    s2[d] += double(v[d]) * v[d];
                }
                const int64_t s = slot_of[row + r];
                if (s >= 0) std::copy(v, v + dim, &pool[size_t(s) * dim]);
                if (row + r < ntr) std::copy(v, v + dim, &train[size_t(row + r) * dim]);
            });
            row += rows;
        }
    }
    fclose(base.f);
    std::vector<float> secmom(dim);
    for (uint32_t d = 0; d < dim; ++d) {
        double s2 = 0;
        for (uint32_t t = 0; t < nthreads; ++t) s2 += ps2[size_t(t) * dim + d];
        secmom[d] = float(s2 / double(base.n));
    }
    std::vector<float> pool_e(npool);  // per-row energy of the pool rows
    for (uint64_t i = 0; i < npool; ++i) {
        double e = 0;
        for (uint32_t d = 0; d < dim; ++d) e += double(pool[size_t(i) * dim + d]) * pool[size_t(i) * dim + d];
        pool_e[i] = float(e);
    }
    fprintf(stderr, "pool: %llu rows\n", (unsigned long long)npool);

    // ---- Exact close pairs + discrimination counts ----
    std::vector<uint32_t> pq, psi, psj, pja, pjb;  // query, pool slots, GT positions
    std::vector<float> pdelta;
    std::vector<uint8_t> phard;
    std::vector<double> flips(dim, 0.0);
    {
        std::vector<double> pf(size_t(nthreads) * dim, 0.0);
        std::vector<std::vector<uint32_t>> top_of(nq);
        par(nq, nthreads, [&](uint64_t qi) {
            const float* qv = &q[size_t(qi) * dim];
            std::vector<std::pair<float, uint32_t>> ord(gt.k);
            for (uint32_t j = 0; j < gt.k; ++j) {
                const uint32_t s = uint32_t(slot_of[gt.ids[size_t(qi) * gt.k + j]]);
                ord[j] = {l2_pool(qv, &pool[size_t(s) * dim], dim), j};  // (dist, GT pos)
            }
            std::partial_sort(ord.begin(), ord.begin() + TOPP, ord.end());
            std::vector<uint32_t> top(TOPP);
            for (uint32_t a = 0; a < TOPP; ++a) top[a] = ord[a].second;
            top_of[qi] = top;
            double* fl = &pf[size_t(qi % nthreads) * dim];
            std::vector<float> dd(dim);
            const auto slot_j = [&](uint32_t j) {
                return uint32_t(slot_of[gt.ids[size_t(qi) * gt.k + j]]);
            };
            for (uint32_t a = 0; a < TOPP; ++a) {
                const float* xa = &pool[size_t(slot_j(ord[a].second)) * dim];
                for (uint32_t b = a + 1; b < TOPP; ++b) {
                    const float* xb = &pool[size_t(slot_j(ord[b].second)) * dim];
                    const float delta = ord[a].first - ord[b].first;  // < 0
                    for (uint32_t d = 0; d < dim; ++d) {
                        const float da = qv[d] - xa[d], db = qv[d] - xb[d];
                        dd[d] = da * da - db * db;
                    }
                    for (uint32_t d = 0; d < dim; ++d)
                        if (delta - dd[d] > 0) fl[d] += 1.0;  // dropping d flips the pair
                }
            }
        });
        for (uint32_t d = 0; d < dim; ++d) {
            double s = 0;
            for (uint32_t t = 0; t < nthreads; ++t) s += pf[size_t(t) * dim + d];
            flips[d] = s;
        }
        // Flat pair table (pool slots), hardest fifth by |exact margin|.
        std::vector<float> ad;
        for (uint32_t qi = 0; qi < nq; ++qi)
            for (uint32_t a = 0; a < TOPP; ++a)
                for (uint32_t b = a + 1; b < TOPP; ++b) {
                    const uint32_t ja = top_of[qi][a], jb = top_of[qi][b];
                    pq.push_back(qi);
                    pja.push_back(ja);
                    pjb.push_back(jb);
                    psi.push_back(uint32_t(slot_of[gt.ids[size_t(qi) * gt.k + ja]]));
                    psj.push_back(uint32_t(slot_of[gt.ids[size_t(qi) * gt.k + jb]]));
                    const float de = l2_pool(&q[size_t(qi) * dim], &pool[size_t(psi.back()) * dim], dim) -
                                      l2_pool(&q[size_t(qi) * dim], &pool[size_t(psj.back()) * dim], dim);
                    pdelta.push_back(de);
                    ad.push_back(std::fabs(de));
                }
        std::vector<float> sorted_ad(ad);
        std::sort(sorted_ad.begin(), sorted_ad.end());
        const float thr = sorted_ad[size_t(sorted_ad.size() / 5)];
        phard.resize(ad.size());
        for (size_t i = 0; i < ad.size(); ++i) phard[i] = ad[i] <= thr;
    }
    const size_t npairs = pq.size();

    // ---- Dimension orders ----
    auto order_by = [&](const std::vector<float>& key_desc) {
        std::vector<uint32_t> o(dim);
        for (uint32_t d = 0; d < dim; ++d) o[d] = d;
        std::stable_sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return key_desc[a] > key_desc[b]; });
        return o;
    };
    std::vector<float> fkey(dim);
    for (uint32_t d = 0; d < dim; ++d) fkey[d] = float(flips[d]);
    const std::vector<uint32_t> ord_secmom = order_by(secmom), ord_discrim = order_by(fkey);
    auto kept_set = [&](const std::vector<uint32_t>& ord, uint32_t k) {
        std::vector<uint32_t> s(ord.begin(), ord.begin() + k);
        std::sort(s.begin(), s.end());
        return s;
    };
    {
        double top8 = 0, all = 0;
        for (uint32_t d = 0; d < dim; ++d) all += flips[d];
        for (uint32_t i = 0; i < 8; ++i) top8 += flips[ord_discrim[dim - 1 - i]];
        printf("# discrim: %zu pairs; total flips %e; 8 most fragile dims carry %.1f %% of them\n",
               npairs, all, 100.0 * top8 / all);
        size_t ov = 0;
        std::vector<uint8_t> in(dim);
        for (uint32_t i = 0; i < 512; ++i) in[ord_secmom[i]] = 1;
        for (uint32_t i = 0; i < 512; ++i) ov += in[ord_discrim[i]];
        printf("# rule overlap at k=512: %zu dims\n", ov);
    }

    // ---- Fits: 6 bit widths x 2 policies on all 768 dims ----
    const uint32_t bitsv[] = {2, 3, 4, 5, 6, 8};
    const char* polname[] = {"uniform", "shape"};
    std::vector<std::unique_ptr<ScalarLloydMaxQuantizer>> fits;
    for (uint32_t b = 0; b < 6; ++b)
        for (uint32_t p = 0; p < 2; ++p) {
            auto fq = std::make_unique<ScalarLloydMaxQuantizer>(MetricKind::L2Sq, dim, uint8_t(bitsv[b]));
            fq->set_train_threads(nthreads);
            if (fa > 0 && (uint32_t(atoi(argv[fa + 2])) != bitsv[b] || strcmp(argv[fa + 3], polname[p]) != 0)) {
                // --full: only the requested fit is trained; the rest stay empty
                fits.push_back(std::move(fq));
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (p == 0) fq->train_uniform(train.data(), ntr);
            else fq->train_shape(train.data(), ntr);
            fprintf(stderr, "fit %-7s %u-bit: %.1fs\n", polname[p], bitsv[b],
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            fits.push_back(std::move(fq));
        }
    auto decode_pool = [&](uint32_t fi) {
        const ScalarLloydMaxQuantizer& fq = *fits[fi];
        const uint32_t K = fq.K();
        std::vector<float> dec(size_t(npool) * dim);
        par(npool, nthreads, [&](uint64_t i) {
            const float* x = &pool[size_t(i) * dim];
            float* o = &dec[size_t(i) * dim];
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t idx = nearest(fq.bounds() + size_t(d) * (K - 1), K - 1, x[d]);
                o[d] = fq.levels()[size_t(d) * K + idx];
            }
        });
        return dec;
    };
    std::vector<std::vector<float>> dec(12);

    // ---- Grid evaluation (containment bound) ----
    const uint32_t klist[] = {768, 640, 512, 448, 384, 320, 256, 192};
    auto eval = [&](const char* rule, const std::vector<uint32_t>& S, uint32_t fi, uint32_t bits) {
        const std::vector<float>& dv = dec[fi];
        const uint32_t k = uint32_t(S.size());
        std::vector<double> rz(nq), re(nq);
        std::vector<float> qdist(size_t(nq) * gt.k);
        par(nq, nthreads, [&](uint64_t qi) {
            const float* qv = &q[size_t(qi) * dim];
            Top tz, te;
            for (uint32_t j = 0; j < gt.k; ++j) {
                const uint32_t s = uint32_t(slot_of[gt.ids[size_t(qi) * gt.k + j]]);
                double dz = 0, xs2 = 0;
                for (uint32_t t = 0; t < k; ++t) {
                    const uint32_t d = S[t];
                    const float dd = qv[d] - dv[size_t(s) * dim + d];
                    dz += double(dd) * dd;
                    xs2 += double(pool[size_t(s) * dim + d]) * pool[size_t(s) * dim + d];
                }
                const float dr = float(dz), de = float(dz + double(pool_e[s]) - xs2);
                qdist[size_t(qi) * gt.k + j] = dr;
                tz.offer(dr, pool_ids[s]);
                te.offer(de, pool_ids[s]);
            }
            uint32_t hz = 0, he = 0;
            for (uint32_t a = 0; a < KREC; ++a)
                for (uint32_t b = 0; b < KREC; ++b) {
                    hz += tz.id[a] == gt.ids[size_t(qi) * gt.k + b];
                    he += te.id[a] == gt.ids[size_t(qi) * gt.k + b];
                }
            rz[qi] = double(hz) / KREC;
            re[qi] = double(he) / KREC;
        });
        // reconstruction error over the pool (zeros on dropped dims)
        std::atomic<double> rsum{0.0};
        par(npool, nthreads, [&](uint64_t i) {
            const float* x = &pool[size_t(i) * dim];
            double e = double(pool_e[i]);
            for (uint32_t t = 0; t < k; ++t) {
                const uint32_t d = S[t];
                const float dd = x[d] - dv[size_t(i) * dim + d];
                e += double(dd) * dd - double(x[d]) * x[d];
            }
            double cur = rsum.load();
            while (!rsum.compare_exchange_weak(cur, cur + e)) {}
        });
        const double recon_l2 = rsum.load() / double(npool);
        uint64_t fa_ = 0, fh = 0, nh = 0;
        for (size_t p = 0; p < npairs; ++p) {
            const uint32_t qi = pq[p];
            const float de = pdelta[p];
            const float dqq = qdist[size_t(qi) * gt.k + pja[p]] - qdist[size_t(qi) * gt.k + pjb[p]];
            const bool flip = (de > 0) != (dqq > 0);
            fa_ += flip;
            if (phard[p]) { ++nh; fh += flip; }
        }
        double sez, see;
        const double mz = mean_se(rz, sez), me = mean_se(re, see);
        printf("%s\t%u\t%u\t%s\t%u\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.4f\t%.4f\n", rule, k, bits,
               fi % 2 ? "shape" : "uniform", k * bits / 8, mz, sez, me, see,
               recon_l2, double(fa_) / double(npairs), nh ? double(fh) / double(nh) : 0.0);
    };
    if (fa < 0) {
        printf("# rule\tk\tbits\tpolicy\tbytes\trecall_z\tse_z\trecall_E\tse_E\trecon_l2\tflip_all\tflip_hard5\n");
        for (uint32_t b = 0; b < 6; ++b)
            for (uint32_t p = 0; p < 2; ++p) {
                const uint32_t fi = 2 * b + p;
                dec[fi] = decode_pool(fi);
                for (const uint32_t k : klist) {
                    eval("secmom", kept_set(ord_secmom, k), fi, bitsv[b]);
                    eval("discrim", kept_set(ord_discrim, k), fi, bitsv[b]);
                }
                dec[fi].clear();
                dec[fi].shrink_to_fit();
            }
        return 0;
    }

    // ---- Full decoded ranking over all rows for one config ----
    const uint32_t fk = uint32_t(atoi(argv[fa + 1])), fb = uint32_t(atoi(argv[fa + 2]));
    const char* fpol = argv[fa + 3];
    const bool fshape = !strcmp(fpol, "shape");
    const bool fdisc = !strcmp(argv[fa + 4], "discrim");
    const std::vector<uint32_t> S = kept_set(fdisc ? ord_discrim : ord_secmom, fk);
    uint32_t fi = 0;
    for (uint32_t b = 0; b < 6; ++b)
        if (bitsv[b] == fb) fi = 2 * b + (fshape ? 1 : 0);
    const ScalarLloydMaxQuantizer& fq = *fits[fi];
    const uint32_t K = fq.K();
    {
        std::vector<std::vector<Top>> tops(nthreads, std::vector<Top>(nq));
        std::vector<float> dists(size_t(nthreads) * 16384);
        std::vector<float> qS(size_t(nq) * fk);
        for (uint32_t qi = 0; qi < nq; ++qi)
            for (uint32_t t = 0; t < fk; ++t) qS[size_t(qi) * fk + t] = q[size_t(qi) * dim + S[t]];
        const uint32_t per = (nq + nthreads - 1) / nthreads;
        Header h;
        open_fbin(h, argv[1]);
        const uint32_t R = 16384;
        std::vector<float> buf(size_t(R) * dim), decr(size_t(R) * fk);
        uint64_t row = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (row < h.n) {
            const uint32_t rows = uint32_t(std::min<uint64_t>(R, h.n - row));
            if (fread(buf.data(), 4, size_t(rows) * dim, h.f) != size_t(rows) * dim) die("short base");
            par(rows, nthreads, [&](uint64_t r) {
                const float* x = &buf[size_t(r) * dim];
                float* o = &decr[size_t(r) * fk];
                for (uint32_t t = 0; t < fk; ++t) {
                    const uint32_t d = S[t];
                    o[t] = fq.levels()[size_t(d) * K + nearest(fq.bounds() + size_t(d) * (K - 1), K - 1, x[d])];
                }
            });
            std::vector<std::thread> ts;
            for (uint32_t t = 0; t < nthreads; ++t) {
                const uint32_t q0 = t * per, q1 = std::min(nq, q0 + per);
                if (q0 >= q1) break;
                ts.emplace_back([&, t, q0, q1] {
                    float* my = &dists[size_t(t) * R];
                    for (uint32_t qi = q0; qi < q1; ++qi) {
                        sextant::simd::l2sq_f32_batch(&qS[size_t(qi) * fk], decr.data(), rows, fk, my);
                        Top& top = tops[t][qi];
                        for (uint32_t r = 0; r < rows; ++r) top.offer(my[r], uint32_t(row + r));
                    }
                });
            }
            for (auto& th : ts) th.join();
            row += rows;
        }
        fclose(h.f);
        std::vector<double> rz(nq);
        for (uint32_t qi = 0; qi < nq; ++qi) {
            const Top& top = tops[qi / per][qi];
            uint32_t hz = 0;
            for (uint32_t a = 0; a < KREC; ++a)
                for (uint32_t b = 0; b < KREC; ++b) hz += top.id[a] == gt.ids[size_t(qi) * gt.k + b];
            rz[qi] = double(hz) / KREC;
        }
        double se;
        const double m = mean_se(rz, se);
        printf("FULL\t%s\tk=%u\t%u-bit\t%s\tbytes=%u\trecall@10=%.4f\tse=%.4f\t%.0fs\n", argv[fa + 4], fk, fb,
               fpol, fk * fb / 8, m, se,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return 0;
}
