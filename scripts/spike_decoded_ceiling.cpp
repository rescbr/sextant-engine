// spike_decoded_ceiling: decoded-ranking recall@10 CEILING of a BUILT TREE.
//
// Ranks every row of the corpus by exact L2² between the query and the
// tree's RECONSTRUCTION (decode of the stored code — the fetch_vector path,
// replayed through TreeSource in row-id order; no decoded .fbin is written)
// and grades the top-10 against exact f32 ground truth. This is the best any
// scan / rerank that never consults the originals can do for this tree: the
// per-family number behind docs/quantizer-selection.md's "ceiling recall@10"
// (there measured for uniform rulers by spike_bits_elbow; here for the tree
// as actually built, local families included).
//
// usage: spike_decoded_ceiling <tree> <query.fbin> <gt.gtmm> [threads=16] [chunk=4096]
#include "tree_source.hpp"
#include "tree/ivf_tree_index.hpp"
#include "sextant/ground_truth.hpp"
#include "simd/simd_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: spike_decoded_ceiling <tree> <query.fbin> <gt.gtmm> [threads] [chunk]\n");
        return 1;
    }
    const uint32_t nthreads = argc > 4 ? uint32_t(atoi(argv[4])) : 16;
    const uint32_t chunk_rows = argc > 5 ? uint32_t(atoi(argv[5])) : 4096;

    auto idx = sextant::tree::IVFTreeIndex::open(argv[1]);
    sextant::TreeSource src(*idx, chunk_rows);
    const uint32_t dim = idx->dim();
    const uint64_t n = idx->n_vectors();

    std::vector<float> q;
    uint32_t nq = 0;
    {
        std::ifstream f(argv[2], std::ios::binary);
        uint32_t hdr[2];
        f.read(reinterpret_cast<char*>(hdr), 8);
        nq = hdr[0];
        if (hdr[1] != dim) { std::fprintf(stderr, "query dim %u != tree dim %u\n", hdr[1], dim); return 1; }
        q.resize(size_t(nq) * dim);
        f.read(reinterpret_cast<char*>(q.data()), std::streamsize(q.size()) * 4);
        if (!f) { std::fprintf(stderr, "short query file\n"); return 1; }
    }
    const auto gt = sextant::GroundTruth::load(argv[3]);
    if (gt.n() != nq) { std::fprintf(stderr, "gt n %u != nq %u\n", gt.n(), nq); return 1; }
    constexpr uint32_t K = 10;

    // Per-thread top-K for its query block: dist[K], id[K] (worst last).
    struct Top {
        float d[K];
        uint32_t id[K];
        uint32_t cnt = 0;
        void offer(float nd, uint32_t nid) {
            if (cnt == K && nd >= d[K - 1]) return;
            uint32_t p = cnt < K ? cnt++ : K - 1;
            while (p > 0 && d[p - 1] > nd) { d[p] = d[p - 1]; id[p] = id[p - 1]; --p; }
            d[p] = nd; id[p] = nid;
        }
    };
    std::vector<std::vector<Top>> tops(nthreads, std::vector<Top>(nq));
    std::vector<float> dists(size_t(nthreads) * chunk_rows);  // per-thread scratch
    const uint32_t per = (nq + nthreads - 1) / nthreads;  // queries per thread

    sextant::Chunk chunk;
    uint64_t row0 = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (src.next(chunk)) {
        const uint32_t rows = chunk.count;
        const float* vecs = chunk.vectors;
        std::vector<std::thread> ts;
        // Query blocks: each thread scans the WHOLE chunk for its queries.
        for (uint32_t t = 0; t < nthreads; ++t) {
            const uint32_t q0 = t * per, q1 = std::min(nq, q0 + per);
            if (q0 >= q1) break;
            ts.emplace_back([&, t, q0, q1] {
                float* my = &dists[size_t(t) * chunk_rows];
                for (uint32_t qi = q0; qi < q1; ++qi) {
                    sextant::simd::l2sq_f32_batch(&q[size_t(qi) * dim], vecs, rows, dim, my);
                    Top& top = tops[t][qi];
                    for (uint32_t r = 0; r < rows; ++r) top.offer(my[r], uint32_t(row0 + r));
                }
            });
        }
        for (auto& th : ts) th.join();
        row0 += rows;
    }

    // Grade: |top-10 ∩ GT top-10| / 10, mean over queries (same definition as tree-search recall@10).
    double sum_recall = 0;
    std::vector<uint32_t> found(nq);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        const Top& top = tops[qi / per][qi];
        uint32_t hit = 0;
        for (uint32_t a = 0; a < top.cnt; ++a)
            for (uint32_t b = 0; b < K; ++b) hit += (top.id[a] == uint32_t(gt.id(qi, b)));
        found[qi] = hit;
        sum_recall += double(hit) / K;
    }
    double mse = 0;
    for (uint32_t qi = 0; qi < nq; ++qi) mse += std::pow(double(found[qi]) / K - sum_recall / nq, 2.0);
    std::printf("tree %s quantizer=%s n=%llu dim=%u nq=%u threads=%u\n", argv[1],
                idx->quantizer_type().c_str(), (unsigned long long)n, dim, nq, nthreads);
    std::printf("decoded-ranking recall@10 ceiling: %.4f  (per-query sd %.4f, se %.4f; %.0f s wall)\n",
                sum_recall / nq, std::sqrt(mse / nq), std::sqrt(mse / nq) / std::sqrt(double(nq)),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
