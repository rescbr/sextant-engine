// Debug tool: stage-1 routing-plane leaf score / rank dump for a fixed
// query set. For each query, scores every leaf via the plane b1g max
// kernel (scan_leaf_max_u8_at on per-leaf extent blocks, v2 layout
// compatible), sorts leaves by score desc, and reports the RANKS of the
// leaves that hold the query's GT top-10 rows (the "true leaves") —
// i.e. exactly what the f-budget probed-leaf selection sees.
//
// usage: dbg_leaf_rank <tree> <query.fbin> <gt.gtmm> [nq] [out_scores]
// out_scores (optional): one line per leaf, mean score over queries +
// member count, for static-vs-mutated per-leaf comparison.
#include "tree/ivf_tree_index.hpp"
#include "tree/plane.hpp"
#include "tree/tree_nodes.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace sextant;
using namespace sextant::tree;

namespace {

void read_fbin(const char* p, std::vector<float>& v, uint32_t& n,
               uint32_t& d) {
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", p); exit(1); }
    uint32_t h[2];
    if (fread(h, 4, 2, f) != 2) exit(1);
    n = h[0]; d = h[1];
    v.resize(static_cast<size_t>(n) * d);
    if (fread(v.data(), 4, static_cast<size_t>(n) * d, f) !=
        static_cast<size_t>(n) * d) exit(1);
    fclose(f);
}

// GTMM: [magic u32][n u32][k u32][metric u8] + per-query [ids k*i32][dists]
void read_gtmm(const char* p, std::vector<int32_t>& ids, uint32_t& n,
               uint32_t& k) {
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", p); exit(1); }
    uint32_t magic;
    if (fread(&magic, 4, 1, f) != 1 || magic != 0x4D4D5447) {
        fprintf(stderr, "%s: bad GTMM magic\n", p); exit(1);
    }
    if (fread(&n, 4, 1, f) != 1 || fread(&k, 4, 1, f) != 1) exit(1);
    fseek(f, 1, SEEK_CUR);  // metric byte
    ids.resize(static_cast<size_t>(n) * k);
    for (uint32_t qi = 0; qi < n; ++qi) {
        if (fread(&ids[static_cast<size_t>(qi) * k], 4, k, f) != k) exit(1);
        fseek(f, static_cast<long>(k) * 4, SEEK_CUR);  // dists
    }
    fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "args: tree query.fbin gt.gtmm [nq] [out_scores]\n");
        return 1;
    }
    const uint32_t nq_max = argc > 4
        ? static_cast<uint32_t>(std::atoi(argv[4])) : 200;
    const char* scores_out = argc > 5 ? argv[5] : nullptr;

    std::vector<float> qs; uint32_t nq_file, dim;
    read_fbin(argv[2], qs, nq_file, dim);
    std::vector<int32_t> gt; uint32_t ngt, k_gt;
    read_gtmm(argv[3], gt, ngt, k_gt);

    auto idx = IVFTreeIndex::open(argv[1], 0, 0, 0, false);
    if (!idx->has_plane()) { printf("NO PLANE\n"); return 2; }
    const PlaneIndex* plane = idx->plane();
    const uint32_t n_leaves = idx->n_leaves();
    const uint32_t R = plane->meta().rank;
    const uint32_t SEG = R / 4;
    const uint32_t nq = std::min(nq_max, ngt);

    // Leaf member counts + extent pages (the exact probe budget inputs).
    std::vector<uint32_t> counts(n_leaves);
    uint64_t total_pages = 0;
    std::vector<uint64_t> pages(n_leaves);
    {
        const auto info = idx->debug_leaf_info();
        for (uint32_t l = 0;
             l < n_leaves && l < info.size(); ++l) {
            counts[l] = idx->debug_leaf_count(l);
            pages[l] = info[l].pages;
            total_pages += pages[l];
        }
    }

    // v1 (blob) layout: read the whole plane extent and parse it with
    // blocks so scan_leaf_max_u8 (bound offsets) works. v2 (leaf): blocks
    // come from each leaf extent at TreeLeafHeader::plane_offset.
    std::unique_ptr<PlaneIndex> blob_plane;
    io::Buf blob;
    const bool v1 = !plane->v2_layout();
    if (v1) {
        blob = idx->debug_plane_extent();
        blob_plane = PlaneIndex::parse(
            reinterpret_cast<const uint8_t*>(blob.data()), blob.size());
        if (!blob_plane) { printf("BLOB PARSE FAILED\n"); return 2; }
        blob_plane->bind(counts);  // live counts drive the masks
    }


    // GT top-10 true leaves per query (row id -> leaf via debug_find_row).
    std::vector<std::vector<uint32_t>> true_leaves(nq);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        for (uint32_t j = 0; j < k_gt && j < 10; ++j) {
            const RowId rid = gt[static_cast<size_t>(qi) * k_gt + j];
            const int64_t leaf = idx->debug_find_row(rid, nullptr);
            if (leaf >= 0)
                true_leaves[qi].push_back(static_cast<uint32_t>(leaf));
        }
    }

    std::vector<double> mean_score(n_leaves, 0.0);
    double sum_rank = 0, sum_best_rank = 0;
    double sum_row_frac = 0;   // GT top-10 rows located in probed leaves
    uint64_t n_true = 0, n_true_probed = 0, n_true_found = 0;
    const uint32_t probe_rank =
        std::max(1u, static_cast<uint32_t>(0.10 * n_leaves + 0.5));

    std::vector<float> pr(R), seg_min(R), so_scale(1), so_offset(1);
    std::vector<uint8_t> lut8(SEG * 16);
    std::vector<float> scores(n_leaves);
    std::vector<uint32_t> order(n_leaves);

    for (uint32_t qi = 0; qi < nq; ++qi) {
        plane->project_query(&qs[static_cast<size_t>(qi) * dim], pr.data());
        plane->build_b1_lut8(pr.data(), lut8.data(), so_scale.data(),
                             so_offset.data(), seg_min.data());
        for (uint32_t l = 0; l < n_leaves; ++l) {
            float sc = 0;
            if (v1 && blob_plane && counts[l] > 0) {
                sc = blob_plane->scan_leaf_max_u8(l, lut8.data());
            } else {
                idx->debug_with_leaf(l, [&](const uint8_t* lp) {
                    if (lp == nullptr) return;
                    auto* lh = reinterpret_cast<const TreeLeafHeader*>(lp);
                    if (lh->plane_offset == 0 || counts[l] == 0) return;
                    sc = plane->scan_leaf_max_u8_at(
                        l, lp + lh->plane_offset, lut8.data());
                });
            }
            scores[l] = sc;
            mean_score[l] += sc;
        }
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return scores[a] > scores[b];
        });
        std::vector<uint32_t> rank(n_leaves);
        for (uint32_t r = 0; r < n_leaves; ++r) rank[order[r]] = r;
        // Exact probed-leaf set: page-weighted budget, selection order.
        std::vector<uint8_t> probed(n_leaves, 0);
        uint64_t cum = 0;
        for (uint32_t l : order) {
            if (counts[l] == 0) continue;
            probed[l] = 1;
            cum += pages[l];
            if (static_cast<double>(cum) >=
                0.10 * static_cast<double>(total_pages) - 0.5)
                break;
        }
        uint64_t rows_in = 0;
        uint32_t best = n_leaves;
        for (uint32_t l : true_leaves[qi]) {
            ++n_true;
            sum_rank += rank[l];
            best = std::min(best, rank[l]);
            if (rank[l] < probe_rank) ++n_true_probed;
            if (probed[l]) ++rows_in;
        }
        sum_row_frac += static_cast<double>(rows_in) /
            static_cast<double>(true_leaves[qi].size());
        if (!true_leaves[qi].empty()) {
            ++n_true_found;
            sum_best_rank += best;
        }
    }

    printf("tree=%s leaves=%u queries=%u probe_rank(f=0.1)=%u\n", argv[1],
           n_leaves, nq, probe_rank);
    printf("GT top-10 rows in probed leaves: %.3f\n",
           sum_row_frac / nq);
    printf("true-leaf mean rank:       %.1f\n",
           n_true ? sum_rank / n_true : -1.0);
    printf("best true-leaf rank mean:  %.1f (queries with GT in tree: %llu)\n",
           n_true_found ? sum_best_rank / n_true_found : -1.0,
           (unsigned long long)n_true_found);
    printf("true leaves probed:        %llu / %llu (%.3f)\n",
           (unsigned long long)n_true_probed, (unsigned long long)n_true,
           n_true ? static_cast<double>(n_true_probed) / n_true : 0.0);

    if (scores_out) {
        FILE* f = fopen(scores_out, "w");
        for (uint32_t l = 0; l < n_leaves; ++l)
            fprintf(f, "%u %u %.2f\n", l, counts[l], mean_score[l] / nq);
        fclose(f);
    }
    return 0;
}
