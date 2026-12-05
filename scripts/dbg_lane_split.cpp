// Debug tool: per-leaf max score split by lane cohort (original slots vs
// appended slots) for a fixed query set, on a v2-layout (mutated) tree.
// For each query: build the b1 f32 LUT, score every row of every leaf
// via its stored nibbles, and report per leaf: max over "old" lanes
// (slot < cut), max over "new" lanes (slot >= cut), plus the same sums
// (mean row score) per cohort. Cut = the STATIC tree's member count for
// that leaf id (passed as a third tree argument).
//
// usage: dbg_lane_split <mut_tree> <static_tree> <query.fbin> <gt.gtmm>
//                    [nq] [out]
#include "tree/ivf_tree_index.hpp"
#include "tree/plane.hpp"
#include "tree/tree_nodes.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr,
                "args: mut_tree static_tree query.fbin gt.gtmm [nq] [out]\n");
        return 1;
    }
    const uint32_t nq_max = argc > 5
        ? static_cast<uint32_t>(std::atoi(argv[5])) : 200;
    const char* out_path = argc > 6 ? argv[6] : nullptr;

    std::vector<float> qs; uint32_t nq_file, dim;
    read_fbin(argv[3], qs, nq_file, dim);
    uint32_t ngt = 0, k_gt = 0;
    {
        FILE* f = fopen(argv[4], "rb");
        if (!f) return 1;
        uint32_t magic;
        if (fread(&magic, 4, 1, f) != 1) return 1;
        if (fread(&ngt, 4, 1, f) != 1 || fread(&k_gt, 4, 1, f) != 1) return 1;
        fclose(f);
    }
    const uint32_t nq = std::min(nq_max, ngt);

    auto idx = IVFTreeIndex::open(argv[1], 0, 0, 0, false);
    std::unique_ptr<IVFTreeIndex> sitp;
    const bool no_cut = std::strcmp(argv[2], "NONE") == 0;
    if (!no_cut) sitp = IVFTreeIndex::open(argv[2], 0, 0, 0, false);
    const IVFTreeIndex* sit = sitp.get();
    const PlaneIndex* plane = idx->plane();
    const uint32_t n_leaves = idx->n_leaves();
    const uint32_t R = plane->meta().rank;
    const uint32_t SEG = R / 4;
    std::vector<uint32_t> cut(n_leaves);
    for (uint32_t l = 0; l < n_leaves; ++l)
        cut[l] = no_cut ? 0u : sit->debug_leaf_count(l);

    // Per-leaf cached nibbles (rows x SEG).
    std::vector<std::vector<uint8_t>> nib(n_leaves);
    std::vector<uint32_t> cnt(n_leaves);
    for (uint32_t l = 0; l < n_leaves; ++l) {
        cnt[l] = idx->debug_leaf_count(l);
        nib[l].resize(static_cast<size_t>(cnt[l]) * SEG);
        // One extent read per leaf; extract all rows' nibble groups
        // (same interleave as IVFTreeIndex::debug_leaf_plane_row).
        idx->debug_with_leaf(l, [&](const uint8_t* lp) {
            if (lp == nullptr) return;
            auto* lh = reinterpret_cast<const TreeLeafHeader*>(lp);
            if (lh->plane_offset == 0) return;
            const uint32_t bb = plane->debug_block_bytes();
            for (uint32_t s = 0; s < cnt[l]; ++s) {
                const uint32_t block = s / 32, lane = s % 32;
                const uint8_t* blk = lp + lh->plane_offset +
                    static_cast<uint64_t>(block) * bb;
                const uint8_t nbi = static_cast<uint8_t>(lane % 16);
                const bool hi = lane >= 16;
                uint8_t* out = &nib[l][static_cast<size_t>(s) * SEG];
                for (uint32_t g = 0; g < SEG; ++g) {
                    const uint8_t b = blk[g * 16 + nbi];
                    out[g] = hi ? static_cast<uint8_t>(b >> 4)
                                : static_cast<uint8_t>(b & 0x0Fu);
                }
            }
        });
    }

    std::atomic<uint32_t> next_q{0};
    // Aggregates per leaf: max_old, max_new (mean over queries), and
    // mean-of-rows per cohort.
    std::vector<double> acc(8 * n_leaves, 0.0);
    auto worker = [&](uint32_t) {
        std::vector<float> pr(R), lut(SEG * 16);
        for (;;) {
            const uint32_t qi = next_q.fetch_add(1);
            if (qi >= nq) return;
            plane->project_query(&qs[static_cast<size_t>(qi) * dim],
                                 pr.data());
            plane->build_b1_lut(pr.data(), lut.data());
            const bool dump = qi == 0;
            if (dump) {
                printf("q0: ");
                for (uint32_t g = 0; g < 4; ++g) {
                    for (uint32_t c = 0; c < 16; ++c)
                        printf("%.4f ", lut[g * 16 + c]);
                    printf("| ");
                }
                printf("\n");
            }
            for (uint32_t l = 0; l < n_leaves; ++l) {
                float mo = 0, mn = 0, so = 0, sn = 0;
                for (uint32_t s = 0; s < cnt[l]; ++s) {
                    float sc = 0;
                    const uint8_t* row =
                        &nib[l][static_cast<size_t>(s) * SEG];
                    for (uint32_t g = 0; g < SEG; ++g)
                        sc += lut[static_cast<size_t>(g) * 16 + (row[g] & 0xF)];
                    if (s < cut[l]) { mo = std::max(mo, sc); so += sc; }
                    else { mn = std::max(mn, sc); sn += sc; }
                }
                double* a = &acc[static_cast<size_t>(l) * 8];
                if (dump && l == 0) {
                    // argmax rows per cohort, nibbles of the winner
                    uint32_t so_arg = 0, sn_arg = 0;
                    float bo = -1e30f, bn = -1e30f;
                    for (uint32_t s2 = 0; s2 < cnt[l]; ++s2) {
                        float sc2 = 0;
                        const uint8_t* row2 =
                            &nib[l][static_cast<size_t>(s2) * SEG];
                        for (uint32_t g = 0; g < SEG; ++g)
                            sc2 += lut[g * 16 + (row2[g] & 0xF)];
                        if (s2 < cut[l]) { if (sc2 > bo) { bo = sc2; so_arg = s2; } }
                        else if (sc2 > bn) { bn = sc2; sn_arg = s2; }
                    }
                    printf("q0 leaf0: maxold %.4f (slot %u) maxnew %.4f (slot %u)\n",
                           bo, so_arg, bn, sn_arg);
                    printf("  old winner nib:");
                    for (uint32_t g = 0; g < 16; ++g)
                        printf(" %01x", nib[l][static_cast<size_t>(so_arg) * SEG + g]);
                    printf("\n  new winner nib:");
                    for (uint32_t g = 0; g < 16; ++g)
                        printf(" %01x", nib[l][static_cast<size_t>(sn_arg) * SEG + g]);
                    printf("\n  nib popcount mean old:");
                    double pc = 0;
                    for (uint32_t s2 = 0; s2 < cut[l]; ++s2)
                        for (uint32_t g = 0; g < SEG; ++g)
                            pc += __builtin_popcount(
                                nib[l][static_cast<size_t>(s2) * SEG + g]);
                    printf(" %.3f/4\n", pc / (static_cast<double>(cut[l]) * SEG));
                    pc = 0;
                    for (uint32_t s2 = cut[l]; s2 < cnt[l]; ++s2)
                        for (uint32_t g = 0; g < SEG; ++g)
                            pc += __builtin_popcount(
                                nib[l][static_cast<size_t>(s2) * SEG + g]);
                    printf("  nib popcount mean new: %.3f/4\n",
                           pc / (static_cast<double>(cnt[l] - cut[l]) * SEG));
                }
                a[0] += mo; a[1] += mn;
                a[2] += cnt[l] > cut[l] && cut[l] > 0 ? so / cut[l] : 0;
                a[3] += cnt[l] > cut[l] ? sn / (cnt[l] - cut[l]) : 0;
                a[4] += 1.0;
            }
        }
    };
    const uint32_t T = std::min(8u, std::thread::hardware_concurrency());
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < T; ++t) ts.emplace_back(worker, t);
    for (auto& th : ts) th.join();

    printf("leaves=%u queries=%u\n", n_leaves, nq);
    double sum_mo = 0, sum_mn = 0, sum_so = 0, sum_sn = 0;
    uint32_t nl = 0;
    for (uint32_t l = 0; l < n_leaves; ++l) {
        const double* a = &acc[static_cast<size_t>(l) * 8];
        if (a[4] == 0 || (cnt[l] <= cut[l] && cut[l] > 0)) continue;
        ++nl;
        const double mo = a[0] / a[4], mn = a[1] / a[4];
        const double so = a[2] / a[4], sn = a[3] / a[4];
        sum_mo += mo; sum_mn += mn; sum_so += so; sum_sn += sn;
    }
    printf("mean over %u split leaves:\n", nl);
    printf("  max(old lanes) = %.4f   max(new lanes) = %.4f  (%.4f)\n",
           sum_mo / nl, sum_mn / nl, sum_mn / sum_mo);
    printf("  mean(old rows) = %.1f   mean(new rows) = %.1f  (%.3f)\n",
           sum_so / nl, sum_sn / nl, sum_sn / sum_so);

    if (out_path) {
        FILE* f = fopen(out_path, "w");
        for (uint32_t l = 0; l < n_leaves; ++l) {
            const double* a = &acc[static_cast<size_t>(l) * 8];
            if (a[4] == 0) continue;
            fprintf(f, "%u %u %u %.4f %.4f %.5f %.5f\n", l, cut[l], cnt[l],
                    a[0] / a[4], a[1] / a[4], a[2] / a[4], a[3] / a[4]);
        }
        fclose(f);
    }
    return 0;
}
