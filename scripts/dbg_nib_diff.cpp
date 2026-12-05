// Debug tool: quantify decode-noise drift of plane sign codes between a
// static tree and a mutated copy: for common row ids, compare the b1g
// nibbles in treeA vs treeB (debug_leaf_plane_row).
// usage: dbg_nib_diff <treeA> <treeB> <gt.gtmm> [nrows]
#include "tree/ivf_tree_index.hpp"
#include "tree/plane.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace sextant;
using namespace sextant::tree;

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "args: treeA treeB gt.gtmm [nrows]\n");
        return 1;
    }
    const int nrows = argc > 4 ? std::atoi(argv[4]) : 200;
    long long tot_nib = 0, diff_nib = 0, rows = 0, missing = 0;
    uint32_t ngt, k;
    {
        FILE* f = fopen(argv[3], "rb");
        if (!f) return 1;
        uint32_t magic;
        if (fread(&magic, 4, 1, f) != 1) return 1;
        if (fread(&ngt, 4, 1, f) != 1 || fread(&k, 4, 1, f) != 1) return 1;
        fclose(f);
    }
    auto A = IVFTreeIndex::open(argv[1], 0, 0, 0, false);
    auto B = IVFTreeIndex::open(argv[2], 0, 0, 0, false);
    const uint32_t R = A->plane()->meta().rank;
    const uint32_t ng = R / 4;
    // treeA is the v1 (blob) static tree: whole plane extent + per-row
    // nibbles through PlaneIndex::debug_row_nibs.
    auto blobA = A->debug_plane_extent();
    const auto pA = PlaneIndex::parse(
        reinterpret_cast<const uint8_t*>(blobA.data()), blobA.size());
    if (!pA) { printf("BLOB PARSE FAILED\n"); return 2; }
    {
        std::vector<uint32_t> lc(A->n_leaves());
        for (uint32_t l = 0; l < lc.size(); ++l)
            lc[l] = A->debug_leaf_count(l);
        pA->bind(lc);
    }
    std::vector<uint8_t> ga(ng), gb(ng);
    // Sample row ids directly from treeA's leaves.
    const uint32_t n_leaves = A->n_leaves();
    const auto rids0 = A->debug_leaf_row_ids(0);
    printf("leaf0 row_ids: %zu\n", rids0.size());
    for (uint32_t l = 0; l < n_leaves && rows < nrows; l += 7) {
        const auto rids = A->debug_leaf_row_ids(l);
        for (size_t i = 0; i < rids.size() && rows < nrows;
             i += std::max<size_t>(1, rids.size() / 3)) {
            uint32_t sa = 0, sb = 0;
            const int64_t la = A->debug_find_row(rids[i], &sa);
            const int64_t lb = B->debug_find_row(rids[i], &sb);
            if (la < 0 || lb < 0) { ++missing;
                if (missing < 4) printf("find_row fail %lld %lld\n",
                                        (long long)la, (long long)lb);
                continue; }
            if (!pA->debug_row_nibs(reinterpret_cast<const uint8_t*>(blobA.data()), blobA.size(),
                                    static_cast<uint32_t>(la), sa,
                                    ga.data())) {
                if (rows < 3) printf("row_nibs A false leaf %lld slot %u\n",
                                     (long long)la, sa);
                continue;
            }
            if (!B->debug_leaf_plane_row(static_cast<uint32_t>(lb), sb,
                                         gb.data())) {
                if (rows < 3) printf("row_nibs B false leaf %lld slot %u\n",
                                     (long long)lb, sb);
                continue;
            }
            ++rows;
            for (uint32_t g = 0; g < ng; ++g) {
                const uint8_t d =
                    static_cast<uint8_t>((ga[g] ^ gb[g]) & 0xF);
                tot_nib += 4;
                diff_nib += __builtin_popcount(d);
            }
        }
    }
    printf("rows=%lld missing=%lld nibble-bit mismatch %.4f%%\n", rows,
           missing, tot_nib ? 100.0 * diff_nib / tot_nib : -1.0);
    return 0;
}
