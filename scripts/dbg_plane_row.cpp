// Debug tool: verify appended insert plane rows (b1g) match a fresh
// re-encoding of the same vector, and that projection constants are
// identical to the build-time writer's.
// usage: dbg_plane_row <tree> <fbin> <abs_row_id> <base_row_id> [count]
#include "tree/ivf_tree_index.hpp"
#include "tree/ivf_tree_mutate.hpp"
#include "tree/plane.hpp"
#include "sextant/error.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace sextant;
using namespace sextant::tree;

static void read_fbin(const char* p, std::vector<float>& v, uint32_t& n,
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

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "args: tree fbin row_id base [n]\n"); return 1; }
    std::vector<float> vecs; uint32_t n, dim;
    read_fbin(argv[2], vecs, n, dim);
    const RowId want0 = std::atoll(argv[3]);
    const RowId base = std::atoll(argv[4]);
    const int ncheck = argc > 5 ? std::atoi(argv[5]) : 5;
    auto idx = IVFTreeIndex::open(argv[1], 0, 0, 0, false);
    if (!idx->has_plane()) { printf("NO PLANE\n"); return 2; }
    PlaneWriter pw;
    pw.adopt(*idx->plane());
    const uint32_t R = idx->plane()->meta().rank;
    std::vector<float> pr(R);
    std::vector<uint8_t> exp(R / 4), got(R / 4);
    int matched = 0, checked = 0;
    for (int i = 0; i < ncheck; ++i) {
        const RowId rid = want0 + i;
        uint32_t slot = 0;
        const int64_t leaf = idx->debug_find_row(rid, &slot);
        if (leaf < 0) { printf("row %lld not found\n", (long long)rid); continue; }
        pw.project(vecs.data() + static_cast<size_t>(rid - base) * dim,
                   pr.data());
        pw.encode_nibs(pr.data(), exp.data());
        if (!idx->debug_leaf_plane_row(static_cast<uint32_t>(leaf), slot,
                                       got.data())) {
            printf("row %lld: leaf %lld slot %u: NO PLANE ROWS\n",
                   (long long)rid, (long long)leaf, slot);
            continue;
        }
        ++checked;
        if (std::memcmp(exp.data(), got.data(), R / 4) == 0) ++matched;
        else {
            printf("row %lld leaf %lld slot %u MISMATCH. exp:", (long long)rid,
                   (long long)leaf, slot);
            for (uint32_t g = 0; g < 8; ++g) printf(" %02x", exp[g]);
            printf(" got:");
            for (uint32_t g = 0; g < 8; ++g) printf(" %02x", got[g]);
            printf("\n");
        }
    }
    printf("matched %d / %d checked\n", matched, checked);
    return matched == checked ? 0 : 3;
}
