// hist_merge: add corpora to an SQGH marginal histogram on the histogram's
// OWN binning (the index's fixed edges; out-of-range values clamp into the
// edge bins, exactly as an ingest-time accumulator does). The D.7 tree
// confirmation: G_AB is fitted from H_A + H_B without ever touching B's rows
// again.
//
// usage: hist_merge <out.sqgh> <A.sqgh> [<B.fbin> [repeat]]...
//   repeat: fold B's rows this many times (a histogram stands for a wave of
//           any size; repeat = wave rows / file rows)
#include "../src/quant/histogram_accumulator.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace sextant;

int main(int argc, char** argv) {
    if (argc < 5 || argc % 2 == 0) {  // out, A, then (file, repeat) pairs
        std::fprintf(stderr, "usage: %s <out.sqgh> <A.sqgh> [<B.fbin> [repeat]]...\n", argv[0]);
        return 1;
    }
    HistogramAccumulator h = HistogramAccumulator::load(argv[2]);
    std::fprintf(stderr, "loaded %s: %u dims x %u bins, %lld rows\n", argv[2], h.dim(), h.bins(),
                 (long long)h.total());
    for (int i = 3; i + 1 < argc; i += 2) {
        const int repeat = std::atoi(argv[i + 1]);
        if (repeat < 1) { std::fprintf(stderr, "repeat must be >= 1\n"); return 1; }
        FILE* f = std::fopen(argv[i], "rb");
        if (!f) { std::fprintf(stderr, "open %s failed\n", argv[i]); return 1; }
        uint32_t hdr[2];
        if (std::fread(hdr, 4, 2, f) != 2) { std::fprintf(stderr, "short header\n"); return 1; }
        if (hdr[1] != h.dim()) { std::fprintf(stderr, "dim mismatch\n"); return 1; }
        const uint32_t n = hdr[0], dim = hdr[1], R = 16384;
        std::vector<float> buf(size_t(R) * dim);
        uint64_t rows = 0;
        while (rows < n) {
            const uint32_t m = uint32_t(std::min<uint64_t>(R, n - rows));
            if (std::fread(buf.data(), 4, size_t(m) * dim, f) != size_t(m) * dim) {
                std::fprintf(stderr, "short file\n");
                return 1;
            }
            for (int r = 0; r < repeat; ++r) h.add_block(buf.data(), m, 16);
            rows += m;
        }
        std::fclose(f);
        std::fprintf(stderr, "added %s x%d (%u rows)\n", argv[i], repeat, n);
    }
    h.save(argv[1]);
    std::fprintf(stderr, "wrote %s: %lld rows\n", argv[1], (long long)h.total());
    return 0;
}
