// test_quantizer_families.cpp — one build+search+recall pass per
// quantizer family, on the committed mini10k fixture (datasets/).
//
// Motivation: three bugs found by hand that per-family coverage would have
// caught mechanically — the LeafFilterLayout hardcoded global-PQ offsets
// (wrong rowids for scalar/local filtered scans), LocalPqCoder::rerank's
// fixed 64-byte code buffer (stack overflow for m4 > 128, i.e. the DEFAULT
// m4 = dim/4 on dim > 512), and the signed-narrowing LUT saturation.
//
// Recall floors are calibrated on mini10k (10K x 768, k_root=8, np=8 =
// probe-all, W=1000) with margin; they are regressions tripwires, not
// quality claims. Reference measurements at calibration time:
//   pq             0.699   local_scalar   0.946

#include <gtest/gtest.h>

#include "tree/ivf_tree_index.hpp"

#include "fbin_source.hpp"
#include "quant/scalar_lloydmax_quantizer.hpp"
#include "quant/moment_accumulator.hpp"
#include "quant/histogram_accumulator.hpp"
#include "quant/pq_quantizer.hpp"
#include "tree/coders/coder_factory.hpp"
#include "sextant/config.hpp"
#include "sextant/engine_trace.hpp"
#include "sextant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace sextant::tree {
namespace {

// ---------------------------------------------------------------------------
// Fixtures: datasets/mini10k (committed; see datasets/README.md)
// ---------------------------------------------------------------------------

std::string datasets_dir() {
    namespace fs = std::filesystem;
    if (const char* env = std::getenv("SEXTANT_DATASETS"); env && *env)
        return env;
    const fs::path candidates[] = {
        fs::path("datasets"),
        fs::path(SEXTANT_SOURCE_DIR) / "datasets",
    };
    for (const auto& p : candidates)
        if (fs::exists(p / "mini10k_base.fbin")) return p.string();
    return "datasets";
}

struct MiniData {
    std::vector<float> base, query;
    std::vector<std::vector<uint32_t>> gt;  // 1000 x 100 ids
    uint64_t n = 0;
    uint32_t dim = 0, nq = 0;
};

const MiniData& mini() {
    static MiniData d = []() -> MiniData {
        MiniData m;
        auto fail = [](const std::string& what) {
            throw std::runtime_error("mini10k fixture: " + what);
        };
        auto read_fbin = [&fail](const std::string& p, std::vector<float>& out,
                            uint64_t& n, uint32_t& dim) {
            std::ifstream f(p, std::ios::binary);
            if (!f) fail("cannot open " + p);
            uint32_t hdr[2];
            f.read(reinterpret_cast<char*>(hdr), 8);
            n = hdr[0]; dim = hdr[1];
            out.resize(static_cast<size_t>(n) * dim);
            f.read(reinterpret_cast<char*>(out.data()),
                   static_cast<std::streamsize>(out.size() * sizeof(float)));
            if (!f) fail("short read on " + p);
        };
        const std::string dir = datasets_dir();
        uint64_t qn = 0; uint32_t qd = 0;
        read_fbin(dir + "/mini10k_base.fbin", m.base, m.n, m.dim);
        read_fbin(dir + "/mini10k_query.fbin", m.query, qn, qd);
        if (qd != m.dim) fail("dim mismatch");

        // GTMM: [GTMM][nq u32][k u32][metric u8] + per query [ids_k][dists_k]
        std::ifstream g(dir + "/mini10k_gt.gtmm", std::ios::binary);
        if (!g) fail("cannot open gtmm");
        constexpr uint32_t kGtMagic = 0x4D4D5447u;
        uint32_t magic = 0, nq = 0, k = 0;
        g.read(reinterpret_cast<char*>(&magic), 4);
        if (magic != kGtMagic) fail("gt missing GTMM magic");
        g.read(reinterpret_cast<char*>(&nq), 4);
        g.read(reinterpret_cast<char*>(&k), 4);
        char metric = 0; g.read(&metric, 1);
        if (metric != 0) fail("metric must be L2Sq");
        if (nq != qn) fail("nq mismatch");
        m.gt.resize(nq);
        std::vector<uint32_t> row(k);
        for (uint32_t i = 0; i < nq; ++i) {
            g.read(reinterpret_cast<char*>(row.data()),
                   static_cast<std::streamsize>(k * sizeof(uint32_t)));
            m.gt[i].assign(row.begin(), row.end());
            g.seekg(static_cast<std::streamoff>(k) * sizeof(float),
                    std::ios::cur);
        }
        return m;
    }();
    return d;
}

std::string temp_tree() {
    auto tmpl = std::string("/tmp/sextant_qfam_XXXXXX");
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = ::mkstemp(buf.data());
    if (fd == -1) throw std::runtime_error("mkstemp failed");
    ::close(fd);
    ::unlink(buf.data());
    return std::string(buf.data()) + ".tree";
}

// ---------------------------------------------------------------------------
// The per-family pass
// ---------------------------------------------------------------------------

struct FamilySpec {
    const char* quantizer;
    double recall_floor;      // raw scan recall@10 (np=8/W=1000)
    bool supports_delete;     // global pq family only
};

double recall_at_10(const std::vector<Candidate>& res,
                    const std::vector<uint32_t>& gt_row) {
    std::unordered_set<uint32_t> truth(gt_row.begin(), gt_row.begin() + 10);
    uint32_t hits = 0;
    for (uint32_t i = 0; i < res.size() && i < 10; ++i)
        hits += truth.count(static_cast<uint32_t>(res[i].row_id));
    return static_cast<double>(hits) / 10.0;
}

void run_family(const FamilySpec& spec) {
    const bool verbose = getenv("QFAM_VERBOSE") != nullptr;
    const MiniData& m = mini();
    const std::string tree = temp_tree();
    std::filesystem::remove(tree);

    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::L2Sq;
    cfg.params.quantizer_type = spec.quantizer;
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    cfg.k_root = 8;
    cfg.leaf_capacity = 2000;
    cfg.num_threads = 2;
    cfg.adaptive_probe_gap = 0.0f;

    {
        FbinSource s(datasets_dir() + "/mini10k_base.fbin");
        auto br = IVFTreeIndex::build_streaming_pca(s, tree, cfg);
        (void)br;
    }
    auto idx = IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);
    // Closure replication stores a bounded fraction of vectors in more
    // than one leaf (none on the synthetic clustered fixtures, ~9% here),
    // so the stored slot count exceeds the unique row count a little.
    uint64_t base_live = 0;
    for (const auto& e : idx->debug_leaf_info()) base_live += e.count;
    EXPECT_EQ(idx->n_vectors(), m.n);
    EXPECT_GE(base_live, m.n);
    EXPECT_LE(base_live, m.n + m.n / 8);

    // --- raw scan recall vs GT (np=8 of 8 leaves = probe-all, W=1000) ---
    SearchConfig sc;
    sc.k = 10;
    sc.n_probe = 8;
    sc.fastscan_W = 1000;
    sc.adaptive_probe_gap = 0.0f;
    double raw = 0;
    const uint32_t nq_scored = 100;  // deterministic prefix of the 1000
    for (uint32_t q = 0; q < nq_scored; ++q)
        raw += recall_at_10(idx->search(&m.query[q * m.dim], 10, sc), m.gt[q]);
    raw /= nq_scored;
    if (verbose)
        fprintf(stderr, "[qfam] %-16s raw recall@10 = %.4f (floor %.3f)\n",
                spec.quantizer, raw, spec.recall_floor);
    EXPECT_GE(raw, spec.recall_floor)
        << spec.quantizer << ": raw scan recall regressed";

    // --- rerank must not degrade top-10 membership ---
    sc.rerank = true;
    double rr = 0;
    for (uint32_t q = 0; q < nq_scored; ++q)
        rr += recall_at_10(idx->search(&m.query[q * m.dim], 10, sc), m.gt[q]);
    rr /= nq_scored;
    if (verbose)
        fprintf(stderr, "[qfam] %-16s rerank recall@10 = %.4f\n",
                spec.quantizer, rr);
    EXPECT_GE(rr + 1e-9, raw - 0.02)
        << spec.quantizer << ": rerank degraded results";

    std::filesystem::remove(tree);
}

// ---------------------------------------------------------------------------
// Families
// ---------------------------------------------------------------------------

TEST(QuantizerFamilies, GlobalPq) {
    run_family({"pq", 0.55, true});
}
TEST(QuantizerFamilies, AnisotropicPq) {
    run_family({"anisotropic_pq", 0.52, true});
}
TEST(QuantizerFamilies, Prq) {
    run_family({"prq", 0.45, true});
}
TEST(QuantizerFamilies, LocalPq) {
    // m4 = dim/4 = 192 (default) — exercises the >128 rerank code path
    // that previously overran its buffer.
    run_family({"local_pq", 0.33, false});
}
TEST(QuantizerFamilies, ScalarLloydmax) {
    run_family({"scalar_lloydmax", 0.85, false});
}
TEST(QuantizerFamilies, ScalarUniform) {
    run_family({"scalar_uniform", 0.85, false});
}
TEST(QuantizerFamilies, ScalarShape) {
    run_family({"scalar_shape", 0.80, false});
}
TEST(QuantizerFamilies, LocalScalar) {
    // The default family; measured 0.946 at calibration.
    run_family({"local_scalar", 0.88, false});
}

// Per-leaf IP-bias path (scalar families under InnerProduct). Uses its own
// tree: builds with metric=ip and checks raw scan sanity — the bias fix
// from the exact-rerank work regressed here once.
TEST(QuantizerFamilies, LocalScalarInnerProductBias) {
    const MiniData& m = mini();
    const std::string tree = temp_tree();
    std::filesystem::remove(tree);
    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::InnerProduct;
    cfg.params.quantizer_type = "local_scalar";
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    cfg.k_root = 8;
    cfg.leaf_capacity = 2000;
    cfg.num_threads = 2;
    cfg.adaptive_probe_gap = 0.0f;
    {
        FbinSource s(datasets_dir() + "/mini10k_base.fbin");
        IVFTreeIndex::build_streaming_pca(s, tree, cfg);
    }
    auto idx = IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);
    EXPECT_GE(idx->n_vectors(), m.n);
    SearchConfig sc;
    sc.k = 10;
    sc.n_probe = 8;
    sc.fastscan_W = 1000;
    sc.adaptive_probe_gap = 0.0f;
    sc.rerank = true;  // raw scan dist is an order-preserving key, not -IP
    // IP GT = L2 GT when vectors are L2-normalized; they are not, so use a
    // self-consistency check instead: for each query, the scan's top-1 must
    // beat a random vector's IP by a wide margin on average.
    double top1 = 0, rnd = 0;
    for (uint32_t q = 0; q < 50; ++q) {
        const float* qv = &m.query[q * m.dim];
        auto res = idx->search(qv, 10, sc);
        ASSERT_FALSE(res.empty());
        top1 += -res[0].dist;  // engine returns -IP as dist
        const float* rv = &m.base[(q * 977u % m.n) * m.dim];
        double ip = 0;
        for (uint32_t d = 0; d < m.dim; ++d) ip += qv[d] * rv[d];
        rnd += ip;
    }
    top1 /= 50; rnd /= 50;
    EXPECT_GT(top1, rnd + 0.05) << "IP bias path: top-1 not beating random";
    std::filesystem::remove(tree);
}

// PCA-off builds (pca_dims == 0, previously silently coerced to 32):
// must build, open WITHOUT PCA state, and search at sane recall via
// full-dim fp16 centroid routing (spike-measured: within a few pp of
// the PCA path at matched coverage).
TEST(QuantizerFamilies, PcaDisabledBuild) {
    const MiniData& m = mini();
    const std::string tree = temp_tree();
    IVFTreeIndex::BuildConfig cfg;
    cfg.params.quantizer_type = "local_scalar";
    cfg.k_root = 8;
    cfg.leaf_capacity = 2000;
    cfg.adaptive_probe_gap = 0.0f;
    cfg.pca_dims = 0;  // the previously-ignored "disable" request
    {
        FbinSource s(datasets_dir() + "/mini10k_base.fbin");
        IVFTreeIndex::build_streaming_pca(s, tree, cfg);
    }
    auto idx = IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);
    EXPECT_EQ(idx->pca_dims_default(), 0u);
    SearchConfig sc;
    sc.k = 10;
    sc.n_probe = 8;  // probe-all
    sc.fastscan_W = 1000;
    sc.adaptive_probe_gap = 0.0f;
    sc.rerank = true;
    double r = 0;
    for (uint32_t q = 0; q < 100; ++q)
        r += recall_at_10(idx->search(&m.query[q * m.dim], 10, sc), m.gt[q]);
    r /= 100;
    if (const char* v = std::getenv("QFAM_VERBOSE"); v && *v)
        fprintf(stderr, "[qfam] pca-off recall@10 = %.4f\n", r);
    // Measured 0.812 vs 0.941 for the PCA-32 build on this fixture:
    // with PCA off, k-means runs in full dim where mini10k's noise
    // coordinates dilute the clustering — a fixture-dependent build-
    // quality difference (dbpedia-100K spike: PCA vs full-dim LEAF
    // RANKING differ by only ~3pp), not a routing bug. The contract
    // under test is that 0 is honored and the fp16 path is functional.
    EXPECT_GE(r, 0.78) << "pca-off build regressed";
    std::filesystem::remove(tree);
}

// Probe-fraction routing (leaf-coverage contract). Invariants:
//   - new builds persist the 0.5 manifest default;
//   - f = 1.0 selects every root child → identical results to probe-all;
//   - recall is monotone in f (tiny-fraction ≤ default ≤ f=1.0);
//   - an explicit absolute n_probe overrides the fraction (expert path).
TEST(QuantizerFamilies, ProbeFractionRouting) {
    const MiniData& m = mini();
    const std::string tree = temp_tree();
    IVFTreeIndex::BuildConfig cfg;
    cfg.params.quantizer_type = "local_scalar";
    cfg.k_root = 8;
    cfg.leaf_capacity = 2000;
    cfg.adaptive_probe_gap = 0.0f;
    {
        FbinSource s(datasets_dir() + "/mini10k_base.fbin");
        IVFTreeIndex::build_streaming_pca(s, tree, cfg);
    }
    auto idx = IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);
    EXPECT_FLOAT_EQ(idx->probe_fraction_default(), 0.5f);

    auto recall = [&](SearchConfig sc) {
        sc.k = 10;
        sc.fastscan_W = 1000;
        sc.adaptive_probe_gap = 0.0f;
        double r = 0;
        for (uint32_t q = 0; q < 100; ++q)
            r += recall_at_10(idx->search(&m.query[q * m.dim], 10, sc),
                              m.gt[q]);
        return r / 100;
    };
    SearchConfig all;   all.n_probe = 8;          // probe-all (legacy)
    SearchConfig f1;    f1.probe_fraction = 1.0f; // fraction probe-all
    SearchConfig def;                             // 0/0 → manifest 0.5
    SearchConfig tiny;  tiny.probe_fraction = 0.05f;
    const double r_all = recall(all);
    const double r_f1 = recall(f1);
    const double r_def = recall(def);
    const double r_tiny = recall(tiny);
    EXPECT_NEAR(r_f1, r_all, 1e-9) << "f=1.0 must equal probe-all exactly";
    EXPECT_LE(r_tiny, r_def + 0.02) << "recall should grow with f";
    EXPECT_LE(r_def, r_f1 + 1e-9);
    EXPECT_GT(r_def, 0.0);
    SearchConfig np1;   np1.n_probe = 1;          // absolute override wins
    EXPECT_LE(recall(np1), r_f1 + 1e-9);
    if (const char* v = std::getenv("QFAM_VERBOSE"); v && *v)
        fprintf(stderr,
                "[qfam] probe-fraction: all=%.4f f1=%.4f def(0.5)=%.4f "
                "tiny(0.05)=%.4f\n",
                r_all, r_f1, r_def, r_tiny);
    std::filesystem::remove(tree);
}

// Scan-feedback probing (SearchConfig::feedback):
//   - Fixed mode at f == a fraction-routing search must match its results
//     (identical child-selection semantics: same cumulative page budget);
//   - Fixed f=1.0 == probe-all;
//   - Stall/Kth modes run, stop no later than probe-all, and their traces
//     (SearchConfig::trace) are written, versioned, and parseable.
TEST(QuantizerFamilies, FeedbackProbing) {
    const MiniData& m = mini();
    const std::string tree = temp_tree();
    IVFTreeIndex::BuildConfig cfg;
    cfg.params.quantizer_type = "local_scalar";
    cfg.k_root = 8;
    cfg.leaf_capacity = 2000;
    cfg.adaptive_probe_gap = 0.0f;
    {
        FbinSource s(datasets_dir() + "/mini10k_base.fbin");
        IVFTreeIndex::build_streaming_pca(s, tree, cfg);
    }
    auto idx = IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);

    auto result_ids = [&](SearchConfig sc) {
        sc.k = 10;
        sc.fastscan_W = 1000;
        sc.adaptive_probe_gap = 0.0f;
        std::vector<std::vector<RowId>> ids(100);
        for (uint32_t q = 0; q < 100; ++q) {
            auto res = idx->search(&m.query[q * m.dim], 10, sc);
            ids[q].reserve(res.size());
            for (const auto& c : res) ids[q].push_back(c.row_id);
        }
        return ids;
    };
    auto recall = [&](const std::vector<std::vector<RowId>>& ids) {
        double r = 0;
        for (uint32_t q = 0; q < ids.size(); ++q) {
            std::unordered_set<uint32_t> truth(m.gt[q].begin(),
                                               m.gt[q].begin() + 10);
            for (uint32_t i = 0; i < ids[q].size() && i < 10; ++i)
                r += truth.count(static_cast<uint32_t>(ids[q][i]));
        }
        return r / (10.0 * ids.size());
    };

    // Fixed feedback == fraction routing at the same f (result-set equality
    // up to ordering; both scan the same leaf set with the same heap).
    SearchConfig frac;
    frac.probe_fraction = 0.5f;
    const auto ids_frac = result_ids(frac);
    SearchConfig fbfix;
    fbfix.feedback.mode = FeedbackProbe::Mode::Fixed;
    fbfix.feedback.fixed_fraction = 0.5f;
    const auto ids_fbfix = result_ids(fbfix);
    double r_fix = 0;
    for (uint32_t q = 0; q < ids_frac.size(); ++q) {
        std::vector<RowId> a = ids_frac[q], b = ids_fbfix[q];
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        EXPECT_EQ(a, b) << "fixed-feedback top-k must match fraction routing";
        std::unordered_set<uint32_t> truth(m.gt[q].begin(),
                                           m.gt[q].begin() + 10);
        for (uint32_t i = 0; i < b.size() && i < 10; ++i)
            r_fix += truth.count(static_cast<uint32_t>(b[i]));
    }
    r_fix /= 10.0 * ids_frac.size();
    EXPECT_GT(r_fix, 0.0);

    // Fixed f=1.0 == probe-all.
    SearchConfig all;
    all.n_probe = 8;
    const auto ids_all = result_ids(all);
    SearchConfig fb1;
    fb1.feedback.mode = FeedbackProbe::Mode::Fixed;
    fb1.feedback.fixed_fraction = 1.0f;
    const auto ids_fb1 = result_ids(fb1);
    for (uint32_t q = 0; q < ids_all.size(); ++q) {
        std::vector<RowId> a = ids_all[q], b = ids_fb1[q];
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        EXPECT_EQ(a, b) << "fixed-feedback f=1.0 must equal probe-all";
    }

    // Stall/Kth: run with a trace sink; results must be a subset-scan of
    // probe-all (recall ≤ probe-all + noise), trace file well-formed.
    const std::string trace_path =
        tree + ".fbtrace";
    {
        auto trace = EngineTrace::create(trace_path, "qfam feedback test");
        ASSERT_TRUE(trace);
        SearchConfig st;
        st.feedback.mode = FeedbackProbe::Mode::Stall;
        st.feedback.m = 1;
        st.feedback.min_blocks = 1;
        st.trace = trace.get();
        const auto ids_stall = result_ids(st);
        EXPECT_LE(recall(ids_stall), recall(ids_all) + 0.02)
            << "stall-mode recall must not exceed probe-all";

        SearchConfig kt;
        kt.feedback.mode = FeedbackProbe::Mode::Kth;
        kt.feedback.m = 2;
        kt.feedback.min_blocks = 1;
        kt.trace = trace.get();
        const auto ids_kth = result_ids(kt);
        EXPECT_LE(recall(ids_kth), recall(ids_all) + 0.02)
            << "kth-mode recall must not exceed probe-all";
    }
    {
        std::ifstream tf(trace_path);
        ASSERT_TRUE(tf.good());
        std::string first, line;
        std::getline(tf, first);
        EXPECT_EQ(first.substr(0, 18), "# sextant-trace v1");
        size_t fb_lines = 0;
        while (std::getline(tf, line))
            if (line.rfind("FB ", 0) == 0) ++fb_lines;
        EXPECT_GT(fb_lines, 0u) << "trace must contain FB records";
    }
    std::filesystem::remove(tree);
    std::filesystem::remove(trace_path);
}

// n_probe_ln auto-sizing: the manifest default must cover all leaves of
// a probed root child. A default below the real leaves-per-child (the old
// hardcoded 4) silently truncates probing and masquerades as a routing
// regression — measured 17pp containment loss on a 9888-leaf cohere-10M
// tree. Build with few root children and many leaves per child; probing
// ALL children via the count path must then match fraction probe-all.
TEST(QuantizerFamilies, ProbeLnAutoSizing) {
    const MiniData& m = mini();
    const std::string tree = temp_tree();
    IVFTreeIndex::BuildConfig cfg;
    cfg.params.quantizer_type = "local_scalar";
    cfg.k_root = 4;
    cfg.leaf_capacity = 400;  // ~25 leaves → ~6+ per root child (> 4)
    cfg.adaptive_probe_gap = 0.0f;
    {
        FbinSource s(datasets_dir() + "/mini10k_base.fbin");
        IVFTreeIndex::build_streaming_pca(s, tree, cfg);
    }
    auto idx = IVFTreeIndex::open(tree, 0, 1, 0, /*writable=*/false);
    ASSERT_TRUE(idx);
    ASSERT_GT(idx->n_leaves(), 4u * 4u)
        << "fixture should force more than 4 leaves per root child";
    EXPECT_GE(idx->n_probe_ln_default(),
              (idx->n_leaves() + idx->k_root() - 1) /
                  idx->k_root())
        << "manifest ln default must cover the average leaves-per-child";

    auto recall = [&](SearchConfig sc) {
        sc.k = 10;
        sc.fastscan_W = 1000;
        sc.adaptive_probe_gap = 0.0f;
        double r = 0;
        for (uint32_t q = 0; q < 100; ++q)
            r += recall_at_10(idx->search(&m.query[q * m.dim], 10, sc),
                              m.gt[q]);
        return r / 100;
    };
    SearchConfig np_all;  np_all.n_probe = 4;  // count path, manifest ln
    SearchConfig f1;      f1.probe_fraction = 1.0f;
    const double r_np = recall(np_all);
    const double r_f1 = recall(f1);
    EXPECT_NEAR(r_np, r_f1, 0.01)
        << "np=k_root with auto ln must match fraction probe-all "
           "(truncation would cost recall)";
    if (const char* v = std::getenv("QFAM_VERBOSE"); v && *v)
        fprintf(stderr, "[qfam] ln-auto: np=%d leaves=%u ln=%u r=%.4f "
                        "f1=%.4f\n",
                4, idx->n_leaves(), idx->n_probe_ln_default(), r_np, r_f1);
    std::filesystem::remove(tree);
}


// ===========================================================================
// Gate-0c: fit the global scalar families from per-dimension HISTOGRAMS
// ===========================================================================

/// Per-dim uniform histogram over the exact [min, max] — the construction
/// build_streaming_pca's --hist-out uses.
static MarginalHistogram make_hist(const std::vector<float>& data, uint64_t n,
                                   uint32_t dim, uint32_t bins,
                                   std::vector<float>& edges,
                                   std::vector<uint64_t>& counts) {
    edges.resize(size_t(dim) * 2);
    counts.assign(size_t(dim) * bins, 0);
    for (uint32_t d = 0; d < dim; ++d) {
        float lo = data[d], hi = data[d];
        for (uint64_t i = 1; i < n; ++i) {
            lo = std::min(lo, data[i * dim + d]);
            hi = std::max(hi, data[i * dim + d]);
        }
        edges[2 * d] = lo;
        edges[2 * d + 1] = hi;
        const double w = (static_cast<double>(hi) - lo) / bins;
        for (uint64_t i = 0; i < n; ++i) {
            const double b = w > 0 ? (data[i * dim + d] - lo) / w : 0.0;
            const uint32_t k = b <= 0.0 ? 0u
                             : b >= static_cast<double>(bins - 1) ? bins - 1
                                                                  : static_cast<uint32_t>(b);
            ++counts[size_t(d) * bins + k];
        }
    }
    return MarginalHistogram{dim, bins, edges.data(), counts.data()};
}

/// MSE of `levels` (dim × K) on the raw data.
static double data_mse(const std::vector<float>& data, uint64_t n, uint32_t dim,
                       const ScalarLloydMaxQuantizer& q) {
    double total = 0;
    const uint32_t K = q.K();
    for (uint64_t i = 0; i < n; ++i)
        for (uint32_t d = 0; d < dim; ++d) {
            const float* lv = q.levels() + d * K;
            const float x = data[i * dim + d];
            uint32_t k = 0;
            while (k + 1 < K && x > 0.5f * (lv[k] + lv[k + 1])) ++k;
            total += (x - lv[k]) * (x - lv[k]);
        }
    return total / (static_cast<double>(n) * dim);
}

/// Mixed 1D marginals per dim: Gaussian, uniform, heavy-tail, exponential.
static std::vector<float> mixed_data(uint64_t n, uint32_t dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> data(n * dim);
    for (uint32_t d = 0; d < dim; ++d) {
        switch (d % 4) {
            case 0: {
                std::normal_distribution<float> g(0.1f * (d % 7), 0.02f + 0.01f * (d % 5));
                for (uint64_t i = 0; i < n; ++i) data[i * dim + d] = g(rng);
                break;
            }
            case 1: {
                std::uniform_real_distribution<float> u(-0.2f, 0.3f);
                for (uint64_t i = 0; i < n; ++i) data[i * dim + d] = u(rng);
                break;
            }
            case 2: {
                std::lognormal_distribution<float> l(0.f, 0.8f);
                for (uint64_t i = 0; i < n; ++i) data[i * dim + d] = l(rng) - 1.3f;
                break;
            }
            default: {
                std::exponential_distribution<float> e(6.f);
                for (uint64_t i = 0; i < n; ++i) data[i * dim + d] = (d % 8 ? 1 : -1) * e(rng);
            }
        }
    }
    return data;
}

TEST(ScalarHistogramFit, ConvergesToTheSampleFitAsBinsRefine) {
    const uint64_t n = 6000;
    const uint32_t dim = 16;
    const auto data = mixed_data(n, dim, 3);
    ScalarLloydMaxQuantizer ref(MetricKind::L2Sq, dim, 4);
    ref.set_train_threads(1);
    ref.train(data.data(), n);
    const double mse_ref = data_mse(data, n, dim, ref);
    const float spacing = (ref.levels()[1] - ref.levels()[0]);
    double prev_mean_delta = 1e9f;
    for (const uint32_t bins : {16u, 256u, 8192u}) {
        SCOPED_TRACE(bins);
        std::vector<float> edges;
        std::vector<uint64_t> counts;
        const auto h = make_hist(data, n, dim, bins, edges, counts);
        ScalarLloydMaxQuantizer q(MetricKind::L2Sq, dim, 4);
        q.set_train_threads(2);
        q.train_from_histogram(h);
        double sum_delta = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const float* lv = q.levels() + d * q.K();
            for (uint32_t k = 0; k + 1 < q.K(); ++k) EXPECT_LT(lv[k], lv[k + 1]);
            for (uint32_t k = 0; k < q.K(); ++k)
                sum_delta += std::fabs(lv[k] - ref.levels()[d * q.K() + k]);
        }
        const double mean_delta = sum_delta / (dim * q.K());
        // The histogram of the SAME values must reproduce the sample fit as
        // the bins get finer (measured 60k x 768: 5.8% -> 3.0% -> 1.2% ->
        // 0.29% of a level spacing at 32/64/256/16384 bins).
        EXPECT_LT(mean_delta, prev_mean_delta);
        prev_mean_delta = mean_delta;
        if (bins >= 8192) EXPECT_LT(mean_delta, 0.02 * spacing);
        // ... and never be a materially worse quantizer of those values.
        // Coarse bins pay the within-bin (piecewise-uniform) approximation on
        // the heavy-tailed dims; the loss is gone by 256 bins.
        const double ratio = data_mse(data, n, dim, q) / mse_ref;
        fprintf(stderr, "[hist-fit] bins=%u mean|dlevel|=%.2e (%.2f%% of spacing) mse ratio=%.4f\n",
                bins, mean_delta, 100.0 * mean_delta / spacing, ratio);
        EXPECT_GT(ratio, 0.97);
        EXPECT_LT(ratio, bins <= 64 ? 1.10 : 1.03);
    }
}

TEST(ScalarHistogramFit, ShapeFitStaysSelfConsistent) {
    const uint64_t n = 4000;
    const uint32_t dim = 12;
    const auto data = mixed_data(n, dim, 5);
    std::vector<float> edges;
    std::vector<uint64_t> counts;
    const auto h = make_hist(data, n, dim, 256, edges, counts);
    ScalarLloydMaxQuantizer q(MetricKind::L2Sq, dim, 4);
    q.train_shape_from_histogram(h);
    ASSERT_TRUE(q.arithmetic_scan());
    ASSERT_FALSE(q.is_uniform());
    const uint32_t K = q.K();
    for (uint32_t k = 1; k < K; ++k) EXPECT_GE(q.shape()[k], q.shape()[k - 1]);
    for (uint32_t d = 0; d < dim; ++d) {
        const float* lv = q.levels() + d * K;
        for (uint32_t k = 0; k < K; ++k)
            EXPECT_NEAR(lv[k] - lv[0], q.steps()[d] * (q.shape()[k] - q.shape()[0]),
                        1e-6f + 1e-5f * std::fabs(q.steps()[d]));
    }
    // levels = lo + step·f must round-trip: a decoded level re-encodes to
    // its own index (the gate-0b idempotency invariant).
    std::vector<uint8_t> code(q.code_size());
    std::vector<float> dec(dim);
    for (uint64_t i = 0; i < 200; ++i) {
        q.encode(&data[i * dim], code.data());
        std::vector<uint8_t> first = code;
        q.decode(code.data(), dec.data());
        q.encode(dec.data(), code.data());
        EXPECT_EQ(first, code);
    }
}

TEST(ScalarHistogramFit, CoderDispatchAndInputValidation) {
    const uint64_t n = 500;
    const uint32_t dim = 8;
    const auto data = mixed_data(n, dim, 9);
    std::vector<float> edges;
    std::vector<uint64_t> counts;
    const auto h = make_hist(data, n, dim, 64, edges, counts);
    auto make = [&](const char* fam) {
        CoderParams p;
        p.dim = dim;
        auto c = make_leaf_coder(fam, p, /*for_open=*/false);
        c->set_train_threads(1);
        return c;
    };
    EXPECT_TRUE(make("scalar_lloydmax")->train_from_histogram(h));
    EXPECT_TRUE(make("scalar_shape")->train_from_histogram(h));
    // No global state / fit not expressible on marginals: refuse, don't
    // silently fall back to the sample.
    EXPECT_FALSE(make("scalar_uniform")->train_from_histogram(h));
    EXPECT_FALSE(make("local_scalar")->train_from_histogram(h));

    ScalarLloydMaxQuantizer q(MetricKind::L2Sq, dim, 4);
    auto bad_dim = h;
    bad_dim.dim = dim + 1;
    EXPECT_THROW(q.train_from_histogram(bad_dim), Error);
    auto bad_bins = h;
    bad_bins.bins = 1;
    EXPECT_THROW(q.train_from_histogram(bad_bins), Error);

    // A constant dimension (zero range) must not produce NaN/inf levels.
    std::vector<float> cdata(n * dim, 0.5f);
    const auto ch = make_hist(cdata, n, dim, 64, edges, counts);
    q.train_from_histogram(ch);
    for (uint32_t i = 0; i < dim * q.K(); ++i) {
        EXPECT_FALSE(std::isnan(q.levels()[i]));
        EXPECT_FALSE(std::isinf(q.levels()[i]));
    }
}

// (n, Σx, Σxxᵀ) of originals + the PCA basis derived from them (D.7 /
// §B.3 carried state). Reference = the plain scalar double loops.
TEST(MomentAccumulator, MatchesScalarReferenceAndIsReversible) {
    const uint64_t n = 300;
    const uint32_t dim = 12;
    const auto data = mixed_data(n, dim, 11);
    std::vector<double> rsx(dim, 0.0), rsxx(size_t(dim) * dim, 0.0);
    for (uint64_t i = 0; i < n; ++i)
        for (uint32_t a = 0; a < dim; ++a) {
            rsx[a] += data[i * dim + a];
            for (uint32_t b = 0; b < dim; ++b)
                rsxx[a * dim + b] += double(data[i * dim + a]) * data[i * dim + b];
        }

    sextant::MomentAccumulator acc(dim);
    for (uint64_t i = 0; i < n; ++i) acc.add(&data[i * dim]);
    ASSERT_EQ(acc.n(), n);
    std::vector<double> sxx;
    acc.sum_xx(sxx);
    for (uint32_t a = 0; a < dim; ++a) {
        EXPECT_NEAR(acc.sum_x()[a], rsx[a], 1e-9 * (1.0 + std::fabs(rsx[a])));
        for (uint32_t b = 0; b < dim; ++b)
            EXPECT_NEAR(sxx[a * dim + b], rsxx[a * dim + b],
                        1e-9 * (1.0 + std::fabs(rsxx[a * dim + b])));
    }
    const auto cov = acc.covariance();
    const double mu_a = rsx[3] / double(n), mu_b = rsx[7] / double(n);
    EXPECT_NEAR(cov[3 * dim + 7], rsxx[3 * dim + 7] / double(n) - mu_a * mu_b, 1e-12);
    EXPECT_NEAR(acc.mean()[5], rsx[5] / double(n), 1e-12);

    // Reversible: add then subtract a row = never added (fp64 rounding only).
    const auto before = cov;
    std::vector<float> row(dim);
    std::mt19937 rng(5);
    std::normal_distribution<float> g(0.f, 1.f);
    for (auto& v : row) v = g(rng);
    acc.add(row.data());
    acc.subtract(row.data());
    ASSERT_EQ(acc.n(), n);
    const auto after = acc.covariance();
    for (size_t i = 0; i < before.size(); ++i) EXPECT_NEAR(after[i], before[i], 1e-12);

    // Threaded block == serial; merge is additive and order-independent.
    sextant::MomentAccumulator par(dim);
    par.add_block(data.data(), n, 4);
    const auto pcov = par.covariance();
    for (size_t i = 0; i < pcov.size(); ++i) EXPECT_NEAR(pcov[i], before[i], 1e-10);
    sextant::MomentAccumulator h1(dim), h2(dim);
    for (uint64_t i = 0; i < n / 2; ++i) h1.add(&data[i * dim]);
    for (uint64_t i = n / 2; i < n; ++i) h2.add(&data[i * dim]);
    h1.merge(h2);
    const auto mcov = h1.covariance();
    for (size_t i = 0; i < mcov.size(); ++i) EXPECT_NEAR(mcov[i], before[i], 1e-12);
    sextant::MomentAccumulator other(dim + 1);
    EXPECT_THROW(h1.merge(other), Error);

    // SQMM v1 round trip.
    const std::string path = (std::filesystem::temp_directory_path() /
                              "sextant_moments_test.sqmm").string();
    acc.save(path);
    const auto loaded = sextant::MomentAccumulator::load(path);
    ASSERT_EQ(loaded.n(), n);
    ASSERT_EQ(loaded.dim(), dim);
    const auto lcov = loaded.covariance();
    // (`before` is the post add/subtract covariance: same up to fp64 rounding)
    for (size_t i = 0; i < lcov.size(); ++i) EXPECT_NEAR(lcov[i], before[i], 1e-16);
    std::filesystem::remove(path);
    EXPECT_THROW(acc.save("/nonexistent-dir/x.sqmm"), Error);

    // PCA from moments: R C Rᵀ is diagonal with the eigenvalues (desc),
    // rows orthonormal.
    std::vector<double> eig;
    const auto R = sextant::compute_pca_rotation_from_moments(
        acc.sum_x(), sxx.data(), acc.n(), dim, &eig);
    ASSERT_EQ(R.size(), size_t(dim) * dim);
    ASSERT_EQ(eig.size(), dim);
    for (uint32_t i = 1; i < dim; ++i) EXPECT_GE(eig[i - 1], eig[i]);
    for (uint32_t r = 0; r < dim; ++r)
        for (uint32_t c = 0; c < dim; ++c) {
            // (R C) row r · R row c
            double v = 0.0;
            for (uint32_t a = 0; a < dim; ++a) {
                double rc = 0.0;
                for (uint32_t b = 0; b < dim; ++b) rc += R[r * dim + b] * before[a * dim + b];
                v += rc * R[c * dim + a];
            }
            EXPECT_NEAR(v, r == c ? eig[r] : 0.0, 1e-6);
        }
    // ...and the diagonal equals the eigenvalues of the sample covariance.
    double trace = 0.0;
    for (uint32_t a = 0; a < dim; ++a) trace += before[a * dim + a];
    double esum = 0.0;
    for (double e : eig) esum += e;
    EXPECT_NEAR(esum, trace, 1e-9);
    EXPECT_TRUE(sextant::compute_pca_rotation_from_moments(nullptr, nullptr, 1, dim).empty());
    EXPECT_THROW(sextant::MomentAccumulator::load(path), Error) << "removed above";
}

// Bit widths outside {4, 8} exist for the bytes/frontier spike only: the
// fits and the level/bounds tables are usable, codes are not.
TEST(ScalarBits, NonStorageWidthsAreTrainingOnly) {
    const uint32_t dim = 6;
    for (uint8_t bits = 2; bits <= 8; ++bits) {
        ScalarLloydMaxQuantizer q(MetricKind::L2Sq, dim, bits);
        EXPECT_EQ(q.K(), 1u << bits);
        EXPECT_NO_THROW(q.train_uniform(mixed_data(400, dim, bits).data(), 400));
        EXPECT_EQ(q.bounds() != nullptr, true);
    }
    const auto data = mixed_data(400, dim, 3);
    ScalarLloydMaxQuantizer q5(MetricKind::L2Sq, dim, 5);
    q5.train_shape(data.data(), 400);
    // 31 monotone levels per dim.
    for (uint32_t d = 0; d < dim; ++d)
        for (uint32_t k = 1; k < 32; ++k)
            EXPECT_GE(q5.levels()[d * 32 + k], q5.levels()[d * 32 + k - 1]);
    std::vector<uint8_t> code(64);
    std::vector<float> out(dim);
    EXPECT_THROW(q5.encode(data.data(), code.data()), Error);
    EXPECT_THROW(q5.decode(code.data(), out.data()), Error);
    std::vector<uint8_t> blob;
    EXPECT_THROW(q5.serialize(blob), Error);
    EXPECT_THROW(ScalarLloydMaxQuantizer(MetricKind::L2Sq, dim, 1), Error);
    EXPECT_THROW(ScalarLloydMaxQuantizer(MetricKind::L2Sq, dim, 9), Error);
    // The storable widths are untouched.
    ScalarLloydMaxQuantizer q4(MetricKind::L2Sq, dim, 4);
    q4.train_shape(data.data(), 400);
    q4.encode(data.data(), code.data());
    q4.decode(code.data(), out.data());
    EXPECT_EQ(q4.code_size(), dim / 2);
}

// Reversible per-dim histograms + the QuantTree-style drift test (D.7).
TEST(HistogramAccumulator, ReversibleAndFeedsTheGridFit) {
    const uint64_t n = 2000;
    const uint32_t dim = 5, bins = 64;
    const auto data = mixed_data(n, dim, 21);
    sextant::HistogramAccumulator h =
        sextant::HistogramAccumulator::fitted(data.data(), n, dim, bins, 4);
    ASSERT_EQ(h.total(), int64_t(n));
    // Scalar reference.
    for (uint32_t d = 0; d < dim; ++d) {
        int64_t sum = 0;
        for (uint32_t b = 0; b < bins; ++b) sum += h.count(d, b);
        EXPECT_EQ(sum, int64_t(n));
    }
    // Edges are the exact [min, max].
    for (uint32_t d = 0; d < dim; ++d) {
        float lo = data[d], hi = data[d];
        for (uint64_t i = 1; i < n; ++i) {
            lo = std::min(lo, data[i * dim + d]);
            hi = std::max(hi, data[i * dim + d]);
        }
        EXPECT_EQ(h.edges()[2 * d], lo);
        EXPECT_EQ(h.edges()[2 * d + 1], hi);
    }
    // Subtract half the rows: the rest, exactly.
    h.subtract_block(data.data(), n / 2, 3);
    EXPECT_EQ(h.total(), int64_t(n - n / 2));
    for (uint32_t d = 0; d < dim; ++d) {
        int64_t sum = 0;
        for (uint32_t b = 0; b < bins; ++b) sum += h.count(d, b);
        EXPECT_EQ(sum, int64_t(n - n / 2));
    }
    // Merge = add; mismatched edges refuse.
    auto h2 = sextant::HistogramAccumulator::fitted(data.data(), n, dim, bins, 1);
    auto h3 = h2;
    h2.merge(h);
    EXPECT_EQ(h2.total(), int64_t(2 * n - n / 2));
    auto other = sextant::HistogramAccumulator::fitted(data.data(), n / 3, dim, bins);
    EXPECT_THROW(h2.merge(other), Error);

    // The view drives the histogram fit like --hist-out's file would.
    const auto view = h3.to_marginal();
    ASSERT_EQ(view.dim, dim);
    ASSERT_EQ(view.bins, bins);
    uint64_t tot = 0;
    for (size_t i = 0; i < size_t(dim) * bins; ++i) tot += view.counts[i];
    EXPECT_EQ(tot, n * dim);
    ScalarLloydMaxQuantizer qa(MetricKind::L2Sq, dim, 4), qb(MetricKind::L2Sq, dim, 4);
    qa.train_from_histogram(view);
    qb.train(data.data(), n);
    // 64 uniform bins on heavy-tailed marginals: levels agree to a fraction
    // of the dim's range, and never NaN.
    for (uint32_t d = 0; d < dim; ++d) {
        const float range = h3.edges()[2 * d + 1] - h3.edges()[2 * d];
        for (uint32_t k = 0; k < qa.K(); ++k) {
            const float la = qa.levels()[d * qa.K() + k];
            EXPECT_FALSE(std::isnan(la));
            EXPECT_NEAR(la, qb.levels()[d * qa.K() + k], 0.1f * range);
        }
    }
    // Negative bin -> refused view; SQGH round trip; copy-construct.
    h3.subtract_block(data.data(), n, 2);
    EXPECT_EQ(h3.total(), 0);
    h3.subtract(data.data());
    EXPECT_THROW(h3.to_marginal(), Error);
    h3.add(data.data());
    const std::string path = (std::filesystem::temp_directory_path() /
                              "sextant_hist_test.sqgh").string();
    h3.save(path);
    const auto loaded = sextant::HistogramAccumulator::load(path);
    std::filesystem::remove(path);
    ASSERT_EQ(loaded.dim(), dim);
    ASSERT_EQ(loaded.bins(), bins);
    EXPECT_EQ(loaded.total(), 0);
    for (uint32_t d = 0; d < dim; ++d)
        for (uint32_t b = 0; b < bins; ++b) EXPECT_EQ(loaded.count(d, b), h3.count(d, b));
    sextant::HistogramAccumulator fresh(dim, bins);
    EXPECT_THROW(fresh.add(data.data()), Error);
    fresh.copy_edges_of(h3);
    fresh.add(data.data());
    EXPECT_EQ(fresh.total(), 1);
    EXPECT_THROW(sextant::HistogramAccumulator::load(path), Error);
    EXPECT_THROW(sextant::HistogramAccumulator(dim, 1), Error);

    // Constructing from a marginal: rows, not rows × dims.
    const sextant::HistogramAccumulator from_view(h2.to_marginal());
    EXPECT_EQ(from_view.total(), int64_t(2 * n - n / 2));
    for (uint32_t d = 0; d < dim; ++d)
        for (uint32_t b = 0; b < bins; ++b) EXPECT_EQ(from_view.count(d, b), h2.count(d, b));

    // Grid cost from the histogram alone (piecewise-uniform model) against
    // the empirical error of really encoding the rows with that grid.
    const auto gv = h2.to_marginal();
    auto g = std::make_unique<ScalarLloydMaxQuantizer>(MetricKind::L2Sq, dim, 4);
    g->train_shape_from_histogram(gv);
    const double model = sextant::expected_distortion(*g, gv);
    double emp = 0.0;
    for (uint64_t i = 0; i < n; ++i)
        for (uint32_t d = 0; d < dim; ++d) {
            const float* bd = g->bounds() + d * (g->K() - 1);
            const uint32_t idx = uint32_t(std::upper_bound(bd, bd + g->K() - 1, data[i * dim + d]) - bd);
            const double e = double(data[i * dim + d]) - g->levels()[d * g->K() + idx];
            emp += e * e;
        }
    emp /= double(n) * dim;
    EXPECT_GT(model, 0.0);
    EXPECT_NEAR(model / emp, 1.0, 0.25);
    auto badg = std::make_unique<ScalarLloydMaxQuantizer>(MetricKind::L2Sq, dim + 1, 4);
    EXPECT_THROW(sextant::expected_distortion(*badg, gv), Error);
}

TEST(DriftScore, StationaryDoesNotFireAndShiftDoes) {
    // Two independent halves of ONE stationary stream vs a shifted stream.
    const uint64_t n = 20000;
    const uint32_t dim = 6, bins = 32;
    const auto ref_rows = mixed_data(n, dim, 31);
    const auto same_rows = mixed_data(n, dim, 32);  // same generator, other seed
    auto shifted_rows = mixed_data(n, dim, 33);
    // Shift dims 0..2 by +0.5 sigma-ish and dim 3 by a scale change; leave 4, 5.
    for (uint64_t i = 0; i < n; ++i) {
        shifted_rows[i * dim + 0] += 0.5f;
        shifted_rows[i * dim + 1] -= 0.5f;
        shifted_rows[i * dim + 3] *= 1.5f;
    }
    const auto ref = sextant::HistogramAccumulator::fitted(ref_rows.data(), n, dim, 256, 4);
    auto binned = [&](const std::vector<float>& rows) {
        sextant::HistogramAccumulator h(dim, 256);
        h.copy_edges_of(ref);
        h.add_block(rows.data(), n, 4);
        return h;
    };
    const auto same = binned(same_rows), shifted = binned(shifted_rows);
    const auto quiet = sextant::drift_score(ref.to_marginal(), same.to_marginal(), bins, 64, 7);
    EXPECT_EQ(quiet.dims_tested, dim);
    EXPECT_EQ(quiet.df, uint64_t(dim) * (bins - 1));
    EXPECT_GT(quiet.threshold, 0.0);
    // The calibration reproduces the stationary statistic: same-size
    // samples give a null mean near 2·df (edge-estimation noise included),
    // and the quiet χ² sits inside the null's range.
    EXPECT_GT(quiet.null_mean / double(quiet.df), 1.3);
    EXPECT_LT(quiet.null_mean / double(quiet.df), 2.5);
    EXPECT_LT(std::fabs(quiet.z), 4.0) << "z=" << quiet.z;
    EXPECT_FALSE(quiet.fired) << "chi2=" << quiet.chi2 << " thr=" << quiet.threshold;
    EXPECT_LT(quiet.z, 6.0);
    const auto alarm = sextant::drift_score(ref.to_marginal(), shifted.to_marginal(), bins, 64, 7);
    EXPECT_TRUE(alarm.fired) << "chi2=" << alarm.chi2 << " thr=" << alarm.threshold;
    EXPECT_GT(alarm.z, 20.0);
    // Deterministic across thread counts and runs.
    const auto again = sextant::drift_score(ref.to_marginal(), shifted.to_marginal(), bins, 64, 7);
    EXPECT_DOUBLE_EQ(again.chi2, alarm.chi2);
    EXPECT_DOUBLE_EQ(again.threshold, alarm.threshold);
    // A constant reference dim is skipped.
    auto cref = ref;
    const auto cview = cref.to_marginal();
    std::vector<float> edges(cview.edges, cview.edges + size_t(dim) * 2);
    std::vector<uint64_t> counts(cview.counts, cview.counts + size_t(dim) * 256);
    edges[2 * 4 + 1] = edges[2 * 4];
    for (uint32_t b = 1; b < 256; ++b) counts[4 * 256 + b] = 0;
    counts[4 * 256] = n;
    const MarginalHistogram flat{dim, 256, edges.data(), counts.data()};
    const auto skipped = sextant::drift_score(flat, shifted.to_marginal(), bins, 8, 1);
    EXPECT_EQ(skipped.dims_tested, dim - 1);
    EXPECT_THROW(sextant::drift_score(flat, shifted.to_marginal(), 1, 8, 1), Error);
    MarginalHistogram bad = shifted.to_marginal();
    bad.dim = dim + 1;
    EXPECT_THROW(sextant::drift_score(flat, bad, bins, 8, 1), Error);
}

}  // namespace
}  // namespace sextant::tree
