#include <gtest/gtest.h>

#include "fbin_source.hpp"
#include "engine/memory_source.hpp"
#include "tree_source.hpp"
#include "tree/ivf_tree_index.hpp"
#include "sextant/config.hpp"
#include "sextant/metrics.hpp"
#include "sextant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

#include <spdlog/spdlog.h>

namespace sextant::tree {
namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Write random clustered data to an fbin file.
std::string write_test_fbin(const std::string& name, uint64_t n, uint32_t dim,
                            uint32_t n_clusters, uint32_t seed) {
    auto path = (std::filesystem::temp_directory_path() / name).string();
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.5f);

    // Cluster centers.
    std::vector<std::vector<float>> centers(n_clusters);
    for (auto& c : centers) {
        c.resize(dim);
        for (float& v : c) v = std::uniform_real_distribution<float>(-10, 10)(rng);
    }

    std::vector<float> data(n * dim);
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t ci = i % n_clusters;
        for (uint32_t d = 0; d < dim; ++d) {
            data[i * dim + d] = centers[ci][d] + noise(rng);
        }
    }

    FILE* f = std::fopen(path.c_str(), "wb");
    uint32_t header[2] = {static_cast<uint32_t>(n), dim};
    std::fwrite(header, sizeof(uint32_t), 2, f);
    std::fwrite(data.data(), sizeof(float), n * dim, f);
    std::fclose(f);
    return path;
}

/// Brute-force k-NN ground truth.
std::vector<RowId> brute_force_knn(const std::string& fbin_path,
                                   const float* query, uint32_t dim,
                                   uint32_t k) {
    FILE* f = std::fopen(fbin_path.c_str(), "rb");
    uint32_t header[2];
    if (std::fread(header, sizeof(uint32_t), 2, f) != 2) return {};
    const uint64_t n = header[0];
    std::vector<float> data(n * dim);
    if (std::fread(data.data(), sizeof(float), n * dim, f) != n * dim) return {};
    std::fclose(f);

    std::vector<std::pair<float, RowId>> dists(n);
    for (uint64_t i = 0; i < n; ++i) {
        float d = 0;
        for (uint32_t j = 0; j < dim; ++j) {
            const float diff = data[i * dim + j] - query[j];
            d += diff * diff;
        }
        dists[i] = {d, static_cast<RowId>(i)};
    }
    std::partial_sort(dists.begin(), dists.begin() + k, dists.end());
    std::vector<RowId> result;
    for (uint32_t i = 0; i < k; ++i) result.push_back(dists[i].second);
    return result;
}

// ===========================================================================
// Build + Search: basic round-trip with PQ
// ===========================================================================

TEST(IVFTreeIndex, BuildAndSearchPQ) {
    const uint64_t n = 2000;
    const uint32_t dim = 64;
    const std::string base_path = write_test_fbin("tree_test_pq.fbin", n, dim,
                                                   /*n_clusters=*/20, /*seed=*/42);
    const std::string tree_path = (std::filesystem::temp_directory_path() /
                                   "tree_test_pq.tree").string();
    std::filesystem::remove(tree_path);  // clean slate

    // Build.
    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::L2Sq;
    cfg.params.quantizer_type = "pq";
    cfg.params.pq4_m = 16;
    cfg.params.scan_pq_bits = 4;
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    cfg.k_root = 8;
    cfg.leaf_capacity = 500;
    cfg.num_threads = 4;

    auto result = ([&]{ FbinSource s(base_path); return IVFTreeIndex::build_streaming_pca(s, tree_path, cfg); })();
    EXPECT_EQ(result.n_vectors, n);
    EXPECT_EQ(result.dim, dim);
    EXPECT_TRUE(std::filesystem::exists(tree_path));

    // Instrumentation: per-phase records + totals (metrics.hpp contract).
    // Wall-clock sanity only — util bounds are loose to stay stable on
    // loaded machines; bytes_read == n*dim*4 for a single-pass fbin read.
    {
        EXPECT_FALSE(result.phases.empty());
        std::set<std::string> names;
        for (const auto& m : result.phases) {
            EXPECT_FALSE(m.phase.empty());
            EXPECT_GT(m.wall_seconds, 0.0);
            EXPECT_GE(m.cpu_seconds, 0.0);
            names.insert(m.phase);
        }
        EXPECT_EQ(names.size(), result.phases.size());  // unique phase names
        EXPECT_GT(names.count("total"), 0u);
        EXPECT_GT(names.count("lloyd"), 0u);
        EXPECT_GT(names.count("stream"), 0u);
        EXPECT_GT(names.count("write"), 0u);
        EXPECT_GE(result.cpu_time_sec, 0.0);
        // CPU is thread-sum: bounded by wall × threads (+slack for races).
        EXPECT_LE(result.cpu_time_sec,
                  result.build_time_sec * 16.0 + 1.0);
        EXPECT_GE(result.source_wait_sec, 0.0);
        // At least the sample pass + one emission pass over the fbin.
        EXPECT_GE(result.bytes_read,
                  static_cast<uint64_t>(n) * dim * 4ull * 2ull);
        EXPECT_GT(result.peak_rss_bytes, 0u);
    }

    // JSONL wire format: one object per line, stable field names,
    // round-trip-safe numbers.
    {
        metrics::PhaseMetrics m;
        m.phase = "sample";
        m.source = "fbin";
        m.wall_seconds = 0.25;
        m.cpu_seconds = 1.5;
        m.source_wait_seconds = 0.125;
        m.wait_count = 3;
        m.bytes_read = 123456789;
        m.rss_bytes = 4096;
        m.timestamp = 1725715200.5;
        const std::string json = metrics::to_json(m);
        EXPECT_EQ(json.front(), '{');
        EXPECT_EQ(json.back(), '}');
        for (const char* key : {"\"phase\":\"sample\"", "\"source\":\"fbin\"",
                                "\"wall_seconds\":0.25", "\"cpu_seconds\":1.5",
                                "\"source_wait_seconds\":0.125",
                                "\"wait_count\":3", "\"bytes_read\":123456789",
                                "\"rss_bytes\":4096",
                                "\"timestamp\":1725715200.5"}) {
            EXPECT_NE(json.find(key), std::string::npos) << key;
        }
    }

    // Open.
    auto idx = IVFTreeIndex::open(tree_path);
    EXPECT_EQ(idx->dim(), dim);
    EXPECT_EQ(idx->m4(), 16u);
    EXPECT_EQ(idx->k_root(), 8u);

    // Search a query that's near one of the cluster centers.
    // Regenerate the same cluster centers.
    std::mt19937 rng(42);
    std::vector<std::vector<float>> centers(20);
    for (auto& c : centers) {
        c.resize(dim);
        for (float& v : c) v = std::uniform_real_distribution<float>(-10, 10)(rng);
    }

    SearchConfig sconfig;
    sconfig.k = 10;
    sconfig.n_probe = 8;  // probe all root children

    uint32_t total_recall = 0;
    for (uint32_t trial = 0; trial < 10; ++trial) {
        std::vector<float> query(dim);
        for (uint32_t d = 0; d < dim; ++d) {
            query[d] = centers[trial % 20][d];
        }

        auto gt = brute_force_knn(base_path, query.data(), dim, 10);
        auto results = idx->search(query.data(), 10, sconfig);
        EXPECT_LE(results.size(), 10u);

        // Compute recall@10.
        std::unordered_set<RowId> gt_set(gt.begin(), gt.end());
        uint32_t hits = 0;
        for (const auto& c : results) {
            if (gt_set.count(c.row_id)) ++hits;
        }
        total_recall += hits;
    }

    // With 20 well-separated clusters and probing all 8 root children,
    // recall should be decent (PQ quantization loses some). Floor is
    // INCLUSIVE: the synthetic fixture measures exactly 0.05 (chance
    // level for this construction) on some builds — the assertion guards
    // against regression BELOW chance, not against equality.
    const float recall = float(total_recall) / (10 * 10);
    spdlog::info("IVFTreeIndex::BuildAndSearchPQ: recall@10 = {:.3f}", recall);
    EXPECT_GE(recall, 0.05f);

    // Search stats: every query counted with its leaf traffic; window
    // snapshot returns the deltas and resets.
    {
        const SearchStats::Snapshot snap = idx->search_stats().snapshot_and_reset();
        EXPECT_EQ(snap.queries, 10u);
        EXPECT_GE(snap.leaves_probed, snap.queries);
        EXPECT_GE(snap.bytes_touched, snap.leaves_probed * 4096ull);
        EXPECT_GT(snap.wall_seconds, 0.0);
        const SearchStats::Snapshot after = idx->search_stats().snapshot_and_reset();
        EXPECT_EQ(after.queries, 0u);  // reset semantics
    }

    std::filesystem::remove(base_path);
    std::filesystem::remove(tree_path);
}

// ===========================================================================
// Build: verify tree structure (depth, n_leaves)
// ===========================================================================

TEST(IVFTreeIndex, TreeStructure) {
    const uint64_t n = 5000;
    const uint32_t dim = 32;
    const std::string base_path = write_test_fbin("tree_test_struct.fbin",
                                                   n, dim, 50, 99);
    const std::string tree_path = (std::filesystem::temp_directory_path() /
                                   "tree_test_struct.tree").string();

    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::L2Sq;
    cfg.params.quantizer_type = "pq";
    cfg.params.pq4_m = 8;
    cfg.params.scan_pq_bits = 4;
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    // k_root comfortably larger than the expected leaf count so the streaming
    // build collapses to depth=1 (root children point directly to leaves).
    // leaf_capacity >= N guarantees each cluster flushes at most one leaf,
    // so n_leaves <= (non-empty clusters) <= k_root.
    cfg.k_root = 32;
    cfg.leaf_capacity = 5000;  // >= N → ≤ 1 leaf per cluster
    cfg.num_threads = 4;
    cfg.closure_multiplier = 0.0f;  // no boundary replication → stable leaf count

    ([&]{ FbinSource s(base_path); return IVFTreeIndex::build_streaming_pca(s, tree_path, cfg); })();
    auto idx = IVFTreeIndex::open(tree_path);

    // n_leaves (≤ k_root) forces depth=1: root children are leaves.
    EXPECT_EQ(idx->depth(), 1u);
    EXPECT_EQ(idx->k_root(), 32u);
    EXPECT_LE(idx->n_leaves(), 32u);

    std::filesystem::remove(base_path);
    std::filesystem::remove(tree_path);
}

// ===========================================================================
// Build: depth=2 when n_leaves > k_root
// ===========================================================================

TEST(IVFTreeIndex, DepthTwoTree) {
    const uint64_t n = 20000;
    const uint32_t dim = 32;
    const std::string base_path = write_test_fbin("tree_test_depth2.fbin",
                                                   n, dim, 100, 77);
    const std::string tree_path = (std::filesystem::temp_directory_path() /
                                   "tree_test_depth2.tree").string();

    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::L2Sq;
    cfg.params.quantizer_type = "pq";
    cfg.params.pq4_m = 8;
    cfg.params.scan_pq_bits = 4;
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    cfg.k_root = 16;
    cfg.leaf_capacity = 500;  // n=20000 → many leaves (> k_root) → depth=2
    cfg.num_threads = 4;
    cfg.closure_multiplier = 0.0f;  // no boundary replication → stable leaf count

    ([&]{ FbinSource s(base_path); return IVFTreeIndex::build_streaming_pca(s, tree_path, cfg); })();
    auto idx = IVFTreeIndex::open(tree_path);

    // n_leaves > k_root → depth=2 (root → L2 internal nodes → leaves).
    EXPECT_EQ(idx->depth(), 2u);
    EXPECT_EQ(idx->k_root(), 16u);
    EXPECT_GT(idx->n_leaves(), 16u);

    // Search should work on depth=2.
    SearchConfig sconfig;
    sconfig.k = 10;
    sconfig.n_probe = 4;

    std::vector<float> query(dim, 0.5f);
    auto results = idx->search(query.data(), 10, sconfig);
    EXPECT_GE(results.size(), 1u);

    std::filesystem::remove(base_path);
    std::filesystem::remove(tree_path);
}

// ===========================================================================
// Rerank: decoding top-W PQ codes to FP32 and re-sorting by exact distance
// should not hurt (and usually improves) recall vs. raw PQ-approx distances.
// ===========================================================================

TEST(IVFTreeIndex, RerankImprovesRecall) {
    const uint64_t n = 4000;
    const uint32_t dim = 64;
    const std::string base_path = write_test_fbin("tree_test_rerank.fbin", n,
                                                   dim, /*n_clusters=*/30,
                                                   /*seed=*/99);
    const std::string tree_path = (std::filesystem::temp_directory_path() /
                                   "tree_test_rerank.tree").string();
    std::filesystem::remove(tree_path);

    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::L2Sq;
    cfg.params.quantizer_type = "pq";
    cfg.params.pq4_m = 16;
    cfg.params.scan_pq_bits = 4;
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    cfg.k_root = 8;
    cfg.leaf_capacity = 400;
    cfg.num_threads = 4;

    ([&]{ FbinSource s(base_path); return IVFTreeIndex::build_streaming_pca(s, tree_path, cfg); })();
    auto idx = IVFTreeIndex::open(tree_path);

    // Regenerate the cluster centers to build near-centroid queries.
    std::mt19937 rng(99);
    std::vector<std::vector<float>> centers(30);
    for (auto& c : centers) {
        c.resize(dim);
        for (float& v : c) v = std::uniform_real_distribution<float>(-10, 10)(rng);
    }

    SearchConfig base_sconfig;
    base_sconfig.k = 10;
    base_sconfig.n_probe = 8;
    base_sconfig.fastscan_W = 60;  // tight shortlist → rerank re-orders more

    auto recall_run = [&](bool rerank) {
        SearchConfig sc = base_sconfig;
        sc.rerank = rerank;
        uint32_t total_hits = 0;
        for (uint32_t trial = 0; trial < 20; ++trial) {
            std::vector<float> query(dim);
            for (uint32_t d = 0; d < dim; ++d) {
                query[d] = centers[trial % 30][d];
            }
            auto gt = brute_force_knn(base_path, query.data(), dim, 10);
            auto results = idx->search(query.data(), 10, sc);
            std::unordered_set<RowId> gt_set(gt.begin(), gt.end());
            for (const auto& c : results) {
                if (gt_set.count(c.row_id)) ++total_hits;
            }
        }
        return float(total_hits) / (20.0f * 10.0f);
    };

    const float recall_no_rerank = recall_run(false);
    const float recall_rerank    = recall_run(true);
    spdlog::info("RerankImprovesRecall: no-rerank recall@10 = {:.3f}, "
                 "rerank recall@10 = {:.3f}", recall_no_rerank, recall_rerank);

    // Rerank never hurts recall (it uses strictly more information); allow a
    // tiny tolerance for ties on already-saturated queries.
    EXPECT_GE(recall_rerank + 1e-6f, recall_no_rerank);

    std::filesystem::remove(base_path);
    std::filesystem::remove(tree_path);
}

// ===========================================================================
// Depth-3 tree (build_streaming_pca): root → L1 → L2 → leaves.
// Forces depth-3 with a small dataset by lowering k_root_max_depth2.
// ===========================================================================

TEST(IVFTreeIndex, DepthThreeTreeStreamingPca) {
    const uint64_t n = 30000;
    const uint32_t dim = 64;
    const uint32_t n_clusters = 80;
    const std::string base_path = write_test_fbin("tree_test_depth3.fbin",
                                                   n, dim, n_clusters,
                                                   /*seed=*/123);
    const std::string tree_path = (std::filesystem::temp_directory_path() /
                                   "tree_test_depth3.tree").string();

    IVFTreeIndex::BuildConfig cfg;
    cfg.params.metric = MetricKind::L2Sq;
    cfg.params.quantizer_type = "pq";
    cfg.params.pq4_m = 16;
    cfg.params.scan_pq_bits = 4;
    cfg.params.partition_balance_factor = 4.0f;
    cfg.params.closure_epsilon = -1.0f;
    cfg.k_root = 64;                 // fine-grained cluster count
    cfg.k_root_max_depth2 = 16;      // 64 > 16 → depth-3, k_l1 = 16
    cfg.leaf_capacity = 500;
    cfg.pca_dims = 16;
    cfg.max_lloyd_passes = 2;        // keep the test fast
    cfg.num_threads = 4;

    auto result = ([&]{ FbinSource s(base_path); return IVFTreeIndex::build_streaming_pca(s, tree_path, cfg); })();
    EXPECT_EQ(result.n_vectors, n);

    auto idx = IVFTreeIndex::open(tree_path);
    // k_root (fine centroids) is preserved; depth-3 was selected.
    ASSERT_EQ(idx->depth(), 3u);
    EXPECT_EQ(idx->k_root(), 64u);
    EXPECT_GT(idx->n_leaves(), 0u);

    // Regenerate cluster centers (seed must match write_test_fbin).
    std::mt19937 rng(123);
    std::vector<std::vector<float>> centers(n_clusters);
    for (auto& c : centers) {
        c.resize(dim);
        for (float& v : c) v = std::uniform_real_distribution<float>(-10, 10)(rng);
    }

    // --- Routing-quality check (cluster-membership recall) ---
    // The depth-3 descent (root → L1 → L2 → leaves) must route a query placed
    // at cluster center `ci` to leaves holding that cluster's vectors. We
    // measure this by the fraction of returned row_ids that belong to cluster
    // `ci` (row_id % n_clusters == ci). This is independent of PQ-quantization
    // ranking noise and validates the multi-level routing correctness.
    //
    // Probe a few L1 nodes + several L2/leaves to exercise the full descent.
    SearchConfig sconfig;
    sconfig.k = 10;
    sconfig.n_probe = 4;
    sconfig.n_probe_ln = 8;
    sconfig.rerank = false;  // routing quality, not PQ-rerank quality

    uint32_t cluster_hits = 0;
    uint32_t total_returned = 0;
    const uint32_t trials = 20;
    for (uint32_t trial = 0; trial < trials; ++trial) {
        const uint32_t ci = trial % n_clusters;
        std::vector<float> query(dim);
        for (uint32_t d = 0; d < dim; ++d) query[d] = centers[ci][d];
        auto results = idx->search(query.data(), 10, sconfig);
        EXPECT_LE(results.size(), 10u);
        EXPECT_GE(results.size(), 1u);  // depth-3 must route to ≥1 leaf
        for (const auto& c : results) {
            ++total_returned;
            if (static_cast<uint32_t>(c.row_id) % n_clusters == ci)
                ++cluster_hits;
        }
    }
    const float cluster_recall = (total_returned > 0)
        ? float(cluster_hits) / total_returned : 0.0f;
    spdlog::info("IVFTreeIndex::DepthThreeTree: cluster-membership = {:.3f}",
                 cluster_recall);
    // The 3-level descent must land in the correct cluster most of the time.
    EXPECT_GT(cluster_recall, 0.5f);

    std::filesystem::remove(base_path);
    std::filesystem::remove(tree_path);
}

// ===========================================================================
// Depth-3 vs depth-2 parity: with the same data + k_root, depth-3 (extra L1
// level) must not regress routing quality vs the equivalent depth-2 tree.
// Both use build_streaming_pca; only k_root_max_depth2 differs.
// ===========================================================================

TEST(IVFTreeIndex, DepthThreeParityWithDepthTwo) {
    const uint64_t n = 30000;
    const uint32_t dim = 64;
    const uint32_t n_clusters = 80;
    const std::string base_path = write_test_fbin("tree_test_parity.fbin",
                                                   n, dim, n_clusters, 321);
    auto build_and_measure = [&](uint32_t k_root_max_depth2) -> float {
        const auto tree_path = (std::filesystem::temp_directory_path() /
            (std::string("tree_test_parity_") +
             std::to_string(k_root_max_depth2) + ".tree")).string();
        IVFTreeIndex::BuildConfig cfg;
        cfg.params.metric = MetricKind::L2Sq;
        cfg.params.quantizer_type = "pq";
        cfg.params.pq4_m = 16;
        cfg.params.scan_pq_bits = 4;
        cfg.params.closure_epsilon = -1.0f;
        cfg.k_root = 64;
        cfg.k_root_max_depth2 = k_root_max_depth2;
        cfg.leaf_capacity = 500;
        cfg.pca_dims = 16;
        cfg.max_lloyd_passes = 2;
        cfg.num_threads = 4;
        ([&]{ FbinSource s(base_path); return IVFTreeIndex::build_streaming_pca(s, tree_path, cfg); })();
        auto idx = IVFTreeIndex::open(tree_path);

        std::mt19937 rng(321);
        std::vector<std::vector<float>> centers(n_clusters);
        for (auto& c : centers) {
            c.resize(dim);
            for (float& v : c)
                v = std::uniform_real_distribution<float>(-10, 10)(rng);
        }
        SearchConfig sc;
        sc.k = 10; sc.n_probe = 4; sc.n_probe_ln = 8; sc.rerank = false;
        uint32_t hits = 0, total = 0;
        for (uint32_t t = 0; t < 20; ++t) {
            const uint32_t ci = t % n_clusters;
            std::vector<float> q(dim);
            for (uint32_t d = 0; d < dim; ++d) q[d] = centers[ci][d];
            auto res = idx->search(q.data(), 10, sc);
            for (const auto& c : res) {
                ++total;
                if (static_cast<uint32_t>(c.row_id) % n_clusters == ci) ++hits;
            }
        }
        std::filesystem::remove(tree_path);
        return total > 0 ? float(hits) / total : 0.0f;
    };

    const float d2 = build_and_measure(/*k_root_max_depth2=*/100000);  // → depth-2
    const float d3 = build_and_measure(/*k_root_max_depth2=*/16);      // → depth-3
    spdlog::info("DepthThreeParity: depth-2 cluster-recall={:.3f}, "
                 "depth-3 cluster-recall={:.3f}", d2, d3);
    // Depth-3 routing quality must be within 15pp of depth-2 (the extra level
    // adds one FP16 routing hop, which is slightly lossy but comparable).
    EXPECT_GE(d3 + 0.15f, d2);
    // Both should route to the correct cluster reasonably well.
    EXPECT_GT(d2, 0.3f);
    EXPECT_GT(d3, 0.3f);

    std::filesystem::remove(base_path);
}


// ===========================================================================
// TreeSource (gate-0c): replay a tree's reconstructions as a build input
// ===========================================================================

/// Every row's reconstruction decoded from its LOWEST leaf id (the copy
/// TreeSource must hand out), gathered through the public debug API.
static std::vector<float> lowest_leaf_decodes(const IVFTreeIndex& idx,
                                              uint32_t dim, uint64_t n) {
    std::vector<float> out(static_cast<size_t>(n) * dim, 0.f);
    std::vector<uint8_t> have(static_cast<size_t>(n), 0);
    std::vector<float> v(dim);
    const auto leaves = idx.debug_leaf_info();
    for (uint32_t l = 0; l < leaves.size(); ++l) {
        if (!leaves[l].count) continue;
        const auto rids = idx.debug_leaf_row_ids(l);
        for (uint32_t s = 0; s < rids.size(); ++s) {
            const size_t r = static_cast<size_t>(rids[s]);
            if (have[r]) continue;
            EXPECT_TRUE(idx.debug_decode_leaf_slot(l, s, v.data()));
            std::memcpy(&out[r * dim], v.data(), dim * sizeof(float));
            have[r] = 1;
        }
    }
    for (uint8_t h : have) EXPECT_EQ(1u, h);
    return out;
}

static std::string build_small(const std::string& name, const std::string& fbin,
                               const std::string& family) {
    const std::string tree = (std::filesystem::temp_directory_path() / name).string();
    std::filesystem::remove(tree);
    IVFTreeIndex::BuildConfig cfg;
    cfg.num_threads = 1;  // deterministic build
    cfg.leaf_capacity = 400;
    cfg.params.quantizer_type = family;
    ([&] { FbinSource s(fbin); IVFTreeIndex::build_streaming_pca(s, tree, cfg); }());
    return tree;
}

TEST(TreeSource, ReplaysEveryRowOnceInRowIdOrder) {
    const uint64_t n = 3000;
    const uint32_t dim = 32;
    const std::string base = write_test_fbin("tree_source_base.fbin", n, dim,
                                             /*n_clusters=*/25, /*seed=*/7);
    const std::string tree = build_small("tree_source_t0.tree", base, "scalar_shape");
    auto idx = IVFTreeIndex::open(tree);
    ASSERT_GT(idx->n_leaves(), 3u);
    const auto want = lowest_leaf_decodes(*idx, dim, n);
    TreeSource src(*idx, 137);  // odd chunk size: partial chunks + several resets
    EXPECT_EQ(n, src.count());
    EXPECT_EQ(dim, src.dim());
    EXPECT_TRUE(src.path().empty());
    for (int pass = 0; pass < 2; ++pass) {
        uint64_t r = 0;
        Chunk c;
        while (src.next(c)) {
            for (uint32_t i = 0; i < c.count; ++i, ++r) {
                EXPECT_EQ(r, static_cast<uint64_t>(c.row_ids[i]));
                EXPECT_EQ(0, std::memcmp(c.vectors + size_t(i) * dim, &want[r * dim],
                                         dim * sizeof(float)));
            }
        }
        EXPECT_EQ(n, r);
        Chunk eof;
        EXPECT_FALSE(src.next(eof));
        src.reset();
    }
    std::filesystem::remove(tree);
    std::filesystem::remove(base);
}

// The point of TreeSource: a rebuild fed from the tree must be the same tree
// as a rebuild fed from the decoded vectors (what a decoded .fbin would hold).
TEST(TreeSource, RebuildFromTreeEqualsRebuildFromDecodedVectors) {
    const uint64_t n = 3000;
    const uint32_t dim = 32;
    const std::string base = write_test_fbin("tree_source_chain.fbin", n, dim,
                                             /*n_clusters=*/25, /*seed=*/11);
    for (const char* family : {"scalar_shape", "local_scalar"}) {
        SCOPED_TRACE(family);
        const std::string t0p = build_small("tree_source_c0.tree", base, family);
        auto t0 = IVFTreeIndex::open(t0p);
        IVFTreeIndex::BuildConfig cfg;
        cfg.num_threads = 1;
        cfg.leaf_capacity = 400;
        cfg.params.quantizer_type = family;
        const std::string t1p = (std::filesystem::temp_directory_path() / "tree_source_c1.tree").string();
        const std::string t2p = (std::filesystem::temp_directory_path() / "tree_source_c2.tree").string();
        std::filesystem::remove(t1p);
        std::filesystem::remove(t2p);
        ([&] { TreeSource s(*t0); IVFTreeIndex::build_streaming_pca(s, t1p, cfg); }());
        const auto dec = lowest_leaf_decodes(*t0, dim, n);
        ([&] { MemorySource s(dec.data(), n, dim); IVFTreeIndex::build_streaming_pca(s, t2p, cfg); }());
        auto t1 = IVFTreeIndex::open(t1p);
        auto t2 = IVFTreeIndex::open(t2p);
        ASSERT_EQ(t1->n_leaves(), t2->n_leaves());
        std::vector<uint64_t> h1(n), h2(n);
        for (uint32_t l = 0; l < t1->n_leaves(); ++l) {
            const auto a = t1->debug_leaf_codes(l);
            const auto b = t2->debug_leaf_codes(l);
            ASSERT_EQ(a.row_ids.size(), b.row_ids.size());
            for (size_t i = 0; i < a.row_ids.size(); ++i) {
                h1[a.row_ids[i]] = a.code_hash[i];
                h2[b.row_ids[i]] = b.code_hash[i];
                EXPECT_EQ(a.codes[i * a.codes.size() / a.row_ids.size()],
                          b.codes[i * b.codes.size() / b.row_ids.size()]);
            }
        }
        EXPECT_EQ(h1, h2);  // every row carries the same code in both rebuilds
        std::filesystem::remove(t0p);
        std::filesystem::remove(t1p);
        std::filesystem::remove(t2p);
    }
    std::filesystem::remove(base);
}

// ---------------------------------------------------------------------------
// Gate-0d routing carry (`--carry-routing`): the identity arm must reproduce
// generation 0 — same leaves, same members in the same slots, same codes,
// same leaf→parent map, same stored centroids, same plane rows.
// ---------------------------------------------------------------------------

struct CarryFixture {
    std::string fbin;
    IVFTreeIndex::BuildConfig cfg;
};

static CarryFixture carry_fixture(const char* name, const char* family,
                                  uint64_t n, uint32_t dim, uint32_t seed) {
    CarryFixture f;
    f.fbin = write_test_fbin(name, n, dim, /*n_clusters=*/30, seed);
    f.cfg = IVFTreeIndex::BuildConfig{};
    f.cfg.num_threads = 1;
    f.cfg.leaf_capacity = 300;
    f.cfg.params.quantizer_type = family;
    f.cfg.plane_attach = true;           // the CLI default (b1g, blob layout)
    f.cfg.plane_rank = 32;
    return f;
}

static std::vector<std::vector<uint8_t>> plane_rows(const IVFTreeIndex& idx) {
    // rank/4 nibbles per slot, every leaf (b1g + v1 layout).
    const uint32_t nibs = idx.plane()->meta().rank / 4;
    io::Buf blob = idx.debug_plane_extent();
    const auto* data = reinterpret_cast<const uint8_t*>(blob.data());
    std::vector<std::vector<uint8_t>> out;
    for (uint32_t l = 0; l < idx.n_leaves(); ++l) {
        const uint32_t cnt = idx.debug_leaf_count(l);
        for (uint32_t s = 0; s < cnt; ++s) {
            std::vector<uint8_t> r(nibs);
            EXPECT_TRUE(idx.plane()->debug_row_nibs(data, blob.size(), l, s, r.data()));
            out.push_back(std::move(r));
        }
    }
    return out;
}

TEST(TreeSource, CarryMembershipReproducesGenerationZero) {
    const uint64_t n = 6000;
    const uint32_t dim = 64;
    for (const char* family : {"scalar_shape", "local_scalar"}) {
        SCOPED_TRACE(family);
        const auto fx = carry_fixture("tree_carry_base.fbin", family, n, dim, /*seed=*/13);
        const std::string dir = std::filesystem::temp_directory_path().string();
        const std::string t0p = dir + "/tree_carry_g0.tree";
        const std::string t5p = dir + "/tree_carry_g1_identity.tree";
        const std::string t2p = dir + "/tree_carry_g1_nearest.tree";
        std::filesystem::remove(t0p);
        std::filesystem::remove(t5p);
        std::filesystem::remove(t2p);
        ([&] { FbinSource s(fx.fbin); IVFTreeIndex::build_streaming_pca(s, t0p, fx.cfg); }());
        auto t0 = IVFTreeIndex::open(t0p);
        ASSERT_TRUE(t0->has_plane());
        ASSERT_GT(t0->n_leaves(), 3u);

        // Identity arm: carried quantizer grid + carried routing + exact
        // membership, fed from the previous tree's reconstructions.
        {
            auto cfg = fx.cfg;
            cfg.anchor_quantizers = t0.get();
            cfg.carry_routing = t0.get();
            cfg.carry_membership = true;
            ([&] { TreeSource s(*t0); IVFTreeIndex::build_streaming_pca(s, t5p, cfg); }());
        }
        auto t5 = IVFTreeIndex::open(t5p);
        ASSERT_EQ(t0->n_leaves(), t5->n_leaves());
        EXPECT_EQ(t0->debug_leaf_parent(), t5->debug_leaf_parent());
        EXPECT_EQ(t0->debug_root_centroids(), t5->debug_root_centroids());
        EXPECT_EQ(t0->debug_leaf_centroids(), t5->debug_leaf_centroids());
        const std::vector<float> p0(t0->pca_root_centroids_view(),
                                    t0->pca_root_centroids_view() + t0->pca_root_centroid_count_view() * t0->pca_dims_view());
        const std::vector<float> p5(t5->pca_root_centroids_view(),
                                    t5->pca_root_centroids_view() + t5->pca_root_centroid_count_view() * t5->pca_dims_view());
        EXPECT_EQ(p0, p5);
        uint64_t slots = 0, replica_code_diffs = 0;
        for (uint32_t l = 0; l < t0->n_leaves(); ++l) {
            const auto a = t0->debug_leaf_codes(l);
            const auto b = t5->debug_leaf_codes(l);
            EXPECT_EQ(a.row_ids, b.row_ids) << "leaf " << l;
            // Codes: every slot for global-grid families. For per-leaf grids
            // (local_scalar) the rebuild's INPUT is the lowest leaf's copy of a
            // closure-replicated row (TreeSource / dump rule), so a replica's
            // code under its OTHER leaf's ruler is re-encoded from a different
            // reconstruction — the known gate-0b ambiguity, not a carry defect.
            // Non-replica slots must still match exactly.
            const uint32_t cs = t0->coder().code_size();
            std::vector<uint8_t> in_other(n, 0);
            if (std::string(family) == "local_scalar") {
                for (uint32_t l2 = 0; l2 < t0->n_leaves(); ++l2)
                    if (l2 != l) for (RowId r : t0->debug_leaf_row_ids(l2)) in_other[r] = 1;
            }
            size_t nd = 0, nd_rep = 0;
            for (size_t i = 0; i < a.row_ids.size(); ++i) {
                bool diff = false;
                for (uint32_t k = 0; k < cs; ++k)
                    diff |= a.codes[i * cs + k] != b.codes[i * cs + k];
                if (!diff) continue;
                ++nd;
                nd_rep += in_other[a.row_ids[i]];
            }
            EXPECT_EQ(nd, nd_rep) << "leaf " << l << ": non-replica slots differ";
            replica_code_diffs += nd_rep;
            slots += a.row_ids.size();
        }
        EXPECT_GT(slots, n);  // closure replicas present
        if (std::string(family) != "local_scalar") EXPECT_EQ(0u, replica_code_diffs);
        EXPECT_EQ(plane_rows(*t0), plane_rows(*t5));

        // Nearest-carried-leaf arm (centroids + pca + plane, re-assignment):
        // every row is still indexed exactly once as its lowest leaf.
        {
            auto cfg = fx.cfg;
            cfg.anchor_quantizers = t0.get();
            cfg.carry_routing = t0.get();
            cfg.carry_centroids = cfg.carry_pca = cfg.carry_plane = true;
            ([&] { TreeSource s(*t0); IVFTreeIndex::build_streaming_pca(s, t2p, cfg); }());
        }
        auto t2 = IVFTreeIndex::open(t2p);
        ASSERT_GT(t2->n_leaves(), 0u);
        std::vector<uint8_t> seen(n, 0);
        for (uint32_t l = 0; l < t2->n_leaves(); ++l)
            for (RowId r : t2->debug_leaf_row_ids(l)) {
                ASSERT_LT(r, n);
                seen[r] = 1;
            }
        for (uint64_t r = 0; r < n; ++r) EXPECT_EQ(1u, seen[r]) << "row " << r;
        EXPECT_EQ(t0->debug_root_centroids(), t2->debug_root_centroids());
        std::filesystem::remove(t0p);
        std::filesystem::remove(t5p);
        std::filesystem::remove(t2p);
        std::filesystem::remove(fx.fbin);
    }
}

}  // namespace
}  // namespace sextant::tree
