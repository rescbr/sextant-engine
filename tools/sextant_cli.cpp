// sextant CLI — tree build / search / mutation / diagnostics.
//
// Uses the vendored cmdline.h (header-only) for argument parsing.
// Commands:
//   sextant build-tree  — build a hierarchical IVF tree index (single file)
//   sextant tree-search — search a tree index
//   sextant tree-insert / tree-delete / tree-vacuum / tree-defrag
//                     — (internal/experimental) mutation commands
//   sextant plane-attach — (internal/experimental) routing-plane attach
//   sextant sweep / trace / fsck — diagnostics
//
// The flat/Vamana stack (build/autobuild/search/insert/analyze over
// sextant/Index) was removed for v1 — preserved at tag `vamana-eol`.
//
// The CLI catches all exceptions, prints to stderr, returns non-zero.

#include "fbin_source.hpp"
#include "tree_source.hpp"
#include "quant/scalar_lloydmax_quantizer.hpp"
#include <malloc.h>
#include "fbin_io.hpp"
#include "io/write_seq.hpp"
#include "parquet_source.hpp"
#include "parquet_glob_source.hpp"
#include "shared_cli.hpp"
#include "sextant_version.hpp"
#include "sextant/config.hpp"
#include "sextant/crash_handler.hpp"
#include "sextant/engine_trace.hpp"
#include "sextant/ground_truth.hpp"
#include "sextant/error.hpp"
#include "sextant/logging.hpp"
#include "sextant/metrics.hpp"
#include "tree/fsck.hpp"
#include "tree/filter_data_io.hpp"

#include "quant/pq_quantizer.hpp"
#include "quant/moment_accumulator.hpp"
#include "quant/histogram_accumulator.hpp"
#include "simd_kernels.hpp"

#include <cmdline/cmdline.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <filesystem>
#include <fstream>
#include <glob.h>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace sextant::fbin_io;  // FbinHeader, read_fbin_header, read_fbin_vector, l2sq_distance

// ---------------------------------------------------------------------------
// Command handlers. Each returns a process exit code.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Gate-0c marginal histogram file ("SQHG" v1): the per-dimension histogram of
// a build input, so a global scalar quantizer can be refit from statistics of
// the ORIGINALS without storing or decoding vectors.
//   [magic u32 "SQHG"][u32 version=1][u32 dim][u32 bins][u64 values]
//   [f32 lo, f32 hi] × dim   (uniform bin edges per dim)
//   [u64 count] × dim × bins
// ---------------------------------------------------------------------------
struct MarginalHistFile {
    uint32_t dim = 0, bins = 0;
    uint64_t values = 0;
    std::vector<float> edges;      // dim × {lo, hi}
    std::vector<uint64_t> counts;  // dim × bins
    sextant::MarginalHistogram view() const {
        return sextant::MarginalHistogram{dim, bins, edges.data(), counts.data()};
    }
};

void write_marginal_histogram(const std::string& path, uint32_t dim,
                              uint32_t bins, const float* edges,
                              const uint64_t* counts) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw sextant::Error(sextant::ErrorCode::IoError, "cannot create histogram " + path);
    const uint32_t magic = 0x47485353;  // "SQHG"
    const uint32_t version = 1;
    uint64_t values = 0;
    for (size_t i = 0; i < size_t(dim) * bins; ++i) values += counts[i];
    f.write(reinterpret_cast<const char*>(&magic), 4);
    f.write(reinterpret_cast<const char*>(&version), 4);
    f.write(reinterpret_cast<const char*>(&dim), 4);
    f.write(reinterpret_cast<const char*>(&bins), 4);
    f.write(reinterpret_cast<const char*>(&values), 8);
    f.write(reinterpret_cast<const char*>(edges), std::streamsize(dim) * 2 * 4);
    f.write(reinterpret_cast<const char*>(counts),
            std::streamsize(dim) * bins * 8);
    f.flush();
    if (!f) throw sextant::Error(sextant::ErrorCode::IoError, "short write on histogram " + path);
}

MarginalHistFile read_marginal_histogram(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw sextant::Error(sextant::ErrorCode::IoError, "cannot open histogram " + path);
    uint32_t magic = 0, version = 0;
    MarginalHistFile h;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&h.dim), 4);
    f.read(reinterpret_cast<char*>(&h.bins), 4);
    f.read(reinterpret_cast<char*>(&h.values), 8);
    if (!f || magic != 0x47485353 || version != 1 || h.dim == 0 || h.bins < 2)
        throw sextant::Error(sextant::ErrorCode::CorruptIndex,
                    "not an SQHG v1 marginal histogram: " + path);
    h.edges.resize(size_t(h.dim) * 2);
    h.counts.resize(size_t(h.dim) * h.bins);
    f.read(reinterpret_cast<char*>(h.edges.data()),
           std::streamsize(h.edges.size()) * 4);
    f.read(reinterpret_cast<char*>(h.counts.data()),
           std::streamsize(h.counts.size()) * 8);
    if (!f) throw sextant::Error(sextant::ErrorCode::CorruptIndex, "truncated histogram " + path);
    return h;
}

// ---------------------------------------------------------------------------
// Direct-I/O plumbing shared by the tree commands: unit override + stats.
// ---------------------------------------------------------------------------
namespace {

/// --io-unit <KiB>: access-layer unit override (engine unit = ZFS
/// recordsize; auto-detect falls back to 1 MiB on this box). 0 = detect.
sextant::io::IoConfig io_config_from_cli(const cmdline::parser& p) {
    sextant::io::IoConfig cfg;
    if (p.exist("io-unit")) {
        const uint32_t kib = p.get<uint32_t>("io-unit");
        if (kib) cfg.unit_override = kib * 1024u;
    }
    return cfg;
}

/// One line of access-layer counters: what the engine read from the device,
/// over-read (gap bytes of coalesced runs), queue depth, latency buckets,
/// and the ZFS iostats sampled by the caller (sample_zfs before/after).
void print_io_stats(const char* tag, const sextant::io::IoStatsSnapshot& io,
                    uint64_t resident_bytes) {
    // Latency histogram: p50 / p99 / p99.9 over read runs (log2 ns buckets).
    uint64_t total = 0;
    for (uint64_t b : io.read_lat_ns) total += b;
    auto pct = [&](double q) {
        if (total == 0) return 0.0;
        uint64_t acc = 0;
        for (size_t b = 0; b < io.read_lat_ns.size(); ++b) {
            acc += io.read_lat_ns[b];
            if (static_cast<double>(acc) >= q * static_cast<double>(total))
                return static_cast<double>(1ull << b) / 1e6;  // ms (bucket floor)
        }
        return 0.0;
    };
    std::cerr << "io-stats[" << tag << "]:"
              << " read_bytes=" << io.read_bytes
              << " over_read_bytes=" << io.over_read_bytes
              << " read_ops=" << io.read_ops
              << " read_requests=" << io.read_requests
              << " in_flight_max=" << io.in_flight_max
              << " read_ms p50=" << pct(0.5) << " p99=" << pct(0.99)
              << " p999=" << pct(0.999)
              << " resident_bytes=" << resident_bytes
              << " avg_MiB_per_op="
              << (io.read_ops ? static_cast<double>(io.read_bytes) /
                                     static_cast<double>(io.read_ops) / 1048576.0
                               : 0.0)
              << " zfs_direct_read_bytes=" << io.zfs.direct_read_bytes
              << " zfs_arc_read_bytes=" << io.zfs.arc_read_bytes
              << " cached_bytes=" << io.zfs.cached_bytes
              << (io.zfs.valid ? "" : " (zfs sample unavailable)")
              << "\n";
}

}  // namespace

// ---------------------------------------------------------------------------
// build-tree-pca: PCA-preconditioned streaming build
// ---------------------------------------------------------------------------
static void print_lineage(const std::string& path);
int cmd_build_tree_pca(int argc, char* argv[]) {
    using namespace sextant;

    cmdline::parser p;
    p.add<std::string>("input", 0, "Base vectors (.fbin/.parquet)", false, "");
    p.add<std::string>("vector-col", 0, "Vector column name in parquet (default: embedding)", false, "embedding");
    p.add("vector-fp16", 0,
          "FLBA vector column holds fp16 halves (dim*2 bytes per row;"
          " converted to fp32 on read)");
    p.add<std::string>("index", 0, "Output tree file path", true);
    p.add<std::string>("input-tree", 0,
         "Gate-0c: build from the RECONSTRUCTIONS of an existing tree "
         "(decoded on the fly in row-id order — no decoded .fbin is written). "
         "Mutually exclusive with --input.", false, "");
    p.add<std::string>("hist-out", 0,
         "Gate-0c: also write the per-dimension histogram of the build input "
         "(min/max + counts per dim, fp32 edges / u64 counts, SQHG v1); a "
         "second file <hist-out>.sample holds the same bins over the 20k "
         "training sample.", false, "");
    p.add<std::string>("hist-bins", 0,
         "Bins per dimension for --hist-out, comma-separated for several "
         "resolutions in one pass (default 64; e.g. 32,64,256). With more "
         "than one value the files are <hist-out>.b<BINS>[.sample]", false, "64");
    p.add<std::string>("fit-from-histogram", 0,
         "Gate-0c: fit the global quantizer (scalar_lloydmax / scalar_shape) "
         "from an SQHG marginal histogram of ORIGINAL values instead of the "
         "20k training sample. Clustering, PCA and codes still use --input.", false, "");
    p.add<std::string>("moments-out", 0,
         "also write (n, sum x, sum xx^T) of the build input (fp64, SQMM v1; "
         "per index) — the reversible statistics behind a PCA refit from "
         "originals. Taken in the same pass as the training sample.", false, "");
    p.add<std::string>("pca-from-moments", 0,
         "take the routing PCA basis and mean from an SQMM moments file of "
         "ORIGINALS (cov = sum xx^T/n - mu mu^T, exact Jacobi). This is the "
         "DEFAULT basis since the exact-PCA flip (basis accumulated over the "
         "build input); the flag is an override for reusing moments computed "
         "elsewhere. Mutually exclusive with --carry-pca.", false, "");
    p.add<uint32_t>("k-root", 0, "Root branching factor (0=auto)", false, 0);
    p.add<uint32_t>("leaf-capacity", 0, "Max vectors per leaf", false, 5000);
    p.add<uint64_t>("stage-budget-mb", 0,
        "RAM budget (MiB) for emission-pass cluster staging arenas. Clusters "
        "spill to a temp file beyond it (0 = pure disk staging)", false, 1024);
    p.add<uint32_t>("cardinality-cap", 0,
        "Max exact cardinality entries per filter column (heavy hitters stay "
        "exact; overflow falls back to HLL distinct estimates / 4096-bin "
        "histograms). 0 = unlimited", false, 1u << 20);
    p.add<std::string>("cardinality-col", 0,
        "Per-column cardinality tracking policy, comma-separated specs: "
        "name | name=on | name=off | name=auto, or the bare keyword 'auto' "
        "(all filter columns default to auto sampling). Columns not named "
        "default to off. Example: --cardinality-col language,source,url=auto",
        false, "");
    p.add<uint32_t>("chunk-vectors", 0,
        "Source chunk size in vectors (fbin builds; larger = fewer "
        "thread-spawn boundaries in the streaming passes)", false, 2048);
    p.add<uint16_t>("pq4-m", 0, "PQ subquantizers (0=dim/4)", false, 0);
    p.add<uint32_t>("pq-bits", 0, "PQ bits (4 or 8)", false, 4);
    p.add<std::string>("quantizer", 0, "scalar_shape / scalar_lloydmax / scalar_uniform / local_scalar / pq / prq / local_pq / anisotropic_pq", false, "local_scalar");
    p.add<uint32_t>("prq-nsplits", 0,
        "PRQ nsplits (sub-space count) for --quantizer prq. 0 = auto. "
        "Must divide both dim and m4.", false, 0);
    p.add<uint32_t>("prq-beam-size", 0,
        "PRQ beam size for encoding (1=greedy, >1=beam search).", false, 1);
    p.add<std::string>("prq-encode-mode", 0,
        "PRQ encoding strategy: greedy (default), beam, or icm "
        "(ICM+ILS coordinate descent, best quality).", false, "greedy");
    p.add<uint32_t>("prq-icm-iters", 0,
        "PRQ ICM sweeps per ILS cycle (icm mode only).", false, 4);
    p.add<uint32_t>("prq-ils-iters", 0,
        "PRQ ILS cycles: perturb + ICM + accept (icm mode only).", false, 4);
    p.add<uint32_t>("prq-ils-perturb", 0,
        "PRQ codes randomized per ILS cycle (icm mode only).", false, 4);
    p.add<uint32_t>("prq-lsq-train-iters", 0,
        "LSQ training iterations (0 = progressive k-means only).", false, 0);
    p.add<std::string>("metric", 0, "l2sq / ip", false, "l2sq");
    p.add<uint32_t>("threads", 0, "Build threads (0=auto)", false, 0);
    p.add<uint32_t>("pca-dims", 0, "PCA dimensions (default 32)", false, 32);
    p.add<uint32_t>("max-lloyd-passes", 0, "Max streaming Lloyd passes (default 10)", false, 10);
    p.add<std::string>("initial-centroids", 0, "f32 fbin (n×dim, original space) geo/H3 warm-start centroids; overrides k-means init; with --max-lloyd-passes 0 = pure geographic arm", false, "");
    p.add<float>("closure-mult", 0, "Closure epsilon multiplier (default 0.15)", false, 0.15f);
    p.add<std::string>("filter-data", 0, "Filter column data sidecar (.fdat)", false, "");
    p.add<std::string>("payload-col", 0,
        "Parquet string/binary column streamed into per-leaf payload "
        "extents (fetched at search via --with-payload). Parquet inputs "
        "only; mutually exclusive with --filter-data.", false, "");
    p.add<uint32_t>("bitmap-pages", 0,
        "Override the allocation-bitmap region size (0 = auto). One bitmap "
        "page addresses 128 MiB of index file. Only use this to work "
        "around a bad auto estimate — build fails loudly at flush if the "
        "region is too small.", false, 0);
    p.add<std::string>("label-file", 0, "Parquet file with filter columns (joined by row position)", false, "");
    p.add<std::string>("log-level", 0, "debug/info/warn/error", false, "info");
    p.add<std::string>("metrics-file", 0,
        "Append build phase metrics as JSON lines (build.* field names)",
        false, "");
    p.add<uint32_t>("io-unit", 0,
        "Access-layer unit in KiB for tree reads (--input-tree / "
        "--anchor-quantizers): the dataset's ZFS recordsize (1024 on "
        "/mnt/sextant, 128 on /mnt/sextant-sm). 0 = auto-detect (falls "
        "back to 1 MiB when the recordsize is not detectable).", false, 0);
    p.add("io-stats", 0,
        "Print the access-layer I/O counters of the inputs read (bytes, "
        "over-read, in-flight, latency, ZFS direct/arc bytes).");
    p.add("legacy-sketch-pca", 0,
        "Take the routing PCA basis from the OLD randomized 20k-sample "
        "sketch (pre-2026-12-04 default; top-32 rows captured 10.7% of the "
        "variance vs 63% exact) instead of the exact moments PCA. A/B arm "
        "and emergency fallback only.");
    p.add("no-plane-attach", 0,
          "Skip the default routing-plane attachment (b1g). The plane adds "
          "16 B/vector and buys ~+17% cold QPS at iso-recall (validated on "
          "cohere/arxiv/deep); attach is skipped automatically for non-fbin "
          "inputs");
    p.add<std::string>("plane-enc", 0,
        "Default plane encoding: b1g (16 B/vec, dominates easy/medium "
        "corpora) or u4lm (64 B/vec, hard corpora — dbpedia-class)",
        false, "b1g");
    p.add<uint32_t>("plane-rank", 0, "Plane PCA rank", false, 128);
    p.add<uint32_t>("plane-train-rows", 0,
        "Plane basis/codebook training sample (spread-sampled)", false, 20000);
    p.add<std::string>("plane-layout", 0,
        "Plane block storage: blob (v1, default — one contiguous extent, "
        "optimal cold sweep) or leaf (v2 — blocks ride the leaf extents; "
        "parity on small-record storage, needed for in-leaf mutation)",
        false, "blob");
    p.add<std::string>("anchor-quantizers", 0,
        "Gate-0b: previous-generation tree whose quantizer GRID is reused "
        "verbatim (global families: the whole level table / codebook; local "
        "families: the closest previous leaf's lo/steps or centroid+codebook, "
        "matched by nearest raw-space leaf centroid) instead of fitting it "
        "on this build's input. Clustering/PCA/codes still use the input.",
        false, "");
    p.add<std::string>("carry-routing", 0,
        "Gate-0d: previous-generation tree whose ROUTING state is reused "
        "instead of re-derived from the build input. Must name the same tree "
        "as --anchor-quantizers. Needs at least one piece: --carry-centroids, "
        "--carry-pca, --carry-plane, --carry-membership.",
        false, "");
    p.add("carry-centroids", 0,
        "Gate-0d piece: root-child and leaf centroids come from the previous "
        "tree (no k-means/Lloyd); each row is re-assigned to the NEAREST "
        "carried centroid (root child in PCA space under closure, then the "
        "nearest carried leaf of that child in original space). Local "
        "families: a carried leaf keeps ITS previous ruler.");
    p.add("carry-pca", 0,
        "Gate-0d piece: the PCA routing basis (projection + mean_proj) is "
        "the previous tree's, no refit. Needs --carry-centroids.");
    p.add("carry-plane", 0,
        "Gate-0d piece: the plane header (basis/mean/codebook) is adopted "
        "from the previous tree and rows that keep their leaf carry their "
        "stored plane code; rows that move leaf are encoded from the decoded "
        "vector. b1g + blob layout. Needs --carry-centroids.");
    p.add("carry-membership", 0,
        "Gate-0d identity arm: every row keeps its previous leaf AND slot "
        "(flushed at the previous leaf counts). Implies all three pieces.");
    p.parse_check(argc, argv);

    {
        const auto lvl = p.get<std::string>("log-level");
        if (lvl == "debug") set_log_level(LogLevel::Debug);
        else if (lvl == "warn") set_log_level(LogLevel::Warn);
        else if (lvl == "error") set_log_level(LogLevel::Error);
    }

    tree::IVFTreeIndex::BuildConfig cfg;
    cfg.k_root = p.get<uint32_t>("k-root");
    cfg.leaf_capacity = p.get<uint32_t>("leaf-capacity");
    cfg.stage_budget_mb = p.get<uint64_t>("stage-budget-mb");
    cfg.cardinality_cap = p.get<uint32_t>("cardinality-cap");
    {
        // Parse --cardinality-col specs. The cmdline library keeps only the
        // last value of a repeated option, so specs are comma-separated.
        const std::string spec_str = p.get<std::string>("cardinality-col");
        const auto parse_fail = [&spec_str](const std::string& why) {
            std::cerr << "build-tree: invalid --cardinality-col spec '"
                      << spec_str << "': " << why << "\n";
        };
        auto split = [](const std::string& s) {
            std::vector<std::string> out;
            std::string cur;
            for (char ch : s) {
                if (ch == ',') { out.push_back(cur); cur.clear(); }
                else cur += ch;
            }
            out.push_back(cur);
            return out;
        };
        bool ok = true;
        for (auto& tok : split(spec_str)) {
            // Trim whitespace.
            const size_t b = tok.find_first_not_of(" \t");
            const size_t e = tok.find_last_not_of(" \t");
            if (b == std::string::npos) continue;
            tok = tok.substr(b, e - b + 1);
            if (tok == "auto") {
                cfg.cardinality_spec.default_mode = tree::CardinalityMode::Auto;
                continue;
            }
            const size_t eq = tok.find('=');
            const std::string name = eq == std::string::npos
                ? tok : tok.substr(0, eq);
            const std::string mode_s = eq == std::string::npos
                ? "on" : tok.substr(eq + 1);
            if (name.empty()) { parse_fail("empty column name"); ok = false; continue; }
            tree::CardinalityMode mode;
            if (mode_s == "on") mode = tree::CardinalityMode::On;
            else if (mode_s == "off") mode = tree::CardinalityMode::Off;
            else if (mode_s == "auto") mode = tree::CardinalityMode::Auto;
            else {
                parse_fail("unknown mode '" + mode_s + "' for column '" +
                           name + "' (expected on|off|auto)");
                ok = false;
                continue;
            }
            cfg.cardinality_spec.per_column[name] = mode;
        }
        if (!ok) return 1;
    }
    cfg.num_threads = p.get<uint32_t>("threads");
    cfg.pca_dims = p.get<uint32_t>("pca-dims");
    cfg.max_lloyd_passes = p.get<uint32_t>("max-lloyd-passes");
    {
        const std::string ic = p.get<std::string>("initial-centroids");
        if (!ic.empty()) {
            // f32 fbin: [n u32][dim u32][n*dim f32]. Sets k_root when 0/auto.
            std::ifstream f(ic, std::ios::binary);
            if (!f) throw std::runtime_error("cannot open " + ic);
            uint32_t n = 0, d = 0;
            f.read(reinterpret_cast<char*>(&n), 4);
            f.read(reinterpret_cast<char*>(&d), 4);
            if (!f || n == 0 || d == 0)
                throw std::runtime_error("bad initial-centroids fbin: " + ic);
            if (cfg.k_root != 0 && cfg.k_root != n)
                throw std::runtime_error("initial-centroids n=" +
                    std::to_string(n) + " != --k-root " +
                    std::to_string(cfg.k_root));
            cfg.k_root = n;
            cfg.initial_centroids.resize(static_cast<size_t>(n) * d);
            f.read(reinterpret_cast<char*>(cfg.initial_centroids.data()),
                   static_cast<std::streamsize>(cfg.initial_centroids.size()) * 4);
            if (!f) throw std::runtime_error("truncated initial-centroids: " + ic);
        }
    }
    cfg.closure_multiplier = p.get<float>("closure-mult") > 0 ? p.get<float>("closure-mult") : 0.15f;
    cfg.params.pq4_m = p.get<uint16_t>("pq4-m");
    cfg.params.scan_pq_bits = static_cast<uint8_t>(p.get<uint32_t>("pq-bits"));
    cfg.params.quantizer_type = p.get<std::string>("quantizer");
    // Gate-0b anchoring: open the previous tree; it must outlive the build.
    std::unique_ptr<tree::IVFTreeIndex> anchor_idx;
    std::unique_ptr<tree::IVFTreeIndex> carry_idx;  // carry source without --anchor-quantizers
    io::ZfsIoStats zfs_before{};
    const io::IoConfig io_cfg = io_config_from_cli(p);
    {
        const std::string ap = p.get<std::string>("anchor-quantizers");
        if (!ap.empty()) {
            anchor_idx = tree::IVFTreeIndex::open(ap, 0, 1, 0, false, &io_cfg);
            if (p.exist("io-stats") && !zfs_before.valid) { anchor_idx->sample_zfs(); zfs_before = anchor_idx->io_stats().zfs; }
            cfg.anchor_quantizers = anchor_idx.get();
            std::cerr << "build-tree: anchoring quantizers to '" << ap
                      << "' (" << anchor_idx->quantizer_type() << ")\n";
        }
    }
    {
        // Gate-0d routing carry: same previous tree as the quantizer anchor.
        const std::string cp = p.get<std::string>("carry-routing");
        if (!cp.empty()) {
            const std::string ap = p.get<std::string>("anchor-quantizers");
            if (ap.empty()) {
                // Routing carried, grid (re)fitted on this build: the previous
                // tree is only the routing source (D.7 refit + one-shot
                // re-encode of every row).
                carry_idx = tree::IVFTreeIndex::open(cp, 0, 1, 0, false, &io_cfg);
                cfg.carry_routing = carry_idx.get();
            } else if (cp != ap) {
                throw Error(ErrorCode::InvalidParam,
                            "build-tree: --carry-routing must name the same tree "
                            "as --anchor-quantizers (got '" + cp + "' vs '" + ap +
                            "'): the quantizer grid is carried together with the "
                            "routing state");
            }
            if (cp == ap)
                cfg.carry_routing = anchor_idx.get();
            cfg.carry_membership = p.exist("carry-membership");
            cfg.carry_centroids = p.exist("carry-centroids") || cfg.carry_membership;
            cfg.carry_pca = p.exist("carry-pca") || cfg.carry_membership;
            cfg.carry_plane = p.exist("carry-plane") || cfg.carry_membership;
            if (!cfg.carry_centroids && !cfg.carry_pca && !cfg.carry_plane &&
                !cfg.carry_membership)
                throw Error(ErrorCode::InvalidParam,
                            "build-tree: --carry-routing needs at least one of "
                            "--carry-centroids, --carry-pca, --carry-plane, "
                            "--carry-membership");
            std::cerr << "build-tree: carrying routing from '" << cp
                      << "' (centroids=" << cfg.carry_centroids
                      << " pca=" << cfg.carry_pca
                      << " plane=" << cfg.carry_plane
                      << " membership=" << cfg.carry_membership << ")\n";
        }
    }
    if (p.exist("prq-nsplits"))
        cfg.params.prq_nsplits = p.get<uint32_t>("prq-nsplits");
    if (p.exist("prq-beam-size"))
        cfg.params.prq_beam_size = p.get<uint32_t>("prq-beam-size");
    if (p.exist("prq-encode-mode"))
        cfg.params.prq_encode_mode = p.get<std::string>("prq-encode-mode");
    if (p.exist("prq-icm-iters"))
        cfg.params.prq_icm_iters = p.get<uint32_t>("prq-icm-iters");
    if (p.exist("prq-ils-iters"))
        cfg.params.prq_ils_iters = p.get<uint32_t>("prq-ils-iters");
    if (p.exist("prq-ils-perturb"))
        cfg.params.prq_ils_perturb = p.get<uint32_t>("prq-ils-perturb");
    if (p.exist("prq-lsq-train-iters"))
        cfg.params.prq_lsq_train_iters =
            p.get<uint32_t>("prq-lsq-train-iters");

    // In-build routing plane (default on, any source — fbin AND parquet).
    // The plane rides the build's training sample + emission pass; no
    // post-build corpus re-read (that was the v1 attach flow).
    if (!p.exist("no-plane-attach")) {
        const std::string enc_s = p.get<std::string>("plane-enc");
        if (enc_s == "u4lm") cfg.plane_enc = tree::PlaneEncoding::U4LM;
        else if (enc_s == "u4lm_pv") cfg.plane_enc = tree::PlaneEncoding::U4LM_PV;
        else if (enc_s == "b1g") cfg.plane_enc = tree::PlaneEncoding::B1G;
        else {
            std::cerr << "build-tree: unknown --plane-enc '" << enc_s
                      << "' (skipping plane)\n";
            return 1;
        }
        cfg.plane_attach = true;
        cfg.plane_rank = static_cast<uint16_t>(
            p.get<uint32_t>("plane-rank"));
        cfg.plane_train_rows = p.get<uint32_t>("plane-train-rows");
        const std::string layout_s = p.get<std::string>("plane-layout");
        if (layout_s == "blob") cfg.plane_layout = 0;
        else if (layout_s == "leaf") cfg.plane_layout = 1;
        else {
            std::cerr << "build-tree: unknown --plane-layout '" << layout_s
                      << "' (expected blob|leaf)\n";
            return 1;
        }
    }

    const std::string metric = p.get<std::string>("metric");
    cfg.params.metric = (metric == "ip") ? MetricKind::InnerProduct
                                          : MetricKind::L2Sq;

    // Load filter column data sidecar (.fdat) if provided.
    const std::string fdat_path = p.get<std::string>("filter-data");
    if (!fdat_path.empty()) {
        auto fdat = tree::read_filter_data(fdat_path);
        cfg.filter_schema = fdat.schema;
        cfg.filter_column_data = std::move(fdat.cols);
        if (fdat.has_payload) {
            cfg.filter_schema.has_payload = true;
            cfg.payload_data = fdat.payload_data.data();
            cfg.payload_offsets = fdat.payload_offsets.data();
            cfg.payload_offsets_count = fdat.payload_offsets.size();
        }
        std::cerr << "loaded filter data: " << fdat.n_rows << " rows, "
                  << fdat.schema.columns.size() << " columns"
                  << (fdat.has_payload ? ", with payload" : "") << "\n";
    }

    const std::string input_path = p.get<std::string>("input");
    const std::string input_tree_path = p.get<std::string>("input-tree");
    if (input_path.empty() == input_tree_path.empty()) {
        std::cerr << "build-tree: give exactly one of --input <fbin/parquet> "
                     "or --input-tree <tree>\n";
        return 1;
    }
    std::unique_ptr<tree::IVFTreeIndex> src_tree;
    std::unique_ptr<FbinSource> fbin_src;
    if (!input_tree_path.empty()) {
        src_tree = tree::IVFTreeIndex::open(input_tree_path, 0, 1, 0, false, &io_cfg);
        if (p.exist("io-stats")) { src_tree->sample_zfs(); zfs_before = src_tree->io_stats().zfs; }
        std::cerr << "build-tree: input = reconstructions of '" << input_tree_path
                  << "' (quantizer=" << src_tree->quantizer_type() << ", n="
                  << src_tree->n_vectors() << ", dim=" << src_tree->dim()
                  << "), decoded on the fly\n";
    }
    MarginalHistFile hist_in;
    sextant::MarginalHistogram hist_in_view;
    if (p.exist("fit-from-histogram")) {
        hist_in = read_marginal_histogram(p.get<std::string>("fit-from-histogram"));
        hist_in_view = hist_in.view();
        cfg.fit_histogram = &hist_in_view;
        std::cerr << "build-tree: fitting the global quantizer from histogram '"
                  << p.get<std::string>("fit-from-histogram") << "' ("
                  << hist_in.dim << " dims x " << hist_in.bins << " bins, "
                  << hist_in.values << " values)\n";
    }
    const std::string vector_col = p.exist("vector-col")
        ? p.get<std::string>("vector-col") : "embedding";
    const std::string label_file = p.get<std::string>("label-file");
    const bool need_normalize = (metric == "ip");

    // Expand glob patterns (e.g., "train-*.parquet") into a list of paths.
    auto expand_glob = [](const std::string& pattern) -> std::vector<std::string> {
        std::vector<std::string> result;
        // Simple glob using POSIX glob()
        glob_t g;
        memset(&g, 0, sizeof(g));
        int rc = ::glob(pattern.c_str(), GLOB_TILDE | GLOB_BRACE, nullptr, &g);
        if (rc == 0) {
            for (size_t i = 0; i < g.gl_pathc; ++i) {
                result.emplace_back(g.gl_pathv[i]);
            }
        }
        globfree(&g);
        if (result.empty()) {
            // Not a glob or no matches — treat as literal path
            result.push_back(pattern);
        }
        std::sort(result.begin(), result.end());
        return result;
    };

    const std::string hist_out_path = p.get<std::string>("hist-out");
    std::vector<std::vector<float>> hist_edges;
    std::vector<std::vector<uint64_t>> hist_counts, hist_sample;
    std::vector<tree::IVFTreeIndex::BuildConfig::HistSink> hist_sinks;
    if (!hist_out_path.empty()) {
        std::string tok;
        std::istringstream hb(p.get<std::string>("hist-bins"));
        while (std::getline(hb, tok, ',')) {
            if (tok.empty()) continue;
            long b = std::stol(tok);
            if (b < 2) {
                std::cerr << "build-tree: --hist-bins values must be >= 2\n";
                return 1;
            }
            hist_sinks.push_back({static_cast<uint32_t>(b), nullptr, nullptr, nullptr});
        }
        if (hist_sinks.empty()) {
            std::cerr << "build-tree: --hist-out given but --hist-bins is empty\n";
            return 1;
        }
        cfg.hist_sinks = &hist_sinks;
        hist_edges.resize(hist_sinks.size());
        hist_counts.resize(hist_sinks.size());
        hist_sample.resize(hist_sinks.size());
        for (size_t k = 0; k < hist_sinks.size(); ++k) {
            hist_sinks[k].edges = &hist_edges[k];
            hist_sinks[k].counts = &hist_counts[k];
            hist_sinks[k].sample = &hist_sample[k];
        }
        if (src_tree)
            std::cerr << "build-tree: note --hist-out on --input-tree histograms "
                         "RECONSTRUCTIONS, not originals\n";
    }

    // Moments of originals: --moments-out accumulates in the sample pass;
    // --pca-from-moments loads a file written by it. Both bound to the
    // source's dimension once the source exists (the lambda below).
    const std::string moments_out_path = p.get<std::string>("moments-out");
    const std::string moments_in_path = p.get<std::string>("pca-from-moments");
    if (!moments_in_path.empty() && cfg.carry_pca) {
        std::cerr << "build-tree: --pca-from-moments takes the basis from the "
                     "moments; it cannot be combined with --carry-pca\n";
        return 1;
    }
    std::unique_ptr<MomentAccumulator> moments_acc;
    std::unique_ptr<MomentAccumulator> moments_in;
    if (!moments_in_path.empty()) {
        moments_in = std::make_unique<MomentAccumulator>(
            MomentAccumulator::load(moments_in_path));
        cfg.moments_in = moments_in.get();
    }
    auto attach_moments = [&](const VectorSource& source) {
        if (!moments_out_path.empty()) {
            moments_acc = std::make_unique<MomentAccumulator>(source.dim());
            cfg.moments_out = moments_acc.get();
        }
        if (moments_in && moments_in->dim() != source.dim()) {
            throw Error(ErrorCode::InvalidParam,
                        "build-tree: --pca-from-moments: moments have dim " +
                        std::to_string(moments_in->dim()) +
                        " but the input has dim " +
                        std::to_string(source.dim()) + " — rebuild the moments");
        }
    };

    bool is_parquet = !src_tree && input_path.size() >= 8 &&
        input_path.compare(input_path.size() - 8, 8, ".parquet") == 0;
    // Also check if it's a glob that matches parquet files
    if (!is_parquet && input_path.find('*') != std::string::npos) {
        auto matches = expand_glob(input_path);
        if (!matches.empty() && matches[0].size() >= 8 &&
            matches[0].compare(matches[0].size() - 8, 8, ".parquet") == 0) {
            is_parquet = true;
        }
    }

    const std::string metrics_path = p.get<std::string>("metrics-file");
    std::unique_ptr<metrics::JsonlMetricsSink> metrics_json;
    if (!metrics_path.empty())
        metrics_json = std::make_unique<metrics::JsonlMetricsSink>(metrics_path);
    cfg.metrics_sink = metrics_json.get();  // null = default log line only

    BuildResult result;
    const std::string payload_col = p.get<std::string>("payload-col");
    cfg.bitmap_pages = p.get<uint32_t>("bitmap-pages");
    cfg.legacy_sketch_pca = p.exist("legacy-sketch-pca");
    // Lineage provenance (manifest [lineage]): what this build's fitted
    // state derives from, and the reconstruction generation (a build from
    // --input-tree reconstructions is parent generation + 1).
    cfg.lineage_built_from =
        src_tree ? "reconstructions:" + input_tree_path : input_path;
    cfg.lineage_generation = src_tree
        ? src_tree->manifest().lineage.generation + 1u : 0u;
    // Engine rule guard: reconstruction-input builds may not FIT anything;
    // they must carry (--anchor-quantizers) or fit from a histogram of
    // originals (--fit-from-histogram).
    cfg.training_input_is_reconstructions = src_tree != nullptr;
    if (!payload_col.empty()) {
        if (!fdat_path.empty()) {
            std::cerr << "build-tree: --payload-col and --filter-data are "
                         "mutually exclusive (payload comes from the parquet "
                         "column OR the fdat sidecar)\n";
            return 1;
        }
        if (!is_parquet) {
            std::cerr << "build-tree: --payload-col requires a parquet input\n";
            return 1;
        }
    }
    if (is_parquet) {
        auto shard_paths = expand_glob(input_path);
        bool use_glob = shard_paths.size() > 1 || !label_file.empty();

        if (use_glob) {
            ParquetGlobSource::Config gcfg;
            gcfg.vector_col = vector_col;
            gcfg.payload_col = payload_col;
            gcfg.normalize = need_normalize;
            gcfg.label_file = label_file;
            gcfg.batch_size = 8192;
            // When --filter-data is provided, suppress shard-local filter columns
            // (the builder uses the global cfg.filter_column_data from the fdat).
            gcfg.vectors_only = !fdat_path.empty();
            gcfg.vector_fp16 = p.exist("vector-fp16");
            ParquetGlobSource source(shard_paths, gcfg);
            attach_moments(source);
            if (fdat_path.empty()) {
                cfg.filter_schema = source.schema();
            }
            result = tree::IVFTreeIndex::build_streaming_pca(
                source, p.get<std::string>("index"), cfg);
        } else {
            ParquetSourceConfig pcfg;
            pcfg.vector_col = vector_col;
            pcfg.payload_col = payload_col;
            pcfg.normalize = need_normalize;
            pcfg.vector_fp16 = p.exist("vector-fp16");
            ParquetSource source(shard_paths[0], pcfg);
            attach_moments(source);
            if (fdat_path.empty()) {
                cfg.filter_schema = source.schema();
            }
            result = tree::IVFTreeIndex::build_streaming_pca(
                source, p.get<std::string>("index"), cfg);
        }
    } else if (src_tree) {
        TreeSource source(*src_tree,
            std::max<uint32_t>(1u, p.get<uint32_t>("chunk-vectors")));
        attach_moments(source);
        result = tree::IVFTreeIndex::build_streaming_pca(
            source, p.get<std::string>("index"), cfg);
    } else {
        fbin_src = std::make_unique<FbinSource>(input_path,
            std::max<uint32_t>(1u, p.get<uint32_t>("chunk-vectors")));
        attach_moments(*fbin_src);
        result = tree::IVFTreeIndex::build_streaming_pca(
            *fbin_src, p.get<std::string>("index"), cfg);
    }
    if (p.exist("io-stats")) {
        io::ZfsIoStats z0;
        {
            // Pool-wide delta of the whole build: re-read the counters now,
            // the "before" sample was taken right after the inputs opened.
            io::ZfsIoStats now;
            if (src_tree) { src_tree->sample_zfs(); now = src_tree->io_stats().zfs; z0 = zfs_before; }
            else if (anchor_idx) { anchor_idx->sample_zfs(); now = anchor_idx->io_stats().zfs; z0 = zfs_before; }
            else { z0 = {}; now = {}; }
            if (src_tree) print_io_stats("input-tree", src_tree->io_stats(), src_tree->resident_bytes());
            if (anchor_idx) print_io_stats("anchor", anchor_idx->io_stats(), anchor_idx->resident_bytes());
            if (fbin_src) print_io_stats("input-fbin", fbin_src->io_stats(), 0);
            if (now.valid) {
                const io::ZfsIoStats d = io::zfs_delta(z0, now);
                std::cerr << "io-stats[pool-delta]: zfs_direct_read_bytes=" << d.direct_read_bytes
                          << " zfs_arc_read_bytes=" << d.arc_read_bytes
                          << " cached_bytes=" << d.cached_bytes << "\n";
            }
        }
    }
    if (!moments_out_path.empty() && cfg.moments_out) {
        cfg.moments_out->save(moments_out_path);
        std::cerr << "build-tree: wrote moments " << moments_out_path << " ("
                  << cfg.moments_out->dim() << " dims x "
                  << cfg.moments_out->n() << " rows)\n";
    }
    if (!hist_out_path.empty()) {
        const uint32_t dim = result.dim;
        for (size_t k = 0; k < hist_sinks.size(); ++k) {
            const bool multi = hist_sinks.size() > 1;
            const std::string base =
                multi ? hist_out_path + ".b" + std::to_string(hist_sinks[k].bins)
                      : hist_out_path;
            write_marginal_histogram(base, dim, hist_sinks[k].bins,
                                     hist_edges[k].data(), hist_counts[k].data());
            write_marginal_histogram(base + ".sample", dim, hist_sinks[k].bins,
                                     hist_edges[k].data(), hist_sample[k].data());
            std::cerr << "build-tree: wrote histogram " << base << " and "
                      << base << ".sample (" << dim << " dims x "
                      << hist_sinks[k].bins << " bins)\n";
        }
    }
    std::cout << "built tree index (pca) '" << result.index_path
              << "': n=" << result.n_vectors
              << " dim=" << result.dim
              << " m4=" << static_cast<int>(result.pq_m)
              << " in " << result.build_time_sec << "s"
              << " (cpu " << result.cpu_time_sec << "s, util "
              << (result.build_time_sec > 0
                      ? 100.0 * result.cpu_time_sec / result.build_time_sec : 0.0)
              << "%, src_wait " << result.source_wait_sec << "s, read "
              << result.bytes_read << "B, peak rss " << result.peak_rss_bytes
              << "B)\n";
    print_lineage(result.index_path);

    return 0;
}

// Print a tree's [lineage] provenance (used after build and by tree-lineage).
static void print_lineage(const std::string& path) {
    auto idx = sextant::tree::IVFTreeIndex::open(path, 0, 1, 0, false, nullptr);
    const auto& lin = idx->manifest().lineage;
    std::cout << "tree-lineage: uuid=" << idx->tree_uuid()
              << " built_from=" << (lin.built_from.empty() ? "(unknown)" : lin.built_from)
              << " parent=" << (lin.parent_tree.empty() ? "-" : lin.parent_tree)
              << " carried=" << (lin.carried.empty() ? "-" : lin.carried)
              << " basis=" << (lin.basis_origin.empty() ? "(unknown)" : lin.basis_origin)
              << " generation=" << lin.generation
              << " coder=" << (lin.coder.empty() ? "(unknown)" : lin.coder) << "\n";
}

// tree-lineage: print a tree's recorded provenance (manifest [lineage]).
int cmd_tree_lineage(int argc, char* argv[]) {
    cmdline::parser p;
    p.add<std::string>("file", 0, "Tree index file", true);
    p.parse_check(argc, argv);
    print_lineage(p.get<std::string>("file"));
    return 0;
}

// ---------------------------------------------------------------------------
// tree-search: search a hierarchical IVF tree index
// ---------------------------------------------------------------------------

namespace {

// Split a delimiter-separated string into a vector of non-empty tokens.
std::vector<std::string> split_on(char delim, const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == delim) { out.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// Parse one "--filter" predicate string ("column:op:value[:value2...]") into a
// Predicate. Returns false and prints to stderr on a malformed spec.
bool parse_filter_predicate(const std::string& filter_str, sextant::Predicate& pred) {
    using sextant::PredicateOp;
    const std::vector<std::string> parts = split_on(':', filter_str);
    if (parts.size() < 3) {
        std::cerr << "malformed --filter (need column:op:value): " << filter_str << "\n";
        return false;
    }

    pred = sextant::Predicate{};
    pred.column = parts[0];
    const std::string& op_str = parts[1];
    // String values may themselves contain ':' (e.g. url:eq:https://...),
    // so for the string-valued ops below the value is everything after the
    // second colon, rejoined.
    std::string val_str = parts[2];
    const auto join_tail = [&]() {
        for (size_t i = 3; i < parts.size(); ++i) {
            val_str += ':';
            val_str += parts[i];
        }
    };

    if      (op_str == "eq")            pred.op = PredicateOp::Eq;
    else if (op_str == "ne")            pred.op = PredicateOp::NotEq;
    else if (op_str == "lt")            pred.op = PredicateOp::Lt;
    else if (op_str == "le")            pred.op = PredicateOp::Le;
    else if (op_str == "gt")            pred.op = PredicateOp::Gt;
    else if (op_str == "ge")            pred.op = PredicateOp::Ge;
    else if (op_str == "between")       pred.op = PredicateOp::Between;
    else if (op_str == "prefix")        pred.op = PredicateOp::Prefix;
    else if (op_str == "in")            pred.op = PredicateOp::In;
    else if (op_str == "not_in")        pred.op = PredicateOp::NotIn;
    else if (op_str == "contains")      pred.op = PredicateOp::Contains;
    else if (op_str == "contains_any")  pred.op = PredicateOp::ContainsAny;
    else if (op_str == "contains_all")  pred.op = PredicateOp::ContainsAll;
    else if (op_str == "geo_radius")    pred.op = PredicateOp::GeoRadius;
    else if (op_str == "geo_box")       pred.op = PredicateOp::GeoBox;
    else {
        std::cerr << "unknown filter op: " << op_str << "\n";
        return false;
    }

    // Populate value fields based on the op semantics.
    //   value/value2/value3/value4 (double): Between(low,high),
    //     GeoRadius(lat,lng) + radius_km, GeoBox(min_lat,min_lng,max_lat,max_lng).
    //   str_value (string): Eq/NotEq/Prefix on string columns, Contains element.
    //   values (vector<string>): In/NotIn membership, ContainsAny/ContainsAll sets.
    switch (pred.op) {
        case PredicateOp::Between:
            if (parts.size() < 4) {
                std::cerr << "between needs low:high: " << filter_str << "\n";
                return false;
            }
            pred.value  = std::stod(val_str);
            pred.value2 = std::stod(parts[3]);
            break;
        case PredicateOp::GeoRadius:
            // lat_col:lng_col:geo_radius:lat:lng:radius_km
            if (parts.size() < 6) {
                std::cerr << "geo_radius needs lat_col:lng_col:geo_radius:lat:lng:radius_km: "
                          << filter_str << "\n";
                return false;
            }
            pred.geo_lng_column = parts[1];               // lng column name
            pred.value     = std::stod(parts[3]);          // center lat
            pred.value2    = std::stod(parts[4]);          // center lng
            pred.radius_km = std::stod(parts[5]);          // radius km
            break;
        case PredicateOp::GeoBox:
            // lat_col:lng_col:geo_box:lat_min:lat_max:lng_min:lng_max
            // schema.hpp: value=min_lat, value2=min_lng, value3=max_lat, value4=max_lng
            if (parts.size() < 7) {
                std::cerr << "geo_box needs lat_col:lng_col:geo_box:lat_min:lat_max:lng_min:lng_max: "
                          << filter_str << "\n";
                return false;
            }
            pred.geo_lng_column = parts[1];               // lng column name
            pred.value  = std::stod(parts[3]);            // lat_min
            pred.value3 = std::stod(parts[4]);            // lat_max
            pred.value2 = std::stod(parts[5]);            // lng_min
            pred.value4 = std::stod(parts[6]);            // lng_max
            break;
        case PredicateOp::In:
        case PredicateOp::NotIn:
            join_tail();
            pred.values = split_on(',', val_str);
            break;
        case PredicateOp::Contains:
            join_tail();
            pred.str_value = val_str;
            break;
        case PredicateOp::ContainsAny:
        case PredicateOp::ContainsAll:
            // Comma-separated set elements. The engine folds str_value + values
            // together, so stash the first element in str_value and the rest in
            // values to mirror how the other set ops are populated.
            {
                auto elems = split_on(',', val_str);
                if (!elems.empty()) {
                    pred.str_value = std::move(elems.front());
                    pred.values.assign(std::make_move_iterator(elems.begin() + 1),
                                       std::make_move_iterator(elems.end()));
                }
            }
            break;
        case PredicateOp::Prefix:
        case PredicateOp::Eq:
        case PredicateOp::NotEq:
            // Could be string or numeric. Try numeric first; fall back to
            // string. Rejoin ':'-bearing tails first (urls, timestamps);
            // std::stod rejects any string with interior colons anyway, so
            // numeric specs (which never contain ':') are unaffected.
            join_tail();
            try { pred.value = std::stod(val_str); }
            catch (...) { pred.str_value = val_str; }
            break;
        default:
            // Lt/Le/Gt/Ge: numeric comparison.
            try { pred.value = std::stod(val_str); }
            catch (...) {
                std::cerr << "non-numeric value for numeric op '" << op_str
                          << "': " << val_str << "\n";
                return false;
            }
            break;
    }
    return true;
}

}  // namespace

int cmd_tree_search(int argc, char* argv[]) {
    using namespace sextant;

    cmdline::parser p;
    p.add<std::string>("index", 0, "Tree index file", true);
    p.add<std::string>("query", 0, "Query vectors (.fbin or .parquet)", true);
    p.add<std::string>("ground-truth", 0, "Ground-truth .gtmm file (GTMM format)", false, "");
    p.add<uint32_t>("topk", 0, "K nearest neighbors", false, 10);
    p.add<uint32_t>("n-probe", 0, "Root probe count (0=manifest default)", false, 0);
    p.add<uint32_t>("n-probe-ln", 0, "Leaf probe count per root child (0=manifest)", false, 0);
    p.add<float>("probe-fraction", 0,
        "Probe budget as a corpus fraction (0=manifest default, baked at "
        "build as min(0.5, 500K/n) vectors/query): "
        "select root children nearest-first until their cumulative subtree "
        "extent reaches this fraction, then probe all their leaves. "
        "Scale-stable where counts are not (measured dbpedia 100K→933K: "
        "f=0.25 ≈0.96, f=0.5 ≈0.99 recall@10). Ignored when --n-probe > 0.",
        false, 0.0f);
    p.add<uint32_t>("fastscan-w", 0, "Rerank shortlist per shard (0=300)", false, 0);
    p.add("no-plane", 0,
        "Disable stage-1 plane routing (legacy centroid descent) even "
        "when the index carries a routing plane. WARNING: the plane is "
        "also routing precision under probe starvation — on hard query "
        "tiers at low probe fractions, disabling it can more than halve "
        "recall (measured 23M geocoder corpus, no-city tier: 0.59 → 0.26 "
        "recall@10 at f=0.02). Only disable for easy, warm workloads.");
    p.add<float>("plane-pre-prune", 0,
        "Two-stage routing: fraction of leaves (by PCA centroid "
        "distance, page-weighted) surviving to the plane sweep "
        "(0.25=measured best, 0=off)",
        false, 0.25f);
    p.add("no-rerank", 0, "Disable FP32 rerank (use raw PQ distances)");
    p.add<std::string>("exact-rerank-base", 0,
        "Original base .fbin (mmap'd read-only): rerank against the TRUE "
        "vectors instead of decoded quantized codes — removes the "
        "quantization ranking error entirely (harness-measured: perfect "
        "recall AND faster than decode-rerank). Implies rerank. Must be "
        "the corpus this tree was built from, in build row order.",
        false, "");
    p.add<float>("adaptive-probe-gap", 0, "Geometric gap pruning (0=manifest)", false, 0.0f);
    p.add<float>("adaptive-w-gap", 0,
        "Adaptive shortlist cut: truncate results at the first reranked "
        "distance gap past k. Default -1 = AUTO: tau per scan-code size "
        "(2.5 at 384B codes, validated CulturaX +4pp recall@10 iso-QPS; "
        "5.0 below 192B — shallow codes need a deeper cut). 0 = off "
        "(fixed top-k). Results become a variable-length shortlist the "
        "caller re-scores.", false, -1.0f);
    p.add<uint32_t>("threads", 0, "Search threads (0=auto)", false, 0);
    p.add<int>("scan-i8", 0,
        "Scalar scan kernel i8 SDOT/VNNI mode (-1=auto: int8 on AVX512/VNNI, "
        "float otherwise; 0=float FMA, 1=int8, 2=int8+dual residual); "
        "uniform and shared-shape families",
        false, -1);
    p.add<uint32_t>("search-threads", 0,
        "Within-query leaf-parallel scan threads (0=serial; orthorgonal to --threads)", false, 0);
    p.add<int>("expand-min-refs", 0,
        "Batch sweep expanded-code staging threshold: minimum (query,leaf) "
        "refs before a leaf's packed 4-bit codes are expanded into a "
        "per-thread 1B/dim scratch and scanned with the pure-dot kernel "
        "(ARM only; -1=auto: 8 on NEON DotProd builds, off elsewhere; "
        "0=force where supported; >0=explicit). Results identical either "
        "way.", false, -1);
    p.add<uint32_t>("batch-window", 0,
        "Subtree-major batch mode: queries per search_batch window. Routes "
        "the window, inverts probe sets, and sweeps each UNIQUE probed leaf "
        "once in page order (coalesced I/O at zero engine DRAM; results "
        "identical to per-query search). 0 = per-query search. Incompatible "
        "with payload output", false, 0);
    p.add<uint32_t>("cache-mb", 0,
        "Engine-owned leaf cache in MiB (0=off: per-query direct reads). Warm results "
        "with a cache must be labeled with this size (BENCHMARK_RULES)", false, 0);
    p.add<uint32_t>("cache-window-pct", 0,
        "LeafCache W-TinyLFU window as % of capacity (default 1, Caffeine)", false, 1);
    p.add<uint32_t>("plane-cache-mb", 0,
        "Accepted and IGNORED (the plane sweep reads every leaf's blocks "
        "once per batch through the access layer; a cache never paid off).",
        false, 0);
    p.add<uint32_t>("passes", 0,
        "Run the query set N times. N>=2 discards the first pass as warmup "
        "and times the rest (BENCHMARK_RULES warm measurement; combine with "
        "--cache-mb and report the cache size with the result)", false, 1);
    p.add<std::string>("metrics-file", 0,
        "Append search window metrics as one JSON line (search.* field names)", false, "");
    p.add<uint32_t>("io-unit", 0,
        "Access-layer unit in KiB (the dataset's ZFS recordsize: 1024 on "
        "/mnt/sextant, 128 on /mnt/sextant-sm; 0 = auto-detect)", false, 0);
    p.add("io-stats", 0,
        "Print the access-layer I/O counters (engine bytes read, over-read, "
        "in-flight, latency) and the ZFS iostats delta of the run (direct vs "
        "arc read bytes, Cached).");
    p.add<std::string>("output", 0, "Output file (default stdout)", false, "");
    p.add<std::string>("filter", 0,
        "Filter predicate (repeatable: pass --filter multiple times for AND). "
        "Format: column:op:value[:value2...]. "
        "Ops: eq,ne,lt,le,gt,ge,between,prefix,in,not_in,contains,"
        "contains_any,contains_all,geo_radius,geo_box. "
        "Numeric: year:eq:2020 year:between:2010:2020 "
        "String: category:eq:cs.AI category:prefix:cs. "
        "Set: tags:contains:ml tags:contains_any:ml,ai tags:contains_all:ml,ai. "
        "Multi-value: cat:in:a,b cat:not_in:x,y. "
        "Geo: lat_col:lng_col:geo_radius:lat:lng:radius_km lat_col:lng_col:geo_box:lat_min:lat_max:lng_min:lng_max.",
        false, "");
    p.add<std::string>("log-level", 0, "debug/info/warn/error", false, "info");
    p.add<std::string>("vector-col", 0, "Vector column name for parquet queries (default: emb)", false, "emb");
    p.add("with-payload", 0,
          "Fetch + print opaque payload blobs with results");
    p.add("payload-text", 0,
          "With --with-payload: print blobs as raw text instead of hex");
    p.add("with-vectors", 0,
          "Decode + append the stored (fp16-accurate) vector of each result "
          "as a comma-separated float column — enables client-side MMR / "
          "diversity rerank without keeping the raw embedding matrix");
    // The cmdline library only keeps the LAST value of a repeated option, so
    // collect every --filter occurrence from argv ourselves (supports AND of
    // multiple predicates). Both "--filter X" and "--filter=X" forms are
    // handled; cmdline still sees the flags (harmlessly overwriting its single
    // "filter" slot) — we ignore its parsed value and use this vector instead.
    std::vector<std::string> filter_strings;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--filter") {
            if (i + 1 < argc) filter_strings.emplace_back(argv[++i]);
        } else if (arg.rfind("--filter=", 0) == 0) {
            filter_strings.emplace_back(arg.substr(9));
        }
    }

    p.parse_check(argc, argv);

    {
        const auto lvl = p.get<std::string>("log-level");
        if (lvl == "debug") set_log_level(LogLevel::Debug);
        else if (lvl == "warn") set_log_level(LogLevel::Warn);
        else if (lvl == "error") set_log_level(LogLevel::Error);
    }

    const bool with_payload = p.exist("with-payload");
    const bool payload_text = p.exist("payload-text");
    const bool with_vectors = p.exist("with-vectors");
    if (with_payload || with_vectors) {
        // broken pending segmented storage / ABI v2
        std::cerr << "tree-search: --with-payload / --with-vectors are broken "
                     "pending segmented storage / ABI v2 (leaf pointers no "
                     "longer outlive a search)\n";
        return 1;
    }

    // Scalar scan kernel selection: resolved into the coder's params at
    // open (must precede open — the factory reads the override once).
    // Default -1 = auto (AVX512/VNNI when available), matching the C-API.
    sextant::tree::set_scan_i8_override(p.exist("scan-i8")
        ? p.get<int>("scan-i8") : -1);
    const io::IoConfig io_cfg = io_config_from_cli(p);
    auto idx = sextant::tree::IVFTreeIndex::open(p.get<std::string>("index"),
        static_cast<uint64_t>(p.get<uint32_t>("cache-mb")) * 1024 * 1024,
        p.get<uint32_t>("cache-window-pct"), 0, false, &io_cfg);
    io::ZfsIoStats zfs_before{};
    if (p.exist("io-stats")) {
        idx->sample_zfs();
        zfs_before = idx->io_stats().zfs;
    }

    // Read query file (.fbin or .parquet).
    const std::string query_path = p.get<std::string>("query");
    const bool query_is_parquet = query_path.size() >= 8 &&
        query_path.compare(query_path.size() - 8, 8, ".parquet") == 0;

    // Determine if queries need normalization (IP metric = cosine on unit vecs).
    const bool need_normalize =
        idx->metric() == sextant::MetricKind::InnerProduct;

    uint32_t qdim = 0, qcount = 0;
    std::vector<float> queries;

    if (query_is_parquet) {
        // Read queries from parquet (list<float> or FLBA).
        ParquetSourceConfig pcfg;
        pcfg.vector_col = p.exist("vector-col")
            ? p.get<std::string>("vector-col") : "emb";
        pcfg.normalize = need_normalize;
        ParquetSource qsrc(query_path, pcfg);
        qdim = qsrc.dim();
        qcount = static_cast<uint32_t>(qsrc.count());
        queries.resize(static_cast<size_t>(qcount) * qdim);
        Chunk chunk;
        size_t offset = 0;
        while (qsrc.next(chunk)) {
            std::memcpy(&queries[offset], chunk.vectors,
                        static_cast<size_t>(chunk.count) * qdim * sizeof(float));
            offset += static_cast<size_t>(chunk.count) * qdim;
        }
    } else {
        FbinHeader qh;
        if (!read_fbin_header(query_path, qh) ||
            qh.dim != idx->dim()) {
            std::cerr << "tree-search: invalid query file (dim=" << qh.dim
                      << ", expected " << idx->dim() << ")\n";
            return 1;
        }
        qdim = qh.dim;
        qcount = qh.n;
        queries.resize(static_cast<size_t>(qcount) * qdim);
        fbin_io::FbinReader(query_path).read_rows(0, qcount, queries.data());
        if (need_normalize) {
            for (uint32_t i = 0; i < qcount; ++i) {
                simd::normalize_row_f32(&queries[i * qdim], qdim);
            }
        }
    }

    if (qdim != idx->dim()) {
        std::cerr << "tree-search: query dim " << qdim
                  << " != index dim " << idx->dim() << "\n";
        return 1;
    }

    const uint32_t k = p.get<uint32_t>("topk");
    uint32_t num_threads = p.get<uint32_t>("threads");
    if (num_threads == 0)
        num_threads = std::max(1u, std::thread::hardware_concurrency());

    SearchConfig scfg;
    scfg.k = k;
    scfg.n_probe = p.get<uint32_t>("n-probe");
    scfg.n_probe_ln = p.get<uint32_t>("n-probe-ln");
    scfg.probe_fraction = p.get<float>("probe-fraction");
    scfg.fastscan_W = p.get<uint32_t>("fastscan-w");
    scfg.rerank = !p.exist("no-rerank");
    scfg.adaptive_w_gap = p.get<float>("adaptive-w-gap");
    if (scfg.adaptive_w_gap < 0) {
        // AUTO: tau calibrated per scan-code size (archived doc:
        // tau 2-3 for 384B codes; 5-10 for the low-byte tiers).
        const uint32_t cs = idx->coder().code_size();
        scfg.adaptive_w_gap = cs >= 288 ? 2.5f : 5.0f;
        std::cerr << "adaptive-w-gap: auto -> " << scfg.adaptive_w_gap
                  << " (code_size " << cs << "B)\n";
    }
    scfg.use_plane = !p.exist("no-plane");
    scfg.plane_pre_prune = p.get<float>("plane-pre-prune");
    scfg.adaptive_probe_gap = p.get<float>("adaptive-probe-gap");
    scfg.search_threads = p.get<uint32_t>("search-threads");
    scfg.batch_expand_min_refs = p.get<int>("expand-min-refs");
    const uint32_t batch_window = p.get<uint32_t>("batch-window");
    if (batch_window > 0) {
        if (with_payload) {
            std::cerr << "tree-search: --batch-window is incompatible with "
                         "payload output (per-query leaf locations)\n";
            return 1;
        }
        if (with_vectors) {
            std::cerr << "tree-search: --batch-window is incompatible with "
                         "vector output (per-query leaf locations)\n";
            return 1;
        }
        // Batch mode has no cross-query thread pool: search_batch
        // parallelizes internally (route + sweep chunks).
        if (scfg.search_threads == 0) scfg.search_threads = num_threads;
    }

    // Exact-rerank base: mmap the original corpus read-only and hand the
    // engine a pointer (caller-owned, per the SearchConfig contract). The
    // mapping outlives all searches below.
    int erb_fd = -1;
    void* erb_map = nullptr;
    size_t erb_map_len = 0;
    {
        const std::string erb = p.get<std::string>("exact-rerank-base");
        if (!erb.empty()) {
            FbinHeader bh{};
            if (!read_fbin_header(erb, bh)) {
                std::cerr << "tree-search: cannot read '" << erb << "'\n";
                return 1;
            }
            if (bh.dim != idx->dim()) {
                std::cerr << "tree-search: exact-rerank-base dim " << bh.dim
                          << " != index dim " << idx->dim() << "\n";
                return 1;
            }
            erb_fd = ::open(erb.c_str(), O_RDONLY);
            if (erb_fd < 0) {
                std::cerr << "tree-search: open '" << erb << "' failed\n";
                return 1;
            }
            struct stat st{};
            if (::fstat(erb_fd, &st) != 0 ||
                static_cast<uint64_t>(st.st_size) <
                    8 + static_cast<uint64_t>(bh.n) * bh.dim * 4) {
                std::cerr << "tree-search: exact-rerank-base truncated\n";
                return 1;
            }
            erb_map_len = static_cast<size_t>(st.st_size);
            erb_map = ::mmap(nullptr, erb_map_len, PROT_READ, MAP_PRIVATE,
                             erb_fd, 0);
            if (erb_map == MAP_FAILED) {
                std::cerr << "tree-search: mmap of '" << erb << "' failed\n";
                return 1;
            }
            scfg.exact_rerank_base = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(erb_map) + 8);
            scfg.rerank = true;
        }
    }

    // Parse every collected --filter predicate (AND-composed).
    for (const std::string& fs : filter_strings) {
        Predicate pred;
        if (!parse_filter_predicate(fs, pred))
            return 1;
        std::cerr << "filter: " << pred.column << " " << fs << "\n";
        scfg.predicates.push_back(std::move(pred));
    }

    // Load ground truth if provided.
    //   .gtmm — canonical GTMM (see include/sextant/ground_truth.hpp):
    //          [magic][n][k][metric] + per-query [ids k×u32][dists k×f32].
    //          (The legacy headerless format is removed; the reader
    //          hard-errors on it.)
    //   .parquet — carquet-read: requires "neighbors_id" column (int64 list).
    //          Variable-length neighbor lists supported.
    std::vector<std::vector<RowId>> gt;
    const std::string gt_path = p.get<std::string>("ground-truth");
    if (!gt_path.empty()) {
        const bool is_parquet = gt_path.size() >= 8 &&
            gt_path.compare(gt_path.size() - 8, 8, ".parquet") == 0;
        if (is_parquet) {
            // --- Parquet GT via carquet ---
            carquet_error_t cerr = {};
            carquet_reader_t* raw_reader =
                carquet_reader_open(gt_path.c_str(), nullptr, &cerr);
            if (!raw_reader) {
                std::cerr << "tree-search: cannot open GT parquet '" << gt_path
                          << "'\n";
                return 1;
            }
            struct CarquetReaderCloser {
                void operator()(carquet_reader_t* r) const {
                    carquet_reader_close(r);
                }
            };
            std::unique_ptr<carquet_reader_t, CarquetReaderCloser> reader(
                raw_reader);

            const carquet_schema_t* fs = carquet_reader_schema(reader.get());
            int32_t gt_col = carquet_schema_find_column(fs, "neighbors_id");
            if (gt_col < 0) {
                // For list columns, find_column matches the leaf name (e.g. "item"),
                // not the parent field name. Fall back to path-prefix matching.
                int32_t n_gt_cols = carquet_schema_num_columns(fs);
                for (int32_t i = 0; i < n_gt_cols; ++i) {
                    const char* path[8];
                    int32_t depth = carquet_schema_column_path(fs, i, path, 8);
                    if (depth > 0 && path[0] &&
                        std::string("neighbors_id") == path[0]) {
                        gt_col = i;
                        break;
                    }
                }
            }
            if (gt_col < 0) {
                std::cerr << "tree-search: GT parquet has no 'neighbors_id' "
                             "column\n";
                return 1;
            }
            const int64_t total_rows = carquet_reader_num_rows(reader.get());

            carquet_batch_reader_config_t bcfg;
            carquet_batch_reader_config_init(&bcfg);
            bcfg.batch_size = 10000;
            carquet_batch_reader_t* raw_br = carquet_batch_reader_create(
                reader.get(), &bcfg, &cerr);
            if (!raw_br) {
                std::cerr << "tree-search: GT batch reader failed\n";
                return 1;
            }
            struct CarquetBRFree {
                void operator()(carquet_batch_reader_t* r) const {
                    carquet_batch_reader_free(r);
                }
            };
            std::unique_ptr<carquet_batch_reader_t, CarquetBRFree> br(raw_br);

            int64_t loaded = 0;
            while (true) {
                carquet_row_batch_t* batch = nullptr;
                carquet_status_t s = carquet_batch_reader_next(br.get(), &batch);
                if (s == CARQUET_ERROR_END_OF_DATA || !batch) break;
                if (s != CARQUET_OK) {
                    std::cerr << "tree-search: GT batch read error\n";
                    return 1;
                }
                const int32_t* offsets = nullptr;
                int64_t n_lists = 0;
                const void* values = nullptr;
                const uint8_t* val_valid = nullptr;
                int64_t n_vals = 0;
                const uint8_t* list_valid = nullptr;
                s = carquet_row_batch_column_list(batch, gt_col, &offsets,
                                                   &n_lists, &values,
                                                   &val_valid, &n_vals,
                                                   &list_valid);
                if (s != CARQUET_OK) {
                    std::cerr << "tree-search: GT list column read error\n";
                    carquet_row_batch_free(batch);
                    return 1;
                }
                const int64_t* vals64 = static_cast<const int64_t*>(values);
                for (int64_t i = 0; i < n_lists; ++i) {
                    const int32_t begin = offsets[i];
                    const int32_t end = offsets[i + 1];
                    std::vector<RowId> neighbors;
                    neighbors.reserve(end - begin);
                    for (int32_t j = begin; j < end; ++j)
                        neighbors.push_back(
                            static_cast<RowId>(vals64[j]));
                    gt.push_back(std::move(neighbors));
                }
                loaded += n_lists;
                carquet_row_batch_free(batch);
            }
            (void)total_rows;
            std::cerr << "loaded parquet ground truth: " << loaded
                      << " queries\n";
        } else {
            std::ifstream gtf(gt_path, std::ios::binary);
            if (gtf) {
                // GTMM format: [magic "GTMM":4B][n:u32][k:u32][metric:u8]
                //               [ids_q0 (k×u32)][dists_q0 (k×f32)]
                //               [ids_q1]... per query (interleaved).
                constexpr uint32_t kGtMagic = 0x4D4D5447u;  // "GTMM" LE
                uint32_t magic = 0;
                gtf.read(reinterpret_cast<char*>(&magic), 4);
                if (magic != kGtMagic) {
                    throw std::runtime_error(
                        "Ground truth file missing GTMM magic. "
                        "Legacy format removed — regenerate with GTMM header.");
                }
                uint32_t gt_n = 0, gt_k = 0;
                gtf.read(reinterpret_cast<char*>(&gt_n), 4);
                gtf.read(reinterpret_cast<char*>(&gt_k), 4);
                uint8_t metric_byte = 0;
                gtf.read(reinterpret_cast<char*>(&metric_byte), 1);
                gt.resize(gt_n);
                std::vector<uint32_t> row(gt_k);
                for (uint32_t i = 0; i < gt_n; ++i) {
                    gtf.read(reinterpret_cast<char*>(row.data()),
                             gt_k * sizeof(uint32_t));
                    gt[i].assign(row.begin(), row.end());
                    gtf.seekg(gt_k * sizeof(float), std::ios::cur);
                }
                std::cerr << "loaded ground truth: " << gt_n << " queries, k="
                          << gt_k << "\n";
            }
        }
    }

    std::ofstream out_file;
    std::ostream* out = &std::cout;
    if (!p.get<std::string>("output").empty()) {
        out_file.open(p.get<std::string>("output"));
        out = &out_file;
    }

    uint64_t total_hits = 0;
    uint64_t total_queries = 0;

    // Queries are already loaded above (from .fbin or .parquet).

    std::vector<std::vector<Candidate>> all_results(qcount);
    using PayloadLoc = std::pair<const uint8_t*, uint32_t>;
    std::vector<std::vector<PayloadLoc>> all_payload_locs;
    const bool with_locs = with_payload || with_vectors;
    if (with_locs) all_payload_locs.resize(qcount);

    const uint32_t passes = std::max(1u, p.get<uint32_t>("passes"));
    auto run_pass = [&]() {
        if (batch_window > 0) {
            // Subtree-major: one search_batch call per window; unique
            // leaves swept once, page-ordered. Results land in the same
            // all_results slots as the per-query path (recall + output
            // code shared).
            //
            // Depth-2 window pipeline: window w+1's routing (LUT/mask/
            // sweep/selection — CPU only, never reads leaf pages)
            // overlaps window w's leaf sweep. The engine serializes the
            // sweeps themselves (scan_stream_mu_): exactly ONE
            // page-ordered leaf stream in flight — concurrent sweeps
            // interleave into random I/O (measured; the pipeline is
            // only sound with that invariant).
            {
                constexpr int kDepth = 3;
                std::vector<std::vector<Candidate>> buf[kDepth];
                std::vector<std::future<void>> fut(kDepth);
                uint32_t base_of[kDepth] = {0, 0};
                int n_live = 0;
                int slot = 0;
                uint32_t next_w = 0;
                auto start = [&](int s) {
                    const uint32_t w0 = next_w;
                    const uint32_t n = std::min(batch_window, qcount - w0);
                    next_w += batch_window;
                    base_of[s] = w0;
                    fut[s] = std::async(std::launch::async,
                                        [&, w0, n, s] {
                        idx->search_batch(
                            &queries[static_cast<size_t>(w0) * qdim],
                            n, k, scfg, buf[s]);
                    });
                    // NB: the CALLER bumps n_live when this is a NEW
                    // window; a reap-restart replaces a finished window
                    // and must not (n_live inflated 2->4 and never
                    // drained — measured).
                };
                if (qcount > 0) { start(0); ++n_live; }
                // Pre-fill every slot BEFORE the first blocking get();
                // starting the next window only after reaping the
                // current one degenerates to serial.
                while (n_live < kDepth && next_w < qcount) {
                    start(n_live); ++n_live;
                }
                while (n_live > 0) {
                    if (fut[slot].valid()) {
                        fut[slot].get();
                        const uint32_t w0 = base_of[slot];
                        const uint32_t n =
                            static_cast<uint32_t>(buf[slot].size());
                        for (uint32_t i = 0; i < n; ++i)
                            all_results[w0 + i] = std::move(buf[slot][i]);
                        buf[slot].clear();
                        buf[slot].shrink_to_fit();
                        if (next_w < qcount)
                            start(slot);
                        else
                            --n_live;
                    }
                    slot = (slot + 1) % kDepth;
                }
            }
            return;
        }
        if (num_threads <= 1) {
            for (uint32_t qi = 0; qi < qcount; ++qi) {
                if (with_locs) {
                    all_results[qi] = idx->search(
                        &queries[static_cast<size_t>(qi) * qdim], k, scfg,
                        &all_payload_locs[qi]);
                } else {
                    all_results[qi] = idx->search(
                        &queries[static_cast<size_t>(qi) * qdim], k, scfg);
                }
            }
        } else {
            // Query-level parallelism: each query is independent.
            std::vector<std::future<void>> futs;
            std::atomic<uint32_t> next_qi{0};
            for (uint32_t t = 0; t < num_threads; ++t) {
                futs.push_back(std::async(std::launch::async, [&]() {
                    while (true) {
                        const uint32_t qi = next_qi.fetch_add(1);
                        if (qi >= qcount) break;
                        if (with_locs) {
                            all_results[qi] = idx->search(
                                &queries[static_cast<size_t>(qi) * qdim], k,
                                scfg, &all_payload_locs[qi]);
                        } else {
                            all_results[qi] = idx->search(
                                &queries[static_cast<size_t>(qi) * qdim], k,
                                scfg);
                        }
                    }
                }));
            }
            for (auto& f : futs) f.get();
        }
    };

    // Discarded warmup pass (BENCHMARK_RULES): with --passes>=2 the first
    // pass fills the engine caches and is not timed.
    if (passes > 1) {
        run_pass();
        (void)idx->search_stats().snapshot_and_reset();
    }

    const auto t0 = std::chrono::steady_clock::now();
    struct rusage ru0{};
    getrusage(RUSAGE_SELF, &ru0);
    const auto cpu0 = static_cast<double>(ru0.ru_utime.tv_sec) +
                      1e-6 * static_cast<double>(ru0.ru_utime.tv_usec) +
                      static_cast<double>(ru0.ru_stime.tv_sec) +
                      1e-6 * static_cast<double>(ru0.ru_stime.tv_usec);

    for (uint32_t pass = 0; pass < (passes > 1 ? passes - 1 : passes); ++pass)
        run_pass();
    // True pass wall (the engine's window accounting sums per-window
    // internals that overlap under the depth-3 pipeline and does not
    // include the serialized sweep stream's lock waits — it can report
    // a third of the real wall). Capture rusage for CPU here too.
    const auto t_search = std::chrono::steady_clock::now();
    const double search_wall =
        std::chrono::duration<double>(t_search - t0).count();
    struct rusage ru_s{};
    getrusage(RUSAGE_SELF, &ru_s);
    const double search_cpu =
        static_cast<double>(ru_s.ru_utime.tv_sec) +
        1e-6 * static_cast<double>(ru_s.ru_utime.tv_usec) +
        static_cast<double>(ru_s.ru_stime.tv_sec) +
        1e-6 * static_cast<double>(ru_s.ru_stime.tv_usec) - cpu0;

    // Tally recall + emit results (serial — I/O bound).
    // Recall metric: fraction of search top-k results that appear in the
    // GT top-k (not the full GT list). This is the standard recall@k:
    // "of the k results returned, how many are true top-k neighbors."
    // (k, not results.size(): the adaptive-W path returns variable-length
    // shortlists — hits anywhere in the returned list count, denominator k.)
    const uint32_t recall_k = std::min(k,
        gt.empty() ? 0 : static_cast<uint32_t>(gt[0].size()));
    for (uint32_t qi = 0; qi < qcount; ++qi) {
        const auto& results = all_results[qi];
        if (!gt.empty() && qi < gt.size()) {
            // Only check against the first recall_k GT entries (true top-k).
            std::unordered_set<RowId> gt_set(
                gt[qi].begin(),
                gt[qi].begin() + std::min(recall_k, static_cast<uint32_t>(gt[qi].size())));
            for (const auto& c : results) {
                if (gt_set.count(c.row_id)) ++total_hits;
            }
            ++total_queries;
        }
        for (uint32_t ri = 0; ri < results.size(); ++ri) {
            const auto& c = results[ri];
            *out << qi << '\t' << c.row_id << '\t' << c.dist;
            if (with_vectors) {
                std::vector<float> vec(idx->dim());
                if (idx->fetch_vector(all_payload_locs[qi][ri].first,
                                      all_payload_locs[qi][ri].second,
                                      vec.data())) {
                    *out << '\t';
                    for (uint32_t d = 0; d < vec.size(); ++d) {
                        if (d) *out << ',';
                        *out << vec[d];
                    }
                }
            }
            if (with_payload) {
                auto blob = idx->fetch_payload(all_payload_locs[qi][ri].first,
                                                all_payload_locs[qi][ri].second);
                *out << '\t' << blob.size() << '\t';
                if (payload_text) {
                    *out << std::string_view(blob);
                } else {
                    // Hex-encode the payload (handles arbitrary binary content).
                    for (char bch : blob) {
                        const uint8_t b = static_cast<uint8_t>(bch);
                        *out << "0123456789abcdef"[b >> 4]
                             << "0123456789abcdef"[b & 0x0f];
                    }
                }
            }
            *out << '\n';
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    // secs spans every TIMED pass (warmup discarded); report mean
    // per-pass throughput, not qcount/secs (which under-reports by
    // the pass count — passes=3 halved every number vs passes=1/2).
    const uint32_t timed_passes = passes > 1 ? passes - 1 : passes;
    const double qps = (secs > 0)
        ? static_cast<double>(qcount) * timed_passes / secs : 0;

    // Search window metrics: engine counters (queries/leaves/bytes_touched/
    // rerank) + window CPU via rusage (accurate at window granularity;
    // per-query rusage under concurrency would misattribute).
    struct rusage ru1{};
    getrusage(RUSAGE_SELF, &ru1);
    const double cpu1 = static_cast<double>(ru1.ru_utime.tv_sec) +
                        1e-6 * static_cast<double>(ru1.ru_utime.tv_usec) +
                        static_cast<double>(ru1.ru_stime.tv_sec) +
                        1e-6 * static_cast<double>(ru1.ru_stime.tv_usec);
    SearchStats::Snapshot st = idx->search_stats().snapshot_and_reset();
    BatchStats::Snapshot bst = idx->batch_stats().snapshot_and_reset();
    const double cpu_win = cpu1 - cpu0;
    const double util = secs > 0 ? cpu_win / secs : 0.0;
    // Mean returned shortlist size (post adaptive-W cut): the shortlist
    // the caller actually sees — what recall@10 containment is measured
    // over. The engine's rerank_count is the pre-cut decode width W (the
    // rerank input); with the W=1000 default the old print showed W,
    // which reads like the query count.
    uint64_t total_results = 0;
    for (const auto& r : all_results) total_results += r.size();
    std::cerr << "metrics: queries=" << st.queries
              << " leaves/query=" << (st.queries ? double(st.leaves_probed) / st.queries : 0.0)
              << " bytes/query=" << (st.queries ? double(st.bytes_touched) / st.queries : 0.0)
              << " shortlist/query=" << (qcount ? double(total_results) / qcount : 0.0)
              << " rerank-candidates/query="
              << (st.queries ? double(st.rerank_count) / st.queries : 0.0);
    {
        const uint64_t cache_ops = st.cache_hits + st.cache_misses;
        if (cache_ops > 0) {
            const uint64_t cache_mb = p.get<uint32_t>("cache-mb");
            const double hit_rate =
                static_cast<double>(st.cache_hits) /
                static_cast<double>(cache_ops);
            std::cerr << " LeafCache=" << cache_mb << "MB"
                      << " hit=" << (100.0 * hit_rate) << "%"
                      << " disk_bytes/query="
                      << (st.queries ? double(st.cache_bytes_filled) / st.queries : 0.0);
        }
    }
    std::cerr << " cpu=" << cpu_win << "s util=" << (100.0 * util) << "%";
    if (st.wall_seconds > 0) {
        const double rshare = static_cast<double>(st.routing_ns) / 1e9 /
                              st.wall_seconds;
        std::cerr << " routing=" << (100.0 * rshare) << "%"
                  << " node_bytes/query="
                  << (st.queries ? double(st.node_bytes_read) / st.queries
                                 : 0.0);
    }
    std::cerr << "\n";
    if (p.exist("io-stats")) {
        idx->sample_zfs();
        io::IoStatsSnapshot io_now = idx->io_stats();
        io_now.zfs = io::zfs_delta(zfs_before, io_now.zfs);
        print_io_stats("index", io_now, idx->resident_bytes());
    }
    double read_stream_gbps = 0, uncoalesced_capacity_qps = 0;
    if (bst.batches > 0) {
        const double fanout = bst.leaves_unique > 0
            ? static_cast<double>(bst.leaf_scans) / bst.leaves_unique
            : 0.0;
        // read_stream_gbps = bytes / summed per-run read waits = mean
        // PER-STREAM sequential bandwidth. uncoalesced_capacity_qps (the
        // immediate-class request-rate ceiling) is only derivable from
        // singleton windows: 1/mean-lonely-sweep-wall; multi-query
        // windows report 0 (measure via scripts/sched_transition rate-1).
        read_stream_gbps =
            bst.read_ns > 0
                ? static_cast<double>(bst.bytes_unique) /
                      static_cast<double>(bst.read_ns)
                : 0.0;
        uncoalesced_capacity_qps =
            (bst.batches > 0 && bst.queries == bst.batches && secs > 0
                 ? static_cast<double>(st.queries) / secs
                 : 0.0);
        std::cerr << "batch: windows=" << bst.batches
                  << " leaves_unique=" << bst.leaves_unique
                  << " fanout=" << fanout
                  << " unique_bytes/query="
                  << (st.queries
                          ? double(bst.bytes_unique) / st.queries : 0.0)
                  << " coalescing="
                  << (bst.bytes_unique > 0
                          ? double(st.bytes_touched) / bst.bytes_unique
                          : 0.0)
                  << "x"
                  << " read_stream=" << read_stream_gbps << "GB/s"
                  << " uncoalesced_capacity=" << uncoalesced_capacity_qps
                  << "QPS\n";
    }
    {
        const std::string mf = p.get<std::string>("metrics-file");
        if (!mf.empty()) {
            metrics::JsonlMetricsSink sink(mf);
            metrics::PhaseMetrics w;
            w.phase = "window";
            w.source = batch_window > 0 ? "tree-search-batch" : "tree-search";
            w.wall_seconds = st.wall_seconds;
            w.cpu_seconds = cpu_win;
            // bytes_touched is the window's leaf traffic; wait counters n/a.
            w.bytes_read = st.bytes_touched;
            w.wait_count = st.queries;
            w.cache_hits = st.cache_hits;
            w.cache_misses = st.cache_misses;
            w.cache_bytes_filled = st.cache_bytes_filled;
            w.routing_seconds =
                static_cast<double>(st.routing_ns) / 1e9;
            w.node_bytes_read = st.node_bytes_read;
            w.batches = bst.batches;
            w.leaves_unique = bst.leaves_unique;
            w.leaf_scans = bst.leaf_scans;
            w.bytes_unique = bst.bytes_unique;
            w.read_ns = bst.read_ns;
            w.scan_ns = bst.scan_ns;
            w.sweep_wall_seconds =
                static_cast<double>(bst.sweep_wall_ns) / 1e9;
            w.read_stream_gbps = read_stream_gbps;
            w.uncoalesced_capacity_qps = uncoalesced_capacity_qps;
            w.timestamp = std::chrono::duration<double>(
                t0.time_since_epoch()).count();
            sink.emit(w);
            // True wall/cpu of the timed search passes — the authoritative
            // number; the "window" record above carries engine-internal
            // per-window accounting (overlapping, sweep-lock waits
            // excluded).
            metrics::PhaseMetrics sp;
            sp.phase = "search";
            sp.source = "tree-search-passes";
            sp.wall_seconds = search_wall;
            sp.cpu_seconds = search_cpu;
            sp.wait_count = qcount;
            sp.timestamp = std::chrono::duration<double>(
                t0.time_since_epoch()).count();
            sink.emit(sp);
        }
    }

    std::cerr << "\n═══ Tree Search Results ═══\n";
    std::cerr << "queries: " << qcount << "\n";
    std::cerr << "k: " << k << "\n";
    std::cerr << "time: " << secs << "s (" << qps << " QPS)\n";
    {
        uint64_t len_sum = 0;
        for (const auto& r : all_results) len_sum += r.size();
        if (!all_results.empty()) {
            const double mean_len =
                static_cast<double>(len_sum) / all_results.size();
            std::cerr << "mean results/query: " << mean_len << "\n";
            // With --adaptive-w-gap the engine deliberately returns
            // variable-length shortlists of up to W ids (gap-truncated
            // past k) — mean > k is expected, not a bug.
            if (mean_len > k + 0.5 && scfg.adaptive_w_gap > 0.0f)
                std::cerr << "  (adaptive-W shortlists: up to "
                          << scfg.fastscan_W << " ids, gap-cut past k="
                          << k << ")\n";
        }
    }
    if (total_queries > 0) {
        const float recall = float(total_hits) / (total_queries * k);
        std::cerr << "recall@" << k << ": " << recall << "\n";
    }
    if (erb_map && erb_map != MAP_FAILED) ::munmap(erb_map, erb_map_len);
    if (erb_fd >= 0) ::close(erb_fd);
    return 0;
}

// ---------------------------------------------------------------------------
// sweep: n-probe × rerank-shortlist (W) recall/QPS grid.
//
// Exploits W-sharing: one search() per query with sweep_Ws = all W values
// scans once at W_max and evaluates every W as a prefix cut (bit-exact
// equivalent to a standalone search per W). The grid costs one scan per
// n-probe instead of one scan per (n-probe, W) pair — ~L× cheaper for L W
// values. shared_qps is the throughput of that shared scan+rerank pass (the
// per-W prefix selection is O(W log W), negligible by comparison).
// ---------------------------------------------------------------------------

/// Parse a comma-separated list of unsigned integers ("4,8,16").
static std::vector<uint32_t> parse_u32_list(const std::string& s) {
    std::vector<uint32_t> vals;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        vals.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return vals;
}

int cmd_sweep(int argc, char* argv[]) {
    using namespace sextant;

    cmdline::parser p;
    p.add<std::string>("index", 0, "Tree index file", true);
    p.add<std::string>("query", 0, "Query vectors (.fbin)", true);
    p.add<std::string>("ground-truth", 0, "Ground-truth .gtmm file", true);
    p.add<uint32_t>("topk", 0, "K nearest neighbors", false, 10);
    p.add<std::string>("n-probe", 0,
        "Comma-separated root probe counts, e.g. \"4,8,16,32\" (required "
        "unless --feedback rows are used)", false, "");
    p.add<std::string>("fastscan-w", 0,
        "Comma-separated rerank shortlist widths, e.g. \"100,300,1000,3000\"",
        true);
    p.add<uint32_t>("n-probe-ln", 0,
        "Leaf probe count per root child (0=manifest default)", false, 0);
    p.add<std::string>("probe-fraction", 0,
        "Comma-separated corpus fractions swept as an extra row set, e.g. "
        "\"0.25,0.5\" (empty = none; fraction rows probe root children "
        "nearest-first to this cumulative extent, all their leaves)",
        false, "");
    p.add("no-rerank", 0, "Disable FP32 rerank (use raw PQ distances)");
    p.add<float>("adaptive-probe-gap", 0, "Geometric gap pruning (0=manifest)",
                 false, 0.0f);
    p.add<uint32_t>("threads", 0, "Query-parallel threads (0=auto)", false, 0);
    p.add<uint32_t>("search-threads", 0,
        "Within-query leaf-parallel scan threads (0=serial)", false, 0);
    p.add<uint32_t>("dump-results", 0,
        "Debug: dump per-query result row_ids for this W "
        "(first n-probe, forces serial)", false, 0);
    p.add<std::string>("filter", 0,
        "(unsupported — sweep runs unfiltered)", false, "");
    p.add<std::string>("feedback", 0,
        "Scan-feedback probing rows: comma-separated specs "
        "fixed:F | stall:M | kth:M (optional ,min:N suffix), e.g. "
        "\"stall:2,kth:3\". Each spec is one grid row (labelled fb:<spec>). "
        "Ignored unless the tree is depth<=2 and --n-probe row is 0-only; "
        "feedback requires n_probe=0",
        false, "");
    p.add<std::string>("trace-file", 0,
        "EngineTrace output path for feedback rows (one feedback row only "
        "when tracing). Records are analyzed by `sextant trace`",
        false, "");
    p.add<std::string>("output", 0, "Output file (default stdout)", false, "");
    p.add<std::string>("log-level", 0, "debug/info/warn/error", false, "info");

    // No predicates in sweep mode. The engine API supports sweeping with
    // predicates (filtering commutes with the prefix cut), but sweeping under
    // a fixed selectivity changes the W semantics — keep the tool unfiltered.
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--filter" || arg.rfind("--filter=", 0) == 0) {
            std::cerr << "sweep: --filter is not supported (run unfiltered)\n";
            return 1;
        }
    }

    p.parse_check(argc, argv);

    {
        const auto lvl = p.get<std::string>("log-level");
        if (lvl == "debug") set_log_level(LogLevel::Debug);
        else if (lvl == "warn") set_log_level(LogLevel::Warn);
        else if (lvl == "error") set_log_level(LogLevel::Error);
    }

    const uint32_t k = p.get<uint32_t>("topk");
    std::vector<uint32_t> n_probes = parse_u32_list(p.get<std::string>("n-probe"));
    std::vector<uint32_t> w_vals = parse_u32_list(p.get<std::string>("fastscan-w"));
    if (w_vals.empty()) {
        std::cerr << "sweep: --fastscan-w must be a non-empty "
                     "comma-separated list\n";
        return 1;
    }
    if (n_probes.empty() && p.get<std::string>("feedback").empty()
        && p.get<std::string>("probe-fraction").empty()) {
        std::cerr << "sweep: --n-probe is required unless --probe-fraction "
                     "or --feedback is used\n";
        return 1;
    }
    // Ascending, deduped W list (the engine evaluates prefix cuts in scan
    // order; the output rows stay sorted by W).
    std::sort(w_vals.begin(), w_vals.end());
    w_vals.erase(std::unique(w_vals.begin(), w_vals.end()), w_vals.end());
    const uint32_t dump_w = p.get<uint32_t>("dump-results");
    const size_t dump_idx = dump_w
        ? std::find(w_vals.begin(), w_vals.end(), dump_w) - w_vals.begin()
        : static_cast<size_t>(-1);
    if (dump_w && dump_idx >= w_vals.size()) {
        std::cerr << "sweep: --dump-results W " << dump_w
                  << " is not in the --fastscan-w list\n";
        return 1;
    }
    const bool dump = dump_w != 0;

    auto idx = sextant::tree::IVFTreeIndex::open(p.get<std::string>("index"));

    // Load queries (.fbin only — sweep is a benchmarking tool).
    const std::string query_path = p.get<std::string>("query");
    FbinHeader qh;
    if (!read_fbin_header(query_path, qh) || qh.dim != idx->dim()) {
        std::cerr << "sweep: invalid query file (dim=" << qh.dim
                  << ", expected " << idx->dim() << ")\n";
        return 1;
    }
    const uint32_t qdim = qh.dim;
    const uint32_t qcount = qh.n;
    std::vector<float> queries(static_cast<size_t>(qcount) * qdim);
    fbin_io::FbinReader(query_path).read_rows(0, qcount, queries.data());
    if (idx->metric() == MetricKind::InnerProduct) {
        for (uint32_t i = 0; i < qcount; ++i)
            simd::normalize_row_f32(&queries[static_cast<size_t>(i) * qdim],
                                    qdim);
    }

    // Load ground truth (GTMM binary — same layout as tree-search):
    // [magic "GTMM":4B][n:u32][k:u32][metric:u8][ids (k×u32)][dists (k×f32)]...
    std::vector<std::vector<RowId>> gt;
    {
        std::ifstream gtf(p.get<std::string>("ground-truth"), std::ios::binary);
        if (!gtf) {
            std::cerr << "sweep: cannot open ground truth\n";
            return 1;
        }
        constexpr uint32_t kGtMagic = 0x4D4D5447u;  // "GTMM" LE
        uint32_t magic = 0;
        gtf.read(reinterpret_cast<char*>(&magic), 4);
        if (magic != kGtMagic) {
            std::cerr << "sweep: ground truth missing GTMM magic\n";
            return 1;
        }
        uint32_t gt_n = 0, gt_k = 0;
        gtf.read(reinterpret_cast<char*>(&gt_n), 4);
        gtf.read(reinterpret_cast<char*>(&gt_k), 4);
        uint8_t metric_byte = 0;
        gtf.read(reinterpret_cast<char*>(&metric_byte), 1);
        (void)metric_byte;
        gt.resize(gt_n);
        std::vector<uint32_t> row(gt_k);
        for (uint32_t i = 0; i < gt_n; ++i) {
            gtf.read(reinterpret_cast<char*>(row.data()),
                     static_cast<std::streamsize>(gt_k) * sizeof(uint32_t));
            gt[i].assign(row.begin(), row.end());
            gtf.seekg(static_cast<std::streamoff>(gt_k) * sizeof(float),
                      std::ios::cur);
        }
        std::cerr << "loaded ground truth: " << gt_n << " queries, k="
                  << gt_k << "\n";
    }
    if (gt.empty()) {
        std::cerr << "sweep: ground truth is empty\n";
        return 1;
    }
    // Recall metric (identical to tree-search): fraction of result top-k
    // row_ids present in the GT top-k.
    const uint32_t recall_k = std::min(k, static_cast<uint32_t>(gt[0].size()));
    const uint32_t scored = std::min(qcount,
                                     static_cast<uint32_t>(gt.size()));

    uint32_t num_threads = p.get<uint32_t>("threads");
    if (num_threads == 0)
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    if (dump) num_threads = 1;  // deterministic, inspectable dump pass

    SearchConfig scfg;
    scfg.k = k;
    scfg.n_probe_ln = p.get<uint32_t>("n-probe-ln");
    scfg.probe_fraction = 0.0f;  // np sweep rows; fraction rows set it per-row
    scfg.rerank = !p.exist("no-rerank");
    scfg.adaptive_probe_gap = p.get<float>("adaptive-probe-gap");
    scfg.search_threads = p.get<uint32_t>("search-threads");

    // Feedback rows (see parse_feedback_spec). When tracing, exactly one
    // feedback row is allowed (the trace's query sequence maps 1:1 to rows).
    std::vector<std::pair<std::string, FeedbackProbe>> fb_rows;
    try {
        fb_rows = sextant_cli::parse_feedback_list(
            p.get<std::string>("feedback"));
    } catch (const std::runtime_error& e) {
        std::cerr << "sweep: " << e.what() << '\n';
        return 1;
    }
    std::unique_ptr<EngineTrace> trace;
    if (!p.get<std::string>("trace-file").empty()) {
        if (fb_rows.size() != 1) {
            std::cerr << "sweep: --trace-file requires exactly one "
                         "--feedback spec\n";
            return 1;
        }
        trace = EngineTrace::create(p.get<std::string>("trace-file"),
                                    "sweep " + p.get<std::string>("index"));
        if (!trace) {
            std::cerr << "sweep: cannot open trace file '"
                      << p.get<std::string>("trace-file") << "'\n";
            return 1;
        }
        scfg.trace = trace.get();
    }

    std::ofstream out_file;
    std::ostream* out = &std::cout;
    if (!p.get<std::string>("output").empty()) {
        out_file.open(p.get<std::string>("output"));
        out = &out_file;
    }
    *out << "# sweep grid — W evaluation is shared: one scan+rerank per "
            "(n-probe) serves all W; shared_qps is that shared pass\n";
    *out << "n_probe\tW\trecall@" << k << "\tshared_qps\n";
    std::cerr << "sweep: " << n_probes.size() << " n-probe x " << w_vals.size()
              << " W values, " << scored << " queries\n";

    // Optional fraction rows extend the grid: the same sweep body runs
    // with scfg.probe_fraction set and n_probe = 0 so the fraction path
    // is active. Labelled f<f> in the n_probe column.
    std::vector<std::pair<float, std::string>> frac_rows;
    {
        const std::string fs = p.get<std::string>("probe-fraction");
        if (!fs.empty()) {
            std::string item;
            std::istringstream iss(fs);
            while (std::getline(iss, item, ',')) {
                if (item.empty()) continue;
                const float f = std::stof(item);
                if (f <= 0.0f || f > 1.0f) {
                    std::cerr << "sweep: --probe-fraction values must be in "
                                 "(0, 1] (got " << item << ")\n";
                    return 1;
                }
                frac_rows.emplace_back(f, item);
            }
        }
    }

    for (uint32_t np : n_probes) {
        scfg.n_probe = np;
        scfg.probe_fraction = 0.0f;
        std::vector<std::atomic<uint64_t>> hits(w_vals.size());
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);
        std::vector<std::vector<Candidate>> dump_rows;
        if (dump) dump_rows.resize(qcount);

        // Score one query's sweep output against the GT top-k set.
        auto score = [&](uint32_t qi,
                         const std::vector<std::vector<Candidate>>& so) {
            std::unordered_set<RowId> gt_set(
                gt[qi].begin(),
                gt[qi].begin() + std::min(recall_k,
                                          static_cast<uint32_t>(gt[qi].size())));
            for (size_t wi = 0; wi < w_vals.size(); ++wi) {
                if (wi >= so.size()) break;
                for (const auto& c : so[wi])
                    if (gt_set.count(c.row_id))
                        hits[wi].fetch_add(1, std::memory_order_relaxed);
            }
        };

        const auto t0 = std::chrono::steady_clock::now();
        if (num_threads <= 1) {
            for (uint32_t qi = 0; qi < qcount; ++qi) {
                std::vector<std::vector<Candidate>> sweep_out;
                idx->search(&queries[static_cast<size_t>(qi) * qdim], k, scfg,
                            nullptr, &w_vals, &sweep_out);
                if (qi < scored) score(qi, sweep_out);
                if (dump) dump_rows[qi] = sweep_out[dump_idx];
            }
        } else {
            // Query-level parallelism (same pattern as tree-search): each
            // worker owns its sweep_out; the thread-local scratch arena
            // inside search() is per-worker automatically.
            std::vector<std::future<void>> futs;
            std::atomic<uint32_t> next_qi{0};
            for (uint32_t t = 0; t < num_threads; ++t) {
                futs.push_back(std::async(std::launch::async, [&]() {
                    while (true) {
                        const uint32_t qi = next_qi.fetch_add(1);
                        if (qi >= qcount) break;
                        std::vector<std::vector<Candidate>> sweep_out;
                        idx->search(&queries[static_cast<size_t>(qi) * qdim],
                                    k, scfg, nullptr, &w_vals, &sweep_out);
                        if (qi < scored) score(qi, sweep_out);
                    }
                }));
            }
            for (auto& f : futs) f.get();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double qps = (secs > 0) ? qcount / secs : 0;

        for (size_t wi = 0; wi < w_vals.size(); ++wi) {
            const float recall = static_cast<float>(hits[wi].load())
                                 / (static_cast<double>(scored) * k);
            *out << np << '\t' << w_vals[wi] << '\t' << recall << '\t'
                 << qps << '\n';
        }
        std::cerr << "n_probe=" << np << ": " << secs << "s (" << qps
                  << " shared QPS)\n";

        if (dump && np == n_probes[0]) {
            for (uint32_t qi = 0; qi < qcount; ++qi)
                for (const auto& c : dump_rows[qi])
                    std::cerr << "dump\t" << qi << '\t' << c.row_id << '\t'
                              << c.dist << '\n';
        }
    }

    for (const auto& [frac, label] : frac_rows) {
        scfg.n_probe = 0;             // fraction path requires no absolute np
        scfg.probe_fraction = frac;
        std::vector<std::atomic<uint64_t>> hits(w_vals.size());
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);

        auto score = [&](uint32_t qi,
                         const std::vector<std::vector<Candidate>>& so) {
            std::unordered_set<RowId> gt_set(
                gt[qi].begin(),
                gt[qi].begin() + std::min(recall_k,
                                          static_cast<uint32_t>(gt[qi].size())));
            for (size_t wi = 0; wi < w_vals.size(); ++wi) {
                if (wi >= so.size()) break;
                for (const auto& c : so[wi])
                    if (gt_set.count(c.row_id))
                        hits[wi].fetch_add(1, std::memory_order_relaxed);
            }
        };

        const auto t0 = std::chrono::steady_clock::now();
        if (num_threads <= 1) {
            for (uint32_t qi = 0; qi < qcount; ++qi) {
                std::vector<std::vector<Candidate>> sweep_out;
                idx->search(&queries[static_cast<size_t>(qi) * qdim], k, scfg,
                            nullptr, &w_vals, &sweep_out);
                if (qi < scored) score(qi, sweep_out);
            }
        } else {
            std::vector<std::future<void>> futs;
            std::atomic<uint32_t> next_qi{0};
            for (uint32_t t = 0; t < num_threads; ++t) {
                futs.push_back(std::async(std::launch::async, [&]() {
                    while (true) {
                        const uint32_t qi = next_qi.fetch_add(1);
                        if (qi >= qcount) break;
                        std::vector<std::vector<Candidate>> sweep_out;
                        idx->search(&queries[static_cast<size_t>(qi) * qdim],
                                    k, scfg, nullptr, &w_vals, &sweep_out);
                        if (qi < scored) score(qi, sweep_out);
                    }
                }));
            }
            for (auto& f : futs) f.get();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double qps = (secs > 0) ? qcount / secs : 0;

        for (size_t wi = 0; wi < w_vals.size(); ++wi) {
            const float recall = static_cast<float>(hits[wi].load())
                                 / (static_cast<double>(scored) * k);
            *out << "f" << label << '\t' << w_vals[wi] << '\t' << recall
                 << '\t' << qps << '\n';
        }
        std::cerr << "probe_fraction=" << frac << ": " << secs << "s ("
                  << qps << " shared QPS)\n";
    }

    // Feedback rows: scan-feedback probing replaces fraction routing
    // (n_probe=0, probe_fraction=0). One row per spec, labelled fb:<spec>.
    // Within-query scan is inherently serial in feedback mode (sequential
    // block decisions); query-level parallelism still applies.
    for (auto& [spec, fb] : fb_rows) {
        scfg.n_probe = 0;
        scfg.probe_fraction = 0.0f;
        scfg.feedback = fb;
        std::vector<std::atomic<uint64_t>> hits(w_vals.size());
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);

        auto score = [&](uint32_t qi,
                         const std::vector<std::vector<Candidate>>& so) {
            std::unordered_set<RowId> gt_set(
                gt[qi].begin(),
                gt[qi].begin() + std::min(recall_k,
                                          static_cast<uint32_t>(gt[qi].size())));
            for (size_t wi = 0; wi < w_vals.size(); ++wi) {
                if (wi >= so.size()) break;
                for (const auto& c : so[wi])
                    if (gt_set.count(c.row_id))
                        hits[wi].fetch_add(1, std::memory_order_relaxed);
            }
        };

        const auto t0 = std::chrono::steady_clock::now();
        if (num_threads <= 1) {
            for (uint32_t qi = 0; qi < qcount; ++qi) {
                std::vector<std::vector<Candidate>> sweep_out;
                idx->search(&queries[static_cast<size_t>(qi) * qdim], k, scfg,
                            nullptr, &w_vals, &sweep_out);
                if (qi < scored) score(qi, sweep_out);
            }
        } else {
            std::vector<std::future<void>> futs;
            std::atomic<uint32_t> next_qi{0};
            for (uint32_t t = 0; t < num_threads; ++t) {
                futs.push_back(std::async(std::launch::async, [&]() {
                    while (true) {
                        const uint32_t qi = next_qi.fetch_add(1);
                        if (qi >= qcount) break;
                        std::vector<std::vector<Candidate>> sweep_out;
                        idx->search(&queries[static_cast<size_t>(qi) * qdim],
                                    k, scfg, nullptr, &w_vals, &sweep_out);
                        if (qi < scored) score(qi, sweep_out);
                    }
                }));
            }
            for (auto& f : futs) f.get();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double qps = (secs > 0) ? qcount / secs : 0;

        for (size_t wi = 0; wi < w_vals.size(); ++wi) {
            const float recall = static_cast<float>(hits[wi].load())
                                 / (static_cast<double>(scored) * k);
            *out << "fb:" << spec << '\t' << w_vals[wi] << '\t' << recall
                 << '\t' << qps << '\n';
        }
        std::cerr << "feedback=" << spec << ": " << secs << "s ("
                  << qps << " shared QPS)\n";
        scfg.feedback = FeedbackProbe{};
    }
    return 0;
}

// ---------------------------------------------------------------------------
// tree-insert: batch-insert vectors from a .fbin into an existing tree index.
// Row IDs are assigned sequentially starting from --start-row-id (default:
// current live_count).
// ---------------------------------------------------------------------------

int cmd_trace(int argc, char* argv[]) {
    using namespace sextant;

    cmdline::parser p;
    p.add<std::string>("file", 0, "EngineTrace file (FB records)", true);
    p.add<std::string>("ground-truth", 0,
        "Ground-truth .gtmm file (enables the pq_recall column)", false, "");
    p.add<uint32_t>("topk", 0, "K for recall (default 10)", false, 10);
    p.add<std::string>("fixed", 0,
        "Comma-separated fixed fractions to replay (default 0.05,0.1,0.2,0.3,0.5)",
        false, "0.05,0.1,0.2,0.3,0.5");
    p.add<std::string>("stall", 0,
        "Comma-separated stall thresholds M to replay (default 1,2,3,4)",
        false, "1,2,3,4");
    p.add<std::string>("kth", 0,
        "Comma-separated kth thresholds M to replay (default 1,2,3,4)",
        false, "1,2,3,4");
    p.add<uint32_t>("min-blocks", 0,
        "Blocks probed before stall/kth rules may fire", false, 1);
    p.add("debug-join", 0,
        "Dump the gt/topk join for the first 5 queries (stderr)");
    p.parse_check(argc, argv);

    // --- Parse the trace: FB records grouped by query, in file order ---
    struct Block {
        uint64_t cum, tot;
        uint32_t kth, gained;
        std::vector<RowId> topk;
    };
    std::vector<std::vector<Block>> queries;  // index = q-1
    std::ifstream in(p.get<std::string>("file"));
    if (!in) {
        std::cerr << "trace: cannot open '" << p.get<std::string>("file")
                  << "'\n";
        return 1;
    }
    std::string line;
    bool header_ok = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.rfind("# sextant-trace v1", 0) != 0) {
                std::cerr << "trace: not a sextant-trace v1 file\n";
                return 1;
            }
            header_ok = true;
            continue;
        }
        if (!header_ok || line.rfind("FB ", 0) != 0) continue;
        // FB q= b= child= pages= cum= tot= kth= g= topk=id,id,...
        std::map<std::string, std::string> kv;
        std::istringstream ls(line.substr(3));
        std::string tok;
        while (ls >> tok) {
            const auto eq = tok.find('=');
            if (eq == std::string::npos) continue;
            kv[tok.substr(0, eq)] = tok.substr(eq + 1);
        }
        const uint32_t q = std::stoul(kv.at("q"));
        Block b;
        b.cum = std::stoull(kv.at("cum"));
        b.tot = std::stoull(kv.at("tot"));
        b.kth = std::stoul(kv.at("kth"));
        b.gained = std::stoul(kv.at("g"));
        std::istringstream ts(kv.at("topk"));
        std::string id;
        while (std::getline(ts, id, ',')) {
            if (!id.empty()) b.topk.push_back(std::stoul(id));
        }
        if (q > queries.size()) queries.resize(q);
        queries[q - 1].push_back(std::move(b));
    }
    if (queries.empty()) {
        std::cerr << "trace: no FB records found\n";
        return 1;
    }

    // --- Ground truth (optional) ---
    const uint32_t k = p.get<uint32_t>("topk");
    // Scored positions per query: the trace's top-k list length (what the
    // engine recorded), clamped by --topk — never the raw --topk, which
    // may exceed the traced list and silently deflate the denominator.
    uint32_t k_scored = k;
    for (const auto& qv : queries)
        if (!qv.empty()) {
            k_scored = std::min(k, static_cast<uint32_t>(qv[0].topk.size()));
            break;
        }
    std::vector<std::unordered_set<RowId>> gt;
    if (!p.get<std::string>("ground-truth").empty()) {
        GroundTruth g;
        try {
            g = GroundTruth::load(p.get<std::string>("ground-truth"));
        } catch (const std::runtime_error& e) {
            std::cerr << "trace: " << e.what() << '\n';
            return 1;
        }
        const uint32_t gk_eff = std::min(k, g.k());
        gt.resize(g.n());
        for (uint32_t i = 0; i < g.n(); ++i) {
            const auto ids = g.top(i, gk_eff);
            gt[i].insert(ids.begin(), ids.end());
        }
    }

    // --- Replay: run one rule over one query's blocks.
    // Returns the index of the last-scanned block. Rule kinds mirror
    // search()'s feedback stop rules exactly ('f' uses val as a fraction;
    // 's'/'k' as a consecutive-block threshold).
    const uint32_t min_blocks = p.get<uint32_t>("min-blocks");
    auto replay = [&](const std::vector<Block>& blocks, char kind,
                      double val) -> size_t {
        uint32_t stall_run = 0, kth_run = 0, prev_kth = UINT32_MAX;
        size_t bi = 0;
        for (; bi < blocks.size(); ++bi) {
            const Block& b = blocks[bi];
            bool stop = false;
            switch (kind) {
            case 'f':
                stop = static_cast<double>(b.cum) >=
                       val * static_cast<double>(b.tot);
                break;
            case 's':
                if (bi + 1 >= min_blocks) {
                    if (b.gained == 0) {
                        if (++stall_run >= (uint32_t)val) stop = true;
                    } else {
                        stall_run = 0;
                    }
                }
                break;
            case 'k':
                if (bi + 1 >= min_blocks) {
                    if (b.kth >= prev_kth) {
                        if (++kth_run >= (uint32_t)val) stop = true;
                    } else {
                        kth_run = 0;
                    }
                }
                break;
            }
            prev_kth = b.kth;
            if (stop) break;
        }
        return std::min(bi, blocks.size() - 1);
    };

    // --- Rule grid ---
    struct RowSpec { std::string label; char kind; double val; };
    std::vector<RowSpec> rows;
    auto add_list = [&](const std::string& list, char kind, const char* pfx) {
        std::string item;
        std::istringstream iss(list);
        while (std::getline(iss, item, ',')) {
            if (item.empty()) continue;
            rows.push_back({std::string(pfx) + item, kind, std::stod(item)});
        }
    };
    add_list(p.get<std::string>("fixed"), 'f', "fixed:");
    add_list(p.get<std::string>("stall"), 's', "stall:");
    add_list(p.get<std::string>("kth"), 'k', "kth:");

    double blocks_mean = 0;
    for (const auto& qv : queries) blocks_mean += qv.size();
    blocks_mean /= queries.size();
    if (p.exist("debug-join")) {
        // Per-query join debug: replicate the fixed:0.05 join for the
        // first 5 queries and dump the gt set + hits.
        for (size_t qi = 0; qi < std::min<size_t>(5, queries.size()); ++qi) {
            const size_t bi = replay(queries[qi], 'f', 0.05);
            const Block& b = queries[qi][bi];
            uint32_t hits = 0;
            std::cerr << "dbg q=" << (qi + 1) << " bi=" << bi << " gt=";
            if (!gt.empty() && qi < gt.size())
                for (RowId id : gt[qi]) std::cerr << id << ',';
            for (RowId id : b.topk)
                if (!gt.empty() && qi < gt.size() && gt[qi].count(id)) ++hits;
            std::cerr << " hits=" << hits << " topk=";
            for (RowId id : b.topk) std::cerr << id << ',';
            std::cerr << '\n';
        }
    }
    std::cout << "queries=" << queries.size()
              << " blocks/query(mean)=" << std::fixed << std::setprecision(1)
              << blocks_mean << '\n';
    std::cout << "rule\tmean_frac\tp50_frac\tp99_frac\tblocks(mean)\t"
              << (gt.empty() ? std::string("-") : std::string("pq_recall"))
              << '\n';
    for (const auto& r : rows) {
        std::vector<double> fracs;
        uint64_t blocks_sum = 0;
        double hits = 0;
        for (size_t qi = 0; qi < queries.size(); ++qi) {
            const size_t bi = replay(queries[qi], r.kind, r.val);
            const Block& b = queries[qi][bi];
            fracs.push_back(static_cast<double>(b.cum) /
                            static_cast<double>(b.tot));
            blocks_sum += bi + 1;
            if (!gt.empty() && qi < gt.size()) {
                // Dedupe the top-k ids: closure replication stores a
                // vector in multiple leaves, so the same row_id can occupy
                // several heap slots (delivered recall dedupes too).
                std::unordered_set<RowId> uniq(b.topk.begin(),
                                               b.topk.end());
                for (RowId id : uniq)
                    if (gt[qi].count(id)) ++hits;
            }
        }
        std::sort(fracs.begin(), fracs.end());
        const size_t n = fracs.size();
        const auto pct = [&](double q) {
            return fracs[std::min(n - 1, (size_t)(q * (n - 1)))];
        };
        double mean = 0;
        for (double f : fracs) mean += f;
        mean /= n;
        std::cout << r.label << '\t' << std::setprecision(4) << mean << '\t'
                  << pct(0.5) << '\t' << pct(0.99) << '\t'
                  << (double)blocks_sum / n;
        if (!gt.empty())
            std::cout << '\t' << hits / (queries.size() * k_scored);
        std::cout << '\n';
    }
    return 0;
}

// drift-check: query-vs-corpus drift canary (quant-adaptation.md).
// Compare the marginals of a recent query/ingest sample against the
// corpus histogram captured at build (--hist-out, SQHG). A fired score
// is the signal to investigate a rebuild/refit — not to act on alone.
int cmd_drift_check(int argc, char* argv[]) {
    cmdline::parser p;
    p.add<std::string>("reference", 0,
        "Corpus marginal histogram (SQHG v1, from build-tree --hist-out)",
        true);
    p.add<std::string>("recent", 0,
        "Recent sample (.fbin): queries or a recent ingest slice", true);
    p.add<uint32_t>("bins", 0,
        "Equal-probability bins per dim for the statistic", false, 64);
    p.add<uint32_t>("null-rounds", 0,
        "Null-distribution draws for threshold calibration", false, 64);
    p.parse_check(argc, argv);

    using sextant::HistogramAccumulator;
    const auto ref_file = read_marginal_histogram(
        p.get<std::string>("reference"));
    const auto ref = ref_file.view();  // edges point into ref_file

    sextant::FbinSource src(p.get<std::string>("recent"));
    if (src.dim() != ref.dim) {
        std::cerr << "drift-check: dim mismatch: reference " << ref.dim
                  << " vs recent " << src.dim() << "\n";
        return 1;
    }
    HistogramAccumulator acc(src.dim(), p.get<uint32_t>("bins") < 2 ? 2
                                          : p.get<uint32_t>("bins"));
    {
        // First determine exact min/max edges over a full pass.
        std::vector<float> lo(src.dim(), 0.0f), hi(src.dim(), 0.0f);
        bool any = false;
        sextant::Chunk c;
        while (src.next(c)) {
            if (!any) {
                for (uint32_t d = 0; d < src.dim(); ++d) {
                    lo[d] = hi[d] = c.vectors[d];
                }
                any = true;
            }
            for (uint64_t r = 0; r < c.count; ++r) {
                const float* x = c.vectors + size_t(r) * src.dim();
                for (uint32_t d = 0; d < src.dim(); ++d) {
                    lo[d] = std::min(lo[d], x[d]);
                    hi[d] = std::max(hi[d], x[d]);
                }
            }
        }
        if (!any) {
            std::cerr << "drift-check: recent sample is empty\n";
            return 1;
        }
        std::vector<float> edges(src.dim() * 2);
        for (uint32_t d = 0; d < src.dim(); ++d) {
            edges[2 * d] = lo[d];
            edges[2 * d + 1] = hi[d] > lo[d] ? hi[d]
                : lo[d] + 1e-30f;  // non-degenerate per dim
        }
        acc.set_edges(edges.data());
        src.reset();
        while (src.next(c)) acc.add_block(c.vectors, c.count);
    }

    const auto res = sextant::drift_score(
        ref, acc.to_marginal(), p.get<uint32_t>("bins"),
        p.get<uint32_t>("null-rounds"));
    std::cout << "drift-check: reference=" << p.get<std::string>("reference")
              << " recent=" << p.get<std::string>("recent") << "\n"
              << "  dims_tested=" << res.dims_tested
              << " bins=" << res.bins
              << " df=" << res.df
              << " chi2=" << res.chi2
              << " threshold=" << res.threshold
              << " z=" << res.z
              << " fired=" << (res.fired ? "true" : "false") << "\n";
    std::cout << (res.fired
        ? "  DRIFT FIRED: the recent sample's marginals differ from the "
          "indexed corpus beyond the calibrated false-alarm threshold. "
          "Canary semantics (docs/quant-adaptation.md): investigate a "
          "rebuild/refit — compare expected_distortion on the new "
          "marginals before spending the re-encode. Do not refit on "
          "reconstructions; rebuild from originals.\n"
        : "  quiet: recent sample consistent with the indexed corpus.\n");
    return res.fired ? 2 : 0;
}

int cmd_fsck(int argc, char* argv[]) {
    cmdline::parser p;
    p.add<std::string>("file", 0, "Tree index file", true);
    p.add<bool>("repair", 0, "Rebuild bitmap/free-list from tree walk", false,
                false);
    p.parse_check(argc, argv);

    const std::string file_path = p.get<std::string>("file");
    const bool repair = p.get<bool>("repair");

    auto result = sextant::tree::fsck(file_path, repair);
    std::cout << result.summary();
    if (!result.all_ok()) {
        std::cout << "\nfsck: ERRORS FOUND\n";
        return 1;
    }
    std::cout << "\nfsck: OK\n";
    return 0;
}

// ---------------------------------------------------------------------------
// tree-dump-decoded: reconstruct every stored vector of a tree (lossy codes
// decoded through the leaf coder — the same path fetch_vector uses) and
// write them as an fp32 .fbin INDEXED BY ROW ID: row r of the output is the
// reconstruction of base row r. Closure-replicated slots decode the same
// row; the first decoded copy wins and later copies are counted as
// duplicates. Every row id 0..n-1 must be covered exactly once; a missing
// row is an error.
//
// With --ref <original.fbin> a second, sequential pass compares each
// reconstruction against the original vector and reports the aggregated
// reconstruction error: mean/max L2 distance, mean cosine and the p50/p99
// of the squared L2 error. The reference does NOT have to be the tree's
// build input — against the ORIGINAL corpus it measures the compounding
// error of a tree rebuilt from reconstructions (generation decay).
//
// --score-only skips the decode and just scores an existing --output
// against --ref (no --index needed): e.g. to score a dump against both its
// own build input and the original corpus.
//
// --no-vectors skips the file entirely (diagnostics only). With --ref the
// reconstruction error is then computed in the same run: the tree is replayed
// in row-id order through TreeSource and compared to the reference as it is
// decoded — no 30 GB write. PREFER this, or `build-tree --input-tree <tree>`
// for chains. The output (when requested) is streamed in row-id order
// through TreeSource and written with the access layer's WriteSeq
// (O_DIRECT, unit-aligned): no shared mmap, nothing in the page cache.
// Memory: O(leaves + n × 16 B + threads × dim); the file output (when
// requested) never sits in process RAM.
// ---------------------------------------------------------------------------
int cmd_tree_dump_decoded(int argc, char* argv[]) {
    using namespace sextant;

    cmdline::parser p;
    p.add<std::string>("index", 0,
                       "Tree index file (omit with --score-only)", false, "");
    p.add<std::string>("output", 0, "Output .fbin (n × dim fp32, row-id indexed)",
                       true);
    p.add("score-only", 0,
          "Do not decode: only score the existing --output against --ref");
    p.add<std::string>("ref", 0,
                       "Reference .fbin (n × dim) to score the reconstructions "
                       "against (original base recommended)", false, "");
    p.add<uint32_t>("threads", 0, "Decode threads (1 = deterministic order)",
                    false, 1);
    p.add("reencode-check", 0,
          "Arm-A idempotency: for every leaf slot decode and RE-encode with "
          "the leaf's own (frozen) quantizer; report the fraction of slots "
          "whose code bytes change, split by rows held in exactly one leaf "
          "vs closure-replicated rows, with the differing-slot magnitudes");
    p.add<std::string>("codes-out", 0,
          "Write per-row code diagnostics: header 'G0BC', u32 version=1, "
          "u32 n, u32 dim, then n × {u64 code_hash, u32 leaf_id, u32 flags} "
          "(row-id indexed; lowest leaf id holding the row wins; flags bit0 = "
          "row replicated into >1 leaf, bit1 = re-encode changed the code "
          "with --reencode-check). Code hash = FNV-1a 64 of the packed code "
          "bytes: compare two files for per-generation code churn.",
          false, "");
    p.add("no-vectors", 0,
          "Do not write the reconstruction .fbin (--output is still required "
          "but ignored): only the --reencode-check / --codes-out diagnostics "
          "are produced (no 30 GB write for a 10M-row tree).");
    p.add("tier-info", 0,
           "Print the tree's byte tiers (leaf extents = codes + row ids + "
           "leaf headers + per-leaf state; nominal plane bytes; remainder = "
           "routing nodes, centroids, global quantizer, bitmap, superblock) "
           "and exit without decoding");
    p.add<std::string>("quantizer-dump", 0,
           "Write the tree's serialized GLOBAL quantizer state (level table "
           "blob as stored in the tree; empty for local families) to <file> "
           "so fitted parameters of two builds can be compared", false, "");
    p.add("codes-raw", 0,
          "With --codes-out: also store each row's raw packed code bytes "
          "(record = {u64 hash, u32 leaf_id, u32 flags, code_size raw bytes}; "
          "header version 2) so per-dimension nibble churn can be computed.");
    p.add<std::string>("log-level", 0, "debug/info/warn/error", false, "warn");
    p.add("io-stats", 0,
        "Print the access-layer I/O counters of the tree reads (bytes, "
        "over-read, in-flight, latency, ZFS direct/arc bytes).");
    p.parse_check(argc, argv);

    {
        const auto lvl = p.get<std::string>("log-level");
        if (lvl == "debug") set_log_level(LogLevel::Debug);
        else if (lvl == "info") set_log_level(LogLevel::Info);
        else if (lvl == "warn") set_log_level(LogLevel::Warn);
        else if (lvl == "error") set_log_level(LogLevel::Error);
    }

    const std::string index_path = p.get<std::string>("index");
    const std::string out_path = p.get<std::string>("output");
    const std::string ref_path = p.get<std::string>("ref");
    const uint32_t nthreads = std::max(1u, p.get<uint32_t>("threads"));
    const bool score_only = p.exist("score-only");
    const bool reencode = p.exist("reencode-check");
    const bool no_vectors = p.exist("no-vectors");
    const std::string codes_path = p.get<std::string>("codes-out");

    std::unique_ptr<tree::IVFTreeIndex> idx;
    uint32_t dim = 0;
    uint64_t n = 0;
    if (score_only) {
        if (!ref_path.empty()) {
            FbinHeader oh;
            if (!read_fbin_header(out_path, oh))
                throw Error(ErrorCode::IoError,
                            "tree-dump-decoded: cannot read output " + out_path);
            n = oh.n;
            dim = oh.dim;
        }
    } else {
    if (index_path.empty())
        throw Error(ErrorCode::InvalidParam,
                    "tree-dump-decoded: --index is required unless --score-only");
    idx = tree::IVFTreeIndex::open(index_path);
    dim = idx->dim();
    n = idx->n_vectors();
        if (p.exist("tier-info")) {
            uint64_t leaf_pages = 0, max_count = 0;
            const auto leaves = idx->debug_leaf_info();
            for (const auto& e : leaves) {
                leaf_pages += e.pages;
                max_count = std::max<uint64_t>(max_count, e.count);
            }
            struct stat st;
            const uint64_t file_bytes =
                (::stat(index_path.c_str(), &st) == 0) ? static_cast<uint64_t>(st.st_size) : 0;
            const uint64_t leaf_bytes = leaf_pages * tree::kPageSize;
            // Routing plane: b1g = 16 B/vector (the default; the manifest's
            // encoding is not exposed here, so this is nominal).
            const uint64_t plane_bytes = 16 * n;
            std::cout << "tiers: tree=" << index_path << " quantizer=" << idx->quantizer_type()
                      << " n=" << n << " leaves=" << leaves.size()
                      << " max_leaf_count=" << max_count
                      << " code_size=" << idx->coder().code_size()
                      << "\n  file_bytes=" << file_bytes
                      << "  leaf_extent_bytes=" << leaf_bytes
                      << " (" << 100.0 * leaf_bytes / std::max<uint64_t>(1, file_bytes)
                      << "%, " << double(leaf_bytes) / n << " B/vector)"
                      << "  plane_nominal_bytes=" << plane_bytes
                      << "  other=" << (file_bytes > leaf_bytes + plane_bytes
                                           ? file_bytes - leaf_bytes - plane_bytes : 0)
                      << "  total_B/vector=" << double(file_bytes) / n << "\n";
            return 0;
        }
        const std::string qdump = p.get<std::string>("quantizer-dump");
        if (!qdump.empty()) {
            std::vector<uint8_t> blob;
            if (!idx->coder().serialize_global(blob))
                throw Error(ErrorCode::InvalidParam,
                            "tree-dump-decoded: quantizer '" + idx->quantizer_type() +
                                "' stores no global state (per-leaf parameters)");
            std::ofstream qf(qdump, std::ios::binary | std::ios::trunc);
            qf.write(reinterpret_cast<const char*>(blob.data()),
                     std::streamsize(blob.size()));
            qf.flush();
            if (!qf) throw Error(ErrorCode::IoError, "cannot write " + qdump);
            std::cout << "quantizer: wrote " << blob.size() << " B of global state to "
                      << qdump << "\n";
        }
    }
    if (score_only && ref_path.empty())
        throw Error(ErrorCode::InvalidParam,
                    "tree-dump-decoded: --ref is required with --score-only");
    if (n == 0)
        throw Error(ErrorCode::CorruptIndex,
                    "tree-dump-decoded: tree manifest has no row count; "
                    "rebuild the tree to dump it");
    if (n > UINT32_MAX)
        throw Error(ErrorCode::InvalidParam,
                    "tree-dump-decoded: .fbin supports at most 2^32-1 rows");

    FbinHeader rh;
    if (!ref_path.empty()) {
        if (!read_fbin_header(ref_path, rh))
            throw Error(ErrorCode::IoError,
                        "tree-dump-decoded: cannot read reference " + ref_path);
        if (rh.n != n || rh.dim != dim)
            throw Error(ErrorCode::InvalidParam,
                        "tree-dump-decoded: reference shape " +
                        std::to_string(rh.n) + "x" + std::to_string(rh.dim) +
                        " != reconstructions " + std::to_string(n) + "x" +
                        std::to_string(dim) + "; pass the original base fbin");
    }

    io::ZfsIoStats zfs_before{};
    if (!score_only) {
    if (p.exist("io-stats")) { idx->sample_zfs(); zfs_before = idx->io_stats().zfs; }
    const auto t_dump0 = std::chrono::steady_clock::now();
    const auto leaves = idx->debug_leaf_info();
    const uint64_t row_bytes = static_cast<uint64_t>(dim) * sizeof(float);
    std::vector<std::atomic<uint8_t>> seen(static_cast<size_t>(n));  // zero-initialized
    std::vector<std::atomic<uint64_t>> dups(nthreads);
    for (auto& d : dups) d = 0;
    std::atomic<uint64_t> slots{0};
    std::atomic<bool> failed{false};

    // --- Gate-0b code diagnostics (Arm A / churn) ---
    const bool codes_mode = reencode || !codes_path.empty();
    // Pass 1a: row ids of every leaf (one direct read per leaf; threads
    // own disjoint leaf RANGES so every thread reads a page-ordered
    // stream). Gives the per-row replication count (rows held by >1 leaf =
    // closure replicas) and the coverage counters.
    std::vector<std::vector<RowId>> leaf_rows(leaves.size());
    {
        const uint32_t nl = static_cast<uint32_t>(leaves.size());
        auto rid_worker = [&](uint32_t tid) {
            const uint32_t l0 = static_cast<uint32_t>(
                static_cast<uint64_t>(nl) * tid / nthreads);
            const uint32_t l1 = static_cast<uint32_t>(
                static_cast<uint64_t>(nl) * (tid + 1) / nthreads);
            for (uint32_t l = l0; l < l1; ++l) {
                leaf_rows[l] = idx->debug_leaf_row_ids(l);
                for (RowId r : leaf_rows[l]) {
                    if (r < 0 || static_cast<uint64_t>(r) >= n) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    slots.fetch_add(1, std::memory_order_relaxed);
                    if (seen[static_cast<size_t>(r)].exchange(1, std::memory_order_relaxed))
                        dups[tid].fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        std::vector<std::thread> pool;
        for (uint32_t t = 1; t < nthreads; ++t) pool.emplace_back(rid_worker, t);
        rid_worker(0);
        for (auto& t : pool) t.join();
    }
    // Per-row replication count (rows held by >1 leaf = closure replicas).
    std::vector<uint32_t> replica_count(static_cast<size_t>(n), 0);
    if (codes_mode) {
        for (const auto& rows : leaf_rows)
            for (RowId r : rows) ++replica_count[static_cast<size_t>(r)];
    }
    // Per-row outputs (codes_mode): lowest leaf id wins for replicas; a
    // mutex guards the replica path only (~15 % of slots).
    std::vector<uint64_t> row_hash(static_cast<size_t>(n), 0);
    std::vector<uint32_t> row_leaf(static_cast<size_t>(n), UINT32_MAX);
    std::vector<uint8_t> row_diff(static_cast<size_t>(n), 0);
    std::vector<uint8_t> row_rep_mismatch(static_cast<size_t>(n), 0);
    const uint32_t cs_raw = idx->coder().code_size();
    const bool raw = p.exist("codes-raw");
    const uint32_t rec_bytes = raw ? 16 + cs_raw : 16;
    std::vector<uint8_t> row_code(raw ? static_cast<size_t>(n) * cs_raw : 0);
    std::mutex row_mu;
    struct ReStats {
        uint64_t single = 0, single_diff = 0, repl = 0, repl_diff = 0;
        uint64_t repl_row_mismatch = 0;  // rows whose replicas' codes differ
        double sum_margin = 0, max_margin = 0, sum_dist = 0;
        uint64_t dist_hist[8] = {0};  // differing bytes: 1,2,3,4,5-8,9-16,17+
    };
    std::vector<ReStats> rs(nthreads);

    // Pass 1b (codes_mode): decode + re-encode + hash every slot from the
    // leaf in memory (one read per leaf, disjoint leaf ranges per thread).
    if (codes_mode) {
        const uint32_t nl = static_cast<uint32_t>(leaves.size());
        auto worker = [&](uint32_t tid) {
            const uint32_t l0 = static_cast<uint32_t>(
                static_cast<uint64_t>(nl) * tid / nthreads);
            const uint32_t l1 = static_cast<uint32_t>(
                static_cast<uint64_t>(nl) * (tid + 1) / nthreads);
            for (uint32_t l = l0; l < l1; ++l) {
                if (failed.load(std::memory_order_relaxed)) return;
                const auto& rids = leaf_rows[l];
                if (!idx->debug_with_leaf(l, [&](const uint8_t* leaf_ptr) {
                        // debug_leaf_codes_at decodes every slot, re-encodes
                        // it with the leaf's own quantizer and hashes the
                        // packed code.
                        auto dc = idx->debug_leaf_codes_at(leaf_ptr);
                        if (dc.row_ids.size() != rids.size()) { failed.store(true); return; }
                        ReStats& st = rs[tid];
                        for (size_t s = 0; s < rids.size(); ++s) {
                            const size_t r = static_cast<size_t>(rids[s]);
                            const bool replicated = replica_count[r] > 1;
                            const bool diff = reencode && dc.code_dist[s] != 0;
                            if (!replicated) { ++st.single; st.single_diff += diff; }
                            else { ++st.repl; st.repl_diff += diff; }
                            if (diff) {
                                const uint32_t dd = dc.code_dist[s];
                                st.sum_dist += dd;
                                const int b = dd <= 4 ? static_cast<int>(dd) - 1
                                    : dd <= 8 ? 4 : dd <= 16 ? 5 : 6;
                                ++st.dist_hist[b];
                                st.sum_margin += dc.margin[s];
                                st.max_margin = std::max(st.max_margin, static_cast<double>(dc.margin[s]));
                            }
                            auto store = [&]() {
                                row_hash[r] = dc.code_hash[s]; row_leaf[r] = l;
                                row_diff[r] = diff;
                                if (raw) std::memcpy(&row_code[r * cs_raw], &dc.codes[s * cs_raw], cs_raw);
                            };
                            if (!replicated) {
                                store();
                            } else {
                                std::lock_guard<std::mutex> g(row_mu);
                                if (row_leaf[r] != UINT32_MAX && row_leaf[r] != l &&
                                    row_hash[r] != dc.code_hash[s])
                                    row_rep_mismatch[r] = 1;
                                if (l < row_leaf[r]) store();
                            }
                        }
                    })) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        };
        std::vector<std::thread> pool;
        for (uint32_t t = 1; t < nthreads; ++t) pool.emplace_back(worker, t);
        worker(0);
        for (auto& t : pool) t.join();
    }
    if (failed.load())
        throw Error(ErrorCode::IoError,
                    "tree-dump-decoded: leaf pass failed (bad row id or slot) — output is incomplete");

    // Pass 2 (vectors): the reconstructions streamed in ROW-ID order
    // (TreeSource: page-ordered direct reads of the tree, lowest leaf wins
    // for replicas = the --threads 1 output) into the output .fbin through
    // the access layer's WriteSeq (O_DIRECT, unit-aligned; no shared mmap,
    // nothing in the page cache).
    if (!no_vectors) {
        TreeSource tsrc(*idx, 16384);
        io::IoConfig ocfg;
        auto out_engine = io::open_engine(out_path, io::OpenMode::CreateTruncate, ocfg);
        io::WriteSeq out(*out_engine, 0);
        const uint32_t hdr[2] = {static_cast<uint32_t>(n), dim};
        out.write(hdr, sizeof(hdr));
        Chunk chunk;
        uint64_t written = 0;
        while (tsrc.next(chunk)) {
            out.write(chunk.vectors, static_cast<size_t>(chunk.count) * row_bytes);
            written += chunk.count;
        }
        out.flush();
        out_engine->sync();
        if (written != n)
            throw Error(ErrorCode::IoError,
                        "tree-dump-decoded: wrote " + std::to_string(written) +
                        " rows, expected " + std::to_string(n));
    }
        uint64_t dup_total = 0;
        for (const auto& d : dups) dup_total += d;
        uint64_t missing = 0;
        for (size_t r = 0; r < seen.size(); ++r) missing += (seen[r] == 0);
        const double decode_secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dump0).count();
        std::cout << "tree: " << index_path << " (quantizer=" << idx->quantizer_type()
                  << ", dim=" << dim << ", leaves=" << leaves.size() << ")\n"
                  << "rows: " << n << "  leaf slots: " << slots
                  << "  duplicate slots (closure replicas): " << dup_total
                  << "  missing rows: " << missing << "\n"
                  << "leaf pass + vectors: " << std::fixed << std::setprecision(1)
                  << decode_secs << "s  output: " << out_path
                  << (no_vectors ? " (not written)" : "") << "\n";
        if (idx->io_engine() && p.exist("io-stats")) {
            idx->sample_zfs();
            io::IoStatsSnapshot io_now = idx->io_stats();
            io_now.zfs = io::zfs_delta(zfs_before, io_now.zfs);
            print_io_stats("index", io_now, idx->resident_bytes());
        }
        if (missing != 0)
            throw Error(ErrorCode::CorruptIndex,
                        "tree-dump-decoded: " + std::to_string(missing) +
                        " row ids are not stored in any leaf — coverage check failed");
        if (codes_mode) {
            ReStats tot;
            for (const auto& st : rs) {
                tot.single += st.single; tot.single_diff += st.single_diff;
                tot.repl += st.repl; tot.repl_diff += st.repl_diff;
                tot.repl_row_mismatch += st.repl_row_mismatch;
                tot.sum_margin += st.sum_margin; tot.max_margin = std::max(tot.max_margin, st.max_margin);
                tot.sum_dist += st.sum_dist;
                for (int i = 0; i < 7; ++i) tot.dist_hist[i] += st.dist_hist[i];
            }
            for (size_t r = 0; r < n; ++r) tot.repl_row_mismatch += row_rep_mismatch[r] != 0;
            if (reencode) {
                const uint64_t all = tot.single + tot.repl;
                const uint64_t alld = tot.single_diff + tot.repl_diff;
                const double slots_n = std::max<uint64_t>(1, all);
                std::cout << "re-encode check encode(decode(c)) vs c (leaf's own quantizer, no refit):\n"
                          << "  slots: " << all << "  differing: " << alld
                          << std::fixed << std::setprecision(6)
                          << " (" << 100.0 * alld / slots_n << "%)\n"
                          << "  rows in exactly 1 leaf: " << tot.single << " slots, differing "
                          << tot.single_diff << " (" << 100.0 * tot.single_diff / std::max<uint64_t>(1, tot.single) << "%)\n"
                          << "  closure-replicated rows: " << tot.repl << " slots, differing "
                          << tot.repl_diff << " (" << 100.0 * tot.repl_diff / std::max<uint64_t>(1, tot.repl) << "%)\n"
                          << "  replicated rows whose replica slots carry DIFFERENT codes: "
                          << tot.repl_row_mismatch << "\n"
                          << "  differing slots: mean differing bytes " << (alld ? tot.sum_dist / alld : 0.0)
                          << "  hist [1,2,3,4,5-8,9-16,17+] = ";
                for (int i = 0; i < 7; ++i) std::cout << tot.dist_hist[i] << (i < 6 ? "," : "");
                std::cout << "\n  differing slots: max input-to-boundary margin "
                          << tot.max_margin << "  mean "
                          << (alld ? tot.sum_margin / alld : 0.0) << "\n";
            }
            if (!codes_path.empty()) {
                const int cfd = ::open(codes_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
                if (cfd < 0)
                    throw Error(ErrorCode::IoError, "tree-dump-decoded: cannot create " + codes_path);
                std::vector<uint8_t> hdr(28);
                std::memcpy(hdr.data(), "G0BC", 4);
                const uint32_t v = raw ? 2u : 1u, n32 = static_cast<uint32_t>(n), cs32 = cs_raw, rb32 = rec_bytes;
                std::memcpy(hdr.data() + 4, &v, 4);
                std::memcpy(hdr.data() + 8, &n32, 4);
                std::memcpy(hdr.data() + 12, &dim, 4);
                std::memcpy(hdr.data() + 16, &cs32, 4);
                std::memcpy(hdr.data() + 20, &rb32, 4);
                uint64_t repl_rows = 0, diff_rows = 0;
                std::vector<uint8_t> rec(static_cast<size_t>(rec_bytes) * static_cast<size_t>(n));
                for (uint64_t r = 0; r < n; ++r) {
                    const uint32_t flags = (replica_count[r] > 1 ? 1u : 0u) | (row_diff[r] ? 2u : 0u);
                    repl_rows += (replica_count[r] > 1);
                    diff_rows += (row_diff[r] != 0);
                    uint8_t* rr = rec.data() + r * rec_bytes;
                    std::memcpy(rr, &row_hash[r], 8);
                    std::memcpy(rr + 8, &row_leaf[r], 4);
                    std::memcpy(rr + 12, &flags, 4);
                    if (raw) std::memcpy(rr + 16, &row_code[r * cs_raw], cs_raw);
                }
                uint64_t missing_leaf = 0;
                for (uint64_t r = 0; r < n; ++r) missing_leaf += (row_leaf[r] == UINT32_MAX);
                const auto write_all = [&](const uint8_t* p, size_t len) {
                    while (len) {  // write(2) caps a single call near 2 GiB
                        const ssize_t w = ::write(cfd, p, len);
                        if (w <= 0) return false;
                        p += w; len -= static_cast<size_t>(w);
                    }
                    return true;
                };
                if (!write_all(hdr.data(), hdr.size()) || !write_all(rec.data(), rec.size()))
                    throw Error(ErrorCode::IoError, "tree-dump-decoded: short write on " + codes_path);
                ::fsync(cfd); ::close(cfd);
                std::cout << "codes: wrote " << codes_path << " (" << n << " rows, 16 B each; "
                          << repl_rows << " rows in >1 leaf, "
                          << (reencode ? std::to_string(diff_rows) + " rows whose code changed on re-encode" : "no re-encode check")
                          << ")\n";
                if (missing_leaf)
                    throw Error(ErrorCode::CorruptIndex, "tree-dump-decoded: codes-out rows without leaf");
            }
        }
    }  // !score_only

    // Pass 2 (optional): score against the reference, both files streamed
    // sequentially in row order (no random access, no full in-RAM copy).
    if (!ref_path.empty()) {
        constexpr uint64_t kChunkRows = 16384;  // 2 × 48 MiB at 768d
        fbin_io::FbinReader ref_reader(ref_path);
        if (ref_reader.header().n != n || ref_reader.header().dim != dim)
            throw Error(ErrorCode::InvalidParam,
                        "tree-dump-decoded: reference shape mismatch on " + ref_path);
        // Rows come from the written file, or — with --no-vectors — straight
        // from the tree in row-id order (nothing on disk). Both through the
        // access layer (direct reads; no page cache).
        std::unique_ptr<fbin_io::FbinReader> rec_reader;
        std::unique_ptr<TreeSource> tsrc;
        if (!score_only && no_vectors) {
            tsrc = std::make_unique<TreeSource>(*idx, kChunkRows);
            std::cout << "scoring on the fly (no output file): tree replayed in "
                         "row-id order against " << ref_path << "\n";
        } else {
            rec_reader = std::make_unique<fbin_io::FbinReader>(out_path);
        }
        Chunk tchunk;
        const size_t chunk = static_cast<size_t>(kChunkRows) * dim;
        std::vector<float> a(chunk), b(chunk);
        std::vector<double> sq_err;
        sq_err.reserve(n);
        double sum_sq = 0, sum_l2 = 0, sum_cos = 0, sum_norm = 0, max_sq = 0;
        // Reconstruction digest (row-id order, fp32 bits of every coordinate):
        // two trees with the same digest decode to bit-identical vectors.
        uint64_t recon_digest = 1469598103934665603ULL;
        for (uint64_t r0 = 0; r0 < n; r0 += kChunkRows) {
            const uint64_t rows = std::min(kChunkRows, n - r0);
            ref_reader.read_rows(r0, rows, a.data());
            const float* yall = b.data();
            if (tsrc) {
                if (!tsrc->next(tchunk) || tchunk.count != rows)
                    throw Error(ErrorCode::CorruptIndex,
                                "tree-dump-decoded: tree replay ended at row " +
                                std::to_string(r0));
                yall = tchunk.vectors;
            } else {
                rec_reader->read_rows(r0, rows, b.data());
            }
            for (uint64_t i = 0; i < rows; ++i) {
                const float* x = &a[i * dim];
                const float* y = &yall[i * dim];
                double dot = 0, xx = 0, yy = 0, sq = 0;
                for (uint32_t d = 0; d < dim; ++d) {
                    const double diff = static_cast<double>(x[d]) - y[d];
                    dot += x[d] * y[d];
                    xx += x[d] * x[d];
                    yy += y[d] * y[d];
                    sq += diff * diff;
                }
                if (tsrc) {
                    for (uint32_t d = 0; d < dim; ++d) {
                        uint32_t bits;
                        std::memcpy(&bits, &y[d], sizeof(bits));
                        recon_digest = (recon_digest ^ bits) * 1099511628211ULL;
                    }
                }
                sq_err.push_back(sq);
                sum_sq += sq;
                sum_l2 += std::sqrt(sq);
                max_sq = std::max(max_sq, sq);
                sum_cos += (xx > 0 && yy > 0) ? dot / std::sqrt(xx * yy) : 1.0;
                sum_norm += std::sqrt(yy);
            }
        }
        std::sort(sq_err.begin(), sq_err.end());
        const auto pct = [&](double q) {
            return sq_err[std::min(sq_err.size() - 1,
                                   static_cast<size_t>(q * (sq_err.size() - 1)))];
        };
        std::cout << std::fixed << std::setprecision(5)
                  << "reconstruction error vs " << ref_path << " (n=" << n << "):\n"
                  << "  mean L2: " << sum_l2 / n
                  << "  mean L2^2: " << sum_sq / n
                  << "  max L2^2: " << max_sq << "\n"
                  << "  L2^2 p50: " << pct(0.50) << "  p99: " << pct(0.99) << "\n"
                  << "  mean cosine(recon, orig): " << sum_cos / n
                  << "  mean |recon|: " << sum_norm / n << "\n";
        if (tsrc)
            std::cout << "  recon digest (row-id order, fp32 bits): "
                      << std::hex << recon_digest << std::dec << "\n";
    }
    return 0;
}

void print_usage() {
    std::cerr << sextant::version_string("sextant") << "\n\n"
              << "Usage: sextant <command> [options]\n"
              << "Commands:\n"
              << "  build-tree  Build a hierarchical IVF tree index (single file).\n"
              << "              (alias for build-tree-pca, the PCA streaming build)\n"
              << "              Default: local_scalar codes + exact PCA routing basis\n"
              << "              (moments over the build input). Generational rebuilds:\n"
              << "              --carry-routing with --carry-centroids / --carry-pca /\n"
              << "              --carry-plane / --carry-membership; grid anchoring via\n"
              << "              --anchor-quantizers; moments via --moments-out /\n"
              << "              --pca-from-moments. Run `sextant build-tree --help`.\n"
              << "  tree-search Search a tree index. Computes recall if --ground-truth.\n"
              << "              --index --query --topk --n-probe --fastscan-w\n"
              << "              --adaptive-probe-gap --ground-truth --threads\n"
              << "              --search-threads (within-query leaf-parallel scan)\n"
              << "  sweep       n-probe × W recall/QPS grid with shared scans\n"
              << "             (one scan per n-probe serves all W)\n"
              << "             --pq-segments --pq-bits --pq-max-distortion --threads\n"
              << "             --log-level. Fraction rows via --probe-fraction;\n"
              << "             scan-feedback rows via --feedback (fixed:F|stall:M|kth:M)\n"
              << "             with optional --trace-file for probe traces\n"
              << "  trace      Analyze an EngineTrace file: replay scan-feedback\n"
              << "             stop rules (fixed/stall/kth grids), report fraction\n"
              << "             distribution + pq-recall (--ground-truth)\n"
              << "  tree-dump-decoded (internal/experimental) Decode every stored vector\n"
              << "              (lossy codes) to a row-id-indexed fp32 .fbin; optional --ref\n"
              << "              scores reconstruction error. --index --output --ref --threads\n"
              << "  tree-lineage  Print a tree's recorded provenance: built-from\n"
              << "              corpus, parent tree, carried pieces, PCA basis origin,\n"
              << "              reconstruction generation, coder tag. --file\n"
              << "  drift-check Compare a recent sample's marginals against the corpus\n"
              << "              histogram captured at build (--hist-out). Prints a\n"
              << "              calibrated chi2 drift score; exit 2 when it fires.\n"
              << "              Rebuild canary. --reference --recent --bins --null-rounds\n"
              << "  fsck       Check a tree index file. --repair rebuilds the bitmap/free-list.\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    sextant::install_crash_handler();
    sextant::init_logging();

    // Heap hygiene for the streaming build: the emission pass churns
    // multi-MB leaf buffers (payload stores, codes) that glibc keeps in
    // brk arenas after free — measured 1.7 GB of freed-but-held RSS on the
    // CulturaX 2.9M build. A low mmap threshold routes big allocations to
    // mmap (returned to the OS on free); a low trim threshold returns
    // arena tops. Peak RSS 7.1 -> 5.4 GB, build time unchanged.
#ifdef __GLIBC__
    mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    mallopt(M_TRIM_THRESHOLD, 128 * 1024);
#endif

    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string cmd = argv[1];

    // Rebuild argv for the sub-command parser (drop the sub-command token).
    std::vector<char*> sub_argv;
    sub_argv.push_back(argv[0]);
    for (int i = 2; i < argc; i++) sub_argv.push_back(argv[i]);
    int sub_argc = static_cast<int>(sub_argv.size());

    try {
        if (cmd == "build-tree" || cmd == "build-tree-pca") {
            return cmd_build_tree_pca(sub_argc, sub_argv.data());
        } else if (cmd == "tree-search") {
            return cmd_tree_search(sub_argc, sub_argv.data());
        } else if (cmd == "sweep") {
            return cmd_sweep(sub_argc, sub_argv.data());
        } else if (cmd == "tree-dump-decoded") {
            return cmd_tree_dump_decoded(sub_argc, sub_argv.data());
        } else if (cmd == "trace") {
            return cmd_trace(sub_argc, sub_argv.data());
        } else if (cmd == "drift-check") {
            return cmd_drift_check(sub_argc, sub_argv.data());
        } else if (cmd == "tree-lineage") {
            return cmd_tree_lineage(sub_argc, sub_argv.data());
        } else if (cmd == "fsck") {
            return cmd_fsck(sub_argc, sub_argv.data());
        } else if (cmd == "--help" || cmd == "-h" || cmd == "help") {
            print_usage();
            return 0;
        } else if (cmd == "--version" || cmd == "-V") {
            std::cerr << sextant::version_string("sextant") << '\n';
            return 0;
        } else {
            std::cerr << "sextant: unknown command '" << cmd << "'\n";
            print_usage();
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "sextant " << cmd << ": " << e.what() << "\n";
        return 1;
    }
}
