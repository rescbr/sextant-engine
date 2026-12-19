#pragma once

/// @file ivf_tree_index.hpp
/// Hierarchical IVF Tree index — the replacement for flat K-shard partitioning.
///
/// The tree partitions vectors top-down along the data manifold. A two-level
/// tree (Phase 1) has a root node pointing to K₁ level-1 nodes, each pointing
/// to leaves containing 5-10k vectors stored as FastScan PQ codes.
///
/// At search time:
/// 1. FP16 distance from query to all root centroids → sort → top n_probe_l0.
/// 2. For each probed root child: FP16 distance to its children → top n_probe_ln.
/// 3. Read the selected leaf extents through the I/O access layer
///    (sextant::io: O_DIRECT, coalesced runs; no page cache, no ARC).
/// 4. Scan leaves (FastScan), maintain top-W heap. Merge -> rerank -> return top-k.
///
/// The index file is a single page-based file (see superblock.hpp). NOTHING
/// mmaps it: a file that any process has mapped has every direct request on
/// it converted to buffered I/O by ZFS, which would defeat the cache-bypass
/// contract. All bytes come in through `sextant::io` into engine-owned
/// buffers (resident: routing nodes + leaf header pages + plane header;
/// pooled: leaf extents and plane blocks).
/// Quantizer-agnostic: supports PQ (4/8-bit) and PRQ (4-bit).

#include "io/engine.hpp"
#include "tree/page_allocator.hpp"
#include "tree/plane.hpp"
#include "tree/superblock.hpp"
#include "tree/tree_manifest.hpp"
#include "tree/tree_nodes.hpp"
#include "tree/leaf_coder.hpp"
#include "tree/leaf_extent_cache.hpp"
#include "tree/cardinality.hpp"  // CardinalityTable (Phase D selectivity estimation)
#include "quant/moment_accumulator.hpp"  // (n, Σx, Σxxᵀ) of originals
#include <sextant/column_data.hpp>
#include "sextant/config.hpp"
#include "sextant/types.hpp"
#include "sextant/schema.hpp"
#include <sextant/vector_source.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <unordered_map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sextant::io { class Engine; struct IoConfig; struct IoStatsSnapshot; }

namespace sextant { class PqQuantizer; }
namespace sextant { class ScalarLloydMaxQuantizer; }
namespace sextant { struct MarginalHistogram; }

namespace sextant::tree {

struct SearchScratch;  // internal per-thread search buffers (ivf_tree_index.cpp)

/// Frontier entry during routing (shared by search / search_batch / the
/// feedback probe loop).
struct ProbeEntry {
    float    dist;
    PageId   page;
    uint64_t pages;
    uint16_t is_leaf;
    const float16_t* centroid;  // inline FP16 centroid (points into the
                                // resident routing-node buffer)
};

/// One leaf extent held by a reader. Either a LeafExtentCache pin (cache
/// on, extent admitted) or a scratch buffer filled by one direct read
/// (cache off, or the cache refused the fill). Releasing the pin drops
/// the handle; the extent pointer stays valid until then. It is NEVER a
/// pointer into a mapping: there is none.
struct LeafPin {
    LeafExtentCache::Handle cache;   // cache entry (null handle = scratch)
    io::Buf buf;                     // scratch buffer (empty when cached)
    const uint8_t* data = nullptr;   // extent base (TreeLeafHeader)
};

/// A routed leaf candidate: the extent to scan + routing context.
struct LeafCandidate {
    PageId   page;           // leaf extent start page
    uint64_t pages;          // leaf extent length
    float    centroid_dist;  // distance from query to the leaf's parent centroid
    const float16_t* centroid;  // FP16 centroid of the leaf
};

/// The hierarchical IVF tree index.
///
/// Built via `build_streaming_pca()` (streaming Lloyd build), searched via
/// `search()`. On open, the superblock/manifest, the routing nodes, the
/// leaf header pages and the plane header are read ONCE through
/// `sextant::io` (O_DIRECT) and kept resident for the index's lifetime
/// (`resident_bytes()`); leaf extents and plane blocks are read on demand
/// as pooled `io::Buf`s (coalesced page-ordered runs). The file is never
/// mmapped.
/// Per-thread override for the i8 SDOT scan kernel (C ABI harnesses
/// serving mixed rows): >0 forces on, 0 forces off, -1 (default) = auto
/// (int8 kernel on AVX512/VNNI, float FMA otherwise). See the kernel
/// comment in search().
void set_scan_i8_override(int v);

class IVFTreeIndex {
public:
    IVFTreeIndex() = default;
    ~IVFTreeIndex();

    IVFTreeIndex(const IVFTreeIndex&) = delete;
    IVFTreeIndex& operator=(const IVFTreeIndex&) = delete;

    // --- Build parameters ---
    struct BuildConfig {
        uint32_t k_root = 0;           // root branching factor (0 = auto)
        uint32_t leaf_capacity = 5000; // max vectors per leaf
        uint64_t stage_budget_mb = 512;  // RAM budget for emission-pass
                                          // cluster staging arenas (0 = pure
                                          // disk staging). Bounds build RAM
                                          // at scale: in-flight leaf data
                                          // spills to disk beyond this.
        uint32_t cardinality_cap = kDefaultCardinalityCap;  // max exact
                                          // per-column cardinality entries
                                          // (freq map keys / numeric
                                          // histogram nodes; 0 = unlimited).
                                          // Bounds Phase D table RAM:
                                          // string columns switch to insert-
                                          // if-present + HLL distinct
                                          // estimate, numeric columns to
                                          // fixed 4096-bin histograms on
                                          // overflow.
        CardinalitySpec cardinality_spec;  // per-column tracking policy
                                          // (off/on/auto). Default: every
                                          // column Off (identifier-like
                                          // columns carry no information in
                                          // their freq maps). Populate from
                                          // --cardinality-col.
        uint16_t n_probe_l0 = 0;       // probe count at level 0 (0 = auto)
        uint16_t n_probe_ln = 0;       // probe count at deeper levels (0 = auto)
        float probe_fraction = 0.0f;   // corpus-fraction probe budget to bake
                                       // into the manifest (0 = scaled default:
                                       // min(0.5, 500K vecs/query ÷ n))
        ResolvedParams params;         // PQ/PRQ config
        float adaptive_probe_gap = 0.0f;  // geometric gap pruning (0=off default;
                                          // see ResolvedParams note — 1.5 silently
                                          // destroyed recall on noise-heavy data)
        float median_lid = 0.0f;
        uint32_t num_threads = 0;
        uint32_t pca_dims = 32;      // PCA dimensions for build_streaming_pca
                                      // (0 = DISABLE PCA routing: full-dim
                                      //  fp16 centroid routing)
        uint32_t max_lloyd_passes = 10;  // max streaming Lloyd refinement passes
        /// Geo/H3 warm-start: k_root×dim centroids in ORIGINAL vector space
        /// (f32). Non-empty replaces the sample-stride k-means init (projected
        /// through the trained PCA basis). With max_lloyd_passes == 0 the
        /// in-sample k-means iterations are skipped too (pure geographic arm).
        std::vector<float> initial_centroids;
        uint32_t k_root_max_depth2 = 2048;  // k_root above this forces depth-3
        float closure_multiplier = 0.15f;  // closure epsilon = multiplier × mean_gap
        // Gate-0b `--anchor-quantizers <prev.tree>`: carry the quantizer
        // GRID over from a previous-generation tree instead of fitting it on
        // this build's (reconstruction) input — global families copy the
        // previous global state; local families reuse the closest previous
        // leaf's lo/steps (local_scalar) or centroid+codebook (local_pq).
        // Clustering, PCA and codes are still computed from the input.
        std::string anchor_quantizers_path;
        // Opened previous tree (owned by the caller; must outlive the build).
        const IVFTreeIndex* anchor_quantizers = nullptr;
        // Accept a new↔old leaf match only when the new centroid lies within
        // this fraction of the old centroid's distance from the corpus mean
        // (old tree's PCA space). Unmatched leaves are fitted normally.
        float anchor_max_rel_dist = 0.5f;

        // Gate-0d `--carry-routing <prev.tree>`: reuse the previous
        // generation's ROUTING state instead of re-deriving it from the build
        // input. Must name the same tree as `anchor_quantizers` (the quantizer
        // grid is carried too). Independent pieces, each attributable:
        //   carry_centroids:  root-child and leaf centroids are the previous
        //     tree's; no sample k-means, no Lloyd. Each row is re-assigned to
        //     the NEAREST carried centroid: root children in PCA space under
        //     the usual closure rule, then the nearest carried leaf of each
        //     target child in original space. Leaves overflow at
        //     leaf_capacity into re-derived (centroid = member mean) leaves.
        //   carry_pca:        the PCA routing basis (projection rows +
        //     mean_proj) is the previous tree's; no refit.
        //   carry_plane:      the plane header (basis/mean/codebook) is adopted
        //     from the previous tree and the per-row plane codes of rows that
        //     keep their leaf are copied verbatim; rows that move are encoded
        //     from the decoded vector. b1g + blob (v1) layout only.
        //   carry_membership: every row keeps its previous leaf AND slot
        //     (identity arm); implies all three above.
        // Centroids are carried in their STORED form (inline fp16 in the
        // nodes; PCA-space root centroids from the PCA blob). Closure
        // epsilons are still derived from the build sample. Depth <= 2 only.
        const IVFTreeIndex* carry_routing = nullptr;
        bool carry_centroids = false;
        bool carry_pca = false;
        bool carry_plane = false;
        bool carry_membership = false;

        // Gate-0c histogram-fit experiment (global scalar families).
        // `fit_histogram` (owned by the caller): fit the global quantizer from
        // per-dimension histograms of the values instead of the 20k sample.
        // `hist_sinks` (owned by the caller; empty = off): accumulate a
        // per-dimension histogram of the build input for every sink in ONE
        // extra streaming pass (the min/max pass is walked anyway).
        // The caller's buffers are filled: edges dim × {lo, hi} (exact min and
        // max of the dim, uniform bins), counts dim × bins over every row and
        // over the training sample respectively.
        const MarginalHistogram* fit_histogram = nullptr;
        struct HistSink {
            uint32_t bins = 0;
            std::vector<float>* edges = nullptr;      // dim × {lo, hi}
            std::vector<uint64_t>* counts = nullptr;  // dim × bins, every row
            std::vector<uint64_t>* sample = nullptr;  // dim × bins, sample
        };
        std::vector<HistSink>* hist_sinks = nullptr;

        // Moments `(n, Σx, Σxxᵀ)` of the build input (quantization-base
        // §B.3 / D.7), per index. `moments_out` (owned by the caller; null =
        // off) is filled in the SAME streaming pass as the training sample.
        // `moments_in` (owned by the caller; null = off): take the routing
        // PCA basis and mean from these moments instead of the 20k sample
        // (`--pca-from-moments`).
        MomentAccumulator* moments_out = nullptr;
        const MomentAccumulator* moments_in = nullptr;
        // Escape hatch / A-B arm: take the basis from the randomized 20k
        // sketch (`compute_pca_rotation_public`, pre-2026-12-04 default)
        // instead of the exact moments PCA. Off by default
        // (`--legacy-sketch-pca`).
        bool legacy_sketch_pca = false;
        /// Lineage provenance (manifest [lineage]): description of the
        /// build input (source path, or "reconstructions:<tree>" for
        /// --input-tree builds) and the reconstruction generation (0 =
        /// originals; the caller derives parent generation + 1). Parent
        /// tree uuid and carried pieces are derived from
        /// anchor_quantifiers/carry_routing; the basis origin from
        /// carry_pca / legacy_sketch_pca / pca_dims.
        std::string lineage_built_from;
        uint32_t lineage_generation = 0;
        /// True when the build input is a tree's RECONSTRUCTIONS
        /// (--input-tree). Engine-side guard for the "never refit on
        /// reconstructions" rule (quantization-base P2): the build then
        /// hard-fails unless every piece of fitted state is carried
        /// (--anchor-quantizers grid + per-leaf anchors) or fitted from a
        /// histogram of ORIGINALS (--fit-from-histogram). Measured cost of
        /// violating it: L2² 0.0053 → 0.0625, recall −3.3 pp over 9
        /// generations (gate 0b).
        bool training_input_is_reconstructions = false;
        Schema filter_schema;        // empty = no filter columns (today's behavior)

        /// Filter column data (Phase C). When non-empty, filter column values
        /// are written to leaf extents during build. Indexed by row_id
        /// (0..N-1). Must match filter_schema column count and types. Only
        /// build_streaming_pca consumes this; the other build paths ignore it.
        std::vector<ColumnData> filter_column_data;

        /// Payload data (Phase E). When non-empty, per-vector opaque payload
        /// blobs are written to per-leaf payload extents. payload_offsets[i]
        /// ..payload_offsets[i+1] gives the byte range for row_id i.
        /// payload_offsets has N+1 entries. Must be non-empty when
        /// filter_schema.has_payload is true. Only build_streaming_pca consumes
        /// this; the other build paths ignore it.
        const uint8_t* payload_data = nullptr;
        const uint32_t* payload_offsets = nullptr;  // N+1 entries
        /// Number of entries in payload_offsets (must be N+1 when the
        /// pointer is non-null). Validated at build entry; 0 with a
        /// non-null pointer fails validation.
        uint64_t payload_offsets_count = 0;

        /// Optional metrics sink (metrics.hpp). When null, phase records
        /// still accumulate into BuildResult::phases but emit only via the
        /// default log line created inside the build.
        metrics::MetricsSink* metrics_sink = nullptr;

        /// In-build routing-plane encoding (plane v2 phase A: rides the
        /// build's training sample + emission pass, replaces the post-hoc
        /// corpus re-read of attach_plane for new trees; works for any
        /// VectorSource, not just fp32 fbin).
        bool plane_attach = false;
        PlaneEncoding plane_enc = PlaneEncoding::B1G;
        uint16_t plane_rank = 128;
        uint32_t plane_train_rows = 20000;  // capped at the build sample size
        /// 0 = blob (v1, default): blocks in one contiguous plane extent —
        /// optimal for the sweep-everything stage-1 (measured 335 vs 152
        /// cold QPS @10M on 1M-record ZFS). 1 = leaf (v2): blocks ride the
        /// leaf extents — parity on small-record storage, prerequisite for
        /// in-leaf mutation experiments.
        uint8_t plane_layout = 0;

        /// Allocation-bitmap region size override (0 = auto). Pages of bitmap
        /// reserved at format time; one bitmap page addresses 32768 file
        /// pages (128 MiB). Auto sizing accounts for vectors, codebooks and
        /// payload; set manually only to work around a bad estimate (build
        /// fails loudly at flush if the region is too small).
        uint32_t bitmap_pages = 0;
    };

    // --- Search observability ---

    /// Aggregated search counters (queries, leaves probed, bytes touched,
    /// rerank count, LeafExtentCache hits/misses). Window semantics:
    /// accumulate across searches, take deltas via search_stats().
    /// snapshot_and_reset().
    const SearchStats& search_stats() const { return search_stats_; }

    /// Batch-path observability (search_batch only). Same delta contract
    /// as search_stats(): snapshot_and_reset() per window.
    const BatchStats& batch_stats() const { return batch_stats_; }


    /// PCA-preconditioned streaming build: project vectors onto top-k PCs
    /// before routing. On high-LID data (d_eff≈2), this exposes the manifold
    /// structure so k-means converges. Scan codes stay in original space.
    /// Handles all depths: depth=1 (n_leaves ≤ k_root, root → leaves
    /// directly), depth=2 (root → L2 internal nodes → leaves), and depth=3
    /// (root → L1 → L2 → leaves when k_root exceeds k_root_max_depth2).
    static BuildResult build_streaming_pca(VectorSource& source,
                                             const std::string& output_path,
                                             const BuildConfig& cfg);

    /// Open an existing tree index for searching. Direct I/O only (see the
    /// class comment). Throws IoError when the filesystem rejects O_DIRECT.
    ///
    /// `leaf_cache_bytes` (0 = off) sizes an engine-owned LeafExtentCache
    /// for the search path: leaf extents are served from a DRAM-budgeted
    /// W-TinyLFU cache (one direct read on miss) instead of a per-query
    /// scratch buffer. This is the only BENCHMARK_RULES-reportable warm
    /// data layer; routing nodes, leaf header pages and the plane header
    /// are always resident (counted in `resident_bytes()`).
    ///
    /// `plane_cache_bytes` is accepted and IGNORED (the plane sweep reads
    /// every leaf's blocks once per batch; a cache never paid off).
    ///
    /// `writable=false` (default): read-only serving handle.
    /// `writable=true`: build-internal reopen for `attach_plane_from`
    /// (the in-build plane tail); adds a buffered writer handle. There is
    /// no mutation API on this class any more.
    /// `io_cfg` (null = defaults): access-layer configuration (unit
    /// override, QD, pool bytes); see io/io_config.hpp.
    static std::unique_ptr<IVFTreeIndex> open(const std::string& path,
                                               uint64_t leaf_cache_bytes = 0,
                                               uint32_t cache_window_pct = 1,
                                               uint64_t plane_cache_bytes = 0,
                                               bool writable = false,
                                               const io::IoConfig* io_cfg = nullptr);

    // --- I/O observability (access layer) ---
    /// Engine I/O counters since open (bytes read, over-read, in-flight,
    /// latency histogram, last ZFS sample).
    io::IoStatsSnapshot io_stats() const;
    /// Bytes of file data held resident for the index's lifetime: routing
    /// nodes (+ root), leaf header pages, plane header. Part of the cache
    /// budget; report it next to the leaf cache size.
    uint64_t resident_bytes() const { return resident_bytes_; }
    /// Refresh the ZFS iostats sample inside io_stats() (two /proc files).
    /// Call before and after a measured window and diff `zfs`.
    void sample_zfs() const { if (io_) io_->sample_zfs(); }
    /// The access-layer engine (null before open completes). Tools use it
    /// for their own reads of the SAME file without a second open.
    io::Engine* io_engine() const { return io_.get(); }

    // --- Search ---

    /// Search for the k nearest neighbors of `query` (dim floats).
    /// Returns up to k candidates sorted by ascending distance.
    ///
    /// `payload_locs`: BROKEN pending segmented storage / ABI v2. Leaf
    /// pointers cannot outlive the search now that extents live in
    /// released buffers; the vector is filled with null pointers. The
    /// search path is unchanged otherwise.
    std::vector<Candidate> search(const float* query, uint32_t k,
                                  const SearchConfig& config,
        std::vector<std::pair<const uint8_t*, uint32_t>>* payload_locs
            = nullptr) const;

    /// Sweep mode: evaluate multiple rerank shortlist widths W from ONE scan.
    /// When sweep_Ws is non-null, the search runs with W = max(*sweep_Ws) and
    /// bit-exact equivalent to running search() separately with each W (each
    /// W result is a prefix cut of the W_max scan order, followed by the same
    /// dedup/top-k selection as the normal path).
    /// Ignored when payload_locs is non-null (payload locations require the
    /// single-W path); also ignored when either sweep argument is null or
    /// sweep_Ws is empty.
    std::vector<Candidate> search(const float* query, uint32_t k,
    const SearchConfig& config,
                                  std::vector<std::pair<const uint8_t*, uint32_t>>* payload_locs,
                                  const std::vector<uint32_t>* sweep_Ws,
                                  std::vector<std::vector<Candidate>>* sweep_out,
                                  std::vector<PageId>* visited_leaf_pages = nullptr) const;

    /// Subtree-major batch search (the 1B-scale path). Routes every query,
    /// inverts the probe sets into a leaf→queries fanout table, then sweeps
    /// each UNIQUE probed leaf exactly once in page order — every query that
    /// probed it is scanned against that single read. I/O is shared across
    /// the batch (measured 50x read amplification eliminated vs query-major
    /// at zero engine-owned DRAM); compute is not (each (leaf, query) pair
    /// still runs its own scan).
    ///
    /// `queries` holds nq row-major vectors of dim() floats. results[i]
    /// receives query i's top-k, produced by the SAME per-query
    /// selection semantics as search() — identical inputs yield the same
    /// candidates modulo pq_dist tie order under parallelism (the same
    /// contract as search()'s parallel scan path).
    ///
    /// Predicates: per-query overrides via `per_query_predicates` (entry
    /// i is query i's predicate list; an empty list = unfiltered query).
    /// Null = the base config's predicates apply to every query. Each
    /// query routes (selectivity, summary pruning, adaptive W) and
    /// evaluates (harvest-time column checks) against its OWN predicate
    /// set — mixed filters in one batch are fine.
    ///
    /// Read layer (one path, two backends): without a leaf cache the
    /// sweep reads each unique leaf with a direct page-ordered pread;
    /// with one it pins, scans, and unpins per leaf (cross-window hot
    /// set). Everything finalize needs from a leaf (row_id, rerank
    /// distance, predicate verdict) is harvested into W-bounded pools
    /// right after the (query, leaf) scan — provably containing every
    /// final-heap entry (pool and heap share the same total order), so
    /// there is no overflow path and no mmap dependency. Feedback
    /// probing is rejected (adaptive probe sets cannot be coalesced).
    /// Queries whose predicate selectivity triggers the brute-force
    /// filtered fallback are served by the per-query search() path.
    ///
    /// Concurrency: config.search_threads > 1 parallelizes both the route
    /// phase and the sweep (threads claim contiguous page-ordered chunks of
    /// the unique-leaf list; per-query heaps/setups are sharded per thread
    /// and merged deterministically).
    void search_batch(const float* queries, uint32_t nq, uint32_t k,
                                              const SearchConfig& config,
                                              std::vector<std::vector<Candidate>>& results,
                                              const std::vector<std::vector<Predicate>>*
                                                  per_query_predicates = nullptr,
                                              const std::vector<float>* per_query_probe_fraction =
                                                  nullptr) const;


    // --- Routing diagnostics (loss-decomposition harness) ---

    /// Physical location + stored vector count of every leaf, in leaf-table
    /// order. `page` is the first physical page of the leaf extent — the same
    /// value search() reports in `visited_leaf_pages` for scanned leaves.
    struct DebugLeafInfo { PageId page; uint64_t pages; uint32_t count; };
    std::vector<DebugLeafInfo> debug_leaf_info() const;

    /// Row ids stored in leaf `leaf_id` (one direct read of the extent,
    /// then its row_id array). With closure replication a row id can appear
    /// in several leaves. Returns empty for an out-of-range leaf_id.
    std::vector<RowId> debug_leaf_row_ids(uint32_t leaf_id) const;

    /// Read leaf `leaf_id` through the access layer into a pooled buffer
    /// and call `fn(leaf_ptr)` with the extent base (a TreeLeafHeader)
    /// while the buffer is valid. Everything per-leaf goes through here:
    /// row ids, codes, decode. Returns false for an out-of-range leaf.
    using LeafFn = std::function<void(const uint8_t* leaf_ptr)>;
    bool debug_with_leaf(uint32_t leaf_id, const LeafFn& fn) const;
    /// A private heap copy of the leaf extent (pages x kPageSize bytes).
    /// Build-time anchoring (`--anchor-quantizers`, local families) keeps
    /// the matched leaf's parameters alive for a flush.
    std::vector<uint8_t> debug_leaf_copy(uint32_t leaf_id) const;
    /// Row ids of a leaf already in memory (`leaf_ptr` from
    /// debug_with_leaf / a search pin).
    std::vector<RowId> debug_leaf_row_ids_at(const uint8_t* leaf_ptr) const;
    /// Read + decode EVERY slot of leaf `leaf_id` once: writes count x
    /// dim() floats to `out` (capacity: the tree's max leaf count x dim),
    /// returns the slot count (0 = out of range). Same per-slot decode as
    /// fetch_vector.
    uint32_t debug_decode_leaf(uint32_t leaf_id, float* out) const;
    /// Decode every slot of a leaf already in memory into `out` (count x
    /// dim floats, slot order); returns the slot count.
    uint32_t debug_decode_leaf_rows(const uint8_t* leaf_ptr, float* out) const;
    /// Upper bound on slots per leaf (max stored count; leaf_capacity
    /// before the header pages are loaded). Size decode buffers with it.
    uint32_t max_leaf_slots() const {
        uint32_t m = 0;
        if (!leaf_counts_.empty()) {
            for (uint32_t c : leaf_counts_) m = std::max(m, c);
            return m;
        }
        // Header pages not loaded: bound by bytes (a slot needs >= one code).
        const uint32_t cs = std::max(1u, coder_->code_size());
        for (const auto& e : leaf_table_)
            m = std::max(m, static_cast<uint32_t>(e.pages * kPageSize / cs));
        return m;
    }
    /// Stored slot count of leaf `leaf_id` (resident header page when the
    /// tree has a plane, else one header-page read).
    uint32_t debug_leaf_count(uint32_t leaf_id) const;

    // --- Gate-0d routing carry: routing-structure views (depth <= 2) ---

    /// Root child i's inline FP16 centroid widened to f32 (k_root × dim).
    std::vector<float> debug_root_centroids() const;
    /// Leaf l's stored routing centroid (the inline FP16 centroid of its
    /// parent node's child entry) widened to f32 (n_leaves × dim).
    std::vector<float> debug_leaf_centroids() const;
    /// Leaf l → position of its parent in the root's child list (depth 1:
    /// the root child that IS the leaf; depth 2: the L2 node's index).
    /// Empty for depth 3 (not supported by the carry path).
    std::vector<uint32_t> debug_leaf_parent() const;
    /// Read an arbitrary page range of the tree file into a pooled buffer
    /// (page-aligned; whole pages). Diagnostics/benchmarks.
    io::Buf debug_read_pages(PageId page, uint32_t pages) const;
    /// The whole routing-plane extent in one pooled buffer (v1 blob
    /// layout: header + every leaf's blocks; v2: header only). For
    /// diagnostics that scan blocks through PlaneIndex directly.
    io::Buf debug_plane_extent() const {
        return read_pages_(superblock_.plane_page(), superblock_.plane_pages());
    }
    /// Superblock plane extent geometry (page, pages); pages == 0 when the
    /// tree has no plane.
    std::pair<PageId, uint32_t> plane_extent_pages() const {
        return {superblock_.plane_page(), superblock_.plane_pages()};
    }

    /// Decode the stored (lossy) vector for a leaf slot by leaf id — the
    /// same decode path as fetch_vector(), addressed without a search
    /// payload_loc. Writes `dim()` floats to `out`. Returns false when the
    /// leaf id or slot is out of range. Purpose: whole-tree reconstruction
    /// dumps (CLI `tree-dump-decoded`, generation-decay measurements).
    bool debug_decode_leaf_slot(uint32_t leaf_id, uint32_t slot,
                                float* out) const;

    /// Per-slot code diagnostics for one leaf (gate-0b instrumentation).
    /// Fills, in slot order: `row_ids` (count entries), `code_hash`
    /// (64-bit FNV-1a of the packed code bytes), `code_dist` (number of
    /// bytes by which encode(decode(code)) differs from `code` — 0 means
    /// the leaf's coder round-trips this slot exactly) and `margin`
    /// (for differing slots: the input-to-boundary margin reported by the
    /// coder; 0 otherwise). Returns the slot count, 0 for an out-of-range
    /// leaf. The re-encode uses the coder's ordinary build/insert path
    /// against THIS leaf's quantizer (no refit).
    struct DebugLeafCodes {
        std::vector<RowId> row_ids;
        std::vector<uint64_t> code_hash;
        std::vector<uint32_t> code_dist;   // differing bytes (0 = stable)
        std::vector<float> margin;         // input-to-boundary margin (diffs)
        std::vector<uint8_t> codes;         // count × code_size() packed codes
    };
    DebugLeafCodes debug_leaf_codes(uint32_t leaf_id) const;
    /// Per-slot code diagnostics of a leaf already in memory.
    DebugLeafCodes debug_leaf_codes_at(const uint8_t* leaf_ptr) const;

    /// BROKEN pending segmented storage / ABI v2: always returns empty.
    /// (Leaf pointers no longer outlive a search; payload extents are not
    /// read on the direct path yet.)
    std::string_view fetch_payload(const uint8_t* leaf_ptr,
                                    uint32_t slot) const;

    /// Decode the stored (fp16-accurate) vector for a result. O(1) per
    /// result: decodes from the leaf's code region. `leaf_ptr` is a leaf
    /// extent base that is valid RIGHT NOW (inside a search pin or a
    /// debug_with_leaf callback). Writes `dim()` floats to `out`. Returns
    /// false when the slot is out of range.
    bool fetch_vector(const uint8_t* leaf_ptr, uint32_t slot,
                      float* out) const;

    // --- By-row fetch (the C-ABI product surface) ---

    /// Fetch the exact payload blob for `row_id` into `out`: locates the row
    /// by scanning the leaf table (direct reads, no search pin needed — safe
    /// any time the index is open), then reads the leaf's payload extent
    /// ([count offsets][count lengths][data] layout, see build_streaming_pca
    /// Phase E). Returns false when the row is absent (deleted or out of
    /// range); returns true with `out` empty for a live row with an empty
    /// payload or on a payload-less index.
    bool fetch_row_payload(RowId row_id, std::vector<uint8_t>& out) const;

    /// Convenience overload returning the payload bytes directly (empty when
    /// the row is absent, has an empty payload, or the index has no payloads).
    std::vector<uint8_t> fetch_row_payload(RowId row_id) const;

    /// Decode the stored (lossy) vector for `row_id` — same decode path
    /// as fetch_vector(), addressed by row via find_row(). Writes dim()
    /// floats. False when the row is absent.
    bool fetch_row_vector(RowId row_id, float* out) const;

    // --- Accessors ---

    uint32_t dim() const { return manifest_.dim; }
    /// Tree identity (32-char lowercase hex; empty on pre-UUID trees).
    const std::string& tree_uuid() const { return manifest_.uuid; }
    uint16_t m4() const { return manifest_.m4; }
    /// Scan-code bits per PQ code (manifest; 4 or 8).
    uint8_t scan_pq_bits() const { return manifest_.scan_pq_bits; }
    uint16_t depth() const { return manifest_.depth; }
    uint32_t k_root() const { return manifest_.k_root; }
    uint32_t n_leaves() const { return manifest_.n_leaves; }
    uint64_t n_pages() const { return superblock_.n_pages(); }
    uint32_t n_probe_l0_default() const { return manifest_.n_probe_l0; }
    uint32_t n_probe_ln_default() const { return manifest_.n_probe_ln; }
    float probe_fraction_default() const { return manifest_.probe_fraction; }
    uint32_t pca_dims_default() const { return manifest_.pca_dims; }
    // Read-only routing-structure views (benchmark/spike use): project a
    // query with proj_view()/proj_mean_view() then dot against the
    // centroid views to reproduce search-time routing scores.
    uint32_t pca_dims_view() const { return pca_dims_; }
    const float* pca_proj_view() const { return pca_proj_.data(); }
    const float* pca_proj_mean_view() const { return pca_mean_proj_.data(); }
    const float* pca_root_centroids_view() const { return pca_root_centroids_.data(); }
    uint32_t pca_root_centroid_count_view() const {
        return static_cast<uint32_t>(pca_root_centroids_.size() / std::max(1u, pca_dims_));
    }
    const float* pca_leaf_centroids_view() const { return pca_leaf_centroids_.data(); }
    uint32_t pca_leaf_centroid_count_view() const {
        return static_cast<uint32_t>(pca_leaf_centroids_.size() / std::max(1u, pca_dims_));
    }
    const std::string& quantizer_type() const { return manifest_.quantizer_type; }
    /// Global PQ quantizer view (global-codebook families only). Callers
    /// must not invoke this on local/scalar families.
    const PqQuantizer& quantizer() const { return *coder_->pq_quantizer(); }

    /// The per-family leaf coder owning all quantizer state.
    const LeafCoder& coder() const { return *coder_; }

    /// Declared filter schema (empty when the tree has no filter columns).
    /// Read from the manifest; read-only-handle safe.
    const Schema& filter_schema() const { return manifest_.schema; }

    /// True when the index was built with per-row payload blobs.
    /// Read from the manifest; read-only-handle safe.
    bool has_payload() const { return manifest_.schema.has_payload; }

    /// Safe metric accessor: works even when quantizer_ is null (local_pq).
    /// Uses the manifest's metric field (stored for all trees).
    MetricKind metric() const {
        return static_cast<MetricKind>(manifest_.metric);
    }

    /// True when this index uses per-leaf codebooks (no global codebook).
    bool is_local_pq() const {
        return coder_ && coder_->leaf_state() == LeafState::CodedLocal;
    }

    /// Global cardinality table (Phase D). Empty when no filter columns were
    /// present at build time. Used for predicate selectivity estimation.
    const CardinalityTable& cardinality() const { return card_table_; }

    // --- Stage-1 routing plane (plane.hpp) ---

    /// True when the index carries a plane extent (superblock plane_page).
    /// Plane-bearing indexes rank leaves by max query·proj over the
    /// per-vector quantized PCA plane instead of centroid distance.
    bool has_plane() const { return plane_ != nullptr; }
    const PlaneIndex* plane() const { return plane_.get(); }
    /// Full manifest (uuid, params, [lineage] provenance).
    const TreeManifest& manifest() const { return manifest_; }

    // --- INTERNAL: mutation (v3 seed; not public API) ---
    // The methods below (through the END marker) mutate an already-built
    // index. They are NOT part of the v1 public C++ surface
    // (build_streaming_pca / open / search / search_batch / fetch_payload /
    // fetch_vector / stats / fsck). Consumed by the C ABI mutation
    // entry points (src/capi/sextant_c.cpp) and internal tests.
    // Canonical include for mutation consumers: "tree/ivf_tree_mutate.hpp".
    //
    // Contract: writable open ONLY (open(..., /*writable=*/true) — a
    // read-only handle has no PageFile and every mutator throws).
    // Single-writer, multi-reader: no concurrent insert/delete/vacuum on
    // the same handle. Search on the SAME handle between mutations is
    // invalid until the mutation returns (reload_after_commit_ rebuilds
    // the resident routing state at each commit). Plane-bearing indexes
    // refuse mutation (v1 planes are immutable; v2 per-leaf plane rows
    // are not yet maintained by the append path).

    /// A single point to insert: vector + row_id. Row ids are assigned
    /// sequentially from the manifest's live count by insert_batch.
    struct InsertPoint {
        const float* vector;
        RowId row_id;
    };

    /// Insert a batch of points. Routes each to its nearest leaf, groups by
    /// leaf, grows each affected leaf once, appends codes/row_ids via the
    /// family's append_encode (frozen per-leaf quantizer state — never
    /// refit), appends per-row payload blobs (when the tree has payloads),
    /// recomputes the per-leaf filter summaries EAGERLY from the
    /// full post-insert column data (exact min/max + blooms — no
    /// under-proposal window), updates the global CardinalityTable and
    /// re-persists its blob, and commits. Leaves that exceed
    /// 2×leaf_capacity after insertion are split (family
    /// plan_split / encode_group).
    ///
    /// `filter_cols`: one ColumnData per schema filter column, each with
    /// exactly points.size() rows aligned with `points` (same shapes as
    /// the build's BuildConfig.filter_cols). Required (non-empty) when the
    /// tree has filter columns; must be empty otherwise. NULL handling
    /// follows ColumnData::null_mask (nullable columns only).
    ///
    /// `payload_offsets` / `payload_data`: `points.size() + 1` monotone byte
    /// offsets into `payload_data` delimiting each point's opaque payload
    /// blob. Required (non-null `payload_offsets`) when the tree has
    /// payloads; must both be null otherwise.
    void insert_batch(const std::vector<InsertPoint>& points,
                      const std::vector<ColumnData>& filter_cols = {},
                      const uint64_t* payload_offsets = nullptr,
                      const uint8_t* payload_data = nullptr);

    /// Delete a batch of row_ids: find (leaf, slot) by scanning row_id
    /// arrays, compact survivors via coder->compact, mark summary_dirty,
    /// decrement the manifest count, commit once at the end. Not-found
    /// row ids are skipped (warned). Requires a family that implements
    /// compact (global PQ + scalar/local scalar flat families).
    void delete_batch(const std::vector<RowId>& row_ids);

    /// Vacuum result statistics.
    struct VacuumResult {
        uint64_t leaves_scanned = 0;
        uint64_t summaries_repaired = 0;
        double   elapsed_sec = 0;
    };

    /// Repair stale filter summaries on dirty leaves (after
    /// delete_batch). Vacuum does NOT refit any quantizer: codes are
    /// carried through compaction unchanged (gate 0b bit-exactness).
    VacuumResult vacuum();

    /// Number of live vectors across all leaves (sum of leaf header
    /// counts; reads every leaf header). Mutation diagnostics — for the
    /// O(1) logical count use n_vectors().
    uint64_t live_count() const;

    /// INTERNAL (mutation debug): extract leaf_id's plane row at `slot`
    /// (b1g nibbles, rank/4 bytes) into `out` by reading the leaf extent
    /// through file_. False when the leaf has no plane rows / not b1g.
    bool debug_leaf_plane_row(uint32_t leaf_id, uint32_t slot,
                              uint8_t* out) const;
    /// INTERNAL (mutation debug): leaf id holding `row_id` (full scan),
    /// or -1. Also outputs the slot index.
    int64_t debug_find_row(RowId row_id, uint32_t* slot_out) const;
    /// INTERNAL (mutation debug): route a vector to its leaf id.
    uint32_t debug_route(const float* query) const {
        return route_to_leaf_id_(query);
    }
    /// INTERNAL (mutation): per-leaf source pointer for VERBATIM plane-row
    /// carry. The leaf extent's plane region when it carries rows
    /// (post-commit v2 layout), else the v1 blob region (leaf extents
    /// don't carry plane rows before the first mutation commit). Byte
    /// length of the leaf's plane region via `bytes_out`. Returns nullptr
    /// when the leaf has no plane rows anywhere.
    const uint8_t* plane_rows_src_(uint32_t leaf_id,
                                   const std::vector<uint8_t>& leaf_buf,
                                   uint64_t* bytes_out);
    /// Parses + binds the v1 plane blob extent once (for plane_rows_src_
    /// on pre-mutation trees). No-op for v2 trees / plane-less trees.
    void ensure_blob_plane_();
    /// One-time v1(blob) -> v2(per-leaf) routing-plane migration at the
    /// first commit after a leaf-rewriting mutation (see definition).
    void migrate_plane_v2_(PageAllocator& alloc);
    // --- END INTERNAL ---

    // --- INTERNAL (build-time plane tail only; not public API) ---
    /// In-build plane tail (v1 blob layout): serializes the (already
    /// trained + encoded) writer, appends the plane extent through the
    /// buffered build handle, re-commits the superblock and binds the
    /// plane header. Requires the writable open. leaf_counts = per-leaf
    /// stored-member counts in leaf-table order.
    void attach_plane_from(PlaneWriter& writer,
                           const std::vector<uint32_t>& leaf_counts);

    /// Logical row count from the manifest (O(1)). Counts input rows
    /// indexed, NOT closure-replicated leaf slots. 0 = legacy manifest
    /// built before n_vectors was persisted.
    uint64_t n_vectors() const { return manifest_.n_vectors; }
    // --- END INTERNAL ---

private:
    // --- Open state ---
    std::string path_;
    mutable SearchStats search_stats_;  // relaxed atomics; search() is const
    mutable BatchStats batch_stats_;     // relaxed atomics; search_batch() is const
    /// Serializes Phase-3 leaf sweeps ACROSS concurrent search_batch calls
    /// (window pipelining): the sweep's page-ordered read stream must be
    /// the only leaf I/O in flight. Uncontended for single-window callers.
    /// Phases 0-2 (routing) may overlap a sweep freely.
    mutable std::mutex scan_stream_mu_;
    // One-shot guard for the oversized-manifest-probe-budget stderr note.
    mutable std::atomic<bool> probe_budget_warned_ = false;

    /// Warn (once) when the manifest's baked probe_fraction implies an
    /// extreme vectors-probed-per-query budget and no caller override is
    /// present. Called at every search()/search_batch() entry.
    bool maybe_warn_probe_budget_(const SearchConfig& config) const;
    // --- I/O access layer: the ONLY path to the file's bytes ---
    std::unique_ptr<io::Engine> io_;
    io::IoConfig io_cfg_;
    /// Resident routing nodes: every internal-node extent of the tree
    /// (root included), read page-aligned into one block; `node_base_` maps
    /// an extent's first page to its slice. Root child centroids point
    /// in here.
    io::Buf nodes_buf_;
    std::unordered_map<PageId, const uint8_t*> node_base_;
    /// Resident leaf header pages: page 0 of every leaf extent (count +
    /// plane_offset), read once at open when the tree carries a plane.
    mutable io::Buf leaf_hdr_buf_;
    mutable std::vector<uint32_t> leaf_counts_;   // stored slots per leaf
    mutable std::mutex hdr_mu_;            // guards the lazy header load
    /// Fills LeafExtentCache misses (direct read through the engine).
    std::unique_ptr<LeafFiller> leaf_filler_;
    friend struct TreeLeafFiller;
    void fill_leaf_cached_(uint64_t off_bytes, uint32_t bytes, uint8_t* dst) const;
    /// Bytes held resident (nodes + leaf header pages + plane header).
    mutable uint64_t resident_bytes_ = 0;
    // Engine-owned leaf-extent cache (null = off: search reads leaves into
    // per-query scratch buffers). See open().
    std::unique_ptr<class LeafExtentCache> leaf_cache_;
    /// Build-internal buffered writer handle (writable open only: the
    /// build's plane tail). Never used for reads.
    PageFile file_;
    Superblock superblock_;
    TreeManifest manifest_;
    // n_vectors as last persisted in the on-disk manifest blob. Differs
    // from manifest_.n_vectors between an insert/delete and the next
    // commit_mutable_ (which rewrites the config blob).
    uint64_t n_vectors_disk_ = 0;
    CardinalityTable card_table_;  // per-value frequencies for selectivity (Phase D)
    bool card_dirty_ = false;      // insert_batch touched card_table_ → rewrite blob at commit
    std::unique_ptr<PlaneIndex> plane_;  // stage-1 routing plane (optional)
    // v2 layouts: per-leaf plane-suffix offset, cached from the leaf
    // headers at open (the same pass that reads counts) — the sweep then
    // never faults a leaf header.
    mutable std::vector<uint32_t> leaf_plane_offset_;
    // Single per-family coder: owns the quantizer objects + all
    // family-specific leaf layout / scan / mutation logic.
    std::unique_ptr<LeafCoder> coder_;

    // --- Leaf extent table (indirection: leaf_id → page+pages) ---
    // Loaded at open() from the leaf_table blob. Mandatory: every tree the
    // current build path writes one; is_leaf ChildEntry child_page values
    // are leaf_id indexes into this table.
    std::vector<LeafTableEntry> leaf_table_;

    // Root node (parsed at open; points into nodes_buf_).
    const TreeNodeHeader* root_header_ = nullptr;
    // Flat array of root child centroids (FP16, k_root × dim).
    // Points into nodes_buf_ at the root node's child entries.
    struct RootChild {
        PageId page;
        uint64_t pages;
        uint16_t is_leaf;
        const float16_t* centroid;  // points into the resident nodes block
    };
    std::vector<RootChild> root_children_;

    // --- PCA routing state (loaded from pca blob if pca_dims > 0) ---
    uint32_t pca_dims_ = 0;           // 0 = no PCA routing (use FP16)
    std::vector<float> pca_proj_;     // projection matrix: pca_dims × dim (row-major)
    std::vector<float> pca_mean_proj_; // mean projection: pca_dims (precomputed dot(proj_k, mean))
    std::vector<float> pca_root_centroids_; // k_root × pca_dims (root centroids in PCA space)
    // For depth=2: leaf centroids in PCA space, stored per level-1 child.
    // Flat array: all leaves' PCA centroids, indexed by leaf order.
    // expand_probe_ reads the level-1 nodes from the resident block.
    std::vector<float> pca_leaf_centroids_; // n_leaves_total × pca_dims
    std::vector<uint64_t> pca_leaf_base_;  // per root child: starting global leaf ID

    /// Parse the root node from the resident block.
    void load_root_();

    // --- INTERNAL mutation helpers (ivf_tree_mutate.cpp) ---
    uint32_t route_to_leaf_id_(const float* query) const;
    uint32_t route_to_leaf_id_depth2_pca_(const float* query,
                                          const float* query_pca) const;
    std::vector<uint8_t> read_leaf_(uint32_t leaf_id) const;
    void write_leaf_(uint32_t leaf_id, std::vector<uint8_t>& buf,
                     uint32_t new_pages, PageAllocator& alloc);
    /// Persist mutation state: rewrite the leaf-table blob, flush the
    /// allocator bitmap, commit the superblock (two copies) + fdatasync,
    /// then reload_after_commit_(). `structure_changed` (a split grew
    /// the leaf table) forces the PCA leaf-centroid re-derivation; pure
    /// append/delete commits keep the build blob's f32 centroids.
    void commit_mutable_(PageAllocator& alloc,
                         bool structure_changed = false);
    /// Rebuild all in-memory routing state after an on-disk commit:
    /// superblock + leaf table (via file_), resident internal nodes,
    /// root parse, PCA leaf centroids (splits add leaves the build blob
    /// doesn't know), leaf-header page cache, leaf extent cache drop.
    void reload_after_commit_(bool structure_changed = false);
    void rebuild_pca_leaf_centroids_();
    uint32_t split_leaf_(uint32_t leaf_id, PageAllocator& alloc);
    void add_child_to_parent_(uint32_t leaf_id, uint32_t new_leaf_id,
                              const std::vector<float16_t>& cent0_fp16,
                              const std::vector<float16_t>& cent1_fp16,
                              uint32_t new_leaf_pages, PageAllocator& alloc);
    /// Post-insert summary propagation: OR every leaf's (fresh) filter
    /// summary into its ancestor child-entry summaries, bottom-up.
    /// OR-monotone: ancestors only ever grow, so the pruned-DFS proposal
    /// set is a superset of the true matches (over-proposal = recall-safe
    /// under-proposal never occurs). Returns true when any node changed.
    bool widen_ancestor_summaries_();

    void update_internal_child_(PageId node_page, uint32_t node_pages,
                                uint32_t slot, PageId new_child_page,
                                uint32_t new_child_pages,
                                PageAllocator& alloc);
    void require_writable_() const;
    /// INTERNAL (mutation debug): extract leaf_id's plane row at `slot`
    /// (b1g nibbles, rank/4 bytes) into `out` by reading the leaf extent
    /// through file_. False when the leaf has no plane rows / not b1g.
    /// Lazy PlaneWriter adopted from the attached plane (b1g only) for
    /// insert/split plane-row encoding. Throws for non-b1g planes.
    void ensure_plane_writer_();
    std::unique_ptr<PlaneWriter> plane_writer_;
    /// Parsed + bound v1 plane blob (pre-mutation trees; see
    /// plane_rows_src_). Null when the tree has no blob extent. The
    /// extent bytes are COPIED into owned storage (a pinned pooled Buf
    /// must not be held across a commit — reload_after_commit_ rebuilds
    /// the buffer pool and would leave the Buf's control dangling).
    std::unique_ptr<PlaneIndex> blob_plane_;
    std::vector<uint8_t> blob_plane_bytes_;  // owned extent copy
    // --- END INTERNAL mutation helpers ---

    /// Base pointer of the internal-node extent starting at `page`
    /// (resident). Throws CorruptIndex for a page that is not a node.
    const uint8_t* node_ptr_(PageId page) const;

    /// One direct read of [page, page+pages) into a fresh pooled buffer
    /// (page-aligned, whole pages). The caller owns the returned pin.
    io::Buf read_pages_(PageId page, uint32_t pages) const;
    /// Submit + reap one group of requests on the calling thread (engine
    /// QD applies). Every dst must stay alive until return.
    void read_group_(const std::vector<io::ReadReq>& reqs) const;
    /// Large groups of small requests (routing nodes, leaf header pages):
    /// contiguous slices of the offset-ordered list on pool workers, so the
    /// device sees page-ordered streams from every thread.
    void read_group_parallel_(std::vector<io::ReadReq>& reqs) const;
    /// Fill one leaf extent into `buf` (allocated here) by direct read.
    void read_leaf_into_(PageId page, uint32_t pages, io::Buf& buf) const;

    /// Resolve a leaf extent for the search path into `pin`: with the
    /// cache on, pin the extent (hit/miss counted into search_stats_; a
    /// refused fill falls through to a scratch read); with it off, one
    /// direct read into a scratch buffer. Returns the extent base, valid
    /// until release_leaf_pins_ drops the pin.
    const uint8_t* pin_leaf_(PageId page, uint32_t pages, LeafPin& pin,
                             bool* was_hit = nullptr) const;

    /// Release every pin taken by one search() call (QueryGuard exit path).
    void release_leaf_pins_(std::vector<LeafPin>& pins) const;

    /// Resident-node loading at open: root first, then every internal
    /// child extent, breadth-first (pages 0/1 of the file are the
    /// superblock copies, already in memory).
    void load_resident_nodes_();
    /// Leaf header pages (count + plane_offset per leaf): one coalesced
    /// read group, kept for the index's lifetime.
    void load_leaf_headers_() const;

    // --- Shared route/scan/finalize decomposition (search + search_batch) ---

    /// Resolve predicate column names to schema indices once per query.
    /// Returns false when a predicate (or geo longitude) references an
    /// unknown column → the query yields no results.
    bool resolve_pred_columns_(const SearchConfig& config,
                               std::vector<uint32_t>& pred_col_indices,
                               std::vector<uint32_t>& geo_lng_col_indices) const;

    /// Outcome of routing one query.
    enum class RouteStatus : uint8_t {
        Ok,                ///< candidates populated
        Empty,             ///< no leaf candidates (or unknown predicate column)
        FallbackFiltered,  ///< selectivity < 1%: caller must use the
                           ///< per-query brute-force filtered path
    };

    /// Route one query from the root to its leaf candidate set: query prep
    /// (FP16/PCA projection), predicate column resolution + selectivity,
    /// root scoring (fraction / gap / filter-directed variants), level-by-
    /// level descent, summary-based leaf pruning. Fills
    /// scratch.{pred_col_indices, geo_lng_col_indices, selectivity,
    /// route_node_bytes, root_dists} as side effects (feedback probing
    /// reuses root_dists). This is the exact routing block of search(),
    /// extracted so search_batch() shares it verbatim.
    RouteStatus route_query_(const float* query, const SearchConfig& config,
                             SearchScratch& scratch,
                             std::vector<LeafCandidate>& candidates) const;

    /// Plane stage-1 routing: rank ALL leaves by max query·proj over the
    /// routing plane, then select in score order until the cumulative
    /// leaf extent reaches probe_fraction of the corpus (the plane makes
    /// f the direct stage-2 cut). Predicate queries fall back to legacy
    /// descent (plane + predicate composition lands with the batch
    /// sweep). Sets the scratch side channels to their no-filter
    /// defaults; feedback probing is not meaningful (no descent).
    void plane_route_(const float* query, const SearchConfig& config,
                      std::vector<LeafCandidate>& candidates) const;

    /// Batched plane stage-1 (deployment shape): ONE leaf-major plane
    /// sweep for the whole batch (blocks read once, scored against all
    /// queries while cache-hot), then per-query fraction selection.
    void plane_route_batch_(const float* queries, uint32_t nq,
                            const SearchConfig& config,
                            std::vector<std::vector<LeafCandidate>>& out,
                            const std::vector<float>* per_query_fraction =
                                nullptr)
        const;

    /// Expand one internal frontier entry: read the node, score children
    /// (PCA leaf centroids when use_pca_leaves, else inline FP16), keep the
    /// top-n_probe_ln with gap pruning, resolve leaf ids to physical pages.
    /// Summary-aware: children whose filter summary can't match the
    /// predicates are pruned. node_bytes accumulates internal-node I/O.
    void expand_probe_(const ProbeEntry& e, bool use_pca_leaves,
                       uint32_t root_child_for_pca, float gap,
                       uint32_t n_probe_ln, const SearchConfig& config,
                       const std::vector<uint32_t>& pred_col_indices,
                       const std::vector<uint32_t>& geo_lng_col_indices,
                       SearchScratch& scratch,
                       std::vector<ProbeEntry>& out,
                       uint64_t& node_bytes) const;

    /// Per-query post-scan pipeline shared by search() and search_batch():
    /// materialize heap survivors (row_id + leaf pointers), predicate-filter
    /// the heap, rerank (coder or exact_rerank_base), dedup by row_id,
    /// adaptive shortlist cut, top-k, distance sort. Plain path only —
    /// payload_locs / sweep_Ws variants remain inline in search().
    void finalize_query_(const float* query, uint32_t k,
                         const SearchConfig& config,
                         SearchScratch& scratch,
                         std::vector<LeafCandidate>& candidates,
                         std::vector<const uint8_t*>& leaf_ptrs,
                         std::vector<HeapEntry>& sheap,
                         ScanSetup& scan_setup,
                         std::vector<Candidate>& results) const;

    /// Release the engine (every Buf must already be gone).
    void close();

    /// Brute-force PQ-decode fallback for extreme low selectivity (<1%).
    /// Walks ALL leaves (one coalesced direct read run at a time), checks
    /// summaries, scans filter columns for exact matches, PQ-decodes
    /// matching vectors, computes exact FP32 distance. Returns top-k by
    /// exact distance. `payload_locs`: broken pending segmented storage /
    /// ABI v2 (null pointers).
    std::vector<Candidate> search_brute_force_filtered(
        const float* query, uint32_t k, const SearchConfig& config,
        const std::vector<uint32_t>& pred_col_indices,
        const std::vector<uint32_t>& geo_lng_col_indices = {},
        std::vector<std::pair<const uint8_t*, uint32_t>>* payload_locs
            = nullptr) const;
};

}  // namespace sextant::tree
