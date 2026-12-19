#include "ivf_tree_index.hpp"

#include "engine/manifest_io.hpp"
#include "engine/probe.hpp"
#include "engine/partition.hpp"
#include "util/fp16.hpp"
#include "simd_kernels.hpp"
#include "tree/filter_column_write.hpp"  // filter column write path
#include "tree/filter_scan.hpp"         // filter predicate evaluation
#include "tree/coders/coder_factory.hpp"
#include "tree/coders/global_pq_coder.hpp"
#include "sextant/error.hpp"
#include "sextant/logging.hpp"
#include "sextant/engine_trace.hpp"
#include "sextant/vector_source.hpp"
#include "sextant/filter_column_data.hpp"
#include "sextant/phase_timer.hpp"
#include "tree/scan_pool.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <future>
#include <mutex>
#include <numeric>
#include <thread>
#include <deque>
#include <span>

namespace sextant::tree {

// ===========================================================================
// Destructor + close
// ===========================================================================

IVFTreeIndex::~IVFTreeIndex() {
    close();
}

void IVFTreeIndex::close() {
    // Resident pins go first: every Buf must be released before the engine
    // (its pool) is destroyed.
    nodes_buf_.unpin();
    leaf_hdr_buf_.unpin();
    node_base_.clear();
    root_header_ = nullptr;
    root_children_.clear();
    leaf_cache_.reset();
    plane_.reset();
    io_.reset();  // PageFile (build handle) closes with its destructor
}

// ===========================================================================
// Access-layer helpers (the ONLY code in the tree that touches the file)
// ===========================================================================

io::Buf IVFTreeIndex::read_pages_(PageId page, uint32_t pages) const {
    if (pages == 0) return {};
    const uint32_t bytes = pages * kPageSize;
    io::Buf buf = io_->pool().allocate(bytes);
    io::ReadReq r{page * kPageSize, bytes, &buf};
    std::vector<io::ReadReq> one{r};
    read_group_(one);
    return buf;
}

void IVFTreeIndex::read_group_(const std::vector<io::ReadReq>& reqs) const {
    if (reqs.empty()) return;
    io_->submit(reqs);
    std::vector<io::ReadDone> done(reqs.size());
    size_t got = 0;
    while (got < reqs.size()) {
        const size_t n = io_->reap(reqs.size() - got,
                                   std::span(done.data() + got, reqs.size() - got));
        if (n == 0) break;
        got += n;
    }
    io_->wait_all();
    if (got != reqs.size())
        throw Error(ErrorCode::IoError,
                    "IVFTreeIndex: incomplete read group on '" + path_ + "' (" +
                        std::to_string(got) + "/" + std::to_string(reqs.size()) + ")");
}

/// Parallel variant for large groups of small requests: pool workers take
/// contiguous slices of the offset-sorted list, so the device sees
/// page-ordered streams from every thread.
void IVFTreeIndex::read_group_parallel_(std::vector<io::ReadReq>& reqs) const {
    if (reqs.size() < 32) {
        read_group_(reqs);
        return;
    }
    const uint32_t t = static_cast<uint32_t>(
        std::min<size_t>({16u, reqs.size() / 16}));
    std::atomic<size_t> next{0};
    const size_t slice = (reqs.size() + t - 1) / t;
    auto worker = [&]() {
        for (;;) {
            const size_t k = next.fetch_add(1, std::memory_order_relaxed);
            const size_t b = k * slice;
            if (b >= reqs.size()) break;
            const size_t e = std::min(reqs.size(), b + slice);
            std::vector<io::ReadReq> part(reqs.begin() + b, reqs.begin() + e);
            read_group_(part);
        }
    };
    if (t == 1) {
        worker();
        return;
    }
    std::vector<std::future<void>> futs;
    auto& pool = scan_pool();
    for (uint32_t i = 0; i < t; ++i)
        futs.push_back(pool.push([&](int, ScanWorkerTag&) { worker(); }));
    for (auto& f : futs) f.get();
}

void IVFTreeIndex::read_leaf_into_(PageId page, uint32_t pages, io::Buf& buf) const {
    const uint32_t bytes = pages * kPageSize;
    buf = io_->pool().allocate(bytes);
    io::ReadReq r{page * kPageSize, bytes, &buf};
    read_group_(std::vector<io::ReadReq>{r});
}

// ===========================================================================
// LeafExtentCache fill: one direct read, bounced through an aligned pool
// buffer into the cache's heap buffer.
// ===========================================================================

namespace {

inline const uint8_t* u8(const std::byte* p) {
    return reinterpret_cast<const uint8_t*>(p);
}

}  // namespace

struct TreeLeafFiller final : LeafFiller {
public:
    explicit TreeLeafFiller(const IVFTreeIndex& idx) : idx_(idx) {}
    void fill_leaf(uint64_t off_bytes, uint32_t bytes, uint8_t* dst) override {
        idx_.fill_leaf_cached_(off_bytes, bytes, dst);
    }
private:
    const IVFTreeIndex& idx_;
};

void IVFTreeIndex::fill_leaf_cached_(uint64_t off_bytes, uint32_t bytes,
                                     uint8_t* dst) const {
    io::Buf buf = read_pages_(off_bytes / kPageSize, bytes / kPageSize);
    std::memcpy(dst, buf.data(), bytes);
    buf.unpin();
    io_->pool().quiesce();  // recycle on the filling thread
}

// ===========================================================================
// Open
// ===========================================================================

std::unique_ptr<IVFTreeIndex> IVFTreeIndex::open(const std::string& path,
                                               uint64_t leaf_cache_bytes,
                                               uint32_t cache_window_pct,
                                               uint64_t /*plane_cache_bytes*/,
                                               bool writable,
                                               const io::IoConfig* io_cfg) {
    auto idx = std::unique_ptr<IVFTreeIndex>(new IVFTreeIndex());
    // Fail fast on a missing path in every mode.
    if (!std::filesystem::exists(path)) {
        throw Error(ErrorCode::InvalidParam,
                    "IVFTreeIndex::open: no such file: " + path);
    }
    idx->path_ = path;
    idx->io_cfg_ = io_cfg ? *io_cfg : io::IoConfig{};
    try {
        idx->io_ = io::open_engine(path, writable ? io::OpenMode::ReadWrite
                                                  : io::OpenMode::ReadOnly,
                                   idx->io_cfg_);
    } catch (const Error& e) {
        throw Error(ErrorCode::IoError,
                    "IVFTreeIndex::open: cannot open '" + path +
                        "' for direct I/O (the tree never uses the page "
                        "cache; move it to a filesystem that honours "
                        "O_DIRECT): " + e.what());
    }
    if (writable) idx->file_ = PageFile(path, PageFileMode::ReadWrite);

    // Load superblock (two page-0/1 copies through the access layer).
    io::Buf sb_buf = idx->read_pages_(0, 2);
    idx->superblock_.load_from_copies(
        *reinterpret_cast<const SuperblockDisk*>(sb_buf.data()),
        *reinterpret_cast<const SuperblockDisk*>(sb_buf.data() + kPageSize));
    sb_buf.unpin();

    // Read the TOML config blob.
    if (idx->superblock_.config_page() == kInvalidPage) {
        throw Error(ErrorCode::CorruptIndex,
                    "IVFTreeIndex::open: no config blob in superblock");
    }
    const uint32_t cfg_pages = idx->superblock_.config_pages();
    io::Buf cfg_buf = idx->read_pages_(idx->superblock_.config_page(), cfg_pages);
    std::string cfg_text(reinterpret_cast<const char*>(cfg_buf.data()),
                         static_cast<size_t>(cfg_pages) * kPageSize);
    cfg_buf.unpin();
    // The config blob is page-padded with null bytes; trim to actual TOML.
    const size_t nul = cfg_text.find('\0');
    if (nul != std::string::npos) cfg_text.resize(nul);
    idx->manifest_ = manifest_from_toml(cfg_text);
    idx->n_vectors_disk_ = idx->manifest_.n_vectors;

    // Construct the per-family leaf coder (the only quantizer_type
    // interpretation besides the build resolve). Local families carry no
    // global blob; their state lives in the leaves.
    {
        CoderParams cp;
        cp.dim = idx->manifest_.dim;
        cp.m4 = idx->manifest_.m4;
        cp.pq_bits = idx->manifest_.scan_pq_bits;
        cp.metric = static_cast<MetricKind>(idx->manifest_.metric);
        cp.prq_nsplits = idx->manifest_.prq_nsplits;
        // scalar-family leaves carry the per-row fp16 bias block iff the
        // manifest says so (mandatory field since format v1).
        cp.has_ip_bias = idx->manifest_.scalar_row_bias;
        idx->coder_ = make_leaf_coder(idx->manifest_.quantizer_type, cp,
                                      /*for_open=*/true);
    }

    // Load the global state blob (codebook / scalar ruler) when present.
    if (idx->coder_->has_global_state()) {
        const auto cb_page = idx->superblock_.codebook_page();
        const auto cb_pages = idx->superblock_.codebook_pages();
        if (cb_page == kInvalidPage || cb_pages == 0) {
            throw Error(ErrorCode::CorruptIndex,
                        "IVFTreeIndex::open: no codebook in superblock");
        }
        io::Buf blob = idx->read_pages_(cb_page, cb_pages);

        // The blob is prefixed with its serialized size (u64), then
        // page-padded. Read the size and pass only the real bytes.
        uint64_t qblob_size = 0;
        std::memcpy(&qblob_size, blob.data(), sizeof(qblob_size));
        idx->coder_->deserialize_global(u8(blob.data()) + sizeof(qblob_size),
                                        static_cast<size_t>(qblob_size));
        blob.unpin();
    }

    // Load PCA routing data if present.
    if (idx->manifest_.pca_dims > 0 && idx->superblock_.pca_page() != kInvalidPage) {
        const auto pp = idx->superblock_.pca_page();
        const auto npg = idx->superblock_.pca_pages();
        io::Buf blob = idx->read_pages_(pp, npg);
        const float* f = reinterpret_cast<const float*>(blob.data());
        const uint32_t pd = idx->manifest_.pca_dims;
        const uint32_t d = idx->manifest_.dim;
        const uint32_t nl = idx->manifest_.n_leaves;

        idx->pca_dims_ = pd;
        size_t off = 0;
        // Projection matrix (pd x d).
        idx->pca_proj_.assign(f + off, f + off + pd * d);
        off += pd * d;
        // Mean projection (pd).
        idx->pca_mean_proj_.assign(f + off, f + off + pd);
        off += pd;
        // Root centroids in PCA space (kr x pd).
        // For depth>=3: the root has k_l1 children (super-cluster centroids).
        // For depth<=2: the root has k_root children.
        const uint32_t kr = (idx->manifest_.depth >= 3 && idx->manifest_.k_l1 > 0)
            ? idx->manifest_.k_l1 : idx->manifest_.k_root;
        idx->pca_root_centroids_.assign(f + off, f + off + kr * pd);
        off += kr * pd;
        // Leaf centroids in PCA space (nl x pd).
        // For depth>=3 this array is unused (deeper routing is FP16), but it
        // is still present in the blob layout; read it to keep off correct.
        idx->pca_leaf_centroids_.assign(f + off, f + off + nl * pd);
        blob.unpin();

        spdlog::info("[sextant] IVFTreeIndex: PCA routing enabled ({} dims)",
                     pd);
    }

    // Load the cardinality table (Phase D) if present. deserialize() reads
    // n_vectors_ from the blob header, so no separate reconstruction is needed.
    if (idx->superblock_.cardinality_page() != kInvalidPage &&
        idx->superblock_.cardinality_pages() > 0) {
        const auto cp = idx->superblock_.cardinality_page();
        const auto cpg = idx->superblock_.cardinality_pages();
        io::Buf blob = idx->read_pages_(cp, cpg);
        idx->card_table_.deserialize(u8(blob.data()),
            static_cast<size_t>(cpg) * kPageSize);
        blob.unpin();
    }

    // Load the leaf extent table (indirection for leaf extents).
    // Mandatory: every tree built by the current build path writes it.
    if (idx->superblock_.leaf_table_page() == kInvalidPage ||
        idx->superblock_.leaf_table_pages() == 0) {
        throw Error(ErrorCode::CorruptIndex,
            "tree index is missing the leaf extent table");
    }
    {
        const auto ltp = idx->superblock_.leaf_table_page();
        const auto ltpg = idx->superblock_.leaf_table_pages();
        io::Buf blob = idx->read_pages_(ltp, ltpg);
        // First 8 bytes = number of entries.
        uint64_t n_entries = 0;
        std::memcpy(&n_entries, blob.data(), 8);
        if (8 + n_entries * sizeof(LeafTableEntry) >
            static_cast<size_t>(ltpg) * kPageSize)
            throw Error(ErrorCode::CorruptIndex,
                        "IVFTreeIndex::open: leaf extent table overruns its extent");
        idx->leaf_table_.resize(n_entries);
        std::memcpy(idx->leaf_table_.data(), blob.data() + 8,
                    n_entries * sizeof(LeafTableEntry));
        blob.unpin();
    }

    // Routing nodes: every internal extent, resident for the index's life.
    idx->load_resident_nodes_();

    // Routing plane (optional extent, "0 pages = absent"): header pages
    // resident; per-leaf blocks are read by the sweep.
    if (idx->superblock_.plane_page() != kInvalidPage &&
        idx->superblock_.plane_pages() > 0) {
        io::Buf p0 = idx->read_pages_(idx->superblock_.plane_page(), 1);
        uint32_t hdr_pages = 0;
        if (!plane_header_pages(u8(p0.data()), hdr_pages) || hdr_pages > idx->superblock_.plane_pages())
            throw Error(ErrorCode::CorruptIndex,
                        "tree index has a corrupt/unsupported routing plane");
        p0.unpin();
        io::Buf pb = idx->read_pages_(idx->superblock_.plane_page(), hdr_pages);
        idx->plane_ = PlaneIndex::parse(u8(pb.data()),
                                        static_cast<size_t>(hdr_pages) * kPageSize,
                                        /*require_blocks=*/false);
        pb.unpin();
        if (!idx->plane_) {
            throw Error(ErrorCode::CorruptIndex,
                "tree index has a corrupt/unsupported routing plane");
        }
        idx->resident_bytes_ += static_cast<uint64_t>(hdr_pages) * kPageSize;
        idx->load_leaf_headers_();
        idx->plane_->bind(idx->leaf_counts_);
        spdlog::info("[sextant] IVFTreeIndex: routing plane attached "
                     "(enc={} rank={} {} B/vec)",
                     static_cast<unsigned>(idx->plane_->meta().encoding),
                     idx->plane_->meta().rank,
                     idx->plane_->meta().bytes_per_vec());
    }

    // Parse the root node from the resident block.
    idx->load_root_();

    // Optional engine-owned leaf cache (see open() doc). Sized at open so
    // the DRAM budget is an explicit, reportable number.
    if (leaf_cache_bytes > 0) {
        constexpr uint32_t kLeafCacheShards = 16;
        idx->leaf_filler_ = std::make_unique<TreeLeafFiller>(*idx);
        idx->leaf_cache_ = std::make_unique<LeafExtentCache>(
            leaf_cache_bytes, kLeafCacheShards, *idx->leaf_filler_,
            cache_window_pct);
        idx->leaf_cache_->set_expected_entries(idx->manifest_.n_leaves);
        spdlog::info("[sextant] IVFTreeIndex: leaf cache {} bytes ({} shards)",
                     leaf_cache_bytes, kLeafCacheShards);
    }

    // If PCA routing: build leaf_id mapping for depth=2 trees.
    // leaves were written during build). At search time, we need to map from
    // (root_child, local_child) -> global_leaf_id.
    if (idx->pca_dims_ > 0 && idx->manifest_.depth == 2) {
        // Build pca_leaf_base_ indexed by root child ID (not sequential).
        // Empty children get a sentinel (UINT32_MAX).
        idx->pca_leaf_base_.assign(idx->root_children_.size(), UINT64_MAX);
        uint32_t global_id = 0;
        for (uint32_t c = 0; c < idx->root_children_.size(); ++c) {
            const auto& rc = idx->root_children_[c];
            if (rc.is_leaf || rc.page == kInvalidPage) continue;
            const auto* nh = reinterpret_cast<const TreeNodeHeader*>(idx->node_ptr_(rc.page));
            idx->pca_leaf_base_[c] = global_id;
            global_id += static_cast<uint32_t>(nh->n_children);
        }
        // Splits after build add leaves that the build-time PCA blob does
        // not know about; rebuild PCA leaf centroids from the inline FP16
        // leaf centroids when the counts diverge (unsplit static trees keep
        // the exact build-time f32 blob).
        if (static_cast<size_t>(global_id) * idx->pca_dims_ !=
            idx->pca_leaf_centroids_.size()) {
            idx->rebuild_pca_leaf_centroids_();
        }
    }
    idx->io_->pool().quiesce();

    spdlog::info("[sextant] IVFTreeIndex: opened '{}' (depth={}, k_root={}, "
                 "n_leaves={}, dim={}, m4={}, quantizer={}, direct I/O, "
                 "resident {} B)",
                 path, idx->manifest_.depth, idx->manifest_.k_root,
                 idx->manifest_.n_leaves, idx->manifest_.dim, idx->manifest_.m4,
                 idx->manifest_.quantizer_type, idx->resident_bytes_);

    return idx;
}

// ===========================================================================
// Resident routing nodes / leaf header pages
// ===========================================================================

namespace {
struct NodeExtent { PageId page; uint32_t pages; };

/// Children of the internal node at `p` (extent of `pages` pages).
void node_internal_children(const uint8_t* p, uint32_t pages, uint16_t dim,
                            uint32_t summary_size,
                            std::vector<NodeExtent>& out_internal) {
    const auto* nh = reinterpret_cast<const TreeNodeHeader*>(p);
    if (nh->magic != kTreeNodeMagic || nh->extent_pages != pages)
        throw Error(ErrorCode::CorruptIndex,
                    "IVFTreeIndex: internal node magic/extent mismatch");
    const uint32_t cesize = child_entry_size(dim, summary_size);
    const uint8_t* e = p + sizeof(TreeNodeHeader);
    for (uint32_t i = 0; i < nh->n_children; ++i, e += cesize) {
        const auto* ce = reinterpret_cast<const ChildEntry*>(e);
        if (!ce->is_leaf && ce->child_page != kInvalidPage)
            out_internal.push_back({ce->child_page, static_cast<uint32_t>(ce->child_pages)});
    }
}
}  // namespace

void IVFTreeIndex::load_resident_nodes_() {
    const PageId root_page = superblock_.root_node_page();
    if (root_page == kInvalidPage) {
        throw Error(ErrorCode::CorruptIndex,
                    "IVFTreeIndex: superblock has no root node");
    }
    std::vector<NodeExtent> all;
    std::vector<NodeExtent> level{{root_page, superblock_.root_node_pages()}};
    while (!level.empty()) {
        // Read this level (one group, parallel over workers) into a
        // temporary block, then discover the next level from it.
        uint64_t pages_total = 0;
        std::vector<uint64_t> off(level.size());
        for (size_t i = 0; i < level.size(); ++i) {
            off[i] = pages_total;
            pages_total += level[i].pages;
        }
        io::Buf lvl = io_->pool().allocate(static_cast<uint32_t>(pages_total * kPageSize));
        std::deque<io::Buf> slices;
        std::vector<io::ReadReq> reqs;
        for (size_t i = 0; i < level.size(); ++i) {
            slices.push_back(lvl.slice(static_cast<uint32_t>(off[i] * kPageSize),
                                       level[i].pages * kPageSize));
            reqs.push_back(io::ReadReq{level[i].page * kPageSize,
                                       level[i].pages * kPageSize,
                                       &slices.back()});
        }
        read_group_parallel_(reqs);
        std::vector<NodeExtent> next;
        for (size_t i = 0; i < level.size(); ++i) {
            node_internal_children(u8(lvl.data()) + off[i] * kPageSize, level[i].pages,
                                   manifest_.dim, manifest_.summary_size, next);
        }
        all.insert(all.end(), level.begin(), level.end());
        level = std::move(next);
        for (auto& s : slices) s.unpin();
        lvl.unpin();
    }
    // One resident block: every internal extent at a page boundary.
    uint64_t total = 0;
    for (const auto& e : all) total += e.pages;
    nodes_buf_ = io_->pool().allocate(static_cast<uint32_t>(total * kPageSize));
    std::vector<io::ReadReq> reqs;
    std::deque<io::Buf> slices;
    uint64_t o = 0;
    for (const auto& e : all) {
        slices.push_back(nodes_buf_.slice(static_cast<uint32_t>(o * kPageSize),
                                          e.pages * kPageSize));
        reqs.push_back(io::ReadReq{e.page * kPageSize, e.pages * kPageSize, &slices.back()});
        node_base_[e.page] = u8(slices.back().data());
        o += e.pages;
    }
    read_group_parallel_(reqs);
    for (auto& s : slices) s.unpin();
    resident_bytes_ += total * kPageSize;
    io_->pool().quiesce();
}

void IVFTreeIndex::load_leaf_headers_() const {
    std::vector<uint32_t> valid;
    for (uint32_t l = 0; l < leaf_table_.size(); ++l)
        if (leaf_table_[l].page != kInvalidPage) valid.push_back(l);
    leaf_counts_.assign(leaf_table_.size(), 0);
    leaf_plane_offset_.assign(leaf_table_.size(), 0);
    if (valid.empty()) return;
    leaf_hdr_buf_ = io_->pool().allocate(static_cast<uint32_t>(valid.size() * kPageSize));
    std::vector<io::ReadReq> reqs;
    std::deque<io::Buf> slices;
    for (size_t i = 0; i < valid.size(); ++i) {
        slices.push_back(leaf_hdr_buf_.slice(static_cast<uint32_t>(i * kPageSize), kPageSize));
        reqs.push_back(io::ReadReq{leaf_table_[valid[i]].page * kPageSize, kPageSize,
                                   &slices.back()});
    }
    read_group_parallel_(reqs);
    for (auto& s : slices) s.unpin();
    for (size_t i = 0; i < valid.size(); ++i) {
        const auto* lh = reinterpret_cast<const TreeLeafHeader*>(
            u8(leaf_hdr_buf_.data()) + i * kPageSize);
        if (lh->magic != kTreeLeafMagic)
            throw Error(ErrorCode::CorruptIndex,
                        "IVFTreeIndex: leaf " + std::to_string(valid[i]) +
                        " header magic mismatch");
        leaf_counts_[valid[i]] = static_cast<uint32_t>(lh->count);
        leaf_plane_offset_[valid[i]] = lh->plane_offset;
    }
    resident_bytes_ += static_cast<uint64_t>(valid.size()) * kPageSize;
    io_->pool().quiesce();
}

void IVFTreeIndex::load_root_() {
    const auto root_page = superblock_.root_node_page();
    const uint8_t* root_ptr = node_ptr_(root_page);
    root_header_ = reinterpret_cast<const TreeNodeHeader*>(root_ptr);
    if (root_header_->magic != kTreeNodeMagic) {
        throw Error(ErrorCode::CorruptIndex,
                    "IVFTreeIndex: root node magic mismatch");
    }

    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    const uint32_t cesize = child_entry_size(dim, summary_size);
    root_children_.resize(static_cast<size_t>(root_header_->n_children));
    const uint8_t* p = root_ptr + sizeof(TreeNodeHeader);
    for (size_t i = 0; i < root_children_.size(); ++i) {
        const auto* ce = reinterpret_cast<const ChildEntry*>(p);
        // is_leaf children store a leaf_id (index into leaf_table_), not a
        // direct page pointer. Resolve it to the physical page here so the
        // search path is unchanged.
        PageId leaf_id = ce->child_page;
        PageId page = leaf_id;
        uint64_t pages = ce->child_pages;
        if (ce->is_leaf) {
            page = leaf_table_[leaf_id].page;
            pages = leaf_table_[leaf_id].pages;
        }
        root_children_[i].page = page;
        root_children_[i].pages = pages;
        root_children_[i].is_leaf = ce->is_leaf;
        root_children_[i].centroid = reinterpret_cast<const float16_t*>(
            p + sizeof(ChildEntry));
        p += cesize;
    }
}

const uint8_t* IVFTreeIndex::node_ptr_(PageId page) const {
    auto it = node_base_.find(page);
    if (it == node_base_.end())
        throw Error(ErrorCode::CorruptIndex,
                    "IVFTreeIndex: page " + std::to_string(page) +
                    " is not a resident routing node");
    return it->second;
}

// ===========================================================================
// Leaf pins
// ===========================================================================

const uint8_t* IVFTreeIndex::pin_leaf_(PageId page, uint32_t pages,
                                       LeafPin& pin, bool* was_hit) const {
    pin.cache.entry = nullptr;
    pin.buf.unpin();
    pin.data = nullptr;
    if (was_hit) *was_hit = false;
    if (leaf_cache_) {
        bool hit = false;
        uint64_t filled = 0;
        const uint8_t* p = leaf_cache_->pin(page, pages, pin.cache, &hit, &filled);
        search_stats_.on_cache_op(hit, filled);
        if (p) {
            if (was_hit) *was_hit = hit;
            pin.data = p;
            return p;
        }
    }
    // Cache off, or the cache refused the fill: one direct read into a
    // scratch buffer owned by the pin.
    read_leaf_into_(page, pages, pin.buf);
    pin.data = u8(pin.buf.data());
    return pin.data;
}

void IVFTreeIndex::release_leaf_pins_(std::vector<LeafPin>& pins) const {
    for (auto& p : pins) {
        if (p.cache.entry && leaf_cache_) leaf_cache_->unpin(p.cache);
        p.buf.unpin();
    }
    if (!pins.empty()) io_->pool().quiesce();  // recycle on the releasing thread
    pins.clear();
}

io::IoStatsSnapshot IVFTreeIndex::io_stats() const {
    return io_ ? io_->stats() : io::IoStatsSnapshot{};
}

// ===========================================================================
// Debug / decode API (TreeSource, tree-dump-decoded, anchoring)
// ===========================================================================

io::Buf IVFTreeIndex::debug_read_pages(PageId page, uint32_t pages) const {
    return read_pages_(page, pages);
}

bool IVFTreeIndex::debug_with_leaf(uint32_t leaf_id, const LeafFn& fn) const {
    if (leaf_id >= leaf_table_.size()) return false;
    const auto& e = leaf_table_[leaf_id];
    if (e.page == kInvalidPage) return false;
    io::Buf buf = read_pages_(e.page, e.pages);
    fn(u8(buf.data()));
    buf.unpin();
    io_->pool().quiesce();
    return true;
}

std::vector<uint8_t> IVFTreeIndex::debug_leaf_copy(uint32_t leaf_id) const {
    std::vector<uint8_t> out;
    debug_with_leaf(leaf_id, [&](const uint8_t* p) {
            out.assign(p, p + static_cast<size_t>(leaf_table_[leaf_id].pages) * kPageSize);
    });
    return out;
}

uint32_t IVFTreeIndex::debug_leaf_count(uint32_t leaf_id) const {
    if (leaf_id >= leaf_table_.size()) return 0;
    if (!leaf_counts_.empty()) return leaf_counts_[leaf_id];
    uint32_t n = 0;
    debug_with_leaf(leaf_id, [&](const uint8_t* p) {
        n = static_cast<uint32_t>(reinterpret_cast<const TreeLeafHeader*>(p)->count);
    });
    return n;
}

std::vector<IVFTreeIndex::DebugLeafInfo> IVFTreeIndex::debug_leaf_info()
    const {
    if (leaf_counts_.empty() && !leaf_table_.empty()) {
        // No plane: header pages are not needed by search; load them once
        // on first diagnostic use (cheap, coalesced group).
        std::lock_guard<std::mutex> lk(hdr_mu_);
        if (leaf_counts_.empty()) load_leaf_headers_();
    }
    std::vector<DebugLeafInfo> out;
    out.reserve(leaf_table_.size());
    for (uint32_t l = 0; l < leaf_table_.size(); ++l) {
        const auto& e = leaf_table_[l];
        out.push_back({e.page, e.pages, l < leaf_counts_.size() ? leaf_counts_[l] : 0});
    }
    return out;
}

std::vector<RowId> IVFTreeIndex::debug_leaf_row_ids_at(const uint8_t* leaf_ptr) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf_ptr);
    const uint64_t count = lh->count;
    if (count == 0) return {};

    // row_ids sit after the codes region; the offsets are family-owned.
    const uint8_t* rids = leaf_ptr + coder_->geometry(lh).rowids_offset;
    std::vector<RowId> out(count);
    for (uint64_t i = 0; i < count; ++i) out[i] = load_rowid(rids, i);
    return out;
}

std::vector<RowId> IVFTreeIndex::debug_leaf_row_ids(uint32_t leaf_id) const {
    if (leaf_id >= leaf_table_.size()) return {};
    std::vector<RowId> out;
    debug_with_leaf(leaf_id, [&](const uint8_t* p) { out = debug_leaf_row_ids_at(p); });
    return out;
}

uint32_t IVFTreeIndex::debug_decode_leaf(uint32_t leaf_id, float* out) const {
    uint32_t n = 0;
    debug_with_leaf(leaf_id, [&](const uint8_t* p) {
        n = static_cast<uint32_t>(reinterpret_cast<const TreeLeafHeader*>(p)->count);
        for (uint32_t s = 0; s < n; ++s) coder_->decode_one(p, s, out + static_cast<size_t>(s) * manifest_.dim);
    });
    return n;
}

IVFTreeIndex::DebugLeafCodes IVFTreeIndex::debug_leaf_codes_at(
    const uint8_t* leaf_ptr) const {
    DebugLeafCodes out;
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf_ptr);
    const uint32_t count = static_cast<uint32_t>(lh->count);
    out.row_ids = debug_leaf_row_ids_at(leaf_ptr);
    const uint32_t cs = coder_->code_size();
    out.codes.resize(static_cast<size_t>(count) * cs);
    coder_->extract_codes(leaf_ptr, count, out.codes.data());
    out.code_hash.resize(count);
    out.code_dist.assign(count, 0);
    out.margin.assign(count, 0.f);
    std::vector<float> vec(dim());
    std::vector<uint8_t> after(cs);
    const uint8_t* before_ptr = out.codes.data();
    for (uint32_t s = 0; s < count; ++s) {
        const uint8_t* cb = before_ptr + static_cast<size_t>(s) * cs;
        // FNV-1a 64 over the packed code bytes.
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t b = 0; b < cs; ++b) {
            h ^= cb[b];
            h *= 1099511628211ULL;
        }
        out.code_hash[s] = h;
        if (!fetch_vector(leaf_ptr, s, vec.data())) continue;
        std::fill(after.begin(), after.end(), 0);
        coder_->encode_with_leaf(leaf_ptr, vec.data(), after.data());
        uint32_t diff = 0;
        for (uint32_t b = 0; b < cs; ++b) diff += (cb[b] != after[b]);
        out.code_dist[s] = diff;
        if (diff)
            out.margin[s] = coder_->roundtrip_margin(leaf_ptr, cb,
                                                     after.data(), vec.data());
    }
    return out;
}

IVFTreeIndex::DebugLeafCodes IVFTreeIndex::debug_leaf_codes(uint32_t leaf_id) const {
    DebugLeafCodes out;
    if (leaf_id >= leaf_table_.size()) return out;
    debug_with_leaf(leaf_id, [&](const uint8_t* p) { out = debug_leaf_codes_at(p); });
    return out;
}

uint32_t IVFTreeIndex::debug_decode_leaf_rows(const uint8_t* leaf_ptr, float* out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf_ptr);
    const uint32_t n = static_cast<uint32_t>(lh->count);
    for (uint32_t s = 0; s < n; ++s)
        coder_->decode_one(leaf_ptr, s, out + static_cast<size_t>(s) * manifest_.dim);
    return n;
}

bool IVFTreeIndex::debug_decode_leaf_slot(uint32_t leaf_id, uint32_t slot,
                                           float* out) const {
    bool ok = false;
    debug_with_leaf(leaf_id, [&](const uint8_t* p) { ok = fetch_vector(p, slot, out); });
    return ok;
}

// ===========================================================================
// Payload / vector fetch
// ===========================================================================

std::string_view IVFTreeIndex::fetch_payload(const uint8_t* /*leaf_ptr*/,
                                               uint32_t /*slot*/) const {
    // broken pending segmented storage / ABI v2
    return {};
}

bool IVFTreeIndex::fetch_vector(const uint8_t* leaf_ptr, uint32_t slot,
                                 float* out) const {
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(leaf_ptr);
    if (slot >= lh->count) return false;
    coder_->decode_one(leaf_ptr, slot, out);
    return true;
}

bool IVFTreeIndex::fetch_row_payload(RowId row_id,
                                     std::vector<uint8_t>& out) const {
    out.clear();
    uint32_t slot = 0;
    const int64_t leaf_id = debug_find_row(row_id, &slot);
    if (leaf_id < 0) return false;
    const auto& e = leaf_table_[static_cast<size_t>(leaf_id)];
    io::Buf buf = read_pages_(e.page, e.pages);
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(buf.data());
    if (slot >= static_cast<uint32_t>(lh->count)) return false;
    if (lh->payload_extent_page == kInvalidPage
        || lh->payload_extent_pages == 0)
        return true;
    // Payload extent layout (build_streaming_pca Phase E):
    // [count u32 offsets][count u32 lengths][data]
    io::Buf pbuf = read_pages_(lh->payload_extent_page,
                               lh->payload_extent_pages);
    const uint32_t count = static_cast<uint32_t>(lh->count);
    const uint32_t* offsets =
        reinterpret_cast<const uint32_t*>(pbuf.data());
    const uint32_t* lengths = offsets + count;
    const uint8_t* data = reinterpret_cast<const uint8_t*>(lengths + count);
    const uint32_t len = lengths[slot];
    if (len > 0) {
        const uint8_t* blob = data + offsets[slot];
        out.assign(blob, blob + len);
    }
    return true;
}

std::vector<uint8_t> IVFTreeIndex::fetch_row_payload(RowId row_id) const {
    std::vector<uint8_t> out;
    fetch_row_payload(row_id, out);
    return out;
}

bool IVFTreeIndex::fetch_row_vector(RowId row_id, float* out) const {
    uint32_t slot = 0;
    const int64_t leaf_id = debug_find_row(row_id, &slot);
    if (leaf_id < 0) return false;
    const auto& e = leaf_table_[static_cast<size_t>(leaf_id)];
    io::Buf buf = read_pages_(e.page, e.pages);
    return fetch_vector(u8(buf.data()), slot, out);
}

// ===========================================================================
// Gate-0d routing carry: routing-structure views (resident nodes only)
// ===========================================================================

namespace {
// Child entry `j` of internal node `nh`: its inline FP16 centroid, widened.
void copy_child_centroid(const TreeNodeHeader* nh, uint32_t j, uint16_t dim,
                         uint32_t summary_size, std::vector<float>& out) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(nh) + sizeof(TreeNodeHeader) +
        static_cast<size_t>(j) * child_entry_size(dim, summary_size);
    const auto* cent = reinterpret_cast<const float16_t*>(p + sizeof(ChildEntry));
    for (uint16_t d = 0; d < dim; ++d) out.push_back(static_cast<float>(cent[d]));
}
}  // namespace

std::vector<float> IVFTreeIndex::debug_root_centroids() const {
    std::vector<float> out;
    out.reserve(root_children_.size() * manifest_.dim);
    for (const auto& rc : root_children_)
        for (uint16_t d = 0; d < manifest_.dim; ++d)
            out.push_back(static_cast<float>(rc.centroid[d]));
    return out;
}

std::vector<float> IVFTreeIndex::debug_leaf_centroids() const {
    std::vector<float> out;
    if (manifest_.depth == 1) {
        for (const auto& rc : root_children_)
            for (uint16_t d = 0; d < manifest_.dim; ++d)
                out.push_back(static_cast<float>(rc.centroid[d]));
        return out;
    }
    if (manifest_.depth != 2) return out;
    out.resize(static_cast<size_t>(manifest_.n_leaves) * manifest_.dim, 0.f);
    for (uint32_t c = 0; c < root_children_.size(); ++c) {
        const auto& rc = root_children_[c];
        if (rc.is_leaf || rc.page == kInvalidPage) continue;
        const auto* nh = reinterpret_cast<const TreeNodeHeader*>(node_ptr_(rc.page));
        for (uint32_t j = 0; j < nh->n_children; ++j) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(nh) + sizeof(TreeNodeHeader) +
                static_cast<size_t>(j) * child_entry_size(manifest_.dim, manifest_.summary_size);
            const auto leaf_id = reinterpret_cast<const ChildEntry*>(p)->child_page;
            if (leaf_id >= manifest_.n_leaves)
                throw Error(ErrorCode::CorruptIndex,
                            "IVFTreeIndex: L2 child leaf id out of range");
            std::vector<float> c1;
            copy_child_centroid(nh, j, manifest_.dim, manifest_.summary_size, c1);
            std::copy(c1.begin(), c1.end(),
                      out.begin() + static_cast<size_t>(leaf_id) * manifest_.dim);
        }
    }
    return out;
}

std::vector<uint32_t> IVFTreeIndex::debug_leaf_parent() const {
    std::vector<uint32_t> out;
    if (manifest_.depth != 1 && manifest_.depth != 2) return out;
    out.assign(manifest_.n_leaves, UINT32_MAX);
    for (uint32_t c = 0; c < root_children_.size(); ++c) {
        const auto& rc = root_children_[c];
        if (manifest_.depth == 1) {
            if (rc.is_leaf && rc.page != kInvalidPage && c < out.size()) out[c] = c;
            continue;
        }
        if (rc.is_leaf || rc.page == kInvalidPage) continue;
        const auto* nh = reinterpret_cast<const TreeNodeHeader*>(node_ptr_(rc.page));
        const uint8_t* p = reinterpret_cast<const uint8_t*>(nh) + sizeof(TreeNodeHeader);
        for (uint32_t j = 0; j < nh->n_children; ++j) {
            const auto leaf_id = reinterpret_cast<const ChildEntry*>(p)->child_page;
            if (leaf_id >= out.size())
                throw Error(ErrorCode::CorruptIndex,
                            "IVFTreeIndex: L2 child leaf id out of range");
            out[leaf_id] = c;
            p += child_entry_size(manifest_.dim, manifest_.summary_size);
        }
    }
    return out;
}

// ===========================================================================
// Plane tail (build only): see ivf_tree_plane.cpp
// ===========================================================================

}  // namespace sextant::tree
