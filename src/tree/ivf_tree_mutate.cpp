#include "tree/ivf_tree_mutate.hpp"

#include "tree/filter_column_write.hpp"  // filter summary write / merge
#include "tree/filter_column_read.hpp"   // filter column read path
#include "tree/filter_scan.hpp"          // LeafFilterLayout
#include "tree/tree_manifest.hpp"        // manifest_to_toml (n_vectors rewrite)
#include "util/fp16.hpp"
#include "simd/simd_kernels.hpp"
#include "sextant/error.hpp"
#include "sextant/logging.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace sextant::tree {

namespace {
inline const uint8_t* u8(const std::byte* p) {
    return reinterpret_cast<const uint8_t*>(p);
}
}  // namespace

// ===========================================================================
// Dynamic insert/delete/vacuum (single-writer, multi-reader), restored
// from the pre-v3 mutation TU (9ae3092) on top of the io access layer.
//
// Design:
// - Insert: route → leaf_id → grow extent + append code/row_id via the
//   family's append_encode (frozen per-leaf quantizer state — gate 0b:
//   never refit on stored rows) → eager summary widen → leaf table →
//   commit superblock → reload resident routing state.
// - Delete: scan row_ids → compact survivors (coder->compact) → mark
//   summary_dirty → commit.
// - Split: leaf count > 2×leaf_capacity → family plan_split +
//   encode_group into two extents + parent child-entry update.
//
// All reads/writes go through the writable PageFile (file_). Search
// state (resident nodes, leaf header pages, caches) is rebuilt by
// reload_after_commit_() at every commit — a search on the same handle
// must not run concurrently with a mutation.
// ===========================================================================

void IVFTreeIndex::require_writable_() const {
    if (!file_.is_open()) {
        throw Error(ErrorCode::InvalidParam,
                    "mutation requires a writable open "
                    "(sextant_open_index_rw / open(..., writable=true)); "
                    "this handle is read-only");
    }
}

void IVFTreeIndex::ensure_plane_writer_() {
    if (plane_writer_) return;
    if (!plane_) return;
    plane_writer_ = std::make_unique<PlaneWriter>();
    // adopt() supports the b1g encoding only — the default run mode.
    // Non-b1g planes refuse mutation with a clear error.
    plane_writer_->adopt(*plane_);
}

void IVFTreeIndex::ensure_blob_plane_() {
    if (blob_plane_ || superblock_.plane_pages() == 0) return;
    io::Buf buf = debug_plane_extent();  // pooled read; copied out below
    blob_plane_bytes_.assign(
        reinterpret_cast<const uint8_t*>(buf.data()),
        reinterpret_cast<const uint8_t*>(buf.data()) + buf.size());
    blob_plane_ = PlaneIndex::parse(blob_plane_bytes_.data(),
                                    blob_plane_bytes_.size());
    if (blob_plane_) blob_plane_->bind(leaf_counts_);
}

namespace {
/// Bytes of leaf `count`'s plane rows (blocks + pv alphas).
inline uint64_t plane_region_bytes(const PlaneMeta& m, uint32_t count);
}

const uint8_t* IVFTreeIndex::plane_rows_src_(
    uint32_t leaf_id, const std::vector<uint8_t>& leaf_buf,
    uint64_t* bytes_out) {
    *bytes_out = 0;
    if (!plane_) return nullptr;
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(
        leaf_buf.data());
    if (lh->plane_offset != 0) {
        *bytes_out = plane_region_bytes(
            plane_->meta(), static_cast<uint32_t>(lh->count));
        return leaf_buf.data() + lh->plane_offset;
    }
    // v1 (blob) layout: the leaf's plane rows live in the blob extent —
    // carry them out VERBATIM. Zero-filling the region here (the old
    // behavior) erased every original row's sign codes: all pre-existing
    // rows scored a constant (all-zero nibbles), so the stage-1 leaf-max
    // ranking collapsed to "most extreme appended lanes" (measured as
    // strict recall 0.886 → 0.44 at f=0.1 on culturax T2).
    ensure_blob_plane_();
    if (!blob_plane_ || leaf_id >= leaf_counts_.size()) return nullptr;
    *bytes_out = plane_region_bytes(plane_->meta(), leaf_counts_[leaf_id]);
    return blob_plane_->debug_block_ptr(leaf_id);
}

namespace {
/// Bytes of leaf `count`'s plane rows (blocks + pv alphas).
inline uint64_t plane_region_bytes(const PlaneMeta& m, uint32_t count) {
    const uint64_t bbp = (m.encoding == PlaneEncoding::B1G)
        ? static_cast<uint64_t>(m.rank) / 4 * 16
        : static_cast<uint64_t>(m.rank) * 16;
    return ((static_cast<uint64_t>(count) + 31) / 32) * bbp +
           ((m.encoding == PlaneEncoding::U4LM_PV)
                ? static_cast<uint64_t>(count) * 2 : 0);
}
inline uint64_t align64(uint64_t v) { return (v + 63) & ~uint64_t(63); }

inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline void store_u64(uint8_t* p, uint64_t v) {
    std::memcpy(p, &v, 8);
}

/// Verbatim b1g plane-row carry: copy row `src_slot` of `src` (FastScan
/// lane-interleaved nibble blocks) to row `dst_slot` of `dst` (zeroed
/// region; other lanes untouched). Preserves the stored sign codes
/// bit-exactly — re-encoding from decoded leaf vectors instead would
/// bake reconstruction noise into the stage-1 leaf-max statistic
/// (measured stage-1 coverage collapse; see
/// docs/mutation-gates-results.md).
inline void carry_plane_row(const PlaneMeta& m, uint32_t block_bytes,
                            const uint8_t* src, uint32_t src_slot,
                            uint8_t* dst, uint32_t dst_slot) {
    const uint32_t G = m.rank / 4;
    const uint32_t sb = src_slot / 32, sl = src_slot % 32;
    const uint32_t db = dst_slot / 32, dl = dst_slot % 32;
    const uint8_t sni = static_cast<uint8_t>(sl % 16);
    const uint8_t dni = static_cast<uint8_t>(dl % 16);
    const bool shi = sl >= 16, dhi = dl >= 16;
    for (uint32_t g = 0; g < G; ++g) {
        const uint8_t b =
            src[static_cast<uint64_t>(sb) * block_bytes + g * 16 + sni];
        const uint8_t nib = shi ? static_cast<uint8_t>(b >> 4)
                                : static_cast<uint8_t>(b & 0x0Fu);
        uint8_t* d =
            dst + static_cast<uint64_t>(db) * block_bytes + g * 16 + dni;
        *d = dhi
            ? static_cast<uint8_t>((*d & 0x0Fu) | (nib << 4))
            : static_cast<uint8_t>((*d & 0xF0u) | nib);
    }
}

/// Carry a whole survivor list (survivors[s] -> slot s).
inline void carry_plane_rows(const PlaneMeta& m, uint32_t block_bytes,
                             const uint8_t* src, uint8_t* dst,
                             const std::vector<uint32_t>& survivors) {
    for (uint32_t i = 0; i < survivors.size(); ++i)
        carry_plane_row(m, block_bytes, src, survivors[i], dst, i);
}
}  // namespace

// --- Route a vector to its nearest leaf_id ---
// Reads internal nodes from the resident routing block (node_ptr_):
// routing happens before any split in the batch, and commit-time reload
// keeps the block current between batches.

uint32_t IVFTreeIndex::route_to_leaf_id_depth2_pca_(
    const float* /*query*/, const float* query_pca) const {
    // Find nearest root child (PCA space).
    uint32_t best_root = 0;
    float best_d = std::numeric_limits<float>::max();
    const uint32_t k_root = root_header_->n_children;
    const uint32_t pd = pca_dims_;
    for (uint32_t c = 0; c < k_root; ++c) {
        const float* rcc = &pca_root_centroids_[static_cast<size_t>(c) * pd];
        float d = 0.0f;
        for (uint32_t kk = 0; kk < pd; ++kk) {
            const float diff = query_pca[kk] - rcc[kk];
            d += diff * diff;
        }
        if (d < best_d) { best_d = d; best_root = c; }
    }
    // Descend into the root child's L2 node, find nearest leaf (PCA space).
    const auto& rc = root_children_[best_root];
    if (rc.is_leaf) {
        // Single-leaf degenerate tree: the leaf_id is the raw child_page
        // entry in the resident root node (root_children_ holds the
        // resolved physical page).
        const uint32_t cesize = child_entry_size(manifest_.dim,
                                                 manifest_.summary_size);
        const auto* ce = reinterpret_cast<const ChildEntry*>(
            reinterpret_cast<const uint8_t*>(root_header_) +
            sizeof(TreeNodeHeader) + static_cast<size_t>(best_root) * cesize);
        return static_cast<uint32_t>(ce->child_page);
    }

    const uint8_t* node_ptr = node_ptr_(rc.page);
    const auto* nh = reinterpret_cast<const TreeNodeHeader*>(node_ptr);
    const uint32_t cesize = child_entry_size(manifest_.dim, manifest_.summary_size);

    uint32_t best_leaf = 0;
    float best_ld = std::numeric_limits<float>::max();
    const uint64_t base = pca_leaf_base_[best_root];
    const uint8_t* p = node_ptr + sizeof(TreeNodeHeader);
    for (uint32_t j = 0; j < nh->n_children; ++j) {
        const auto* ce = reinterpret_cast<const ChildEntry*>(p);
        if (!ce->is_leaf || ce->child_page == kInvalidPage) { p += cesize; continue; }
        const uint32_t gid = static_cast<uint32_t>(base) + j;
        const float* lc = &pca_leaf_centroids_[static_cast<size_t>(gid) * pd];
        float d = 0.0f;
        for (uint32_t kk = 0; kk < pd; ++kk) {
            const float diff = query_pca[kk] - lc[kk];
            d += diff * diff;
        }
        if (d < best_ld) { best_ld = d; best_leaf = static_cast<uint32_t>(ce->child_page); }
        p += cesize;
    }
    return best_leaf;
}

uint32_t IVFTreeIndex::route_to_leaf_id_(const float* query) const {
    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    const MetricKind metric = coder_->metric();

    // PCA projection if applicable.
    std::vector<float> query_pca;
    const float* pca_q = nullptr;
    if (pca_dims_ > 0) {
        query_pca.resize(pca_dims_);
        for (uint32_t k = 0; k < pca_dims_; ++k)
            query_pca[k] = simd::dot_f32(&pca_proj_[static_cast<size_t>(k) * dim],
                                          query, dim)
                          - pca_mean_proj_[k];
        pca_q = query_pca.data();

        // Depth=2 PCA uses the specialized path.
        if (manifest_.depth == 2)
            return route_to_leaf_id_depth2_pca_(query, pca_q);
    }

    // Generic FP16 routing (depth=1 or depth≥3 without PCA leaf centroids).
    std::vector<float16_t> query_fp16(dim);
    cast_fp32_to_fp16(query, query_fp16.data(), dim);

    // Find nearest root child.
    const uint32_t k_root = root_header_->n_children;
    uint32_t best_root = 0;
    float best_rd = std::numeric_limits<float>::max();
    for (uint32_t c = 0; c < k_root; ++c) {
        float d;
        if (pca_dims_ > 0) {
            const float* rcc =
                &pca_root_centroids_[static_cast<size_t>(c) * pca_dims_];
            d = 0.0f;
            for (uint32_t kk = 0; kk < pca_dims_; ++kk) {
                const float diff = pca_q[kk] - rcc[kk];
                d += diff * diff;
            }
        } else {
            d = simd::dist_f16(metric, query_fp16.data(),
                               root_children_[c].centroid, dim);
        }
        if (d < best_rd) { best_rd = d; best_root = c; }
    }

    const auto& rc = root_children_[best_root];
    if (rc.is_leaf) {
        // For depth=1, root children are leaves. The leaf_id is the
        // child_page field in the root node's child entry (a leaf-table
        // index, not the resolved page in root_children_). The root is
        // resident; read the raw leaf_id from it.
        const uint32_t cesize = child_entry_size(dim, summary_size);
        const auto* ce = reinterpret_cast<const ChildEntry*>(
            reinterpret_cast<const uint8_t*>(root_header_) +
            sizeof(TreeNodeHeader) + static_cast<size_t>(best_root) * cesize);
        return static_cast<uint32_t>(ce->child_page);
    }

    // Descend through internal levels (depth≥2 FP16 or depth≥3).
    PageId cur_page = rc.page;
    const uint32_t cesize = child_entry_size(dim, summary_size);

    for (uint16_t level = 1; level < manifest_.depth; ++level) {
        const uint8_t* node_ptr = node_ptr_(cur_page);
        const auto* nh = reinterpret_cast<const TreeNodeHeader*>(node_ptr);
        const uint8_t* p = node_ptr + sizeof(TreeNodeHeader);
        uint32_t best_j = 0;
        float best_d = std::numeric_limits<float>::max();
        for (uint32_t j = 0; j < nh->n_children; ++j) {
            const auto* ce = reinterpret_cast<const ChildEntry*>(p);
            if (ce->child_page == kInvalidPage) { p += cesize; continue; }
            const float16_t* cent = reinterpret_cast<const float16_t*>(
                p + sizeof(ChildEntry));
            const float d = simd::dist_f16(metric, query_fp16.data(), cent, dim);
            if (d < best_d) { best_d = d; best_j = j; }
            p += cesize;
        }
        const auto* best_ce = reinterpret_cast<const ChildEntry*>(
            node_ptr + sizeof(TreeNodeHeader) +
            static_cast<size_t>(best_j) * cesize);
        if (best_ce->is_leaf) return static_cast<uint32_t>(best_ce->child_page);
        cur_page = best_ce->child_page;
    }
    // Should not reach here (depth exhausted without hitting a leaf).
    throw Error(ErrorCode::CorruptIndex,
                "route_to_leaf_id_: tree descent did not reach a leaf");
}

// --- Leaf read/write helpers ---

std::vector<uint8_t> IVFTreeIndex::read_leaf_(uint32_t leaf_id) const {
    if (leaf_id >= leaf_table_.size())
        throw Error(ErrorCode::CorruptIndex,
                    "read_leaf_: leaf_id " + std::to_string(leaf_id) +
                    " out of range (table size " +
                    std::to_string(leaf_table_.size()) + ")");
    const auto& e = leaf_table_[leaf_id];
    std::vector<uint8_t> buf(static_cast<size_t>(e.pages) * kPageSize);
    file_.read_pages(e.page, e.pages, buf.data());
    return buf;
}

void IVFTreeIndex::write_leaf_(uint32_t leaf_id, std::vector<uint8_t>& buf,
                                uint32_t new_pages, PageAllocator& alloc) {
    const auto& old_entry = leaf_table_[leaf_id];
    const uint32_t old_pages = old_entry.pages;

    if (new_pages <= old_pages) {
        // In-place write (shrink or same size).
        file_.write_pages(old_entry.page, new_pages, buf.data());
        leaf_table_[leaf_id].pages = new_pages;
        // If we shrank, free the tail pages.
        if (new_pages < old_pages) {
            alloc.free_extent(file_, old_entry.page + new_pages,
                              old_pages - new_pages);
        }
    } else {
        // Need to grow: allocate a new extent, write, free old, update table.
        const PageId new_page = alloc.alloc_extent(file_, new_pages);
        file_.write_pages(new_page, new_pages, buf.data());
        alloc.free_extent(file_, old_entry.page, old_pages);
        leaf_table_[leaf_id].page = new_page;
        leaf_table_[leaf_id].pages = new_pages;
    }
}

// --- Reload search-visible state after an on-disk commit ---

void IVFTreeIndex::reload_after_commit_(bool structure_changed) {
    // Cached leaf extents are wholesale stale after any mutation commit —
    // pages may have been rewritten or relocated.
    if (leaf_cache_) leaf_cache_->invalidate_all();
    if (leaf_cache_) leaf_cache_->set_expected_entries(
        static_cast<size_t>(superblock_.n_leaves()));

    // Reload the superblock (commit_seq, pointers may have changed).
    superblock_.load(file_);

    // Reload the leaf table from disk (page locations may have changed).
    if (superblock_.leaf_table_page() != kInvalidPage &&
        superblock_.leaf_table_pages() > 0) {
        const auto ltp = superblock_.leaf_table_page();
        const auto ltpg = superblock_.leaf_table_pages();
        std::vector<uint8_t> blob(static_cast<size_t>(ltpg) * kPageSize);
        file_.read_pages(ltp, ltpg, blob.data());
        uint64_t n_entries = 0;
        std::memcpy(&n_entries, blob.data(), 8);
        leaf_table_.resize(n_entries);
        std::memcpy(leaf_table_.data(), blob.data() + 8,
                    n_entries * sizeof(LeafTableEntry));
    }

    // Rebuild the resident internal-node block (splits relocate nodes and
    // the leaf table grows).
    if (nodes_buf_.data()) {
        nodes_buf_.unpin();
        nodes_buf_ = io::Buf{};
    }
    node_base_.clear();
    resident_bytes_ = 0;
    load_resident_nodes_();
    io_->pool().quiesce();

    // Re-parse the root node (pointers are into the new resident block).
    load_root_();

    // Rebuild PCA leaf centroids ONLY when the tree structure changed (a
    // split added leaves the build-time PCA blob doesn't know): re-derived
    // centroids (projection of the inline FP16 leaf centroids) carry FP16
    // rounding noise vs the blob's build-time f32 values, which measurably
    // degrades same-handle routing (0.72 vs 1.00 recall on culturax T2).
    // For pure append/delete commits the blob array stays valid.
    if (structure_changed && pca_dims_ > 0 && manifest_.depth == 2) {
        // pca_leaf_base_: per root child, starting global leaf id.
        pca_leaf_base_.assign(root_children_.size(), UINT64_MAX);
        uint32_t global_id = 0;
        for (uint32_t c = 0; c < root_children_.size(); ++c) {
            const auto& rc = root_children_[c];
            if (rc.is_leaf || rc.page == kInvalidPage) continue;
            const auto* nh =
                reinterpret_cast<const TreeNodeHeader*>(node_ptr_(rc.page));
            pca_leaf_base_[c] = global_id;
            global_id += static_cast<uint32_t>(nh->n_children);
        }
        rebuild_pca_leaf_centroids_();
    }

    // Leaf header pages (counts + plane offsets) feed plane routing and
    // stats; rebuild when they were loaded.
    if (!leaf_counts_.empty() || !leaf_plane_offset_.empty()) {
        hdr_mu_.lock();
        leaf_counts_.clear();
        leaf_plane_offset_.clear();
        hdr_mu_.unlock();
        load_leaf_headers_();
        if (plane_) plane_->bind(leaf_counts_);
    }
}

void IVFTreeIndex::rebuild_pca_leaf_centroids_() {
    pca_leaf_centroids_.clear();
    if (pca_dims_ == 0 || manifest_.depth != 2) return;

    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    const uint32_t cesize = child_entry_size(dim, summary_size);

    std::vector<float> centroid_fp32(dim);
    std::vector<float> centroid_pca(pca_dims_);

    for (uint32_t c = 0; c < root_children_.size(); ++c) {
        const auto& rc = root_children_[c];
        if (rc.is_leaf || rc.page == kInvalidPage) continue;
        const uint8_t* node_ptr = node_ptr_(rc.page);
        const auto* nh = reinterpret_cast<const TreeNodeHeader*>(node_ptr);
        const uint8_t* p = node_ptr + sizeof(TreeNodeHeader);
        for (uint32_t j = 0; j < nh->n_children; ++j) {
            const auto* ce = reinterpret_cast<const ChildEntry*>(p);
            if (!ce->is_leaf) { p += cesize; continue; }
            // Rows append in leaf order; the global id is implicit.
            // Read the inline FP16 centroid → FP32.
            const float16_t* cent_fp16 = reinterpret_cast<const float16_t*>(
                p + sizeof(ChildEntry));
            for (uint16_t d = 0; d < dim; ++d)
                centroid_fp32[d] = static_cast<float>(cent_fp16[d]);
            // Project: proj[k] = dot(rotation[k], centroid) - mean_proj[k].
            for (uint32_t k = 0; k < pca_dims_; ++k)
                centroid_pca[k] =
                    simd::dot_f32(&pca_proj_[static_cast<size_t>(k) * dim],
                                  centroid_fp32.data(), dim)
                    - pca_mean_proj_[k];
            pca_leaf_centroids_.insert(pca_leaf_centroids_.end(),
                                       centroid_pca.begin(),
                                       centroid_pca.end());
            p += cesize;
        }
    }
}

// ===========================================================================
// migrate_plane_v2_: one-time v1(blob) -> v2(per-leaf) routing-plane
// migration at the first commit that follows a leaf-rewriting mutation.
//
// The v1 blob's leaf-major block offsets are FROZEN at build time, while
// the stage-1 sweep binds them against the CURRENT leaf counts: after any
// count-changing commit (insert append / delete compaction) every leaf
// after the first mutated one reads its NEIGHBOR's rows, and the leaf-max
// proposal ranking collapses to cross-contaminated noise (measured:
// strict recall@10 0.886 -> 0.44 at f=0.1 on culturax T2; vacuum-only
// commits, which change no counts, are recall-neutral). Per-leaf extents
// address their own rows, so once leaves carry plane rows the sweep must
// run in the v2 layout.
//
// Every leaf that lacks in-extent plane rows gets its blob region
// appended VERBATIM (same code carry as the mutation paths), then the
// plane header's v2-layout flag flips. Unmutated trees never run this —
// static search stays bit-identical. The blob extent itself is left in
// place (dead space; reclaim deferred).
// ===========================================================================
void IVFTreeIndex::migrate_plane_v2_(PageAllocator& alloc) {
    if (!plane_ || plane_->v2_layout()) return;
    if (leaf_table_.empty()) return;

    // 1. Append each still-blob-only leaf's plane region to its extent.
    uint32_t migrated = 0, bad_magic = 0, with_rows = 0;
    for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
        const auto& e = leaf_table_[lid];
        if (e.page == kInvalidPage) continue;
        // Cheap per-leaf header read decides (the in-memory cache can be
        // stale within this commit).
        std::vector<uint8_t> hdr(kPageSize, 0);
        file_.read_pages(e.page, 1, hdr.data());
        const auto* lh0 = reinterpret_cast<const TreeLeafHeader*>(
            hdr.data());
        if (lh0->magic != kTreeLeafMagic) { ++bad_magic; continue; }
        if (lh0->plane_offset != 0) { ++with_rows; continue; }

        std::vector<uint8_t> buf = read_leaf_(lid);
        auto* lh = reinterpret_cast<TreeLeafHeader*>(buf.data());
        uint64_t src_bytes = 0;
        const uint8_t* src = plane_rows_src_(lid, buf, &src_bytes);
        if (src == nullptr || src_bytes == 0) continue;
        const uint64_t plane_off =
            align64(static_cast<uint64_t>(lh->extent_pages) * kPageSize);
        const uint32_t new_pages = static_cast<uint32_t>(
            (plane_off + align64(src_bytes) + kPageSize - 1) / kPageSize);
        buf.resize(static_cast<size_t>(new_pages) * kPageSize, 0);
        std::memcpy(buf.data() + plane_off, src, src_bytes);
        // re-derive: resize() may reallocate (lh aliases buf.data()).
        lh = reinterpret_cast<TreeLeafHeader*>(buf.data());
        lh->plane_offset = static_cast<uint32_t>(plane_off);
        lh->extent_pages = new_pages;
        lh->header_crc = header_crc(lh, offsetof(TreeLeafHeader,
                                                 header_crc));
        write_leaf_(lid, buf, new_pages, alloc);
        ++migrated;
    }
    spdlog::info("[sextant] plane: migrate: migrated={} with_rows={} "
                 "bad_magic={}", migrated, with_rows, bad_magic);

    // 2. Flip the plane header's v2-layout flag once leaves carry rows
    //    (PlaneHeaderDisk: magic u32, version u32, encoding u8, flags u8
    //    at offset 9: bit0 alpha, bit1 v2 layout).
    if (superblock_.plane_pages() == 0) return;
    const uint32_t hdr_pages =
        static_cast<uint32_t>((plane_->header_bytes() + kPageSize - 1) /
                              kPageSize);
    std::vector<uint8_t> hdr(static_cast<size_t>(hdr_pages) * kPageSize, 0);
    file_.read_pages(superblock_.plane_page(), hdr_pages, hdr.data());
    if ((hdr[9] & 0x02) == 0) {
        hdr[9] |= 0x02;
        // v2 parse validates blocks_bytes == 0 && n_blocks == 0
        // (blocks now live in the leaf extents) — patch the header
        // fields, not just the flag.
        const uint64_t cb_off = load_u64(hdr.data() + 48);
        const uint64_t cb_bytes = load_u64(hdr.data() + 56);
        store_u64(hdr.data() + 72, 0);   // alpha_bytes
        store_u64(hdr.data() + 80, cb_off + cb_bytes);  // blocks_off
        store_u64(hdr.data() + 88, 0);   // blocks_bytes
        store_u64(hdr.data() + 96, 0);   // n_blocks
        file_.write_pages(superblock_.plane_page(), hdr_pages, hdr.data());
        spdlog::info("[sextant] plane: header flipped to v2 (per-leaf) "
                     "layout");
        // Refresh the in-memory plane so the SAME writable handle sweeps
        // in the v2 layout (measure-without-reopen paths would otherwise
        // keep the stale blob addressing for the handle's lifetime).
        if (auto np = PlaneIndex::parse(hdr.data(), hdr.size())) {
            np->bind(leaf_counts_);
            plane_ = std::move(np);
        }
    }
}

void IVFTreeIndex::commit_mutable_(PageAllocator& alloc,
                                   bool structure_changed) {
    if (plane_) migrate_plane_v2_(alloc);
    // Rewrite the leaf table blob.
    const PageId old_lt_page = superblock_.leaf_table_page();
    const uint32_t old_lt_pages = superblock_.leaf_table_pages();
    const uint64_t n_entries = leaf_table_.size();
    const uint64_t blob_bytes = 8 + n_entries * sizeof(LeafTableEntry);
    const uint32_t lt_npg = static_cast<uint32_t>(
        (blob_bytes + kPageSize - 1) / kPageSize);
    const PageId lt_page = alloc.alloc_extent(file_, lt_npg);
    {
        std::vector<uint8_t> b(static_cast<size_t>(lt_npg) * kPageSize, 0);
        std::memcpy(b.data(), &n_entries, 8);
        for (uint64_t i = 0; i < n_entries; ++i) {
            LeafTableEntry e{leaf_table_[i].page, leaf_table_[i].pages};
            std::memcpy(b.data() + 8 + i * sizeof(LeafTableEntry),
                        &e, sizeof(e));
        }
        file_.write_pages(lt_page, lt_npg, b.data());
    }
    if (old_lt_page != kInvalidPage)
        alloc.free_extent(file_, old_lt_page, old_lt_pages);

    // Rewrite the manifest blob when the logical row count changed
    // (insert_batch / delete_batch update manifest_.n_vectors in memory;
    // the on-disk TOML must follow so a reopen sees the new count).
    // Must run BEFORE alloc.flush_bitmap — a post-flush allocation would
    // never reach the on-disk bitmap and a later commit would hand the
    // same pages out twice (silent leaf-table corruption).
    if (manifest_.n_vectors != n_vectors_disk_) {
        std::string cfg_toml = manifest_to_toml(manifest_);
        const uint32_t cfg_npg = static_cast<uint32_t>(
            (cfg_toml.size() + kPageSize - 1) / kPageSize);
        const PageId cfg_page = alloc.alloc_extent(file_, cfg_npg);
        {
            std::vector<uint8_t> b(static_cast<size_t>(cfg_npg) * kPageSize, 0);
            std::memcpy(b.data(), cfg_toml.data(), cfg_toml.size());
            file_.write_pages(cfg_page, cfg_npg, b.data());
        }
        const PageId old_cfg = superblock_.config_page();
        const uint32_t old_cfg_pg = superblock_.config_pages();
        if (old_cfg != kInvalidPage)
            alloc.free_extent(file_, old_cfg, old_cfg_pg);
        superblock_.set_config(cfg_page, cfg_npg);
        n_vectors_disk_ = manifest_.n_vectors;
    }

    // Rewrite the cardinality blob when insert_batch updated the table.
    // Same ordering discipline as the manifest rewrite: allocate + write
    // BEFORE alloc.flush_bitmap.
    if (card_dirty_ && !card_table_.empty()) {
        auto blob = card_table_.serialize();
        const uint32_t c_npg = static_cast<uint32_t>(
            (blob.size() + kPageSize - 1) / kPageSize);
        const PageId c_page = alloc.alloc_extent(file_, c_npg);
        {
            std::vector<uint8_t> b(static_cast<size_t>(c_npg) * kPageSize, 0);
            std::memcpy(b.data(), blob.data(), blob.size());
            file_.write_pages(c_page, c_npg, b.data());
        }
        const PageId old_c = superblock_.cardinality_page();
        const uint32_t old_c_pg = superblock_.cardinality_pages();
        if (old_c != kInvalidPage)
            alloc.free_extent(file_, old_c, old_c_pg);
        superblock_.set_cardinality(c_page, c_npg);
        card_dirty_ = false;
    }

    alloc.flush_bitmap(file_);
    superblock_.set_leaf_table(lt_page, lt_npg);
    superblock_.set_n_pages(file_.num_pages());
    superblock_.set_free_list(alloc.free_list_head(), alloc.n_free_pages());
    superblock_.set_n_leaves(leaf_table_.size());
    superblock_.commit(file_);
    file_.sync();
    alloc.clear_free_list();
    reload_after_commit_(structure_changed);
}

namespace {
// Canonical filter-region base for a leaf: the header offset when set
// (mutation commits round the region up to 4 so the packed u32 arrays in
// the layout stay aligned), else the geometry offset (build leaves).
inline uint64_t filter_base_of(const TreeLeafHeader* lh,
                               const LeafGeometry& geo) {
    return (lh->filter_columns_offset != 0) ? lh->filter_columns_offset
                                            : geo.filter_offset;
}

// Per-leaf payload blobs in memory ([count offsets][count lengths][data]).
struct LeafPayloads {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> lengths;
    std::vector<uint8_t>  data;
};

/// Read a leaf's payload extent into memory. Produces `count` empty blobs when
/// `count == 0` or the leaf has no payload extent.
LeafPayloads read_leaf_payloads(const PageFile& file,
                                const TreeLeafHeader* lh,
                                uint32_t count) {
    LeafPayloads out;
    out.offsets.assign(count, 0);
    out.lengths.assign(count, 0);
    if (count == 0 || lh->payload_extent_page == kInvalidPage ||
        lh->payload_extent_pages == 0) {
        return out;
    }
    const size_t nbytes =
        static_cast<size_t>(lh->payload_extent_pages) * kPageSize;
    std::vector<uint8_t> pbuf(nbytes);
    file.read_pages(lh->payload_extent_page, lh->payload_extent_pages,
                    pbuf.data());
    const uint64_t hdr_bytes = static_cast<uint64_t>(count) * 8;
    if (hdr_bytes > pbuf.size()) {
        throw Error(ErrorCode::CorruptIndex,
                    "read_leaf_payloads: payload extent smaller than header");
    }
    const uint32_t* offs = reinterpret_cast<const uint32_t*>(pbuf.data());
    const uint32_t* lens = offs + count;
    const uint8_t* pdata = reinterpret_cast<const uint8_t*>(lens + count);
    const uint64_t avail = pbuf.size() - hdr_bytes;

    uint64_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (static_cast<uint64_t>(offs[i]) + lens[i] > avail) {
            throw Error(ErrorCode::CorruptIndex,
                        "read_leaf_payloads: slot " + std::to_string(i) +
                        " out of bounds");
        }
        total += lens[i];
    }
    out.data.reserve(static_cast<size_t>(total));
    for (uint32_t i = 0; i < count; ++i) {
        out.offsets[i] = static_cast<uint32_t>(out.data.size());
        out.lengths[i] = lens[i];
        if (lens[i] > 0) {
            out.data.insert(out.data.end(),
                            pdata + offs[i], pdata + offs[i] + lens[i]);
        }
    }
    return out;
}

/// Write a payload extent matching build_streaming_pca Phase E layout.
/// Reuses `old_page` in place (shrinking tail pages) when it fits, or
/// allocates a new extent and frees `old_page`. Frees `old_page` and returns
/// {kInvalidPage, 0} when `lp` is empty (count == 0).
std::pair<PageId, uint32_t> write_leaf_payloads(PageFile& file,
                                                PageAllocator& alloc,
                                                PageId old_page,
                                                uint32_t old_pages,
                                                const LeafPayloads& lp) {
    const uint32_t count = static_cast<uint32_t>(lp.lengths.size());
    if (count == 0) {
        if (old_page != kInvalidPage && old_pages > 0) {
            alloc.free_extent(file, old_page, old_pages);
        }
        return {kInvalidPage, 0};
    }
    uint64_t total_data = 0;
    for (uint32_t i = 0; i < count; ++i) total_data += lp.lengths[i];
    if (total_data > std::numeric_limits<uint32_t>::max()) {
        throw Error(ErrorCode::InvalidParam,
                    "write_leaf_payloads: leaf payload data exceeds 4 GiB");
    }
    const uint64_t payload_bytes =
        static_cast<uint64_t>(count) * 8 + total_data;
    const uint32_t new_npg = static_cast<uint32_t>(
        (payload_bytes + kPageSize - 1) / kPageSize);
    std::vector<uint8_t> pbuf(static_cast<size_t>(new_npg) * kPageSize, 0);
    uint32_t* offs = reinterpret_cast<uint32_t*>(pbuf.data());
    uint32_t* lens = offs + count;
    uint8_t* pdata = reinterpret_cast<uint8_t*>(lens + count);
    uint32_t acc = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t plen = lp.lengths[i];
        offs[i] = acc;
        lens[i] = plen;
        if (plen > 0) {
            std::memcpy(pdata + acc, lp.data.data() + lp.offsets[i], plen);
            acc += plen;
        }
    }
    if (old_page != kInvalidPage && old_pages > 0 && new_npg <= old_pages) {
        file.write_pages(old_page, new_npg, pbuf.data());
        if (new_npg < old_pages) {
            alloc.free_extent(file, old_page + new_npg, old_pages - new_npg);
        }
        return {old_page, new_npg};
    }
    const PageId new_page = alloc.alloc_extent(file, new_npg);
    file.write_pages(new_page, new_npg, pbuf.data());
    if (old_page != kInvalidPage && old_pages > 0) {
        alloc.free_extent(file, old_page, old_pages);
    }
    return {new_page, new_npg};
}

/// Select a subset of payload slots (used by split_leaf_ and delete_batch).
LeafPayloads select_leaf_payloads(const LeafPayloads& src,
                                  const std::vector<uint32_t>& slots) {
    LeafPayloads out;
    out.offsets.reserve(slots.size());
    out.lengths.reserve(slots.size());
    uint64_t total = 0;
    for (uint32_t s : slots) total += src.lengths[s];
    out.data.reserve(static_cast<size_t>(total));
    for (uint32_t s : slots) {
        const uint32_t plen = src.lengths[s];
        out.offsets.push_back(static_cast<uint32_t>(out.data.size()));
        out.lengths.push_back(plen);
        if (plen > 0) {
            const uint8_t* p = src.data.data() + src.offsets[s];
            out.data.insert(out.data.end(), p, p + plen);
        }
    }
    return out;
}
}  // namespace

// ===========================================================================
// split_leaf_: k-means(K=2) split of an oversized leaf.
//
// Extracts codes / decoded vectors from the leaf, runs the family's
// plan_split (global PQ: k-means in code space; others: small f32 Lloyd
// loop), writes two new leaf extents via encode_group, updates the
// parent node's child list, grows the leaf table, frees the old extent.
//
// NOTE (gate 0b): local families' encode_group REFITS per-leaf state on
// the group's decoded vectors — this is the one sanctioned refit (the
// originals are materialized in this TU, never reconstructions fed back
// as training data... the decoded vectors ARE reconstructions; see
// docs/mutation-gates-results.md for the measured drift).
// No closure (disjoint partition). The k-means medoids become the new
// leaf centroids.
// ===========================================================================

uint32_t IVFTreeIndex::split_leaf_(uint32_t leaf_id, PageAllocator& alloc) {
    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    const uint32_t code_size = coder_->code_size();
    const bool has_ip_bias = coder_->leaf_has_ip_bias();
    const CoderFamily fam = coder_->family();

    // 1. Read the leaf.
    std::vector<uint8_t> old_buf = read_leaf_(leaf_id);
    const auto* old_lh = reinterpret_cast<const TreeLeafHeader*>(old_buf.data());
    const uint32_t count = static_cast<uint32_t>(old_lh->count);
    const LeafGeometry old_geo = coder_->geometry(old_lh);

    // 2. Family-owned decode-out: compact codes (global PQ / scalar flat
    //    copy) and/or decoded f32 vectors (scalar / local families).
    std::vector<uint8_t> codes;
    if (fam == CoderFamily::GlobalPq || fam == CoderFamily::ScalarLm) {
        codes.resize(static_cast<size_t>(count) * code_size);
        coder_->extract_codes(old_buf.data(), count, codes.data());
    }
    std::vector<float> vecs;
    if (fam != CoderFamily::GlobalPq) {
        vecs.resize(static_cast<size_t>(count) * dim);
        for (uint32_t i = 0; i < count; ++i)
            coder_->decode_one(old_buf.data(), i,
                               vecs.data() + static_cast<size_t>(i) * dim);
    }
    // Scalar + InnerProduct: per-vector IP biases follow the codes.
    std::vector<float16_t> old_biases;
    if (has_ip_bias) {
        const float16_t* src = reinterpret_cast<const float16_t*>(
            old_buf.data() + old_geo.codes_offset +
            static_cast<uint64_t>(count) * code_size);
        old_biases.assign(src, src + count);
    }

    // 3. Family-owned split plan (groups + post-split FP16 centroids).
    LeafCoder::SplitPlan plan = coder_->plan_split(
        old_buf.data(), codes.data(), vecs.data(), count, leaf_id);

    // Edge case: if one group is empty (all vectors assigned to one
    // centroid), split the assignment deterministically by index parity.
    if (plan.group0.empty() || plan.group1.empty()) {
        plan.group0.clear();
        plan.group1.clear();
        for (uint32_t i = 0; i < count; ++i) {
            if (i < count / 2) plan.group0.push_back(i);
            else plan.group1.push_back(i);
        }
    }

    // 4. Read old row_ids + filter column data + payloads (if present).
    const bool has_filter = manifest_.schema.n_filter_columns() > 0;
    const bool has_payload = manifest_.schema.has_payload;
    const PageId old_payload_page = old_lh->payload_extent_page;
    const uint32_t old_payload_pages = old_lh->payload_extent_pages;
    std::vector<ColumnData> old_filter_cols;
    LeafPayloads old_payloads;
    std::vector<RowId> old_rids(count);
    {
        const uint8_t* rb = old_buf.data() + old_geo.rowids_offset;
        for (uint32_t i = 0; i < count; ++i)
            old_rids[i] = load_rowid(rb, i);
    }
    if (has_filter) {
        read_filter_columns(old_buf.data() +
                                filter_base_of(
                                    reinterpret_cast<const TreeLeafHeader*>(
                                        old_buf.data()),
                                    old_geo),
                            count, manifest_.schema, old_filter_cols);
    }
    if (has_payload) {
        old_payloads = read_leaf_payloads(file_, old_lh, count);
    }

    // 5. Helper lambda to write a new leaf from a group of vector indices.
    auto write_leaf_from_group = [&](const std::vector<uint32_t>& group)
        -> LeafTableEntry {
        const uint32_t gc = static_cast<uint32_t>(group.size());

        uint64_t fcb = 0;
        std::vector<ColumnData> group_filter_cols;
        if (has_filter) {
            group_filter_cols = select_filter_rows(old_filter_cols,
                                                   manifest_.schema, group);
            fcb = filter_columns_bytes(gc, manifest_.schema, group_filter_cols);
        }

        TreeLeafHeader sized = *reinterpret_cast<const TreeLeafHeader*>(
            old_buf.data());
        sized.count = gc;
        const LeafGeometry sized_geo = coder_->geometry(&sized);
        const uint64_t new_fbase = align4(sized_geo.filter_offset);
        const uint64_t plane_off0 =
            plane_ ? align64(new_fbase + fcb) : 0;
        const uint64_t split_plane_bytes =
            plane_ ? plane_region_bytes(plane_->meta(), gc) : 0;
        const uint32_t npg = static_cast<uint32_t>(
            (plane_off0 + split_plane_bytes + kPageSize - 1) / kPageSize);
        std::vector<uint8_t> nb(static_cast<size_t>(npg) * kPageSize, 0);

        // Header + summary.
        std::memcpy(nb.data(), old_buf.data(),
                    sizeof(TreeLeafHeader) + summary_size);
        auto* nlh = reinterpret_cast<TreeLeafHeader*>(nb.data());
        nlh->count = gc;
        nlh->extent_pages = npg;

        // Gather the grouped inputs for the family re-encode.
        LeafCoder::GroupEncodeInput gin;
        gin.count = gc;
        gin.summary_size = summary_size;
        std::vector<float> gvecs;
        if (!vecs.empty()) {
            gvecs.resize(static_cast<size_t>(gc) * dim);
            for (uint32_t i = 0; i < gc; ++i)
                std::copy_n(vecs.data() + static_cast<size_t>(group[i]) * dim,
                            dim, gvecs.begin() + static_cast<size_t>(i) * dim);
            gin.vecs = gvecs.data();
        }
        std::vector<uint8_t> gcodes;
        if (!codes.empty()) {
            gcodes.resize(static_cast<size_t>(gc) * code_size);
            for (uint32_t i = 0; i < gc; ++i)
                std::memcpy(gcodes.data() + static_cast<size_t>(i) * code_size,
                            codes.data() +
                                static_cast<size_t>(group[i]) * code_size,
                            code_size);
            gin.src_codes = gcodes.data();
        }
        std::vector<float16_t> gbiases;
        if (!old_biases.empty()) {
            gbiases.resize(gc);
            for (uint32_t i = 0; i < gc; ++i) gbiases[i] = old_biases[group[i]];
            gin.src_biases = gbiases.data();
        }
        std::vector<RowId> grids(gc);
        for (uint32_t i = 0; i < gc; ++i) grids[i] = old_rids[group[i]];
        gin.row_ids = grids.data();

        // Family-owned re-encode: per-leaf state + codes (+ biases) +
        // row_ids. Local families refit levels / retrain the codebook here;
        // global families re-interleave; scalar_lm flat-copies.
        coder_->encode_group(gin, nb.data());

        // Filter column data (after row_ids) at the coder's geometry offset.
        // Summary: recomputed eagerly from the group's rows (the verbatim
        // parent-summary copy would be OR-monotone safe, but exact min/max
        // + blooms keep insert-triggered splits under-proposal-free).
        if (has_filter && fcb > 0) {
            nlh->filter_columns_offset = static_cast<uint32_t>(new_fbase);
            write_filter_columns(nb.data() + new_fbase, gc,
                                 manifest_.schema, group_filter_cols);
            if (summary_size > 0)
                write_filter_summary(nb.data() + leaf_filter_offset(),
                                     summary_size, manifest_.schema, gc,
                                     group_filter_cols);
        } else {
            nlh->filter_columns_offset = 0;
        }
        // Plane rows: VERBATIM CARRY from the old leaf (group[i] is the
        // member's old slot). Re-encoding from decoded vectors would feed
        // reconstruction noise into the stage-1 leaf-max statistic (see
        // delete_batch / docs/mutation-gates-results.md); the fp32
        // originals are not available in a split, but the stored sign
        // codes are and they carry exactly.
        if (plane_) {
            uint64_t old_plane_bytes = 0;
            const uint8_t* old_plane =
                plane_rows_src_(leaf_id, old_buf, &old_plane_bytes);
            const uint64_t plane_off = plane_off0;
            uint8_t* region = nb.data() + plane_off;
            if (old_plane) {
                carry_plane_rows(plane_->meta(),
                                 plane_->debug_block_bytes(), old_plane,
                                 region, group);
            }
            nlh->plane_offset = static_cast<uint32_t>(plane_off);
        }
        if (has_payload) {
            auto group_payloads = select_leaf_payloads(old_payloads, group);
            // Allocate a fresh payload extent per split child; the old
            // payload extent is freed once after both children are written.
            auto [ppage, pnpg] = write_leaf_payloads(
                file_, alloc, kInvalidPage, 0, group_payloads);
            nlh->payload_extent_page = ppage;
            nlh->payload_extent_pages = pnpg;
        } else {
            nlh->payload_extent_page = kInvalidPage;
            nlh->payload_extent_pages = 0;
        }
        nlh->header_crc = header_crc(nlh, offsetof(TreeLeafHeader, header_crc));

        const PageId page = alloc.alloc_extent(file_, npg);
        file_.write_pages(page, npg, nb.data());
        return {page, npg};
    };

    // 6. Write the two new leaves.
    auto entry0 = write_leaf_from_group(plan.group0);
    auto entry1 = write_leaf_from_group(plan.group1);

    // 7. Free the old leaf extent (and its old payload extent, if any).
    alloc.free_extent(file_, leaf_table_[leaf_id].page, leaf_table_[leaf_id].pages);
    if (old_payload_page != kInvalidPage && old_payload_pages > 0) {
        alloc.free_extent(file_, old_payload_page, old_payload_pages);
    }

    // 8. Update the leaf table: entry[leaf_id] = leaf0, new entry = leaf1.
    uint32_t new_leaf_id = static_cast<uint32_t>(leaf_table_.size());
    leaf_table_[leaf_id] = entry0;
    leaf_table_.push_back(entry1);

    // 9. Update the parent node: replace the old child entry with leaf0,
    //    add a new child entry for leaf1.
    add_child_to_parent_(leaf_id, new_leaf_id, plan.cent0_fp16,
                         plan.cent1_fp16, entry1.pages, alloc);

    spdlog::info("[sextant] split_leaf_: leaf {} (count={}) → leaf {} (count={}) "
                 "+ leaf {} (count={})",
                 leaf_id, count, leaf_id, plan.group0.size(), new_leaf_id,
                 plan.group1.size());

    return new_leaf_id;
}

// ===========================================================================
// add_child_to_parent_: update the parent node after a leaf split.
//
// depth=1: parent is the root node itself. depth=2: an L2 internal node
// under the root. depth=3: an L2 node under an L1 node. Tracks the
// grandparent so a relocated parent's pointer can be fixed up.
//
// All node reads go through the FILE (not the resident block): earlier
// splits in the same insert_batch may already have relocated nodes, and
// the resident block only refreshes at commit.
// ===========================================================================

void IVFTreeIndex::add_child_to_parent_(uint32_t leaf_id, uint32_t new_leaf_id,
                                          const std::vector<float16_t>& cent0_fp16,
                                          const std::vector<float16_t>& cent1_fp16,
                                          uint32_t new_leaf_pages,
                                          PageAllocator& alloc) {
    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    const uint32_t cesize = child_entry_size(dim, summary_size);

    PageId parent_page = kInvalidPage;
    uint32_t parent_pages = 0;
    uint32_t child_slot = UINT32_MAX;

    PageId grandparent_page = kInvalidPage;
    uint32_t grandparent_pages = 0;
    uint32_t grandparent_slot = UINT32_MAX;

    std::vector<uint8_t> node_buf_a, node_buf_b, node_buf_c;
    auto read_node = [&](PageId page, uint32_t pages,
                         std::vector<uint8_t>& buf) -> const uint8_t* {
        buf.resize(static_cast<size_t>(pages) * kPageSize);
        file_.read_pages(page, pages, buf.data());
        return buf.data();
    };

    if (manifest_.depth == 1) {
        parent_page = superblock_.root_node_page();
        parent_pages = superblock_.root_node_pages();
        const uint8_t* root_ptr = read_node(parent_page, parent_pages,
                                             node_buf_a);
        const auto* rh = reinterpret_cast<const TreeNodeHeader*>(root_ptr);
        const uint8_t* p = root_ptr + sizeof(TreeNodeHeader);
        for (uint32_t i = 0; i < rh->n_children; ++i) {
            const auto* ce = reinterpret_cast<const ChildEntry*>(p);
            if (ce->is_leaf && ce->child_page == leaf_id) {
                child_slot = i;
                break;
            }
            p += cesize;
        }
    } else if (manifest_.depth == 2) {
        // Root → L2 nodes → leaves. Grandparent is the root. The root is
        // re-read from FILE: earlier splits may have relocated L2 nodes;
        // the in-memory root_children_ only refreshes at commit.
        grandparent_page = superblock_.root_node_page();
        grandparent_pages = superblock_.root_node_pages();
        const uint8_t* root_ptr = read_node(grandparent_page,
                                             grandparent_pages, node_buf_c);
        const auto* rh = reinterpret_cast<const TreeNodeHeader*>(root_ptr);
        const uint8_t* rp = root_ptr + sizeof(TreeNodeHeader);
        for (uint32_t c = 0; c < rh->n_children; ++c, rp += cesize) {
            const auto* rce = reinterpret_cast<const ChildEntry*>(rp);
            if (rce->is_leaf || rce->child_page == kInvalidPage) continue;
            const uint8_t* node_ptr = read_node(rce->child_page,
                                                rce->child_pages,
                                                node_buf_a);
            const auto* nh = reinterpret_cast<const TreeNodeHeader*>(node_ptr);
            const uint8_t* p = node_ptr + sizeof(TreeNodeHeader);
            const uint32_t n_ch = nh->n_children;
            for (uint32_t j = 0; j < n_ch; ++j) {
                const auto* ce = reinterpret_cast<const ChildEntry*>(p);
                if (ce->is_leaf && ce->child_page == leaf_id) {
                    parent_page = rce->child_page;
                    parent_pages = static_cast<uint32_t>(rce->child_pages);
                    child_slot = j;
                    grandparent_slot = c;
                    break;
                }
                p += cesize;
            }
            if (parent_page != kInvalidPage) break;
        }
    } else {
        // depth=3: Root → L1 → L2 → leaves. Scan root children (L1),
        // descend into each L1 to find the L2 containing leaf_id.
        for (uint32_t c = 0; c < root_children_.size(); ++c) {
            const auto& rc = root_children_[c];
            if (rc.is_leaf || rc.page == kInvalidPage) continue;
            const uint8_t* l1_ptr = read_node(rc.page, rc.pages, node_buf_a);
            const auto* l1h = reinterpret_cast<const TreeNodeHeader*>(l1_ptr);
            const uint8_t* lp = l1_ptr + sizeof(TreeNodeHeader);
            const uint32_t l1_n = l1h->n_children;
            for (uint32_t j = 0; j < l1_n; ++j) {
                const auto* l1ce = reinterpret_cast<const ChildEntry*>(lp);
                if (l1ce->is_leaf || l1ce->child_page == kInvalidPage) {
                    lp += cesize;
                    continue;
                }
                const uint8_t* l2_ptr = read_node(
                    l1ce->child_page, l1ce->child_pages, node_buf_b);
                const auto* l2h =
                    reinterpret_cast<const TreeNodeHeader*>(l2_ptr);
                const uint8_t* p2 = l2_ptr + sizeof(TreeNodeHeader);
                const uint32_t l2_n = l2h->n_children;
                for (uint32_t k = 0; k < l2_n; ++k) {
                    const auto* ce = reinterpret_cast<const ChildEntry*>(p2);
                    if (ce->is_leaf && ce->child_page == leaf_id) {
                        parent_page = l1ce->child_page;
                        parent_pages = static_cast<uint32_t>(l1ce->child_pages);
                        child_slot = k;
                        grandparent_page = rc.page;
                        grandparent_pages = static_cast<uint32_t>(rc.pages);
                        grandparent_slot = j;
                        break;
                    }
                    p2 += cesize;
                }
                if (parent_page != kInvalidPage) break;
                lp += cesize;
            }
            if (parent_page != kInvalidPage) break;
        }
    }

    if (parent_page == kInvalidPage || child_slot == UINT32_MAX) {
        throw Error(ErrorCode::CorruptIndex,
                    "add_child_to_parent_: could not find parent for leaf_id=" +
                    std::to_string(leaf_id));
    }

    // --- Read the parent node, update child entry, append new child ---
    std::vector<uint8_t> buf(static_cast<size_t>(parent_pages) * kPageSize);
    file_.read_pages(parent_page, parent_pages, buf.data());
    auto* nh = reinterpret_cast<TreeNodeHeader*>(buf.data());
    const uint32_t old_n_children = static_cast<uint32_t>(nh->n_children);
    const uint32_t new_n_children = old_n_children + 1;

    // Update the existing child entry (leaf_id) with new pages + centroid.
    {
        uint8_t* p = buf.data() + sizeof(TreeNodeHeader) +
                     static_cast<size_t>(child_slot) * cesize;
        auto* ce = reinterpret_cast<ChildEntry*>(p);
        ce->child_pages = leaf_table_[leaf_id].pages;
        float16_t* cent = reinterpret_cast<float16_t*>(p + sizeof(ChildEntry));
        std::memcpy(cent, cent0_fp16.data(), dim * sizeof(float16_t));
    }

    const uint32_t new_npg = node_extent_pages(dim, new_n_children, summary_size);

    std::vector<uint8_t> nb(static_cast<size_t>(new_npg) * kPageSize, 0);
    std::memcpy(nb.data(), buf.data(),
                sizeof(TreeNodeHeader) + static_cast<size_t>(old_n_children) * cesize);

    // Append the new child entry for new_leaf_id.
    {
        uint8_t* p = nb.data() + sizeof(TreeNodeHeader) +
                      static_cast<uint64_t>(old_n_children) * cesize;
        auto* ce = reinterpret_cast<ChildEntry*>(p);
        ce->child_page = new_leaf_id;
        ce->child_pages = new_leaf_pages;
        ce->is_leaf = 1;
        float16_t* cent = reinterpret_cast<float16_t*>(p + sizeof(ChildEntry));
        std::memcpy(cent, cent1_fp16.data(), dim * sizeof(float16_t));
    }

    auto* new_nh = reinterpret_cast<TreeNodeHeader*>(nb.data());
    new_nh->n_children = new_n_children;
    new_nh->extent_pages = new_npg;
    new_nh->header_crc = header_crc(new_nh, offsetof(TreeNodeHeader, header_crc));

    // --- Write the parent node. If it grew beyond its extent, relocate ---
    if (new_npg <= parent_pages) {
        file_.write_pages(parent_page, new_npg, nb.data());
    } else {
        const PageId new_page = alloc.alloc_extent(file_, new_npg);
        file_.write_pages(new_page, new_npg, nb.data());
        alloc.free_extent(file_, parent_page, parent_pages);

        if (manifest_.depth == 1) {
            superblock_.set_root(new_page, new_npg);
        } else {
            update_internal_child_(grandparent_page, grandparent_pages,
                                   grandparent_slot, new_page, new_npg, alloc);
        }
    }
}

// ===========================================================================
// widen_ancestor_summaries_: OR leaf filter summaries into ancestor
// child-entry summaries after insert. The build writes these once from
// the leaf summaries; insert recomputes leaf summaries eagerly but the
// ancestors would otherwise stay at build-time min/max — the pruned DFS
// would prune every leaf holding inserted out-of-range values (the
// "summary-pruned DFS visited zero leaves" fallback). OR-merge only
// grows ancestor summaries: an inserted value can never be pruned, and
// stale entries left by deletes merely over-propose (recall-safe).
// ===========================================================================

bool IVFTreeIndex::widen_ancestor_summaries_() {
    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    if (summary_size == 0 || manifest_.schema.n_filter_columns() == 0)
        return false;

    // Gather every leaf's fresh summary (leaf extents are current; splits
    // rewrote them before this pass runs).
    std::vector<std::vector<uint8_t>> leaf_summaries(leaf_table_.size());
    for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
        const auto& e = leaf_table_[lid];
        if (e.page == kInvalidPage) continue;
        std::vector<uint8_t> hdr(kPageSize);
        file_.read_pages(e.page, 1, hdr.data());
        auto& ls = leaf_summaries[lid];
        ls.assign(hdr.data() + leaf_filter_offset(),
                  hdr.data() + leaf_filter_offset() + summary_size);
    }

    bool any_changed = false;
    // Iterative bottom-up-ish full pass: since depth <= 3, do depth+1
    // passes of the simple per-node OR walk until no entry grows. Each
    // pass recomputes every child-entry summary as the OR of its subtree's
    // current entries/leaf summaries; entries only grow, so this converges
    // monotonically (worst case depth+1 passes, each O(nodes × children)).
    const uint32_t cesize = child_entry_size(dim, summary_size);
    const uint32_t summary_off =
        sizeof(ChildEntry) + dim * sizeof(float16_t);

    // Internal nodes by BFS from the root (read via the FILE: splits may
    // have relocated them in this same insert_batch), kept with their
    // depth. Processing runs BOTTOM-UP per pass so each parent merges its
    // children's post-merge entry summaries (the subtree OR) in the same
    // pass; entries only grow, so a single bottom-up pass converges.
    struct NodeLoc { PageId page; uint32_t pages; uint32_t depth; };
    std::vector<NodeLoc> nodes;
    nodes.push_back({superblock_.root_node_page(),
                     superblock_.root_node_pages(), 0});
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto [page, pages, depth] = nodes[i];
        std::vector<uint8_t> nb(static_cast<size_t>(pages) * kPageSize);
        file_.read_pages(page, pages, nb.data());
        const auto* nh = reinterpret_cast<const TreeNodeHeader*>(
            nb.data());
        const uint8_t* p = nb.data() + sizeof(TreeNodeHeader);
        for (uint32_t j = 0; j < nh->n_children; ++j) {
            const auto* ce = reinterpret_cast<const ChildEntry*>(p);
            if (ce->child_page != kInvalidPage && !ce->is_leaf)
                nodes.push_back({ce->child_page,
                                 static_cast<uint32_t>(ce->child_pages),
                                 depth + 1});
            p += cesize;
        }
    }
    std::stable_sort(nodes.begin(), nodes.end(),
                     [](const NodeLoc& a, const NodeLoc& b) {
                         return a.depth > b.depth;  // deepest first
                     });

    bool pass_changed = true;
    for (int pass = 0; pass < 8 && pass_changed; ++pass) {  // slack
        pass_changed = false;
        for (const auto& [page, pages, depth] : nodes) {
            std::vector<uint8_t> nb(
                static_cast<size_t>(pages) * kPageSize);
            file_.read_pages(page, pages, nb.data());
            auto* nh = reinterpret_cast<TreeNodeHeader*>(nb.data());
            uint8_t* p = nb.data() + sizeof(TreeNodeHeader);
            bool changed = false;
            for (uint32_t j = 0; j < nh->n_children; ++j) {
                auto* ce = reinterpret_cast<ChildEntry*>(p);
                if (ce->child_page != kInvalidPage) {
                    uint8_t* esum = p + summary_off;
                    if (ce->is_leaf) {
                        const uint32_t lid = ce->child_page;
                        if (lid < leaf_summaries.size() &&
                            !leaf_summaries[lid].empty()) {
                            std::vector<uint8_t> before(
                                esum, esum + summary_size);
                            merge_filter_summary(esum,
                                                 leaf_summaries[lid].data(),
                                                 summary_size);
                            if (std::memcmp(before.data(), esum,
                                            summary_size) != 0)
                                changed = true;
                        }
                    } else {
                        // Internal child: OR its entries' (post-merge)
                        // summaries into this entry. The child node was
                        // processed earlier in this pass (bottom-up), so
                        // its entries already carry the fresh subtree.
                        std::vector<uint8_t> nb2(
                            static_cast<size_t>(ce->child_pages) *
                            kPageSize);
                        file_.read_pages(ce->child_page, ce->child_pages,
                                         nb2.data());
                        const auto* ch = reinterpret_cast<
                            const TreeNodeHeader*>(nb2.data());
                        const uint8_t* q = nb2.data()
                            + sizeof(TreeNodeHeader);
                        std::vector<uint8_t> sub(summary_size, 0);
                        for (uint32_t c = 0; c < ch->n_children; ++c) {
                            const auto* cce =
                                reinterpret_cast<const ChildEntry*>(q);
                            if (cce->child_page != kInvalidPage)
                                merge_filter_summary(
                                    sub.data(),
                                    const_cast<uint8_t*>(q) + summary_off,
                                    summary_size);
                            q += cesize;
                        }
                        std::vector<uint8_t> before(esum,
                                                    esum + summary_size);
                        merge_filter_summary(esum, sub.data(), summary_size);
                        if (std::memcmp(before.data(), esum,
                                        summary_size) != 0)
                            changed = true;
                    }
                }
                p += cesize;
            }
            if (changed) {
                nh->header_crc = header_crc(
                    nh, offsetof(TreeNodeHeader, header_crc));
                file_.write_pages(page, pages, nb.data());
                pass_changed = true;
            }
        }
        any_changed |= pass_changed;
    }
    return any_changed;
}

// ===========================================================================
// update_internal_child_: update one child entry in an internal node
// (used when a split's parent relocates and the grandparent's pointer
// must follow).
// ===========================================================================

void IVFTreeIndex::update_internal_child_(PageId node_page, uint32_t node_pages,
                                            uint32_t slot,
                                            PageId new_child_page,
                                            uint32_t new_child_pages,
                                            PageAllocator& alloc) {
    (void)alloc;
    const uint16_t dim = manifest_.dim;
    const uint32_t summary_size = manifest_.summary_size;
    const uint32_t cesize = child_entry_size(dim, summary_size);

    std::vector<uint8_t> buf(static_cast<size_t>(node_pages) * kPageSize);
    file_.read_pages(node_page, node_pages, buf.data());

    uint8_t* p = buf.data() + sizeof(TreeNodeHeader) +
                 static_cast<size_t>(slot) * cesize;
    auto* ce = reinterpret_cast<ChildEntry*>(p);
    ce->child_page = new_child_page;
    ce->child_pages = new_child_pages;

    auto* nh = reinterpret_cast<TreeNodeHeader*>(buf.data());
    nh->header_crc = header_crc(nh, offsetof(TreeNodeHeader, header_crc));

    file_.write_pages(node_page, node_pages, buf.data());
}

bool IVFTreeIndex::debug_leaf_plane_row(uint32_t leaf_id, uint32_t slot,
                                        uint8_t* out) const {
    if (!plane_ || plane_->meta().encoding != PlaneEncoding::B1G)
        return false;
    if (leaf_id >= leaf_table_.size()) return false;
    const auto& e = leaf_table_[leaf_id];
    io::Buf buf = read_pages_(e.page, e.pages);
    const auto* lh = reinterpret_cast<const TreeLeafHeader*>(buf.data());
    if (lh->plane_offset == 0) return false;
    const uint32_t bb = plane_->debug_block_bytes();
    const uint32_t block = slot / 32, lane = slot % 32;
    const uint8_t* blk = u8(buf.data()) + lh->plane_offset +
        static_cast<uint64_t>(block) * bb;
    const uint8_t nbi = static_cast<uint8_t>(lane % 16);
    const bool hi = lane >= 16;
    for (uint32_t g = 0; g < plane_->meta().rank / 4; ++g) {
        const uint8_t b = blk[g * 16 + nbi];
        out[g] = hi ? static_cast<uint8_t>(b >> 4)
                    : static_cast<uint8_t>(b & 0x0Fu);
    }
    return true;
}

int64_t IVFTreeIndex::debug_find_row(RowId row_id, uint32_t* slot_out) const {
    for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
        if (leaf_table_[lid].page == kInvalidPage) continue;
        const auto& e = leaf_table_[lid];
        io::Buf buf = read_pages_(e.page, e.pages);
        const auto* lh = reinterpret_cast<const TreeLeafHeader*>(buf.data());
        const uint32_t count = static_cast<uint32_t>(lh->count);
        const uint8_t* rb = u8(buf.data()) + coder_->geometry(lh).rowids_offset;
        for (uint32_t s = 0; s < count; ++s)
            if (load_rowid(rb, s) == row_id) {
                if (slot_out) *slot_out = s;
                buf.unpin();
                return lid;
            }
        buf.unpin();
    }
    return -1;
}

// ===========================================================================
// insert_batch
// ===========================================================================

void IVFTreeIndex::insert_batch(const std::vector<InsertPoint>& points,
                                const std::vector<ColumnData>& filter_cols,
                                const uint64_t* payload_offsets,
                                const uint8_t* payload_data) {
    if (points.empty()) return;
    require_writable_();
    const bool has_filter = manifest_.schema.n_filter_columns() > 0;
    const bool has_payload = manifest_.schema.has_payload;
    if (has_filter) {
        if (filter_cols.size() != manifest_.schema.columns.size())
            throw Error(ErrorCode::InvalidParam,
                "insert_batch: tree has filter columns; pass one ColumnData "
                "per schema column via insert_batch(points, filter_cols) "
                "(C ABI: sextant_insert_batch_filtered / "
                "sextant_insert_batch_payload)");
        for (const auto& c : filter_cols)
            if (c.fixed_data.size() || c.str_offsets.size() ||
                c.set_counts.size()) {
                // Shape-checked below against points.size().
            }
        for (uint32_t ci = 0; ci < manifest_.schema.columns.size(); ++ci) {
            const auto& col = manifest_.schema.columns[ci];
            const auto& cd = filter_cols[ci];
            const size_t need = points.size();
            bool ok = true;
            switch (col.type) {
                case ColumnType::String:
                    ok = cd.str_offsets.size() == need &&
                         cd.str_lengths.size() == need;
                    break;
                case ColumnType::Set:
                    ok = cd.set_counts.size() == need &&
                         cd.set_offsets.size() == need;
                    break;
                default:
                    ok = cd.fixed_data.size() ==
                         need * column_type_width(col.type);
                    break;
            }
            if (col.nullable && !cd.null_mask.empty() &&
                cd.null_mask.size() != need)
                ok = false;
            if (!ok)
                throw Error(ErrorCode::InvalidParam,
                    "insert_batch: filter column '" + col.name +
                    "' does not hold exactly points.size() rows");
        }
    } else if (!filter_cols.empty()) {
        throw Error(ErrorCode::InvalidParam,
            "insert_batch: filter_cols given for a tree without filter "
            "columns");
    }
    if (has_payload) {
        if (!payload_offsets) {
            throw Error(ErrorCode::InvalidParam,
                "insert_batch: tree has payloads; pass payload_offsets and "
                "payload_data via insert_batch(..., payload_offsets, "
                "payload_data) (C ABI: sextant_insert_batch_payload)");
        }
        for (size_t i = 0; i < points.size(); ++i) {
            const uint64_t p0 = payload_offsets[i];
            const uint64_t p1 = payload_offsets[i + 1];
            if (p1 < p0) {
                throw Error(ErrorCode::InvalidParam,
                    "insert_batch: payload_offsets not monotone");
            }
            if (p1 - p0 > std::numeric_limits<uint32_t>::max()) {
                throw Error(ErrorCode::InvalidParam,
                    "insert_batch: payload blob exceeds 4 GiB");
            }
            if (p1 > p0 && !payload_data) {
                throw Error(ErrorCode::InvalidParam,
                    "insert_batch: payload_data is null for non-empty payload");
            }
        }
    } else if (payload_offsets || payload_data) {
        throw Error(ErrorCode::InvalidParam,
            "insert_batch: payload given for a tree without payloads");
    }
    if (plane_) ensure_plane_writer_();  // throws for non-b1g planes
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t summary_size = manifest_.summary_size;

    // 1. Route each point to its target leaf_id.
    std::vector<uint32_t> leaf_ids(points.size());
    for (size_t i = 0; i < points.size(); ++i)
        leaf_ids[i] = route_to_leaf_id_(points[i].vector);

    // 2. Group points by leaf_id.
    std::unordered_map<uint32_t, std::vector<uint32_t>> by_leaf;
    by_leaf.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i)
        by_leaf[leaf_ids[i]].push_back(static_cast<uint32_t>(i));

    // 3. Initialize the page allocator from the superblock.
    PageAllocator alloc;
    alloc.load(file_, superblock_.alloc_bitmap_page(),
               superblock_.alloc_bitmap_pages(),
               superblock_.n_pages(),
               superblock_.free_list_head(),
               superblock_.n_free_pages());

    // 4. Process each leaf: read, grow, append, write.
    for (const auto& [leaf_id, indices] : by_leaf) {
        std::vector<uint8_t> buf = read_leaf_(leaf_id);
        auto* lh = reinterpret_cast<TreeLeafHeader*>(buf.data());
        const uint32_t old_count = static_cast<uint32_t>(lh->count);
        const uint32_t add_count = static_cast<uint32_t>(indices.size());
        const uint32_t new_count = old_count + add_count;

        // Plane v2: appended rows ride a suffix of the leaf extent
        // (blocks at a 64-byte-aligned offset; FastScan lanes are
        // independent and old tail lanes are zero-coded, so appended
        // rows take slots [old_count, new_count) without moving stored
        // rows).
        // --- Filter column data: read old rows, append the batch's rows
        // for this leaf (append_filter_rows keeps the exact build layout:
        // fixed columns in schema order, then string, then set). The new
        // filter bytes size the extent; the region sits at rowids end and
        // the plane region follows it (align64). ---
        uint64_t new_fcb = 0;
        std::vector<ColumnData> leaf_cols;
        if (has_filter) {
            const LeafGeometry old_geo0 =
                coder_->geometry(reinterpret_cast<const TreeLeafHeader*>(
                    buf.data()));
            if (lh->filter_columns_offset == 0)
                throw Error(ErrorCode::CorruptIndex,
                    "insert_batch: leaf " + std::to_string(leaf_id) +
                    " has filter columns in the schema but a zero "
                    "filter_columns_offset (pre-filter build?)");
            read_filter_columns(buf.data() +
                                    filter_base_of(lh, old_geo0),
                                old_count, manifest_.schema, leaf_cols);
            append_filter_rows(leaf_cols, filter_cols, manifest_.schema,
                               indices);
            new_fcb = filter_columns_bytes(new_count, manifest_.schema,
                                           leaf_cols);
        }
        uint64_t old_plane_bytes = 0;
        const uint8_t* old_plane = plane_
            ? plane_rows_src_(leaf_id, buf, &old_plane_bytes) : nullptr;
        // Extent sizing from the POST-insert geometry: the plane region
        // starts at align64(filter_offset + filter_bytes); budget the
        // extent from the plane's ACTUAL start (not from the unaligned
        // filter end) so the encode below can never write past the
        // allocation.
        TreeLeafHeader sized = *lh;
        sized.count = new_count;
        const LeafGeometry sized_geo = coder_->geometry(&sized);
        // Round the filter region up to 4: the packed u32 offsets/hashes
        // arrays in write_filter_columns are stored typed (UBSAN-checked);
        // geometry().filter_offset is only 2-aligned for odd-count
        // local_scalar leaves. The header offset is authoritative for
        // readers (see filter_base_of / LeafFilterLayout::from_geometry).
        const uint64_t new_fbase = align4(sized_geo.filter_offset);
        const uint64_t plane_off0 =
            plane_ ? align64(new_fbase + new_fcb) : 0;
        const uint64_t plane_bytes0 =
            plane_ ? plane_region_bytes(plane_->meta(), new_count) : 0;
        const uint32_t new_npg = static_cast<uint32_t>(
            (plane_off0 + plane_bytes0 + kPageSize - 1) / kPageSize);

        // Allocate the new buffer.
        std::vector<uint8_t> nb(static_cast<size_t>(new_npg) * kPageSize, 0);

        // Copy header + summary.
        std::memcpy(nb.data(), buf.data(), sizeof(TreeLeafHeader) + summary_size);

        // Family-owned append: copy the old code region + per-leaf state,
        // then encode + append the incoming vectors (frozen levels /
        // codebook — gate 0b: never refit). Row_ids appended below.
        {
            std::vector<const float*> vec_ptrs;
            vec_ptrs.reserve(indices.size());
            for (uint32_t idx : indices)
                vec_ptrs.push_back(points[idx].vector);
            LeafCoder::AppendInput ai;
            ai.old_leaf = buf.data();
            ai.old_count = old_count;
            ai.new_count = new_count;
            ai.vecs = vec_ptrs.data();
            ai.n_vecs = add_count;
            ai.new_leaf = nb.data();
            coder_->append_encode(ai);
        }

        // --- Copy + append row_ids (geometry-derived offsets) ---
        {
            auto* nlh0 = reinterpret_cast<TreeLeafHeader*>(nb.data());
            nlh0->count = new_count;
            const LeafGeometry new_geo = coder_->geometry(nlh0);
            const LeafGeometry old_geo =
                coder_->geometry(reinterpret_cast<const TreeLeafHeader*>(
                    buf.data()));
            uint8_t* nrid = nb.data() + new_geo.rowids_offset;
            std::memcpy(nrid, buf.data() + old_geo.rowids_offset,
                        static_cast<size_t>(old_count) * sizeof(RowId));
            for (uint32_t ai = 0; ai < indices.size(); ++ai)
                std::memcpy(nrid + (old_count + ai) * sizeof(RowId),
                            &points[indices[ai]].row_id, sizeof(RowId));
        }

        // --- Plane rows for the appended slots ---
        if (plane_) {
            ensure_plane_writer_();
            auto* plh = reinterpret_cast<TreeLeafHeader*>(nb.data());
            plh->count = new_count;  // geometry for the row_ids end
            const uint64_t plane_off = plane_off0;
            uint8_t* region = nb.data() + plane_off;
            if (old_plane && old_plane_bytes > 0)
                std::memcpy(region, old_plane, old_plane_bytes);
            std::vector<float> pr(plane_->meta().rank);
            for (uint32_t ai = 0; ai < indices.size(); ++ai) {
                plane_writer_->project(points[indices[ai]].vector,
                                       pr.data());
                plane_writer_->encode_row_raw(region, old_count + ai,
                                              pr.data());
            }
            plh->plane_offset = static_cast<uint32_t>(plane_off);
        }

        // --- Write filter column data + recompute the summary eagerly.
        // Unlike delete (which marks summary_dirty and lets vacuum
        // repair), insert appends values that can EXPAND a summary
        // (new categories, out-of-range numerics) — recomputing from the
        // full post-insert column data here closes the under-proposal
        // window immediately (gate-2 filtered: zero false negatives). ---
        auto* nlh = reinterpret_cast<TreeLeafHeader*>(nb.data());
        nlh->count = new_count;
        nlh->extent_pages = new_npg;
        if (has_filter && new_fcb > 0) {
            nlh->filter_columns_offset = static_cast<uint32_t>(new_fbase);
            write_filter_columns(nb.data() + new_fbase,
                                 new_count, manifest_.schema, leaf_cols);
            if (summary_size > 0)
                write_filter_summary(nb.data() + leaf_filter_offset(),
                                     summary_size, manifest_.schema,
                                     new_count, leaf_cols);
        } else {
            nlh->filter_columns_offset = 0;
        }
        if (has_payload) {
            LeafPayloads lp = read_leaf_payloads(file_, lh, old_count);
            uint64_t extra_bytes = 0;
            for (uint32_t idx : indices) {
                extra_bytes += payload_offsets[idx + 1] - payload_offsets[idx];
            }
            if (lp.data.size() + extra_bytes >
                std::numeric_limits<uint32_t>::max()) {
                throw Error(ErrorCode::InvalidParam,
                    "insert_batch: leaf payload data exceeds 4 GiB");
            }
            lp.offsets.reserve(new_count);
            lp.lengths.reserve(new_count);
            lp.data.reserve(lp.data.size() + static_cast<size_t>(extra_bytes));
            for (uint32_t idx : indices) {
                const uint64_t p0 = payload_offsets[idx];
                const uint64_t p1 = payload_offsets[idx + 1];
                const uint32_t plen = static_cast<uint32_t>(p1 - p0);
                lp.offsets.push_back(static_cast<uint32_t>(lp.data.size()));
                lp.lengths.push_back(plen);
                if (plen > 0) {
                    lp.data.insert(lp.data.end(),
                                   payload_data + p0, payload_data + p1);
                }
            }
            auto [ppage, pnpg] = write_leaf_payloads(
                file_, alloc, lh->payload_extent_page, lh->payload_extent_pages,
                lp);
            nlh->payload_extent_page = ppage;
            nlh->payload_extent_pages = pnpg;
        }
        nlh->header_crc = header_crc(nlh, offsetof(TreeLeafHeader, header_crc));

        write_leaf_(leaf_id, nb, new_npg, alloc);
    }

    // Logical row count grows by the inserted rows (regardless of any
    // splits). commit_mutable_ persists it to the manifest blob.
    manifest_.n_vectors += points.size();

    // --- Global CardinalityTable (Phase D selectivity). Update in lock
    // step with the build's emission-phase accounting (NULLs skipped)
    // and re-persist the blob at commit. Approximation, documented in
    // docs/mutation-gates-results.md: capped columns stop admitting new
    // keys (freq stays stale but overflowed=true makes the search fall
    // back to 1/est_distinct instead of reporting absent), and the HLL
    // estimate is not reserialized — recall correctness never depends on
    // this table (it only steers selectivity); per-leaf summaries gate
    // correctness. ---
    if (has_filter && !card_table_.empty()) {
        for (uint32_t ci = 0; ci < manifest_.schema.columns.size(); ++ci) {
            const auto& col = manifest_.schema.columns[ci];
            const auto& cd = filter_cols[ci];
            for (uint32_t i = 0; i < points.size(); ++i) {
                if (!cd.null_mask.empty() && cd.null_mask[i]) continue;
                switch (col.type) {
                    case ColumnType::String:
                        card_table_.add_string(
                            ci, std::string_view(
                                    cd.str_data.data() + cd.str_offsets[i],
                                    cd.str_lengths[i]));
                        break;
                    case ColumnType::Set:
                        card_table_.add_set(
                            ci, cd.set_counts.data(), cd.set_offsets.data(),
                            cd.set_elem_lengths.data(), cd.set_elem_data.data(),
                            i);
                        break;
                    default:
                        card_table_.add_numeric(ci, detail::read_numeric(cd, i));
                        break;
                }
            }
        }
        card_table_.grow_n_vectors(points.size());
        card_dirty_ = true;
    }

    // 5. Commit: rewrite leaf table blob, flush bitmap, commit superblock.
    commit_mutable_(alloc, /*structure_changed=*/false);

    // 6. Split oversized leaves (count > 2×leaf_capacity).
    // Scan all leaves for oversized ones and split them; each split adds a
    // leaf, so re-scan until stable, then commit once.
    {
        const uint32_t leaf_cap = manifest_.leaf_capacity;
        bool any_split = false;
        bool did_split = true;
        while (did_split) {
            did_split = false;
            for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
                const auto& e = leaf_table_[lid];
                if (e.page == kInvalidPage) continue;
                // Read just the header to check count.
                std::vector<uint8_t> hdr(kPageSize);
                file_.read_pages(e.page, 1, hdr.data());
                const auto* h =
                    reinterpret_cast<const TreeLeafHeader*>(hdr.data());
                if (h->count > 2u * leaf_cap) {
                    split_leaf_(lid, alloc);
                    any_split = true;
                    did_split = true;
                }
            }
        }
        if (any_split) commit_mutable_(alloc, /*structure_changed=*/true);
    }

    // 7. OR-widen ancestor summaries (fresh leaf summaries upward) so the
    // pruned DFS proposes leaves holding inserted out-of-range values.
    // Runs AFTER any split commit and BEFORE a final commit whose
    // reload_after_commit_ refreshes the resident routing nodes the
    // search path reads.
    if (has_filter && summary_size > 0) {
        if (widen_ancestor_summaries_())
            commit_mutable_(alloc, /*structure_changed=*/false);
    }

    const double dt = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[sextant] insert_batch: {} points into {} leaves in {:.3f}s",
                 points.size(), by_leaf.size(), dt);
}

// ===========================================================================
// delete_batch
// ===========================================================================

void IVFTreeIndex::delete_batch(const std::vector<RowId>& row_ids) {
    if (row_ids.empty()) return;
    require_writable_();
    if (plane_) ensure_plane_writer_();  // throws for non-b1g planes
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t summary_size = manifest_.summary_size;

    // We don't know which leaf each row_id is in: scan all leaves'
    // row_id arrays and group found slots by leaf. Delete is not on the
    // hot path.
    std::unordered_map<RowId, std::pair<uint32_t, uint32_t>> row_to_leaf_slot;
    row_to_leaf_slot.reserve(row_ids.size());
    for (RowId rid : row_ids) row_to_leaf_slot[rid] = {UINT32_MAX, UINT32_MAX};

    std::unordered_map<uint32_t, std::vector<uint32_t>> leaf_deletes;
    for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
        std::vector<uint8_t> buf = read_leaf_(lid);
        const auto* lh = reinterpret_cast<const TreeLeafHeader*>(buf.data());
        const uint32_t count = static_cast<uint32_t>(lh->count);
        if (count == 0) continue;
        const uint8_t* rb =
            buf.data() + coder_->geometry(lh).rowids_offset;
        for (uint32_t s = 0; s < count; ++s) {
            auto it = row_to_leaf_slot.find(load_rowid(rb, s));
            if (it != row_to_leaf_slot.end()) {
                it->second = {lid, s};
                leaf_deletes[lid].push_back(s);
            }
        }
    }

    // Check for not-found row_ids.
    uint32_t not_found = 0;
    for (RowId rid : row_ids)
        if (row_to_leaf_slot[rid].first == UINT32_MAX) ++not_found;
    if (not_found > 0) {
        spdlog::warn("[sextant] delete_batch: {} of {} row_ids not found",
                     not_found, row_ids.size());
    }

    if (leaf_deletes.empty()) return;

    // Logical row count: decrement by the rows actually deleted.
    manifest_.n_vectors -= (row_ids.size() - not_found);

    PageAllocator alloc;
    alloc.load(file_, superblock_.alloc_bitmap_page(),
               superblock_.alloc_bitmap_pages(),
               superblock_.n_pages(),
               superblock_.free_list_head(),
               superblock_.n_free_pages());

    // Process each leaf with deletions: rebuild with survivors only.
    for (const auto& [leaf_id, slots] : leaf_deletes) {
        std::vector<uint8_t> buf = read_leaf_(leaf_id);
        auto* lh = reinterpret_cast<TreeLeafHeader*>(buf.data());
        const uint32_t count = static_cast<uint32_t>(lh->count);

        std::unordered_set<uint32_t> del_set(slots.begin(), slots.end());
        std::vector<uint32_t> survivors;
        survivors.reserve(count - del_set.size());
        for (uint32_t s = 0; s < count; ++s)
            if (!del_set.count(s)) survivors.push_back(s);
        const uint32_t new_count = static_cast<uint32_t>(survivors.size());
        if (new_count == count) continue;  // nothing to delete

        const LeafGeometry old_geo = coder_->geometry(
            reinterpret_cast<const TreeLeafHeader*>(buf.data()));

        const uint64_t old_filter_bytes = lh->filter_columns_offset != 0
            ? (static_cast<uint64_t>(lh->extent_pages) * kPageSize
               - coder_->extent_bytes(count, summary_size, 0))
            : 0;

        // Same sizing discipline as insert: budget from the plane's
        // ACTUAL start (align64 of the post-compaction filter end).
        TreeLeafHeader sized = *lh;
        sized.count = new_count;
        const LeafGeometry sized_geo = coder_->geometry(&sized);
        const uint64_t new_fbase = align4(sized_geo.filter_offset);
        const uint64_t plane_off0 =
            plane_ ? align64(new_fbase + old_filter_bytes) : 0;
        const uint64_t del_plane_bytes =
            plane_ ? plane_region_bytes(plane_->meta(), new_count) : 0;
        const uint32_t new_npg = static_cast<uint32_t>(
            (plane_off0 + del_plane_bytes + kPageSize - 1) / kPageSize);
        std::vector<uint8_t> nb_buf(static_cast<size_t>(new_npg) * kPageSize, 0);

        // Copy header + summary, then set the new count so geometry()
        // resolves the new-layout offsets below.
        std::memcpy(nb_buf.data(), buf.data(),
                    sizeof(TreeLeafHeader) + summary_size);
        auto* nlh = reinterpret_cast<TreeLeafHeader*>(nb_buf.data());
        nlh->count = new_count;

        // --- Rebuild code blocks (family-owned) ---
        coder_->compact(buf.data(), survivors.data(), new_count, nb_buf.data());

        // --- Rebuild row_ids ---
        const LeafGeometry new_geo = coder_->geometry(nlh);
        uint8_t* nrid = nb_buf.data() + new_geo.rowids_offset;
        for (uint32_t i = 0; i < new_count; ++i)
            std::memcpy(nrid + i * sizeof(RowId),
                        buf.data() + old_geo.rowids_offset +
                            static_cast<size_t>(survivors[i]) * sizeof(RowId),
                        sizeof(RowId));

        // --- Compact filter column data (remove deleted rows) ---
        if (old_filter_bytes > 0) {
            std::vector<ColumnData> old_cols;
            read_filter_columns(buf.data() + filter_base_of(lh, old_geo),
                                count, manifest_.schema, old_cols);
            auto new_cols = select_filter_rows(old_cols, manifest_.schema,
                                               survivors);
            write_filter_columns(nb_buf.data() + new_fbase,
                                 new_count, manifest_.schema, new_cols);
        }

        // --- Plane rows: VERBATIM CARRY of the survivors at their new
        // slots. The stored sign codes are the float-vector ground truth
        // for stage-1; re-encoding them from decoded leaf vectors would
        // bake reconstruction noise (2.7% sign-bit flips on culturax T2)
        // into the leaf-max statistic, whose cross-leaf dynamic range is
        // only a few percent — the ranking then collapses to noise
        // (strict recall 0.886 -> 0.43 at f=0.1; see
        // docs/mutation-gates-results.md). (An earlier "carry" variant
        // copied whole rows WITHOUT recompacting slots, misaligning
        // slot <-> member — that variant is what verbatim carry here
        // replaces; survivors land exactly at their new slots.)
        if (plane_) {
            uint64_t old_plane_bytes = 0;
            const uint8_t* old_plane =
                plane_rows_src_(leaf_id, buf, &old_plane_bytes);
            const uint64_t plane_off = plane_off0;
            uint8_t* region = nb_buf.data() + plane_off;  // zeroed
            if (old_plane) {
                carry_plane_rows(plane_->meta(),
                                 plane_->debug_block_bytes(), old_plane,
                                 region, survivors);
            }
            nlh->plane_offset = static_cast<uint32_t>(plane_off);
        }

        // --- Compact per-leaf payload extent (drop deleted rows' blobs) ---
        if (manifest_.schema.has_payload) {
            LeafPayloads new_payloads;
            if (new_count > 0) {
                auto old_payloads = read_leaf_payloads(file_, lh, count);
                new_payloads = select_leaf_payloads(old_payloads, survivors);
            }
            auto [ppage, pnpg] = write_leaf_payloads(
                file_, alloc, lh->payload_extent_page, lh->payload_extent_pages,
                new_payloads);
            nlh->payload_extent_page = ppage;
            nlh->payload_extent_pages = pnpg;
        }

        // --- Update header ---
        nlh->filter_columns_offset =
            (manifest_.schema.n_filter_columns() > 0)
                ? static_cast<uint32_t>(new_fbase)
                : 0;
        nlh->extent_pages = new_npg;
        nlh->summary_dirty = 1;  // summary is now stale (deleted rows)
        nlh->header_crc = header_crc(nlh, offsetof(TreeLeafHeader, header_crc));

        write_leaf_(leaf_id, nb_buf, new_npg, alloc);
    }

    commit_mutable_(alloc, /*structure_changed=*/false);

    const double dt = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[sextant] delete_batch: {} row_ids from {} leaves "
                 "({} not found) in {:.3f}s",
                 row_ids.size(), leaf_deletes.size(), not_found, dt);
}

uint64_t IVFTreeIndex::live_count() const {
    // Mutation diagnostics (reads every leaf header). For the cheap
    // logical row count use n_vectors().
    uint64_t total = 0;
    for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
        const auto& e = leaf_table_[lid];
        if (e.page == kInvalidPage) continue;
        std::vector<uint8_t> buf(static_cast<size_t>(e.pages) * kPageSize);
        file_.read_pages(e.page, e.pages, buf.data());
        const auto* lh = reinterpret_cast<const TreeLeafHeader*>(buf.data());
        total += lh->count;
    }
    return total;
}

// ===========================================================================
// vacuum(): repair stale filter summaries on dirty leaves.
//
// After delete_batch marks leaves summary_dirty (compaction leaves the
// summary out of date), vacuum recomputes summaries from the surviving
// filter column data. Vacuum never refits a quantizer: codes ride
// compaction unchanged (gate 0b bit-exactness).
// ===========================================================================

IVFTreeIndex::VacuumResult IVFTreeIndex::vacuum() {
    VacuumResult res;
    require_writable_();
    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t summary_size = manifest_.summary_size;
    const bool has_filter = manifest_.schema.n_filter_columns() > 0;

    PageAllocator alloc;
    alloc.load(file_, superblock_.alloc_bitmap_page(),
               superblock_.alloc_bitmap_pages(),
               superblock_.n_pages(),
               superblock_.free_list_head(),
               superblock_.n_free_pages());

    for (uint32_t lid = 0; lid < leaf_table_.size(); ++lid) {
        ++res.leaves_scanned;
        if (leaf_table_[lid].page == kInvalidPage) continue;

        std::vector<uint8_t> buf = read_leaf_(lid);
        auto* lh = reinterpret_cast<TreeLeafHeader*>(buf.data());
        if (lh->summary_dirty != 1) continue;
        // No summary to repair (e.g. no filter columns); clear the flag.
        if (summary_size == 0 || !has_filter || lh->count == 0) {
            lh->summary_dirty = 0;
            lh->next_dirty = kInvalidPage;
            lh->header_crc = header_crc(
                lh, offsetof(TreeLeafHeader, header_crc));
            write_leaf_(lid, buf, static_cast<uint32_t>(lh->extent_pages),
                        alloc);
        } else {
            const uint32_t count = static_cast<uint32_t>(lh->count);
            auto layout = LeafFilterLayout::from_geometry(
                buf.data(), coder_->geometry(lh));
            std::vector<ColumnData> cols;
            read_filter_columns(layout.filter_base, count,
                                manifest_.schema, cols);
            // Recompute the summary from scratch (min/max + blooms).
            write_filter_summary(buf.data() + leaf_filter_offset(),
                                 summary_size, manifest_.schema, count, cols);
            lh->summary_dirty = 0;
            lh->next_dirty = kInvalidPage;
            lh->header_crc = header_crc(
                lh, offsetof(TreeLeafHeader, header_crc));
            write_leaf_(lid, buf, static_cast<uint32_t>(lh->extent_pages),
                        alloc);
        }

        ++res.summaries_repaired;
    }
    commit_mutable_(alloc, /*structure_changed=*/false);

    res.elapsed_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[sextant] vacuum: scanned {} leaves, repaired {} summaries,"
                 " {:.3f}s",
                 res.leaves_scanned, res.summaries_repaired, res.elapsed_sec);
    return res;
}

}  // namespace sextant::tree
