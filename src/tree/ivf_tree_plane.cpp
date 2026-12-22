#include "ivf_tree_index.hpp"

#include "engine/manifest_io.hpp"
#include "engine/probe.hpp"
#include "engine/partition.hpp"
#include "util/fp16.hpp"
#include "simd/simd_kernels.hpp"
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

#include <spdlog/spdlog.h>

#include <ctpl/ctpl_stl_tls.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <random>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>

#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>


namespace sextant::tree {

namespace {
inline const uint8_t* u8(const std::byte* p) { return reinterpret_cast<const uint8_t*>(p); }
}  // namespace

// ===========================================================================
// Routing diagnostics — loss-decomposition harness support.
// ===========================================================================

// ===========================================================================
// Routing plane attach (plane.hpp). Post-build pass: trains on a
// spread-sampled covariance, encodes members in ROW order (sequential
// base reads — leaf-order member passes are random-access page-fault
// storms at 10M scale), writes the extent, re-commits the superblock.
// ===========================================================================
// ===========================================================================
// Plane stage-1 routing (see declaration for the contract).
// ===========================================================================

// ===========================================================================
// Routing diagnostics — loss-decomposition harness support.
// ===========================================================================

// ===========================================================================
// Plane stage-1 routing (see declaration for the contract).
// ===========================================================================
void IVFTreeIndex::plane_route_(const float* query,
                                 const SearchConfig& config,
                                 std::vector<LeafCandidate>& candidates)
    const {
    std::vector<std::vector<LeafCandidate>> out(1);
    plane_route_batch_(query, 1, config, out);
    candidates = std::move(out[0]);
}

// ===========================================================================
// Batched plane stage-1 (the deployment shape): ONE leaf-major sweep over
// the plane per batch — each leaf's blocks are read from NAND exactly once
// (direct I/O: page-ordered runs of up to kPlaneReadBytes, every sweep
// worker its own stream) and scored against EVERY query in the batch
// while hot. Single-query search() pays the full plane read per query.
// ===========================================================================
void IVFTreeIndex::plane_route_batch_(
        const float* queries, uint32_t nq, const SearchConfig& config,
        std::vector<std::vector<LeafCandidate>>& out,
        const std::vector<float>* per_query_fraction) const {
    const uint32_t R = plane_->meta().rank;
    const uint32_t n_leaves = static_cast<uint32_t>(leaf_table_.size());
    const PlaneEncoding enc = plane_->meta().encoding;
    const bool is_b1g = enc == PlaneEncoding::B1G;
    (void)is_b1g; (void)enc;
    const bool pv8 = enc == PlaneEncoding::U4LM_PV;

    // Worker count for every parallelizable phase below (LUT build,
    // survivor masks, leaf sweep, selection). nq == 1 stays serial —
    // single-query callers parallelize across queries themselves.
    const uint32_t T = nq > 1
        ? std::max(1u, config.search_threads > 0
                           ? config.search_threads
                           : std::thread::hardware_concurrency())
        : 1u;
    std::vector<uint8_t> lut8;
    std::vector<float> shifts(nq, 0.0f);  // pv: scale*offset per query
    // ALL nibble encodings ride the shared FastScan u8 kernel; b1g
    // segments are rank/4 (sign nibbles), u4lm/u4lm_pv rank. pv needs
    // the affine shift (scale*offset) to undo the per-segment min
    // subtraction before the per-member alpha multiply.
    const uint32_t SEG = is_b1g ? R / 4 : R;
    lut8.resize(static_cast<size_t>(nq) * SEG * 16);
    {
        // Per-query projections + LUTs, query-parallel.
        auto lut_worker = [&](uint32_t q0, uint32_t q1) {
            std::vector<float> pr(R);
            std::vector<float> seg_min(R);
            std::vector<float> so_scale(1), so_offset(1);
            for (uint32_t qi = q0; qi < q1; ++qi) {
                plane_->project_query(queries + static_cast<size_t>(qi) *
                                                 manifest_.dim, pr.data());
                if (is_b1g)
                    plane_->build_b1_lut8(
                        pr.data(), &lut8[static_cast<size_t>(qi) * SEG * 16],
                        so_scale.data(), so_offset.data(), seg_min.data());
                else {
                    plane_->build_lut8(
                        pr.data(), &lut8[static_cast<size_t>(qi) * R * 16],
                        so_scale.data(), so_offset.data(), seg_min.data());
                    if (pv8) shifts[qi] = so_scale[0] * so_offset[0];
                }
            }
        };
        std::vector<std::future<void>> futs;
        const uint32_t per = (nq + T - 1) / T;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t q0 = t * per;
            const uint32_t q1 = std::min(nq, q0 + per);
            if (q0 >= q1) break;
            if (t == T - 1 || q1 == nq) {
                lut_worker(q0, q1);
                break;
            }
            futs.push_back(std::async(std::launch::async, lut_worker,
                                      q0, q1));
        }
        for (auto& f : futs) f.get();
    }

    // Two-stage: per-query centroid survivor masks (RAM, ~free). The
    // sweep scores only surviving leaves; non-survivors keep -inf and
    // are never selected. Page-weighted survivor budget like probe f.
    std::vector<float> survive;  // [qi][l] 1.0 / 0.0 (f32 for simplicity)
    if (config.plane_pre_prune > 0.0f && pca_dims_ > 0 &&
        manifest_.depth == 2 &&
        config.n_probe != UINT32_MAX &&
        pca_leaf_centroids_.size() ==
            static_cast<size_t>(n_leaves) * pca_dims_) {
        std::vector<float> qp(pca_dims_);
        survive.assign(static_cast<size_t>(nq) * n_leaves, 0.0f);
        uint64_t total = 0;
        for (const auto& e : leaf_table_)
            if (e.page != kInvalidPage) total += e.pages;
        auto mask_worker = [&](uint32_t q0, uint32_t q1) {
            std::vector<float> qp(pca_dims_);
            for (uint32_t qi = q0; qi < q1; ++qi) {
                for (uint32_t k = 0; k < pca_dims_; ++k) {
                    float acc = 0;
                    const float* row = &pca_proj_[static_cast<size_t>(k) *
                                                  manifest_.dim];
                    for (uint32_t d = 0; d < manifest_.dim; ++d)
                        acc += row[d] *
                               queries[static_cast<size_t>(qi) *
                                            manifest_.dim + d];
                    qp[k] = acc - pca_mean_proj_[k];
                }
                std::vector<std::pair<float, uint32_t>> cd(n_leaves);
                for (uint32_t l = 0; l < n_leaves; ++l) {
                    const float* lc =
                        &pca_leaf_centroids_[static_cast<size_t>(l) *
                                             pca_dims_];
                    float d2 = 0;
                    for (uint32_t k = 0; k < pca_dims_; ++k) {
                        const float diff = qp[k] - lc[k];
                        d2 += diff * diff;
                    }
                    cd[l] = {d2, l};
                }
                std::sort(cd.begin(), cd.end());
                uint64_t cum = 0;
                float* row = &survive[static_cast<size_t>(qi) * n_leaves];
                for (const auto& [d2, l] : cd) {
                    if (leaf_table_[l].page == kInvalidPage) continue;
                    row[l] = 1.0f;
                    cum += leaf_table_[l].pages;
                    if (static_cast<double>(cum) >=
                        static_cast<double>(config.plane_pre_prune) *
                            static_cast<double>(total))
                        break;
                }
            }
        };
        std::vector<std::future<void>> mfuts;
        const uint32_t mper = (nq + T - 1) / T;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t q0 = t * mper;
            const uint32_t q1 = std::min(nq, q0 + mper);
            if (q0 >= q1) break;
            if (t == T - 1 || q1 == nq) {
                mask_worker(q0, q1);
                break;
            }
            mfuts.push_back(std::async(std::launch::async, mask_worker,
                                       q0, q1));
        }
        for (auto& f : mfuts) f.get();
    }

    // Leaf-major sweep: score EVERY query against each leaf's blocks
    // while they are cache-hot (the block read is the batch-shared part).
    // scores layout [l * nq + qi] — LEAF-major (query-major puts adjacent
    // leaves in the same cache line across threads = false-sharing
    // ping-pong, measured 6x slower). FLOAT scores: b1g/u4lm_pv scores are
    // signed (sums of +/-w); the u8 accumulators are ranking-monotone.
    std::vector<float> scores(static_cast<size_t>(n_leaves) * nq, 0);
    // Reads: every leaf's plane rows are one byte range in the file
    //   v1 (blob):  plane extent + blocks_offset_in_blob + leaf block
    //               offset; u4lm_pv alphas in a separate leaf-aligned
    //               region of the blob.
    //   v2 (leaf):  suffix of the leaf's own extent at plane_offset
    //               (alphas follow the blocks).
    // Consecutive leaves are page-adjacent (build writes extents in leaf
    // order), so the sweep packs up to kPlaneReadBytes of them into ONE
    // read group per request — never a sub-unit device read.
    constexpr uint64_t kPlaneReadBytes = 4ull << 20;
    constexpr uint32_t kPlaneReadRanges = 64;
    const bool pv2 = plane_->v2_layout();
    const bool has_alpha = plane_->meta().has_alpha();
    const uint32_t bb = plane_->debug_block_bytes();
    const uint64_t plane_base =
        static_cast<uint64_t>(superblock_.plane_page()) * kPageSize;
    // v1 alpha region is leaf-aligned by member count: cumulative counts.
    std::vector<uint64_t> cum_members(n_leaves + 1, 0);
    if (has_alpha && !pv2)
        for (uint32_t l = 0; l < n_leaves; ++l)
            cum_members[l + 1] = cum_members[l] + leaf_counts_[l];
    const uint64_t alpha_blob_off = plane_->alpha_offset_in_blob();

    struct PRange { uint64_t off; uint32_t len; };
    struct PLeaf { uint32_t leaf; PRange blk; PRange alpha; };
    // Exact byte ranges of leaf `l`'s rows (false: no rows).
    auto leaf_ranges = [&](uint32_t l, PLeaf& pl) -> bool {
        if (l >= n_leaves || leaf_table_[l].page == kInvalidPage ||
            leaf_counts_[l] == 0)
            return false;
        const uint32_t nb = plane_->leaf_block_count(l);
        uint64_t base, boff;
        if (pv2) {
            base = static_cast<uint64_t>(leaf_table_[l].page) * kPageSize;
            boff = leaf_plane_offset_[l];
        } else {
            base = plane_base;
            boff = plane_->blocks_offset_in_blob() + plane_->leaf_block_offset(l);
        }
        pl.leaf = l;
        pl.blk = {base + boff, static_cast<uint32_t>(nb) * bb};
        pl.alpha = {0, 0};
        if (has_alpha) {
            if (pv2) pl.alpha = {base + boff + pl.blk.len, 2 * leaf_counts_[l]};
            else pl.alpha = {plane_base + alpha_blob_off + 2 * cum_members[l],
                             2 * leaf_counts_[l]};
        }
        return true;
    };
    // Read one group of leaves (packed ranges) and score them.
    auto read_and_score = [&](const std::deque<PLeaf>& group) {
        // Page-rounded windows of every range, packed into one block.
        // Consecutive leaves' rows can share a page (block offsets are
        // not page aligned), so windows are merged when they overlap or
        // touch — the engine rejects overlapping requests, and one read
        // of the shared page serves both.
        struct Win { uint64_t pg; uint32_t pgs; uint64_t at; };
        std::vector<Win> wins;
        // per range: window index + byte inset of the range inside it
        std::vector<std::array<uint64_t, 2>> geo(group.size() * 2);
        uint64_t pages_total = 0;
        // Mutated trees relocate leaf extents: the group arrives in LEAF
        // order, not page order. Window packing below merges into
        // wins.back() — only sound for offset-ascending ranges — so sort
        // a view of the ranges by offset (scores are written per leaf id,
        // so the group's order doesn't matter otherwise).
        std::vector<uint32_t> ord(group.size());
        for (uint32_t i = 0; i < group.size(); ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
            const uint64_t oa = group[a].alpha.len ? group[a].alpha.off
                                                   : group[a].blk.off;
            const uint64_t ob = group[b].alpha.len ? group[b].alpha.off
                                                   : group[b].blk.off;
            return oa < ob;
        });
        for (uint32_t ii = 0; ii < group.size(); ++ii) {
            const size_t i = ord[ii];
            const PRange* rs[2] = {&group[i].blk, &group[i].alpha};
            for (int r = 0; r < 2; ++r) {
                const PRange& pr = *rs[r];
                uint64_t& wi = geo[i * 2 + r][0];
                uint64_t& inset = geo[i * 2 + r][1];
                if (pr.len == 0) { wi = UINT64_MAX; inset = 0; continue; }
                const uint64_t pg0 = pr.off / kPageSize;
                const uint64_t pg1 = (pr.off + pr.len + kPageSize - 1) / kPageSize;
                if (!wins.empty() && pg0 <= wins.back().pg + wins.back().pgs) {
                    Win& w = wins.back();
                    const uint64_t new_end = std::max(w.pg + w.pgs, pg1);
                    pages_total += new_end - (w.pg + w.pgs);  // the block grows too
                    w.pgs = static_cast<uint32_t>(new_end - w.pg);
                    wi = wins.size() - 1;
                    inset = pr.off - w.pg * kPageSize;
                } else {
                    wins.push_back({pg0, static_cast<uint32_t>(pg1 - pg0), pages_total});
                    pages_total += pg1 - pg0;
                    wi = wins.size() - 1;
                    inset = pr.off - pg0 * kPageSize;
                }
            }
        }
        io::Buf block = io_->pool().allocate(static_cast<uint32_t>(pages_total * kPageSize));
        std::deque<io::Buf> slices;
        std::vector<io::ReadReq> reqs;
        for (const Win& w : wins) {
            slices.push_back(block.slice(static_cast<uint32_t>(w.at * kPageSize),
                                         w.pgs * kPageSize));
            reqs.push_back(io::ReadReq{w.pg * kPageSize, w.pgs * kPageSize, &slices.back()});
        }
        read_group_(reqs);
        for (size_t i = 0; i < group.size(); ++i) {
            const PLeaf& pl = group[i];
            const auto& gb = geo[i * 2];
            const auto& ga = geo[i * 2 + 1];
            const uint8_t* blk = u8(block.data()) + wins[static_cast<size_t>(gb[0])].at * kPageSize + gb[1];
            const uint16_t* alpha = (has_alpha && ga[0] != UINT64_MAX)
                ? reinterpret_cast<const uint16_t*>(u8(block.data()) + wins[static_cast<size_t>(ga[0])].at * kPageSize + ga[1])
                : nullptr;
            float* row = &scores[static_cast<size_t>(pl.leaf) * nq];
            for (uint32_t qi = 0; qi < nq; ++qi) {
                if (!survive.empty() &&
                    survive[static_cast<size_t>(qi) * n_leaves + pl.leaf] ==
                        0.0f) {
                    row[qi] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                row[qi] = plane_->scan_leaf_max_u8_at(
                    pl.leaf, blk,
                    &lut8[static_cast<size_t>(qi) * SEG * 16],
                    pv8 ? shifts[qi] : 0.0f, alpha);
            }
        }
        for (auto& s : slices) s.unpin();
        block.unpin();
        io_->pool().quiesce();
    };
    {
        auto sweep_worker = [&](uint64_t l0, uint64_t l1) {
            std::deque<PLeaf> group;
            uint64_t group_bytes = 0;
            auto flush = [&]() {
                if (!group.empty()) read_and_score(group);
                group.clear();
                group_bytes = 0;
            };
            PLeaf pl;
            for (uint64_t l = l0; l < l1; ++l) {
                if (!leaf_ranges(static_cast<uint32_t>(l), pl)) continue;
                // Skip leaves no query survives without reading them —
                // but they still get the -inf every masked leaf receives,
                // or they would rank above masked leaves on a tie at 0.
                if (!survive.empty()) {
                    bool any = false;
                    for (uint32_t qi = 0; qi < nq; ++qi) {
                        if (survive[static_cast<size_t>(qi) * n_leaves + l] != 0.0f) {
                            any = true;
                            break;
                        }
                    }
                    if (!any) {
                        float* row = &scores[static_cast<size_t>(l) * nq];
                        for (uint32_t qi = 0; qi < nq; ++qi)
                            row[qi] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                }
                const uint64_t bytes =
                    ((pl.blk.off % kPageSize) + pl.blk.len + kPageSize - 1) / kPageSize +
                    ((pl.alpha.off % kPageSize) + pl.alpha.len + kPageSize - 1) / kPageSize;
                if (!group.empty() &&
                    (group_bytes + bytes > kPlaneReadBytes / kPageSize ||
                     group.size() >= kPlaneReadRanges))
                    flush();
                group.push_back(pl);
                group_bytes += bytes;
            }
            flush();
        };
        const uint64_t per = (n_leaves + T - 1) / T;
        std::vector<std::future<void>> futs;
        for (uint32_t t = 0; t < T; ++t) {
            const uint64_t l0 = static_cast<uint64_t>(t) * per;
            const uint64_t l1 = std::min<uint64_t>(
                n_leaves, l0 + per);
            if (l0 >= l1) break;
            if (t == T - 1 || l1 == n_leaves) {
                sweep_worker(l0, l1);
                break;
            }
            futs.push_back(std::async(std::launch::async, sweep_worker,
                                      l0, l1));
        }
        for (auto& f : futs) f.get();
    }

    // Per-query selection under the page-weighted fraction budget.
    uint64_t total = 0;
    for (const auto& e : leaf_table_)
        if (e.page != kInvalidPage) total += e.pages;
    out.resize(nq);
    {
        // Query-parallel selection (each query's full leaf-score sort is
        // independent; a serial pass here starved the sweep workers).
        auto select_worker = [&](uint32_t q0, uint32_t q1) {
            std::vector<uint32_t> order(n_leaves);
            for (uint32_t qi = q0; qi < q1; ++qi) {
                const float* sc = &scores[qi];  // column of the [l][nq] grid
                std::iota(order.begin(), order.end(), 0u);
                std::sort(order.begin(), order.end(),
                          [&](uint32_t a, uint32_t b) {
                              return sc[static_cast<size_t>(a) * nq] >
                                     sc[static_cast<size_t>(b) * nq];
                          });
                float f = per_query_fraction
                              ? (*per_query_fraction)[qi]
                              : 0.0f;
                if (f <= 0.0f) f = config.probe_fraction;
                if (f <= 0.0f) f = manifest_.probe_fraction;
                if (f <= 0.0f) f = 0.5f;
                // Exhaustive (n_probe = UINT32_MAX) = probe all leaves.
                if (config.n_probe == UINT32_MAX) f = 1.0f;
                auto& candidates = out[static_cast<size_t>(qi)];
                candidates.reserve(n_leaves);
                uint64_t cum = 0;
                for (uint32_t l : order) {
                    const auto& e = leaf_table_[l];
                    if (e.page == kInvalidPage) continue;
                    candidates.push_back({e.page, e.pages,
                                          sc[static_cast<size_t>(l) * nq],
                                          nullptr});
                    cum += e.pages;
                    if (static_cast<double>(cum) >=
                        static_cast<double>(f) * static_cast<double>(total)
                            - 0.5)
                        break;
                }
            }
        };
        std::vector<std::future<void>> futs;
        const uint32_t per = (nq + T - 1) / T;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t q0 = t * per;
            const uint32_t q1 = std::min(nq, q0 + per);
            if (q0 >= q1) break;
            if (t == T - 1 || q1 == nq) {
                select_worker(q0, q1);
                break;
            }
            futs.push_back(std::async(std::launch::async, select_worker,
                                      q0, q1));
        }
        for (auto& f : futs) f.get();
    }
}

void IVFTreeIndex::attach_plane_from(PlaneWriter& writer,
                                      const std::vector<uint32_t>& leaf_counts) {
    auto blob = writer.finalize(leaf_counts);
    const auto t0 = std::chrono::steady_clock::now();

    // The bitmap region is FIXED at format time; a plane extent can
    // outgrow its coverage (10M-scale plane = ~180K pages). When it
    // would, relocate the bitmap: append a larger one at EOF, free the
    // old region's pages, update the superblock pointers.
    const uint32_t npg0 = static_cast<uint32_t>(
        (blob.size() + kPageSize - 1) / kPageSize);
    const uint64_t kBitsPerBitmapPage =
        static_cast<uint64_t>(kPageSize) * 8;
    {
        const uint64_t covered =
            static_cast<uint64_t>(superblock_.alloc_bitmap_pages()) *
            kBitsPerBitmapPage;
        const uint64_t est_total = superblock_.n_pages() + npg0 + 64;
        if (est_total > covered) {
            const uint32_t new_nbm = static_cast<uint32_t>(
                est_total / kBitsPerBitmapPage + 2);
            const PageId old_bm_page = superblock_.alloc_bitmap_page();
            const uint32_t old_nbm = superblock_.alloc_bitmap_pages();
            const PageId new_bm_page = file_.num_pages();
            std::vector<uint8_t> nbm(
                static_cast<size_t>(new_nbm) * kPageSize, 0);
            std::vector<uint8_t> obm(
                static_cast<size_t>(old_nbm) * kPageSize, 0);
            file_.read_pages(old_bm_page, old_nbm, obm.data());
            const size_t copy_bits = std::min<uint64_t>(
                superblock_.n_pages(),
                static_cast<uint64_t>(old_nbm) * kBitsPerBitmapPage);
            std::memcpy(nbm.data(), obm.data(), (copy_bits + 7) / 8);
            for (uint64_t p = new_bm_page;
                 p < new_bm_page + new_nbm; ++p) {
                nbm[p / 8] |= static_cast<uint8_t>(1u << (p % 8));
            }
            file_.truncate(new_bm_page + new_nbm);
            file_.write_pages(new_bm_page, new_nbm, nbm.data());
            const PageId old_flh = superblock_.free_list_head();
            const uint64_t old_nfree = superblock_.n_free_pages();
            superblock_.set_bitmap(new_bm_page, new_nbm);
            superblock_.set_n_pages(file_.num_pages());
            PageAllocator alloc2;
            alloc2.load(file_, new_bm_page, new_nbm,
                        file_.num_pages(), old_flh, old_nfree);
            alloc2.free_extent(file_, old_bm_page, old_nbm);
            alloc2.flush_bitmap(file_);
            superblock_.set_free_list(alloc2.free_list_head(),
                                      alloc2.n_free_pages());
            superblock_.commit(file_);
            spdlog::info("[sextant] plane: bitmap relocated {} -> {} pages "
                         "(@page {})", old_nbm, new_nbm, new_bm_page);
        }
    }

    // Allocate the extent, write, re-commit the superblock.
    PageAllocator alloc;
    alloc.load(file_, superblock_.alloc_bitmap_page(),
               superblock_.alloc_bitmap_pages(), superblock_.n_pages(),
               superblock_.free_list_head(), superblock_.n_free_pages());
    const uint32_t npg = static_cast<uint32_t>(
        (blob.size() + kPageSize - 1) / kPageSize);
    const PageId ppage = alloc.alloc_extent(file_, npg);
    std::vector<uint8_t> padded(static_cast<size_t>(npg) * kPageSize, 0);
    std::memcpy(padded.data(), blob.data(), blob.size());
    file_.write_pages(ppage, npg, padded.data());
    alloc.flush_bitmap(file_);

    superblock_.set_plane(ppage, npg);
    superblock_.set_n_pages(file_.num_pages());
    superblock_.set_free_list(alloc.free_list_head(), alloc.n_free_pages());
    superblock_.commit(file_);
    file_.sync();

    // Bind the plane from the blob just written (PlaneIndex copies its
    // header; the file is never mapped).
    plane_ = PlaneIndex::parse(blob.data(), blob.size());
    if (!plane_) {
        throw Error(ErrorCode::CorruptIndex,
            "attach_plane: written plane failed to parse");
    }
    plane_->bind(leaf_counts);
    spdlog::info("[sextant] plane: attached ({} pages, {} B/vec) in {:.1}s",
                 npg, plane_->meta().bytes_per_vec(),
                 std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count());
}

}  // namespace sextant::tree
