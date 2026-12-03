#include "tree_source.hpp"

#include "sextant/error.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace sextant {

namespace {
// Leaf-read threads per pass: enough queue depth for page-ordered 4 MiB
// requests, few enough that three concurrent builds stay well under the
// 32-thread box.
constexpr uint32_t kMaxReaders = 8;
}  // namespace

TreeSource::TreeSource(const tree::IVFTreeIndex& idx, uint32_t chunk_size,
                       uint64_t window_rows, uint32_t readers)
    : idx_(idx), dim_(idx.dim()), count_(idx.n_vectors()),
      chunk_size_(std::max(1u, chunk_size)),
      readers_(std::clamp<uint32_t>(readers, 1u, kMaxReaders)) {
    if (count_ == 0 || dim_ == 0)
        throw Error(ErrorCode::InvalidParam,
                    "TreeSource: tree has no rows (rebuild it to replay it)");
    // Window: as many rows as fit ~2 GiB of decoded fp32, at least a chunk.
    constexpr uint64_t kWindowBytes = 2ull << 30;
    const uint64_t by_mem = std::max<uint64_t>(
        1, kWindowBytes / (static_cast<uint64_t>(dim_) * sizeof(float)));
    // A window holds a whole number of chunks (next() never straddles one).
    const uint64_t chunks_fit = std::max<uint64_t>(1, by_mem / chunk_size_);
    window_rows_ = std::min<uint64_t>(count_, chunks_fit * chunk_size_);

    // Row → (leaf, slot): one read per leaf (page-ordered, parallel over
    // contiguous leaf ranges). Leaves are visited in ascending id: first
    // writer = lowest leaf. The atomic compare-and-set keeps that rule
    // under parallel ranges.
    const auto leaves = idx_.debug_leaf_info();
    leaf_of_ = std::vector<std::atomic<uint32_t>>(static_cast<size_t>(count_));
    for (auto& a : leaf_of_) a.store(UINT32_MAX, std::memory_order_relaxed);
    slot_of_.assign(static_cast<size_t>(count_), 0);
    const uint32_t n_leaves = static_cast<uint32_t>(leaves.size());
    const uint32_t per = (n_leaves + readers_ - 1) / std::max(1u, readers_);
    auto build_range = [&](uint32_t l0, uint32_t l1) {
        for (uint32_t l = l0; l < l1; ++l) {
            if (!leaves[l].count) continue;
            idx_.debug_with_leaf(l, [&](const uint8_t* leaf_ptr) {
                const auto rids = idx_.debug_leaf_row_ids_at(leaf_ptr);
                for (uint32_t s = 0; s < rids.size(); ++s) {
                    const uint64_t r = static_cast<uint64_t>(rids[s]);
                    if (r >= count_)
                        throw Error(ErrorCode::CorruptIndex,
                                    "TreeSource: leaf " + std::to_string(l) +
                                    " holds row id " + std::to_string(rids[s]) +
                                    " >= n=" + std::to_string(count_));
                    // Lowest leaf id wins, whatever the thread order.
                    uint32_t cur = leaf_of_[static_cast<size_t>(r)].load(std::memory_order_relaxed);
                    while (l < cur &&
                           !leaf_of_[static_cast<size_t>(r)].compare_exchange_weak(
                               cur, l, std::memory_order_relaxed)) {
                    }
                    if (l < cur) slot_of_[static_cast<size_t>(r)] = s;
                }
            });
        }
    };
    {
        std::vector<std::thread> th;
        for (uint32_t t = 1; t < readers_; ++t) {
            const uint32_t l0 = t * per;
            if (l0 >= n_leaves) break;
            th.emplace_back(build_range, l0, std::min(n_leaves, l0 + per));
        }
        build_range(0, std::min(n_leaves, per));
        for (auto& t : th) t.join();
    }
    bytes_read_.fetch_add(idx_.io_stats().read_bytes, std::memory_order_relaxed);

    win_buf_.resize(static_cast<size_t>(window_rows_) * dim_);
    vec_buf_.resize(static_cast<size_t>(chunk_size_) * dim_);
    rowid_buf_.resize(chunk_size_);
    for (uint32_t i = 0; i < chunk_size_; ++i) rowid_buf_[i] = i;
}

void TreeSource::fill_window_() {
    const uint64_t wlast = std::min<uint64_t>(count_, win_first_ + window_rows_);
    float* win = win_buf_.data();
    const uint32_t n_leaves = static_cast<uint32_t>(idx_.debug_leaf_info().size());
    const uint32_t per = (n_leaves + readers_ - 1) / readers_;
    auto pass_range = [&](uint32_t l0, uint32_t l1) {
        std::vector<float> dec(static_cast<size_t>(idx_.max_leaf_slots()) * dim_);
        for (uint32_t l = l0; l < l1; ++l) {
            idx_.debug_with_leaf(l, [&](const uint8_t* leaf_ptr) {
                const auto rids = idx_.debug_leaf_row_ids_at(leaf_ptr);
                const auto* lh = reinterpret_cast<const tree::TreeLeafHeader*>(leaf_ptr);
                const uint32_t n = static_cast<uint32_t>(lh->count);
                bool decoded = false;
                for (uint32_t s = 0; s < n; ++s) {
                    const uint64_t r = static_cast<uint64_t>(rids[s]);
                    if (r < win_first_ || r >= wlast) continue;
                    if (leaf_of_[static_cast<size_t>(r)].load(std::memory_order_relaxed) != l)
                        continue;  // a lower leaf holds the decoded copy
                    if (!decoded) {
                        idx_.debug_decode_leaf_rows(leaf_ptr, dec.data());
                        decoded = true;
                    }
                    std::memcpy(win + static_cast<size_t>(r - win_first_) * dim_,
                                dec.data() + static_cast<size_t>(s) * dim_,
                                static_cast<size_t>(dim_) * sizeof(float));
                }
            });
        }
    };
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> th;
        for (uint32_t t = 1; t < readers_; ++t) {
            const uint32_t l0 = t * per;
            if (l0 >= n_leaves) break;
            th.emplace_back(pass_range, l0, std::min(n_leaves, l0 + per));
        }
        pass_range(0, std::min(n_leaves, per));
        for (auto& t : th) t.join();
    }
    wait_seconds_.fetch_add(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
        std::memory_order_relaxed);
    wait_count_.fetch_add(1, std::memory_order_relaxed);
    window_valid_ = true;
}

bool TreeSource::next(Chunk& out) {
    if (cursor_ >= count_) return false;
    const uint32_t rows = static_cast<uint32_t>(
        std::min<uint64_t>(chunk_size_, count_ - cursor_));
    // Rows [cursor, cursor+rows) must lie in one window: the window starts
    // at a chunk boundary and holds a whole number of chunks.
    if (!window_valid_ || cursor_ < win_first_ || cursor_ + rows > win_first_ + window_rows_) {
        win_first_ = cursor_;
        fill_window_();
    }
    const uint64_t base = cursor_ - win_first_;
    std::memcpy(vec_buf_.data(), win_buf_.data() + static_cast<size_t>(base) * dim_,
                static_cast<size_t>(rows) * dim_ * sizeof(float));
    for (uint32_t i = 0; i < rows; ++i) rowid_buf_[i] = static_cast<RowId>(cursor_ + i);
    out.vectors = vec_buf_.data();
    out.row_ids = rowid_buf_.data();
    out.count = rows;
    cursor_ += rows;
    return true;
}

}  // namespace sextant
