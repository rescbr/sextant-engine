#pragma once

/// @file tree_source.hpp
/// TreeSource: replays a built tree's RECONSTRUCTIONS as a VectorSource.
///
/// Row r of the stream is the decode of base row r's stored code (the
/// fetch_vector path), so a rebuild can be fed from a previous generation
/// without first writing a decoded .fbin — at 10M × 768 that file is 30 GB
/// on the benchmark pool, which stalled every concurrent job for gate 0/0b
/// (dirty-page writeback + arc_prune). Nothing is written here.
///
/// Deterministic, row-id order, `path()` empty (the engine falls back to its
/// reservoir passes). A row held by several leaves (closure replication) is
/// decoded from its LOWEST leaf id — the copy tree-dump-decoded writes.
///
/// Direct I/O (no mmap, no page cache): leaves are read page-ordered, each
/// exactly ONCE per emitted window, by a few reader threads. Row ids and
/// leaf ids are unrelated (a leaf's members are scattered over the id
/// space), so a window of `window_rows()` row ids is completed by one pass
/// over every leaf; the pass decodes only the members that fall inside the
/// window (closure replicas decoded and dropped: ~15 % extra decodes).

#include "sextant/vector_source.hpp"
#include "tree/ivf_tree_index.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace sextant {

class TreeSource : public VectorSource {
public:
    /// `idx` must outlive the source (read-only access).
    /// `chunk_size`: rows per next(). `window_rows` (0 = auto: as many rows
    /// as fit 2 GiB of decoded floats, at least one chunk) rows are
    /// completed per leaf pass; `readers` = leaf-read threads per pass.
    explicit TreeSource(const tree::IVFTreeIndex& idx,
                        uint32_t chunk_size = 2048,
                        uint64_t window_rows = 0,
                        uint32_t readers = 4);

    Dim dim() const override { return dim_; }
    uint64_t count() const override { return count_; }
    void reset() override { cursor_ = 0; window_valid_ = false; }
    bool next(Chunk& out) override;
    std::string path() const override { return {}; }

    uint64_t window_rows() const { return window_rows_; }

    // --- I/O observability (monotone over the source's lifetime) ---
    double wait_seconds() const override {
        return wait_seconds_.load(std::memory_order_relaxed);
    }
    uint64_t wait_count() const override {
        return wait_count_.load(std::memory_order_relaxed);
    }
    uint64_t bytes_read() const override {
        return bytes_read_.load(std::memory_order_relaxed);
    }

private:
    /// One page-ordered pass over all leaves: decode every member whose
    /// row id lies in [win_first_, win_first_ + window_rows_).
    void fill_window_();
    /// Row id → (leaf id, slot) of the copy that is decoded.
    std::vector<std::atomic<uint32_t>> leaf_of_;
    std::vector<uint32_t> slot_of_;

    const tree::IVFTreeIndex& idx_;
    Dim dim_ = 0;
    uint64_t count_ = 0;
    uint32_t chunk_size_ = 0;
    uint64_t window_rows_ = 0;
    uint32_t readers_ = 4;
    uint64_t cursor_ = 0;
    bool window_valid_ = false;
    uint64_t win_first_ = 0;             // row id of win_buf_ row 0
    std::vector<float> win_buf_;         // window_rows_ × dim
    std::vector<float> vec_buf_;         // chunk_size_ × dim (next() output)
    std::vector<RowId> rowid_buf_;

    std::atomic<double> wait_seconds_{0};
    std::atomic<uint64_t> wait_count_{0};
    std::atomic<uint64_t> bytes_read_{0};
};

}  // namespace sextant
