#pragma once

/// @file leaf_extent_cache.hpp
/// Engine-owned leaf-extent cache for the IVF tree search path.
///
/// Why: program I/O never enters the page cache or the ZFS ARC (every
/// tree read is O_DIRECT through sextant::io), so the engine's own
/// explicitly-budgeted cache is the ONLY warm layer (docs/
/// BENCHMARK_RULES.md). This cache is that layer for leaf extents: keyed
/// by leaf start page, value = the whole contiguous extent (variable
/// size), filled on miss by ONE direct read through the access layer
/// (`LeafFiller`, implemented by the index).
///
/// Policy: W-TinyLFU (window + SLRU probation/protected with CountMinSketch
/// admission), reusing tree/frequency_sketch.hpp. The window is a
/// fixed 1% of capacity (Caffeine's default; the BlockCache hill-climber was
/// deliberately NOT ported — v1 keeps the machinery small, and the adaptive
/// window can be layered on later if hit-rate data justifies it). Admission
/// matters here because a cold near-scan query stream (probe_fraction 0.5)
/// would otherwise flush hot leaves out of a plain LRU.
///
/// Budgeting is in BYTES, not entry counts — leaf extents vary in size
/// (hundreds of 4KB pages each).
///
/// Concurrency: per-entry refcount + deferred free.
///   - pin() returns a buffer pointer with the entry's refcount incremented
///     (under the shard lock, so the entry cannot be evicted between lookup
///     and increment). unpin() decrements; the LAST unpin of an evicted entry
///     frees it. Eviction never touches a pinned entry's data; a scan holds
///     its pin for the whole scan_leaf call with zero locks held.
///   - Misses pread OUTSIDE the shard lock (misses are serialized per shard
///     otherwise); insertion re-takes the lock and resolves the (rare)
///     duplicate-insert race in favor of the incumbent.
///   - An entry refused by admission (before any fill) makes pin() return
///     nullptr: the caller then serves the access from its own scratch
///     buffer (one direct read). Nothing here is ever a mapping.
///
/// Invalidation: invalidate_all() drops every entry (tests; the index no
/// longer mutates). Entries pinned at invalidation time keep their readers'
/// view consistent and are freed on last unpin.

#include <sextant/sync.hpp>
#include "tree/page_file.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace sextant {
class FrequencySketch;
}

namespace sextant::tree {

/// How the cache obtains bytes: one direct read of [off, off+bytes) into
/// `dst` (plain heap memory; the index bounces through an aligned pool
/// buffer). Throws on I/O error.
class LeafFiller {
public:
    virtual ~LeafFiller() = default;
    virtual void fill_leaf(uint64_t off_bytes, uint32_t bytes, uint8_t* dst) = 0;
};


class LeafExtentCache {
public:
    /// Aggregate counters (delta between reads for window semantics).
    struct Stats {
        uint64_t hits = 0;          ///< pin() served from cache
        uint64_t misses = 0;        ///< pin() required a fill (pread)
        uint64_t bytes_filled = 0;  ///< disk bytes read into the cache
        uint64_t evictions = 0;     ///< entries evicted to stay in budget
        uint64_t rejections = 0;    ///< fills refused entry (TinyLFU / size)
    };

    /// Opaque pin handle. Value-initialized = "no pin" (cache off or
    /// transient). Must be released with unpin() exactly once per pin.
    struct Handle {
        void* entry = nullptr;
    };

    /// `capacity_bytes` is the total DRAM budget for extent copies across all
    /// shards. `filler` reads misses (owned by the caller; must outlive).
    /// `window_pct` = W-TinyLFU window as a percentage of shard capacity
    /// (Caffeine default 1). Larger windows favor recency over frequency —
    /// the sweep knob for scan-heavy vs skewed query streams.
    LeafExtentCache(uint64_t capacity_bytes, uint32_t num_shards,
                    LeafFiller& filler, uint32_t window_pct = 1);
    ~LeafExtentCache();

    LeafExtentCache(const LeafExtentCache&) = delete;
    LeafExtentCache& operator=(const LeafExtentCache&) = delete;

    /// Hint the sketch / admission machinery about the working-set size
    /// (number of distinct leaves). Call once after open, when n_leaves is
    /// known. Optional — the sketch self-configures to a small default.
    void set_expected_entries(uint32_t n);

    /// True if `page` is currently cached (no refcount taken).
    bool contains(PageId page);

    /// Pin the extent at `page` (`pages` consecutive 4KB pages). Returns a
    /// pointer to the extent copy and fills `h` (cache entry, caller must
    /// unpin). On miss the extent is filled through the LeafFiller.
    /// Optional out-params report the outcome for per-window search
    /// accounting (SearchStats::on_cache_op). Returns nullptr — `h` left
    /// null — when admission refuses the fill BEFORE reading: the caller
    /// serves that access from its own scratch buffer (one direct read).
    /// `aliases`: further leaf start pages covered by this (run) fill.
    const uint8_t* pin(PageId page, uint32_t pages, Handle& h,
                        bool* was_hit = nullptr,
                        uint64_t* filled_bytes = nullptr,
                        const PageId* aliases = nullptr,
                        uint32_t n_aliases = 0);

    /// Release a pin. Last unpin of an evicted/transient entry frees it.
    void unpin(Handle& h);

    /// Drop every cached entry (post-mutation). Pinned entries stay alive
    /// until their last unpin; new pins of the same page miss + refill.
    void invalidate_all();

    Stats stats() const;
    uint64_t capacity_bytes() const { return capacity_bytes_; }
    uint32_t num_shards() const { return static_cast<uint32_t>(shards_.size()); }

private:
    struct Entry;   // defined in the .cpp (references Shard*)
    struct List;    // defined in the .cpp
    struct Shard;   // defined in the .cpp (contains List + Entry*)

    static uint64_t entry_size(uint32_t pages) {
        return static_cast<uint64_t>(pages) * kPageSize;
    }
    Shard& shard_for(PageId page);
    /// Offset-aware entry pointer (pins may target ALIAS keys — leaf starts
    /// inside a multi-leaf run fill — whose data begins mid-buffer).
    static uint8_t* entry_ptr(Entry* e, PageId page);
    /// Hit-path bookkeeping + SLRU promotion; caller holds the shard lock.
    void hit_locked(Shard& s, Entry* e, PageId page);
    /// Erase every key of `e` from the shard map; caller holds the lock.
    static void erase_keys(Shard& s, Entry* e);
    Entry* new_entry(Shard& s, PageId page, uint32_t pages);  // buf + fill
    static void maybe_delete(Entry* e);
    static void maybe_delete_locked(Entry* e);  // caller holds owner mu
    /// Retire + free a fill that was never exposed to a caller (lost an
    /// insert race / refused for size). Caller holds the shard lock; the
    /// entry has refs==0.
    static void drop_filled(Entry* e);
    static void drop_entry(Entry* e);           // retire + maybe deferred free

    uint64_t capacity_bytes_;
    LeafFiller& filler_;
    std::unique_ptr<FrequencySketch[]> sketches_;  // one per shard
    std::vector<std::unique_ptr<Shard>> shards_;

    /// Single-flight fill gate: stripe mutexes indexed by a hash of the
    /// page. Lock order: stripe BEFORE shard lock, never the reverse.
    static constexpr uint32_t kFillStripes = 1024;
    std::unique_ptr<Mutex[]> fill_stripes_;
    uint32_t fill_stripe(PageId page) const {
        return static_cast<uint32_t>((page * 0x9E3779B97F4A7C15ull) >> 58)
               % kFillStripes;
    }

    // Cache-wide counters (relaxed; aggregated from pin/unpin/invalidate).
    mutable std::atomic<uint64_t> hits_{0};
    mutable std::atomic<uint64_t> misses_{0};
    mutable std::atomic<uint64_t> bytes_filled_{0};
    mutable std::atomic<uint64_t> evictions_{0};
    mutable std::atomic<uint64_t> rejections_{0};
};

}  // namespace sextant::tree
