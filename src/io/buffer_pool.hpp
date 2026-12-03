#pragma once

/// @file buffer_pool.hpp
/// Pool of aligned buffers in size classes k * unit (k = 2^i), with a
/// per-thread fast path and a shared arena.
///
/// Layout per block: [BufControl][data]. Blocks are page-aligned and are the
/// only memory that ever receives O_DIRECT reads.
///
/// Thread safety: allocate/unpin/quiesce are all thread safe. quiesce() must
/// be called only when no lock-free reader can hold an unpinned reference
/// (the engine calls it at wait_all()); a thread only reclaims what its own
/// threads retired, so callers quiesce on their own thread.
///
/// Destruction: every Buf must be released before the pool dies.

#include "io/buffer.hpp"
#include "io/detail.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace sextant::io {

class BufferPool {
public:
    struct Stats {
        uint64_t allocated_total = 0;   ///< blocks handed out since start
        uint64_t live_buffers = 0;       ///< currently pinned
        uint64_t retained_bytes = 0;     ///< free memory held for reuse
        uint64_t budget_bytes = 0;
        uint64_t retired_buffers = 0;    ///< dropped, awaiting quiesce()
        uint64_t quiesce_count = 0;
    };

    /// `unit` (power of two >= page) is the smallest class; `alignment` is
    /// the memory alignment O_DIRECT requires (page size on ZFS).
    BufferPool(uint32_t unit, uint64_t budget_bytes, uint32_t alignment);
    ~BufferPool();

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    /// Acquire a buffer with capacity >= bytes (rounded up to its class).
    /// size() == bytes, refcount 1. Requests above the largest class get an
    /// unpooled aligned allocation.
    Buf allocate(uint32_t bytes);

    /// Reclaim retired blocks into this thread's free lists (deferred free).
    /// Blocks beyond `budget_bytes` of retained memory are released.
    void quiesce();
    /// Like quiesce(), but reclaimed blocks go to the SHARED arena so the
    /// next allocation on any thread (e.g. a reader thread feeding the
    /// thread that released the block) reuses them instead of growing the
    /// heap: without it a producer/consumer pair churns one fresh
    /// page-aligned allocation per buffer.
    void quiesce_shared();

    uint32_t unit() const noexcept { return unit_; }
    uint32_t alignment() const noexcept { return alignment_; }
    Stats stats() const;

private:
    friend class Buf;
    struct Class {
        uint32_t size = 0;
        std::vector<BufControl*> free;  ///< shared arena, guarded by mu_
    };

    /// Last handle dropped: move the block to this thread's retire list.
    void retire(BufControl* c) noexcept;
    uint32_t class_index(uint32_t bytes) const noexcept;
    BufControl* new_block(uint32_t cls, uint32_t bytes);
    /// Per-thread state (free lists + retire list). Owned by the pool.
    struct Local;
    Local& local();
    /// Refill l's free list of class `cls` from the shared arena.
    void refill(Local& l, uint32_t cls);
    void flush_retired(Local& l);
    void free_block(BufControl* c) noexcept;
    static void drain(std::vector<BufControl*>& v);
    /// Thread-local slot holding this thread's Local* (no destructor).
    static Local*& tls();

    const uint32_t unit_;
    const uint32_t alignment_;
    const uint64_t budget_;
    const uint64_t owner_;           ///< identity for the thread-local slot

    mutable std::mutex mu_;
    std::vector<std::unique_ptr<Local>> locals_;  ///< one per calling thread
    Class classes_[kNumClasses];
    std::vector<BufControl*> retired_;            ///< shared retire queue

    std::atomic<uint64_t> retained_{0};
    std::atomic<uint64_t> allocated_{0};
    std::atomic<uint64_t> live_{0};
    std::atomic<uint64_t> retired_count_{0};
    std::atomic<uint64_t> quiesces_{0};
};

}  // namespace sextant::io
