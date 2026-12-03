#pragma once

/// @file detail.hpp
/// Internals shared between the translation units of src/io. Not part of
/// the caller-facing surface; do not include outside src/io.

#include <atomic>
#include <cstdint>

namespace sextant::io {

class BufferPool;

/// Number of pooled size classes: class k holds unit << k bytes.
inline constexpr uint32_t kNumClasses = 12;
inline constexpr uint32_t kNoClass = 0xFFFFFFFFu;

/// Control block of a Buf. Refcount discipline (same as LeafExtentCache
/// entries): pin() = fetch_add(1, acq_rel); the unpin that observes the old
/// value 1 retires the block. A block with refs == 0 sits in a retire list
/// and is only reused/freed by BufferPool::quiesce(), which re-checks refs,
/// so a lock-free reader that resurrects a block (0 -> 1) before quiesce
/// keeps a valid buffer.
struct BufControl {
    std::atomic<uint32_t> refs{0};
    BufferPool* pool = nullptr;   ///< nullptr = unpooled, freed on quiesce
    std::byte* data = nullptr;
    uint32_t capacity = 0;        ///< class size (allocation size)
    uint32_t cls = kNoClass;
};

}  // namespace sextant::io
