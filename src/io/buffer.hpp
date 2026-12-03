#pragma once

/// @file buffer.hpp
/// `Buf`: refcounted handle over aligned pool memory. It is the only memory
/// that holds file bytes in the direct path.
///
/// Lifetime: a Buf IS a pin. Copies increment the refcount, destruction
/// decrements it; the last handle retires the block to the pool, which
/// reclaims it at the next BufferPool::quiesce() (deferred free, safe for
/// lock-free readers that pin before the next quiesce). `data()` stays valid
/// for every handle copy; interior pointers are valid while any handle lives.

#include <cstddef>
#include <cstdint>

namespace sextant::io {

class BufferPool;
struct BufControl;

class Buf {
public:
    Buf() noexcept = default;
    Buf(const Buf& o) noexcept : ctl_(o.ctl_), size_(o.size_) { attach(); }
    /// By-value assignment: covers copy and move (swap with a temporary).
    Buf& operator=(Buf o) noexcept { swap(o); return *this; }
    Buf(Buf&& o) noexcept : Buf() { swap(o); }
    ~Buf() { unpin(); }

    std::byte* data() const noexcept;
    /// Logical size (bytes requested, or set by resize()); <= capacity().
    uint32_t size() const noexcept { return size_; }
    uint32_t capacity() const noexcept;
    /// Set the logical size (<= capacity); e.g. after a short read.
    void resize(uint32_t n) noexcept { size_ = n; }
    explicit operator bool() const noexcept { return ctl_ != nullptr; }

    /// Another handle (pin) on the same block; empty for an empty Buf.
    [[nodiscard]] Buf pin() const noexcept { return Buf(*this); }
    /// Interior view [off, off+len) of this block: a pin on the same block
    /// whose data() is base + off. Lets one read group land in one block
    /// while every member keeps its own handle (off must keep data()
    /// read-aligned for use as a ReadReq::dst).
    [[nodiscard]] Buf slice(uint32_t off, uint32_t len) const noexcept {
        Buf s(*this);
        s.off_ += off;
        s.size_ = len;
        return s;
    }
    /// Byte offset of data() inside the block.
    uint32_t offset() const noexcept { return off_; }
    /// Drop this handle; empties *this. The last handle retires the block.
    void unpin() noexcept;

    void swap(Buf& o) noexcept;

private:
    friend class BufferPool;
    void attach() noexcept;

    BufControl* ctl_ = nullptr;
    uint32_t size_ = 0;
    uint32_t off_ = 0;   // interior view offset (slice)
};

inline void swap(Buf& a, Buf& b) noexcept { a.swap(b); }

}  // namespace sextant::io
