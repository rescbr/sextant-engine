#pragma once

/// @file aligned_alloc.hpp
/// Page-aligned allocation for O_DIRECT buffers (revived from
/// src/storage/direct_io.hpp). Buffers handed to the kernel must be aligned
/// to the device's logical block size; 4 KiB covers what we support.

#include <cstddef>
#include <cstdint>

namespace sextant::io {

/// Page size of this machine (sysconf; 4096 if unavailable).
uint32_t page_size();

/// posix_memalign; throws OutOfMemory. Pair with aligned_free().
void* aligned_alloc(size_t alignment, size_t size);
void aligned_free(void* ptr) noexcept;

/// Move-only RAII owner of an aligned allocation.
class AlignedBuf {
public:
    AlignedBuf() noexcept = default;
    AlignedBuf(size_t alignment, size_t size);
    ~AlignedBuf() { reset(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept;
    AlignedBuf& operator=(AlignedBuf&& o) noexcept;

    void* get() noexcept { return ptr_; }
    const void* get() const noexcept { return ptr_; }
    std::byte* bytes() noexcept { return static_cast<std::byte*>(ptr_); }
    size_t size() const noexcept { return size_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    /// Hand the raw pointer to another owner; this becomes empty.
    void* release() noexcept;
    void reset() noexcept;

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

}  // namespace sextant::io
