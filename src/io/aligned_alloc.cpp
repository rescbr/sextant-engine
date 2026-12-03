#include "io/aligned_alloc.hpp"

#include "io/io_error.hpp"

#include <cstdlib>
#include <unistd.h>

namespace sextant::io {

uint32_t page_size() {
    long p = ::sysconf(_SC_PAGESIZE);
    return p > 0 ? static_cast<uint32_t>(p) : 4096u;
}

void* aligned_alloc(size_t alignment, size_t size) {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, alignment, size) != 0 || ptr == nullptr) {
        throw Error(ErrorCode::OutOfMemory,
                    "aligned_alloc: posix_memalign failed for " +
                        std::to_string(size) + " bytes; free memory and retry");
    }
    return ptr;
}

void aligned_free(void* ptr) noexcept { ::free(ptr); }

AlignedBuf::AlignedBuf(size_t alignment, size_t size)
    : ptr_(aligned_alloc(alignment, size)), size_(size) {}

AlignedBuf::AlignedBuf(AlignedBuf&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
}

AlignedBuf& AlignedBuf::operator=(AlignedBuf&& o) noexcept {
    if (this != &o) {
        reset();
        ptr_ = o.ptr_;
        size_ = o.size_;
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

void* AlignedBuf::release() noexcept {
    void* p = ptr_;
    ptr_ = nullptr;
    size_ = 0;
    return p;
}

void AlignedBuf::reset() noexcept {
    if (ptr_) aligned_free(ptr_);
    ptr_ = nullptr;
    size_ = 0;
}

}  // namespace sextant::io
