#include "io/buffer.hpp"

#include "io/buffer_pool.hpp"
#include "io/detail.hpp"

#include <utility>

namespace sextant::io {

std::byte* Buf::data() const noexcept { return ctl_ ? ctl_->data + off_ : nullptr; }

uint32_t Buf::capacity() const noexcept { return ctl_ ? ctl_->capacity : 0; }

void Buf::attach() noexcept {
    if (ctl_) ctl_->refs.fetch_add(1, std::memory_order_acq_rel);
}

void Buf::unpin() noexcept {
    BufControl* c = ctl_;
    ctl_ = nullptr;
    size_ = 0;
    off_ = 0;
    // Old value 1 -> this was the last handle; the block is retired, not
    // freed: quiesce() re-checks refs before reuse (see detail.hpp).
    if (c && c->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        c->pool->retire(c);
    }
}

void Buf::swap(Buf& o) noexcept {
    std::swap(ctl_, o.ctl_);
    std::swap(size_, o.size_);
    std::swap(off_, o.off_);
}

}  // namespace sextant::io
