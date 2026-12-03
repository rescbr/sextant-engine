#include "io/write_seq.hpp"

#include "io/engine.hpp"
#include "io/io_error.hpp"

#include <cstring>

namespace sextant::io {

WriteSeq::WriteSeq(Engine& engine, uint64_t start_offset)
    : engine_(engine), unit_(engine.unit()), stage_(engine.pool().allocate(engine.unit())),
      offset_(start_offset), dirty_(start_offset) {
    if (start_offset % unit_ != 0) {
        throw align_error("WriteSeq: start offset " + std::to_string(start_offset) +
                          " must be a multiple of the unit " + std::to_string(unit_));
    }
}

void WriteSeq::write(const void* p, size_t n) {
    const std::byte* src = static_cast<const std::byte*>(p);
    while (n > 0) {
        const size_t space = unit_ - fill_;
        const size_t c = n < space ? n : space;
        std::memcpy(stage_.data() + fill_, src, c);
        fill_ += static_cast<uint32_t>(c);
        src += c;
        n -= c;
        offset_ += c;
        if (fill_ == unit_) emit_full_units();
    }
}

void WriteSeq::emit_full_units() {
    if (fill_ == 0) return;
    engine_.write_seq(dirty_, std::span<const std::byte>(stage_.data(), unit_));
    dirty_ += unit_;
    fill_ = 0;
}

void WriteSeq::flush() {
    if (fill_ == 0) return;
    // Zero padding keeps the tail write a whole unit (direct on ZFS).
    std::memset(stage_.data() + fill_, 0, unit_ - fill_);
    fill_ = unit_;
    emit_full_units();
}

}  // namespace sextant::io
