#pragma once

/// @file write_seq.hpp
/// Sequential aligned writer for segment/journal/dump output. Copies into a
/// pooled unit-sized staging buffer and emits whole units through the
/// engine; the tail is zero-padded to the unit on flush() (the padded write
/// stays direct; the alternative, a short write, would go through the ARC
/// on ZFS).

#include "io/buffer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace sextant::io {

class Engine;

class WriteSeq {
public:
    /// Stream starts at `start_offset`, which must be unit aligned.
    WriteSeq(Engine& engine, uint64_t start_offset);
    ~WriteSeq() = default;

    WriteSeq(const WriteSeq&) = delete;
    WriteSeq& operator=(const WriteSeq&) = delete;

    void write(const void* p, size_t n);
    void write(std::span<const std::byte> b) { write(b.data(), b.size()); }

    /// Emit the buffered tail, zero padded to the unit. Idempotent.
    void flush();

    /// Unpadded position of the next byte (offset of the end of the stream).
    uint64_t offset() const noexcept { return offset_; }
    /// Bytes buffered, not yet written.
    uint32_t buffered() const noexcept { return fill_; }

private:
    void emit_full_units();

    Engine& engine_;
    const uint32_t unit_;
    Buf stage_;
    uint64_t offset_;   ///< stream position (unpadded)
    uint64_t dirty_;    ///< file offset of stage_[0]
    uint32_t fill_ = 0;
};

}  // namespace sextant::io
