#pragma once

/// @file read_req.hpp
/// Read requests and completions.
///
/// Contract of a ReadReq: offset % read_align == 0, len % read_align == 0,
/// len > 0, the request ends at most at the end of the file's last page
/// (the tail page completes short: bytes < len), dst->size() >= len and
/// dst->data() aligned to read_align. Violations throw at submit (InvalidParam).

#include "io/buffer.hpp"

#include <cstdint>
#include <span>

namespace sextant::io {

struct ReadReq {
    uint64_t offset;   ///< file offset, page aligned
    uint32_t len;      ///< bytes to read into dst, page multiple
    Buf* dst;          ///< caller-owned handle; must stay alive until completion
};

struct ReadDone {
    uint64_t offset;   ///< of the request
    Buf* dst;          ///< of the request
    uint32_t bytes;    ///< bytes actually read (== len unless EOF: short read)
};

using ReadReqs = std::span<const ReadReq>;
using ReadDones = std::span<ReadDone>;

}  // namespace sextant::io
