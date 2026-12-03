#pragma once

/// @file scheduler.hpp
/// Pure read scheduling: validate -> coalesce -> offset order -> bounded
/// issue. No syscalls live here, so every rule is unit-testable.

#include "io/read_req.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sextant::io {

/// A set of requests issued with ONE syscall. Non-empty, offsets ascending,
/// each request starts at most `coalesce_gap` bytes after the previous one
/// ends, at most `max_iov` members.
///
/// Contiguous runs are one preadv over the destination buffers. Runs with
/// gaps are one pread into a scratch buffer (the gap bytes are over-read)
/// followed by a copy per request: ZFS 2.3 fills a gappy iovec array as if
/// the file range were contiguous (verified on kernel 6.18), so a gappy
/// preadv would deliver wrong pages.
struct Run {
    std::vector<ReadReq> reqs;
    uint64_t offset() const noexcept { return reqs.front().offset; }
    uint64_t end() const noexcept;
    size_t bytes() const noexcept;          ///< requested bytes (no gaps)
    uint64_t span() const noexcept { return end() - offset(); }
    bool contiguous() const noexcept { return bytes() == span(); }
};

/// Throws InvalidParam (align_error) on any contract violation (see
/// read_req.hpp) or on overlapping requests. `file_size` bounds the reads.
void validate(ReadReqs reqs, uint32_t read_align, uint64_t file_size);

/// Sorts by offset and merges nearby ranges into runs. `max_iov` is the
/// iovec limit of one syscall (IOV_MAX); `coalesce_gap` = 0 merges adjacent
/// ranges only (no over-read).
std::vector<Run> schedule(ReadReqs reqs, uint64_t coalesce_gap, size_t max_iov);

/// Per-group in-flight budget. The engine acquires before issuing a run and
/// releases when the run completes.
class FlightCap {
public:
    explicit FlightCap(uint32_t cap) noexcept : cap_(cap ? cap : 1) {}
    bool try_acquire() noexcept {
        if (live_ >= cap_) return false;
        ++live_;
        return true;
    }
    void release() noexcept { if (live_ > 0) --live_; }
    uint32_t live() const noexcept { return live_; }
    uint32_t cap() const noexcept { return cap_; }

private:
    uint32_t cap_;
    uint32_t live_ = 0;
};

}  // namespace sextant::io
