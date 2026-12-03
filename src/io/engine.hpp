#pragma once

/// @file engine.hpp
/// The access-layer entry point. The Engine owns every syscall of the data
/// path: nothing above it calls pread/pwrite/mmap/fadvise/fsync.
///
/// Read path (async-shaped so an io_uring engine can slot in later):
///     auto e = open_engine(path, OpenMode::ReadOnly, cfg);
///     std::vector<ReadReq> reqs;  ...   // dst = pooled Bufs, page aligned
///     e->submit(reqs);                 // validate, coalesce, issue up to QD
///     ReadDone done[N];
///     for (size_t n = e->reap(N, done); n > 0; n = e->reap(N, done)) { ... }
///     e->wait_all();                   // also quiesces the pool
/// Each calling thread is its own group: a thread only reaps what it submitted.
///
/// Write path: write_seq() for whole aligned units, WriteSeq for streams.

#include "io/buffer_pool.hpp"
#include "io/direct_file.hpp"
#include "io/io_config.hpp"
#include "io/io_stats.hpp"
#include "io/read_req.hpp"

#include <memory>
#include <span>

namespace sextant::io {

struct UnitInfo;

class Engine {
public:
    virtual ~Engine() = default;

    /// Write alignment (bytes): offsets and lengths of write_seq must be
    /// multiples of it; pool size classes are k * unit.
    virtual uint32_t unit() const noexcept = 0;
    /// Read alignment: offsets, lengths and dst->data() must be multiples.
    virtual uint32_t read_align() const noexcept = 0;
    virtual const UnitInfo& unit_info() const noexcept = 0;

    /// Validate (throws InvalidParam), coalesce and issue while the group's
    /// in-flight budget allows. Completed runs queue until reap().
    virtual void submit(ReadReqs reqs) = 0;
    /// Issue more, then move up to `max` completions to `out`. Returns how
    /// many; 0 means nothing completed and nothing is pending.
    virtual size_t reap(size_t max, ReadDones out) = 0;
    /// Issue everything still pending (completions stay queued for reap).
    /// Also quiesces the pool: no Buf is reused across this point.
    virtual void wait_all() = 0;

    /// Aligned unit write; throws InvalidParam on misalignment, on a
    /// read-only engine, or when offset + bytes crosses the file end.
    virtual void write_seq(uint64_t offset, std::span<const std::byte> bytes) = 0;
    virtual void sync() = 0;

    virtual BufferPool& pool() noexcept = 0;
    virtual IoStatsSnapshot stats() const noexcept = 0;
    /// Refresh the ZFS counters in stats() (see zfs_iostats.hpp).
    virtual void sample_zfs() noexcept = 0;
};

/// Opens the file O_DIRECT and detects the unit. Throws IoError when the
/// filesystem rejects O_DIRECT (tmpfs), InvalidParam for a bad override.
std::unique_ptr<Engine> open_engine(const std::string& path, OpenMode mode,
                                    const IoConfig& cfg = {});

}  // namespace sextant::io
