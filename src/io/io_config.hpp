#pragma once

/// @file io_config.hpp
/// Tunables for the `sextant::io` access layer (see docs/io-access-layer.md).

#include <cstdint>
#include <string>

namespace sextant::io {

enum class EngineChoice {
    Auto,   ///< resolves to Sync in this plan (io_uring deferred)
    Sync,   ///< SyncPreadEngine: preadv issued on the calling threads
};

enum class IopollMode {
    Auto,   ///< enabled only if the NVMe device exposes poll queues
    Off,
};

struct IoConfig {
    EngineChoice engine = EngineChoice::Auto;

    /// I/O unit in bytes: every write offset/length must be a multiple of it.
    /// 0 = detect (page size on non-ZFS; max(page, recordsize) on ZFS; see
    /// unit_detect.hpp). A non-zero value must be a power of two >= page size.
    uint32_t unit_override = 0;

    /// Max in-flight read runs per calling-thread group (queue depth).
    uint32_t max_in_flight = 8;

    /// Ranges whose gap is <= this many bytes are issued as ONE syscall (the
    /// gap is over-read into a scratch buffer; see scheduler.hpp). 0 = only
    /// adjacent ranges are merged, no over-read.
    uint32_t coalesce_gap = 64 * 1024;

    /// Upper bound on memory the pool RETAINS as free buffers. Live buffers
    /// are never refused; only recycling is capped.
    uint64_t pool_bytes = 1ull << 30;

    IopollMode iopoll = IopollMode::Auto;

    /// ZFS pool for the iostats sampler ("" = derive from the file's mount).
    std::string zfs_pool;

    /// Unit assumed on ZFS when the recordsize cannot be detected (no
    /// <sys/zfs_ioctl.h> at build time, or the ioctl is not permitted).
    uint32_t zfs_default_unit = 1u << 20;
};

}  // namespace sextant::io
