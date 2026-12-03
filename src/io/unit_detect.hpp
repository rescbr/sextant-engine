#pragma once

/// @file unit_detect.hpp
/// Detection of the I/O unit: max(page size, ZFS recordsize).
///
/// Rule (Linux): writes must be offset/length aligned to `unit`; reads to
/// the page size. On ZFS an unaligned write tail goes through the ARC, and
/// a file that anyone mmap'd has all its direct requests turned buffered.
///   - non-ZFS: unit = page size.
///   - ZFS, recordsize detected: unit = max(page, recordsize).
///   - ZFS, recordsize unknown (no <sys/zfs_ioctl.h> at build time, or the
///     ioctl is not permitted): unit = IoConfig::zfs_default_unit (1 MiB).
///   - IoConfig::unit_override (power of two >= page) wins over all of it.

#include "io/io_config.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace sextant::io {

struct UnitInfo {
    uint32_t page_size = 0;
    uint32_t dio_align = 0;      ///< statx STATX_DIO_ALIGN memory alignment
    bool is_zfs = false;
    bool recordsize_known = false;
    uint32_t recordsize = 0;     ///< ZFS only, when known
    uint32_t unit = 0;           ///< write alignment (max(page, recordsize))
    std::string fs_source;       ///< mount source (dataset) or ""
    std::string note;            ///< how `unit` was obtained (diagnostics)
};

/// Pure merge of the detected facts with the config (unit-testable).
uint32_t compute_unit(uint32_t page, bool is_zfs, bool recordsize_known,
                      uint32_t recordsize, uint32_t override_unit,
                      uint32_t zfs_default_unit);

/// Detect from an open fd. `path` is used to find the ZFS dataset name.
/// Never fails on an unsupported probe; falls back per the rule above.
UnitInfo detect_unit(int fd, const std::string& path, const IoConfig& cfg);

/// /proc/self/mountinfo lookup: source of the longest mount point that is a
/// path prefix of `abs_path`. Pure (text in) so it is unit-testable.
bool mountinfo_lookup(std::string_view mountinfo, const std::string& abs_path,
                      std::string& source);

/// ZFS pool of a mount source ("pool/dataset" -> "pool"); "" if not ZFS-like.
std::string pool_from_source(const std::string& source);

}  // namespace sextant::io
