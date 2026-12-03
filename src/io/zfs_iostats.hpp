#pragma once

/// @file zfs_iostats.hpp
/// Verification that data reads bypass the ARC: Linux-only sampler of
/// /proc/spl/kstat/zfs/<pool>/iostats plus `Cached` from /proc/meminfo.
/// No-op (valid == false) on non-Linux or when the pool does not exist.

#include <cstdint>
#include <string>
#include <string_view>

namespace sextant::io {

struct ZfsIoStats {
    uint64_t direct_read_bytes = 0;
    uint64_t direct_read_count = 0;
    uint64_t arc_read_bytes = 0;
    uint64_t cached_bytes = 0;     ///< /proc/meminfo Cached (kB * 1024)
    bool valid = false;            ///< all counters were read
};

/// b - a (counters are monotonic; a later reset clamps to 0).
ZfsIoStats zfs_delta(const ZfsIoStats& a, const ZfsIoStats& b) noexcept;

/// Parse a kstat iostats file (as text). Pure, fixture-testable.
bool parse_kstat_iostats(std::string_view text, ZfsIoStats& out) noexcept;
/// Parse `Cached:` out of /proc/meminfo text (kB -> bytes).
bool parse_meminfo_cached(std::string_view text, uint64_t& cached_bytes) noexcept;

class ZfsIoSampler {
public:
    explicit ZfsIoSampler(std::string pool) : pool_(std::move(pool)) {}

    /// Reads both files; out.valid is false (and out untouched otherwise)
    /// if the pool is empty, the files are missing or unparseable.
    bool sample(ZfsIoStats& out) const noexcept;

    const std::string& pool() const noexcept { return pool_; }

private:
    std::string pool_;
};

}  // namespace sextant::io
