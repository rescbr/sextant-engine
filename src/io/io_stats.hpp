#pragma once

/// @file io_stats.hpp
/// Bytes, latency histogram (log2 buckets of nanoseconds) and in-flight
/// counters. Record from engine threads, read from anywhere.

#include "io/zfs_iostats.hpp"

#include <array>
#include <atomic>
#include <cstdint>

namespace sextant::io {

inline constexpr size_t kLatBuckets = 64;  ///< bucket i = latency 2^i .. 2^(i+1) ns

struct IoStatsSnapshot {
    uint64_t read_ops = 0;         ///< preadv calls
    uint64_t read_requests = 0;    ///< ReadReqs served
    uint64_t read_bytes = 0;       ///< bytes requested
    uint64_t read_short = 0;       ///< requests that came back short (EOF)
    uint64_t write_ops = 0;
    uint64_t write_bytes = 0;
    uint64_t over_read_bytes = 0;   ///< gap bytes read to coalesce nearby ranges
    uint64_t in_flight_now = 0;
    uint64_t in_flight_max = 0;    ///< high-water mark since start
    std::array<uint64_t, kLatBuckets> read_lat_ns{};
    std::array<uint64_t, kLatBuckets> write_lat_ns{};
    ZfsIoStats zfs;                ///< last sample (all zero if never sampled)
};

/// Histogram index for a latency in nanoseconds (saturating).
inline size_t lat_bucket(uint64_t ns) noexcept {
    size_t b = 0;
    while (b + 1 < kLatBuckets && (ns >> (b + 1)) != 0) ++b;
    return b;
}

class IoStats {
public:
    void record_read(uint64_t requests, uint64_t bytes, uint64_t short_count,
                     uint64_t ns) noexcept;
    void record_write(uint64_t bytes, uint64_t ns) noexcept;
    void in_flight_enter() noexcept;
    void in_flight_exit() noexcept;
    void record_over_read(uint64_t bytes) noexcept {
        over_read_.fetch_add(bytes, std::memory_order_relaxed);
    }
    /// Last ZFS sample (per-field atomics: the struct is too large for a
    /// lock-free std::atomic<ZfsIoStats>).
    void set_zfs(const ZfsIoStats& s) noexcept;

    IoStatsSnapshot snapshot() const noexcept;

private:
    std::atomic<uint64_t> read_ops_{0}, read_requests_{0}, read_bytes_{0}, read_short_{0};
    std::atomic<uint64_t> write_ops_{0}, write_bytes_{0}, over_read_{0};
    std::array<std::atomic<uint64_t>, kLatBuckets> read_lat_{};
    std::array<std::atomic<uint64_t>, kLatBuckets> write_lat_{};
    std::atomic<uint64_t> in_flight_{0};
    std::atomic<uint64_t> in_flight_max_{0};
    std::atomic<uint64_t> zfs_direct_bytes_{0}, zfs_direct_count_{0}, zfs_arc_bytes_{0},
                          zfs_cached_{0};
    std::atomic<bool> zfs_valid_{false};
};

}  // namespace sextant::io
