#include "io/io_stats.hpp"

namespace sextant::io {

namespace {
void bump(std::atomic<uint64_t>& a, uint64_t v,
              std::memory_order mo = std::memory_order_relaxed) noexcept {
    a.fetch_add(v, mo);
}
}  // namespace

void IoStats::record_read(uint64_t requests, uint64_t bytes, uint64_t short_count,
                          uint64_t ns) noexcept {
    bump(read_ops_, 1);
    bump(read_requests_, requests);
    bump(read_bytes_, bytes);
    bump(read_short_, short_count);
    bump(read_lat_[lat_bucket(ns)], 1);
}

void IoStats::record_write(uint64_t bytes, uint64_t ns) noexcept {
    bump(write_ops_, 1);
    bump(write_bytes_, bytes);
    bump(write_lat_[lat_bucket(ns)], 1);
}

void IoStats::in_flight_enter() noexcept {
    const uint64_t now = in_flight_.fetch_add(1, std::memory_order_acq_rel) + 1;
    uint64_t mx = in_flight_max_.load(std::memory_order_relaxed);
    while (now > mx && !in_flight_max_.compare_exchange_weak(mx, now, std::memory_order_relaxed)) {}
}

void IoStats::in_flight_exit() noexcept { in_flight_.fetch_sub(1, std::memory_order_acq_rel); }

void IoStats::set_zfs(const ZfsIoStats& s) noexcept {
    zfs_direct_bytes_.store(s.direct_read_bytes, std::memory_order_relaxed);
    zfs_direct_count_.store(s.direct_read_count, std::memory_order_relaxed);
    zfs_arc_bytes_.store(s.arc_read_bytes, std::memory_order_relaxed);
    zfs_cached_.store(s.cached_bytes, std::memory_order_relaxed);
    zfs_valid_.store(s.valid, std::memory_order_release);
}

IoStatsSnapshot IoStats::snapshot() const noexcept {
    IoStatsSnapshot s;
    s.read_ops = read_ops_.load(std::memory_order_relaxed);
    s.read_requests = read_requests_.load(std::memory_order_relaxed);
    s.read_bytes = read_bytes_.load(std::memory_order_relaxed);
    s.read_short = read_short_.load(std::memory_order_relaxed);
    s.write_ops = write_ops_.load(std::memory_order_relaxed);
    s.write_bytes = write_bytes_.load(std::memory_order_relaxed);
    s.over_read_bytes = over_read_.load(std::memory_order_relaxed);
    s.in_flight_now = in_flight_.load(std::memory_order_relaxed);
    s.in_flight_max = in_flight_max_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < kLatBuckets; ++i) {
        s.read_lat_ns[i] = read_lat_[i].load(std::memory_order_relaxed);
        s.write_lat_ns[i] = write_lat_[i].load(std::memory_order_relaxed);
    }
    s.zfs.direct_read_bytes = zfs_direct_bytes_.load(std::memory_order_relaxed);
    s.zfs.direct_read_count = zfs_direct_count_.load(std::memory_order_relaxed);
    s.zfs.arc_read_bytes = zfs_arc_bytes_.load(std::memory_order_relaxed);
    s.zfs.cached_bytes = zfs_cached_.load(std::memory_order_relaxed);
    s.zfs.valid = zfs_valid_.load(std::memory_order_acquire);
    return s;
}

}  // namespace sextant::io
