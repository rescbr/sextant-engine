#include <gtest/gtest.h>

#include "io/io_stats.hpp"

namespace sextant::io {
namespace {

TEST(IoIoStats, LatencyBucketsAreLog2) {
    EXPECT_EQ(0u, lat_bucket(0));
    EXPECT_EQ(0u, lat_bucket(1));
    EXPECT_EQ(1u, lat_bucket(2));
    EXPECT_EQ(1u, lat_bucket(3));
    EXPECT_EQ(2u, lat_bucket(4));
    EXPECT_EQ(20u, lat_bucket(1u << 20));       // 2^20 ns -> bucket 20
    EXPECT_EQ(kLatBuckets - 1, lat_bucket(UINT64_MAX));
}

TEST(IoIoStats, CountersAndHistogram) {
    IoStats s;
    s.record_read(3, 12288, 1, 100);  // ns -> bucket 6 (64..127)
    s.record_read(1, 4096, 0, 5);
    s.record_write(8192, 70000);      // bucket 16
    IoStatsSnapshot snap = s.snapshot();
    EXPECT_EQ(2u, snap.read_ops);
    EXPECT_EQ(4u, snap.read_requests);
    EXPECT_EQ(16384u, snap.read_bytes);
    EXPECT_EQ(1u, snap.read_short);
    EXPECT_EQ(1u, snap.write_ops);
    EXPECT_EQ(8192u, snap.write_bytes);
    EXPECT_EQ(1u, snap.read_lat_ns[6]);
    EXPECT_EQ(1u, snap.read_lat_ns[2]);
    EXPECT_EQ(0u, snap.read_lat_ns[5]);
    EXPECT_EQ(1u, snap.write_lat_ns[16]);
}

TEST(IoIoStats, InFlightHighWaterMark) {
    IoStats s;
    s.in_flight_enter();
    s.in_flight_enter();
    EXPECT_EQ(2u, s.snapshot().in_flight_max);
    EXPECT_EQ(2u, s.snapshot().in_flight_now);
    s.in_flight_exit();
    s.in_flight_exit();
    s.in_flight_enter();
    EXPECT_EQ(2u, s.snapshot().in_flight_max);  // unchanged
    EXPECT_EQ(1u, s.snapshot().in_flight_now);
}

TEST(IoIoStats, ZfsSampleIsCarried) {
    IoStats s;
    ZfsIoStats z;
    z.direct_read_bytes = 42;
    z.valid = true;
    s.set_zfs(z);
    EXPECT_TRUE(s.snapshot().zfs.valid);
    EXPECT_EQ(42u, s.snapshot().zfs.direct_read_bytes);
}

}  // namespace
}  // namespace sextant::io
