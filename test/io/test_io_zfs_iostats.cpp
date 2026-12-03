#include <gtest/gtest.h>

#include "io/zfs_iostats.hpp"

#include <filesystem>
#include <string>

namespace sextant::io {
namespace {

const char* kFixture =
    "84 1 0x01 26 7072 2408934301 1473919486290125\n"
    "name                            type data\n"
    "arc_read_count                  4    190686552\n"
    "arc_read_bytes                  4    130222746348032\n"
    "direct_read_count               4    936\n"
    "direct_read_bytes               4    244711424\n"
    "unmatched                       4    1\n";

TEST(IoZfsIostats, ParsesKstatFixture) {
    ZfsIoStats s;
    ASSERT_TRUE(parse_kstat_iostats(kFixture, s));
    EXPECT_EQ(244711424u, s.direct_read_bytes);
    EXPECT_EQ(936u, s.direct_read_count);
    EXPECT_EQ(130222746348032ull, s.arc_read_bytes);
}

TEST(IoZfsIostats, MissingCounterIsInvalid) {
    ZfsIoStats s;
    EXPECT_FALSE(parse_kstat_iostats("name type data\ndirect_read_bytes 4 1\n", s));
    EXPECT_FALSE(parse_kstat_iostats("", s));
}

TEST(IoZfsIostats, ParsesMeminfoCached) {
    uint64_t cached = 0;
    ASSERT_TRUE(parse_meminfo_cached("MemTotal:       32712240 kB\nMemFree:         123456 kB\n"
                                     "Cached:          36791724 kB\nSwapCached:       0 kB\n", cached));
    EXPECT_EQ(36791724ull * 1024, cached);
    EXPECT_FALSE(parse_meminfo_cached("MemTotal: 1 kB\n", cached));
    // "SwapCached:" must not be mistaken for "Cached:".
    EXPECT_FALSE(parse_meminfo_cached("SwapCached: 5 kB\n", cached));
}

TEST(IoZfsIostats, DeltaClampsAtZero) {
    ZfsIoStats a, b;
    a.valid = b.valid = true;
    a.direct_read_bytes = 100;
    b.direct_read_bytes = 150;
    a.arc_read_bytes = 10;  // counter went backwards (pool reimported)
    const ZfsIoStats d = zfs_delta(a, b);
    EXPECT_EQ(50u, d.direct_read_bytes);
    EXPECT_EQ(0u, d.arc_read_bytes);
    EXPECT_TRUE(d.valid);
}

TEST(IoZfsIostats, LiveSampler) {
    const std::string root = "/proc/spl/kstat/zfs";
    if (!std::filesystem::is_directory(root)) GTEST_SKIP() << "no ZFS on this box";
    std::string pool;
    for (const auto& e : std::filesystem::directory_iterator(root)) {
        if (e.is_directory()) pool = e.path().filename().string();  // a pool: directories only
    }
    if (pool.empty()) GTEST_SKIP() << "no ZFS pools";
    ZfsIoStats s;
    ASSERT_TRUE(ZfsIoSampler(pool).sample(s)) << pool;
    EXPECT_TRUE(s.valid);
    EXPECT_GT(s.cached_bytes, 0u);
    ZfsIoStats none;
    EXPECT_FALSE(ZfsIoSampler("no_such_pool_zz").sample(none));
    EXPECT_FALSE(none.valid);
    EXPECT_FALSE(ZfsIoSampler("").sample(none));
}

}  // namespace
}  // namespace sextant::io
