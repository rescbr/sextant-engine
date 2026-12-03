#include <gtest/gtest.h>

#include "io_test_util.hpp"
#include "io/unit_detect.hpp"

#include <sextant/error.hpp>

#include <unistd.h>

#include <string>

namespace sextant::io {
namespace {

TEST(IoUnitDetect, NonZfsUnitIsPage) {
    EXPECT_EQ(4096u, compute_unit(4096, false, false, 0, 0, 1u << 20));
    EXPECT_EQ(4096u, compute_unit(4096, false, true, 1u << 20, 0, 1u << 20));
}

TEST(IoUnitDetect, ZfsUnknownRecordsizeUsesDefault) {
    EXPECT_EQ(1u << 20, compute_unit(4096, true, false, 0, 0, 1u << 20));
    EXPECT_EQ(128u << 10, compute_unit(4096, true, false, 0, 0, 128u << 10));
}

TEST(IoUnitDetect, ZfsRecordsizeSetsUnit) {
    EXPECT_EQ(128u << 10, compute_unit(4096, true, true, 128u << 10, 0, 1u << 20));
    EXPECT_EQ(4096u, compute_unit(4096, true, true, 512, 0, 1u << 20));   // recordsize < page
    EXPECT_EQ(8192u, compute_unit(4096, true, true, 6000, 0, 1u << 20));  // rounded to pow2
}

TEST(IoUnitDetect, OverrideWinsButMustBeSane) {
    EXPECT_EQ(64u << 10, compute_unit(4096, true, true, 128u << 10, 64u << 10, 0));
    EXPECT_THROW(compute_unit(4096, false, false, 0, 6000, 0), Error);   // not pow2
    EXPECT_THROW(compute_unit(4096, false, false, 0, 512, 0), Error);    // < page
}

TEST(IoUnitDetect, MountinfoLookupLongestPrefix) {
    const std::string mi =
        "25 1 0:22 / / rw,noatime shared:1 - btrfs /dev/nvme0n1p2 rw\n"
        "36 35 98:0 / /mnt/sextant rw,xattr,posixacl shared:5 - zfs pastry/sextant rw\n"
        "37 35 98:0 / /my\\040dir rw shared:6 - zfs pastry/home rw\n"
        "38 35 98:0 / /mnt/sextant/sm rw shared:7 - zfs pastry/sm rw\n";
    std::string src;
    ASSERT_TRUE(mountinfo_lookup(mi, "/mnt/sextant/sm/tree.ivf", src));
    EXPECT_EQ("pastry/sm", src);
    ASSERT_TRUE(mountinfo_lookup(mi, "/mnt/sextant/other", src));
    EXPECT_EQ("pastry/sextant", src);
    ASSERT_TRUE(mountinfo_lookup(mi, "/mnt/sextantx", src));
    EXPECT_EQ("/dev/nvme0n1p2", src);  // falls back to /: "sextantx" is not under /mnt/sextant
    ASSERT_TRUE(mountinfo_lookup(mi, "/my dir/f", src));
    EXPECT_EQ("pastry/home", src);
    EXPECT_FALSE(mountinfo_lookup(mi, "relative/path", src));
    EXPECT_FALSE(mountinfo_lookup("", "/", src));
    EXPECT_EQ("pastry", pool_from_source("pastry/sextant"));
    EXPECT_EQ("pastry", pool_from_source("pastry"));
}

TEST(IoUnitDetect, DetectOnRealFile) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "unit");
    uint32_t unit = 0, page = 0;
    {
        DirectFile f(path, OpenMode::CreateTruncate);
        UnitInfo u = detect_unit(f.fd(), path, IoConfig{});
        page = u.page_size;
        unit = u.unit;
        EXPECT_EQ(static_cast<uint32_t>(::sysconf(_SC_PAGESIZE)), page);
        EXPECT_GE(unit, page);
        EXPECT_EQ(0u, unit & (unit - 1));
        EXPECT_FALSE(u.note.empty());
        if (u.is_zfs) {
            EXPECT_FALSE(u.fs_source.empty()) << u.note;
            EXPECT_EQ(u.recordsize_known || unit == IoConfig{}.zfs_default_unit ||
                      unit == page, true) << u.note;
        }
        IoConfig cfg;
        cfg.unit_override = 64u << 10;
        EXPECT_EQ(64u << 10, detect_unit(f.fd(), path, cfg).unit);
    }
    (void)unit;
    (void)page;
    ::unlink(path.c_str());
}

}  // namespace
}  // namespace sextant::io
