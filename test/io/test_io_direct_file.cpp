#include <gtest/gtest.h>

#include "io/aligned_alloc.hpp"
#include "io_test_util.hpp"

#include <sextant/error.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <sys/stat.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace sextant::io {
namespace {

constexpr size_t kUnit = 65536;  // >= ZFS recordsize-independent: 64K

// Raw syscalls on purpose: this suite checks the descriptor itself.
static void fill(std::byte* p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<std::byte>(seed + i * 7);
}

TEST(IoDirectFile, AlignedRoundTripThroughO_DIRECT) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "direct");
    AlignedBuf w(4096, kUnit), r(4096, kUnit);
    fill(w.bytes(), kUnit, 1);
    {
        DirectFile f(path, OpenMode::CreateTruncate);
        EXPECT_GE(f.fd(), 0);
        ASSERT_EQ(static_cast<ssize_t>(kUnit),
                  ::pwrite(f.fd(), w.get(), kUnit, 0));
        EXPECT_EQ(kUnit, f.size());
        f.sync();
    }
    {
        DirectFile f(path, OpenMode::ReadOnly);
        std::memset(r.get(), 0, kUnit);
        ASSERT_EQ(static_cast<ssize_t>(kUnit), ::pread(f.fd(), r.get(), kUnit, 0));
        EXPECT_EQ(0, std::memcmp(w.get(), r.get(), kUnit));
        f.sync();  // fdatasync on a read-only fd is permitted
    }
    EXPECT_TRUE(std::filesystem::exists(path));
    ::unlink(path.c_str());
}

TEST(IoDirectFile, MisalignedBufferIsRejectedByKernel) {
    // O_DIRECT enforces memory alignment: a buffer shifted by one byte must
    // fail with EINVAL (never a silent buffered fallback).
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "misaligned");
    AlignedBuf w(4096, kUnit);
    fill(w.bytes(), kUnit, 2);
    {
        DirectFile f(path, OpenMode::CreateTruncate);
        ASSERT_EQ(static_cast<ssize_t>(kUnit), ::pwrite(f.fd(), w.get(), kUnit, 0));
    }
    {
        DirectFile f(path, OpenMode::ReadOnly);
        AlignedBuf buf(4096, kUnit + 4096);
        void* shifted = buf.bytes() + 1;
        errno = 0;
        const ssize_t n = ::pread(f.fd(), shifted, kUnit, 0);
        EXPECT_EQ(-1, n);
        EXPECT_EQ(EINVAL, errno);
        // Misaligned length likewise.
        errno = 0;
        EXPECT_EQ(-1, ::pread(f.fd(), buf.get(), kUnit - 1, 0));
        EXPECT_EQ(EINVAL, errno);
    }
    ::unlink(path.c_str());
}

TEST(IoDirectFile, MoveAndClose) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "move");
    DirectFile a(path, OpenMode::CreateTruncate);
    const int fd = a.fd();
    DirectFile b(std::move(a));
    EXPECT_EQ(-1, a.fd());
    EXPECT_EQ(fd, b.fd());
    EXPECT_EQ(path, b.path());
    DirectFile c(path, OpenMode::ReadOnly);
    c = std::move(b);
    EXPECT_EQ(fd, c.fd());
    c.close();
    EXPECT_EQ(-1, c.fd());
    ::unlink(path.c_str());
}

TEST(IoDirectFile, OpenMissingFileThrowsIoError) {
    IO_DIRECT_OR_SKIP(dir);
    try {
        DirectFile f(io_test::temp_path(dir, "nope"), OpenMode::ReadOnly);
        FAIL() << "expected IoError";
    } catch (const Error& e) {
        EXPECT_EQ(ErrorCode::IoError, e.code());
        EXPECT_NE(std::string(e.what()).find("open"), std::string::npos);
    }
}

TEST(IoDirectFile, TmpfsIsRefusedNotSilentlyBuffered) {
    // /dev/shm is tmpfs on Linux: O_DIRECT must be rejected up front (never
    // silently buffered). Kernels that added O_DIRECT support to tmpfs are
    // detected and the test skips.
    if (!std::filesystem::exists("/dev/shm")) GTEST_SKIP() << "no /dev/shm";
    if (DirectFile::direct_supported("/dev/shm")) GTEST_SKIP() << "this kernel accepts O_DIRECT on tmpfs";
    EXPECT_FALSE(DirectFile::direct_supported("/dev/shm"));
    const std::string path = "/dev/shm/sextant_io_test_tmpfs." + std::to_string(::getpid());
    try {
        DirectFile f(path, OpenMode::CreateTruncate);
        FAIL() << "expected IoError on tmpfs";
    } catch (const Error& e) {
        EXPECT_EQ(ErrorCode::IoError, e.code());
    }
    ::unlink(path.c_str());
}

}  // namespace
}  // namespace sextant::io
