#include <gtest/gtest.h>

#include "io/engine.hpp"
#include "io/write_seq.hpp"
#include "io_test_util.hpp"

#include <sextant/error.hpp>

#include <unistd.h>

#include <cstring>
#include <deque>
#include <string>
#include <vector>

namespace sextant::io {
namespace {

constexpr uint32_t kPage = 4096;
constexpr size_t kPayload = 10000;  // 2 units + 1808 bytes

static std::vector<std::byte> pattern(size_t n) {
    std::vector<std::byte> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<std::byte>(i * 3 + 11);
    return v;
}

// Reads the whole file back through the engine, page by page.
static std::vector<std::byte> read_all(const std::string& path, Engine& e) {
    const uint64_t size = DirectFile(path, OpenMode::ReadOnly).size();
    std::vector<std::byte> out(static_cast<size_t>(size));
    std::deque<Buf> bufs;  // deque: addresses stay put while growing
    std::vector<ReadReq> reqs;
    for (uint64_t off = 0; off < size; off += kPage) {
        bufs.push_back(e.pool().allocate(kPage));
        reqs.push_back(ReadReq{off, kPage, &bufs.back()});
    }
    e.submit(reqs);
    e.wait_all();
    std::vector<ReadDone> done(reqs.size());
    size_t total = 0, n;
    while ((n = e.reap(done.size() - total, std::span<ReadDone>(done).subspan(total))) > 0) total += n;
    for (size_t i = 0; i < total; ++i) std::memcpy(out.data() + done[i].offset, done[i].dst->data(), done[i].bytes);
    for (Buf& b : bufs) b.unpin();
    return out;
}

TEST(IoWriteSeq, OddSizedStreamRoundTripsZeroPadded) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "wseq");
    const auto p = pattern(kPayload);
    uint64_t end = 0;
    {
        auto e = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
        WriteSeq w(*e, 0);
        EXPECT_EQ(kPage, e->unit());
        w.write(p.data(), 4000);
        EXPECT_EQ(4000u, w.offset());
        EXPECT_EQ(4000u, w.buffered());
        w.write(p.data() + 4000, kPayload - 4000);  // straddles unit boundaries
        EXPECT_EQ(kPayload, w.offset());
        EXPECT_EQ(static_cast<uint32_t>(kPayload % kPage), w.buffered());
        EXPECT_EQ(2u, e->stats().write_ops);  // two full units emitted
        w.flush();
        EXPECT_EQ(3u, e->stats().write_ops);
        EXPECT_EQ(0u, w.buffered());
        w.flush();  // idempotent
        EXPECT_EQ(3u, e->stats().write_ops);
        end = w.offset();
        e->sync();
    }
    EXPECT_EQ(kPayload, end);
    {
        auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
        const auto back = read_all(path, *e);
        ASSERT_EQ(3 * kPage, back.size());
        EXPECT_EQ(0, std::memcmp(back.data(), p.data(), kPayload));
        for (size_t i = kPayload; i < back.size(); ++i) EXPECT_EQ(std::byte{0}, back[i]) << i;
    }
    ::unlink(path.c_str());
}

TEST(IoWriteSeq, LargeSingleWriteEmitsManyUnits) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "wseq_big");
    const auto p = pattern(5 * kPage + 123);
    {
        auto e = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
        WriteSeq w(*e, 0);
        w.write(p);
        EXPECT_EQ(5u, e->stats().write_ops);
        EXPECT_EQ(123u, w.buffered());
        w.flush();
        EXPECT_EQ(6u, e->stats().write_ops);
        e->sync();
    }
    {
        auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
        const auto back = read_all(path, *e);
        ASSERT_EQ(6 * kPage, back.size());
        EXPECT_EQ(0, std::memcmp(back.data(), p.data(), p.size()));
    }
    ::unlink(path.c_str());
}

TEST(IoWriteSeq, StartOffsetAndMisalignedStart) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "wseq_off");
    {
        auto e = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
        WriteSeq w(*e, 2 * kPage);
        w.write(pattern(kPage));
        w.flush();
        EXPECT_EQ(3 * kPage, w.offset());
        try {
            WriteSeq bad(*e, kPage + 1);
            FAIL() << "misaligned start accepted";
        } catch (const Error& err) { EXPECT_EQ(ErrorCode::InvalidParam, err.code()); }
        e->sync();
    }
    {
        auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
        const auto back = read_all(path, *e);
        ASSERT_EQ(3 * kPage, back.size());
        for (size_t i = 0; i < 2 * kPage; ++i) EXPECT_EQ(std::byte{0}, back[i]) << i;  // sparse hole
        EXPECT_EQ(0, std::memcmp(back.data() + 2 * kPage, pattern(kPage).data(), kPage));
    }
    ::unlink(path.c_str());
}

}  // namespace
}  // namespace sextant::io
