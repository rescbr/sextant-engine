#include <gtest/gtest.h>

#include "io/engine.hpp"
#include "io/engine_sync.hpp"
#include "io_test_util.hpp"

#include <sextant/error.hpp>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace sextant::io {
namespace {

constexpr uint32_t kPage = 4096;

static void fill(std::byte* p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<std::byte>(seed + i * 13);
}

static void check(const std::byte* p, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) ASSERT_EQ(static_cast<std::byte>(seed + i * 13), p[i]) << i;
}

static uint8_t seed_for(uint64_t page) { return static_cast<uint8_t>(1 + (page % 200)); }

// Writes `n` pages of distinct patterns at page `first`.
static void write_pages(Engine& e, uint64_t first, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        Buf b = e.pool().allocate(kPage);
        fill(b.data(), kPage, seed_for(first + i));
        e.write_seq((first + i) * kPage, std::span<const std::byte>(b.data(), kPage));
        b.unpin();
    }
}

TEST(IoEngineSync, ExplicitAndAutoFactoriesAgree) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "factory");
    IoConfig cfg = io_test::test_config();
    auto sync = make_sync_engine(path, OpenMode::CreateTruncate, cfg);
    write_pages(*sync, 0, 1);
    sync->sync();
    cfg.engine = EngineChoice::Auto;
    auto auto_e = open_engine(path, OpenMode::ReadOnly, cfg);
    cfg.engine = EngineChoice::Sync;
    auto sync_e = open_engine(path, OpenMode::ReadOnly, cfg);
    EXPECT_EQ(sync->unit(), auto_e->unit());
    EXPECT_EQ(auto_e->unit(), sync_e->unit());
    ::unlink(path.c_str());
}

TEST(IoEngineSync, WriteUnitReadBack) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "engine");
    IoConfig cfg = io_test::test_config();
    {
        auto e = open_engine(path, OpenMode::CreateTruncate, cfg);
        EXPECT_EQ(kPage, e->unit());
        EXPECT_EQ(kPage, e->read_align());
        write_pages(*e, 0, 4);
        e->sync();
        EXPECT_EQ(4u, e->stats().write_ops);
        EXPECT_EQ(4u * kPage, e->stats().write_bytes);
    }
    {
        auto e = open_engine(path, OpenMode::ReadOnly, cfg);
        Buf b = e->pool().allocate(kPage);
        ReadReq req{2 * kPage, kPage, &b};
        e->submit(std::span<const ReadReq>(&req, 1));
        ReadDone done[1];
        size_t n = e->reap(1, done);
        ASSERT_EQ(1u, n);
        EXPECT_EQ(2 * kPage, done[0].offset);
        EXPECT_EQ(kPage, done[0].bytes);
        check(b.data(), kPage, seed_for(2));
        EXPECT_EQ(0u, e->reap(1, done));  // nothing left
        e->wait_all();
        EXPECT_EQ(1u, e->stats().read_ops);
        EXPECT_EQ(1u, e->stats().read_requests);
        b.unpin();
    }
    ::unlink(path.c_str());
}

TEST(IoEngineSync, UnalignedSourceIsBounced) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "bounce");
    auto src = std::make_unique<std::byte[]>(kPage);  // heap: not page aligned
    fill(src.get(), kPage, 77);
    {
        auto e = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
        e->write_seq(0, std::span<const std::byte>(src.get(), kPage));
        e->sync();
    }
    {
        auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
        Buf b = e->pool().allocate(kPage);
        ReadReq req{0, kPage, &b};
        e->submit(std::span<const ReadReq>(&req, 1));
        ReadDone done[1];
        ASSERT_EQ(1u, e->reap(1, done));
        check(b.data(), kPage, 77);
    }
    ::unlink(path.c_str());
}

TEST(IoEngineSync, WriteAlignmentErrors) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "werr");
    auto e = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
    Buf b = e->pool().allocate(2 * kPage);
    try {
        e->write_seq(100, std::span<const std::byte>(b.data(), kPage));
        FAIL() << "offset not unit aligned";
    } catch (const Error& err) { EXPECT_EQ(ErrorCode::InvalidParam, err.code()); }
    try {
        e->write_seq(0, std::span<const std::byte>(b.data(), kPage - 8));
        FAIL() << "length not unit aligned";
    } catch (const Error& err) { EXPECT_EQ(ErrorCode::InvalidParam, err.code()); }
    EXPECT_EQ(0u, e->stats().write_ops);
    b.unpin();
    ::unlink(path.c_str());
}

TEST(IoEngineSync, ReadOnlyEngineRefusesWrites) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "ro");
    { auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config()); write_pages(*w, 0, 1); w->sync(); }
    auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
    Buf b = e->pool().allocate(kPage);
    try {
        e->write_seq(0, std::span<const std::byte>(b.data(), kPage));
        FAIL();
    } catch (const Error& err) { EXPECT_EQ(ErrorCode::InvalidParam, err.code()); }
    ::unlink(path.c_str());
}

TEST(IoEngineSync, ReadAlignmentErrors) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "rerr");
    { auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config()); write_pages(*w, 0, 4); w->sync(); }
    auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
    Buf b = e->pool().allocate(2 * kPage);
    auto expect_invalid = [&](ReadReq req) {
        try {
            e->submit(std::span<const ReadReq>(&req, 1));
            FAIL() << "expected InvalidParam for offset " << req.offset << " len " << req.len;
        } catch (const Error& err) { EXPECT_EQ(ErrorCode::InvalidParam, err.code()); }
    };
    expect_invalid({kPage + 1, kPage, &b});
    expect_invalid({kPage, kPage + 4, &b});
    expect_invalid({0, 0, &b});
    expect_invalid({16 * kPage, kPage, &b});   // past the end
    expect_invalid({3 * kPage, 2 * kPage, &b});  // crosses the end
    expect_invalid({0, kPage, nullptr});
    EXPECT_EQ(0u, e->stats().read_ops);
    // The engine is still usable after the rejected submits.
    ReadReq ok{3 * kPage, kPage, &b};
    e->submit(std::span<const ReadReq>(&ok, 1));
    ReadDone done[2];
    ASSERT_EQ(1u, e->reap(2, done));
    check(b.data(), kPage, seed_for(3));
    ::unlink(path.c_str());
}

TEST(IoEngineSync, OutOfOrderPagesCoalesceIntoOnePreadv) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "order");
    { auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config()); write_pages(*w, 0, 16); w->sync(); }
    auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
    std::deque<Buf> bufs;  // deque: addresses stay put while growing
    std::vector<ReadReq> reqs;
    for (int i = 15; i >= 0; --i) {  // submitted in reverse
        bufs.push_back(e->pool().allocate(kPage));
        reqs.push_back(ReadReq{static_cast<uint64_t>(i) * kPage, kPage, &bufs.back()});
    }
    e->submit(reqs);
    e->wait_all();
    std::vector<ReadDone> done(reqs.size());
    size_t total = 0, n;
    while ((n = e->reap(done.size() - total, std::span<ReadDone>(done).subspan(total))) > 0) total += n;
    ASSERT_EQ(16u, total);
    // Completions come back in file order (the scheduler's offset order).
    for (size_t i = 0; i < total; ++i) {
        EXPECT_EQ(i * kPage, done[i].offset);
        check(done[i].dst->data(), kPage, seed_for(i));
    }
    EXPECT_EQ(1u, e->stats().read_ops);       // one preadv for 16 pages
    EXPECT_EQ(16u, e->stats().read_requests);
    ::unlink(path.c_str());
}

TEST(IoEngineSync, GappyRunIsOneSyscallAndDeliversRightPages) {
    // Regression: ZFS 2.3 fills a gappy iovec array as if the range were
    // contiguous, so the engine must bridge gaps with a scratch read.
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "gap");
    { auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config()); write_pages(*w, 0, 64); w->sync(); }
    IoConfig cfg = io_test::test_config();
    cfg.coalesce_gap = 3 * kPage;
    auto e = open_engine(path, OpenMode::ReadOnly, cfg);
    std::deque<Buf> bufs;
    std::vector<ReadReq> reqs;
    const uint64_t pages[] = {10, 13, 20, 22};  // gaps of 2 and 1 pages, then 6 apart
    for (uint64_t p : pages) {
        bufs.push_back(e->pool().allocate(kPage));
        reqs.push_back(ReadReq{p * kPage, kPage, &bufs.back()});
    }
    e->submit(reqs);
    e->wait_all();
    std::vector<ReadDone> done(4);
    size_t total = 0, n;
    while ((n = e->reap(done.size() - total, std::span<ReadDone>(done).subspan(total))) > 0) total += n;
    ASSERT_EQ(4u, total);
    for (size_t i = 0; i < total; ++i) {
        SCOPED_TRACE(done[i].offset / kPage);
        EXPECT_EQ(pages[i] * kPage, done[i].offset);
        EXPECT_EQ(kPage, done[i].bytes);
        check(done[i].dst->data(), kPage, seed_for(pages[i]));
    }
    EXPECT_EQ(2u, e->stats().read_ops);                 // [10,13] and [20,22]
    EXPECT_EQ(4u, e->stats().read_requests);
    EXPECT_EQ((2 + 1) * kPage, e->stats().over_read_bytes);  // 2 + 1 gap pages
    ::unlink(path.c_str());
}

TEST(IoEngineSync, InFlightCapBoundsIssueBeforeReap) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "cap");
    constexpr int kPages = 64;
    { auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config()); write_pages(*w, 0, kPages); w->sync(); }
    IoConfig cfg = io_test::test_config();
    cfg.max_in_flight = 2;
    cfg.coalesce_gap = 0;
    auto e = open_engine(path, OpenMode::ReadOnly, cfg);
    std::deque<Buf> bufs;  // deque: addresses stay put while growing
    std::vector<ReadReq> reqs;
    for (int i = 0; i < 8; ++i) {  // every other page: 8 separate runs
        bufs.push_back(e->pool().allocate(kPage));
        reqs.push_back(ReadReq{static_cast<uint64_t>(2 * i) * kPage, kPage, &bufs.back()});
    }
    e->submit(reqs);
    EXPECT_EQ(2u, e->stats().read_ops);  // stopped at the cap
    ReadDone done[1];
    ASSERT_EQ(1u, e->reap(1, done));
    EXPECT_EQ(2u, e->stats().read_ops);   // still two issued (pump ran before the reap)
    ASSERT_EQ(1u, e->reap(1, done));      // the reap freed a slot -> one more run issued
    EXPECT_EQ(3u, e->stats().read_ops);
    e->wait_all();                        // the rest
    EXPECT_EQ(8u, e->stats().read_ops);
    size_t got = 2, n;                   // two already reaped above
    while ((n = e->reap(4, done)) > 0) got += n;
    EXPECT_EQ(8u, got);
    ::unlink(path.c_str());
}

TEST(IoEngineSync, ShortReadOnTailPage) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "short");
    {
        auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
        write_pages(*w, 0, 2);
        w->sync();
        DirectFile f(path, OpenMode::ReadWrite);
        ASSERT_EQ(0, ::ftruncate(f.fd(), 2 * static_cast<off_t>(kPage) - 1000));
    }
    auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
    Buf b = e->pool().allocate(kPage);
    ReadReq req{kPage, kPage, &b};
    e->submit(std::span<const ReadReq>(&req, 1));
    ReadDone done[1];
    ASSERT_EQ(1u, e->reap(1, done));
    EXPECT_EQ(kPage - 1000, done[0].bytes);
    check(b.data(), kPage - 1000, seed_for(1));
    EXPECT_EQ(1u, e->stats().read_short);
    ::unlink(path.c_str());
}

TEST(IoEngineSync, ThreadsAreIndependentGroups) {
    IO_DIRECT_OR_SKIP(dir);
    const std::string path = io_test::temp_path(dir, "threads");
    constexpr int kPages = 256;
    {
        auto w = open_engine(path, OpenMode::CreateTruncate, io_test::test_config());
        for (int p = 0; p < kPages; ++p) write_pages(*w, p, 1);
        w->sync();
    }
    auto e = open_engine(path, OpenMode::ReadOnly, io_test::test_config());
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937_64 rng(t);
            for (int round = 0; round < 20; ++round) {
                std::deque<Buf> bufs;
                std::vector<ReadReq> reqs;
                for (int i = 0; i < 8; ++i) {
                    const uint64_t p = rng() % kPages;
                    bufs.push_back(e->pool().allocate(kPage));
                    reqs.push_back(ReadReq{p * kPage, kPage, &bufs.back()});
                }
                std::sort(reqs.begin(), reqs.end(), [](const ReadReq& a, const ReadReq& b) { return a.offset < b.offset; });
                std::vector<ReadReq> unique;
                for (const ReadReq& r : reqs) {
                    if (unique.empty() || unique.back().offset != r.offset) unique.push_back(r);
                }
                e->submit(unique);
                e->wait_all();
                std::vector<ReadDone> done(unique.size());
                size_t total = 0, n;
                while ((n = e->reap(done.size() - total, std::span<ReadDone>(done).subspan(total))) > 0) total += n;
                if (total != unique.size()) ++bad;
                for (size_t i = 0; i < total; ++i) {
                    const uint64_t p = done[i].offset / kPage;
                    for (uint32_t k = 0; k < kPage; ++k) {
                        if (done[i].dst->data()[k] != static_cast<std::byte>(seed_for(p) + k * 13)) { ++bad; break; }
                    }
                }
                for (Buf& b : bufs) b.unpin();
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(0, bad.load());
    // Upper bound only: four threads can never have more than four reads in
    // flight. Whether they overlap at all is timing, so no lower bound.
    EXPECT_GE(4u, e->stats().in_flight_max);
    EXPECT_EQ(0u, e->stats().in_flight_now);
    ::unlink(path.c_str());
}

TEST(IoEngineSync, EngineOnTmpfsThrowsIoError) {
    if (!std::filesystem::exists("/dev/shm")) GTEST_SKIP() << "no /dev/shm";
    if (DirectFile::direct_supported("/dev/shm")) GTEST_SKIP() << "this kernel accepts O_DIRECT on tmpfs";
    try {
        auto e = open_engine("/dev/shm/sextant_io_test_engine", OpenMode::CreateTruncate, io_test::test_config());
        FAIL() << "expected IoError";
    } catch (const Error& err) { EXPECT_EQ(ErrorCode::IoError, err.code()); }
    ::unlink("/dev/shm/sextant_io_test_engine");
}

}  // namespace
}  // namespace sextant::io
