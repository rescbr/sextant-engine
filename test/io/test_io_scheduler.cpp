#include <gtest/gtest.h>

#include "io/buffer_pool.hpp"
#include "io/io_error.hpp"
#include "io/scheduler.hpp"

#include <sextant/error.hpp>

#include <deque>
#include <vector>

namespace sextant::io {
namespace {

constexpr uint32_t kPage = 4096;

struct Reqs {
    BufferPool pool{kPage, 1u << 20, kPage};
    std::deque<Buf> bufs;  // deque: addresses stay put while growing
    std::vector<ReadReq> reqs;
    ReadReq add(uint64_t off, uint32_t len = kPage) {
        Buf b = pool.allocate(len);
        bufs.push_back(std::move(b));
        ReadReq r{off, len, &bufs.back()};
        reqs.push_back(r);
        return r;
    }
};

TEST(IoScheduler, AdjacentRangesBecomeOneRun) {
    Reqs r;
    r.add(0);
    r.add(kPage);
    r.add(2 * kPage);
    auto runs = schedule(r.reqs, 0, 1024);
    ASSERT_EQ(1u, runs.size());
    EXPECT_EQ(3u, runs[0].reqs.size());
    EXPECT_EQ(3 * kPage, runs[0].bytes());
    EXPECT_EQ(3 * kPage, runs[0].end());
}

TEST(IoScheduler, GapThresholdDecidesCoalescing) {
    Reqs r;
    r.add(0);
    r.add(2 * kPage);  // gap of one page
    EXPECT_EQ(1u, schedule(r.reqs, kPage, 1024).size());
    EXPECT_EQ(2u, schedule(r.reqs, kPage - 1, 1024).size());
}

TEST(IoScheduler, RunsAreOrderedByOffset) {
    Reqs r;
    r.add(9 * kPage);
    r.add(kPage);
    r.add(5 * kPage, 2 * kPage);
    r.add(30 * kPage);
    auto runs = schedule(r.reqs, kPage, 1024);
    ASSERT_EQ(4u, runs.size());
    const uint64_t expect[] = {kPage, 5 * kPage, 9 * kPage, 30 * kPage};  // input was 9k,1k,5k,30k
    for (size_t i = 0; i < runs.size(); ++i) {
        if (i) EXPECT_LT(runs[i - 1].end(), runs[i].offset());
        EXPECT_EQ(expect[i], runs[i].offset());
    }
    EXPECT_EQ(2 * kPage, runs[1].reqs[0].len);  // the request keeps its buffer/len
}

TEST(IoScheduler, IovLimitSplitsARun) {
    Reqs r;
    for (int i = 0; i < 6; ++i) r.add(i * kPage);
    auto runs = schedule(r.reqs, 0, 4);
    ASSERT_EQ(2u, runs.size());
    EXPECT_EQ(4u, runs[0].reqs.size());
    EXPECT_EQ(2u, runs[1].reqs.size());
    EXPECT_EQ(4 * kPage, runs[1].offset());
}

TEST(IoScheduler, OverlappingRequestsThrow) {
    Reqs r;
    r.add(0, 2 * kPage);
    r.add(kPage);
    EXPECT_THROW(schedule(r.reqs, 0, 1024), Error);
}

TEST(IoScheduler, ValidateRejectsMisalignedRequests) {
    const uint64_t size = 64 * kPage;
    {
        Reqs r;
        r.add(kPage + 1);
        EXPECT_THROW(validate(r.reqs, kPage, size), Error);
    }
    {
        Reqs r;
        r.add(0, 1000);
        EXPECT_THROW(validate(r.reqs, kPage, size), Error);
    }
    {
        Reqs r;
        r.add(70 * kPage);
        EXPECT_THROW(validate(r.reqs, kPage, size), Error);
    }
    {
        Reqs r;
        ReadReq bad{0, kPage, nullptr};
        std::vector<ReadReq> v{bad};
        EXPECT_THROW(validate(v, kPage, size), Error);
    }
    {
        // dst smaller than len (lie about len through a second handle).
        Reqs r;
        ReadReq ok = r.add(0);
        ReadReq bad = ok;
        bad.len = 2 * kPage;
        std::vector<ReadReq> v{bad};
        EXPECT_THROW(validate(v, kPage, size), Error);
    }
    {
        Reqs r;
        r.add(0);
        r.add(kPage);
        EXPECT_NO_THROW(validate(r.reqs, kPage, 2 * kPage));
    }
}

TEST(IoScheduler, TailPageMayBeShort) {
    Reqs r;
    r.add(0);
    r.add(kPage);
    // File ends mid-page: the second request is valid, the one after is not.
    EXPECT_NO_THROW(validate(r.reqs, kPage, kPage + 100));
    Reqs r2;
    r2.add(2 * kPage);
    EXPECT_THROW(validate(r2.reqs, kPage, kPage + 100), Error);
}

TEST(IoScheduler, FlightCapBoundsInFlight) {
    FlightCap cap(2);
    EXPECT_TRUE(cap.try_acquire());
    EXPECT_TRUE(cap.try_acquire());
    EXPECT_FALSE(cap.try_acquire());
    EXPECT_EQ(2u, cap.live());
    cap.release();
    EXPECT_TRUE(cap.try_acquire());
    cap.release();
    cap.release();
    cap.release();  // never negative
    EXPECT_EQ(0u, cap.live());
    EXPECT_EQ(1u, FlightCap(0).cap());  // 0 means 1
}

}  // namespace
}  // namespace sextant::io
