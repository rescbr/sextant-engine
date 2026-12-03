#include <gtest/gtest.h>

#include "io/buffer_pool.hpp"
#include "io/detail.hpp"

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace sextant::io {
namespace {

TEST(IoBufferPool, RoundsUpToSizeClass) {
    BufferPool pool(4096, 1u << 20, 4096);
    EXPECT_EQ(0u, pool.allocate(1).capacity() % 4096u);
    EXPECT_EQ(4096u, pool.allocate(1).capacity());
    EXPECT_EQ(4096u, pool.allocate(4096).capacity());
    Buf b = pool.allocate(4097);
    EXPECT_EQ(8192u, b.capacity());
    EXPECT_EQ(4097u, b.size());
    b.resize(100);
    EXPECT_EQ(100u, b.size());
    EXPECT_EQ(0u, reinterpret_cast<uintptr_t>(b.data()) % 4096u);
}

TEST(IoBufferPool, OversizeRequestIsUnpooledButAligned) {
    BufferPool pool(4096, 1u << 20, 4096);
    const uint32_t n = 4096u << kNumClasses;  // above the largest class
    Buf b = pool.allocate(n);
    EXPECT_EQ(n, b.capacity());
    EXPECT_EQ(0u, reinterpret_cast<uintptr_t>(b.data()) % 4096u);
}

TEST(IoBufferPool, RefcountKeepsDataAliveUntilLastHandle) {
    BufferPool pool(4096, 1u << 20, 4096);
    Buf a = pool.allocate(4096);
    std::memset(a.data(), 0x5A, a.size());
    Buf copy = a;          // pin
    EXPECT_EQ(1u, pool.stats().live_buffers);  // one block, two handles
    a.unpin();
    EXPECT_EQ(1u, pool.stats().live_buffers);
    EXPECT_EQ(0x5A, static_cast<int>(copy.data()[4095]));  // still valid
    copy.unpin();
    EXPECT_EQ(0u, pool.stats().live_buffers);
    EXPECT_EQ(1u, pool.stats().retired_buffers);
}

TEST(IoBufferPool, SliceIsAnInteriorPin) {
    BufferPool pool(4096, 1u << 20, 4096);
    Buf a = pool.allocate(8192);
    std::memset(a.data(), 0, a.size());
    Buf s = a.slice(4096, 2048);          // second page, half a page
    EXPECT_EQ(2048u, s.size());
    EXPECT_EQ(8192u, s.capacity());
    EXPECT_EQ(4096u, s.offset());
    EXPECT_EQ(0u, reinterpret_cast<uintptr_t>(s.data()) % 4096);  // still page aligned
    EXPECT_EQ(a.data() + 4096, s.data());
    s.data()[0] = std::byte{7};
    Buf t = a.slice(4096, 1);
    a.unpin();                            // block lives through the slices
    EXPECT_EQ(7, static_cast<int>(t.data()[0]));
    EXPECT_EQ(1u, pool.stats().live_buffers);
    s.unpin();
    t.unpin();
    EXPECT_EQ(0u, pool.stats().live_buffers);
    EXPECT_EQ(1u, pool.stats().retired_buffers);
}

TEST(IoBufferPool, DeferredFreeReclaimsOnlyAtQuiesce) {
    BufferPool pool(4096, 1u << 20, 4096);
    Buf a = pool.allocate(4096);
    const std::byte* p = a.data();
    a.unpin();
    EXPECT_EQ(1u, pool.stats().retired_buffers);
    EXPECT_EQ(0u, pool.stats().retained_bytes);  // not reusable yet
    // A block is not handed out again before quiesce: the next allocation
    // is fresh memory.
    Buf b = pool.allocate(4096);
    const std::byte* pb = b.data();
    EXPECT_NE(p, pb);
    b.unpin();
    pool.quiesce();
    EXPECT_EQ(0u, pool.stats().retired_buffers);
    EXPECT_EQ(2u * 4096, pool.stats().retained_bytes);
    Buf c = pool.allocate(4096);   // same thread: served from its free list
    EXPECT_TRUE(c.data() == p || c.data() == pb);
    EXPECT_EQ(4096u, pool.stats().retained_bytes);
    c.unpin();
}

TEST(IoBufferPool, BudgetCapsRetainedFreeMemory) {
    BufferPool pool(4096, 4096, 4096);  // room for exactly one free block
    std::vector<Buf> bufs;
    for (int i = 0; i < 4; ++i) bufs.push_back(pool.allocate(4096));
    for (Buf& b : bufs) b.unpin();
    pool.quiesce();
    EXPECT_EQ(4096u, pool.stats().retained_bytes);
    EXPECT_EQ(4u, pool.stats().allocated_total);  // never refused
}

TEST(IoBufferPool, PinAndCopyAssignAreRefs) {
    BufferPool pool(4096, 1u << 20, 4096);
    Buf a = pool.allocate(4096);
    Buf pinned = a.pin();        // refs 2
    Buf b;
    b = a;                       // copy assignment: refs 3
    EXPECT_EQ(1u, pool.stats().live_buffers);
    a.unpin();                   // a is now an empty handle
    EXPECT_FALSE(a);
    EXPECT_EQ(1u, pool.stats().live_buffers);
    EXPECT_EQ(0u, pool.stats().retired_buffers);
    b.unpin();
    pinned.unpin();              // last handle: retired, freed at quiesce
    EXPECT_EQ(0u, pool.stats().live_buffers);
    EXPECT_EQ(1u, pool.stats().retired_buffers);
    EXPECT_FALSE(pinned.pin());  // pin of an empty handle is empty
}

TEST(IoBufferPool, ThreadsReuseWithoutDoubleFree) {
    BufferPool pool(4096, 8u << 20, 4096);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            std::vector<Buf> live;
            for (int i = 0; i < 400; ++i) {
                Buf b = pool.allocate(static_cast<uint32_t>(1 + ((t * 7 + i) % 30000)));
                const std::byte tag = static_cast<std::byte>(t + 1);
                std::memset(b.data(), static_cast<int>(tag), b.size());
                live.push_back(std::move(b));
                if (live.size() == 16) {
                    for (const Buf& x : live) {
                        if (x.data()[x.size() - 1] != tag) ++failures;
                    }
                    for (Buf& x : live) x.unpin();
                    live.clear();
                    pool.quiesce();
                }
            }
            pool.quiesce();
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(0, failures.load());
    EXPECT_EQ(0u, pool.stats().live_buffers);
    pool.quiesce();
    EXPECT_LE(pool.stats().retained_bytes, 8u << 20);
}

}  // namespace
}  // namespace sextant::io
