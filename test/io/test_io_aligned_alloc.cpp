#include <gtest/gtest.h>

#include "io/aligned_alloc.hpp"

#include <cstdint>
#include <cstring>
#include <memory>

namespace sextant::io {
namespace {

TEST(IoAlignedAlloc, PointersAreAligned) {
    for (size_t align : {size_t(4096), size_t(65536), size_t(1) << 20}) {
        for (int i = 0; i < 8; ++i) {
            void* p = aligned_alloc(align, 1 + i * 37);
            ASSERT_NE(nullptr, p);
            EXPECT_EQ(0u, reinterpret_cast<uintptr_t>(p) % align);
            aligned_free(p);
        }
    }
}

TEST(IoAlignedAlloc, PageSizeIsPowerOfTwo) {
    const uint32_t p = page_size();
    EXPECT_GE(p, 1024u);
    EXPECT_EQ(0u, p & (p - 1));
}

TEST(IoAlignedAlloc, AlignedBufOwnsAndMoves) {
    AlignedBuf a(4096, 8192);
    ASSERT_TRUE(a);
    EXPECT_EQ(8192u, a.size());
    std::memset(a.get(), 0xAB, a.size());

    AlignedBuf moved = std::move(a);
    EXPECT_FALSE(a);
    EXPECT_EQ(0u, a.size());
    ASSERT_TRUE(moved);
    EXPECT_EQ(0xAB, static_cast<int>(moved.bytes()[8191]));

    AlignedBuf assigned;
    assigned = std::move(moved);
    EXPECT_FALSE(moved);
    void* raw = assigned.release();
    ASSERT_NE(nullptr, raw);
    EXPECT_FALSE(assigned);
    aligned_free(raw);

    assigned.reset();  // empty reset is a no-op
}

}  // namespace
}  // namespace sextant::io
