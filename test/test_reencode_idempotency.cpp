// Re-encode idempotency, per coder family: encode(decode(c)) == c under the
// stored quantizer, through the entry points a rebuild from codes really
// uses (quantization-base P4 / gate 0b recommendation 4).
//  - global families: decode_one -> encode() (emission encodes from fp32)
//  - local families:  decode -> fp32->fp16 staging -> flush_leaf anchored to
//    the leaf's own fitted state (LeafFlushInput::fp16_vecs is fp16)
//  - local_scalar: the fp16 staging condition — the invariant is a data
//    property (|r|/step far below ~1000), pinned by a counter-example.

#include <gtest/gtest.h>

#include "tree/leaf_coder.hpp"
#include "tree/coders/coder_factory.hpp"
#include "tree/coders/local_scalar_coder.hpp"
#include "tree/tree_nodes.hpp"
#include "util/fp16.hpp"

#include <numeric>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace sextant::tree {
namespace {

constexpr uint32_t kDim = 24;
constexpr uint32_t kCount = 300;

// Three loose clusters with a per-dimension offset, so rulers have a
// non-zero mean and a healthy step.
std::vector<float> make_data() {
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> off(kDim);
    for (uint32_t d = 0; d < kDim; ++d) off[d] = 0.3f * std::sin(0.7f * d);
    std::vector<float> v(size_t(kCount) * kDim);
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t cl = i % 3;
        for (uint32_t d = 0; d < kDim; ++d)
            v[size_t(i) * kDim + d] = off[d] + 0.05f * float(cl) + 0.2f * g(rng);
    }
    return v;
}

LeafCoder::LeafFlushInput make_input(const std::vector<float16_t>& fp16,
                                     const std::vector<float>& cent,
                                     const uint8_t* codes,
                                     const uint8_t* anchor,
                                     bool from_recons) {
    LeafCoder::LeafFlushInput in;
    in.count = kCount;
    in.fp16_vecs = fp16.data();
    in.centroid_f32 = cent.data();
    in.codes = codes;
    in.ip_biases = nullptr;
    in.summary_size = 0;
    in.anchor_leaf = anchor;
    in.from_reconstructions = from_recons;
    return in;
}

struct Env {
    CoderParams p;
    std::unique_ptr<LeafCoder> coder;
    std::vector<uint8_t> leaf, leaf2;
    std::vector<uint8_t> codes;
    std::vector<float16_t> fp16;
    std::vector<float> cent = std::vector<float>(kDim, 0.f);

    explicit Env(const char* family, const std::vector<float>& data)
        : leaf(), codes(size_t(kCount) * 64, 0) {
        p.dim = kDim;
        p.m4 = 8;
        p.pq_bits = 4;
        p.metric = MetricKind::L2Sq;
        p.has_ip_bias = false;
        coder = make_leaf_coder(family, p, /*for_open=*/false);
        codes.assign(size_t(kCount) * coder->code_size(), 0);
        fp16.resize(size_t(kCount) * kDim);
        cast_fp32_to_fp16(data.data(), fp16.data(), size_t(kCount) * kDim);
        for (uint32_t d = 0; d < kDim; ++d) {
            float m = 0.f;
            for (uint32_t i = 0; i < kCount; ++i) m += data[size_t(i) * kDim + d];
            cent[d] = m / float(kCount);
        }
        coder->train(data.data(), kCount);
        if (!coder->stores_raw_vectors_during_build())
            for (uint32_t i = 0; i < kCount; ++i)
                coder->encode(&data[size_t(i) * kDim],
                              &codes[size_t(i) * coder->code_size()], nullptr);
        // The build writes m4/pq_bits into the header before the coder's
        // flush_leaf (family-owned offsets read them back).
        leaf.assign(size_t(coder->extent_bytes(kCount, 0, 0)) + 4096, 0);
        auto* h = reinterpret_cast<TreeLeafHeader*>(leaf.data());
        h->m4 = p.m4;
        h->pq_bits = p.pq_bits;
        coder->flush_leaf(make_input(fp16, cent, codes.data(), nullptr, false),
                          leaf.data());
    }

    uint32_t cs() const { return coder->code_size(); }

    std::vector<uint8_t> codes_of(const std::vector<uint8_t>& l) const {
        std::vector<uint8_t> out(size_t(kCount) * cs());
        coder->extract_codes(l.data(), kCount, out.data());
        return out;
    }

    void decode(const std::vector<uint8_t>& l, std::vector<float>& out) const {
        out.resize(size_t(kCount) * kDim);
        for (uint32_t i = 0; i < kCount; ++i)
            coder->decode_one(l.data(), i, &out[size_t(i) * kDim]);
    }
};

// Global families: the emission pass re-encodes from the fp32 decode.
class GlobalIdempotency : public ::testing::TestWithParam<const char*> {};

TEST_P(GlobalIdempotency, DecodeThenEncodeReproducesCodes) {
    Env env(GetParam(), make_data());
    std::vector<float> dec;
    env.decode(env.leaf, dec);
    const auto before = env.codes_of(env.leaf);
    std::vector<uint8_t> after(env.cs()), bad(env.cs());
    for (uint32_t i = 0; i < kCount; ++i) {
        env.coder->encode(&dec[size_t(i) * kDim], after.data(), nullptr);
        for (uint32_t b = 0; b < env.cs(); ++b)
            bad[b] = uint8_t(before[size_t(i) * env.cs() + b] != after[b]);
        EXPECT_EQ(0u, std::accumulate(bad.begin(), bad.end(), 0u))
            << GetParam() << ": row " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(QuantizerFamilies, GlobalIdempotency,
    ::testing::Values("scalar_shape", "scalar_lloydmax", "scalar_uniform",
                      "pq", "anisotropic_pq"));

// prq is a multi-level residual quantizer: decode sums the level codebooks,
// while encode greedily re-derives one level at a time from the vector. The
// greedy path from a decoded sum does not in general retrace the stored
// levels, so prq is NOT code-idempotent (quantization-base P4 excludes it).
// Pinned here: a re-encode from codes must copy the bytes of unmoved rows.
TEST(ReencodeIdempotency, PrqIsKnownNotCodeIdempotent) {
    Env env("prq", make_data());
    std::vector<float> dec;
    env.decode(env.leaf, dec);
    const auto before = env.codes_of(env.leaf);
    std::vector<uint8_t> after(env.cs());
    uint32_t rows_differing = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
        env.coder->encode(&dec[size_t(i) * kDim], after.data(), nullptr);
        if (std::memcmp(&before[size_t(i) * env.cs()], after.data(), env.cs()) != 0)
            ++rows_differing;
    }
    // If this ever reaches 0, prq became idempotent: move it into
    // GlobalIdempotency and update quantization-base P4 / B.1.
    EXPECT_GT(rows_differing, 0u);
    EXPECT_LT(rows_differing, kCount);
}

// Local families: decode -> fp16 staging -> flush_leaf anchored to own leaf.
class LocalIdempotency : public ::testing::TestWithParam<const char*> {};

TEST_P(LocalIdempotency, Fp16StagedAnchoredReflushReproducesCodes) {
    Env env(GetParam(), make_data());
    std::vector<float> dec;
    env.decode(env.leaf, dec);
    cast_fp32_to_fp16(dec.data(), env.fp16.data(), size_t(kCount) * kDim);
    env.leaf2.assign(env.leaf.size(), 0);
    auto* h2 = reinterpret_cast<TreeLeafHeader*>(env.leaf2.data());
    h2->m4 = env.p.m4;
    h2->pq_bits = env.p.pq_bits;
    env.coder->flush_leaf(
        make_input(env.fp16, env.cent, nullptr, env.leaf.data(), true),
        env.leaf2.data());
    EXPECT_EQ(env.codes_of(env.leaf), env.codes_of(env.leaf2)) << GetParam();
}

INSTANTIATE_TEST_SUITE_P(QuantizerFamilies, LocalIdempotency,
    ::testing::Values("local_scalar", "local_pq"));

// local_scalar: the fp32 decode re-encodes through encode_with_leaf too.
TEST(ReencodeIdempotency, LocalScalarFp32Path) {
    Env env("local_scalar", make_data());
    std::vector<float> dec;
    env.decode(env.leaf, dec);
    const auto before = env.codes_of(env.leaf);
    std::vector<uint8_t> after(env.cs());
    for (uint32_t i = 0; i < kCount; ++i) {
        env.coder->encode_with_leaf(env.leaf.data(), &dec[size_t(i) * kDim],
                                    after.data());
        EXPECT_EQ(0, std::memcmp(&before[size_t(i) * env.cs()], after.data(),
                                 env.cs()))
            << "row " << i;
    }
}

// The fp16 staging condition, pinned from both sides. A decoded level is
// r = lo + step*c. Rounding r to fp16 moves it by up to 4.9e-4*|r|, so the
// nibble is safe while |r|/step stays far below ~1000 and can flip past it.
TEST(ReencodeIdempotency, LocalScalarFp16StagingCondition) {
    const uint16_t dim = 16;
    auto run = [&](float lo_f, float step_f, uint32_t c) {
        std::vector<float16_t> lo(dim, float16_t(lo_f)), st(dim, float16_t(step_f));
        std::vector<uint8_t> code(dim / 2, 0);
        for (uint16_t d = 0; d < dim; ++d)
            code[d / 2] = uint8_t(d % 2 == 0 ? (code[d / 2] & 0xF0) | (c & 0xF)
                                             : (code[d / 2] & 0x0F) | ((c & 0xF) << 4));
        std::vector<float> r(dim), back(dim);
        LocalScalarCoder::decode_one_with_levels(lo.data(), st.data(), code.data(), dim, r.data());
        std::vector<float16_t> staged(dim);
        cast_fp32_to_fp16(r.data(), staged.data(), dim);
        for (uint16_t d = 0; d < dim; ++d) back[d] = float(staged[d]);
        std::vector<uint8_t> again(dim / 2, 0);
        LocalScalarCoder::encode_one(back.data(), dim, lo.data(), st.data(), again.data(), nullptr);
        return std::memcmp(code.data(), again.data(), dim / 2) == 0;
    };
    // Ruler-scale offset (|r|/step ~ 100): exact through fp16.
    for (uint32_t c = 0; c < 16; ++c)
        EXPECT_TRUE(run(0.3f - 0.5f * 0.003f, 0.003f, c)) << "level " << c;
    // |r|/step ~ 1e6: fp16 cannot resolve the step, the code must not be
    // assumed stable. (Documents the condition; it is not a supported ruler.)
    bool any_flip = false;
    for (uint32_t c = 1; c < 16; ++c) any_flip = any_flip || !run(1000.f, 0.001f, c);
    EXPECT_TRUE(any_flip);
}

}  // namespace
}  // namespace sextant::tree
