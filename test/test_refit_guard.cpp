// Engine-side "never refit on reconstructions" guard (quantization-base
// P2): coders that FIT per-leaf state hard-fail when the flush input is
// flagged as coming from a reconstruction-input build without a carried
// anchor. The sanctioned flows (originals input, or anchored carries)
// must keep working.

#include <gtest/gtest.h>

#include "tree/leaf_coder.hpp"
#include "tree/coders/coder_factory.hpp"
#include "tree/tree_nodes.hpp"

#include <cstring>
#include <memory>
#include <vector>

namespace sextant::tree {
namespace {

struct CoderEnv {
    CoderParams p;
    std::unique_ptr<LeafCoder> coder;
    std::vector<uint8_t> leaf;

    explicit CoderEnv(const char* family) {
        p.dim = 16;
        p.m4 = 4;  // normalized to dim by the factory for local_scalar
        p.pq_bits = 4;
        p.metric = MetricKind::L2Sq;
        p.has_ip_bias = false;
        coder = make_leaf_coder(family, p, /*for_open=*/false);
        leaf.assign(coder->extent_bytes(8, 0, 0), 0);
    }
};

// A tiny leaf flush input over two synthetic rows.
static LeafCoder::LeafFlushInput make_input(CoderEnv& env,
                                           bool from_recons,
                                           const uint8_t* anchor) {
    static std::vector<float16_t> vecs;
    static std::vector<float> cent;
    vecs.assign(8 * env.p.dim, float16_t(0.25f));
    cent.assign(env.p.dim, 0.25f);
    LeafCoder::LeafFlushInput in;
    in.count = 8;
    (void)0;
    in.fp16_vecs = vecs.data();
    in.centroid_f32 = cent.data();
    in.ip_biases = nullptr;
    in.summary_size = 0;
    in.anchor_leaf = anchor;
    in.from_reconstructions = from_recons;
    return in;
}

TEST(RefitGuard, LocalScalarFailsOnReconstructions) {
    CoderEnv env("local_scalar");
    auto in = make_input(env, /*from_recons=*/true, /*anchor=*/nullptr);
    EXPECT_THROW(env.coder->flush_leaf(in, env.leaf.data()), std::runtime_error);
}

TEST(RefitGuard, LocalScalarAllowsOriginals) {
    CoderEnv env("local_scalar");
    auto in = make_input(env, /*from_recons=*/false, /*anchor=*/nullptr);
    EXPECT_NO_THROW(env.coder->flush_leaf(in, env.leaf.data()));
}

TEST(RefitGuard, LocalPqFailsOnReconstructions) {
    CoderEnv env("local_pq");
    auto in = make_input(env, /*from_recons=*/true, /*anchor=*/nullptr);
    EXPECT_THROW(env.coder->flush_leaf(in, env.leaf.data()), std::runtime_error);
}

TEST(RefitGuard, LocalPqAllowsOriginals) {
    CoderEnv env("local_pq");
    auto in = make_input(env, /*from_recons=*/false, /*anchor=*/nullptr);
    EXPECT_NO_THROW(env.coder->flush_leaf(in, env.leaf.data()));
}

}  // namespace
}  // namespace sextant::tree
