#pragma once

/// @file tree_manifest.hpp
/// TOML manifest for the IVF tree, serialized via cpptoml.
///
/// The manifest stores build-time parameters and search-time routing config.
/// It's stored as a TOML blob inside the tree file (at the page range pointed
/// to by the superblock's config_page/config_pages).
///
/// The manifest is NOT the source of truth for structural pointers (root,
/// codebook, bitmap) — those are in the superblock. The manifest holds
/// parameters that the search path needs (dim, m4, n_probe, routing gaps, etc.)
/// and that the estimator/builder computed.

#include <sextant/schema.hpp>

#include <cstdint>
#include <string>

namespace sextant::tree {

/// Tree manifest: all parameters needed to search the tree.
///
/// Format v1: the manifest carries [meta].format_version = 1; parsing
/// rejects any other version (no legacy trees are supported — the format
/// was frozen at v1 and everything older was dev-only).
struct TreeManifest {
    // [meta]
    /// 32-char lowercase hex UUID (random, generated at build). Identifies
    /// the tree independent of its file path — the DuckDB extension stores
    /// it in the DuckDB-side index metadata and verifies it on every open
    /// (stale/wrong-file detection). MANDATORY in the format: serialization
    /// throws on an unset/short uuid and parsing rejects manifests without
    /// one (format is pre-freeze; there are no legacy trees).
    std::string uuid;

    // [index]
    uint32_t dim = 0;
    uint16_t m4 = 0;             // PQ subquantizers for scan codes
    uint8_t  scan_pq_bits = 4;   // bits per PQ code (4 or 8)
    std::string quantizer_type = "pq";
    uint32_t prq_nsplits = 0;
    uint8_t  metric = 0;           // MetricKind as uint8_t (0=L2Sq, 1=InnerProduct)
    bool scalar_row_bias = false;  // scalar-family leaves carry a per-row fp16
                                   // bias block (L2 builds since the ||x|^2
                                   // sweep fix; IP trees imply it via metric)

    // [tree]
    uint16_t depth = 0;
    uint32_t k_root = 0;          // branching factor at root
    uint32_t k_l1 = 0;            // depth-3: actual root branching (n L1 nodes).
                                  // 0 = depth <= 2 (root children = L1 or leaves).
    uint32_t leaf_capacity = 0;   // max vectors per leaf
    uint64_t n_vectors = 0;       // LOGICAL row count: input rows indexed
                                  // at build, pre-closure-replication
                                  // (mutations adjust it; leaves may hold
                                  // more rows after closure replication)
    uint32_t n_leaves = 0;
    uint32_t n_probe_l0 = 0;      // probe count at level 0
    uint32_t n_probe_ln = 0;      // probe count at deeper levels

    // [routing]
    float adaptive_probe_gap = 0.0f;  // 0 = disabled, >0 = gap threshold
    float median_lid = 0.0f;          // median local intrinsic dimensionality
    uint32_t pca_dims = 0;            // PCA routing dims (0 = no PCA routing)
    float probe_fraction = 0.0f;      // default probe budget as a corpus
                                     // fraction (0 = count routing; new
                                     // builds persist min(0.5, 500K/n) —
                                     // fixed vectors-probed-per-query)

    // [partition]
    float balance_factor = 4.0f;

    // [schema]  (Phase A; empty = no filter columns)
    Schema schema;                 // empty = no filter columns
    uint32_t summary_size = 0;     // schema-determined summary size (0 = none)

    // [lineage]  (design doc: "lineage per segment" — synthesis §3.2 /
    // quantization-base P2). Records WHERE this tree's fitted state came
    // from: the build input, the parent tree for rebuilds/carries, the
    // routing-basis origin, and the reconstruction generation. Optional
    // on disk: absent = pre-lineage tree, provenance unknown.
    struct Lineage {
        /// Build input: source path, or "reconstructions:<tree path>" when
        /// built with --input-tree (generation >= 1 by definition).
        std::string built_from;
        /// Parent tree uuid for rebuilds/carries (--carry-routing /
        /// --anchor-quantizers); empty = fresh build, no parent.
        std::string parent_tree;
        /// Comma list of carried pieces: quantizers,centroids,pca,plane,
        /// membership (Gate-0d). Empty = nothing carried.
        std::string carried;
        /// Routing PCA basis origin: "moments" (exact, from the build
        /// input's accumulated moments — the default), "sample-sketch"
        /// (legacy randomized 20k sketch), "carried", "none" (no PCA).
        std::string basis_origin;
        /// Reconstruction generation: 0 = built from originals; +1 per
        /// build from a tree's reconstructions. Drift/decay analysis keys
        /// off this (gate 0 generation-decay results).
        uint32_t generation = 0;
        /// Coder family/version tag (quantizer family + coder format).
        /// Fitted state is owned and carried per lineage (P2) — this is
        /// the identity callers compare when mixing trees.
        std::string coder;
        bool empty() const {
            return built_from.empty() && parent_tree.empty() &&
                   carried.empty() && basis_origin.empty() &&
                   generation == 0 && coder.empty();
        }
    };
    Lineage lineage;
};

/// Serialize a TreeManifest to a TOML string.
std::string manifest_to_toml(const TreeManifest& m);

/// Generate a fresh random 32-char lowercase-hex tree UUID (v4-shaped).
std::string generate_tree_uuid();

/// Parse a TOML string into a TreeManifest. Throws on parse error or
/// missing required fields.
TreeManifest manifest_from_toml(const std::string& toml);

}  // namespace sextant::tree
