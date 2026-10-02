#pragma once

/// @file filter_scan.hpp
/// Search-time filter evaluation: summary pruning + per-candidate predicate
/// checking (Phase D).
///
/// This module reads the on-disk filter column data (written by Phase C's
/// filter_column_write.hpp) from the mmap'd leaf extent and evaluates
/// predicates. It has two modes:
///
/// 1. **Summary check** (leaf-level pre-filter): reads the leaf's summary
///    region (numeric min/max + string/set blooms) and checks whether the
///    leaf CAN contain a matching vector. Used to skip entire leaves before
///    scanning.
///
/// 2. **Per-candidate check** (inline filter): reads a single candidate's
///    filter column values from the leaf and evaluates all predicates. Used
///    during the FastScan loop to reject non-matching candidates.
///
/// All filter column data is read from the mmap'd leaf — zero copies, zero
/// allocations on the hot path.

#include "sextant/schema.hpp"
#include "sextant/types.hpp"
#include "tree/tree_nodes.hpp"
#include "filter_hash.hpp"

#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <string_view>

// arm_neon.h must be included OUTSIDE any namespace (GCC declares every NEON
// intrinsic inside it — including it within `namespace sextant::tree` puts
// vld1q_s32 etc. into the namespace and breaks intrinsic argument types).
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FILTER_HAS_NEON 1
#else
#define FILTER_HAS_NEON 0
#endif

namespace sextant::tree {

// ===========================================================================
// On-disk filter column layout reader
// ===========================================================================

/// Locates the filter column regions within a mmap'd leaf extent.
/// Computed once per leaf, then used for per-candidate lookups.
struct LeafGeometry;  // tree/leaf_coder.hpp

struct LeafFilterLayout {
    uint32_t count = 0;               // live vector count
    uint32_t n_blocks = 0;
    uint32_t block_bytes = 0;
    uint32_t codes_per_block = 0;
    uint32_t summary_size = 0;

    // Pointers into the mmap'd leaf (all relative to leaf_ptr):
    const uint8_t* codes = nullptr;
    const uint8_t* row_ids_base = nullptr;  // NOT 8-aligned for scalar
                                               // leaves — use load_rowid()
    // Filter column data starts after row_ids.
    const uint8_t* filter_base = nullptr;

    /// Compute the layout for a mmap'd leaf. leaf_ptr = start of leaf extent.
    /// NOTE: this overload assumes the global-PQ FastScan layout; prefer
    /// from_geometry() with the owning LeafCoder's geometry() — the offsets
    /// differ for the scalar / local families.
    static LeafFilterLayout compute(const uint8_t* leaf_ptr, uint16_t m4,
                                     uint8_t pq_bits,
                                     uint32_t summary_size);

    /// Family-agnostic layout from a LeafGeometry (the LeafCoder-computed
    /// row_ids / filter offsets). Fixes the hardcoded-global-PQ offset bug
    /// for scalar / local families.
    static LeafFilterLayout from_geometry(const uint8_t* leaf_ptr,
                                          const struct LeafGeometry& geo);
};

/// View into a single column's on-disk data within a leaf.
/// For fixed-width: data[i] is at base + i * width.
/// For string: offsets[i], lengths[i], hashes[i], data region.
/// For set: counts[i], offsets[i], hashes region, data region.
struct ColumnView {
    ColumnType type = ColumnType::Int32;

    /// Per-row NULL flags (1 = NULL), count entries, or nullptr for
    /// non-nullable columns / legacy trees.
    const uint8_t* nulls = nullptr;

    // Fixed-width.
    const uint8_t* fixed_base = nullptr;
    uint8_t fixed_width = 0;

    // String.
    const uint32_t* str_offsets = nullptr;  // byte offset into str_data
    const uint16_t* str_lengths = nullptr;
    const uint32_t* str_hashes = nullptr;
    const char*     str_data = nullptr;

    // Set.
    const uint8_t*  set_counts = nullptr;
    const uint32_t* set_offsets = nullptr;  // element index into set_hashes
    const uint32_t* set_hashes = nullptr;   // total_elements entries
    const uint8_t*  set_data = nullptr;     // [u16 len][bytes] per element
};

/// Parse the filter column regions from a mmap'd leaf. Returns one ColumnView
/// per schema column. The schema MUST match the schema the leaf was built with.
/// `filter_base` is the start of the filter column data region (from LeafFilterLayout).
/// After the fixed-width columns (in schema order), string columns, then set columns.
///
/// Returns views in schema column order. The vector is sized to schema.columns.size().
std::vector<ColumnView> parse_filter_columns(const uint8_t* filter_base,
                                              uint32_t count,
                                              const Schema& schema);

// ===========================================================================
// Per-candidate predicate evaluation
// ===========================================================================

/// Evaluate a single predicate against a candidate's filter column value.
/// `col` is the ColumnView for the predicate's column. `idx` is the local
/// vector index within the leaf.
/// Returns true if the candidate passes the predicate.
///
/// NOTE: This overload CANNOT evaluate geo predicates (GeoBox, GeoRadius),
/// which span two columns (latitude + longitude). For geo ops use
/// eval_predicate_geo(), which has access to all column views. When called
/// with a geo op this returns true (no-op) — callers that support geo must
/// route through eval_predicate_geo instead.
bool eval_predicate(const ColumnView& col, uint32_t idx, const Predicate& pred);

/// Evaluate a geo predicate (GeoBox, GeoRadius) against a candidate.
/// `lat_col` / `lng_col` are the ColumnViews for the latitude and longitude
/// columns respectively. `idx` is the local vector index within the leaf.
/// Returns true if the candidate passes.
bool eval_predicate_geo(const ColumnView& lat_col, const ColumnView& lng_col,
                         uint32_t idx, const Predicate& pred);

/// Great-circle distance between two lat/lng points (degrees) in kilometers.
/// Uses the haversine formula. Scalar (NEON has no native trig).
inline double haversine_km(double lat1, double lng1,
                            double lat2, double lng2) {
    constexpr double kEarthRadiusKm = 6371.0;
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double dlat = (lat2 - lat1) * kDegToRad;
    const double dlng = (lng2 - lng1) * kDegToRad;
    const double a = std::sin(dlat / 2.0) * std::sin(dlat / 2.0) +
        std::cos(lat1 * kDegToRad) * std::cos(lat2 * kDegToRad) *
        std::sin(dlng / 2.0) * std::sin(dlng / 2.0);
    return kEarthRadiusKm * 2.0 * std::atan2(std::sqrt(a), std::sqrt(1.0 - a));
}

/// Evaluate ALL predicates against a candidate. Returns true only if ALL pass.
/// `cols` has one ColumnView per schema column; predicates reference columns
/// by name (resolved to index via schema). Geo predicates (GeoBox, GeoRadius)
/// reference two columns: the latitude column (pred_col_indices[p]) and the
/// longitude column (geo_lng_col_indices[p]).
inline bool eval_all_predicates(const std::vector<ColumnView>& cols,
                                 const Schema& schema, uint32_t idx,
                                 const std::vector<Predicate>& preds,
                                 const std::vector<uint32_t>& pred_col_indices,
                                 const std::vector<uint32_t>& geo_lng_col_indices = {}) {
    for (uint32_t p = 0; p < preds.size(); ++p) {
        const auto& pred = preds[p];
        if (pred.op == PredicateOp::GeoBox ||
            pred.op == PredicateOp::GeoRadius) {
            const uint32_t lng_col = (p < geo_lng_col_indices.size())
                ? geo_lng_col_indices[p] : UINT32_MAX;
            if (lng_col >= cols.size()) return false;  // misconfigured
            if (!eval_predicate_geo(cols[pred_col_indices[p]],
                                    cols[lng_col], idx, pred))
                return false;
        } else {
            if (!eval_predicate(cols[pred_col_indices[p]], idx, pred))
                return false;
        }
    }
    return true;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FILTER_HAS_NEON 1
#else
#define FILTER_HAS_NEON 0
#endif

// ===========================================================================
// SIMD batch predicate evaluation (4 candidates at once for numeric columns)
// ===========================================================================

/// Evaluate a single int32 equality predicate for 4 candidates using SIMD.
/// Returns a 4-bit mask: bit j set = candidate (start_idx + j) passes.
/// For non-int32-eq predicates, falls back to scalar (returns appropriate bits).
inline uint32_t eval_predicate_batch4(const ColumnView& col, uint32_t start_idx,
                                       const Predicate& pred) {
    // Only optimize the common case: int32 Eq/Lt/Le/Gt/Ge/Between.
    // Other types fall back to scalar per-element.
    if (col.type != ColumnType::Int32) {
        uint32_t mask = 0;
        for (uint32_t j = 0; j < 4; ++j) {
            if (eval_predicate(col, start_idx + j, pred))
                mask |= (1u << j);
        }
        return mask;
    }

    const int32_t* vals = reinterpret_cast<const int32_t*>(col.fixed_base) + start_idx;
    const int32_t pv = static_cast<int32_t>(pred.value);
    const int32_t pv2 = static_cast<int32_t>(pred.value2);

#if FILTER_HAS_NEON
    const int32x4_t v = vld1q_s32(vals);
    // NEON comparisons return uint32x4_t lane masks directly — no
    // reinterpret needed (gcc rejects the s32 reinterpret clang accepted).
    uint32x4_t cmp;
    switch (pred.op) {
        case PredicateOp::Eq:
            cmp = vceqq_s32(v, vdupq_n_s32(pv)); break;
        case PredicateOp::Lt:
            cmp = vcltq_s32(v, vdupq_n_s32(pv)); break;
        case PredicateOp::Le:
            cmp = vcleq_s32(v, vdupq_n_s32(pv)); break;
        case PredicateOp::Gt:
            cmp = vcgtq_s32(v, vdupq_n_s32(pv)); break;
        case PredicateOp::Ge:
            cmp = vcgeq_s32(v, vdupq_n_s32(pv)); break;
        case PredicateOp::Between: {
            const uint32x4_t ge_lo = vcgeq_s32(v, vdupq_n_s32(pv));
            const uint32x4_t le_hi = vcleq_s32(v, vdupq_n_s32(pv2));
            cmp = vandq_u32(ge_lo, le_hi);
            break;
        }
        default:
            // Fall through to scalar for NotEq, In, NotIn.
            cmp = vdupq_n_u32(0); break;
    }
    // Extract 4-bit mask: each lane is 0xFFFFFFFF (pass) or 0 (fail).
    // Take the MSB of each lane → narrow to 4 bits.
    uint32_t words[4];
    vst1q_u32(words, cmp);
    uint32_t mask = 0;
    for (uint32_t j = 0; j < 4; ++j)
        if (words[j]) mask |= (1u << j);
    // If op was NotEq/In/NotIn, cmp is all-zero → scalar fallback.
    if (pred.op == PredicateOp::NotEq || pred.op == PredicateOp::In ||
        pred.op == PredicateOp::NotIn) {
        mask = 0;
        for (uint32_t j = 0; j < 4; ++j)
            if (eval_predicate(col, start_idx + j, pred)) mask |= (1u << j);
    }
    return mask;
#endif
    // Scalar fallback.
    uint32_t smask = 0;
    for (uint32_t j = 0; j < 4; ++j) {
        const int32_t val = vals[j];
        bool pass = false;
        switch (pred.op) {
            case PredicateOp::Eq:      pass = (val == pv); break;
            case PredicateOp::Lt:      pass = (val < pv); break;
            case PredicateOp::Le:      pass = (val <= pv); break;
            case PredicateOp::Gt:      pass = (val > pv); break;
            case PredicateOp::Ge:      pass = (val >= pv); break;
            case PredicateOp::Between: pass = (val >= pv && val <= pv2); break;
            default: pass = eval_predicate(col, start_idx + j, pred); break;
        }
        if (pass) smask |= (1u << j);
    }
    return smask;
}

/// Evaluate ALL predicates for 4 candidates. Returns a 4-bit mask:
/// bit j set = candidate (start_idx + j) passes ALL predicates.
inline uint32_t eval_all_predicates_batch4(
    const std::vector<ColumnView>& cols, const Schema& schema,
    uint32_t start_idx,
    const std::vector<Predicate>& preds,
    const std::vector<uint32_t>& pred_col_indices,
    const std::vector<uint32_t>& geo_lng_col_indices = {}) {
    // Start with all candidates passing; AND out failures.
    uint32_t mask = 0xF;
    for (uint32_t p = 0; p < preds.size() && mask; ++p) {
        const auto& pred = preds[p];
        if (pred.op == PredicateOp::GeoBox ||
            pred.op == PredicateOp::GeoRadius) {
            // Geo predicates span two columns and use scalar trig; evaluate
            // per-candidate (haversine is the documented scalar exception).
            const uint32_t lng_col = (p < geo_lng_col_indices.size())
                ? geo_lng_col_indices[p] : UINT32_MAX;
            if (lng_col >= cols.size()) { mask = 0; break; }
            uint32_t gmask = 0;
            for (uint32_t j = 0; j < 4; ++j) {
                if (eval_predicate_geo(cols[pred_col_indices[p]],
                                       cols[lng_col],
                                       start_idx + j, pred))
                    gmask |= (1u << j);
            }
            mask &= gmask;
        } else {
            mask &= eval_predicate_batch4(cols[pred_col_indices[p]],
                                          start_idx, pred);
        }
    }
    return mask;
}

/// Check whether a leaf's summary CAN contain a match for the given predicates.
/// Returns false if the summary definitively rules out ALL matches (bloom
/// negative or numeric range miss for any predicate). Returns true if any
/// predicate MIGHT match (conservative — never false-negatives).
///
/// `summary` points to the summary region (summary_size bytes).
bool summary_may_match(const uint8_t* summary, uint32_t summary_size,
                        const Schema& schema,
                        const std::vector<Predicate>& preds,
                        const std::vector<uint32_t>& pred_col_indices,
                        const std::vector<uint32_t>& geo_lng_col_indices = {});

/// Check a bloom filter for a hash. Returns true if the hash MAY be present
/// (bloom positive or empty bloom). False = definitely absent.
inline bool bloom_check(const uint8_t* bloom, uint16_t n_bits, uint32_t hash) {
    if (n_bits == 0) return true;  // no bloom → can't prune
    const BloomProbe bp = bloom_probe(hash);
    for (uint32_t k = 0; k < kBloomK; ++k) {
        const uint32_t bit = bloom_bit(bp, k, n_bits);
        if (!((bloom[bit / 8u] >> (bit % 8u)) & 1u))
            return false;  // bit not set → definitely absent
    }
    return true;
}

// ===========================================================================
// Numeric selectivity estimation from root-level summaries (§3.9)
// ===========================================================================

/// The designed false-positive rate UPPER BOUND of the summary blooms.
/// Since the constant-modulus fix (bloom_full_bits: every bloom uses the
/// full bit budget), the realized rate is (1 - e^{-k·n/m})^k with m/n ≥
/// 9.585 bits/element (equality at distinct = kBloomThreshold) and
/// kBloomK = 3 probes — at most 0.0194, and strictly lower for sparser
/// blooms. The estimator's FP correction uses this bound, so it can only
/// over-subtract (conservative toward the exhaustive fallback). Hardcoded
/// (std::exp is not constexpr); keep in sync with bloom_full_bits /
/// kBloomK.
inline constexpr double kBloomDesignedFpr = 0.0194;

/// Round a predicate literal to the column's comparison domain — EXACTLY
/// the rounding eval_predicate applies via typed_compare (Float narrows
/// the double to float; integers round half-away-from-zero). Numeric
/// blooms hash the promotion of the STORED domain value, so both the
/// estimator and summary_may_match must hash the predicate through this
/// rounding or the bloom systematically disagrees with eval (measured:
/// Float 0.1 literal vs stored 0.1f; Int column queried with 2025.4).
inline double round_numeric_to_domain(ColumnType type, double v) {
    switch (type) {
        case ColumnType::Float:
            return static_cast<double>(static_cast<float>(v));
        case ColumnType::Int32:
        case ColumnType::Int64:
            return static_cast<double>(std::llround(v));
        default:
            return v;
    }
}

/// Locate the numeric-bloom entry for `col_idx` in a v2 summary.
/// Returns the entry's bloom pointer and n_bits via out-params; returns
/// nullptr when the summary has no bloom for the column (pre-v2 layout or
/// n_bits == 0 — an untracked high-cardinality column).
inline const uint8_t* find_numeric_bloom(const uint8_t* summary,
                                          uint32_t summary_size,
                                          uint32_t col_idx,
                                          uint16_t* n_bits_out) {
    if (summary_size == 0 || summary == nullptr) return nullptr;
    const uint32_t bloom_alloc = Schema::bloom_max_bytes(kBloomThreshold);
    const uint8_t* p = summary;
    const uint8_t n_numeric = *p++;
    p += static_cast<size_t>(n_numeric) * 17;
    const uint8_t n_bloom = *p++;
    for (uint8_t i = 0; i < n_bloom; ++i) {
        const uint8_t cid = *p++;
        uint16_t nb;
        std::memcpy(&nb, p, 2); p += 2;
        if (cid == col_idx) {
            if (nb == 0) return nullptr;  // no bloom for this column
            *n_bits_out = nb;
            return p;
        }
        p += bloom_alloc;
    }
    return nullptr;
}

/// Locate the string-bloom entry for `col_idx` (same shape as numeric).
inline const uint8_t* find_string_bloom(const uint8_t* summary,
                                          uint32_t summary_size,
                                          uint32_t col_idx,
                                          uint16_t* n_bits_out) {
    if (summary_size == 0 || summary == nullptr) return nullptr;
    const uint32_t bloom_alloc = Schema::bloom_max_bytes(kBloomThreshold);
    const uint8_t* p = summary;
    const uint8_t n_numeric = *p++;
    p += static_cast<size_t>(n_numeric) * 17;
    const uint8_t n_num_bloom = *p++;
    p += static_cast<size_t>(n_num_bloom) * (3 + bloom_alloc);
    const uint8_t n_string = *p++;
    for (uint8_t i = 0; i < n_string; ++i) {
        const uint8_t cid = *p++;
        uint16_t nb;
        std::memcpy(&nb, p, 2); p += 2;
        if (cid == col_idx) {
            if (nb == 0) return nullptr;
            *n_bits_out = nb;
            return p;
        }
        p += bloom_alloc;
    }
    return nullptr;
}

/// Estimate the selectivity of a single numeric predicate from root-level
/// child summaries.
///
/// Eq predicates (the 0-D membership case): count root children whose
/// numeric bloom for the column contains h(pred.value), subtract the
/// expected false-positive count (fpr · n_root) so a large fanout cannot
/// inflate a true-zero estimate to ~2% — right at the fallback threshold —
/// and return the corrected fraction. A child without a numeric bloom for
/// the column (untracked high-cardinality numeric) falls back to the
/// min/max range-overlap signal for that child, conservatively counted as
/// a hit when the point lies inside [min, max].
///
/// Range predicates (gt/ge/lt/le/between) keep min/max semantics: the
/// fraction of root children whose [min, max] overlaps the matching range.
/// This is an OVERESTIMATE of true selectivity (uniform distribution
/// assumed within each subtree), which is conservative for W sizing.
///
/// `root_summaries` = array of pointers to each root child's summary region.
/// `n_root_children` = number of root children.
/// `summary_size` = byte size of each summary.
inline float estimate_numeric_selectivity(
    const uint8_t* const* root_summaries, uint32_t n_root_children,
    uint32_t summary_size, const Schema& schema,
    const Predicate& pred, uint32_t col_idx) {

    if (n_root_children == 0 || summary_size == 0) return 1.0f;

    // Determine the matching range [lo, hi] for this predicate.
    double lo = -std::numeric_limits<double>::max();
    double hi = std::numeric_limits<double>::max();
    switch (pred.op) {
        case PredicateOp::Eq:      lo = hi = pred.value; break;
        case PredicateOp::Gt:      lo = pred.value; break;  // open, but [min,max] check is the same
        case PredicateOp::Ge:      lo = pred.value; break;
        case PredicateOp::Lt:      hi = pred.value; break;
        case PredicateOp::Le:      hi = pred.value; break;
        case PredicateOp::Between: lo = pred.value; hi = pred.value2; break;
        default: return 1.0f;  // NotEq, In, NotIn: can't estimate range.
    }

    const bool membership = (pred.op == PredicateOp::Eq);
    // Hash the predicate in the COLUMN'S DOMAIN — see
    // round_numeric_to_domain (shared with summary_may_match so the
    // estimator and the pruner can never disagree on rounding).
    const ColumnType ct =
        col_idx < schema.columns.size() ? schema.columns[col_idx].type
                                        : ColumnType::Float;
    const double hash_domain = membership
        ? round_numeric_to_domain(ct, pred.value) : pred.value;
    const uint32_t probe_hash = membership
        ? filter_hash_numeric(hash_domain) : 0;

    // Count root children whose summary says they CAN contain a match.
    uint32_t matching = 0;
    for (uint32_t c = 0; c < n_root_children; ++c) {
        if (!root_summaries[c]) continue;
        const uint8_t* summary = root_summaries[c];

        if (membership) {
            // Bloom membership first (the fresh, range-independent signal).
            uint16_t n_bits = 0;
            const uint8_t* bloom = find_numeric_bloom(summary, summary_size,
                                                       col_idx, &n_bits);
            if (bloom != nullptr) {
                if (bloom_check(bloom, n_bits, probe_hash)) ++matching;
                continue;
            }
            // No bloom for this column → min/max range signal for this child.
        }

        // Range-overlap signal (range predicates; bloom-less Eq children).
        const uint8_t* p = summary;
        const uint8_t n_numeric = *p++;
        for (uint8_t i = 0; i < n_numeric; ++i) {
            const uint8_t cid = *p++;
            double mn, mx;
            std::memcpy(&mn, p, 8); p += 8;
            std::memcpy(&mx, p, 8); p += 8;
            if (cid == col_idx) {
                // Check overlap: [mn, mx] overlaps [lo, hi] iff mn <= hi && mx >= lo.
                if (mn <= hi && mx >= lo) ++matching;
                break;
            }
        }
    }

    if (membership) {
        // FP-correct for fanout: with n_root ≈ 256 children each carrying an
        // independent ~2% bloom FP chance, a true-zero value still hits ~5
        // children — enough to look non-rare and skip the (correct) fallback.
        const double hits_adj = std::max(
            0.0, static_cast<double>(matching) -
                        kBloomDesignedFpr * static_cast<double>(n_root_children));
        return static_cast<float>(hits_adj /
                                  static_cast<double>(n_root_children));
    }

    return static_cast<float>(matching) / static_cast<float>(n_root_children);
}

/// Estimate the selectivity of a string Eq predicate from root-level string
/// blooms — same membership treatment as numeric Eq. Used when the
/// cardinality table is absent (historically that case returned 1.0, i.e.
/// "no information"). A child whose string bloom is absent (high-cardinality
/// column) counts as a hit (conservative).
inline float estimate_string_selectivity(
    const uint8_t* const* root_summaries, uint32_t n_root_children,
    uint32_t summary_size, uint32_t col_idx, const Predicate& pred) {

    if (n_root_children == 0 || summary_size == 0) return 1.0f;
    if (pred.op != PredicateOp::Eq) return 1.0f;  // membership only for Eq

    const uint32_t probe_hash = filter_hash(pred.str_value);
    uint32_t hits = 0;
    uint32_t with_bloom = 0;
    for (uint32_t c = 0; c < n_root_children; ++c) {
        if (!root_summaries[c]) continue;
        uint16_t n_bits = 0;
        const uint8_t* bloom = find_string_bloom(root_summaries[c],
                                                  summary_size, col_idx,
                                                  &n_bits);
        if (bloom == nullptr) {
            ++hits;  // no bloom → conservative hit
            continue;
        }
        ++with_bloom;
        if (bloom_check(bloom, n_bits, probe_hash)) ++hits;
    }
    // FP-correct only over the children that actually probed a bloom; the
    // bloom-less children contributed conservative (certain) hits.
    const double fp = kBloomDesignedFpr * static_cast<double>(with_bloom);
    const double hits_adj = std::max(0.0, static_cast<double>(hits) - fp);
    return static_cast<float>(hits_adj / static_cast<double>(n_root_children));
}

}  // namespace sextant::tree
