# Filter Summary Freshness — closing the stale-ancestor correctness hole

Status: IMPLEMENTED (engine commit ab5853b + follow-up domain-rounding fix;
2026-10-01). As-built deviations recorded in §9.
Date: 2026-10-01
Depends on: behavioral dedup/order fixes landed 2026-10-01 (see
`src/tree/ivf_tree_search.cpp` git history, same day); supersedes the
"known residual corner" documented in that change.
Blocks: format freeze (beta gap 7) — this change bumps the manifest
version; it must ride BEFORE the freeze or never.

## 1. Problem

Every structure used to PRUNE (skip reading data) must be no older than
the data it governs. Today that invariant holds only by accident:

| Structure | After insert | Freshness |
|---|---|---|
| Leaf filter summaries | eagerly widened (min/max widen, bloom OR) | fresh |
| Ancestor child-entry summaries | never updated | stale-NARROW — unsound |
| Cardinality table | only rebuilt at vacuum | stale-zero — safe direction |
| `estimate_numeric_selectivity` | reads stale ancestors | masked oracle |

The accident (why nothing visibly broke for years): an inserted
out-of-range value (e.g. year=2025 past a max of 2024) matches zero stale
root summaries → the estimator returns 0 → floored to 0.0001 → selectivity
< 0.01 → brute-force filtered fallback → which (historically) walked EVERY
leaf and consulted the FRESH leaf summaries → rows found. Staleness and
the fallback trigger cancel out.

Two real defects hide under that cancellation:

1. **Router unsoundness (pre-existing, live).** With `k_root ≤ 100`, an
   out-of-range insert into subtree A while another subtree B's range
   covers the value gives estimate ≥ 1/k_root ≥ 1% → routed path → A is
   pruned by its stale summary → silently missing hits (non-empty
   results, no error). Found while fixing the filtered duplicate-row_ids
   issue (2026-10-01): an attempt to widen ancestors on insert broke
   `TreeInsertDelete.InsertWithFilterColumns` exactly this way.
2. **Fallback cost.** The fallback's correctness historically required
   scanning all leaves (O(all leaves)); at 1B rows that is a per-query
   liability. The 2026-10-01 rewrite added summary-pruned DFS with a
   zero-leaf→unpruned retry — sound, but the retry fires on the stale
   path and the residual corner (large-`k_root` + out-of-range insert +
   a rare in-range predicate served by another subtree) remains.

## 2. Root cause: range ≠ membership

The estimator converts "the value is inside this subtree's [min,max]" into
"this subtree probably matches". Min/max encodes a 1-D range; Eq rarity is
0-D membership information. No freshness policy can fix an estimator that
never had the information — which is why "just widen ancestors" makes
things WORSE: it turns the safe 0-estimate (→ exhaustive fallback, correct
answer) into a confident 0.25-estimate (→ routed path, missing answer).

## 3. Design: monotone membership summaries

### 3.1 The merge algebra decides the structure

Summary slots are fixed-size and combined with `merge_filter_summary`
(an OR). Insert-time widening is only correct for OR-mergeable structures:

- min/max — OR-mergeable (widen) ✓
- bloom — OR-mergeable (bits only set; FPs only grow) ✓
- histograms / counters — NOT OR-mergeable (counts double-count) ✗

Therefore: numeric columns gain **blooms**, not histograms. Deletes and
vacuum need no new machinery: OR-structures only ever over-approximate
after removals — conservative forever, by construction.

### 3.2 Summary layout v2 (format change)

Extend `write_filter_summary`'s layout (`src/tree/filter_column_write.hpp`)
with a numeric-bloom section, mirroring the string section:

```
[n_numeric:u8]
[n_numeric × (col_id:u8, min:f64, max:f64)]          (unchanged)
[n_numeric_bloom:u8]                                 (NEW)
[n_numeric_bloom × (col_id:u8, n_bits:u16, bloom)]   (NEW — same shape
                                                      as string blooms)
[n_string_bloom:u8] ...                              (unchanged)
[n_set_bloom:u8] ...                                 (unchanged)
```

- Hash the 8-byte double representation produced by `detail::read_numeric`
  (int32/int64 exact; float via its double promotion — consistent with
  how predicates compare).
- Gate: build the numeric bloom only when the column's distinct count ≤
  `kBloomThreshold` (150), same policy as strings. High-cardinality
  numerics keep min/max-only (no worse than today).
- `merge_filter_summary` gains the section: min/max widen, numeric blooms
  OR — one code path, used by build-time ancestor propagation, insert-time
  leaf widening, and ancestor widening alike.
- `Schema::summary_size()` grows accordingly → every extent that embeds
  summaries (leaf headers, node child entries) resizes → **manifest format
  version bump (v1 → v2)**. Per repo doctrine (`AGENTS.md`): no legacy
  support; every existing tree rebuilds, including the DuckDB
  extension's committed fixture `sextant-duckdb/test/data/small.tree`.

### 3.3 Insert widens ancestors

Resurrect `widen_ancestor_summaries_(leaf_id, add)` (written and
mechanically validated in the 2026-10-01 session; reverted only because
the estimator wasn't ready):

- After merging the new points' summary into the leaf, walk the
  root→leaf path and merge the same delta into each ancestor's child
  entry.
- Walk via the FILE, not `mmap_base_` (splits earlier in the same
  `insert_batch` may have relocated nodes; established discipline —
  see `add_child_to_parent_`).
- Fixed-size slot, monotone widening → safe in-place rewrite; the node
  header CRC covers the header only, not child entries.
- Cost: O(depth) node read-modify-writes per touched leaf per batch —
  negligible against the leaf extent rewrite insert already pays.
- `commit_mutable_` → `remap_()` already refreshes the mmap, so searches
  in the same session see widened ancestors.

### 3.4 Membership-aware selectivity estimation

`estimate_numeric_selectivity` (`src/tree/filter_scan.hpp`) — for `Eq`
predicates on numeric columns:

1. Count root children whose numeric bloom for the column contains
   h(pred.value) → `hits`.
2. FP-correct for fanout: `hits_adj = max(0, hits − fpr · n_root)` where
   fpr is the bloom's designed false-positive rate. Without this, a
   256-wide root inflates a true-zero estimate to ~1%, right at the
   fallback threshold.
3. Estimate = `hits_adj / n_root`; fall back to the existing
   range-overlap estimate when the child has no numeric bloom for the
   column (untracked high-cardinality column).
4. Range predicates (Gt/Ge/Lt/Le/Between) keep min/max semantics.

String `Eq` estimation (currently 1.0 when the cardinality table is
absent) gets the same treatment over the existing string blooms.

Semantics are unchanged in shape — still a subtree-fraction proxy under
balanced-subtree assumptions — only the membership signal changes from
range to bloom.

### 3.5 Net behavior after the change

- Rare/new value → blooms say no → estimate ≈ 0 → fallback triggers **on
  correct data instead of staleness**; the fallback's pruned DFS visits
  exactly the (few) subtrees whose blooms hit.
- Common value → many bloom hits → routed path, where FRESH ancestors no
  longer prune away truth (defect 1 closed).
- The zero-leaf→unpruned retry in the fallback stays as a defensive
  assertion (log loudly if it ever fires — it would indicate a
  freshness bug, not a workload).

## 4. Alternatives considered (rejected)

- **Update the cardinality table on insert** — fixes estimation but not
  pruning soundness; two structures, one fixed, one still stale.
- **"Mutated tree" flag disabling ancestor pruning** — needs a persistent
  on-disk signal (a format change anyway) and forfeits pruning on exactly
  the trees that grow — the 1B streaming use case.
- **Histograms per subtree** — not OR-mergeable; breaks the merge algebra
  that makes insert-widening a single merge.
- **Status quo** — correct only via the accident; the fallback pays
  O(all leaves) and defect 1 stays.

## 5. Test plan

- **Freshness property test** (the contract this design buys):
  `insert → filtered search finds the rows` across BOTH route decisions —
  (a) a rare inserted value (must trigger the fallback via blooms and
  return it), (b) a common inserted value (must be findable on the routed
  path — the `InsertWithFilterColumns` regression, now meaningful rather
  than accidental), (c) the adversarial corner: large-`k_root` build,
  insert an out-of-range value into subtree A whose value sits inside
  subtree B's range (defect 1's reproducer — fails today).
- **Estimator parity**: bloom-based Eq estimate within tolerance of the
  cardinality table's exact count on categorical fixtures.
- **FP-correction sanity**: a value absent from a 256-root tree must
  still estimate < 1% (below the fallback threshold).
- **Merge algebra**: build → ancestor summary equals OR of leaf
  summaries (extend `InternalNodeSummariesPopulated`); insert → ancestor
  bloom is a superset of every leaf bloom beneath it.
- **Existing suites** (release + ASAN) green; format bump covered by the
  version-rejection tests (`kManifestFormatVersion`).

## 6. Residual limitations (accepted)

- Bloom FPs bias the estimate HIGH: a rare value can look non-rare and
  skip the fallback. With fresh ancestors this degrades recall to probe
  coverage (an ANN-quality knob), never correctness — the value IS
  findable when probed. FP-corrected estimation keeps the bias small.
- Numeric columns with > 150 distinct values have no bloom → range-only
  estimation and pruning for them (unchanged from today).
- The 0.0001 selectivity floor remains the "unknown value" convention.

## 7. Sequencing

1. Landed 2026-10-01 (behavioral, no format change): brute-force dedup +
   total order, batch per-query predicate fix, filtered W slack,
   summary-pruned fallback DFS with zero-leaf retry.
2. THIS design (format v2): numeric blooms + ancestor widening +
   membership estimator + tests. Must land before format freeze.
3. After engine release: retire `sextant-python`'s
   `_dedup_sort_truncate` + `k+64` over-fetch workaround.

## 9. As-built deviations and follow-ups (2026-10-01, commit ab5853b;
updated 2026-10-02)

- **Numeric-bloom PRUNING is now ENABLED in `summary_may_match`** (Eq
  only; range predicates keep min/max). Sound after two fixes: (a) the
  predicate literal is hashed in the column's domain
  (`round_numeric_to_domain`, shared by estimator and pruner so they
  cannot disagree on rounding); (b) CONSTANT bloom modulus — every bloom
  uses the full bit budget (`bloom_full_bits`), because ORing blooms
  with different n_bits loses membership (bit positions are
  hash % n_bits; measured: insert-then-filtered-search returned zero
  rows when a 1-value insert delta merged into a 10-value leaf bloom).
  The domain fix also repairs a latent Float range false-prune (a leaf
  of all-0.1f, min=max=0.10000000149…, pruned by the raw double 0.1).
- **`add_child_to_parent_` bonus fix**: split siblings' child entries now
  inherit the pre-split summary (were zeroed → numeric [0,0] range →
  false-prune risk).
- **Torn-write caveat**: `widen_ancestor_summaries_` rewrites ancestor
  node pages in place before `commit_mutable_`; a crash mid-batch leaves
  ancestors no narrower than the pre-batch state (over-proposal = safe),
  but a torn multi-page node write corrupts a summary undetectably (headers
  only carry header CRCs). Consistent with the tree engine's existing
  no-ACID mutation posture; segment v3's journal removes the window.
- **Space cost**: every numeric column's summary slot grows by a full
  bloom budget (~183 B at threshold 150) even when the column turns out
  high-cardinality (slot stored, n_bits=0). Leaf headers and node child
  entries all pay it. Needs a measured cold-bytes delta on a
  numeric-filtered corpus (geocoder) per BENCHMARK_RULES; possible layout
  refinement: gate the slot on cardinality mode known at build time.
- **FP constant**: `kBloomDesignedFpr = 0.0194` is now an UPPER BOUND
  (full-budget blooms are sparser than the design point); the estimator's
  correction can only over-subtract — conservative toward the fallback.

Translation to the segmented storage design lives in the workspace-root
`docs/filter-summary-freshness-segment-translation.md`.
