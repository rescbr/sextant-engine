# Mutation gates results — insert / delete / vacuum / split over the C ABI

> 2026-12-04. Branch `mutation-capi` (worktree `sextant-engine-mut`).
> **2026-12-05 re-run** on merged main after the search fixes (commit
> `9c0a04a`: per-leaf ScanSetup rebinding at rerank + row-addressed
> fetch): the gate-2 drift curve reproduces identically (real drift, not
> the rerank bug); the gate-0b numbers below are the RE-RUN values — the
> 2026-12-04 gate-0b cells (static 0.478, splits 0.42, rebuild 0.093)
> were measured through the corrupted multi-leaf rerank path on the
> local_scalar tree and are superseded.
> Harness: `sextant-python/scripts/mutation_gates.py` (driven through the
> Python client, single-query search protocol, deterministic).
> Data: `/mnt/sextant/culturax1m/mixed/` (T2 = 1.25M×768 CulturaX mixed,
> scalar_shape, 353 leaves, plane b1g rank 128); work copies under
> `/mnt/sextant/culturax1m/mutation/` (original) and
> `/mnt/sextant/culturax1m/mutation-rerun/` (re-run). Timing/QPS cells
> deferred (concurrent build on this machine).

## What was measured

Adapted gates 0 / 0b / 2 of `docs/segmented_index_design.md` §15 to the
shipped tree format (the segmented storage itself is not implemented;
the gate SEMANTICS run over the mutated tree format):

- **Gate 0** — static accuracy of the baseline tree.
- **Gate 2** — mutate (insert a new language in 5×10k steps, delete 10k
  base rows, vacuum), recall + error after every step, drift curve.
- **Gate 0b** — codes-carry through mutation: frozen per-leaf rulers,
  bit-exact compaction, forced splits (cohere100k, leaf_capacity 200),
  rebuild-from-survivors.

Recall protocol: top-10 returned ids vs GTMM ground truth, both strict
(`@gt10`) and loose (`@gt100`), f=0.1, plane_pre_prune=0.25, code-level
rerank. GT: `gt_en_mixed.gtmm` (1000 en queries), `gt_it_it.gtmm`
(1000 it queries; inserted rows get row ids `base + original_id`).

## Drift curve (gate 2, CulturaX T2, strict recall@10)

| step                       | it recall@10 | en recall@10 |
|----------------------------|-------------|--------------|
| static (gate 0)            | —           | **0.886**    |
| +10k Italian               | 0.046       | 0.693        |
| +20k                       | 0.062       | 0.450        |
| +30k                       | 0.096       | 0.383        |
| +40k                       | 0.134       | 0.479        |
| +50k                       | 0.176       | 0.439        |
| + delete 10k base + vacuum | 0.150       | 0.429        |

Same steps, loose recall@10 vs gt100: 1.0 static → 0.998 after +50k —
**the candidate universe is intact; the loss is in stage-1 proposal
ranking at the fixed probe budget.**

Row-level error (hard-gate cells, all PASS):

- count exact after every step (`n_vectors` manifest rewrite verified by
  reopen: 1,250,000 → 1,300,000 → 1,290,000);
- **deleted_rows_returned = 0** (200 queries × top-10 vs the 10k deleted
  ids — zero false positives);
- inserted rows reachable (it recall rises monotonically with inserted
  volume; their row ids land at `base + i` exactly);
- appended plane rows are **byte-identical** to a fresh
  `PlaneWriter::adopt + encode_nibs` re-encoding of the same vector
  (5/5 rows, `scripts/dbg_plane_row`);
- delete + vacuum leaves exhaustive recall at 0.98+ (data intact).

## Gate 0b (cohere100k, leaf_capacity=200, forced splits)

| step                | recall@10 (vs fp32-exact gt100) |
|---------------------|---------------------------------|
| static              | 0.923                           |
| +5k (splits fire)   | 0.782                           |
| +10k                | 0.786                           |
| delete 5k + vacuum  | 0.806                           |
| rebuild-from-corpus | 0.903                           |

Strict top-10 vs the brute-force fp32 top-100 on a 100k×768
`local_scalar` tree; static 0.923 is the shortlist quality at f=0.2
with correct rerank (the C++ unit suite separately proves exact
self-retrieval after forced splits on 16-dim data). The
rebuild-from-corpus step recovers to ~0.90 of static — mutation drift
is (mostly) reversible by rebuilding from the survivors.

## 2026-12-05 tier-0a — root cause found and fixed
> Branch `tier0a-proposal-calibration` (worktree `sextant-engine-t0a`).
> Supersedes finding 2's "leading hypothesis" below: the drift was NOT
> an order-statistic calibration problem — it was two data-path bugs in
> the mutated plane layout. Diagnosed with
> `scripts/dbg_leaf_rank` (per-leaf stage-1 max scores / true-leaf rank
> distribution for a fixed query set, static vs mutated),
> `scripts/dbg_lane_split` (per-leaf max split by lane cohort: original
> vs appended slots), and `scripts/dbg_nib_diff` (survivor code
> drift); work artifacts under `/mnt/sextant/culturax1m/mutation-t0a/`.

### Diagnosis

Stage-1 GT-top-10 coverage of the f=0.1 probed-leaf set (dbg_leaf_rank,
300 en queries, T2): static **0.937** → post-insert **0.594** →
post-delete **0.131** — tracking the recall curve exactly (necessary
condition; stage-2 adds the rest).

Two mechanisms, both in the mutation commit path:

1. **v1 blob addressing goes stale at the first commit.** The v1 blob's
   leaf-major block offsets are frozen at build time; the sweep binds
   them against the CURRENT leaf counts. After any count-changing
   commit, every leaf after the first mutated one reads its NEIGHBOR's
   plane rows. Meanwhile `insert_batch`'s `old_plane_bytes` was gated on
   `lh->plane_offset != 0` — zero for v1 leaves — so the leaf's own
   region was left ZERO-FILLED: every original row's sign codes
   erased (dbg_lane_split: nibble popcount 0.000/4 on original lanes,
   1.998/4 on appended lanes; appended Italian lanes scored up to 5x
   the (destroyed) original max against en queries). Vacuum-only
   commits change no counts and rewrite no leaf plane regions — which
   is exactly why they were recall-neutral.
2. **Decode-noise re-encode.** delete/vacuum/split re-encoded survivor
   plane rows from DECODED leaf vectors: dbg_nib_diff measured 2.65%
   sign-bit flips vs the original codes ≈ ~5% per-row score shift —
   larger than the leaf-max statistic's ~3% cross-leaf dynamic range
   (CV 0.034), so the ranking collapsed to noise (coverage ~0.14 ≈
   random).

The order-statistic hypothesis (finding 2) was refuted as the primary
cause: per-leaf mean maxima shift only ±2-5% after inserts, with no
correlation to insert density; appended float-exact lanes are benign
once the original codes survive.

### Fix (all in src/tree/ivf_tree_mutate.cpp)

- `plane_rows_src_`: verbatim plane-row source per leaf (leaf extent,
  else the parsed v1 blob) — insert/delete/split carry instead of
  zero-fill / decode-re-encode (`carry_plane_rows` nibble compaction).
- `migrate_plane_v2_` (runs in `commit_mutable_`): one-time v1→v2
  migration — every still-blob-only leaf gets its region appended
  verbatim, then the plane header flips to the v2 layout (with
  blocks_bytes/n_blocks/alpha zeroed per parse validation) and the
  in-memory plane is re-parsed so the same writable handle sweeps
  correctly. Unmutated trees never migrate: static search is
  bit-identical (sha256 of row-id:distance results at f=0.1/0.5/1.0 on
  T2 static matches main's build byte-for-byte).
- Regression tests: `CApiMutation.PlaneCarryAndV2MigrationOnInsert`
  (fails pre-fix: codes zero-filled, no migration) and
  `CApiMutation.PlaneRecallHoldsAfterSkewedInsert`.

### New drift curve (gate 2, T2, strict recall@10, f=0.1)

| step                       | it recall@10 | en recall@10 | old en |
|----------------------------|-------------|--------------|--------|
| static (gate 0)            | —           | **0.886**    | 0.886  |
| +10k Italian               | 0.055       | **0.886**    | 0.693  |
| +20k                       | 0.096       | **0.886**    | 0.450  |
| +30k                       | 0.148       | **0.884**    | 0.383  |
| +40k                       | 0.186       | **0.884**    | 0.479  |
| +50k                       | 0.223       | **0.883**    | 0.439  |
| + delete 10k base + vacuum | 0.224       | **0.883**    | 0.429  |

it recall rises monotonically; deleted_rows_returned = 0; counts
correct after every step. Gate 0b (cohere100k, splits fire): static
0.923, +5k splits **0.923**, +10k **0.922**, delete+vacuum **0.919**
(pre-fix 0.78/0.79/0.81 — the gap there was the same stale-addressing
collapse on the in-memory handle), rebuild-from-corpus 0.903.

### Compatibility

- Unmutated trees: untouched (no migration runs without a mutation
  commit; static bit-identity verified).
- Trees mutated by PRE-fix builds carry zero-filled/re-encoded plane
  regions — the data is unrecoverable from the tree; rebuild from
  corpus (or re-attach plane) to restore stage-1 ranking. Post-fix
  mutations of such trees keep whatever codes they carry.
- The dead v1 blob extent stays in the file after migration (dead
  space; reclaim deferred).
- Deferred (timing-sensitive): QPS cost of per-leaf plane regions vs
  the blob at scale; vacuum-page reclaim.

## 2026-12-05 tier-0b — filtered insert (filter columns on the append path)

Removes the `insert_batch` filter-column rejection: inserts now persist
filter values, matching the build-time per-leaf layout.

- **Layout growth** (`IVFTreeIndex::insert_batch`,
  src/tree/ivf_tree_mutate.cpp): the batch's filter values ride as
  `std::vector<ColumnData>` (one per schema column, points.size() rows);
  per affected leaf the old rows are read (`filter_base_of` — the header
  offset when set, else geometry), the batch's rows are appended with
  `append_filter_rows`, and the leaf extent is sized from the POST-insert
  geometry: filter region at `align4(filter_offset)` (the packed u32
  arrays are written typed — UBSAN-checked; odd-count local_scalar leaves
  have a 2-aligned geometry offset, so the header offset is authoritative
  for readers, see `LeafFilterLayout::from_geometry`), plane region after
  it at align64. Extents are budgeted from the plane's ACTUAL start (a
  pre-existing ≤63-byte overhang when the filter end was unaligned is
  fixed at all three mutation sites: insert / delete / split).
- **Summaries**: recomputed EAGERLY from the full post-insert column data
  (`write_filter_summary`) — unlike delete (dirty flag + vacuum), inserted
  values can EXPAND min/max / blooms, and the recomputation closes the
  under-proposal window immediately. Ancestor child-entry summaries are
  OR-widened bottom-up after the split pass (`widen_ancestor_summaries_`)
  so the pruned DFS proposes leaves holding inserted out-of-range values;
  the widening runs before a final commit whose `reload_after_commit_`
  refreshes the resident routing nodes. Split leaves also recompute their
  summaries eagerly now.
- **CardinalityTable**: updated in lock step with the build's emission
  accounting (NULL rows skipped; string/set/numeric add per row) and the
  blob is re-serialized at commit (`card_dirty_` → new cardinality extent
  + `superblock_.set_cardinality`). Documented approximation: capped
  columns stop admitting NEW keys (the `overflowed` flag makes the search
  fall back to 1/est_distinct rather than reporting absent), and the HLL
  distinct estimate is not re-frozen — recall correctness never depends on
  this table (it steers selectivity only); per-leaf summaries gate
  correctness.
- **Deletes**: delete_batch already compacted filter columns
  (`select_filter_rows`) — verified; insert now aligns with it
  (same layout writer, same alignment discipline). Splits already
  redistributed filter columns; they now also recompute summaries.

**C ABI**: new `sextant_insert_batch_filtered(index, vectors, n,
filter_values[], filter_nulls[])` (include/sextant/sextant_c.h) —
filter-value conventions copied from `sextant_build_push_validity`
(typed per-column arrays; `sextant_str_values` / `sextant_set_values`;
per-row null bytes for nullable columns). `sextant_insert_batch` is
unchanged (source-compatible) but now fails LOUDLY on a filter-column
tree, directing callers to the filtered variant. The engine-level
`insert_batch(points)` gained an optional `filter_cols` parameter
(kept plain-insert rejection for filter trees so unfiltered callers
cannot silently desync summaries).

**sextant-python**: `SextantIndex.insert(vectors, filter_cols=...,
filter_nulls=...)` mirrors the build API shapes (`_ColSpec`: numpy
arrays / list[str] / list of lists-of-str; build additionally accepts
`(data, nullable)` tuples per column). String/Set columns take NULLs as
None entries; fixed-width columns via the `filter_nulls` dict. The
binding validates that filter_cols names ALL schema columns (the C ABI
has no length to check a short `filter_values[]` against — a short array
is caller-side UB).

### Gate 2 FILTERED cell (the hard gate): PASS

Script: `sextant-python/scripts/filtered_mutation_gate.py`; log
`/mnt/sextant/cohere100k/filtered-mutation-gate.log`; work tree
`/mnt/sextant/cohere100k/filtered-mutation/base_filtered.tree`.
Setup: cohere100k (100k x 768, local_scalar, leaf_capacity 1000, depth 2,
145 leaves) built with synthetic filter columns bucket Int32 (0..9),
lang String (l0..l4), tags Set {t0,t1}; then 20k rows inserted in 5 x 4k
steps with values OUT OF RANGE of every static per-leaf summary
(buckets 100..109, langs newlang_*, fresh set elements) + NULL years;
then 100 base + 100 inserted rows deleted, vacuum, reopen.

| step          | inserted zero-FN recall (swept path, f=0.2 rerank) |
|---------------|-----------------------------------------------------|
| +4k           | 1.0000 (fn_rows=0)                                  |
| +8k           | 1.0000 (fn_rows=0)                                  |
| +12k          | 1.0000 (fn_rows=0)                                  |
| +16k          | 1.0000 (fn_rows=0)                                  |
| +20k          | 1.0000 (fn_rows=0)                                  |
| delete+vacuum | survivors 1.0000; deleted_rows_returned = 0         |
| reopen        | 1.0000                                              |

Zero-false-negative verdict: **PASS** — every inserted row that matches
its own exact out-of-range filter value is found by a normal probe-budget
filtered search (its distance-0 self must rank in the top-10 of the
matching candidate set). The engine's "summary-pruned DFS visited zero
leaves" freshness fallback fired **zero** times across the whole run:
per-leaf AND ancestor summaries propose the mutated leaves (no
under-proposal), i.e. the pre-insert ancestor summaries were the one
staleness that DID under-propose before this change (the unpruned-retry
fallback masked it at unit scale). Deterministic; reproduced at 4k/2-step
scale identically. Recall checks only — no QPS/timing cells (per the
mutation-timing precedent).

CulturaX T2 (the gate-2 drift corpus) has no filter columns, hence the
cohere100k + synthetic-column cell.

## Findings

1. **Mutation data path is correct.** Counts, persistence across
   reopen, delete enforcement, zero deleted-row resurrections, frozen
   per-leaf rulers (local_scalar insert never refits — behavioral check
   in `test_capi_mutation.cpp` and `tests/test_mutation.py`), bit-exact
   code compaction (gate 0b compact paths copy rulers verbatim).
2. **Stage-1 (routing plane) ranking degrades after ANY leaf-rewriting
   mutation at a fixed probe budget.** Evidence:
   - f=1.0 on a mutated tree → recall 0.995 (reads are correct);
   - exhaustive search → 0.98+ (codes intact);
   - f=0.1 → strict recall 0.886 → 0.69 (insert) / 0.43 (delete), loose
     @gt100 unchanged (~1.0).
   The true top-10 rows stop being proposed; true top-100 rows still
   are. Leading hypothesis: the plane's leaf-max statistic is an
   extreme-order statistic over per-lane scores; appended lanes
   (insert) inflate mutated leaves' maxima, and deleted lanes /
   decode-noise re-encodes deflate them, so score-order selection at
   fixed f reallocates the probe budget away from the true leaves. This
   is exactly the "staleness over-proposes" regime the segmented design
   calls recall-safe — it is recall-safe at the TOP-100 level, but the
   strict top-10 pays. Fix belongs to the tier-0a proposal stage
   (per-leaf score calibration / size-normalized maxima / budget
   normalization), not to the mutation path; deferred.
3. **Splits re-encode plane rows from DECODED vectors** (originals are
   not available at split time) — an approximation the build path does
   not have; noted as a deviation from `plane_v2_mutation_design.md` §3.
4. **Delete plane rows are re-encoded from decoded vectors** (survivor
   slots), replacing the earlier verbatim-carry (tombstone) variant —
   measured identical recall, kept because it keeps the slot↔member
   alignment the sweep assumes.
5. **`rebuild_from_corpus = 0.093` was the rerank bug, not a race** —
   the 2026-12-05 re-run (post `9c0a04a`) reads 0.903; the local_scalar
   tree's multi-leaf rerank was computing distances against the wrong
   leaf's rulers. Same root cause as the old low gate-0b static.
6. **Vacuum-only commits are recall-neutral** (0.886 → 0.886): the
   commit path itself (leaf-table + superblock rewrite, manifest
   n_vectors update) is sound; PCA blob / plane extent / codebook bytes
   are byte-identical after mutation (verified by direct page compare),
   and fsck passes on mutated trees.

## Deferred cells — measured 2026-12-05 (quiet box)

Cell: mutated cold within X% of static (T2 1.25M +50k inserts, v2 plane layout,
C ABI, 1 thread single-query loop, cold caches, en_q 1000 q, f=0.1 ppp=0.25 rerank).
Static 17.3 QPS (57.7 s) vs after-50k 18.9 QPS (53.0 s): mutated cold is +9% —
the v2 per-leaf plane layout has no measurable search cost (gate passes).

Cell: insert throughput, 5 x 10k it rows: 9.6k / 20.0k / 17.2k / 15.7k / 19.6k
rows/s (step 1 includes the one-time v1->v2 migration, 60 planes). Flat =>
O(rows). Delete 10k random base rows: 0.56 s (17.8k rows/s) — delete_batch
compacts rows eagerly. Vacuum: 0.10 s — correct by design, not an anomaly:
row compaction already happened in delete_batch; vacuum() only repairs stale
filter summaries on summary_dirty leaves (ivf_tree_mutate.cpp vacuum()), and
T2 has no filter columns, so it just clears flags. Note this deviates from
plane_v2_mutation_design.md §3 ("delete tombstones, vacuum compacts") — the
shipped semantics are eager compaction + cheap vacuum; deleted rows never
return either way (gate 2).
Script: sextant-python scripts/mutation_timing.py (repo bc1bf28); raw log
/mnt/sextant/culturax1m/mutation-timing/timing.out.

Cell: cold 10M QPS local_scalar vs scalar_shape (cohere10m, 16 threads,
direct I/O, cold per BENCHMARK_RULES, 2 measured runs + discarded warmup;
replaces the gate-0c rerank-bug numbers 29.25 vs 28.27 user s):
  f=0.05: default (local_scalar + exact PCA, def_c10m) 405–448 QPS /
    recall 0.9774 / 21.9–22.3 user s; g0_ls 405 QPS / 0.9435 / 21.2–21.3 s;
    gen0 (scalar_shape sketch) 362–396 QPS / 0.943 / 21.0–21.4 s.
  f=0.1 : default 379–411 QPS / 0.9947 / 29.0–29.8 s; g0_ls 386–387 QPS /
    0.9817 / 29.0–29.4 s; gen0 344–375 QPS / 0.981 / 28.2–28.9 s.
CPU parity holds: the exact basis costs ~+3% user s and buys +3.4 pp
(f=0.05) / +1.4 pp (f=0.1) recall. Raw: /mnt/sextant/cohere10m/timing/results/bench.tsv.

## Reproduce

```sh
cd sextant-python
SEXTANT_LIB=<...>/libsextant_c.so .venv/bin/python \
  scripts/mutation_gates.py \
  --data /mnt/sextant/culturax1m/mixed \
  --work /mnt/sextant/culturax1m/mutation
```
