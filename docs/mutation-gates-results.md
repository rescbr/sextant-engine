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

## Deferred (timing-sensitive, per task constraints)

- QPS / cold-vs-warm sweep cost of mutated layouts (gate 2's "mutated
  cold within X% of static" cell).
- Vacuum throughput at scale.
- The drift curve under rerank from tier-3 vectors.

## Reproduce

```sh
cd sextant-python
SEXTANT_LIB=<...>/libsextant_c.so .venv/bin/python \
  scripts/mutation_gates.py \
  --data /mnt/sextant/culturax1m/mixed \
  --work /mnt/sextant/culturax1m/mutation
```
