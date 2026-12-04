# Mixed-regime index at 4-bit: results

**Status: measured (2026-12-04).** Executes `docs/mixed-regime-plan.md`.
Box: pastry workstation, 16 physical search threads, AVX-512 build
(`sextant 0.1.0 (48978b0, dirty, avx512)`), dataset on /mnt/sextant (ZFS
`pastry/largefiles/sextant`, recordsize 1M, compression/atime off). All
artifacts under `/mnt/sextant/culturax1m/mixed/`.

## Setup

- Source: CulturaX nomic-embed-text-v2-moe parquet
  (`/mnt/sextant/culturax1m/emb/chunk_0000*.parquet`, 59 files, 50k rows each).
- Extracted **in file order**: per language en/ru/de/es/fr the first 250,000
  rows as base and the next 1,000 as held-out queries; one `mixed.fbin`
  (1,250,000 × 768, languages interleaved exactly as they appear in the
  parquet stream); `it.fbin` 50,000 + `it_q.fbin` 1,000 for the (unrun)
  insert step. All fbins verified unit-norm (min/max 1.000000).
- Ground truth: exact top-100 among the SAME-language base rows only,
  computed by a threaded brute-force sweep (`mixed/gen_gt.cpp`, scalar
  L2sq, 16 threads); ids remapped to positions in the fbin the tree was
  built from (`gt_<lang>_<corpus>.gtmm`, GTMM metric 0 = L2). Validated:
  distances ascending, ids unique, nearest distance 0.6–1.34 (sane for
  unit vectors, range [0,4]).
- Arms (all exact PCA via the two-build route: throwaway
  `--moments-out`, then `--pca-from-moments` rebuild; `--threads 16`):
  - **Arm 1** `T1_<lang>.tree`: five single-language `scalar_shape` trees (250k rows each).
  - **Arm 2** `T2.tree`: mixed, `scalar_shape` (1.25M rows).
  - **Arm 3** `T3.tree`: mixed, `local_scalar` (1.25M rows).
- Smoke test (60k mixed rows) passed FIRST: `local_scalar` +
  `--pca-from-moments` builds and searches without error.

## Strict decoded ceiling (spike_decoded_ceiling, ranks ALL rows by decoded codes, top-10 vs within-language GT)

| language | Arm 1 | Arm 2 | Arm 3 |
|---|---|---|---|
| en | 0.9216 | 0.9210 | 0.9241 |
| ru | 0.9242 | 0.9180 | 0.9276 |
| de | 0.9230 | 0.9123 | 0.9159 |
| es | 0.9288 | 0.9129 | 0.9202 |
| fr | 0.9219 | 0.9130 | 0.9203 |

Strict ceiling cost of mixing (Arm 2 − Arm 1): −0.1 to −1.6 pp (worst: de
−1.07 pp, es −1.59 pp). Arm 3 recovers about half of it.

## Shortlist recall@10 (warm, deterministic; `--probe-fraction f`, batch-window 256, plane-pre-prune 0.25)

| language | A1 f=0.05 | A2 f=0.05 | A3 f=0.05 | A1 f=0.1 | A2 f=0.1 | A3 f=0.1 |
|---|---|---|---|---|---|---|
| en | 0.6965 | 0.8716 | 0.8721 | 0.8424 | 0.9502 | 0.9510 |
| ru | 0.7745 | 0.9053 | 0.9054 | 0.9029 | 0.9575 | 0.9580 |
| de | 0.7318 | 0.9002 | 0.9005 | 0.8807 | 0.9582 | 0.9590 |
| es | 0.7747 | 0.8998 | 0.9003 | 0.8967 | 0.9598 | 0.9606 |
| fr | 0.7044 | 0.8929 | 0.8935 | 0.8748 | 0.9570 | 0.9578 |

**Iso-f caveat (stated contract, but must be read carefully):** f is a
corpus fraction, so at f=0.1 the mixed trees probe ~125k vectors vs 25k in
Arm 1 — 5× the absolute rows. The mixed-vs-single comparison at equal f is
NOT iso-budget. Within-language GT also penalizes single trees less (all
probed rows are in-language). What IS iso-budget: Arm 2 vs Arm 3, where
local_scalar matches scalar_shape per language within 0.1 pp at both f.

Routing diagnostics (warm, same runs): leaves/query Arm 1 ≈ 3.5–3.8 (f=0.05)
/ 6.8–7.0 (f=0.1); Arms 2/3 ≈ 16.1–17.7 / 32.1–34.5; fanout ≈ 12–13 / 23–25;
identical between Arm 2 and Arm 3 (≤0.005 difference). shortlist/query
printed a constant 1000 in every run including the 60k smoke (= 200
queries), i.e. that field does not look like a per-query mean; treated as
suspect and not used.

## Reconstruction error (mean L2² per language, from `tree-dump-decoded` decoded dumps + language→rows mapping)

| language | Arm 1 (own tree) | Arm 2 (mixed) | Arm 3 (mixed) |
|---|---|---|---|
| en | 0.00757 | 0.00770 | 0.00793 |
| ru | 0.00784 | 0.00793 | 0.00782 |
| de | 0.00797 | 0.00803 | 0.00802 |
| es | 0.00804 | 0.00818 | 0.00817 |
| fr | 0.00794 | 0.00803 | 0.00803 |

Global means: T2 0.00797, T3 0.00800. **The grid expectation that local_scalar
gives −37% error is NOT reproduced here: Arm 3 ≈ Arm 2 error** (mixed corpus,
exact PCA, 4-bit). The earlier −37% was measured under different conditions
(20k-sample PCA); with exact PCA the global shape law apparently already
absorbs what per-leaf rulers were buying.

## Language purity of leaves (mixed trees)

Measurable WITHOUT a code change: `tree-dump-decoded --codes-out` writes
per-row leaf_id. For both T2 and T3, weighted fraction of rows sitting in
language-pure leaves = **1.0000 for all five languages** (caveat: ~50% of
rows are closure-replicated; purity scored on the lowest leaf id holding the
row). The exact PCA basis DOES separate the regimes — top components are
language-aligned, and routing still works (recall above), answering the
plan's open question: regime separation did not break cross-regime routing.

## Cold QPS at f=0.1 (BENCHMARK_RULES: zpool sync pastry + sync + drop_caches + 1 s settle per cell; 1 discarded warm-up cell per tree, then 3 measured cells round-robin; quiet box; en queries; en GT for T1, mixed-GT for T2/T3 — recall levels therefore differ)

| tree | median cold QPS | cells (QPS) | recall@10 |
|---|---|---|---|
| T1_en (250k rows) | **1649** | 1649.5 / 1664.3 / 1641.8 | 0.8424 |
| T2 mixed (1.25M) | **1230** | 1218.1 / 1230.7 / 1234.0 | 0.9502 |
| T3 mixed (1.25M) | **1202** | 1202.3 / 1237.9 / 1072.5 (outlier kept, median of 3) | 0.9510 |

At iso-recall ~0.95 there is no single-tree cell (T1 tops out at 0.84
recall at f=0.1). At iso-f the mixed trees are ~25% slower in cold QPS but
deliver +11 pp recall. Arm 3 is at CPU parity with Arm 2 (−2%, within cell
noise). Raw TSV: `results/bench.tsv`.

## Stability (Arm 3 = T3)

(a) **Fixed point — PASSED.**
- Route taken: `build-tree --input dec3.fbin --threads 16 --quantizer local_scalar --carry-routing T3.tree --carry-membership --index T3b.tree`.
- NOTE: the planned `--pca-from-moments mixed.sqmm` must be DROPPED for this
  build. Exact error without dropping it: `build-tree: --pca-from-moments
  takes the basis from the moments; it cannot be combined with --carry-pca`
  — `--carry-routing` implies carrying the PCA basis (which is T3's exact
  one anyway), so the carried basis is the intended one. Flags exist but are
  not in `build-tree --help` output shown by this build.
- Reconstruction: `tree-dump-decoded` of T3b against dec3.fbin: mean L2² =
  **0.00001** (vs 0.00800 against originals) — re-encoding T3's own decoded
  codes reproduces them within fp16 rounding: fixed point.
- Recall@10 per language f=0.1 before → after: en 0.9510→0.9510, ru
  0.9580→0.9578, de 0.9590→0.9589, es 0.9606→0.9607, fr 0.9578→0.9573
  (all within 0.05 pp = 5 of 1000 queries).

(b/c) **Insert and delete steps — NOT RUN: the CLI has no such commands.**
`sextant --help` lists only: build-tree, tree-search, sweep, trace,
tree-dump-decoded, fsck. There is no insert/upsert/delete-row command
operating on an existing tree file, so the `it` batch (50k + 1k queries,
fbins prepared and unit-norm-verified at
`/mnt/sextant/culturax1m/mixed/it*.fbin`) cannot be inserted, searched, and
deleted via the CLI. Stopping at (a) as the plan instructs. This is an
engine/CLI limitation, not a data problem.

## Decision checks (from the plan)

1. **Rulers adopted?** Arm 3 vs Arm 1 per-language accuracy: strict ceiling
   within/above 0.3 pp for en/ru (−0.3/−1.6 pp worst-case language de/es/fr
   is vs Arm 2; vs Arm 1, Arm 3 is within +0.3/−0.9 pp), shortlist recall
   at equal f confounded by corpus size (see caveat) — but at iso-budget
   Arm 3 = Arm 2. Fixed point passes. CPU parity holds (T3 ≈ T2 cold QPS).
   **Verdict: not rejected, but the motivating −37% error gain did not
   reproduce with exact PCA (error Arm 3 = Arm 2). Rulers look optional,
   not decisive, on this corpus — a 10M-row confirmation run is not
   warranted by these numbers alone.**
2. **Mixing a non-problem for the grid?** Strict ceiling cost of mixing is
   −0.1 to −1.6 pp; shortlist recall at equal f is higher for the mixed
   tree (partly a corpus-size artifact of fraction-budgeting). **Verdict:
   mostly yes within the stated contract — mixing costs < 1.6 pp strict
   ceiling and nothing in shortlist recall — with the iso-f caveat on
   record.**
3. **Routing materially worse on mixed corpora?** No: the exact PCA basis
   separates languages into pure leaves (purity 1.0) AND routes well
   (recall above, fanout ~23 at f=0.1 similar to single-tree ~24, leaves
   per query scale with corpus size as expected under fraction budgeting).
   Cold QPS at iso-f drops ~25% because 5× more corpus is probed per
   query — a budget choice, not a routing failure. **Verdict: routing is
   not the next problem; regime-pure leaves + fraction probing coexist.**

## Not measured / limitations

- Insert/delete stability (b/c): no CLI support (above); `it` data staged
  at `/mnt/sextant/culturax1m/mixed/it.fbin`, `it_q.fbin`, `gt_it_it.gtmm`.
- `shortlist/query` metric suspect (constant = query count); not used.
- Within-language GT penalizes genuinely close cross-language neighbours;
  that is the stated contract (within-source recall).
- Iso-f recall comparisons across arms mix corpus sizes (fraction
  budgeting); no iso-absolute-budget cells were run.
- All timings labeled: recall/routing/ceiling/error = warm (deterministic);
  QPS table = cold per BENCHMARK_RULES with per-cell drop_caches.

## Artifacts

`/mnt/sextant/culturax1m/mixed/`: `mixed.fbin`, `<lang>.fbin`, `<lang>_q.fbin`,
`it.fbin`, `it_q.fbin`, `mixed_lang.npy`, `gen_gt.cpp`, `gt_*.gtmm`,
`T1_*.tree`, `T2.tree`, `T3.tree`, `T3b.tree`, `dec2/dec3/dec3b.fbin`,
`codes2/codes3.bin` (per-row leaf ids), `extract.py`, `build_all.sh`,
`measure.sh`, `cold_bench.sh`, `results/bench.tsv`, `results/snap/`,
`logs/` (every build/search/ceiling log, PIDs in `logs/*.pid`).
Trees: T1 ≈ 115 MB, T2/T3 ≈ 580 MB.

## Decision (2026-12-04)

Follow-up on cohere10m (`per-leaf-rulers-cohere10m.md`): per-leaf rulers
raise STRICT top-10 from the codes by 1.5 pp (0.9292 → 0.9445; 0.9477 with
the exact basis) at search-CPU parity, and a codes-only rebuild with
membership carried is bit-exact. Since the product sells strict top-10 from
the codes, `local_scalar` + exact PCA is the engine's default
(`quantization-base.md` §C.0). The null error result of this test stands and
is explained: CulturaX-nomic leaves are barely tighter than the corpus
(within-leaf/global variance 0.82 vs 0.42 on Cohere), so rulers have little
to fit there — no gain, no harm.
