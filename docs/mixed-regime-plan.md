# Mixed-regime index at 4-bit: plan

**Status: plan (2026-12-04). Question: can vectors from different regimes
(languages, topics, eventually models) live in ONE index at 4-bit per row,
with no loss of accuracy, routing quality or speed relative to a
single-regime index? This is the viability question for a pure-quantvec
database: codes are the only stored form.**

## What is known

- Grid side (`quant-adaptation.md`): on one global grid, language drift costs
  the arriving corpus ×1.11 reconstruction error and −0.45 pp strict recall;
  a model swap is not a deployment case (re-embed everything).
- `local_scalar` (global shape law + per-leaf fp16 ruler): −37 % error,
  +0.07 pp shortlist recall, now at CPU parity with the global family.
  Not a fixed point when rows move between rulers; the fix is carrying the
  ruler with membership (D.6), unverified at scale.
- Routing: today's basis is a weak sketch; the exact basis (`--pca-from-moments`)
  gave +3.4 / +1.3 pp at f = 0.05 / 0.1 on cohere10m. On a MIXED corpus the
  top components may separate the regimes: unknown whether that helps
  (regime-pure leaves) or hurts (cross-regime routing).
- Two recall numbers, both must be reported: strict top-10 from the codes
  (decoded ceiling; ~0.93 at 4 bits on cohere10m) and containment of the true
  top-10 in the engine's adaptive shortlist (~31 results/query; ~0.98).

## Data

CulturaX nomic-embed-text-v2-moe embeddings already on the rig
(`/mnt/sextant/culturax1m/emb/*.parquet`, 2.9 M rows, 768-d, unit norm,
`language` label). Five languages with ≥ 255 k rows: en, ru, de, es, fr.
250 k base rows + 1000 held-out queries per language, file order. Arms:

| arm | tree | answers |
|---|---|---|
| 1 | each language alone, `scalar_shape`, exact PCA (5 trees) | the reference: per-regime accuracy with nothing mixed |
| 2 | all five languages in file order, `scalar_shape`, exact PCA | cost of mixing on one grid and one basis |
| 3 | same rows, `local_scalar`, exact PCA | what per-leaf rulers give back |

Exact PCA = `--moments-out` on a first build, `--pca-from-moments` on the
rebuild (two-step route; never `--input-tree` for the data path).

## Measurements

- **Accuracy per language:** strict decoded ceiling (`spike_decoded_ceiling`,
  full ranking of all rows by the decoded vector) and shortlist `recall@10`
  at f = 0.05 / 0.1. Ground truth = exact top-100 among the SAME-language rows
  (cross-language neighbours are not meaningful); rows of other languages in
  the result count as misses.
- **Reconstruction error per language** (`tree-dump-decoded --ref`).
- **Routing:** leaves per query, fanout, language purity of leaves, cold QPS
  (`BENCHMARK_RULES.md`, one cell at a time, quiet box).
- **Stability (arm 3):** (a) one rebuild from the decoded fbin with
  `--carry-routing T --carry-membership` (rulers and membership carried):
  error and recall must be a fixed point; (b) an insert batch of a language
  not in the tree (e.g. `it`), encoded by existing leaves' rulers; (c) a
  delete batch. Per-language error and recall after each step. If the CLI
  has no insert/delete on a built tree, say so and stop at (a).

## Decision

- Rulers are adopted if arm 3 recovers arm 1's accuracy per language within
  0.3 pp (strict and shortlist) at CPU parity and passes the fixed point.
- If arm 2 already matches arm 1 within 0.3 pp, mixing is a non-problem for
  the grid and rulers stay optional.
- If arm 2 routes materially worse (leaves per query up, recall down at equal
  f), the routing basis for mixed corpora is the next problem, not the grid.

## Risks

- Within-language GT penalises genuinely close cross-language neighbours; it
  is the stated contract (within-source recall), say so in the results.
- 1.25 M rows total: enough for grid and routing; the 10 M confirmation comes
  only if arm 3 beats arm 2.
- `local_scalar` + `--pca-from-moments` has never been built together:
  smoke-test first on 60 k rows.
