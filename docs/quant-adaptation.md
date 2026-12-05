# Adaptation from original-domain statistics (D.7): measured

**Status: measured 2026-12-03. Offline (`scripts/spike_adapt.cpp`), tree-level
on cohere10m, cold. Companion to `quantization-base.md` §D.7 (this document
supersedes its "[A]" argument with measurements) and §B.3.**

Question: when the corpus drifts and the originals are gone, how should the
grid adapt without the reconstruction feedback that gate 0b showed to be
unbounded? Three pieces, each measured:

1. a drift **trigger** on ingest histograms;
2. **single grid + one-shot re-encode** against **cohorts** (each corpus keeps
   its own grid);
3. a **PCA basis refit from moments** of originals (lever 3), which turned
   into a finding about today's routing basis.

All three are measured on the mild arm (language drift) and on the extreme
arm (two embedding models on the same texts); the one-shot re-encode and
the basis also at tree level on cohere10m.

## 1. What was built

| Piece | Where | Notes |
|---|---|---|
| `HistogramAccumulator` | `src/quant/histogram_accumulator.{hpp,cpp}` | per-dim uniform bins on **fixed** edges, signed int64 counts: `add` / `subtract` / `merge` exact; `add_block` threaded; `to_marginal()` feeds `train_from_histogram` / `train_shape_from_histogram`; SQGH v1 save/load (the `--hist-out` format) |
| `drift_score(ref, recent)` | same | QuantTree-style χ² on 64 equal-probability bins per dim; threshold calibrated by replaying the procedure on two samples of ONE distribution of the real sizes (n_ref, m), 64 rounds, seed fixed; `fired`, `z`, `n_reference`, `n_recent` |
| `expected_distortion(grid, hist)` | same | the grid's mean squared error on a histogram, analytic (piecewise-uniform) — the grid cost of a drift without encoding a row |
| `MomentAccumulator` | `src/quant/moment_accumulator.{hpp,cpp}` | `(n, Σx, Σxxᵀ)` in fp64, packed upper triangle (2.4 MB at 768-d), `add` / `subtract` / `merge`, threaded `add_block`, SQMM v1 save/load |
| `compute_pca_rotation_from_moments` | `src/quant/pq_quantizer.*` | cov = Σxxᵀ/n − μμᵀ → Jacobi (22 s at 768-d, single thread); same row layout as the sample fit |
| `--moments-out`, `--pca-from-moments` | `tools/sextant_cli.cpp`, `BuildConfig` | moments taken in the training-sample pass; the basis and mean come from the file instead of the 20 k sample |
| `--carry-routing` without `--anchor-quantizers` | CLI + `init_carry_state` | routing carried, grid (re)fitted on this build: with `--fit-from-histogram` this *is* the one-shot re-encode of every row |
| `scripts/hist_merge.cpp` | meson target `hist_merge` | fold corpora into an SQGH histogram on its own binning (G_AB from H_A + H_B) |
| `scripts/spike_adapt.cpp`, `spike_moments_pca.cpp` | meson targets | the harnesses below |

Tests: `MomentAccumulator.*`, `HistogramAccumulator.*`, `DriftScore.*`,
`ScalarBits.*` in `test_quantizer_families.cpp`. Suites 28/28 release and
28/28 ASAN under `MALLOC_PERTURB_`.

## 2. Drift trigger: detection is not relevance

The χ² has dim × 63 ≈ 48 k degrees of freedom, so it detects *any* shift.
Three window tests on corpus A (200 k rows, reference = 100 k rows, windows of
50 k rows), all with the engine's 64-bin histograms:

| windows | culturax-en (nomic) | cohere10m | grid cost of the window under the reference grid |
|---|---|---|---|
| INGEST-ORDER (consecutive) | 2/2 fired, z 27–30 | 0/2, z −0.3…0.3 | err ×1.001 / ×1.000 |
| HALF-RANDOM (random rows of the 2nd half vs the 1st half) | 2/2 fired, z 36 | 2/2 fired, z 15 | err ×1.001 / ×1.000 |
| EXCHANGEABLE (random half vs random windows of the rest) | 0/2, z −1.3…−0.2 | 0/2, z 0.6…1.8 | err ×1.001 / ×1.000 |

[M, `spike_adapt`]

- The calibration is right where it can be right: under exchangeability the
  statistic sits inside the null (z ≈ 0), and the shifted stream fires.
- Real streams are not exchangeable in file order: the first and second 100 k
  chunks of one corpus differ at z 15–36. For the grid this is **nothing**
  (error ×1.001, same saturated share as the reference's own rows). The
  language wave below costs ×1.11.
- So `fired` alone would refit on topic drift. The trigger needs an
  **effect-size gate**: `expected_distortion(G_cur, H_X) / expected_distortion(G_X, H_X) − 1`,
  computable from the two ingest histograms before anything is re-encoded.
  The analytic ratio matches the measured error ratio to three digits
  (×1.001 vs ×1.001 on the same windows).
- Calibration note: against edges estimated from a sample the null mean is
  about (1 + m/n_ref)·df, not df. The first version of `drift_score` used a
  same-size multinomial null and reported z = −34 for a stationary stream;
  the null must replay the whole procedure with the real sizes.

## 3. Single grid + one-shot re-encode against cohorts (mild arm)

**Setup.** nomic-embed-text-v2-moe vectors of CulturaX, 768-d, unit norm,
200 k base rows + 1000 held-out queries per language, file order
(`/mnt/sextant/culturax1m/emb`). Waves: A = en, then ru, de, es, fr arrive.
`scalar_shape` 4-bit grids fitted from 64-bin histograms on A's binning.
Recall = decoded-L2 ranking over the whole group vs exact GT top-100,
recall@10 (se ≈ 0.003). [M]

**t0:** A's grid from H_A: recon L2² 0.00753, recall 0.9199.

| wave | corpus | grid | X: err / recall / outside | A: err / recall | A code churn |
|---|---|---|---|---|---|
| 1 | ru | FROZEN (G_A) | 0.00863 / 0.9269 / 1.2 % | 0.00753 / 0.9199 | — |
| 1 | ru | REFIT single | 0.00794 / 0.9280 / 0.9 % | **0.01227 / 0.9087** | 23.3 % |
| 1 | ru | COHORT | 0.00779 / 0.9314 | 0.00753 / 0.9199 | — |
| 2 | de | FROZEN (G_AB) | 0.00820 / 0.9235 / 1.0 % | | |
| 2 | de | REFIT single | 0.00804 / 0.9219 / 0.9 % | **0.01417 / 0.9027** | 1.0 % |
| 2 | de | COHORT | 0.00791 / 0.9231 | 0.00753 / 0.9199 | |
| 3 | es | FROZEN | 0.00828 / 0.9201 / 1.0 % | | |
| 3 | es | REFIT single | 0.00815 / 0.9230 / 1.0 % | **0.01600 / 0.8898** | 0.18 % |
| 3 | es | COHORT | 0.00799 / 0.9242 | 0.00753 / 0.9199 | |
| 4 | fr | FROZEN | 0.00806 / 0.9203 / 0.9 % | | |
| 4 | fr | REFIT single | 0.00799 / 0.9223 / 0.9 % | **0.01732 / 0.8858** | 0.00 % |
| 4 | fr | COHORT | 0.00789 / 0.9228 | 0.00753 / 0.9199 | |

**Reading.**

1. **The one-shot bound holds — and is tight.** Per dim
   `|x − x̂₂| ≤ reach(G_A) + reach(G_AB)`, where reach is the longer half-cell
   of the level the value was assigned to: **0 violations** over all of A's
   values (153.6 M; the 0.87 % already saturated in G_A are outside the
   bound's scope), largest observed ratio 1.000. The earlier
   `(Δ₁+Δ₂)/2` statement needs the *max adjacent* step: the shape law's cells
   are asymmetric.
2. **But the expected cost is a full extra quantization step.** A's error
   0.00753 → 0.01227 (+63 %) at the first refit, then +0.0019, +0.0018,
   +0.0013: each re-encode adds about Δ²/12 again, because A's reconstruction
   is generic with respect to the new grid. It does not accumulate without
   bound (A is a fixed point after anchoring: 0 differing values over three
   more generations) — it accumulates *once per re-encode*.
3. **A pays for B's drift, B does not gain.** Single grid: A −1.1 pp at the
   first refit, −3.0 pp after three waves, −3.4 pp after four. B under the
   single grid (0.9280) is below its own cohort grid (0.9314) and roughly at
   the frozen grid (0.9269). The single grid is worse for both sides.
4. **Not adapting is cheap for the arriving corpus**: B under G_A loses
   0.45 pp (frozen 0.9269 vs own grid 0.9314) with 1.2 % of its values outside
   the grid. Language drift is mild for the *grid*.
5. The churn numbers say when a re-encode hurts: 23 % of A's codes moved at
   wave 1, 1 % at wave 2, 0.2 % and 0.00 % after. On a stationary stream
   (cohere10m, 200 k + 200 k + 200 k) the refit moved 0.011 % of A's codes
   and recall stayed within noise (0.9033 → 0.9028 → 0.9022, se 0.003).

**Decision (rule: single grid acceptable if A stays within 0.3 pp after three
waves).** A is −3.0 pp after three waves → **cohorts.** Rows/segments carry a
grid id; a corpus keeps the grid it was encoded with; new rows take the
current grid, which is refit from histograms alone (no row is touched).
The costs of cohorts are the number of live grids (query LUT preparation is
per grid) and per-cohort fit noise (stationary B under its own 200 k-row grid:
0.8985–0.9068 vs 0.9036–0.9091 under A's grid). Both argue for the
effect-size gate of §2: open a cohort only when the arriving stream's
distortion under the current grid is materially above its own fit, and merge
cohorts with a re-encode only when their count must be capped — each merge
costs the merged rows about one extra quantization step (point 2).

## 4. Tree-level confirmation (cohere10m)

The one-shot re-encode in the engine: T_A = 10 M rows built from originals
with `--hist-out`; the two-step rebuild from T_A's decoded fbin with the grid
refit from a histogram (`--fit-from-histogram`) and **every row re-encoded
once**, everything else carried (`--carry-routing T_A --carry-membership`).
The refit histogram is H_A plus a wave of 1 M culturax rows (five languages,
200 k each), folded ×1 (a 1 M-row wave) or ×10 (a 10 M-row wave). Cold,
`--threads 16 --batch-window 256 --plane-pre-prune 0.25`, three runs each.

| tree | recon L2² vs originals | recall@10 f=0.1 | f=0.05 | QPS f=0.1 |
|---|---|---|---|---|
| T_A (from originals; = gen0 = A5 identity) | 0.00527 | **0.9810** | 0.9430 | 409 |
| S6_1: refit + one-shot re-encode, 1 M wave | 0.01051 (×2.0) | 0.9795 | 0.9419 | 407 |
| S6_10: refit + one-shot re-encode, 10 M wave | 0.01174 (×2.2) | 0.9802 | 0.9427 | 380 |

[M] The expected, bounded loss: **−0.15 / −0.08 pp at f = 0.1, −0.11 / −0.03 pp
at f = 0.05**, for a reconstruction error that doubled. Two rebuilds with
carried membership differ by ~0.07 pp on their own (S6_10 has the larger
error and the slightly higher recall), so the loss is at the noise floor of
the rebuild itself. The tree tolerates the doubled 4-bit error because its
`recall@10` is containment in an adaptive shortlist (about 31 results per
query at the default gap cut), re-scored by the caller; it does not store or
rank with anything beyond the 4-bit codes (default rerank = decoded codes;
`spike_decoded_ceiling` on gen0 gives a strict top-10 ceiling of 0.9292). The
offline arm (§3) ranks a strict top-10 from the 4-bit reconstruction alone,
where the same doubling costs 1.1 pp. Use the offline number for strict
ranking from one code, the tree number for shortlist containment.

## 5. Routing basis from moments (lever 3)

### 5.1 E3a — is the moments basis at least as good as the 20 k-sample fit?

Offline (`spike_moments_pca`, cohere10m; moments of all 10 M originals vs the
first 20 k rows): [M]

| | 20 k-sample fit (today) | moments fit |
|---|---|---|
| variance share of row 1 on the sample covariance | 0.0776 | **0.5237** |
| top-32 rows | 0.1068 | **0.6304** |
| top-32 rows on the other's covariance | 0.1064 | 0.6296 |
| principal angles between the two top-32 subspaces | mean 73.6°, first 58.7°, last 89.8° | |
| per-component \|cos\|, rows 1–4 | 0.38, 0.27, 0.23, 0.18 | |

The two bases are **not** the same subspace, and the moments basis is far the
better one. Today's fit (`compute_pca_rotation_public`) is a randomized
projection with p = k + 16 = 144 random directions and no power iterations: it
captures only about p/dim of each direction, so its first "component" holds
8 % of the variance where the true PC0 holds 52 %. The build log's "variance
explained: 73.9 %" came from the sketch's pseudo-eigenvalues (not on the
covariance's scale, with an unknown tail); the true share was 10.7 %. The
log now measures the share on the training sample directly.

The sample-vs-moments difference itself is nil (63.04 % vs 62.96 % on the
other's covariance): what matters is sketch vs exact.

Tree level, same codes (grid anchored to gen0, reconstructions bit-identical,
L2² 0.00527), only the routing basis differs — M0o: built from originals with
`--anchor-quantizers gen0 --pca-from-moments TA.sqmm`; fresh k-means, no
carried centroids (centroids live in the carried basis, so carrying them with
a different basis is meaningless — this deviates from the plan's
"+ `--carry-centroids --carry-plane`", for that reason):

| f | gen0 (sample sketch basis) | M0o (moments basis) | Δ recall |
|---|---|---|---|
| 0.05 | 0.9430 (415 QPS) | **0.9771** (402–443 QPS) | **+3.4 pp** |
| 0.1 | 0.9810 (381 QPS) | **0.9941** (408 QPS) | **+1.3 pp** |
| 0.2 | 0.9945 (345 QPS) | **0.9985** (364 QPS) | +0.4 pp |

[M, cold, 3–6 runs, recall identical in every run] Gate passed: M0o is above
A4 (0.9833) by 1.1 pp. M0o at f = 0.05 reaches what gen0 needs f = 0.1 for:
about half the probed leaves at equal recall. QPS is within run-to-run spread
(the sweep is CPU-bound at 1000-query batches).

### 5.2 E3b — cost of a basis change

When the moments drift and the basis is refit, routing and plane rows of
stored rows must be derived from reconstructions. M0d: same anchored grid,
same moments basis, built from gen0's **decoded** fbin (routing and plane
from reconstructions). Versus M0o (from originals): recall 0.9937 vs 0.9941
at f = 0.1 (**−0.04 pp**), 0.9785 vs 0.9771 at f = 0.05 (+0.14 pp), QPS 422
vs 409. [M, 3 runs] Within noise; the basis-change cost that gate 0d measured
for a refit on reconstructions (−0.3…−0.45 pp) does not appear when the
basis itself comes from originals' moments and only routing/plane are derived.
The plane-row bit-flip count of the plan was not measured (the tree number is
the decision-relevant one); basis cohorts per subtree are not needed.

### 5.3 What this changes

- `--pca-from-moments` is the better routing basis on cohere10m, by a margin
  no grid lever in §D reaches. **Follow-up (not in this plan): make an exact
  PCA the default** — either the moments path or a corrected sample fit
  (orthogonalized projection with power iterations, or plain Jacobi on the
  20 k covariance, ~20 s) — with its own gate: one corpus so far, and the
  A3/A4 carry semantics (centroids carried in a basis) must be re-checked
  because the basis change is a routing change.
- "PC0 carries 52 % of the variance and no neighbour information"
  (`companding §1`) was an argument against *rotating the codes*. For
  **routing** in 32 dimensions, the variance-ranked subspace is what works:
  with the true top-32 (63 % of variance) recall rises; with the sketch's
  (10.7 %) it does not.

## 6. Extreme arm: two models, same texts

**Setup.** nomic-embed-text-v2-moe (Q8_0 GGUF) and EmbeddingGemma 2 (BF16
GGUF), both 768-d, embedded through `llama-server` (Vulkan, RX 9070 XT) with
`--pooling mean`; each model its own prompt format (nomic
`search_document: ` / `search_query: `; EmbeddingGemma
`title: none | text: ` / `task: search result | query: `). Same 205 000
CulturaX texts for both (40 k base + 1 k held-out queries × en, ru, de, es,
fr; file order; inputs over the 512-token limit were shortened and the
shortened text used for both models), L2-normalised. Probes before the bulk
run: nomic "That is a happy person" ↔ "A man who is happy" 0.45, ↔ the dog
sentence 0.37, unrelated ≤ 0.10; EmbeddingGemma's Mars query → Mars document
first (0.82; Jupiter 0.73; others 0.54–0.57). Throughput 134 / 120 chunks/s,
flat over 25–30 min (no decay seen at this load). The two models' embeddings
of the **same** text are unrelated: cos mean −0.01 (min −0.12, max 0.10).
Harness: `ext/extract_texts.py`, `ext/embed.py` under `/mnt/sextant/cohere10m/lever`.
[M, 40 k rows per corpus, se ≈ 0.003]

**Sequence 1 — swap once, then stay on the new model** (A = nomic-en; then
gemma-en, gemma-ru, gemma-de, gemma-es):

| wave | corpus | grid | X: err / recall / outside | A: err / recall | A churn |
|---|---|---|---|---|---|
| 1 | gemma-en | FROZEN (G_A) | 0.1829 / 0.8679 / 2.8 % | 0.00771 / 0.9100 | — |
| 1 | | REFIT single | 0.0426 / 0.8838 / 0.9 % | **0.0159 / 0.8792** | 64.0 % |
| 1 | | COHORT | 0.0042 / 0.9195 | 0.00771 / 0.9100 | — |
| 2 | gemma-ru | FROZEN (G_AB) | 0.0378 / 0.9100 / 0.9 % | | |
| 2 | | REFIT single | 0.0327 / 0.9134 / 0.7 % | **0.0241 / 0.8705** | 32.3 % |
| 2 | | COHORT | 0.0039 / 0.9284 | 0.00771 / 0.9100 | |
| 3 | gemma-de | FROZEN | 0.0330 / 0.8918 / 0.8 % | | |
| 3 | | REFIT single | 0.0328 / 0.8883 / 0.7 % | **0.0327 / 0.8666** | 12.0 % |
| 3 | | COHORT | 0.0039 / 0.9260 | 0.00771 / 0.9100 | |
| 4 | gemma-es | FROZEN | 0.0313 / 0.8978 / 0.8 % | | |
| 4 | | REFIT single | 0.0313 / 0.8971 / 0.7 % | **0.0411 / 0.8618** | 5.0 % |
| 4 | | COHORT | 0.0040 / 0.9232 | 0.00771 / 0.9100 | |

**Sequence 2 — alternating models** (A = nomic-en; then gemma-ru, nomic-de,
gemma-es, nomic-fr). Single grid: A 0.8811 → 0.8588 → 0.8634 → 0.8469 with
churn 67 / 34 / 25 / 10 % (the grid keeps moving between two incompatible
marginals, so A keeps paying); the arriving corpus under the single grid
0.9097 / 0.9159 / 0.8888 / 0.9118 against 0.9284 / 0.9238 / 0.9232 / 0.9217
with its own grid.

**Reading.**

1. The bound survives the worst case: 0 violations, largest ratio
   0.999–1.000, in both sequences.
2. **A joint grid over two models is a poor quantizer for both.** Under the
   refit grid the new corpus has 10× its own error (0.0426 vs 0.0042) and
   loses 3.6 pp against its cohort; the old corpus's error doubles at every
   re-encode while the grid keeps moving (0.016 → 0.024 → 0.033 → 0.041;
   alternating: −6.3 pp after four waves).
3. Freezing is not an option at a model swap either: 24× the error, −5.2 pp
   for the arriving corpus.
4. Cohorts keep every corpus at its own-grid quality whatever came before
   (0.9195–0.9284), and A untouched.
5. The trigger sees it at once (z = 1.7 × 10⁵). The effect size separates
   the three drift kinds by two orders of magnitude each: model swap
   distortion ratio ≈ 43 (0.1829 / 0.0042), language wave 1.11, topic drift
   1.001.
6. Scope: an index does not normally mix embedding models — a model change
   is a re-embed of everything. The arm bounds the mechanism, not a
   deployment: a grid fitted on incompatible marginals is bad for both, and
   re-encoding the old rows cannot repair it.

## Decisions

| Question | Answer [M] |
|---|---|
| Trigger on ingest histograms | Works, but fires on any shift at ~48 k df. Use χ² for *detection* and `expected_distortion` ratio for *relevance*; open a cohort only on a material ratio (model swap ≈ 43, language 1.11, topic 1.001). |
| Single grid + one-shot re-encode | Bounded (0 violations, tight) but costs about one more quantization step per re-encode: −1.1 pp offline at the first refit, −3.0 pp after three waves (mild), −3…−6 pp (extreme); in the tree at 10 M −0.1 pp. Use it only to merge cohorts when their number must be capped. |
| Cohorts | **The design.** Grid id per row/segment; the query prepares tables per grid; fit noise per cohort (±0.5 pp on 200 k rows) and the number of live grids are the costs to engineer down. |
| Moments PCA (lever 3) | Built. Its basis is *better* than today's by +3.4 / +1.3 pp at f = 0.05 / 0.1, because today's sample fit is a weak sketch; a basis change derived from reconstructions costs ≤ 0.15 pp. Follow-up plan: exact PCA as the default. |
| Local rulers | `local_scalar` (global shape law + a per-leaf fp16 ruler) is the local-adaptation candidate: at parity in search CPU with the global family since the fused rerank (2026-12-04), and a ruler fitted from a leaf's own ingest histogram needs no trigger and no re-encode. Unmeasured: whether its −37 % reconstruction error shows in recall (there is no extra rerank tier in the tree; the question is strict top-10 vs shortlist containment), and the membership-carried fixed point at 10 M (D.6). |
| Not measured | Plane-row bit flips for the basis change (the tree number is in §5.2); `local_*` families under a grid refit; a second corpus for the PCA result; the extreme arm in the tree (it would need a gemma-coded cohere-sized tree). |

## §9. Drift canary in the CLI (2026-12-05)

`drift_score` is exposed as `sextant drift-check --reference <corpus.sqhg>
--recent <sample.fbin> [--bins 64] [--null-rounds 64]`. The reference is the
marginal histogram captured at build (`build-tree --hist-out`, SQHG v1); the
recent sample is a query batch or a fresh ingest slice. Prints
`dims_tested / df / chi2 / threshold / z / fired`; **exit 2 when fired**, so
an ingest pipeline can gate on it.

Canary semantics (§1 of this document): `fired` is an *investigate* signal,
not a refit order — pair it with the `expected_distortion` ratio before
spending a re-encode. Whatever the response, never refit on reconstructions:
rebuild from originals (the engine now hard-fits-refuses such builds; see
`quantization-base.md` P2 enforcement). Note the score compares *corpus*
marginals to the sample: a genuinely different query population fires even
when the index is healthy — that is the point (the index serves that
population with a grid fitted on a corpus it no longer matches).
