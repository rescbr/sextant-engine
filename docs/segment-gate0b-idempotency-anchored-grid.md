# Segment gate 0b — idempotency, refit vs anchored grid, 10-generation drift

**Status: measurement (2026-12-02), engine `main` + gate-0 tooling, format v2 (no layout change).**
Raw logs/artifacts: `/mnt/sextant/cohere10m/gate0b/` (not committed). Scripts there:
`prep_subset.py`, `validate_subset.py`, `chain.sh`, `redump.sh`, `bench.sh`, `analyze.py`.

## Question

Gate 0 showed reconstruction error growing 1.0 → 1.79 → 1.95 → 2.45× over three rebuilds
from decoded codes, with the per-step error halving, and attributed the risk to "refit
the quantizer on reconstructions". It mixed two regimes without separating them:

- **R1** re-encode under an *unchanged* quantizer (should be exactly idempotent for a
  scalar quantizer), and
- **R2** re-encode after a full rebuild where the quantizer is *refit* from the
  reconstructions (the data-dependent grid arXiv 2210.17039 shows is dangerous).

Gate 0b separates them on four arms and answers Q1–Q4 below.

## Setup

| | |
|---|---|
| Machine / storage | same as gate 0 (Ryzen 9 9950X, 59 GiB; ZFS `pastry/largefiles/sextant`, `recordsize=1M`, `primarycache=metadata`, ARC ≤ 2 GiB; properties untouched) |
| 10M data | `/mnt/sextant/cohere10m/cohere_10m_norm.fbin` (originals), gate-0 trees `gate0/gen{0..3}.tree`, gate-0 dumps `gate0/dec_gen{0..3}.fbin` |
| **1M subset** | `gate0b/base1m.fbin` = a **seeded (seed 0) uniform random sample of 1,000,000 row ids** of the original 10M (not the first 1M rows: the corpus arrives topic/time-ordered), kept in ascending id order. Rows verified bit-identical to the originals (`validate_subset.py`). |
| Subset GT | `gate0b/gt1m.gtmm` — exact brute-force squared L2 (numpy float32 matmul, verified in float64 on 20 queries), k=100, **subset positions** as ids. Cross-check: the subset GT's top-100 contains 8870/8870 (100 %) of the full-10M GT top-10 ids that fall inside the subset, in the same order. Top-1 L2² mean 0.2526, top-100 mean 0.3658. |
| Build | `build-tree --threads 1`, all defaults (`scalar_shape`, l2sq, leaf-capacity 5000, pca 32, plane b1g blob) → 282–287 leaves on 1M, ~55–66 s CPU per build |
| Per generation | `tree-dump-decoded --ref base1m.fbin --reencode-check --codes-out codes_X.bin --codes-raw` (recon vs ORIGINAL subset + idempotency + per-row codes), then `--score-only` against the previous generation's dump (vs own input) |
| Recall | `tree-search --threads 16 --batch-window 256 --probe-fraction 0.1 --plane-pre-prune 0.25` vs `gt1m.gtmm` (deterministic per tree). **Label: 1M trees at f=0.1 sit at recall ≈ 0.90** (28 leaves probed of ~285); the 10M trees sit at ≈ 0.98. |
| Cold QPS | `bench.sh`: per tree one discarded warm-up, then 2 cells with `zpool sync && drop_caches`, 5 s settle, f=0.1, 16 threads. **Label: 1M trees are 468 MB; with 1,000 queries the batched sweep touches most of the tree, so QPS is CPU/routing-dominated, not cold-storage economics.** Run-to-run spread inside one cell is ±10 %. |
| Arms | **B** refit chain `sgen_{k+1}=build(decode(sgen_k))`, k=0..8 · **C** anchored chain `cgen_{k+1}=build(decode(cgen_k), --anchor-quantizers cgen_k)` · **D** control `dgen_k=build(originals)` ×3 · **A** idempotency on 10M gate-0 gen0/gen1/gen3 and on 1M trees of `local_scalar`, `local_pq`, `scalar_lloydmax` (3 refit generations + 2 anchored each) |

### What `--anchor-quantizers <prev.tree>` concretely does

- **Global-grid families (`scalar_*`, `pq`)**: after the build's own `train()` on its
  20k reservoir sample, the previous tree's serialized global state (the whole level
  table / codebook) is **copied verbatim** into the new coder (`anchor_global_quantizer`);
  the fitted one is discarded. Clustering, PCA, closure, plane and codes are still
  computed from the build input. This is the paper's straight-quantization case: the
  grid does not depend on the (drifted) input.
- **Local families (`local_scalar`, `local_pq`)**: the build first decodes every leaf of
  the previous tree to raw-space centroids; at each new leaf flush it finds the nearest
  previous leaf centroid and, if `d² ≤ 0.5²·‖c_old − mean_prev‖²`, copies that leaf's
  fitted parameters (`lo/steps` for `local_scalar`; `centroid + codebook` for `local_pq`,
  rows encoded as residuals about the *anchored* centroid) instead of fitting. Unmatched
  leaves are fitted normally. **Match rate: 283/284, 280/280 (local_scalar), 278/278
  (local_pq), i.e. > 99.6 %** — re-clustering on near-identical data reproduces the
  partition. Note the leaf *routing* centroid of the new tree is still the new one;
  only the quantizer grid is anchored.

### Instrumentation added (no on-disk format change)

- `IVFTreeIndex::debug_leaf_codes(leaf)`: per slot → row id, FNV-1a hash of the packed
  code, number of code bytes by which `encode_with_leaf(leaf, decode(code))` differs,
  and the coder-reported input-to-boundary margin for differing slots.
- `LeafCoder::encode_with_leaf` / `roundtrip_margin`: implemented for `scalar_*` (the
  global `encode()`; margin = |x − nearest boundary| over changed dims), `local_scalar`
  (`encode_one` with the leaf's frozen `lo/steps`; boundary at `lo + step·(c ± 0.5)`),
  `local_pq` (residual vs the leaf's frozen centroid/codebook, as `append_encode`;
  margin not defined → 0). Default throws / returns 0.
- `tree-dump-decoded --reencode-check` (Arm A stats: single-leaf vs closure-replicated
  slots, differing-byte histogram, margins), `--codes-out <file>` (per row: code hash,
  lowest leaf id, flags; v2 with `--codes-raw` adds the raw packed code so nibble churn
  is measurable), `--no-vectors` (diagnostics only; no 30 GB write).
- `build-tree --anchor-quantizers <prev.tree>`.
- A first version of the per-row churn metric (code *hash*) turned out useless for
  refit grids: with 768 dims a grid shift flips ≥1 nibble in 100 % of rows even when
  only 0.5 % of nibbles change. All churn numbers below are **nibble churn**
  (fraction of 4-bit code indices that differ) plus "rows with identical code".

## Arm A — idempotency under an unchanged quantizer (Q1)

`encode(decode(c)) == c` with the leaf's own frozen quantizer, no refit:

| tree | family | slots | differing slots | single-leaf rows | closure-replica slots | replica rows whose copies carry different codes |
|---|---|---|---|---|---|---|
| 10M gen0 | scalar_shape | 11,723,853 | **0** | 0 / 8,503,280 | 0 / 3,220,573 | 0 |
| 10M gen1 | scalar_shape | 11,707,786 | **0** | 0 / 8,514,936 | 0 / 3,192,850 | 0 |
| 10M gen3 | scalar_shape | 11,740,022 | **0** | 0 / 8,490,175 | 0 / 3,249,847 | 0 |
| 1M sgen0..9, cgen0..9 | scalar_shape | 1.14 M each | **0** (all 20 trees) | 0 | 0 | 0 |
| 1M fscalar_lloydmax_0..2 | scalar_lloydmax | 1.14 M each | **0** | 0 | 0 | 0 |
| 1M flocal_scalar_0..2, alocal_scalar_1..2 | local_scalar | 1.14 M each | **0** | 0 | 0 | **115–124 k of ~124 k replicated rows** |
| 1M flocal_pq_0..2, alocal_pq_1..2 | local_pq | 1.14 M each | **0** | 0 | 0 | **53–124 k** |

Also exactly 0 in the 10M anchored tree. No differing slot was ever observed, so the
margin statistics are empty. **The scalar families round-trip bit-exactly** because
decode emits a level value and encode's `upper_bound` on midpoints returns that level
(the fp32 midpoint cannot coincide with a level short of a degenerate table);
`local_scalar` round-trips because `round((lo + step·c − lo)/step + 0.5) == c` in fp32
for the fp16-rounded ruler; `local_pq` round-trips because the residual `cb[code]`
re-encodes to `code` (nearest centroid of a centroid is itself, modulo the leaf
centroid add/subtract in fp32 — no flips observed at 1M).

The one non-idempotency by design is **closure replication under per-leaf grids**: a
row held by two `local_*` leaves is encoded under two different rulers, so its two
stored codes (and decoded values) differ for 43–100 % of replicated rows
(`local_pq`: 124 k of ~124 k at gen 0, falling to 74 k / 53 k at refit gens 1 / 2;
`local_scalar`: ~120 k). For
`scalar_*` the grid is global, so replicas are identical. `tree-dump-decoded` takes the
first-written copy (lowest leaf id with `--codes-out`), which is therefore a real
ambiguity for local families, not a tooling artefact.

## Arm B — refit chain on the 1M subset (10 generations)

| gen | recon L2² vs ORIGINAL | Δ vs prev | vs own input | cos | ‖recon‖ | proj on corpus-mean dir | nibble churn % | rows w/ identical code % | leaf id changed % | membership changed % | recall@10 (f=0.1) | cold QPS run1/run2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00528 | — | — | 0.99740 | 0.9963 | 0.6095 | — | — | — | — | 0.8993 | 1184 / 1219 |
| 1 | 0.00983 | +0.00455 | 0.00409 | 0.99519 | 0.9911 | 0.6092 | 69.7 | 0.0 | 96.9 | 44.0 | 0.9000 | 1055 / 1152 |
| 2 | 0.01103 | +0.00120 | 0.00221 | 0.99457 | 0.9905 | 0.6172 | 69.3 | 0.0 | 97.8 | 37.6 | 0.8984 | 1252 / 1239 |
| 3 | 0.01417 | +0.00314 | 0.00153 | 0.99297 | 0.9934 | 0.6238 | 5.4 | 0.0 | 97.8 | 44.5 | 0.8977 | 1170 / 1198 |
| 4 | 0.01911 | +0.00494 | 0.00139 | 0.99049 | 0.9965 | — | 2.9 | 0.0 | 98.2 | 41.9 | 0.8916 | 1158 / 1068 |
| 5 | 0.02599 | +0.00688 | 0.00118 | 0.98709 | 1.0010 | 0.6334 | 1.0 | 0.7 | 98.1 | 41.3 | 0.8905 | 1207 / 1216 |
| 6 | 0.03279 | +0.00680 | 0.00109 | 0.98378 | 1.0061 | — | 0.9 | 0.0 | 95.9 | 30.9 | 0.8856 | 1066 / 1181 |
| 7 | 0.04158 | +0.00879 | 0.00095 | 0.97960 | 1.0129 | 0.6485 | 0.5 | 3.7 | 97.7 | 30.3 | 0.8841 | 1203 / 1192 |
| 8 | 0.05148 | +0.00990 | 0.00088 | 0.97503 | 1.0205 | — | 0.6 | 2.0 | 96.9 | 30.1 | 0.8766 | 1203 / 1083 |
| 9 | 0.06254 | +0.01106 | 0.00080 | 0.97003 | 1.0281 | 0.6584 | 0.7 | 3.8 | 96.6 | 26.1 | 0.8666 | 1180 / 1205 |

Reading it:

- **Reconstruction error does not converge**: 11.8× gen-0 after nine rebuilds, and the
  per-generation increment *grows* (0.0046, 0.0012, 0.0031, 0.0049, 0.0069, 0.0068,
  0.0088, 0.0099, 0.0111) even though the error against the generation's own input
  keeps halving (0.0041 → 0.0008). Cosine falls 0.9974 → 0.9700; ‖recon‖ expands
  0.996 → 1.028.
- **Recall now follows**: 0.8993 → 0.8666 at f=0.1 (−3.3 pp), monotonically from gen 3.
  Gate 0's "one step then flat" over three generations was the flat shoulder of a
  curve that keeps going.
- **The increments are systematic, not noise**: per-row increments are same-sign in
  100 % of rows from gen 3 on and the correlation between consecutive increments rises
  to r = 0.996 (gen 8→9). The projection of reconstructions on the corpus-mean
  direction grows 0.6095 → 0.6584 (+8 %) while the perpendicular norm is flat
  (0.784 → 0.788): each refit pulls coordinates toward the per-dimension mode, which
  for Cohere is the common direction. (Mean level spacing is unchanged at ~0.0085; the
  extreme levels move inward, −0.056 → −0.048 and +0.065 → +0.062.)
- **Code churn → ~0.5 % of nibbles while the error still grows**: the grid moves under
  stable codes. "Flat churn" is therefore *not* evidence of a fixed point; the
  reconstruction is the quantity to track.
- QPS at f=0.1: 1055–1252 across all generations, no trend (box noise ±10 %). Build
  CPU flat (55–67 s).

### Q2 — where does the drift come from?

Split by leaf membership between consecutive generations (leaf id kept vs changed):

| gen | rows keeping leaf id | Δ L2² kept | Δ L2² changed (96–98 % of rows) | Δ L2² kept-rows if membership were all (refit, all rows) |
|---|---|---|---|---|
| 1 | 3.1 % | +0.00416 | +0.00456 | — |
| 3 | 2.2 % | +0.00219 | +0.00316 | — |
| 6 | 4.1 % | +0.00547 | +0.00685 | — |
| 9 | 3.4 % | +0.00979 | +0.01110 | — |

Rows that stayed in the *same* leaf drift almost as much as rows that moved: the
drift is **the global refit**, not re-clustering. For `scalar_shape` every row shares
the one grid, so "kept its quantizer" is only true for the anchored arm. Re-clustering
adds a secondary effect (changed-leaf rows drift ~10–25 % more per step) and local
families show it more clearly: `local_scalar` kept-leaf rows Δ +0.00005 vs +0.00040
when anchored (see below), i.e. with a fixed grid the residual drift is membership
movement between leaves with different rulers.

## Arm C — anchored grid on the 1M subset (10 generations)

| gen | recon L2² vs ORIGINAL | vs own input | cos | nibble churn % | leaf id changed % | membership changed % | recall@10 | cold QPS run1/run2 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.00528 | — | 0.99740 | — | — | — | 0.8993 | 1203 / 1105 |
| 1 | 0.00528 | 0.00000 | 0.99740 | **0.00** | 96.9 | 44.0 | 0.9019 | 1232 / 1210 |
| 2 | 0.00528 | 0.00000 | 0.99740 | 0.00 | **0.0** | **0.00** | 0.9019 | 1181 / 1060 |
| 3–9 | 0.00528 (all) | 0.00000 (all) | 0.99740 | 0.00 | 0.0 | 0.00 | 0.9019 (all) | 967–1225 |

Anchoring the global grid gives an **exact fixed point after one step**: generation 1
re-clusters (97 % of leaf ids change, 44 % of rows change leaf) but every code is
identical to gen 0's, so from gen 2 on the builds are identical (0 % churn, 0 % leaf
change, bit-identical reconstructions). Recall is constant at 0.9019 (+0.26 pp over
gen 0, which is the one re-clustering, not drift). QPS is in the same 967–1232 band
as arm B. Cost of anchoring: none on recall/QPS for this family; the level table is
never re-adapted to the data it encodes, which is exactly the point.

Local families under anchoring (2 generations, 1M):

| family | arm | gen 0 | gen 1 | gen 2 | own-input gen 1→2 | nibble churn 1→2 | membership change 1→2 | recall 0 / 1 / 2 |
|---|---|---|---|---|---|---|---|---|
| local_scalar | refit | 0.00344 | 0.00520 | 0.00742 | 0.00155 | 20.5 % | 24.6 % | 0.8998 / 0.9031 / 0.8978 |
| local_scalar | anchored (283/284, 280/280 leaves) | 0.00344 | 0.00454 | 0.00492 | 0.00269 | 16.8 % | 23.6 % | 0.8998 / 0.9037 / 0.9019 |
| local_pq | refit | 0.08711 | 0.10075 | 0.10677 | 0.00618 | 99.5 % | 9.2 % | 0.8446 / 0.8123 / 0.7855 |
| local_pq | anchored (278/278 leaves) | 0.08711 | 0.09539 | 0.09987 | 0.00511 | 9.4 % | 9.2 % | 0.8446 / 0.8119 / 0.7916 |
| scalar_lloydmax | refit | 0.00396 | 0.00574 | 0.00575 | **0.00000** | 71.6 % | 29.0 % | 0.8996 / 0.9026 / 0.9056 |
| scalar_lloydmax | anchored | 0.00396 | 0.00396 | 0.00396 | 0.00000 | — | — | 0.8996 / 0.9030 / 0.9030 |

Two things stand out. (i) **`scalar_lloydmax` (pure per-dim Lloyd-Max) reaches a
fixed point after one refit** — own-input error exactly 0 at gen 2 — while
`scalar_shape` does not; the unstable component is the shared-shape `(lo, step, f)`
least-squares factorization refit on grid-valued data, not Lloyd-Max itself. (Its 72 %
nibble churn with zero recon change is index renumbering: atoms merge/duplicate and
`upper_bound` assigns different indices to identical decoded values — benign.)
(ii) **Per-leaf codebooks are a different regime**: `local_pq` degrades 0.845 → 0.786
recall in two refit generations and anchoring per matched leaf only slows it
(0.845 → 0.792): each row is re-encoded as a residual about a centroid that is no
longer its leaf's mean, and 9 % of rows still move between codebooks per generation.
`local_scalar` sits in between: anchoring halves the per-step drift but 24 % of rows
still change leaf (and thus ruler). Anchoring "the closest old leaf" is necessary but
not sufficient for local families; a true fixed point needs membership stability too.

## Arm D — control: rebuild from ORIGINALS, same seed, ×3

| gen | recon L2² vs ORIGINAL | nibble churn % vs prev | leaf id changed % | recall@10 | cold QPS run1/run2 |
|---|---|---|---|---|---|
| dgen0 | 0.00528 | — | — | 0.8993 | 1182 / 1034 |
| dgen1 | 0.00528 | 0.00 | 0.0 | 0.8993 | 1163 / 1155 |
| dgen2 | 0.00528 | 0.00 | 0.0 | 0.8993 | 1163 / 1189 |

`codes_dgen{0,1,2}.bin` are byte-identical (md5 `6b51c19d…` ×3); the tree files
differ in 28–29 bytes only (manifest uuid/timestamp in the config page), the other
468,676,580 bytes are identical. **Same-seed rebuilds are deterministic; the entire
drift in arm B comes from the reconstruction feedback, not from rebuild noise.** No
seed flag exists, so "different seed" could not be tested; determinism makes that
control moot for same-input rebuilds.

## 10M: anchored vs refit, one generation from `dec_gen0`

| tree | built from | recon L2² vs original 10M | cos | vs own input | nibble churn vs gen0 | recall@10 (full GT) | cold QPS (this harness, today) |
|---|---|---|---|---|---|---|---|
| gate0 gen0 | originals | 0.00527 | 0.99742 | — | — | 0.9810 | 398 / 392 |
| gate0 gen1 (refit) | dec_gen0 | 0.00945 | 0.99537 | 0.00393 | **see below** | 0.9773 | 389 / 353 |
| **agen1 (anchored to gen0)** | dec_gen0 | **0.00527** | **0.99742** | **0.00000 (max 0)** | **0.00 %** | **0.9785** | 358 / 321 (and 354 / 353 earlier) |

The anchored 10M rebuild is bit-exact idempotent: every reconstruction equals gen 0's
(max L2² 0.00000). Recall 0.9785 vs 0.9773 refit (both −0.3 pp from gen 0's 0.9810 —
the re-clustering step, as on 1M). QPS: anchored 321–358 vs refit 353–389 vs gen 0
392–398; the engine reads the same bytes/query (4.62e8) and the differences are inside
the documented ±10 % box noise, though directionally the anchored tree was slower in
all four of its runs (read_stream 3.3–3.4 vs 4.5–4.9 GB/s); I would not claim a cost or
its absence from this. Build CPU 657 s (gate-0 gen1: 617 s); wall 15:53 is
storage-confounded (ran while a 30 GB dump was writing to the pool) — use the CPU
number. The refit gen0→gen1 nibble churn could not be computed: that dump ran on the
pre-`--codes-raw` binary and the codes file was not re-taken (1M analogue: 69.7 %).

## Answers

**Q1 — is encode(decode(c)) == c under an unchanged quantizer?** Yes, exactly, for every
family tested: 0 differing slots in 35.2 M slots across the 10M gen0/gen1/gen3 trees and
0 in all 1M trees (`scalar_shape`, `scalar_lloydmax`, `local_scalar`, `local_pq`), both
for single-leaf and closure-replicated slots. No fp-boundary flips were observed
(no differing slot at all). The only asymmetry is structural: a closure-replicated row
under *per-leaf* grids holds two different codes (43–100 % of replicated rows in
`local_*`), because its two leaves encode it with different rulers; for global-grid
families replicas are identical.

**Q2 — refit drift: kept-quantizer rows vs changed-leaf/refit rows?** With `scalar_shape`
the grid is global, so every row's quantizer is refit every generation, and that is
where the drift lives: rows that keep their leaf id (2–4 % of rows) drift +0.0042 →
+0.0098 per step vs +0.0046 → +0.0111 for rows that change leaf (96–98 %). Membership
change adds ~10–25 % on top; it is not the driver. Where the grid is held fixed
(anchored `local_scalar`), kept-leaf rows move +0.00005 per step and changed-leaf rows
+0.00040, i.e. the residual drift under anchoring is exactly membership movement.

**Q3 — does anchoring stop the drift, and at what cost?** For the global-grid
families, completely: the 1M chain is an exact fixed point from generation 1 (0 %
code churn, 0 % leaf change, L2² 0.00528 every generation vs 0.06254 for refit at
gen 9), and the 10M anchored rebuild reproduces gen 0's reconstructions bit-for-bit.
Recall is 0.9019 (constant) vs 0.8993 → 0.8666 for refit on 1M, and 0.9785 vs 0.9773
at 10M; QPS is within the ±10 % noise band of the refit trees (directionally 5–9 %
slower in four runs — unresolved, see caveat). For per-leaf families anchoring by
closest old leaf halves (`local_scalar`) or does not halt (`local_pq`) the decay,
because rows still move between leaves and thus between grids.

**Q4 — does drift converge over 10 generations; does churn go to zero?** Refit: **no
convergence** — L2² grows 0.0053 → 0.0625 with increasing increments, cosine
0.9974 → 0.9700, recall −3.3 pp at gen 9, and the per-row increments are 100 %
same-sign with r → 0.996 between consecutive generations (a systematic pull toward
the corpus-mean direction, +8 % projection). Nibble churn *does* fall to 0.5–0.7 %
by gen 5–9 — so churn → 0 while error keeps growing: codes stabilise on a grid that
keeps moving. Anchored: converges in one step. Pure Lloyd-Max (`scalar_lloydmax`)
refit also converges in one step (own-input error 0.00000 at gen 2), which pins the
`scalar_shape` instability on its shared-shape factorisation refit.

## Caveats

- One corpus (Cohere v3, 768-d, L2-normalised, strong common direction: cos(x, mean)
  ≈ 0.61). The "pull toward the common direction" mechanism is the measured geometry;
  its generality to other corpora is plausible, not tested.
- 1M curves use a random 1M subset (seed 0), not 10M (cost); the 10M single anchored
  generation agrees with the 1M gen-1 behaviour. The 1M chain at f=0.1 sits at
  recall ≈ 0.90 so recall deltas are larger than they would be at the 10M operating
  point (0.98); the sign is the same (10M gen1 −0.37 pp refit vs −0.25 pp anchored).
- "Membership changed" = row's old leaf is not the majority old leaf of its new leaf
  (partition-aware); "leaf id changed" is reported too but is ~97 % for every
  re-clustering because leaf numbering is flush-order dependent.
- `scalar_lloydmax` nibble churn is index renumbering of identical decoded values;
  recon-based metrics are the drift measure, codes alone are not.
- Anchoring for local families keeps the *new* leaf's routing centroid and reuses the
  *old* leaf's codebook centroid (`local_pq`) or ruler (`local_scalar`); the two
  diverge a little by construction (match threshold: within 50 % of the old centroid's
  distance from the previous corpus mean, raw space).
- QPS: 1M trees are small (468 MB) and the 1000-query sweep reads most of the tree;
  numbers are CPU-dominated and reported for completeness. The 10M anchored tree's
  5–9 % lower QPS across four runs is inside the ±10 % box noise but consistent in
  sign; the engine-side bytes/query are identical. The device sector counter read
  ~2× gate 0's values for *all* 10M trees re-benched today (58–60 M vs 29–30 M), so
  sectors are not comparable across days; engine `bytes/query` is.
- Build wall times between 10:14 and 11:00 (10M anchored build, several 1M dumps) are
  storage-confounded by a concurrent 30 GB decoded-fbin write (the gate-0 pathology:
  `arc_prune` at 97 % CPU, dirty-page throttling). CPU times are unaffected. Future
  diagnostics-only dumps use `--no-vectors`; the 10M decoded fbins were deleted.
- Only `scalar_shape`, `scalar_lloydmax`, `local_scalar`, `local_pq` were exercised
  for Arm A/C; `pq`/`anisotropic_pq`/`prq` implement `encode_with_leaf`/global
  anchoring through `GlobalPqCoder` but were not run.
- The first 10M gen-0 Arm-A dump was started with the vector-writing path and killed
  after 45 min (I/O-bound); the `--no-vectors` rerun of the same check took 78 s. No
  metric from the killed run is used.
- One chain-A build (`alocal_pq_2`) failed with an EOF because a re-dump job of mine
  rewrote its input file concurrently; it was re-run after everything else settled
  and its numbers are from the re-run.

## Recommendation for the segmented-storage design

1. **Never refit the quantizer grid on reconstructions.** Treat the fitted grid
   (global level table / codebook, or a leaf's `lo/steps` / codebook) as part of the
   segment's immutable metadata, produced from originals at explicit (rare) rebalance
   or upgrade events and carried over verbatim — `--anchor-quantizers` semantics — on
   every re-encode from codes (split, merge, compaction, re-routing, re-encode after
   a restore). For global-grid families this is sufficient and free: bit-exact
   idempotent rebuilds, constant recall, QPS in noise.
2. **Fix `scalar_shape`'s refit before it is ever used on reconstructions.** Pure
   Lloyd-Max is self-consistent (fixed point after one step); the shared-shape
   `(lo, step, f)` LS fit on grid-valued data is what drifts without bound (+8 %
   projection on the common direction, −3.3 pp recall in 9 generations). Either
   anchor it always, or fit `f` only from originals.
3. **Per-leaf codebooks need membership stability, not just anchored grids.** The
   rebuild re-clusters (44 % of rows change partition cell in one generation), so
   "closest old leaf" anchoring still moves rows between grids (`local_pq` recall
   0.845 → 0.792 even anchored). For segmented storage either (a) carry leaf
   *membership* over across re-encodes (segments own their rows; splits copy the
   parent grid and refit only the split halves from their own rows), or (b) use a
   global grid for anything that will be re-encoded from codes.
4. **Test-enforced idempotency invariants, per family** (all measured to hold today;
   make them unit tests so they stay true):
   - `scalar_*`: `encode(decode(c)) == c` for every code byte, for every level table
     produced by `train*` *and* for tables produced by refitting on a decoded sample
     (the decode path must emit exactly the level the encode path assigns).
   - `local_scalar`: the same per leaf with the leaf's stored fp16 `lo/steps`
     (`append_encode` and `encode_group` must use the stored ruler, not a refit);
     additionally `encode_group` on decoded rows of a leaf that is *not* split must
     reproduce the stored codes.
   - `local_pq` / `pq`: `encode(residual(decode(c))) == c` against the leaf's stored
     centroid+codebook (`append_encode` path); and a **replica-consistency check**:
     all stored copies of a closure-replicated row decode to the same vector, which
     is *false today* for local families (two grids per row) and must be either
     enforced (encode replicas with the home leaf's grid and copy the code) or
     explicitly documented as allowed.
   - Rebuild-level: `build(decode(T), anchored to T)` reproduces T's codes for rows
     that keep their leaf (global families: all rows). A regression here is the
     gate-0 failure mode coming back.

## Raw commands (appendix)

```sh
# subset + GT
python3 /mnt/sextant/cohere10m/gate0b/prep_subset.py      # seed-0 random 1M ids → base1m.fbin, gt1m.gtmm
python3 /mnt/sextant/cohere10m/gate0b/validate_subset.py  # rows bit-exact; GT brute-force exact; vs full GT

# per generation (chain.sh B|C|D|A)
sextant build-tree --input base1m.fbin --index sgen0.tree --threads 1
sextant build-tree --input dec_sgen0.fbin --index sgen1.tree --threads 1
sextant build-tree --input dec_cgen0.fbin --index cgen1.tree --threads 1 --anchor-quantizers cgen0.tree
sextant tree-dump-decoded --index sgen1.tree --output dec_sgen1.fbin --ref base1m.fbin \
    --reencode-check --codes-out codes_sgen1.bin --codes-raw --threads 1
sextant tree-dump-decoded --output dec_sgen1.fbin --ref dec_sgen0.fbin --score-only

# 10M
sextant tree-dump-decoded --index gate0/gen0.tree --output x.fbin --no-vectors \
    --reencode-check --codes-out codes10_gen0.bin --codes-raw --threads 4          # 78 s
sextant build-tree --input gate0/dec_gen0.fbin --index agen1.tree --threads 1 --anchor-quantizers gate0/gen0.tree
sextant tree-dump-decoded --index agen1.tree --output dec10_agen1.fbin --ref cohere_10m_norm.fbin \
    --reencode-check --codes-out codes10_agen1.bin --codes-raw --threads 8          # then rm dec10_agen1.fbin

# recall (deterministic) and cold QPS (bench.sh: discarded warm-up + 2 × sync+drop_caches cells)
sextant tree-search --index sgen9.tree --query cohere_10m_query_norm.fbin --ground-truth gt1m.gtmm \
    --threads 16 --batch-window 256 --probe-fraction 0.1 --plane-pre-prune 0.25 --output /dev/null
python3 analyze.py sgen 0,1,2,3,4,5,6,7,8,9 --split     # tables, churn, membership split, increment correlation

# tests
ninja -C build-x86 && meson test -C build-x86                       # 24/24 OK
ninja -C build-dbg && MALLOC_PERTURB_=213 meson test -C build-dbg   # 24/24 OK
```
