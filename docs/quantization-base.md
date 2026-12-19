# Quantization base — the "quantvec DB" design document

**Status: design document (2026-12-03), revised after the measurement pass of the same day. DEFAULT DECIDED AND SHIPPED 2026-12-04: `local_scalar` (per-leaf rulers on the shape law) + exact PCA basis (moments of the build input → Jacobi) are the engine's built-in defaults — see §C.0 and `exact-pca-handoff.md`.**


Measured since the first pass: D.9 is closed (`quant-frontier.md`), D.7 has numbers
(`quant-adaptation.md`: trigger, single grid vs cohorts, one-shot re-encode in the tree),
and the routing basis turned out to be a weak sketch (D.10). Built: `MomentAccumulator`,
`HistogramAccumulator` (`drift_score`, `expected_distortion`), `--moments-out`,
`--pca-from-moments`, routing carry without grid anchoring (the one-shot re-encode route).
Regime: quantized codes are the *only* stored form of a vector. The engine owns
the vectors; there are no stored originals. Rebuilds, splits, vacuum and
upgrades re-encode rows from **decoded codes**.

Tags used throughout: **[M]** measured by us (doc cited) · **[L]** literature
(arXiv id) · **[I]** inference, not measured · **[A]** argument, not measured.

Sources. Ours: `segment-gate0-generation-decay.md` (gate 0),
`segment-gate0b-idempotency-anchored-grid.md` (0b), `segment-gate0c-quantizer-families.md`
(0c), `segment-gate0d-routing-carryover.md` (0d), `segment-synthesis-20261202.md`,
`quantizer-selection.md`, `companding-quantization.md`, `lut_distance_simd_findings.md`,
`io-access-layer.md`, `BENCHMARK_RULES.md`. Literature syntheses:
`../../academic_literature/seg-2026-12/SUMMARY.md`, `grid-2026-12/SUMMARY-A.md`,
`grid-2026-12/SUMMARY-B.md`, per-paper `NOTES.md`.

---

## A. Principles

Each rule is followed by what justifies it.

| # | Rule | Justification |
|---|---|---|
| P1 | **Codes are the source of truth.** A row's reconstruction is `decode(code)`; nothing else may claim to be the vector. Every derived structure (routing, plane rows, rerank) is a function of codes plus carried metadata. | Stance A of the synthesis: with anchored grids the codes-only tree is search-equivalent to one built from originals (recall −0.25…−0.45 pp from re-clustering only, I/O identical) [M, gate 0c, 0d]. |
| P2 | **Fitted state is owned and carried, never re-derived from reconstructions.** Grid, centroid, PCA basis, plane header are segment metadata with a lineage. | Refit on reconstructions does not converge: L2² 0.0053 → 0.0625, recall −3.3 pp over 9 generations [M, gate 0b]. Anchored: exact fixed point from generation 1 [M, 0b, 0c]. |
| P3 | **Nothing is fitted on reconstructions.** Refits consume original-domain statistics only (ingest-time histograms / moments of originals). | Same as P2. Pure Lloyd-Max is self-consistent (fixed point after one step) but the shared-shape LS factorisation is not [M, 0b]; a PCA refit on reconstructions costs −0.3…−0.45 pp recall [M, 0d, arm A1/A2]. |
| P4 | **Re-encode from a reconstruction happens exactly once per move**, against the carried grid of the destination. A row that does not move keeps its bytes. | Unchanged quantizer ⇒ `encode(decode(c)) == c` for the scalar, `pq`, `anisotropic_pq` and `local_*` families [M, 0b + `test_reencode_idempotency.cpp`]. **Not for `prq`**: its greedy multi-level encoder does not retrace a decoded sum, so unmoved `prq` rows must keep their bytes by copy, never by re-encode. Coverage limits: [B.1](#b1-evidence-table). |
| P5 | **Arithmetic kernels over sequential bytes. No per-code table gathers.** Layout is a kernel contract: decide layout and kernel together. | 6–8 GB/s per-thread scan is ALU-bound, not DDR-bound [M, lesson-alu-over-ram]; LUT kernel for non-affine levels is 5.0× slower at identical bytes/query [M, 0c]; SVE2 gather scan lost to scalar [M, companding §3, lut_distance]; pre-expanding codes at fill time bought +22–72 % on ARM [M]. |
| P6 | **Prefer an affine or shared-shape level law over a per-dimension optimal one** unless the recall gain is shown at the engine's operating point. | −25 % MSE for Lloyd-Max buys +0.06 pp recall and costs 5.0× QPS [M, 0c]. |
| P7 | **Cold NVMe first.** Codes on NAND, routing in DRAM, bytes-touched as the currency; benchmark under `BENCHMARK_RULES.md`. | NVMe ~7 GB/s < compute rate at 1 B rows [M, competitive-landscape via lesson note]; direct reads must be ≥ recordsize, 4 MiB runs reach 13 GB/s [M, io-access-layer]. |
| P8 | **Measure decisions (flips, decoded-ranking ceiling), not MSE.** | 37 % recon-error spread ⇒ ≤ 0.07 pp recall spread [M, 0c]; MSE/rank-correlation predicts pruning flips at ρ 0.05 [L, 2609.09854]; TurboQuant vs RaBitQ unreproducible on MSE claims [L, 2604.19528]. |

Consequence of P1–P4 for the storage design: a lineage's accuracy cannot be
raised later by re-encoding from codes, since nothing may be refit on
reconstructions. This does **not** make the initial quantizer the limiting
factor for accuracy: synthesis §5 claimed that, and §6 of the same document
withdrew it after the exact-PCA measurement. Better first-generation codes
(bits, dimensions, level laws) moved tree recall ≤ 0.07 pp, while the routing
basis moved it +3.4 / +1.3 pp because the old basis was a randomized sketch
[M]. What is locked in at generation 0 is the quantizer and routing state
together; both are carried, and neither is recoverable from codes alone.

---

## B. Generational loss — what we established

### B.1 Evidence table

All Cohere v3, 768-d, L2-normalised. 4-bit scalar codes, 384 B/vector. Recall@10
vs the **original** ground truth, cold, deterministic per tree.

| Gate | Setup | Result | Tag |
|---|---|---|---|
| 0 | 10 M, `scalar_shape`, `GEN{k+1}=build(decode(GEN{k}))`, quantizer **refit** on reconstructions, 3 gens | L2² 0.00527 → 0.00945 → 0.01025 → 0.01294 (2.45×); recall f=0.1: 0.9810 / 0.9773 / 0.9786 / 0.9778; own-input error halves 0.0039 → 0.0024 → 0.0012. Read as "bounded" then — **superseded**. | [M] |
| 0b-B | 1 M subset (seed-0 random), same refit chain, 10 gens | **No convergence**: L2² 0.00528 → 0.06254 (11.8×), increments *growing* (0.0046 … 0.0111) while own-input error → 0.0008; cos 0.9974 → 0.9700; recall 0.8993 → 0.8666 (−3.3 pp). Nibble churn falls to 0.5–0.7 % by gen 5–9 while error grows. | [M] |
| 0b-B | Where the drift lives | Per-row increments 100 % same-sign from gen 3; r = 0.996 between consecutive increments; projection on corpus-mean direction 0.6095 → 0.6584 (+8 %), perpendicular norm flat (0.784 → 0.788). Rows keeping their leaf drift almost as much as movers. | [M] |
| 0b-A | Idempotency `encode(decode(c)) == c` under the unchanged stored quantizer | 0 differing slots. **35.2 M slots are `scalar_shape` only** (three 10 M trees: gen0/gen1/gen3, 11.72 M each). `scalar_lloydmax`, `local_scalar` and `local_pq` were checked on 1 M trees, ≈ 1.14 M slots each. Not run: `pq`, `anisotropic_pq`, `prq`. Closure replicas under `local_*` hold two different codes for 43–100 % of replicated rows. | [M] |
| 0b-A | Same invariant in the unit suite | `test_reencode_idempotency.cpp` (2026-12-17): `decode → encode` for `scalar_shape`, `scalar_lloydmax`, `scalar_uniform`, `pq`, `anisotropic_pq`; `decode → fp16 staging → flush_leaf` anchored to the leaf's own state for `local_scalar` and `local_pq` (synthetic 24-d data, 300 rows). Before that, one test only (`scalar_shape` global coder, 200 vectors). | [M] |
| 0b-A | `prq` is **not** code-idempotent | decode sums the level codebooks; encode re-derives the levels greedily from the vector and does not retrace a decoded sum. 39 of 300 rows differ on the 24-d synthetic fixture (pinned by `ReencodeIdempotency.PrqIsKnownNotCodeIdempotent`). Never measured at 10 M; `prq` rows must be carried by copy. | [M] |
| 0b-A | Idempotency through the **real build path** (2026-12-17, all leaves) | `local_scalar` rebuilds encode from fp16-staged vectors (`decode → fp32→fp16 → flush_leaf`), not from the fp32 decode gate 0b checked. Re-run through the real entry point on 10 M rows, anchored to each leaf's own ruler: `L0`, `A5_ls`, `g0_ls` → 0 differing rows, ruler bytes identical (11.4–11.7 M rows each); `gen0` (shape) and `g0_lm` → 0 differing through `encode_with_leaf`. **Headroom:** over ≈ 9e9 dim-slots per tree every decoded value sits at bin centre (margin 0.5 step); max fp16 perturbation 0.044 step, worst perturbation/margin 0.088; max \|r\|/step 136 (a flip needs ≈ 1000). | [M] |
| 0b-C | **Anchored** chain (`--anchor-quantizers`), global grid, 10 gens | Exact fixed point: gen 1 has 0.00 % churn with 44 % membership change; gen 2+ identical trees (0 % churn, 0 % leaf change); L2² 0.00528, recall 0.9019 every generation. | [M] |
| 0b-D | Control: rebuild from originals ×3 | Codes byte-identical (md5 equal ×3). All drift in arm B is reconstruction feedback, not rebuild noise. | [M] |
| 0b | Per-leaf families, anchored by nearest old leaf | `local_scalar` 0.00344 → 0.00454 → 0.00492 (halves the drift, does not stop); `local_pq` recall 0.8446 → 0.7916 anchored (0.7855 refit). Cause: 9–24 % of rows still move between rulers. | [M] |
| 0b | `scalar_lloydmax` refit | Fixed point after one step (own-input error exactly 0 at gen 2). The unstable component is the shared-shape `(lo, step, f)` LS fit on grid-valued data. | [M] |
| 0b | 10 M, one anchored generation | Reconstructions bit-identical to gen 0 (max L2² 0.00000), 0 % nibble churn; recall 0.9785 (refit 0.9773, gen 0 0.9810). | [M] |
| 0c-B | 10 M anchored gen 1, three families | shape/lm: digest identical, 100 % identical codes, 61–63 % membership change. `local_scalar`: **not** a fixed point — L2² +49.5 %, 42 % nibble churn, 54.5 % membership change; kept-leaf rows churn only 2.3 %. | [M] |
| 0d | Which carried piece restores recall (shape, f=0.1) | gen0 0.9810; A1 grids only 0.9785; A2 +centroids 0.9767; **A3 +PCA basis 0.9830**; A4 +plane 0.9833; A5 full carry (identity) **0.9810 = gen0**. Same pattern for lm (0.9771 → 0.9846) and ls (0.9777 → 0.9857). | [M] |

### B.2 Mechanism

1. **Refit on reconstructions = unbounded, directional drift.** With an
   unchanged grid the re-encode is exactly idempotent (35.2 M slots, 0 flips).
   The error comes from refitting the grid on values that already sit on the old
   grid. For `scalar_shape` the LS factorisation of grid-valued data moves each
   coordinate toward the per-dimension mode; on Cohere the mode is the common
   direction (cos(x, mean) ≈ 0.61), so the increments are same-sign and highly
   correlated (r → 0.996) and add coherently instead of in quadrature [M, 0b].
   Per-step error against the generation's own input halves, so the *curve*
   looks like it is converging over 3 generations; it is not (0b).
2. **Anchored = exact fixed point.** If the grid does not depend on the input,
   the straight-quantisation step is a projection onto a fixed lattice and
   `Q∘D` is the identity on codes. Then the only residual drift is a row
   changing *which* grid encodes it (per-leaf families) [M, 0b, 0c].
3. **Independent corroboration: image compression.** arXiv 2210.17039 (successive
   inter-generation compression, 50 gens) finds the same mechanism: a
   data-dependent "corrected" quantiser (offsets predicted from previously
   decoded symbols) chains errors — mbt18 PSNR 33.87 → 29.18 (gen 10) → 18.93
   (gen 50), BPG444 similar — while "straight" quantisation on a fixed integer
   grid is stable as soon as the latent stays in its bin: +SQ+CR 32.95 → 32.13
   (gen 5) → 32.04 flat [L]. Their idempotency needs bin-stability only; ours
   is bit-exact because a decoded level is the centre of its own bin [M].
   Note the asymmetry: their corrected quantiser *converges* at a much worse
   point; ours keeps moving. Do not borrow their "plateaus over 50 gens" claim.
4. **Routing: the PCA basis refit is what costs recall.** Anchoring the codes
   still lost 0.25–0.45 pp. Carrying centroids alone does not help (A2); adding
   the PCA basis removes the loss (A3 +0.20…+0.30 pp over gen 0 at f=0.1); plane
   rows add +0.03…+0.14 pp; full carry reproduces gen 0 exactly for all three
   families [M, 0d]. A3/A4's edge at f=0.05 is confounded with a structure
   change and must not be cited as a gain.

### B.3 Carried-state model (rule)

| Scope | Carried | Refit source (never reconstructions) |
|---|---|---|
| Per row | code; plane row; leaf membership (+ slot); optional f32 original norm | — (a row is re-encoded from its reconstruction exactly once per move) |
| Per leaf / segment | quantizer grid (or leaf ruler); leaf centroid; PCA basis; plane header; lineage (family, version, generation) | Grid: per-dim marginal histograms of originals, 64–256 bins (done: recon −1 %, recall within 0.03 pp) [M, 0c-D]. Centroid/PCA: `(n, Σx, Σxxᵀ)` of originals — **not built**. |
| Per index | global level table, PCA basis | same |

Status against this model: `--anchor-quantizers` and `--carry-routing` exist [0d]; the
moments accumulator (`MomentAccumulator`, `--moments-out` / `--pca-from-moments`) and the
reversible ingest histogram (`HistogramAccumulator`: signed counts, `drift_score`,
`expected_distortion`) exist [quant-adaptation §1]; `--carry-routing` without
`--anchor-quantizers` + `--fit-from-histogram` refits the grid and re-encodes every row
once with the routing carried. The vacuum/split/insert paths do not use them yet; rows
do not carry a grid id yet (cohorts, `quant-adaptation` §3).

### B.4 What remains unmeasured

- One corpus, one embedding model, one bit width. The "pull toward the common
  direction" is Cohere's geometry; generality is plausible, not tested [0b].
- **The fp16 staging condition.** `local_scalar` encodes from fp16-staged vectors
  (`LeafFlushInput::fp16_vecs`), so its stored code means `encode(fp16(x))` and
  the rebuild invariant is `encode(fp16(decode(c))) == c`. It holds exactly on
  Cohere with ≈ 11× headroom (B.1), but it is a property of the data: a leaf
  dimension whose values sit more than ≈ 1000 steps from zero (`|lo + 15·step|
  / step` above ≈ 1000, i.e. a mean hundreds of leaf-σ from zero) can flip.
  Global scalar families encode from fp32 at emission and are not exposed.
  Not yet checked on any other corpus, bit width or dimension.
- `pq` idempotency passes the unit test only (no 10 M `pq` tree was ever
  rebuilt from codes). The retired families: `local_pq` had no argument
  beyond "a centroid is its own nearest neighbour" and decayed at 1 M [0b];
  `prq` violated P4 by construction (B.1).
- `scalar_lloydmax` refit gen 2 at 10 M; `local_scalar` anchored beyond one
  generation at 10 M; anchored-local **with membership carried** [0c].
- A recall loss that *is* visible: at the 10 M operating point (0.98) refit
  cost 0.4 pp per first step; whether search metrics eventually follow the
  reconstruction error at 10 M is not measured (they do at 1 M by gen 3).
- Re-encode against a **new** grid (not the anchored one): see D7.
- behaviour of `pq` under anchoring (not run) [0b].

---

## C. The grid today

| Property | Value | Source |
|---|---|---|
| Shape | 768 independent 1-D quantizers, K = 16 levels, 4 bits/dim | `src/quant/scalar_lloydmax_quantizer.hpp` |
| Codes | flat packed nibbles, 2 dims/byte, **384 B/vector**; no per-vector header | same |
| Level laws | `scalar_uniform`: `lo_d + step_d·k` (global σ-ruler) · `scalar_lloydmax`: free per-dim LM table · **`scalar_shape`**: `lo_d + step_d·f[k]`, one monotone 16-entry shape `f` shared by all dims, fitted as LM + alternating LS factorisation | same, `train_shape` |
| Fit input | 20 k-row reservoir sample, or the 10 M-row per-dim marginal histogram (LM on a piecewise-uniform density) | 0c Arm D |
| Stored state | 768×16 f32 levels + bounds ≈ 48 KB (+ shape `f` 16 B) per index | companding §3 |
| Kernel | `dot = c0 + Σ (q_d·step_d)·f[code_d]`: nibble unpack → 16-entry byte `f` (`pshufb` / `vqtbl1q`) → `dpbusd`/`vdotq` integer SDOT; 32 vectors per block, 4 queries share one unpack | `src/tree/coders/coder_util.hpp:628–809` |
| Why the shape law | keeps the arithmetic scan (1.86× over the gather form at 4 bits, scalar code) while approximating LM on near-Gaussian marginals | quantizer header; 0c |
| Per-leaf variant | `local_scalar`: fp16 `lo/steps` per leaf (≈ +10.6 MB per 10 M tree), same kernel + one ruler fetch | 0c |

### C.0 The default (decided 2026-12-04)

**`local_scalar` + exact PCA basis.** The product sells strict top-10 from
the codes; callers may re-score the shortlist, but not all can. On cohere10m:

| mode | recon L2² | strict top-10 from codes | shortlist recall f=0.05 / 0.1 |
|---|---|---|---|
| `scalar_shape`, sketched basis (old default) | 0.00527 | 0.9292 | 0.9430 / 0.9810 |
| `scalar_shape`, exact basis | 0.00527 | 0.9292 | 0.9771 / 0.9941 |
| `local_scalar`, sketched basis | 0.00331 | 0.9445 | 0.9435 / 0.9817 |
| **`local_scalar`, exact basis** | 0.00308 | **0.9477** | 0.9774 / 0.9947 |

[M, `per-leaf-rulers-cohere10m.md`, `quant-adaptation.md` §5.] Search CPU
at parity with the global grid (the old +50 % was a rerank bug, fixed).
Why these two and nothing else: every other grid lever (bits, dimensions,
level laws, adaptation) moves strict or shortlist recall by ≤ 0.07 pp in the
tree or costs bytes (D.1–D.5, D.9, D.7); rulers are the one grid change
that moves strict ranking (+1.5…+1.9 pp), and the basis is the one change
that moves shortlist recall (+3.4 / +1.3 pp). Conditions: rulers are fitted
from the leaf's own rows at ingest and never on reconstructions; rows keep
their leaf through codes-only rebuilds (bit-exact at 10 M); the basis is
carried or refit from moments. Rulers help only where leaves are tighter
than the corpus (within-leaf/global variance 0.42 on Cohere, 0.82 on
CulturaX-nomic: no gain there, no harm either). Shipped as the built-in default 2026-12-04 (`docs/exact-pca-handoff.md`):
default builds take the basis from moments of the whole input (bit-identical
to `--pca-from-moments` on the same input, verified on raw codes at 10 M),
`--legacy-sketch-pca` keeps the old sketch as an A/B arm.

**`prq` is excluded from the codes-only regime.** It violates P4 by
construction: its decoder sums level codebooks while its encoder re-derives
the levels greedily, so `encode(decode(c)) != c` (39 of 300 rows on the unit
fixture, B.1). A codes-only rebuild of a `prq` tree cannot re-encode rows
from their reconstructions without churn, so `prq` stays an experiment-only
family for as long as that encoder is its only one.

**Removed 2026-12-19: `prq`, `anisotropic_pq`, `local_pq`.** None had a
measured win in the codes-only regime: `prq` is `pq` plus a 3–8 % QPS tax on
L2 [M, `quantizer-benchmark.md`] and breaks P4; `anisotropic_pq` is a dead
end (§F); `local_pq` decays under rebuild (0.845 → 0.786) [M, 0b]. The
families left are `local_scalar` (default), `scalar_shape`,
`scalar_uniform`, `scalar_lloydmax` and `pq`. `pq` stays as the LUT-scan
baseline and the only sub-384 B family; it has never been measured against
the scalar families at 384 B. Tag `pq-families-eol` is the last revision
with the removed families; trees built with them no longer open. Everything
said about them above and in the gate documents is the record of why.

Measured at 10 M, cold, f = 0.05 / 0.1 / 0.2 [M, 0c]:

| Family | recon L2² | recall@10 | QPS f=0.1 (median of 4) | search CPU / 1000 q | kernel |
|---|---|---|---|---|---|
| `scalar_shape` | 0.00527 | 0.9430 / 0.9810 / 0.9945 | 356.6 | 28–32 user s | arithmetic MAC |
| `scalar_lloydmax` | 0.00397 (−25 %) | 0.9436 / 0.9816 / 0.9949 | 70.6 (**5.0× slower**) | 217–221 user s | per-nibble LUT |
| `local_scalar` | 0.00331 (−37 %) | 0.9435 / 0.9817 / 0.9952 | 329.8 (pre-fix, see D.6) | **28–29 user s** (43–50 before the fused rerank, 2026-12-04) | arithmetic MAC + ruler |

Ceiling context: decoded-ranking recall@10 of the 4-bit codes is the upper
bound for everything above them. Cohere 100 k scalar LM: **0.922** (Python
0.911, C++ 0.9221, tree adds zero loss); dbpedia-1536 @ 933 k `local_scalar`:
**0.948**, improving with corpus size (0.938 → 0.948 over 9.3× data)
[M, companding §4, quantizer-selection]. 8-bit rerank codes: 0.997 end-to-end
[M, quantizer-selection]. Anisotropy: PC0 carries 52.3 % of variance and no
neighbour information; per-dim kurtosis 35.3 [M, companding §1].

Reading: at this operating point recall is routing-bound (25–37 % recon-error
differences ⇒ ≤ 0.07 pp), and the engine bytes/query (463 MB) are identical
for all families — the harness sweeps the whole tree at 1000 queries.

---

## D. Options to improve or adapt the grid

Verdicts: **adopt-now / experiment / watch / reject**. Harness names in §E.
"Ceiling" = `spike_decoded_ceiling` / `spike_bits_elbow` decoded-ranking recall.

### D.0 Re-evaluation against prior measured no-gos (2026-12-03)

The first pass of §D under-weighted results already in our own record.
Re-applied, most options close:

| Option | Prior evidence (ours) | Re-evaluated verdict |
|---|---|---|
| D.1 variance-aware bit widths | Water-filling bit allocation: marginal, per-dim variance is similar (`companding §2`). Mixed widths break the nibble stream; the kernel only stays fast for {0, 4, 8}-bit byte-aligned groups (measured, user-recalled; not in a doc). Literature agrees: ~0 at 4 b/dim. | **reject** as a 4-bit lever; **watch** only as a sub-2-bit bytes saver, behind the D.9 bytes-frontier question |
| D.2 rotation | Spectral whitening destroys neighbour structure (30.9 % survive); PCA rotation + companding worse (rotation Gaussianises marginals, kurtosis 35.3 → ~3, and the heavy tail is what the shape law exploits) (`companding §2, §7.E`). Rotation + uniform was measured as a no-go. PC0 carries 52 % of variance and no neighbour information, so equalising variance buys nothing. | **reject**. Do not reopen without a new corpus whose spectrum is not "one DC component + flat noise" |
| D.3(a) bit-plane / nested sign codes | RaBitQ removed 2026-08-05: sign codes are centroid-relative, so an insert that moves a centroid stalemates every code in the leaf; incompatible with a dynamic tree. Our 1-bit routing plane is a separate, append-safe structure and already provides the coarse pass. | **reject** as a storage family. The centroid-free variant (global grid, 3-bit remainder pack) needs a new kernel and only reorders I/O the sweep already reads in full at 1000-query batches |
| D.3(b) residual second stage | PRQ ≈ PQ on L2 (avg −0.0001 recall, 3–8 % QPS tax; helps only IP at high m) (`quantizer-benchmark`). Per-leaf residual PQ: negative, k-means cannot partition Cohere (residual norm 0.55 → 0.49 from k=16 to 1024) (`companding §2`). Plus: a residual cannot be refit from codes. | **reject** for our L2 metric |
| D.4 rate tiers / 8-bit | "i8 flat row": −24 pp @1536d; the 8-bit kernel only pays behind rerank (durable-lessons). The 8-bit representation that does work is tier 3 (SQ8 rerank codes, 0.997 ceiling) and exact rerank as a default is a dead end (≤0.2 pp, −33…−47 % QPS). "Rate tiers" = different bit widths per row/segment; in our tier model that is exactly the rerank tier: 768 B/row, carried, doubling bytes. | **reject** as a scan grid (2× bytes = 2× cold I/O at the scale where bytes are the wall). Keep tier 3 as an opt-in carried rerank representation only |
| D.5 level laws | 25–37 % lower reconstruction error moves recall ≤ 0.07 pp (0c). Fixed concave companders, power-law, dead-zone, per-vector adaptive companding: all lost. | **deprioritise**: two-segment affine only if it is *cheaper in CPU* at equal recall, never for accuracy |
| D.6 global grid + per-leaf affine correction | `local_scalar`: +0.07 pp recall, +50 % scan CPU, +10.6 MB/10 M; unstable under membership change. | **deprioritise** to "only if a workload shows a recall need at the 4-bit ceiling"; the stability fix (carry the correction with membership) is the part worth keeping |

What survives:

- **D.7 adaptation from original-domain statistics** (below): the only area with no prior no-go, and the one the "index must adapt" requirement needs.
- **D.9 the bytes/recall frontier below 384 B** (new below): at 4 bits recall is routing-bound, so the grid's lever is not accuracy, it is **bytes at equal recall**. `companding §7.E` called this "the billion-scale economics question" and left it unmapped; raw-dim selection was proposed as an afternoon's isolated experiment and never run.

### D.1 Variance-aware bit allocation (A1)

| | |
|---|---|
| Mechanism | Give bits per dimension (or per segment of dims) ∝ log of variance / eigenvalue, by a rate-distortion DP over a squared-error model [L, TC-2010, OTC-2014, 2509.12086]. |
| Expected gain | **Bytes, not recall, at 4 b/dim.** [L] TieredQ vs SAQ on arxiv-nomic-768: per-dim allocation +6.3 pp R@10 at 1.25 b/dim, +1.8 at 2.5, ties at 2 and 3, **−0.2 pp at 4 b/dim**; 36–52 % fewer bytes at R@10 0.95. [L] 2608.19388: greedy recall-driven allocation over 8 buckets, SQ +18 % relative R@100 at 0.17–1 b/dim. [L] OTC: +86 % mAP over variance-only TC on GIST-64. On our data: [I] Cohere has one dominant DC dim and a flat rest, so the useful allocation is "0 bits to PC0" plus uniform — i.e. a rotation question, not an allocation question. Our own earlier water-filling test on raw dims was "marginal (similar variance per dim)" [M, companding §2]. |
| Cost | Same bytes only if reallocated. **Kernel:** the nibble kernel needs per-dimension width known at compile time per 16-dim chunk; widths must come from {0, 4, 8} in byte-aligned groups to keep the unpack → SDOT stream (0-bit dims are dropped from the chunk, 8-bit dims leave the nibble path for the byte path). Widths {1,2,3,5,…,12} need bit unpacking or gathers — a new kernel per width [I]. Build: PCA + O(D·B) DP per leaf, < 1 s [L, SUMMARY-A]. |
| Carried state | Separable and moment-based: allocation is a function of eigenvalues (carry Σ) or per-rotated-dim histograms (OTC). Re-encode from codes stays exact once the allocation is fixed and carried (it is part of the grid). New per-row field: none. Per-leaf: the width vector (768 B as bytes). |
| Risks / dead end if | Cohere's spectrum is "1 + flat": zero gain at 4 b/dim [I]; per-leaf allocations break the single global kernel instantiation; PCA-based allocation inherits D.2's problems. Flat spectra gain nothing [L]. |
| Verdict | **watch** (as a 4-bit accuracy lever: **reject**). First experiment: eigenvalue profile of cohere10m and arxiv1m leaves (hours), then a ceiling run of {0,4,8} allocation from the top-k eigenvalues at equal *bytes* against uniform 4-bit. |

### D.2 Rotation before scalar quantisation; rank reduction (A2)

| | |
|---|---|
| Mechanism | Multiply by an orthogonal matrix (random / Hadamard / PCA) so coordinates have near-equal variance and near-Gaussian marginals, then one grid [L, 2409.09913, 2504.19874, OPQ-2013]. Rank reduction: keep only the first d′ coordinates [L, 2312.16335]. |
| Expected gain | [L] Ext-RaBitQ: random rotation + uniform grid, **4 bits > 90 % recall** on all datasets incl. OpenAI-1536/3072 (IVF); LVQ 1.3–3.1× worse at equal bits — but that is for single-step grids, which equalisation is made for. **Counter-evidence** [L, 2609.09854]: Cohere-768 at **2 bits**, rotated vs not: distance correlation .747 → .907 yet comparison flips 5.83 % → 8.81 % and graph recall 95.7 % → 88.7 %; on GIST rotation cut flips 35.8 % → 9.3 %; benefit is predicted by the sign-entropy gap 1−H_sign (ρ 0.909). int4 is already at 0.997 distance correlation / 2.1 % flips (10.1 % on the hardest fifth). [M] Our per-dim rulers already absorb per-dim range; "PCA rotation + companding" was worse because rotation Gaussianises the marginals (kurtosis 35 → ~3) [companding §2, §7.E]. [L] LeanVec: 768 → 160 dims at 8 bits cannot rank alone (R@10 < 0.90 exhaustive). |
| Cost | Bytes: unchanged. **Kernel:** query must be rotated once per query (D² or a Hadamard, cheap) — the scan is unchanged because the grid is still affine per dim [I]. Build: PCA or draw; a per-leaf rotation is 768² f32 = 2.4 MB/leaf, so rotation must be per index or per segment [L, SUMMARY-A]. Encode at ingest: one mat-vec per vector. |
| Carried state | Moment-based: eigenvectors of Σ of originals, exact under linear maps; or a seeded random matrix (nothing fitted). Re-encode from codes: exact (linear map, then anchored grid). No new per-row field. |
| Risks / dead end if | Flips rise on Cohere (literature's own result at 2 bits); losing the heavy-tailed marginal structure that makes the shape law work; gate 0d shows a PCA **refit on reconstructions** costs 0.3–0.45 pp, so the rotation is fixed per lineage unless a moments-based PCA refit exists. **Rule: measure flips, not MSE** (P8). |
| Verdict | **experiment**, gated by a pre-check. First: per-leaf H_sign and CV(σ) on cohere10m and arxiv1m; then ceiling of random and PCA rotation + uniform 16-level vs `scalar_shape`, scored by flips on a fixed candidate pool and by ceiling recall. |

### D.3 Bit-plane / progressive store: MSB plane = 1-bit code; residual second stage (A3)

| | |
|---|---|
| Mechanism | (a) Nested planes: for a centred grid the MSB of the code is the 1-bit sign code; scan it first with a bound and open the rest for survivors [L, 2409.09913]. (b) Second stage codes the residual `x − Q1(x)` with B2 bits [L, 2304.04759, 2402.02044]; sparse-sign residual [L, 2601.09985]. |
| Expected gain | (a) A speed/bytes lever, not an accuracy lever: zero extra storage if planes are stored split; Ext-RaBitQ 4/5/7 bits → >90/95/99 % recall [L]. (b) [L] LVQ: residual stage matters only for B1 ≤ 5; LVQ-8x2 (10 bits) matches the fp32 search window. FaTRQ: 1.6 b/dim sparse ternary residual ≈ 4-bit SQ MSE at 42 % of bytes (MSE 0.0134), 2.8× fewer SSD fetches. [M] Our own: 4-bit decoded ceiling 0.948 vs **8-bit rerank 0.997** (dbpedia-1536) — the headroom a second stage could buy is large; whether a 4+4 residual plane gets there is unmeasured. |
| Cost | (a) A 1-bit plane is 96 B/row; the remaining 3 bits are not byte- or nibble-aligned per row — either a block-level 3-bit pack with a new unpack, or keep 4-bit storage and only reorder I/O (no byte saving). Two stores or two passes. (b) +384 B/row at 4-bit residual (768 B total, same as 8-bit) and a second SDOT; base-3 trits need a LUT decode (gathers). |
| Carried state | (a) Nothing fitted; nested planes are the same code. (b) **A residual plane cannot be refit from codes**: δ = original − reconstruction; a residual fitted on a reconstruction is ≈ 0 [L, FaTRQ notes, SUMMARY-A]. It must be carried verbatim as a **new per-row field** and copied on every move. Tier membership needs an original-domain error estimate per row (e.g. residual norm stored at encode). |
| Risks / dead end if | (a) Plane-split layout costs more in kernel/SIMD complexity than the saved bytes; at 1000-query batches the sweep reads the whole tree regardless of f, so "read less first" only pays with smaller windows or larger corpora. (b) At 768 B/row, uniform 8-bit is the simpler competitor and must be beaten at equal bytes. |
| Verdict | (a) **experiment** (layout-level, after a ceiling shows a 1-bit-first prune is tight enough). (b) **experiment**, offline ceiling first: 4-bit + 4-bit residual vs 8-bit uniform vs 4-bit + exact-norm. |

### D.4 Rate tiers and streaming rate adaptation (LVQ 2402.02044)

| | |
|---|---|
| Mechanism | Per-row or per-segment width chosen at encode (8-bit tier for hard rows/segments); or a single per-vector step grid (LVQ) with per-vector min/max and a streamed mean μ from a recent window [L, 2304.04759, 2402.02044]. |
| Expected gain | [L] LVQ-8: 5.2× QPS of PQ at 0.9 recall (Deep-100M); Turbo layout +22–26 % over LVQ (unpack = mask or shift+mask, 2 instr vs 7); M-LVQ ≈ +0.5 bit; streaming μ: ≤ 9.4× (iid) / 8.8× (shift) QPS vs full precision. [M] 8-bit scalar rerank codes 0.997 vs 0.948 4-bit ceiling; bias must be f32/scaled-u16 (fp16 bias −2.4 pp) [quantizer-selection]. |
| Cost | Tiers: a per-row tier byte or per-segment tier in the header; **two code paths and two block layouts** in the scan; 8-bit rows are 768 B. LVQ single-step: Σ q_i·c_i then one FMA — cheaper than our per-dim lo/step [L, SUMMARY-B]; per-vector window is 2 floats/row (+8 B, padded to 32 B). |
| Carried state | LVQ's fitted state is only μ (first moment of originals, 1 % of vectors suffices) plus per-row scalars ⇒ fully moment-based, refit-exact. Tier choice is per-row state set from originals at encode; carried thereafter. M-LVQ centres are k-means vectors, not moments. |
| Risks / dead end if | Single-step LVQ loses MSE to per-dim rulers on heavy-tailed marginals (our shape law exists for that reason); 2-bit PQ tier lost everywhere [M, durable-lessons]; tier selection fitted on reconstructions would under-estimate hard rows [I]. |
| Verdict | LVQ layout: **adopt-now** as a kernel-layout reference (Turbo permutation). Rate tiers: **experiment** — first the distribution of per-row 4-bit error on cohere10m and the ceiling of "8-bit for the hardest x %". Streaming μ adaptation of *stored* rows: see D.7. |

### D.5 Level policies: Lloyd-Max vs loaded uniform vs two-segment companding

| | |
|---|---|
| Mechanism | Per-dim optimal (LM) vs affine `lo + step·k` (loaded uniform) vs shared-shape `lo_d + step_d·f[k]` vs a two-segment piecewise-affine law vs a computed non-uniform inverse (NVQ). |
| Expected gain | [M] 4 bits, Cohere-10M: LM 0.00397, affine shape 0.00527 (1.33×), local affine 0.00331 (1.59×); recall spread ≤ 0.07 pp. [L, **secondary sources only** — lecture notes; Gray & Neuhoff not fetched] a loaded uniform grid at equal level count is ×1.42 (1.53 dB) MSE worse than LM on a Gaussian marginal; so **our 25–37 % is essentially the whole theoretical scalar gain**, and companding can only approximate LM from below. [M, companding] 100 k Cohere ceilings: μ-law 81.7 %, A-law 83.0 %, A-law+LM 89.6 %, raw LM 91.1–92.2 %. [L] TurboQuant (LM on a Beta marginal after rotation) claims > RaBitQ in figures only; 2604.19528 could not reproduce it. [L, NVQ] per-vector 2-parameter compander, computed decode, lower error than uniform/PQ at 4–8 bits (figures). |
| Cost | **The 5× kernel gap**: LM is non-affine ⇒ per-nibble LUT ⇒ 70.6 vs 356.6 QPS [M, 0c]. An affine law is one MAC per dim. Two-segment piecewise-affine: one compare + FMA per dim (or a shape table of 16 entries already is piecewise) — keeps the stream, unmeasured. NVQ: per-vector 2-parameter search at ingest; decode via a piecewise-linear logit (no exp/log) — SIMD numbers absent from the paper. |
| Carried state | All of these are functions of per-dimension marginals ⇒ fittable from 64–256-bin histograms of originals (LM done: 0.00392 vs 0.00397 sample fit) [M, 0c-D]. A **population-level** compander (one (a, b) per leaf/dim) is fittable on a binned density [I]; NVQ's per-vector θ is per-row state and refitting it on a reconstruction is the gate-0b failure mode [L, NVQ notes]. No new per-row field for population-level laws. |
| Risks / dead end if | Recall does not move (37 % MSE → 0.07 pp); fixed concave companders and per-vector adaptive companding already lost [M, durable-lessons]; a non-affine law without a gather-free kernel is dead on arrival (P5). |
| Verdict | **experiment**: two-segment (or 16-entry shape refit per leaf) affine law vs `scalar_shape`, in the ceiling harness and a scalar-kernel microbench. Non-affine LM as a storage family: **reject** until a fast scan exists. NVQ per-vector: **watch**. |

### D.6 Global grid + per-leaf affine correction vs leaf-local ruler (B4 / LVQ)

| | |
|---|---|
| Mechanism | `local_scalar` fits an fp16 `(lo_d, step_d)` per leaf from the leaf's own vectors [M]. Alternative B4: keep the global grid as the fixed point and carry a **per-leaf affine correction** `(a_l, b_l)` with the membership; a split copies the parent's correction until the child's own ingest histogram is large enough to refit [L, SUMMARY-B]. |
| Expected gain | [M] leaf-local ruler: −37 % recon error, +0.07 pp recall, +50 % scan CPU, +10.6 MB/10 M tree. [L] LVQ: locality of the affine parameters is what matters; no paper isolates leaf-local vs global at equal bits. |
| Cost | Per leaf: 2 × 768 fp16 ≈ 3 KB (+10.6 MB per 10 M). Scan kernel identical to the global family; the ruler is folded into per-leaf tables by a padded AVX-512/NEON pass (~1 % of cycles). The +50 % search CPU of 0c was the rerank decoding into a heap vector per call, not the ruler; with the fused rerank local_scalar is within noise of `scalar_shape` (28.8 vs 28.0 user s at f = 0.1, warm, identical recall) [M, 2026-12-04]. Cold QPS not re-run. Build RSS for anchored local builds 10.6 GB vs 6.1 GB global [M, 0c]. |
| Carried state | **How it resolves `local_scalar`'s instability**: the instability is membership movement between rulers (54.5 % of rows in one anchored 10 M generation; kept-leaf rows churn 2.3 %). With segments owning their rows (A5 semantics) and the correction carried with the segment, a non-moving row never sees another ruler; a moved row is re-encoded once against its new segment's correction and pays the error once (A4: 0.00331 → 0.00383 overall) [M, 0d]. The correction is two quantiles (or mean/σ) per dim of the leaf's originals ⇒ moment/histogram-based, reversible. No new per-row field. |
| Risks / dead end if | Segments are rebuilt/re-clustered as a whole (then it decays as in 0b/0c); the global grid itself is refit from originals and every correction must then be re-expressed (exact: compose the affine maps) or every row re-encoded (D7). |
| Verdict | **the default family (decided 2026-12-04, §C.0)** — inside the segment model, membership carried: gate-0-style chain with membership carried, 3+ generations at 10 M, plus the moments accumulator. |

### D.7 Adaptation under a streaming corpus with codes only (B2 / B3)

| | |
|---|---|
| What every published method does | Consume **arriving originals**: Online PQ updates codebooks on new batches [L, 1711.10775]; streaming LVQ refreshes μ from a recent window and never re-encodes stored rows [L, 2402.02044]; CoDEQ assumes full precision on disk as an axiom [L, 2512.18335]. None refits on stored codes. Why it does not apply: new originals adapt the grid for *new* rows; a stored row keeps its old code, so after a drift the index holds two grids and the frozen one silently loses recall (CoDEQ's FrozenPQ decay). For already-stored rows the only options are carry, or one re-encode from the reconstruction. |
| Reversible statistics | Per-dim **histograms with signed counts** (fixed or equi-depth bins): add and subtract exactly; 64–256 bins suffice for the grid fit [M, 0c-D]. **`(n, Σx, Σxxᵀ)` per leaf**: exact and reversible PCA refit from originals; 2.4 MB/leaf at d = 768 fp32 ⇒ ~6.9 GB for 2900 leaves at 10 M — too heavy per leaf unless segments are far fewer than leaves; Frequent Directions sketches the covariance with ‖AᵀA−BᵀB‖₂ ≤ ‖A−A_k‖²_F/(ℓ−k) [L, 1501.01711]. KLL gives mergeable quantiles but cannot subtract [L, 1603.05346]. |
| Drift trigger | QuantTree: χ²/TV on an equal-probability histogram of new **originals**, distribution-free thresholds, K = 32…128 [L, boracchi18a]. Compute on ingest; never on reconstructions. |
| One-shot re-encode against a histogram-fitted grid | **[M] measured 2026-12-03** (`quant-adaptation.md` §3–4): the bound holds with 0 violations and is tight (max ratio 1.000; take the *max adjacent* step, the shape law's cells are asymmetric, and exclude saturated values); the expected cost is one more quantization step per re-encode, as the (Δ₁²+Δ₂²)/12 model predicts. The bound is **not** the right claim for the design: the recall cost is (−1.1 pp offline at the first refit, −0.1 pp in the tree). Original argument, kept for the record: let x be the original, x̂₁ = x + e₁ the stored reconstruction with per-dim step Δ₁, Q₂ the new grid with step Δ₂. Per dimension \|e₁\| ≤ Δ₁/2 and \|Q₂(x̂₁) − x̂₁\| ≤ Δ₂/2, so the re-encoded row satisfies \|x̂₂ − x\| ≤ (Δ₁ + Δ₂)/2 per dim: bounded once, and then anchored — it does not accumulate, unlike a refit. Under the usual uniform-noise model E[e₂²] ≈ (Δ₁² + Δ₂²)/12, i.e. up to 2× the gen-0 MSE when the steps are equal; the model's independence assumption is exactly what re-encoding violates (the error of Q₂ is a deterministic function of e₁), so treat the bound, not the estimate, as the claim. The alternative to not re-encoding is a grid that is increasingly wrong for the drifted rows; which is worse is **unmeasured**. Nothing in the literature quantifies ‖Q₂(x̂₁) − x‖ [L, SUMMARY-B not-found #3; seg SUMMARY]. |
| GPTQ-style error feedback | Choose the new code per dimension to cancel the accumulated old error using a Hessian (second moments) of originals [L, 2210.17323]. Needs cross-dim covariance and sequential encoding; untested for ANN; would make the one-shot re-encode *not* a pure function of the reconstruction — breaks P4's simplicity. **[I]** |
| Measured (2026-12-03) | `quant-adaptation.md`. Trigger: χ² at ~48 k df fires on any shift (half-to-half within one corpus z 15–36) where the grid cost is nil (err ×1.001); gate on `expected_distortion(G_cur, H_X) / expected_distortion(G_X, H_X)`. One-shot re-encode: the bound `(reach₁ + reach₂)` holds (0 violations) and is tight (max ratio 1.000); the *expected* cost is one more quantization step per re-encode (offline: A's error +63 %, recall −1.1 pp at the first refit, −3.0 pp after three waves; tree at 10 M: error ×2.0, recall −0.08…−0.15 pp). Single grid loses for both the old and the new corpus; cohorts win. Extreme arm (two models, same texts, `llama-server`): the joint grid has 10× the new corpus's own error, A −3…−6 pp; cohorts stay at 0.92. Moments PCA: built; see D.10. |
| Verdict | Histograms + trigger **adopt-now** (with the effect-size gate). One-shot re-encode: **bounded but not free — use it only to merge cohorts, never as the routine adaptation**. Cohorts (grid id per row/segment): **adopt as the design**. Moments PCA refit: **done, and better than the sample fit** (D.10). GPTQ feedback: **watch**. |

### D.8 Other literature that matters

| Item | Why it matters here | Verdict |
|---|---|---|
| TurboQuant (2504.19874) caveats | Results are figures only; needs a rotation and a **table** decode; the "LM > uniform" claim was not reproduced by 2604.19528. Useful constant: MSE within ≈2.7× of the Shannon bound; SLB D(B) ≥ 2^{−2B/d}. | watch |
| RaBitQ stored scale (2604.19528, RSLM 2608.30384) | A stored factor that is IP-optimal (·1/cos) injects a coherent norm bias per generation if reused for re-encode. For 1-bit/low-bit families: store the norm separately (4 B) and renormalise. [M] On `scalar_shape` renormalising the gate-0 reconstructions changed L2² by only −2 % (gen0 0.00527 → 0.00516; gen3 0.01294 → 0.01279; synthesis §3, numeric only) — a weak lever for this family; the norm is kept for `get()` semantics. | adopt-now (norm f32 per row); otherwise n/a |
| FaTRQ (2601.09985) | Sparse-sign residual plane at 1.6 b/dim ≈ 4-bit SQ MSE at 42 % bytes; base-3 packing is gather-bound; must be carried. Also: "lower MSE does not always mean higher recall". | watch |
| Ext-RaBitQ nested planes (2409.09913) | MSB = 1-bit code; 4/5/7 bits > 90/95/99 % recall. Basis of D.3(a). | experiment |
| Flip analysis (2609.09854) | Close-call margin predicts flips (ρ 0.91–0.99); MSE does not (ρ 0.05). Basis of P8 and the flip-rate audit. | adopt-now (method) |
| SAQ / MRVQ (2509.12086, 2610.03651) | O(D) coordinate-descent encoders and second-scale PCA-scalar refits make per-segment re-encode cheap in CPU. Not needed yet: our encode is already O(D). | watch |
| QINCo2 (2501.03078), ANNS-AMP (2606.07156), idempotent AE (2606.22304) | Neural decode / ASIC bit-serial / autoencoder manifolds: not scalar, not our kernel. | irrelevant |

### D.9 Bytes/recall frontier below 384 B (raw-dim selection; fewer bits on fewer dims)

| | |
|---|---|
| Mechanism | Keep the k highest-discrimination raw dimensions (no rotation), drop the tail; or spend more bits on fewer dims (`companding §7.E–F`). Rank reduction after rotation is the literature's version (LeanVec: 160 B alone reaches R@10 < 0.90, so dimensions alone are not enough [L, 2312.16335]); raw-dim selection keeps the heavy-tailed marginals that the shape law exploits. |
| Why it is the right lever | At 4 bits, 25–37 % reconstruction-error differences move recall ≤ 0.07 pp [M, 0c]: the grid cannot buy recall. It can buy **bytes**, and at 1 B rows cold NVMe is the wall: a 256 B code that holds recall would be ~1.5× fewer leaf bytes per sweep. The 4-bit → 8-bit frontier and the 384 B → 256 B frontier are the two ends of the same curve, currently unmapped on cohere10m (`companding §7.F` asked for the 8-bit ceiling first; still not measured). |
| Carried state | Selection is a function of per-dimension statistics (discrimination / variance / histogram) of originals ⇒ separable, refit-exact. Codes of dropped dims are simply absent; re-encode from codes stays exact. No new per-row field. Dimension set is lineage metadata (changing it = full re-encode from reconstructions = D.7's one-shot bound). |
| Risks / dead end if | The 4-bit decoded ceiling (0.92–0.95) collapses when any meaningful share of dims is dropped; "discrimination" is not predictable from variance (PC0 has all the variance and no information). |
| Measured (2026-12-03) | `quant-frontier.md`. Best implementable point under 384 B: 640 × 4 bits (320 B) at **−4.3 pp**; 512 × 4 (256 B) −9.6 pp. Bits on fewer dims lose at every byte budget (384 B: 4b×768 0.933, 6b×512 0.823, 8b×384 0.754). The pair-flip rule beats second-moment selection by 1.7–3.1 pp while its reconstruction error is up to 2.9× higher. 8-bit ceiling 0.988 vs 4-bit 0.933. |
| Verdict | **closed** — 384 B is the smallest scalar code within 0.3 pp of today's ceiling on cohere10m; no engine support for codes on a dimension subset. One corpus; arxiv1m unmeasured. |

### D.10 Routing basis: the sample fit is a weak sketch (measured 2026-12-03)

| | |
|---|---|
| Finding | `compute_pca_rotation_public` is a randomized projection (p = k+16 = 144 Gaussian directions, no power iterations). On cohere10m its first row holds 7.8 % of the sample variance where PC0 holds 52.4 %; its top-32 rows capture **10.7 %** of the variance, the exact top-32 **63.0 %**. The build log's "variance explained" was computed from the sketch's pseudo-eigenvalues (73.9 % reported); it now measures the share on the sample. [M, `quant-adaptation.md` §5] |
| Effect | Same codes, same grid (anchored gen0, reconstructions bit-identical), only the basis differs: recall@10 0.9430 / 0.9810 / 0.9945 → **0.9771 / 0.9941 / 0.9985** at f = 0.05 / 0.1 / 0.2 (+3.4 / +1.3 / +0.4 pp), QPS within spread. f = 0.05 with the exact basis ≈ f = 0.1 with the sketch: half the probed leaves at equal recall. [M] |
| Basis | `--pca-from-moments`: cov = Σxxᵀ/n − μμᵀ from `MomentAccumulator` of all 10 M originals → Jacobi. The moments-vs-sample difference is nil (63.04 % vs 62.96 % captured on the other's covariance); what matters is exact vs sketched. |
| Basis change | Routing + plane derived from reconstructions under the moments basis (M0d): −0.04 pp at f = 0.1, +0.14 pp at f = 0.05 vs from originals (M0o). The −0.3…−0.45 pp of gate 0d came from refitting the basis on reconstructions, not from deriving routing from them. [M] |
| Verdict | **adopt — SHIPPED as the default (2026-12-04, §C.0, `exact-pca-handoff.md`).** Default builds fit from moments of the whole input; carry arms unchanged (a basis change is a routing change, carried centroids are basis-specific — any `--carry-routing` arm keeps the previous tree's basis verbatim). One corpus then two: on arxiv1m (flat spectrum, eig0/eig1 1.3×) the exact basis is still never worse — +2.1 / +0.6 / +0.2 pp shortlist recall at f=0.05/0.1/0.2 over the sketch, ceiling unchanged. Build-cost A/B (clean, quiet box, 2026-12-05, cohere1m, 8 threads): default exact-moments PCA 46.5 s total wall / 83.3 user s (sample 4.8 s incl. moments, pca 21.0 s Jacobi) vs `--legacy-sketch-pca` 22.2 s / 40.7 s (pca 0.48 s): +24 s wall (+108%) at 1M, RSS neutral (peak 1.55 vs 1.60 GB). Consistent with the 10M defaults-build log (total 881.8 s; sample 47.4 s + pca 20.9 s, taken under concurrent load). One-time build cost against +3.4/+1.4 pp cold recall at f=0.05/0.1 on cohere10m (search CPU parity, see mutation-gates-results.md 'Deferred cells'). Raw: /mnt/sextant/cohere1m/timing/. |

---

## E. Ranked plan

All offline ceilings before any engine change. Corpus: cohere10m first;
arxiv1m as the second corpus (different anisotropy: eig0/eig1 1.3× vs 57×,
kurtosis 1.0 vs 35.3 [M, companding §1]). Costs are box-hours on the 9950X,
[I] estimates. Cold QPS only under `BENCHMARK_RULES.md`.

| # | Experiment | Hypothesis | Harness | Success criterion | Cost |
|---|---|---|---|---|---|
| 1 | **Bytes/recall frontier** (D.9 + 8-bit ceiling) | … | **done** — `spike_frontier`, cohere10m: `quant-frontier.md`. | No point < 384 B within 0.3 pp (best: 640×4b, −4.3 pp) → D.9 closed. 8-bit is +5.5 pp over 4-bit (the stop rule did not fire). | done |
| 2 | **Adaptation machinery + one-shot re-encode bound** (D.7) | … | **done** — `spike_adapt` (culturax en→ru→de→es→fr), `hist_merge`, tree S6: `quant-adaptation.md` §2–4. | Bound holds (0 violations). Trigger fires, but needs an effect-size gate. Single grid: A −3.0 pp after 3 waves → **cohorts**. Tree: −0.1 pp. | done |
| 3 | **Moments-based PCA refit** (D.7) | … | **done** — `spike_moments_pca`, M0o / M0d trees: `quant-adaptation.md` §5. | Passed: 0.9941 vs A4 0.9833 at f=0.1 — because the *sample* fit is a weak sketch (D.10). Basis change from reconstructions costs ≤0.15 pp. | done |
| 4 | **Flip-rate audit** (method, P8) | Baseline flip rate of `scalar_shape` int4 on cohere10m with exact neighbours. | Method of 2609.09854 on a 100 k-row candidate pool. | A baseline number (lit: 2.1 % all, 10.1 % hardest fifth at int4) to judge every later variant. | hours |
| 5 | **Per-leaf affine correction inside segments** (D.6) — only if a workload needs recall above the 4-bit ceiling | With membership carried it is a fixed point. | 3+ generations at 10 M with `--carry-membership`. | No drift; recall +≤0.1 pp for +50 % scan CPU. | 1 day |

Closed by prior no-gos (D.0): D.1 at 4 b/dim, D.2 rotation, D.3(a) sign/bit-plane
store, D.3(b) residual stage, D.4 rate tiers as a scan grid. Not scheduled:
GPTQ feedback.

---

## F. Non-goals / dead ends

From `durable-lessons-register.md` ("do not reopen") and our measurements,
plus the literature's negative results relevant to the grid.

| Dead end | Evidence |
|---|---|
| 2-bit PQ tier | loses everywhere [M] |
| LCQ / anisotropic ranking-loss level training | [M]; also MSE no longer moves recall at 4 bits (trainer fixes gave +0.05 pp) |
| `scalar_shape` as a flat LM row | corpus-dependent [M] |
| Closure replication on cohere; per-leaf residual PQ | residual norm 0.55 → 0.49 over k = 16 → 1024; k-means cannot partition cohere [M] |
| RaBitQ as a family | centroid-dependent, incompatible with the dynamic tree [M] |
| Spectral whitening / sub-band; inter-dimension DPCM; graph diffusion | destroy neighbour structure [M, companding §2] |
| Fixed concave companders; power-law companding; dead-zone quantizer; per-vector adaptive companding; Wiener shrinkage | all worse than LM or no help [M, companding §2] |
| PCA rotation **+ companding** | rotation Gaussianises marginals, kills companding [M, companding §2, §7.E] — note this is not a verdict on rotation + uniform (D.2) |
| SVE2 gather-FMA scan; SIMD of the single-code LUT path without a layout change | gather latency was ~3 % of cycles; the scalar index math is the cost [M] |
| Refitting any grid/PCA on reconstructions | unbounded drift; −3.3 pp recall in 9 gens [M, 0b]; PCA refit −0.3…−0.45 pp [M, 0d] |
| Per-generation XOR code diffs / residual chains against a gen-0 base; sorting rows by bias for page-level corrections | synthesis traps: lineage coupling for no measured search benefit |
| Freezing plane/codebooks forever to avoid drift | kills rebalance and bootstrap; CoDEQ shows frozen quantizers are what drifts [L, 2512.18335] |
| Non-affine level tables as a storage family without a fast scan | 5.0× QPS [M, 0c] |
| Rotation at 2 bits on Cohere-like corpora | flips 5.83 → 8.81 %, recall 95.7 → 88.7 % [L, 2609.09854] |
| Rank reduction as an accuracy lever | LeanVec 160 B: R@10 < 0.90 alone [L] |
| Mixed bit widths outside {0, 4, 8} in byte-aligned groups | nibble kernel loses more than allocation gains (measured, user-recalled) |
| Residual stage on L2 (PRQ, per-leaf residual PQ) | −0.0001 recall for 3–8 % QPS [M, quantizer-benchmark]; k-means cannot partition Cohere [M, companding §2] |
| 8-bit / i8 as the scan grid; rate tiers | i8 flat row −24 pp @1536d; as a tier it is 2× bytes; exact rerank default ≤0.2 pp for −33…−47 % QPS [M] |

---

## G. Open questions and not found in the literature

Merged from `grid-2026-12/SUMMARY-A.md`, `SUMMARY-B.md`, `seg-2026-12/SUMMARY.md`,
and gates 0b–0d. Honest status: none of these has a number.

**Ours (unmeasured)**
1. ~~Any re-encode against a *new* grid from a 4-bit reconstruction~~ — measured: `quant-adaptation.md` §3–4 (bound holds and is tight; expected cost one more step per re-encode). Still open: its cost for `local_*` families and for rows that move leaves at the same time.
2. ~~A moments-based PCA refit~~ — built and measured (`quant-adaptation.md` §5); the open question it opened: an exact PCA on a second corpus, and why the sketch was good enough to go unnoticed.
3. Whether 25–37 % recon-error advantages ever show in recall (lower f, larger k, rerank on reconstruction, less common direction).
4. `local_scalar` anchored with membership carried, ≥ 3 generations at 10 M.
5. ~~The 8-bit / 6-bit decoded ceiling on cohere10m~~ — 0.988 / 0.973 vs 0.933 at 4 bits (`quant-frontier.md`).
6. Distribution of per-row 4-bit error: which rows/segments are "hard" and would an 8-bit tier for the hardest x % pay.
7. Cost of carrying `(n, Σx, Σxxᵀ)` per segment (2.4 MB/leaf at 768-d) and whether Frequent Directions is needed.
8. Behaviour of `pq` under anchoring; generality beyond Cohere (arxiv1m pending).

**Not found in the literature**
9. Equal-bytes recall/MSE at 4 and 8 bits of two-segment piecewise-affine vs μ/A-law vs Lloyd-Max vs uniform on embedding marginals.
10. Scalar equal-bytes comparisons at 4 b/dim with/without bit allocation or rotation on 768-d text; kernel timings for mixed-width scalar codes.
11. Lloyd-Max fitted from a histogram rather than samples (bin-resolution error analysis).
12. Any quantified multi-generation re-encode in ANN; any bound on ‖Q₂(x̂₁) − x‖; fitting a scalar quantiser on reconstructions. (Image compression 2210.17039 is the only multi-generation study; Kim et al. 2020 is cited from secondary only.)
13. Error correlation under re-encoding — all RaBitQ/QuadSketch theory assumes noise independent of the vector.
14. Quantizer freshness when full precision is unavailable (CoDEQ's model requires fp on disk); refit triggers tied to quantiser error; cost of a full re-encode.
15. Routing-plane accuracy when the plane is built from reconstructions (0d shows the PCA refit is the loss; no paper).
16. Leaf-local vs global scalar grid at equal bits; stability under reassignment; histogram maintenance under deletes in ANN indexes.
17. Gather-free non-uniform kernels: NVQ is the only computed-decode design and has no SIMD numbers; no AVX-512 LUT scan was attempted by us.
18. Cold-SSD segment layout interactions (1–4 MB cluster-major, journal, vacuum = rebuild) with quantized re-encode; closure replication (~15 % of slots) and its re-encode cost.
19. Panter–Dite / Zador constants (the ×1.42 loaded-uniform penalty) verified from lecture notes only; TurboQuant vs RaBitQ unresolved (2504.19874 vs 2604.19528).
