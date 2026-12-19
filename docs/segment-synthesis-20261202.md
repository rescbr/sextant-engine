# Segmented storage — gate 0 + literature synthesis (2026-12-02)

Status: research output for the segmented storage design (regime 1). Nothing
here is implemented. Companion docs: `segment-gate0-generation-decay.md`
(measurements), `../../academic_literature/seg-2026-12/SUMMARY.md` (paper
notes), workspace `docs/segmented_index_design.md` (canonical design).

## 1. What gate 0 measured

Rebuilding the cohere10m tree from *decoded codes*, generation after
generation (scalar_shape, plane b1g blob, f=0.1, cold):

| gen | recall@10 | cold QPS | L2² of recon vs original |
|---|---|---|---|
| 0 | 0.9810 | 397 / 401 | 0.00527 |
| 1 | 0.9773 | 391 / 386 | 0.00945 |
| 2 | 0.9786 | 356 / 394 | 0.01025 |
| 3 | 0.9778 | 401 / 404 | 0.01294 |

Search metrics: one recall step (−0.4 pp) then flat; QPS and bytes read
indistinguishable. Reconstruction error: 2.45× after three re-encodes, not
yet a plateau; per-step added error halves (0.0053 → 0.0039 → 0.0024 →
0.0012) but increments are correlated (same grid snap). Reconstruction norm
contracts slightly. Caveats: one corpus, one coder family, three generations.

## 2. What the literature says

- CORRECTION (2026-12-02, after an independent search): the first pass
  claimed "no paper studies multi-generation re-encode". That is true only
  for ANN vector quantization. Multi-generation loss is an established
  topic in *learned compression*: learned image compression
  2210.17039 (successive inter-generation compression; degradation converges,
  < 1 dB PSNR after 50 re-encodes; fixes = idempotent encode∘decode,
  "straight" fixed rounding instead of data-dependent "corrected"
  quantization, reversibility loss) and learned point-cloud attribute
  compression 2507.01320 (identifies non-idempotent quantization as cause
  of accumulation; mapping-idempotency constraint). Engineering notes on
  repeated dequant→requant of KV caches report the same drift and solve it
  by keeping a bf16 "master" of just the volatile fields.
  Transferable ideas: (a) make encode∘decode idempotent under the *same*
  quantizer — then re-encode with an unchanged quantizer is exactly free;
  (b) prefer fixed/data-independent rounding parameters over ones refitted
  from (already drifted) data at each generation; (c) their convergence
  curves are consistent with our halving increments: drift plateaus.
- No ANN-index paper studies multi-generation re-encode error. Every
  reassign/re-encode result assumes full precision on disk.
- RaBitQ's stored scale is IP-optimal (·1/cos), not reconstruction-optimal
  (·cos): reusing it for re-encode injects a coherent norm bias per
  generation (2604.19528). Renormalising the final reconstruction to the
  true norm beats anisotropic loss (RSLM 2608.30384).
- Sign-bit prefix + ~12 B factors give per-vector distance lower bounds:
  scheduled, page-coalesced SSD I/O (eager overlap collapses to 0.45× at
  SSD saturation) (RaBitQ-SSD 2610.02652).
- Training-free O(D) coordinate-descent encoders and second-scale PCA-scalar
  refits make per-leaf re-encode cheap (SAQ 2509.12086, MRVQ 2610.03651).
- CoDEQ (2512.18335): frozen quantizers lose recall under stream; rebuilds
  do not; its Frozen-vs-Rebuild drift protocol is a ready harness.

## 3. Synthesis (divergent run, 30 ideas, clustered)

### Converge — three things the storage layer should adopt

1. **Codes are the owned state; carry the truth that is cheap.** Stance A
   (no originals tier) is supported for *search* by gate 0. What can be
   stored losslessly per row is the original norm (f32) and scale factors
   recomputed against the *reconstruction* at every re-encode. 4–8 B/vector.
   ★ non-obvious, but **measured weak here**: post-hoc renormalisation of
   the gate 0 reconstructions (originals are unit-norm) changes mean L2²
gen0 0.00527 → 0.00516 and gen3 0.01294 → 0.01279 (−2 %); reconstruction
   norm only contracts 0.996 → 0.988 over three generations. scalar_shape's
   drift is directional (grid snap), not norm bias. The norm is still cheap
   to keep and matters for RaBitQ-style families (coherent ·1/cos bias) and
   for `get()` semantics, but it is not the lever for this family. Tested
   numerically only; not yet tested as a re-encode input.
   The literature's *idempotency* angle is the stronger guard for the
   common case: with an unchanged leaf quantizer, re-encode(decoder(c))
   must reproduce c exactly (an invariant to test per coder family); drift
   then only arises when a row actually changes leaf/quantizer.

2. **Lineage per segment.** Every segment records coder family/version,
   codebook id and re-encode generation. Re-encode is an explicit,
   per-segment event; nothing silently mixes generations. Enables: drift
   audit per segment, forced re-train scheduling, format upgrade as
   "re-encode segments whose lineage is old". Cheap (header bytes).

3. **A drift canary.** A tiny stratified sample of originals (per index,
   e.g. 0.1–1%) kept outside the hot path, used only to measure
   recon-vs-original error after each re-encode generation and trigger
   investigation when a threshold is crossed. Converts a silent failure
   into a signal. Not a source for re-encoding (that would be stance C by
   the back door) — a measurement instrument.
   **Not built.** The tool landed on 2026-12-05 under this name (§6) is a
   different instrument: `sextant drift-check` compares ingest marginals
   against the build histogram and measures distribution shift, not
   recon-vs-original error after a re-encode. No originals sample is kept
   and no reconstruction-error trigger exists in the engine.

### Structural items (already in the design, reinforced)
- Fixed-width columnar stripes per coder, no per-vector headers, no pointer
  chases: kernels do arithmetic over sequential bytes (ALU > RAM lesson).
- Cluster-major segments include closure replicas in each owner's segment:
  a leaf read never crosses segments.
- Vacuum only rewrites segments whose (delta+dead)/base crossed threshold;
  base groups are copy-on-nothing.

### Experiments for stage 2+ (not decisions)
- Sign-prefix lower bounds as a storage contract: coalesced, *scheduled*
  reads (bounded in-flight, re-check bound at issue) instead of eager issue.
- Fuse routing plane bits with leaf code sign-prefix (one read serves both).
- Per-cluster error budget as the re-encode trigger.

### Traps
- Per-generation XOR code diffs / residual chains against a gen-0 base:
  couples every row to its lineage, complex, and gate 0 shows no search
  benefit for that complexity.
- Freezing plane/codebooks forever to avoid drift: kills rebalance and
  bootstrap; CoDEQ shows frozen quantizers are the thing that drifts.
- Sorting rows by bias for page-level corrections: speculative, layout
  churn for unmeasured gain.
- Treating the 3-generation plateau as proven: it is not (error still
  creeping, one corpus, one family). The image-compression literature
  reports convergence over 50 generations, which supports but does not
  prove a plateau here.

## 4. Consequence for the stance question

**REVISED after gate 0b** (`segment-gate0b-idempotency-anchored-grid.md`).
Gate 0's "measurable but bounded" was an artifact of three generations on
10M. On a 1M subset over 10 generations, refitting grids on reconstructions
 does NOT converge: L2² vs original 0.0053 → 0.0625 (12×, increments
increasing), recall@10 0.899 → 0.867. Drift is systematic contraction
towards the corpus mean (per-row increments 100 % same-sign, r→0.996).
Anchoring the grid (carry the fitted quantizer as immutable metadata) is
an exact fixed point from generation 1: L2² and recall constant, 0 % churn.

| stance | verdict after gate 0 + 0b |
|---|---|
| A codes only | viable ONLY with anchored grids: the fitted quantizer is owned metadata, refit only at explicit rebalance from originals. `scalar_shape`'s shared-shape refit is the unstable component (pure Lloyd-Max reaches a fixed point in one step). Per-leaf families (local_scalar, local_pq) need membership stability or a global grid for rows re-encoded from codes. |
| B fp16 lease | still not needed by the data if grids are anchored; it would only mask a refit bug. |
| C sample + moments | only the canary part survives. |

Guards, updated (scope per gate 0b; one corpus, Cohere v3 768-d, 4-bit):
(1) idempotency is *measured* per coder family (encode∘decode is a fixed
point under the stored quantizer: 0 differing slots in 35.2 M slots, which
are the three 10 M `scalar_shape` trees; `scalar_lloydmax`, `local_scalar`
and `local_pq` were checked on 1 M trees, ≈ 1.14 M slots each). Re-run on
2026-12-17 through the real `local_scalar` build path (fp16 staging →
`flush_leaf`) on three 10 M trees: 0 differing rows, ≈ 11× headroom
(`quantization-base.md` B.1). Test-enforced since the same date for the
scalar, `pq`, `anisotropic_pq` and `local_*` families
(`test_reencode_idempotency.cpp`); `prq` is not idempotent by construction
and must be carried by copy.
(2) lineage + **fitted quantizer state is immutable and owned** — never refit
on reconstructions. Measured on global grids: the anchored 1 M chain has
identical codes at gen 1 (with 44 % of rows re-clustered) and bit-identical
trees from gen 2; one 10 M anchored generation reproduces gen 0's
reconstructions exactly. Per-leaf families need *membership carried* as well
as anchored rulers: anchored alone, `local_scalar` still drifts (L2² 0.00344
→ 0.00492 over two generations) and `local_pq` decays (recall 0.845 → 0.792);
with membership carried, a 10 M `local_scalar` rebuild is byte-identical
(`per-leaf-rulers-cohere10m.md` Q3). Documented exception: a mutation split
refits its halves. The per-row norm is a weak correction (−2 %) and is kept
only for `get()` semantics and RaBitQ-style families; (3) drift canary (see
§3.3: the landed tool is not the recon-vs-original canary).

Recommendation: A with anchored grids. Final call is the user's.

## 5. Provocation

If re-encode error halves each step and search is flat, the limiting factor
for accuracy is not re-encode at all — it is the *initial* quantizer. Every
byte spent on better first-generation codes pays more than any amount of
originals preservation.

## 6. Revision 2026-12-04 (after the quantization-levers measurement pass)

Stance A stands, with four changes the measurements forced
(`quant-frontier.md`, `quant-adaptation.md`, `per-leaf-rulers-cohere10m.md`,
`mixed-regime-results.md`):

1. **The default is per-leaf rulers + exact basis** (`quantization-base.md`
   §C.0). The "per-leaf families need membership stability or a global
   grid" clause resolves to membership stability: with membership carried
   a codes-only rebuild of a ruler tree is bit-exact at 10 M; without it,
   it is not a fixed point.
2. **"Refit at explicit rebalance from originals" is not a routine step.**
   A grid refit plus re-encode is bounded (0 violations of the one-shot
   bound) but costs about one extra quantization step each time. Stored
   rows are never re-encoded for adaptation; new rows take the grid in
   force (≤ 0.45 pp under language drift).
3. **The drift trigger of D.7 is not an engine component for now.** χ² on
   ingest histograms detects any shift, including shifts that cost the
   grid nothing. Nothing drives it without cohorts, and cohorts are not
   the design. The accumulators stay (basis and rulers use them).
4. **Section 5's provocation is contradicted.** The limiting factor is not
   the initial quantizer: better first-generation codes (bits, dimensions,
   level laws) moved tree recall ≤ 0.07 pp or cost bytes; the routing
   basis moved it +3.4 / +1.3 pp because the old basis was a randomized
   sketch. Rulers do move STRICT top-10 (+1.5…+1.9 pp), which is why they
   are in the default.

Landed 2026-12-05 from §3: lineage headers (manifest `[lineage]` —
built-from, parent tree, carried pieces, PCA basis origin, reconstruction
generation, coder tag; `tree-lineage` CLI + fsck line) and the drift
canary (`sextant drift-check` — `quant::drift_score` over the build
`--hist-out` SQHG vs a recent sample, exit 2 on fire). Lineage is a
tree-level manifest section; segments do not exist yet. `drift-check` is
**not** the recon-vs-original canary of §3.3: it detects ingest
distribution shift, and a re-encode error trigger is still unbuilt, so
drift is recorded (lineage) and distribution shift is flagged, but silent
re-encode drift is not ruled out by these two tools. "never refit on
reconstructions" is now engine-enforced (`BuildConfig::
training_input_is_reconstructions`; global families throw at train
unless anchored / fitted from a histogram of originals, local families
throw at flush on an unanchored leaf — mutation split refits remain the
documented exception). Still open: no harness has run
insert/delete/vacuum on a real tree (the
library has the paths, the CLI does not).
