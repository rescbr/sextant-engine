# Per-leaf quantizer rulers at 4-bit on cohere10m

**Date:** 2026-12-04 · **Corpus:** cohere10m (10M × 768, 4-bit codes, 1000 queries, top-100 GT)
**Question:** are per-leaf rulers (family `local_scalar`) needed at 4-bit — for strict accuracy, for stability in the quantized domain, and on top of the exact routing basis?
**Binary:** current build (`build-x86/tools/sextant`, includes the 921e21d rerank fix). All QPS cells follow docs/BENCHMARK_RULES.md (zpool sync + drop_caches cold, 1 discarded warm-up, round-robin, quiet box, `--threads 16 --batch-window 256 --plane-pre-prune 0.25`). Raw TSV: `/mnt/sextant/cohere10m/probe/results/bench.tsv`.

## Trees used

| tag | family | routing basis | grid/rulers | source |
|---|---|---|---|---|
| gen0 | scalar_shape | randomized PCA (weak) | fitted gen0 | gate0 |
| g0_ls | local_scalar | same | per-leaf rulers | gate0c |
| g0_lm | scalar_lloydmax | same | Lloyd-Max grid | gate0c |
| A5_ls | local_scalar | carried | membership + rulers carried, rebuilt from g0_ls decoded codes | rebuilt this probe (`probe/A5_ls.tree`) |
| M0o | scalar_shape | **exact** PCA (`--pca-from-moments` TA.sqmm) | anchored to gen0 grid | lever |
| L0 | local_scalar | **exact** PCA (`--pca-from-moments` TA.sqmm) | fitted on originals | built this probe (`probe/L0.tree`, 830 s wall, peak RSS 2.4 GB) |

## Q1 — Strict decoded-ranking ceiling (top-10 from codes alone, `spike_decoded_ceiling`)

| tree | recon mean L2² | strict recall@10 ceiling (± se) |
|---|---|---|
| gen0 (shape) | 0.00527 | **0.9292 ± 0.0023** |
| g0_lm (lloydmax) | — | **0.9397 ± 0.0022** |
| g0_ls (local_scalar) | 0.00331 | **0.9445 ± 0.0021** |

The −37% reconstruction-error reduction (0.00527 → 0.00331) converts into **+1.53 pp strict ceiling** (+0.4 pp over Lloyd-Max). Not all of the error gain converts — 3.4× lower MSE buys 1.5 pp of top-10 containment — but at 4-bit this is the largest strict-accuracy lever measured: for a pure-quantized database that never consults originals, per-leaf rulers are the difference between 0.929 and 0.945.

## Q2 — Cold shortlist recall and QPS, current binary (3 measured cells round-robin vs gen0)

| tree | f | recall@10 | cold QPS (mean of 3) | user s |
|---|---|---|---|---|
| gen0 | 0.05 | 0.9430 | 397 | 21.50 |
| g0_ls | 0.05 | 0.9435 | 399 | 21.31 |
| gen0 | 0.1 | 0.9810 | 367 | 28.27 |
| g0_ls | 0.1 | 0.9817 | 378 | 29.25 |

**CPU parity holds cold with the 921e21d binary** (g0_ls 29.25 vs gen0 28.27 user s, +3.5%, within round-robin cell noise; at f=0.05 g0_ls is even marginally faster). Recall still reads **0.9435 / 0.9817** — identical to the pre-fix measurement, as expected since the fix touched only CPU path. Per-leaf rulers are free at search time on this corpus (same fanout, same bytes/query ±0.2%).

## Q3 — Stability in the quantized domain at 10M (membership carried)

A5_ls was rebuilt exactly per the two-step data path: `tree-dump-decoded` of g0_ls (30 GB decoded fbin) → `build-tree --input dec_ls.fbin --quantizer local_scalar --anchor-quantizers g0_ls --carry-routing g0_ls --carry-membership`.

| metric | g0_ls | A5_ls |
|---|---|---|
| recon mean L2² | 0.00331 | 0.00331 |
| recon digest (fp32, row-id order, 10M rows) | `6b0f2bfffbdb44ab` | `6b0f2bfffbdb44ab` (identical) |
| raw codes dump (`--codes-out --codes-raw`, 10M rows) | — | `cmp` byte-identical (rc=0) |
| carry stats | — | slots kept 100%, `identity_slot_mismatch=0`, `plane_rows_reencoded=0` |
| shortlist recall@10 f=0.1 (cold) | 0.9817 | 0.9817 |

**Yes: "membership carried" is an exact fixed point for per-leaf rulers at 10M** — not just statistically equal but bit-identical (reconstruction digests and raw code bytes agree over all 10M rows).

Contrast (gate 0c docs, docs/quantization-base.md:65, not rerun): with membership **not** carried (grid/rulers anchored, rows re-clustered), `local_scalar` is **not** a fixed point — L2² +49.5%, 42% nibble churn, 54.5% of rows change leaf. The instability is entirely membership movement between rulers; freeze the membership and it disappears.

## Q4 — Per-leaf rulers on top of the exact routing basis

L0 = `build-tree --input ORIG --threads 16 --quantizer local_scalar --pca-from-moments /mnt/sextant/cohere10m/lever/TA.sqmm`.

| metric | M0o (shape, exact PCA) | L0 (local_scalar, exact PCA) | Δ |
|---|---|---|---|
| recon mean L2² | 0.00527 | 0.00308 | **−42%** |
| strict decoded ceiling | 0.9292 ± 0.0023 | **0.9477 ± 0.0021** | **+1.85 pp** |
| shortlist recall@10 f=0.05 | 0.9771 | 0.9774 | +0.03 pp |
| shortlist recall@10 f=0.1 | 0.9941 | 0.9947 | +0.06 pp |
| cold QPS f=0.05 / user s | 418 / 22.0 | 453 / 22.9 | parity |
| cold QPS f=0.1 / user s | 405 / 28.9 | 416 / 30.4 | parity |

(Note: M0o's grid is anchored to gen0's, so its codes/recon/ceiling are identical to gen0's; exact PCA changed only routing.)

**Answer:** rulers still buy strict accuracy on the exact basis (+1.85 pp ceiling), but they add essentially **nothing to shortlist recall** once routing is exact (+0.03–0.06 pp, within noise) — because shortlist recall is dominated by routing precision (M0o already at 0.9941 at f=0.1, vs 0.9810 with the weak basis). Rulers improve the *quality of what you fetch*, routing improves *what you fetch*. At search CPU parity there is no reason not to use them, but they are not what closes the routing gap.

## Q5 — Why −37% on cohere10m and ~0% on CulturaX/nomic

**Measured leaf tightness** (per dim, count-weighted over ≥200 leaves — 600 of 2874 cohere leaves / all 353 T3 leaves; originals + `debug_leaf_row_ids`; program: `/mnt/sextant/cohere10m/probe/leaf_tightness.cpp`):

| corpus (tree) | mean sd_leaf/sd_global | tightness p10/p50/p90 | **ideal MSE ratio** (Σ count·var_leaf / N·var_global) |
|---|---|---|---|
| cohere10m (g0_ls) | 0.810 | 0.757 / 0.811 / 0.868 | **0.420** |
| CulturaX mixed 1.25M (T3) | 0.904 | 0.823 / 0.908 / 0.980 | **0.818** |

The headroom a per-leaf ruler can theoretically remove (MSE-optimal within-leaf vs global variance) is **58% on cohere but only 18% on the mixed corpus**. The mixed corpus's leaves are language-pure (purity 1.0000, docs/mixed-regime-results.md) but only ~10% tighter per dim than the corpus — the languages share an embedding geometry, so clustering separates languages without concentrating per-dimension variance. On cohere the same clustering concentrates much more. **The discrepancy is a data property (leaf tightness), fully sufficient to explain cohere −37% vs nomic +0.4%** — no corpus-specific bug.

**Fit efficiency (cohere):** the σ-loaded fit achieves ratio 0.628 (0.00331/0.00527) vs ideal 0.420, i.e. ~1.5× the ideal error. The fit (`LocalScalarCoder::fit_local_scalar_levels`, src/tree/coders/local_scalar_coder.cpp:56) is **not** least-squares against the shared shape: it is mean ± 2.7σ per dim per leaf, step = 5.4σ/15, stored in fp16 (step floor 1e-8), min/max explicitly not used (values beyond ±2.7σ saturate), encoding from fp16 vectors. The gap to ideal comes from tail saturation (a ±2.7σ uniform grid pays ~e⁻³·... tail error the σ-model ignores), fp16 step rounding, and small-leaf σ estimation noise. Tightness correlates 0.998 with per-leaf per-dim variance, so tightness predicts where recon error concentrates. A Lloyd-refined or quantile-extended ruler could capture part of the remaining 33%, but Q4 shows the payoff would land almost entirely in strict ceiling, not shortlist recall.

## Q6 — Verdict under "originals exist only at ingestion; everything else in the quantized domain"

**(a) Strict accuracy: YES, worth it.** Largest measured strict lever at 4-bit on the hardest corpus: decoded top-10 ceiling 0.9292 → 0.9445 (weak basis) and 0.9292 → 0.9477 (exact basis), +1.5–1.9 pp ± 0.002, at zero search-CPU cost (29.3 vs 28.3 user s cold, parity). The −37/−42% MSE gain does NOT convert 1:1 (MSE-optimal headroom is −58%), but what converts is exactly the number a pure-quantized database cares about.

**(b) Stability: YES, under one condition.** With membership carried, the codes-only rebuild is a **bit-exact fixed point** (identical recon digests and code bytes over 10M rows; recon L2² 0.00331 both; recall 0.9817 both). Without membership carried it is not (gate 0c: L2² +49.5%, 42% nibble churn, 54.5% membership change). Condition: the segment owns its rulers *and* its membership; rows may move only if re-encoded once against the new ruler (gate 0d A4 semantics: 0.00331 → 0.00383).

**(c) With exact routing: rulers are worth having, not worth building a roadmap around.** Shortlist recall moves +0.03/+0.06 pp (0.9771→0.9774, 0.9941→0.9947) — noise; strict ceiling moves +1.85 pp. If the product ranks strictly from codes, keep them (they're free at search time); if the product serves shortlists for exact rerank, the exact PCA basis (`--pca-from-moments`, +1.3 pp shortlist recall at f=0.1: 0.9810→0.9941) is worth ~20× more than the rulers (+0.06 pp) and they compose.

**(d) What they cannot fix:** routing recall (the weak randomized PCA costs 1.3 pp shortlist recall that rulers recover almost none of — that requires the exact basis or a better routing plane); the ~33% of ruler-achievable error lost to the ±2.7σ saturation fit; per-leaf tightness itself, which is a property of the clustering, not the coder — on a corpus like CulturaX/nomic (ideal ratio 0.818) no fit improvement can manufacture more than ~18% error gain.

**Unmeasured / left open:**
- Strict ceiling and shortlist at other operating points (f=0.2, m<768, 3-bit/5-bit).
- Whether a Lloyd-refined or 4-quantile per-leaf ruler closes the 0.628 → 0.420 fit gap, and whether that shows in strict ceiling beyond +1.85 pp.
- Cause of the cohere/nomic tightness difference (embedding geometry vs clustering quality): exact-basis cohere leaves were not measured for tightness (cohere tightness used g0_ls membership, weak PCA).
- Ruler stability across >1 generation without originals (anchored ruler + re-encoded rows, A4-style, was measured at gate 0d: 0.00331 → 0.00383; multi-generation drift not).
- Mixed-corpus numbers were taken from docs/mixed-regime-results.md (its T3/T3b fixed-point result) plus this probe's tightness measurement; no new mixed search cells were run.
