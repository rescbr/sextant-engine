# Segment gate 0c — quantizer families at 10M, anchored fixed points, histogram refit

**Status: measurement COMPLETE (2026-12-02), engine `main` + O_DIRECT access layer (`io-access-layer.md`),
format v2 (no layout change).** Every tree read in this gate (search, `build-tree --input-tree`,
`tree-dump-decoded`) goes through `sextant::io` — no mmap, no page cache for tree bytes.

Raw artifacts: `/mnt/sextant/cohere10m/gate0c/` (not committed). Under `gate0c/results/`:
`bench.tsv` (one line per cold cell, 83 cells: 77 main + G-C, cache-on and one extra local_scalar cell), `bench.sh` (cold bench driver), `dumps.tsv`,
`dump.sh`, `analyze.py` → `results.json` / `summary.tsv`, `logs/` (every raw search, build and dump
log, `/usr/bin/time` output), `codes_*.bin` (per-row raw codes for churn), `q_*.bin` (level tables).
Trees and the first-pass build/dump logs of the interrupted run stay in `gate0c/` itself.
Predecessors: `segment-gate0-generation-decay.md` (gate 0), `segment-gate0b-idempotency-anchored-grid.md`.

## Setup

| | |
|---|---|
| Machine / storage | Ryzen 9 9950X (16C/32T), 59 GiB; ZFS `pastry/largefiles/sextant`, `recordsize=1M`, `primarycache=metadata`, ARC ≤ 2 GiB; properties untouched |
| Corpus | `/mnt/sextant/cohere10m/cohere_10m_norm.fbin` (10M × 768, L2-normalised), queries `cohere_10m_query_norm.fbin` (1000), GT `cohere_10m_gt.gtmm` |
| Build | `build-tree --threads 1`, defaults except `--quantizer <fam>` (leaf-capacity 5000, pca 32, plane b1g) → 2872–2904 leaves, 384 B codes/vector, 4.82–4.83 GB trees (95.9 % leaf extents) |
| **I/O path** | trees are read ONLY via the access layer (`O_DIRECT`, 1 MiB unit, 4 MiB runs, ≤ 16 in flight on 16 threads). Search = batch sweep: plane blocks + unique probed leaves read once per 256-query window, double-buffered prefetch. `--io-stats` prints engine bytes and the ZFS `direct_read_bytes` / `arc_read_bytes` delta |
| **`--input-tree` method** | `build-tree --input-tree T --anchor-quantizers T`: `TreeSource` decodes T on the fly in row-id order (4 reader threads, one direct read per leaf) — no decoded `.fbin` exists any more. Equivalence with the fbin path was shown in the first pass (26–30 differing bytes = manifest uuid/timestamp) |
| Diagnostics | `tree-dump-decoded --no-vectors --ref <originals> --reencode-check --codes-out <f> --codes-raw` → recon L2²/cos, recon digest, re-encode idempotency, per-row raw codes (nibble churn, membership change computed by `analyze.py`, definitions as in gate 0b) |
| Recall | `tree-search --threads 16 --batch-window 256 --plane-pre-prune 0.25 --probe-fraction f --io-stats`, f ∈ {0.05, 0.1, 0.2}; **deterministic** (bit-identical over every run of a tree) |
| Cold QPS | `results/bench.sh`: per cell `zpool sync pastry && sync && echo 3 > drop_caches`, 1 s settle; **round-robin** over all 11 trees (one discarded warm-up per tree per round, then f=0.1, f=0.05, f=0.2), 4 measured runs at f=0.1, 1 at the others. Box quiet (load < 0.3 before start, nothing else running). All runs reported; medians of 4 |
| Sampler | `/proc/spl/kstat/zfs/pastry/iostats` + `/proc/meminfo Cached` around each cell; device sectors = field 3 of `/sys/block/nvme{0,1}n1/stat`, delta over the process |

Trees: `g0_{shape,lm,ls}` (gen 0 from ORIGINALS: `scalar_shape`, `scalar_lloydmax`, `local_scalar`),
`B_{shape,lm,ls}_1` (gen 1 = `build(decode(g0), --anchor-quantizers g0)`), `D_lm_h{32,64,256,4096}` and
`D_shape_h64` (gen 0 from originals, global quantizer fitted from the 10M-row marginal histogram).
Invalid partials `B_lm_2.tree`, `R_ls_1.tree` (+ `R_ls_1.tree.stage`, 10 GB build spill) were deleted;
every other tree in `gate0c/` opens (`--tier-info`). `B_lm_1` and `B_shape_1` were **reused** after the
re-dump on the direct path reproduced their digests (`15ad2da9…` = `g0_lm`, `f4cce6c3…` = `g0_shape`).

## Headline

| family | recon L2² | recall@10 f=0.05 / 0.1 / 0.2 | cold QPS f=0.1 (4 runs) | median | anchored gen 1 | search kernel |
|---|---|---|---|---|---|---|
| `scalar_shape` (default) | 0.00527 | 0.9430 / 0.9810 / 0.9945 | 374.0, 357.6, 355.6, 317.2 | **356.6** | exact fixed point (digest =, 100 % identical codes) | arithmetic MAC (shared-shape) |
| `scalar_lloydmax` | 0.00397 (−25 %) | 0.9436 / 0.9816 / 0.9949 | 70.6, 69.3, 71.5, 70.5 | **70.6** | exact fixed point (digest =, 100 % identical codes) | **per-nibble LUT, 5.0× slower** |
| `local_scalar` | 0.00331 (−37 %) | 0.9435 / 0.9817 / 0.9952 | 328.7, 287.9, 331.4, 330.8 | **329.8** | **not a fixed point**: L2² +49 %, 42 % nibble churn | arithmetic MAC per leaf (see the 2026-12-04 note below) |

Recall differences between the three families are **≤ 0.07 pp at every f** although reconstruction error
differs by 37 %: at this operating point recall is routing-bound, not reconstruction-bound. QPS differences
are real (far outside ±10 %) for lloydmax and are CPU, not I/O — all three read the same bytes.

## Arm A — family baselines from ORIGINALS (gen 0, 10M)

| tree | family | leaves | recon L2² / cos (vs original) | L2² p50 / p99 | recall 0.05 / 0.1 / 0.2 | QPS f=0.1 run1–4 | **median** | QPS f=0.05 (1 run) | QPS f=0.2 (1 run) | engine MB/query f=0.1 | device GB / 1000 q | dev/engine | build CPU s (user+sys) | build RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g0_shape | scalar_shape | 2874 | 0.00527 / 0.99742 | 0.00506 / 0.00879 | 0.9430 / 0.9810 / 0.9945 | 374.0, 357.6, 355.6, 317.2 | 356.6 | 406.8 | 342.5 | 463.1 | 28.43 | 1.48× | 609 (gate-0 log) | — |
| g0_lm | scalar_lloydmax | 2874 | 0.00397 / 0.99802 | 0.00374 / 0.00738 | 0.9436 / 0.9816 / 0.9949 | 70.6, 69.3, 71.5, 70.5 | 70.6 | 126.8 | 37.7 | 463.1 | 28.47 | 1.48× | 749 (contended) | 1.45 GB |
| g0_ls | local_scalar | 2874 | 0.00331 / 0.99835 | 0.00316 / 0.00594 | 0.9435 / 0.9817 / 0.9952 | 328.7, 287.9, 331.4, 330.8 | 329.8 | 378.2 | 240.6 | 464.2 | 28.46 | 1.47× | 700 (contended) | 1.46 GB |

Tree bytes: 4,821,151,744 (shape, lm) / 4,831,768,576 (local_scalar: +10.6 MB per-leaf fp16 rulers).
Re-encode check: **0 differing slots** in 11,723,853 (shape, lm) and 11,723,853 (local_scalar) slots.
Search CPU per 1000 queries at f=0.1 (user s): shape 28–32, local_scalar 43–50, lloydmax 217–221.
Device sectors are 28.39–28.74 GB for **every** tree and **every** f (see "I/O is plane-sweep-bound").

Reading it:

- **`scalar_lloydmax` is 5.0× slower to search** for a +0.06 pp recall. Cause is structural, in
  `src/quant/scalar_lloydmax_quantizer.hpp:128-132`: pure Lloyd-Max levels are not an affine function
  of the code index (`mode_ == 0` → `arithmetic_scan()` false), so the scan uses the per-nibble
  lookup-table kernel instead of the MAC/VNNI kernel that `scalar_shape` (lo + step·shape[k]) and
  `local_scalar` (lo_d + step_d·c) use. 218 s user vs 29 s per 1000 queries, identical
  bytes/query (463.1 MB), identical leaves/query (263.2). This is a kernel-coverage gap, not a property
  of the quantizer; until a fast scan exists for non-affine levels the family is unusable for search.
- **`local_scalar` has the best reconstruction error (−37 % vs shape) and the best recall at f=0.2**
  (0.9952 vs 0.9945), at −8 % QPS (329.8 vs 356.6; overlapping ranges 288–331 vs 317–374) with +50 %
  scan CPU (per-leaf ruler fetch). +0.07 pp is within what I would call noise for recall on 1000 queries
  (7 hits of 10,000), though it is deterministic and same-signed at all three f.

## Arm B — one ANCHORED generation per family (gen 1 = build(decode(gen0), anchored to gen0))

| tree | family | leaves | recon L2² vs original (Δ vs gen0) | cos | digest = gen0 | nibble churn % | rows w/ identical code % | leaf id changed % | membership changed % | nibble churn, kept-leaf rows % | recall 0.05 / 0.1 / 0.2 (Δ vs gen0) | QPS f=0.1 run1–4 | median (Δ) | MB/query | build CPU s (contended) / RSS | dump wall / CPU / RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_shape_1 | scalar_shape | 2891 | 0.00527 (0.00000) | 0.99742 | **yes** | **0.00** | **100.00** | 99.77 | 63.45 | 0.00 | 0.9382 / 0.9785 / 0.9933 (−0.48 / −0.25 / −0.12 pp) | 362.8, 364.4, 394.2, 360.7 | 363.6 (+1.9 %) | 462.4 | 704 / 6.1 GB | 57.9 s / 168 s / 3.4 GB |
| B_lm_1 | scalar_lloydmax | 2904 | 0.00397 (0.00000) | 0.99802 | **yes** | **0.00** | **100.00** | 99.79 | 60.79 | 0.00 | 0.9357 / 0.9771 / 0.9930 (−0.79 / −0.45 / −0.19 pp) | 71.0, 71.0, 70.1, 69.8 | 70.6 (±0) | 464.3 | 657 / 6.2 GB | 58.6 s / 168 s / 3.4 GB |
| B_ls_1 | local_scalar | 2872 | **0.00495 (+0.00164, +49.5 %)** | 0.99753 | **no** | **42.21** | **47.93** | 99.70 | 54.55 | 2.28 | 0.9405 / 0.9777 / 0.9946 (−0.30 / −0.40 / −0.06 pp) | 318.6, 333.5, 310.3, 311.9 | 315.2 (−4.4 %, noise) | 463.2 | 681 / **10.6 GB** | 71.0 s / 118 s / 8.0 GB |

Reading it:

- **Global families: bit-exact fixed points at 10M** (confirms the first pass, now with search
  numbers): 100 % of rows keep their byte-identical code and the reconstruction digest equals gen 0's,
  while 61–63 % of rows change partition cell and 99.8 % change leaf id. Re-clustering is *not* stable
  at 10M (54–63 % membership change vs 44 % at 1M) and it does not matter for the codes.
- **The recall cost of a rebuild from codes is the re-clustering, not the codes**: −0.25 / −0.45 /
  −0.40 pp at f=0.1 for shape / lm / ls although the codes are identical (global) or near-identical
  (ls). Routing (PCA + k-means + plane) is recomputed from the reconstructions and lands on a slightly
  different partition (2891 / 2904 / 2872 leaves vs 2874). The 1M gate-0b saw +0.26 pp for the same
  step: the sign is not stable across scales, the magnitude (±0.3 pp) is. If a rebuild from codes must
  not move recall, the **routing** has to be carried over too (segments own their rows), not just the grid.
- **`local_scalar` does drift under anchoring, more than at 1M**: one anchored generation costs
  +49.5 % reconstruction error (1M: +32 % then +8 %), 42 % nibble churn, 52 % of rows change code.
  The build matched 2871/2872 leaves to a previous leaf and reused its ruler, but 54.5 % of rows end up
  in a leaf whose (anchored) ruler is not the one they were encoded with (1M: 23.6 %). Kept-leaf rows
  churn only 2.3 % of nibbles — the drift is membership movement between rulers. Recall −0.40 pp at
  f=0.1, the same size as the global families' re-clustering cost, so the drift is not yet visible in
  recall after one generation (1M needed three). Memory: the anchored local build holds 10.6 GB RSS
  (it decodes the previous tree to fit/match leaf rulers) vs 6.1 GB for global anchored builds.
- QPS of anchored vs gen 0: shape +1.9 %, lm 0 %, ls −4.4 % — all inside noise. No I/O cost to anchoring.
- The `--input-tree` build on the direct path: single-job timing was taken by P2 (`p2_tools.sh`); the
  build CPU times here (657–704 s) are from the first pass, which ran 5–9 jobs concurrently (±10 %).

## Arm D — histogram fit of the global quantizer (from ORIGINALS, 10M-row marginals)

`--fit-from-histogram <SQHG>`: Lloyd-Max on the piecewise-uniform marginal density (bins straddling a
boundary split proportionally; same restarts/seeds as the sample fit); `scalar_shape` additionally runs
the unchanged shared-shape LS factorisation on the fitted atoms, so both global families are expressible
on marginals (`scalar_uniform` not wired; local families have no global state and fail loudly).

| tree | family | fit source | recon L2² | cos | recall 0.05 / 0.1 / 0.2 | QPS f=0.1 run1–4 | median | vs sample-fit median |
|---|---|---|---|---|---|---|---|---|
| g0_lm | lloydmax | 20k sample | 0.00397 | 0.99802 | 0.9436 / 0.9816 / 0.9949 | 70.6, 69.3, 71.5, 70.5 | 70.6 | — |
| D_lm_h32 | lloydmax | 10M hist, 32 bins | 0.00395 | 0.99803 | 0.9436 / 0.9817 / 0.9951 | 71.7, 71.3, 70.5, 71.6 | 71.5 | +1 % (noise) |
| D_lm_h64 | lloydmax | 10M hist, 64 bins | 0.00392 | 0.99804 | 0.9435 / 0.9815 / 0.9950 | 71.1, 71.5, 71.6, 71.3 | 71.4 | +1 % (noise) |
| D_lm_h256 | lloydmax | 10M hist, 256 bins | 0.00392 | 0.99805 | 0.9437 / 0.9817 / 0.9950 | 71.3, 71.5, 71.3, 71.7 | 71.4 | +1 % (noise) |
| D_lm_h4096 | lloydmax | 10M hist, 4096 bins | 0.00392 | 0.99805 | 0.9435 / 0.9816 / 0.9948 | 66.1, 71.2, 70.4, 71.3 | 70.8 | ±0 |
| g0_shape | shape | 20k sample | 0.00527 | 0.99742 | 0.9430 / 0.9810 / 0.9945 | 374.0, 357.6, 355.6, 317.2 | 356.6 | — |
| D_shape_h64 | shape | 10M hist, 64 bins | 0.00523 (−0.8 %) | 0.99744 | 0.9428 / 0.9806 / 0.9940 | 399.2, 396.2, 366.2, 348.2 | 381.2 | +6.9 % (noise) |

Parameter side (first pass, unchanged): the fit from the 10M histogram is a population-better table
(lower per-dim MSE than the sample fit on 718/768 dims, ×0.989 median), converged from 64 bins on
(32 bins cost up to +10 % MSE on one heavy-tailed dim); it is **not bit-identical** to the sample fit
(15–19 % of nibbles differ: restart inits differ) and its recon L2² gain is ~1 % (0.00397 → 0.00392,
0.00527 → 0.00523). `D_shape_h64` was cheap because the tree already existed (`--fit-from-histogram`
is a build flag; the only new work was its dump).

Reading it: **a histogram refit from originals is as good as the sample fit and needs no vectors** —
64–256 bins suffice, 4096 adds nothing. The recall/QPS differences (≤ 0.03 pp, ≤ 7 % QPS) are noise.
But it is a *refit*, not an anchor: codes change for 100 % of rows, so it is a re-encode event.

## G-C — read amplification on the direct path (gen0 `scalar_shape`, f=0.1, cold, 1000 queries)

| quantity | value | ratio |
|---|---|---|
| engine bytes read (`io-stats read_bytes`, incl. plane sweep + open) | 19.27 GB | — |
| ZFS `direct_read_bytes` delta | 24.59 GB | 1.28× engine |
| ZFS `arc_read_bytes` delta | 0.80 GB | 0.04× engine (constant for every tree and f, see caveats) |
| **device sectors read** (nvme0n1 + nvme1n1, field 3) | **28.43 GB** (55.52 M sectors; nvme0 14.80 GB, nvme1 13.64 GB) | **1.48× engine**, 1.16× ZFS-direct |
| same, all 46 measured f=0.1 cells | 28.39–28.62 GB | 1.47–1.48× |
| unique leaf bytes/query × 1000 | 18.49 GB | engine reads each leaf ~4.0× (one pass per 256-query window) |
| tree bytes | 4.82 GB | device = **5.9× tree** |

Comparison with the gate-0 "~6× mmap amplification": the device still reads ~6× the tree size, so that
figure was never mmap fault overhead — it is 4× engine re-reads (the batch sweep touches essentially
every leaf once per window: 1000 queries × 263 leaves over 2874 leaves, 4 windows) times ~1.5× on the
device. Against bytes actually requested the direct path's amplification is **1.48×**; the mmap path's
was ~1.6× (29.5 GB device / 18.5 GB unique bytes). The sector counter also read 55–56 M on 2026-12-02
for the mmap trees (noted in gate 0b), so device bytes are unchanged by the I/O path; what changed is
that they are now counted, bounded and cache-free. The 1.28× engine→ZFS and 1.16× ZFS→device residuals
were not decomposed (record rounding of leaf runs that are not 1 MiB aligned, ZFS metadata, both-sides
mirror accounting are the candidates). Per-f device bytes: f=0.05 28.46 GB, f=0.1 28.43 GB, f=0.2 28.47 GB.

## E (informational) — LeafExtentCache ON, `g0_shape`, f=0.1, cold start, 1 run

**Label: warm-cache, LeafExtentCache = 2048 MiB (`--cache-mb 2048`), single pass of 1000 queries.**
QPS **334.9** (warm-up 335.6) vs 356.6 median (317–374) without cache; engine bytes 13.26 GB vs 19.27 GB
(−31 %), ZFS direct 22.23 GB vs 24.59 GB, device 26.06 GB vs 28.43 GB (−8 %), amplification 1.96×.
With 1000 queries each leaf is touched ~4× and ~2.7 GB of leaves are re-read from the 2 GiB cache;
QPS is unchanged (CPU-bound sweep), device bytes barely move (the plane sweep still reads the tree once
per window). Not a cold number, not a recommendation.

## Comparison with the 1M gate-0b numbers

| | 1M (gate 0b) | 10M (this gate) |
|---|---|---|
| shape / lm / ls recon L2², gen 0 | 0.00528 / 0.00396 / 0.00344 | 0.00527 / 0.00397 / 0.00331 (same families, same ordering) |
| anchored shape / lm, gen 1 | L2² unchanged, 0 % churn, 100 % identical codes | same, digest-identical reconstructions |
| membership change, anchored rebuild | 44 % (shape) | 63.5 % shape / 60.8 % lm / 54.5 % ls |
| recall, anchored gen 1 vs gen 0 (f=0.1) | +0.26 pp (shape), +0.34 pp (lm) | **−0.25 pp** (shape), −0.45 pp (lm), −0.40 pp (ls) |
| anchored `local_scalar`, first anchored step | 0.00344 → 0.00454 (+32 %), churn 16.8 %, membership 23.6 % | 0.00331 → 0.00495 (**+49.5 %**), churn 42.2 %, membership 54.5 % |
| recall level at f=0.1 | ≈ 0.90 (28 of 285 leaves) | ≈ 0.98 (263 of 2874 leaves) |
| lm refit (no anchor), one generation | fixed point after one step | L2² 0.00397 → 0.00576 (+45 %) at gen 1; gen 2 not measured |

Re-clustering is less stable at 10M (membership change 54–63 % vs 44 %), which is why the local
family drifts faster and why the anchored-rebuild recall delta flipped sign (the codes are exact; the
partition is not). The qualitative conclusions of gate 0b hold at 10M.

## Caveats (all of them)

- **Recall differences ≤ 0.1 pp between families** (1000 queries × 10 = 10,000 hits; 0.07 pp = 7 hits)
  are deterministic but should not drive a decision; the 25–37 % reconstruction-error differences do
  not translate into recall at this operating point.
- **QPS noise is ±10 %**: `D_shape_h64` vs `g0_shape` (+7 %) and anchored vs gen 0 (−4…+2 %) are inside
  it. The lloydmax 5.0× and the local_scalar +50 % scan CPU are far outside it.
- **I/O is plane-sweep-bound at 1000 queries**: engine bytes are 19.27 GB for f = 0.05, 0.1 and 0.2
  alike (bytes/query 232 / 463 / 925 MB differ, but the plane sweep reads every leaf's blocks once per
  256-query window regardless of f), and the device reads 28.4 GB in every cell. All QPS differences
  here are CPU; this harness cannot rank families on bytes-touched. A smaller query batch (one window)
  or a larger corpus would change that.
- **G-B residual**: `Cached` delta median 2–6 MB, but 3 of 68 measured cells show 2.95–3.19 GB and
  `arc_read_bytes` is a constant 0.80 GB per search for every tree and f (not data-sized, not
  scaling with f; origin not identified — candidates: ZFS metadata for the 4.8 GB file, the 1 MiB
  header-page pass at open). "arc ≈ 0" holds for the payload (24.6 GB went direct); it does not hold
  strictly. The `/proc/meminfo Cached` counter is system-wide and the three outliers coincide with
  nothing in the logs.
- `Cached` and iostats are pool/system-wide: any other activity would be counted. The box was quiet
  (load 0.2–0.3 at start, nothing else running, checked by `pgrep`).
- QPS at f=0.05 / 0.2 are single runs; only f=0.1 has 4.
- Device sectors are whole-disk counters on a two-disk pool: the per-disk split (14.8 / 13.6 GB) shows
  ZFS spreads reads over the mirror, so the sum counts what the devices did, not logical bytes.
- **Build timings are from the interrupted first pass** (5–9 concurrent jobs and/or the ASAN suite):
  CPU ±10 %, wall void. `g0_shape`'s build CPU (609 s) is from the gate-0 log. Build RSS for the
  `--input-tree` path is 6.1 GB (global) / 10.6 GB (local, anchored) vs 1.4 GB for the fbin path.
- Dump wall times (57.9 s global, 71.0 s local_scalar, 160–168 s / 118 s CPU, RSS 3.4 / 8.0 GB) are
  single runs on a quiet box via the direct path; target was ≤ 60 s for the global families.
- The first-pass dumps of `g0_shape`, `g0_lm`, `D_lm_h32`, `D_lm_h64` (mmap-era binary) are reused for
  the reconstruction statistics only; the decode is the same code path and those statistics do not
  depend on how the bytes were read. Their digests were not re-taken on the direct path.
- `local_scalar` closure replicas (1.47–1.50 M rows in >1 leaf) carry different codes in each leaf
  by design (first-writer-wins in the dump); churn for this family is therefore a lower bound on
  per-slot churn.
- Out of scope (dropped per plan): Arm C extra generations, Arm E lm gens 2–3, `local_pq`, refit
  generations of shape/ls for a QPS comparison, per-leaf histograms, concurrency (G-D was measured by
  P2's `p2_concurrency.sh`, not here).
- One corpus (Cohere v3, 768-d, normalised). The anchored-local drift is a membership-stability
  property and should be re-checked on a corpus with different cluster structure.

## RECOMMENDATION

### 1. Default family for the segmented (codes-only) storage

Ranked by stability × accuracy × speed, with the numbers:

1. **`scalar_shape` — keep as the default.** Stability: exact fixed point under anchoring (0.00 %
   churn, digest-identical rebuild, 63 % membership change irrelevant). Speed: 356.6 QPS (fastest
   family that has a stable kernel; `D_shape_h64` 381 and `B_shape_1` 364 are the same within noise).
   Accuracy: recall 0.9430 / 0.9810 / 0.9945, recon 0.00527 — the *worst* reconstruction of the three
   by 25–37 %, and it does not matter for recall. Its one defect (unbounded drift when *refit* on
   reconstructions, gate 0b) is removed by the rebalance rule below, and its fit is expressible on
   marginals (`D_shape_h64`: 0.00523, recall within 0.04 pp).
2. **`local_scalar` — support, as the accuracy option, with membership carried over.** Accuracy: best
   recon (0.00331) and best recall at f=0.2 (0.9952 vs 0.9945). Speed: 329.8 QPS (−8 %, +50 % scan
   CPU), +0.2 % tree bytes, +4.5 GB build RSS. Stability: **not** a fixed point when the tree is
   re-clustered from codes (+49.5 % recon error, 42 % churn, 54.5 % membership change in one anchored
   generation). It is only safe in a segmented design where segments keep their rows and their ruler
   (splits copy the parent ruler); never through a full rebuild.
3. **`scalar_lloydmax` — keep as a fitting tool, not as a storage family, until it has a fast scan.**
   Stability and accuracy are as good as shape (exact fixed point, 0.00397, +0.06 pp recall) but it
   searches at 70.6 QPS (5.0× slower) because non-affine levels take the LUT kernel
   (`scalar_lloydmax_quantizer.hpp:128`). Its value today is as the engine of the histogram fit.
4. `scalar_uniform`: not wired for the histogram fit; not measured. `pq` / `prq` / `anisotropic_pq` /
   `local_pq`: not measured here; `local_pq` decayed under both refit and anchoring at 1M (gate 0b).

### 2. Rebalance rule (anchor vs histogram refit vs both)

- **Anchor, always, on every re-encode from codes** (split, merge, compaction, re-routing, restore):
  `--anchor-quantizers` semantics. Evidence: both global families are bit-exact fixed points at 10M
  with 0 % churn against 61–63 % membership change, at no QPS cost; refit costs +45 % recon error in
  one generation (lm) and does not converge (shape, gate 0b).
- **Histogram refit from ORIGINALS only, at explicit rebalance events, when originals are still
  available** — and 64–256 bins are enough (recon −1 %, recall/QPS within noise of the sample fit;
  4096 bins add nothing). It is a *new grid* (100 % of codes change), so it is a re-encode of every
  segment, not an anchor. If the segmented store no longer has originals, the histogram is the only
  refit source that does not touch codes — **but refitting a grid from a histogram *of reconstructions*
  is exactly the gate-0 failure and must not be done**; the histogram must be accumulated from
  originals at ingest and kept as segment metadata.
- **Both**: refit (from an originals histogram) at the rare event, then anchor to the new table for
  all subsequent re-encodes. Carry the **routing** over as well: an anchored rebuild that re-clusters
  costs −0.25…−0.45 pp recall at 10M although every code is identical.
- For `local_scalar` the rule is "anchor the ruler **and** the membership"; with membership carried
  over, kept-leaf rows churn 2.3 % of nibbles and the residual is the 54 % of rows that moved.

### 3. What remains unmeasured

- A fast scan kernel for non-affine level tables (would make `scalar_lloydmax` a real candidate at
  its −25 % recon error); an AVX-512 LUT scan was not attempted.
- Whether the 25–37 % reconstruction advantage of lm/ls shows up as recall at a harder operating
  point (lower f, larger k, rerank-on-reconstruction, or a corpus with less common direction) — at
  f ≥ 0.05 on Cohere-10M it does not.
- `local_scalar` anchored beyond one generation at 10M (does the +49 % step keep growing, as the 1M
  chain suggests: +32 % then +8 %), and anchored-local with membership carried over.
- `scalar_lloydmax` refit gen 2 at 10M (the 1M fixed-point-after-one-step claim is unverified at 10M).
- I/O economics per family with a query batch that does not sweep the whole tree (one window, or
  > 10⁴ queries): all cells here read 19.3 GB engine / 28.4 GB device regardless of family and f.
- The origin of the constant 0.80 GB `arc_read_bytes` per search and of the three `Cached` outliers
  (G-B residual), and the decomposition of the 1.28× engine→ZFS and 1.16× ZFS→device residuals.
- Per-leaf histograms for `local_scalar`; the histogram fit for `scalar_uniform`.
- Concurrency (G-D) was not part of this run; see `io-access-layer-bench.md` / P2 logs.

## Raw commands (appendix)

```sh
cd /home/rescbr/Projects/sextant-workspace/sextant-engine && ninja -C build-x86   # up to date, no source change
G=/mnt/sextant/cohere10m/gate0c; R=$G/results; B=build-x86/tools/sextant
O=/mnt/sextant/cohere10m/cohere_10m_norm.fbin; Q=/mnt/sextant/cohere10m/cohere_10m_query_norm.fbin

# validity: every tree opens; invalid partials removed
for t in g0_lm g0_ls B_shape_1 B_lm_1 B_ls_1 D_lm_h32 D_lm_h64 D_lm_h256 D_lm_h4096 D_shape_h64 B_lm_2 R_ls_1; do
  $B tree-dump-decoded --index $G/$t.tree --output /tmp/x.fbin --tier-info --log-level error; done   # R_ls_1: bad magic
rm $G/B_lm_2.tree $G/R_ls_1.tree $G/R_ls_1.tree.stage

# diagnostics dumps on the direct path (no fbin written), serial, quiet box
$R/dump.sh g0_ls codes; $R/dump.sh B_ls_1 codes; $R/dump.sh B_lm_1 codes; $R/dump.sh B_shape_1 codes
$R/dump.sh D_lm_h256; $R/dump.sh D_lm_h4096; $R/dump.sh D_shape_h64
#   = sextant tree-dump-decoded --index $G/<t>.tree --output $R/unused.fbin --no-vectors --ref $O \
#        --reencode-check [--codes-out $R/codes_<t>.bin --codes-raw] --threads 8 --io-stats --quantizer-dump $R/q_<t>.bin
#   (--quantizer-dump is rejected for local families: dump.sh drops it for g0_ls / B_ls_1)

# cold bench: 11 trees, round-robin, 1 discarded warm-up per tree per round, 4 × f=0.1, 1 × f=0.05, 1 × f=0.2
S="4@0.1,1@0.05,1@0.2"
$R/bench.sh "g0_shape:$S|g0_lm:$S|g0_ls:$S|B_shape_1:$S|B_lm_1:$S|B_ls_1:$S|D_lm_h32:$S|D_lm_h64:$S|D_lm_h256:$S|D_lm_h4096:$S|D_shape_h64:$S"
#   cell = sudo sh -c 'zpool sync pastry && sync && echo 3 > /proc/sys/vm/drop_caches'; sleep 1; snap; sectors; \
#         sextant tree-search --index $G/<t>.tree --query $Q --ground-truth cohere_10m_gt.gtmm --threads 16 \
#             --batch-window 256 --plane-pre-prune 0.25 --probe-fraction <f> --io-stats --output /dev/null; snap
$R/bench.sh "g0_shape:1@0.1"                                             # G-C cell (5th f=0.1 cell of g0_shape)
EXTRA="--cache-mb 2048 (WARM-CACHE labelled)" $R/bench.sh "g0_shape:1@0.1"   # E, informational
$R/bench.sh "g0_ls:1@0.1"                                                # extra local_scalar cell

# analysis
python3 $R/analyze.py          # -> results.json, summary.tsv (churn / membership from codes_*.bin; medians; medians of f=0.1)
# suites: not re-run in this pass — no engine source was touched. Last recorded run (both suites) 2026-12-02 19:08,
#   10 min before the first cell here, 28/28 OK release and 28/28 OK ASAN; no source file is newer than the binary.
```

## Note 2026-12-04 — the "+50 % scan CPU" of `local_scalar` was the rerank

Re-measured after a fused, allocation-free rerank for `LocalScalarCoder`
(`src/tree/coders/local_scalar_bind.*`: per-leaf tables folded in
`bind_leaf`, rerank through the shared `scalar_arith_dist1`). The 43–50 user
s in this document were ~9.4 s of rerank by decode into a heap vector per
call, ~3.9 s in `malloc` and ~1.6 s of ruler preparation; the scan kernel is
the same batched 4-query kernel in both families. After the change (warm, 16
threads, 1000 queries): 28.8 user s vs 28.0 for `scalar_shape` at f = 0.1
(43.4 before), 21.1 vs 20.4 at f = 0.05 (33.0 before); recall identical to
four decimals (0.9435 / 0.9817). The QPS and CPU figures above stand as the
pre-fix measurement; cold QPS was not re-run. The "not a fixed point"
finding is unaffected.
