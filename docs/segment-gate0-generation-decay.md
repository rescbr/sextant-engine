# Segment gate 0 — generation decay when rebuilding from decoded vectors

**Status: measurement (2026-12-02), engine `main` @ 07fed76, format v2.**
Raw logs/artifacts: `/mnt/sextant/cohere10m/gate0/` (not committed).

## Question

The planned storage layer makes the engine the owner of the vectors: leaf
splits, rebalances and quantizer upgrades must **re-encode rows from the
decoded (lossy) codes**, not from the originals. If every rebuild starts
from the previous generation's reconstructions, does the error compound
without bound, settle, or fall off a cliff? We measure it directly:

```
GEN0 = build(original base)
GEN{k+1} = build(decode(GEN{k}))      k = 0..2
```

`decode` is the production path (`LeafCoder::decode_one`, the same call
`IVFTreeIndex::fetch_vector` uses), dumped row-id-indexed to an fp32 fbin by
the new `tree-dump-decoded` CLI command.

## Setup

| | |
|---|---|
| Machine | Ryzen 9 9950X (16C/32T), 59 GiB RAM, desktop session running (Firefox etc.) |
| Storage | ZFS pool `pastry`, dataset `largefiles/sextant`: `recordsize=1M`, `compression=off`, `atime=off`, `primarycache=metadata`, ARC max 2 GiB (metadata-only, intended); 2 × NVMe (nvme0n1p3 + nvme1n1p3) |
| Data | `/mnt/sextant/cohere10m/cohere_10m_norm.fbin` — 10,000,000 × 768 fp32, L2-normalized (header and size verified) |
| Queries | `cohere_10m_query_norm.fbin` — 1,000 × 768 |
| Ground truth | `cohere_10m_gt.gtmm` — GTMM magic 0x4D4D5447, 1,000 queries, k=100, metric byte 0 (l2sq), ids = base row ids |
| Build | `build-tree --threads 1`, all defaults (quantizer `scalar_shape`, l2sq, leaf-capacity 5000, pca-dims 32, 10 Lloyd passes, routing plane **b1g**, `--plane-layout blob`) |
| Search (canonical) | `tree-search --threads 16 --batch-window 256 --probe-fraction f --plane-pre-prune 0.25`, topk 10, recall@10 vs the ORIGINAL GT |
| Cold protocol | `zpool sync pastry && echo 3 > /proc/sys/vm/drop_caches`, 5 s settle, one process per cell; first search per tree discarded (see "Post-build transient") |
| Binary | `build-x86/tools/sextant` copied to `gate0/sextant.bin` (x86-64-v3, `-march=native`) |

## Tool: `tree-dump-decoded`

`sextant tree-dump-decoded --index <tree> --output <out.fbin> [--ref <orig.fbin>] [--threads N]`

- Walks every leaf (`debug_leaf_info` / `debug_leaf_row_ids`), decodes every
  slot through `IVFTreeIndex::debug_decode_leaf_slot` (new, 10 lines — it
  resolves the leaf page to a pointer and calls the existing
  `fetch_vector` → `coder_->decode_one`), and writes row `r` of the output as
  the reconstruction of base row `r`. Closure-replicated slots decode the
  same row; the first copy wins, later copies are counted as duplicates.
  Coverage of `0..n-1` is asserted (a missing row is an error, exit 1).
- `--ref` streams reference and output sequentially and prints mean/max L2²,
  p50/p99 L2², mean cosine and mean reconstruction norm. The reference can be
  any same-shaped fbin — against the ORIGINAL base it yields the compounding
  number. `--score-only` re-scores an existing dump against another fbin
  (e.g. the generation's own input) without decoding.
- Validated against numpy on a 100k-row CulturaX tree: identical statistics
  (mean L2² 0.00753, cosine 0.99624). Release suite 24/24 OK before and after
  the change; ASAN/UBSAN suite (`MALLOC_PERTURB_=213`) 24/24 OK with the change.

## Results

### Build (1 thread, cold-streaming input)

| gen | input | leaves | wall | engine cpu | src_wait | peak RSS | tree bytes |
|---|---|---|---|---|---|---|---|
| 0 | original | 2874 | 10:51 | 609 s | 3 s | 1.34 GiB | 4,821,151,744 |
| 1 | dec(GEN0) | 2891 | 11:21 | 617 s | 3 s | 1.35 GiB | 4,814,606,336 |
| 2 | dec(GEN1) | 2895 | **25:00** | 691 s | **845 s** | 1.34 GiB | 4,832,784,384 |
| 3 | dec(GEN2) | 2903 | **48:44** | 810 s | **2207 s** | 1.35 GiB | 4,827,910,144 |

CPU work is flat (609 → 810 s, +33 % over three generations, partly from the
slower wall). **The wall-time blow-up of GEN2/GEN3 is storage, not the
engine**: the Lloyd phase starved on input (`src_wait` 757 s / 1917 s; input
read throughput ≈ 900 → 265 → 135 MB/s). The inputs `dec_gen1/2.fbin` had just
been written by the dump tool (a 30 GB shared-mmap write) and the pool's
`arc_prune` thread was spinning at 100 % CPU throughout (page-cache
pressure → ARC shrinker). The
GEN0 build also overlapped a few minutes of CLI compiles on the same box.
Build wall times for gen ≥ 2 are therefore **not** comparable; cpu column is.

### Reconstruction error (10M rows, every row covered once)

| gen | closure-replica slots (of 11.7M) | **vs ORIGINAL**: mean L2² | p50 / p99 L2² | max L2² | mean cos | mean ‖recon‖ | vs own input: mean L2² |
|---|---|---|---|---|---|---|---|
| 0 | 1,723,853 (14.7 %) | **0.00527** | 0.00506 / 0.00879 | 0.0196 | **0.99742** | 0.9960 | — (= original) |
| 1 | 1,707,786 (14.6 %) | **0.00945** | 0.00895 / 0.01537 | 0.0289 | **0.99537** | 0.9887 | 0.00393 |
| 2 | 1,751,944 (14.9 %) | **0.01025** | 0.00970 / 0.01698 | 0.0318 | **0.99496** | 0.9879 | 0.00235 |
| 3 | 1,740,022 (14.8 %) | **0.01294** | 0.01211 / 0.02263 | 0.0400 | **0.99361** | 0.9879 | 0.00124 |

The per-generation re-encoding error (vs own input) *halves* every
generation (0.0053 → 0.0039 → 0.0024 → 0.0012): a quantized input already
lies near the codebook grid, so each re-encode moves it less. Yet the error
against the original keeps creeping: +79 %, +8 %, +26 % in L2² per step
(2.45× GEN0's error after three re-encodes; linear accumulation would be
4×). The residual increments are strongly correlated with the previous
ones — the quantizer snaps a row towards the same grid points again and
again — so the drift is sub-linear but **not proven to have converged**
within three generations. Mean cosine loses 0.0026 (GEN0 vs original), then
0.0021, 0.0004, 0.0014 more. The reconstruction norm contracts once
(0.9960 → 0.9887) and then stays put (0.9879, 0.9879): scalar Lloyd-Max
rounding shrinks vectors slightly and a contracted vector re-encodes at the
same length.

### Cold search vs original GT (both runs shown)

| gen | f | recall@10 | QPS run 1 / run 2 (mean) | sectors read run 1 / run 2 → MB/query (mean) |
|---|---|---|---|---|
| 0 | 0.05 | 0.9430 | 434.3 / 427.5 (430.9) | 58.5M / 59.3M → 30.2 GB → 30,170 |
| 0 | 0.10 | **0.9810** | **397.0 / 400.8 (398.9)** | 57.7M / 57.5M → 29.5 GB → 29,469 |
| 0 | 0.20 | 0.9945 | 310.6 / 304.3 (307.5) | 55.9M / 55.7M → 28.6 GB → 28,563 |
| 1 | 0.05 | 0.9373 | 388.9 / 390.2 (389.6) | 59.3M / 59.4M → 30.4 GB → 30,380 |
| 1 | 0.10 | **0.9773** | **390.8 / 386.1 (388.4)** | 58.5M / 58.9M → 30.1 GB → 30,053 |
| 1 | 0.20 | 0.9919 | 328.3 / 309.1 (318.7) | 56.2M / 56.2M → 28.8 GB → 28,780 |
| 2 | 0.05 | 0.9389 | 434.4 / 397.2 (415.8) | 59.3M / 59.6M → 30.4 GB → 30,436 |
| 2 | 0.10 | **0.9786** | **355.5 / 394.4 (375.0)** | 59.1M / 58.8M → 30.2 GB → 30,174 |
| 2 | 0.20 | 0.9930 | 334.0 / 335.5 (334.7) | 56.1M / 55.9M → 28.7 GB → 28,659 |
| 3 | 0.05 | 0.9400 | 442.7 / 445.3 (444.0) | 59.1M / 59.0M → 30.2 GB → 30,241 |
| 3 | 0.10 | **0.9778** | **400.9 / 403.8 (402.4)** | 57.7M / 57.3M → 29.5 GB → 29,452 |
| 3 | 0.20 | 0.9901 | 323.4 / 327.2 (325.3) | 57.9M / 57.4M → 29.5 GB → 29,516 |

Sectors = field 3 (sectors read) of `/sys/block/<part>/stat` (≡ field 6 of
`/proc/diskstats`), summed over nvme0n1p3 + nvme1n1p3, delta over the search
process only (counter sampled after the cache drop, before/after the process).

Reading the table:
- **Recall**: one step down at GEN1 (−0.4 pp at every f), then flat through
  GEN3 (0.9773 → 0.9786 → 0.9778 at f=0.1). Recall is deterministic per tree
  (identical across runs).
- **QPS at f=0.1**: 399 / 388 / 375 / 402. Spread between generations (±3 %)
  is smaller than the run-to-run spread inside one cell (gen2 f=0.1: 355 vs
  394 = 10 %; `canonical_smoke.sh` documents ±10 % box noise).
- **Sectors**: 29.4–30.4 GB per 1000 queries for every generation (±2 %),
  identical I/O pattern. Note the counter *saturates*: f=0.05 reads as much as
  f=0.2 and a full f=1.0 scan reads 28.1 GB — with 1,000 queries × ≥130 leaves
  each, the batched sweep touches essentially every leaf of the 4.8 GB tree
  once (engine: `unique_bytes/query=18.5 MB`), and the device counter is
  ~6× the tree size (per-fault mmap reads on ZFS, the known amplification
  noted in BENCHMARK_RULES). The historical 21.8 GB/1000 q anchor was a
  pre-format-v2 tree at lower recall; not comparable.

### Iso-recall QPS (piecewise-linear interpolation over f ∈ {0.05, 0.1, 0.2}, mean of 2 runs)

| recall@10 | GEN0 | GEN1 | GEN2 | GEN3 |
|---|---|---|---|---|
| 0.95 | 425 | 389 | 404 | 433 |
| 0.96 | 417 | 389 | 394 | 422 |
| 0.97 | 408 | 389 | 384 | 411 |

Within ±7 % of each other at every target and not monotone in generation
(GEN3 ≥ GEN0 at 0.95–0.96), i.e. inside noise. Because QPS is almost flat
from f=0.05 to f=0.1 (the sweep reads the whole tree at 1,000 queries while
scan CPU grows with f), iso-recall interpolation in this regime is sensitive
to the recall step, not to QPS differences.

### Bonus: result overlap@10 with GEN0's results (run 1, first 10 ids)

| f | GEN1 | GEN2 | GEN3 |
|---|---|---|---|
| 0.05 | 0.8949 | 0.8841 | 0.8755 |
| 0.10 | 0.9263 | 0.9219 | 0.9110 |
| 0.20 | 0.9396 | 0.9332 | 0.9229 |

7–11 % of the top-10 ids differ from GEN0 even though recall differs by only
0.4 pp — the swapped ids are near-ties (Cohere neighbours at cosine ≈ 0.99);
the generations are equally close to the GT, just not to each other.

### Sanity anchor vs history

The pre-format-v2 anchor was ~335 cold QPS @ recall 0.917 (f=0.1). The
GEN0 tree built at HEAD measures 399 QPS @ 0.981 with the same flags — the
defaults drifted since that anchor (closure replication is now 15 % of slots;
adaptive-W; current quantizer defaults). The comparator for this gate is
**GEN0 at HEAD**, not the historical number.

## Verdict

> **Superseded 2026-12-02 by gate 0b** (`segment-gate0b-idempotency-
> anchored-grid.md`): "bounded" below is an artifact of three generations.
> Over 10 generations on a 1M subset the refit drift does **not** converge
> (L2² 0.0053 → 0.0625, recall@10 0.899 → 0.867); anchoring the quantizer
> grid is an exact fixed point. See that doc before citing this verdict.

**(b) measurable but bounded — on the search metrics; the reconstruction
error itself is still creeping.** Re-encoding from decoded codes costs one
visible step and then the *search-relevant* numbers hold: recall@10 at
f=0.1 is 0.981 → 0.9773 → 0.9786 → 0.9778 (one −0.4 pp step, then flat),
cold QPS at f=0.1 is 399 / 388 / 375 / 402 (±3 % between generations, inside
the ±10 % run-to-run noise), sectors per query are 29.5–30.2 GB/1000 q for
every generation (±2 %), and iso-recall QPS at 0.95–0.97 is non-monotone in
generation. Meanwhile reconstruction error against the original keeps
growing sub-linearly: L2² 0.0053 → 0.0095 → 0.0103 → 0.0129 (2.45× after
three re-encodes vs 4× for linear accumulation), cosine 0.9974 → 0.9954 →
0.9950 → 0.9936. The per-step re-encode error halves each generation
(0.0053 → 0.0039 → 0.0024 → 0.0012), which is why it does not accumulate
linearly — but the increments stay correlated, so three generations are not
enough to call a plateau. For the new storage layer: a tree rebuilt from
codes is, today, a ~0.4 pp-recall tree with identical I/O and speed, and the
cost of the second and third rebuild is invisible to search; the drifting
reconstruction fidelity is the quantity to watch (and the reason to prefer
re-encoding from originals when a lineage's originals are still at hand).

## Caveats

- Builds are 1-thread and deterministic in order; the dump uses 8 threads
  (first-writer-wins for closure replicas — all replicas of a row decode
  identically for a global-codebook family such as `scalar_shape`; for
  per-leaf codebooks the chosen copy could differ, which this tool does not
  distinguish).
- Desktop box with a live session; `arc_prune` spinning at 100 % CPU during
  the page-cache-heavy dump phases. Search cells were run after everything
  settled and the counter deltas are stable (±2 %), but build wall times for
  GEN2/GEN3 are storage-confounded (see Build table). Gate 0b pinned the
  cause: dirty-page writeback throttling of the 30 GB dump plus `arc_prune`
  under page-cache pressure starves every concurrent I/O on the pool. Rule:
  never write large files on the benchmark pool while anything timed runs.
- Sector counter is device-level and ZFS-amplified (~6× tree bytes per
  pass); it is a valid *relative* comparator here, not an absolute I/O cost.
- The 4–6× post-build first-search transient described in BENCHMARK_RULES
  was NOT observed: the discarded warm-ups measured 372–390 QPS because the
  trees had sat 30–90 min after their build before benching.
- Only `scalar_shape` / b1g-blob / l2sq was measured; per-leaf-codebook
  families (`local_pq`, `pq`) may behave differently on re-encode.
- Only three generations; the reconstruction error is decelerating but still
  rising at GEN3 (+26 % L2² per step at GEN3), so "bounded" is an
  extrapolation from the sub-linear trend, not an observed asymptote.

## Raw commands

```sh
# build (gen0; gen1..3 identical with --input dec_gen{k}.fbin)
/usr/bin/time -v sextant build-tree --input /mnt/sextant/cohere10m/cohere_10m_norm.fbin \
    --index /mnt/sextant/cohere10m/gate0/gen0.tree --threads 1

# decode + compounding error vs ORIGINAL (+ per-step error vs own input)
sextant tree-dump-decoded --index gen1.tree --output dec_gen1.fbin \
    --ref /mnt/sextant/cohere10m/cohere_10m_norm.fbin --threads 8
sextant tree-dump-decoded --output dec_gen1.fbin --ref dec_gen0.fbin --score-only

# one cold cell (sectors = field 3 of /sys/block/<part>/stat, both partitions)
sudo sh -c 'zpool sync pastry && echo 3 > /proc/sys/vm/drop_caches'; sleep 5
s0=$(awk '{s+=$3} END{print s}' /sys/block/nvme0n1/nvme0n1p3/stat /sys/block/nvme1n1/nvme1n1p3/stat)
sextant tree-search --index gen0.tree --query cohere_10m_query_norm.fbin \
    --ground-truth cohere_10m_gt.gtmm --threads 16 --batch-window 256 \
    --probe-fraction 0.1 --plane-pre-prune 0.25 --output res_gen0_f0.1_run1.tsv
s1=$(awk '{s+=$3} END{print s}' /sys/block/nvme0n1/nvme0n1p3/stat /sys/block/nvme1n1/nvme1n1p3/stat)

# tests
ninja -C build-x86 && meson test -C build-x86            # 24/24 OK, 42 s, no timeouts
ninja -C build-dbg && MALLOC_PERTURB_=213 meson test -C build-dbg   # 24/24 OK
```

Driver scripts used: `gate0/pipeline.sh` (dump → build chain),
`gate0/bench.sh` (per-tree warm-up + 2 cold runs per f). Logs:
`build_gen*.log`, `dump_gen*.log` (GEN3 own-input score in `score_gen3_own.log`),
`search_gen*_f*_run*.log`, `bench_f01.log`, `bench_fsweep.log`, `warmup_gen*.log`.
