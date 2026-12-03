# Segment gate 0d — routing carry-over across a rebuild from codes

Status: COMPLETE (2026-12-03). Companion docs: `segment-gate0b-…`, `segment-gate0c-…`.

## Question

Gate 0c showed that rebuilding a tree from its own decoded codes with the
quantizer grids anchored (`--anchor-quantizers`) keeps every row's code
bit-identical, yet recall@10 drops 0.25–0.45 pp. The codes are not the
cause; the routing is re-derived from reconstructions. Which piece of the
routing loses the recall, and what must a rebuild carry to avoid it?

## Setup

10M cohere (768d, unit-norm), `scalar_shape`, `scalar_lloydmax`,
`local_scalar`. Two-step route: `tree-dump-decoded` writes the previous
generation's reconstructions to an fbin (O_DIRECT `WriteSeq`), then
`build-tree --input <fbin>` rebuilds with

    --anchor-quantizers <prev> --carry-routing <prev> [pieces]

Pieces, cumulative per arm:

| Arm | Carried | Re-derived from reconstructions |
|---|---|---|
| A1 (gate 0c) | quantizer grids only | clustering (Lloyd), PCA basis, plane rows |
| A2 | grids + root/leaf centroids (rows re-assigned to nearest carried centroid) | PCA basis, plane rows |
| A3 | + PCA basis | plane rows |
| A4 | + plane header, and plane rows for rows that keep their leaf | plane rows of moved rows only |
| A5 | + exact leaf membership and slot (identity) | nothing |

A2–A4 built with 16 threads, A5 with 1. Search: cold, f ∈ {0.05, 0.1, 0.2},
recall@10 vs the original ground truth (deterministic).

## Results

Recall@10 at f = 0.05 / 0.1 / 0.2:

| Tree | scalar_shape | scalar_lloydmax | local_scalar |
|---|---|---|---|
| gen0 (reference) | 0.9430 / 0.9810 / 0.9945 | 0.9436 / 0.9816 / 0.9949 | 0.9435 / 0.9817 / 0.9952 |
| A1 anchored only (gate 0c) | 0.9382 / 0.9785 / 0.9933 | 0.9357 / 0.9771 / 0.9930 | 0.9405 / 0.9777 / 0.9946 |
| A2 + centroids | 0.9403 / 0.9767 / 0.9909 | 0.9455 / 0.9809 / 0.9929 | 0.9463 / 0.9785 / 0.9927 |
| A3 + PCA | 0.9530 / 0.9830 / 0.9942 | 0.9517 / 0.9846 / 0.9949 | 0.9546 / 0.9843 / 0.9953 |
| A4 + plane rows | 0.9527 / 0.9833 / 0.9943 | 0.9576 / 0.9849 / 0.9948 | 0.9556 / 0.9857 / 0.9954 |
| A5 full carry (identity) | 0.9430 / 0.9810 / 0.9945 | 0.9436 / 0.9816 / 0.9949 | 0.9435 / 0.9817 / 0.9952 |

Reconstruction error vs original (`--no-vectors --ref`): unchanged by any
carry arm for the global families (shape 0.00527 in A2–A5, as gen0);
`local_scalar` A4 0.00383 vs gen0 0.00331 (rows that moved leaf were
re-encoded on another leaf's ruler), A5 0.00331 (identity).

Carry statistics from the build logs:

| Arm | Rows keeping their leaf | Leaves derived (split) | Plane rows carried / re-encoded |
|---|---|---|---|
| A2 (PCA refit) | 24–25 % | 901–914 | 0 % / 100 % |
| A3, A4 (PCA carried) | 40–42 % | 163–203 | A4: 35–37 % / 63–65 % |
| A5 | 100 % | 0 | 100 % / 0 % |

QPS at f=0.1, single cold run, informational only (A-trees live on
`/mnt/sextant-sm`, baselines on `/mnt/sextant`; datasets differ):

| | shape | lm | ls |
|---|---|---|---|
| gen0 | 384 | 71 | 293 |
| A3 | 311 | 70 | 321 |
| A4 | 332 | 70 | 343 |
| A5 | 450 | 71 | 345 |

Build wall: 16-thread arms 109–179 s, 1-thread A5 248–250 s.

## Reading the table

1. **The PCA basis is the piece that costs the recall.** With the PCA basis
   refit on reconstructions, carrying the centroids does not help (A2 is
   still below gen0 at f = 0.1: −0.43 pp shape, −0.07 lm, −0.32 ls). Carry
   the basis as well and the loss is gone (A3: +0.20 / +0.30 / +0.26 pp
   over gen0 at f = 0.1). A refit basis also moves the routing space so
   that only 24 % of rows still land on their previous leaf; with the basis
   carried it is 40 %.
2. **Plane rows are a small, cheap, positive piece.** Carrying the plane
   header and the plane rows of staying rows adds +0.03 to +0.14 pp at
   f = 0.1 over A3 (within the "≈ 7 hits" band at f ≥ 0.1; +0.6 pp for
   lloydmax at f = 0.05). Moved rows get their plane row re-encoded once.
3. **A5 reproduces gen0 exactly**, for all three families, including
   `local_scalar`. The carry machinery is correct: same codes, same
   membership, same plane rows ⇒ same tree behaviour.
4. **Why A3/A4 beat gen0 at f = 0.05 (+0.8–1.4 pp) is not settled.** Those
   trees have a different structure: 163–203 leaves split off
   (`leaves_derived`) and 6–8 % more unique leaves visited per batch
   (12,268 vs 11,360 for shape), and they search 10–20 % slower. The gain
   is confounded with that structure change (multi-thread emission order and
   the nearest-centroid re-assignment of decoded rows), so it should not be
   read as "carrying improves recall". The defensible claim is: carrying
   grids + centroids + PCA (+ plane) loses nothing.

## Recommendation for the segmented design

- **Owned, carried per row:** codes, plane row, leaf membership.
- **Owned, carried per leaf / index:** quantizer grid, leaf centroid, PCA
  basis, plane header. None of these is ever refit on reconstructions.
- **Re-encode from a reconstruction happens exactly once per move.** A row
  that changes leaf (split, rebalance) is re-encoded against the new leaf's
  carried grid and gets a new plane row from its reconstruction. Rows that
  do not move keep everything byte-for-byte.
- **Refits are explicit events from original-domain statistics only** (the
  histogram refit of gate 0c for grids; a PCA refit needs the same: moments
  of originals, not reconstructions). Until a moments-based PCA refit
  exists, the PCA basis is fixed for the life of the index lineage.
- **Local families:** membership must be carried; a moved row pays a
  reconstruction-error increase once (A4 ls: 0.00331 → 0.00383).

## Caveats

- A2–A4 were built with 16 threads, gen0/A5 with 1; A5 shows thread count
  does not change the identity case, but the A3/A4 structure differences
  are not separated from the carry effect.
- Recall deltas ≤ 0.1 pp are deterministic but correspond to about 7 of
  10,000 hits.
- QPS cells are single runs on a different dataset from the baselines.
- `--input-tree` (decode-on-the-fly) was not used: it re-reads the previous
  tree once per 2 GiB output window (~170× read amplification). The two-step
  route (dump to fbin, then build) was used instead.

## Engine changes from this gate

- `build-tree --carry-routing <prev>` with `--carry-centroids`,
  `--carry-pca`, `--carry-plane`, `--carry-membership`.
- Fix: the local-family anchor path computed each previous leaf's centroid
  with one leaf read per row (`debug_decode_leaf_slot`, 10M direct reads
  per build); it now reads each leaf once (`debug_decode_leaf`).
- Fix: use-after-free in the per-leaf anchoring path (the matched leaf's
  copy was destroyed before `flush_leaf` consumed it).

## Raw commands

```sh
B=sextant
$B tree-dump-decoded --index g0.tree --output dec.fbin --ref cohere_10m_norm.fbin
$B build-tree --input dec.fbin --threads 16 --quantizer scalar_shape \
    --anchor-quantizers g0.tree --carry-routing g0.tree \
    --carry-centroids --carry-pca --carry-plane --index A4.tree --io-stats
$B tree-dump-decoded --index A4.tree --output /dev/null --no-vectors \
    --ref cohere_10m_norm.fbin --codes-raw codes_A4.bin
sudo zpool sync pastry; sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
$B tree-search --index A4.tree --query cohere_10m_query_norm.fbin \
    --ground-truth cohere_10m_gt.gtmm --threads 16 --batch-window 256 \
    --plane-pre-prune 0.25 --probe-fraction 0.1 --io-stats
```
