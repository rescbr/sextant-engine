# Plane v2: in-build encoding, per-leaf storage, and mutation

> Design note — 2026-09-12. Status: agreed direction; implementation
> sequenced as (1) parquet payload support, (2) plane v2, (3) CulturaX
> dev-cycle corpus. Supersedes the "immutable v1 plane" model for the
> default path; v1 format stays readable and `plane-attach` remains the
> post-hoc re-ranking tool for existing trees.

## Problem

The v1 routing plane is a post-hoc, immutable overlay:

1. `attach_plane` requires the corpus as a contiguous fp32 .fbin mmap —
   parquet corpora cannot use the default build at all (attach silently
   skips).
2. Attach re-reads the full corpus (~100 GB of I/O at 100M) after the
   build already streamed it 11 times.
3. `insert_batch` / `delete_batch` / `vacuum` / `defrag` hard-fail while
   a plane is attached ("v1 planes are immutable").
4. Mutation has no rebalancing anyway: split-on-overflow is the only
   structural response; centroids are frozen at build; deletes
   tombstone; defrag relocates pages but never re-clusters.

## Design

### 1. In-build plane encoding (one pass, any VectorSource)

Plane training and encoding ride the existing build phases:

- **Training**: the build's 20K sample already exists; train the PCA-128
  basis + encoding stats (b1g per-dim scales / u4lm codebooks) from it,
  in `train_quantizer_and_pca`, zero extra source passes.
- **Encoding**: the emission pass has every vector AND its target leaf
  in hand. The plane row (16 B b1g) appends to the target leaf's
  in-memory buffer — the same buffer, capacity, and flush cadence as the
  codes (+16 B/vector ≈ +80 MB at k_root=1024 × leaf_cap 5000; bounded
  RSS preserved).
- **Replication question** (measure, don't assume): closure replicates
  boundary vectors into multiple leaves. Match v1 (encode once, primary
  leaf only) or replicate rows too (+~15% plane bytes, but the sweep
  then scores every member the scan will actually see).

### 2. Per-leaf plane storage (the mutation enabler)

Plane rows move OUT of the single contiguous blob INTO each leaf's own
extent (prefix/suffix region):

- offsets stop being derived from cumulative counts; each leaf owns its
  row region and can grow/shrink independently.
- The sweep's per-leaf read now includes that leaf's plane rows in the
  same extent — page-ordered locality strictly improves; the separate
  plane-cache tier collapses into the leaf cache.
- v1 blob stays supported at open (format versioned).

### 3. Mutation semantics

> **2026-12-05 (tier-0a) — implemented + corrected.** The measured
> behavior (docs/mutation-gates-results.md) sharpened this section:
>
> - **Verbatim code carry, never re-encode.** The b1g sign codes of a
>   leaf's existing members are the float-vector ground truth for the
>   stage-1 leaf-max statistic; the statistic's cross-leaf dynamic range
>   is only a few percent, so re-encoding survivors from decoded leaf
>   vectors (~2.7% sign-bit flips on culturax T2) scrambles the
>   proposal ranking entirely. Insert appends new lanes (float-encoded,
>   same as build); delete/vacuum/split compact slots by carrying the
>   original nibbles verbatim (`carry_plane_row`,
>   src/tree/ivf_tree_mutate.cpp). The earlier "tombstone/carry"
>   variant that copied whole rows without recompacting slots broke the
>   slot↔member alignment the sweep assumes — the carry here lands
>   every survivor exactly at its new slot.
> - **v1→v2 migration at first commit** (`migrate_plane_v2_`): a v1
>   blob tree's leaf-major block offsets are frozen at build time;
>   after ANY count-changing commit the sweep's bind(current counts)
>   offsets no longer match the blob and every leaf after the first
>   mutated one reads its neighbor's rows. At the first commit all
>   still-blob-only leaves get their region appended verbatim to their
>   extent and the plane header flips to the v2 layout (blocks_bytes
>   zeroed per parse validation). Unmutated trees never migrate —
>   static search is bit-identical. The dead blob extent is left in
>   place (reclaim deferred).

- **Insert**: encode the plane row at insert time (basis RAM-resident;
  projection + nibble encode is trivial) and append alongside the code
  in the existing leaf-growth path. Original rows' codes are copied
  from the leaf extent (or, pre-migration, the blob) verbatim.
- **Split**: rows redistribute with codes through the existing split
  machinery, extended by one region — as a verbatim nibble carry from
  the parent leaf (group[i] is the member's old slot), not a re-encode.
- **Delete**: survivors compact with verbatim code carry; vacuum
  compacts rows and repairs summaries only (it is recall-neutral).
- **Rebalance** (new; explicitly scoped out of v1, in for v2):
  threshold-triggered incremental Lloyd —
  - recompute leaf centroids from live members during any pass that
    already reads the leaf;
  - bounded boundary-member reassignment per pass (top-k drifters) —
    amortized, never a full re-cluster;
  - merge leaves below a floor, split above a ceiling;
  - root-centroid refresh on a slower cadence (piggyback on compaction).
  Plane rows ride member moves (a reassignment is a row move between
  two leaf extents).

### 4. Empty index / bootstrap

- New create-empty entry point (no build required to start inserting).
- Below the plane threshold (~20K inserts): buffer vectors in RAM
  (bounded, same budget as the build sample), route by legacy centroid
  descent (or brute force while tiny).
- At threshold: auto-trigger basis training + backfill of buffered
  rows, then incremental encode from then on.
- Same threshold-trigger pattern as rebalance: maintenance passes are
  background "read leaf → transform → write leaf" work, no-ops on a
  static index. The benchmark path pays nothing.

## Interaction notes

- Single-stream sweep invariant unchanged (leaf-ordered, per-leaf
  extents preserve it).
- Plane cache tier (2026-09-12) becomes redundant under per-leaf
  storage; keep `--plane-cache-mb` for v1-format trees only.
- Build determinism: plane encode rides the deterministic emission
  order; byte-identical-build discipline applies unchanged.
- Benchmark protocol: v2 must reproduce the canonical table before any
  layout landing (cold/warm, recall bit-identical to v1-attached trees
  at same rank/encoding).

## Validation gates

1. Parquet payload: suite + payload round-trip test (build with payload
   column, search with payload output, byte-compare).
2. Plane v2 in-build: canonical cohere10m config must match
   v1-plane-attached tree recall/QPS (same rank/enc) before layout swap;
   after per-leaf layout, cold numbers must not regress (locality claim).
3. Mutation: insert/delete/split with plane attached; split-merge cycle;
   bounded reassignment cost; recall drift measurement (drifting
   distribution stress test) — the drift curve is the deliverable.
4. Bootstrap: empty → threshold → plane active; recall parity of
   backfilled rows vs batch-encoded rows on the same data.
