# 02 — CLI

`sextant <command> [options]`. `sextant <command>` with no arguments
prints that command's full flag list. Version banner: `sextant 0.1.0`
(build hash, ISA).

## Commands

| Command | Status | Purpose |
|---|---|---|
| `build-tree` (alias `build-tree-pca`) | stable | Streaming IVF tree build. Default: `local_scalar` codes + exact PCA routing basis. |
| `tree-search` | stable | Search; computes recall@k against `--ground-truth` (GTMM). |
| `sweep` | stable | n-probe × W recall/QPS grid with shared scans (one scan per n-probe serves all W). |
| `trace` | stable | Replay scan-feedback stop rules (fixed/stall/kth grids) on an EngineTrace file. |
| `tree-dump-decoded` | internal/experimental | Decode every stored vector (lossy) to a row-id-indexed fp32 `.fbin`; optional `--ref` scores reconstruction error. |
| `fsck` | stable | Check a tree file; `--repair` rebuilds the bitmap/free-list. |
| `tree-lineage` | stable | Print a tree's recorded provenance: built-from corpus, parent tree, carried pieces, PCA basis origin, reconstruction generation, coder tag. |
| `drift-check` | stable | Compare a recent sample's marginals against the histogram captured at build (`--hist-out`). Prints a calibrated chi2 drift score; **exit 2** when drift fires. Rebuild canary: `--reference corpus.sqhg --recent sample.fbin`. |

**Mutation has no CLI command.** Insert / delete / vacuum are available
only through the C ABI and the Python client — see
[03 — C API](03-c-api.md) and [06 — Mutation](06-mutation.md).

## build-tree

```sh
sextant build-tree --input corpus.fbin --index corpus.tree
```

- `--input` accepts `.fbin` or parquet (globs supported). With parquet,
  `--vector-col` names the embedding column (default `embedding`) and
  `--vector-fp16` marks an fp16 FIXED_LEN_BYTE_ARRAY column (~2× faster
  builds than `list<float>`).
- `--payload-col` streams a parquet string/binary column into per-leaf
  payload extents (fetched at search via `--with-payload`).
- `--moments-out` writes the reversible (n, sum x, sum xx^T) statistics
  of the build input (SQMM v1) in the same pass.
- `--pca-from-moments` takes the routing PCA basis + mean from an SQMM
  moments file of ORIGINALS (exact Jacobi) — the override for reusing
  moments computed elsewhere. Mutually exclusive with `--carry-pca`.
- `--legacy-sketch-pca` takes the basis from the old randomized 20k-sample
  sketch (pre-2026-12-04 default) — cheap builds, A/B arm, emergency
  fallback only. See [05 — Quantization](05-quantization.md).
- Generational rebuilds: `--carry-routing` with pieces `--carry-centroids`,
  `--carry-pca`, `--carry-plane`, `--carry-membership` (identity arm,
  implies all three). Grid anchoring via `--anchor-quantizers`.
- `--hist-out` writes the per-dimension histogram of the build input
  (SQHG v1) — the `--reference` side for `drift-check`.
- Other dials: `--quantizer`, `--k-root`, `--leaf-capacity` (5000),
  `--metric` (l2sq/ip), `--threads`, `--stage-budget-mb`, `--metrics-file`.

## tree-search

```sh
sextant tree-search --index corpus.tree --query q.fbin \
    --ground-truth gt.gtmm
```

- `--probe-fraction` — probe budget as a corpus fraction; the main
  throughput/recall dial. Overridden by `--n-probe` / `--n-probe-ln`.
- `--fastscan-w` — rerank shortlist width per shard (default 300);
  `--no-rerank` uses raw quantized distances; `--exact-rerank-base`
  reranks against true vectors (mmap'd original `.fbin`, perfect recall).
- `--adaptive-w-gap` — post-rerank shortlist cut (default AUTO per code
  size); results become a variable-length shortlist the caller re-scores.
- `--filter col:op:value` — repeatable, AND-ed. Ops: `eq ne lt le gt ge
  between prefix in not_in contains contains_any contains_all geo_radius
  geo_box`.
- `--threads` (query-parallel) vs `--search-threads` (within-query
  leaf-parallel scan) are orthogonal.
- `--batch-window N` — subtree-major batch mode, coalesced I/O, results
  identical to per-query search.
- `--cache-mb` — engine-owned leaf cache (0 = zero-DRAM direct I/O).
  Warm results with a cache must be labeled with its size.
- `--passes N` (N≥2 discards pass 1 as warmup), `--io-stats`, `--metrics-file`.

## sweep / trace / fsck / tree-lineage / drift-check

- `sweep` grids probe-fraction × rerank width with shared scans;
  feedback rows via `--feedback` (fixed/stall/kth) + `--trace-file`.
- `trace` replays scan-feedback stop rules on an EngineTrace file and
  reports the fraction distribution + PQ recall (`--ground-truth`).
- `fsck [--repair]` validates the extent bitmap and free-list; run it if
  you suspect corruption (see [08 — Format](08-format.md)).
- `tree-lineage --file tree.tree` prints the lineage manifest — useful
  to confirm which basis/generation a mutated tree carries.
