# 08 — On-disk format

A tree index is a **single file**: page-structured, extent-allocated.

Layout:

- **Superblock** — two copies with atomic flip (crash safety).
- **Manifest** — tree geometry, centroids, filter-column schema and
  summaries, per-leaf metadata, tree UUID (mandatory), optional
  `[lineage]` section.
- **Leaf extents** — packed 4-bit codes, per-leaf rulers, row ids,
  optional payload blobs.
- **Routing plane extent** — the PCA plane header (basis/mean/codebook)
  and per-row plane codes (16 B/vec for b1g).

## Lineage

The optional `[lineage]` manifest section records provenance: the
built-from corpus, parent tree, carried pieces, PCA basis origin
(exact moments vs sketch), reconstruction generation, coder tag —
with a generation counter incremented per mutation. Inspect it with:

```sh
sextant tree-lineage --file tree.tree
```

Additive: v2 parsers ignore absent lineage sections; older files fail
on unknown required sections.

## fsck

`sextant fsck --file tree.tree` validates the extent bitmap and
free-list; `--repair` rebuilds the bitmap/free-list from leaf extents.
Run it if you suspect corruption during index work. The superblock
keeps two copies, so a torn write to one is recoverable.

## Versioning and pre-1.0 caveats

- Current `format_version` is **2** (plus the additive lineage section).
  Parsers accept only v2 and fail loudly on anything else — no legacy
  support, by doctrine.
- **The format is not finalized.** Indexes may need rebuilding between
  pre-1.0 releases; any manifest/layout change bumps the version and
  invalidates existing trees (this includes trees consumed by the
  sibling DuckDB extension's committed fixtures).
- Trees mutated before the 2026-12-05 routing-plane fix must be
  rebuilt.
- `drift-check` can flag distribution drift that warrants a rebuild —
  see [06 — Mutation](06-mutation.md).
