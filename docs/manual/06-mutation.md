# 06 — Mutation

Live insert / delete / vacuum over an existing index. Available through
the C ABI (`sextant_insert_batch`, `sextant_insert_batch_filtered`,
`sextant_insert_batch_payload`, `sextant_delete_batch`,
`sextant_vacuum` on an `sextant_open_index_rw` handle) and the Python
client. **No CLI commands.** Measured results: [docs/mutation-gates-results.md]
(../mutation-gates-results.md); plane design:
[docs/plane_v2_mutation_design.md](../plane_v2_mutation_design.md).

## Semantics

- **Single-writer.** One rw handle per index; never search a handle a
  mutation is running against; let a mutation fully return before the
  next search or mutation. Readers open separate read-only handles.
- **Insert** assigns row ids sequentially from the current logical
  count. Leaves exceeding 2×leaf_capacity grow via splits. Filter
  columns require the `_filtered` (or `_payload`) variant: per-leaf
  filter summaries are recomputed exactly at insert time (no
  under-proposal window) and the global cardinality table is updated.
  Payload-bearing indexes require `sextant_insert_batch_payload`, which
  appends per-row payload blobs and splits payload extents alongside
  leaves.
- **Delete** compacts rows' codes (bit-exact, verbatim), filter column
  values, and per-row payload blobs eagerly; the engine rebuilds its
  routing state at each mutation commit.
- **Vacuum** repairs stale filter summaries left by deletions only —
  it never refits quantizer state.

## Codes and the routing plane

- Verbatim carry: a row that does not move keeps its stored bytes; a
  row that moves is re-encoded exactly once against the destination
  leaf's carried ruler. Codes are never re-derived from
  reconstructions.
- The plane-carry design (v2) is described in
  [docs/plane_v2_mutation_design.md](../plane_v2_mutation_design.md);
  the first writable open of a pre-v2 mutated tree performs a **one-time
  v1→v2 plane migration**.

## Measured numbers

CulturaX T2 (1.25M × 768, 353 leaves), harness in
`sextant-python/scripts/mutation_gates.py`, protocol f=0.1 with
plane_pre_prune=0.25, code-level rerank:

- Insert 16–20k rows/s; delete ~18k rows/s at 1.25M rows.
- en strict recall@10: 0.886 static → 0.883 after 50k inserts + 10k
  deletes — flat.
- Filtered inserts: zero false negatives in the gate harness.
- Per-leaf rulers frozen through generations (gate 0b): bit-exact
  compaction and forced splits keep codes stable; rebuild-from-survivors
  is the escape hatch, not the path.

## Drift canary

`sextant drift-check --reference corpus.sqhg --recent sample.fbin`
compares a recent sample's marginals against the histogram captured at
build and exits 2 when the calibrated chi2 drift score fires — the
"rebuild now" signal. See [02 — CLI](02-cli.md).
