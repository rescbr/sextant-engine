# 07 — Performance

**Never trust an unlabeled vector-index number.** Measurement rules,
cold/warm definitions, and hardware disclosure requirements:
[docs/BENCHMARK_RULES.md](../BENCHMARK_RULES.md). Cold = page caches
dropped before every measured pass; warm = engine cache, sized and
labeled.

## Benchmark table — cohere10m

10M × 768 cohere embeddings, x86 16 threads, cold direct I/O,
default codec (`local_scalar` + exact PCA routing plane):

| Configuration | QPS | Shortlist recall@10 |
|---|---|---|
| probe-fraction 0.05 | 405–448 | 0.9774 |
| probe-fraction 0.1  | 379–411 | 0.9947 |

Strict decoded top-10 recall from the codes: **0.9477** — the ceiling
of what the stored codes can rank. Callers may re-score the ~31-row
shortlist against originals for an exact top-10 (or pass
`--exact-rerank-base` / `exact_rerank_base` to rerank against true
vectors in-engine).

Storage: ~482 bytes/row all-in (4-bit codes + routing plane + row ids).

Build: ~15 min for 10M rows on a 16-core box. Computing the exact PCA
basis from moments adds ~+24 s at 1M rows vs the sketch basis.

Mutation (1.25M-row index, see [06 — Mutation](06-mutation.md)):
insert 16–20k rows/s, delete ~18k rows/s; recall flat through 50k
inserts. **Mutated cold = static cold** — mutation carries codes and
routing state verbatim, so cold serving throughput is unchanged.

## Protocol

- Use `--passes N` with N ≥ 2 (discards pass 1 as warmup) only for
  warm measurements; label `--cache-mb` sizes with every warm result.
- `sweep` grids probe-fraction × rerank width with shared scans — the
  tool that produced the operating curves in
  [docs/sweep-operating-curves.md](../sweep-operating-curves.md).
- Datasets and their preparation: [docs/benchmark_datasets.md]
  (../benchmark_datasets.md). Raw benchmark outputs are not committed.
