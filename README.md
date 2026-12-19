# Sextant

Sextant is a vector-search index engine for **corpora that don't fit in RAM**.
It builds a single-file ANN index whose query path reads compressed leaf
codes straight from SSD (direct I/O, zero-heap by default): a 10M-row,
768-dim corpus serves cold with a few hundred MB of index-related memory.

The index is IVF-style: a streaming-built hierarchical cluster tree,
4-bit scalar-quantized leaf codes with per-leaf rulers (fitted from the
leaf's own rows at ingest), an exact PCA routing plane (rank 128) that
routes queries to candidate leaves before any leaf is read, typed filter
columns with predicate pushdown, and per-row payloads.

Sextant ships as a C++23 library + CLI (`sextant`), a stable **C ABI**
(`include/sextant/sextant_c.h` — THE external interface), and a Python
client (sibling repo `sextant-python`).

**Status: v0.1.0.** The on-disk format is not finalized — indexes may need
rebuilding between pre-1.0 releases. Trees mutated before the 2026-12-05
routing-plane fix must be rebuilt. Lifecycle: **build → mutate → search**
(live insert / delete / vacuum over the C ABI and Python — there is no CLI
for mutation), then drop when done.

## Headline numbers

Cohere10M (10M × 768 cohere embeddings), 16 threads, cold direct I/O
(see [docs/BENCHMARK_RULES.md](docs/BENCHMARK_RULES.md)):

| Metric | Value |
|---|---|
| QPS @ probe-fraction 0.05 | 405–448 (shortlist recall@10 0.9774) |
| QPS @ probe-fraction 0.1  | 379–411 (shortlist recall@10 0.9947) |
| Strict decoded top-10 recall | 0.9477 (re-score the ~31-row shortlist for exact top-10) |
| Storage | ~482 bytes/row all-in (4-bit codes + routing plane + row ids) |
| Build | ~15 min for 10M rows (16-core box) |
| Mutation | insert 16–20k rows/s, delete ~18k rows/s (1.25M-row index); recall flat through 50k inserts |

## When to use it

Good fit:

- Corpora larger than RAM, served cold or warm from NVMe — batch
  analytics, datalake-style "build once, query many" workloads.
- Filtered ANN: typed filter columns (numeric, string, set, geo, bool,
  nullable) with predicate pushdown into leaf pruning.
- Embedding into other systems via the C ABI (`sextant_c.h`) or Python.
- Workloads with live insert/delete over an existing index.

Poor fit (today):

- Small corpora that comfortably fit in RAM — an in-memory HNSW library
  is simpler and faster.
- Windows (untested), or machines without hardware fp16 (F16C on x86,
  fp16 arithmetic on ARM).
- Callers that need byte-exact vectors back — stored codes are lossy
  (decoded fetch is ~1e-2 relative).

## Quick start

```sh
./bootstrap.sh                                       # submodules + prereq checks
meson setup build --native-file clang.ini            # clang is REQUIRED (fp16)
ninja -C build

# Build an index from the committed 10K sample
./build/tools/sextant build-tree --input datasets/mini10k_base.fbin \
    --index mini.tree

# Search with recall against the committed ground truth
./build/tools/sextant tree-search --index mini.tree \
    --query datasets/mini10k_query.fbin \
    --ground-truth datasets/mini10k_gt.gtmm
```

## Manual

| Chapter | Contents |
|---|---|
| [01 Getting started](docs/manual/01-getting-started.md) | prerequisites, build variants, fixtures |
| [02 CLI](docs/manual/02-cli.md) | `sextant` command reference |
| [03 C API](docs/manual/03-c-api.md) | the C ABI: build, open, search, fetch, mutation |
| [04 Python](docs/manual/04-python.md) | `sextant-python` client |
| [05 Quantization](docs/manual/05-quantization.md) | local_scalar codes, exact PCA routing basis |
| [06 Mutation](docs/manual/06-mutation.md) | insert / delete / vacuum semantics |
| [07 Performance](docs/manual/07-performance.md) | benchmark table + protocol |
| [08 Format](docs/manual/08-format.md) | on-disk layout, lineage, fsck |

Deep dives in `docs/`: quantization
([quantization-base.md](docs/quantization-base.md)), mutation results
([mutation-gates-results.md](docs/mutation-gates-results.md)), mutation
plane design ([plane_v2_mutation_design.md](docs/plane_v2_mutation_design.md)),
benchmark rules ([BENCHMARK_RULES.md](docs/BENCHMARK_RULES.md)).
