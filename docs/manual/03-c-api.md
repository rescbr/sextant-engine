# 03 — C API

`include/sextant/sextant_c.h` is a plain-C ABI — **the stable external
seam**. Everything else (CLI, Python, DuckDB) sits on it.

Contract:

- No exception ever crosses the boundary. Functions returning `int`
  report **0 on success, negative on failure**, writing a message into
  the caller's `err` buffer (`err`/`err_len` may be NULL/0).
- Enum values (`SEXTANT_PRED_*`, `SEXTANT_COL_*`) are ABI-fixed, never
  renumbered. Structs evolve by tail-append only; designated-init
  callers zero-fill the tail, which reads as the documented default.
- Search is concurrent-safe on a shared read-only handle; build /
  open / close are single-threaded.
- Result contract (all search entry points): row ids are UNIQUE,
  ordered by distance ascending (higher row_id first on exact ties),
  at most `min(shortlist, out_capacity)` rows written.
- Build with `-Dcapi_shared=true` for `libsextant_c.so`. Covered by
  `test/test_capi.cpp`.

## Build

```c
#include <sextant/sextant_c.h>

char err[256];
sextant_build_opts bo = sextant_default_build_opts();   // local_scalar, L2

/* One-shot: from an .fbin file or a row-major f32 buffer */
sextant_build_fbin("corpus.fbin", "corpus.tree", &bo, err, sizeof err);
sextant_build_mem(vectors, n, dim, "corpus.tree", &bo, err, sizeof err);

/* Streaming push: bounded RAM, any number of pushes */
void* b = sextant_build_begin(&bo, dim, NULL, 0, /*has_payload=*/0,
                              err, sizeof err);
sextant_build_push(b, chunk, n_rows, /*filter_values=*/NULL,
                   /*payload_offsets=*/NULL, /*payload_data=*/NULL,
                   err, sizeof err);
sextant_build_finish(b, "corpus.tree", err, sizeof err); /* frees builder */
/* sextant_build_abort(b) — free without writing */
```

`sextant_build_opts` fields: `quantizer` ("local_scalar" (default),
"scalar_shape", "scalar_lloydmax", "scalar_uniform", "pq"), `pq_m`, `k_root`,
`leaf_capacity` (0 = 5000), `pca_dims`, `num_threads`, `metric`
(SEXTANT_METRIC_L2SQ / _IP), `adaptive_probe_gap`, `plane_attach`
(default on), `plane_rank` (0 = 128), `staging_bytes` (push-build spill
budget), `metrics_path` (JSON-lines build metrics), `cardinality`
(filter-column cardinality tracking spec), `stage_budget_mb`.

Push builds support typed filter columns
(`sextant_filter_col_def`: INT32/INT64/FLOAT/STRING/SET/BOOL, optional
`nullable`) and per-row payloads (`payload_offsets` n+1 entries into
`payload_data`). `sextant_build_push_validity` adds per-column NULL
flags (1 byte/row; only for nullable columns). String columns pass a
`sextant_str_values`, set columns a `sextant_set_values`.

## Open / close

```c
void* idx = sextant_open_index(path, /*leaf_cache_bytes=*/0,
                               /*plane_cache_bytes=*/0, err, sizeof err);
/* leaf_cache_bytes > 0: engine-owned W-TinyLFU leaf cache; 0 = zero-DRAM
   direct-I/O serving. plane_cache_bytes is accepted and ignored. */

void* rw = sextant_open_index_rw(path, err, sizeof err);  // for mutation
sextant_close_index(idx);
```

Direct I/O; the file is never mmapped. NULL on failure (including
filesystems that reject O_DIRECT).

## Search

```c
sextant_search_opts so = sextant_default_search_opts();
uint64_t ids[10]; float dists[10];
int32_t n = sextant_search(idx, query, &so, ids, dists, 10, err, sizeof err);
```

`sextant_search_opts`: `k`; `n_probe` / `n_probe_ln` (0 = index
default, UINT32_MAX = all); `probe_fraction` — corpus-fraction probe
budget, the main dial (0 = index default); `fastscan_W`; `rerank`;
`adaptive_w_gap` (default -1 = AUTO per scan-code size); `adaptive_probe_gap`;
`int8_scan` (-1 = auto); `exhaustive` (probe all, gap pruning off);
`plane_pre_prune` (0 = engine default 0.25); `search_threads`;
`exact_rerank_base` (caller-owned row-major f32 corpus for exact rerank).

Variants:

- `sextant_search_filtered` — same, plus a conjunct list of
  `sextant_predicate` (16 ops: EQ/NEQ/LT/LE/GT/GE/BETWEEN/PREFIX/IN/
  NOT_IN/CONTAINS/CONTAINS_ANY/CONTAINS_ALL/GEO_RADIUS/GEO_BOX/
  IS_NULL/IS_NOT_NULL). NULL/0 preds = unfiltered.
- `sextant_search_batch` — n_queries under one shared predicate list;
  row-major output, per-query `out_n_per_query`.
- `sextant_search2` — filtered search that also writes per-result leaf
  locations (`out_leaf_ptrs`/`out_slots`). **The location outputs are
  currently always NULL** (unused pending segmented storage); fetch is
  row-addressed instead.

## Fetch (row-addressed)

```c
int64_t size = sextant_fetch_payload_row(idx, row_id, buf, cap, err, sizeof err);
/* two-call pattern: buf=NULL/0 first to get the full size */
int rc = sextant_fetch_vector_row(idx, row_id, out /*dim floats*/, err, sizeof err);
```

Stored codes are lossy — decoded vectors compare at ~1e-2 relative
tolerance. `sextant_fetch_payload_row` returns `-2` for missing/deleted
rows (matching `sextant_fetch_vector_row`), and `0` for live rows with
an empty payload or on payload-less indexes.

## Introspection

`sextant_index_dim`, `sextant_index_uuid` (32 hex chars),
`sextant_index_count` (logical rows, O(1) from the manifest),
`sextant_index_live_count` (manifest n_vectors, rows indexed not leaf
slots), `sextant_index_code_size` (bytes/vector), `sextant_index_metric`,
`sextant_index_filter_col_count`, `sextant_index_filter_col(i, ...)`,
`sextant_index_has_payload` (`1` if payload-bearing, `0` otherwise).

## Thread pool & scheduler

```c
sextant_scan_pool_set_threads(8);   // process-wide scan pool; 0 = hw_concurrency
uint32_t n = sextant_scan_pool_threads();
```

The optional request scheduler batches single-query arrivals into
`search_batch` windows: `sextant_scheduler_create(index, cfg, ...)`,
thread-safe `sextant_scheduler_submit` (blocks until the window is
swept; per-request k/preds/max_delay_us/probe_fraction),
`sextant_scheduler_stats` (delta snapshot, counters reset), and
`sextant_scheduler_stop` (drains and frees; the index must outlive it).

## Mutation (single-writer)

```c
void* rw = sextant_open_index_rw(path, err, sizeof err);
sextant_insert_batch(rw, vecs, n, err, sizeof err);
sextant_insert_batch_filtered(rw, vecs, n, filter_values, filter_nulls,
                              err, sizeof err);
sextant_insert_batch_payload(rw, vecs, n, filter_values, filter_nulls,
                             payload_offsets, payload_data, err, sizeof err);
sextant_delete_batch(rw, row_ids, n, err, sizeof err);
sextant_vacuum(rw, err, sizeof err);
sextant_close_index(rw);
```

- **Single-writer contract:** one rw handle per index; never search a
  handle a mutation is running against; let a mutation fully return
  before the next search or mutation. Readers use separate read-only
  handles.
- `sextant_insert_batch` assigns row ids sequentially; leaves over
  2×leaf_capacity split. Plain inserts reject filter columns and
  payloads: indexes with filter columns require
  `sextant_insert_batch_filtered` (or `sextant_insert_batch_payload`),
  and indexes with payloads require `sextant_insert_batch_payload` (same
  value and offset conventions as `sextant_build_push_validity`).
- `sextant_delete_batch` skips not-found ids and compacts codes, filter
  values, and payload blobs eagerly; `sextant_vacuum` repairs filter
  summaries only.

Details: [06 — Mutation](06-mutation.md).
