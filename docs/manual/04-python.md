# 04 — Python client

The `sextant-python` package (sibling repo `../sextant-python`) is a
ctypes binding over `libsextant_c.so` (`sextant_c.h` ABI). numpy in,
numpy out.

## Install / library loading

```sh
pip install ./sextant-python        # or: pip install -e ./sextant-python
```

The engine library is resolved in order: the `SEXTANT_LIB` env var (full
path to `libsextant_c.so`), a bundled `sextant_python/lib/libsextant_c.so`,
then a system-wide `libsextant_c`. Build it with
`meson setup build-capi --native-file clang.ini -Dcapi_shared=true &&
ninja -C build-capi` and point `SEXTANT_LIB` at
`build-capi/libsextant_c.so`.

## Build and search

```python
import numpy as np
from sextant_python import SextantIndex
from sextant_python.filters import Filter
from sextant_python.options import SearchOptions

vecs = np.random.rand(100_000, 128).astype(np.float32)
idx = SextantIndex.build(
    vecs,
    filter_cols={"lang": ["en", "de", "it"],        # String column
                 "year": np.arange(100_000, dtype=np.int32),
                 "tags": [["a"], ["b", "c"], ...]},  # Set column
    payload=[b"doc 0", b"doc 1", ...],           # optional per-row blobs
    opts=None,                                   # optional BuildOptions
    path="index.tree",                           # default: temp file
)

hits = idx.search(query_vec, k=10)                # -> [Hit(row_id, distance)]
hits = idx.search(query_vec, k=10,
                  where=[Filter("year") == 2020, Filter("tags").contains("a")])
batch = idx.search(Q, k=10)                       # (m, dim) -> per-query lists

blob  = idx.fetch_payload(42)                     # -> bytes
vec   = idx.fetch_vector(42)                      # -> np.float32 (dim,), lossy
```

Results carry unique row_ids ordered by (distance asc, row_id desc on
exact ties). `distance` is squared L2 (or inner product with
`metric="ip"`). Predicates (`Filter`) mirror the C ABI ops; batch
searches share one conjunct list.

## Mutation

```python
rw = SextantIndex.open("index.tree", writable=True)   # single-writer
rw.insert(new_vecs, filter_cols=..., filter_nulls=...)  # rows over
                                                        # 2x leaf_capacity split
rw.insert(new_vecs)                                     # filterless indexes
rw.delete([7, 9, 100])                                  # skip not-found
rw.vacuum()                                             # repair filter summaries
rw.rebuild(vecs, filter_cols=..., payload=...)          # fresh index
rw.close()
```

Lifecycle semantics (single-writer, eager compaction, verbatim plane
carry) are the C ABI's — see [03 — C API](03-c-api.md) and
[06 — Mutation](06-mutation.md).

## Introspection & threads

Properties: `dim`, `count`, `uuid`, `metric`, `code_size`, `path`,
`columns` (name -> type). `SextantIndex.threads` gets/sets the
process-wide scan pool; module-level `set_threads(n)` / `get_threads()`
also exist. Context-manager (`with SextantIndex.open(...) as idx:`) and
best-effort `__del__` close the handle.
