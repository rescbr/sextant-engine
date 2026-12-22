# AGENTS.md

Guidance for coding agents (and humans in a hurry) working in this repo.

## What this is

Sextant engine: a streaming-built, single-file hierarchical IVF tree for
ANN vector search (see `src/tree/`). C++20, meson build, x86-64-v3+ SIMD
(AVX-512/VNNI kernels; build with `-Dcpu_arch=x86-64-v3` or better).
Ships as a library + CLI (`tools/sextant`), consumed from SQL by the
sibling `sextant-duckdb` extension (statically linked via
`include/sextant/sextant_c.h`).

## Build & test

```sh
./bootstrap.sh                    # submodules (carquet, numkong)
meson setup build-x86 -Dcpu_arch=x86-64-v3   # release
ninja -C build-x86
meson test -C build-x86           # 24 suites, run sequentially
# ASAN/UBSAN debug build:
meson setup build-dbg -Dbuildtype=debug -Db_sanitize=address,undefined
MALLOC_PERTURB_=213 meson test -C build-dbg
```

Verification standard: BOTH the release and the ASAN suite must pass
before a change is considered done. Suites are CPU-heavy at the tail
(`test_tree_insert_delete`, `test_quantizer_families`) — expect ~25 min
release, ~15 min ASAN under perturbation.

## On-disk format contract

The tree manifest format is **v2** (`kManifestFormatVersion` in
`src/tree/tree_manifest.cpp`). Parsing accepts only v2 and fails loudly
on anything else — there is no legacy support, by doctrine. v2 added the
numeric-bloom section to filter summaries
(`docs/filter-summary-freshness-design.md`), growing `summary_size()` and
every extent that embeds summaries. If you change the manifest or any
on-disk layout, bump the version and expect every
existing tree (including the DuckDB extension's committed fixture
`test/data/small.tree` in sextant-duckdb) to require a rebuild.

## Conventions

- Errors: throw `sextant::Error` with an `ErrorCode`; user-facing text
  states what failed and what to do (see existing open/deserialize paths).
- Benchmarks use the rules in `docs/BENCHMARK_RULES.md` (cold-path
  discipline: kernel caches dropped, ZFS synced). Datasets:
  `docs/benchmark_datasets.md`. Raw benchmark outputs are NOT in the
  repo — don't commit them.
- Historical context: several docs are marked "historical (flat-engine
  era)" — they explain live code, read them for rationale, don't cite
  their numbers as current.
- No CI. Tests are the contract; run them.
- **SIMD placement.** All SIMD intrinsics (`<immintrin.h>`, `<arm_neon.h>`,
  `<arm_sve.h>`, vector types) live under `src/simd/`. Each kernel family has an
  API header with no intrinsics, and one implementation file per architecture in
  `src/simd/x86_64/`, `src/simd/aarch64/` (`.impl.hpp`, included by the API
  header) plus a portable scalar twin in `src/simd/scalar/` that serves as
  fallback and test oracle. Implementations are included, not separately
  compiled: LTO is off, and the hot kernels are called per row. Non-SIMD code
  calls the `sextant::simd::` API or the coder wrappers in `coder_util.hpp`;
  it never contains intrinsics. The only exception is a TU that needs its own
  `-march` (currently `sve2_kernels.cpp`). Every new or changed kernel is
  microbenched against its scalar twin (odd and even block counts, varied
  nibbles) before any end-to-end run.
  Gate: `git grep -nE '#include\s*[<"](immintrin|x?mmintrin|emmintrin|nmmintrin|avx[0-9a-z]*intrin|arm_neon|arm_sve)\.h' -- src ':!src/simd'`
  must return nothing.

## Gotchas

- `meson test` output interleaves suite logs; failures go to
  `build-*/meson-logs/testlog.txt`.
- The superblock keeps two copies; `fsck` (CLI) validates a tree file if
  you suspect corruption during index work.
- Wrap builds (`subprojects/`) are fetched at setup — a stale
  `subprojects/packagecache/` causes confusing meson failures; delete it.
