# 01 — Getting started

## Prerequisites

- **clang** — the build hard-errors on GCC (`float16_t` maps to `__fp16`
  on x86 clang; ARM NEON typing diverges). C++23, Meson, Ninja.
- **Hardware fp16** — F16C on x86, fp16 arithmetic on ARM. The SIMD tier
  is auto-detected at configure time (AVX-512+VNNI / AVX2 / NEON
  DotProd+i8mm / SVE2).
- **Linux** for throughput measurement. macOS is a development/validation
  platform only (`F_NOCACHE` is advisory there, so the kernel page cache
  masks true SSD behavior).

## Build

```sh
./bootstrap.sh                                       # submodules + prereq checks
meson setup build --native-file clang.ini            # or: CC=clang CXX=clang++
ninja -C build
meson test -C build                                  # gtest suites, sequential
```

Build variants:

```sh
# C ABI shared library (libsextant_c.so) — what the Python client loads
meson setup build-capi --native-file clang.ini -Dcapi_shared=true
ninja -C build-capi

# Sanitizer build (ASan + UBSan, debug)
meson setup build-asan --native-file clang.ini \
    -Db_sanitize=address,undefined
ninja -C build-asan
```

Useful options: `-Dtests=enabled` (default), `-Dbenchmarks=disabled`
(default), `-Dcpu_arch=x86-64-v3` or better for the release SIMD tier.
A stale `subprojects/packagecache/` causes confusing meson failures —
delete it. No CI; the test suites are the contract. Failures land in
`build*/meson-logs/testlog.txt`.

## Fixtures

`datasets/` ships runnable fixtures — `mini10k` and `mini20k`, each with
`base`/`query` `.fbin` vectors and a `.gtmm` ground-truth file:

```
datasets/mini10k_base.fbin    datasets/mini10k_query.fbin    datasets/mini10k_gt.gtmm
datasets/mini20k_base.fbin    datasets/mini20k_query.fbin    datasets/mini20k_gt.gtmm
```

`.fbin` format: little-endian `[uint32 n][uint32 dim][n × dim × float32]`.
Real corpora (cohere10m, dbpedia, CulturaX) are documented in
[docs/benchmark_datasets.md](../benchmark_datasets.md).

## First build + search

```sh
./build/tools/sextant build-tree --input datasets/mini10k_base.fbin \
    --index mini.tree

./build/tools/sextant tree-search --index mini.tree \
    --query datasets/mini10k_query.fbin \
    --ground-truth datasets/mini10k_gt.gtmm
```

`tree-search` prints recall@10 when `--ground-truth` is given. The main
throughput/recall dial is `--probe-fraction`; see
[02 — CLI](02-cli.md) and [07 — Performance](07-performance.md).

Next: drive the same index from code via the [C API](03-c-api.md) or the
[Python client](04-python.md).
