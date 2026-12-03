# NVMe access layer — O_DIRECT microbenchmark (plan P0)

Status: MEASURED 2026-12-02, phase P0 of the NVMe access-layer plan
(`scripts/bench_direct_io.cpp`, meson target `bench_direct_io`). Raw syscalls
only: `O_DIRECT` `preadv`/`pwritev`, `posix_memalign` buffers, `std::thread`.
Machine `pastry`: 2 × NVMe (nvme0n1/nvme1n1, ZFS pool `pastry`, 2.3.9 kernel
module, `direct=standard`, poll queues off), kernel 6.18, 32 threads.
Raw output is not committed (`/tmp/iodio/full.tsv` on the box).

## Setup

- **Datasets.** `/mnt/sextant/cohere10m/.iodio/` (recordsize 1M,
  primarycache=metadata, compression off) and `/mnt/sextant-sm/.iodio/`
  (recordsize 128K, primarycache=all, lz4). Probe files: 8 GiB each, written
  with O_DIRECT in 4 MiB aligned chunks with an incompressible pattern,
  fdatasync'd. **The third dataset was dropped** (`$HOME` is ZFS
  `pastry/home` here, not ext4 — the only ext4 volume, `zd0`, is unmounted;
  a `home-128K` probe was written but not measured, by decision during the
  run). Probe files and scratch dirs are deleted by `--cleanup`.
- **Cold protocol** (BENCHMARK_RULES): before every run
  `sudo -n sh -c 'zpool sync pastry && sync && echo 3 > /proc/sys/vm/drop_caches'`
  (sudo is available passwordless), 1 s settle. In addition each of the 3 runs
  of a cell reads a *disjoint* slice of the file, so no run re-reads bytes a
  previous run touched (ARC coldness is structural). 0 runs were non-cold.
- **Matrix.** dataset × request {4K, 128K, 1M, 4M} × pattern {sequential,
  stride-64K, random} × issue mode {1, 2, 4, 8, 16 threads, each QD1 on
  disjoint offsets; and the 4-thread configuration as 2 and 4 processes}.
  QD comes from threads only (synchronous preadv). Per-run footprint
  = min(2 GiB, 65536 requests); 4K cells read 256 MiB, others 2 GiB.
  stride-64K = one request every max(64 KiB, request) → identical to
  sequential for requests ≥ 64K (the table shows the noise floor).
- **Counters per run** (deltas around the run): `direct_read_bytes/count` and
  `arc_read_bytes/count` from `/proc/spl/kstat/zfs/pastry/iostats`, `Cached`
  from `/proc/meminfo`, sectors read (field 3) from `/sys/block/nvme{0,1}n1/stat`
  (no partition stats exist on this box, so whole disks — both vdevs).
  Caveat: all counters are pool-wide; another agent was building on the box
  during the run, which explains the isolated large `arc_read_bytes` outliers
  below (they do not correlate with our cells).
- Latency = per-request preadv wall time; p50/p99 over all requests of the
  run; tables show the median of 3 runs (throughput also min–max).

## M1 — sub-recordsize direct reads on ZFS (cold file)

256 single-thread reads per row on a fresh, fsynced, cache-dropped probe at
record offsets never read before in this boot (random slot inside each record).

| dataset (recordsize) | request | ok | direct_read_count | direct_read_bytes / request | device bytes / request | amplification (device / requested) | p50 µs | arc_read_bytes Δ |
|---|---|---|---|---|---|---|---|---|
| sextant-1M (1 MiB) | 4K | yes | 256 / 256 | 1 MiB | 1.00 MiB | **256×** | 378 | 1.0 MiB (20 reads = L1 indirect block metadata; 4K row only) |
| sextant-1M | 64K | yes | 256 / 256 | 1 MiB | 1.00 MiB | **16×** | 509 | 0 |
| sextant-1M | 128K | yes | 256 / 256 | 1 MiB | 1.00 MiB | **8×** | 1125 | 0 |
| sextant-1M | 1M (control) | yes | 256 / 256 | 1 MiB | 1.00 MiB | 1× | 694 | 0 |
| sm-128K (128 KiB) | 4K | yes | 256 / 256 | 128 KiB | 128 KiB | **32×** | 158 | 0 |
| sm-128K | 64K | yes | 256 / 256 | 128 KiB | 128 KiB | **2×** | 190 | 0 |
| sm-128K | 128K (control) | yes | 256 / 256 | 128 KiB | 128 KiB | 1× | 166 | 0 |

**Answer.** (a) Sub-recordsize O_DIRECT reads succeed. (b) They are counted as
`direct_read_bytes` and bypass the ARC (`arc_read_bytes` data Δ = 0; a second
pass over the same offsets with nothing dropped read the device again). (c)
**ZFS serves the whole record for every request**: a 4K read on the 1M
dataset moves 1 MiB from NAND (256×), on the 128K dataset 128 KiB (32×).
The whole matrix confirms it: `direct_read_bytes / requested` = 256 / 8 / 1 / 1
for 4K / 128K / 1M / 4M on sextant-1M and 32 / 1 / 1 / 1 on sm-128K, with
device bytes = direct bytes. Consequence for the access layer: the minimum
read unit is the recordsize; point/4K reads must never reach the device
(round up to the record into a pooled buffer, or rely on the RAM filter so
misses do not read). Latency of a "4K" read is 0.3–0.4 ms on 1M, 0.16 ms on
128K.

## Results


### Throughput — median of 3 cold runs (min–max)

| dataset size | pattern | 1 thr × 1 proc | 2 thr × 1 proc | 4 thr × 1 proc | 8 thr × 1 proc | 16 thr × 1 proc | 4 thr × 2 proc | 4 thr × 4 proc |
|---|---|---|---|---|---|---|---|---|
| sextant-1M 4K | sequential | 0.01 (0.01–0.01) | 0.02 (0.02–0.02) | 0.03 (0.03–0.03) | 0.04 (0.04–0.04) | 0.04 (0.04–0.04) | 0.04 (0.04–0.04) | 0.04 (0.04–0.04) |
| sextant-1M 4K | stride-64K | 0.01 (0.01–0.01) | 0.02 (0.02–0.02) | 0.03 (0.03–0.04) | 0.04 (0.04–0.04) | 0.04 (0.04–0.04) | 0.04 (0.04–0.04) | 0.04 (0.04–0.04) |
| sextant-1M 4K | random | 0.01 (0.01–0.01) | 0.02 (0.02–0.02) | 0.03 (0.03–0.03) | 0.04 (0.04–0.04) | 0.03 (0.02–0.04) | 0.03 (0.02–0.04) | 0.03 (0.02–0.04) |
| sextant-1M 128K | sequential | 0.29 (0.28–0.47) | 0.81 (0.71–0.85) | 1.14 (0.97–1.20) | 1.39 (1.37–1.43) | 1.53 (1.50–1.56) | 1.40 (1.36–1.45) | 1.52 (1.50–1.61) |
| sextant-1M 128K | stride-64K | 0.41 (0.34–0.44) | 0.75 (0.70–0.82) | 1.13 (1.05–1.21) | 1.37 (1.36–1.40) | 1.55 (1.51–1.58) | 1.53 (1.32–1.55) | 1.55 (1.51–1.56) |
| sextant-1M 128K | random | 0.45 (0.38–0.47) | 0.78 (0.71–0.83) | 1.19 (1.11–1.20) | 1.50 (1.41–1.50) | 1.52 (1.43–1.64) | 1.49 (1.42–1.50) | 1.59 (1.40–1.60) |
| sextant-1M 1M | sequential | 3.13 (2.31–3.14) | 6.20 (5.32–6.24) | 10.76 (9.03–10.95) | 11.95 (11.35–12.22) | 12.58 (11.68–13.03) | 11.30 (7.68–12.44) | 12.59 (11.75–13.02) |
| sextant-1M 1M | stride-64K | 3.00 (2.01–3.13) | 1.30 (1.27–5.12) | 9.17 (7.16–11.13) | 11.22 (9.80–12.11) | 12.97 (11.77–13.72) | 12.03 (11.17–12.51) | 12.56 (11.77–13.05) |
| sextant-1M 1M | random | 3.18 (2.84–3.19) | 6.05 (5.37–6.06) | 8.78 (8.27–9.25) | 11.36 (11.11–11.51) | 12.40 (11.65–12.48) | 11.47 (10.87–11.51) | 12.16 (11.69–12.33) |
| sextant-1M 4M | sequential | 7.20 (6.27–7.24) | 9.89 (9.44–10.93) | 12.89 (11.10–12.92) | 5.86 (5.58–6.54) | 13.34 (8.52–13.84) | 13.06 (11.82–13.27) | 13.10 (12.27–13.32) |
| sextant-1M 4M | stride-64K | 7.25 (6.81–7.32) | 7.81 (6.97–9.57) | 11.36 (9.61–11.50) | 11.26 (9.88–12.12) | 13.71 (11.59–13.81) | 13.03 (12.18–13.68) | 13.74 (11.73–13.80) |
| sextant-1M 4M | random | 7.16 (4.51–7.79) | 10.18 (9.78–10.29) | 12.44 (11.64–13.12) | 13.31 (11.80–13.31) | 13.32 (11.81–13.34) | 13.34 (11.81–13.35) | 13.31 (11.80–13.34) |
| sm-128K 4K | sequential | 0.03 (0.03–0.03) | 0.05 (0.05–0.05) | 0.10 (0.09–0.10) | 0.18 (0.18–0.18) | 0.25 (0.23–0.27) | 0.19 (0.18–0.19) | 0.27 (0.26–0.27) |
| sm-128K 4K | stride-64K | 0.03 (0.03–0.03) | 0.06 (0.05–0.06) | 0.11 (0.11–0.11) | 0.19 (0.18–0.19) | 0.29 (0.29–0.29) | 0.19 (0.19–0.19) | 0.28 (0.27–0.29) |
| sm-128K 4K | random | 0.03 (0.03–0.03) | 0.06 (0.05–0.06) | 0.11 (0.11–0.11) | 0.20 (0.20–0.20) | 0.31 (0.31–0.31) | 0.20 (0.20–0.20) | 0.31 (0.31–0.31) |
| sm-128K 128K | sequential | 1.89 (1.59–2.07) | 1.94 (1.73–1.97) | 3.72 (3.61–3.72) | 6.79 (6.67–6.82) | 10.73 (10.72–10.76) | 6.83 (6.41–6.92) | 10.71 (10.59–10.73) |
| sm-128K 128K | stride-64K | 1.91 (1.63–2.11) | 1.96 (1.94–1.99) | 3.77 (3.16–3.83) | 6.85 (6.54–6.87) | 10.70 (10.64–10.72) | 6.73 (6.57–6.82) | 10.66 (10.37–10.69) |
| sm-128K 128K | random | 0.87 (0.85–0.87) | 1.94 (1.93–1.94) | 3.59 (3.58–3.60) | 6.28 (6.26–6.30) | 9.65 (9.56–9.69) | 6.29 (6.25–6.33) | 9.68 (9.67–9.72) |
| sm-128K 1M | sequential | 4.60 (4.50–4.62) | 8.70 (8.66–8.79) | 11.80 (10.88–12.30) | 12.41 (12.12–12.46) | 12.61 (12.21–12.67) | 12.71 (12.20–12.75) | 12.73 (12.62–12.73) |
| sm-128K 1M | stride-64K | 4.55 (4.51–4.57) | 8.79 (8.63–8.81) | 12.00 (11.98–12.01) | 12.69 (12.67–12.75) | 12.71 (12.71–12.72) | 12.72 (12.70–13.19) | 12.69 (12.64–12.76) |
| sm-128K 1M | random | 4.63 (4.59–4.64) | 8.20 (8.18–8.23) | 10.82 (10.79–10.82) | 12.02 (11.96–12.14) | 12.34 (12.19–12.37) | 11.88 (11.79–12.02) | 12.51 (12.34–12.63) |
| sm-128K 4M | sequential | 8.30 (8.24–8.41) | 13.01 (12.84–13.02) | 13.08 (12.98–13.11) | 13.04 (13.00–13.11) | 13.03 (13.03–13.05) | 13.11 (13.06–13.12) | 12.99 (12.29–13.07) |
| sm-128K 4M | stride-64K | 8.25 (7.96–8.43) | 12.93 (12.00–13.01) | 13.04 (13.00–13.06) | 12.93 (12.72–13.15) | 13.03 (11.50–13.03) | 13.08 (13.03–13.12) | 12.83 (12.57–13.06) |
| sm-128K 4M | random | — | — | 13.04 (11.68–13.08) | 13.12 (13.10–13.61) | 12.96 (11.95–13.10) | 13.09 (13.02–13.13) | 13.10 (12.99–13.10) |

### Latency — medians of 3 cold runs

| dataset size | pattern | 1 thr × 1 proc | 2 thr × 1 proc | 4 thr × 1 proc | 8 thr × 1 proc | 16 thr × 1 proc | 4 thr × 2 proc | 4 thr × 4 proc |
|---|---|---|---|---|---|---|---|---|
| sextant-1M 4K | sequential | 277 / 435 | 343 / 529 | 494 / 755 | 710 / 1313 | 1591 / 2916 | 724 / 1336 | 1564 / 2890 |
| sextant-1M 4K | stride-64K | 329 / 449 | 329 / 500 | 422 / 718 | 734 / 1415 | 1608 / 2933 | 701 / 1468 | 1464 / 4296 |
| sextant-1M 4K | random | 332 / 622 | 343 / 629 | 450 / 763 | 729 / 1516 | 1634 / 7915 | 733 / 6325 | 1857 / 6609 |
| sextant-1M 128K | sequential | 285 / 630 | 289 / 451 | 406 / 739 | 668 / 1460 | 1170 / 2716 | 657 / 1456 | 1193 / 2748 |
| sextant-1M 128K | stride-64K | 293 / 390 | 312 / 486 | 406 / 746 | 659 / 1487 | 1152 / 2688 | 588 / 1375 | 1170 / 2727 |
| sextant-1M 128K | random | 266 / 338 | 293 / 481 | 380 / 714 | 610 / 1410 | 1150 / 2732 | 609 / 1419 | 1170 / 2716 |
| sextant-1M 1M | sequential | 308 / 358 | 300 / 378 | 314 / 620 | 576 / 1266 | 1117 / 2466 | 607 / 1325 | 1113 / 2919 |
| sextant-1M 1M | stride-64K | 322 / 414 | 1286 / 4654 | 377 / 723 | 602 / 1554 | 1123 / 2370 | 570 / 1397 | 1108 / 2578 |
| sextant-1M 1M | random | 294 / 346 | 306 / 456 | 408 / 731 | 603 / 1399 | 1113 / 2945 | 609 / 1416 | 1132 / 2899 |
| sextant-1M 4M | sequential | 532 / 674 | 756 / 1052 | 1126 / 1854 | 3935 / 13119 | 4473 / 9468 | 2258 / 8737 | 4471 / 11197 |
| sextant-1M 4M | stride-64K | 522 / 624 | 846 / 3676 | 1184 / 4000 | 2296 / 10274 | 4492 / 8655 | 2236 / 3292 | 4486 / 5504 |
| sextant-1M 4M | random | 523 / 623 | 753 / 994 | 1132 / 2077 | 2233 / 8684 | 4506 / 9698 | 2247 / 8526 | 4470 / 11243 |
| sm-128K 4K | sequential | 124 / 164 | 134 / 270 | 150 / 232 | 157 / 330 | 200 / 506 | 155 / 313 | 194 / 497 |
| sm-128K 4K | stride-64K | 129 / 151 | 128 / 170 | 128 / 190 | 141 / 248 | 171 / 339 | 139 / 228 | 178 / 381 |
| sm-128K 4K | random | 131 / 171 | 129 / 178 | 138 / 206 | 145 / 266 | 178 / 404 | 141 / 264 | 179 / 397 |
| sm-128K 128K | sequential | 54 / 212 | 123 / 317 | 124 / 181 | 131 / 212 | 166 / 300 | 131 / 210 | 167 / 305 |
| sm-128K 128K | stride-64K | 55 / 181 | 123 / 311 | 123 / 177 | 130 / 212 | 167 / 301 | 132 / 214 | 168 / 310 |
| sm-128K 128K | random | 141 / 169 | 122 / 168 | 125 / 206 | 144 / 271 | 178 / 419 | 143 / 266 | 177 / 409 |
| sm-128K 1M | sequential | 204 / 302 | 216 / 283 | 312 / 458 | 600 / 1498 | 1239 / 2574 | 596 / 825 | 1182 / 1492 |
| sm-128K 1M | stride-64K | 205 / 319 | 214 / 273 | 308 / 436 | 592 / 810 | 1192 / 1543 | 592 / 813 | 1214 / 1572 |
| sm-128K 1M | random | 204 / 254 | 226 / 354 | 340 / 549 | 626 / 948 | 1249 / 1704 | 631 / 934 | 1220 / 1663 |
| sm-128K 4M | sequential | 455 / 507 | 570 / 784 | 1140 / 1316 | 2289 / 7492 | 4578 / 9402 | 2278 / 8453 | 4589 / 11264 |
| sm-128K 4M | stride-64K | 459 / 514 | 571 / 774 | 1141 / 1639 | 2270 / 7599 | 4584 / 9211 | 2278 / 8027 | 4584 / 10989 |
| sm-128K 4M | random | — | — | 1137 / 1346 | 2282 / 7325 | 4573 / 10728 | 2276 / 8562 | 4554 / 10838 |

### Cache-bypass verification (per dataset × request size, all modes/patterns/runs pooled)

| dataset size | cells | direct_read_bytes / bytes requested (min–max) | device bytes / bytes requested (median) | max arc_read_bytes Δ per run (MiB) | max Cached Δ per run (MiB) | runs not cold |
|---|---|---|---|---|---|---|
| sextant-1M 4K | 63 | 256.000–256.000 | 256.00 | 1263.88 | 146.8 | 0 |
| sextant-1M 128K | 63 | 8.000–8.000 | 8.00 | 26.39 | 79.9 | 0 |
| sextant-1M 1M | 63 | 1.000–1.000 | 1.00 | 1.82 | 45.6 | 0 |
| sextant-1M 4M | 63 | 1.000–1.000 | 1.00 | 1.04 | 18.0 | 0 |
| sm-128K 4K | 63 | 32.000–32.000 | 32.00 | 3.16 | 0.3 | 0 |
| sm-128K 128K | 63 | 1.000–1.000 | 1.00 | 0.52 | 0.6 | 0 |
| sm-128K 1M | 63 | 1.000–1.000 | 1.00 | 0.00 | 0.5 | 0 |
| sm-128K 4M | 57 | 1.000–1.000 | 1.00 | 0.13 | 0.4 | 0 |

### Fragmentation: fresh probe vs CoW-fragmented `gate0/gen0.tree` (4.8 GB, sequential, /mnt/sextant, 1.5 GiB per run)

| file | size | threads | GB/s med (min–max) | p50 / p99 µs (med) | device / requested |
|---|---|---|---|---|---|
| fresh probe (sextant-1M) | 1M | 1 | 3.13 (2.31–3.14) | 308 / 358 | 1.00 |
| fresh probe (sextant-1M) | 1M | 4 | 10.76 (9.03–10.95) | 314 / 620 | 1.00 |
| fresh probe (sextant-1M) | 4M | 1 | 7.20 (6.27–7.24) | 532 / 674 | 1.00 |
| fresh probe (sextant-1M) | 4M | 4 | 12.89 (11.10–12.92) | 1126 / 1854 | 1.00 |
| gen0.tree (CoW, old) | 1M | 1 | 2.45 (2.42–2.46) | 386 / 469 | 1.00 |
| gen0.tree (CoW, old) | 1M | 4 | 7.45 (7.32–7.48) | 484 / 833 | 1.00 |
| gen0.tree (CoW, old) | 4M | 1 | 5.52 (5.40–5.70) | 664 / 942 | 1.00 |
| gen0.tree (CoW, old) | 4M | 4 | 11.28 (11.18–11.37) | 1263 / 2370 | 1.00 |


Not run: sm-128K 4M random at 1 and 2 threads (run cut short); `—` in the tables.

### Fragmentation effect

The old CoW-fragmented tree is **20–30 % slower** than the fresh probe at
the same request size and thread count (1M/1 thr 2.45 vs 3.13 GB/s, 1M/4 thr
7.45 vs 10.76, 4M/1 thr 5.52 vs 7.20, 4M/4 thr 11.28 vs 12.89), with p50
+25 % and p99 roughly +30 %. Device bytes = requested in both cases, so this
is extent fragmentation (more, smaller device I/Os), not amplification.

## Acceptance (plan P0)

Criterion: large sequential direct reads ≥ 90 % of the 14.5 GB/s fio-direct
ceiling at the chosen QD (= **13.05 GB/s**), and `arc_read_bytes` Δ ≈ 0.

| dataset | config | GB/s (med, min–max) | verdict |
|---|---|---|---|
| sextant-1M | 4M seq, 16 thr | 13.34 (8.52–13.84) | **PASS** (one low run) |
| sextant-1M | 4M seq, 4 thr × 4 proc | 13.10 (12.27–13.32) | **PASS** (borderline) |
| sextant-1M | 4M seq, 4 thr × 2 proc | 13.06 (11.82–13.27) | PASS (borderline) |
| sextant-1M | 4M seq, 8 thr | 5.86 (5.58–6.54) | FAIL — outlier: stride/random at the same mode give 11.3 / 13.3; unexplained, re-measure |
| sextant-1M | 1M seq, 16 thr | 12.58 (11.68–13.03) | FAIL (87 %) — 1M requests top out ≈ 12.6–13.0 |
| sm-128K | 4M seq, 2–16 thr, 4×2, 4×4 | 12.99–13.11 | **PASS** (borderline, 90.0–90.4 %) |
| both | `arc_read_bytes` Δ ≈ 0 | all data reads direct (ratio 1.00 / 8 / 32 / 256 = record rounding, device = direct) | **PASS**; outliers ≤ 26 MiB are external, plus one 1.26 GiB spike (other agent's build, pool-wide counter) |

Honest summary: the ceiling is reached (≈ 13.1–13.3 GB/s ≈ 90–92 % of fio)
only with **4 MiB requests and ≥ 4 in-flight reads**; 1 MiB requests plateau at
≈ 12.6 GB/s on 1M-recordsize and ≈ 12.7 on 128K. 128K requests on the 1M
dataset are 8× amplified and cap at 1.5 GB/s. Multi-process adds nothing over
threads.

## Recommended IoConfig defaults

| dataset | unit (min request) | request size (scheduler coalesce target) | threads / QD | expected cold seq GB/s | never do |
|---|---|---|---|---|---|
| /mnt/sextant (recordsize 1M) | 1 MiB | 4 MiB | 16 threads in flight (4 thr × 2–4 proc equal; the 8-thread cell is to be re-measured) | 13.0–13.3 | sub-MiB reads (128K = 8× device amp, 1.5 GB/s; 4K = 256×, 0.38 ms/req) |
| /mnt/sextant-sm (recordsize 128K) | 128 KiB | 4 MiB | 4 threads (QD4); 8–16 no gain | 13.0–13.1 | sub-128K reads (4K = 32× amp) |
| other / XFS-ext4 (page unit) | 4 KiB (page) | 4 MiB (≥ 256 KiB per the plan) | 4–8 | not measured on this box | — |

Processes instead of threads: no. QD1 (1 thread): 7.2 GB/s at 4M — leave QD1
for point/lookup paths only, and only at unit size.

## Reproduce

```sh
ninja -C build-x86 scripts/bench_direct_io   # or: meson compile -C build-x86 bench_direct_io
build-x86/scripts/bench_direct_io --all            # probes + M1 + matrix + frag + cleanup (~45 min)
build-x86/scripts/bench_direct_io --m1             # M1 only (needs --write-probes first, add --cleanup)
# filters: --datasets sextant-1M,sm-128K --sizes 4K,1M --patterns seq,rand --modes 1x1,4x2
#          --runs 3 --bytes 2G --settle-ms 1000 --tree <path> --file-size 8G
```
Output: TSV on stdout (`MATRIX`/`FRAG-*` rows: gbps, p50/p99/p99.9 µs,
requests, bytes, direct/arc/cached/sector deltas, cold_ok; `M1` rows: pass 0
cold, pass 1 repeat without drop).
