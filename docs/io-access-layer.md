# I/O access layer (`src/io/`, namespace `sextant::io`)

Status: P1 built and unit-tested; P2 WIRED (2026-12-02): the tree search /
decode path, the gate-0c tools and the fbin readers read tree and fbin files
ONLY through this layer — nothing mmaps them any more (see "As wired").

Mandate: program I/O skips the page cache and the ZFS ARC. Every data byte is
DMA'd into engine-owned aligned memory. There is **no mmap anywhere in
`src/io/`** and the layer offers none.

## Design as built

```
caller ──submit(span<ReadReq>)──▶ Engine (owns every syscall)
          reap(max, span<ReadDone>)      │
          wait_all()                     ├─ scheduler (pure): validate → coalesce → offset order → QD cap
                                      │
                                      ├─ DirectFile: O_RDONLY/O_RDWR | O_DIRECT, fstat, fdatasync
                                      ├─ BufferPool: aligned Bufs, classes k × unit, deferred free
                                      ├─ IoStats: bytes / latency histogram / in-flight
                                      └─ ZfsIoSampler: direct_read_bytes vs arc_read_bytes, Cached
```

* **Engine owns all syscalls.** Nothing above calls pread/pwrite/mmap/fadvise/
  fsync/io_uring. The interface is async-shaped (`submit`/`reap`/`wait_all`)
  so an io_uring engine can slot in without caller changes.
* **One engine implementation: `SyncPreadEngine`.** A run is one syscall
  issued on the thread that submitted it. Queue depth = number of submitting
  threads (each thread is its own *group* and reaps only its own work).
* **Scheduler is pure** (`scheduler.cpp`, no syscalls): validates the
  contract, sorts by offset, merges adjacent/nearby ranges into runs, and the
  engine stops issuing while `max_in_flight` completed runs await `reap()`
  (no eager over-issue).
* **Buffers are the only memory that holds file bytes.** `Buf` is a
  refcounted handle over page-aligned pool memory; a copy is a pin. The
  engine cache budget is therefore the true budget.

### Kernel finding: gappy `preadv` on ZFS returns wrong pages

Verified on this box (kernel 6.18, zfs-kmod 2.3.9, `direct=standard`): an
O_DIRECT `preadv` whose iovecs are *not adjacent* (there is a gap between
them) fills the iovecs as if the file range were contiguous — iovec 1 gets
the page right after iovec 0's end, not the one at its own offset. Adjacent
iovecs are correct. The engine therefore issues:

* **contiguous runs** → one `preadv` straight into the destination `Buf`s;
* **runs with gaps** (`coalesce_gap > 0`) → one `pread` of the whole span
  into a pooled scratch `Buf`, then one memcpy per request. The gap bytes are
  over-read and counted in `IoStatsSnapshot::over_read_bytes`.
  `coalesce_gap = 0` disables this (adjacent merging only).

Regression test: `IoEngineSync.GappyRunIsOneSyscallAndDeliversRightPages`.

## File map (one responsibility each)

| File | Responsibility |
|---|---|
| `io_config.hpp` | `IoConfig`: engine choice, `unit_override`, `max_in_flight`, `coalesce_gap`, `pool_bytes`, IOPOLL mode, `zfs_pool`, `zfs_default_unit` |
| `io_error.{hpp,cpp}` | `os_error()` → `ErrorCode::IoError` with errno text; `align_error()` → `InvalidParam` |
| `aligned_alloc.{hpp,cpp}` | `page_size()`, `aligned_alloc/free`, move-only `AlignedBuf` (revived from `storage/direct_io.*`) |
| `buffer.hpp`, `buffer.cpp` | `Buf` refcounted handle: `data() size() capacity() resize() pin() unpin()` |
| `buffer_pool.{hpp,cpp}` | size classes `unit << k` (12 classes), per-thread free lists + shared arena, retire list, `quiesce()` |
| `unit_detect.{hpp,cpp}` | `detect_unit()`: `fstatfs` magic, `statx(STATX_DIOALIGN)`, mountinfo → dataset, ZFS recordsize ioctl when built with it; `compute_unit()` |
| `direct_file.{hpp,cpp}` | `DirectFile`: O_DIRECT open modes, `size()`, `sync()`, `direct_supported(dir)` probe |
| `read_req.hpp` | `ReadReq {offset, len, Buf* dst}`, `ReadDone {offset, dst, bytes}` |
| `scheduler.{hpp,cpp}` | `validate()`, `schedule()`, `Run`, `FlightCap` — pure |
| `engine.hpp` | abstract `Engine` + `open_engine(path, OpenMode, IoConfig)` |
| `engine_sync.{hpp,cpp}` | `make_sync_engine()` factory; the `SyncPreadEngine` class itself is internal to the .cpp |
| `write_seq.{hpp,cpp}` | `WriteSeq`: staged sequential writer, zero-padded tail, `flush()` |
| `io_stats.{hpp,cpp}` | `IoStats` counters, log2 latency histogram, in-flight high-water mark |
| `zfs_iostats.{hpp,cpp}` | parsers for `/proc/spl/kstat/zfs/<pool>/iostats` and `/proc/meminfo`, `ZfsIoSampler` |
| `detail.hpp` | `BufControl` (refcount block header), `kNumClasses` — internal |
| `io_build_config.hpp.in` | generated: `SEXTANT_IO_HAVE_ZFS_IOCTL`, header name |

Tests: `test/io/test_io_<component>.cpp` (9 suites), helper `io_test_util.hpp`.

## The contract

**Unit and alignment.** `unit()` = `IoConfig::unit_override` if set, else

| Filesystem | recordsize known | `unit()` |
|---|---|---|
| not ZFS | — | page size (4096) |
| ZFS | yes (`ZFS_IOC_OBJSET_STATS`) | `max(page, recordsize)` |
| ZFS | no | `IoConfig::zfs_default_unit` = **1 MiB** |

All values are rounded to a power of two. "recordsize unknown" is the normal
case on a box without the OpenZFS uapi headers (this box: no
`<sys/zfs_ioctl.h>`, so the ioctl path is compiled out and is **untested
here**). `read_align()` = `max(page, statx dio_align)`.

* **Writes**: `write_seq(offset, bytes)` requires `offset % unit == 0` and
  `bytes.size() % unit == 0`; violations throw `InvalidParam`. A read-only
  engine refuses writes. The source address may be unaligned (it is bounced
  through a pooled buffer).
* **Reads**: `offset % read_align == 0`, `len % read_align == 0`, `len > 0`,
  request ends at most at the end of the file's last page (the tail page
  completes short: `ReadDone::bytes < len`, counted in `read_short`),
  `dst->size() >= len`, `dst->data()` aligned (any pool buffer is). Overlapping
  requests in one `submit` throw.
* Errors are `sextant::Error` with `ErrorCode::{InvalidParam,IoError,OutOfMemory}`.

**Lifetime.**
* `ReadReq::dst` points at a caller-owned `Buf`; it must stay alive until its
  completion has been reaped. Interior pointers into `data()` are valid while
  any handle to the block exists.
* A `Buf` *is* a pin: copy = pin, `unpin()`/destruction = release, the last
  handle retires the block. Retired blocks are reused only after
  `BufferPool::quiesce()` (the engine calls it in `wait_all()`); quiesce
  re-checks the refcount, so a lock-free reader that pins (0 → 1) before the
  next quiesce keeps a valid block — the LeafExtentCache pin discipline.
* Every `Buf` must be released before the engine is destroyed.
* Threads: a thread only reaps what it submitted. Do not use an engine from
  a thread after it has been destroyed.

**No mmap.** `DirectFile` never maps; a file that anyone has mmap'd has all
its direct requests converted to buffered by ZFS, which is why P2 removes
every mapping before switching the search path to this layer.

## Using it from a caller

```cpp
#include "io/engine.hpp"
#include "io/write_seq.hpp"
using namespace sextant::io;

IoConfig cfg;                       // auto engine, detected unit, QD 8
auto e = open_engine("tree.ivf", OpenMode::ReadOnly, cfg);   // throws IoError on tmpfs

// Reads: page-aligned requests into pooled buffers.
std::deque<Buf> bufs;               // deque: Buf addresses must not move
std::vector<ReadReq> reqs;
for (uint64_t off : offsets) {      // off % e->read_align() == 0
    bufs.push_back(e->pool().allocate(len));      // len % read_align == 0
    reqs.push_back(ReadReq{off, len, &bufs.back()});
}
e->submit(reqs);                    // validates, coalesces, issues up to QD
std::vector<ReadDone> done(reqs.size());
size_t n = 0, got = 0;
while (got < reqs.size() && (n = e->reap(reqs.size() - got, std::span(done).subspan(got))) > 0)
    got += n;                       // done[i].dst->data() holds the bytes
e->wait_all();                      // also quiesces the pool
for (Buf& b : bufs) b.unpin();      // after the last use of the data

// Writes: unit-aligned whole units, or a padded stream.
e->write_seq(unit_offset, std::span<const std::byte>(buf->data(), e->unit()));
WriteSeq out(*e, start_offset);     // start_offset % unit == 0
out.write(ptr, n);                  // any size; emits whole units
out.flush();                        // pads the tail with zeros to the unit
e->sync();

// Verification: did we skip the ARC?
ZfsIoStats a, b;
e->sample_zfs(); a = e->stats().zfs;   // ... run ... 
e->sample_zfs(); b = e->stats().zfs;
ZfsIoStats d = zfs_delta(a, b);        // expect arc_read_bytes ≈ 0
```

## ZFS notes

* **recordsize rule**: writes must be recordsize-aligned or the unaligned
  part goes through the ARC; hence `unit()` = `max(page, recordsize)` and the
  write contract above. `WriteSeq` pads rather than issuing a short write.
* **mmap disables direct**: once a file is mapped by any process, every
  direct request on it is served buffered. The no-mmap open mode (P2) is a
  hard prerequisite for the cache-bypass gates.
* **Files smaller than recordsize ignore O_DIRECT** (the whole file is cached
  on first touch). Unit tests use tiny files and therefore do not prove ARC
  bypass; the P0 microbenchmark does, with the iostats sampler.
* **Sub-recordsize direct reads** (M1, answered by P0): ZFS serves the
  whole record for every request (4 KiB -> 1 MiB: 256x). The callers
  therefore never issue a sub-recordsize request for bulk data: leaf
  extents and plane blocks are packed into runs of up to 4 MiB, whole
  pages. Point reads remain for the open-time blobs (superblock,
  manifest, codebook, PCA, cardinality, leaf table, routing nodes: one
  device record each, a few MiB in total at 10M) and for the per-leaf
  header pages when the tree carries a plane (one record per leaf, read
  once at open by 16 parallel streams).
* **iostats sampler**: `/proc/spl/kstat/zfs/<pool>/iostats` gives
  `direct_read_bytes/count` and `arc_read_bytes`; `Cached` comes from
  `/proc/meminfo`. The pool is `IoConfig::zfs_pool` or derived from the
  file's mount source. Non-Linux: `valid == false`, no-op.

## Test notes

`test/io/` needs a directory whose filesystem accepts O_DIRECT. The helper
probes `SEXTANT_TEST_TMPDIR` (set to the build dir by meson), then `.`,
`/var/tmp`, `/tmp`; if none accepts O_DIRECT (tmpfs-only box) the O_DIRECT
tests skip with a message. On this box `/dev/shm` (tmpfs) *accepts*
O_DIRECT on kernel 6.18, so the "tmpfs is refused" tests skip here.

## As wired (P2)

| Path | What goes through the layer | Request shape |
|---|---|---|
| `IVFTreeIndex::open` | superblock (pages 0-1), config/manifest, global quantizer, PCA, cardinality, leaf table | one request per extent, whole pages, QD1 |
| routing nodes | every internal-node extent (root included), breadth-first | one group per level on up to 16 pool threads; copied into ONE resident block (`nodes_buf_`), `node_base_` maps page -> pointer; `resident_bytes()` counts it |
| leaf header pages | page 0 of every leaf, when the tree has a plane (count + plane_offset) | one 4 KiB request per leaf in ONE group on 16 threads (each costs one 1 MiB device record on /mnt/sextant: ~3 GB for 2874 leaves, ~0.3 s); resident (`leaf_hdr_buf_`) |
| plane header | header + basis + mean + codebook pages | one request; `PlaneIndex::parse(..., require_blocks=false)` owns a copy |
| plane sweep (`plane_route_batch_`) | per-leaf block ranges (v1 blob) / leaf suffixes (v2), pv alphas | page-rounded windows of consecutive leaves packed into groups of <= 4 MiB (<= 64 ranges), overlapping/touching windows merged; one `submit` per group per sweep thread (T threads = QD T); masked leaves are skipped without a read |
| per-query `search()` | candidate leaves sorted by page, page-adjacent ones packed into runs <= 4 MiB | cache off: one block per run, one request per leaf into slices of the block (engine issues one contiguous `preadv`), scanned, harvested, released before the next run; cache on: merged run fill (alias keys) + per-leaf pins, refused fills fall back to a scratch read |
| `search_batch` sweep | unique leaves in page order, chunks of 32 leaves packed into runs <= 4 MiB | a shared `RunPrefetcher` pool (one prefetch thread per four sweep workers) reads run i+1 while a worker scans run i (two slots per worker, double buffered); leaf buffers die with their run — finalize uses harvested (row_id, dist, verdict) pools; the released block goes back with `BufferPool::quiesce_shared()` so a prefetch thread reuses it |
| `LeafExtentCache` fill | `LeafFiller::fill_leaf` = one direct read into a pooled buffer + one memcpy into the cache's heap buffer | refused admissions are NOT read (pin returns nullptr; caller reads into its own scratch buffer) |
| `TreeSource` (`--input-tree`, dump vectors) | leaves read page-ordered by 4 reader threads, each leaf exactly once per emitted window | `debug_with_leaf` (one request per leaf) |
| `tree-dump-decoded` | leaf pass: one read per leaf on disjoint leaf ranges per thread; reference and output fbin via `fbin_io::FbinReader` | `WriteSeq` for the output (O_DIRECT, unit-aligned, zero-padded tail) |
| `FbinSource` (build input) | one chunk = one page-rounded request (6 MiB at 2048 x 768) into a pool buffer + memcpy | prefetch thread = its own engine group |
| CLI `--io-stats` | engine counters + ZFS iostats delta (direct vs arc read bytes, Cached) | `io-stats[...]` line on tree-search / tree-dump-decoded / build-tree |

Not through the layer (out of P2 scope, listed in the plan): the build's
tree OUTPUT (buffered `PageFile` pwrite + fdatasync; the in-build plane
tail reopens the fresh tree through the layer, which works because
`commit()` fdatasyncs before the reopen), the cluster-stage spill file,
carquet/parquet, the CLI's `--exact-rerank-base` corpus mmap (caller-owned
memory), GT files, histogram/quantizer/fdat sidecars.

Tunables: `IVFTreeIndex::open(..., const io::IoConfig*)`; CLI
`--io-unit <KiB>` overrides the unit (= recordsize) when it cannot be
detected (1024 on /mnt/sextant, 128 on /mnt/sextant-sm). Run size
`kLeafRunBytes`/`kSweepRunBytes`/`kPlaneReadBytes` = 4 MiB (P0: 4 MiB
requests at >= 4 in flight reach the device ceiling).

Gotchas found while wiring (keep): `Buf::slice()` is an interior pin and
keeps `data()` page aligned (safe as a `ReadReq::dst`); a thread that
drops the last handle of a block must call `pool().quiesce()` itself or
the block is never recycled (the pool reclaims per thread) — and when the
thread that ALLOCATES is not the thread that RELEASES (prefetch thread
reads, worker scans), the releasing thread must use `quiesce_shared()`:
with per-thread lists every run was a fresh 4 MiB mmap plus 1024 page
faults inside `pread` (measured on gen0 f=0.1: 316 -> 401 QPS, sys 7.5 s
-> 2.6 s); the sync engine's queue depth is the number of submitting
threads, so overlap needs a second thread, not a second `submit` — but
one prefetcher per worker put the direct-read kernel cost on the SMT
siblings of the scanners (T/4 prefetch threads is the sweet spot on this
16-core/32-thread box).

## Not implemented (deferred)

* **io_uring engine** (interface is ready; `EngineChoice::Auto` resolves to
  Sync). On ZFS io_uring gains only fewer syscalls and pre-pinned buffers.
* **IOPOLL** (`IopollMode` is accepted and ignored; the NVMe has
  `poll_queues=0`).
* **Hugepage-backed arenas** (buffers are page-aligned `posix_memalign`).
