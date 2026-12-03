// bench_direct_io — P0 microbenchmark + verification harness for the NVMe
// access layer (plan: learning-saving-shiner.md). Raw syscalls only:
// O_DIRECT preadv/pwritev, posix_memalign buffers, std::thread.
//
//   bench_direct_io --all            write probes, M1, matrix, frag, cleanup
//   bench_direct_io --m1             sub-recordsize direct reads on a cold file
//   bench_direct_io --matrix         dataset x size x pattern x threads x procs
//   bench_direct_io --frag           fresh probe vs CoW-fragmented tree file
//   bench_direct_io --write-probes   (re)create the 8 GiB probe files
//   bench_direct_io --cleanup        delete the probe files
//   filters: --datasets a,b --sizes 4K,1M --patterns seq,stride,rand
//            --modes 1x1,4x2 (threads x procs) --runs N --bytes N --settle-ms N
//
// Every measured run is cold (BENCHMARK_RULES): `zpool sync pastry && sync &&
// echo 3 > /proc/sys/vm/drop_caches` via `sudo -n`, a settle delay, and a file
// region disjoint from the other runs of the cell (so no run re-reads bytes a
// previous run touched — ARC coldness is structural, not a matter of luck).
// Without sudo: plain sync only and the row is flagged cold_ok=0.
// Each run samples /proc/spl/kstat/zfs/pastry/iostats, /proc/meminfo Cached
// and /sys/block/nvme{0,1}n1/stat (field 3 = sectors read) around itself.
//
// Queue depth comes from threads only (each thread issues synchronous preadv,
// QD1). Output: tab-separated rows on stdout (header once), progress on stderr.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

using u64 = uint64_t;
static constexpr u64 KiB = 1024, MiB = 1024 * KiB, GiB = 1024 * MiB;
static const char TAB = 9;

// ---------------------------------------------------------------- utilities
[[noreturn]] static void die(const std::string& msg) {
    fprintf(stderr, "bench_direct_io: %s (errno=%d %s)\n", msg.c_str(), errno, strerror(errno));
    exit(2);
}

static u64 now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static u64 proc_field(const char* path, const char* key) {
    std::ifstream f(path);
    std::string k;
    u64 v;
    while (f >> k) {
        if (k == key) { f >> v; return v; }
        f.ignore(4096, '\n');
    }
    return 0;
}

// "name type data" rows of /proc/spl/kstat/zfs/<pool>/iostats (type 4 = u64).
static std::map<std::string, u64> zfs_iostats() {
    std::map<std::string, u64> m;
    std::ifstream f("/proc/spl/kstat/zfs/pastry/iostats");
    std::string name, type, data, header;
    std::getline(f, header);
    std::getline(f, header);
    while (f >> name >> type >> data)
        if (type == "4") m[name] = strtoull(data.c_str(), nullptr, 10);
    return m;
}

// /sys/block/<dev>/stat field 3: sectors read. nvme0n1p3/stat does not exist
// on this box, so the whole disks are sampled (both vdevs of pool pastry).
static u64 disk_sectors_read(int disk) {
    char path[64];
    snprintf(path, sizeof path, "/sys/block/nvme%dn1/stat", disk);
    std::ifstream f(path);
    u64 v[11];
    for (int i = 0; i < 11; i++)
        if (!(f >> v[i])) return 0;
    return v[2];
}

struct Sample {
    u64 direct_bytes, direct_count, arc_bytes, arc_count, cached_kb, sectors;
    static Sample take() {
        auto s = zfs_iostats();
        Sample r{};
        r.direct_bytes = s["direct_read_bytes"];
        r.direct_count = s["direct_read_count"];
        r.arc_bytes = s["arc_read_bytes"];
        r.arc_count = s["arc_read_count"];
        r.cached_kb = proc_field("/proc/meminfo", "Cached:");
        r.sectors = disk_sectors_read(0) + disk_sectors_read(1);
        return r;
    }
};

static bool g_sudo = false;
static int g_settle_ms = 1000;

// Cold recipe. Returns false when caches could not be dropped (no sudo).
static bool make_cold() {
    if (g_sudo) {
        int rc = system("sudo -n sh -c 'zpool sync pastry && sync && "
                        "echo 3 > /proc/sys/vm/drop_caches' >/dev/null 2>&1");
        if (rc != 0) { fprintf(stderr, "WARNING: cold recipe rc=%d\n", rc); return false; }
    } else {
        if (system("sync") != 0) return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(g_settle_ms));
    return g_sudo;
}

static void* aligned_alloc_4k(size_t size) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, size) != 0) die("posix_memalign");
    return p;
}

static int open_direct(const std::string& path, bool write) {
    int flags = O_CLOEXEC | O_DIRECT | (write ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY);
    int fd = open(path.c_str(), flags, 0644);
    if (fd < 0) die("open O_DIRECT " + path);
    return fd;
}

static u64 file_size(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) die("stat " + path);
    return (u64)st.st_size;
}

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) out.push_back(item);
    return out;
}

static bool contains(const std::vector<std::string>& v, const std::string& s) {
    return v.empty() || std::find(v.begin(), v.end(), s) != v.end();
}

static u64 parse_size(const std::string& s) {
    char* end;
    double v = strtod(s.c_str(), &end);
    switch (*end) {
        case 'G': case 'g': return (u64)(v * GiB);
        case 'M': case 'm': return (u64)(v * MiB);
        case 'K': case 'k': return (u64)(v * KiB);
        default: return (u64)v;
    }
}

// ------------------------------------------------------------- probe files
struct Dataset {
    const char* name;
    const char* dir;  // nullptr -> $HOME/.iodio
    const char* fs;
};

static const Dataset kDatasets[] = {
    {"sextant-1M", "/mnt/sextant/cohere10m/.iodio",
     "ZFS pastry/largefiles/sextant: recordsize=1M primarycache=metadata compression=off"},
    {"sm-128K", "/mnt/sextant-sm/.iodio",
     "ZFS pastry/smallfiles: recordsize=128K primarycache=all compression=lz4"},
    {"home-128K", nullptr,
     "ZFS pastry/home ($HOME/.iodio): recordsize=128K primarycache=all compression=lz4 "
     "— NOT ext4: $HOME is ZFS here, the only ext4 volume (zd0) is unmounted"},
};

static std::string probe_path(const Dataset& d) {
    std::string dir = d.dir ? d.dir : std::string(getenv("HOME")) + "/.iodio";
    return dir + "/probe.bin";
}

static const char* kDefaultTree = "/mnt/sextant/cohere10m/gate0/gen0.tree";

// Incompressible-ish filler (counter * odd constants): sm/home have lz4 and
// would store zeros as holes.
static void fill_pattern(u64* w, size_t n, u64 chunk_no) {
    for (size_t i = 0; i < n; i++) w[i] = (chunk_no * 0x9E3779B97F4A7C15ULL + i) * 0xD6E8FEB86659FD93ULL;
}

static void write_probe(const Dataset& d, u64 size, bool reuse) {
    std::string path = probe_path(d);
    std::string dir = path.substr(0, path.rfind('/'));
    if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) die("mkdir " + dir);
    if (reuse && access(path.c_str(), R_OK) == 0 && file_size(path) == size) {
        fprintf(stderr, "reusing probe %s\n", path.c_str());
        return;
    }
    struct statvfs vfs;
    if (statvfs(dir.c_str(), &vfs) != 0) die("statvfs " + dir);
    u64 avail = (u64)vfs.f_bavail * vfs.f_bsize;
    fprintf(stderr, "df %s: %.1f GiB free (need %.1f)\n", dir.c_str(), avail / double(GiB),
            size / double(GiB));
    if (avail < size + 16 * GiB) die("not enough free space in " + dir);
    unlink(path.c_str());
    int fd = open_direct(path, true);
    const u64 chunk = 4 * MiB;  // >= 1 MiB, recordsize-aligned on all datasets
    u64* buf = (u64*)aligned_alloc_4k(chunk);
    u64 t0 = now_ns();
    for (u64 off = 0; off < size; off += chunk) {
        fill_pattern(buf, chunk / 8, off / chunk);
        iovec iov{buf, size_t(chunk)};
        if (pwritev(fd, &iov, 1, off) != (ssize_t)chunk) die("pwritev probe");
    }
    free(buf);
    if (fdatasync(fd) != 0) die("fdatasync probe");
    close(fd);
    fprintf(stderr, "wrote %s (%.1f GiB in %.1f s, %.1f GB/s direct)\n", path.c_str(),
            size / double(GiB), (now_ns() - t0) / 1e9,
            size / double(GiB) / ((now_ns() - t0) / 1e9));
}

static void cleanup_probes() {
    for (const Dataset& d : kDatasets) {
        std::string path = probe_path(d);
        unlink(path.c_str());
        rmdir(path.substr(0, path.rfind('/')).c_str());  // removes only if empty
    }
    fprintf(stderr, "probe files removed\n");
}

// ---------------------------------------------------------------- workloads
enum Pattern { SEQ = 0, STRIDE = 1, RAND = 2 };
static const char* kPatternName[3] = {"sequential", "stride-64K", "random"};
static const char* kPatternKey[3] = {"seq", "stride", "rand"};

// Offsets one thread issues, in issue order. `len` is a multiple of `req`.
// stride-64K: one request every max(64 KiB, req) — identical to sequential
// for req >= 64K by construction (documented in the report).
static std::vector<u64> plan_offsets(u64 base, u64 len, u64 req, Pattern pat, u64 seed) {
    std::vector<u64> offs;
    if (pat == RAND) {
        std::mt19937_64 rng(seed);
        for (u64 off = base; off + req <= base + len; off += req) offs.push_back(off);
        std::shuffle(offs.begin(), offs.end(), rng);
        return offs;
    }
    const u64 step = pat == SEQ ? req : std::max<u64>(64 * KiB, req);
    for (u64 off = base; off + req <= base + len; off += step) offs.push_back(off);
    return offs;
}

struct ThreadOut {
    u64 n = 0, failed = 0, first_ns = 0, last_ns = 0;
};

// One thread, QD1: synchronous preadv over an explicit offset list. The buffer
// is pre-faulted by the caller (first touch is not part of the measurement).
static void thread_run(int fd, const std::vector<u64>& offs, u64 req, char* buf, u64* lat,
                       ThreadOut& out) {
    iovec iov{buf, size_t(req)};
    for (u64 off : offs) {
        u64 t = now_ns();
        ssize_t rc = preadv(fd, &iov, 1, off);
        u64 t2 = now_ns();
        lat[out.n++] = t2 - t;
        if (out.first_ns == 0) out.first_ns = t;
        out.last_ns = t2;
        if (rc != (ssize_t)req) out.failed++;
    }
}

struct Range {
    u64 base, len;
};

// Threads of one process over disjoint sub-ranges of `r`; lock-step start when
// `go` is given (cross-process barrier). Results appended to `res`.
struct GroupResult {
    u64 bytes = 0, requests = 0, failed = 0, t_start = ~0ull, t_end = 0;
    std::vector<u64> lat;
};

static void run_group(int fd, const Range& r, u64 req, Pattern pat, int threads,
                      std::atomic<int>* go, std::atomic<int>* ready, GroupResult& res) {
    std::vector<std::thread> th;
    std::vector<char*> bufs(threads);
    std::vector<std::vector<u64>> plans(threads);
    std::vector<ThreadOut> outs(threads);
    const u64 per = (r.len / threads) / req * req;
    u64 n_per = per / req;
    std::vector<u64> lat((size_t)threads * n_per);
    for (int t = 0; t < threads; t++) {
        bufs[t] = (char*)aligned_alloc_4k(req);
        memset(bufs[t], 0, req);  // pre-fault
        plans[t] = plan_offsets(r.base + (u64)t * per, per, req, pat, 0xBEEF + t);
    }
    for (int t = 0; t < threads; t++) {
        th.emplace_back([&, t] {
            if (ready) ready->fetch_add(1);
            if (go)
                while (go->load(std::memory_order_acquire) == 0) std::this_thread::yield();
            thread_run(fd, plans[t], req, bufs[t], lat.data() + (size_t)t * n_per, outs[t]);
        });
    }
    for (auto& x : th) x.join();
    for (int t = 0; t < threads; t++) {
        free(bufs[t]);
        res.bytes += outs[t].n * req;
        res.requests += outs[t].n;
        res.failed += outs[t].failed;
        res.t_start = std::min(res.t_start, outs[t].first_ns);
        res.t_end = std::max(res.t_end, outs[t].last_ns);
        res.lat.insert(res.lat.end(), lat.begin() + (size_t)t * n_per,
                       lat.begin() + (size_t)t * n_per + outs[t].n);
    }
}

struct RunOutcome {
    double gbps, p50_us, p99_us, p999_us;
    u64 bytes = 0, requests = 0, failed = 0;
    u64 requests_per[4] = {0, 0, 0, 0};  // per process, for latency gathering
};

// Shared memory for multi-process runs (anonymous — no file mmap).
struct Shared {
    std::atomic<int> go, ready;
    u64 max_lat;
    u64 bytes[4], requests[4], failed[4], t_start[4], t_end[4];
    u64 lat[1];
};
static const size_t kSharedLatOffset = offsetof(Shared, lat);

// One measured run: `procs` processes x `threads` threads, each thread QD1 on
// its own disjoint slice. Wall time = first request start .. last request end
// (steady clock, same base in all children).
static bool measure(const std::string& path, const Range& r, u64 req, Pattern pat, int threads,
                    int procs, RunOutcome& out) {
    const u64 per_proc = (r.len / procs) / req * req;
    const u64 max_lat = (per_proc / req) * (u64)threads;
    std::vector<u64> lat;
    u64 t_start = ~0ull, t_end = 0;
    out.bytes = out.requests = out.failed = 0;
    if (procs == 1) {
        int fd = open_direct(path, false);
        GroupResult g;
        run_group(fd, Range{r.base, per_proc}, req, pat, threads, nullptr, nullptr, g);
        close(fd);
        out.bytes = g.bytes; out.requests = g.requests; out.failed = g.failed;
        t_start = g.t_start; t_end = g.t_end;
        lat = std::move(g.lat);
    } else {
        size_t sh_size = kSharedLatOffset + (size_t)procs * max_lat * sizeof(u64);
        Shared* sh = (Shared*)mmap(nullptr, sh_size, PROT_READ | PROT_WRITE,
                                   MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (sh == MAP_FAILED) die("mmap shared");
        new (&sh->go) std::atomic<int>(0);
        new (&sh->ready) std::atomic<int>(0);
        std::vector<pid_t> pids;
        for (int p = 0; p < procs; p++) {
            pid_t pid = fork();
            if (pid < 0) die("fork");
            if (pid == 0) {
                int fdc = open_direct(path, false);
                std::atomic<int>* go = &sh->go;
                std::atomic<int>* ready = &sh->ready;
                GroupResult g;
                run_group(fdc, Range{r.base + (u64)p * per_proc, per_proc}, req, pat, threads, go,
                          ready, g);
                sh->bytes[p] = g.bytes; sh->requests[p] = g.requests; sh->failed[p] = g.failed;
                sh->t_start[p] = g.t_start; sh->t_end[p] = g.t_end;
                for (size_t i = 0; i < g.lat.size(); i++) sh->lat[(size_t)p * max_lat + i] = g.lat[i];
                _exit(0);
            }
            pids.push_back(pid);
        }
        while (sh->ready.load() < procs) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        sh->go.store(1, std::memory_order_release);
        bool ok = true;
        for (pid_t pid : pids) {
            int st;
            if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) ok = false;
        }
        for (int p = 0; p < procs; p++) {
            out.bytes += sh->bytes[p]; out.requests += sh->requests[p]; out.failed += sh->failed[p];
            out.requests_per[p] = sh->requests[p];
            t_start = std::min(t_start, sh->t_start[p]);
            t_end = std::max(t_end, sh->t_end[p]);
        }
        std::vector<u64> raw(sh->lat, sh->lat + (size_t)procs * max_lat);
        munmap(sh, sh_size);
        if (!ok) return false;
        for (int p = 0; p < procs; p++)
            lat.insert(lat.end(), raw.begin() + (size_t)p * max_lat,
                       raw.begin() + (size_t)p * max_lat + out.requests_per[p]);
    }
    if (out.requests == 0 || out.failed || t_end <= t_start) return false;
    out.bytes = out.requests * req;
    std::sort(lat.begin(), lat.end());
    if (lat.size() != out.requests) return false;
    auto pct = [&](double q) {
        return lat[std::min(lat.size() - 1, (size_t)(q * (lat.size() - 1)))] / 1e3;
    };
    out.gbps = out.bytes / double(GiB) / ((t_end - t_start) / 1e9);
    out.p50_us = pct(0.50);
    out.p99_us = pct(0.99);
    out.p999_us = pct(0.999);
    return true;
}

// ------------------------------------------------------------------- output
static std::string size_label(u64 req);

static void print_matrix_header() {
    std::string h = "tag,dataset,size,pattern,threads,procs,run,gbps,p50_us,p99_us,p99.9_us,"
                    "requests,bytes,direct_bytes,direct_count,arc_bytes,arc_count,cached_kb,"
                    "sectors,cold_ok";
    for (auto& ch : h) if (ch == ',') ch = TAB;
    printf("%s\n", h.c_str());
}

static void print_row(const std::string& tag, const std::string& dataset, u64 req, Pattern pat,
                      int threads, int procs, int run, const RunOutcome& o, bool cold_ok,
                      const Sample& b, const Sample& a) {
    std::string line;
    auto add = [&](long long v) { line += std::to_string(v); line += TAB; };
    for (const char* t : {tag.c_str(), dataset.c_str(), size_label(req).c_str(), kPatternName[pat]})
        line += std::string(t) + TAB;
    add(threads); add(procs); add(run);
    char f[64];
    snprintf(f, sizeof f, "%.3f%c%.1f%c%.1f%c%.1f%c", o.gbps, TAB, o.p50_us, TAB, o.p99_us, TAB,
             o.p999_us, TAB);
    line += f;
    add(o.requests); add(o.bytes);
    add((long long)(a.direct_bytes - b.direct_bytes));
    add((long long)(a.direct_count - b.direct_count));
    add((long long)(a.arc_bytes - b.arc_bytes));
    add((long long)(a.arc_count - b.arc_count));
    add((long long)(a.cached_kb - b.cached_kb));
    add((long long)(a.sectors - b.sectors));
    add(cold_ok ? 1 : 0);
    line.pop_back();
    puts(line.c_str());
    fflush(stdout);
}

// One cell: `runs` cold runs, each on a disjoint slice of [region_base, +len).
static void run_cell(const std::string& tag, const std::string& path, const std::string& dataset,
                     u64 region_base, u64 region_len, u64 req, Pattern pat, int threads, int procs,
                     int runs, u64 bytes_cap) {
    u64 footprint = std::min({bytes_cap, region_len / (u64)runs, 65536 * req});
    footprint = footprint / req * req;
    if (footprint < (u64)threads * procs * req * 8) {
        fprintf(stderr, "skip %s %s: footprint too small\n", dataset.c_str(), size_label(req).c_str());
        return;
    }
    for (int run = 0; run < runs; run++) {
        bool cold_ok = make_cold();
        Sample b = Sample::take();
        RunOutcome o;
        Range r{region_base + (u64)run * footprint, footprint};
        bool good = measure(path, r, req, pat, threads, procs, o);
        Sample a = Sample::take();
        if (!good) {
            fprintf(stderr, "FAILED %s %s %s %s %dx%d run %d\n", tag.c_str(), dataset.c_str(),
                    size_label(req).c_str(), kPatternName[pat], threads, procs, run);
            continue;
        }
        print_row(tag, dataset, req, pat, threads, procs, run, o, cold_ok, b, a);
    }
}

static std::string size_label(u64 req) {
    char sz[32];
    if (req >= MiB && req % MiB == 0) snprintf(sz, sizeof sz, "%lluM", (unsigned long long)(req / MiB));
    else snprintf(sz, sizeof sz, "%lluK", (unsigned long long)(req / KiB));
    return sz;
}

// ------------------------------------------------------------------ matrix
struct Mode {
    int threads, procs;
};

static void run_matrix(const std::vector<std::string>& ds_f, const std::vector<std::string>& sz_f,
                       const std::vector<std::string>& pat_f, const std::vector<std::string>& mode_f,
                       int runs, u64 bytes_cap, u64 file_size) {
    const u64 sizes[] = {4 * KiB, 128 * KiB, MiB, 4 * MiB};
    const Mode modes[] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {16, 1}, {4, 2}, {4, 4}};
    // Matrix region: [0, 6 GiB) of the probe; the last 2 GiB are reserved for M1.
    // (smoke tests with tiny files: the whole file).
    u64 usable = file_size > 2 * GiB ? file_size - 2 * GiB : file_size;
    const u64 region_len = std::min<u64>(6 * GiB, usable) / MiB * MiB;
    for (const Dataset& d : kDatasets) {
        if (!contains(ds_f, d.name)) continue;
        std::string path = probe_path(d);
        for (u64 req : sizes) {
            if (!contains(sz_f, size_label(req))) continue;
            for (int pat = 0; pat < 3; pat++) {
                if (!contains(pat_f, kPatternKey[pat])) continue;
                for (const Mode& m : modes) {
                    char mk[16];
                    snprintf(mk, sizeof mk, "%dx%d", m.threads, m.procs);
                    if (!contains(mode_f, mk)) continue;
                    run_cell("MATRIX", path, d.name, 0, region_len, req, (Pattern)pat, m.threads,
                             m.procs, runs, bytes_cap);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------- M1
// Sub-recordsize direct reads on a COLD file at offsets never read before
// (fresh probe, last 2 GiB of the file, records chosen without replacement).
// pass 0: cold; pass 1: same offsets again, no cache drop in between — shows
// whether anything was cached (diagnostic only).
static void run_m1(const std::vector<std::string>& ds_f, u64 file_size) {
    struct Case {
        const char* dataset;
        u64 recordsize;
        u64 sizes[5];
        int n_sizes;
    };
    static const Case cases[] = {
        {"sextant-1M", MiB, {4 * KiB, 64 * KiB, 128 * KiB, MiB, 0}, 4},
        {"sm-128K", 128 * KiB, {4 * KiB, 64 * KiB, 128 * KiB, 0, 0}, 3},
    };
    const u64 N = 256;
    const u64 region = std::min<u64>(2 * GiB, file_size / 4);
    const u64 region_base = file_size - region;
    std::mt19937_64 rng(12345);
    printf("tag\tdataset\tsize\tpass\trequests\tbytes\tdirect_bytes\tdirect_count\tarc_bytes\t"
           "arc_count\tcached_kb\tsectors\tdev_bytes\tp50_us\tmean_us\tnote\n");
    for (const Case& c : cases) {
        if (!contains(ds_f, c.dataset)) continue;
        const Dataset* d = nullptr;
        for (auto& x : kDatasets)
            if (c.dataset == x.name) d = &x;
        std::string path = probe_path(*d);
        u64 nrec = region / c.recordsize;
        std::vector<u64> rec(nrec);
        for (u64 i = 0; i < nrec; i++) rec[i] = i;
        std::shuffle(rec.begin(), rec.end(), rng);
        u64 used = 0;
        for (int s = 0; s < c.n_sizes; s++) {
            u64 req = c.sizes[s];
            std::vector<u64> offs;
            for (u64 i = 0; i < N; i++) {
                u64 r = rec[used++ % nrec];
                offs.push_back(region_base + r * c.recordsize + (rng() % (c.recordsize / req)) * req);
            }
            int fd = open_direct(path, false);
            char* buf = (char*)aligned_alloc_4k(req);
            memset(buf, 0, req);
            std::vector<u64> lat(N);
            bool cold_ok = make_cold();
            Sample b = Sample::take();
            ThreadOut o0;
            thread_run(fd, offs, req, buf, lat.data(), o0);  // pass 0: cold
            Sample a = Sample::take();
            std::vector<u64> sorted(lat.begin(), lat.begin() + o0.n);
            std::sort(sorted.begin(), sorted.end());
            u64 sum = 0;
            for (u64 v : sorted) sum += v;
            ThreadOut o1;
            thread_run(fd, offs, req, buf, lat.data(), o1);  // pass 1: repeat, nothing dropped
            Sample a2 = Sample::take();
            close(fd);
            free(buf);
            auto row = [&](int pass, const Sample& x, const Sample& y, double p50, double mean,
                           const char* note) {
                printf("M1\t%s\t%s\t%d\t%llu\t%llu\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%lld\t%.1f\t%.1f\t%s\n",
                       c.dataset, size_label(req).c_str(), pass, (unsigned long long)o0.n,
                       (unsigned long long)(o0.n * req), (long long)(y.direct_bytes - x.direct_bytes),
                       (long long)(y.direct_count - x.direct_count),
                       (long long)(y.arc_bytes - x.arc_bytes),
                       (long long)(y.arc_count - x.arc_count),
                       (long long)(y.cached_kb - x.cached_kb), (long long)(y.sectors - x.sectors),
                       (long long)((y.sectors - x.sectors) * 512), p50, mean, note);
            };
            row(0, b, a, sorted[sorted.size() / 2] / 1e3, sum / 1e3 / o0.n,
                cold_ok ? "cold" : "NOCOLD");
            row(1, a, a2, 0.0, 0.0, "repeat-no-drop");
            fflush(stdout);
        }
    }
}

// ------------------------------------------------------------- fragmentation
static void run_frag(const std::string& tree, int runs, u64 bytes_cap, u64 probe_size) {
    const Mode modes[] = {{1, 1}, {4, 1}};
    const u64 sizes[] = {MiB, 4 * MiB};
    std::string fresh = probe_path(kDatasets[0]);
    u64 tree_size = file_size(tree);
    u64 region = std::min<u64>({6 * GiB, tree_size, probe_size}) / MiB * MiB;
    for (u64 req : sizes)
        for (const Mode& m : modes) {
            run_cell("FRAG-fresh", fresh, "sextant-1M", 0, region, req, SEQ, m.threads, m.procs, runs,
                     bytes_cap);
            run_cell("FRAG-tree", tree, "gen0.tree", 0, region, req, SEQ, m.threads, m.procs, runs,
                     bytes_cap);
        }
}

// --------------------------------------------------------------------- main
int main(int argc, char** argv) {
    bool m_write = false, m_m1 = false, m_matrix = false, m_frag = false, m_cleanup = false;
    bool reuse = false;
    int runs = 3;
    u64 bytes_cap = 2 * GiB, fsize = 8 * GiB;
    std::string tree = kDefaultTree;
    std::vector<std::string> ds_f, sz_f, pat_f, mode_f;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--all") m_write = m_m1 = m_matrix = m_frag = m_cleanup = true;
        else if (a == "--write-probes") m_write = true;
        else if (a == "--m1") m_m1 = true;
        else if (a == "--matrix") m_matrix = true;
        else if (a == "--frag") m_frag = true;
        else if (a == "--cleanup") m_cleanup = true;
        else if (a == "--reuse") reuse = true;
        else if (a == "--no-cleanup") m_cleanup = false;
        else if (a == "--tree") tree = next();
        else if (a == "--runs") runs = atoi(next().c_str());
        else if (a == "--bytes") bytes_cap = parse_size(next());
        else if (a == "--file-size") fsize = parse_size(next());
        else if (a == "--settle-ms") g_settle_ms = atoi(next().c_str());
        else if (a == "--datasets") ds_f = split(next(), ',');
        else if (a == "--sizes") sz_f = split(next(), ',');
        else if (a == "--patterns") pat_f = split(next(), ',');
        else if (a == "--modes") mode_f = split(next(), ',');
        else die("unknown argument " + a);
    }
    if (!(m_write || m_m1 || m_matrix || m_frag || m_cleanup)) {
        fprintf(stderr, "nothing to do (see --all)\n");
        return 1;
    }
    g_sudo = (system("sudo -n true >/dev/null 2>&1") == 0);
    fprintf(stderr, "sudo -n: %s\n", g_sudo ? "available (cold recipe: zpool sync + drop_caches)"
                                            : "NOT available — falling back to sync only, rows cold_ok=0");

    if (m_write)
        for (const Dataset& d : kDatasets)
            if (contains(ds_f, d.name)) write_probe(d, fsize, reuse);

    if (m_m1 || m_matrix || m_frag) print_matrix_header();
    if (m_m1) run_m1(ds_f, fsize);
    if (m_matrix) run_matrix(ds_f, sz_f, pat_f, mode_f, runs, bytes_cap, fsize);
    if (m_frag) run_frag(tree, runs, bytes_cap, fsize);
    if (m_cleanup) cleanup_probes();
    return 0;
}
