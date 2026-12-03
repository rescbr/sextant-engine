#include "io/engine_sync.hpp"

#include "io/detail.hpp"
#include "io/io_error.hpp"
#include "io/scheduler.hpp"
#include "io/unit_detect.hpp"
#include "io/zfs_iostats.hpp"

#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>

#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace sextant::io {

namespace {

/// Per-calling-thread state. A thread only ever reaps its own completions.
struct Group {
    std::deque<Run> pending;     ///< planned, not yet issued
    std::deque<ReadDone> done;   ///< completed, not yet reaped
    std::vector<iovec> iov;      ///< scratch of this thread's current run
    FlightCap cap;
    explicit Group(uint32_t qd) : cap(qd) {}
};

thread_local uint64_t tls_owner = 0;
thread_local Group* tls_group = nullptr;
std::atomic<uint64_t> next_owner{1};

uint64_t now_ns() noexcept {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

/// SyncPreadEngine: every run is one syscall (pread / preadv) issued on
/// the thread that submitted it. Queue depth = number of submitting threads.
/// Groups are keyed by thread id: a thread inherits the (normally empty)
/// group of a finished thread that had the same id.
class SyncPreadEngine final : public Engine {
public:
    SyncPreadEngine(const std::string& path, OpenMode mode, const IoConfig& cfg)
        : file_(path, mode), cfg_(cfg), mode_(mode), zfs_(cfg.zfs_pool),
          owner_(next_owner.fetch_add(1)) {
        info_ = detect_unit(file_.fd(), path, cfg);
        pool_ = std::make_unique<BufferPool>(info_.unit, cfg.pool_bytes, read_align());
        if (zfs_.pool().empty()) zfs_ = ZfsIoSampler(pool_from_source(info_.fs_source));
    }

    uint32_t unit() const noexcept override { return info_.unit; }
    uint32_t read_align() const noexcept override {
        return info_.dio_align > info_.page_size ? info_.dio_align : info_.page_size;
    }
    const UnitInfo& unit_info() const noexcept override { return info_; }

    void submit(ReadReqs reqs) override {
        Group& g = group();
        validate(reqs, read_align(), file_.size());
        auto runs = schedule(reqs, cfg_.coalesce_gap, IOV_MAX);
        for (auto& r : runs) g.pending.push_back(std::move(r));
        pump(g, false);
    }

    size_t reap(size_t max, ReadDones out) override {
        Group& g = group();
        pump(g, false);
        size_t n = std::min({max, out.size(), g.done.size()});
        for (size_t i = 0; i < n; ++i) {
            out[i] = g.done.front();
            g.done.pop_front();
        }
        return n;
    }

    void wait_all() override {
        Group& g = group();
        pump(g, true);
        pool_->quiesce();
    }

    void write_seq(uint64_t offset, std::span<const std::byte> bytes) override {
        if (mode_ == OpenMode::ReadOnly) {
            throw Error(ErrorCode::InvalidParam,
                        "write_seq: '" + file_.path() + "' was opened read-only; "
                        "reopen it with OpenMode::ReadWrite to write");
        }
        if (offset % unit() != 0 || bytes.size() % unit() != 0) {
            throw align_error("write_seq: offset " + std::to_string(offset) + " and length " +
                              std::to_string(bytes.size()) + " must be multiples of the unit " +
                              std::to_string(unit()));
        }
        if (bytes.empty()) return;
        if (bytes.size() > UINT32_MAX) {
            throw Error(ErrorCode::InvalidParam, "write_seq: a single write must be below 4 GiB; split it");
        }
        // O_DIRECT also checks the buffer address; caller memory that is not
        // page aligned goes through a pooled bounce buffer.
        Buf bounce;
        const std::byte* src = bytes.data();
        if (reinterpret_cast<uintptr_t>(src) % read_align() != 0) {
            bounce = pool_->allocate(static_cast<uint32_t>(bytes.size()));
            std::memcpy(bounce.data(), src, bytes.size());
            src = bounce.data();
        }
        stats_.in_flight_enter();
        const uint64_t t0 = now_ns();
        size_t done = 0;
        while (done < bytes.size()) {
            ssize_t n = ::pwrite(file_.fd(), src + done, bytes.size() - done,
                                 static_cast<off_t>(offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                stats_.in_flight_exit();
                throw os_error("pwrite failed for", file_.path(), errno);
            }
            done += static_cast<size_t>(n);
        }
        stats_.in_flight_exit();
        stats_.record_write(done, now_ns() - t0);
    }

    void sync() override { file_.sync(); }

    BufferPool& pool() noexcept override { return *pool_; }
    IoStatsSnapshot stats() const noexcept override { return stats_.snapshot(); }
    void sample_zfs() noexcept override {
        ZfsIoStats s;
        if (zfs_.sample(s)) stats_.set_zfs(s);
    }

private:
    Group& group() {
        // Owner is a serial id, not `this`: a reopened engine often reuses
        // the address of the one just destroyed.
        if (tls_owner != owner_ || tls_group == nullptr) {
            std::lock_guard<std::mutex> lock(mu_);
            auto& slot = groups_[std::this_thread::get_id()];
            if (!slot) slot = std::make_unique<Group>(cfg_.max_in_flight);
            tls_group = slot.get();
            tls_owner = owner_;
        }
        return *tls_group;
    }

    /// Issue while (all) or while fewer than QD completed runs await reap.
    void pump(Group& g, bool all) {
        while (!g.pending.empty() && (all || g.done.size() < g.cap.cap())) {
            Run run = std::move(g.pending.front());
            g.pending.pop_front();
            execute(g, run);
        }
    }

    /// One syscall for the whole run, then one completion per request.
    void execute(Group& g, Run& run) {
        uint64_t want = 0;
        for (const ReadReq& r : run.reqs) want += r.len;
        const bool contiguous = run.contiguous();
        Buf scratch;  // gappy runs: one contiguous pread, then copy slices
        if (!contiguous) scratch = pool_->allocate(static_cast<uint32_t>(run.span()));
        std::vector<iovec>& iov = g.iov;
        iov.clear();
        if (contiguous) {
            for (const ReadReq& r : run.reqs) iov.push_back(iovec{r.dst->data(), r.len});
        } else {
            iov.push_back(iovec{scratch.data(), run.span()});
        }
        stats_.in_flight_enter();
        const uint64_t t0 = now_ns();
        ssize_t n;
        do {
            // Single contiguous range: pread; several adjacent buffers: preadv.
            n = iov.size() == 1
                    ? ::pread(file_.fd(), iov[0].iov_base, iov[0].iov_len,
                              static_cast<off_t>(run.offset()))
                    : ::preadv(file_.fd(), iov.data(), static_cast<int>(iov.size()),
                               static_cast<off_t>(run.offset()));
        } while (n < 0 && errno == EINTR);
        stats_.in_flight_exit();
        if (n < 0) throw os_error(contiguous ? "preadv failed for" : "pread failed for",
                                   file_.path(), errno);
        const uint64_t ns = now_ns() - t0;
        uint64_t got = static_cast<uint64_t>(n), short_count = 0;
        if (contiguous) {
            for (const ReadReq& r : run.reqs) {
                const uint64_t b = got < r.len ? got : r.len;
                got -= b;
                if (b < r.len) ++short_count;
                g.done.push_back(ReadDone{r.offset, r.dst, static_cast<uint32_t>(b)});
            }
        } else {
            for (const ReadReq& r : run.reqs) {
                const uint64_t rel = r.offset - run.offset();  // slice of the scratch range
                const uint64_t avail = got > rel ? got - rel : 0;
                const uint64_t b = avail < r.len ? avail : r.len;
                if (b > 0) std::memcpy(r.dst->data(), scratch.data() + rel, b);
                if (b < r.len) ++short_count;
                g.done.push_back(ReadDone{r.offset, r.dst, static_cast<uint32_t>(b)});
            }
            stats_.record_over_read(run.span() - want);  // the gap bytes only
        }
        stats_.record_read(run.reqs.size(), want, short_count, ns);
    }

    DirectFile file_;
    IoConfig cfg_;
    OpenMode mode_;
    UnitInfo info_;
    std::unique_ptr<BufferPool> pool_;
    IoStats stats_;
    ZfsIoSampler zfs_;

    std::mutex mu_;
    const uint64_t owner_;
    std::unordered_map<std::thread::id, std::unique_ptr<Group>> groups_;
};

}  // namespace

namespace sextant::io {

std::unique_ptr<Engine> make_sync_engine(const std::string& path, OpenMode mode,
                                         const IoConfig& cfg) {
    return std::make_unique<SyncPreadEngine>(path, mode, cfg);
}

std::unique_ptr<Engine> open_engine(const std::string& path, OpenMode mode,
                                    const IoConfig& cfg) {
    // Auto resolves to the sync engine in this plan (io_uring deferred);
    // IOPOLL is accepted and ignored until a poll-queue engine exists.
    (void)cfg.iopoll;
    return make_sync_engine(path, mode, cfg);
}

}  // namespace sextant::io
