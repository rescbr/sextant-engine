#include "io/buffer_pool.hpp"

#include "io/aligned_alloc.hpp"
#include "io/detail.hpp"

#include <algorithm>
#include <bit>

namespace sextant::io {

namespace {
constexpr size_t kLocalFreePerClass = 2;    ///< blocks cached per thread and class
constexpr size_t kRetireFlush = 32;         ///< local retire list size before spilling to the shared queue
}  // namespace

/// Per-thread free lists (no locks) and retire list. Owned by the pool so the
/// destructor can release whatever idle threads still hold.
struct BufferPool::Local {
    std::array<std::vector<BufControl*>, kNumClasses> free;
    std::vector<BufControl*> retired;
};

namespace {
// Plain pointers with no destructor: a thread outliving its pool never
// touches freed memory. The owner is a serial id, not the address: a new
// pool often lands on the same stack slot as the one it replaced.
thread_local uint64_t tls_owner = 0;
std::atomic<uint64_t> next_owner{1};
}  // namespace

BufferPool::Local*& BufferPool::tls() {
    thread_local Local* slot = nullptr;
    return slot;
}

BufferPool::BufferPool(uint32_t unit, uint64_t budget_bytes, uint32_t alignment)
    : unit_(unit), alignment_(alignment), budget_(budget_bytes), owner_(next_owner.fetch_add(1)) {
    // Classes unit * 2^k while they fit in uint32_t; size 0 = class absent.
    for (uint32_t k = 0; k < kNumClasses; ++k) {
        classes_[k].size = (k == 0 || unit <= (UINT32_MAX >> k)) ? unit << k : 0;
    }
}

BufferPool::~BufferPool() {
    // Every Buf must already be released: live blocks would retire into
    // this freed pool.
    for (auto& l : locals_) {
        for (auto& fl : l->free) drain(fl);
        drain(l->retired);
    }
    for (auto& c : classes_) drain(c.free);
    drain(retired_);
}

void BufferPool::drain(std::vector<BufControl*>& v) {
    for (BufControl* c : v) {
        aligned_free(c->data);
        delete c;
    }
    v.clear();
}

void BufferPool::free_block(BufControl* c) noexcept {
    aligned_free(c->data);
    delete c;
}

uint32_t BufferPool::class_index(uint32_t bytes) const noexcept {
    if (bytes <= unit_) return 0;
    const uint32_t k = std::bit_width(bytes - 1) - (std::bit_width(unit_) - 1);  // ceil(log2(bytes/unit))
    return k < kNumClasses && classes_[k].size != 0 ? k : kNoClass;
}

BufControl* BufferPool::new_block(uint32_t cls, uint32_t bytes) {
    const uint32_t size = cls == kNoClass ? bytes : classes_[cls].size;
    auto* c = new BufControl();
    c->pool = this;
    c->data = static_cast<std::byte*>(aligned_alloc(alignment_, size));
    c->capacity = size;
    c->cls = cls;
    return c;
}

BufferPool::Local& BufferPool::local() {
    if (tls_owner != owner_ || tls() == nullptr) {
        auto l = std::make_unique<Local>();
        std::lock_guard<std::mutex> lock(mu_);
        tls() = l.get();
        tls_owner = owner_;
        locals_.push_back(std::move(l));
    }
    return *tls();
}

void BufferPool::refill(Local& l, uint32_t cls) {
    // Top up this thread's cache from the shared arena so the next
    // allocations of the class stay lock-free.
    std::lock_guard<std::mutex> lock(mu_);
    auto& shared = classes_[cls].free;
    size_t n = std::min<size_t>(kLocalFreePerClass, shared.size());
    for (size_t i = 0; i < n; ++i) {
        l.free[cls].push_back(shared.back());
        shared.pop_back();
    }
}

Buf BufferPool::allocate(uint32_t bytes) {
    if (bytes == 0) bytes = 1;
    Local& l = local();
    const uint32_t cls = class_index(bytes);
    BufControl* c = nullptr;
    if (cls != kNoClass) {
        auto& fl = l.free[cls];
        if (!fl.empty()) {
            c = fl.back();
            fl.pop_back();
        } else {
            std::lock_guard<std::mutex> lock(mu_);
            auto& shared = classes_[cls].free;
            if (!shared.empty()) {
                c = shared.back();
                shared.pop_back();
            }
        }
        if (c != nullptr) {
            retained_.fetch_sub(c->capacity, std::memory_order_relaxed);
        } else {
            c = new_block(cls, 0);
        }
        if (l.free[cls].empty()) refill(l, cls);
    } else {
        c = new_block(kNoClass, bytes);
    }
    c->refs.store(1, std::memory_order_release);
    allocated_.fetch_add(1, std::memory_order_relaxed);
    live_.fetch_add(1, std::memory_order_relaxed);
    Buf b;
    b.ctl_ = c;
    b.size_ = bytes;
    return b;
}

void BufferPool::retire(BufControl* c) noexcept {
    live_.fetch_sub(1, std::memory_order_relaxed);
    try {
        Local& l = local();
        l.retired.push_back(c);
        retired_count_.fetch_add(1, std::memory_order_relaxed);
        if (l.retired.size() >= kRetireFlush) flush_retired(l);
    } catch (...) {
        // Out of memory while recording the retirement: the deferred
        // guarantee is dropped for this one block.
        free_block(c);
    }
}

void BufferPool::flush_retired(Local& l) {
    std::lock_guard<std::mutex> lock(mu_);
    retired_.insert(retired_.end(), l.retired.begin(), l.retired.end());
    l.retired.clear();
}

void BufferPool::quiesce() {
    Local& l = local();
    std::vector<BufControl*> r;
    r.swap(l.retired);
    {
        std::lock_guard<std::mutex> lock(mu_);
        r.insert(r.end(), retired_.begin(), retired_.end());
        retired_.clear();
    }
    for (BufControl* c : r) {
        retired_count_.fetch_sub(1, std::memory_order_relaxed);
        // Resurrected (refs 0 -> 1) since its retirement: still live.
        if (c->refs.load(std::memory_order_acquire) != 0) continue;
        // The budget caps retained (free) memory only, never live buffers.
        uint64_t have = retained_.load(std::memory_order_relaxed);
        while (c->cls != kNoClass && have + c->capacity <= budget_) {
            if (retained_.compare_exchange_weak(have, have + c->capacity, std::memory_order_relaxed)) {
                l.free[c->cls].push_back(c);
                c = nullptr;
                break;
            }
        }
        if (c != nullptr) free_block(c);
    }
    quiesces_.fetch_add(1, std::memory_order_relaxed);
}

void BufferPool::quiesce_shared() {
    Local& l = local();
    std::vector<BufControl*> r;
    r.swap(l.retired);
    {
        std::lock_guard<std::mutex> lock(mu_);
        r.insert(r.end(), retired_.begin(), retired_.end());
        retired_.clear();
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (BufControl* c : r) {
        retired_count_.fetch_sub(1, std::memory_order_relaxed);
        if (c->refs.load(std::memory_order_acquire) != 0) continue;
        if (c->cls != kNoClass && retained_.load(std::memory_order_relaxed) + c->capacity <= budget_) {
            retained_.fetch_add(c->capacity, std::memory_order_relaxed);
            classes_[c->cls].free.push_back(c);
            c = nullptr;
        }
        if (c != nullptr) free_block(c);
    }
    quiesces_.fetch_add(1, std::memory_order_relaxed);
}

BufferPool::Stats BufferPool::stats() const {
    Stats s;
    s.allocated_total = allocated_.load(std::memory_order_relaxed);
    s.live_buffers = live_.load(std::memory_order_relaxed);
    s.retained_bytes = retained_.load(std::memory_order_relaxed);
    s.budget_bytes = budget_;
    s.retired_buffers = retired_count_.load(std::memory_order_relaxed);
    s.quiesce_count = quiesces_.load(std::memory_order_relaxed);
    return s;
}

}  // namespace sextant::io
