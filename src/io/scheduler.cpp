#include "io/scheduler.hpp"

#include "io/io_error.hpp"

#include <algorithm>
#include <limits>

namespace sextant::io {

namespace {
std::string num(uint64_t v) { return std::to_string(v); }
}  // namespace

uint64_t Run::end() const noexcept {
    const ReadReq& last = reqs.back();
    return last.offset + last.len;
}

size_t Run::bytes() const noexcept {
    size_t n = 0;
    for (const ReadReq& r : reqs) n += r.len;
    return n;
}

void validate(ReadReqs reqs, uint32_t read_align, uint64_t file_size) {
    const std::string a = num(read_align);
    for (const ReadReq& r : reqs) {
        if (!r.dst || r.dst->size() < r.len) {
            throw align_error("read request at offset " + num(r.offset) +
                              ": dst buffer is null or smaller than len " + num(r.len));
        }
        if (r.len == 0 || r.len % read_align != 0) {
            throw align_error("read request at offset " + num(r.offset) +
                              ": len " + num(r.len) + " must be a positive multiple of " + a);
        }
        if (r.offset % read_align != 0) {
            throw align_error("read request offset " + num(r.offset) +
                              " must be a multiple of " + a);
        }
        // The last page may be short (file size not page aligned): a read
        // is valid up to the end of the page that contains the last byte and
        // completes with bytes < len (short read).
        const uint64_t limit = (file_size + read_align - 1) / read_align * read_align;
        if (r.offset >= limit || r.len > limit - r.offset) {
            throw align_error("read request at offset " + num(r.offset) + " len " +
                              num(r.len) + " reaches past the end of the file (size " +
                              num(file_size) + ")");
        }
        if (reinterpret_cast<uintptr_t>(r.dst->data()) % read_align != 0) {
            throw align_error("read request at offset " + num(r.offset) +
                              ": dst buffer is not " + a + "-byte aligned (use engine.pool().allocate())");
        }
    }
}

std::vector<Run> schedule(ReadReqs reqs, uint64_t coalesce_gap, size_t max_iov) {
    std::vector<ReadReq> sorted(reqs.begin(), reqs.end());
    std::stable_sort(sorted.begin(), sorted.end(), [](const ReadReq& a, const ReadReq& b) {
        if (a.offset != b.offset) return a.offset < b.offset;
        return a.len < b.len;
    });
    if (max_iov == 0) max_iov = 1;
    std::vector<Run> runs;
    for (const ReadReq& r : sorted) {
        if (!runs.empty()) {
            Run& last = runs.back();
            const uint64_t prev_end = last.end();
            if (r.offset < prev_end) {
                throw Error(ErrorCode::InvalidParam,
                            "overlapping read requests at offsets " + num(prev_end) +
                            " and " + num(r.offset) + "; merge them into one request");
            }
            const bool fits = last.reqs.size() < max_iov;
            if (fits && r.offset - prev_end <= coalesce_gap) {
                last.reqs.push_back(r);
                continue;
            }
        }
        Run run;
        run.reqs.push_back(r);
        runs.push_back(std::move(run));
    }
    return runs;
}

}  // namespace sextant::io
