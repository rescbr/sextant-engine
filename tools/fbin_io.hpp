#pragma once

/// @file fbin_io.hpp
/// Shared .fbin I/O helpers for the Sextant CLI tools.
///
/// .fbin layout: [u32 n][u32 dim][n × dim × float32] (row-major).
/// Used by sextant_cli.cpp and benchmark.cpp (single-vector random access +
/// exact L2-squared distance for rerank). pq_explore.cpp bulk-loads whole
/// files and has its own reader.
///
/// Every read goes through the I/O access layer (O_DIRECT into a pooled
/// buffer, page-rounded request, one memcpy to the caller): an fbin that a
/// tool touches never enters the page cache or the ZFS ARC, and nothing
/// mmaps it (a mapped file would turn direct requests on it buffered).

#include "io/engine.hpp"
#include "sextant/error.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace sextant::fbin_io {

/// .fbin on-disk header (just n and dim; the rest is the float payload).
struct FbinHeader {
    uint32_t n = 0;
    uint32_t dim = 0;
};

/// Direct-I/O reader for one .fbin file (float32 files only for row reads).
class FbinReader {
public:
    /// Throws sextant::Error when the file cannot be opened for direct I/O
    /// or carries a zero n/dim header.
    explicit FbinReader(const std::string& path) : path_(path) {
        try {
            engine_ = io::open_engine(path, io::OpenMode::ReadOnly);
        } catch (const Error& e) {
            throw Error(ErrorCode::IoError,
                        "FbinReader: cannot open '" + path +
                            "' for direct I/O: " + e.what());
        }
        const uint64_t bytes = std::filesystem::file_size(path);
        file_pages_ = (bytes + kPage - 1) / kPage;
        io::Buf page = read_pages_(0, 1);
        std::memcpy(&hdr_.n, page.data(), 4);
        std::memcpy(&hdr_.dim, page.data() + 4, 4);
        page.unpin();
        if (hdr_.dim == 0 || bytes < 8 + static_cast<uint64_t>(hdr_.n) * hdr_.dim * 4)
            throw Error(ErrorCode::CorruptIndex,
                        "FbinReader: truncated or malformed .fbin: " + path);
    }

    const FbinHeader& header() const { return hdr_; }
    const std::string& path() const { return path_; }

    /// Rows [first, first+n) into `dst` (n × dim floats). One page-rounded
    /// request per call (clamped to at most 64 MiB: longer ranges are
    /// split), never a sub-unit device read.
    void read_rows(uint64_t first, uint64_t n, float* dst) const {
        if (n == 0) return;
        const uint64_t row_bytes = static_cast<uint64_t>(hdr_.dim) * 4;
        constexpr uint64_t kMax = 64ull << 20;
        while (n > 0) {
            const uint64_t take = std::min<uint64_t>(n, kMax / row_bytes);
            const uint64_t off = 8 + first * row_bytes;
            const uint64_t len = take * row_bytes;
            const uint64_t pg0 = off / kPage;
            const uint64_t pg1 = std::min(file_pages_, (off + len + kPage - 1) / kPage);
            io::Buf raw = read_pages_(pg0, pg1);
            const uint64_t avail = (pg1 - pg0) * kPage - (off - pg0 * kPage);
            std::memcpy(dst, raw.data() + (off - pg0 * kPage),
                        static_cast<size_t>(std::min(len, avail)));
            raw.unpin();
            engine_->pool().quiesce();
            dst += static_cast<size_t>(take) * hdr_.dim;
            first += take;
            n -= take;
        }
    }

    /// Whole file into `out` (header excluded; n × dim floats).
    void read_all(std::vector<float>& out) const {
        out.resize(static_cast<size_t>(hdr_.n) * hdr_.dim);
        read_rows(0, hdr_.n, out.data());
    }

    /// The access-layer engine (for callers streaming with their own
    /// buffers through the same handle).
    io::Engine& engine() const { return *engine_; }

private:
    io::Buf read_pages_(uint64_t pg0, uint64_t pg1) const {
        io::Buf b = engine_->pool().allocate(static_cast<uint32_t>((pg1 - pg0) * kPage));
        std::vector<io::ReadReq> reqs{
            io::ReadReq{pg0 * kPage, static_cast<uint32_t>((pg1 - pg0) * kPage), &b}};
        engine_->submit(reqs);
        std::vector<io::ReadDone> done(1);
        size_t got = 0;
        while (got < 1 && engine_->reap(1, std::span(done.data(), 1)) > 0) ++got;
        engine_->wait_all();
        if (got != 1)
            throw Error(ErrorCode::IoError,
                        "FbinReader: incomplete read on '" + path_ + "'");
        return b;
    }

    static constexpr uint64_t kPage = 4096;
    std::string path_;
    std::unique_ptr<io::Engine> engine_;
    FbinHeader hdr_{};
    uint64_t file_pages_ = 0;
};

/// Read the (n, dim) header from a .fbin file. Returns false on open/read
/// error (direct I/O refused, missing file, bad header).
inline bool read_fbin_header(const std::string& path, FbinHeader& out) {
    try {
        FbinReader r(path);
        out = r.header();
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

/// Read a single vector (row `idx`) from a .fbin file into `out` (dim floats).
/// Random access: one page-rounded read, no full-file load.
inline bool read_fbin_vector(const std::string& path, uint32_t dim, uint64_t idx,
                              std::vector<float>& out) {
    try {
        FbinReader r(path);
        if (r.header().dim != dim || idx >= r.header().n) return false;
        out.resize(dim);
        r.read_rows(idx, 1, out.data());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

/// Exact L2-squared distance between two float vectors of length `dim`.
inline float l2sq_distance(const float* a, const float* b, uint32_t dim) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < dim; i++) {
        const float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
}

}  // namespace sextant::fbin_io
