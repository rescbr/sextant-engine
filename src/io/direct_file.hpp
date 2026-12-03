#pragma once

/// @file direct_file.hpp
/// A file descriptor opened O_DIRECT. No mmap is ever offered or used here:
/// a mapped file would make the kernel convert every direct request on it
/// into a buffered (ARC-cached) one.

#include <cstdint>
#include <string>

namespace sextant::io {

enum class OpenMode {
    ReadOnly,      ///< O_RDONLY | O_DIRECT
    ReadWrite,     ///< O_RDWR | O_CREAT (no truncate) | O_DIRECT
    CreateTruncate,///< O_RDWR | O_CREAT | O_TRUNC | O_DIRECT
};

class DirectFile {
public:
    /// Throws IoError when the filesystem rejects O_DIRECT (tmpfs et al.).
    DirectFile(const std::string& path, OpenMode mode);
    ~DirectFile();

    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    DirectFile(DirectFile&& o) noexcept;
    DirectFile& operator=(DirectFile&& o) noexcept;

    /// Probe whether a directory is on a filesystem that honours O_DIRECT.
    static bool direct_supported(const std::string& dir);

    int fd() const noexcept { return fd_; }
    const std::string& path() const noexcept { return path_; }
    /// Current file size (fstat).
    uint64_t size() const;

    /// fdatasync.
    void sync();

    void close() noexcept;

private:
    int fd_ = -1;
    std::string path_;
};

}  // namespace sextant::io
