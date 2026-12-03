#include "io/direct_file.hpp"

#include "io/io_error.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>

namespace sextant::io {

namespace {

int open_flags(OpenMode mode) {
    int flags = O_CLOEXEC;
#if defined(__linux__)
    flags |= O_DIRECT;
#elif defined(__APPLE__)
    // No O_DIRECT on macOS: F_NOCACHE below is advisory (dev machines only).
#endif
    switch (mode) {
        case OpenMode::ReadOnly: return flags | O_RDONLY;
        case OpenMode::ReadWrite: return flags | O_RDWR | O_CREAT;
        case OpenMode::CreateTruncate: return flags | O_RDWR | O_CREAT | O_TRUNC;
    }
    return flags;
}

constexpr const char* kNoDirectHint =
    "the filesystem does not support O_DIRECT (tmpfs?) or the file is "
    "mapped by another process; use a directory on a real filesystem";

}  // namespace

DirectFile::DirectFile(const std::string& path, OpenMode mode) : path_(path) {
    fd_ = ::open(path.c_str(), open_flags(mode), 0644);
    if (fd_ < 0) {
        const int err = errno;
        throw os_error("direct open failed for", path, err,
                       (err == EINVAL || err == EPERM) ? kNoDirectHint : "");
    }
#if defined(__APPLE__)
    int opt = 1;
    (void)::fcntl(fd_, F_NOCACHE, &opt);
#endif
}

DirectFile::~DirectFile() { close(); }

DirectFile::DirectFile(DirectFile&& o) noexcept : fd_(o.fd_), path_(std::move(o.path_)) {
    o.fd_ = -1;
}

DirectFile& DirectFile::operator=(DirectFile&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = o.fd_;
        path_ = std::move(o.path_);
        o.fd_ = -1;
    }
    return *this;
}

bool DirectFile::direct_supported(const std::string& dir) {
    static std::atomic<uint32_t> counter{0};
    const std::string probe = dir + "/.sextant_odirect_probe." +
                              std::to_string(::getpid()) + "." +
                              std::to_string(counter.fetch_add(1));
    int fd = ::open(probe.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC |
#if defined(__linux__)
                                  O_DIRECT |
#endif
                                  0,
                    0644);
    if (fd >= 0) {
        ::close(fd);
        ::unlink(probe.c_str());
        return true;
    }
    return false;
}

uint64_t DirectFile::size() const {
    struct stat st;
    if (::fstat(fd_, &st) != 0) throw os_error("fstat failed for", path_, errno);
    return static_cast<uint64_t>(st.st_size);
}

void DirectFile::sync() {
    if (::fdatasync(fd_) != 0) throw os_error("fdatasync failed for", path_, errno);
}

void DirectFile::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

}  // namespace sextant::io
