#include "io/zfs_iostats.hpp"

#include <charconv>
#include <string>
#include <system_error>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace sextant::io {

namespace {

bool parse_u64(std::string_view s, uint64_t& out) noexcept {
    const size_t lead = s.find_first_not_of(" ");
    if (lead == std::string_view::npos) return false;
    s.remove_prefix(lead);
    // kstat prints hexadecimal values with a 0x prefix for some counters.
    int base = (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
    if (base == 16) s.remove_prefix(2);
    uint64_t v = 0;
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v, base);
    if (ec != std::errc{} || p != s.data() + s.size()) return false;  // whole token must parse
    out = v;
    return true;
}

bool read_small_file(const std::string& path, std::string& out) noexcept {
#if defined(__linux__)
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[16384];
    out.clear();
    for (;;) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return true;
#else
    (void)path; (void)out;
    return false;
#endif
}

}  // namespace

ZfsIoStats zfs_delta(const ZfsIoStats& a, const ZfsIoStats& b) noexcept {
    ZfsIoStats d;
    d.direct_read_bytes = b.direct_read_bytes > a.direct_read_bytes
                              ? b.direct_read_bytes - a.direct_read_bytes : 0;
    d.direct_read_count = b.direct_read_count > a.direct_read_count
                              ? b.direct_read_count - a.direct_read_count : 0;
    d.arc_read_bytes = b.arc_read_bytes > a.arc_read_bytes ? b.arc_read_bytes - a.arc_read_bytes : 0;
    d.cached_bytes = b.cached_bytes > a.cached_bytes ? b.cached_bytes - a.cached_bytes : 0;
    d.valid = a.valid && b.valid;
    return d;
}

/// kstat layout: header line, "name type data", then `<name> <type> <value>`.
bool parse_kstat_iostats(std::string_view text, ZfsIoStats& out) noexcept {
    uint64_t v = 0;
    bool direct_bytes = false, direct_count = false, arc = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        std::string_view line = text.substr(pos, eol == std::string_view::npos ? eol : eol - pos);
        pos = eol == std::string_view::npos ? text.size() : eol + 1;
        size_t sp1 = line.find(' ');
        if (sp1 == std::string_view::npos) continue;
        // Columns are padded: <name> <spaces> <type> <spaces> <value>.
        const size_t type = line.find_first_not_of(' ', sp1);
        if (type == std::string_view::npos) continue;
        const size_t sp2 = line.find(' ', type);
        if (sp2 == std::string_view::npos) continue;
        std::string_view name = line.substr(0, sp1);
        std::string_view value = line.substr(sp2 + 1);
        if (!parse_u64(value, v)) continue;
        if (name == "direct_read_bytes") { out.direct_read_bytes = v; direct_bytes = true; }
        else if (name == "direct_read_count") { out.direct_read_count = v; direct_count = true; }
        else if (name == "arc_read_bytes") { out.arc_read_bytes = v; arc = true; }
    }
    return direct_bytes && direct_count && arc;
}

bool parse_meminfo_cached(std::string_view text, uint64_t& cached_bytes) noexcept {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        std::string_view line = text.substr(pos, eol == std::string_view::npos ? eol : eol - pos);
        pos = eol == std::string_view::npos ? text.size() : eol + 1;
        if (!line.starts_with("Cached:")) continue;
        std::string_view value = line.substr(7);
        const size_t digit = value.find_first_not_of(' ');
        if (digit == std::string_view::npos) return false;
        value = value.substr(digit);
        value = value.substr(0, value.find(' '));  // drop the " kB" unit
        uint64_t kb = 0;
        if (!parse_u64(value, kb)) return false;
        cached_bytes = kb * 1024;
        return true;
    }
    return false;
}

bool ZfsIoSampler::sample(ZfsIoStats& out) const noexcept {
    out.valid = false;
#if defined(__linux__)
    if (pool_.empty() || pool_.find('/') != std::string::npos) return false;
    std::string kstat, meminfo;
    if (!read_small_file("/proc/spl/kstat/zfs/" + pool_ + "/iostats", kstat)) return false;
    if (!read_small_file("/proc/meminfo", meminfo)) return false;
    ZfsIoStats s;
    if (!parse_kstat_iostats(kstat, s)) return false;
    if (!parse_meminfo_cached(meminfo, s.cached_bytes)) return false;
    s.valid = true;
    out = s;
    return true;
#else
    return false;
#endif
}

}  // namespace sextant::io
