#include "io_build_config.hpp"

#include "io/unit_detect.hpp"

#include "io/aligned_alloc.hpp"
#include "io/io_error.hpp"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace sextant::io {

namespace {

constexpr uint64_t kZfsSuperMagic = 0x2fc12fc1;  // ZFS_SUPER_MAGIC

bool is_pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

uint32_t round_pow2(uint32_t v) noexcept {
    return is_pow2(v) ? v : uint32_t{1} << std::bit_width(v);
}

std::string read_text(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/// mountinfo escapes space, tab, newline and backslash as \040 \011 \012 \134.
std::string unescape(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size()) {
            int v = 0;
            for (size_t k = 1; k <= 3; ++k) {
                const char c = s[i + k];
                if (c < '0' || c > '7') { v = -1; break; }
                v = v * 8 + (c - '0');
            }
            if (v >= 0) {
                out.push_back(static_cast<char>(v));
                i += 3;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

}  // namespace

uint32_t compute_unit(uint32_t page, bool is_zfs, bool recordsize_known,
                      uint32_t recordsize, uint32_t override_unit,
                      uint32_t zfs_default_unit) {
    if (override_unit != 0) {
        if (!is_pow2(override_unit) || override_unit < page) {
            throw align_error("unit_override " + std::to_string(override_unit) +
                              " must be a power of two >= the page size " +
                              std::to_string(page));
        }
        return override_unit;
    }
    uint32_t unit = page;
    if (is_zfs) {
        unit = std::max(unit, recordsize_known ? round_pow2(recordsize) : zfs_default_unit);
    }
    return round_pow2(unit);
}

bool mountinfo_lookup(std::string_view mountinfo, const std::string& abs_path,
                      std::string& source) {
    if (abs_path.empty() || abs_path.front() != '/') return false;
    size_t best_len = 0;
    size_t pos = 0;
    while (pos < mountinfo.size()) {
        size_t eol = mountinfo.find('\n', pos);
        std::string_view line = mountinfo.substr(pos, eol == std::string_view::npos ? eol : eol - pos);
        pos = eol == std::string_view::npos ? mountinfo.size() : eol + 1;
        // id parent major:minor root mountpoint options [optional...] - fstype source superopts
        std::vector<std::string_view> f;
        size_t start = 0;
        for (;;) {
            size_t sp = line.find(' ', start);
            f.push_back(line.substr(start, sp == std::string_view::npos ? sp : sp - start));
            if (sp == std::string_view::npos) break;
            start = sp + 1;
        }
        size_t sep = 6;
        while (sep < f.size() && f[sep] != "-") ++sep;
        if (f.size() < 7 || sep + 2 >= f.size()) continue;
        const std::string mp = unescape(f[4]);
        const bool prefix = mp == "/" || abs_path == mp ||
                            (abs_path.size() > mp.size() &&
                             abs_path.compare(0, mp.size(), mp) == 0 && abs_path[mp.size()] == '/');
        if (prefix && mp.size() >= best_len) {
            best_len = mp.size();
            source.assign(f[sep + 2]);
        }
    }
    return best_len > 0;
}

std::string pool_from_source(const std::string& source) {
    const size_t slash = source.find('/');
    return slash == std::string::npos ? source : source.substr(0, slash);
}

#if SEXTANT_IO_HAVE_ZFS_IOCTL
#include SEXTANT_IO_ZFS_IOCTL_HEADER

// ZFS_IOC_OBJSET_STATS answers with the dataset's properties as a packed
// nvlist in zc_nvlist_dst (zfs_ioc_objset_stats_impl in OpenZFS zfs_ioctl.c).
static bool zfs_recordsize(const std::string& dataset, uint32_t& out) {
    int zfd = ::open("/dev/zfs", O_RDWR | O_CLOEXEC);
    if (zfd < 0) return false;
    zfs_cmd_t zc {};
    std::snprintf(zc.zc_name, sizeof(zc.zc_name), "%s", dataset.c_str());
    std::vector<char> buf(64 * 1024);
    zc.zc_nvlist_dst = reinterpret_cast<uintptr_t>(buf.data());
    zc.zc_nvlist_dst_size = buf.size();
    const bool ok_ioctl = ::ioctl(zfd, ZFS_IOC_OBJSET_STATS, &zc) == 0;
    ::close(zfd);
    if (!ok_ioctl) return false;
    nvlist_t* nv = nullptr;
    if (nvlist_unpack(buf.data(), zc.zc_nvlist_dst_size, &nv, 0) != 0) return false;
    uint64_t v = 0;
    const bool ok = nvlist_lookup_uint64(nv, "recordsize", &v) == 0 && v > 0 && v <= UINT32_MAX;
    nvlist_free(nv);
    if (ok) out = static_cast<uint32_t>(v);
    return ok;
}
#else
static bool zfs_recordsize(const std::string&, uint32_t&) { return false; }
#endif

UnitInfo detect_unit(int fd, const std::string& path, const IoConfig& cfg) {
    UnitInfo u;
    u.page_size = page_size();
    struct statfs sfs {};
    if (::fstatfs(fd, &sfs) == 0) u.is_zfs = sfs.f_type == kZfsSuperMagic;
#ifdef STATX_DIOALIGN
    struct statx stx {};
    if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
        (stx.stx_mask & STATX_DIOALIGN) != 0) {
        u.dio_align = static_cast<uint32_t>(stx.stx_dio_mem_align);
    }
#endif
    if (u.dio_align < u.page_size) u.dio_align = u.page_size;

    if (u.is_zfs && cfg.unit_override == 0) {
        char resolved[PATH_MAX];
        const std::string abs = ::realpath(path.c_str(), resolved) ? std::string(resolved) : path;
        if (mountinfo_lookup(read_text("/proc/self/mountinfo"), abs, u.fs_source)) {
            u.recordsize_known = zfs_recordsize(u.fs_source, u.recordsize);
        }
    }
    u.unit = compute_unit(u.page_size, u.is_zfs, u.recordsize_known, u.recordsize,
                          cfg.unit_override, cfg.zfs_default_unit);
    if (cfg.unit_override != 0) u.note = "config unit_override";
    else if (!u.is_zfs) u.note = "page size (non-ZFS filesystem)";
    else if (u.recordsize_known) u.note = "ZFS recordsize via ZFS_IOC_OBJSET_STATS";
    else u.note = "ZFS recordsize unknown: zfs_default_unit (no <sys/zfs_ioctl.h> at "
                  "build time, or /dev/zfs not accessible)";
    return u;
}

}  // namespace sextant::io
