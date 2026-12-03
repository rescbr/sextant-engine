#pragma once
// Shared helpers for the src/io test suites.
#include <gtest/gtest.h>

#include "io/aligned_alloc.hpp"
#include "io/direct_file.hpp"
#include "io/io_config.hpp"

#include <cstdlib>
#include <string>
#include <vector>

namespace io_test {

/// First directory (build dir, then /var/tmp, /tmp) whose filesystem accepts
/// O_DIRECT; "" when none does (e.g. everything on tmpfs).
inline std::string direct_dir() {
    const char* env = std::getenv("SEXTANT_TEST_TMPDIR");
    const std::string candidates[] = {std::string(env ? env : ""), std::string("."),
                                      std::string("/var/tmp"), std::string("/tmp")};
    for (const std::string& d : candidates) {
        if (!d.empty() && sextant::io::DirectFile::direct_supported(d)) return d;
    }
    return "";
}

inline std::string temp_path(const std::string& dir, const char* name) {
    return dir + "/sextant_io_test_" + name + "." + std::to_string(::getpid());
}

/// Small unit for tests: keeps files tiny and the classes predictable.
inline sextant::io::IoConfig test_config() {
    sextant::io::IoConfig cfg;
    cfg.unit_override = sextant::io::page_size();
    return cfg;
}

}  // namespace io_test

// Binds `dir` to an O_DIRECT capable directory or skips the test.
#define IO_DIRECT_OR_SKIP(dir)                               \
    std::string dir = io_test::direct_dir();                 \
    if (dir.empty()) GTEST_SKIP() << "no directory accepts O_DIRECT (tmpfs only?)"
