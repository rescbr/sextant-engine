#pragma once

/// @file io_error.hpp
/// Error construction for the access layer. All failures are
/// `sextant::Error` with an `ErrorCode`, like the rest of the engine.

#include <sextant/error.hpp>

#include <string>

namespace sextant::io {

/// IoError for a failed syscall: "<what> '<path>': <errno text> (hint)".
Error os_error(const char* what, const std::string& path, int err,
               const char* hint = "");

/// InvalidParam for a request that violates the alignment contract.
Error align_error(const std::string& what);

/// Text for an errno value (thread safe).
std::string errno_text(int err);

}  // namespace sextant::io
