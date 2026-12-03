#include "io/io_error.hpp"

#include <cstring>
#include <string>

namespace sextant::io {

std::string errno_text(int err) {
    return std::strerror(err);
}

Error os_error(const char* what, const std::string& path, int err,
               const char* hint) {
    std::string msg = std::string(what) + " '" + path + "': " + std::strerror(err);
    if (hint && *hint) msg += std::string(" (") + hint + ")";
    return Error(ErrorCode::IoError, msg);
}

Error align_error(const std::string& what) {
    return Error(ErrorCode::InvalidParam,
                 what + "; align the request to the engine's unit()/read_align() "
                       "(see docs/io-access-layer.md)");
}

}  // namespace sextant::io
