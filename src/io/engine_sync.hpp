#pragma once

/// @file engine_sync.hpp
/// Explicit constructor of the synchronous engine (`EngineChoice::Sync`).
/// Callers normally go through open_engine(); this exists for harnesses
/// that want to pin the engine kind independently of `IoConfig::engine`.

#include "io/direct_file.hpp"
#include "io/engine.hpp"
#include "io/io_config.hpp"

#include <memory>
#include <string>

namespace sextant::io {

std::unique_ptr<Engine> make_sync_engine(const std::string& path, OpenMode mode,
                                         const IoConfig& cfg);

}  // namespace sextant::io
