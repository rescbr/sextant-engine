#pragma once

/// @file ivf_tree_mutate.hpp
/// Canonical include for mutation consumers (C ABI mutation entry
/// points, internal tests). The mutation implementation itself lives in
/// ivf_tree_mutate.cpp as IVFTreeIndex member functions declared in the
/// INTERNAL section of tree/ivf_tree_index.hpp: insert_batch,
/// delete_batch, vacuum, live_count.
///
/// Contract (see that section): writable open only; single-writer,
/// multi-reader; plane-bearing indexes refuse mutation; per-leaf
/// quantizer state is never refit on the append path.

#include "tree/ivf_tree_index.hpp"
