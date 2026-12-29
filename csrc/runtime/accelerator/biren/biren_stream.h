// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <flagos.h>

namespace biren {

// The guard borrows this handle. Only streams created through the C API
// belong to their callers.
FLAGOS_EXPORT Stream_t GetStreamFromPool(int device, int priority);

}  // namespace biren
