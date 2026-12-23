// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <flagos.h>

namespace c10::flagos::nvidia {

// The vendor runtime is independent of libtorch. These are process-wide
// counters for successful cudaMallocHost/cudaFreeHost operations.
struct HostCounter {
  int64_t current = 0, peak = 0, allocated = 0, freed = 0;
};

struct HostTiming {
  int64_t total = 0, count = 0, min = 0, max = 0;
};

struct HostStats {
  HostCounter blocks, bytes;
  HostTiming alloc_time, free_time;
};

FLAGOS_EXPORT HostStats GetHostStats();
FLAGOS_EXPORT void ResetAccumulatedHostStats();
FLAGOS_EXPORT void ResetPeakHostStats();

} // namespace c10::flagos::nvidia
