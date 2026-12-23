// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <flagos.h>

namespace c10::flagos::nvidia {

// Zero means the caller owns the stream. Tokens distinguish successive
// lifetimes even when the driver recycles a handle.
FLAGOS_EXPORT uint64_t StreamGeneration(Stream_t stream);
FLAGOS_EXPORT Error_t RecordOwnedEvent(Stream_t stream, uint64_t generation, Event_t event);

}  // namespace c10::flagos::nvidia
