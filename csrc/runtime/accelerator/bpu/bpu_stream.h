// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// BPU stream bridge between libflagos (`stream.cc`, `device.cc`, `memory.cc`)
// and the torch_fl BPU backend that owns libs600ops.so and its s600_ctx.
//
// `libflagos` is a separate shared library from `libtorch_fl`. The stream
// objects, current-stream registry and (eventually) runtime stream handles live
// in `csrc/aten/backends/bpu/s600_stream.cc`, because that is where the single
// s600_ctx is opened. This header is the narrow, dependency-free C ABI the two
// libraries share: libflagos only forwards to the function table installed by
// libtorch_fl at load time, and falls back to the legacy sentinel behaviour
// when no table is registered (e.g. a standalone runtime build).
//
// Phase 0 uses host-side placeholder stream tokens and conservative events;
// the table's layout is deliberately independent of the future s600_stream_*
// runtime API, so only s600_stream.cc changes when it lands.

#pragma once

#include <flagos.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FlagosBpuStreamOps {
  Stream_t (*get_default)(int device);
  Stream_t (*get_current)(int device);
  Error_t (*set_current)(int device, Stream_t stream);
  Error_t (*create)(Stream_t* stream, int priority);
  Error_t (*destroy)(Stream_t stream);
  Error_t (*query)(Stream_t stream);
  Error_t (*sync)(Stream_t stream);
  Error_t (*device_sync)(void);
  Error_t (*stream_wait_event)(Stream_t stream, Event_t event, unsigned int flags);
  Error_t (*event_create)(Event_t* event, unsigned int flags);
  Error_t (*event_destroy)(Event_t event);
  Error_t (*event_record)(Event_t event, Stream_t stream);
  Error_t (*event_sync)(Event_t event);
  Error_t (*event_query)(Event_t event);
  Error_t (*event_elapsed)(float* ms, Event_t start, Event_t end);
} FlagosBpuStreamOps;

// Install the torch_fl-side implementation. Called from a static initializer in
// libtorch_fl; idempotent and thread-safe. Passing NULL clears the table.
FLAGOS_EXPORT void FlagosBpuRegisterStreamOps(const FlagosBpuStreamOps* ops);

// Drain the current stream of `device` before a blocking host access. Returns
// Success when no implementation is registered or the runtime is synchronous.
FLAGOS_EXPORT Error_t FlagosBpuSyncCurrentStream(int device);

// Device-wide drain used by DeviceSynchronize() in device.cc.
FLAGOS_EXPORT Error_t FlagosBpuDeviceSynchronize(void);

#ifdef __cplusplus
}
#endif
