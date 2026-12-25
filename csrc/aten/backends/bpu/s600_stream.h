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

// S600 BPU stream and async-submission interface (torch_fl side).
//
// The actual runtime stream lives here rather than in libflagos: this is the
// library that opens libs600ops.so and owns its single s600_ctx, so it is also
// where the future s600_stream_* handles must be created. `libflagos`'s
// runtime/accelerator/bpu/stream.cc forwards the public flagos.h stream calls
// to this implementation through the C table in bpu_stream.h.
//
// Phase 0 (this change): real torch-visible stream identity, per-device
// default stream and thread-local current stream, create/destroy/query/sync,
// conservative events, and the `StreamSync(reason)` async hook. All operations
// remain synchronous; `FLAGOS_S600_ASYNC` defaults to 0 and disables the hook's
// wait (debug counting can be enabled independently).

#include <flagos.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace flagos {
namespace bpu {
namespace s600 {

using StreamHandle = void*;
using EventHandle = void*;

// Stream registry. `device < 0` means the current flagos device.
StreamHandle DefaultStream(int device = -1);
StreamHandle CurrentStream(int device = -1);
void SetCurrentStream(StreamHandle stream, int device = -1);

StreamHandle StreamCreate(int priority = 0);
void StreamDestroy(StreamHandle stream);
bool StreamSynchronize(StreamHandle stream);
bool StreamQuery(StreamHandle stream);
bool DeviceSync();

EventHandle EventCreate();
void EventDestroy(EventHandle event);
void EventRecord(EventHandle event, StreamHandle stream = nullptr);
bool EventSynchronize(EventHandle event);
bool EventQuery(EventHandle event);
float EventElapsedTime(EventHandle start, EventHandle end);

// Runtime stream handle for the current torch stream (attaches lazily), and
// whether an async enqueue is possible on it. Async submission is restricted
// to the default stream in Phase 1; a non-default stream stays synchronous.
void* CurrentRuntimeStream();
bool AsyncActiveForCurrent();

// True when FLAGOS_S600_ASYNC is set to a truthy value. Read dynamically so
// tests and A/B runs can toggle it without re-importing the extension.
bool AsyncEnabled();

// Wait for the current stream before a host read/write or a synchronous
// library call. A no-op when async is disabled; when FLAGOS_S600_ASYNC_DEBUG
// is set, every call increments a per-reason counter regardless of the async
// setting so a profile can show which sync points still fire.
void StreamSync(const char* reason);

// Debug counters for FLAGOS_S600_ASYNC_DEBUG.
FLAGOS_EXPORT std::vector<std::pair<std::string, uint64_t>> AsyncDebugStats();
FLAGOS_EXPORT void ResetAsyncDebugStats();
// Subset of StreamSync calls that actually drained pending async work (i.e.
// AsyncWorkPending() was true), keyed by reason.
FLAGOS_EXPORT std::vector<std::pair<std::string, uint64_t>> AsyncDrainStats();
FLAGOS_EXPORT void ResetAsyncDrainStats();

}  // namespace s600
}  // namespace bpu
}  // namespace flagos
