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

// S600 BPU stream registry and async-sync hook (torch_fl side).
//
// Phase 0 keeps the runtime submission path synchronous. What is real here is
// the torch-visible stream identity:
//   * one default stream per device, process lifetime;
//   * a thread-local current stream per device;
//   * owned streams for torch.Stream / flagos.Stream (distinct non-null
//     handles, which c10 encodes in StreamId);
//   * conservative events: record stamps the stream, synchronize waits for
//     that stream, query reports completion once recorded (the stream has no
//     queued work to observe in Phase 0; Phase 2 swaps in runtime events).
//
// The libflagos runtime calls the public flagos.h stream API; stream.cc in
// runtime/accelerator/bpu forwards it to the table registered at the bottom of
// this file. When the s600-ops stream API lands, only the marked functions
// below (StreamSynchronize, StreamQuery, DeviceSync, StreamCreate/Destroy,
// Event*) need to call into the library; the registry and torch integration
// stay the same.

#include "s600_stream.h"

#include <flagos.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "runtime/accelerator/bpu/bpu_stream.h"

// flagos.h forward-declares these as opaque C structs.
struct Stream {
  uint64_t id = 0;
  bool owned = false;
};

struct Event {
  std::chrono::steady_clock::time_point stamp{};
  ::Stream* stream = nullptr;
  bool recorded = false;
};

namespace flagos {
namespace bpu {
namespace s600 {
namespace {

using Clock = std::chrono::steady_clock;

std::mutex g_stream_mutex;
std::unordered_map<int, ::Stream*> g_default_streams;
std::unordered_set<::Stream*> g_owned_streams;
uint64_t g_next_stream_id = 1;

thread_local std::unordered_map<int, ::Stream*> tls_current_streams;

std::mutex g_stats_mutex;
std::map<std::string, uint64_t> g_sync_stats;

int ResolveDevice(int device) {
  if (device >= 0) return device;
  int current = 0;
  if (::GetDevice(&current) != Success) return 0;
  return current;
}

::Stream* DefaultStreamLocked(int device) {
  auto it = g_default_streams.find(device);
  if (it != g_default_streams.end()) return it->second;
  // The default stream is intentionally leaked: the allocator, guard and
  // Python objects can call into this layer during static destruction.
  auto* stream = new ::Stream();
  stream->id = 0;
  stream->owned = false;
  g_default_streams.emplace(device, stream);
  return stream;
}

::Stream* DefaultStreamRaw(int device) {
  const int dev = ResolveDevice(device);
  std::lock_guard<std::mutex> lock(g_stream_mutex);
  return DefaultStreamLocked(dev);
}

bool EnvTruthy(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return false;
  if (std::strcmp(value, "0") == 0 || std::strcmp(value, "false") == 0 ||
      std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0) {
    return false;
  }
  return true;
}

bool DebugEnabled() { return EnvTruthy("FLAGOS_S600_ASYNC_DEBUG"); }

void RecordSync(const char* reason) {
  std::lock_guard<std::mutex> lock(g_stats_mutex);
  ++g_sync_stats[reason != nullptr ? reason : "(null)"];
}

// --- callbacks for libflagos (see bpu_stream.h) -------------------------

Stream_t OpsGetDefault(int device) {
  return static_cast<Stream_t>(DefaultStreamRaw(device));
}

Stream_t OpsGetCurrent(int device) {
  return static_cast<Stream_t>(CurrentStream(device));
}

Error_t OpsSetCurrent(int device, Stream_t stream) {
  SetCurrentStream(static_cast<StreamHandle>(stream), device);
  return Success;
}

Error_t OpsCreate(Stream_t* stream, int priority) {
  if (stream == nullptr) return ErrorUnknown;
  *stream = static_cast<Stream_t>(StreamCreate(priority));
  return Success;
}

Error_t OpsDestroy(Stream_t stream) {
  StreamDestroy(static_cast<StreamHandle>(stream));
  return Success;
}

Error_t OpsQuery(Stream_t stream) {
  return StreamQuery(static_cast<StreamHandle>(stream)) ? Success : ErrorNotReady;
}

Error_t OpsSync(Stream_t stream) {
  StreamSynchronize(static_cast<StreamHandle>(stream));
  return Success;
}

Error_t OpsDeviceSync() {
  DeviceSync();
  return Success;
}

Error_t OpsStreamWaitEvent(Stream_t /*stream*/, Event_t /*event*/,
                           unsigned int /*flags*/) {
  // Phase 0: no queued work, so any recorded event is already complete. Phase 2
  // turns this into a runtime stream-wait.
  return Success;
}

Error_t OpsEventCreate(Event_t* event, unsigned int /*flags*/) {
  if (event == nullptr) return ErrorUnknown;
  *event = static_cast<Event_t>(EventCreate());
  return Success;
}

Error_t OpsEventDestroy(Event_t event) {
  EventDestroy(static_cast<EventHandle>(event));
  return Success;
}

Error_t OpsEventRecord(Event_t event, Stream_t stream) {
  EventRecord(static_cast<EventHandle>(event), static_cast<StreamHandle>(stream));
  return Success;
}

Error_t OpsEventSync(Event_t event) {
  EventSynchronize(static_cast<EventHandle>(event));
  return Success;
}

Error_t OpsEventQuery(Event_t event) {
  return EventQuery(static_cast<EventHandle>(event)) ? Success : ErrorNotReady;
}

Error_t OpsEventElapsed(float* ms, Event_t start, Event_t end) {
  if (ms == nullptr || start == nullptr || end == nullptr) return ErrorUnknown;
  auto* a = static_cast<::Event*>(static_cast<void*>(start));
  auto* b = static_cast<::Event*>(static_cast<void*>(end));
  if (!a->recorded || !b->recorded) return ErrorNotReady;
  const std::chrono::duration<float, std::milli> delta = b->stamp - a->stamp;
  *ms = delta.count();
  return Success;
}

}  // namespace

// --- public C++ interface (s600_stream.h) --------------------------------

bool AsyncEnabled() { return EnvTruthy("FLAGOS_S600_ASYNC"); }

StreamHandle DefaultStream(int device) {
  return static_cast<StreamHandle>(DefaultStreamRaw(device));
}

StreamHandle CurrentStream(int device) {
  const int dev = ResolveDevice(device);
  auto it = tls_current_streams.find(dev);
  if (it != tls_current_streams.end() && it->second != nullptr) {
    return static_cast<StreamHandle>(it->second);
  }
  return static_cast<StreamHandle>(DefaultStreamRaw(dev));
}

void SetCurrentStream(StreamHandle stream, int device) {
  const int dev = ResolveDevice(device);
  if (stream == nullptr) {
    tls_current_streams.erase(dev);
    return;
  }
  tls_current_streams[dev] = static_cast<::Stream*>(stream);
}

StreamHandle StreamCreate(int /*priority*/) {
  auto* stream = new ::Stream();
  {
    std::lock_guard<std::mutex> lock(g_stream_mutex);
    stream->id = g_next_stream_id++;
    stream->owned = true;
    g_owned_streams.insert(stream);
  }
  return static_cast<StreamHandle>(stream);
}

void StreamDestroy(StreamHandle handle) {
  if (handle == nullptr) return;
  auto* stream = static_cast<::Stream*>(handle);
  bool owned = false;
  {
    std::lock_guard<std::mutex> lock(g_stream_mutex);
    owned = g_owned_streams.erase(stream) > 0;
  }
  if (!owned) return;
  // Do not leave a dangling pointer in this thread's current-stream slot.
  for (auto& entry : tls_current_streams) {
    if (entry.second == stream) entry.second = nullptr;
  }
  delete stream;
}

void StreamSynchronize(StreamHandle handle) {
  // Phase 0: every op has already completed synchronously. When the runtime
  // stream API lands, wait on the handle's s600_stream here.
  (void)handle;
}

bool StreamQuery(StreamHandle handle) {
  // Phase 0: a stream is never busy once observed.
  (void)handle;
  return true;
}

void DeviceSync() {
  // Phase 0: no queued work. Once the runtime API lands this becomes
  // s600_ctx_sync(ctx) (all streams), not just a per-stream loop.
  std::vector<StreamHandle> streams;
  {
    std::lock_guard<std::mutex> lock(g_stream_mutex);
    for (const auto& entry : g_default_streams) {
      streams.push_back(static_cast<StreamHandle>(entry.second));
    }
    for (auto* stream : g_owned_streams) {
      streams.push_back(static_cast<StreamHandle>(stream));
    }
  }
  for (StreamHandle stream : streams) StreamSynchronize(stream);
}

EventHandle EventCreate() {
  auto* event = new ::Event();
  return static_cast<EventHandle>(event);
}

void EventDestroy(EventHandle handle) {
  delete static_cast<::Event*>(handle);
}

void EventRecord(EventHandle handle, StreamHandle stream) {
  auto* event = static_cast<::Event*>(handle);
  if (event == nullptr) return;
  event->stamp = Clock::now();
  event->stream = stream != nullptr
      ? static_cast<::Stream*>(stream)
      : static_cast<::Stream*>(CurrentStream());
  event->recorded = true;
}

void EventSynchronize(EventHandle handle) {
  auto* event = static_cast<::Event*>(handle);
  if (event == nullptr || !event->recorded) return;
  if (event->stream != nullptr) {
    StreamSynchronize(static_cast<StreamHandle>(event->stream));
  }
}

bool EventQuery(EventHandle handle) {
  auto* event = static_cast<::Event*>(handle);
  if (event == nullptr) return false;
  // Phase 0 optimistic completion: recorded means complete because nothing can
  // still be in flight. Phase 2 must ask the runtime event.
  return event->recorded;
}

float EventElapsedTime(EventHandle start, EventHandle end) {
  float ms = 0.0f;
  OpsEventElapsed(&ms, static_cast<Event_t>(start), static_cast<Event_t>(end));
  return ms;
}

void StreamSync(const char* reason) {
  const bool debug = DebugEnabled();
  const bool async = AsyncEnabled();
  if (!debug && !async) return;
  if (debug) RecordSync(reason);
  if (async) {
    int device = 0;
    if (::GetDevice(&device) != Success) device = 0;
    StreamSynchronize(CurrentStream(device));
  }
}

std::vector<std::pair<std::string, uint64_t>> AsyncDebugStats() {
  std::lock_guard<std::mutex> lock(g_stats_mutex);
  return {g_sync_stats.begin(), g_sync_stats.end()};
}

void ResetAsyncDebugStats() {
  std::lock_guard<std::mutex> lock(g_stats_mutex);
  g_sync_stats.clear();
}

namespace {

const FlagosBpuStreamOps kFlagosBpuStreamOps = {
    &OpsGetDefault,
    &OpsGetCurrent,
    &OpsSetCurrent,
    &OpsCreate,
    &OpsDestroy,
    &OpsQuery,
    &OpsSync,
    &OpsDeviceSync,
    &OpsStreamWaitEvent,
    &OpsEventCreate,
    &OpsEventDestroy,
    &OpsEventRecord,
    &OpsEventSync,
    &OpsEventQuery,
    &OpsEventElapsed,
};

struct StreamOpsRegistrar {
  StreamOpsRegistrar() { FlagosBpuRegisterStreamOps(&kFlagosBpuStreamOps); }
};

StreamOpsRegistrar g_stream_ops_registrar;

}  // namespace

}  // namespace s600
}  // namespace bpu
}  // namespace flagos
