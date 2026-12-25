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
#include <c10/util/Exception.h>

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
#include "s600_runtime.h"

// flagos.h forward-declares these as opaque C structs.
struct Stream {
  uint64_t id = 0;
  bool owned = false;
  bool is_default = false;
  void* runtime_stream = nullptr;
  bool runtime_attempted = false;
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
std::unordered_map<std::string, uint64_t> g_async_drain_counts;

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
  stream->is_default = true;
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
  return StreamSynchronize(static_cast<StreamHandle>(stream)) ? Success
                                                              : ErrorUnknown;
}

Error_t OpsDeviceSync() { return DeviceSync() ? Success : ErrorUnknown; }

Error_t OpsStreamWaitEvent(Stream_t /*stream*/, Event_t event,
                           unsigned int /*flags*/) {
  // Phase 1: wait for the event's producing stream (single hardware queue).
  // The runtime stream API has no cross-stream event wait yet.
  auto* ev = static_cast<::Event*>(static_cast<void*>(event));
  if (ev != nullptr && ev->recorded && ev->stream != nullptr) {
    return StreamSynchronize(static_cast<StreamHandle>(ev->stream)) ? Success
                                                                    : ErrorUnknown;
  }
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
  return EventSynchronize(static_cast<EventHandle>(event)) ? Success
                                                           : ErrorUnknown;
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

namespace {

void* RuntimeStreamFor(::Stream* stream) {
  if (stream == nullptr) return nullptr;
  {
    std::lock_guard<std::mutex> lock(g_stream_mutex);
    if (stream->runtime_stream != nullptr) return stream->runtime_stream;
    if (stream->runtime_attempted) return nullptr;
  }
  // Do not hold the stream-registry lock while the runtime opens a ctx or
  // creates a stream: those paths take the runtime lock and must not invert
  // the lock order seen by Submit (runtime -> stream registry).
  if (!AsyncRuntimeAvailable()) return nullptr;
  void* created = AsyncStreamCreate();
  std::lock_guard<std::mutex> lock(g_stream_mutex);
  stream->runtime_attempted = true;
  if (stream->runtime_stream == nullptr) stream->runtime_stream = created;
  return stream->runtime_stream;
}

}  // namespace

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
    stream->is_default = false;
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
  void* runtime_stream = stream->runtime_stream;
  if (runtime_stream != nullptr) {
    // s600_stream_destroy drains the stream's submissions before releasing it.
    AsyncStreamDestroy(runtime_stream);
  }
  delete stream;
}

bool StreamSynchronize(StreamHandle handle) {
  if (handle == nullptr) return true;
  // Avoid attaching/opening the runtime stream on blocking-copy paths while
  // no async work was ever enqueued (FLAGOS_S600_ASYNC=0 default).
  if (!AsyncEnabled() && !AsyncWorkPending()) return true;
  auto* stream = static_cast<::Stream*>(handle);
  void* runtime_stream = RuntimeStreamFor(stream);
  if (runtime_stream == nullptr) return true;
  const bool ok = AsyncStreamSync(runtime_stream);
  if (ok && stream->is_default) {
    // The default stream owns every async submission in Phase 1; its sync also
    // completes any deferred copy-path output copy-outs.
    AsyncClearPending();
  }
  return ok;
}

bool StreamQuery(StreamHandle handle) {
  // libs600ops exposes no stream-status query; the core queue is FIFO and every
  // submitted task is accounted for by stream sync. Report "complete" as the
  // other stream layers do when the runtime cannot answer.
  (void)handle;
  return true;
}

bool DeviceSync() { return AsyncCtxSync(); }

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

bool EventSynchronize(EventHandle handle) {
  auto* event = static_cast<::Event*>(handle);
  if (event == nullptr || !event->recorded) return true;
  if (event->stream != nullptr) {
    return StreamSynchronize(static_cast<StreamHandle>(event->stream));
  }
  return true;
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
    // Single hardware queue: a ctx-wide sync is the conservative wait for
    // every sync-first/host-touching op and also completes any deferred
    // copy-path output copy-outs. Record whether there was pending async work
    // so the drain counters separate real barriers from no-op hooks.
    const bool had_pending = AsyncWorkPending();
    if (had_pending) {
      std::lock_guard<std::mutex> lock(g_stream_mutex);
      ++g_async_drain_counts[reason != nullptr ? reason : "(null)"];
    }
    TORCH_CHECK(DeviceSync(), "s600ops: DeviceSync failed during StreamSync(",
                reason != nullptr ? reason : "(null)", ")");
  }
}

void* CurrentRuntimeStream() {
  StreamHandle handle = CurrentStream();
  if (handle == nullptr) return nullptr;
  return RuntimeStreamFor(static_cast<::Stream*>(handle));
}

bool AsyncActiveForCurrent() {
  if (!AsyncEnabled()) return false;
  if (!AsyncRuntimeAvailable()) return false;
  const StreamHandle current = CurrentStream();
  const StreamHandle def = DefaultStream();
  if (current != def) return false;
  return RuntimeStreamFor(static_cast<::Stream*>(current)) != nullptr;
}

std::vector<std::pair<std::string, uint64_t>> AsyncDebugStats() {
  std::lock_guard<std::mutex> lock(g_stats_mutex);
  return {g_sync_stats.begin(), g_sync_stats.end()};
}

std::vector<std::pair<std::string, uint64_t>> AsyncDrainStats() {
  std::vector<std::pair<std::string, uint64_t>> out;
  std::lock_guard<std::mutex> lock(g_stream_mutex);
  out.reserve(g_async_drain_counts.size());
  for (const auto& kv : g_async_drain_counts) out.emplace_back(kv.first, kv.second);
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
  return out;
}

void ResetAsyncDrainStats() {
  std::lock_guard<std::mutex> lock(g_stream_mutex);
  g_async_drain_counts.clear();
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
