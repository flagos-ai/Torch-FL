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

// BPU stream and event layer -- thin forwarding to the torch_fl backend.
//
// The real stream registry lives in csrc/aten/backends/bpu/s600_stream.cc,
// because that is the library that opens libs600ops.so and owns the single
// s600_ctx the future stream handles must belong to. libflagos is a separate
// shared object, so this file only forwards through the C table installed by
// libtorch_fl at load time (runtime/accelerator/bpu/bpu_stream.h).
//
// If no table is registered (standalone runtime build, or an early static
// initializer), the legacy behaviour is kept: every operation is already
// complete when it returns, so streams are non-null sentinel tokens and events
// are host timestamps.

#include <flagos.h>

#include <atomic>
#include <chrono>
#include <cstdint>

#include "bpu_stream.h"

namespace {

using Clock = std::chrono::steady_clock;

struct FallbackEvent {
  Clock::time_point stamp{};
  bool recorded = false;
};

const auto kFallbackStream =
    reinterpret_cast<Stream_t>(static_cast<uintptr_t>(0x1));

std::atomic<const FlagosBpuStreamOps*> g_ops{nullptr};

const FlagosBpuStreamOps* Ops() {
  return g_ops.load(std::memory_order_acquire);
}

}  // namespace

extern "C" FLAGOS_EXPORT void FlagosBpuRegisterStreamOps(
    const FlagosBpuStreamOps* ops) {
  g_ops.store(ops, std::memory_order_release);
}

extern "C" FLAGOS_EXPORT Error_t FlagosBpuSyncCurrentStream(int device) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops == nullptr || ops->get_current == nullptr || ops->sync == nullptr) {
    return Success;
  }
  Stream_t stream = ops->get_current(device);
  if (stream == nullptr) return Success;
  return ops->sync(stream);
}

extern "C" FLAGOS_EXPORT Error_t FlagosBpuDeviceSynchronize(void) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops == nullptr || ops->device_sync == nullptr) {
    return Success;
  }
  return ops->device_sync();
}

Error_t StreamCreateWithPriority(
    Stream_t* stream,
    unsigned int /*flags*/,
    int priority) {
  if (!stream) {
    return ErrorUnknown;
  }
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->create != nullptr) {
    return ops->create(stream, priority);
  }
  *stream = kFallbackStream;
  return Success;
}

Error_t StreamCreate(Stream_t* stream) {
  return StreamCreateWithPriority(stream, 0, 0);
}

Error_t StreamGetPriority(Stream_t /*stream*/, int* priority) {
  if (!priority) {
    return ErrorUnknown;
  }
  *priority = 0;
  return Success;
}

Stream_t GetDefaultStreamForDevice(int device) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->get_default != nullptr) {
    Stream_t stream = ops->get_default(device);
    if (stream != nullptr) return stream;
  }
  return kFallbackStream;
}

Stream_t GetCurrentStreamForDevice(int device) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->get_current != nullptr) {
    Stream_t stream = ops->get_current(device);
    if (stream != nullptr) return stream;
  }
  return kFallbackStream;
}

Error_t SetCurrentStreamForDevice(int device, Stream_t stream) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->set_current != nullptr) {
    return ops->set_current(device, stream);
  }
  return Success;
}

Error_t StreamDestroy(Stream_t stream) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->destroy != nullptr) {
    return ops->destroy(stream);
  }
  return Success;
}

Error_t StreamQuery(Stream_t stream) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->query != nullptr) {
    return ops->query(stream);
  }
  return Success;
}

Error_t StreamSynchronize(Stream_t stream) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->sync != nullptr) {
    return ops->sync(stream);
  }
  return Success;
}

Error_t StreamWaitEvent(
    Stream_t stream,
    Event_t event,
    unsigned int flags) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->stream_wait_event != nullptr) {
    return ops->stream_wait_event(stream, event, flags);
  }
  return Success;
}

Error_t EventCreateWithFlags(Event_t* event, unsigned int flags) {
  if (!event) {
    return ErrorUnknown;
  }
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->event_create != nullptr) {
    return ops->event_create(event, flags);
  }
  *event = reinterpret_cast<Event_t>(new FallbackEvent());
  return Success;
}

Error_t EventCreate(Event_t* event) {
  return EventCreateWithFlags(event, 0);
}

Error_t EventDestroy(Event_t event) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->event_destroy != nullptr) {
    return ops->event_destroy(event);
  }
  delete reinterpret_cast<FallbackEvent*>(event);
  return Success;
}

Error_t EventRecord(Event_t event, Stream_t stream) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->event_record != nullptr) {
    return ops->event_record(event, stream);
  }
  auto* impl = reinterpret_cast<FallbackEvent*>(event);
  if (!impl) {
    return ErrorUnknown;
  }
  impl->stamp = Clock::now();
  impl->recorded = true;
  return Success;
}

Error_t EventSynchronize(Event_t event) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->event_sync != nullptr) {
    return ops->event_sync(event);
  }
  return Success;
}

Error_t EventQuery(Event_t event) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->event_query != nullptr) {
    return ops->event_query(event);
  }
  auto* impl = reinterpret_cast<FallbackEvent*>(event);
  if (!impl) {
    return ErrorUnknown;
  }
  return impl->recorded ? Success : ErrorNotReady;
}

Error_t EventElapsedTime(float* ms, Event_t start, Event_t end) {
  const FlagosBpuStreamOps* ops = Ops();
  if (ops != nullptr && ops->event_elapsed != nullptr) {
    return ops->event_elapsed(ms, start, end);
  }
  auto* a = reinterpret_cast<FallbackEvent*>(start);
  auto* b = reinterpret_cast<FallbackEvent*>(end);
  if (!ms || !a || !b) {
    return ErrorUnknown;
  }
  if (!a->recorded || !b->recorded) {
    return ErrorNotReady;
  }
  const std::chrono::duration<float, std::milli> delta = b->stamp - a->stamp;
  *ms = delta.count();
  return Success;
}
