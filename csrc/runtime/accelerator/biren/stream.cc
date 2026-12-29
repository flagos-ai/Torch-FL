// Copyright (c) 2026, BAAI. All rights reserved.

#include "biren_stream.h"

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <unordered_map>

#include "supa_utils.h"

namespace {

// Default streams are owned per device and created lazily.
std::mutex stream_mutex;
std::unordered_map<int, Stream_t> default_streams;
thread_local std::unordered_map<int, Stream_t> current_streams;

// torch.Stream stores only a borrowed ID. Keep the corresponding queues alive
// for the process, including while the caching allocator references their IDs.
struct StreamPool {
  std::array<Stream_t, 32> streams{};
  size_t next = 0;
};
std::map<std::pair<int, int>, StreamPool> pools;

class ScopedDevice {
 public:
  explicit ScopedDevice(int device) : device_(device) {
    valid_ = suGetDevice(&previous_) == suSuccess &&
        (previous_ == device || suSetDevice(device) == suSuccess);
  }

  ~ScopedDevice() {
    if (valid_ && previous_ != device_) suSetDevice(previous_);
  }

  explicit operator bool() const { return valid_; }

 private:
  int previous_ = -1;
  int device_;
  bool valid_;
};

bool TranslateEventFlags(unsigned int flags, unsigned int* su_flags) {
  if (flags != EventDisableTiming && flags != EventEnableTiming) return false;
  *su_flags = flags == EventEnableTiming
      ? static_cast<unsigned int>(suEventDefault)
      : static_cast<unsigned int>(suEventDisableTiming);
  return true;
}

}  // namespace

Stream_t biren::GetStreamFromPool(int device, int priority) {
  ScopedDevice guard(device);
  if (!guard) return nullptr;
  int least = 0, greatest = 0;
  if (DeviceGetStreamPriorityRange(&least, &greatest) == Success) {
    priority = std::clamp(priority, std::min(least, greatest), std::max(least, greatest));
  } else {
    priority = 0;
  }
  std::lock_guard<std::mutex> lock(stream_mutex);
  auto& pool = pools[{device, priority}];
  auto& stream = pool.streams[pool.next];
  if (!stream && StreamCreateWithPriority(&stream, 0, priority) != Success) {
    return nullptr;
  }
  pool.next = (pool.next + 1) % pool.streams.size();
  return stream;
}

Stream_t GetDefaultStreamForDevice(int device) {
  std::lock_guard<std::mutex> lock(stream_mutex);
  auto it = default_streams.find(device);
  if (it != default_streams.end() && it->second) return it->second;
  ScopedDevice guard(device);
  if (!guard) return nullptr;
  suStream_t stream = nullptr;
  if (biren::status(suStreamCreate(&stream)) != Success || !stream) return nullptr;
  Stream_t result = reinterpret_cast<Stream_t>(stream);
  default_streams[device] = result;
  return result;
}

Stream_t GetCurrentStreamForDevice(int device) {
  auto it = current_streams.find(device);
  return it == current_streams.end() ? GetDefaultStreamForDevice(device) : it->second;
}

Error_t SetCurrentStreamForDevice(int device, Stream_t stream) {
  if (stream) current_streams[device] = stream;
  else current_streams.erase(device);
  return Success;
}

Error_t StreamCreateWithPriority(
    Stream_t* stream,
    unsigned int flags,
    int priority) {
  if (!stream) return ErrorUnknown;
  suStream_t handle = nullptr;
  Error_t err =
      biren::status(suStreamCreateWithPriority(&handle, flags, priority));
  if (err != Success) return err;
  *stream = reinterpret_cast<Stream_t>(handle);
  return Success;
}

Error_t StreamCreate(Stream_t* stream) {
  if (!stream) return ErrorUnknown;
  suStream_t handle = nullptr;
  Error_t err = biren::status(suStreamCreate(&handle));
  if (err != Success) return err;
  *stream = reinterpret_cast<Stream_t>(handle);
  return Success;
}

Error_t StreamGetPriority(Stream_t stream, int* priority) {
  if (!stream || !priority) return ErrorUnknown;
  return biren::status(
      suStreamGetPriority(reinterpret_cast<suStream_t>(stream), priority));
}

Error_t StreamDestroy(Stream_t stream) {
  if (!stream) return ErrorUnknown;
  {
    std::lock_guard<std::mutex> lock(stream_mutex);
    for (const auto& entry : default_streams) {
      if (entry.second == stream) return ErrorUnknown;
    }
    for (const auto& entry : pools) {
      const auto& handles = entry.second.streams;
      if (std::find(handles.begin(), handles.end(), stream) != handles.end()) {
        return ErrorUnknown;
      }
    }
  }
  Error_t err =
      biren::status(suStreamDestroy(reinterpret_cast<suStream_t>(stream)));
  if (err != Success) return err;
  for (auto it = current_streams.begin(); it != current_streams.end();) {
    if (it->second == stream) it = current_streams.erase(it);
    else ++it;
  }
  return Success;
}

Error_t StreamQuery(Stream_t stream) {
  if (!stream) return ErrorUnknown;
  return biren::status(suStreamQuery(reinterpret_cast<suStream_t>(stream)));
}

Error_t StreamSynchronize(Stream_t stream) {
  if (!stream) return ErrorUnknown;
  return biren::status(
      suStreamSynchronize(reinterpret_cast<suStream_t>(stream)));
}

Error_t StreamWaitEvent(Stream_t stream, Event_t event, unsigned int flags) {
  if (!stream || !event) return ErrorUnknown;
  return biren::status(suStreamWaitEvent(
      reinterpret_cast<suStream_t>(stream),
      reinterpret_cast<suEvent_t>(event),
      flags));
}

Error_t EventCreateWithFlags(Event_t* event, unsigned int flags) {
  if (!event) return ErrorUnknown;
  unsigned int su_flags = 0;
  if (!TranslateEventFlags(flags, &su_flags)) return ErrorUnknown;
  suEvent_t handle = nullptr;
  Error_t err = biren::status(suEventCreateWithFlags(&handle, su_flags));
  if (err != Success) return err;
  *event = reinterpret_cast<Event_t>(handle);
  return Success;
}

Error_t EventCreate(Event_t* event) {
  return EventCreateWithFlags(event, EventEnableTiming);
}

Error_t EventDestroy(Event_t event) {
  if (!event) return ErrorUnknown;
  return biren::status(suEventDestroy(reinterpret_cast<suEvent_t>(event)));
}

Error_t EventRecord(Event_t event, Stream_t stream) {
  if (!event || !stream) return ErrorUnknown;
  return biren::status(suEventRecord(
      reinterpret_cast<suEvent_t>(event),
      reinterpret_cast<suStream_t>(stream)));
}

Error_t EventSynchronize(Event_t event) {
  if (!event) return ErrorUnknown;
  return biren::status(suEventSynchronize(reinterpret_cast<suEvent_t>(event)));
}

Error_t EventQuery(Event_t event) {
  if (!event) return ErrorUnknown;
  return biren::status(suEventQuery(reinterpret_cast<suEvent_t>(event)));
}

Error_t EventElapsedTime(float* ms, Event_t start, Event_t end) {
  if (!ms || !start || !end) return ErrorUnknown;
  return biren::status(suEventElapsedTime(
      ms,
      reinterpret_cast<suEvent_t>(start),
      reinterpret_cast<suEvent_t>(end)));
}
