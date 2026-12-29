// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <flagos.h>

#include "../device_memory_interface.h"
#include "../../accelerator/biren/supa_utils.h"

namespace c10::flagos {

class BirenDeviceMemory final : public DeviceMemoryInterface {
 public:
  Error_t device_malloc(void** ptr, size_t size) override {
    return ::Malloc(ptr, size);
  }

  Error_t device_free(void* ptr) override {
    return ::Free(ptr);
  }

  Error_t get_device_index(int* device) override {
    return ::GetDevice(device);
  }

  Error_t set_device(int device) override {
    return ::SetDevice(device);
  }

  Error_t get_memory_info(size_t* free_bytes, size_t* total_bytes) override {
    if (!free_bytes || !total_bytes) return ErrorInvalidDevice;
    return biren::status(suMemGetInfo(free_bytes, total_bytes));
  }

  Error_t event_create(Event_t* event) override {
    return ::EventCreateWithFlags(event, EventDisableTiming);
  }

  Error_t event_destroy(Event_t event) override {
    return ::EventDestroy(event);
  }

  Error_t event_record(Event_t event, Stream_t stream) override {
    return ::EventRecord(event, stream);
  }

  Error_t event_query(Event_t event) override {
    return ::EventQuery(event);
  }

  Error_t memcpy(
      void* dst,
      const void* src,
      size_t count,
      MemcpyKind kind) override {
    return ::Memcpy(dst, src, count, kind);
  }
};

}  // namespace c10::flagos
