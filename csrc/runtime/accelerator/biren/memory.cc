// Copyright (c) 2026, BAAI. All rights reserved.

#include <flagos.h>

#include "supa_utils.h"

namespace {

bool ToSuMemcpyKind(MemcpyKind kind, suMemcpyKind* out) {
  switch (kind) {
    case MemcpyHostToHost:
      *out = suMemcpyHostToHost;
      return true;
    case MemcpyHostToDevice:
      *out = suMemcpyHostToDevice;
      return true;
    case MemcpyDeviceToHost:
      *out = suMemcpyDeviceToHost;
      return true;
    case MemcpyDeviceToDevice:
      *out = suMemcpyDeviceToDevice;
      return true;
    default:
      return false;
  }
}

Error_t SynchronizeCurrentStream() {
  int device = 0;
  Error_t err = GetDevice(&device);
  if (err != Success) return err;
  Stream_t stream = GetCurrentStreamForDevice(device);
  if (!stream) return ErrorUnknown;
  return StreamSynchronize(stream);
}

}  // namespace

Error_t Malloc(void** devPtr, size_t size) {
  if (!devPtr) return ErrorUnknown;
  if (size == 0) {
    *devPtr = nullptr;
    return Success;
  }
  return biren::status(suMallocDevice(devPtr, size));
}

Error_t Free(void* devPtr) {
  if (!devPtr) return Success;
  return biren::status(suFree(devPtr));
}

Error_t Borrow(void* /*devPtr*/, size_t /*size*/, uint64_t /*phyAddr*/) {
  return ErrorNotSupported;
}

Error_t MallocHost(void** hostPtr, size_t size) {
  if (!hostPtr) return ErrorUnknown;
  if (size == 0) {
    *hostPtr = nullptr;
    return Success;
  }
  return biren::status(suMallocHost(hostPtr, size, suMallocHostDefault));
}

Error_t FreeHost(void* hostPtr) {
  if (!hostPtr) return Success;
  return biren::status(suFree(hostPtr));
}

Error_t Memcpy(void* dst, const void* src, size_t count, MemcpyKind kind) {
  if (count == 0) return Success;
  if (!dst || !src) return ErrorUnknown;
  suMemcpyKind su_kind;
  if (!ToSuMemcpyKind(kind, &su_kind)) return ErrorUnknown;
  if (kind != MemcpyHostToHost) {
    Error_t err = SynchronizeCurrentStream();
    if (err != Success) return err;
  }
  return biren::status(suMemcpy(dst, src, count, su_kind));
}

Error_t MemcpyPeer(
    int dst_device,
    void* dst,
    int src_device,
    const void* src,
    size_t count) {
  if (count == 0) return Success;
  if (!dst || !src) return ErrorUnknown;
  Error_t err = SynchronizeCurrentStream();
  if (err != Success) return err;
  return biren::status(suMemcpyPeer(dst, dst_device, src, src_device, count));
}

Error_t MemcpyAsync(
    void* dst,
    const void* src,
    size_t count,
    MemcpyKind kind,
    Stream_t stream) {
  if (count == 0) return Success;
  if (!dst || !src) return ErrorUnknown;
  suMemcpyKind su_kind;
  if (!ToSuMemcpyKind(kind, &su_kind)) return ErrorUnknown;
  return biren::status(suMemcpyAsync(
      dst, src, count, reinterpret_cast<suStream_t>(stream), su_kind));
}

Error_t PointerGetAttributes(PointerAttributes* attributes, const void* ptr) {
  if (!attributes || !ptr) return ErrorUnknown;
  suPointerAttributes attr{};
  Error_t err = biren::status(suPointerGetAttributes(&attr, ptr));
  if (err != Success) return err;
  switch (attr.type) {
    case suMemoryTypeDevice:
      attributes->type = MemoryTypeDevice;
      attributes->device = attr.device;
      break;
    case suMemoryTypeHost:
      attributes->type = MemoryTypeHost;
      attributes->device = -1;
      break;
    case suMemoryTypeUnregistered:
      attributes->type = MemoryTypeUnmanaged;
      attributes->device = -1;
      break;
    default:
      return ErrorUnknown;
  }
  attributes->pointer = const_cast<void*>(ptr);
  return Success;
}

Error_t Memset(void* devPtr, int value, size_t count) {
  if (count == 0) return Success;
  if (!devPtr) return ErrorUnknown;
  Error_t err = SynchronizeCurrentStream();
  if (err != Success) return err;
  return biren::status(suMemset(devPtr, value, count));
}

Error_t MemsetAsync(void* devPtr, int value, size_t count, Stream_t stream) {
  if (count == 0) return Success;
  if (!devPtr) return ErrorUnknown;
  return biren::status(suMemsetAsync(
      devPtr, value, count, reinterpret_cast<suStream_t>(stream)));
}
