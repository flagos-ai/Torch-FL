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

#include <flagos.h>
#include <cuda_runtime.h>

#include "host_stats.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <cstring>
#include <cstdio>

namespace {

using Clock = std::chrono::steady_clock;

void recordTime(c10::flagos::nvidia::HostTiming& timing, Clock::time_point start) {
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
      Clock::now() - start).count();
  timing.total += us;
  timing.max = std::max<int64_t>(timing.max, us);
  timing.min = timing.min ? std::min<int64_t>(timing.min, us) : us;
  ++timing.count;
}

void increase(c10::flagos::nvidia::HostCounter& counter, int64_t amount) {
  counter.current += amount;
  counter.allocated += amount;
  counter.peak = std::max(counter.peak, counter.current);
}

struct Block {
  MemoryType type = MemoryType::MemoryTypeUnmanaged;
  int device = -1;
  void* pointer = nullptr;
  size_t size = 0;
};

class MemoryManager {
 public:
  static MemoryManager& getInstance() {
    static MemoryManager instance;
    return instance;
  }

  Error_t allocate(void** ptr, size_t size, MemoryType type) {
    if (!ptr || size == 0)
      return ErrorUnknown;

    std::lock_guard<std::mutex> lock(m_mutex);
    void* mem = nullptr;
    int current_device = -1;

    if (type == MemoryType::MemoryTypeDevice) {
      GetDevice(&current_device);

      // Ensure CUDA device is set correctly before allocation
      // This is critical in multi-process environments like DDP
      cudaError_t set_err = cudaSetDevice(current_device);
      if (set_err != cudaSuccess) {
        fprintf(stderr, "[flagos] cudaSetDevice(%d) failed: %s\n",
                current_device, cudaGetErrorString(set_err));
        return ErrorMemoryAllocation;
      }

      cudaError_t err = cudaMalloc(&mem, size);
      if (err != cudaSuccess || mem == nullptr) {
        fprintf(stderr, "[flagos] cudaMalloc(%zu bytes) on device %d failed: %s\n",
                size, current_device, cudaGetErrorString(err));
        return ErrorMemoryAllocation;
      }
    } else {
      const auto start = Clock::now();
      cudaError_t err = cudaMallocHost(&mem, size);
      if (err != cudaSuccess || mem == nullptr)
        return ErrorMemoryAllocation;
      recordTime(host_.alloc_time, start);
      increase(host_.blocks, 1);
      increase(host_.bytes, size);
    }

    m_registry[mem] = {type, current_device, mem, size};
    *ptr = mem;
    return Success;
  }

  Error_t free(void* ptr) {
    if (!ptr)
      return Success;

    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_registry.find(ptr);
    if (it == m_registry.end())
      return ErrorUnknown;

    const auto& info = it->second;
    cudaError_t err;
    if (info.type == MemoryType::MemoryTypeDevice) {
      err = cudaFree(info.pointer);
    } else {
      const auto start = Clock::now();
      err = cudaFreeHost(info.pointer);
      if (err == cudaSuccess) {
        recordTime(host_.free_time, start);
        --host_.blocks.current;
        ++host_.blocks.freed;
        host_.bytes.current -= info.size;
        host_.bytes.freed += info.size;
      }
    }

    m_registry.erase(it);
    return (err == cudaSuccess) ? Success : ErrorUnknown;
  }

  c10::flagos::nvidia::HostStats hostStats() {
    std::lock_guard<std::mutex> lock(m_mutex);
    return host_;
  }

  void resetHostStats(bool peak) {
    std::lock_guard<std::mutex> lock(m_mutex);
    for (auto* stat : {&host_.blocks, &host_.bytes}) {
      if (peak)
        stat->peak = stat->current;
      else
        stat->allocated = stat->freed = 0;
    }
    for (auto* time : {&host_.alloc_time, &host_.free_time}) {
      if (peak)
        time->min = time->max = 0;
      else
        time->total = time->count = 0;
    }
  }

  Error_t memcpy(
      void* dst,
      const void* src,
      size_t count,
      MemcpyKind kind) {
    if (!dst || !src || count == 0)
      return ErrorUnknown;

    cudaMemcpyKind cuda_kind;
    switch (kind) {
      case MemcpyHostToHost:
        cuda_kind = cudaMemcpyHostToHost;
        break;
      case MemcpyHostToDevice:
        cuda_kind = cudaMemcpyHostToDevice;
        break;
      case MemcpyDeviceToHost:
        cuda_kind = cudaMemcpyDeviceToHost;
        break;
      case MemcpyDeviceToDevice:
        cuda_kind = cudaMemcpyDeviceToDevice;
        break;
      default:
        return ErrorUnknown;
    }

    cudaError_t err = cudaMemcpy(dst, src, count, cuda_kind);
    return (err == cudaSuccess) ? Success : ErrorUnknown;
  }

  Error_t memcpyAsync(
      void* dst,
      const void* src,
      size_t count,
      MemcpyKind kind,
      Stream_t stream) {
    if (!dst || !src || count == 0)
      return ErrorUnknown;

    cudaMemcpyKind cuda_kind;
    switch (kind) {
      case MemcpyHostToHost:
        cuda_kind = cudaMemcpyHostToHost;
        break;
      case MemcpyHostToDevice:
        cuda_kind = cudaMemcpyHostToDevice;
        break;
      case MemcpyDeviceToHost:
        cuda_kind = cudaMemcpyDeviceToHost;
        break;
      case MemcpyDeviceToDevice:
        cuda_kind = cudaMemcpyDeviceToDevice;
        break;
      default:
        return ErrorUnknown;
    }

    cudaError_t err = cudaMemcpyAsync(dst, src, count, cuda_kind, (cudaStream_t)stream);
    return (err == cudaSuccess) ? Success : ErrorUnknown;
  }

  Error_t getPointerAttributes(
      PointerAttributes* attributes,
      const void* ptr) {
    if (!attributes || !ptr)
      return ErrorUnknown;

    std::lock_guard<std::mutex> lock(m_mutex);
    Block* info = getBlockInfoNoLock(ptr);

    if (!info) {
      attributes->type = MemoryType::MemoryTypeUnmanaged;
      attributes->device = -1;
      attributes->pointer = const_cast<void*>(ptr);
    } else {
      attributes->type = info->type;
      attributes->device = info->device;
      attributes->pointer = info->pointer;
    }

    return Success;
  }

  Error_t memset(void* devPtr, int value, size_t count) {
    cudaError_t err = cudaMemset(devPtr, value, count);
    return (err == cudaSuccess) ? Success : ErrorUnknown;
  }

  Error_t memsetAsync(void* devPtr, int value, size_t count, Stream_t stream) {
    cudaError_t err = cudaMemsetAsync(devPtr, value, count, (cudaStream_t)stream);
    return (err == cudaSuccess) ? Success : ErrorUnknown;
  }

 private:
  MemoryManager() = default;

  Block* getBlockInfoNoLock(const void* ptr) {
    auto it = m_registry.upper_bound(const_cast<void*>(ptr));
    if (it != m_registry.begin()) {
      --it;
      const char* p_char = static_cast<const char*>(ptr);
      const char* base_char = static_cast<const char*>(it->first);
      if (p_char >= base_char && p_char < (base_char + it->second.size)) {
        return &it->second;
      }
    }

    return nullptr;
  }

  c10::flagos::nvidia::HostStats host_;
  std::map<void*, Block> m_registry;
  std::mutex m_mutex;
};

} // namespace

namespace c10::flagos::nvidia {

HostStats GetHostStats() {
  return MemoryManager::getInstance().hostStats();
}

void ResetAccumulatedHostStats() {
  MemoryManager::getInstance().resetHostStats(false);
}

void ResetPeakHostStats() {
  MemoryManager::getInstance().resetHostStats(true);
}

} // namespace c10::flagos::nvidia

Error_t Malloc(void** devPtr, size_t size) {
  return MemoryManager::getInstance().allocate(
      devPtr, size, MemoryType::MemoryTypeDevice);
}

Error_t Free(void* devPtr) {
  return MemoryManager::getInstance().free(devPtr);
}

Error_t MallocHost(void** hostPtr, size_t size) {
  return MemoryManager::getInstance().allocate(
      hostPtr, size, MemoryType::MemoryTypeHost);
}

Error_t FreeHost(void* hostPtr) {
  return MemoryManager::getInstance().free(hostPtr);
}

Error_t Memcpy(
    void* dst,
    const void* src,
    size_t count,
    MemcpyKind kind) {
  return MemoryManager::getInstance().memcpy(dst, src, count, kind);
}

Error_t MemcpyAsync(
    void* dst,
    const void* src,
    size_t count,
    MemcpyKind kind,
    Stream_t stream) {
  return MemoryManager::getInstance().memcpyAsync(dst, src, count, kind, stream);
}

Error_t PointerGetAttributes(
    PointerAttributes* attributes,
    const void* ptr) {
  return MemoryManager::getInstance().getPointerAttributes(attributes, ptr);
}

#if defined(USE_DCU)
// The query csrc/runtime/hooks.h and guard.h call on DCU; see the declaration in
// hooks.h. It lives in c10::flagos because that is where they declare it, and the
// namespace is spelled out rather than entered through a c10 header, which this
// library keeps out of its include path and link set.
namespace c10::flagos {
__attribute__((visibility("default"))) Error_t DcuPointerGetAttributes(
    PointerAttributes* attributes,
    const void* ptr) {
  return MemoryManager::getInstance().getPointerAttributes(attributes, ptr);
}
} // namespace c10::flagos
#endif

Error_t Memset(void* devPtr, int value, size_t count) {
  return MemoryManager::getInstance().memset(devPtr, value, count);
}

Error_t MemsetAsync(void* devPtr, int value, size_t count, Stream_t stream) {
  return MemoryManager::getInstance().memsetAsync(devPtr, value, count, stream);
}
