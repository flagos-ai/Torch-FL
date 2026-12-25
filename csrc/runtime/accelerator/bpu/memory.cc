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

// D-Robotics RDK BPU (Horizon "nash-p" BPU) memory layer.
//
// BPU device memory is allocated with the libbpu memory manager
// (`hb_bpu_mem_alloc`), the allocator the S600 VPU runtime uses for its own
// image/data buffers. Its handle is host-dereferenceable and the final IOVA is
// resolved by libbpu from (base, offset), so a torch tensor's data_ptr() can be
// handed straight to `s600_run_ext` with no copy.
//
// The previous allocator was `hbUCPMallocCached` (the UCP runtime). UCP memory
// is host-mapped as well, but it cannot be turned into a BPU buffer for the
// S600 VPU path: registering its physical address with `hb_bpu_mem_register`
// makes libbpu log `ION_ALLOCATOR ... Fail to mmap physical address` and the
// kernel runs against the wrong mapping (the output was all zeros, rc=0). The
// board probe and the reasoning are in docs/vendors/bpu/s600ops.md; the
// compile path's borrowed/UCP buffers keep the UCP flush/free fallback below.
//
// Both allocators need explicit cache maintenance: the host writes tensor data
// through the mapping, so the cache is cleaned before the BPU reads it and
// invalidated before the host reads what the BPU wrote (see Memcpy below).

#include <flagos.h>

extern "C" {
#include <hb_bpu_mem.h>
#include <hb_ucp_sys.h>
}

#include "bpu.h"
#include "bpu_stream.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace {

struct Block {
  MemoryType type = MemoryType::MemoryTypeUnmanaged;
  int device = -1;
  hbUCPSysMem mem{};  // phyAddr/virAddr/memSize (virAddr is the bpu_addr_t for hb_bpu_mem)
  size_t size = 0;
  // False for a borrowed block: the memory was handed to us by a caller that
  // keeps owning it, so Free must drop the registry entry without releasing
  // the allocation underneath.
  bool owned = true;
  // True when the block came from hb_bpu_mem_alloc (the device allocator).
  // Borrowed blocks may still be UCP memory from the legacy compile path, so
  // they keep using the UCP cache/flush API.
  bool bpu_mem = false;
  // Flag 0 (`hb_bpu_mem_alloc(size, 0)`) is the non-cacheable policy used for
  // all S600 tensor data; cache maintenance on such a block is a no-op. Keep
  // the bit so a future cacheable allocation can opt back in.
  bool cacheable = false;
};

class MemoryManager {
 public:
  static MemoryManager& getInstance() {
    static MemoryManager instance;
    return instance;
  }

  // Register memory the caller already holds as device memory.
  //
  // The UCP kernel does not accept an arbitrary pointer: hbDNNInferV2 rejects
  // a plain malloc'd buffer with rc=-100001 and only takes addresses inside a
  // hbUCPMallocCached allocation. Everything flagos allocates is registered
  // here, so a tensor that already lives in UCP memory (the output of
  // hbm_runtime.run, or a view over a device tensor) can be adopted without
  // copying it. `phy` is optional; pass 0 and the block is looked up by
  // virtual address only, which is all cache maintenance needs.
  Error_t borrow(void* ptr, size_t size, uint64_t phy) {
    if (!ptr || size == 0) {
      return ErrorUnknown;
    }
    int device = 0;
    GetDevice(&device);

    hbUCPSysMem mem{};
    mem.virAddr = ptr;
    mem.phyAddr = phy;
    mem.memSize = size;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_registry.find(ptr) != m_registry.end()) {
      return Success;  // already known
    }
    Block block;
    block.type = MemoryType::MemoryTypeDevice;
    block.device = device;
    block.mem = mem;
    block.size = size;
    block.owned = false;
    m_registry[ptr] = block;
    return Success;
  }

  Error_t allocate(void** ptr, size_t size, MemoryType type) {
    if (!ptr || size == 0) {
      return ErrorUnknown;
    }

    int device = 0;
    if (type == MemoryType::MemoryTypeDevice) {
      GetDevice(&device);
    }

    hbUCPSysMem mem{};
    // Host pinned memory has no separate BPU API; the device mapping is
    // already host-visible, so both kinds come from the same allocator. The
    // distinction is kept in the registry so PointerGetAttributes stays
    // truthful.
    // Flag 0 is what the S600 runtime uses for its data buffers (flag 513 is
    // BPU_SHARED|BPU_CACHEABLE, which the runtime reserves for the kernel
    // image). Keep the same policy so the cache-flush semantics match.
    bpu_addr_t addr = hb_bpu_mem_alloc(static_cast<uint64_t>(size), 0);
    if (addr == 0) {
      fprintf(
          stderr,
          "[flagos-bpu] hb_bpu_mem_alloc(%zu bytes, device %d) failed\n",
          size,
          device);
      *ptr = nullptr;
      return ErrorMemoryAllocation;
    }
    mem.virAddr = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
    mem.phyAddr = hb_bpu_mem_phyaddr(addr);
    mem.memSize = static_cast<uint64_t>(size);

    {
      std::lock_guard<std::mutex> lock(m_mutex);
      Block block;
      block.type = type;
      block.device = device;
      block.mem = mem;
      block.size = size;
      block.owned = true;
      block.bpu_mem = true;
      block.cacheable = false;  // hb_bpu_mem_alloc(..., 0) => non-cacheable
      m_registry[mem.virAddr] = block;
    }
    *ptr = mem.virAddr;
    return Success;
  }

  Error_t free(void* ptr) {
    if (!ptr) {
      return Success;
    }

    hbUCPSysMem mem{};
    bool owned = true;
    bool bpu_mem = false;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      auto it = m_registry.find(ptr);
      if (it == m_registry.end()) {
        return ErrorUnknown;
      }
      mem = it->second.mem;
      owned = it->second.owned;
      bpu_mem = it->second.bpu_mem;
      m_registry.erase(it);
    }

    if (!owned) {
      return Success;
    }
    if (bpu_mem) {
      hb_bpu_mem_free(
          static_cast<bpu_addr_t>(reinterpret_cast<uintptr_t>(mem.virAddr)));
      return Success;
    }
    return (hbUCPFree(&mem) == 0) ? Success : ErrorUnknown;
  }

  // Flush the CPU cache for whichever managed block contains [ptr, ptr+count).
  // Cache maintenance is per-allocation in the UCP API, so a partial write
  // still flushes its whole block; that is correct, just conservative.
  Error_t flush(const void* ptr, int flag) {
    std::lock_guard<std::mutex> lock(m_mutex);
    Block* info = getBlockInfoNoLock(ptr);
    if (!info) {
      // Not ours (e.g. a plain host buffer) -- nothing to maintain.
      return Success;
    }
    if (info->bpu_mem) {
      // flag0 allocations are non-cacheable (the S600 tensor policy): the BPU
      // cache maintenance call is a no-op, so skip the ioctl entirely.
      if (!info->cacheable) {
        return Success;
      }
      // The BPU cache API works on the allocation's base handle and takes the
      // range explicitly; the registry owns that base, so a partial tensor
      // flushes its whole block (conservative, like the UCP path).
      hb_bpu_mem_cache_flush(
          static_cast<bpu_addr_t>(reinterpret_cast<uintptr_t>(info->mem.virAddr)),
          static_cast<uint64_t>(info->size),
          static_cast<uint32_t>(flag));
      return Success;
    }
    return (hbUCPMemFlush(&info->mem, flag) == 0) ? Success : ErrorUnknown;
  }

  Error_t memcpy_(void* dst, const void* src, size_t count, MemcpyKind kind) {
    if (!dst || !src || count == 0) {
      return ErrorUnknown;
    }

    // A blocking host copy must not overtake queued device work. With
    // FLAGOS_S600_ASYNC=0 this is a no-op; under async it waits on the current
    // stream before the host touches either buffer.
    int device = 0;
    if (::GetDevice(&device) != Success) device = 0;
    FlagosBpuSyncCurrentStream(device);

    // Device memory is host-mapped, so every direction is a host memcpy. What
    // differs is the cache maintenance around it: invalidate before reading
    // what the BPU wrote, clean after writing what the BPU will read.
    switch (kind) {
      case MemcpyDeviceToHost:
      case MemcpyDeviceToDevice:
        flush(src, HB_SYS_MEM_CACHE_INVALIDATE);
        break;
      default:
        break;
    }

    std::memcpy(dst, src, count);

    switch (kind) {
      case MemcpyHostToDevice:
      case MemcpyDeviceToDevice:
        flush(dst, HB_SYS_MEM_CACHE_CLEAN);
        break;
      default:
        break;
    }
    return Success;
  }

  Error_t getPointerAttributes(PointerAttributes* attributes, const void* ptr) {
    if (!attributes || !ptr) {
      return ErrorUnknown;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    Block* info = getBlockInfoNoLock(ptr);
    if (!info) {
      attributes->type = MemoryType::MemoryTypeUnmanaged;
      attributes->device = -1;
      attributes->pointer = const_cast<void*>(ptr);
    } else {
      attributes->type = info->type;
      attributes->device = info->device;
      attributes->pointer = info->mem.virAddr;
    }
    return Success;
  }

  Error_t memset_(void* devPtr, int value, size_t count) {
    if (!devPtr || count == 0) {
      return ErrorUnknown;
    }
    int device = 0;
    if (::GetDevice(&device) != Success) device = 0;
    FlagosBpuSyncCurrentStream(device);
    std::memset(devPtr, value, count);
    flush(devPtr, HB_SYS_MEM_CACHE_CLEAN);
    return Success;
  }

  // Physical address of a managed pointer, for building hbDNNTensor without a
  // copy. Returns 0 when the pointer is not device memory we allocated.
  uint64_t physicalAddress(const void* ptr) {
    std::lock_guard<std::mutex> lock(m_mutex);
    Block* info = getBlockInfoNoLock(ptr);
    if (!info) {
      return 0;
    }
    const auto offset = static_cast<const char*>(ptr) -
        static_cast<const char*>(info->mem.virAddr);
    return info->mem.phyAddr + static_cast<uint64_t>(offset);
  }

 private:
  MemoryManager() = default;

  Block* getBlockInfoNoLock(const void* ptr) {
    auto it = m_registry.upper_bound(const_cast<void*>(ptr));
    if (it != m_registry.begin()) {
      --it;
      const char* p = static_cast<const char*>(ptr);
      const char* base = static_cast<const char*>(it->first);
      if (p >= base && p < (base + it->second.size)) {
        return &it->second;
      }
    }
    return nullptr;
  }

  std::map<void*, Block> m_registry;
  std::mutex m_mutex;
};

} // namespace

Error_t Malloc(void** devPtr, size_t size) {
  return MemoryManager::getInstance().allocate(
      devPtr, size, MemoryType::MemoryTypeDevice);
}

Error_t Free(void* devPtr) {
  return MemoryManager::getInstance().free(devPtr);
}

Error_t Borrow(void* devPtr, size_t size, uint64_t phyAddr) {
  return MemoryManager::getInstance().borrow(devPtr, size, phyAddr);
}

Error_t MallocHost(void** hostPtr, size_t size) {
  return MemoryManager::getInstance().allocate(
      hostPtr, size, MemoryType::MemoryTypeHost);
}

Error_t FreeHost(void* hostPtr) {
  return MemoryManager::getInstance().free(hostPtr);
}

Error_t Memcpy(void* dst, const void* src, size_t count, MemcpyKind kind) {
  return MemoryManager::getInstance().memcpy_(dst, src, count, kind);
}

Error_t MemcpyAsync(
    void* dst,
    const void* src,
    size_t count,
    MemcpyKind kind,
    Stream_t /*stream*/) {
  // The BPU submission path is synchronous (hbUCPSubmitTask + WaitTaskDone), so
  // there is no asynchronous copy engine to target. A synchronous copy is a
  // valid implementation of the async contract.
  return MemoryManager::getInstance().memcpy_(dst, src, count, kind);
}

Error_t PointerGetAttributes(PointerAttributes* attributes, const void* ptr) {
  return MemoryManager::getInstance().getPointerAttributes(attributes, ptr);
}

Error_t Memset(void* devPtr, int value, size_t count) {
  return MemoryManager::getInstance().memset_(devPtr, value, count);
}

Error_t MemsetAsync(
    void* devPtr,
    int value,
    size_t count,
    Stream_t /*stream*/) {
  return MemoryManager::getInstance().memset_(devPtr, value, count);
}

// Non-contract helper used by the Python runtime to hand a tensor's storage
// straight to hbDNNInferV2. Declared in bpu.h.
extern "C" FLAGOS_EXPORT uint64_t FlagosBPUPhysicalAddress(const void* ptr) {
  return MemoryManager::getInstance().physicalAddress(ptr);
}
