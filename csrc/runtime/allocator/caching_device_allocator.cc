// Copyright (c) 2026, BAAI. All rights reserved.

#include "caching_device_allocator.h"

#if defined(USE_ASCEND)
#include "acl_graph_allocations.h"
#include "backends/ascend_memory.h"
#include "runtime/accelerator/ascend/acl_stream.h"
#endif
#if defined(USE_DCU)
#include "backends/hygon_memory.h"
#endif
#if defined(USE_ILUVATAR)
#include "backends/iluvatar_memory.h"
#endif
#if !defined(USE_ASCEND) && !defined(USE_TSINGMICRO) && !defined(USE_DCU) && \
    !defined(USE_GCU) && !defined(USE_MUSA) && !defined(USE_BPU) && \
    !defined(USE_KUNLUNXIN) && !defined(USE_MPS) && !defined(USE_ILUVATAR) && \
    !defined(USE_CAMBRICON)
#include "backends/nvidia_memory.h"
#endif
#if defined(USE_TSINGMICRO)
#include "backends/tsingmicro_memory.h"
#endif
#if defined(USE_GCU)
#include "backends/enflame_memory.h"
#endif
#if defined(USE_MUSA)
#include "backends/mthreads_memory.h"
#endif
#if defined(USE_BPU)
#include "backends/bpu_memory.h"
#endif
#if defined(USE_KUNLUNXIN)
#include "backends/kunlunxin_memory.h"
#endif
#if defined(USE_MPS)
#include "backends/apple_memory.h"
#endif
#if defined(USE_CAMBRICON)
#include "backends/cambricon_memory.h"
#endif

#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
#include <native_host/cuda_graph.h>
#endif
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
#include <runtime/host_allocator.h>
#endif

#include <c10/util/Exception.h>

#include <algorithm>
#include <flagos_env.h>
#if defined(FLAGOS_ACCEL_CUDA)
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#endif

namespace c10::flagos {

#if defined(USE_ASCEND)
namespace {

thread_local AscendGraphAllocations* active_acl_graph = nullptr;
std::mutex acl_graph_blocks_mutex;
std::unordered_map<Block*, bool> acl_graph_blocks;
std::atomic<size_t> acl_graph_block_count{0};

} // namespace

AscendGraphAllocations::AscendGraphAllocations(int device, Stream_t stream)
    : device_(device), stream_(stream) {
  TORCH_INTERNAL_ASSERT(active_acl_graph == nullptr);
  active_acl_graph = this;
}

void AscendGraphAllocations::end_capture() noexcept {
  if (active_acl_graph == this) active_acl_graph = nullptr;
}

bool AscendGraphAllocations::capturing() noexcept {
  return active_acl_graph != nullptr;
}

void AscendGraphAllocations::retain(Block* block, c10::DeleterFnPtr deleter) {
  auto* graph = active_acl_graph;
  if (graph == nullptr) return;
  TORCH_CHECK(block->device == graph->device_ && block->stream == graph->stream_,
              "ACLGraph allocations must use the capture device and stream");
  std::lock_guard<std::mutex> lock(acl_graph_blocks_mutex);
  graph->blocks_.push_back(block);
  try {
    acl_graph_blocks.emplace(block, false);
  } catch (...) {
    graph->blocks_.pop_back();
    throw;
  }
  graph->deleter_ = deleter;
  acl_graph_block_count.fetch_add(1, std::memory_order_release);
}

bool AscendGraphAllocations::defer_free(Block* block) {
  if (acl_graph_block_count.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> lock(acl_graph_blocks_mutex);
  auto item = acl_graph_blocks.find(block);
  if (item == acl_graph_blocks.end()) return false;
  item->second = true;
  return true;
}

void AscendGraphAllocations::release() {
  TORCH_INTERNAL_ASSERT(active_acl_graph != this);
  while (!blocks_.empty()) {
    auto* block = blocks_.back();
    blocks_.pop_back();
    bool pending_free;
    {
      std::lock_guard<std::mutex> lock(acl_graph_blocks_mutex);
      auto item = acl_graph_blocks.find(block);
      TORCH_INTERNAL_ASSERT(item != acl_graph_blocks.end());
      pending_free = item->second;
      acl_graph_blocks.erase(item);
      acl_graph_block_count.fetch_sub(1, std::memory_order_release);
    }
    if (pending_free) deleter_(block);
  }
}
#endif


namespace {

class ScopedBackendDevice {
 public:
  ScopedBackendDevice(DeviceMemoryInterface* backend, int target_device)
      : backend_(backend) {
    if (backend_->get_device_index(&prev_device_) != Success) {
      prev_device_ = -1;
      return;
    }
    if (prev_device_ != target_device &&
        backend_->set_device(target_device) == Success) {
      switched_ = true;
    }
  }

  ~ScopedBackendDevice() {
    if (switched_ && prev_device_ >= 0) {
      (void)backend_->set_device(prev_device_);
    }
  }

  ScopedBackendDevice(const ScopedBackendDevice&) = delete;
  ScopedBackendDevice& operator=(const ScopedBackendDevice&) = delete;

 private:
  DeviceMemoryInterface* backend_;
  int prev_device_ = -1;
  bool switched_ = false;
};

}  // namespace

#if defined(FLAGOS_ACCEL_CUDA)
namespace {

class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int target_device) {
    if (cudaGetDevice(&prev_device_) != cudaSuccess) {
      (void)cudaGetLastError();
      prev_device_ = -1;
      return;
    }
    if (prev_device_ == target_device) {
      ok_ = true;
      return;
    }
    if (cudaSetDevice(target_device) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    switched_ = true;
    ok_ = true;
  }

  ~ScopedCudaDevice() {
    if (switched_ && prev_device_ >= 0) {
      if (cudaSetDevice(prev_device_) != cudaSuccess) {
        (void)cudaGetLastError();
      }
    }
  }

  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

  bool ok() const { return ok_; }

 private:
  int prev_device_ = -1;
  bool switched_ = false;
  bool ok_ = false;
};

struct CudaDriverVmmApi {
  using DeviceGetFn = CUresult (*)(CUdevice*, int);
  using DeviceGetAttrFn = CUresult (*)(int*, CUdevice_attribute, CUdevice);
  using GetGranularityFn =
      CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  using AddressReserveFn =
      CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  using AddressFreeFn = CUresult (*)(CUdeviceptr, size_t);
  using MemCreateFn =
      CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  using MemMapFn =
      CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  using MemUnmapFn = CUresult (*)(CUdeviceptr, size_t);
  using MemReleaseFn = CUresult (*)(CUmemGenericAllocationHandle);
  using MemSetAccessFn = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

  DeviceGetFn device_get = nullptr;
  DeviceGetAttrFn device_get_attr = nullptr;
  GetGranularityFn get_granularity = nullptr;
  AddressReserveFn address_reserve = nullptr;
  AddressFreeFn address_free = nullptr;
  MemCreateFn mem_create = nullptr;
  MemMapFn mem_map = nullptr;
  MemUnmapFn mem_unmap = nullptr;
  MemReleaseFn mem_release = nullptr;
  MemSetAccessFn mem_set_access = nullptr;
  bool available = false;

  static const CudaDriverVmmApi& instance() {
    static const CudaDriverVmmApi api = []() {
      CudaDriverVmmApi a;
      void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
      if (!lib) return a;
      a.device_get = reinterpret_cast<DeviceGetFn>(dlsym(lib, "cuDeviceGet"));
      a.device_get_attr =
          reinterpret_cast<DeviceGetAttrFn>(dlsym(lib, "cuDeviceGetAttribute"));
      a.get_granularity = reinterpret_cast<GetGranularityFn>(
          dlsym(lib, "cuMemGetAllocationGranularity"));
      a.address_reserve =
          reinterpret_cast<AddressReserveFn>(dlsym(lib, "cuMemAddressReserve"));
      a.address_free =
          reinterpret_cast<AddressFreeFn>(dlsym(lib, "cuMemAddressFree"));
      a.mem_create = reinterpret_cast<MemCreateFn>(dlsym(lib, "cuMemCreate"));
      a.mem_map = reinterpret_cast<MemMapFn>(dlsym(lib, "cuMemMap"));
      a.mem_unmap = reinterpret_cast<MemUnmapFn>(dlsym(lib, "cuMemUnmap"));
      a.mem_release = reinterpret_cast<MemReleaseFn>(dlsym(lib, "cuMemRelease"));
      a.mem_set_access =
          reinterpret_cast<MemSetAccessFn>(dlsym(lib, "cuMemSetAccess"));
      a.available = a.device_get && a.device_get_attr && a.get_granularity &&
          a.address_reserve && a.address_free && a.mem_create && a.mem_map &&
          a.mem_unmap && a.mem_release && a.mem_set_access;
      return a;
    }();
    return api;
  }
};

}  // namespace

struct ExpandableSegment {
  int device = 0;
  Stream_t stream = nullptr;
  CUdeviceptr base_ptr = 0;
  size_t max_size = 0;
  size_t chunk_size = 0;
  size_t mapped_frontier = 0;
  size_t unmapped_bytes = 0;
  std::vector<CUmemGenericAllocationHandle> handles;
  Block* tail_block = nullptr;
  CUmemAllocationProp prop{};
  CUmemAccessDesc access_desc{};

  static bool is_enabled() {
    static const bool enabled =
        flagos_env::EnvFlag("FLAGOS_EXPANDABLE_SEGMENTS", true);
    return enabled;
  }

  static std::unique_ptr<ExpandableSegment> create(int device, Stream_t stream) {
    if (!is_enabled()) return nullptr;
    const auto& api = CudaDriverVmmApi::instance();
    if (!api.available) return nullptr;
    ScopedCudaDevice dev_guard(device);
    if (!dev_guard.ok()) {
      return nullptr;
    }
    // Ensure primary CUDA context is initialized before driver VMM calls.
    (void)cudaFree(nullptr);

    CUdevice cu_dev = 0;
    if (api.device_get(&cu_dev, device) != CUDA_SUCCESS) return nullptr;
    int vmm_supported = 0;
    if (api.device_get_attr(
            &vmm_supported,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            cu_dev) != CUDA_SUCCESS ||
        !vmm_supported) {
      return nullptr;
    }

    auto seg = std::make_unique<ExpandableSegment>();
    seg->device = device;
    seg->stream = stream;
    seg->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    seg->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    seg->prop.location.id = device;
    seg->access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    seg->access_desc.location.id = device;
    seg->access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    size_t gran = 0;
    if (api.get_granularity(
            &gran, &seg->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS ||
        gran == 0 || (kRoundLarge % gran) != 0) {
      return nullptr;
    }
    seg->chunk_size = ((kLargeBuffer + gran - 1) / gran) * gran;

    size_t free_mem = 0;
    size_t total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
      (void)cudaGetLastError();
      total_mem = 80ULL << 30;
    }
    // Reserve virtual address space significantly larger than physical memory
    // (zero physical GPU cost) so unmapped fragmented holes do not exhaust the
    // VA range before physical VRAM is full.
    const size_t base_target = std::max<size_t>(total_mem, 80ULL << 30);
    bool reserved = false;
    for (size_t mult : {4ULL, 2ULL, 1ULL}) {
      const size_t target = base_target * mult;
      const size_t aligned =
          ((target + seg->chunk_size - 1) / seg->chunk_size) * seg->chunk_size;
      if (api.address_reserve(&seg->base_ptr, aligned, gran, 0, 0) ==
          CUDA_SUCCESS) {
        seg->max_size = aligned;
        reserved = true;
        break;
      }
    }
    if (!reserved) {
      return nullptr;
    }
    seg->handles.assign(seg->max_size / seg->chunk_size, 0);
    return seg;
  }

  bool ensure_mapped_range(size_t offset, size_t len, AllocatorStats& stats) {
    if (len == 0) return true;
    if (offset + len > max_size) return false;
    const auto& api = CudaDriverVmmApi::instance();
    const size_t first_chunk = offset / chunk_size;
    const size_t last_chunk = (offset + len + chunk_size - 1) / chunk_size;
    std::vector<size_t> newly_mapped;
    for (size_t c = first_chunk; c < last_chunk; ++c) {
      if (handles[c] != 0) continue;
      CUmemGenericAllocationHandle h = 0;
      if (api.mem_create(&h, chunk_size, &prop, 0) != CUDA_SUCCESS) {
        goto rollback;
      }
      const CUdeviceptr va = base_ptr + c * chunk_size;
      if (api.mem_map(va, chunk_size, 0, h, 0) != CUDA_SUCCESS) {
        (void)api.mem_release(h);
        goto rollback;
      }
      if (api.mem_set_access(va, chunk_size, &access_desc, 1) != CUDA_SUCCESS) {
        (void)api.mem_unmap(va, chunk_size);
        (void)api.mem_release(h);
        goto rollback;
      }
      handles[c] = h;
      newly_mapped.push_back(c);
      stats.num_device_malloc++;
      stats.bytes_reserved += chunk_size;
      stats.peak_reserved = std::max(stats.peak_reserved, stats.bytes_reserved);
      if ((c + 1) * chunk_size <= mapped_frontier &&
          unmapped_bytes >= chunk_size) {
        unmapped_bytes -= chunk_size;
      }
    }
    return true;

  rollback:
    for (size_t c : newly_mapped) {
      const CUdeviceptr va = base_ptr + c * chunk_size;
      (void)api.mem_unmap(va, chunk_size);
      (void)api.mem_release(handles[c]);
      handles[c] = 0;
      stats.bytes_reserved -= chunk_size;
      if ((c + 1) * chunk_size <= mapped_frontier) {
        unmapped_bytes += chunk_size;
      }
    }
    return false;
  }

  bool unmap_free_range(
      size_t offset, size_t len, AllocatorStats& stats, bool& synced_stream) {
    if (len < chunk_size) return false;
    const auto& api = CudaDriverVmmApi::instance();
    const size_t first_chunk = (offset + chunk_size - 1) / chunk_size;
    const size_t last_chunk = (offset + len) / chunk_size;
    if (first_chunk >= last_chunk) return false;
    bool released = false;
    for (size_t c = first_chunk; c < last_chunk; ++c) {
      if (handles[c] == 0) continue;
      if (!synced_stream) {
        ScopedCudaDevice dev_guard(device);
        if (!dev_guard.ok()) {
          return released;
        }
        if (cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)) !=
            cudaSuccess) {
          (void)cudaGetLastError();
          return released;
        }
        synced_stream = true;
      }
      const CUdeviceptr va = base_ptr + c * chunk_size;
      if (api.mem_unmap(va, chunk_size) != CUDA_SUCCESS) {
        break;
      }
      const CUmemGenericAllocationHandle handle = handles[c];
      if (api.mem_release(handle) != CUDA_SUCCESS) {
        // Attempt to restore the mapping so accounting stays consistent.
        if (api.mem_map(va, chunk_size, 0, handle, 0) == CUDA_SUCCESS &&
            api.mem_set_access(va, chunk_size, &access_desc, 1) == CUDA_SUCCESS) {
          break;
        }
        handles[c] = 0;
        unmapped_bytes += chunk_size;
        break;
      }
      handles[c] = 0;
      stats.bytes_reserved -= chunk_size;
      stats.num_device_free++;
      unmapped_bytes += chunk_size;
      released = true;
    }
    return released;
  }

  void destroy() {
    if (base_ptr == 0) return;
    const auto& api = CudaDriverVmmApi::instance();
    ScopedCudaDevice dev_guard(device);
    for (size_t c = 0; c < handles.size(); ++c) {
      if (handles[c] != 0) {
        (void)api.mem_unmap(base_ptr + c * chunk_size, chunk_size);
        (void)api.mem_release(handles[c]);
        handles[c] = 0;
      }
    }
    (void)api.address_free(base_ptr, max_size);
    base_ptr = 0;
    tail_block = nullptr;
  }

  ~ExpandableSegment() { destroy(); }
};
#endif

CachingDeviceAllocator::DeviceState::~DeviceState() = default;

// Static singleton pointer for the deleter callback.
CachingDeviceAllocator* CachingDeviceAllocator::instance_ = nullptr;

// Check env var to determine if caching is enabled. Off by an explicit
// 0/false/off/no; the caching allocator is what the flagos device gets unless
// somebody asks for the vendor runtime's raw allocator instead.
bool CachingDeviceAllocator::is_enabled() {
  static bool enabled = flagos_env::EnvFlag("FLAGOS_USE_CACHING_ALLOCATOR", true);
  return enabled;
}

CachingDeviceAllocator::CachingDeviceAllocator(
    std::unique_ptr<DeviceMemoryInterface> backend)
    : backend_(std::move(backend)) {
  instance_ = this;
}

CachingDeviceAllocator::~CachingDeviceAllocator() {
  // On MUSA, musaFree can reach a torn-down context from this static destructor
  // and crash in muCtxGetCurrent. Process exit reclaims the remaining device
  // allocations. Live cache release via empty_cache() still uses musaFree.
#if !defined(USE_TSINGMICRO) && !defined(USE_BPU) && !defined(USE_GCU) && \
    !defined(USE_KUNLUNXIN) && !defined(USE_MPS) && !defined(USE_MUSA)
  // Release all cached memory on destruction.
  // On TsingMicro, skip this — the TX runtime may already be shut down
  // at process exit, causing segfaults in txFree.
  // Same on BPU: this allocator is a function-local static, so its destructor
  // runs from __run_exit_handlers, by which point libhbucp's own FINI_ARRAY
  // teardown may already have released the heap the UCP blocks live in, and
  // hbUCPFree aborts with "double free or corruption (fasttop)". Calling
  // torch_fl._C._empty_cache() before exit frees the same blocks cleanly, which
  // confirms the free path itself is fine and only the exit ordering is not.
  // Leaking at process exit is harmless: the kernel reclaims the ION/UCP
  // carveout when the fd closes.
  //
  // GCU has the same exit-ordering problem, and it only shows up for blocks on
  // a non-zero device: `torch.empty(8, device='flagos:1')` then exit aborts in
  // topsFree with "corrupted double-linked list", while the identical call on
  // flagos:0 exits cleanly. MALLOC_PERTURB_=42 makes it deterministic, which is
  // why CI (glibc, no tcache reuse to mask it) hit it while a bare local run
  // did not. `torch_fl._C._empty_cache()` before exit is clean here too, so as
  // above this is teardown ordering rather than a bad free.
  //
  // Kunlunxin is skipped on the same grounds, but defensively rather than from
  // a measurement: the exit ordering between libxpurt.so.2's own teardown and
  // this function-local static has not been exercised, and every vendored
  // runtime in this file that has been exercised turned out to need the skip.
  // Leaking at exit costs nothing -- the driver reclaims the allocation when
  // the process and its file descriptors go away.
  //
  // MPS joins them for the same reason in a different runtime: freeing a cached
  // block sends -release to an MTLBuffer, and this destructor runs from
  // __run_exit_handlers, after the Objective-C runtime and the Metal device the
  // buffers came from have begun tearing down. `torch_fl._C._empty_cache()`
  // before exit frees them cleanly while the runtime is still up; leaking the
  // remainder lets the OS reclaim the pages at process exit.
  for (auto& state_ptr : device_states_) {
    if (state_ptr) {
      release_cached_blocks(*state_ptr);
    }
  }
#endif
  instance_ = nullptr;
}

CachingDeviceAllocator::DeviceState& CachingDeviceAllocator::get_device_state(
    int device) {
  std::lock_guard<std::recursive_mutex> lock(device_states_mutex_);
  if (device >= static_cast<int>(device_states_.size())) {
    device_states_.resize(device + 1);
  }
  if (!device_states_[device]) {
    device_states_[device] = std::make_unique<DeviceState>();
  }
  return *device_states_[device];
}

at::DataPtr CachingDeviceAllocator::allocate(size_t nbytes) {
  TORCH_CHECK(
      !shut_down_.load(std::memory_order_relaxed),
      "flagos caching allocator is shut down; no allocation is possible "
      "after interpreter exit");
  int device = -1;
  backend_->get_device_index(&device);

  if (nbytes == 0) {
    // No memory to hand out, but the DataPtr's device still has to be the
    // current one: it is what the resulting tensor reports as its device, and
    // the composite factories (arange, eye, ...) build their output by
    // `at::empty({0}, options)` and then filling it with an `_out` variant.
    // Pinning index 0 here made `torch.arange(..., device="flagos:1")` come
    // back as flagos:0. `empty_memory_format` has already installed a
    // DeviceGuard for the requested device, so the current index is right.
    //
    // A zero-byte request must not need a live runtime, so a failed query
    // degrades to index 0 rather than raising.
    return {nullptr, nullptr, &block_deleter,
            c10::Device(c10::DeviceType::PrivateUse1,
                        static_cast<c10::DeviceIndex>(device < 0 ? 0 : device))};
  }

  // A failed current-device probe must be reported before the allocation path.
  // In particular, the zero-byte fallback must not mask a runtime failure.
  TORCH_CHECK(
      device >= 0,
      "CachingDeviceAllocator: invalid device index for ",
      nbytes,
      " byte allocation");

  // Delegation path: the backend ships its own caching allocator (e.g. CUDA).
  // Route the allocation through it so flagos `empty` and boxed-kernel outputs
  // share one pool. We skip the built-in block pool entirely.
  if (backend_->provides_caching()) {
    void* ptr = backend_->caching_alloc(nbytes, /*stream=*/nullptr);
    TORCH_CHECK(
        ptr != nullptr,
        "CachingDeviceAllocator (delegated): failed to allocate ",
        nbytes,
        " bytes on device ",
        device);
    return {ptr, ptr, &delegated_deleter,
            c10::Device(c10::DeviceType::PrivateUse1,
                        static_cast<c10::DeviceIndex>(device))};
  }

  Stream_t stream = nullptr;
#if defined(USE_ASCEND)
  stream = reinterpret_cast<Stream_t>(
      at::native::flagos::ascend::GetCurrentAclStreamForDevice(device));
#elif defined(FLAGOS_ACCEL_CUDA) || defined(USE_CUDA) || defined(USE_DCU) || \
    defined(USE_MACA) || defined(USE_MUSA) || \
    ((defined(USE_ILUVATAR) || defined(USE_KUNLUNXIN) || defined(FLAGOS_ACCEL_PPU)) && \
     defined(FLAGOS_NATIVE_HOSTS))
  // Keep native runtime pools separate per stream. Same-stream reuse is ordered by
  // the queue; a free block must not be handed to a different queue prematurely.
  stream = ::GetCurrentStreamForDevice(device);
#endif

  Block* block = alloc_block(nbytes, stream, device);
  TORCH_CHECK(
      block != nullptr,
      "CachingDeviceAllocator: failed to allocate ",
      nbytes,
      " bytes on device ",
      device);

  auto curr_device =
      c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device));
  // Stash the Block* as the DataPtr context so the deleter can recover it in
  // O(1) with no side map / lock. The data pointer and context differ (data =
  // device memory, context = Block metadata), which DataPtr supports directly.
  at::DataPtr result{block->ptr, block, &block_deleter, curr_device};
#if defined(USE_ASCEND)
  AscendGraphAllocations::retain(block, &block_deleter);
#endif
  return result;
}

at::DeleterFnPtr CachingDeviceAllocator::raw_deleter() const {
  return &block_deleter;
}

void CachingDeviceAllocator::copy_data(
    void* dest,
    const void* src,
    std::size_t count) const {
  backend_->memcpy(dest, src, count, MemcpyDeviceToDevice);
}

// --- Core allocation logic ---

Block* CachingDeviceAllocator::alloc_block(
    size_t size,
    Stream_t stream,
    int device) {
  size_t alloc_size = round_size(size);
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);

  BlockPool* selected =
      (alloc_size <= kSmallSize) ? &state.small_blocks : &state.large_blocks;

#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  if (state.captures_underway != 0) {
    if (const auto capture = cuda_stream_capture_id(stream)) {
      const auto graph = state.graph_pools.find(*capture);
      TORCH_CHECK(graph != state.graph_pools.end() && graph->second->capturing,
                  "CUDA capture must use a Torch-FL graph pool");
      auto& pools = *graph->second;
      selected = (alloc_size <= kSmallSize) ? &pools.small_blocks : &pools.large_blocks;
    }
  } else
#endif
  {
    // Querying an event from a capturing stream is invalid.
    process_events(state);
  }

  BlockPool& pool = *selected;
  auto try_obtain_block = [&]() -> Block* {
    Block* b = find_free_block(alloc_size, stream, pool, device);
    if (b) {
#if defined(FLAGOS_ACCEL_CUDA)
      if (b->segment && b->segment->unmapped_bytes > 0) {
        const size_t offset = reinterpret_cast<uintptr_t>(b->ptr) -
            static_cast<uintptr_t>(b->segment->base_ptr);
        if (!b->segment->ensure_mapped_range(offset, alloc_size, state.stats)) {
          pool.blocks.insert(b);
          return nullptr;
        }
      }
#endif
      return b;
    }
    if (alloc_from_device(alloc_size, stream, device, state, pool, &b)) {
      return b;
    }
    return nullptr;
  };

  Block* block = try_obtain_block();
  if (!block) {
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
    // Device frees during capture may invalidate the capturing stream.
    if (state.captures_underway != 0) {
      return nullptr;
    }
#endif
#if defined(USE_ASCEND)
    if (AscendGraphAllocations::capturing()) {
      return nullptr;
    }
#endif
    // First drain pending cross-stream events before tearing down cached blocks.
    process_events(state);
    if (drain_pending_events(state)) {
      block = try_obtain_block();
    }
  }
  if (!block) {
    // Still OOM - release cached blocks and retry.
    process_events(state);
    release_cached_blocks(state);
    state.stats.num_alloc_retries++;

    block = try_obtain_block();
    if (!block) {
      // Still OOM after releasing cache.
      return nullptr;
    }
  }

  TORCH_INTERNAL_ASSERT(block != nullptr && block->ptr != nullptr);

  // Split block if significantly larger than needed.
  try_split_block(block, alloc_size);

  block->allocated = true;
  block->requested_size = size;
  state.active_blocks.insert(block);

  // Update stats.
  state.stats.bytes_allocated += block->size;
  state.stats.peak_allocated =
      std::max(state.stats.peak_allocated, state.stats.bytes_allocated);
  state.stats.num_alloc_calls++;

  return block;
}

void CachingDeviceAllocator::free_block(Block* block) {
  if (shut_down_.load(std::memory_order_relaxed)) {
    // The device runtime may already be gone. The OS reclaims this allocation
    // with the process; keep the Block out of a pool initialised during exit.
    static_cast<void>(block);
    return;
  }
  auto& state = get_device_state(block->device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);

  block->allocated = false;
  state.active_blocks.erase(block);

  // Update stats.
  state.stats.bytes_allocated -= block->size;
  state.stats.num_free_calls++;

#if defined(USE_MPS)
  if (block->mps_default_snapshot) {
    state.outstanding_events.emplace_back(block->mps_default_snapshot, block);
    block->mps_default_snapshot = nullptr;
    ++block->event_count;
  }
#endif

  // Record completion events for streams registered via record_stream() now
  // that the producer/consumer ops have been enqueued and the tensor is freed.
  if (!block->stream_uses.empty()) {
    auto uses = std::move(block->stream_uses);
    block->stream_uses.clear();
    ScopedBackendDevice dev_guard(backend_.get(), block->device);
    for (Stream_t use_stream : uses) {
      Event_t event = nullptr;
      Error_t err = backend_->event_create(&event);
      TORCH_CHECK(err == Success, "Failed to create event for record_stream");
      err = backend_->event_record(event, use_stream);
      if (err != Success) {
        backend_->event_destroy(event);
        TORCH_CHECK(false, "Failed to record event for record_stream");
      }
      block->event_count++;
      state.stream_events[use_stream].push_back({event, block});
    }
  }

  // If there are outstanding events on other streams, defer the free.
  if (block->event_count > 0) {
    // Block will be returned to pool when events complete.
    return;
  }

  // Try to merge with adjacent free blocks.
  Block* merged = try_merge_blocks(block, state);

  // Return block to its original pool.
  // Use the pool pointer stored on the block (set at allocation time)
  // rather than re-classifying by size. This ensures that a small-pool
  // block that grows after merging remains findable from the small pool.
  TORCH_INTERNAL_ASSERT(merged->pool != nullptr);
  merged->pool->blocks.insert(merged);
}

Block* CachingDeviceAllocator::find_free_block(
    size_t size,
    Stream_t stream,
    BlockPool& pool,
    int device) {
  // Create a search key.
  Block search_key(device, stream, size);
  auto it = pool.blocks.lower_bound(&search_key);

  if (it == pool.blocks.end()) {
    return nullptr;
  }

  Block* block = *it;
  // Must be on the same stream (or we'd need synchronization).
  if (block->stream != stream) {
    return nullptr;
  }

  pool.blocks.erase(it);
  return block;
}

bool CachingDeviceAllocator::alloc_from_device(
    size_t size,
    Stream_t stream,
    int device,
    DeviceState& state,
    BlockPool& pool,
    Block** out) {
#if defined(FLAGOS_ACCEL_CUDA)
  const bool is_default_large_pool = (&pool == &state.large_blocks);
  if (is_default_large_pool && size > kSmallSize &&
      state.captures_underway == 0 && ExpandableSegment::is_enabled()) {
    auto it = state.expandable_segments.find(stream);
    if (it == state.expandable_segments.end()) {
      auto seg = ExpandableSegment::create(device, stream);
      it = state.expandable_segments.emplace(stream, std::move(seg)).first;
    }
    if (ExpandableSegment* seg = it->second.get()) {
      auto va_exhausted = [&]() -> bool {
        if (seg->tail_block && !seg->tail_block->allocated &&
            seg->tail_block->event_count == 0) {
          const size_t tail_offset =
              reinterpret_cast<uintptr_t>(seg->tail_block->ptr) -
              static_cast<uintptr_t>(seg->base_ptr);
          const size_t need_end = tail_offset + size;
          const size_t new_frontier = std::max(
              seg->mapped_frontier,
              ((need_end + seg->chunk_size - 1) / seg->chunk_size) *
                  seg->chunk_size);
          return new_frontier > seg->max_size;
        }
        const size_t alloc_chunks =
            ((size + seg->chunk_size - 1) / seg->chunk_size) * seg->chunk_size;
        return seg->mapped_frontier + alloc_chunks > seg->max_size;
      };
      if (va_exhausted()) {
        state.retired_expandable_segments.push_back(std::move(it->second));
        it->second = ExpandableSegment::create(device, stream);
        seg = it->second.get();
      }
      if (!seg) {
        // Fall through to standard device_malloc if a fresh VA segment cannot
        // be reserved.
      } else {
        // Fast-path: extend a free tail block in-place so adjacent blocks stay
        // contiguous.
        if (seg->tail_block && !seg->tail_block->allocated &&
            seg->tail_block->event_count == 0) {
          Block* tail = seg->tail_block;
          const size_t tail_offset = reinterpret_cast<uintptr_t>(tail->ptr) -
              static_cast<uintptr_t>(seg->base_ptr);
          const size_t need_end = tail_offset + size;
          const size_t new_frontier = std::max(
              seg->mapped_frontier,
              ((need_end + seg->chunk_size - 1) / seg->chunk_size) *
                  seg->chunk_size);
          if (new_frontier <= seg->max_size &&
              seg->ensure_mapped_range(
                  tail_offset, new_frontier - tail_offset, state.stats)) {
            pool.blocks.erase(tail);
            tail->size = new_frontier - tail_offset;
            seg->mapped_frontier = new_frontier;
            *out = tail;
            return true;
          }
          *out = nullptr;
          return false;
        }
        // Otherwise append a fresh chunk-aligned block at the segment frontier.
        const size_t start_offset = seg->mapped_frontier;
        const size_t alloc_chunks =
            ((size + seg->chunk_size - 1) / seg->chunk_size) * seg->chunk_size;
        if (start_offset + alloc_chunks <= seg->max_size &&
            seg->ensure_mapped_range(start_offset, alloc_chunks, state.stats)) {
          void* ptr = reinterpret_cast<void*>(seg->base_ptr + start_offset);
          Block* block = new Block(device, stream, alloc_chunks, &pool, ptr);
          block->segment = seg;
          block->prev = seg->tail_block;
          if (seg->tail_block) {
            seg->tail_block->next = block;
          }
          seg->tail_block = block;
          seg->mapped_frontier = start_offset + alloc_chunks;
          *out = block;
          return true;
        }
        *out = nullptr;
        return false;
      }
    }
  }
#endif
  size_t alloc_size = get_allocation_size(size);

  // Ensure device is set correctly.
  backend_->set_device(device);

  void* ptr = nullptr;
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  const bool graph_pool = &pool != &state.small_blocks && &pool != &state.large_blocks;
  const Error_t err = graph_pool ? cuda_graph_device_malloc(&ptr, alloc_size)
                                 : backend_->device_malloc(&ptr, alloc_size);
#else
  const Error_t err = backend_->device_malloc(&ptr, alloc_size);
#endif
  if (err != Success || ptr == nullptr) {
    *out = nullptr;
    return false;
  }

  state.stats.num_device_malloc++;
  state.stats.bytes_reserved += alloc_size;
  state.stats.peak_reserved =
      std::max(state.stats.peak_reserved, state.stats.bytes_reserved);

  Block* block = new Block(device, stream, alloc_size, &pool, ptr);
  *out = block;
  return true;
}

void CachingDeviceAllocator::try_split_block(Block* block, size_t size) {
  if (block->size <= size) {
    return;
  }

  size_t remaining = block->size - size;
  if (remaining < kMinBlockSize) {
    return;
  }

  // Create a new block for the remainder.
  Block* remaining_block = new Block(
      block->device,
      block->stream,
      remaining,
      block->pool,
      static_cast<char*>(block->ptr) + size);

  remaining_block->segment = block->segment;
  remaining_block->prev = block;
  remaining_block->next = block->next;
  if (block->next) {
    block->next->prev = remaining_block;
  }
  block->next = remaining_block;
  block->size = size;
#if defined(FLAGOS_ACCEL_CUDA)
  if (block->segment && block->segment->tail_block == block) {
    block->segment->tail_block = remaining_block;
  }
#endif

  // Insert remainder into the pool.
  block->pool->blocks.insert(remaining_block);
}

Block* CachingDeviceAllocator::try_merge_blocks(
    Block* block,
    DeviceState& state) {
  // Merge with next block if it's free.
  if (block->next && !block->next->allocated &&
      block->next->event_count == 0) {
    Block* next = block->next;

    // Remove next from its pool (use pool pointer, not size-based lookup).
    TORCH_INTERNAL_ASSERT(next->pool != nullptr);
    next->pool->blocks.erase(next);

    block->size += next->size;
    block->next = next->next;
    if (next->next) {
      next->next->prev = block;
    }
#if defined(FLAGOS_ACCEL_CUDA)
    if (next->segment && next->segment->tail_block == next) {
      next->segment->tail_block = block;
    }
#endif
    delete next;
  }

  // Merge with prev block if it's free.
  if (block->prev && !block->prev->allocated &&
      block->prev->event_count == 0) {
    Block* prev = block->prev;

    // Remove prev from its pool (use pool pointer, not size-based lookup).
    TORCH_INTERNAL_ASSERT(prev->pool != nullptr);
    prev->pool->blocks.erase(prev);

    prev->size += block->size;
    prev->next = block->next;
    if (block->next) {
      block->next->prev = prev;
    }

    // block is now absorbed into prev.
#if defined(FLAGOS_ACCEL_CUDA)
    if (block->segment && block->segment->tail_block == block) {
      block->segment->tail_block = prev;
    }
#endif
    delete block;
    return prev;
  }

  return block;
}

bool CachingDeviceAllocator::release_cached_blocks(DeviceState& state) {
  bool released = false;

  auto release_pool = [&](BlockPool& pool) {
    std::vector<Block*> to_release;
    std::vector<Block*> to_keep;

#if defined(FLAGOS_ACCEL_CUDA)
    std::unordered_map<ExpandableSegment*, bool> synced_seg;
#endif
    for (auto* block : pool.blocks) {
      // A block can be recorded after it has returned to the pool. Releasing it
      // while that event is pending would free memory queued work still reads;
      // process_events returns it to the pool once the event completes.
#if defined(FLAGOS_ACCEL_CUDA)
      if (block->segment != nullptr) {
        if (block->event_count == 0) {
          const size_t offset = reinterpret_cast<uintptr_t>(block->ptr) -
              static_cast<uintptr_t>(block->segment->base_ptr);
          if (block->segment->unmap_free_range(
                  offset, block->size, state.stats, synced_seg[block->segment])) {
            released = true;
          }
        }
        to_keep.push_back(block);
        continue;
      }
#endif
      if (block->event_count == 0 && !block->is_split()) {
        to_release.push_back(block);
      } else {
        to_keep.push_back(block);
      }
    }
    pool.blocks.clear();

    for (auto* block : to_keep) {
      pool.blocks.insert(block);
    }

#if defined(USE_ASCEND)
    if (!to_release.empty()) {
      // The SDK free can wait for device work only after the host has sent it.
      at::native::flagos::ascend::WaitForAscendEagerSubmissions();
    }
#endif
    for (auto* block : to_release) {
      backend_->device_free(block->ptr);
      state.stats.bytes_reserved -= block->size;
      state.stats.num_device_free++;
      delete block;
      released = true;
    }
  };

  release_pool(state.small_blocks);
  release_pool(state.large_blocks);

  return released;
}

void CachingDeviceAllocator::process_events(DeviceState& state) {
  auto drain_deque = [&](std::deque<std::pair<Event_t, Block*>>& q) {
    while (!q.empty()) {
      auto& [event, block] = q.front();
      Error_t status = backend_->event_query(event);
      if (status == ErrorNotReady) {
        // Events on the same stream are FIFO-ordered.
        break;
      }
      backend_->event_destroy(event);
      block->event_count--;
      if (block->event_count == 0 && !block->allocated) {
        Block* merged = try_merge_blocks(block, state);
        TORCH_INTERNAL_ASSERT(merged->pool != nullptr);
        merged->pool->blocks.insert(merged);
      }
      q.pop_front();
    }
  };
  drain_deque(state.outstanding_events);
  for (auto it = state.stream_events.begin(); it != state.stream_events.end();) {
    drain_deque(it->second);
    if (it->second.empty()) {
      it = state.stream_events.erase(it);
    } else {
      ++it;
    }
  }
}

bool CachingDeviceAllocator::drain_pending_events(DeviceState& state) {
  bool drained = false;
  auto sync_deque = [&](std::deque<std::pair<Event_t, Block*>>& q) {
    while (!q.empty()) {
      auto& [event, block] = q.front();
      ::EventSynchronize(event);
      backend_->event_destroy(event);
      block->event_count--;
      if (block->event_count == 0 && !block->allocated) {
        Block* merged = try_merge_blocks(block, state);
        TORCH_INTERNAL_ASSERT(merged->pool != nullptr);
        merged->pool->blocks.insert(merged);
      }
      q.pop_front();
      drained = true;
    }
  };
  sync_deque(state.outstanding_events);
  for (auto it = state.stream_events.begin(); it != state.stream_events.end();) {
    sync_deque(it->second);
    if (it->second.empty()) {
      it = state.stream_events.erase(it);
    } else {
      ++it;
    }
  }
  return drained;
}

// --- Public API ---

void CachingDeviceAllocator::begin_graph_pool(int device, uint64_t capture_id) {
  TORCH_CHECK(is_enabled() && !backend_->provides_caching() &&
                  !shut_down_.load(std::memory_order_relaxed),
              "CUDA Graph capture requires the Torch-FL caching allocator");
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  const auto inserted = state.graph_pools.emplace(capture_id, std::make_unique<GraphPool>());
  TORCH_CHECK(inserted.second, "A CUDA Graph pool already exists for this capture");
  ++state.captures_underway;
  active_captures_.fetch_add(1, std::memory_order_release);
}

void CachingDeviceAllocator::end_graph_pool(int device, uint64_t capture_id) {
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  auto& pool = *state.graph_pools.at(capture_id);
  TORCH_INTERNAL_ASSERT(pool.capturing);
  pool.capturing = false;
  --state.captures_underway;
  active_captures_.fetch_sub(1, std::memory_order_release);
}

#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
bool CachingDeviceAllocator::has_active_graph_pool(int device, Stream_t stream) {
  if (active_captures_.load(std::memory_order_acquire) == 0) return false;
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  if (state.captures_underway == 0) return false;
  const auto capture = cuda_stream_capture_id(stream);
  if (!capture) return false;
  const auto graph = state.graph_pools.find(*capture);
  return graph != state.graph_pools.end() && graph->second->capturing;
}

bool CachingDeviceAllocator::retain_copy_during_capture(
    int device, Stream_t stream, const c10::Storage& src, const c10::Storage& dst) {
  if (active_captures_.load(std::memory_order_acquire) == 0) return false;
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  if (state.captures_underway == 0) return false;
  const auto capture = cuda_stream_capture_id(stream);
  if (!capture) return false;
  const auto graph = state.graph_pools.find(*capture);
  TORCH_CHECK(graph != state.graph_pools.end() && graph->second->capturing,
              "CUDA capture must use a Torch-FL graph pool");
  auto& pool = *graph->second;
  const auto retain = [&](const c10::Storage& storage) {
    const auto& data = storage.data_ptr();
    const auto* block = owns_data_ptr(data) ? static_cast<Block*>(data.get_context()) : nullptr;
    if (block && block->stream == stream &&
        (block->pool == &pool.small_blocks || block->pool == &pool.large_blocks)) {
      // FIFO reuse on this capture stream is already ordered with the copy.
      return;
    }
    pool.copy_storages.try_emplace(storage.unsafeGetStorageImpl(), storage);
  };
  retain(src);
  retain(dst);
  return true;
}
#endif

void CachingDeviceAllocator::release_graph_pool(int device, uint64_t capture_id) {
  if (shut_down_.load(std::memory_order_relaxed)) {
    return;
  }
  auto& state = get_device_state(device);
  // Storage deleters can reenter the allocator. Run them after unlocking.
  std::unique_ptr<GraphPool> released;
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  const auto graph = state.graph_pools.find(capture_id);
  TORCH_INTERNAL_ASSERT(graph != state.graph_pools.end() && !graph->second->capturing);
  auto& pool = *graph->second;

  // The executable has completed. Surviving tensors and outstanding uses
  // still own their blocks, which now belong to the ordinary allocator pools.
  const auto move_block = [&](Block* block) {
    if (block->pool == &pool.small_blocks) {
      block->pool = &state.small_blocks;
    } else if (block->pool == &pool.large_blocks) {
      block->pool = &state.large_blocks;
    }
  };
  for (auto* block : state.active_blocks) {
    move_block(block);
  }
  for (const auto& pending : state.outstanding_events) {
    move_block(pending.second);
  }
  for (const auto& kv : state.stream_events) {
    for (const auto& pending : kv.second) {
      move_block(pending.second);
    }
  }
  for (auto* block : pool.small_blocks.blocks) {
    move_block(block);
  }
  for (auto* block : pool.large_blocks.blocks) {
    move_block(block);
  }
  state.small_blocks.blocks.merge(pool.small_blocks.blocks);
  state.large_blocks.blocks.merge(pool.large_blocks.blocks);
  released = std::move(graph->second);
  state.graph_pools.erase(graph);
}

void CachingDeviceAllocator::empty_cache() {
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
  ReleaseCompletedPinnedCopies();
#endif
  if (backend_->provides_caching()) {
    backend_->caching_empty_cache();
    return;
  }
  std::lock_guard<std::recursive_mutex> lock(device_states_mutex_);
  for (auto& state_ptr : device_states_) {
    if (state_ptr) {
      std::lock_guard<std::recursive_mutex> dev_lock(state_ptr->mutex);
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
      if (state_ptr->captures_underway != 0) {
        continue;
      }
#endif
      process_events(*state_ptr);
      release_cached_blocks(*state_ptr);
    }
  }
}

void CachingDeviceAllocator::shutdown() {
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
  ReleaseCompletedPinnedCopies();
#endif
  std::lock_guard<std::recursive_mutex> lock(device_states_mutex_);
  // A C++ destructor may free the final tensor after Python's exit hooks have
  // run. Once this allocator is down, every later insertion in the block pools
  // is disallowed, so no DataPtr may enter a free list.
  shut_down_.store(true, std::memory_order_release);

  if (backend_->provides_caching()) {
    // Delegated allocators have already provided the cache. There is no flagos
    // free list to receive a late DataPtr.
    backend_->caching_empty_cache();
  } else {
    for (auto& state_ptr : device_states_) {
      if (state_ptr) {
        std::lock_guard<std::recursive_mutex> dev_lock(state_ptr->mutex);
#if defined(USE_MPS)
        for (auto* block : state_ptr->active_blocks) {
          if (block->mps_default_snapshot) {
            backend_->event_destroy(block->mps_default_snapshot);
            block->mps_default_snapshot = nullptr;
          }
        }
#endif
        process_events(*state_ptr);
        release_cached_blocks(*state_ptr);
      }
    }
  }
  // Keep the statistics alive for late observers. Every late free is rejected
  // above, so the remaining device states hold no reusable or releasable data.
  device_states_.clear();
}

bool CachingDeviceAllocator::owns_data_ptr(const at::DataPtr& ptr) const {
  return ptr.get_deleter() ==
      (backend_->provides_caching() ? &delegated_deleter : &block_deleter);
}

#if defined(USE_ASCEND)
bool CachingDeviceAllocator::owns_data_ptr_on_stream(
    const at::DataPtr& ptr, Stream_t stream) const {
  if (ptr.get_deleter() != &block_deleter) return false;
  const auto* block = static_cast<const Block*>(ptr.get_context());
  return block && block->stream == stream;
}
#endif

void CachingDeviceAllocator::record_stream(
    const at::DataPtr& ptr,
    Stream_t stream) {
  if (!ptr.get()) {
    return;
  }

  if (backend_->provides_caching()) {
    backend_->caching_record_stream(ptr.get(), stream);
    return;
  }

  // The Block* is stored as the DataPtr context by allocate(). Only trust it
  // when the deleter matches (i.e. this DataPtr came from our block pool, not
  // the delegation path or a foreign allocator).
  if (ptr.get_deleter() != &block_deleter) {
    return;
  }
  Block* block = static_cast<Block*>(ptr.get_context());
  if (!block) {
    return;
  }

#if defined(USE_ASCEND) || (defined(FLAGOS_NATIVE_HOSTS) && \
    (defined(FLAGOS_ACCEL_CUDA) || defined(FLAGOS_ACCEL_PPU) || \
     defined(USE_KUNLUNXIN) || defined(USE_ILUVATAR)))
  // Free blocks stay in their allocation stream's pool. The queue
  // orders reuse there, so only users on other streams need an event.
  if (block->stream == stream) return;
#endif

#if defined(USE_ASCEND)
  // A cross-stream event must follow any pending enqueue on the source stream.
  at::native::flagos::ascend::FlushAscendEager();
#endif
  auto& state = get_device_state(block->device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);

#if defined(USE_MPS)
  // The latest command buffer on the default Metal queue orders all earlier
  // uses. Keep one snapshot per live block and queue it when the block is freed.
  if (block->allocated &&
      (!stream || stream == ::GetDefaultStreamForDevice(block->device))) {
    auto& snapshot = block->mps_default_snapshot;
    if (!snapshot) {
      TORCH_CHECK(backend_->event_create(&snapshot) == Success,
                  "MPS default stream snapshot allocation failed");
    }
    TORCH_CHECK(backend_->event_record(snapshot, stream) == Success,
                "MPS default stream snapshot recording failed");
    return;
  }
#endif

#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  if (state.captures_underway != 0) {
    TORCH_CHECK(!cuda_stream_capture_id(stream),
                "record_stream on a capturing stream cannot extend a tensor's lifetime");
  }
#endif
  if (block->allocated) {
    // Track stream usage until free_block() so work queued on `stream` after
    // record_stream() completes before this block can be reused.
    if (std::find(block->stream_uses.begin(), block->stream_uses.end(), stream) ==
        block->stream_uses.end()) {
      block->stream_uses.push_back(stream);
    }
    return;
  }

  // Fallback for blocks already outside active_blocks: record immediately.
  ScopedBackendDevice dev_guard(backend_.get(), block->device);
  Event_t event = nullptr;
  Error_t err = backend_->event_create(&event);
  TORCH_CHECK(err == Success, "Failed to create event for record_stream");

  err = backend_->event_record(event, stream);
  if (err != Success) {
    backend_->event_destroy(event);
    TORCH_CHECK(false, "Failed to record event for record_stream");
  }

  if (block->event_count == 0 && block->pool != nullptr) {
    block->pool->blocks.erase(block);
  }
  block->event_count++;
  state.stream_events[stream].push_back({event, block});
}

std::pair<size_t, size_t> CachingDeviceAllocator::get_memory_info(int device) {
  int previous = -1;
  TORCH_CHECK(backend_->get_device_index(&previous) == Success,
              "Failed to read the current device for memory info");
  TORCH_CHECK(backend_->set_device(device) == Success,
              "Failed to select device for memory info");
  size_t free = 0, total = 0;
  const auto status = backend_->get_memory_info(&free, &total);
  const auto restore_status = backend_->set_device(previous);
  TORCH_CHECK(status == Success, "Failed to query physical device memory");
  TORCH_CHECK(restore_status == Success, "Failed to restore device after memory query");
  // The device SDK can report an advisory free count above its capacity.
  return {std::min(free, total), total};
}

AllocatorStats CachingDeviceAllocator::get_stats(int device) {
  if (backend_->provides_caching()) {
    AllocatorStats stats;
    if (backend_->caching_get_stats(device, &stats)) {
      return stats;
    }
    return stats;  // empty stats if backend reports unsupported
  }
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  return state.stats;
}

void CachingDeviceAllocator::reset_peak_stats(int device) {
  if (backend_->provides_caching()) {
    backend_->caching_reset_peak_stats(device);
    return;
  }
  auto& state = get_device_state(device);
  std::lock_guard<std::recursive_mutex> lock(state.mutex);
  // Peaks only, and re-based on the live totals rather than zeroed. This is what
  // the delegating path above gets from the platform allocator's resetPeakStats,
  // and what torch.cuda.reset_peak_memory_stats documents, so both paths now
  // answer the same question: "how much has been live at once since the reset".
  //
  // Zeroing the whole struct instead (the previous behaviour) dropped
  // bytes_allocated/bytes_reserved too, so the next peak read measured only what
  // the call allocated on top of an allocator that reported itself empty -- a
  // resident model's weights simply vanished from the number. The num_* counters
  // in the same struct are cumulative and belong to no watermark, so they are
  // left alone; a reset that restarted them would break every caller that takes
  // a delta across it.
  state.stats.peak_allocated = state.stats.bytes_allocated;
  state.stats.peak_reserved = state.stats.bytes_reserved;
}

// Static deleter invoked by DataPtr when a tensor is freed. The context is the
// Block* stashed by allocate(), so freeing is O(1) with no map lookup or lock.
void CachingDeviceAllocator::block_deleter(void* ctx) {
  if (!ctx || !instance_) {
    return;
  }
  auto* block = static_cast<Block*>(ctx);
#if defined(USE_ASCEND)
  if (AscendGraphAllocations::defer_free(block)) return;
#endif
  instance_->free_block(block);
}

// Deleter for the delegation path: free straight back to the backend's caching
// allocator (no flagos block pool involved).
void CachingDeviceAllocator::delegated_deleter(void* ptr) {
  if (!ptr || !instance_) {
    return;
  }
  instance_->backend_->caching_free(ptr);
}

// --- Global accessor ---

CachingDeviceAllocator* GetCachingAllocator() {
  static std::unique_ptr<CachingDeviceAllocator> alloc;
  static std::once_flag flag;
  std::call_once(flag, []() {
    // Select backend based on build configuration.
#if defined(USE_ASCEND)
    auto backend = std::make_unique<AscendDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_TSINGMICRO)
    auto backend = std::make_unique<TsingMicroDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_DCU)
    // Use the shared caching allocator over DTK runtime primitives.
    auto backend = std::make_unique<DcuDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_ILUVATAR)
    // Iluvatar corex: the CUDA-shaped C runtime directly, with flagos's own
    // caching on top. Unlike the CUDA platform there is no torch CUDA storage to
    // share a pool with -- iluvatar is not a boxing platform -- so the
    // c10::cuda::CUDACachingAllocator delegation is dropped rather than kept
    // (see backends/iluvatar_memory.h), which is what keeps libc10_cuda.so out
    // of the wheel.
    auto backend = std::make_unique<IluvatarDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_GCU)
    auto backend = std::make_unique<GcuDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_MUSA)
    // MUSA: raw musa* runtime with flagos's own caching on top. The vendor
    // MUSACachingAllocator claims the same PrivateUse1 allocator slot flagos
    // registers, so it is deliberately not delegated to (see mthreads_memory.h).
    auto backend = std::make_unique<MusaDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_BPU)
    // BPU: memory comes from the UCP allocator via the accelerator/bpu
    // contract functions, which also own the virtual->physical map the
    // zero-copy inference path needs.
    auto backend = std::make_unique<BPUDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_KUNLUNXIN)
    // Kunlunxin XPU: raw xpu_* runtime behind the flagos contract functions,
    // with flagos's own caching on top. The XPU SDK ships no caching allocator
    // to delegate to (see backends/kunlunxin_memory.h).
    auto backend = std::make_unique<KunlunxinDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_CAMBRICON)
    // Cambricon MLU: cnrtMalloc via the accelerator/cambricon contract
    // functions, with flagos's own block pool on top. The Neuware toolkit ships
    // no caching allocator of its own to delegate to -- torch_mlu brings
    // MLUCachingAllocator, but torch_mlu is not installed by design -- so
    // provides_caching() stays at its false default.
    auto backend = std::make_unique<CambriconDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#elif defined(USE_MPS)
    // Apple Metal: MTLBuffers from the accelerator/apple contract functions, with
    // flagos's own block pool on top. There is no Apple caching allocator to
    // delegate to (MPSDeviceMemory leaves provides_caching() at the default
    // false), and torch's own MPS allocator claims a different slot entirely.
    auto backend = std::make_unique<MpsDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#else
    // CUDA (and Metax, which uses CUDA-compatible API)
    auto backend = std::make_unique<CudaDeviceMemory>();
    alloc = std::make_unique<CachingDeviceAllocator>(std::move(backend));
#endif
  });
  return alloc.get();
}

} // namespace c10::flagos
