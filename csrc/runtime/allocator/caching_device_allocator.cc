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
#include <limits>
#include <flagos_env.h>

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
#include <runtime/accelerator/nvidia/owned_stream.h>
#endif

namespace c10::flagos {

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
namespace {
constexpr size_t kMaxSplitSize = 128ull << 20;

// On the last allocation attempt before flushing, allow bounded internal
// fragmentation. A larger tail is useful only if try_split_block can keep it.
bool pressure_fit(const Block& block, size_t size) {
  if (block.allocated || block.is_split() || block.size < size) return false;
  const size_t tail = block.size - size;
  return tail <= std::max(kLargeBuffer, size / 4) ||
      (size >= kMaxSplitSize && tail >= kMaxSplitSize);
}

// Prefer one segment that covers the deficit. Otherwise release the largest
// eligible segment first to minimize synchronous driver calls.
Block* find_releasable_segment(const BlockPool& pool, size_t deficit) {
  Block* fit = nullptr;
  Block* largest = nullptr;
  for (Block* block : pool.blocks) {
    if (block->allocated || block->event_count || block->is_split()) continue;
    if (block->size >= deficit) {
      if (!fit || block->size < fit->size) fit = block;
    } else if (!largest || block->size > largest->size) {
      largest = block;
    }
  }
  return fit ? fit : largest;
}

Block* take_whole_segment(BlockPool& pool, Stream_t stream, size_t size) {
  Block* best = nullptr;
  for (Block* block : pool.blocks) {
    if (block->event_count || !pressure_fit(*block, size)) continue;
    if (block->stream == stream) {
      best = block;
      break;  // pool is ordered by stream, size and address
    }
    if (block->stream_generation && (!best || block->size < best->size)) best = block;
  }
  if (!best) return nullptr;
  if (best->stream != stream) {
    Event_t ready = nullptr;
    TORCH_CHECK(::EventCreateWithFlags(&ready, cudaEventDisableTiming) == Success,
                "CUDA allocator event creation failed");
    auto status = nvidia::RecordOwnedEvent(best->stream, best->stream_generation, ready);
    if (status == Success) status = ::StreamWaitEvent(stream, ready, 0);
    const auto destroyed = ::EventDestroy(ready);
    TORCH_CHECK(destroyed == Success, "CUDA allocator event destruction failed");
    if (status == ErrorNotSupported) return nullptr;
    TORCH_CHECK(status == Success, "CUDA allocator stream transfer failed");
    best->stream_generation = nvidia::StreamGeneration(stream);
  }
  pool.blocks.erase(best);
  best->stream = stream;
  return best;
}
}
#endif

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
#elif defined(FLAGOS_ACCEL_CUDA) || defined(USE_CUDA) || defined(USE_MACA) || \
    defined(USE_MUSA) || \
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
  // Try to find a free block in the pool.
  Block* block = find_free_block(alloc_size, stream, pool, device);

  if (!block) {
    // No suitable cached block found, allocate from device.
    // First attempt:
    if (!alloc_from_device(alloc_size, stream, device, state, pool, &block)) {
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
      // OOM - try to free cached blocks and retry.
      process_events(state);
      release_cached_blocks(state);
      state.stats.num_alloc_retries++;

      if (!alloc_from_device(alloc_size, stream, device, state, pool, &block)) {
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
        TORCH_CHECK(false, "CachingDeviceAllocator: failed to allocate ", size,
                    " bytes on device ", device, ", active ", state.stats.bytes_allocated,
                    ", reserved ", state.stats.bytes_reserved,
                    ", pending events ", state.outstanding_events.size());
#endif
        return nullptr;
      }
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

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  if (block->size >= kMaxSplitSize) {
    // Keep large segments available for subsequent activations. A tiny live
    // allocation would otherwise pin an entire segment through an OOM retry.
    if (size < kMaxSplitSize) {
      return nullptr;
    }
    const size_t remainder = block->size - size;
    const size_t max_waste =
        std::max(kLargeBuffer, std::min<size_t>(kMaxSplitSize, size / 4));
    if (remainder >= max_waste && remainder < kMaxSplitSize) {
      // This block would waste too much space but cannot be split. Look
      // for the smallest same-stream block with a reusable large tail.
      if (size > std::numeric_limits<size_t>::max() - kMaxSplitSize) {
        return nullptr;
      }
      Block split_key(device, stream, size + kMaxSplitSize);
      it = pool.blocks.lower_bound(&split_key);
      if (it == pool.blocks.end() || (*it)->stream != stream) {
        return nullptr;
      }
      block = *it;
    }
  }
#endif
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
  size_t alloc_size = get_allocation_size(size);

  // Ensure device is set correctly.
  backend_->set_device(device);
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  // cuBLAS and cuDNN also allocate outside the tensor pool. Release unused
  // segments before a new segment consumes the last device memory.
  if (state.captures_underway == 0 && state.stats.bytes_reserved > state.stats.bytes_allocated) {
    size_t available = 0, total = 0;
    if (backend_->get_memory_info(&available, &total) == Success &&
        available < alloc_size + std::min<size_t>(total / 32, 1ull << 30)) {
      if (size >= kLargeBuffer && &pool == &state.large_blocks) {
        if ((*out = take_whole_segment(pool, stream, size))) return true;
      }
      // A released segment may still have consumers on other streams.
      // Order reuse after all of them on its owning stream.
      if (size >= kMaxSplitSize && &pool == &state.large_blocks) {
        auto& pending = state.outstanding_events;
        auto found = std::find_if(pending.begin(), pending.end(), [&](const auto& entry) {
          const Block* block = entry.second;
          return block->pool == &pool && block->stream == stream && pressure_fit(*block, size);
        });
        if (found != pending.end()) {
          Block* block = found->second;
          for (const auto& [event, owner] : pending) {
            if (owner != block) continue;
            auto status = cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream),
                                              reinterpret_cast<cudaEvent_t>(event), 0);
            TORCH_CHECK(status == cudaSuccess, "CUDA allocator event wait failed: ",
                        cudaGetErrorString(status));
          }
          auto end = std::remove_if(pending.begin(), pending.end(), [&](const auto& entry) {
            if (entry.second != block) return false;
            backend_->event_destroy(entry.first);
            --block->event_count;
            return true;
          });
          pending.erase(end, pending.end());
          TORCH_INTERNAL_ASSERT(block->event_count == 0);
          pool.blocks.erase(block);
          *out = block;
          return true;
        }
      }
      // Keep unrelated cached segments hot. Purging the entire cache here
      // forces the next iteration to repeat every malloc and device fence.
      const size_t target = alloc_size + std::min<size_t>(total / 32, 1ull << 30);
      while (available < target) {
        auto* block = find_releasable_segment(state.large_blocks, target - available);
        if (!block) {
          release_cached_blocks(state);
          break;
        }
        TORCH_CHECK(backend_->device_free(block->ptr) == Success,
                    "CUDA allocator failed to release a cached segment");
        state.large_blocks.blocks.erase(block);
        state.stats.bytes_reserved -= block->size;
        state.stats.num_device_free++;
        available += block->size;
        delete block;
      }
    }
  }
#endif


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
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  if (alloc_size >= kLargeBuffer && &pool == &state.large_blocks)
    block->stream_generation = nvidia::StreamGeneration(stream);
#endif
  *out = block;
  return true;
}

void CachingDeviceAllocator::try_split_block(Block* block, size_t size) {
  if (block->size <= size) {
    return;
  }

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  // Large blocks can split only when both halves remain large.
  if (block->size >= kMaxSplitSize &&
      (size < kMaxSplitSize || block->size - size < kMaxSplitSize)) {
    return;
  }
#endif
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

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  // Only whole segments migrate, so all fragments share one lifetime.
  remaining_block->stream_generation = block->stream_generation;
#endif
  remaining_block->prev = block;
  remaining_block->next = block->next;
  if (block->next) {
    block->next->prev = remaining_block;
  }
  block->next = remaining_block;
  block->size = size;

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

    for (auto* block : pool.blocks) {
      // A block can be recorded after it has returned to the pool. Releasing it
      // while that event is pending would free memory queued work still reads;
      // process_events returns it to the pool once the event completes.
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
  while (!state.outstanding_events.empty()) {
    auto& [event, block] = state.outstanding_events.front();

    Error_t status = backend_->event_query(event);
    if (status == ErrorNotReady) {
      // Events are ordered; if this one isn't ready, none after it are.
      break;
    }

    // Event completed - destroy it and decrement block's event count.
    backend_->event_destroy(event);
    block->event_count--;

    if (block->event_count == 0 && !block->allocated) {
      // Block is fully released from all streams, return to pool.
      Block* merged = try_merge_blocks(block, state);
      TORCH_INTERNAL_ASSERT(merged->pool != nullptr);
      merged->pool->blocks.insert(merged);
    }

    state.outstanding_events.pop_front();
  }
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
    TORCH_INTERNAL_ASSERT(owns_data_ptr(storage.data_ptr()));
    const auto* block = static_cast<Block*>(storage.data_ptr().get_context());
    if (block->stream == stream &&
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
  // Record an event on the given stream. When the event completes,
  // we know the stream is done using this block.
  Event_t event = nullptr;
  Error_t err = backend_->event_create(&event);
  TORCH_CHECK(err == Success, "Failed to create event for record_stream");

  err = backend_->event_record(event, stream);
  TORCH_CHECK(err == Success, "Failed to record event for record_stream");

  block->event_count++;
  state.outstanding_events.push_back({event, block});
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
    // DCU: DTK's CUDA compatibility layer supplies the runtime API, and caching
    // delegates to torch's own allocator via the device-generic registry --
    // c10::hip under the hood, no c10::cuda symbols (see backends/hygon_memory.h).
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
