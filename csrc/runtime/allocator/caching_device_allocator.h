// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/Device.h>
#include <c10/core/Storage.h>

#include <macros.h>

#include "allocator_stats.h"
#include "block.h"
#include "device_memory_interface.h"

#include <cstdint>
#include <deque>
#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace c10::flagos {

// AllocatorStats is defined in allocator_stats.h (shared with
// DeviceMemoryInterface's caching-delegation API without a circular include).

// The caching device allocator for PrivateUse1 devices.
// Maintains per-device free block pools and reuses memory to avoid
// repeated expensive device malloc/free calls.
class FLAGOS_EXPORT CachingDeviceAllocator final : public at::Allocator {
 public:
  explicit CachingDeviceAllocator(
      std::unique_ptr<DeviceMemoryInterface> backend);
  ~CachingDeviceAllocator() override;

  // at::Allocator interface
  at::DataPtr allocate(size_t nbytes) override;
  at::DeleterFnPtr raw_deleter() const override;
  void copy_data(void* dest, const void* src, std::size_t count) const override;

  // --- Caching-specific public API ---

  // Release all unoccupied cached memory back to the device.
  void empty_cache();

  // Finish using the device before Python's atexit handlers begin. Releases
  // cached blocks while the device runtime is still alive and prevents a late
  // tensor deleter from allocating a fresh block.
  void shutdown();

  // Record that a block's memory is used on the given stream.
  // This ensures the block won't be reused until the stream completes.
  void record_stream(const at::DataPtr& ptr, Stream_t stream);
  bool owns_data_ptr(const at::DataPtr& ptr) const;
#if defined(USE_ASCEND)
  bool owns_data_ptr_on_stream(const at::DataPtr& ptr, Stream_t stream) const;
#endif

  // Get statistics for a device.
  AllocatorStats get_stats(int device);

  // Physical free/total bytes, independently of the allocator's cached pool.
  std::pair<size_t, size_t> get_memory_info(int device);

  // Reset the peak watermarks for a device, keeping the live totals: the next
  // peak read is a maximum over what is live from here on, not an empty-struct
  // count. Matches the platform allocator's resetPeakStats, which is what the
  // delegating path uses, and torch.cuda.reset_peak_memory_stats.
  void reset_peak_stats(int device);

  // Whether caching is enabled (controlled by env var).
  static bool is_enabled();

  // CUDA-compatible captures retain a private pool through graph teardown.
  void begin_graph_pool(int device, uint64_t capture_id);
  void end_graph_pool(int device, uint64_t capture_id);
  void release_graph_pool(int device, uint64_t capture_id);
  bool has_active_graph_pool(int device, Stream_t stream);
  bool retain_copy_during_capture(
      int device, Stream_t stream, const c10::Storage& src, const c10::Storage& dst);

 private:
  struct GraphPool {
    BlockPool large_blocks{false};
    BlockPool small_blocks{true};
    std::unordered_map<const c10::StorageImpl*, c10::Storage> copy_storages;
    bool capturing{true};
  };

  // Per-device allocator state, each with its own lock.
  struct DeviceState {
    std::recursive_mutex mutex;
    BlockPool large_blocks{false};
    BlockPool small_blocks{true};
    std::unordered_set<Block*> active_blocks;
    // Events waiting to be processed: (event, block)
    std::deque<std::pair<Event_t, Block*>> outstanding_events;
    // Per-stream event queues prevent a pending event on one stream (e.g. NCCL)
    // from head-of-line blocking completed frees on other streams.
    std::unordered_map<Stream_t, std::deque<std::pair<Event_t, Block*>>> stream_events;
#if defined(FLAGOS_ACCEL_CUDA)
    std::unordered_map<Stream_t, std::unique_ptr<ExpandableSegment>> expandable_segments;
    std::vector<std::unique_ptr<ExpandableSegment>> retired_expandable_segments;
#endif
    AllocatorStats stats;
    std::unordered_map<uint64_t, std::unique_ptr<GraphPool>> graph_pools;
    size_t captures_underway{0};

    DeviceState() = default;
    ~DeviceState();
  };

  // Allocate a block from the cache or device.
  Block* alloc_block(size_t size, Stream_t stream, int device);

  // Free a block back to the cache.
  void free_block(Block* block);

  // Try to find a suitable cached block.
  Block* find_free_block(
      size_t size,
      Stream_t stream,
      BlockPool& pool,
      int device);

  // Allocate a new segment from the device and create a block.
  bool alloc_from_device(
      size_t size, Stream_t stream, int device, DeviceState& state,
      BlockPool& pool, Block** out);

  // Try to split a block if it's significantly larger than needed.
  void try_split_block(Block* block, size_t size);

  // Merge a freed block with adjacent free blocks. Returns the surviving block.
  Block* try_merge_blocks(Block* block, DeviceState& state);

  // Release all cached blocks for a device (used during OOM retry).
  bool release_cached_blocks(DeviceState& state);

  // Process completed events and return blocks to the pool.
  void process_events(DeviceState& state);
  bool drain_pending_events(DeviceState& state);

  // Static deleter function for DataPtr. Receives the Block* directly as the
  // DataPtr context (set at allocation), so no ptr->block lookup is needed.
  static void block_deleter(void* ctx);

  // Static deleter for the delegation path (frees via backend caching allocator).
  static void delegated_deleter(void* ptr);

  // Get or create per-device state.
  DeviceState& get_device_state(int device);

  std::unique_ptr<DeviceMemoryInterface> backend_;
  std::vector<std::unique_ptr<DeviceState>> device_states_;
  std::recursive_mutex device_states_mutex_;
  std::atomic<size_t> active_captures_{0};
  std::atomic<bool> shut_down_{false};

  // Global pointer to the singleton, used by the static deleter.
  static CachingDeviceAllocator* instance_;
};

// Get the global caching allocator instance (creates on first call).
FLAGOS_EXPORT CachingDeviceAllocator* GetCachingAllocator();

} // namespace c10::flagos
