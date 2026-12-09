// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "host_allocator.h"

#include <flagos.h>

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS)
#include <cuda_runtime_api.h>
#include <native_host/backends/nvidia/cuda_graph.h>

#include <atomic>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#endif

namespace c10::flagos {

namespace {

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS)
struct PinnedCopy {
  PinnedCopy(const c10::Storage& dst, const c10::Storage& src)
      : dst(dst), src(src) {}

  ~PinnedCopy() {
    if (complete) cudaEventDestroy(complete);
  }

  c10::Storage dst;
  c10::Storage src;
  cudaEvent_t complete{nullptr};
};

using PinnedCopies = std::list<std::unique_ptr<PinnedCopy>>;

struct PinnedCopyQueue {
  std::mutex mutex;
  std::unordered_map<c10::Stream, PinnedCopies> by_stream;
};

std::atomic<bool> has_pinned_copies{false};

PinnedCopyQueue& pinned_copies() {
  // Pending transfers may outlive accelerator shutdown at process exit.
  static auto* queue = new PinnedCopyQueue;
  return *queue;
}
#endif

struct HostAllocator final : c10::Allocator {
  HostAllocator() = default;

  static void ReportAndDelete(void* ptr) {
    if (ptr) {
      ::FreeHost(ptr);
    }
  }

  c10::DataPtr allocate(size_t size) override {
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS)
    ReleaseCompletedPinnedCopies();
#endif
    void* ptr = nullptr;
    if (size > 0) {
      ::MallocHost(&ptr, size);
    }
    return {ptr, ptr, &ReportAndDelete, c10::DeviceType::CPU};
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &ReportAndDelete;
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    ::Memcpy(dest, src, count, MemcpyHostToHost);
  }
};

static HostAllocator host_alloc;

} // namespace

c10::Allocator* GetHostAllocator() {
  return &host_alloc;
}

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS)
void ReleaseCompletedPinnedCopies() {
  if (!has_pinned_copies.load(std::memory_order_acquire) || cuda_graph_capture_active()) {
    return;
  }
  auto& queue = pinned_copies();
  // Dropping either storage can reenter an allocator.
  PinnedCopies completed;
  std::lock_guard<std::mutex> lock(queue.mutex);
  for (auto it = queue.by_stream.begin(); it != queue.by_stream.end();) {
    auto& copies = it->second;
    while (!copies.empty() && cudaEventQuery(copies.front()->complete) == cudaSuccess) {
      completed.splice(completed.end(), copies, copies.begin());
    }
    it = copies.empty() ? queue.by_stream.erase(it) : std::next(it);
  }
  has_pinned_copies.store(!queue.by_stream.empty(), std::memory_order_release);
}

void CopyPinnedAsync(
    const at::TensorBase& dst, const at::TensorBase& src, size_t bytes,
    MemcpyKind direction, c10::Stream stream) {
  ReleaseCompletedPinnedCopies();
  auto copy = std::make_unique<PinnedCopy>(dst.storage(), src.storage());
  TORCH_CHECK(cudaEventCreateWithFlags(&copy->complete, cudaEventDisableTiming) == cudaSuccess,
              "flagos: failed to create the pinned copy event");
  auto raw = reinterpret_cast<Stream_t>(static_cast<uintptr_t>(stream.id()));
  TORCH_CHECK(::MemcpyAsync(dst.data_ptr(), src.data_ptr(), bytes, direction, raw) == Success,
              "flagos: asynchronous pinned host copy failed");
  try {
    TORCH_CHECK(cudaEventRecord(copy->complete, reinterpret_cast<cudaStream_t>(raw)) == cudaSuccess,
                "flagos: failed to record the pinned copy event");
    auto& queue = pinned_copies();
    std::lock_guard<std::mutex> lock(queue.mutex);
    queue.by_stream[stream].push_back(std::move(copy));
    has_pinned_copies.store(true, std::memory_order_release);
  } catch (...) {
    if (::StreamSynchronize(raw) != Success) {
      // With completion unknown, keep both buffers live until process exit.
      copy.release();
    }
    throw;
  }
}
#endif

} // namespace c10::flagos
