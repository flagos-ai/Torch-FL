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
#elif defined(USE_ASCEND)
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#endif

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
#include <atomic>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#endif

namespace c10::flagos {

namespace {

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
struct PinnedCopy {
  PinnedCopy(const c10::Storage& dst, const c10::Storage& src, c10::Device device)
      : dst(dst), src(src)
#if defined(USE_ASCEND)
        , device(device)
#endif
  {
    (void)device;
  }

  ~PinnedCopy() {
    if (!complete) return;
#if defined(USE_ASCEND)
    try {
      const c10::DeviceGuard guard(device);
      ::EventDestroy(complete);
    } catch (const c10::Error&) {
      // An event may outlive device teardown, but the copy has completed.
    }
#else
    cudaEventDestroy(complete);
#endif
  }

  c10::Storage dst;
  c10::Storage src;
#if defined(USE_ASCEND)
  c10::Device device;
  Event_t complete{nullptr};
#else
  cudaEvent_t complete{nullptr};
#endif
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
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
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

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
void ReleaseCompletedPinnedCopies() {
  if (!has_pinned_copies.load(std::memory_order_acquire)) return;
#if defined(USE_ASCEND)
  int device = -1;
  if (::GetDevice(&device) != Success) return;
  auto stream = reinterpret_cast<aclrtStream>(::GetCurrentStreamForDevice(device));
  aclmdlRICaptureStatus status;
  aclmdlRI graph = nullptr;
  if (!stream || aclmdlRICaptureGetInfo(stream, &status, &graph) != ACL_SUCCESS ||
      status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
    return;
  }
#else
  if (cuda_graph_capture_active()) return;
#endif
  auto& queue = pinned_copies();
  // Dropping either storage can reenter an allocator.
  PinnedCopies completed;
  std::lock_guard<std::mutex> lock(queue.mutex);
  for (auto it = queue.by_stream.begin(); it != queue.by_stream.end();) {
    auto& copies = it->second;
#if defined(USE_ASCEND)
    const c10::DeviceGuard guard(it->first.device());
    while (!copies.empty() && ::EventQuery(copies.front()->complete) == Success) {
#else
    while (!copies.empty() && cudaEventQuery(copies.front()->complete) == cudaSuccess) {
#endif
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
  auto copy = std::make_unique<PinnedCopy>(dst.storage(), src.storage(), stream.device());
#if defined(USE_ASCEND)
  const auto created = ::EventCreate(&copy->complete) == Success;
#else
  const auto created =
      cudaEventCreateWithFlags(&copy->complete, cudaEventDisableTiming) == cudaSuccess;
#endif
  TORCH_CHECK(created, "flagos: failed to create the pinned copy event");
  auto raw = reinterpret_cast<Stream_t>(static_cast<uintptr_t>(stream.id()));
  TORCH_CHECK(::MemcpyAsync(dst.data_ptr(), src.data_ptr(), bytes, direction, raw) == Success,
              "flagos: asynchronous pinned host copy failed");
  try {
#if defined(USE_ASCEND)
    const auto recorded = ::EventRecord(copy->complete, raw) == Success;
#else
    const auto recorded =
        cudaEventRecord(copy->complete, reinterpret_cast<cudaStream_t>(raw)) == cudaSuccess;
#endif
    TORCH_CHECK(recorded, "flagos: failed to record the pinned copy event");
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
