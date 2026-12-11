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

#include "cuda_graph.h"

#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <torch/library.h>
#include <type_traits>

#include <runtime/allocator/caching_device_allocator.h>

// Keep graph lifecycle and allocator semantics shared across the two SDKs.
#if defined(USE_MUSA)
#include <musa_runtime_api.h>
#define FLAGOS_GRAPH_API(name) musa##name
#else
#include <cuda_runtime_api.h>
#define FLAGOS_GRAPH_API(name) cuda##name
#endif

namespace c10::flagos {
namespace {

thread_local bool capturing_graph = false;

void check_cuda(FLAGOS_GRAPH_API(Error_t) status, const char* action) {
  TORCH_CHECK(status == FLAGOS_GRAPH_API(Success),
              action, ": ", FLAGOS_GRAPH_API(GetErrorString)(status));
}

FLAGOS_GRAPH_API(Stream_t) current_cuda_stream(int device) {
  auto stream = ::GetCurrentStreamForDevice(device);
  TORCH_CHECK(stream != nullptr, "CUDA Graph could not resolve the FlagOS stream");
  return reinterpret_cast<FLAGOS_GRAPH_API(Stream_t)>(stream);
}

c10::Device flagos_device(int index) {
  return {c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(index)};
}

}  // namespace

std::optional<uint64_t> cuda_stream_capture_id(Stream_t stream) {
  auto raw = reinterpret_cast<FLAGOS_GRAPH_API(Stream_t)>(stream);
  if (raw == nullptr || raw == FLAGOS_GRAPH_API(StreamLegacy)) {
    return std::nullopt;
  }
  FLAGOS_GRAPH_API(StreamCaptureStatus) status = FLAGOS_GRAPH_API(StreamCaptureStatusNone);
  unsigned long long id = 0;
  check_cuda(FLAGOS_GRAPH_API(StreamGetCaptureInfo)(raw, &status, &id),
             "Failed to query the CUDA stream capture");
  TORCH_CHECK(status != FLAGOS_GRAPH_API(StreamCaptureStatusInvalidated),
              "The CUDA Graph capture was invalidated");
  return status == FLAGOS_GRAPH_API(StreamCaptureStatusActive)
      ? std::optional<uint64_t>(id)
      : std::nullopt;
}

Error_t cuda_graph_device_malloc(void** ptr, size_t size) {
  // The allocation itself is a host call. Its address belongs to the private
  // graph pool until every launch of the executable has completed.
  FLAGOS_GRAPH_API(StreamCaptureMode) previous = FLAGOS_GRAPH_API(StreamCaptureModeRelaxed);
  check_cuda(FLAGOS_GRAPH_API(ThreadExchangeStreamCaptureMode)(&previous),
             "Failed to enable allocation in CUDA Graph capture");
  const auto allocation = FLAGOS_GRAPH_API(Malloc)(ptr, size);
  check_cuda(FLAGOS_GRAPH_API(ThreadExchangeStreamCaptureMode)(&previous),
             "Failed to restore CUDA stream capture mode");
  return allocation == FLAGOS_GRAPH_API(Success) ? Success : ErrorMemoryAllocation;
}

bool cuda_graph_capture_active() noexcept {
  return capturing_graph;
}

bool is_current_cuda_stream_capturing() {
  int device = -1;
  TORCH_CHECK(::GetDevice(&device) == Success, "Failed to query the FlagOS device");
  const auto stream = current_cuda_stream(device);
  if (stream == FLAGOS_GRAPH_API(StreamLegacy)) {
    return false;
  }
  FLAGOS_GRAPH_API(StreamCaptureStatus) status = FLAGOS_GRAPH_API(StreamCaptureStatusNone);
  check_cuda(FLAGOS_GRAPH_API(StreamIsCapturing)(stream, &status),
             "Failed to query the CUDA stream capture");
  return status != FLAGOS_GRAPH_API(StreamCaptureStatusNone);
}

void check_cuda_graph_rng() {
  TORCH_CHECK(!capturing_graph, "CUDA Graph capture does not manage generator state");
}

struct NativeCudaGraph::State {
  int device{-1};
  FLAGOS_GRAPH_API(Stream_t) capture_stream{nullptr};
#if defined(FLAGOS_ACCEL_PPU) || defined(USE_MUSA)
  FLAGOS_GRAPH_API(Stream_t) last_replay_stream{nullptr};
#endif
  FLAGOS_GRAPH_API(GraphExec_t) executable{nullptr};
  FLAGOS_GRAPH_API(Event_t) completion{nullptr};
  std::optional<uint64_t> pool;
  bool capturing{false};
  bool launched{false};
  bool untracked_launch{false};

  ~State() noexcept {
    if (device < 0) {
      return;
    }
    try {
      const c10::DeviceGuard guard(flagos_device(device));
      if (capturing) {
        FLAGOS_GRAPH_API(Graph_t) discarded = nullptr;
        const auto status = stop_capture(&discarded);
        if (discarded != nullptr) {
          FLAGOS_GRAPH_API(GraphDestroy)(discarded);
        }
        if (capturing) {
          check_cuda(status, "Failed to cancel CUDA Graph capture");
        }
      }
      release();
    } catch (...) {
      // A failed device synchronization must not put captured addresses back
      // in the allocator where another graph could use them.
    }
  }

  FLAGOS_GRAPH_API(Error_t) stop_capture(FLAGOS_GRAPH_API(Graph_t)* graph) {
    const auto status = FLAGOS_GRAPH_API(StreamEndCapture)(capture_stream, graph);
    if (status != FLAGOS_GRAPH_API(Success)) {
      FLAGOS_GRAPH_API(StreamCaptureStatus) capture_status =
          FLAGOS_GRAPH_API(StreamCaptureStatusInvalidated);
      const auto query = FLAGOS_GRAPH_API(StreamIsCapturing)(capture_stream, &capture_status);
      if (query != FLAGOS_GRAPH_API(Success) ||
          capture_status != FLAGOS_GRAPH_API(StreamCaptureStatusNone)) {
        return status;
      }
    }
    capturing = false;
    capturing_graph = false;
    if (pool) {
      GetCachingAllocator()->end_graph_pool(device, *pool);
    }
    return status;
  }

  void release() {
    TORCH_CHECK(!untracked_launch, "CUDA Graph launch completion is unknown");
    if (launched) {
      check_cuda(FLAGOS_GRAPH_API(EventSynchronize)(completion), "Failed to wait for CUDA Graph replay");
      launched = false;
    }
    if (executable != nullptr) {
      check_cuda(FLAGOS_GRAPH_API(GraphExecDestroy)(executable), "Failed to destroy CUDA Graph executable");
      executable = nullptr;
    }
    if (completion != nullptr) {
      check_cuda(FLAGOS_GRAPH_API(EventDestroy)(completion), "Failed to destroy CUDA Graph event");
      completion = nullptr;
    }
    if (pool) {
      GetCachingAllocator()->release_graph_pool(device, *pool);
      pool.reset();
    }
  }
};

NativeCudaGraph::NativeCudaGraph() : state_(std::make_unique<State>()) {
  auto& state = *state_;
  TORCH_CHECK(!capturing_graph, "Nested Torch-FL CUDA Graph capture is unsupported");
  TORCH_CHECK(CachingDeviceAllocator::is_enabled(),
              "CUDA Graph capture requires the Torch-FL caching allocator");
  TORCH_CHECK(::GetDevice(&state.device) == Success, "Failed to query the FlagOS device");
  state.capture_stream = current_cuda_stream(state.device);
  TORCH_CHECK(state.capture_stream !=
                  reinterpret_cast<FLAGOS_GRAPH_API(Stream_t)>(::GetDefaultStreamForDevice(state.device)),
              "CUDA Graph capture requires a non-default FlagOS stream");
  check_cuda(FLAGOS_GRAPH_API(StreamBeginCapture)(
                 state.capture_stream, FLAGOS_GRAPH_API(StreamCaptureModeThreadLocal)),
             "Failed to begin CUDA Graph capture");
  state.capturing = true;
  capturing_graph = true;

  const auto capture_id = cuda_stream_capture_id(reinterpret_cast<Stream_t>(state.capture_stream));
  TORCH_INTERNAL_ASSERT(capture_id);
  GetCachingAllocator()->begin_graph_pool(state.device, *capture_id);
  state.pool = capture_id;
}

NativeCudaGraph::~NativeCudaGraph() = default;

void NativeCudaGraph::end_capture() {
  auto& state = *state_;
  const c10::DeviceGuard guard(flagos_device(state.device));
  FLAGOS_GRAPH_API(Graph_t) graph = nullptr;
  const auto status = state.stop_capture(&graph);
  const std::unique_ptr<std::remove_pointer_t<FLAGOS_GRAPH_API(Graph_t)>,
                        decltype(&FLAGOS_GRAPH_API(GraphDestroy))>
      owned_graph(graph, &FLAGOS_GRAPH_API(GraphDestroy));
  check_cuda(status, "Failed to end CUDA Graph capture");
  check_cuda(FLAGOS_GRAPH_API(GraphInstantiateWithFlags)(&state.executable, graph, 0),
             "Failed to instantiate CUDA Graph");
  check_cuda(FLAGOS_GRAPH_API(EventCreateWithFlags)(
                 &state.completion, FLAGOS_GRAPH_API(EventDisableTiming)),
             "Failed to create CUDA Graph completion event");
}

void NativeCudaGraph::replay() {
  auto& state = *state_;
  TORCH_CHECK(state.executable != nullptr && !state.untracked_launch,
              "CUDA Graph has no replayable executable");
  TORCH_CHECK(!capturing_graph, "CUDA Graph replay is unavailable during capture");
  const c10::DeviceGuard guard(flagos_device(state.device));
  const auto stream = current_cuda_stream(state.device);
  TORCH_CHECK(!cuda_stream_capture_id(reinterpret_cast<Stream_t>(stream)),
              "CUDA Graph replay requires a stream outside capture");
#if defined(FLAGOS_ACCEL_PPU) || defined(USE_MUSA)
  // Keep one ordered replay chain when the caller changes SDK streams.
  if (state.launched && stream != state.last_replay_stream) {
    check_cuda(FLAGOS_GRAPH_API(StreamWaitEvent)(stream, state.completion, 0),
               "Failed to order CUDA Graph replays across streams");
  }
#endif
  check_cuda(FLAGOS_GRAPH_API(GraphLaunch)(state.executable, stream), "Failed to launch CUDA Graph");
  // A wait for the latest recording also covers earlier replays.
  const auto recorded = FLAGOS_GRAPH_API(EventRecord)(state.completion, stream);
  if (recorded != FLAGOS_GRAPH_API(Success)) {
    state.untracked_launch = FLAGOS_GRAPH_API(StreamSynchronize)(stream) != FLAGOS_GRAPH_API(Success);
    check_cuda(recorded, "Failed to record CUDA Graph replay completion");
  }
  state.launched = true;
#if defined(FLAGOS_ACCEL_PPU) || defined(USE_MUSA)
  state.last_replay_stream = stream;
#endif
}

void NativeCudaGraph::reset() {
  auto& state = *state_;
  TORCH_CHECK(!capturing_graph, "CUDA Graph reset is unavailable during capture");
  const c10::DeviceGuard guard(flagos_device(state.device));
  state.release();
}

}  // namespace c10::flagos

TORCH_LIBRARY_FRAGMENT(flagos_source_native, m) {
  m.def("_has_active_cuda_graph_pool(int device, int stream) -> bool",
        [](int64_t device, int64_t raw_stream) {
          auto stream = reinterpret_cast<Stream_t>(static_cast<uintptr_t>(raw_stream));
          return c10::flagos::GetCachingAllocator()->has_active_graph_pool(
              static_cast<int>(device), stream);
        });
}
