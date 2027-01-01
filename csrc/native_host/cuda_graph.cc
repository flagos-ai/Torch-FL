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
#if defined(USE_MUSA)
#include <musa_runtime_api.h>
#define GRAPH_RUNTIME(name) musa##name
#elif defined(FLAGOS_ACCEL_METAX)
#include <mcr/mc_runtime.h>
#define GRAPH_RUNTIME(name) mc##name
#else
#include <cuda_runtime_api.h>
#define GRAPH_RUNTIME(name) cuda##name
#endif
#include <type_traits>

#include <runtime/allocator/caching_device_allocator.h>

namespace c10::flagos {
namespace {

thread_local bool capturing_graph = false;

void check_cuda(GRAPH_RUNTIME(Error_t) status, const char* action) {
  TORCH_CHECK(status == GRAPH_RUNTIME(Success), action, ": ", GRAPH_RUNTIME(GetErrorString)(status));
}

GRAPH_RUNTIME(Stream_t) current_cuda_stream(int device) {
  auto stream = ::GetCurrentStreamForDevice(device);
  TORCH_CHECK(stream != nullptr, "CUDA Graph could not resolve the FlagOS stream");
  return reinterpret_cast<GRAPH_RUNTIME(Stream_t)>(stream);
}

c10::Device flagos_device(int index) {
  return {c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(index)};
}

}  // namespace

std::optional<uint64_t> cuda_stream_capture_id(Stream_t stream) {
  auto raw = reinterpret_cast<GRAPH_RUNTIME(Stream_t)>(stream);
  if (raw == nullptr) {
    return std::nullopt;
  }
#if !defined(FLAGOS_ACCEL_METAX)
  if (raw == GRAPH_RUNTIME(StreamLegacy)) {
    return std::nullopt;
  }
#endif
  GRAPH_RUNTIME(StreamCaptureStatus) status = GRAPH_RUNTIME(StreamCaptureStatusNone);
  unsigned long long id = 0;
#if defined(FLAGOS_ACCEL_METAX)
  const auto query = mcStreamGetCaptureInfo(raw, &status, &id, nullptr, nullptr, nullptr);
#else
  const auto query = GRAPH_RUNTIME(StreamGetCaptureInfo)(raw, &status, &id);
#endif
  check_cuda(query, "Failed to query the CUDA stream capture");
  TORCH_CHECK(status != GRAPH_RUNTIME(StreamCaptureStatusInvalidated),
              "The CUDA Graph capture was invalidated");
  return status == GRAPH_RUNTIME(StreamCaptureStatusActive)
      ? std::optional<uint64_t>(id)
      : std::nullopt;
}

Error_t cuda_graph_device_malloc(void** ptr, size_t size) {
  // The allocation itself is a host call. Its address belongs to the private
  // graph pool until every launch of the executable has completed.
  GRAPH_RUNTIME(StreamCaptureMode) previous = GRAPH_RUNTIME(StreamCaptureModeRelaxed);
  check_cuda(GRAPH_RUNTIME(ThreadExchangeStreamCaptureMode)(&previous),
             "Failed to enable allocation in CUDA Graph capture");
  const auto allocation = GRAPH_RUNTIME(Malloc)(ptr, size);
  check_cuda(GRAPH_RUNTIME(ThreadExchangeStreamCaptureMode)(&previous),
             "Failed to restore CUDA stream capture mode");
  return allocation == GRAPH_RUNTIME(Success) ? Success : ErrorMemoryAllocation;
}

bool cuda_graph_capture_active() noexcept {
  return capturing_graph;
}

bool is_current_cuda_stream_capturing() {
  int device = -1;
  TORCH_CHECK(::GetDevice(&device) == Success, "Failed to query the FlagOS device");
  const auto stream = current_cuda_stream(device);
  if (stream == reinterpret_cast<GRAPH_RUNTIME(Stream_t)>(::GetDefaultStreamForDevice(device))) {
    return false;
  }
  GRAPH_RUNTIME(StreamCaptureStatus) status = GRAPH_RUNTIME(StreamCaptureStatusNone);
  check_cuda(GRAPH_RUNTIME(StreamIsCapturing)(stream, &status),
             "Failed to query the CUDA stream capture");
  return status != GRAPH_RUNTIME(StreamCaptureStatusNone);
}

void check_cuda_graph_rng() {
  TORCH_CHECK(!capturing_graph, "CUDA Graph capture does not manage generator state");
}

struct NativeCudaGraph::State {
  int device{-1};
  GRAPH_RUNTIME(Stream_t) capture_stream{nullptr};
#if defined(FLAGOS_ACCEL_PPU) || defined(FLAGOS_ACCEL_ILUVATAR) || defined(USE_MUSA) || defined(USE_DCU) || defined(FLAGOS_ACCEL_METAX)
  GRAPH_RUNTIME(Stream_t) last_replay_stream{nullptr};
#endif
  GRAPH_RUNTIME(GraphExec_t) executable{nullptr};
  GRAPH_RUNTIME(Event_t) completion{nullptr};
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
        GRAPH_RUNTIME(Graph_t) discarded = nullptr;
        const auto status = stop_capture(&discarded);
        if (discarded != nullptr) {
          GRAPH_RUNTIME(GraphDestroy)(discarded);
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

  GRAPH_RUNTIME(Error_t) stop_capture(GRAPH_RUNTIME(Graph_t)* graph) {
    const auto status = GRAPH_RUNTIME(StreamEndCapture)(capture_stream, graph);
    if (status != GRAPH_RUNTIME(Success)) {
      GRAPH_RUNTIME(StreamCaptureStatus) capture_status = GRAPH_RUNTIME(StreamCaptureStatusInvalidated);
      if (GRAPH_RUNTIME(StreamIsCapturing)(capture_stream, &capture_status) != GRAPH_RUNTIME(Success) ||
          capture_status != GRAPH_RUNTIME(StreamCaptureStatusNone)) {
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
      check_cuda(GRAPH_RUNTIME(EventSynchronize)(completion), "Failed to wait for CUDA Graph replay");
      launched = false;
    }
    if (executable != nullptr) {
      check_cuda(GRAPH_RUNTIME(GraphExecDestroy)(executable), "Failed to destroy CUDA Graph executable");
      executable = nullptr;
    }
    if (completion != nullptr) {
      check_cuda(GRAPH_RUNTIME(EventDestroy)(completion), "Failed to destroy CUDA Graph event");
      completion = nullptr;
    }
    if (pool) {
      GetCachingAllocator()->release_graph_pool(device, *pool);
      pool.reset();
    }
  }
};

NativeCudaGraph::NativeCudaGraph() : NativeCudaGraph(false) {}

NativeCudaGraph::NativeCudaGraph(bool global) : state_(std::make_unique<State>()) {
  auto& state = *state_;
  TORCH_CHECK(!capturing_graph, "Nested Torch-FL CUDA Graph capture is unsupported");
  TORCH_CHECK(CachingDeviceAllocator::is_enabled(),
              "CUDA Graph capture requires the Torch-FL caching allocator");
  TORCH_CHECK(::GetDevice(&state.device) == Success, "Failed to query the FlagOS device");
  state.capture_stream = current_cuda_stream(state.device);
  TORCH_CHECK(state.capture_stream !=
                  reinterpret_cast<GRAPH_RUNTIME(Stream_t)>(::GetDefaultStreamForDevice(state.device)),
              "CUDA Graph capture requires a non-default FlagOS stream");
  const auto mode = global ? GRAPH_RUNTIME(StreamCaptureModeGlobal)
                           : GRAPH_RUNTIME(StreamCaptureModeThreadLocal);
  check_cuda(GRAPH_RUNTIME(StreamBeginCapture)(state.capture_stream, mode),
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
  GRAPH_RUNTIME(Graph_t) graph = nullptr;
  const auto status = state.stop_capture(&graph);
  const std::unique_ptr<std::remove_pointer_t<GRAPH_RUNTIME(Graph_t)>, decltype(&GRAPH_RUNTIME(GraphDestroy))>
      owned_graph(graph, &GRAPH_RUNTIME(GraphDestroy));
  check_cuda(status, "Failed to end CUDA Graph capture");
  check_cuda(GRAPH_RUNTIME(GraphInstantiateWithFlags)(&state.executable, graph, 0),
             "Failed to instantiate CUDA Graph");
  check_cuda(GRAPH_RUNTIME(EventCreateWithFlags)(&state.completion, GRAPH_RUNTIME(EventDisableTiming)),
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
#if defined(FLAGOS_ACCEL_PPU) || defined(FLAGOS_ACCEL_ILUVATAR) || defined(USE_MUSA) || defined(USE_DCU) || defined(FLAGOS_ACCEL_METAX)
  // Keep one ordered replay chain when the caller changes SDK streams.
  if (state.launched && stream != state.last_replay_stream) {
    check_cuda(GRAPH_RUNTIME(StreamWaitEvent)(stream, state.completion, 0),
               "Failed to order CUDA Graph replays across streams");
  }
#endif
  check_cuda(GRAPH_RUNTIME(GraphLaunch)(state.executable, stream), "Failed to launch CUDA Graph");
  // A wait for the latest recording also covers earlier replays.
  const auto recorded = GRAPH_RUNTIME(EventRecord)(state.completion, stream);
  if (recorded != GRAPH_RUNTIME(Success)) {
    state.untracked_launch = GRAPH_RUNTIME(StreamSynchronize)(stream) != GRAPH_RUNTIME(Success);
    check_cuda(recorded, "Failed to record CUDA Graph replay completion");
  }
  state.launched = true;
#if defined(FLAGOS_ACCEL_PPU) || defined(FLAGOS_ACCEL_ILUVATAR) || defined(USE_MUSA) || defined(USE_DCU) || defined(FLAGOS_ACCEL_METAX)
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
