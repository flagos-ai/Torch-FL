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
#if defined(USE_TSINGMICRO)
#include "backends/tsingmicro/tx_graph_runtime.h"
#else
#include <cuda_runtime_api.h>
#endif
#include <type_traits>

#include <runtime/allocator/caching_device_allocator.h>

namespace c10::flagos {
namespace {

thread_local bool capturing_graph = false;

void check_cuda(cudaError_t status, const char* action) {
  TORCH_CHECK(status == cudaSuccess, action, ": ", cudaGetErrorString(status));
}

cudaStream_t current_cuda_stream(int device) {
  auto stream = ::GetCurrentStreamForDevice(device);
  TORCH_CHECK(stream != nullptr, "CUDA Graph could not resolve the FlagOS stream");
  return reinterpret_cast<cudaStream_t>(stream);
}

c10::Device flagos_device(int index) {
  return {c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(index)};
}

}  // namespace

std::optional<uint64_t> cuda_stream_capture_id(Stream_t stream) {
  auto raw = reinterpret_cast<cudaStream_t>(stream);
  if (raw == nullptr || raw == cudaStreamLegacy) {
    return std::nullopt;
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long id = 0;
  check_cuda(cudaStreamGetCaptureInfo(raw, &status, &id),
             "Failed to query the CUDA stream capture");
  TORCH_CHECK(status != cudaStreamCaptureStatusInvalidated,
              "The CUDA Graph capture was invalidated");
  return status == cudaStreamCaptureStatusActive
      ? std::optional<uint64_t>(id)
      : std::nullopt;
}

Error_t cuda_graph_device_malloc(void** ptr, size_t size) {
#if defined(USE_TSINGMICRO)
  // Kuiper declares relaxed capture unsupported. Never fall back to an
  // ordinary block whose address could be recycled before replay.
  TORCH_CHECK(false, "TsingMicro graph capture requires preallocated device buffers");
#else
  // The allocation itself is a host call. Its address belongs to the private
  // graph pool until every launch of the executable has completed.
  cudaStreamCaptureMode previous = cudaStreamCaptureModeRelaxed;
  check_cuda(cudaThreadExchangeStreamCaptureMode(&previous),
             "Failed to enable allocation in CUDA Graph capture");
  const auto allocation = cudaMalloc(ptr, size);
  check_cuda(cudaThreadExchangeStreamCaptureMode(&previous),
             "Failed to restore CUDA stream capture mode");
  return allocation == cudaSuccess ? Success : ErrorMemoryAllocation;
#endif
}

bool cuda_graph_capture_active() noexcept {
  return capturing_graph;
}

bool is_current_cuda_stream_capturing() {
  int device = -1;
  TORCH_CHECK(::GetDevice(&device) == Success, "Failed to query the FlagOS device");
  const auto stream = current_cuda_stream(device);
  if (stream == cudaStreamLegacy) {
    return false;
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  check_cuda(cudaStreamIsCapturing(stream, &status),
             "Failed to query the CUDA stream capture");
  return status != cudaStreamCaptureStatusNone;
}

void check_cuda_graph_rng() {
  TORCH_CHECK(!capturing_graph, "CUDA Graph capture does not manage generator state");
}

struct NativeCudaGraph::State {
  int device{-1};
  cudaStream_t capture_stream{nullptr};
#if defined(FLAGOS_ACCEL_PPU) || defined(USE_TSINGMICRO)
  cudaStream_t last_replay_stream{nullptr};
#endif
  cudaGraphExec_t executable{nullptr};
  cudaEvent_t completion{nullptr};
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
        cudaGraph_t discarded = nullptr;
        const auto status = stop_capture(&discarded);
        if (discarded != nullptr) {
          cudaGraphDestroy(discarded);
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

  cudaError_t stop_capture(cudaGraph_t* graph) {
    const auto status = cudaStreamEndCapture(capture_stream, graph);
    if (status != cudaSuccess) {
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusInvalidated;
      if (cudaStreamIsCapturing(capture_stream, &capture_status) != cudaSuccess ||
          capture_status != cudaStreamCaptureStatusNone) {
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
      check_cuda(cudaEventSynchronize(completion), "Failed to wait for CUDA Graph replay");
      launched = false;
    }
    if (executable != nullptr) {
      check_cuda(cudaGraphExecDestroy(executable), "Failed to destroy CUDA Graph executable");
      executable = nullptr;
    }
    if (completion != nullptr) {
      check_cuda(cudaEventDestroy(completion), "Failed to destroy CUDA Graph event");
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
                  reinterpret_cast<cudaStream_t>(::GetDefaultStreamForDevice(state.device)),
              "CUDA Graph capture requires a non-default FlagOS stream");
  check_cuda(cudaStreamBeginCapture(state.capture_stream, cudaStreamCaptureModeThreadLocal),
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
  cudaGraph_t graph = nullptr;
  const auto status = state.stop_capture(&graph);
  const std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)>
      owned_graph(graph, &cudaGraphDestroy);
  check_cuda(status, "Failed to end CUDA Graph capture");
#if defined(USE_TSINGMICRO)
  check_cuda(txGraphInstantiate(&state.executable, graph),
             "Failed to instantiate TsingMicro graph");
  check_cuda(txEventCreate(&state.completion),
             "Failed to create TsingMicro graph completion event");
#else
  check_cuda(cudaGraphInstantiateWithFlags(&state.executable, graph, 0),
             "Failed to instantiate CUDA Graph");
  check_cuda(cudaEventCreateWithFlags(&state.completion, cudaEventDisableTiming),
             "Failed to create CUDA Graph completion event");
#endif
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
#if defined(FLAGOS_ACCEL_PPU) || defined(USE_TSINGMICRO)
  // Keep one ordered replay chain when the caller changes SDK streams.
  if (state.launched && stream != state.last_replay_stream) {
#if defined(USE_TSINGMICRO)
    check_cuda(txStreamWaitEvent(stream, state.completion),
#else
    check_cuda(cudaStreamWaitEvent(stream, state.completion, 0),
#endif
               "Failed to order CUDA Graph replays across streams");
  }
#endif
  check_cuda(cudaGraphLaunch(state.executable, stream), "Failed to launch CUDA Graph");
  // A wait for the latest recording also covers earlier replays.
  const auto recorded = cudaEventRecord(state.completion, stream);
  if (recorded != cudaSuccess) {
    state.untracked_launch = cudaStreamSynchronize(stream) != cudaSuccess;
    check_cuda(recorded, "Failed to record CUDA Graph replay completion");
  }
  state.launched = true;
#if defined(FLAGOS_ACCEL_PPU) || defined(USE_TSINGMICRO)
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
