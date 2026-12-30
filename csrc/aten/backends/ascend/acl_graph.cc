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

#include "acl_graph.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <runtime/accelerator/ascend/acl_stream.h>
#include <runtime/allocator/acl_graph_allocations.h>
#include <runtime/allocator/caching_device_allocator.h>

namespace c10::flagos {
namespace {

namespace ascend = at::native::flagos::ascend;

void check_acl(aclError status, const char* operation) {
  if (status != ACL_SUCCESS) {
    const char* error = aclGetRecentErrMsg();
    TORCH_CHECK(false, operation, " failed (", status, "): ", error ? error : "");
  }
}

c10::Device flagos_device(int index) {
  return {c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(index)};
}

} // namespace

void check_ascend_graph_rng() {
  TORCH_CHECK(!AscendGraphAllocations::capturing(),
              "ACLGraph does not manage generator state");
}

struct NativeAscendGraph::State {
  int device{-1};
  aclrtStream stream{nullptr};
  aclmdlRI model{nullptr};
  aclrtEvent completion{nullptr};
  std::unique_ptr<AscendGraphAllocations> allocations;
  bool capturing{false};
  bool launched{false};
  bool completion_recorded{false};

  ~State() {
    if (device < 0) return;
    try {
      const c10::DeviceGuard guard(flagos_device(device));
      if (capturing) stop_capture();
      release();
    } catch (...) {
      // If the runtime cannot confirm completion, the graph's captured
      // addresses must stay unavailable for reuse.
      if (allocations) {
        allocations->end_capture();
      }
    }
  }

  void stop_capture() {
    const auto status = aclmdlRICaptureEnd(stream, &model);
    if (status == ACL_SUCCESS) {
      capturing = false;
    } else {
      aclmdlRICaptureStatus mode;
      aclmdlRI graph = nullptr;
      if (aclmdlRICaptureGetInfo(stream, &mode, &graph) == ACL_SUCCESS &&
          mode == ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
        capturing = false;
      }
    }
    if (!capturing && allocations) allocations->end_capture();
    check_acl(status, "aclmdlRICaptureEnd");
  }

  void release() {
    TORCH_CHECK(!capturing, "Cannot release an active ACLGraph capture");
    if (launched) {
      if (completion_recorded) {
        check_acl(aclrtSynchronizeEvent(completion), "aclrtSynchronizeEvent");
      } else {
        check_acl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
      }
      launched = false;
    }
    if (model != nullptr) {
      check_acl(aclmdlRIDestroy(model), "aclmdlRIDestroy");
      model = nullptr;
    }
    if (completion != nullptr) {
      check_acl(aclrtDestroyEvent(completion), "aclrtDestroyEvent");
      completion = nullptr;
    }
    if (allocations) {
      allocations->end_capture();
      allocations->release();
      allocations.reset();
    }
  }
};

NativeAscendGraph::NativeAscendGraph() : state_(std::make_unique<State>()) {
  TORCH_CHECK(!AscendGraphAllocations::capturing(), "Nested ACLGraph capture is unsupported");
  TORCH_CHECK(CachingDeviceAllocator::is_enabled(),
              "ACLGraph capture requires the Torch-FL caching allocator");
  auto& state = *state_;
  TORCH_CHECK(::GetDevice(&state.device) == Success, "Cannot resolve the current FlagOS device");
  ascend::FlushAscendEager();
  state.stream = ascend::GetCurrentAclStreamForDevice(state.device);
  TORCH_CHECK(state.stream != nullptr &&
                  state.stream != ascend::GetDefaultAclStreamForDevice(state.device),
              "ACLGraph capture requires a non-default FlagOS stream");
  check_acl(aclrtCreateEvent(&state.completion), "aclrtCreateEvent");
  state.allocations =
      std::make_unique<AscendGraphAllocations>(state.device, reinterpret_cast<Stream_t>(state.stream));
  check_acl(aclmdlRICaptureBegin(state.stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL),
            "aclmdlRICaptureBegin");
  state.capturing = true;
}

NativeAscendGraph::~NativeAscendGraph() = default;

void NativeAscendGraph::end_capture() {
  auto& state = *state_;
  const c10::DeviceGuard guard(flagos_device(state.device));
  state.stop_capture();
  TORCH_CHECK(state.model != nullptr, "ACLGraph capture produced no model");
}

void NativeAscendGraph::replay() {
  auto& state = *state_;
  TORCH_CHECK(state.model != nullptr && !state.capturing &&
                  (!state.launched || state.completion_recorded),
              "ACLGraph has no replayable model");
  TORCH_CHECK(!AscendGraphAllocations::capturing(), "ACLGraph replay during capture is unsupported");
  const c10::DeviceGuard guard(flagos_device(state.device));
  TORCH_CHECK(ascend::GetCurrentAclStreamForDevice(state.device) == state.stream,
              "ACLGraph replay must use the capture stream");
  check_acl(aclmdlRIExecuteAsync(state.model, state.stream), "aclmdlRIExecuteAsync");
  state.launched = true;
  const auto result = aclrtRecordEvent(state.completion, state.stream);
  state.completion_recorded = result == ACL_SUCCESS;
  check_acl(result, "aclrtRecordEvent");
}

void NativeAscendGraph::reset() {
  auto& state = *state_;
  TORCH_CHECK(!AscendGraphAllocations::capturing(), "ACLGraph reset during capture is unsupported");
  const c10::DeviceGuard guard(flagos_device(state.device));
  state.release();
}

} // namespace c10::flagos
