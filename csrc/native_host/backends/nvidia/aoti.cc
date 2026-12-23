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

// AOTInductor external runner for the "flagos" device.
//
// torch 2.10 lets an out-of-tree backend register a model runner factory
// (torch::inductor::RegisterAOTIModelRunner); the package loader then asks the
// registry for the backend named in the model's metadata. The factory here
// hands the base runner the CUDA device string the compiled model expects --
// the model container takes the device string verbatim and the model .so was
// produced by a CUDA-enabled AOTInductor -- while every device and stream
// decision stays on the FlagOS runtime, so nothing here needs libtorch_cuda.so
// or a CUDA-enabled torch.
//
// A model reaches that same runtime through the flagos_aoti_* entry points
// below. They mirror the CUDA half of torch's aoti_torch C ABI (int32_t error
// code: 0 on success, 1 when the call throws, handles passed as void*) but
// resolve devices and streams against PrivateUse1, which is what the FlagOS
// guard implementation in runtime/guard.h serves; the raw FlagOS stream handle
// rides in c10::Stream::id() exactly as that implementation encodes it.

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS) && \
    !defined(FLAGOS_TORCH_LINKS_LIBTORCH_CUDA)

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/core/Device.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <flagos.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(FLAGOS_HAVE_NVIDIA_CUTLASS)
#include "native_host/backends/nvidia/cutlass_attention.h"
#endif

namespace {

// The registry hands the factory the backend's own device string ("flagos" or
// "flagos:<index>"). The model container wants the device the model was
// compiled for, so only the index part survives the rename.
std::string CudaDeviceString(const std::string& device) {
  const auto colon = device.find(':');
  return colon == std::string::npos ? std::string("cuda")
                                    : "cuda" + device.substr(colon);
}

int32_t ParseDeviceIndex(const std::string& device) {
  const auto colon = device.find(':');
  return colon == std::string::npos
      ? -1
      : static_cast<int32_t>(std::stoi(device.substr(colon + 1)));
}

// A negative index means "the device that is current right now", which is what
// c10 hands a guard that was built without one; the FlagOS guard interface
// takes a concrete index.
int32_t ResolveDeviceIndex(int32_t device_index) {
  if (device_index >= 0) {
    return device_index;
  }
  int current = -1;
  if (::GetDevice(&current) != Success) {
    throw std::runtime_error("flagos AOTI: failed to query the current device");
  }
  return current;
}

c10::Device FlagosDevice(int32_t device_index) {
  return c10::Device(
      c10::DeviceType::PrivateUse1,
      static_cast<c10::DeviceIndex>(ResolveDeviceIndex(device_index)));
}

}  // namespace

namespace torch::inductor {

struct Runner final : AOTIModelContainerRunner {
  Runner(
      const std::string& path,
      size_t n,
      const std::string& device,
      const std::string& dir,
      bool single)
      : AOTIModelContainerRunner(path, n, CudaDeviceString(device), dir, single),
        device_index_(ParseDeviceIndex(device)) {}

  std::vector<at::Tensor> run_impl(
      std::vector<AtenTensorHandle>& input_handles,
      void* stream_handle) override {
    if (stream_handle == nullptr) {
      // The model runs on the FlagOS current stream of its own device; without
      // this the container would receive the "no stream" handle.
      stream_handle = reinterpret_cast<void*>(::GetCurrentStreamForDevice(
          ResolveDeviceIndex(device_index_)));
    }
    return AOTIModelContainerRunner::run_impl(input_handles, stream_handle);
  }

 private:
  int32_t device_index_;
};

static RegisterAOTIModelRunner reg(
    "flagos",
    [](const std::string& p,
       size_t n,
       const std::string& d,
       const std::string& dir,
       bool s) -> std::unique_ptr<AOTIModelContainerRunner> {
      return std::make_unique<Runner>(p, n, d, dir, s);
    });

}  // namespace torch::inductor

extern "C" {

FLAGOS_EXPORT int32_t flagos_aoti_create_cuda_guard(
    int32_t device_index,
    void** ret_guard) {
  try {
    if (ret_guard == nullptr) {
      return AOTI_TORCH_FAILURE;
    }
    *ret_guard = new c10::DeviceGuard(FlagosDevice(device_index));
    return AOTI_TORCH_SUCCESS;
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

FLAGOS_EXPORT int32_t flagos_aoti_delete_cuda_guard(void* guard) {
  try {
    delete static_cast<c10::DeviceGuard*>(guard);
    return AOTI_TORCH_SUCCESS;
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

FLAGOS_EXPORT int32_t flagos_aoti_cuda_guard_set_index(
    void* guard,
    int32_t device_index) {
  try {
    if (guard == nullptr) {
      return AOTI_TORCH_FAILURE;
    }
    static_cast<c10::DeviceGuard*>(guard)->set_index(
        static_cast<c10::DeviceIndex>(ResolveDeviceIndex(device_index)));
    return AOTI_TORCH_SUCCESS;
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

FLAGOS_EXPORT int32_t flagos_aoti_create_cuda_stream_guard(
    void* stream,
    int32_t device_index,
    void** ret_guard) {
  try {
    if (ret_guard == nullptr) {
      return AOTI_TORCH_FAILURE;
    }
    const c10::Stream target(
        c10::Stream::UNSAFE,
        FlagosDevice(device_index),
        static_cast<c10::StreamId>(reinterpret_cast<uintptr_t>(stream)));
    *ret_guard = new c10::StreamGuard(target);
    return AOTI_TORCH_SUCCESS;
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

FLAGOS_EXPORT int32_t flagos_aoti_delete_cuda_stream_guard(void* guard) {
  try {
    delete static_cast<c10::StreamGuard*>(guard);
    return AOTI_TORCH_SUCCESS;
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

FLAGOS_EXPORT int32_t flagos_aoti_get_current_cuda_stream(
    int32_t device_index,
    void** ret_stream) {
  try {
    if (ret_stream == nullptr) {
      return AOTI_TORCH_FAILURE;
    }
    *ret_stream = reinterpret_cast<void*>(
        ::GetCurrentStreamForDevice(ResolveDeviceIndex(device_index)));
    return AOTI_TORCH_SUCCESS;
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

// AOTI entry point for aten::_scaled_dot_product_efficient_attention on the
// "flagos" device. AOTInductor emits the CUDA efficient-attention call with the
// model's device name, so the generated model asks for the flagos symbol; the
// CUTLASS kernel is the native CUDA efficient-attention implementation here.
// Only the no-bias, no-dropout, no-logsumexp, non-causal form is served: the
// generated model was compiled for that form, and anything else is reported as
// a failure rather than decomposed to CPU or specialized away.
FLAGOS_EXPORT int32_t aoti_torch_flagos__scaled_dot_product_efficient_attention(
    AtenTensorHandle query,
    AtenTensorHandle key,
    AtenTensorHandle value,
    AtenTensorHandle* bias,
    int32_t compute_log_sumexp,
    double dropout_p,
    int32_t is_causal,
    double* scale,
    AtenTensorHandle* out,
    AtenTensorHandle* lse,
    AtenTensorHandle* seed,
    AtenTensorHandle* offset) {
  try {
    if (query == nullptr || key == nullptr || value == nullptr ||
        out == nullptr || lse == nullptr || seed == nullptr ||
        offset == nullptr) {
      return AOTI_TORCH_FAILURE;
    }
    if (bias != nullptr) {
      return AOTI_TORCH_FAILURE;
    }
    if (compute_log_sumexp != 0 || dropout_p != 0.0 || is_causal != 0) {
      return AOTI_TORCH_FAILURE;
    }
#if defined(FLAGOS_HAVE_NVIDIA_CUTLASS)
    const at::Tensor& query_tensor =
        *reinterpret_cast<const at::Tensor*>(query);
    const at::Tensor& key_tensor = *reinterpret_cast<const at::Tensor*>(key);
    const at::Tensor& value_tensor =
        *reinterpret_cast<const at::Tensor*>(value);
    const std::optional<double> resolved_scale =
        scale == nullptr ? std::nullopt : std::optional<double>(*scale);
    at::Tensor result = ::flagos::nvidia::TryCutlassAttention(
        query_tensor, key_tensor, value_tensor, resolved_scale);
    if (!result.defined()) {
      return AOTI_TORCH_FAILURE;
    }
    // torch 2.10 meta returns empty placeholder tensors for the unused lse,
    // seed and offset outputs of this form.
    auto out_tensor = std::make_unique<at::Tensor>(std::move(result));
    auto lse_tensor = std::make_unique<at::Tensor>(
        at::empty({query_tensor.size(0), query_tensor.size(1), 0}, query_tensor.options().dtype(at::kFloat)));
    auto seed_tensor = std::make_unique<at::Tensor>(
        at::empty({}, query_tensor.options().dtype(at::kLong)));
    auto offset_tensor = std::make_unique<at::Tensor>(
        at::empty({}, query_tensor.options().dtype(at::kLong)));
    *out = reinterpret_cast<AtenTensorHandle>(out_tensor.release());
    *lse = reinterpret_cast<AtenTensorHandle>(lse_tensor.release());
    *seed = reinterpret_cast<AtenTensorHandle>(seed_tensor.release());
    *offset = reinterpret_cast<AtenTensorHandle>(offset_tensor.release());
    return AOTI_TORCH_SUCCESS;
#else
    return AOTI_TORCH_FAILURE;
#endif
  } catch (...) {
    return AOTI_TORCH_FAILURE;
  }
}

}  // extern "C"

#endif  // FLAGOS_ACCEL_CUDA && FLAGOS_NATIVE_HOSTS && !FLAGOS_TORCH_LINKS_LIBTORCH_CUDA
