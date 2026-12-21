// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>

#if CUDNN_MAJOR >= 9
#include <ATen/native/ConvUtils.h>
#include <runtime/allocator/caching_device_allocator.h>
#include <algorithm>
#include <array>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <vector>

namespace flagos::nvidia {
namespace conv_benchmark {

// Use the backend API shipped with cuDNN. This path also works when
// cudnn_frontend headers and the CUDA PyTorch libraries are absent.
struct Descriptor {
  cudnnBackendDescriptor_t value = nullptr;

  explicit Descriptor(cudnnBackendDescriptorType_t kind) {
    if (cudnnBackendCreateDescriptor(kind, &value) != CUDNN_STATUS_SUCCESS)
      value = nullptr;
  }
  Descriptor(const Descriptor&) = delete;
  ~Descriptor() { if (value) cudnnBackendDestroyDescriptor(value); }

  bool Set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
           const void* data, int64_t count = 1) const {
    return value && cudnnBackendSetAttribute(value, name, type, count, data) == CUDNN_STATUS_SUCCESS;
  }
  bool Link(cudnnBackendAttributeName_t name, const Descriptor& other) const {
    return other.value && Set(name, CUDNN_TYPE_BACKEND_DESCRIPTOR, &other.value);
  }
  bool Finish() const {
    return value && cudnnBackendFinalize(value) == CUDNN_STATUS_SUCCESS;
  }
};

inline bool Describe(const Descriptor& d, const at::Tensor& t, int64_t id, bool channels_last) {
  constexpr int64_t alignment = 16;
  constexpr auto dtype = CUDNN_DATA_BFLOAT16;
  // The caller makes all three operands contiguous in the chosen format.
  // Canonical strides avoid separate plans for arbitrary singleton strides.
  std::array<int64_t, 5> strides{};
  int64_t step = 1;
  if (channels_last) {
    strides[1] = 1;
    step = t.size(1);
  }
  for (int axis = t.dim() - 1; axis >= 0; --axis) {
    if (channels_last && axis == 1) continue;
    strides[axis] = step;
    step *= t.size(axis);
  }
  return d.Set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &dtype) &&
         d.Set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment) &&
         d.Set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, t.sizes().data(), t.dim()) &&
         d.Set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides.data(), t.dim()) &&
         d.Set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &id) && d.Finish();
}

inline bool FullPrecision(cudnnBackendDescriptor_t config) {
  Descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
  cudnnBackendNumericalNote_t notes[32];
  int64_t count = 0;
  if (!engine.value ||
      cudnnBackendGetAttribute(config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                               1, &count, &engine.value) || count != 1 ||
      cudnnBackendGetAttribute(engine.value, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                               CUDNN_TYPE_NUMERICAL_NOTE, 32, &count, notes) || count > 32)
    return false;
  for (int64_t i = 0; i < count; ++i)
    if (notes[i] == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS ||
        notes[i] == CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION) return false;
  return true;
}

struct Plan {
  Descriptor execution{CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR};
  int64_t bytes = 0;

  bool Build(cudnnHandle_t handle, cudnnBackendDescriptor_t config) {
    int64_t count = 0;
    return FullPrecision(config) &&
        execution.Set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &handle) &&
        execution.Set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, &config) &&
        execution.Finish() &&
        !cudnnBackendGetAttribute(execution.value, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                   CUDNN_TYPE_INT64, 1, &count, &bytes) && count == 1 && bytes >= 0;
  }

  bool Run(cudnnHandle_t handle, const at::Tensor& input, const at::Tensor& filter,
           at::Tensor& output, cudaStream_t stream, float* time = nullptr) const {
    Descriptor pack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    constexpr int64_t ids[] = {1, 2, 3};
    void* data[] = {const_cast<void*>(input.const_data_ptr()),
                    const_cast<void*>(filter.const_data_ptr()), output.mutable_data_ptr()};
    at::Tensor workspace;
    if (bytes) workspace = at::empty({bytes}, input.options().dtype(at::kByte));
    void* scratch = bytes ? workspace.mutable_data_ptr() : nullptr;
    if (!pack.Set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids, 3) ||
        !pack.Set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, data, 3) ||
        !pack.Set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &scratch) ||
        !pack.Finish()) return false;
    auto launch = [&] {
      const auto status = cudnnBackendExecute(handle, execution.value, pack.value);
      if (status == CUDNN_STATUS_NOT_SUPPORTED) return false;
      TORCH_CHECK(status == CUDNN_STATUS_SUCCESS, "cuDNN convolution plan failed: ",
                  cudnnGetErrorString(status));
      return true;
    };
    if (!launch()) return false;
    if (!time) return true;
    // Only a cache miss synchronizes. The first launch warms up the engine.
    struct Event {
      cudaEvent_t value = nullptr;
      ~Event() { if (value) cudaEventDestroy(value); }
    } start, end;
    if (cudaEventCreate(&start.value) || cudaEventCreate(&end.value) ||
        cudaEventRecord(start.value, stream) || !launch() || !launch() ||
        cudaEventRecord(end.value, stream) || cudaEventSynchronize(end.value) ||
        cudaEventElapsedTime(time, start.value, end.value)) return false;
    return true;
  }
};

inline std::unique_ptr<Plan> Tune(
    cudnnHandle_t handle, cudaStream_t stream, const at::Tensor& input, const at::Tensor& filter,
    at::Tensor& output, at::IntArrayRef padding, at::IntArrayRef stride,
    at::IntArrayRef dilation, bool channels_last, int limit, size_t workspace_limit) {
  Descriptor x(CUDNN_BACKEND_TENSOR_DESCRIPTOR), w(CUDNN_BACKEND_TENSOR_DESCRIPTOR),
      y(CUDNN_BACKEND_TENSOR_DESCRIPTOR), conv(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR),
      op(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR),
      graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR), heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
  const int64_t n = stride.size();
  constexpr auto compute = CUDNN_DATA_FLOAT;
  constexpr auto mode = CUDNN_CROSS_CORRELATION;
  constexpr auto heuristic = CUDNN_HEUR_MODE_A;
  constexpr float alpha = 1, beta = 0;
  if (!Describe(x, input, 1, channels_last) || !Describe(w, filter, 2, channels_last) ||
      !Describe(y, output, 3, channels_last) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, &compute) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, &mode) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, &n) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, CUDNN_TYPE_INT64, padding.data(), n) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, CUDNN_TYPE_INT64, padding.data(), n) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_TYPE_INT64, stride.data(), n) ||
      !conv.Set(CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_TYPE_INT64, dilation.data(), n) ||
      !conv.Finish() ||
      !op.Link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, x) ||
      !op.Link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, w) ||
      !op.Link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, y) ||
      !op.Link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, conv) ||
      !op.Set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, &alpha) ||
      !op.Set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, &beta) ||
      !op.Finish() ||
      !graph.Set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &handle) ||
      !graph.Link(CUDNN_ATTR_OPERATIONGRAPH_OPS, op) || !graph.Finish() ||
      !heur.Link(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph) ||
      !heur.Set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, &heuristic) ||
      !heur.Finish()) return nullptr;

  std::vector<std::unique_ptr<Descriptor>> configs;
  std::vector<cudnnBackendDescriptor_t> raw;
  for (int i = 0; i < limit; ++i) {
    configs.emplace_back(std::make_unique<Descriptor>(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR));
    if (!configs.back()->value) return nullptr;
    raw.push_back(configs.back()->value);
  }
  int64_t count = 0;
  if (cudnnBackendGetAttribute(heur.value, CUDNN_ATTR_ENGINEHEUR_RESULTS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, limit, &count, raw.data())) return nullptr;
  std::unique_ptr<Plan> best;
  float fastest = std::numeric_limits<float>::infinity();
  for (int i = 0; i < std::min<int64_t>(count, limit); ++i) {
    auto candidate = std::make_unique<Plan>();
    float elapsed = 0;
    if (candidate->Build(handle, raw[i]) &&
        static_cast<size_t>(candidate->bytes) <= workspace_limit &&
        candidate->Run(handle, input, filter, output, stream, &elapsed) && elapsed < fastest) {
      best = std::move(candidate);
      fastest = elapsed;
    }
  }
  return best;
}

inline bool Enabled() {
  const auto& context = at::globalContext();
  return context.benchmarkCuDNN() && !context.deterministicCuDNN() &&
         !context.deterministicAlgorithms() && context.userEnabledCuDNN();
}

inline bool Execute(cudnnHandle_t handle, cudaStream_t stream, const at::Tensor& input,
                    const at::Tensor& filter, at::Tensor& output, at::IntArrayRef padding,
                    at::IntArrayRef stride, at::IntArrayRef dilation, bool channels_last,
                    size_t legacy_bytes) {
  if ((reinterpret_cast<uintptr_t>(input.const_data_ptr()) |
       reinterpret_cast<uintptr_t>(filter.const_data_ptr()) |
       reinterpret_cast<uintptr_t>(output.mutable_data_ptr())) % 16) return false;
  cudaStreamCaptureStatus capture;
  if (cudaStreamIsCapturing(stream, &capture) || capture != cudaStreamCaptureStatusNone)
    return false;

  // The caller owns a distinct handle per device and host thread. A plan
  // retains descriptors only, never references to tensors or workspaces.
  const int requested = at::globalContext().benchmarkLimitCuDNN();
  const int limit = requested > 0 ? std::min(requested, 16) : 16;
  // The output shape is fixed by the inputs and convolution parameters.
  // Evict one cold shape at a time instead of invalidating a whole workload.
  using Key = std::array<int64_t, 4 + 5 * 2 + 3 * 3>;
  Key key{input.device().index(), input.dim(), channels_last, limit};
  auto cursor = key.begin() + 4;
  for (auto part : {input.sizes(), filter.sizes(), padding, stride, dilation})
    cursor = std::copy(part.begin(), part.end(), cursor);
  struct Entry {
    std::unique_ptr<Plan> plan;
    std::list<Key>::iterator position;
  };
  static thread_local std::list<Key> recent;
  static thread_local std::map<Key, Entry> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    auto plan = Tune(handle, stream, input, filter, output, padding, stride, dilation,
                     channels_last, limit, std::max<size_t>(legacy_bytes, 64 << 20));
    // Match ATen's post-search policy. Candidate workspaces are no longer
    // needed here. A cached plan, deterministic execution and stream capture
    // never enter this branch.
    if (at::native::_cudnn_get_conv_benchmark_empty_cache() &&
        c10::flagos::CachingDeviceAllocator::is_enabled()) {
      c10::flagos::GetCachingAllocator()->empty_cache();
    }
    if (cache.size() == 2048) {
      cache.erase(recent.back());
      recent.pop_back();
    }
    recent.push_front(key);
    it = cache.emplace(key, Entry{std::move(plan), recent.begin()}).first;
  } else {
    recent.splice(recent.begin(), recent, it->second.position);
  }
  const auto& plan = it->second.plan;
  return plan && plan->Run(handle, input, filter, output, stream);
}

}  // namespace conv_benchmark
}  // namespace flagos::nvidia
#endif  // CUDNN_MAJOR >= 9
