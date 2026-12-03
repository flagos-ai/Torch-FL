// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "pointwise.h"
#include "normalization_and_pointwise.h"

#include <ATen/Context.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/TensorIterator.h>
#include <ATen/core/grad_mode.h>
#include <ATen/native/layer_norm.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/llvmMathExtras.h>
#include <cuda_runtime_api.h>
#include <flagos.h>

#include <algorithm>
#include <limits>

namespace flagos::nvidia {

namespace {

bool OrderedLayerNormShape(int64_t rows, int64_t width) {
  return at::globalContext().deterministicAlgorithms() &&
      rows > 0 && rows <= 65536 && width >= 512 &&
      width <= (1 << std::numeric_limits<float>::digits) &&
      c10::llvm::isPowerOf2_64(width);
}

bool AlignedFp32(const at::Tensor& tensor) {
  return tensor.is_contiguous() && reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 16 == 0;
}

bool OrderedFp32(const at::Tensor& tensor, c10::Device device) {
  return tensor.defined() && tensor.device() == device && device.is_privateuseone() &&
      tensor.scalar_type() == at::kFloat && tensor.layout() == at::kStrided &&
      !tensor.is_neg() && !tensor.has_names();
}

cudaStream_t CurrentStream(c10::Device device) {
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
}

at::Tensor OrderedSoftmax(const at::Tensor& input, const at::Tensor& gradient, int64_t dim, bool log) {
  const auto device = input.device();
  if (!at::globalContext().deterministicAlgorithms() || !OrderedFp32(input, device) ||
      input.dim() == 0 || (dim != -1 && dim != input.dim() - 1) ||
      input.size(-1) > 1024 ||
      (input.size(-1) && input.numel() / input.size(-1) > std::numeric_limits<int>::max())) return {};
  const bool backward = gradient.defined();
  if (backward && (!OrderedFp32(gradient, device) || !gradient.sizes().equals(input.sizes()))) return {};
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(input.sizes(), input.options());
  if (!output.numel()) return output;
  const auto data = input.contiguous();
  const auto dy = backward ? gradient.contiguous() : at::Tensor();
  const auto width = input.size(-1);
  const auto status = LaunchOrderedSoftmax(
      data.const_data_ptr<float>(), backward ? dy.const_data_ptr<float>() : nullptr,
      output.mutable_data_ptr<float>(), input.numel() / width, width, log, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ordered softmax failed: ", cudaGetErrorString(status));
  return output;
}

}  // namespace

cudaError_t LaunchPointwise(PointwiseOp op, bool bf16, const void* input, void* output,
                            const int64_t size, float scalar, cudaStream_t stream);
cudaError_t LaunchDivide(const float* left, const float* right, float* out,
                         int64_t size, PointwiseLayout layout, cudaStream_t stream);
cudaError_t LaunchMultiply(const void* left, const void* right, void* output, int64_t count,
                            bool bf16, PointwiseLayout layout, cudaStream_t stream);
cudaError_t LaunchMeanLastDim(const float* input, float* output, int rows, int width,
                              int lanes, int rows_per_block, float scale, cudaStream_t stream);
cudaError_t LaunchLayerNorm(const void* input, const void* weight, const void* bias,
                            void* output, float* mean, float* rstd, int rows,
                            int width, float epsilon, cudaStream_t stream);
cudaError_t LaunchChannelNorm(const void* input, void* output, int groups,
                              int channels, int cells, float* partials, int partitions,
                              cudaStream_t stream);

at::Tensor TryPointwise(PointwiseOp op, const at::Tensor& input, float scalar) {
  const auto dtype = input.scalar_type();
  const bool bf16 = dtype == at::kBFloat16;
  const bool sdk_dtype = dtype == at::kFloat ||
      (bf16 && (op == PointwiseOp::Silu || op == PointwiseOp::Sqrt));
  if (!input.device().is_privateuseone() || input.layout() != at::kStrided ||
      input.is_neg() || input.has_names() || !input.is_non_overlapping_and_dense() ||
      !sdk_dtype) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(input.device());
  auto output = at::empty_like(input, {}, c10::MemoryFormat::Preserve);
  if (input.numel() == 0) return output;
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto status = LaunchPointwise(op, bf16, input.const_data_ptr(), output.mutable_data_ptr(),
                                     input.numel(), scalar, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK pointwise launch failed: ",
              cudaGetErrorString(status));
  return output;
}

at::Tensor TryDivide(const at::Tensor& left, const at::Tensor& right) {
  const bool promote = at::globalContext().deterministicAlgorithms() &&
      c10::isIntegralType(right.scalar_type(), true);
  if (left.scalar_type() != at::kFloat || (right.scalar_type() != at::kFloat && !promote) ||
      !left.device().is_privateuseone() || left.device() != right.device() ||
      left.layout() != at::kStrided || right.layout() != at::kStrided ||
      left.is_neg() || right.is_neg() || left.has_names() || right.has_names()) {
    return {};
  }
  at::Tensor output;
  const auto divisor = promote ? right.to(at::kFloat) : right;
  auto iter = at::TensorIterator::binary_float_op(output, left, divisor);
  if (iter.numel() == 0) return iter.output();
  if (iter.ndim() > PointwiseLayout::max_dimensions) return {};
  PointwiseLayout layout{};
  if (!iter.is_contiguous()) {
    layout.dimensions = iter.ndim();
    for (int dim = 0; dim < iter.ndim(); ++dim) {
      layout.sizes[dim] = iter.shape()[dim];
      for (int arg = 0; arg < 3; ++arg)
        layout.strides[arg][dim] = iter.strides(arg)[dim] / sizeof(float);
    }
  }
  const c10::OptionalDeviceGuard guard(left.device());
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  const auto status = LaunchDivide(
      static_cast<const float*>(iter.data_ptr(1)), static_cast<const float*>(iter.data_ptr(2)),
      static_cast<float*>(iter.data_ptr(0)), iter.numel(), layout, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK divide launch failed: ",
              cudaGetErrorString(status));
  return iter.output();
}

at::Tensor TryMultiply(const at::Tensor& left, const at::Tensor& right) {
  const auto dtype = left.scalar_type();
  const auto device = left.device();
  if ((dtype != at::kFloat && dtype != at::kBFloat16) ||
      right.scalar_type() != dtype || !device.is_privateuseone() ||
      right.device() != device || left.layout() != at::kStrided ||
      right.layout() != at::kStrided || left.is_neg() || right.is_neg() ||
      left.has_names() || right.has_names()) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(device);
  at::Tensor output;
  PointwiseLayout layout{};
  const void* a = left.const_data_ptr();
  const void* b = right.const_data_ptr();
  if (left.sizes().equals(right.sizes()) && left.strides().equals(right.strides()) &&
      left.is_non_overlapping_and_dense()) {
    output = at::empty_strided(left.sizes(), left.strides(), left.options());
  } else {
    auto iterator = at::TensorIterator::binary_op(output, left, right);
    if (!iterator.is_contiguous()) {
      // Leave large strided products to the published tiled FlagGems kernels.
      const bool ordered = dtype == at::kFloat && at::globalContext().deterministicAlgorithms();
      if (iterator.ndim() > PointwiseLayout::max_dimensions ||
          (!ordered && iterator.numel() > (1 << 20)) || !iterator.can_use_32bit_indexing()) {
        return {};
      }
      layout.dimensions = iterator.ndim();
      for (int dim = 0; dim < layout.dimensions; ++dim) {
        layout.sizes[dim] = iterator.shape()[dim];
        for (int argument = 0; argument < 3; ++argument)
          layout.strides[argument][dim] = iterator.strides(argument)[dim] / left.element_size();
      }
    }
    output = iterator.output();
    a = iterator.data_ptr(1);
    b = iterator.data_ptr(2);
  }
  if (!output.numel()) return output;
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto status = LaunchMultiply(a, b, output.mutable_data_ptr(), output.numel(),
                                    dtype == at::kBFloat16, layout, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK multiply failed: ",
              cudaGetErrorString(status));
  return output;
}

at::Tensor TryOrderedSoftmax(const at::Tensor& input, int64_t dim, bool half_to_float, bool log) {
  return half_to_float ? at::Tensor() : OrderedSoftmax(input, {}, dim, log);
}

at::Tensor TryOrderedSoftmaxBackward(const at::Tensor& gradient, const at::Tensor& output,
                                     int64_t dim, c10::ScalarType input_dtype, bool log) {
  return input_dtype == at::kFloat ? OrderedSoftmax(output, gradient, dim, log) : at::Tensor();
}

at::Tensor TryOrderedGelu(const at::Tensor& input, const at::Tensor& gradient) {
  const auto device = input.device();
  if (!at::globalContext().deterministicAlgorithms() || !OrderedFp32(input, device)) return {};
  const bool backward = gradient.defined();
  if (backward && (!OrderedFp32(gradient, device) || !gradient.sizes().equals(input.sizes()))) return {};
  const c10::OptionalDeviceGuard guard(device);
  const auto source = input.contiguous();
  const auto upstream = backward ? gradient.contiguous() : at::Tensor();
  auto output = at::empty(source.sizes(), source.options());
  if (!output.numel()) return output;
  const auto status = LaunchOrderedGelu(
      source.const_data_ptr<float>(), backward ? upstream.const_data_ptr<float>() : nullptr,
      output.mutable_data_ptr<float>(), output.numel(), CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ordered GELU failed: ", cudaGetErrorString(status));
  return output;
}

bool TryOrderedAddProduct(at::Tensor& input, const at::Tensor& left, const at::Tensor& right,
                          const c10::Scalar& value, bool divide) {
  const auto device = input.device();
  if (!at::globalContext().deterministicAlgorithms() || value.isComplex()) return false;
  for (const auto* tensor : {static_cast<const at::Tensor*>(&input), &left, &right}) {
    if (!OrderedFp32(*tensor, device) || !tensor->is_contiguous() ||
        !tensor->sizes().equals(input.sizes())) return false;
  }
  at::assert_no_partial_overlap(input, left);
  at::assert_no_partial_overlap(input, right);
  if (!input.numel()) return true;
  const c10::OptionalDeviceGuard guard(device);
  const auto status = LaunchOrderedAddProduct(
      input.mutable_data_ptr<float>(), left.const_data_ptr<float>(), right.const_data_ptr<float>(),
      input.numel(), value.toFloat(), divide, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA AdamW pointwise operation failed: ", cudaGetErrorString(status));
  return true;
}

at::Tensor TryOrderedNeg(const at::Tensor& input) {
  const auto device = input.device();
  if (!at::globalContext().deterministicAlgorithms() || !OrderedFp32(input, device) ||
      !input.is_non_overlapping_and_dense() || input.is_contiguous()) return {};
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty_strided(input.sizes(), input.strides(), input.options());
  if (!output.numel()) return output;
  const auto status = LaunchOrderedNeg(input.const_data_ptr<float>(), output.mutable_data_ptr<float>(),
                                       input.numel(), CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA strided negation failed: ", cudaGetErrorString(status));
  return output;
}

at::Tensor TryAllLast(const at::Tensor& input, int64_t dim, bool keepdim) {
  const auto device = input.device();
  if (!device.is_privateuseone() || input.scalar_type() != at::kBool ||
      input.layout() != at::kStrided || input.has_names() || !input.is_contiguous() ||
      input.dim() == 0 || (dim != -1 && dim != input.dim() - 1) ||
      input.size(-1) == 0 || input.size(-1) > std::numeric_limits<int>::max()) return {};
  auto shape = input.sizes().vec();
  if (keepdim) shape.back() = 1;
  else shape.pop_back();
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(shape, input.options());
  if (!output.numel()) return output;
  const auto status = LaunchAllLast(input.const_data_ptr<bool>(), output.mutable_data_ptr<bool>(),
                                    output.numel(), input.size(-1), CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA boolean row reduction failed: ", cudaGetErrorString(status));
  return output;
}

at::Tensor TryMeanLastDim(const at::Tensor& input, bool keepdim) {
  if (input.scalar_type() != at::kFloat || !input.device().is_privateuseone() ||
      input.dim() < 2 || !input.is_contiguous() || input.is_neg() || input.has_names())
    return {};
  const auto width = input.size(-1);
  if (width < 128 || width > 8160 || width % 4 ||
      reinterpret_cast<uintptr_t>(input.const_data_ptr()) % 16)
    return {};
  const auto rows = input.numel() / width;
  if (rows < 1 || rows > std::numeric_limits<int>::max() - 15) return {};
  const auto rows_per_block = c10::llvm::PowerOf2Floor(std::min<int64_t>(rows, 16));
  const auto lanes = c10::llvm::PowerOf2Floor(std::min<int64_t>(width / 4, 512 / rows_per_block));
  if (rows_per_block > 1 && (width + lanes - 1) / lanes >= rows_per_block * 16) return {};
  auto shape = input.sizes().vec();
  if (keepdim)
    shape.back() = 1;
  else
    shape.pop_back();
  const c10::OptionalDeviceGuard guard(input.device());
  auto result = at::empty(shape, input.options());
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto scale = static_cast<float>(rows) / static_cast<float>(input.numel());
  const auto status = LaunchMeanLastDim(input.const_data_ptr<float>(), result.mutable_data_ptr<float>(),
                                       rows, width, lanes, rows_per_block, scale, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK mean launch failed: ",
              cudaGetErrorString(status));
  return result;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> TryLayerNorm(
    const at::Tensor& input, at::IntArrayRef normalized_shape,
    const at::Tensor& weight, const at::Tensor& bias, double epsilon) {
  const auto device = input.device();
  if (!device.is_privateuseone()) return {};
  const auto dtype = input.scalar_type();
  if (dtype != at::kBFloat16 && dtype != at::kFloat) return {};
  for (const auto* tensor : {&input, &weight, &bias}) {
    if (!tensor->defined() || tensor->device() != device ||
        tensor->scalar_type() != dtype || tensor->layout() != at::kStrided ||
        !tensor->is_contiguous() ||
        !tensor->numel() || tensor->is_neg() || tensor->has_names() ||
        reinterpret_cast<uintptr_t>(tensor->const_data_ptr()) % (4 * tensor->element_size())) {
      return {};
    }
  }
  if (dtype == at::kBFloat16 && at::GradMode::is_enabled() &&
      (input.requires_grad() || weight.requires_grad() || bias.requires_grad())) {
    return {};
  }
  const auto [rows, width] =
      at::native::_check_layer_norm_inputs(input, normalized_shape, weight, bias);
  if (width % 4 || width > (1 << std::numeric_limits<float>::digits) ||
      rows > std::numeric_limits<int>::max()) {
    return {};
  }
  if (dtype == at::kFloat && !OrderedLayerNormShape(rows, width)) return {};
  auto stats_shape = input.sizes().vec();
  std::fill(stats_shape.end() - normalized_shape.size(), stats_shape.end(), 1);
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(input.sizes(), input.options());
  auto mean = at::empty(stats_shape, input.options().dtype(at::kFloat));
  auto rstd = at::empty(stats_shape, input.options().dtype(at::kFloat));
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto status = dtype == at::kFloat
      ? LaunchOrderedLayerNorm(
          input.const_data_ptr<float>(), weight.const_data_ptr<float>(), bias.const_data_ptr<float>(),
          output.mutable_data_ptr<float>(), mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          rows, width, epsilon, queue)
      : LaunchLayerNorm(input.const_data_ptr(), weight.const_data_ptr(), bias.const_data_ptr(),
          output.mutable_data_ptr(), mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          rows, width, epsilon, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA layer norm failed: ",
              cudaGetErrorString(status));
  return {output, mean, rstd};
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> TryOrderedLayerNormBackward(
    const at::Tensor& gradient, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const at::Tensor& weight, const at::Tensor& bias,
    std::array<bool, 3> output_mask, int64_t rows, int64_t width) {
  const auto device = input.device();
  if (!device.is_privateuseone() || !OrderedLayerNormShape(rows, width)) return std::nullopt;
  for (const auto* tensor : {&input, &gradient, &mean, &rstd, &weight, &bias}) {
    if (!tensor->defined() || tensor->device() != device || tensor->scalar_type() != at::kFloat ||
        tensor->layout() != at::kStrided || tensor->is_neg() || tensor->has_names()) {
      return std::nullopt;
    }
  }
  const int groups = rows < 64 ? 1 : rows < 128 ? 8 : rows < 256 ? 16 : 32;
  if ((output_mask[1] || output_mask[2]) && rows % (8 * groups) != 0) return std::nullopt;
  const c10::OptionalDeviceGuard guard(device);
  const auto x = input.contiguous();
  const auto dy = gradient.contiguous();
  const auto gamma = weight.contiguous();
  if (!AlignedFp32(x) || !AlignedFp32(dy) || !AlignedFp32(gamma)) return std::nullopt;
  const auto mu = mean.contiguous();
  const auto inv = rstd.contiguous();
  auto dx = output_mask[0] ? at::empty(input.sizes(), input.options()) : at::Tensor();
  auto dg = output_mask[1] ? at::empty(weight.sizes(), weight.options()) : at::Tensor();
  auto db = output_mask[2] ? at::empty(bias.sizes(), bias.options()) : at::Tensor();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto status = LaunchOrderedLayerNormBackward(
      dy.const_data_ptr<float>(), x.const_data_ptr<float>(), mu.const_data_ptr<float>(),
      inv.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
      dx.defined() ? dx.mutable_data_ptr<float>() : nullptr,
      dg.defined() ? dg.mutable_data_ptr<float>() : nullptr,
      db.defined() ? db.mutable_data_ptr<float>() : nullptr,
      rows, width, stream);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA layer norm backward failed: ", cudaGetErrorString(status));
  return std::make_tuple(std::move(dx), std::move(dg), std::move(db));
}

at::Tensor TryChannelNorm(const at::Tensor& input, bool keepdim) {
  if (input.scalar_type() != at::kBFloat16 || !input.device().is_privateuseone() ||
      (input.dim() != 4 && input.dim() != 5) || !input.is_non_overlapping_and_dense() ||
      input.is_neg() || input.has_names()) return {};
  const auto channels = input.size(1), cells = input.stride(1);
  if (cells < 128 || cells > std::numeric_limits<int>::max() - 31 || cells % 4 ||
      channels < 64 || input.numel() > std::numeric_limits<int>::max() / 2 ||
      reinterpret_cast<uintptr_t>(input.const_data_ptr()) % 8) return {};
  const auto groups = input.numel() / (channels * cells);
  if (groups < 1 || groups > 65535) return {};
  // Removing the channel axis must leave the result physically contiguous.
  for (int64_t dim = input.dim() - 1, expected = 1; dim >= 0; --dim) {
    if (dim == 1 || input.size(dim) <= 1) continue;
    const auto stride = input.stride(dim);
    if ((stride > cells ? stride / channels : stride) != expected) return {};
    expected *= input.size(dim);
  }
  auto shape = input.sizes().vec();
  if (keepdim)
    shape[1] = 1;
  else
    shape.erase(shape.begin() + 1);
  const c10::OptionalDeviceGuard guard(input.device());
  int64_t partitions = 1;
  const auto values_per_lane = (channels + 3) / 4;
  if (values_per_lane >= 256) {
    // The CUDA reduction splits wide channel planes across blocks when
    // their output tiles alone would leave multiprocessors underoccupied.
    const auto output_tiles = (groups * cells + 127) / 128;
    const auto device = input.device().index();
    int multiprocessors = 0, threads_per_mp = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads_per_mp, cudaDevAttrMaxThreadsPerMultiProcessor, device) != cudaSuccess)
      return {};
    const int64_t target_tiles = int64_t(multiprocessors) * (threads_per_mp / 128);
    if (output_tiles <= target_tiles) {
      partitions = std::max(std::min((target_tiles + output_tiles - 1) / output_tiles,
                                     (values_per_lane + 15) / 16),
                            (values_per_lane + 255) / 256);
      if (partitions > 65535) return {};
    }
  }
  auto result = at::empty(shape, input.options());
  at::Tensor storage;
  float* partials = nullptr;
  if (partitions > 1) {
    storage = at::empty({partitions, result.numel()}, input.options().dtype(at::kFloat));
    partials = storage.mutable_data_ptr<float>();
  }
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto status = LaunchChannelNorm(input.const_data_ptr(), result.mutable_data_ptr(),
                                        groups, channels, cells, partials, partitions, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK channel norm launch failed: ",
              cudaGetErrorString(status));
  return result;
}

}  // namespace flagos::nvidia
