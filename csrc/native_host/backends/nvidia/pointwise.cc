// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "pointwise.h"

#include <ATen/Context.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/TensorIterator.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_strided.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime_api.h>
#include <flagos.h>

namespace flagos::nvidia {

namespace {

bool OrderedTensor(const at::Tensor& tensor, c10::Device device, at::ScalarType dtype = at::kFloat) {
  return tensor.defined() && tensor.device() == device && device.is_privateuseone() &&
      tensor.scalar_type() == dtype && tensor.layout() == at::kStrided &&
      !tensor.is_neg() && !tensor.has_names();
}

cudaStream_t CurrentStream(c10::Device device) {
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
}

}  // namespace

cudaError_t LaunchPointwise(PointwiseOp op, bool bf16, const void* input, void* output,
                            const int64_t size, float scalar, cudaStream_t stream);
cudaError_t LaunchDivide(const void* left, const void* right, void* output, int64_t size,
                         bool fp16, PointwiseLayout layout, cudaStream_t stream);
cudaError_t LaunchBinary(BinaryOp op, const void* left, const void* right, void* output,
                          int64_t count, bool bf16, PointwiseLayout layout, cudaStream_t stream);
cudaError_t LaunchOrderedGelu(const void* input, const void* gradient, void* output,
                               int64_t count, bool fp16, cudaStream_t stream);
cudaError_t LaunchOrderedAddProduct(float* input, const float* left, const float* right,
                                     int64_t count, float value, bool divide, cudaStream_t stream);
cudaError_t LaunchOrderedNeg(const void* input, void* output, int64_t count, bool fp16,
                              cudaStream_t stream);
cudaError_t LaunchBFloat16Neg(const void* input, void* output, int64_t count,
                              WidePointwiseLayout layout, cudaStream_t stream);
cudaError_t LaunchSiluBackward(const void* grad_output, const void* self, void* output,
                               int64_t count, bool bf16, WidePointwiseLayout layout, cudaStream_t stream);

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

bool HighRankBFloat16(const at::Tensor& left, const at::Tensor& right) {
  return left.scalar_type() == at::kBFloat16 && right.scalar_type() == at::kBFloat16 &&
      (left.dim() >= 4 || right.dim() >= 4);
}

at::Tensor TryDivide(const at::Tensor& left, const at::Tensor& right) {
  const auto dtype = left.scalar_type();
  if (HighRankBFloat16(left, right)) return TryBinary(BinaryOp::Divide, left, right);
  const bool deterministic = at::globalContext().deterministicAlgorithms();
  const bool fp16 = dtype == at::kHalf && deterministic;
  const bool promote = dtype == at::kFloat && deterministic &&
      c10::isIntegralType(right.scalar_type(), true);
  if ((dtype != at::kFloat && !fp16) || (right.scalar_type() != dtype && !promote) ||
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
    const auto bytes = iter.element_size(0);
    for (int dim = 0; dim < iter.ndim(); ++dim) {
      layout.sizes[dim] = iter.shape()[dim];
      for (int arg = 0; arg < 3; ++arg)
        layout.strides[arg][dim] = iter.strides(arg)[dim] / bytes;
    }
  }
  const c10::OptionalDeviceGuard guard(left.device());
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  const auto status = LaunchDivide(
      iter.data_ptr(1), iter.data_ptr(2), iter.data_ptr(0), iter.numel(), fp16, layout, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK divide launch failed: ",
              cudaGetErrorString(status));
  return iter.output();
}

at::Tensor TryBinary(BinaryOp op, const at::Tensor& left, const at::Tensor& right) {
  const auto dtype = left.scalar_type();
  const bool high_rank_bf16 = HighRankBFloat16(left, right);
  if (op != BinaryOp::Multiply && !high_rank_bf16) return {};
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
  if (!high_rank_bf16 && left.sizes().equals(right.sizes()) &&
      left.strides().equals(right.strides()) && left.is_non_overlapping_and_dense()) {
    output = at::empty_strided(left.sizes(), left.strides(), left.options());
  } else {
    auto iterator = at::TensorIterator::binary_op(output, left, right);
    if (!iterator.is_contiguous()) {
      // High-rank broadcasts use the same precompiled kernel for every
      // shape. Keep the tiled path for other large unordered products.
      const bool ordered = dtype == at::kFloat && at::globalContext().deterministicAlgorithms();
      if (iterator.ndim() > PointwiseLayout::max_dimensions ||
          (!ordered && !high_rank_bf16 && iterator.numel() > (1 << 20)) ||
          !iterator.can_use_32bit_indexing()) {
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
  const auto status = LaunchBinary(op, a, b, output.mutable_data_ptr(), output.numel(),
                                   dtype == at::kBFloat16, layout, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK binary operation failed: ",
              cudaGetErrorString(status));
  return output;
}

at::Tensor TryOrderedGelu(const at::Tensor& input, const at::Tensor& gradient) {
  const auto device = input.device();
  const auto dtype = input.scalar_type();
  if (!at::globalContext().deterministicAlgorithms() ||
      (dtype != at::kFloat && dtype != at::kHalf) || !OrderedTensor(input, device, dtype)) return {};
  const bool backward = gradient.defined();
  if (backward && (!OrderedTensor(gradient, device, dtype) ||
                   !gradient.sizes().equals(input.sizes()))) return {};
  const c10::OptionalDeviceGuard guard(device);
  const auto source = input.contiguous();
  const auto upstream = backward ? gradient.contiguous() : at::Tensor();
  auto output = at::empty(source.sizes(), source.options());
  if (!output.numel()) return output;
  const auto status = LaunchOrderedGelu(
      source.const_data_ptr(), backward ? upstream.const_data_ptr() : nullptr,
      output.mutable_data_ptr(), output.numel(), dtype == at::kHalf, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ordered GELU failed: ", cudaGetErrorString(status));
  return output;
}

bool TryOrderedAddProduct(at::Tensor& input, const at::Tensor& left, const at::Tensor& right,
                          const c10::Scalar& value, bool divide) {
  const auto device = input.device();
  if (!at::globalContext().deterministicAlgorithms() || value.isComplex()) return false;
  for (const auto* tensor : {static_cast<const at::Tensor*>(&input), &left, &right}) {
    if (!OrderedTensor(*tensor, device) || !tensor->is_contiguous() ||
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
  const auto dtype = input.scalar_type();
  // The generated CUDA kernel flips the sign even when the FP32 input is zero.
  if (!OrderedTensor(input, device, dtype) ||
      (dtype != at::kHalf && dtype != at::kFloat) ||
      !input.is_non_overlapping_and_dense()) return {};
  if (dtype == at::kHalf && !at::globalContext().deterministicAlgorithms()) return {};
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty_strided(input.sizes(), input.strides(), input.options());
  if (!output.numel()) return output;
  const auto status = LaunchOrderedNeg(input.const_data_ptr(), output.mutable_data_ptr(),
                                       output.numel(), dtype == at::kHalf, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ordered negation failed: ", cudaGetErrorString(status));
  return output;
}

namespace {

// TensorIterator supplies ATen's own output layout and the coalesced shape /
// strides, so a slice or a transpose is walked element by element exactly as
// the CUDA kernel walks it. Returns false when the iteration cannot be
// expressed by the generated kernels.
bool WideLayout(at::TensorIteratorBase& iter, WidePointwiseLayout& layout) {
  if (iter.ndim() > WidePointwiseLayout::max_dimensions) return false;
  layout = WidePointwiseLayout{};
  if (iter.is_contiguous()) return true;
  layout.dimensions = iter.ndim();
  const auto bytes = iter.element_size(0);
  for (int dim = 0; dim < iter.ndim(); ++dim) {
    layout.sizes[dim] = iter.shape()[dim];
    for (int argument = 0; argument < iter.ntensors(); ++argument)
      layout.strides[argument][dim] = iter.strides(argument)[dim] / bytes;
  }
  return true;
}

}  // namespace

at::Tensor TryBFloat16Neg(const at::Tensor& input) {
  if (!input.defined() || !input.device().is_privateuseone() ||
      input.scalar_type() != at::kBFloat16 || input.layout() != at::kStrided ||
      input.is_neg() || input.has_names()) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(input.device());
  at::Tensor output;
  auto iter = at::TensorIterator::unary_op(output, input);
  if (iter.numel() == 0) return iter.output();
  WidePointwiseLayout layout{};
  if (!WideLayout(iter, layout)) return {};
  const auto status = LaunchBFloat16Neg(iter.data_ptr(1), iter.data_ptr(0), iter.numel(),
                                        layout, CurrentStream(input.device()));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA BF16 negation failed: ", cudaGetErrorString(status));
  return iter.output();
}

at::Tensor TrySiluBackward(const at::Tensor& grad_output, const at::Tensor& self) {
  if (!self.defined() || !grad_output.defined()) return {};
  const auto device = self.device();
  // ATen's CUDA kernel runs a broadcast-capable binary TensorIterator, so the
  // shapes are not required to match; the iterator owns the broadcast shape,
  // the output allocation and the stride-0 operands.
  if (!device.is_privateuseone() || grad_output.device() != device ||
      (self.scalar_type() != at::kBFloat16 && self.scalar_type() != at::kFloat) ||
      grad_output.scalar_type() != self.scalar_type() ||
      self.layout() != at::kStrided || grad_output.layout() != at::kStrided ||
      self.is_neg() || grad_output.is_neg() || self.has_names() || grad_output.has_names()) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(device);
  at::Tensor output;
  auto iter = at::TensorIterator::binary_op(output, grad_output, self);
  if (iter.numel() == 0) return iter.output();
  WidePointwiseLayout layout{};
  if (!WideLayout(iter, layout)) return {};
  const auto status = LaunchSiluBackward(iter.data_ptr(1), iter.data_ptr(2), iter.data_ptr(0),
                                         iter.numel(), self.scalar_type() == at::kBFloat16,
                                         layout, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SiLU backward failed: ",
              cudaGetErrorString(status));
  return iter.output();
}

}  // namespace flagos::nvidia
