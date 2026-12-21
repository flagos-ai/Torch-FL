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
#include <cmath>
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
cudaError_t LaunchLongAdd(const void* left, const void* right, void* output, int64_t count,
                          PointwiseLayout layout, cudaStream_t stream);
cudaError_t LaunchWhere(const void* condition, const void* left, const void* right, void* output,
                         int64_t count, WhereLayout layout, cudaStream_t stream);
cudaError_t LaunchIntegerScalar(const void* input, void* output, int64_t count, int64_t scalar,
                                bool wide, bool add, cudaStream_t stream);
cudaError_t LaunchFillLong(int64_t* output, int64_t count, int64_t value, cudaStream_t stream);
cudaError_t LaunchFloatEq(const void* input, void* output, int64_t count, float scalar,
                          cudaStream_t stream);
cudaError_t LaunchFloatProduct(const void* input, const void* mask, float scale, void* output,
                               int64_t count, PointwiseLayout layout, cudaStream_t stream);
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
      (bf16 && (op == PointwiseOp::Silu || op == PointwiseOp::Sqrt || op == PointwiseOp::Scale ||
                op == PointwiseOp::Offset || op == PointwiseOp::ReverseSubtract));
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

namespace {
// Multiplying a floating-point value by a mask differs from selecting
// zero for a false lane (negative zero, infinity and NaN). Keep both
// operands in their original storage and use FP32 arithmetic.
at::Tensor FloatProduct(const at::Tensor& input, const at::Tensor& mask, float scale,
                        bool mask_first = false) {
  const auto device = input.device();
  if (!OrderedTensor(input, device) || input.is_nested() || input._is_zerotensor() ||
      (mask.defined() && (!OrderedTensor(mask, device, at::kBool) ||
                          mask.is_nested() || mask._is_zerotensor()))) return {};
  const c10::DeviceGuard guard(device);
  auto result = at::empty({0}, input.options());
  at::TensorIteratorConfig config;
  config.check_all_same_dtype(false).add_output(result);
  if (mask_first) config.add_const_input(mask);
  config.add_const_input(input);
  if (mask.defined() && !mask_first) config.add_const_input(mask);
  auto iter = config.build();
  if (!iter.numel()) return iter.output();
  if (iter.ndim() > PointwiseLayout::max_dimensions || !iter.can_use_32bit_indexing()) return {};
  const int input_arg = mask_first ? 2 : 1;
  const int mask_arg = mask_first ? 1 : 2;
  PointwiseLayout layout{};
  if (!iter.is_contiguous()) {
    layout.dimensions = iter.ndim();
    for (int dim = 0; dim < iter.ndim(); ++dim) {
      layout.sizes[dim] = iter.shape()[dim];
      layout.strides[0][dim] = iter.strides(0)[dim] / sizeof(float);
      layout.strides[1][dim] = iter.strides(input_arg)[dim] / sizeof(float);
      if (mask.defined()) layout.strides[2][dim] = iter.strides(mask_arg)[dim];
    }
  }
  auto status = LaunchFloatProduct(iter.data_ptr(input_arg),
      mask.defined() ? iter.data_ptr(mask_arg) : nullptr, scale, iter.data_ptr(0),
      iter.numel(), layout, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA FP32 product failed: ", cudaGetErrorString(status));
  return iter.output();
}

at::Tensor BinaryImpl(BinaryOp op, const at::Tensor& left, const at::Tensor& right,
                      bool inplace) {
  // Python literals arrive as wrapped CPU numbers. Pass the
  // value directly to the device kernel, without specializing on its value.
  if (op != BinaryOp::Divide && (left.is_cpu() || right.is_cpu())) {
    const auto& scalar = left.is_cpu() ? left : right;
    const auto& input = left.is_cpu() ? right : left;
    if (scalar.dim() != 0 || !scalar.unsafeGetTensorImpl()->is_wrapped_number() ||
        !input.is_privateuseone() || input.is_nested() || input._is_zerotensor()) return {};
    const auto dtype = input.scalar_type();
    const bool integer = scalar.scalar_type() == at::kLong;
    if ((dtype == at::kFloat || dtype == at::kBFloat16) && (integer || scalar.is_floating_point())) {
      const float value = integer ? static_cast<float>(scalar.item<int64_t>()) :
                                    static_cast<float>(scalar.item<double>());
      if (op == BinaryOp::Add)
        return TryPointwise(PointwiseOp::Offset, input, value);
      if (op == BinaryOp::Subtract)
        return left.is_cpu() ? TryPointwise(PointwiseOp::ReverseSubtract, input, value) :
                               TryPointwise(PointwiseOp::Offset, input, -value);
      if (dtype == at::kFloat && !input.is_non_overlapping_and_dense())
        return FloatProduct(input, {}, value);
      return TryPointwise(PointwiseOp::Scale, input, value);
    }
    const bool add = op == BinaryOp::Add && dtype == at::kLong;
    if ((!add && op != BinaryOp::Multiply) || !integer ||
        (dtype != at::kInt && dtype != at::kLong) ||
        input.layout() != at::kStrided || input.is_neg() || input.has_names() ||
        !input.is_non_overlapping_and_dense()) return {};
    const c10::DeviceGuard guard(input.device());
    auto result = at::empty_like(input, {}, c10::MemoryFormat::Preserve);
    if (!input.numel()) return result;
    auto status = LaunchIntegerScalar(input.const_data_ptr(), result.mutable_data_ptr(),
                                      input.numel(), scalar.item<int64_t>(), dtype == at::kLong,
                                      add, CurrentStream(input.device()));
    TORCH_CHECK(status == cudaSuccess, "NVIDIA integer operation failed: ", cudaGetErrorString(status));
    return result;
  }
  const auto dtype = left.scalar_type();
  if (op == BinaryOp::Multiply) {
    if (dtype == at::kFloat && right.scalar_type() == at::kBool)
      return FloatProduct(left, right, 0);
    if (dtype == at::kBool && right.scalar_type() == at::kFloat)
      return FloatProduct(right, left, 0, true);
  }
  const bool high_rank_bf16 = HighRankBFloat16(left, right);
  const bool long_add = op == BinaryOp::Add && dtype == at::kLong;
  if (op == BinaryOp::Divide && !high_rank_bf16) return {};
  const auto device = left.device();
  if ((!long_add && dtype != at::kFloat && dtype != at::kBFloat16) ||
      right.scalar_type() != dtype || !device.is_privateuseone() ||
      right.device() != device || left.layout() != at::kStrided ||
      right.layout() != at::kStrided || left.is_neg() || right.is_neg() ||
      left.has_names() || right.has_names() || left.is_nested() || right.is_nested() ||
      left._is_zerotensor() || right._is_zerotensor()) {
    return {};
  }
  const c10::OptionalDeviceGuard guard(device);
  at::Tensor output = inplace ? left : at::Tensor();
  PointwiseLayout layout{};
  const void* a = left.const_data_ptr();
  const void* b = right.const_data_ptr();
  if (!high_rank_bf16 && left.sizes().equals(right.sizes()) &&
      left.strides().equals(right.strides()) && left.is_non_overlapping_and_dense()) {
    // TensorIterator gives contiguous outputs canonical strides even if
    // both inputs have the same noncanonical singleton stride.
    if (!inplace) {
      output = left.is_contiguous() ? at::empty(left.sizes(), left.options()) :
                                      at::empty_strided(left.sizes(), left.strides(), left.options());
    }
  } else {
    auto iterator = inplace
        ? at::TensorIteratorConfig().resize_outputs(false)
              .add_output(output).add_const_input(left).add_const_input(right).build()
        : at::TensorIterator::binary_op(output, left, right);
    if (!iterator.is_contiguous()) {
      // FP32 broadcasts use the same precompiled layout kernel in both
      // modes. Specializing a Triton kernel on each new stride tuple is
      // expensive when sequence lengths vary between batches.
      const bool dense_rows = iterator.shape()[0] % 8 == 0 &&
          iterator.strides(0)[0] == 2 && iterator.strides(1)[0] == 2 &&
          iterator.strides(2)[0] == 2;
      if (iterator.ndim() > PointwiseLayout::max_dimensions ||
          (dtype == at::kBFloat16 && !high_rank_bf16 && !dense_rows &&
           iterator.numel() > (1 << 20)) ||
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
  const auto status = long_add
      ? LaunchLongAdd(a, b, output.mutable_data_ptr(), output.numel(), layout, queue)
      : LaunchBinary(op, a, b, output.mutable_data_ptr(), output.numel(),
                     dtype == at::kBFloat16, layout, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK binary operation failed: ",
              cudaGetErrorString(status));
  return output;
}
}  // namespace

at::Tensor TryBinary(BinaryOp op, const at::Tensor& left, const at::Tensor& right) {
  return BinaryImpl(op, left, right, false);
}

bool TryAddInplace(at::Tensor& self, const at::Tensor& other) {
  const auto dtype = self.scalar_type();
  if ((dtype != at::kFloat && dtype != at::kBFloat16) ||
      !self.is_privateuseone() || self.device() != other.device() ||
      other.scalar_type() != dtype || self._is_zerotensor() || other._is_zerotensor() ||
      self.is_nested() || other.is_nested() || self.layout() != at::kStrided ||
      other.layout() != at::kStrided || !self.is_non_overlapping_and_dense() ||
      self.is_alias_of(other)) return false;
  return BinaryImpl(BinaryOp::Add, self, other, true).defined();
}

bool TryZeroDense(at::Tensor& output) {
  const auto device = output.device();
  const auto dtype = output.scalar_type();
  if (!OrderedTensor(output, device, dtype) || output.is_nested() || output.is_conj() ||
      output._is_zerotensor() || !output.is_non_overlapping_and_dense()) return false;
  if (dtype != at::kHalf && dtype != at::kBFloat16 && dtype != at::kFloat &&
      dtype != at::kDouble && !c10::isIntegralType(dtype, true)) return false;
  if (!output.numel()) return true;
  const c10::DeviceGuard guard(device);
  // data_ptr includes the storage offset. Dense permutations cover the same
  // byte range as a contiguous view, including a narrow of a larger allocation.
  const auto status = cudaMemsetAsync(output.mutable_data_ptr(), 0, output.nbytes(),
                                      CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA dense zero failed: ", cudaGetErrorString(status));
  return true;
}

bool TryFillScalar(at::Tensor& output, const c10::Scalar& value) {
  if (value.isIntegral(true) || value.isFloatingPoint()) {
    const auto scalar = value.toDouble();
    if (scalar == 0 && !std::signbit(scalar)) return TryZeroDense(output);
  }
  const auto device = output.device();
  if (!value.isIntegral(false) || !OrderedTensor(output, device, at::kLong) ||
      output.is_nested() || output._is_zerotensor() ||
      !output.is_non_overlapping_and_dense()) return false;
  if (!output.numel()) return true;
  const c10::DeviceGuard guard(device);
  const auto status = LaunchFillLong(output.mutable_data_ptr<int64_t>(), output.numel(),
                                     value.toLong(), CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA int64 fill failed: ", cudaGetErrorString(status));
  return true;
}

at::Tensor TryFloatEq(const at::Tensor& input, const c10::Scalar& scalar) {
  const auto device = input.device();
  if (!OrderedTensor(input, device) || input.is_nested() || input._is_zerotensor() ||
      !input.is_non_overlapping_and_dense() ||
      !(scalar.isIntegral(false) || scalar.isFloatingPoint())) return {};
  const auto value = static_cast<float>(scalar.toDouble());
  if (!std::isfinite(value)) return {};
  const c10::DeviceGuard guard(device);
  auto output = at::empty_like(input, input.options().dtype(at::kBool), c10::MemoryFormat::Preserve);
  if (!input.numel()) return output;
  const auto status = LaunchFloatEq(input.const_data_ptr(), output.mutable_data_ptr(),
                                    input.numel(), value, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA scalar equality failed: ", cudaGetErrorString(status));
  return output;
}

at::Tensor TryWhere(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other) {
  const auto device = self.device();
  if (!OrderedTensor(condition, device, at::kBool) || !OrderedTensor(self, device) ||
      !OrderedTensor(other, device)) return {};
  for (const auto* t : {&condition, &self, &other}) {
    if (t->is_nested() || t->_is_zerotensor()) return {};
  }
  const c10::DeviceGuard guard(device);
  auto result = at::empty({0}, self.options());
  auto iter = at::TensorIteratorConfig()
      .check_all_same_dtype(false)
      .add_output(result)
      .add_const_input(condition)
      .add_const_input(self)
      .add_const_input(other)
      .build();
  if (iter.numel() == 0) return iter.output();
  if (iter.ndim() > PointwiseLayout::max_dimensions || !iter.can_use_32bit_indexing()) return {};
  WhereLayout layout{};
  if (!iter.is_contiguous()) {
    layout.dimensions = iter.ndim();
    for (int d = 0; d < iter.ndim(); ++d) {
      layout.sizes[d] = static_cast<int>(iter.shape()[d]);
      for (int i = 0; i < 4; ++i) {
        const auto stride = iter.strides(i)[d] / iter.element_size(i);
        if (stride < 0 || stride > INT32_MAX) return {};
        layout.strides[i][d] = static_cast<int>(stride);
      }
    }
  }
  const auto status = LaunchWhere(iter.data_ptr(1), iter.data_ptr(2), iter.data_ptr(3),
                                  iter.data_ptr(0), iter.numel(), layout, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA where launch failed: ", cudaGetErrorString(status));
  return iter.output();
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
