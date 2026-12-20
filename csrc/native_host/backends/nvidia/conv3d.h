// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <cudnn.h>
#include <flagos.h>
#include <map>

#include "conv_benchmark.h"

namespace flagos::nvidia {
namespace {

template <class T, auto Create, auto Destroy>
struct Descriptor {
  T value{};
  Descriptor() {
    TORCH_CHECK(Create(&value) == CUDNN_STATUS_SUCCESS, "Cannot create cuDNN descriptor");
  }
  Descriptor(const Descriptor&) = delete;
  ~Descriptor() { Destroy(value); }
  operator T() const { return value; }
};

// cuDNN handles are device-specific and must not be shared between host threads.
using ConvHandle = Descriptor<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
using TensorDesc = Descriptor<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
                              cudnnDestroyTensorDescriptor>;
using FilterDesc = Descriptor<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor,
                              cudnnDestroyFilterDescriptor>;
using ConvDesc = Descriptor<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
                            cudnnDestroyConvolutionDescriptor>;

at::Tensor TryConv3d(const at::Tensor& input, const at::Tensor& weight,
                     const std::optional<at::Tensor>& bias, at::IntArrayRef stride,
                     at::IntArrayRef padding, at::IntArrayRef dilation) {
  const int rank = input.dim();
  const int spatial = rank - 2;
  if (input.scalar_type() != at::kBFloat16 || (rank != 4 && rank != 5) ||
      input.numel() > INT_MAX || weight.numel() > INT_MAX ||
      input.size(1) != weight.size(1) || stride.size() != spatial ||
      padding.size() != spatial || dilation.size() != spatial ||
      (bias && bias->defined() && (bias->dim() != 1 || bias->numel() != weight.size(0))))
    return {};
  const c10::DeviceGuard guard(input.device());
  static thread_local std::map<int, ConvHandle> handles;
  cudnnHandle_t handle = handles[input.device().index()];
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  int s[3], p[3], d[3], in[5], filter[5], out[5];
  for (int i = 0; i < spatial; ++i) {
    if (stride[i] < 1 || stride[i] > INT_MAX || padding[i] < 0 || padding[i] > INT_MAX ||
        dilation[i] < 1 || dilation[i] > INT_MAX) return {};
    s[i] = stride[i];
    p[i] = padding[i];
    d[i] = dilation[i];
  }
  for (int i = 0; i < rank; ++i) {
    in[i] = input.size(i);
    filter[i] = weight.size(i);
  }
  const bool channels_last =
      rank == 4 && (input.suggest_memory_format() == at::MemoryFormat::ChannelsLast ||
                    weight.suggest_memory_format() == at::MemoryFormat::ChannelsLast);
  const auto memory_format =
      channels_last ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
  const auto tensor_format = channels_last ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
  TensorDesc x, y;
  FilterDesc w;
  ConvDesc conv;
  if (cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS ||
      cudnnSetTensorNdDescriptorEx(x, tensor_format, CUDNN_DATA_BFLOAT16, rank, in) ||
      cudnnSetFilterNdDescriptor(w, CUDNN_DATA_BFLOAT16, tensor_format, rank, filter) ||
      cudnnSetConvolutionNdDescriptor(conv, spatial, p, s, d, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT) ||
      cudnnSetConvolutionMathType(conv, CUDNN_TENSOR_OP_MATH) ||
      cudnnGetConvolutionNdForwardOutputDim(conv, x, w, rank, out) ||
      cudnnSetTensorNdDescriptorEx(y, tensor_format, CUDNN_DATA_BFLOAT16, rank, out))
    return {};
  constexpr auto algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  size_t bytes = 0;
  if (cudnnGetConvolutionForwardWorkspaceSize(handle, x, w, conv, y, algo, &bytes) ||
      bytes > static_cast<size_t>(INT64_MAX)) return {};
  const auto a = input.contiguous(memory_format);
  const auto b = weight.contiguous(memory_format);
  std::vector<int64_t> shape(out, out + rank);
  at::Tensor result;
  bool executed = false;
#if CUDNN_MAJOR >= 9
  if (conv_benchmark::Enabled()) {
    result = at::empty(shape, input.options().memory_format(memory_format));
    executed = conv_benchmark::Execute(
        handle, stream, a, b, result, padding, stride, dilation, channels_last, bytes);
  }
#endif
  if (!executed) {
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, input.options().dtype(at::kByte));
    if (!result.defined()) result = at::empty(shape, input.options().memory_format(memory_format));
    const float alpha = 1, beta = 0;
    auto status = cudnnConvolutionForward(handle, &alpha, x, a.const_data_ptr(), w, b.const_data_ptr(),
        conv, algo, workspace.mutable_data_ptr(), bytes, &beta, y, result.mutable_data_ptr());
    if (status == CUDNN_STATUS_NOT_SUPPORTED) return {};
    TORCH_CHECK(status == CUDNN_STATUS_SUCCESS, "cuDNN Conv3d: ", cudnnGetErrorString(status));
  }
  if (bias && bias->defined()) {
    std::vector<int64_t> broadcast(rank, 1);
    broadcast[1] = out[1];
    result.add_(bias->reshape(broadcast));
  }
  return result;
}
}  // namespace
}  // namespace flagos::nvidia
