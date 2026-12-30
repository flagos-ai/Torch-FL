#!/usr/bin/env python3
# Copyright (c) 2026, BAAI. All rights reserved.
"""Generate the Biren SUPA kernels and registration snippet."""

from pathlib import Path
import sys

from codegen_ops import schema_to_cpp_name

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "csrc/aten/backends/biren/generated"

OPS = {
    "_softmax": ("softmax", None),
    "add.Tensor": ("binary", None),
    "mul.Tensor": ("binary", None),
    "addmm": ("gemm", "sublasSgemm"),
    "neg": ("unary_scale", "sublasSscal"),
    "mm": ("gemm", "sublasSgemm"),
    "bmm": ("gemm", "sublasSgemmStridedBatched"),
    "gelu": ("gelu", None),
    "native_layer_norm": ("layer_norm", None),
    "sigmoid": ("activation", "SUDNN_ACTIVATION_SIGMOID"),
    "sigmoid_backward": ("activation_backward", "SUDNN_ACTIVATION_SIGMOID"),
    "silu": ("activation", "SUDNN_ACTIVATION_SWISH"),
    "silu_backward": ("activation_backward", "SUDNN_ACTIVATION_SWISH"),
    "tanh": ("activation", "SUDNN_ACTIVATION_TANH"),
    "tanh_backward": ("activation_backward", "SUDNN_ACTIVATION_TANH"),
}

GEMM = {
    "mm": {
        "rank": "2",
        "empty_batch": "",
        "batch_check": "",
        "batch_dim": "",
        "batch_oversize": "",
        "output_shape": "m64, n64",
        "batch_strides": "",
        "call": """\
sublasSgemm(
          handle.get(),
          opB,
          opA,
          n,
          m,
          k,
          &alpha,
          B.data_ptr<float>(),
          ldb,
          A.data_ptr<float>(),
          lda,
          &beta,
          out.data_ptr<float>(),
          n)""",
    },
    "bmm": {
        "rank": "3",
        "empty_batch": " || batch64 == 0",
        "batch_check": (
            "  TORCH_CHECK(\n"
            "      self.size(0) == other.size(0),\n"
            '      "bmm: expected matching batch dimensions");\n'
        ),
        "batch_dim": "  const int64_t batch64 = self.size(0);\n",
        "batch_oversize": " || batch64 > INT_MAX",
        "output_shape": "batch64, m64, n64",
        "batch_strides": (
            "  const int batchCount = static_cast<int>(batch64);\n"
            "  const int64_t strideB = n64 * k64;\n"
            "  const int64_t strideA = m64 * k64;\n"
            "  const int64_t strideOut = n64 * m64;\n"
        ),
        "call": """\
sublasSgemmStridedBatched(
          handle.get(),
          opB,
          opA,
          n,
          m,
          k,
          &alpha,
          B.data_ptr<float>(),
          ldb,
          strideB,
          A.data_ptr<float>(),
          lda,
          strideA,
          &beta,
          out.data_ptr<float>(),
          n,
          strideOut,
          batchCount)""",
    },
}

DEVICE_CAST = """\
#include <supa.h>
#include <device/supa_fp16.h>
#include <device/supa_bf16.h>
#include <cstdint>

namespace at::native::flagos::biren {
namespace {

template <typename Out, typename In>
__device__ inline Out convert_value(In value) {
  return static_cast<Out>(value);
}

// The SDK's float-to-bfloat16 conversion truncates. Match PyTorch's
// round-to-nearest-even and preserve NaNs when the payload is in the low bits.
template <>
__device__ inline bfloat16 convert_value<bfloat16, float>(float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  uint16_t hi = (bits & 0x7fffffffU) > 0x7f800000U
      ? 0x7fc0U
      : (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
  bfloat16 result;
  __builtin_memcpy(&result, &hi, sizeof(hi));
  return result;
}

template <typename Out, typename In>
__global__ void Convert(Out* output, const In* input, int64_t n) {
  for (int64_t i = block_idx.x * block_dim.x + thread_idx.x; i < n;
       i += block_dim.x * grid_dim.x) {
    output[i] = convert_value<Out>(input[i]);
  }
}

template <typename T>
void Launch(void* output, const void* input, int64_t n, bool to_float,
            suStream_t stream) {
  constexpr int threads = 256;
  const int blocks = n > 4096 * threads ? 4096 : (n + threads - 1) / threads;
  if (to_float) {
    suLaunchKernel(Convert<float, T>, blocks, threads, 0, stream,
                   static_cast<float*>(output), static_cast<const T*>(input), n);
  } else {
    suLaunchKernel(Convert<T, float>, blocks, threads, 0, stream,
                   static_cast<T*>(output), static_cast<const float*>(input), n);
  }
}

}  // namespace

suError_t Cast(void* output, const void* input, int64_t n, bool bf16,
               bool to_float, suStream_t stream) {
  if (n == 0) return suSuccess;
  if (bf16) {
    Launch<bfloat16>(output, input, n, to_float, stream);
  } else {
    Launch<float16>(output, input, n, to_float, stream);
  }
  return suGetLastError();
}

__global__ void Pointwise(float* out, const float* a, const float* b,
                          float scalar_a, float scalar_b, float alpha,
                          bool multiply, int64_t count) {
  for (int64_t i = block_idx.x * block_dim.x + thread_idx.x; i < count;
       i += block_dim.x * grid_dim.x) {
    const float x = a ? a[i] : scalar_a;
    const float y = b ? b[i] : scalar_b;
    out[i] = multiply ? x * y : x + alpha * y;
  }
}

suError_t Binary(float* out, const float* a, const float* b,
                 float scalar_a, float scalar_b, float alpha, bool multiply,
                 int64_t count, suStream_t stream) {
  if (count == 0) return suSuccess;
  constexpr int threads = 256;
  const int blocks = count > 4096 * threads ? 4096 : (count + threads - 1) / threads;
  suLaunchKernel(Pointwise, blocks, threads, 0, stream, out, a, b,
                 scalar_a, scalar_b, alpha, multiply, count);
  return suGetLastError();
}

struct Layout {
  int64_t sizes[8];
  int64_t strides[8];
  int rank;
  int width;
};

__global__ void Gather(unsigned char* dst, const unsigned char* src,
                       int64_t count, Layout layout) {
  for (int64_t i = block_idx.x * block_dim.x + thread_idx.x; i < count;
       i += block_dim.x * grid_dim.x) {
    int64_t offset = 0;
    int64_t index = i;
    for (int d = layout.rank - 1; d >= 0; --d) {
      offset += (index % layout.sizes[d]) * layout.strides[d];
      index /= layout.sizes[d];
    }
    for (int j = 0; j < layout.width; ++j) {
      dst[i * layout.width + j] = src[offset * layout.width + j];
    }
  }
}

suError_t GatherDense(void* dst, const void* src, int64_t count, int rank,
                      const int64_t* sizes, const int64_t* strides,
                      int width, suStream_t stream) {
  if (count == 0) return suSuccess;
  Layout layout{};
  layout.rank = rank;
  layout.width = width;
  for (int d = 0; d < rank; ++d) {
    layout.sizes[d] = sizes[d];
    layout.strides[d] = strides[d];
  }
  constexpr int threads = 256;
  const int blocks = count > 4096 * threads ? 4096 : (count + threads - 1) / threads;
  suLaunchKernel(Gather, blocks, threads, 0, stream,
                 static_cast<unsigned char*>(dst),
                 static_cast<const unsigned char*>(src), count, layout);
  return suGetLastError();
}

namespace {

__global__ void SoftmaxRows(float* out, const float* input, int64_t rows,
                            int64_t dim_size, int64_t inner) {
  const int64_t step = static_cast<int64_t>(block_dim.x) * grid_dim.x;
  for (int64_t row = static_cast<int64_t>(block_idx.x) * block_dim.x +
           thread_idx.x; row < rows; row += step) {
    const int64_t outer_index = row / inner;
    const int64_t inner_index = row % inner;
    const int64_t base = (outer_index * dim_size) * inner + inner_index;
    float max_value = input[base];
    for (int64_t d = 0; d < dim_size; ++d) {
      const float value = input[base + d * inner];
      if (value > max_value) max_value = value;
    }
    float sum = 0.0f;
    float error = 0.0f;
    for (int64_t d = 0; d < dim_size; ++d) {
      const float value = expf(input[base + d * inner] - max_value);
      out[base + d * inner] = value;
      // Kahan summation retains the small terms after a dominant logit.
      const float adjusted = value - error;
      const float next = sum + adjusted;
      error = (next - sum) - adjusted;
      sum = next;
    }
    const float inv_sum = 1.0f / sum;
    for (int64_t d = 0; d < dim_size; ++d) {
      out[base + d * inner] *= inv_sum;
    }
  }
}

__global__ void GeluElements(float* out, const float* input, int64_t count,
                             bool tanh_mode) {
  const int64_t step = static_cast<int64_t>(block_dim.x) * grid_dim.x;
  for (int64_t i = static_cast<int64_t>(block_idx.x) * block_dim.x +
           thread_idx.x; i < count; i += step) {
    const float x = input[i];
    float value;
    if (tanh_mode) {
      const float inner =
          0.7978845608028654f * (x + 0.044715f * (x * x * x));
      value = 0.5f * x * (1.0f + tanhf(inner));
    } else {
      value = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
    }
    out[i] = value;
  }
}

struct Moments {
  int64_t n = 0;
  float mean = 0.f;
  float m2 = 0.f;

  __device__ void Add(float x) {
    const float delta = x - mean;
    mean = fmaf(delta, 1.f / static_cast<float>(++n), mean);
    m2 = fmaf(delta, x - mean, m2);
  }

  __device__ void Merge(const Moments& other) {
    if (!other.n) return;
    const float delta = other.mean - mean;
    const float ratio = static_cast<float>(other.n) / static_cast<float>(n + other.n);
    m2 = fmaf(delta * static_cast<float>(n), ratio * delta, m2 + other.m2);
    mean = fmaf(delta, ratio, mean);
    n += other.n;
  }
};

// Match the FP32 reference's eight accumulators and 16-vector chunks.
// With nearly constant inputs a one-ulp difference in mean is amplified
// by the reciprocal standard deviation. Fold partial chunks first.
__device__ Moments RowMoments(const float* input, int64_t cols) {
  constexpr int lanes = 8;
  constexpr int chunk = 16;
  const int64_t vectors = cols / lanes;
  Moments result;
  for (int64_t i = vectors * lanes; i < cols; ++i) result.Add(input[i]);
  for (int lane = 0; lane < lanes && vectors; ++lane) {
    // Bound scratch space for large normalized dimensions.
    constexpr int levels = 8;
    Moments stack[levels];
    for (int64_t first = 0; first < vectors; first += chunk) {
      Moments part;
      for (int j = 0; j < chunk && first + j < vectors; ++j) {
        part.Add(input[(first + j) * lanes + lane]);
      }
      int level = 0;
      while (level < levels - 1 && stack[level].n) {
        stack[level].Merge(part);
        part = stack[level];
        stack[level++] = Moments{};
      }
      stack[level].Merge(part);
    }
    for (int i = 1; i < levels; ++i) stack[0].Merge(stack[i]);
    result.Merge(stack[0]);
  }
  return result;
}

__global__ void LayerNormRows(float* out, float* mean_out, float* rstd_out,
                              const float* input, const float* weight,
                              const float* bias, int64_t rows, int64_t cols,
                              float eps) {
  const int64_t step = static_cast<int64_t>(block_dim.x) * grid_dim.x;
  for (int64_t row = static_cast<int64_t>(block_idx.x) * block_dim.x +
           thread_idx.x; row < rows; row += step) {
    const auto moments = cols ? RowMoments(input + row * cols, cols) : Moments{};
    const float mean = moments.mean;
    const float rstd = cols
        ? 1.f / sqrtf(moments.m2 / static_cast<float>(cols) + eps)
        : __builtin_nanf("");
    mean_out[row] = mean;
    rstd_out[row] = rstd;
    for (int64_t c = 0; c < cols; ++c) {
      const int64_t offset = row * cols + c;
      float value = (input[offset] - mean) * rstd;
      if (weight) value *= weight[c];
      if (bias) value += bias[c];
      out[offset] = value;
    }
  }
}

}  // namespace

suError_t Softmax(float* out, const float* input, int64_t outer, int64_t inner,
                  int64_t dim_size, suStream_t stream) {
  const int64_t rows = outer * inner;
  if (rows == 0 || dim_size == 0) return suSuccess;
  constexpr int threads = 256;
  const int blocks = rows > 4096 * threads
      ? 4096
      : static_cast<int>((rows + threads - 1) / threads);
  suLaunchKernel(SoftmaxRows, blocks, threads, 0, stream, out, input, rows,
                 dim_size, inner);
  return suGetLastError();
}

suError_t Gelu(float* out, const float* input, int64_t count, bool tanh_mode,
               suStream_t stream) {
  if (count == 0) return suSuccess;
  constexpr int threads = 256;
  const int blocks = count > 4096 * threads
      ? 4096
      : static_cast<int>((count + threads - 1) / threads);
  suLaunchKernel(GeluElements, blocks, threads, 0, stream, out, input, count,
                 tanh_mode);
  return suGetLastError();
}

suError_t LayerNorm(float* out, float* mean, float* rstd, const float* input,
                    const float* weight, const float* bias, int64_t rows,
                    int64_t cols, float eps, suStream_t stream) {
  if (rows == 0) return suSuccess;
  constexpr int threads = 256;
  const int blocks = rows > 4096 * threads
      ? 4096
      : static_cast<int>((rows + threads - 1) / threads);
  suLaunchKernel(LayerNormRows, blocks, threads, 0, stream, out, mean, rstd,
                 input, weight, bias, rows, cols, eps);
  return suGetLastError();
}

}  // namespace at::native::flagos::biren
"""

COPY_HEADER = """\
#pragma once

#include <ATen/core/Tensor.h>

namespace at::native::flagos::biren {

at::Tensor DtypeCast(const at::Tensor& input, at::ScalarType dtype);
bool TryCopy(const at::Tensor& src, const at::Tensor& dst);

}  // namespace at::native::flagos::biren
"""

CAST_HELPERS = """\
namespace biren {

suError_t Cast(void* output, const void* input, int64_t n, bool bf16,
               bool to_float, suStream_t stream);

bool Supported(at::ScalarType dtype) {
  return dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16;
}

void CastInto(const at::Tensor& input, const at::Tensor& output) {
  const auto dtype = output.scalar_type();
  const auto stream = GetCurrentStreamForDevice(input.get_device());
  const bool bf16 = input.scalar_type() == at::kBFloat16 || dtype == at::kBFloat16;
  const auto status = Cast(output.data_ptr(), input.const_data_ptr(), input.numel(),
                           bf16, dtype == at::kFloat,
                           reinterpret_cast<suStream_t>(stream));
  TORCH_CHECK(status == suSuccess, "Biren cast failed: ", suGetErrorString(status));
}

// Input storage is dense. For transposed matrices BLAS interprets the flat
// buffer with the original transpose flag and leading dimension.
at::Tensor ConvertDense(const at::Tensor& input, at::ScalarType dtype) {
  if (input.scalar_type() == dtype) return input;
  auto output = at::empty(input.sizes(), input.options().dtype(dtype));
  CastInto(input, output);
  return output;
}

at::Tensor Activation(const at::Tensor& self, sudnnActivationMode_t mode,
                      const at::Tensor& grad = {}) {
  if (self.numel() == 0) return at::empty(self.sizes(), self.options());
  // suDNN Eager 1.8 rejects Half. Its BF16 rounding also changes SiLU and
  // gradients derived from saved sigmoid and tanh outputs.
  auto input = ConvertDense(self.contiguous(), at::kFloat);
  auto out = at::empty(self.sizes(), input.options());
  auto stream = reinterpret_cast<suStream_t>(GetCurrentStreamForDevice(self.get_device()));
  TORCH_CHECK(stream != nullptr, "Missing current Biren stream");
  ActivationResources resources;
  resources.Init(stream, SUDNN_TENSOR_DATATYPE_FP32, static_cast<int>(self.numel()), mode);
  // Even with beta=0, a NaN in recycled output storage contaminates the result.
  const auto status = suMemsetAsync(out.data_ptr(), 0, out.nbytes(), stream);
  TORCH_CHECK(status == suSuccess, "suMemsetAsync failed: ", suGetErrorString(status));
  const float alpha = 1.f, beta = 0.f;
  const auto desc = resources.tensor;
  const auto* data = input.const_data_ptr();
  if (grad.defined()) {
    auto dy = ConvertDense(grad.contiguous(), at::kFloat);
    // suDNN 1.8 reads only y for sigmoid/tanh and only x for SiLU.
    // ATen saves that one tensor, so both read-only slots can share it.
    CheckDnn(sudnnActivationBackward(resources.handle, resources.activation,
                                     &alpha, desc, data, desc, dy.const_data_ptr(),
                                     desc, data, &beta, desc, out.data_ptr()),
             "sudnnActivationBackward");
  } else {
    CheckDnn(sudnnActivationForward(resources.handle, resources.activation,
                                    &alpha, desc, data, &beta, desc, out.data_ptr()),
             "sudnnActivationForward");
  }
  return ConvertDense(out, self.scalar_type());
}

suError_t Binary(float* out, const float* a, const float* b,
                 float scalar_a, float scalar_b, float alpha, bool multiply,
                 int64_t count, suStream_t stream);

at::Tensor Pointwise(const at::Tensor& a, const at::Tensor& b,
                     at::ScalarType dtype, float alpha, bool multiply) {
  const auto& device_tensor = a.is_cpu() ? b : a;
  c10::DeviceGuard guard(device_tensor.device());
  const auto sizes = at::infer_size(a.sizes(), b.sizes());
  auto out = at::empty(sizes, device_tensor.options().dtype(at::kFloat));
  if (!out.numel()) return ConvertDense(out, dtype);
  auto dense = [&](const at::Tensor& t) {
    if (t.is_cpu()) return at::Tensor();
    if (!multiply && t.dim() == 0 && dtype != at::kFloat &&
        t.scalar_type() != dtype) {
      auto rounded = ConvertDense(ConvertDense(t, at::kFloat), dtype);
      return ConvertDense(rounded.expand(sizes).contiguous(), at::kFloat);
    }
    return ConvertDense(t.expand(sizes).contiguous(), at::kFloat);
  };
  auto x = dense(a);
  auto y = dense(b);
  // Add rounds scalar operands and alpha to the result dtype. Multiplication
  // keeps the scalar at opmath precision until the final store.
  auto round_scalar = [&](float value) -> float {
    if (!multiply && dtype == at::kHalf) return static_cast<at::Half>(value);
    if (!multiply && dtype == at::kBFloat16) return static_cast<at::BFloat16>(value);
    return value;
  };
  auto scalar = [&](const at::Tensor& t) {
    return t.is_cpu() ? round_scalar(t.item<float>()) : 0.f;
  };
  auto stream = GetCurrentStreamForDevice(device_tensor.get_device());
  const auto status = Binary(
      out.data_ptr<float>(), x.defined() ? x.const_data_ptr<float>() : nullptr,
      y.defined() ? y.const_data_ptr<float>() : nullptr, scalar(a), scalar(b),
      round_scalar(alpha), multiply, out.numel(), reinterpret_cast<suStream_t>(stream));
  TORCH_CHECK(status == suSuccess, "Biren pointwise failed: ", suGetErrorString(status));
  return ConvertDense(out, dtype);
}

suError_t GatherDense(void* dst, const void* src, int64_t count, int rank,
                      const int64_t* sizes, const int64_t* strides,
                      int width, suStream_t stream);

bool CanCast(at::ScalarType from, at::ScalarType to) {
  return Supported(from) && Supported(to) && ((from == at::kFloat) != (to == at::kFloat));
}

at::Tensor DtypeCast(const at::Tensor& input, at::ScalarType dtype) {
  if (!CanCast(input.scalar_type(), dtype) || !input.is_contiguous() ||
      input.is_conj() || input.is_neg()) {
    return {};
  }
  c10::DeviceGuard guard(input.device());
  return ConvertDense(input, dtype);
}

bool TryCopy(const at::Tensor& src, const at::Tensor& dst) {
  if (src.device() != dst.device() || !src.sizes().equals(dst.sizes()) ||
      !dst.is_contiguous() || src.is_alias_of(dst) || src.is_conj() ||
      dst.is_conj() || src.is_neg() || dst.is_neg()) {
    return false;
  }
  c10::DeviceGuard guard(src.device());
  if (src.scalar_type() != dst.scalar_type()) {
    if (!src.is_contiguous() || !CanCast(src.scalar_type(), dst.scalar_type())) {
      return false;
    }
    CastInto(src, dst);
    return true;
  }
  if (src.dim() > 8) return false;
  const auto stream = GetCurrentStreamForDevice(src.get_device());
  const auto status = GatherDense(
      dst.data_ptr(), src.const_data_ptr(), src.numel(), src.dim(),
      src.sizes().data(), src.strides().data(), src.element_size(),
      reinterpret_cast<suStream_t>(stream));
  TORCH_CHECK(status == suSuccess, "Biren gather failed: ", suGetErrorString(status));
  return true;
}

suError_t Softmax(float* out, const float* input, int64_t outer, int64_t inner,
                  int64_t dim_size, suStream_t stream);

suError_t Gelu(float* out, const float* input, int64_t count, bool tanh_mode,
               suStream_t stream);

suError_t LayerNorm(float* out, float* mean, float* rstd, const float* input,
                    const float* weight, const float* bias, int64_t rows,
                    int64_t cols, float eps, suStream_t stream);

at::Tensor LayerNormParam(const at::Tensor& input, const at::Tensor& param) {
  if (!param.defined()) return {};
  TORCH_CHECK(param.device() == input.device(),
              "native_layer_norm: expected parameters on the input device");
  TORCH_CHECK(param.scalar_type() == input.scalar_type() ||
                  param.scalar_type() == at::kFloat,
              "native_layer_norm: parameter dtype must match input or be Float");
  return ConvertDense(param.contiguous(), at::kFloat);
}

}  // namespace biren
"""

GEMM_INIT = """\
  if (m64 == 0 || n64 == 0 || k64 == 0{empty_batch}) {{
    auto out = at::empty({{{output_shape}}}, options);
    if (!out.numel()) return out;
    TORCH_CHECK(
        ::Memset(out.data_ptr(), 0, out.nbytes()) == Success,
        "{op}: failed to zero output for k == 0");
    return out;
  }}
  auto out = at::empty({{{output_shape}}}, options.dtype(at::kFloat));
"""

ADDMM_INIT = """\
  TORCH_CHECK(bias.device() == self.device(), "addmm: bias must be on the same device");
  TORCH_CHECK(bias.scalar_type() == self.scalar_type(), "addmm: bias dtype mismatch");
  const auto expanded = bias.expand({m64, n64});
  const float alpha = product_scale.toFloat();
  const float beta = bias_scale.toFloat();
  if (!m64 || !n64) return at::empty({m64, n64}, options);
  // beta == 0 must not read NaNs from the bias. Never modify bias storage.
  auto out = beta == 0.f
      ? at::empty({m64, n64}, options.dtype(at::kFloat))
      : (self.scalar_type() == at::kFloat
          ? expanded.clone(at::MemoryFormat::Contiguous)
          : biren::ConvertDense(expanded.contiguous(), at::kFloat));
  if (!k64 || alpha == 0.f) {
    if (beta == 0.f) {
      TORCH_CHECK(::Memset(out.data_ptr(), 0, out.nbytes()) == Success,
                  "addmm: failed to zero output");
    } else if (beta != 1.f) {
      auto stream = GetCurrentStreamForDevice(self.get_device());
      const auto status = biren::Binary(
          out.data_ptr<float>(), out.const_data_ptr<float>(), nullptr, 0.f,
          beta, 1.f, true, out.numel(), reinterpret_cast<suStream_t>(stream));
      TORCH_CHECK(status == suSuccess, "addmm: bias scaling failed");
    }
    return biren::ConvertDense(out, self.scalar_type());
  }
"""

CATEGORIES = {
    "activation": """\
  c10::DeviceGuard guard(self.device());
  if (!biren::Supported(self.scalar_type()) || self.numel() > INT_MAX) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{schema}>::call(self);
  }}
  return biren::Activation(self, {mode});""",
    "activation_backward": """\
  c10::DeviceGuard guard(grad.device());
  if (biren::Supported(grad.scalar_type()) && grad.scalar_type() == saved.scalar_type()) {{
    const auto sizes = at::infer_size(grad.sizes(), saved.sizes());
    auto dy = grad.expand(sizes);
    if (dy.numel() <= INT_MAX) {{
      return biren::Activation(saved.expand(sizes), {mode}, dy);
    }}
  }}
  return at::native::call_fallback_fn<
      &at::native::flagos::cpu_fallback, at::_ops::{schema}>::call({args});""",
    "binary": """\
  const auto dtype = at::result_type(self, other);
  auto eligible = [](const at::Tensor& t) {{
    return t.is_cpu() ? t.dim() == 0 && !t.is_complex()
                      : t.is_privateuseone() && biren::Supported(t.scalar_type());
  }};
  if (!biren::Supported(dtype) || !eligible(self) || !eligible(other) ||
      (self.is_cpu() && other.is_cpu())) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{schema}>::call({args});
  }}
  TORCH_CHECK(self.is_cpu() || other.is_cpu() || self.device() == other.device(),
              "{op}: expected both tensors on the same device");
{alpha_check}  return biren::Pointwise(self, other, dtype, {alpha}, {multiply});""",
    "unary_scale": """\
  c10::DeviceGuard guard(self.device());
  const auto numel = self.numel();
  if (!biren::Supported(self.scalar_type()) || numel > INT_MAX) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{op}>::call(self);
  }}
  if (numel == 0) return at::empty(self.sizes(), self.options());
  auto out = self.scalar_type() == at::kFloat
      ? self.clone(at::MemoryFormat::Contiguous)
      : biren::ConvertDense(self.contiguous(), at::kFloat);
  const int n = static_cast<int>(numel);
  biren::BlasHandle handle(self.get_device());
  const float alpha = -1.0f;
  biren::Check(
      {blas}(handle.get(), n, &alpha, out.data_ptr<float>(), 1),
      "{blas}");
  return biren::ConvertDense(out, self.scalar_type());""",
    "gemm": """\
  TORCH_CHECK(
      self.device() == other.device(),
      "{op}: expected self and other to be on the same device");
  TORCH_CHECK(
      self.dim() == {rank} && other.dim() == {rank},
      "{op}: expected both tensors to be {rank}D");
  TORCH_CHECK(
      self.scalar_type() == other.scalar_type(),
      "{op}: expected self and other to have the same dtype");
{batch_check}  TORCH_CHECK(
      self.size(-1) == other.size(-2),
      "{op}: expected self.size(-1) == other.size(-2)");
  c10::DeviceGuard guard(self.device());
  const int64_t m64 = self.size(-2);
  const int64_t k64 = self.size(-1);
  const int64_t n64 = other.size(-1);
{batch_dim}  if (!biren::Supported(self.scalar_type()) ||
      m64 > INT_MAX || k64 > INT_MAX || n64 > INT_MAX{batch_oversize}) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{schema}>::call({args});
  }}
  const auto options = self.options();
{initialization}  const bool self_t = self.transpose(-2, -1).is_contiguous();
  const bool other_t = other.transpose(-2, -1).is_contiguous();
  const auto A = biren::ConvertDense(self_t ? self : self.contiguous(), at::kFloat);
  const auto B = biren::ConvertDense(other_t ? other : other.contiguous(), at::kFloat);
  const int m = static_cast<int>(m64);
  const int k = static_cast<int>(k64);
  const int n = static_cast<int>(n64);
  const auto opA = self_t ? SUBLAS_OP_T : SUBLAS_OP_N;
  const auto opB = other_t ? SUBLAS_OP_T : SUBLAS_OP_N;
  const int lda =
      static_cast<int>(self_t ? self.size(-2) : self.size(-1));
  const int ldb =
      static_cast<int>(other_t ? other.size(-2) : other.size(-1));
{batch_strides}{default_scales}  biren::BlasHandle handle(self.get_device());
  biren::Check(
      {call},
      "{blas}");
  return biren::ConvertDense(out, self.scalar_type());""",
    "softmax": """\
  const auto axis = at::maybe_wrap_dim(dim, self.dim());
  TORCH_CHECK(
      !half_to_float || self.scalar_type() == at::kHalf,
      "Softmax with half_to_float expects self to be Half");
  c10::DeviceGuard guard(self.device());
  if (!biren::Supported(self.scalar_type())) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{schema}>::call(self, dim, half_to_float);
  }}
  const auto out_dtype = half_to_float ? at::kFloat : self.scalar_type();
  if (self.numel() == 0) {{
    return at::empty(self.sizes(), self.options().dtype(out_dtype));
  }}
  auto input = biren::ConvertDense(self.contiguous(), at::kFloat);
  auto out = at::empty(self.sizes(), self.options().dtype(at::kFloat));
  const int64_t dim_size = self.dim() ? self.size(axis) : 1;
  const int64_t inner = self.dim() ? c10::multiply_integers(self.sizes().slice(axis + 1)) : 1;
  const int64_t outer = self.numel() / dim_size / inner;
  const auto stream = GetCurrentStreamForDevice(self.get_device());
  const auto status = biren::Softmax(
      out.data_ptr<float>(), input.const_data_ptr<float>(), outer, inner,
      dim_size, reinterpret_cast<suStream_t>(stream));
  TORCH_CHECK(status == suSuccess, "_softmax failed: ", suGetErrorString(status));
  return biren::ConvertDense(out, out_dtype);""",
    "gelu": """\
  TORCH_CHECK(
      approximate == "none" || approximate == "tanh",
      "approximate argument must be either none or tanh");
  c10::DeviceGuard guard(self.device());
  if (!biren::Supported(self.scalar_type())) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{schema}>::call(self, approximate);
  }}
  if (self.numel() == 0) return at::empty(self.sizes(), self.options());
  auto input = biren::ConvertDense(self.contiguous(), at::kFloat);
  auto out = at::empty(self.sizes(), self.options().dtype(at::kFloat));
  const auto stream = GetCurrentStreamForDevice(self.get_device());
  const auto status = biren::Gelu(
      out.data_ptr<float>(), input.const_data_ptr<float>(), self.numel(),
      approximate == "tanh", reinterpret_cast<suStream_t>(stream));
  TORCH_CHECK(status == suSuccess, "gelu failed: ", suGetErrorString(status));
  return biren::ConvertDense(out, self.scalar_type());""",
    "layer_norm": """\
  c10::DeviceGuard guard(self.device());
  if (!biren::Supported(self.scalar_type())) {{
    return at::native::call_fallback_fn<
        &at::native::flagos::cpu_fallback,
        at::_ops::{schema}>::call(
        self, normalized_shape, weight, bias, eps);
  }}
  const auto w = weight.value_or(at::Tensor());
  const auto b = bias.value_or(at::Tensor());
  const auto [rows, cols] = at::native::_check_layer_norm_inputs(
      self, normalized_shape, w, b);
  TORCH_CHECK(!w.defined() || !b.defined() || w.scalar_type() == b.scalar_type(),
              "native_layer_norm: weight and bias must have the same dtype");
  const auto stats_dtype = w.defined() ? w.scalar_type()
      : (b.defined() ? b.scalar_type() : self.scalar_type());
  auto stats_shape = self.sizes().vec();
  std::fill(stats_shape.end() - normalized_shape.size(), stats_shape.end(), 1);
  const auto options = self.options().dtype(at::kFloat);
  auto out = at::empty(self.sizes(), options);
  auto mean = at::empty(stats_shape, options);
  auto rstd = at::empty(stats_shape, options);
  auto input = biren::ConvertDense(self.contiguous(), at::kFloat);
  auto weight_float = biren::LayerNormParam(self, w);
  auto bias_float = biren::LayerNormParam(self, b);
  if (rows > 0) {{
    const auto stream = GetCurrentStreamForDevice(self.get_device());
    const auto status = biren::LayerNorm(
        out.data_ptr<float>(), mean.data_ptr<float>(),
        rstd.data_ptr<float>(), input.const_data_ptr<float>(),
        weight_float.defined() ? weight_float.const_data_ptr<float>() : nullptr,
        bias_float.defined() ? bias_float.const_data_ptr<float>() : nullptr,
        rows, cols, static_cast<float>(eps),
        reinterpret_cast<suStream_t>(stream));
    TORCH_CHECK(
        status == suSuccess,
        "native_layer_norm failed: ", suGetErrorString(status));
  }}
  return std::make_tuple(
      biren::ConvertDense(out, self.scalar_type()),
      biren::ConvertDense(mean, stats_dtype),
      biren::ConvertDense(rstd, stats_dtype));""",
}

# Check before route selection so an unsupported dtype cannot turn an
# invalid mixed-device call into a successful CPU fallback.
DEVICE_CHECKS = {
    "activation_backward": """\
  TORCH_CHECK(grad.device() == saved.device(),
              "Expected all tensors to be on the same device, but found ",
              grad.device(), " and ", saved.device());
""",
    "binary": """\
  TORCH_CHECK(
      self.device() == other.device() || (self.is_cpu() && self.dim() == 0) ||
          (other.is_cpu() && other.dim() == 0),
      "Expected all tensors to be on the same device, but found ",
      self.device(), " and ", other.device());
""",
    "addmm": """\
  TORCH_CHECK(
      self.device() == other.device() && self.device() == bias.device(),
      "addmm: Expected all tensors to be on the same device, but found ",
      bias.device(), ", ", self.device(), " and ", other.device());
""",
    "layer_norm": """\
  TORCH_CHECK(
      (!weight || !weight->defined() || weight->device() == self.device()) &&
          (!bias || !bias->defined() || bias->device() == self.device()),
      "native_layer_norm: Expected all tensors to be on the same device as ",
      "the input (", self.device(), ")");
""",
}


def render():
    funcs = []
    registrations = []
    for op in sorted(OPS):
        category, target = OPS[op]
        fn_type, dispatcher = schema_to_cpp_name(op)
        stem = fn_type[:-2] if fn_type.endswith("Fn") else fn_type
        impl = f"Biren{stem}"
        schema = op.replace(".", "_")
        fmt = {"op": op, "blas": target, "schema": schema}
        if category in ("activation", "activation_backward"):
            fmt["mode"] = target
        signature = "const at::Tensor& self"
        args = "self"
        return_type = "at::Tensor"
        if category in ("gemm", "binary"):
            signature += ", const at::Tensor& other"
            args += ", other"
        elif category == "activation_backward":
            signature = "const at::Tensor& grad, const at::Tensor& saved"
            args = "grad, saved"
        elif category == "softmax":
            signature += ", int64_t dim, bool half_to_float"
            args += ", dim, half_to_float"
        elif category == "gelu":
            signature += ", c10::string_view approximate"
            args += ", approximate"
        elif category == "layer_norm":
            signature += (
                ", at::IntArrayRef normalized_shape, "
                "const std::optional<at::Tensor>& weight, "
                "const std::optional<at::Tensor>& bias, double eps"
            )
            args += ", normalized_shape, weight, bias, eps"
            return_type = "std::tuple<at::Tensor, at::Tensor, at::Tensor>"
        if category == "gemm":
            fmt.update(GEMM["mm" if op == "addmm" else op])
            if op == "addmm":
                signature = (
                    "const at::Tensor& bias, "
                    + signature
                    + ", const at::Scalar& bias_scale, const at::Scalar& product_scale"
                )
                args = "bias, self, other, bias_scale, product_scale"
                fmt.update(initialization=ADDMM_INIT, default_scales="")
            else:
                fmt.update(
                    initialization=GEMM_INIT.format(**fmt),
                    default_scales="  float alpha = 1.0f;\n  float beta = 0.0f;\n",
                )
        elif category == "binary":
            if op == "add.Tensor":
                signature += ", const at::Scalar& alpha"
                args += ", alpha"
                fmt.update(
                    alpha_check="  at::native::alpha_check(dtype, alpha);\n",
                    alpha="alpha.toFloat()",
                    multiply="false",
                )
            else:
                fmt.update(alpha_check="", alpha="1.f", multiply="true")
        body = CATEGORIES[category].format(**fmt, args=args)
        funcs.append(
            f"{return_type} {impl}({signature}) {{\n{body}\n}}\n\n"
            f"REGISTER_IMPL_TO_DISPATCHER("
            f"{fn_type}, {dispatcher}, Backend::kBiren, {impl});"
        )
        registrations.append(
            f'm.impl("{op}", []({signature}) {{\n'
            f"{DEVICE_CHECKS.get(op, DEVICE_CHECKS.get(category, ''))}"
            f"  return at::native::flagos::{dispatcher}.DispatchWithFallback(\n"
            f"      []({signature}) {{\n"
            f"        return at::native::call_fallback_fn<\n"
            f"            &at::native::flagos::cpu_fallback, at::_ops::{schema}>::call({args});\n"
            f"      }}, {args});\n"
            "});\n"
        )

    op_headers = "".join(
        f"#include <ATen/ops/{op}.h>\n#include <ATen/ops/{op}_ops.h>\n"
        for op in sorted({name.split(".")[0] for name in OPS})
    )
    banner = (
        "// Copyright (c) 2026, BAAI. All rights reserved.\n"
        "// @generated by scripts/codegen/codegen_biren.py\n"
        "\n"
    )
    cc = (
        banner + '#include "aten/generated/ops.h"\n'
        '#include "aten/backends/biren/op_api_common.h"\n'
        '#include "aten/backends/biren/generated/biren_copy.h"\n'
        '#include "aten/fallback.h"\n'
        "\n"
        "#include <ATen/ATen.h>\n"
        "#include <ATen/ExpandUtils.h>\n"
        "#include <ATen/native/BinaryOps.h>\n"
        "#include <ATen/native/CPUFallback.h>\n"
        "#include <ATen/native/layer_norm.h>\n"
        f"{op_headers}"
        "#include <c10/core/DeviceGuard.h>\n"
        "#include <c10/util/accumulate.h>\n"
        "#include <algorithm>\n"
        "#include <climits>\n"
        "#include <cstdint>\n"
        "#include <optional>\n"
        "#include <tuple>\n"
        "\n"
        "namespace at::native::flagos {\n\n"
        + CAST_HELPERS
        + "\n"
        + "\n\n".join(funcs)
        + "\n\n}  // namespace at::native::flagos\n"
    )
    return {
        OUT_DIR / "biren_kernels.cc": cc,
        OUT_DIR / "biren_cast.su": banner + DEVICE_CAST,
        OUT_DIR / "biren_copy.h": banner + COPY_HEADER,
        OUT_DIR / "biren_register.inc": banner + "".join(registrations),
    }


def main():
    outputs = render()
    if "--check" in sys.argv[1:]:
        stale = [
            path
            for path, expected in outputs.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != expected
        ]
        for path in stale:
            print(f"out of date: {path.relative_to(ROOT)}", file=sys.stderr)
        return 1 if stale else 0
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
