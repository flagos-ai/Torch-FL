// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../generated/ops.h"
#include "../../strided_ops.h"

#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/movedim.h>
#include <c10/core/DeviceGuard.h>
#include <flagos.h>
#include <rocfft/rocfft.h>

#include <cmath>
#include <limits>

namespace at::native::flagos {
namespace {

void Check(rocfft_status status, const char* step) {
  TORCH_CHECK(status == rocfft_status_success, "rocFFT ", step, " failed: ", status);
}

struct Transform {
  rocfft_plan_description description = nullptr;
  rocfft_plan plan = nullptr;
  rocfft_execution_info info = nullptr;

  ~Transform() {
    if (info) rocfft_execution_info_destroy(info);
    if (plan) rocfft_plan_destroy(plan);
    if (description) rocfft_plan_description_destroy(description);
  }
};

// ATen owns public dimension, padding and normalization parsing. Apply one
// batched transform per axis so higher-rank transforms use the same path.
at::Tensor Axis(const at::Tensor& input, int64_t dim, int64_t norm,
                rocfft_transform_type kind, int64_t real_size = 0) {
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  const bool inverse_real = kind == rocfft_transform_type_real_inverse;
  const bool forward_real = kind == rocfft_transform_type_real_forward;
  const auto scalar = c10::toRealValueType(input.scalar_type());
  TORCH_CHECK((scalar == at::kFloat || scalar == at::kDouble) &&
              input.is_complex() != forward_real,
              "rocFFT requires float or double components and a matching transform type");
  const auto length = inverse_real ? real_size : input.size(axis);
  TORCH_CHECK(length > 0, "Invalid number of data points (", length, ") specified");
  TORCH_CHECK(!inverse_real || input.size(axis) == length / 2 + 1,
              "rocFFT inverse input length does not match the half spectrum");
  TORCH_CHECK(norm >= 0 && norm <= 2, "Invalid FFT normalization");

  const c10::DeviceGuard guard(input.device());
  auto moved = at::movedim(input, axis, -1);
  auto sizes = moved.sizes().vec();
  sizes.back() = forward_real ? length / 2 + 1 : length;
  const auto dtype = inverse_real ? scalar : c10::toComplexType(scalar);
  auto output = at::empty(sizes, input.options().dtype(dtype));
  if (output.numel() == 0) return at::movedim(output, -1, axis);

  // rocFFT may overwrite even out-of-place inputs. Pack complex views as
  // real components so strided copies never cross to the CPU.
  auto packed = (input.is_complex() ? at::native::flagos::view_as_real(moved) : moved)
                    .clone(at::MemoryFormat::Contiguous);
  static const auto setup = rocfft_setup();
  Check(setup, "setup");
  Transform fft;
  Check(rocfft_plan_description_create(&fft.description), "create description");
  if (norm != 0) {
    const double scale = norm == 1 ? 1.0 / std::sqrt(length) : 1.0 / length;
    Check(rocfft_plan_description_set_scale_factor(fft.description, scale), "set scale");
  }
  const size_t n = length;
  const auto precision = scalar == at::kDouble ? rocfft_precision_double : rocfft_precision_single;
  Check(rocfft_plan_create(&fft.plan, rocfft_placement_notinplace, kind, precision,
                           1, &n, moved.numel() / moved.size(-1), fft.description), "plan");
  Check(rocfft_execution_info_create(&fft.info), "create execution info");
  Check(rocfft_execution_info_set_stream(
            fft.info, ::GetCurrentStreamForDevice(input.device().index())), "set stream");
  size_t bytes = 0;
  Check(rocfft_plan_get_work_buffer_size(fft.plan, &bytes), "workspace size");
  at::Tensor scratch;
  if (bytes) {
    TORCH_CHECK(bytes <= std::numeric_limits<int64_t>::max(), "rocFFT workspace overflow");
    scratch = at::empty({static_cast<int64_t>(bytes)}, input.options().dtype(at::kByte));
    Check(rocfft_execution_info_set_work_buffer(fft.info, scratch.data_ptr(), bytes), "workspace");
  }
  void* src = packed.data_ptr();
  void* dst = output.data_ptr();
  Check(rocfft_execute(fft.plan, &src, &dst, fft.info), "execute");
  return at::movedim(output, -1, axis);
}

at::Tensor ComplexTransform(const at::Tensor& self, at::IntArrayRef dims,
                            int64_t norm, bool forward) {
  auto result = self;
  for (const auto dim : dims) {
    result = Axis(result, dim, norm, forward ? rocfft_transform_type_complex_forward
                                             : rocfft_transform_type_complex_inverse);
  }
  return result;
}

at::Tensor InverseReal(const at::Tensor& self, at::IntArrayRef dims,
                       int64_t norm, int64_t last_size) {
  TORCH_CHECK(!dims.empty(), "irfft requires a transform dimension");
  auto spectrum = ComplexTransform(self, dims.slice(0, dims.size() - 1), norm, false);
  return Axis(spectrum, dims.back(), norm, rocfft_transform_type_real_inverse, last_size);
}

at::Tensor ForwardReal(const at::Tensor& self, at::IntArrayRef dims,
                       int64_t norm, bool onesided) {
  TORCH_CHECK(!dims.empty(), "rfft requires a transform dimension");
  if (!onesided) {
    // A real input to fft needs the full spectrum, including negative frequencies.
    const c10::DeviceGuard guard(self.device());
    auto complex = at::empty(self.sizes(), self.options().dtype(c10::toComplexType(self.scalar_type())));
    auto parts = at::native::flagos::view_as_real(complex);
    parts.zero_();
    parts.select(-1, 0).copy_(self);
    return ComplexTransform(complex, dims, norm, true);
  }
  auto half = Axis(self, dims.back(), norm, rocfft_transform_type_real_forward);
  return ComplexTransform(half, dims.slice(0, dims.size() - 1), norm, true);
}

}  // namespace

REGISTER_IMPL_TO_DISPATCHER(PrivFftC2cFn, priv_fft_c2c_dispatcher, Backend::kHygon, ComplexTransform)
REGISTER_IMPL_TO_DISPATCHER(PrivFftC2rFn, priv_fft_c2r_dispatcher, Backend::kHygon, InverseReal)
REGISTER_IMPL_TO_DISPATCHER(PrivFftR2cFn, priv_fft_r2c_dispatcher, Backend::kHygon, ForwardReal)

}  // namespace at::native::flagos
