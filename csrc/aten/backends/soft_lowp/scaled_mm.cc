// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "ops.h"

#if defined(FLAGOS_FLAGGEMS_PYTHON)
#include "../flagos/python_op_caller.h"
#include <ATen/MemoryOverlap.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#endif

namespace at::native::flagos::soft_lowp {
namespace {

at::Tensor RunScaledMm(
    const at::Tensor& self, const at::Tensor& mat2,
    const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result,
    std::optional<at::ScalarType> out_dtype, bool use_fast_accum,
    const std::optional<at::Tensor>& out) {
#if defined(FLAGOS_FLAGGEMS_PYTHON)
  constexpr auto fp8 = at::kFloat8_e4m3fn;
  TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2 && self.size(1) == mat2.size(0),
              "soft-lowp _scaled_mm requires compatible rank-2 matrices");
  TORCH_CHECK(self.scalar_type() == fp8 && mat2.scalar_type() == fp8,
              "soft-lowp _scaled_mm requires float8_e4m3fn inputs");
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat && scale_a.numel() == 1 &&
                  scale_b.scalar_type() == at::kFloat && scale_b.numel() == 1,
              "soft-lowp _scaled_mm requires per-tensor FP32 scales");
  TORCH_CHECK(!use_fast_accum && !scale_result,
              "soft-lowp _scaled_mm does not support fast accumulation or scale_result");
  const auto dtype = out_dtype.value_or(out ? out->scalar_type() : fp8);
  TORCH_CHECK(dtype == fp8 || dtype == at::kHalf || dtype == at::kBFloat16 ||
                  dtype == at::kFloat,
              "soft-lowp _scaled_mm output must be FP8 E4M3FN, FP16, BF16 or FP32");
  const auto m = self.size(0);
  const auto n = mat2.size(1);
  TORCH_CHECK(!bias || (bias->dim() == 1 && bias->size(0) == n &&
                        (dtype == at::kHalf || dtype == at::kBFloat16) &&
                        bias->scalar_type() == dtype),
              "soft-lowp _scaled_mm requires a length-N bias matching the BF16 or FP16 output");
  auto check_layout = [&](const at::Tensor& t) {
    TORCH_CHECK(t.device() == self.device() && t.layout() == at::kStrided &&
                    !t.is_neg() && !t.is_conj(),
                "soft-lowp _scaled_mm requires plain strided tensors on one device");
  };
  for (const auto* input : {&self, &mat2, &scale_a, &scale_b, bias ? &*bias : nullptr}) {
    if (input) {
      check_layout(*input);
      TORCH_CHECK(!out || !out->is_alias_of(*input),
                  "soft-lowp _scaled_mm out must not overlap an input");
    }
  }
  if (out) {
    check_layout(*out);
    TORCH_CHECK(out->scalar_type() == dtype, "soft-lowp _scaled_mm out must match out_dtype");
  }
  auto result = out ? *out : at::empty({m, n}, self.options().dtype(dtype));
  if (out && result.sizes() != at::IntArrayRef({m, n})) {
    result.resize_({m, n});
  }
  TORCH_CHECK(at::has_internal_overlap(result) == at::MemOverlap::No,
              "soft-lowp _scaled_mm out must have a non-overlapping layout");
  if (result.numel()) {
    const c10::DeviceGuard guard(self.device());
    CallPythonOp_Generic(
        "torch_fl.quantization._scaled_mm.launch",
        {self.view(at::kByte), mat2.view(at::kByte), scale_a, scale_b, bias,
         dtype == fp8 ? result.view(at::kByte) : result, dtype == fp8});
  }
  return result;
#else
  TORCH_CHECK(false, "soft-lowp _scaled_mm requires the FlagTree launch bridge");
#endif
}

} // namespace

at::Tensor ScaledMm(
    const at::Tensor& self, const at::Tensor& mat2,
    const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result,
    std::optional<at::ScalarType> out_dtype, bool use_fast_accum) {
  return RunScaledMm(
      self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
      use_fast_accum, std::nullopt);
}

at::Tensor& ScaledMmOut(
    const at::Tensor& self, const at::Tensor& mat2,
    const at::Tensor& scale_a, const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result,
    std::optional<at::ScalarType> out_dtype, bool use_fast_accum,
    at::Tensor& out) {
  RunScaledMm(
      self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
      use_fast_accum, out);
  return out;
}

} // namespace at::native::flagos::soft_lowp
