// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <ATen/ATen.h>
#include "common.h"

namespace at::native::flagos {

#if defined(FLAGOS_ACCEL_DCU) && defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_FLAGGEMS_PYTHON)
// Apply the logical bits to a fresh complex tensor with both metadata bits clear.
void ApplyHygonComplexMathBits(
    at::Tensor& result, bool conjugate, bool negative);
#endif

at::Tensor contiguous(
    const at::Tensor& self,
    c10::MemoryFormat memory_format);

at::Tensor materialize_math_bits(
    const at::Tensor& self,
    c10::MemoryFormat memory_format = c10::MemoryFormat::Preserve);

at::Tensor empty_for_copy(
    const at::Tensor& self,
    const at::TensorOptions& options,
    c10::MemoryFormat memory_format);

at::Tensor clone(
    const at::Tensor& self,
    std::optional<c10::MemoryFormat> memory_format);

} // namespace at::native::flagos
