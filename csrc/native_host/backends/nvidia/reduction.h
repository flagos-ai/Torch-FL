// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <tuple>

namespace flagos::nvidia {

std::tuple<at::Tensor, at::Tensor> MaxDim(const at::Tensor& input, int64_t dim, bool keepdim);

}  // namespace flagos::nvidia
