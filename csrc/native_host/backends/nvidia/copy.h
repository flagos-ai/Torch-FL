// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/ATen_fwd.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace flagos::nvidia {

enum class CopyCast { None, FloatToBool, BFloat16ToFloat, Int64ToInt32, Int32ToInt64, DoubleToBFloat16 };

at::Tensor TryPackedCat(const at::ITensorListRef& tensors, int64_t dim);
cudaError_t LaunchStridedCopy(const void* src, void* dst, int bytes, int dims, int64_t count,
                              const int64_t* shape, const int64_t* src_bytes,
                              const int64_t* dst_bytes, cudaStream_t stream, CopyCast cast);

}  // namespace flagos::nvidia
