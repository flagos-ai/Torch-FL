// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

// Keep HIP headers out of translation units using DTK's CUDA-compatible API.
namespace at::native::flagos::hygon {

enum class Reduction { Sum, Min, Max };

int SortPairs(void* scratch, size_t& bytes, const int64_t* src, int64_t* values,
              int64_t* indices, int count, bool descending, void* stream);

int Softmax(const double* src, double* out, int rows, int64_t width,
            int64_t inner, void* stream);

int Scatter(const double* initial, const int64_t* index, const double* src, double* out,
            int bins, int64_t size, Reduction op, bool include_self, void* stream);

}  // namespace at::native::flagos::hygon
