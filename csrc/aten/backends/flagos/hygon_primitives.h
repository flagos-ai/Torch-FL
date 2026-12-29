// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

// Keep HIP headers out of translation units using DTK's CUDA-compatible API.
namespace at::native::flagos::hygon {

enum class Reduction { Sum, Min, Max };

int GatherVector(const int64_t* src, int64_t extent, int64_t stride, const int64_t* index,
                 int64_t step, int size, bool wrap, int64_t* output, int* error,
                 int* position, void* stream);
int LongSequence(int64_t* output, int size, bool ones, void* stream);
int ClearLong(int64_t* output, int size, void* stream);
int CompareLong(const int64_t* lhs, const int64_t* rhs, bool* output, int size, void* stream);
int ReduceLong(void* scratch, size_t& bytes, const int64_t* input, int64_t* output,
               int size, bool minimum, void* stream);
int ReduceAny(void* scratch, size_t& bytes, const bool* input, bool* output,
              int size, void* stream);

int PrefixSum(void* scratch, size_t& bytes, const int64_t* input, int64_t* output,
              int size, void* stream);
int SelectVector(void* scratch, size_t& bytes, const bool* mask, const int64_t* source, int64_t* output,
                  int64_t* count, int size, int64_t* length, void* stream);

int ScanRepeats(void* scratch, size_t& bytes, const int64_t* counts, int64_t* prefix,
                int size, bool known, int64_t expected, int64_t* status, void* stream);
int ExpandRepeats(const int64_t* prefix, int64_t* output, int size, void* stream);

int SortPairs(void* scratch, size_t& bytes, const int64_t* src, int64_t* values,
              int64_t* indices, int count, bool descending, void* stream);

int Softmax(const double* src, double* out, int rows, int64_t width,
            int64_t inner, void* stream);

int Scatter(const double* initial, const int64_t* index, const double* src, double* out,
            int bins, int64_t size, Reduction op, bool include_self, void* stream);

}  // namespace at::native::flagos::hygon
