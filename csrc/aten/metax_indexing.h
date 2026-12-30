// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/native/IndexingUtils.h>

namespace at::native::flagos {

// The published advanced-index host only stages a finite set of signatures.
// Express the other signatures as a single device index_select over linear
// offsets. Use ATen's broadcast and axis-order helpers for the result layout.
inline at::Tensor MetaXAdvancedIndexByOffsets(
    const at::Tensor& self,
    const c10::List<std::optional<at::Tensor>>& normalized) {
  std::vector<at::Tensor> indices;
  for (const auto i : c10::irange(normalized.size())) {
    const auto entry = normalized.get(i);
    if (!entry || !entry->defined()) {
      indices.emplace_back();
    } else if (entry->scalar_type() == at::kBool) {
      // Even a higher-rank mask only needs the staged rank-one nonzero host.
      auto positions = at::nonzero(entry->reshape({-1})).reshape({-1});
      const auto start = indices.size();
      indices.resize(start + entry->dim());
      for (int64_t j = entry->dim(); j-- > 0;) {
        const auto width = entry->size(j);
        // A zero-width mask produces no positions.
        indices[start + j] = positions.numel() ? positions.remainder(width) : positions;
        if (j > 0 && positions.numel()) {
          positions = at::floor_divide(positions, width);
        }
      }
    } else {
      indices.push_back(*entry);
    }
  }
  try {
    indices = at::expand_outplace(indices);
  } catch (const c10::Error&) {
    TORCH_CHECK_INDEX(false, "shape mismatch: indexing tensors could not be broadcast together");
  }
  indices.resize(self.dim());
  auto source = self;
  if (!at::native::hasContiguousSubspace(indices)) {
    std::tie(source, indices) = at::native::transposeToFront(source, indices);
  }
  const auto first = std::find_if(indices.begin(), indices.end(),
                                  [](const auto& index) { return index.defined(); });
  if (first == indices.end()) return source.clone();
  const auto last = std::find_if(first, indices.end(),
                                 [](const auto& index) { return !index.defined(); });
  const auto begin = static_cast<int64_t>(first - indices.begin());
  const auto end = static_cast<int64_t>(last - indices.begin());
  const auto index_shape = first->sizes();
  auto shape = source.sizes().slice(0, begin).vec();
  shape.insert(shape.end(), index_shape.begin(), index_shape.end());
  const auto suffix = source.sizes().slice(end);
  shape.insert(shape.end(), suffix.begin(), suffix.end());
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
    return at::empty(shape, self.options());
  }

  const auto packed = source.contiguous();
  const auto options = self.options().dtype(at::kLong);
  auto offsets = at::zeros({}, options);
  for (const auto axis : c10::irange(packed.dim())) {
    std::vector<int64_t> view(shape.size(), 1);
    at::Tensor coordinate;
    if (axis >= begin && axis < end) {
      std::copy(index_shape.begin(), index_shape.end(), view.begin() + begin);
      coordinate = indices[axis];
    } else {
      const auto output_axis = axis < begin ? axis : axis - (end - begin) + index_shape.size();
      view[output_axis] = packed.size(axis);
      coordinate = at::arange(packed.size(axis), options);
    }
    offsets = offsets + coordinate.reshape(view) * at::full({}, packed.stride(axis), options);
  }
  return at::index_select(packed.view({-1}), 0, offsets.reshape({-1})).reshape(shape);
}

}  // namespace at::native::flagos
