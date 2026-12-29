// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <c10/core/Allocator.h>
#include <flagos.h>
#include <vector>

namespace c10::flagos {

struct Block;

// CANN records addresses of Torch-FL temporaries. An allocation whose last
// tensor reference disappears during capture remains live until the model is
// destroyed. The graph owner explicitly releases the retained addresses.
class AscendGraphAllocations {
 public:
  AscendGraphAllocations(int device, Stream_t stream);
  void end_capture() noexcept;
  void release();

  static bool capturing() noexcept;
  static void retain(Block* block, c10::DeleterFnPtr deleter);
  static bool defer_free(Block* block);

 private:
  int device_;
  Stream_t stream_;
  std::vector<Block*> blocks_;
  c10::DeleterFnPtr deleter_{nullptr};
};

} // namespace c10::flagos
