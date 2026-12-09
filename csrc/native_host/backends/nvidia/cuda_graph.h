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

#include <cstdint>
#include <memory>
#include <optional>

#include <flagos.h>
#include <macros.h>

namespace c10::flagos {

std::optional<uint64_t> cuda_stream_capture_id(Stream_t stream);
Error_t cuda_graph_device_malloc(void** ptr, size_t size);
bool cuda_graph_capture_active() noexcept;
FLAGOS_EXPORT bool is_current_cuda_stream_capturing();
FLAGOS_EXPORT void check_cuda_graph_rng();

// The binding scopes recording to one synchronous call on the calling thread.
class FLAGOS_EXPORT NativeCudaGraph final {
 public:
  NativeCudaGraph();
  ~NativeCudaGraph();

  void end_capture();
  void replay();
  void reset();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace c10::flagos
