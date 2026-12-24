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

#include <macros.h>
#include <memory>

namespace c10::flagos {

class FLAGOS_EXPORT NativeAscendGraph {
 public:
  NativeAscendGraph();
  ~NativeAscendGraph();
  void end_capture();
  void replay();
  void reset();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

FLAGOS_EXPORT void check_ascend_graph_rng();

} // namespace c10::flagos
