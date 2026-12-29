// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include <flagos.h>

namespace c10::flagos {

// Provided by libtorch_fl on graph-enabled builds.
class FLAGOS_EXPORT NativeCudaGraph final {
 public:
  // Begin capture on the current non-default FlagOS stream. Finish capture or
  // destroy the recording graph on the same host thread.
  NativeCudaGraph();
  explicit NativeCudaGraph(bool global);
  ~NativeCudaGraph();

  void end_capture();
  // Enqueue on the current FlagOS stream of the capture device.
  void replay();
  // Wait for replay and release the graph executable and its private pool.
  void reset();

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace c10::flagos
