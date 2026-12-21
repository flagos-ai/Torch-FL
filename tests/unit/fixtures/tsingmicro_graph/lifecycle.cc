// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "native_host/cuda_graph.h"
#include "runtime/allocator/caching_device_allocator.h"
#include "runtime/guard.h"
#include "runtime/functions.h"
#include <tx_runtime.h>
#include <iostream>

using namespace c10::flagos;

template <typename Fn>
void rejects(Fn fn) {
  try {
    fn();
  } catch (const c10::Error&) {
    return;
  }
  assert(false);
}

int main() {
  assert(HasOwnedStreams() && HasGuardedStreams());
  const auto d = c10::Device(c10::DeviceType::PrivateUse1, 0);
  GuardImpl guard;
  const auto original = guard.getDefaultStream(d);
  auto side = guard.getNewStream(d);
  assert(original.id() && side.id() && original != side);
  rejects([] { NativeCudaGraph g; });
  assert(begins == 0);
  auto* allocator = GetCachingAllocator();
  c10::Storage src(c10::Storage::use_byte_size_t{}, 256, allocator);
  c10::Storage dst(c10::Storage::use_byte_size_t{}, 256, allocator);
  assert(guard.exchangeStream(side) == original);
  {
    NativeCudaGraph g;
    assert(cuda_graph_capture_active() && is_current_cuda_stream_capturing());
    assert(allocator->has_active_graph_pool(0, ::GetCurrentStreamForDevice(0)));
    auto stream = ::GetCurrentStreamForDevice(0);
    assert(allocator->retain_copy_during_capture(0, stream, src, dst));
    assert(allocator->retain_copy_during_capture(0, stream, src, dst));
    assert(src.use_count() == 2 && dst.use_count() == 2);
    rejects([&] { allocator->allocate(1024); });
    guard.exchangeStream(original);
    rejects([&] { allocator->allocate(1024); });
    guard.exchangeStream(side);
    rejects([] { check_cuda_graph_rng(); });
    rejects([] { NativeCudaGraph nested; });
    g.end_capture();
    assert(!is_current_cuda_stream_capturing());
    assert(src.use_count() == 2 && dst.use_count() == 2);
    g.replay();
    g.replay();
    assert(guard.exchangeStream(original) == side);
    g.replay();
    g.reset();
    assert(src.use_count() == 1 && dst.use_count() == 1);
    assert(releases == 1 && synchronizations == 1 && launches == 3 && waits == 1 && records == 3);
    rejects([&] { g.replay(); });
  }
  guard.exchangeStream(side);
  // Abandoning a capture must release it before the next attempt.
  {
    NativeCudaGraph g;
  }
  assert(!current && !cuda_graph_capture_active());
  // Every failed constructor or finalization must balance begin/end.
  fail_instantiate = true;
  rejects([] {
    NativeCudaGraph g;
    g.end_capture();
  });
  fail_instantiate = false;
  invalid = true;
  rejects([] { NativeCudaGraph g; });
  invalid = false;
  {
    NativeCudaGraph g;
    g.end_capture();
    fail_record = true;
    rejects([&] { g.replay(); });
    fail_record = false;
    assert(synchronizations == 2);
    g.reset();
  }
  assert(begins == 5 && ends == begins && cancels == 5 && releases == 2);
  guard.exchangeStream(original);
  assert(::StreamDestroy(reinterpret_cast<Stream_t>(side.id())) == Success);
  std::cout << "TX mock: capture/abort/retry, pool, RNG and allocation guards, cross-stream "
               "replays, error cleanup passed\n";
}
