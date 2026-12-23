// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <pybind11/pybind11.h>
#include <torch/csrc/Exceptions.h>
#include <runtime/accelerator/nvidia/host_stats.h>

static PyObject* HostMemoryStats(PyObject*, PyObject*) {
  HANDLE_TH_ERRORS
  using namespace pybind11::literals;
  const auto stats = c10::flagos::nvidia::GetHostStats();
  auto counter = [](const c10::flagos::nvidia::HostCounter& value) {
    return pybind11::dict("current"_a = value.current, "peak"_a = value.peak,
                          "allocated"_a = value.allocated, "freed"_a = value.freed);
  };
  auto timing = [](const c10::flagos::nvidia::HostTiming& value) {
    return pybind11::dict("total"_a = value.total, "count"_a = value.count,
                          "min"_a = value.min, "max"_a = value.max,
                          "avg"_a = value.count ? value.total / value.count : 0);
  };
  // Direct allocations have no idle cache. A pending asynchronous transfer
  // retains its storage and is still active until its last reference drops.
  pybind11::dict result;
  result["allocations"] = counter(stats.blocks);
  result["active_requests"] = counter(stats.blocks);
  result["allocated_bytes"] = counter(stats.bytes);
  result["active_bytes"] = counter(stats.bytes);
  result["num_host_alloc"] = stats.alloc_time.count;
  result["num_host_free"] = stats.free_time.count;
  result["host_alloc_time"] = timing(stats.alloc_time);
  result["host_free_time"] = timing(stats.free_time);
  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

static PyObject* ResetAccumulatedHostMemoryStats(PyObject*, PyObject*) {
  c10::flagos::nvidia::ResetAccumulatedHostStats();
  Py_RETURN_NONE;
}

static PyObject* ResetPeakHostMemoryStats(PyObject*, PyObject*) {
  c10::flagos::nvidia::ResetPeakHostStats();
  Py_RETURN_NONE;
}
