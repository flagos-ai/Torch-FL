// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Test-only SDK adapter, linked to the board's real libs600ops in a temporary
// directory. Only the child process that explicitly selects this SDK sees it.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

static int waits;
static int submissions_after_failure;

int s600_event_sync(void* event, int timeout_ms) {
  (void)event;
  (void)timeout_ms;
  ++waits;
  return -125;
}

int s600_run_ext_async(void* stream, const void* kernel, void* const* bufs,
                       size_t count, uint64_t clean, uint64_t invalidate) {
  typedef int (*Submit)(void*, const void*, void* const*, size_t, uint64_t, uint64_t);
  if (waits) ++submissions_after_failure;
  Submit submit = (Submit)dlsym(RTLD_NEXT, "s600_run_ext_async");
  return submit ? submit(stream, kernel, bufs, count, clean, invalidate) : -126;
}

int stopped_at_first_wait(void) {
  return waits == 1 && submissions_after_failure == 0;
}
