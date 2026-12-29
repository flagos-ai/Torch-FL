// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <tops_runtime_api.h>

namespace flagos::native_host::backend {

inline void SetThreadDimension(topsLaunchAttribute& attr, unsigned warps) {
#if defined(TOPSRT_VERSION) && TOPSRT_VERSION >= 4000
  attr.val.threadDim = {warps, 1, 1};
#else
  attr.val.ThreadDim = {warps, 1, 1};
#endif
}

}  // namespace flagos::native_host::backend
