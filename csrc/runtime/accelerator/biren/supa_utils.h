// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <flagos.h>
#include <supa_runtime.h>

namespace biren {

inline Error_t status(suError_t error) {
  switch (error) {
    case suSuccess:
      return Success;
    case suErrorNotReady:
      return ErrorNotReady;
    case suErrorInvalidDevice:
      return ErrorInvalidDevice;
    case suErrorMemoryAllocation:
      return ErrorMemoryAllocation;
    case suErrorNotSupported:
      return ErrorNotSupported;
    default:
      return ErrorUnknown;
  }
}

}  // namespace biren
