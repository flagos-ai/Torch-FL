// Copyright (c) 2026, BAAI. All rights reserved.

#include <flagos.h>

#include "supa_utils.h"

Error_t GetDeviceCount(int* count) {
  if (!count) return ErrorInvalidDevice;
  return biren::status(suGetDeviceCount(count));
}

Error_t SetDevice(int device) {
  if (device < 0) return ErrorInvalidDevice;
  int count = 0;
  suError_t error = suGetDeviceCount(&count);
  if (error != suSuccess) return biren::status(error);
  if (device >= count) return ErrorInvalidDevice;
  return biren::status(suSetDevice(device));
}

Error_t GetDevice(int* device) {
  if (!device) return ErrorInvalidDevice;
  return biren::status(suGetDevice(device));
}

Error_t DeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  if (!leastPriority || !greatestPriority) return ErrorInvalidDevice;
  return biren::status(
      suDeviceGetStreamPriorityRange(leastPriority, greatestPriority));
}

Error_t DeviceSynchronize(void) {
  return biren::status(suDeviceSynchronize());
}
