// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// SDK-free stand-ins. Check ownership and ordering, not device execution.
#pragma once
#include <cassert>
#include <cstdint>
#include <cstdlib>
using txStream_t = void*;
using txEvent_t = void*;
using txGraph_t = void*;
using txGraphNode_t = void*;
using txGraphExec_t = void*;
enum txError_t { TX_SUCCESS, TX_ERROR_NOT_READY, TX_ERROR };
enum txStreamCaptureStatus {
  txStreamCaptureStatusNone,
  txStreamCaptureStatusActive,
  txStreamCaptureStatusInvalidated
};
enum txStreamCaptureMode { txStreamCaptureModeThreadLocal };
enum txMemcpyKind {
  txMemcpyHostToHost,
  txMemcpyHostToDevice,
  txMemcpyDeviceToHost,
  txMemcpyDeviceToDevice
};
inline uint32_t device_idx = 0;
inline txStream_t current = nullptr;
inline unsigned long long next_id = 0;
inline int begins, ends, launches, records, waits, releases, synchronizations, cancels;
inline bool fail_instantiate = false, fail_record = false, invalid = false;
inline const char* txGetErrorString(txError_t) { return "mock error"; }
inline txError_t txGetDeviceCount(uint32_t* n) {
  *n = 2;
  return TX_SUCCESS;
}
inline txError_t txGetDevice(uint32_t* d) {
  *d = device_idx;
  return TX_SUCCESS;
}
inline txError_t txSetDevice(uint32_t d) {
  device_idx = d;
  return TX_SUCCESS;
}
inline txError_t txDeviceSynchronize() {
  assert(false);
  return TX_ERROR;
}
inline txError_t txStreamCreate(txStream_t* s) {
  *s = new int(device_idx);
  return TX_SUCCESS;
}
inline txError_t txStreamDestroy(txStream_t s) {
  delete static_cast<int*>(s);
  return TX_SUCCESS;
}
inline txError_t txStreamQuery(txStream_t s) {
  assert(s);
  return TX_SUCCESS;
}
inline txError_t txStreamSynchronize(txStream_t s) {
  assert(s);
  ++synchronizations;
  return TX_SUCCESS;
}
inline txError_t txStreamWaitEvent(txStream_t s, txEvent_t e) {
  assert(s && e);
  ++waits;
  return TX_SUCCESS;
}
inline txError_t txEventCreate(txEvent_t* e) {
  *e = new int(0);
  return TX_SUCCESS;
}
inline txError_t txEventDestroy(txEvent_t e) {
  delete static_cast<int*>(e);
  return TX_SUCCESS;
}
inline txError_t txEventRecord(txEvent_t e, txStream_t s) {
  assert(s && e);
  ++records;
  return fail_record ? TX_ERROR : TX_SUCCESS;
}
inline txError_t txEventSynchronize(txEvent_t e) {
  assert(e);
  ++synchronizations;
  return TX_SUCCESS;
}
inline txError_t txEventQuery(txEvent_t e) {
  assert(e);
  return TX_SUCCESS;
}
inline txError_t txEventElapsedTime(float*, txEvent_t, txEvent_t) { return TX_SUCCESS; }
inline txError_t txStreamBeginCapture(txStream_t stream, txStreamCaptureMode mode) {
  assert(!current && stream && mode == txStreamCaptureModeThreadLocal);
  current = stream;
  ++begins;
  ++next_id;
  return TX_SUCCESS;
}
inline txError_t txStreamEndCapture(txStream_t stream, txGraph_t* graph) {
  assert(current == stream);
  *graph = new int(1);
  current = nullptr;
  ++ends;
  return TX_SUCCESS;
}
inline txError_t txStreamIsCapturing(txStream_t stream, txStreamCaptureStatus* status) {
  *status = invalid
                ? txStreamCaptureStatusInvalidated
                : (current == stream ? txStreamCaptureStatusActive : txStreamCaptureStatusNone);
  return TX_SUCCESS;
}
inline txError_t txStreamGetCaptureInfo(txStream_t stream, txStreamCaptureStatus* status,
                                        unsigned long long* id, txGraph_t* graph,
                                        const txGraphNode_t** deps, uint32_t* count) {
  assert(graph && deps && count && id);
  *id = next_id;
  return txStreamIsCapturing(stream, status);
}
inline txError_t txGraphInstantiate(txGraphExec_t* executable, txGraph_t graph) {
  if (fail_instantiate) return TX_ERROR;
  assert(graph);
  *executable = new int(2);
  return TX_SUCCESS;
}
inline txError_t txGraphLaunch(txGraphExec_t executable, txStream_t stream) {
  assert(!current && executable && stream);
  ++launches;
  return TX_SUCCESS;
}
inline txError_t txGraphDestroy(txGraph_t graph) {
  delete static_cast<int*>(graph);
  ++cancels;
  return TX_SUCCESS;
}
inline txError_t txGraphExecDestroy(txGraphExec_t exec) {
  delete static_cast<int*>(exec);
  ++releases;
  return TX_SUCCESS;
}
inline txError_t txMalloc(void** ptr, uint64_t size) {
  assert(!current);
  *ptr = malloc(size);
  return TX_SUCCESS;
}
inline txError_t txFree(void* ptr) {
  free(ptr);
  return TX_SUCCESS;
}
inline txError_t txMemGetInfo(uint64_t*, uint64_t*) { return TX_SUCCESS; }
inline txError_t txMemcpy(void*, const void*, uint64_t, txMemcpyKind) {
  assert(false);
  return TX_ERROR;
}
