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

#include <flagos.h>
#include <acl/acl_rt.h>
#include <atomic>

#include "acl_stream.h"

// The operator library and the native host launcher both use libflagos.
// Keep one counter here even when the two callers load in separate scopes.
namespace {
std::atomic<uint64_t> aclnn_enqueues{0};
}

void at::native::flagos::ascend::CountAclnnEnqueue() {
  aclnn_enqueues.fetch_add(1, std::memory_order_relaxed);
}

extern "C" FLAGOS_EXPORT uint64_t FlagosAscendAclnnEnqueueCount() {
  return aclnn_enqueues.load(std::memory_order_relaxed);
}

Stream_t GetDefaultStreamForDevice(int device) {
  at::native::flagos::ascend::WaitForAscendEagerSubmissions();
  return reinterpret_cast<Stream_t>(
      at::native::flagos::ascend::GetDefaultAclStreamForDevice(device));
}

Stream_t GetCurrentStreamForDevice(int device) {
  // Raw stream handles can be handed to a consumer such as FlagCX.
  at::native::flagos::ascend::WaitForAscendEagerSubmissions();
  return reinterpret_cast<Stream_t>(
      at::native::flagos::ascend::GetCurrentAclStreamForDevice(device));
}

Error_t SetCurrentStreamForDevice(int device, Stream_t stream) {
  at::native::flagos::ascend::SetCurrentAclStreamForDevice(
      device, reinterpret_cast<aclrtStream>(stream));
  return Success;
}

Error_t StreamCreateWithPriority(Stream_t* stream, unsigned int flags, int priority) {
  aclError err = aclrtCreateStream((aclrtStream*)stream);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t StreamCreate(Stream_t* stream) {
  aclError err = aclrtCreateStream((aclrtStream*)stream);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t StreamGetPriority(Stream_t stream, int* priority) {
  *priority = 0;
  return Success;
}

Error_t StreamDestroy(Stream_t stream) {
  at::native::flagos::ascend::FlushAscendEager();
  aclError err = aclrtDestroyStream((aclrtStream)stream);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t StreamQuery(Stream_t stream) {
  at::native::flagos::ascend::FlushAscendEager();
  aclrtStreamStatus status;
  aclError err = aclrtStreamQuery((aclrtStream)stream, &status);
  if (err != ACL_SUCCESS) {
    return ErrorUnknown;
  }
  return (status == ACL_STREAM_STATUS_COMPLETE) ? Success : ErrorNotReady;
}

Error_t StreamSynchronize(Stream_t stream) {
  at::native::flagos::ascend::FlushAscendEager();
  aclError err = aclrtSynchronizeStream((aclrtStream)stream);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t StreamWaitEvent(Stream_t stream, Event_t event, unsigned int flags) {
  at::native::flagos::ascend::FlushAscendEager();
  aclError err = aclrtStreamWaitEvent((aclrtStream)stream, (aclrtEvent)event);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t EventCreateWithFlags(Event_t* event, unsigned int flags) {
  aclError err = aclrtCreateEvent((aclrtEvent*)event);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t EventCreate(Event_t* event) {
  aclError err = aclrtCreateEvent((aclrtEvent*)event);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t EventDestroy(Event_t event) {
  aclError err = aclrtDestroyEvent((aclrtEvent)event);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t EventRecord(Event_t event, Stream_t stream) {
  at::native::flagos::ascend::FlushAscendEager();
  aclError err = aclrtRecordEvent((aclrtEvent)event, (aclrtStream)stream);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t EventSynchronize(Event_t event) {
  aclError err = aclrtSynchronizeEvent((aclrtEvent)event);
  return (err == ACL_SUCCESS) ? Success : ErrorUnknown;
}

Error_t EventQuery(Event_t event) {
  aclrtEventRecordedStatus status;
  aclError err = aclrtQueryEventStatus((aclrtEvent)event, &status);
  if (err != ACL_SUCCESS) {
    return ErrorUnknown;
  }
  return (status == ACL_EVENT_RECORDED_STATUS_COMPLETE) ? Success : ErrorNotReady;
}

Error_t EventElapsedTime(float* ms, Event_t start, Event_t end) {
  *ms = 0.0f;
  return Success;
}
