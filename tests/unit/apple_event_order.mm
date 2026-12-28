// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Drive the real stream runtime without a GPU. Deliberately leave the encoded
// signals pending until finish, so the test does not depend on scheduler timing.
#include "mps_runtime.h"

#include <algorithm>
#include <cassert>
#include <functional>

static std::function<void()> on_wait;

Error_t GetDeviceCount(int* count) {
  *count = 1;
  return Success;
}

@interface TestSignal : NSObject
@property(nonatomic) uint64_t signaledValue;
@end
@implementation TestSignal
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)timeout {
  on_wait();
  // Force EventSynchronize to recheck the signal after a simulated timeout.
  return NO;
}
@end

@interface TestBuffer : NSObject
@property(nonatomic, assign) id commandQueue;
@property(nonatomic, retain) TestSignal* signal;
@property(nonatomic) uint64_t target;
- (void)finish;
- (BOOL)ready;
@end
@implementation TestBuffer
- (void)commit {}
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusCommitted; }
- (void)encodeSignalEvent:(TestSignal*)event value:(uint64_t)value {
  self.signal = event;
  self.target = value;
}
- (void)encodeWaitForEvent:(TestSignal*)event value:(uint64_t)value {
  self.signal = event;
  self.target = value;
}
- (void)finish {
  _signal.signaledValue = std::max(_target, _signal.signaledValue);
}
- (BOOL)ready {
  return _signal.signaledValue >= _target;
}
- (void)dealloc {
  [_signal release];
  [super dealloc];
}
@end

@interface TestQueue : NSObject
@property(nonatomic) BOOL failAllocation;
@end
@implementation TestQueue
- (id)device { return self; }
- (id)newSharedEvent {
  return _failAllocation ? nil : [TestSignal new];
}
- (id)commandBuffer {
  TestBuffer* buffer = [[TestBuffer new] autorelease];
  buffer.commandQueue = self;
  return buffer;
}
@end

struct Queue : torch_fl_mps::StreamState {
  Queue() { queue = (id<MTLCommandQueue>)[TestQueue new]; }
  ~Queue() {
    [last_committed release];
    [queue release];
  }
  Stream_t handle() { return reinterpret_cast<Stream_t>(this); }
  TestBuffer* tail() { return (TestBuffer*)last_committed; }
};

int main() {
  @autoreleasepool {
    Queue a, b, waiter;
    auto* state = new torch_fl_mps::EventState();
    state->shared = (id<MTLSharedEvent>)[TestSignal new];
    Event_t event = reinterpret_cast<Event_t>(state);
    assert(EventRecord(event, a.handle()) == Success);
    [a.tail() finish];
    assert(EventRecord(event, a.handle()) == Success);
    assert(EventQuery(event) == ErrorNotReady);
    [a.tail() finish];
    assert(EventQuery(event) == Success);

    // A's completed signal must not make a new record on B ready.
    assert(EventRecord(event, b.handle()) == Success);
    assert(EventQuery(event) == ErrorNotReady);
    assert(StreamWaitEvent(waiter.handle(), event, 0) == Success);
    assert(![waiter.tail() ready]);

    // A can now finish before B. A larger number on one shared timeline
    // would unblock the previously encoded wait for B too early.
    assert(EventRecord(event, a.handle()) == Success);
    [a.tail() finish];
    assert(EventQuery(event) == Success);
    assert(![waiter.tail() ready]);
    [b.tail() finish];
    assert([waiter.tail() ready]);

    // A failed switch must leave the last successful record usable.
    [(TestQueue*)b.queue setFailAllocation:YES];
    assert(EventRecord(event, b.handle()) == ErrorUnknown);
    assert(EventQuery(event) == Success);
    assert(EventSynchronize(event) == Success);

    // A synchronizing caller must not block a new record or switch to it.
    [(TestQueue*)b.queue setFailAllocation:NO];
    assert(EventRecord(event, b.handle()) == Success);
    on_wait = [&] {
      assert(EventRecord(event, a.handle()) == Success);
      [b.tail() finish];
    };
    assert(EventSynchronize(event) == Success);
    on_wait = {};
    assert(EventQuery(event) == ErrorNotReady);
    [a.tail() finish];
    float ms;
    assert(EventElapsedTime(&ms, event, event) == Success && ms == 0);
    state->value = UINT64_MAX;
    assert(EventRecord(event, a.handle()) == Success);
    assert(EventQuery(event) == ErrorNotReady);
    [a.tail() finish];
    assert(EventQuery(event) == Success);
    assert(EventDestroy(event) == Success);
  }
}
