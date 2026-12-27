# S600 BPU async submission and stream management — audit and design

Status: **Phase 0 implemented** (stream identity / current stream / guard /
Python adapter / `StreamSync` hook + debug counters / `BlockingCopyGuard` BPU
drain / conservative events). No op is enqueued asynchronously yet;
`FLAGOS_S600_ASYNC=0` is the default and the synchronous path is unchanged.

The runtime (`s600-ops`) async API has landed (`cf4d2f7`):
single hardware core with a globally ordered queue (multiple streams are
logical and serialise on the hardware), process-wide image latch, `TRIG_TASK`
async enqueue, and:

```c
s600_stream *s600_stream_create(s600_ctx *ctx);
int  s600_stream_destroy(s600_stream *st);
int  s600_stream_sync(s600_stream *st);
int  s600_ctx_sync(s600_ctx *ctx);
int  s600_run_ext_async(s600_stream *st, const s600_kernel_t *k,
                        void *const *bufs, size_t nbufs,
                        uint64_t clean_mask, uint64_t invalidate_mask);
int  s600_run_async(s600_stream *st, const s600_kernel_t *k,
                    void *const *inputs, size_t n, void *out, size_t out_size);
```

**Phase 1 is wired against this API** (see §8). A same-task handle cannot be
submitted concurrently: in-flight reuse needs an idle duplicate binding or a
wait, which is why the async copy ring (`s600_run_async`) matters for decode.

## 1. Current state

- `csrc/runtime/accelerator/bpu/stream.cc` is a stub. `StreamCreate*` returns one
  sentinel token (`0x1`), `StreamSynchronize`/`StreamQuery` are no-ops,
  `StreamWaitEvent` is a no-op, and events are host `steady_clock` stamps.
  `GetDefaultStreamForDevice` / `GetCurrentStreamForDevice` /
  `SetCurrentStreamForDevice` are not defined for BPU at all.
- `csrc/runtime/accelerator/bpu/device.cc::DeviceSynchronize` is a no-op;
  `_C._synchronize` and `torch.flagos.synchronize()` therefore do nothing.
- `csrc/runtime/accelerator/bpu/memory.cc::MemcpyAsync` simply calls the
  synchronous `memcpy_` (host `memcpy` + cache maintenance).
- `guard.h` does not set `FLAGOS_GUARD_HAS_PLATFORM_STREAM` for BPU, so
  `GuardImpl::getStream`/`exchangeStream`/`getNewStream` return stream id 0 and
  `c10::flagos::HasGuardedStreams()` is false. On the Python side
  `torch_fl/flagos/_streams.py::_device_streams("bpu")` falls into
  `_SharedStreams()` with no getter: `get_raw_stream()` is 0, `set_stream()` and
  `with flagos.stream(s)` are no-ops. `torch_fl.flagos.Stream()` is a
  `_StreamHandle(0, 0)` facade.
- `csrc/runtime/allocator/caching_device_allocator.cc` only queries
  `GetCurrentStreamForDevice` for CUDA/DCU/MUSA/Iluvatar/Kunlunxin/Ascend, so
  every BPU block has `stream == nullptr`. BPU `EventRecord`/`EventQuery` make
  `record_stream()` look complete immediately and the allocator's per-stream
  block separation is effectively absent.
- Every native op blocks until its VPU/TAE submission is done. Submission cost
  is ~155 µs per VPU kernel; a large part of the Qwen3 decode timeline is
  ~1000 elementwise submissions plus ~200 TAE mm calls.

## 2. Sync-point audit

Notation for the async column:

- **enqueue** — no host access to tensor data after entering the op; safe to
  enqueue on a stream once the runtime API accepts a stream and the output /
  input buffers stay valid until completion.
- **sync-first** — the op reads or writes tensor data from the host, or uses a
  library call that is synchronous today. It must wait for the current stream
  before touching the data; after it returns, later stream work is ordered after
  the host work.
- **scratch** — becomes enqueue only after the transient host-written buffer is
  either persistent or reused only after stream completion.

### 2.1 Device-only paths

| path | implementation | current host access | classification |
|---|---|---|---|
| elementwise f32/f16, same-shape contiguous/padded inputs, no `nullptr` operand | `s600_runtime.cc::RunElementwise` → `Runtime::Submit` → `s600_run` (≤16 KB) or `s600_run_ext` (>16 KB) | none after dispatch; `at::empty` output | **enqueue** (no-scratch subset). Small buckets currently use the copy API, which is synchronous and owns fixed session buffers; see §5. |
| `mul/add/sub/div/rsub.Scalar` f32/f16 contiguous self | `BinaryScalar`; scalar value is in `Runtime::ScalarBuffer` (created on first use, immutable afterwards) | first use fills the cached scalar buffer on the host; later calls read only | **enqueue** once scalar buffer exists (first-ever call is sync-first or can stay sync) |
| `pow.Tensor_Scalar` e ∈ {1,2,3,-1,-2,-3} | `PowTensorScalar` → `RunElementwise` one or more mul/rec, `e==1` is `self.clone()` | e==0 is a host fill; e==1 clone is a host copy; e<0 builds intermediate tensors | e==2/3/-2 single fused chain **enqueue**; e==0/-1/1 and multi-op e==-3 need sync/chain handling |
| f16 `silu` (fused `f16.unary560`), f32 `rsqrt/silu/exp/log/...` | `RunElementwise` unary | none | **enqueue** when input needs no `FillScratch` |
| `mm` f16 (TAE) M=1/16, contiguous A, cached weight | `s600_mm.cc::MmF16Impl` → `s600_tae_mm_f16` | weight prepare is synchronous on the first use; TAE call itself is synchronous today (host wait + worker pool) | **sync-first** until TAE gets a stream/async API; then **enqueue** (weight handle immutable; eviction must wait for stream) |
| `mm` M>16 (chunked) | `s600_mm.cc` 16-row blocks, padded tail via host `memset`/`memcpy` into local `pad_a`/`pad_c`, one TAE call per block | host writes/reads the pad tensors; multiple synchronous TAE calls | **sync-first**; later host-pad buffers must be retained until their block completes (or use TAE M support) |
| `bmm` prefill/decode (TAE `s600_tae_bmm_f32`) | `s600_reduce.cc::BmmImpl`; unsupported shapes raise unless `FLAGOS_S600_ALLOW_VPU_BMM=1` is set for debugging; missing TAE always raises | TAE and VPU bmm use internal scratch | **sync-first** until the library exposes async/stream variants; then **enqueue** |
| `mean.dim`, `_safe_softmax`, `_softmax` | `s600_reduce.cc` → `s600_vpu_reduce_f32` / `s600_vpu_row_softmax_f32` | library composes VPU programs internally, currently synchronous | **sync-first** until library async API; then **enqueue** |
| elementwise with broadcast / non-contiguous / `nullptr` operand / derived f16 `relu`/`neg` | `RunElementwise` `FillScratch` + local `scratch` tensors; zeroed `nullptr` scratch | host loop writes scratch; scratch freed at return | **scratch** (see §5) |
| ext-path kernel workspaces | `Runtime::Submit` allocates `ws = at::empty` + `std::memset`, local vector | host memset; local | **scratch** (retain or make persistent) |
| scalar overloads on integer/bool, `BinaryInt` | `s600_runtime.cc::BinaryInt` / `BinaryScalar` int branch: host loop, 0-dim device tensor for scalar | host reads/writes | **sync-first** |
| host fast path (`FLAGOS_S600_HOST_MAX_ELEMS>0`) | `TryRunUnaryHost`/`TryRunBinaryHost` in `s600_runtime.cc` | host loop over device memory | **sync-first**; default is 0 (off) |

### 2.2 Host-touching paths (must `stream_sync()` before touching data)

| path | file | host work |
|---|---|---|
| `embedding`, `index_select`, `cat`, `arange`, `ones`, `zeros`, `full`, `scalar_tensor`, `lift_fresh`, `fill_`, `zero_`, `tril`, `where`, `masked_fill`, `isneginf`, comparisons, `any`/`all`, `isin`, `bitwise_*`, `cumsum`, `argmax`, `max`, `max.dim`, `sum`, `sum.dim_IntList` | `s600_small_ops.cc` | every op walks host-mapped tensor memory directly (including `memcpy` in `index_select`/`cat` and `std::vector` staging in `argmax`/`max`/`sum`) |
| `FillScratch` | `s600_runtime.cc` | host loop reads source, writes bucket scratch (odometer) |
| `BinaryInt`, int/bool scalar, `pow(..., 0)` fill | `s600_runtime.cc` | host loop reads/writes; creates 0-dim device tensors |
| `_local_scalar_dense` (`.item()`, Python scalar extraction) | `csrc/aten/copy_ops.cc` | `BlockingMemcpy` D2H |
| `_to_copy` f16↔f32 (BPU branch) | `copy_ops.cc` `_to_copy` (`USE_BPU` arm) | `self.contiguous()` + `BlockingMemcpy` D2H, CPU cast, `BlockingMemcpy` H2D |
| `_to_copy` same dtype/device | `copy_ops.cc` | `self.clone()` / `.contiguous()` |
| `copy_` same layout/dtype | `CopySameDevice` → `BlockingMemcpy` | host `memcpy` + cache maintenance |
| `copy_` other layouts/dtypes | `strided_copy_cast_via_cpu` | D2H whole storage, CPU copy/cast, H2D |
| `clone` / `contiguous` contiguous fast path | `CopySameDevice` → `BlockingMemcpy` | host `memcpy` |
| `clone`/`contiguous` expanded view | `bpu_copy.h::StridedCopy` | raw `std::memcpy` on mapped memory + one-byte `::Memcpy` invalidate/clean |
| `clone`/`contiguous` other non-contiguous | `contiguous_ops.cc::copy_strided_via_host` | D2H storage, CPU strided copy, H2D |
| `_copy_from` / cross-device | `CrossDeviceMemcpy`/`BlockingMemcpy` | host copy |
| `.cpu()`, `.to("cpu")`, `.tolist()`, `.numpy()` (via `_local_scalar_dense`/D2H) | `copy_ops.cc` | `BlockingMemcpy` D2H |
| `CachingDeviceAllocator::release_cached_blocks` / `empty_cache` / `_shutdown_allocator` | `caching_device_allocator.cc` | frees blocks with `hb_bpu_mem_free` without any BPU wait |
| `MemoryManager::memcpy_` / `Memset` (memcpy/host ops) | `csrc/runtime/accelerator/bpu/memory.cc` | direct host memory access |

### 2.3 Library / core synchronization gaps

- `BlockingCopyGuard::DrainCurrentQueue` (`copy_ops.cc`) has arms for
  Ascend/CUDA/DCU/MUSA/GCU/Kunlunxin/Iluvatar/Cambricon but **not BPU**. Today
  this is harmless because nothing is in flight; under async every blocking
  copy must wait for the current BPU stream before reading or writing.
- `bpu_copy.h::StridedCopy` and small ops do not go through
  `BlockingCopyGuard` at all; they need an explicit `stream_sync()` hook.
- `CachingDeviceAllocator::allocate` leaves `stream == nullptr` for BPU;
  `find_free_block` therefore treats every block as same-stream.
  `record_stream()`'s BPU events complete immediately (host timestamp), so
  cross-stream lifetime is not protected. `release_cached_blocks` has no BPU
  wait before `device_free`.
- `MemoryManager::memcpy_` is used both by blocking copies and by
  `CachingDeviceAllocator::copy_data`; there is no BPU stream parameter and
  `MemcpyAsync` is just a synchronous copy.
- `s600_runtime.cc::Runtime` holds one `s600_ctx` and a `RuntimeMutex` across
  every submit. `s600_mm.cc` / `s600_reduce.cc` take the same mutex, so all
  BPU submissions are serialized on the host today.
- TAE `s600_tae_bmm_f32` / `s600_tae_mm_f16*` explicitly use per-process
  scratch and a shared worker pool (not thread-safe; bulk memcpy in/out);
  `s600_vpu_*` helpers also compose internal scratch. They cannot be treated
  as enqueueable until their APIs accept a stream (or they become per-stream
  safe).
- `s600_mm.cc` weight cache eviction calls `s600_tae_mm_f16_weight_free`
  immediately; under async this can free a weight handle still referenced by
  a queued mm. Qwen3-0.6B uses 197 weights < 256 entries so it does not evict
  in practice, but the rule must be fixed before general async.
- Host writes in the small-op layer / `FillScratch` / `BinaryInt` write
  flag-0 device memory directly without an explicit cache-clean call; current
  correctness relies on the existing synchronous handoff. An async design
  should make host→device handoff explicit (one clean per buffer, or route
  through `MemoryManager::memcpy_`/runtime API).

## 3. Stream layer design

### 3.1 Runtime API requirements (to agree with the `s600-ops` owner)

To make the torch_fl side implementable without guessing, the async API should
provide (names illustrative):

1. Opaque `s600_stream` created from `s600_ctx`; a process/context default
   stream; `s600_stream_sync(ctx, stream)`; `s600_stream_query`; a device-wide
   `s600_sync(ctx)` that drains all streams.
2. Async submit for the VPU paths that **does not wait** and takes an
   `s600_stream*`, for both zero-copy (`s600_run_ext*` with caller flag0
   pointers) and copy (`s600_run`-like) flavours. For the copy flavour, state
   the buffer ownership: either the runtime keeps a per-stream ring of session
   tasks/buffers, or the caller supplies an async handle/event per submission.
   A fixed session buffer set cannot have two submissions in flight.
3. Optional event/fence primitives (`s600_event_*` / `stream_wait_event`), or a
   documented completion handle returned by submit, needed by the caching
   allocator and the scratch pool.
4. Async/stream-aware variants of `s600_tae_mm_f16`, `s600_tae_bmm_f32`,
   `s600_vpu_bmm_f32`, `s600_vpu_row_softmax_f32`, `s600_vpu_reduce_f32` (or
   an explicit guarantee that they only wait for the current stream and do not
   interfere with queued VPU work).
5. `s600_ctx` sharing: `csrc/runtime/accelerator/bpu/stream.cc` is in the
   runtime library, while `libs600ops.so` and `s600_ctx` are currently opened
   and owned by `csrc/aten/backends/bpu/s600_runtime.cc` (`Runtime`). We need
   one shared context/handle. Options:
   - expose a small bridge in `runtime/accelerator/bpu/` that owns
     `dlopen`/context/stream and let `s600_runtime.cc` call it (cleanest
     layering, slightly more code moves), or
   - keep `s600_runtime.cc` as the owner and have `stream.cc` call exported
     `s600::Stream*` bridge functions (fewer moves, but a runtime→aten
     dependency on the BPU backend).
   The C++/Python stream API cannot be finalized before this is chosen.

### 3.2 C++ side

- `csrc/runtime/accelerator/bpu/stream.cc`:
  - `Stream_t` = runtime stream handle (or a small `BpuStream*` wrapper if the
    runtime handle can be null; never return the old `0x1` sentinel).
  - Per-device default stream (lazy, process-lifetime like the allocator) and
    `thread_local` `current_stream` map per device. `GetCurrentStreamForDevice`
    returns the thread's current stream (defaulting to the default stream).
  - `StreamCreateWithPriority`/`StreamCreate` create owned streams;
    `StreamDestroy` releases them (defer if work is pending, or sync first);
    `StreamSynchronize` → runtime stream sync; `StreamQuery` → runtime query.
  - Events: real runtime events if available; otherwise a conservative
    `EventRecord` records the stream and `EventQuery` returns not-ready until
    that stream is synced (never claim completion before the work is done).
  - `BlockingCopyGuard::DrainCurrentQueue` gets a `USE_BPU` arm that
    synchronizes the current stream (or `DeviceSynchronize` if no stream
    handle is available yet).
- `csrc/runtime/guard.h`: set `FLAGOS_GUARD_HAS_PLATFORM_STREAM` for BPU (or
  add an explicit BPU arm) so `getStream`, `getDefaultStream`, `exchangeStream`,
  `getNewStream`, `synchronizeStream`, `record`, `block`, `queryEvent`,
  `recordDataPtrOnStream` use the BPU registry. `HasGuardedStreams()` then
  exposes `_C._get_current_raw_stream`.
  - `getNewStream` should create a real runtime stream (not return the current
    one) for `flagos.Stream()`.
  - `synchronizeDevice` → BPU `DeviceSynchronize` (drain all streams).
- `csrc/runtime/accelerator/bpu/device.cc`: `DeviceSynchronize` drains the
  runtime device (all streams/tasks), not a no-op.
- `csrc/runtime/allocator/caching_device_allocator.cc`:
  - add BPU to the `GetCurrentStreamForDevice` branch so blocks are bound to
    their allocation stream (`find_free_block` already requires matching
    stream);
  - make `record_stream`/`process_events` use real stream events (or
    conservatively synchronize the producer stream on `record_stream` until
    events exist);
  - in `release_cached_blocks`/`empty_cache`/`shutdown`, drain BPU work before
    `device_free` (like Ascend's `WaitForAscendEagerSubmissions`) so cached
    device memory cannot be returned to the driver while a queued kernel still
    reads/writes it.
- `csrc/runtime/accelerator/bpu/memory.cc`: decide whether `Memcpy`/`Memset`
  drain the current stream internally (simplest, correct) or take an explicit
  stream; `MemcpyAsync` should either enqueue a real async copy or remain
  documented-synchronous. `copy_data` used by the allocator must follow the
  same rule.

### 3.3 Python side

- `torch_fl/flagos/_streams.py`:
  - add a BPU stream adapter (`_device_streams("bpu")`) that uses
    `torch.accelerator.current_stream` / `set_stream` / `with stream:` and
    `_C._get_current_raw_stream`; `create()` should return a real
    `torch.Stream(device=torch.device("flagos", index), priority=...)` once
    `getNewStream` is real (today `_GuardStreams.create` returns the current
    stream).
  - `_runtime()` / `get_raw_stream()` then return the real handle; `set_stream`
    and `stream_scope` actually switch the current stream.
- `torch_fl/flagos/__init__.py`:
  - `Stream.__new__` currently special-cases only dcu/metax/musa for a native
    `torch.Stream`; add `bpu` or let the adapter return the guard stream.
  - `Event`: until runtime events are exposed, the existing host-timed event
    calls `synchronize()` on record (safe but drains everything). Once real
    events exist, record on the selected stream and implement
    `query`/`wait`/`elapsed_time` with them.
  - `torch_fl.flagos.synchronize(device)` already calls `_C._synchronize` →
    `DeviceSynchronize`; verify `torch.accelerator.synchronize` and
    `Stream.synchronize()` both reach the BPU implementations.
  - `Tensor.record_stream` compatibility already coerces handle objects to a
    PrivateUse1 `torch.Stream`; with real stream ids this reaches
    `recordDataPtrOnStream` once enabled in `guard.h`.

### 3.4 Stream sync hook in the ops

Introduce one hook, e.g.

```cpp
namespace flagos::bpu::s600 {
// Wait for all queued work on the current stream. No-op when async is off.
void StreamSync(const char* why);
}
```

- `FLAGOS_S600_ASYNC=0` (default initially): `StreamSync` is a no-op and the
  code path is identical to today.
- `FLAGOS_S600_ASYNC=1`: `StreamSync` calls the runtime stream sync for the
  current stream (or `DeviceSynchronize` until stream APIs are complete).
- Call sites: every **sync-first** / **scratch** path in §2 (`FillScratch`,
  small ops, `BinaryInt`, `_local_scalar_dense` via `BlockingCopyGuard`,
  `copy_`/`clone`/`contiguous`/`_to_copy`, `mm`/`bmm`/`reduce`/`softmax`
  library calls, allocator `empty_cache`/`record_stream` until events exist,
  scalar buffer first fill, `PowTensorScalar` e==0/e==1/intermediates, mm M>16
  pad handling, host fast path when enabled).
- Keep a debug counter/log (`FLAGOS_S600_ASYNC_DEBUG=1`) so a model run can
  report which ops still drain the stream. That is the main tool for the
  phase-1/phase-2 decisions.

## 4. Async toggle and validation

- `FLAGOS_S600_ASYNC`: default **0** while developing; set to 1 to enqueue.
  Read at runtime init (or cached with an env override) so tests can run the
  same process only one mode. `0` must remain bit-identical/behaviorally
  identical to the current path.
- `FLAGOS_S600_ASYNC_DEBUG=1`: count/log `StreamSync(reason)` calls and
  optionally submit/queue depth; use for profiling and to spot a missing sync
  point (an async model whose output differs from sync almost always means a
  host read/write or scratch reuse without a wait).
- **Correctness tests** (add to `tests/unit/bpu/`):
  1. stream identity/current stream: default stream, `Stream()`,
     `set_stream`, `with flagos.stream(s)`, `Stream.synchronize`, `query`,
     raw handle non-zero and distinct for a new stream; `get_raw_stream`;
     `Event` record/query/wait; `torch.accelerator` stream APIs.
  2. `.item()`/`.cpu()`/`.tolist()` immediately after an async op returns the
     right value; host ops (`sum`, `argmax`, `cat`, `clone`, `embedding`,
     `_to_copy`, `copy_`) immediately after async ops read the right data.
  3. allocator hazards: allocate/free/allocate same sizes, cross-stream
     `record_stream`/`wait_stream`, `_empty_cache()` with work queued.
  4. A/B outputs: for a list of single ops and for Qwen3, run with
     `FLAGOS_S600_ASYNC=0` and `=1` and compare (tokens exact; logits within
     tolerance / bitwise where expected).
  5. Streak test: many decode steps back-to-back without touching outputs
     (checks queue depth, scratch reuse, binding/task cache under async).
- **Qwen3 validation**: strict probe with `FLAGOS_LOG=fallback` and
  `--strict --generate 4` for both async off and on; tokens must remain
  `[13, 576, 11652, 374]`, `FALLBACK=0`; benchmark `bench_prof2` for
  per-phase (first/warm prefill, decode) and per-op; compare against the
  synchronous baseline (`~1.64s / 1.00s / 0.556–0.558s` at `8eae9a2`).
- **Performance acceptance**: async should reduce host wall time, not just
  move it; queues should not grow unbounded (bounded in-flight depth is a
  runtime/stream property). If TAE/VPU library calls remain synchronous they
  act as barriers, so measure the "sync count per step" alongside time.

## 5. Buffer, scratch and lifetime hazards

This is the part most likely to produce silent wrong answers; the rules below
are the contract for the implementation.

| buffer | who writes | who reads | hazard under async | rule |
|---|---|---|---|---|
| op output (`at::empty`/bucket `out_buf`) | VPU/TAE/library kernel | later queued kernels, eventual host op | same-stream allocator reuse is FIFO-safe; cross-stream reuse is not; host access before completion is unsafe | same-stream reuse allowed; `record_stream`/events for cross-stream; host ops call `StreamSync` first |
| inputs produced by previous async op | earlier kernel | next kernel | host-side copy (`s600_run`, `FillScratch`, `memcpy`) or library call must not run before the producer | use device-to-device binding/ext async; any host read/copy syncs current stream first |
| copy-path fixed session buffers | runtime (`s600_run`) internal | runtime task | two queued copy submissions could overwrite the same session buffer while the first task runs; `s600_run` is synchronous today | default: keep copy path synchronous until runtime provides per-stream ring/multi-task copy; async first targets ext path (see below) |
| host-written scratch (`FillScratch`, `nullptr` zero scratch, ext workspace, `BinaryInt` 0-dim, `pow` exponent/pad tensors) | host C++ loop | VPU kernel | scratch tensor is local and destroyed after submit; allocator can reuse the block for the next **host write** while the earlier kernel still reads it | (a) make constant operands persistent (shared zero/one bucket, cached scalar, cached exponent); (b) for general broadcast scratch, use a per-stream deferred-free pool: only reuse a block after its recorded event/stream completes; (c) until then, keep these ops sync-first |
| persistent shared buffers (`Runtime::ScalarBuffer`, zero scratch, cached weights) | host/TAE once | many kernels | first fill must happen before any enqueue that reads it; eviction/free must wait for all readers | fill while holding the mutex and before submit; treat as immutable; defer weight eviction until stream completion |
| TAE weight handles (`s600_mm.cc`) | `s600_tae_mm_f16_weight_prepare` | mm tasks | `s600_tae_mm_f16_weight_free` on LRU eviction while a queued mm still uses it | defer free via stream/event or sync before evict; keep 197-weight Qwen3 set resident (LRU 256) |
| library internal scratch (TAE mm/bmm worker pool, TAE bmm per-process buffer, VPU reduce/softmax/bmm scratch) | library | library | not thread-safe / not stream-aware today | treat library calls as stream barriers until the library API accepts a stream; keep `RuntimeMutex` serialization |
| TAE bmm caller buffers | TAE bulk memcpy in/out | TAE | header says it bulk-copies caller memory; if async, its internal copy must be ordered on the stream and caller buffers stay alive | require TAE stream-aware API; do not queue current synchronous call |
| `CachingDeviceAllocator` free blocks | allocator | future allocations | `free_block` returns to pool / `empty_cache` calls `hb_bpu_mem_free` without waiting; cross-stream events are fake; `copy_data` is a host copy | add BPU stream to allocation pool; real events or sync on `record_stream`; drain before driver free/empty_cache |
| host fast path outputs / small-op outputs | host loop | later kernels | host write not ordered after prior async reuse of the block until `StreamSync`; cache clean needed before VPU reads | `StreamSync` at entry; explicit clean or documented coherent mapping; host fast path stays off by default |

### Copy path vs ext path (important)

The current default for buckets ≤16 KB is the copy API `s600_run` because it
keeps one fixed task/session per kernel and avoids rebinding when output
pointers rotate. Qwen3 decode has ~1000 elementwise ops; a zero-copy ext
submission uses one binding/task per distinct pointer set, and the runtime task
budget is 900 (640 bindings + mm/reduce sessions). Earlier `COPY_MAX_BYTES=0`
was slower (0.75 s vs 0.63 s decode) precisely because of binding churn.

For async, there are two viable directions, and the choice affects how much can
be overlapped:

1. **Async ext path first**: enqueue only zero-copy ext submissions (caller
   output + inputs); keep the copy API synchronous (or use it only when no
   prior work is pending). This is the smallest correct first step for
   arithmetic on large/prefill buckets; decode's many small buckets will stay
   synchronous unless the binding budget can hold their pointer sets.
2. **Async copy API with a ring**: the runtime gives each copy submission its
   own task/binding from a small per-stream ring (e.g. 2–4 per kernel), and
   the caller keeps the input/output alive until completion. That is the path
   that unlocks decode elementwise overlap without exceeding the 900-task
   budget. It requires the runtime API to expose submit ownership/completion
   (see §3.1) — worth requesting explicitly.

## 6. Recommended rollout

- **Phase 0 (implemented)**: stream identity, per-device current stream,
  `StreamCreate`/`Destroy`/`Query`/`Synchronize`, guard integration
  (`FLAGOS_GUARD_HAS_PLATFORM_STREAM`), Python `_streams` BPU adapter,
  `flagos.Stream`/`Event` BPU branches, `StreamSync` hook (no-op while
  `FLAGOS_S600_ASYNC=0`) with `FLAGOS_S600_ASYNC_DEBUG=1` counters exposed as
  `_C._s600_async_debug_stats()`, `BlockingCopyGuard` BPU drain,
  `DeviceSynchronize` forwarding, per-stream allocator pools, and stream API
  tests. With synchronous execution there is no pending work after record.
- **Query semantics with async enabled**: only the default stream submits
  asynchronously. A stream query records and polls a reusable SDK marker;
  an event polls the point captured at its last record. Both include deferred
  copy-outs. If the SDK cannot report completion, pending work is treated as
  incomplete until synchronization. Disabling new submissions does not retire
  old ones. Synchronous owned streams do not clear the default stream's state.
- **Phase 1 (first real async)**: with runtime `s600_run_ext*` stream support,
  async-enable only **no-scratch elementwise ext ops** and persistent-scalar
  scalar ops; every other op calls `StreamSync` first. Measure Qwen3; expect
  meaningful overlap for prefill and for decode ops that use ext buckets; the
  copy path / broadcasts remain barriers.
- **Phase 2**: async copy API ring; persistent zero/one/scale scratch and a
  deferred-free broadcast scratch pool; then most `mul.Tensor`/`add`/`pow`/
  `rsqrt`/`neg`/`silu` become enqueueable. Add allocator real events /
  per-stream pools.
- **Phase 3**: stream-aware TAE mm/bmm and VPU reduce/softmax/bmm APIs;
  multi-stream with either real independent queues or documented host
  serialization; profile and tune copy threshold / in-flight depth.
- **Multi-stream semantics**: if the runtime still has one device queue/worker
  pool, multiple Python streams should be accepted (for API compatibility) but
  serialized by a single device mutex; `StreamSynchronize`/`Event` then drain
  the shared queue. Only claim independent streams when the runtime actually
  has independent queues; correctness first.

## 7. Open questions for the runtime API

1. Stream/context ownership and where `s600_ctx` lives (aten owner vs runtime
   bridge); is `s600_stream` per context or per device?
2. Does async submission accept caller flag0 pointers directly (zero-copy),
   and what does it do for the copy API's fixed buffers? Is a per-stream ring
   or submit ticket available?
3. How are completion/events exposed (for allocator `record_stream`, scratch
   pool, and `Event`)?
4. Do `s600_tae_*`/`s600_vpu_*` high-level helpers get a stream/async variant,
   or will they remain synchronous and act as barriers?
5. Is a single device queue acceptable for all torch streams initially, or
   will there be multiple independent queues?

## 8. Phase 1 implementation and measurements

### 8.1 Stream bridge

- `s600_stream.cc` now owns the runtime stream handle per torch stream:
  default/owned streams call `s600_stream_create(ctx)` lazily (through
  `Runtime::CreateAsyncStream`, so `s600_ctx` stays owned by the BPU backend);
  `StreamSynchronize` calls `s600_stream_sync`; `DeviceSync` calls
  `s600_ctx_sync`; `EventSynchronize` waits the event's recorded stream;
  `StreamWaitEvent` conservatively waits the producer stream. All of this is a
  no-op when the loaded libs600ops lacks the optional async symbols.
- `StreamSync(reason)` (the sync-first hook) drains the context with
  `s600_ctx_sync` when `FLAGOS_S600_ASYNC=1`. The runtime has one global FIFO
  queue and one hardware core, so this is the conservative wait for host
  accesses and guarantees deferred copy-path outputs are materialised; it is
  also what keeps a sync-first op on a non-default torch stream from reading a
  pending default-stream result. With `FLAGOS_S600_ASYNC=0` it is still a
  no-op.
- `FLAGOS_S600_ASYNC=1` async-enables only:
  - `RunElementwise` with no broadcast/derived/`nullptr` scratch (every input
    passes `CanUseDirectly` with scale 1.0), no host fast path, no workspace,
    on the default torch stream;
  - `BinaryScalar` on f32/f16 with a direct `self` and a cached immutable
    scalar buffer (the first fill of the scalar buffer syncs inside
    `ScalarBuffer`, later uses enqueue);
  - the `PowTensorScalar` fast paths that lower to `RunElementwise` (e=2/3/-2,
    etc.); e=0/non-integer fills and e=1 clone stay sync-first.
  Everything else (scratch/broadcast elementwise, host small ops, copies,
  `_to_copy`, TAE mm/bmm, VPU reduce/softmax, int/bool binary) calls
  `StreamSync` first.
- Copy path: `s600_run_async` copies inputs into its ring at enqueue but writes
  the caller output only when the runtime drains at sync. The Runtime keeps
  `pending_copy_out_` ranges and drains before any later async submission whose
  input or output overlaps them, so a copy output is never consumed as a
  host-copied input or reused as an output while stale. Ext path:
  `s600_run_ext_async` with `clean_mask` = every present buffer and
  `invalidate_mask` = every OUT buffer (same cache-maintenance semantics as
  `s600_run_ext`); ext→ext chains rely on the runtime's FIFO ordering and add
  their output to `pending_ext_out_` so a later copy-path enqueue (which
  host-copies inputs at enqueue) drains first. Both pending lists are cleared
  on a successful `s600_ctx_sync`/`StreamSync`. With the arena runtime
  (`1322fd2`) relaunched kernels stay resident and do **not** drain on kernel
  switch; only legacy `reloc == NULL` kernels still drain on image changes.
- `CachingDeviceAllocator` keeps per-stream pools; `at::empty` outputs are
  unchanged. Copy outputs are protected by the pending-range checks above; a
  raw zero-copy consumer (e.g. `_device_view` / numpy over mapped memory) is
  not a monitored host access and must follow an explicit sync.
- Diagnostics: `FLAGOS_S600_ASYNC_DEBUG=1` still reports `StreamSync` counts by
  reason; `_C._s600_async_drain_stats()` reports the subset of those calls that
  actually found pending async work (`AsyncWorkPending()` was true before the
  drain), which separates real barriers from no-op hooks;
  `_C._s600_runtime_stats()` also returns `ext_submits`, `copy_submits`,
  `dependency_syncs`, `fallbacks` and the runtime's cumulative
  `s600_get_cache_stats()` fields (`hits`, `misses`, `rebinds`,
  `task_evictions`, `ntasks`, `nsessions`).

### 8.2 Qwen3-0.6B measurements (board, `cf4d2f7`, clean env)

Interleaved runs, one process per mode, `bench` script with 3 warm prefills
and 5 decode steps (median):

| mode | first prefill | warm prefill (median) | decode model (median) |
|---|---|---|---|
| `FLAGOS_S600_ASYNC=0` | 1.666 s | 0.946 s | 569.4 ms |
| `FLAGOS_S600_ASYNC=1` | 1.604 s | 0.943 s | 547.8 ms |

Logits for prefill and first decode were bit-identical between the two modes
(`max_abs = 0.0`, argmax 13 / 576); strict probe async=1 and async=0 both:
`error: None`, 147 native rows / 0 non-native, tokens `[13, 576, 11652, 374]`,
`top1 13/576`, no `cpu_fallback`. Full `tests/unit/bpu/` passes in both modes
(348 passed, 15 skipped).

`FLAGOS_S600_ASYNC_DEBUG=1` (async=1, Qwen3):

- prefill: 3111 sync hook calls. Top: `blocking_copy` 962, `fill_scratch` 652,
  `elementwise` 510 (was 906 with async=0), `mm` 197, `strided_copy` 168,
  `mean` 113, `small_op:cat` 113, `small_op:fill` 84, `bmm` 56,
  `null_scratch` 56, `small_op:scalar_tensor` 56, `scalar_binary` 28,
  `small_op:ones/tril/where` 28 each, `softmax` 28. `pow_scalar` and
  `scalar_cache_fill` drop out of the per-op list (the first scalar fill is
  the only `scalar_cache_fill`).
- decode (2 steps): 5559 hook calls. Top: `blocking_copy` 1706,
  `fill_scratch` 1360, `elementwise` 1076 (was 1812), `mm` 394, `mean` 226,
  `small_op:cat` 226, `strided_copy` 224, `bmm` 112, `null_scratch` 112,
  `scalar_binary` 56, `softmax` 56.
- Async submissions in one benchmark process: `ext_submits=1236`,
  `copy_submits=2440`, `dependency_syncs=0`, `fallbacks=0`. The runtime cache
  reported `ntasks=900` (at the 900-task budget), `task_evictions=4861`,
  `rebinds=269`, `nsessions=55` — the same counters as async=0 on this run;
  task-budget pressure is real but async mode did not add evictions.

### 8.3 Remaining barriers (Phase 2/3 candidates)

1. `blocking_copy` (962 prefill / 1706 decode-2-step): `_to_copy`
   f16↔f32 host round-trips dominate; a device cast kernel would remove them.
2. `fill_scratch` (652 / 1360): broadcast/non-contiguous/derived operands.
   Needs a persistent zero/one scratch and a deferred-free broadcast scratch
   pool (Phase 2).
3. Library calls remain sync-first: `mm` (197 / 394), `mean` (113 / 226),
   `bmm` (56 / 112), `softmax` (28 / 56), plus TAE/VPU stream-aware APIs.
4. Host small ops (`cat`, `fill`, `where`, `tril`, `ones`,
   `scalar_tensor`, `argmax`) and `strided_copy` (expanded clone) remain
   sync-first by design.
5. Copy path only overlaps when its deferred output is not consumed before a
   sync; a copy→ext or copy→copy chain drains first via `async_dependency`
   (zero occurrences in the Qwen3 run above, but the guard is required for
   correctness).

## 9. s600-ops `1322fd2` arena ABI and results

### 9.1 ABI update

`s600-ops 1322fd2` packs every relocated kernel image into one shared 64 MiB
arena slot and applies its relocation table on first use, so switching kernels
no longer copies the image or drains the queue. `s600_kernel_t` grew two
trailing fields:

```c
typedef struct { uint32_t off; uint32_t kind; } s600_reloc_t;
/* KernelDesc now ends with: */
const s600_reloc_t* reloc;
size_t nreloc;
```

`csrc/aten/backends/bpu/s600_runtime.cc` mirrors `RelocDesc` and extends
`KernelDesc`; `static_assert(sizeof(KernelDesc) == 88)` guards the ABI so a
mismatch fails at compile time instead of letting `s600_vpu_kernel_make_n`
overrun the stack. The VPU/TAE `make_n` helpers fill `reloc/nreloc`; torch_fl
leaves them alone. `s600_vpu_image_len` / `S600_VPU_IMAGE_LEN` are unchanged.
The pending-ext/pending-copy range checks from §8.1 stay in place: they protect
host-copied copy inputs and deferred copy outputs, and ext→ext chains rely on
the global FIFO ordering, which the arena preserves across kernels.

### 9.2 Verification and measurements

Board `cf4d2f7` → runtime `1322fd2` (libs600ops.so 3,752,648 B), clean env:

- `pytest tests/unit/bpu/`: async=0 **348 passed, 15 skipped**; async=1
  **348 passed, 15 skipped**.
- Strict probe both modes: `error: None`, 147 native / 0 non-native, tokens
  `[13, 576, 11652, 374]`, top1 13 / 576, no `cpu_fallback`.
- `bench_prof2` (final build):
  - async=0: first prefill **1.644 s**, warm prefill **0.988 s**, decode
    `[621.4, 517.6, 537.1] ms` (steady 517.6–537.1 ms).
  - async=1: first prefill **1.584 s**, warm prefill **0.944 s**, decode
    `[577.5, 494.0, 494.9] ms` (steady 494.0–494.9 ms).
- Longer in-process benchmark (3 warm prefills, 5 decode steps, medians):
  - async=0: first **1.635 s**, warm **0.906 s**, decode **527.0 ms**.
  - async=1: first **1.580 s**, warm **0.900 s**, decode **494.9 ms**.
  - Prefill/first-decode logits are still **bit-identical** (`max_abs = 0.0`)
    and the token sequence is unchanged.
- Versus the pre-arena runtime (`cf4d2f7`), async=0 decode improved from
  ~560–569 ms to ~508–527 ms and async=1 from ~548–554 ms to ~494–496 ms; the
  arena removed the per-kernel-switch image copy/drain from both modes.

### 9.3 Runtime stats and actual drain barriers (async=1, Qwen3)

Per-phase diagnostics (`_s600_runtime_stats()` reset per phase; runtime cache
stats cumulative):

- Whole benchmark process: `ext_submits=1236`, `copy_submits=2440`,
  `dependency_syncs=0`, `fallbacks=0`; cache `ntasks=900` (budget),
  `task_evictions=4861`, `rebinds=269`, `nsessions=55` — same cache counters as
  async=0, so enabling async did not add evictions on this run.
- Prefill phase: `ext_submits=309`, `copy_submits=115`; 3111 `StreamSync`
  hooks but only **424 actual drains** (`_C._s600_async_drain_stats()`):
  `elementwise` 143, `mean` 113, `blocking_copy` 56, `mm` 56,
  `small_op:ones` 28, `small_op:cat` 28. `bmm`, `softmax`, `fill_scratch`,
  `null_scratch`, `strided_copy` had **0 actual drains**.
- Decode (2 steps): `ext_submits=0`, `copy_submits=792` (decode tensors are
  in the copy-path size class); 5559 hooks but **792 actual drains**:
  `elementwise` 286, `mean` 226, `blocking_copy` 112, `strided_copy` 56,
  `mm` 56, `small_op:cat` 56. `bmm`, `softmax`, `fill_scratch` again had
  **0 actual drains**.

Interpretation: after the arena change the queue can stay busy across kernels,
so the real limit is our own sync-first hooks. `mean` is a true barrier on
every call; `mm` drains 56 times per phase; `bmm`/`softmax` hooks never
actually drained pending async work in this Qwen3 run because another
sync-first op already drained just before them (they remain important once the
earlier barriers go away). Sync-first `elementwise` (broadcast/scratch,
enclosing `fill_scratch`), `mean`, `blocking_copy` (`_to_copy` host roundtrip),
`mm`, `cat`/`ones` and `strided_copy` are the current actual barriers.
Decode submits are almost entirely copy-path (each copy submit is drained
one-for-one; `dependency_syncs=0`), so the next decode win requires either fewer
sync-first ops or making the copy path not require a full ctx drain.
