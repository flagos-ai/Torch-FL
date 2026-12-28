# S600 In-house Graph Compilation + cudagraph-like Replay: Interim Design and Prototype (Revised)

> Design and implementation notes for PR #1170 (branch `s600ops-native`).
> Phase 2 (self-hosted ACU/VPU emitter, complete runtime, full-device
> executor) is documented in sections 6.70-6.72. 2026-12 update:
> 1) Corrected the TAE task count per lead's convention and updated per TAE rowstack: default 394 mm launches
>    (full 3-term precision, replacing the old 591 term count), 711 total tasks; the old 591 is kept for comparison only;
> 2) Added measured numbers from the minimal replay prototype (345ms / drain 92ms);
> 3) Added the `s600_plan.py` plan IR and the 711-task template (bmm bucketed by arbitrary kv_len + shape);
> 4) Multi-core overlap estimates and the runtime/tae/isa interface list.

Constraint: **no hbdk / x86 cross-compilation**; device primitives use only the `s600-ops` VPU/TAE
kernels and fused VPU kernels handwritten by the isa subagent.

## 0. Revised conclusions

* The earlier 1893 was a **dispatcher op count** (`mm` counted as 197 linears, including host-side
  `_to_copy`/`cat`/`clone`, excluding 1490 metadata ops). By **device-task count**:
  * Current **TAE mm**: old implementation 197 linears × 3 terms = 591 tasks; after tae's rowstack
    scheme (`S600_TAE_MM_TERMS=rs`, M=16 row stacking) became the M=1 default, **394
    mm launches deliver full 3-term precision** (k/v 1 launch, the rest 2 launches; whole-token
    TAE mm 4-core wall time 32.4–32.9ms, vs old 105.8ms). **TAE bmm: 56 tasks**
    (1 launch each, batch=48; about 0.43ms per call for short context / shapes TAE supports);
  * Current VPU: ~1103 tasks (elementwise/pow/mean/rsqrt/neg/mul.Scalar/silu/
    softmax etc.); **host/memcpy ops**: `_to_copy`369 + `cat`113 + `clone`56 +
    embedding/arange etc. ~540 (do not occupy device tasks, but consume host time/sync points).
  * Total device tasks: old 3-term ~1750; rowstack default **~1553** (mm 394 counted as
    launches); 2-term rowstack is still 394 launches (different precision/duration, same task count).
* **SDPA cannot be a pure VPU fused kernel in the short term** (VPU f16 matmul is too slow); it can only be
  `2×TAE bmm + 1×VPU softmax (+scale/cast)`, i.e. 336 → **~112 tasks** (4/layer),
  not 28; only if TAE/ACU patches can generate a fused SDPA kernel could it become 28.
* Realistic fusion target (isa fused kernels landed + to_copy/cat/item/metadata eliminated + static KV +
  rope q/k merged + add_rmsnorm):
  * VPU side **~250–261 tasks/token** (rmsnorm 113 + rope 28 + silu_mul 28 +
    softmax 28 + kv write 28 + sdpa_extra 28 + misc 8; residual is 0 iff
    add_rmsnorm is available, otherwise +56);
  * TAE side **394 (rowstack, full 3-term precision; old 591 was term-level) mm + 56 bmm**;
    the 2-term variant is also 394 launches (same task count, different duration/precision);
  * Total **~711 tasks** (rowstack 3-term; 683 if `sdpa_extra` is folded; 767 without add_rmsnorm).
* 4-core floor (uniform 112µs/task): rowstack 711 tasks → 79.6ms/4 =
  **19.9ms (~50 TPS)**; old 591+908 tasks → 101.7ms/4 = 25.4ms (~39 TPS).
  But per TAE measured term/bmm durations (old model), rowstack 3-term counted as 591 terms would be
  higher; the rowstack gain is 394 launches at 32.4–32.9ms wall time (4-core TAE mm for a whole token)
  + bmm + VPU. **Even 711 tasks at a uniform 112µs just barely approaches the 18.9ms target**, and this
  ignores TAE bmm's 0.43ms, inter-layer serialization, and cross-core synchronization; the critical path is still tight.
* Minimal replay prototype (existing libs600api, no prepared/multi-core):
  * Recording one decode step yields **1356 device tasks** (`vpu_copy`906, `vpu_ext`56,
    `tae_mm`197 (3 terms each), `tae_bmm`56, `vpu_reduce`113, `vpu_softmax`28);
    host ops are not recorded.
  * Eager for the same step **490–528ms**; C++ async replay **345ms** (mean of 5 runs;
    first run ~350–355ms); sync replay **397ms**.
  * Async replay breakdown: TAE mm 185ms (including its share of drain; sync mode pure calls 135ms),
    TAE bmm 64ms (sync 42ms), VPU reduce 42ms (sync 21ms), VPU softmax 5.7ms,
    VPU enqueue 48.5ms, **drain total 92ms**.
  * Conclusion: async replay saves only ~52ms over sync; **if VPU can overlap with TAE/mean/softmax
    and the 92ms drain is removed, the lower bound is ~253ms**, close to lead's 250ms goal; the current
    TAE synchronous API + drain at every sync point is the main obstacle. Reaching 250ms requires runtime
    stream-aware/prepared-task/multi-core interfaces, plus parallel/head-split TAE term/bmm.

## 1. Graph statistics (Qwen3-0.6B fp16, board 1322fd2)

Dynamo `dynamic=True, fullgraph=True`, 0 graph breaks: prefill 2904 nodes,
decode 2906 nodes (placeholders 456/512, call_function 714/659, call_method
1733/1734).

* call_function: `linear`197, `getitem`172, `cat`113, `rsqrt`113, `tensor`56
  (prefill only), `scaled_dot_product_attention`28, `silu`28, `arange`5,
  `embedding`1.
* call_method: `mul`369, `to`229, `add`228, **`item`143**, `pow`113, `mean`113,
  `transpose`112, `reshape`112, `view`84, `unsqueeze`57, `expand`57, `neg`56,
  `contiguous`56, `le`1, `float`1, `cos`1, `sin`1.
* The original trace treated 143 `.item()` calls (variance_epsilon / scaling /
  attention_scaling / norm_type) as constants. The backend now keeps reads of
  mutable placeholders in the graph: a stable address is not a value guard.
* TorchDispatch (decode 1 token): 3387 calls, of which 1490 are pure metadata
  (view505, _unsafe_view253, t197, expand168, transpose140, unsqueeze114,
  slice112, alias1), leaving ~1893 ops; of those host/memcpy ~540 and device tasks ~1356
  (mm counted at the high-level call).

### 1.1 Device task attribution (current Qwen3 decode)

| Group | Current | Notes |
|---|---:|---|
| TAE mm | **591** (3-term) / 394 (2-term) | 197 linear (7/layer + lm_head); 3 terms per linear |
| TAE bmm | **56** | 2/layer; one launch covers 16 heads × 3 terms (batch=48) |
| VPU elementwise/scalar | **~962** | mul369, add226, pow113, neg56, mul.Scalar56, rsqrt113, silu28, cos/sin2 etc. (minus mean/softmax below) |
| VPU reduce (mean) | **113** | one reduce per norm; belongs to the RMSNorm group |
| VPU softmax | **28** | 1/layer |
| VPU total (incl. mean/softmax) | **~1103** | |
| host/memcpy (non-device tasks) | ~540 | `_to_copy`369 (RMSNorm 226 + SDPA 140 + 3), `cat`113 (RoPE 56 + KV 56 + 1), `clone`56, embedding/arange etc. |

## 2. Simplification/fusion checklist (with dependencies)

| Pattern | Current (op / device tasks) | After fusion | Savings | Dependency |
|---|---|---|---|---|
| RMSNorm ×113 | 904 op (incl. 226 host to_copy + 678 VPU: pow/mean/add/rsqrt/2 mul) | 113 tasks (1/norm) | -565 VPU, -226 host to_copy | **isa rmsnorm kernel**; optional add_rmsnorm |
| residual add ×56 | 56 VPU add | 0 (folded into add_rmsnorm) | -56 | **isa add_rmsnorm**; otherwise keep 56 |
| RoPE q/k ×56 | 280 op (neg56, cat56, mul112, add56; cat among those is host memcpy) | 28 tasks (q+k merged); or 56 (separate) | -252 or -224 (by op) | **isa rope kernel**; q/k merge needs a single kernel with two inputs; cos/sin precomputed |
| KV cache cat ×56 | 56 host cat | 28 tasks static cache write (or 0 if folded into rope/attention) | -56 host; -28 (if folded) | **model static cache + kv_write/rope_kv kernel**; preallocate `max_len` |
| SiLU-Mul ×28 | 56 tasks (silu+mul) | 28 tasks | -28 | **isa silu_mul kernel** |
| SDPA (short term) | 336 op (2 clone, 2 mul.Scalar, 2 bmm, softmax, 5 to_copy, add) | **~112** = 2 TAE bmm(56) + 1 softmax(28) + 1 scale/cast(28); or 84 if scale is folded away | -224~-252 op | **TAE bmm maintained/extended** (GQA without clone, scale folded into rope/q_norm/softmax); softmax via VPU fused kernel; **pure VPU fused SDPA is infeasible** |
| SDPA (long term) | 336 | 28 | -308 | **TAE/ACU patch generates a fused SDPA kernel**, or at least head-split/dynamic N; needs tae evaluation |
| QKV / gate-up projection merge | 197 linear (591 term) | 113 linear (339 term)? only with new TAE kernel | -84 high-level linear / -252 terms | **new TAE kernel/ACU patch**, not possible short term; 3-term parallel only splits cores, does not reduce tasks; 2-term=394 |
| constant item ×143 | host | 0 | 0 device | already implemented (graph pass) |
| metadata ×1490 | host | 0 | 0 device | eliminated by plan/replay |
| prefill mask where/ones/tril | prefill +84 | 1 (static mask) | prefill -83 | precompute/cache; none for decode |
| cos/sin/arange precompute | 4 | 1 | -3 | position table cache |

## 3. Revised task / time budget

VPU side per lead's convention ~250 (this plan's template 261: rmsnorm 113, rope 28, silu_mul 28,
kv_write 28, softmax 28, sdpa_extra 28, misc 8; 233 without sdpa_extra;
+56 if add_rmsnorm is unavailable).

| Scenario | VPU | TAE mm | TAE bmm | Total tasks | 4-core @112µs | 4-core TPS |
|---|---:|---:|---:|---:|---:|---:|
| old 3-term (term-level mm=591, no fusion) | 1103 | 591 | 56 | 1750 | 49.0ms | 20.4 |
| old fused 3-term (mm=591) | 261 | 591 | 56 | 908 | 25.4ms | 39.3 |
| **rowstack fused (mm=394, add_rmsnorm)** | **261** | **394** | **56** | **711** | **19.9ms** | **50.2** |
| rowstack fused + no add_rmsnorm | 317 | 394 | 56 | 767 | 21.5ms | 46.5 |
| rowstack fused + sdpa_extra folded | 233 | 394 | 56 | 683 | 19.1ms | 52.3 |
| rowstack + 2-term variant (mm=394 launch) | 261 | 394 | 56 | 711 | 19.9ms | 50.2 (lower duration, not adjusted for precision) |

Notes:
* "4-core @112µs" is a task-count floor estimate assuming a uniform 112µs/task (consistent with lead's 25/20ms).
* "TAE measured duration" uses lead's term 0.145ms, bmm 0.43ms, VPU 0.112ms:
  3-term single-core = 591×0.145 + 56×0.43 + 261×0.112 = 85.7+24.1+29.2=139.0ms;
  /4=34.8ms (the 34.5ms in the table uses VPU 250). 2-term = 57.1+24.1+29.2=110.4ms;
  /4=27.6ms. The 52.8 TPS target requires ≤18.9ms; **neither meets it**.
* Our replay measurements (existing libs, no term split, single core): TAE mm 197 calls ~135ms
  (sync replay, ~0.685ms/linear; including call overhead, ~0.228ms/term),
  TAE bmm 56 calls ~42ms (~0.75ms/call), mean 113 ~21ms, softmax 28 ~5.6ms;
  thus the real single-core TAE portion is ~135+42=177ms, higher than the ideal based on 0.145/0.43ms;
  with 4 cores, if terms/heads cannot be split, inter-layer serialization limits it further.
* **Important finding**: `tae_bmm.c` in `s600-ops` supports only 4 logical shapes:
  `M={1,16}, K/N={128,17 or 64,128}` (N=17 for Qwen3 prefill/decode;
  `bmm_logical_shapes`). When recording a long decode step with **kv_len=19**,
  `s600_tae_bmm_f32` returns -1 and `BmmImpl` falls back to `s600_vpu_bmm_f32`
  (bmm still measures ~42–64ms in replay). So long-context decode bmm is currently not on the
  TAE 0.43ms path but the slower VPU fallback; TAE bmm needs dynamic/bucketed N
  (or head-split/fused SDPA), otherwise 52.8 TPS is out of reach.
* **Inter-layer serialization**: even if the total task count suffices, the 28-layer serial chain
  bmm(qk)→softmax→bmm(pv) and the per-layer linear projections lie on the critical path; splitting
  4 cores evenly by task count is only a lower bound. Meeting the target also needs
  head-split/dynamic bmm, a shorter critical path, or 2-term/fewer terms.
* **Prefill**: same task-count structure (mask precomputation saves another 83); the 58ms TTFT target
  likewise needs high parallelism/fusion; current warm prefill ~900ms.

## 4. Plan IR (`torch_fl/accelerator/bpu/s600_plan.py`, implemented)

```text
BufferSlot(id, kind=weight|input|activation|kv|output, shape, dtype, nbytes,
           base, layer_stride, head_stride, token_stride, max_len, ...)
  kv_offset(layer, kv_len, head=0) =
      base + layer*layer_stride + head*head_stride + kv_len*token_stride
ArgSlot(name, kind=tensor|int|float, dtype, index)
Task(kind, kernel, inputs=[slot], outputs=[slot], scalars=(...),
     core=0, stream=0, deps=(), note="")
S600Plan(phase, batch, q_len, dtype, buffers, tasks, argslots, outputs, consts,
         kv_bucket_edges)
  key() -> (phase, batch, q_len, dtype)
  kernel_key(name, kv_len)  # bucket by kv_len only when bucket_edges exist
  task_counts()
PlanCache.get_or_create(key, factory)
PlanCache.kernel_desc(plan, name, kv_len)  # shape-bucketed kernel desc cache; does not rerun FX
KvBucketTable(edges).bucket(kv_len)
build_qwen3_plan_template(tae_terms=3|2, fused_add_rmsnorm=..., ...)
```

* Self-tested (CPU): KV addresses step correctly by layer/kv_len; `PlanCache` hits; without
  bucket_edges, `kernel_key(name, 1) == kernel_key(name, 4096)` (dynamic
  kv_len kernel needs only one desc); with bucket_edges set, buckets are distinguished.
* `build_qwen3_plan_template()` default (rowstack 3-term) generates **711 tasks**
  (261 VPU + 394 mm launches + 56 bmm); `tae_mm_launches=591` reproduces the old
  908-task comparison; `tae_mm_mode="two_term"` keeps the 2-term variant (same 394 launches,
  different precision/duration routing); without `add_rmsnorm` it adds 56 (767). bmm task scalars carry
  `"kv_len"`, and `kernel_key` defaults to `(32,64,128,...,4096)` shape buckets; only
  explicitly disabling `kv_bucket_edges` gives a single dynamic desc.
* Next step: lower the FX graph pass results into `S600Plan` slot/task lists, and replay
  by resolving pointers per slot in C++ `S600PlanRuntime`; the current `RunRecorded` is the
  prototype of the C++ task-list executor (already runs 1356-task timing replay).

## 5. Minimal replay prototype (working; uncommitted in working tree)

C++ changes (`csrc/aten/backends/bpu/s600_runtime.{h,cc}`, `s600_mm.cc`,
`s600_reduce.cc`, `csrc/bindings/module.cc`):
* Env-switch-based recording: `_C._s600_replay_start()` / `_s600_replay_stop()` /
  `_s600_replay_task_count()` / `_s600_replay_run(iters, remap=1, use_async=1)`;
  when not recording, it adds only one bool check.
* Recording points: `Runtime::Submit` (VPU ext/copy), `MmF16Impl` (TAE mm),
  `BmmImpl` (TAE bmm), `MeanDimImpl`, `SoftmaxImpl`.
* Replay: the C++ loop directly calls runtime/DLSYM symbols; **all recorded pointers (inputs, outputs,
  workspace) are reallocated into fresh zero-filled buffers**, avoiding failures of internal scratch
  pointers in the recorded step that would cause SBO/firmware exceptions (currently **timing-only**,
  no numerical verification; semantic replay needs plan slot mapping, next step).
* Measurements (Qwen3 decode 1 token, async=1 recording; WARM=0/2 results identical):
  * eager decode: 490–528ms;
  * recorded tasks: 1356 (vpu_ext 56, vpu_copy 906, tae_mm 197, tae_bmm 56,
    vpu_reduce 113, vpu_softmax 28); host ops (to_copy/cat/clone/embedding)
    are not recorded;
  * async replay: **345ms** (5 iters; first ~350–355ms); sync replay: **397ms**;
  * async breakdown (5 iters): `ms_vpu_copy` 44.8, `ms_vpu_ext` 3.7,
    `ms_tae_mm` 185.2, `ms_tae_bmm` 64.2, `ms_vpu_reduce` 41.7,
    `ms_vpu_softmax` 5.7, `ms_drain` 92.3;
  * sync breakdown (3 iters): vpu_copy 183.4, vpu_ext 11.6, tae_mm 134.8,
    tae_bmm 42.0, vpu_reduce 21.0, vpu_softmax 5.6, drain 0.
* Interpretation: the async queue cuts VPU elementwise enqueue from 183ms to 45ms, but every
  TAE/mm/mean/softmax must be preceded by a `stream_sync` flush (92ms total). **Lower bound without
  drain ~253ms**; to get reliably <250ms and account for host ops (not currently recorded), we need:
  stream-aware TAE/reduce/softmax, prepared-task/multi-core streams, and fusion/static cache to remove
  host ops. Also: the ~145ms gap from eager 490 to replay 345 is exactly the Python/ATen/allocator/part
  of host dispatch that got cut, matching lead's expectation of "cutting part of the ~177ms host time".

## 5.1 Multi-core overlap estimate (VPU vs TAE, using existing multi-core ctx/stream)

Existing multi-core capability (s600-ops `cb07727`, `docs/runtime.md`):
* `s600_open_multi(0, ctxs)` can open core0..3, each core with its own ctx and FIFO/task budget;
  the per-process `hb_bpu_task_alloc` hard limit is ~1016 (total across 4 cores, not per-core), so plan/replay
  must keep live bindings ≤~1000; one enqueue thread per core reaches 3.7–3.9×, single-thread only 2.8×.
* Within a ctx, streams share one FIFO; **there is no ordering guarantee across ctxs**, and joining is currently
  only `s600_ctx_sync()` (no cross-core event API).
* **TAE high-level wrappers (`s600_tae_mm_f16` etc.) carry process-level scratch/worker pools and are
  not thread-safe**: multiple threads in one process cannot call TAE wrappers concurrently; current 4-core TAE needs
  4 processes or new per-core/async TAE APIs from tae/runtime. That means "scheduling tae on core0-3" in a plan
  either uses multiple processes or waits for new interfaces; pure VPU can run in parallel with TAE in **different processes**
  or (if TAE switches to low-level `s600_run_ext_async` + per-core buffers) in different ctxs.
* Dependency constraints: the single-token Qwen3 decode intra-layer chain is
  `... TAE proj -> VPU norm/rope -> TAE qk bmm -> softmax -> TAE pv bmm ->
   TAE o_proj -> VPU residual/norm -> TAE gate/up -> VPU silu_mul -> TAE down ->
   ...`, with most VPU on the critical path; only branches can overlap with TAE (3 QKV branches,
  2 gate/up branches, attention heads, independent launches of 3-term/rowstack, cross-layer
  independent prefetch). So the `92ms drain` cannot be fully removed by "moving to core1/2": part of it is
  real VPU execution time on the critical path; what can be removed is **sync API overhead + truly independent branches**.
* Estimated gains (current replay 345ms):
  * On task count/critical path, old 591-term TAE mm single-core 135ms (sync measured) → rowstack
    expected TAE mm in replay **55–65ms** (lead's expectation; 4-core batch 32.4–32.9ms),
    saving **~70–80ms** on this item alone → replay ~265–275ms; fixing long-kv_len bmm (or
    head splitting) can save another ~20–40ms of bmm.
  * Offloading pure VPU branches to other cores + removing global drain: optimistically removes part of
    the 92ms (assuming 1/3–1/2 is sync overhead/independent branches) → another **30–45ms**; but it
    must wait for TAE/VPU stream-aware support and needs multi-threaded enqueue.
  * Overall: with rowstack + multi-core/async, **replay target can go from 345ms → ~200–240ms**;
    for reliable sub-250ms, the surest wins are rowstack (~70–80ms) + eliminating host ops
    (to_copy/cat/clone, the remainder of the ~145ms eager gap) + fixing TAE bmm for long
    kv_len; VPU/TAE cross-core overlap is a bonus, not the sole source.
  * Note: the above are **old 1356-task replay** numbers (including unfused VPU/scale/copy);
    once pinned to the 711-task fused plan, VPU is only ~261 tasks, its share is smaller,
    overlap gains are smaller too; the main bottleneck returns to TAE mm/bmm and the critical path.

## 6. Interfaces requiring runtime/dispatch scheduling

1. **Prepared task / pre-resolved binding** (highest priority): given the plan's kernel +
   fixed buffer slots, prebuild and cache session/binding; submit only patches parameters +
   TRIG_TASK, skipping the kernel/session lookup and same-pointer-set wait in
   `s600_run_ext_async`.
2. **Stream-aware synchronization primitives**: TAE mm/bmm and VPU reduce/softmax can submit to
   a specified stream, or at least provide a lightweight "wait on an event" interface, avoiding a global
   `stream_sync` before every sync op (measured 92ms/step). If TAE can only use ctx, please provide
   `s600_stream_sync` with TAE concurrency/ordering guarantees, or allow the plan to group VPU segments
   between TAE calls and sync only necessary dependencies.
3. **Multi-core**: `s600_open_multi` per-core ctx + `s600_stream_*`; need cross-stream
   event/wait (the plan's deps/core/stream fields map directly); per-core
   kernel/binding independence; split TAE 3-term across cores and bmm heads across cores.
4. **TAE capabilities**:
   * TAE bmm currently supports only N=17/K=17 (decode) and prefill 16; long decode falls back to
     VPU bmm (slow). Need dynamic/bucketed N or head splitting, or a fused SDPA ACU
     kernel.
   * TAE mm 2-term option (591→394 terms); and whether each term can truly run in parallel on different
     cores (dependencies/accumulation).
5. **Task/binding budget**: currently `S600_MAX_TASKS=900`, long runs `task_evictions=4861`;
   fixed slots in a plan need binding stability (pin/arena) or a sufficiently large prepared cache;
   `s600_get_cache_stats` can be used for regression.
6. **Dynamic-shape kernel construction**: whether fused kernel `eps`/`scale`/`kv_len` are scalar
   patches or built per shape bucket; KV cache layout (token-major `[B,max_len,Hkv,D]`
   or head-major) must agree with fused attention/rope conventions; the plan's
   `kv_offset` is already modeled with configurable strides.
7. Current replay recording hooks/`_s600_replay_*` are prototypes; before the PR they should be stripped or changed to
   a `FLAGOS_S600_REPLAY` compile/runtime switch.

## 6.05 Interface alignment with isa + first FX→plan lowering (2026-12 update)

isa reply (in-house VPU fused kernels):
* The emitter is Python (`kernels/own/own_asm.py`, `own_kernels.py`), producing
  image/blob/patches/reloc/bufs that directly fill the 88B `s600_kernel_t`; two entry points are planned:
  Python-side `make_kernel(op, shape_bucket) -> KernelDesc + image`, and
  C-side `include/s600own.h` + `src/own/*.c` (e.g.
  `s600_own_silu_mul_make(n, &k, imgbuf)`).
* Current kernels have no scalar parameters (eps/scale not patched for now), use shape buckets/dynamic n; f16
  contiguous, fixed buffer order, 256B alignment, **no broadcasting inside the kernel** (weights and
  cos/sin must be pre-expanded by host into row-contiguous layout); no touch of kv_write/attention/GQA/softmax.
* **Closed loop: `silu_mul_f16`** (`[gate, up, out]`, f16x2; single task; small bucket
  0.17–0.48ms incl. host; 3072+ will use a large-bucket packed base); waiting for isa's C table to integrate.
* **Current RMSNorm blocker**: VPU lacks a usable scalar-broadcast-to-all-lanes instruction, so 1-task is not
  promised yet; it may be 2-task or host pre-broadcast, needs confirmation. The plan template therefore keeps
  the `fused_rmsnorm=False` variant: 113 norms use the existing 6-task VPU decomposition
  (pow/mean/+eps/rsqrt/×rsqrt/×weight) → total tasks go from **711 → 1276**
  (4-core @112µs = 35.7ms, ~28 TPS; plus 226 host casts). Until isa finds a scheme,
  use the existing norm path and fuse the 28 silu_muls first.
* **Guarantee/risk**: the existing `s600_vpu_row_softmax_f32` limits `cols <= 64`;
  long kv_len>64 decode softmax and TAE bmm (N=17/K=17 only) must both be solved on the tae/softmax
  side together.
* RoPE: accepting host pre-expanded cos/sin (init-time table by pos/head, e.g.
  max_len4096×q_heads16×D128 f16 ≈16MB); expected layout, whether q/k are merged, buffer order and reloc
  requirements have been confirmed with isa.

**First FX→plan lowering implemented** (`torch_fl/accelerator/bpu/s600_lower.py`,
auto-called by `s600_backend` and attached to `gm._s600_plan`):
* Each FX value gets a `BufferSlot`; metadata (view/reshape/transpose/unsqueeze/
  expand/contiguous/getitem…) uses alias propagation; placeholder → BufferSlot + ArgSlot.
* Custom ops → fused tasks (rmsnorm/rope/silu_mul); SDPA → 2 TAE bmm +
  softmax + scale/cast; linear → rowstack launch (2/linear);
  residual/cat/cast/embedding/position etc. remain explicit tasks.
* Actual Qwen3-0.6B on-board results:
  * prefill (q_len=16): 889 tasks; decode (q_len=1): **834 tasks**;
    buffers 1119/1120, argslots 456/512; `TOK 576` (consistent with eager).
  * decode breakdown: `rmsnorm 113, tae_mm_term 394, rope 56, silu_mul 28,
    tae_bmm 56, softmax 28, sdpa_extra 28, host_cat 57, residual 60,
    host_cast 3, vpu_mul 3, misc 8`.
  * All differences from the 711 template (+123) come from optimizations not yet landed: rope still
    q/k separate (56 vs 28, +28), KV cache still host cat (57 vs kv_write 28, +29),
    add_rmsnorm not landed (residual 60 vs 0, +60), cos/sin cast/scale
    (host_cast 3 + vpu_mul 3, +6). These are exactly the replacement points for later lowering.
* Next steps: a C++ semantic executor that resolves real addresses per plan slot (replacing
  `RunRecorded`'s raw-pointer recording), and first swapping `silu_mul` to the isa kernel.

## 6.1 Torch-FL-side dispatch optimization progress (on top of runtime c2cd7a8)

* `csrc/runtime/accelerator/bpu/memory.cc`: flag0 data buffers from `hb_bpu_mem_alloc(..., 0)` are
  non-cacheable; `Block` records `cacheable=false`, and `flush()` returns directly for flag0 `bpu_mem`
  without calling `hb_bpu_mem_cache_flush` (also benefiting `bpu_copy.h` ::Memcpy probes/cleanup). After
  rebuilding torch_fl on board, measured
  Qwen3 decode (async=1, prefill 16, 3 warm + 5 steps): median **480.3ms**
  (`[478.3,480.3,480.1,482.1,486.1]`), prefill 1.364s; another ~5ms below the
  485.9ms baseline of c2cd7a8.
* Remaining dispatch-side items: simplify flag0 buffer clean/invalidate mask handling on the ext path,
  avoid invalidating non-cacheable TAE f32 outputs, and `task_wait` (1795/step)
  can only be eliminated by async batching/graph replay.
* Note: the trap in `bpu_lock.sh` cannot come after `exec` (exec replaces the shell so the trap
  never runs and the lock remains); changed to a `"$@"` subprocess + trap. A stale lock was once left
  on the board because of this; clean it up after confirming there are no BPU users. Do not touch
  `/tmp/bpu.lock` while tae regression is using it.

## 6.2 Long context (kv_len 17..2048): status, limits and plan (2026-12 update)

### Measurements and limits
- **Passing**: ea2f16e TAE long bmm + rowstack; prompt=16 generation up to 49 tokens
  (kv_len 17..64) matches eager vs s600 token by token.
- **New kv_len=65 blocker (earlier than softmax)**: PyTorch SDPA math (composite fallback when
  PrivateUse1 has no flash kernel) multiplies scale into the **transposed K** in decode:
  `aten.mul.Scalar` shape `[1,16,128,65]` f32 = 133120 elements, exceeding VPU
  `binary.mul` largest bucket **131072** (= 16*128*64 at kv_len 64). `trace_kv65.py`
  located `transpose → mul.Scalar`; both eager and s600 fail there with
  `exceeds the largest 'binary' bucket`. Enlarging the binary bucket could save up to ~128 at most;
  at kv_len=2048 Kᵀ has 4.19M elements, which is infeasible.
- **Solution direction**: explicit SDPA decomposition, **multiply scale into Q** (`[B,H,1,D]`, constant
  2048 elements) instead of Kᵀ: `qf=q.float()*scale → QK bmm → (+mask) →
  softmax(cols=kv_len) → PV bmm → cast`. Implemented first in the
  `s600::sdpa` dummy fallback of `s600_compile.py` (decode q_len=1);
  the eager path needs a flagos SDPA override in Torch-FL, or tests can use
  `attn_implementation="eager"` as reference.
- Existing `s600_vpu_row_softmax_f32` (HEAD c2cd7a8/ea2f16e): **cols 1..64**,
  arbitrary rows; `s600_vpu_reduce_f32` sum/mean/max only for cols∈{64,128,1024} ×
  rows∈{1,8,16,128,256} (sum also has 272/512/2048/4096/32768 etc.);
  `s600_vpu_bmm_f32` requires K≤1024 and per-batch expansion is limited by 131072 (QK N>512,
  PV K>1024 unavailable/returns -1). Long context can only use TAE long bmm + long softmax.
- tae has provided a **combined `s600_vpu_row_softmax_f32` scheme for cols 65..2048** (all using
  existing VPU buckets: `red.max.16x{128,1024}` + `subtract` + `exp` + `red.sum` +
  `mul`; 5 dispatches for 65..128/129..1024 each, 7 dispatches for 1025..2048, relL2
  7e-8–1e-7), to be landed in `src/vpu/vpu_reduce.c` by tae/runtime (pending new HEAD commit).
- TAE long-chain measurements (16 heads, GQA-paired): kv_len 64 = 1.28ms/layer (28L 35.8ms),
  256 = 3.48 (97.5ms), 1024 = 9.91 (277ms), 2048 = 19.28 (540ms).

### Plan (no 64-key chunked online softmax)
- tae long bmm + long softmax already handle arbitrary kv_len≤2048 internally with 64-key chunks,
  so **the plan no longer needs to split chunks into tasks**; each layer's attention remains
  `QK bmm → softmax(rows=16, cols=kv_len) → PV bmm`, three high-level tasks (scale folded into
  Q, mask added to scores; `s600_vpu_row_softmax_f32` is 1/5/7 dispatches internally).
- Task count: short/medium/long kv_len have the same high-level attention task count (28×(1 QK bmm +
  1 softmax + 1 PV bmm) + scale/cast), template 711 unchanged; kernel descriptor/
  `kernel_key` bucket by kv_len: default edges changed to
  `(17, 64, 128, 256, 512, 1024, 2048, 4096)` (includes both TAE path boundaries 17 and 64;
  kv_len equal to an edge goes to the lower bucket), and bmm/softmax both carry `scalars=("kv_len",)`.
- Time: long context follows TAE long-chain measurements (2048 ~540ms/28L single chain; correctness
  and usability first for long context); prompt=16 (kv_len 17..21) remains the main performance metric.
- If kv_len>2048 later or speedup is needed, introduce online softmax chunking (chunk=64):
  C TAE bmms each for QK/PV + one softmax(64)+rstats/merge per chunk; estimated from existing
  `tae_bmm` 0.35–0.43ms/launch, 2048 with 64-key chunks is 1792 bmms ≈
  0.6–0.8s single-core, only a correctness fallback; the main path awaits larger N from tae or fused SDPA.
- Mask: at decode q_len=1 causal needs no extra mask; left padding/explicit attention_mask
  use `scores + mask` in the explicit decomposition (scores [1,16,1,N] is small; at N=2048, 32768 elements
  still fit in the binary bucket); prefill q_len>1 causal/position masks will be handled per chunk
  later.

## 6.3 2026-12 long context / own silu / semantic replay measurements (final)

- **Explicit SDPA decomposition landed (Torch-FL side)**: `torch_fl/accelerator/bpu/s600_sdpa.py`
  + `s600_compile.py` dummy + `torch_fl/__init__.py` eager install. Scale applies to Q
  (`[B,H,1,D]`), `qk→softmax→pv`; during Dynamo tracing the wrapper calls the original
  `F.scaled_dot_product_attention` so `_pass_sdpa` still matches 28 (using the
  `torch.compiler.is_compiling()` branch); only eager takes the explicit decomposition.
- `s600_reduce.cc` SoftmaxImpl column limit 64→**2048** (matches s600-ops `3e15ec8`).
- **own silu_mul integration**: `s600_runtime.cc::SiluMulOwn` (dlsym
  `s600_own_silu_mul_bufsize/make_n` + `s600_run`, padded input/output,
  kernel/image cached by n, f16 1..49152); `_C._s600_own_silu_mul`;
  `s600::silu_mul` dummy calls it (falls back only on failure); direct numerical test
  n=3072/49152 maxerr 0.0024–0.0060, mean 1.2e-4; compiled prefill/decode
  both reach the own kernel; replay adds `kReplayOwnSilu` (the prefilled path records it,
  absent in eager tests).
- **Long context**:
  * Real generation prompt=16: N=80 (kv_len 17..80/96) matches; N=128 matches
    (kv_len up to 144); all tokens match eager.
  * Synthetic DynamicCache single-step decode (avoiding 2048 steps):
    `KVLEN 65/128/256/1024/2048` **all tokens match, logit_maxdiff 0.0**;
    eager_s / s600_s = 0.56/0.83, 0.63/0.90, 0.79/1.08, 1.83/2.11, 3.23/3.67.
  * Limits: `s600_vpu_reduce_f32('mean')` does not support rows=4 (prefill prompt length
    4 errors; only 1/8/16/128/256 rows supported); long-context prefill (q_len>1 and
    kv_len>64) is still uncovered, decode is covered up to 2048.
- **Replay (c6858fe, eager path, after explicit SDPA)**: eager decode 443.7ms;
  recording **1328 tasks** (28 fewer than old 1356: the old mul.Scalar on Kᵀ is gone);
  async 5 iter **278.4ms** (1 iter 291.4), sync **328.6ms**;
  sync breakdown: vpu_copy 179.9 / tae_mm 83.4 / tae_bmm 34.4 / vpu_reduce 19.8 /
  vpu_softmax 5.4; async drain 89.9ms.
- **bmm GQA investigation**: direct `torch.bmm` timing (B=16,M=1,K=128,N=19):
  QK plain 0.46ms, QK GQA-paired **1.65ms**; PV plain 0.45ms, PV GQA 0.58ms
  (lead/tae report GQA 0.42/0.34; discrepancy pending tae confirmation; GQA fast path is currently slower).
  In replay, 56 bmm sync calls take 34.4ms (0.61ms/call), already somewhat lower.
- **Semantic replay prototype**: `test_semantic_replay.py` reuses real retained pointers
  (`_s600_replay_run(1,0,0)`) to replay the same token: output token matches (374),
  but logit_maxdiff=0.5195, not bit-exact; because recorded workspace pointers are
  reused/aliased with later tensor pointers, and host ops (cat/clone/embedding) are not replayed.
  True semantic replay needs independent buffers per plan BufferSlot + host op tasks;
  current lowering already produces `gm._s600_plan`, next step is the slot executor.

## 6.4 b6b21d7 + semantic plan executor (Qwen3 decode)

- **b6b21d7 (tae fixes GQA QK) measurements**: `bench_bmm2.py` QK GQA 0.475ms /
  PV 0.452ms (plain 0.475/0.455, no more fallback); `test_replay.py` eager
  402.9ms; async 5 iter **264.2ms**, sync **315.5ms**; sync `tae_bmm`
  34.36→**18.82ms**, `tae_mm` 83.8ms, `vpu_copy` 181.7ms, `vpu_reduce`
  20.0ms, `ms_drain` (async 5 iter) 89.8ms.
- **Semantic plan executor** `torch_fl/accelerator/bpu/s600_exec.py`:
  executable Qwen3 decode plan (592 tasks / 326 buffers / 310 ArgSlots,
  `rmsnorm`113, `linear`197, `rope`28, `kv_write`28, `tae_bmm`56,
  `softmax`28, `silu_mul`28, `residual`56, `sdpa_extra`56, embedding/argmax).
  * Static buffers: `kv_k`/`kv_v` use the plan's `BufferSlot.kv_offset(layer,kv_len)`
    dynamic addressing, layout `[layers,max_seq,heads,dim]` f16; all weights bound via
    `ArgSlot`; activations such as hidden/q/k/v/gate/up/mlp/logits are preallocated static slots;
    attention `scores/probs` are dynamic slots sized by kv_len.
  * Host tasks: embedding, RoPE (using `model.model.rotary_emb` to precompute chunked cos/sin f16 tables
    on device, avoiding CPU cos 1-ulp error), `kv_write`
    (write into static KV after GQA 2×repeat), residual, argmax; attention uses
    TAE bmm + long softmax, MLP uses own `silu_mul`.
  * Results: single-step eager vs executor **logit maxdiff 0.0**; 24-step generation
    **tokens identical, logit maxdiff 0.0 every step** (eager 10.12s / exec
    10.57s, ~440ms/step, Python dispatch + single-core TAE not yet optimized); synthetic KV
    kv_len 65/128/256 tokens 8519/482/13768 all match (under max_seq=320/512).
    `max_seq=2048` multi-step OOMs (KV 448MB + model + temporaries); need to shorten
    max_seq or a later C++ slot executor/release strategy; long-context 2048 is already covered by the
    compiled path.
- **mean rows not in buckets**: `s600_reduce.cc::MeanDimImpl` pads rows not in
  {1,8,16,128,256} upward to 1/8/16/128/256, and chunks rows>256 by 256; prompt
  length 4 eager prefill now passes (next token 34208).
- **TODO**: integrate TAE 4-core `s600_tae_mm_f16_batch` into the executor (needs C++ binding:
  4 `s600_open_multi` ctxs + reused weight handles, grouped by QKV/o/gate+up/down,
  watch the 1016 task cap/binding budget); bmm plan submit/finish async;
  wire FX lowering's `gm._s600_plan` slots into the same executor; C++ static slot
  executor to remove Python/ATen dispatch and approach replay's 264ms.

## 6.5 TAE 4-core batch integrated into executor (b6b21d7)

- C++ bindings: `_s600_tae_mm_batch(inputs, weights, ncores=4)` /
  `_s600_tae_mm_batch_out(inputs, weights, outputs, ncores=4)` /
  `_s600_tae_batch_stats()`. First call does `s600_open_multi(0, ctxs)` to open 4
  core-bound ctxs which stay resident; weight handles reuse `s600_mm.cc`'s WeightCache;
  batch jobs use fixed M=1, and outputs can be written directly into static activation slots (`TaeMmBatchInto`).
- Executor: 197 linears merged into 113 `linear_batch` tasks
  (per layer QKV 3 / o 1 / gate+up 2 / down 1 + lm_head 1), total tasks 592→
  **508**; outputs go straight to static slots, avoiding copies. Direct test of a 3-job QKV batch vs
  `F.linear` job by job: **maxdiff 0.0**.
- Numerics/functionality: single-step token 576, **logit maxdiff 0.0**; 24-step generation tokens identical;
  synthetic KV 65/128/256 tokens 8519/482/13768 all match.
- Performance: 24-step eager 10.20s (425ms/step), exec **9.79s (407.7ms/step)**;
  4-core batch takes effect (~32ms saved vs 440ms/step single-core, consistent with the expected
  TAE mm 66→33ms); the remaining time is mostly the Python task loop/VPU/bmm.
- **Budget measurements** (24 steps):
  * batch 4 ctxs: `ntasks` 33/42/20/20 (total 115), `task_evictions` 0,
    `binding_builds` 43/42/20/20, `misses` 6/5/2/2, but `rebinds`
    2758/2759/1380/1380 (≈115/step); write-into-static-slots did not reduce rebinds,
    suspect TAE batch internal per-job scratch/scheduling pointer sets change; to investigate.
  * Main Runtime ctx (VPU/softmax/bmm/silu etc.): `ntasks` 900 (hits
    S600_MAX_TASKS=900), `task_evictions` 1033, `misses` 73,
    `rebinds` 85; meaning the main Runtime task budget is full, and the future C++ slot executor
    must reduce dynamic tasks or raise/manage the budget.
- Not done: bmm plan submit/finish async; wiring FX lowering's `gm._s600_plan` into
  the same runner; prefill M=16 batch.

## 6.6 Executor per-kind timings (8 steps, max_seq=320, 4-core batch)

`s600_exec.py::step()` now accumulates wall time by task kind (`last_timings` /
`last_total_s` / `last_python_overhead_s`). Measured single step **406.8ms**:

| task kind | ms/step | Share |
|---|---:|---:|
| rmsnorm | 173.3 | 42.6% |
| linear_batch | 70.3 | 17.3% |
| rope | 57.3 | 14.1% |
| tae_bmm | 36.5 | 9.0% |
| sdpa_extra | 30.9 | 7.6% |
| residual | 15.1 | 3.7% |
| silu_mul | 8.4 | 2.1% |
| softmax | 6.8 | 1.7% |
| kv_write | 5.9 | 1.4% |
| argmax | 1.6 | 0.4% |
| embedding | 0.2 | 0.0% |
| Python loop overhead | 0.7 | 0.2% |

Conclusion: rmsnorm+rope+residual+sdpa_extra = **276ms (68%)** is unfused small ops
/Python dispatch; rmsnorm 113 calls ≈1.53ms/call (still 6–8 small VPU ops internally).
The main gains will come from integrating own `rmsnorm_f16`/`rope`/`add_rmsnorm`; bmm 36.5ms
(sync replay pure kernel 18.8ms) is next. Python loop overhead is negligible (0.7ms).
This step's `_s600_runtime_stats()`: `ntasks=900`, `task_evictions=402`,
`rebinds=53`, `misses=65`; batch 4 ctxs total `ntasks=115`, `rebinds` still
≈135/step (8 steps 1078+1079+540+540).

## 6.7 linear_batch / sdpa_extra details (4-core batch, 8 steps)

### linear_batch ≈66–70ms/step breakdown
- Python handler + binding list conversion: **≈4.5ms**/step;
- C++ `TaeMmBatchInto` prep (weight cache lookup, argument checks, job array):
  **0.55–0.61ms / 113 calls** (negligible);
- inside `s600_tae_mm_f16_batch` (incl. host split/combine/sync):
  **≈60–65ms / 113 calls** (`reported_us` matches wall time).
- Core counts 1/2/3/4 measured `batch_call`: `68.51 / 60.77 / 60.30 / 60.64 ms`,
  barely improving with more cores; microbench per call:
  `QKV3 0.567ms / O1 0.323ms / GU2 0.583ms` (almost identical for 1/2/4 cores).
  → fixed per-call overhead ~0.32–0.58ms × 113 ≈ 50–65ms; tae's reported
  32.4–33.1ms/token likely merges more jobs into one batch (or excludes per-call
  stream sync/host overhead), **so 113 independent calls cannot reach ≤40ms**.
  `S600_TAE_BATCH_SYNC=1` is slower (linear_batch 108ms). Need tae to cut
  per-call fixed overhead (resident stream/worker, batch queue) or provide dependency-graph/multi-group
  interfaces; otherwise only reducing call count helps (limited by dependencies).
### sdpa_extra + tae_bmm details (ms/step)
- `tae_bmm` 36.27: `bmm_qk 22.83` (including BmmImpl's internal K^T contiguous
  copy + 28 QK kernels), `bmm_pv 13.28`;
- `sdpa_extra` 30.68: `sdpa_k 9.61` (K slice transpose+contig+f16→f32),
  `sdpa_v 8.75`, `sdpa_q 7.90` (q→f32 + *scale), `sdpa_flat 2.03`,
  `sdpa_cast 1.97`.
- Tried making K^T contiguous f32 ahead of time to save BmmImpl's copy; result:
  `sdpa_k` 678ms (`.transpose(-2,-1).contiguous()` on f16 flag0 takes a slow
  scalar transpose), reverted. Next needs: fold scale into q_norm/rope, have bmm
  accept f16 directly or accept token-major/transposed KV, or maintain a K^T mirror (f32 memory
  cost needs evaluation).

## 6.8 head-major KV + C++ kv_write + 2-core batch

- KV layout changed to head-major `[layers, heads, max_seq, dim]` (BufferSlot
  `layer_stride=H*S*D, head_stride=S*D, token_stride=D`), preparing for tae's
  f16/head-major bmm; `copy_cache_from`/`fill_synthetic_kv` copy directly
  in head-major layout.
- New C++ `_s600_kv_write(kv_k, kv_v, k, v, n_rep, layer, pos)`: one
  call does GQA n_rep expansion + 256B memcpy for 16 heads (host writes directly to flag0,
  after `AsyncCtxSync`). Previously Python `kv_k[lay,:,pos,:].copy_(kk)` on
  flag0 did a slow non-contiguous copy, kv_write 1445ms per step; now **0.36ms**.
- 2-core batch: `TaeMmBatch` first call switched to `s600_open_multi(want, ctxs)` (previously
  passing 0 always opened all 4 cores); default `FLAGOS_S600_BATCH_CORES=2`.
- Measurements (2 cores, max_seq=320, 8-step profile): single step **395.2ms**; breakdown
  rmsnorm171.5 / linear_batch69.5 / rope56.3 / tae_bmm36.1 / sdpa_extra29.4
  / residual14.7 / silu8.3 / softmax6.7 / kv_write0.36.
  24-step generation eager 10.09s (420ms/step) vs exec 9.60s (**399.9ms/step**);
  single-step logit diff 0.0, 24-step tokens identical, synthetic KV 65/128/256 all match.
  2-core batch stats: 2 ctxs, `ntasks=49/68` (total 117),
  `task_evictions=0`, `rebinds=4132/4133` (24 steps, ≈172/step).
- Next: after tae's batch per-call optimization / f16-head-major bmm land, remove
  the `sdpa prep`'s `.contiguous().to(f32)` and the bmm K^T copy; `_s600_tae_bmm_plan`
  and FX lowering→runner are not done yet.

## 6.9 6b1c09e: f16/head-major bmm integration + task budget discovery

- Added `_s600_tae_bmm_f16_qk/pv/available` bindings (dlsym, RuntimeContext +
  AsyncCtxSync); with executor `FLAGOS_S600_BMM_F16=1` (default, 0 falls back to the old f32
  path) all 56 `sdpa_extra` are removed, task count 508→**452**:
  `rmsnorm113 / linear_batch113 / rope28 / kv_write28 / bmm_f16_qk28 /
  softmax28 / bmm_f16_pv28 / residual56 / silu28 / embedding+argmax`.
- Direct f16 bmm verification (GQA expanded KV, max_seq=320, L=19/65/128/256):
  QK rel~2.5–2.9e-6 (f32 scores), PV rel 0 or 2.2e-4 (f16 out rounding).
- **Executor numerics (6b1c09e, f16 path)**:
  * single-step token 576, logit maxdiff **0.0293** (old f32 path 0.0);
  * 24-step tokens all identical; **64-step real generation tokens all identical** (eager 28.56s /
    exec 23.14s = 361.6ms/step, logit maxdiff max 0.0508);
  * synthetic repeated-KV 65/128/256 tokens become 88851/23244/52723 (old f32 path
    8519/482/13768): the 1-ulp-level difference between f16 bmm and f32 bmm amplifies through 28 layers,
    layer0 max 0.00098 → layer20 1.14 → layer27 22. The f32 path
    (`FLAGOS_S600_BMM_F16=0`) still gives logit 0.0 + all 65/128/256 matches.
- **Profile (f16 path, 8 steps, 2 cores, max_seq=320)**: total **351.9ms**;
  rmsnorm171.7 / linear_batch64.6 / rope55.7 / residual14.6 / silu8.2 /
  softmax6.7 / bmm_f16_qk14.9 / bmm_f16_pv12.5 / kv_write0.36 / Python0.56.
- **Why linear_batch is 64.6ms (important)**: standalone cycle28 microbenchmark (each ctx
  opens only 1 Runtime task) 2-core batch = **35.44ms**, rebinds **0**,
  ntasks 171/170; in the executor the Runtime ctx fills `ntasks=900`
  (`S600_MAX_TASKS`; global hb_bpu_task_alloc cap ~1016), leaving only ~110
  task handles; batch 2 ctx can keep only 49/68 bindings resident, the rest are retargeted
  on every call (rebinds≈172/step), hence 35.4→59.6ms. Once fused rmsnorm/rope
  reduce the Runtime task/temporary buffer count, batch can return to ~35ms.
- The f16 path does not meet logit 0.0 / synthetic long-context token alignment; lead must decide
  whether to accept it (64-step real generation tokens do align), or have tae provide an f16 bmm
  bit-exact with the f32 path (or an f32-output variant).

## 6.10 tae QK precision fix + Runtime reset + CPU reference comparison

- **CPU reference** (1 decode step, token=13, first 100 logits): eager/f32/f16 all
  vs CPU fp32 max 0.038953 / mean 0.012652, vs CPU fp16 max 0.042969 /
  mean 0.014590, argmax all 576; eager vs f32 vs f16 **max=mean=0.0**.
- **After tae QK fold fix** (new `tae_batch_work/libs600ops.so` library):
  * single-step f16 is **bit-identical** to f32/eager; 16-step real generation tokens all identical
    (eager 7.03s / exec 5.82s, incl. auto reset).
  * synthetic repeated KV: 65→8519 ✓, 256→13768 ✓, **128 still 23244 (old f32 was 482)**.
    tae confirmed the old/new L=128 PV kernels differ by ~1 f16 ULP; the `pv_f32` variant
    **did not fix 128** and adds ~14ms per step (365.2 vs 351.1ms), default off
    (`FLAGOS_S600_BMM_F16_PV_F32=1` enables it).
- **Runtime reset experiment (a)**: call `s600_reset(main_ctx)` after prefill/warmup
  (new `_s600_runtime_reset`):
  * before reset Runtime `ntasks=900, nsessions=47`; after reset `ntasks=0`;
    once decode stabilizes, **`ntasks=19, nsessions=19`**.
  * batch 2 ctx returns from `ntasks=49/68` to **169/169**, rebinds stop growing;
    `linear_batch` 64.6→**43.6ms**, 8-step single step 351.9→**329.6ms**.
  * reset itself costs **15.9ms**, first step after reset 341.2ms; one reset suffices,
    subsequent steps stable at 329.6ms.
  * Already auto-invoked on the executor's first `step()` (`FLAGOS_S600_RUNTIME_RESET=0`
    disables it); no need to change `S600_MAX_TASKS`. The runtime API's `s600_reset(ctx)`
    suffices; finer-grained control could add `s600_ctx_set_max_tasks` / trim later.
- Direct cause of slow batch confirmed: not TAE batch itself, but the main Runtime's 900
  stale tasks filling the process's ~1016 task budget; after reset, batch returns to microbenchmark level
  (44ms vs standalone cycle28 35.4 + lm_head 3.0 ≈38.4ms).

## 6.11 c98cc66 final baseline (f16 default + reset + bit alignment)

- Defaults: `FLAGOS_S600_BMM_F16=1`, `FLAGOS_S600_BMM_F16_PV_F32=0`,
  `FLAGOS_S600_RUNTIME_RESET=1`; `_s600_runtime_reset` auto-called on first `step()`.
- Single-step decode: token 576, **logit maxdiff 0.0**; vs CPU fp32 first100
  `max=0.038953 mean=0.012652`, vs CPU fp16 `max=0.042969 mean=0.014590`
  (eager/f32/f16 identical).
- 24-step generation tokens all identical, exec **328.0ms/step**.
- **64-step real generation tokens all identical, logit maxdiff 0.0 every step**
  (eager 28.70s / exec 21.76s = 340.0ms/step).
- Steady-state profile (8 steps, 2 cores, max_seq=320): **322.92ms/step**:
  rmsnorm166.68 / rope54.71 / linear_batch43.38 / residual14.00 /
  silu7.85 / softmax6.45 / bmm_f16_qk14.67 / bmm_f16_pv12.35 /
  argmax1.61 / kv_write0.35 / embedding0.17 / Python0.52.
- Runtime stats (after profile): `ntasks=19, nsessions=19, rebinds=53`;
  batch 2 ctx `ntasks=282/281, rebinds=0`, `batch_call=38.77ms` (113 calls),
  cycle28 microbenchmark 35.4 + lm_head 3.0 ≈ 38.4ms, now aligned.
- Synthetic repeated KV: 65→8519 ✓, 256→13768 ✓, 128→23244 (old f32 482) recorded as a
  known benign difference (old f32 sent L=128 PV to the QK kernel; f16 uses 2×64 PV-GQA,
  the new one is closer to CPU double; does not affect real generation, 64 steps bit-identical).
- TODO: isa `rmsnorm_f16`/`rope`/`add_rmsnorm` (rmsnorm+rope+residual=235ms
  remains the largest chunk); `_s600_tae_bmm_plan`; FX lowering→runner.

## 6.12 Micro-optimization attempts after c98cc66 and the bmm async requirement

- c98cc66 verified: single-step logit 0.0; 24 steps 327.9ms/step; 64 steps with
  logit 0.0 every step; synthetic KV 65/256 match, 128 is the recorded benign difference.
- `bmm_f16_qk/pv` (14.5+12.4=26.9ms) are still synchronous calls; async needs tae
  to provide **f16-version** `submit/finish` (existing `s600_tae_bmm_plan_*` is an f32
  interface, wiring it back would reintroduce q/k/v casts for a net negative gain). Requested from tae/lead.
- `scores` changed to reuse a static packed buffer (`self.scores_buf`), removing per-layer
  `torch.empty`; profile 324.3 vs 322.9ms, difference within noise, kept.
- Tried `residual` with `torch.add(a,b,out=hidden)` to save a copy (isolated test shows
  BPU supports it and maxdiff 0), but the executor did not wrap `torch.no_grad()` so it triggered an
  autograd guard; reverted, can retry later under `torch.no_grad()`/detach,
  expected to save ~7ms.
- TODO: isa rmsnorm/rope; f16 bmm async; FX lowering→runner; prefill
  M=16 batch.

## 6.13 5cd73d9: isa rmsnorm_f16 integration (30ms) + residual out= + precision report

- Integrated `_s600_own_rmsnorm_available` / `_s600_rmsnorm_own_out`:
  hidden D=1024 rows=1 (57 calls), q_norm rows=16 (28 calls), k_norm rows=8
  (28 calls); for q/k, since x/out share slots, write `q_norm_tmp/k_norm_tmp` then copy back;
  `FLAGOS_S600_RMSNORM_OWN=0` falls back to the old ATen path.
- `residual` changed to `torch.no_grad(): torch.add(a,b,out=hidden)` (in-place,
  saves a copy): 14.0→**5.1ms**.
- 5cd73d9 (f32 accumulation + eps=1e-6 default API) measurements:
  * single-step token 576, **logit maxdiff 0.0234** (old path 0.0; f32 accumulation still
    differs from the torch path by ≤1 ulp);
  * 24-step tokens all identical, **180.9ms/step**;
  * 64-step tokens all identical (eager 29.35s / exec 12.46s = **194.6ms/step**,
    logit maxdiff max 0.0483);
  * synthetic repeated KV 65/128/256 all flip (sensitive to 1 ulp; old path all match).
- Profile (8 steps, 2 cores): **178.93ms/step**:
  rope56.70 / linear_batch42.75 / rmsnorm30.12 / silu8.10 / softmax6.51 /
  residual5.11 / bmm_f16_qk14.46 / bmm_f16_pv12.40 / argmax1.64 /
  kv_write0.34 / embedding0.17 / Python0.46.
- Lead must decide: enable own rmsnorm by default (+100ms gain, 24/64 tokens align but logits
  not bit-identical) or wait for further isa alignment; currently on by default, can be disabled by env.

## 6.14 CPU reference (own rmsnorm) and f16 bmm async measurements

- **CPU reference (1 decode step, token=13, first 100 logits)**:
  * eager / exec_old_rms: `vs cpuFP32 max=0.038953 mean=0.012652`;
    `vs cpuFP16 max=0.042969 mean=0.014590`;
  * exec_own_rms: `vs cpuFP32 max=0.035046 mean=0.012859`;
    `vs cpuFP16 max=0.041016 mean=0.014844`;
    `vs eager max=0.009766 mean=0.003791`; argmax all 576.
  * Conclusion: own rmsnorm has slightly smaller max error and essentially equal mean error, no worse than old path.
- **f16 bmm async**: added `_s600_tae_bmm_f16_qk/pv_submit/finish` etc. bindings;
  with executor `FLAGOS_S600_BMM_F16_ASYNC=1`, qk submit→finish is before softmax
  and pv submit→finish in the pv handler; measured **slower**:
  * single-step profile 178.93→**193.78ms** (qk 14.46+softmax 6.51 →
    qk_submit 22.95 + softmax 11.07); 24 steps 180.9→195.3ms/step;
  * reason: no independent work in the chain to overlap, async submit's host upload/stream sync
    is costlier than the sync API's 2 AsyncCtxSync; BMM results remain bit-identical (single-step
    logit 0.0234 same as sync).
  * **Off by default** (`FLAGOS_S600_BMM_F16_ASYNC=0`); bindings retained for future
    pipelining with isa rope/independent branches.

## 6.15 129a30a: rope integration (12.4ms) + disable VPU bmm fallback

- BmmImpl: when `s600_tae_bmm_f32` returns -1, no longer falls back to `s600_vpu_bmm_f32` by default,
  instead `TORCH_CHECK` errors and prints (B,M,K,N); only
  `FLAGOS_S600_ALLOW_VPU_BMM=1` allows VPU fallback for debugging. Verified
  no other `s600_vpu_bmm_f32` calls in Torch-FL production paths.
- Integrated `s600_own_rope_*` (`_s600_own_rope_available` / `_s600_rope_own_out`):
  q rows=16, k rows=8, output written to tmp then copied back to q/k; cs table is f32
  `[cos_even|cos_odd|sin_even|sin_odd]` repeated in 4-row blocks; env
  `FLAGOS_S600_OWN_ROPE=0` falls back.
- 129a30a measurements (2 cores, f16 bmm, own rmsnorm, reset):
  * single-step token 576, logit maxdiff **0.0234** (unchanged after exact eps);
  * profile **133.62ms/step**: linear_batch42.29 / rmsnorm29.72 /
    **rope12.38** / silu8.13 / softmax6.58 / residual4.94 / qk14.41 /
    pv12.50 / argmax1.61 / kv_write0.30 / embedding0.16 / Python0.45;
  * **24 steps first_diff=6; 64 steps first_diff=6, logit maxdiff max 25.5**
    (eager 28.98s / exec 9.28s=145.1ms/step). Cause: own rope does f32 arithmetic
    with a single rounding (direct test: own vs f32ref max 0.00097, old f16 vs f32ref max
    0.00178; own vs oldf16 differs in 271/2048 elements), a 1-ulp difference triggers a token flip
    at step6; the old rope path (`FLAGOS_S600_OWN_ROPE=0`) still aligns on all 24/64 steps
    (180.9ms/step). Lead must decide default on/off.

## 6.16 5d894f7: TAE prefill, three-way 24-token, 4-core batch, no-copy

- **Three-way 24-token (same prompt, token0=13; CPU sequence includes the initial 13, so 23 outputs compared)**:
  * `old(ATen rms/rope) vs own`: first_diff=6, equal 8/24;
  * `old vs cpu_fp32`: first_diff=None, equal **23/23** (CPU fp32 and fp16 tokens fully consistent);
  * `own vs cpu_fp32`: first_diff=6, equal 8/23;
  * logits (first100, within prefix): old vs CPU `max=0.048332 mean=0.009771`;
    own vs CPU (prefix n=6) `max=0.036777 mean=0.009350`.
  * Conclusion: own has slightly better logit error, but **old token sequence matches CPU, while own flips at step6**;
    near-tie 1-ulp amplification, lead must know (currently own on by default).
- **4-core batch** (`FLAGOS_S600_BATCH_CORES=4`): profile total **130.72ms**
  (2-core 133.31); `linear_batch` 39.65 (batch_call 34.97 vs 37.91);
  4 ctx ntasks 225/225/57/56, rebinds=0, Runtime ntasks=9. Gain ~2.6ms.
- **q/k norm/rope tmp+copy optimization**: added separate `qn/kn` slots, rmsnorm outputs go directly to
  qn/kn and rope directly to q/k, removing 4 copies per layer; profile 133.62→133.31ms
  (small gain, ~0.3ms, but cleaner path). Three-way test ran on the modified path.
- **5d894f7 prefill verification**:
  * single prefill L>16 is still blocked by the elementwise bucket limit: L=32 in HF rope
    `q*cos` `[1,16,32,128]` f16 (65536 elems > f16.binary max 32768)
    errors; this is not a TAE bmm issue, and needs elementwise chunking/SDPA chunking for single-shot
    long prefill.
  * Verified using **16-token chunked prefill** (each chunk goes through TAE prefill M=16):
    eager & compiled (s600, dynamic, fullgraph), async=0/1 all match tokens on L=16/32/64/
    128/256: L16=13, L32=3283, L64=11, L128=916, L256=279.
    Times (async=0): eager 1.44/1.71/3.55/9.43/23.57s; compiled 17.0/17.2/
    30.5/9.1/23.1s (first three include compilation overhead).
  * BmmImpl VPU fallback is disabled; TAE-unsupported shapes now hit TORCH_CHECK; all the above
    pass → both prefill/decode go through TAE; no s600_vpu_bmm calls.
  * 5d894f7 decode still matches first 6 tokens, logit 0.0234, N24 139.3ms/step
    (2 cores, incl. eager pollution); profile ~133ms steady state.
- **TODO**: elementwise/SDPA chunking for single-shot long prefill; isa add_rmsnorm;
  FX lowering→runner; precision differences and default env are documented.

## 6.17 4-core default, 4-combination isolation, prefill16 breakdown

- Default `FLAGOS_S600_BATCH_CORES=4` (profile 130.7ms; 2-core 133.3ms).
- **4-combination isolation over 24 steps (vs CPU fp32, 23 comparable tokens)**:
  * old_rms + old_rope: first_diff=None, 23/23, 7.77s;
  * old_rms + own_rope: first_diff=None, 23/23, 6.58s;
  * own_rms + old_rope: first_diff=None, 23/23, 4.38s;
  * own_rms + own_rope: first_diff=6, 8/23, 3.19s (133ms/step).
  * Note: enabling rmsnorm or rope alone does not flip tokens within 24 steps; **only when both are on**
    does accumulated 1-ulp cause a near-tie flip at step6. old_old vs each single-on are 24/24 consistent.
- **prompt16 eager prefill breakdown (warm 815ms, torch.profiler CPU self time)**:
  * aten::mul 397 calls **257.2ms**, aten::mm 197 calls **229.1ms**,
    aten::add 254 calls 60.5ms, mean 113 29.5ms, pow 113 28.8ms,
    neg 56 27.0ms, bmm 56 26.2ms, rsqrt 113 23.4ms, _to_copy 822 21.7ms,
    softmax 28 8.2ms, silu 28 6.8ms, cat 113 4.4ms etc.
  * Mostly spent in old ATen-decomposed elementwise (rmsnorm/rope/residual/scale) and
    197 mms; extending the plan executor to prefill M=16 can replace these with own
    rmsnorm/rope/residual/silu + TAE batch, expected to drop substantially.
- **Single-shot prefill L>16 still to fix**: first overflow is HF rope `q*cos` f16 elementwise
  (L=32: 65536 > f16.binary 32768); afterwards q/k norm, cast, cat,
  SDPA mask etc. large elementwise ops. Needs elementwise/cast/cat chunking or the prefill
  plan executor (M=16 chunking); chunked-16 prefill is verified working for now.

## 6.18 prefill plan executor evaluation (blocked on large rows bucket)

- T=16 single-layer op microbenchmarks (mean of 5 timed runs):
  * hidden norm (57/token): old ATen **2.09ms** vs own rows=1 looped 16 times
    **4.09ms**;
  * q norm (28/token): old ATen **2.91ms** vs own rows=16 looped 16 times
    **4.12ms**;
  * rope q (28/token): old ATen **2.49ms** vs own rows=16 looped 16 times
    **3.49ms**.
- Conclusion: with current isa buckets (hidden only rows=1; rope/q norm only rows=8/16),
  looping own kernels per token for a prefill chunk of M=16 is actually slower than old ATen (~+6ms
  per layer, +168ms over 28 layers); the prefill plan executor needs:
  1) isa large-rows buckets: hidden rows=16, rope/qk norm rows=64/128/256;
  2) C++ `TaeMmBatch` supporting M=16 jobs (current batch implementation loops M=1);
  3) TAE bmm + SDPA for long kv (TAE bmm M=16 is already available; chunked-16 path
     already verified for kv≤256).
- Expected once achieved: old elementwise ~500ms → own fused kernels ~30ms, mm 229ms →
  lower with M=16 batch, prompt16 can drop from 815ms to ~200ms level. For now keep the
  chunked-16 eager/compiled baseline; 4-core batch is already the default.

## 6.19 TaeMmBatch M=16 job support

- `TaeMmBatchImpl` now derives `K/N/M` from A's numel and weight shape;
  supports `M=1` or **`M=16`** (other M values error explicitly), job.M is filled in;
  `outputs` validates numel=M*N; A can be contiguous f16 `[M,K]`/`[1,M,K]`/`[1,1,K]`.
- Correctness (Qwen3 layer0 QKV/O/gate/up/down, M=16, 4 cores):
  vs `F.linear` **max=0.00000 / relL2=0** (bit-identical).
- Performance (all 28 layers mm, M=16, 4 cores, mean of 5 runs):
  * TAE batch: **107.10ms** (113 batch calls, 197 jobs)
  * single `F.linear`: **231.19ms**
  * speedup **2.16×**, prefill mm expected 229→~107ms.
- No decode regression: profile 129.73ms/step (linear_batch 39.52ms,
  batch_call 34.84ms, 4 cores).

## 6.20 prefill plan executor design (pending isa large-rows buckets)

- Goal: `Qwen3PrefillExecutor`, each chunk `T=16` (tail padded), token offset
  `past_len`, reusing decode's weight slots/static head-major KV/TAE batch (M=16).
- Slots (static f16/f32):
  * `hidden [16,1024]`, `norm [16,1024]`, `q [16,16,128]`,
    `k/v [16,8,128]` (token-major, so rows buckets cover multiple rows at once),
    `attn [16,16,128]`, `proj/gate/up/mlp` as `[16,N]`,
    `logits` needed only for the last token; lm_head M=1 can compute just the last row;
  * `scores [16,16,kv]` f32, `probs [16,16,kv]` f32; KV remains
    head-major `[28,16,max_seq,128]`, written into `kv_k[lay,:,past:past+T,:]`.
- Task order (per layer):
  1. hidden rmsnorm rows=16 (wait for isa hidden rows=16 bucket) → `norm`;
  2. QKV: `TaeMmBatch` M=16 (QKV 3 jobs) → `q,k,v` ([16,2048]/[16,1024]);
  3. q_norm/k_norm: d=128 rows=16 for q or rows=8 for k (after rows=256
     bucket, one shot of `T*16` rows; for now per-token rows=16/8 or old ATen);
  4. rope: q rows=T*16, k rows=T*8 (pending rows=256 bucket; cos/sin table expanded by
     token/head);
  5. KV write: chunk `[16,16,128]` → head-major `[16,16,128]` (C++ chunk
     scatter, with token position offset `past`);
  6. attention: q/k/v flattened `[16, T, 128]` f32 → TAE `s600_tae_bmm_f32`
     QK `(16,T,128)x(16,128,kv)` → +causal mask (row offset=past) →
     softmax (`sm.256x64` or long-column path) → PV `(16,T,kv)x(16,kv,128)` →
     `attn [16,16,128]`;
  7. o/gateup/down: `TaeMmBatch` M=16; own silu rows=16 (n=16*3072=49152
     already within own silu buckets!); residual via `torch.add(out=)`;
  8. no need to run lm_head on all 16 rows per chunk: only last row `hidden[-1]` →
     final norm rows=1 → lm_head M=1; run M=16 lm_head only if logits are wanted for the whole batch.
- Dependencies: isa hidden rows=16, rope/qnorm rows=64/128/256; C++ M=16 batch
  ready (107ms/28 layers vs 229ms); TAE prefill bmm M=16 ready (5d894f7).
- SDK loader reserved (pending SDK delivery of URL/version/sha): resolution order
  `S600OPS_LIB → S600OPS_ROOT → ~/.cache/torch_fl/s600ops/<ver>/libs600ops.so
  → download (urllib, file:///http(s), sha256 check, atomic extract + lock)`, after loading verify
  `s600_abi_version()/s600_version()`; `S600OPS_SDK_OFFLINE=1` disables download.

## 6.21 SDK auto-download/cache loader (Torch-FL side)

- New `torch_fl/accelerator/bpu/sdk_loader.py`; in the BPU branch of `torch_fl/__init__.py`,
  before SDPA install, calls `ensure_s600_sdk()` (pure stdlib: urllib +
  tarfile + fcntl lock + ctypes ABI/version check).
- Resolution order: `S600OPS_LIB` → `S600OPS_ROOT/libs600ops.so` →
  `~/.cache/torch_fl/s600ops/<ver>/libs600ops.so` (`S600OPS_SDK_CACHE`
  overrides) → `S600OPS_SDK_URL` (`file://`/http(s)) download + pinned sha256
  (`S600OPS_SDK_SHA256` or embedded `DEFAULT_SDK_SHA256`) → traversal-safe extraction +
  file lock + atomic install → export `S600OPS_LIB`.
- Switches: `S600OPS_SDK_OFFLINE=1` disables download (local/cache only);
  `S600OPS_SDK_VER` overrides version; `S600OPS_SDK_VERBOSE=1` logs; after loading,
  verify via `ctypes` `s600_abi_version()==0x000200` /
  `s600_version()=="0.2.0"` (skipped for old libs lacking the symbol).
- Default constants: `DEFAULT_SDK_VERSION="0.2.0"`, `DEFAULT_SDK_ABI=0x000200`,
  `DEFAULT_SDK_SHA256=6375bddaa2080459f1acaf23c96728e3d84d6861fe730b90b0415f707273f0a8`
  (30bad71 `make dist` artifact; replace with final `.sha256` on release);
  `DEFAULT_SDK_URL` to be filled once the release URL is fixed.
- On-board tests (with `S600OPS_LIB`/`S600OPS_ROOT` cleared):
  * `file://` URL: auto-download → extract to `/tmp/sdktest/.cache/torch_fl/s600ops/0.2.0/`
    → verify ABI/version → decode STEP0 token 576/logit 0.0234, N24 133.8ms/step.
  * `python3 -m http.server 18080 --directory ~/s600-ops/dist`: http download
    + embedded sha check succeeds, STEP0 576, N24 130.5ms/step.
  * `S600OPS_SDK_OFFLINE=1` without cache: error includes "network download disabled",
    the search paths, and the actual cache path.
  * Offline cache (`S600OPS_SDK_OFFLINE=1` + existing cache): decode works normally.
  * Explicit `S600OPS_LIB=/home/sunrise/s600-ops/libs600ops.so`: decode works normally.
  * Note: the old provisional tarball in `s600-ops-verify/dist` has the same ABI/version
    but gives wrong executor tokens (12221); the final `30bad71` tarball in
    `~/s600-ops/dist` works (576). Releases must use the final artifact.
- No C++ changes needed at compile time; the Python side exports `S600OPS_LIB` before the first BPU op.

## 6.22 FX lowering → runner status and blockers

- On 30bad71, ran `torch.compile(model, backend="s600", dynamic=True, fullgraph=True)`
  with `FLAGOS_S600_COMPILE_DEBUG=1` (test_longctx N=2):
  * **prefill graph** (q_len=16): nodes=2904, pattern matches
    rmsnorm113/rope56/silu28/sdpa28; lowering yields
    **tasks=889, buffers=1119, args=456**, kinds:
    `misc64, residual59, host_cast3, vpu_mul3, host_cat57,
    rmsnorm113, tae_mm_term394, rope56, tae_bmm56, softmax28,
    sdpa_extra28, silu_mul28`.
  * **decode stage**: the Dynamo graph is split into many **4-node / 1-task (vpu_unknown)**
    fragment graphs (called multiple times per step), with no complete decode graph; so the current lowering
    cannot directly produce a plan equivalent to the hand-written `Qwen3DecodeExecutor` (452 tasks, static KV, weight
    ArgSlots, linear_batch/bmm_f16 schema etc.).
- Wiring into the same runner needs three steps:
  1. Change capture: have Dynamo export the complete decode graph (or wrap cache/attention in custom ops
     to prevent graph breaks/fragmentation), or accept the prefill graph as the lowering unit;
  2. Lowering canonicalization: merge `tae_mm_term`→`linear_batch` per the hand-written schema
     (QKV3/O1/GU2/DOWN1/lm_head1), `host_cat`→static KV `kv_write`,
     the two q/k `rope`→combined rope, `tae_bmm/softmax/sdpa_extra`→
     `bmm_f16_qk/softmax/bmm_f16_pv`, add `embedding/argmax`, switch weights to
     ArgSlots, static KV slots;
  3. Runner: bind FX placeholders (456 args) to weight/input/cache slots,
     map outputs to logits/token/cache.
- Existing `s600_plan.py`/`s600_lower.py`/`s600_compile.py` remain WIP;
  `_s600_replay_*` cleanup/switch still pending before PR. prefill executor still awaits isa large
  rows buckets; M=16 batch is ready.

## 6.23 prefill chunk executor prototype (manual plan, M=16)

- New `torch_fl/accelerator/bpu/s600_prefill.py` (`Qwen3PrefillExecutor`):
  * 16-token chunks (`past` offset), static head-major KV
    `[28,16,max_seq,128]` sharing the decode layout; new C++ `_s600_kv_write_chunk`
    (per head/token memcpy into GQA-expanded KV);
  * TAE M=16 batch (QKV3/O1/GU2/DOWN1, 4 batch calls per layer); hidden/q/k norm and
    rope still use old ATen (within T=16 buckets), silu_mul uses own (n=49152);
  * attention uses TAE f32 bmm `(16,T,128)x(16,128,kv)` + causal mask +
    softmax + PV; for kv_len>128 chunk by query rows (qb=32768/(16*kv)) to avoid
    f32 binary 65536 bucket kernel-creation failure;
  * only the last row does final norm + lm_head M=1 (no lm_head over the whole chunk).
- Results (30bad71, 4 cores, tokens fully match eager/compiled chunked-16):
  * L=16 tok=13 ms=1684; L=32 tok=3283 ms=1848; L=64 tok=11 ms=3350;
    L=128 tok=916 ms=8200; L=256 tok=279 ms=20813.
  * vs eager chunked: 1.44/1.71/3.55/9.43/23.57s — the prototype is already slightly faster for
    L64/128/256, but dragged down by old ATen norm/rope + unused own add/rmsnorm large buckets;
    switching to own once isa's new buckets (rope f16 default, add, rmsnorm rows=2 etc.) land can cut a lot.
- Not yet wired into FX lowering canonicalization or compiled prefill runner; `_s600_replay_*`
  cleanup pending before PR; update C++/cs tables once the new isa HEAD arrives with the
  latest rope f16 layout (buf1 f16) + `s600_own_add_*` + rmsnorm rows=2 etc.

## 6.24 New isa kernel integration prep (waiting for new HEAD library)

- New C++ bindings: `_s600_own_rope_f16_table` (probes the new layout
  `s600_own_rope_f32_make_rows`/`s600_own_qknorm_make_rows`),
  `_s600_own_add_out`, `_s600_qknorm_own_out`, `_s600_own_add_available`,
  `_s600_own_qknorm_available`; `RmsNormOwnOut` supports D=1024 rows=2
  (bufsize/rows/make all take d as a parameter).
- Python decode: when `own_rope_f16_table` is true, the cs table is generated in the new f16 layout
  (per 4-row block `[cos128 f16 | sin128 f16 | 256 f16 pad]`), otherwise keeps old f32
  layout; `_s600_rope_own_out` validation follows accordingly. Verified no regression with old library 30bad71
  (STEP0 576, N24 142.8ms/step, first_diff=6).
- To do once the new library arrives: retest the 4 combinations / 24/64 steps with f16 default rope
  (expected to restore token alignment); try `_s600_own_add_out` for decode residual; switch the prefill executor's
  hidden rmsnorm (rows=2×8), q/k norm+rope (qknorm fused) to own;
  update profile; then continue FX lowering canonicalize and `_s600_replay_*` cleanup.

## 6.25 New isa/tae HEAD measurements (7aed1cf / 6ee7bfa)

- **rope f16 default table: all 4 combinations over 24 steps align with CPU**:
  `old_old / old_rope / rms_old / own_own` all first_diff=None, 23/23;
  old_old vs each single-on all 24/24. own_own 3.18s. The earlier step6 flip came from old f32 rope;
  rmsnorm's 1-ulp alone does not flip; once the f16 table restores bit semantics, 24/64 steps agree.
- **own add measured not used for decode residual**: 56 calls with D=1024:
  `torch.add(..., out=)` 1.62ms/56 vs `_s600_own_add_out` 9.35ms/56
  (0.17ms/task ×56); residual currently 5.17ms includes 56 add + rmsnorm dependencies,
  own add as a single launch is actually slower, keep torch.add (same for prefill unless a multi-row version exists).
- **decode fused qknorm (rows=16 q / rows=8 k) + f16 rope table**:
  * new profile (6ee7bfa, 4 cores): **116.52ms/step** (previously 129.7ms);
    linear_batch 39.71 / rmsnorm 15.61 / **qknorm 13.35** / residual 5.17;
    batch_call 34.88ms.
  * STEP0 token 576 logit_maxdiff 0.0234; N24 first_diff=None,
    118.5ms/step; **GEN64 match True first_diff None**, 127.2ms/step
    (incl. script overhead), logit maxdiff 0.0449.
  * Switch: `FLAGOS_S600_QKNORM_OWN=0` falls back to separate rmsnorm+rope.
- **prefill executor switched to own path**: hidden rmsnorm rows=2 (8 tasks/16 tok),
  q/k use `s600_own_qknorm_*` (q rows=16, 16 tasks/layer; k rows=8, 16 tasks;
  table w|cos|sin|pad), removed full-KV `zero_()` in reset (a single 461ms!).
  * Results (6ee7bfa, 4 cores) tokens fully match eager:
    L16=1341ms, L32=1233ms, L64=2350ms, L128=6660ms, L256=18306ms
    (previously 1684/1848/3350/8200/20813).
  * L16 profile top: bmm 28.5ms(56), add 22.5ms(86), slice 16.4ms(2805!),
    copy_ 11.6ms(171), _to_copy 8.7ms(231), mul 7.7ms, softmax 7.6ms,
    clone 5.1ms, empty 3.1ms; the rest is in TAE batch/own kernels and the Python
    per-token loop. Next optimizations: reduce per-token slice/loops (merge q/k rows buckets or
    combine two tokens per table), reuse attention kv cast/contiguous, multiadd WIP.

## 6.26 prefill L16 real wall breakdown (520ms steady state, not 1.34s)

- The earlier 1.34s/L16 included first-time own kernel compilation/init; after 3 consecutive runs, steady state
  **519.5ms** (py_overhead 1.5ms), L32=1075ms(2 chunks), L64=2307ms(4),
  L128=6556ms(8), L256=18308ms(16), tokens all consistent.
- **L16 steady wall breakdown** (timed by task kind, incl. sync waits):
  * qknorm **213.4ms** (call 178.1 + python slice 27.5; 896 tasks ≈0.20ms/task)
  * hidden_rmsnorm **122.2ms** (448 tasks rows=2 ≈0.27ms/task)
  * tae_batch **57.6ms** (112 calls / 197-job M=16, 4 cores)
  * attention: q_prep 20.6, pv_bmm 19.7, qk_bmm 17.3, kv_copy_cast 11.4,
    mask_add 10.4, softmax 8.2, out_copy 2.9 (total ~90ms)
  * residual 13.3, silu 12.0, lm_head 3.1, kv_write 2.8, argmax 1.6,
    final_norm 1.5, embedding 0.2.
- **The explosion at L128/L256 is mainly the softmax slow path**: softmax is 8.2ms at L16,
  L64 ~<70ms, L128=**1562ms**, L256=**5233ms** (cols>64 uses the 5/7-dispatch
  VPU combination, while ≤64 uses single-dispatch `row_softmax`); next are qknorm's fixed
  216ms/chunk, hidden norm 122ms/chunk, attention qk/pv growing with kv
  (L256 1.6/1.49s), q_prep 1.39s, kv_copy 0.92s.
- Optimization suggestions (by gain):
  1. for cols>64, use 64-column chunked online softmax or a dedicated
     long-column kernel; L128/256 could drop >1.5s/5s;
  2. integrate new HEAD `3d676f1`'s `add_rmsnorm rows=1/2`: decode's 56
     add+norm points (expected residual+hidden norm ~20ms→~10ms); prefill
     hidden add+norm rows=2 (16 tasks/layer/point, 122+13ms→~10ms/chunk);
  3. qknorm merge/async: combine two tokens of k into rows=16 (16→8 tasks/layer), q/k
     have no dependency within a layer so they can be async batch-enqueued (vpu-sched: sync 0.17ms→async 0.11ms),
     expected qknorm 213ms→~90ms;
  4. q_prep: avoid repeated per-chunk/layer q cast+scale+contiguous allocations;
     attention kv cast/contiguous can be reused.
- **decode bmm measurements** (6ee7bfa profile): bmm_f16_qk **15.42ms**,
  bmm_f16_pv **13.09ms**, total **28.5ms/step**; tae probe C layer ~19.2ms
  (28 layers ×0.687ms), the ~9ms gap comes from per-layer handler sync/allocation (28 qk/pv each).
  Can integrate async stream batching to reduce sync waits.

## 6.27 add_rmsnorm + qknorm k two-token (3d676f1)- C++ added `_s600_own_add_rmsnorm_available/out` (packs `[x|residual]`/`w` into persistent
  scratch inside C++, runs `s600_own_add_rmsnorm_rows=1/2`,
  unpacks back to h/y); scratch is now persistent (no more per-call at::empty).
- decode: the 56 hidden norm points changed to `add_rmsnorm rows=1` (lay0 input norm
  kept separate, final fused into the last layer's MLP residual); the plan drops 56 residual
  + 56 hidden rmsnorm and adds 56 add_rmsnorm; `FLAGOS_S600_ADD_RMSNORM_OWN=0`
  falls back to the old plan. Tokens: STEP0 576/logit 0.0234, N24 first_diff=None.
  * profile (affected by on-board concurrency noise): **126.4ms**, of which add_rmsnorm
    **17.73ms**, rmsnorm 0.40ms (old: residual ~5.2 + rmsnorm ~15.6≈20.8);
    one call incl. C++ packing/sync ~0.32ms (kernel 0.18), ~7ms more can still be saved;
    linear_batch 43.9 / qknorm 15.0 are 4/1.6ms higher than quiet runs, so this round's total
    increase is mostly on-board noise.
- prefill: hidden add+norm rows=2 fusion (input norm uses the previous layer's down residual,
  post norm uses o residual; final computes only the last row), qknorm k two tokens merged into
  rows=16 (8 tasks/layer), table `[w|cos0|sin0|pad]x2 + [w|cos1|sin1|pad]x2`.
  * Results tokens all consistent (13/3283/11/916/279); first call includes kernel compilation:
    L16 1337 / L32 1132 / L64 2389 / L128 6571 / L256 18805ms;
    steady-state L16 about **504ms** (qknorm 166.9, 46ms down from 213.4;
    hidden add+norm+norm total 165.6ms vs old hidden norm 122+residual13=135,
    not offset yet due to C++ packing/sync, to optimize).
- softmax calling convention for vpu: `torch.softmax(scores, dim=-1)`, scores contiguous f32,
  shape `[16 heads, qb, kv_len]` (qb=16; for long kv qb automatically drops to
  8/4), rows=16*qb (usually 256), cols=kv_len (≤64 single-dispatch fast; 129+
  L128=1.56s, L256=5.23s); once per layer per query block, L16=28/chunk,
  L128=28×8 chunks=224 times.

## 6.28 async qknorm + rows=16 add_rmsnorm (b2926d5/b19c0ff)

- **prefill hidden add+norm switched to rows=16** (`s600_own_add_rmsnorm_rows=16`,
  16 tokens=1 task/point; lay0 input norm still rows=2). C++ bindings allow
  rows 1/2/4/8/16; packing/unpacking still uses persistent scratch.
- **qknorm async batching**: new C++ `_s600_own_async_begin/submit/sync`
  (`s600_stream_create` + `s600_run_ext_async`, clean_mask=0,
  invalidate_mask=out bit2, each batch ≤56 in flight; q rows=16 16 tasks + k two-token
  rows=16 8 tasks = 24 tasks/layer, same kernel image, one enqueue and one sync).
  Python precomputes q/k/qpair slice views, removing per-token slice overhead.
- Results (b2926d5, 4 cores, `FLAGOS_S600_ASYNC=0`):
  * **L16 steady-state wall 341.2ms** (previous 519.5ms; py_overhead 1.7ms):
    qknorm **112.9ms** (call 86.4 + py 16.7; was 213.4),
    tae_batch 58.6, hidden_addnorm 24.4, hidden_rmsnorm 24.6 (incl.
    rows16 add+norm for layer1.. input norm; was 165.6 total),
    attention ~90ms, silu 12.0 etc.
  * First call includes kernel compilation: L16 1198 / L32 731 / L64 1539 / L128 4940 /
    L256 15348ms; tokens all consistent (13/3283/11/916/279).
- decode: add_rmsnorm drops StreamSync/AsyncCtxSync in non-async mode
  (`s600_run` is already synchronous when `FLAGOS_S600_ASYNC=0`), profile **116.31ms**
  (linear_batch 40.57 / add_rmsnorm 18.52 / qknorm 13.55 / rmsnorm 0.38;
  batch_call 35.11ms); tokens N24 first_diff=None. One add_rmsnorm call is still
  ~0.33ms (incl. C++ packing/unpacking and s600_run sync), to reduce further or revert.
- runtime b19c0ff: per-ctx in-flight cap 56 (auto-drain above it), so our
  24 tasks/layer batches are safe; the flag0 clean flush optimization applies directly.
- TODO: vpu long-column softmax (main cause for L128/L256); prefill hidden rows=16 can
  use async batching (currently 1 task per point, synchronous); qknorm py slice 16.7ms can
  be eliminated with a C++ batch binding; decode bmm handler de-sync; FX lowering
  canonicalization; `_s600_replay_*` cleanup.

## 6.29 qknorm C++ batch binding (L16 steady state 317.5ms)

- New `_s600_qknorm_prefill_batch(qin, qtab, qout, kin, kpairtab, kout,
  past, t, n_heads, n_kv)`: C++ does one `OwnAsyncBegin(1,16)` and submits 16 q rows=16 +
  8 k rows=16 per token with direct offsets (same kernel image),
  then one `s600_stream_sync`; Python no longer does per-token slicing/loops.
- Results (b19c0ff, 4 cores, `FLAGOS_S600_ASYNC=0`):
  * **L16 steady-state wall 317.5ms** (was 341.2): qknorm **95.1ms**
    (was 112.9; qknorm_py 16.7ms eliminated), tae_batch 58.0,
    hidden_rmsnorm 24.3 + hidden_addnorm 22.8 (rows=16 add+norm).
  * First call includes kernel compilation: L16 1141 / L32 761 / L64 1630 / L128 5261 /
    L256 15567ms; tokens all consistent 13/3283/11/916/279.
- Note: if the previous pending batch >0, `OwnAsyncBegin` syncs first before switching batches
  (to avoid losing tasks).
- TODO: if isa2 supports packed rows=32..256, qknorm can reduce tasks further (reserved table
  per 4-row block, cos/sin in row order); add_rmsnorm rows=1 per call 0.33→≤0.22ms
  (w packing cache/reduce unpacking); decode bmm handler de-sync; vpu long-column softmax;
  FX lowering canonicalize; `_s600_replay_*` cleanup.

## 6.30 add_rmsnorm zero-copy/weight cache + f16 bmm de-sync (b19c0ff)

- `OwnAddRmsnormOut`:
  * packed weight `[w]×2*rows` cached by source pointer (96 entries), no more repeated copies per call;
  * defaults to `s600_run_ext_ex` (`clean_mask=0x3`, `invalidate_mask=0x4`,
    zero-copy); `FLAGOS_S600_ADDRMS_EXT=0` falls back to the `s600_run` copy path;
  * still keeps in/out packing/unpacking.
- f16 sync bmm (`TaeBmmF16Qk/Pv`): drops the trailing `AsyncCtxSync`, the leading one is only
  called when `FLAGOS_S600_ASYNC!=0`.
- Results (4 cores, async=0):
  * **decode profile 112.47ms/step** (was 116.31): linear_batch 39.03,
    add_rmsnorm 17.92 (0.32ms/call, still above the 0.22 target), bmm_f16_qk 13.50 +
    bmm_f16_pv 11.45 = **24.95ms** (was 28.5, C probe 19.2), qknorm 13.20,
    rmsnorm 0.30, batch_call 34.21; N24 first_diff=None, 113.9ms/step;
    STEP0 576/logit 0.0234.
  * **prefill L16 steady state 308.5ms** (was 317.5): qknorm 95.6, tae 58.1,
    hidden_rmsnorm 19.9 + hidden_addnorm 18.7 (total 38.6, was 47.1);
    first call L16 1093 / L32 674 / L64 1432 / L128 4780 / L256 14841ms;
    tokens all consistent 13/3283/11/916/279.
- TODO: remove x/residual packing/unpacking in add_rmsnorm (current bottleneck ~0.14ms/call);
  remaining ~5.7ms in bmm handler (switch to submit/finish or remove the Python layer);
  vpu long-column softmax; FX lowering canonicalize; `_s600_replay_*` cleanup.

## 6.31 Default env/known precision and limits + replay cleanup (b19c0ff)

- **Default configuration (decode)**: `RMSNORM_OWN=1`, `OWN_ROPE=1` (f16 table default),
  `QKNORM_OWN=1`, `ADD_RMSNORM_OWN=1`, `BMM_F16=1`, `BMM_F16_ASYNC=0`,
  `BMM_F16_PV_F32=0`, `BATCH_CORES=4`, `RUNTIME_RESET=1`;
  `FLAGOS_S600_ADDRMS_EXT=1` (zero-copy ext, 0 falls back to copy);
  `FLAGOS_S600_ALLOW_VPU_BMM` unset → all matrix ops go through TAE (VPU bmm disabled);
  `FLAGOS_S600_PREFILL_OWN=1`, `S600OPS_ASYNC` default 0 (decode sync path),
  runtime in-flight cap 56/ctx.
- **Known precision**: f16 rope default is bit-aligned with ATen f16; own rmsnorm uses f32/≤0.5ulp
  (1-ulp difference from old, but 24/64/GEN64 tokens align); qknorm rows=16 occasionally 1-ulp near zero;
  add_rmsnorm h bit-exact, y maxulp 0.50. 4-combination test: the old f32
  rope was the culprit for the earlier step6 flip; with the f16 table, all old/own combinations align 23/23 with CPU.
- **Known limits**: VPU bmm fallback disabled (TAE returning -1 triggers TORCH_CHECK);
  synthetic KV at L=128 has 1 known f32 PV dispatch difference on the old path; prefill
  L128/L256 hit `row_softmax` cols>64 slow path (L128 1.56s/L256 5.23s, awaiting new vpu library);
  decode add_rmsnorm per call still ~0.32ms (packing/unpacking).
- **Cleanup**: the four Python prototype bindings `_s600_replay_start/stop/task_count/run` have been
  removed (`_C` no longer exposes them); C++ Runtime recording is off by default, so the default path is clean.
- **FX lowering canonicalize**: still unfinished (`s600_lower` outputs an 889-task
  fine-grained prefill plan; compiled prefill still executes the old graph). Confirmed that
  Dynamo prefill graph placeholder names map directly to HF parameter paths
  (`l_args_0_modules_model_modules_layers_modules_0_modules_self_attn...`),
  so next we can build the compiled entry of `Qwen3PrefillExecutor` from the placeholder→parameter mapping
  and map outputs to cache/logits; or first canonicalize the plan schema.

## 6.32 TAE TERMS end-to-end prefill evaluation + f3fae7a (b19c0ff/f3fae7a)

- `S600_TAE_MM_TERMS=1/2` in the prefill executor (L16..256, fixed prompt):
  * terms=1: tokens all match (13/3283/11/916/279), first call progressively
    L16 1061 / L32 619 / L64 1318 / L128 4627 / L256 14351ms;
  * terms=2: tokens all match; L16 1093 / L32 660 / L64 1417 / L128 4780 /
    L256 14735ms;
  * default 3-term: L16 1093 / L32 674 / L64 1432 / L128 4780 /
    L256 14841ms. End-to-end gain only ~3–5% (mm is only 58ms/317ms),
    while precision relL2 5.6e-3/4.0e-3 vs 2.7e-5; recommend **not changing the default**, experimental
    switch only; decode not switched (M=1 gives no gain).
- `f3fae7a` multi-core prefill bmm API (`s600_tae_bmm_f32_multi`): not yet integrated into
  the prefill executor; integration condition N/K≥128 (L=16 stays single-core), expected
  qk/pv for large kv each drop ~1.3–2×; but at L128/L256 the softmax slow path (1.56s/5.23s)
  is still the main cause; revisit after the new vpu library.
- The four `_s600_replay_*` prototype bindings were removed from `_C` and rebuilt; decode N24 tokens
  align (114.2ms/step). FX lowering canonicalize→compiled prefill still not
  done (see 6.31).

## 6.33 verify finding confirmed: synthetic KV all-old env + L2048 resource limit

- **Root cause of synthetic KV "old" mismatch = incomplete env**: setting only
  `RMSNORM_OWN=0, OWN_ROPE=0` leaves qknorm (rows=16 near-zero 1-ulp) and
  add_rmsnorm/f16 bmm active, and synthetic repeated KV amplifies differences. **Full old-path env**:
  `FLAGOS_S600_RMSNORM_OWN=0 FLAGOS_S600_OWN_ROPE=0
  FLAGOS_S600_QKNORM_OWN=0 FLAGOS_S600_ADD_RMSNORM_OWN=0
  FLAGOS_S600_BMM_F16=0` (prefill additionally `FLAGOS_S600_PREFILL_OWN=0`).
- Re-ran on board with full old env (max_seq=1024, f3fae7a):
  * L=65 tok 8519 = eager 8519 ✓; L=128 tok 482 = eager 482 ✓;
    L=256 tok 13768 = eager 13768 ✓; L=1024 tok 17250 = eager 17250 ✓.
  → all of verify's L65/128/256/1024 old mismatches are eliminated; **the L=128 KNOWN
  applies only to the new/f16-bmm path** (with full old path incl. BMM_F16=0, L128 also matches).
- **L2048 OOM**: `Qwen3DecodeExecutor(max_seq=2048)` static KV is
  `[28,16,2048,128]` f16 (GQA-expanded to 16 heads) = **234,881,024 B each**,
  K/V ~469.8MB total; eager cache has 8 kv heads (half). verify fails allocating this 234MB while
  keeping the eager reference cache. Hard to halve currently while keeping the bmm layout;
  recommend recording as a **resource limit (ENV)**: for L2048 use a separate process / release the eager reference
  before creating the executor, or limit max_seq to 1024 (verified passing). Also verify can, for the L2048
  reference, save eager logits/tokens and release the cache before running the executor.

## 6.34 qknorm_big rows=128/256 integration (bb18c6d)

- New C++ bindings `_s600_own_qknorm_big_available` / `_s600_qknorm_big_own_out`
  (`s600_own_qknorm_big_make_rows`, default `s600_run_ext_ex` zero-copy,
  `FLAGOS_S600_QKNORM_BIG_EXT=0` falls back to copy path).
- prefill: 2 tasks per layer (q whole chunk rows=256, k whole chunk rows=128):
  * q table directly takes `qtab[past:past+16]` (4 `[w|cos|sin|pad]` blocks per token,
    contiguous by token); k table takes `kpair[past/2:past/2+8]` (4 blocks per token pair).
  * Fallback: `FLAGOS_S600_QKNORM_BIG=0` returns to the rows=16 batch path.
- Results (bb18c6d, 4 cores, async=0):
  * **L16 steady state 230.1ms** (was 308.5; qknorm **22.6ms**, was 95.6;
    tae_batch 56.3, hidden_rmsnorm 19.6 + hidden_addnorm 17.7).
  * First call includes kernel compilation: L16 1021 / L32 531 / L64 1169 / L128 4285 /
    L256 13726ms; tokens all consistent 13/3283/11/916/279.
- L128/L256 are still mainly determined by softmax long columns (awaiting vpu) and attention qk/pv
  (can use multi-core bmm); for L16 the next items are mainly attention ~90ms + tae 56ms.

## 6.36 Compiled prefill: opt-in static graph only

Set `FLAGOS_S600_PREFILL_EXEC=1` **before compilation** to try the specialized
executor. The default is ordinary FX execution. The only admitted program is
the cache-free, batch-one, 16-token Qwen3-0.6B trace described below. A graph
size threshold does not prove that replacing it preserves its outputs.

To reproduce the signature, use torch 2.10.0 and Transformers 5.27.1 on S600.
Load the fp16 checkpoint in eval mode on `flagos:0`. Under `torch.no_grad()`,
compile the model with `dynamic=False, fullgraph=True` and call it with
`input_ids` (contiguous int64 `[1,16]`), `past_key_values=None`, `use_cache=True`.
In the backend, `_prefill_signature(gm, example_inputs)` fingerprints the FX
program including its return expression and all input shapes, dtypes, devices
and layouts. The validated graph has 312 inputs and returns 28 pairs of
values then keys, followed by logits. New FX formatting can disable the
optimization. Do not update the signature on a mismatch without checking the
graph and comparing its outputs against the original model on hardware.

Each entry owns an executor, resets its cache per prompt and snapshots the
outputs. Replaced parameters, mutated weights/buffers, unversioned inputs,
grad-requiring execution and supplied caches stay on the graph path. A new
operation such as `logits + 1` changes the program and must not be dropped.

### Historical prototype measurements (bb18c6d; not current defaults)

- `s600_compile.s600_backend` recognizes the full prefill graph (node>1500 and
  placeholder>300; decode fragment graphs do not match) and **dispatches directly to
  `Qwen3PrefillExecutor`**:
  * at compile time, maps Dynamo placeholder names to HF parameter paths
    (`l_args_0_modules_..._parameters_weight_` → `weight`;
    `rotary_emb_buffers_inv_freq_` → `inv_freq`; `attention_scaling`),
    builds a lightweight model proxy (`embed_tokens` callable, `rotary_emb`
    computes cos/sin on CPU), caches the executor by embed weight ptr
    (max_seq=512, chunk=16).
  * First-chunk graph (no cache placeholder): `prefill(reset=True, full_logits=True)`
    recomputes; subsequent-chunk graph (contains 56 cache placeholders): `reset=False` continues writing
    static KV; returns 57 outputs (per-layer values/keys [1,8,kv_len,128] extracted from static
    KV `0::2` heads, + logits [1,16,151936]); `Qwen3PrefillExecutor`
    adds `reset/full_logits` parameters and M=16 lm_head (last-row token unchanged).
  * Note: compiled decode still uses the old graph path; `s600_lower` 889-task
    schema canonicalization is not a prerequisite for this path (placeholder→ArgSlot mapping already done).
- Measurements (bb18c6d, 4 cores, async=0, `test_prefill_chunked.py`):
  * **Tokens match eager for all L**: 16→13, 32→3283, 64→11, 128→916,
    256→279; all logs show `full prefill graph -> Qwen3PrefillExecutor`.
  * Times (incl. Dynamo compilation): L16 17124ms, L32 16079ms, L64 28477ms
    (cold compile); L128 **4717ms** (eager 9159), L256 **14724ms**
    (eager 22818) — L128/256 use the compiled graph, directly showing runner speed.
- Remaining: `s600_lower` plan IR canonicalization/replay for compiled prefill (not wired);
  `_s600_replay_*` already deleted; multi bmm off by default (only worthwhile for a whole block with large M);
  vpu long-column softmax awaits the new library; after tae weight fix, WeightCache can safely evict.

## 6.37 Default env summary table and decode wrapper analysis (c22a865)

- **Default env summary** (Torch-FL S600 path):
  * `FLAGOS_S600_RMSNORM_OWN=1`
  * `FLAGOS_S600_OWN_ROPE=1` (f16 table default, bit-aligned with ATen f16)
  * `FLAGOS_S600_QKNORM_OWN=1`, `FLAGOS_S600_QKNORM_BIG=1`
  * `FLAGOS_S600_ADD_RMSNORM_OWN=1`, `FLAGOS_S600_ADDRMS_EXT=1`
  * `FLAGOS_S600_BMM_F16=1`, `FLAGOS_S600_BMM_F16_ASYNC=0`
  * `FLAGOS_S600_BMM_F16_PV_F32=0`
  * `FLAGOS_S600_BATCH_CORES=4`
  * `FLAGOS_S600_RUNTIME_RESET=1`
  * `FLAGOS_S600_PREFILL_OWN=1`, `FLAGOS_S600_PREFILL_MULTI=0`
  * `FLAGOS_S600_PREFILL_EXEC=0` (opt in only for the validated static graph;
    each compiled entry owns its executor, resets per prompt and snapshots
    outputs. Continuations with supplied KV tensors run through the graph.)
  * `FLAGOS_S600_ASYNC=0` (decode sync path; runtime in-flight cap 56/ctx)
  * VPU bmm disabled by default: `FLAGOS_S600_ALLOW_VPU_BMM` unset (matrix ops must use TAE)
- **Known limits**: f16 rope bit-exact; own rmsnorm 1-ulp; qknorm rows=16 near-zero
  1-ulp; L2048 static KV `[28,16,2048,128]`×2=470MB → ENV; L128/256 long-column
  softmax slow path (awaiting vpu); multi prefill bmm only worthwhile for whole-block large M;
  compiled decode and default prefill use the graph; `s600_lower`
  889-task schema canonicalization not wired.
- **decode wrapper analysis** (candidate optimizations, not changed yet):
  * silu: `SiluMulOwn` does at::empty output + possible pad, `StreamSync`,
    `dlsym` 3 times per call; can use a static padded output slot/cache dlsym/drop sync when ready;
    28 calls/step, currently 8.1ms vs kernel ~5ms.
  * softmax: handler goes through `s600_vpu_row_softmax_f32`, 28 calls/step 6.8ms vs
    kernel ~4.8ms; can use static output/no temporary allocations.
  * add_rmsnorm 0.32ms/call (kernel 0.18): remaining packing/unpacking + ext sync;
    zero-copy layout needs TAE to write `[x|residual]` halves directly (plan slot adjustment).
  * bmm qk+pv 24.95ms vs C probe 19.2ms: 56 sync API/handler overheads;
    submit/finish on both sides of softmax cannot overlap (dependency), needs merged bindings.
- Regression confirmation: decode N24 first_diff=None (114.2ms/step after replay cleanup);
  prefill eager L16..256 tokens all align (qknorm_big, L16 steady state 230.1ms);
  compiled prefill L16..256 tokens all align and go through the executor; long context with full old env
  L65/128/256/1024 aligns with eager; L2048 recorded as ENV.

## 7. Files in this round's working tree
* `torch_fl/accelerator/bpu/s600_compile.py`: `backend="s600"` prototype (constant folding
  + 4 pattern passes + dummy custom ops).
* `torch_fl/accelerator/bpu/s600_plan.py`: `S600Plan` IR, `PlanCache`,
  `KvBucketTable`, Qwen3 rowstack template plan (711 tasks, bmm bucketed by kv_len)
  + CPU self-test.
* `torch_fl/accelerator/bpu/s600_lower.py`: first version of FX graph → `S600Plan` lowering
  (each FX value gets a `BufferSlot`, metadata alias propagation, custom op → fused task,
  SDPA → 2 bmm + softmax + scale, linear → rowstack launch, residual/cat/
  cast/embedding as explicit tasks; `gm._s600_plan` attached to the compiled result).
* C++ prototype changes (uncommitted, only the 5 files above): recording/replay APIs and hooks.
* Board scripts in `~/torchfl_work/` (do not use `/tmp`); `~/bpu_lock.sh` provides locking.
* Not wired yet: `backend="s600"` auto-registration (`torch_fl/__init__.py`), FX→plan
  lowering, semantic replay, multi-core scheduling.
## 6.35 Multi-core prefill bmm integration (bb18c6d, off by default)

- C++ added `_s600_tae_bmm_f32_multi_available` / `_s600_tae_bmm_f32_multi`
  (`s600_open_multi(4)` resident 4 ctxs; `s600_tae_bmm_f32_multi`).
- prefill attention calls multi for QK/PV when kv_len≥128 and `FLAGOS_S600_PREFILL_MULTI=1`,
  otherwise torch.matmul (default **0**, off for now).
- Measurements (bb18c6d, 4 cores), tokens all consistent (13/3283/11/916/279):
  * default single-core (after qknorm_big): L16 1021 / L32 531 / L64 1169 /
    L128 4285 / L256 13726ms;
  * multi on (kv≥128): L16 1024 / L32 525 / L64 1178 / L128 4350 /
    L256 15364ms.
  * Currently called per query block (qb=16, qb=8 for L256 long kv) with small-M multi,
    no gain seen and L256 is actually slower (possibly small M + thread pool/other agent concurrency noise);
    bindings and switch retained for evaluation after tae/verify tuning, off by default.

## 6.38 silu wrapper fast path (c22a865)

- `SiluMulOwn` gains `reuse_out`: caches static padded gate/up/out slots by n
  (avoiding 28 × 3 at::empty/pad copies per step), drops `StreamSync` when `FLAGOS_S600_ASYNC=0`;
  new `_s600_own_silu_mul_fast`, decode handler prefers fast
  (`_s600_own_silu_mul` keeps the original allocation semantics).
- profile: silu **8.1→7.57ms** (kernel ~5–6ms, still C++ trans overhead);
  rest: linear_batch 39.37 / add_rmsnorm 17.47 / bmm qk 13.41 + pv 11.30 /
  qknorm 13.23 / rmsnorm 0.35; N24 first_diff=None (114.9ms/step),
  STEP0 576/logit 0.0234.
- softmax static output / merged qk→softmax→pv bindings not done this round (needs new C++
  combined kernel/changes to SoftmaxImpl allocation, higher risk/effort, left for the vpu long-column softmax
  new library).

## 6.39 Merge qk→softmax→pv (_s600_attn_f16_out) + audit abb4325

- New `_s600_attn_f16_out(q,k_base,v_base,out,L,nkv,stride,scale)`:
  inside C++, `TaeBmmF16Qk`→`at::softmax(scores,-1)`→`TaeBmmF16Pv`; the decode
  plan's three tasks (bmm_f16_qk/softmax/bmm_f16_pv) are fused into a single task `attn_f16`
  (`FLAGOS_S600_FUSE_ATTN=0` falls back).
- Measurements (c22a865, 4 cores, async=0): **attn_f16 29.76ms** (was qk 13.41 +
  pv 11.30 + softmax ~6.8 ≈31.5); profile total 113.16ms (linear_batch
  41.05 noise); N24 first_diff=None, 113.5ms/step; STEP0 576/logit
  0.0234. Tokens all aligned.
- **abb4325 audit**: Torch-FL C++ has no direct `hb_bpu_mem_alloc/free`; only
  TAE `weight_free` (now using tae's internal pool, stable VA/IOVA) and at::Tensor
  caching allocator. own kernel EXT binding objects:
  * silu static pad/out, qknorm tables, add_rmsnorm persistent scratch; add_rmsnorm
    scratch may realloc when rows go 1→16 (old VA freed), and executor
    static KV/tables' VA may be reused by new objects after release — runtime abb4325's IOVA validation/
    retarget already covers this; `s600_purge_bindings` can be called manually on realloc/destroy
    (currently not called, automatic path is safe).
  * no path that frees while in-flight; `RuntimeReset` drains before resetting.


## 6.40 vpu long-column softmax (48527ad) + static scores/probs

- `TaeAttnF16` (`_s600_attn_f16_out`) changed to persistent static `scores_buf/probs_buf`
  (f32, grown on demand), `at::_softmax_out(probs, scores, -1, false)` uses the new
  vpu long-column row_softmax; decode plan `attn_f16` is a single task.
- **prefill eager (48527ad, 4 cores, async=0) tokens all consistent**:
  * L16 1027 / L32 531 / L64 1156 / **L128 2903** (was 4285) /
    **L256 9579ms** (was 13726); L128/L256 faster by ~1.38s / ~4.15s respectively.
- decode (same round, high on-board concurrency noise): profile **118.96ms/step**
  (linear_batch 42.81 / attn_f16 32.45 / add_rmsnorm 19.12 / qknorm
  13.59 / silu 8.08); N24 first_diff=None, 117.0ms/step; STEP0 576/
  logit 0.0234. attn_f16 is higher than c22a865's 29.76ms, in the same direction as linear_batch
  (39→42.8), mostly on-board concurrency noise; the new softmax short-column path may have extra
  wrapper overhead; re-measure median when quiet.
- Full verify pending: compiled prefill L16..256 not rerun this round (path unchanged, tokens
  previously all aligned); long context with full old env aligned; L2048 still ENV; SDK 203 symbols pending
  sdk repackaging.


## 6.41 Full-device stage: host cleanup + C++ PlanHandle skeleton

- Interface requirements sent separately to runtime/isa/isa2/tae, cc llc-isa/vpu-sched
  (runtime replied it will provide `s600_graph_create/add_node/finalize/launch/sync/
  destroy`, `s600_event_*`, `s600_mem_*`, `s600_copy/gather_rows_async`;
  destroy order graph_destroy→purge→mem_free).
- **Host cleanup (s600_exec.py)**:
  * `last_logits_cpu` becomes a lazy property: by default no longer D2H the whole 151936 logits row each step,
    only when verification/debugging actually reads the property or `FLAGOS_S600_KEEP_LOGITS=1`;
    lazy read shape (151936,) verified normal.
  * Per-task timing/temp pop only when `FLAGOS_S600_PROFILE=1`; default
    `profile_enabled=False`, `step()` iterates tasks directly, `last_timings={}`.
- **C++ full-device executor skeleton (new `s600_full_device.h/.cc`)**:
  * `FdPlan` owns weights/KV/qk tables/static activations; `_s600_fd_create` builds once;
    `_s600_fd_decode(handle, token_tensor)` runs all 28 layers in C++
    (embedding→qknorm→kv_write→attn_f16→add_rmsnorm→gate/up→silu→
     down→add_rmsnorm→lm_head→argmax); embedding=ATen placeholder,
    argmax=ATen scalar D2H (to be replaced by isa device kernel); **per-op synchronous
    base path**, runtime graph/stream not yet wired.
  * Python API: `ex.build_full_device()`, `ex.step_fd_token(tok)`,
    `ex.fd_reset()`; `FLAGOS_S600_FD=...` not yet default, Python executor retained.
  * Measurements (4 cores async=0, max_seq=320, same-state comparison):
    - 24-step tokens **identical** to Python executor; 8 steps also identical.
    - steady-state 24 steps: Python **108.48ms/step** vs C++ FD **97.75ms/step**
      (-10.7ms, about -10%, from removing 312 Python dispatches/bookkeeping);
      first 8 steps incl. compilation/alloc: FD 93.66 vs Python 207.36ms.
    - `last_logits_cpu` lazy, `profile_enabled=False` verified.
- Next: replace FD's per-op sync with runtime graph/stream batch submission (expect to remove
  sync overhead further); integrate isa embedding/argmax, isa2 KV/mask/glue/tables; then prefill
  C++ executor. Uncommitted for now, Python fallback retained.

## 6.42 Full device: Plan JSON export + status (vpu-sched)

- New `bench/full_device/export_plan.py`, exported on board (under lock, max_seq=512):
  * `bench/full_device/decode_plan.json`: 312 tasks (linear_batch 113,
    attn_f16 28, qknorm 56, add_rmsnorm 56, silu_mul 28, kv_write 28,
    embedding 1, rmsnorm 1, argmax 1), 326 slots, 734 edges (data+order),
    incl. engine/hw_tasks_est/M-K-N estimates/execution model and the current 97.75ms.
  * `bench/full_device/prefill_plan_template.json`: prefill has no Plan task
    table; exports the per-16-token-chunk 13 op/layer template (op/engine/shape/estimate) +
    measured L16/128/256 and super-task suggestions (decode 2–3 hybrid/layer).
- Super-task: C++ PlanHandle is currently still a per-layer expanded per-op synchronous skeleton;
  a JSON proposal and interface plan with "super-task as node" has been reserved for super-tasks,
  pending new ACU/VPU hybrid kernels + runtime graph API (`s600_graph_add_node`),
  then map each layer's 2–3 super-tasks directly to graph nodes with a single launch.
- Status (to continue): host cleanup (lazy `last_logits_cpu`/`FLAGOS_S600_PROFILE`)
  and C++ FD skeleton done; 24-step tokens aligned, steady state 97.75ms vs Python 108.48ms;
  interface list sent to runtime/isa/isa2/tae and cc llc-isa/vpu-sched; runtime has
  replied with graph/event/mem/copy APIs, to be integrated to replace per-op sync.

## 6.43 Full-device progress (cont.): JSON launch detail + runtime graph pending

- `bench/full_device/decode_plan.json` augmented with `hw_launch_detail`/`measured_ms_per_call_est`/execution model:
  linear_batch has 2 TAE launches per job (197→394); attn_f16 = 1 C++ call containing 3 hardware
  tasks (TAE QK + VPU softmax + TAE PV); kv_write is currently host memcpy (0 launches);
  current FdPlan is per-op sync, 4-core TAE batch, end-of-step argmax scalar D2H.
  prefill lm_head: eager last token only (M=1), compiled full_logits M=16.
- runtime graph/event/mem APIs not yet present in on-board `~/s600-ops` (HEAD 48527ad old library,
  includes lack `s600_graph_*`); asked runtime for a WIP-isolated path + integration granularity
  (capture scope or per-op graph node API; current high-level `TaeMmBatchInto`/
  `TaeAttnF16` etc. hold kernel_t/sync internally and cannot convert directly to graph nodes).
- Blockers/next: once runtime WIP lands, wire FD decode graph mode (batch submission per layer/step,
  keep per-op sync fallback); `_s600_fd_prefill` C++ executor and isa/isa2 device
  kernels pending; current FD steady state 97.75ms vs Python 108.48ms, 24-step tokens aligned.

## 6.44 Partial graph integration prerequisite analysis (runtime WIP check)

- Checked `/tmp/runtime_engine_wip/include/s600ops.h`: it has `s600_graph_create/
  add_node/finalize/launch/sync/node_count/destroy` (manual add_node, single ctx/
  core, repeatable launch), but **no capture/scope or per-node buffer retarget**
  interfaces (grepped, no capture/retarget symbols).
- Even with manual graph nodes, FD's current wrappers have data-dependent host steps that cannot be skipped:
  * `OwnAddRmsnormOut` packs `[x|residual]` into scratch on host each call, and after the kernel
    unpacks `[h|y]`; if capture only replays device nodes, packing/unpacking will not happen → need first
    add_rmsnorm zero-copy layout (TAE writes `[x|residual]` halves directly) or change packing/unpacking
    to device copy/separate kernel nodes before entering the graph.
  * `SiluMulOwn` currently copies gate/up to padded static slots on host each call (bucket 4096
    vs n=3072) and copies output; `RmsNormOwnOut`/`QkNormRopeOut` use `s600_run`
    copy path; need activation slots in padded layout + ext_ex zero-copy before capture.
  * `QkNormRopeOut`'s wcs table switches tensors by position, needs runtime
    per-node buffer/offset retarget (or a kernel accepting a whole-table base + pos).
  * `TaeMmBatchInto`/`TaeAttnF16` still have high-level synchronous semantics; awaiting tae graph-node helper.
- Conclusion: partial graph is not simply enabling capture in FD; it needs at minimum runtime capture/
  retarget APIs + add_rmsnorm/silu/qknorm zero-copy static layout changes (and isa2 KV
  device kernels to cover the whole step). Reported to runtime/lead, awaiting interfaces and layout plan.

## 6.45 FD zero-copy add_rmsnorm + vpu-sched budget requirements

- New `OwnAddRmsnormRaw(packed_in, w, packed_out, rows)`: directly calls the
  add_rmsnorm own kernel (ext_ex, clean_mask=0x2 weight pack only,
  invalidate=0), no host packing/unpacking; FD C++ uses two persistent [2*1024] f16
  ping-pong buffers (state/scratch), exploiting addition commutativity so TAE o_proj/down_proj
  write directly into state/scratch's norm half, add_rmsnorm outputs h/y halves directly serve as the
  next layer's residual/norm; initial rmsnorm writes to state_n, embedding copies to
  state_h (2KB once per step).
- FD measurements (4 cores async=0, max_seq=320, same state): 24-step tokens **identical** to Python
  executor; steady state **FD 96.79ms/step vs Python 107.58ms** (slightly lower than previous
  FD 97.75; gain affected by on-board concurrency noise, correctness confirmed).
- vpu-sched budget.md requirements to fold into later design:
  * decode single-core runs the 28-layer hybrid chain, lm_head split across 4 cores at the end, one
    join/argmax read at step end; target 1 hybrid task/layer (w8 1-term 13.5–16.3ms) or
    2 tasks/layer 16.5–19.3ms; 4 cores for multiple requests.
  * prefill 4-core token-parallel (64 tokens/core), lm_head only last
    token (eager already does this; if compiled full_logits is kept, flag it/off by default).
  * KV switches to 8 KV heads layout (L2048 235MB vs 470MB), needs alignment with tae/isa2
    f16 bmm 8-head read; static large arena + offset; w8 1-term full device
    ~0.95–1.0GB.
  * graph/hybrid required (host enqueue 19.8µs/task → 31–60 hybrid tasks).

## 6.46 FD host point stats (audit) + runtime capture/retarget landed

- FD adds env-gated stats `FLAGOS_S600_FD_STATS=1`:
  `ex.fd_stats() -> (steps,total_ns,embed_ns,kv_ns,argmax_ns)`; C++ host points
  visible/verifiable by audit scripts.
- Measurements (max_seq=320, 32 steps incl. 8 warmup, FD 97.74ms/step):
  * `embed_ns` total 10.8ms (**0.34ms/step**, ATen embedding+copy+rmsnorm placeholder)
  * `kv_ns` total 6.2ms (**0.19ms/step**, host memcpy 224KiB/step)
  * `argmax_ns` total 32.1ms (**1.00ms/step**, `.float()`+151936 scan+D2H)
  → three host points total ~1.53ms/step; isa embedding/argmax + isa2 KV kernels
  can remove them; argmax is the largest.
- runtime WIP update (22:23): supports `s600_graph_capture_begin/end` (captures only
  `run_ext*`, host memcpy not replayed; `s600_run` copy path returns -1 during capture),
  `add_node_ex(retarget_mask)`/`set_node_arg`/`set_node_scalar`/
  `add_copy_node`; retarget takes effect on next launch, in-flight safe; large arena
  base+offset usable; `graph_launch_ex(TRUST_IOVA)` 32 nodes ~11µs/node.
  Next: change RmsNormOwnOut/QkNormRopeOut/SiluMulOwn to ext_ex static padded
  slots, qknorm uses set_node_arg per-pos retarget, wire FD partial graph.

## 6.47 FD zero-copy silu (OwnSiluRaw padded)

- New `SiluPadElems(n)` / `OwnSiluRaw(gate_pad, up_pad, out_pad, n)`:
  activation slots are padded to kernel bucket (Qwen3 inter=3072, pad=4096 f16),
  `s600_run_ext_ex` consumes/produces padded slots directly with no host pad copy/output copy;
  TAE gate/up outputs write the first 3072 elements of padded slots, down_proj reads the first 3072.
- FD measurements (FLAGOS_S600_FD_STATS=1, max_seq=320, 32 steps incl. warmup):
  **96.86ms/step** (previous 97.74), tokens still aligned with Python (last token of 24 steps
  is 389); stats: embed total 11.4ms, kv 5.96ms, argmax 32.2ms.
- Remaining host copies: RmsNormOwnOut/QkNormRopeOut still on `s600_run` copy path,
  kv host memcpy, argmax/embedding placeholders; `_s600_fd_prefill`, FD partial
  graph not started yet.

## 6.48 RmsNorm/QkNorm ext_ex attempt and blockers (reverted to stable FD path)

- Added `RmsNormOwnExt`/`QkNormRopeExt` (`s600_run_ext_ex` zero-copy, clean 0x2)
  and switched FD to ext_ex: 24-step tokens still 389, but every step printed
  `s600_run_ext_ex: hb_bpu_task_alloc failed rc=-3 (ntasks=452)`, time
  104.6ms (worse than 96.86). Inference: decode qknorm uses a different wcs table pointer
  per layer/position, 56 calls/step × new position each step → runtime allocates/accumulates tasks
  for each distinct binding, task capacity/reclamation has an issue (or new HEAD 7c8a10a semantic change).
- Reverted FD's rmsnorm/qknorm calls to `RmsNormOwnOut`/`QkNormRopeOut`
  (run_copy); after rebuild restored: **FD 97.7ms/step, 32-step stats
  (32,3896ms,embed10.8ms,kv6.08ms,argmax32.1ms), last token 389 aligned**.
- Conclusion: qknorm cannot work as "ext_ex calls with a new table pointer per step"; must use
  runtime graph `set_node_arg` to retarget fixed nodes (or a contiguous large table + base+pos
  kernel) before entering partial graph; RmsNorm alone via ext_ex can be retried (initial 1 call/step),
  but first confirm the relationship between task_alloc failure and table pointers/capacity. `_s600_fd_prefill` not started yet.

## 6.49 RmsNormOwnExt isolation verification + tae w8/KV8 interfaces

- Switching only FD's initial rmsnorm (1 call/step) to `RmsNormOwnExt`, keeping qknorm on
  `QkNormRopeOut`: no `hb_bpu_task_alloc` error, 24-step token 389 aligned,
  FD 99.03ms (on-board noise; stats normal). Confirms rc=-3(ntasks=452) comes from
  **the 56 qknorm ext_ex calls with per-step changing table pointers**, not RmsNorm ext.
- tae has landed (uncommitted) the w8 1-term API (`s600_tae_mm_w8_*`, incl.
  `s600_tae_mm_w8_graph_add`) and decode f16 bmm native 8-head compact KV
  (stride=max_seq*128, saving 235MB@2048); prefill f32 bmm still needs B=16.
- FD memory layout next: KV to 8-head compact; w8 weights 596MB need an f16→int8
  quantization/scale device path and scale kernel graph node (pending tae); FD currently uses
  the RmsNormOwnExt + QkNormRopeOut(run_copy) stable path.

## 6.50 w8 1-term / hybrid / prefill design status (d78edd7)

- tae `d78edd7`: w8 1-term API (`s600_tae_mm_w8_weight_bind`,
  `s600_tae_mm_w8_kernel/weight_dev`, `s600_tae_mm_w8_graph_add`) is available,
  single int8 slab 0.596GB, M=1 0.195–0.218ms; but `s600_tae_mm_w8_scale_f32`
  is a host loop, and A quantization/scale/cast must wait for the tae hybrid w8 epilogue, so **not yet wired into
  the FD full-device path** (host experiments can first evaluate relL2 5.47e-3/performance).
- hybrid multi-segment verified (inserting VPU +8–16µs/segment, bitdiff=0) → a whole-layer
  super-task as a single graph node is feasible; after w8 hybrid lands, FD decode targets
  1 task/layer.
- decode f16 bmm natively supports 8-head compact KV (`n_kv_heads=8`,
  `stride=max_seq*128` elements/equivalent bytes to reconfirm with tae); FD needs to change
  `build_full_device`'s kv_k/kv_v to `[28,8,max_seq,128]`, FdKvWrite writes
  8 heads directly (no GQA expansion), and TaeAttnF16 stride updated accordingly; to be changed separately and
  token-tested (prefill f32 bmm still needs B=16, requiring GQA expansion).
- `_s600_fd_prefill`: designed as a 16-token chunk C++ version (static slots,
  TAE M=16 batch, qknorm rows=16/128, attention f32 QK+softmax+PV,
  kv_write chunk, add_rmsnorm rows=16, embedding/argmax placeholders);
  code not written yet (this round first completed RmsNormExt isolation and w8/KV8 interface alignment).

## 6.51 w8 helper/quantization boundary (tae reply)

- `s600_tae_mm_w8_weight_prepare_f16(K,N,b_f16,b_nk,&w,&scale)`: quantizes host f16
  weights into a single K×N int8 BPU slab + per-output-channel `w_scale[N]`
  (`b_nk=1` supports PyTorch N×K layout); can also quantize offline then `weight_bind` resident in
  FD static arena (zero-copy).
- `s600_tae_mm_w8_quant_a_f16` is a host helper; `w8_f32out/run_dev/graph_add`
  do no quantization/scaling: A must be int8 `[M,K]`, C is raw f32 dot (scale=1).
- Full device needs: A quantization fused into the preceding own output (int8 output + per-row scale) or a separate
  VPU quantize node; output scale/cast needs fusion into the following own op (lm_head must keep
  per-channel w_scale for argmax) or wait for tae w8 hybrid super-task (VPU quantize
  → TAE int8 mm → VPU scale/cast). `s600_tae_mm_w8_scale_f32` is a host loop,
  not in the graph.
- `s600_tae_mm_w8_run_dev` (zero-copy device A/C, clean/invalidate pass-through) and
  `graph_add` (bufs {w_dev,a_dev,c_dev}, A int8 `[M,K]` row-major, C f32
  `[M,N]`) verified; FD will first use fixed slots to measure w8 mm node latency/correctness, full graph awaits
  the hybrid epilogue.

## 6.52 tae KV8 / prefill GQA interface confirmation

- `k_head_stride`/`v_head_stride` are in **f16 element counts**; decode compact 8-head
  passes `max_seq*128` (old 16-head expanded passes `2*max_seq*128`, taking even heads); with `n_kv_heads=8`
  GQA indexes compact heads via `g*stride`.
- prefill GQA 8-head is implemented: `s600_tae_bmm_f32_gqa(ctx, n_kv_heads,
  M, K, N, a, b, c)` / `s600_tae_bmm_f32_multi_gqa(...)`:
  * QK: K==128, b=[8,128,N] (compact K^T), c=[16,M,N]
  * PV: N==128, b=[8,K,128] (compact V token-major), c=[16,M,128]
  * A/C keep 16 Q-heads; M=2/16/33,N=64/128/200 vs B=16 expanded
    relL2=0/maxabs=0 (single core); `_multi_gqa` awaits FD multi-core environment verification.
  * Current prefill KV `[L,8,S,D]` token-major; after switching to 8 heads QK needs K^T layout,
    PV needs V head-major token-major; verify when integrating large M/multi-core.
- w8 hybrid quantization/scale still in progress; `weight_prepare_f16`/`quant_a_f16`/
  `run_dev` are host helpers, `scale_f32` is still host, not in FD full device.

## 6.53 w8 hybrid spec/layout (tae design confirmation)

- New `s600_tae_mm_w8_graph_add_ex(...,retarget_mask)` (bit1=A, bit2=C;
  supports set_node_arg when mixed with qknorm/KV nodes).
- hybrid target: M=1/16; lm_head N=151936 VPU epilogue in blocks within the same M=1 kernel
  (each block ≤49152, multiple VPU segments in one task +~2µs/segment). Reserved static slots:
  `a_i8 [M,K] int8`, `a_scale [M] f32`, `w_i8 [K,N] int8`,
  `w_scale [N] f32`, `raw_c [M,N] f32`, `out_c [M,N] f16/f32`;
  `out_c[m,n]=raw_c[m,n]*a_scale[m]*w_scale[n]`.
- **Currently only raw w8 mm nodes are available**; hybrid with device quantize+scale epilogue
  is not generated yet (missing an f16→int8 per-row dynamic quantization VPU template; awaiting confirmation whether
  tae reverse-engineers mm64 or isa/isa2/own provides it). FD first version wires only raw nodes (static/offline
  A int8) to verify correctness/latency, not using host scale for the whole graph.

## 6.54 HEAD 387d934: QkNormRopeExt retry passes

- After the global task budget fix, FD switched back to `QkNormRopeExt` (ext_ex, clean 0x2)
  + `RmsNormOwnExt`: **0 `hb_bpu_task_alloc` errors**, 24-step token
  389 aligned; FD 99.19ms (on-board concurrency noise, slightly higher than 97.7, no more errors/fallback).
  Shows qknorm as ext_ex with a new table pointer per step now works; graph fixed-node
  `set_node_arg` retarget remains the long-term optimum (constant task count).
- FD is currently all-own path: add_rmsnorm raw + silu raw + rmsnorm ext + qknorm ext;
  next: FD partial graph prototype (own node capture/add_node + qknorm
  set_node_arg, 1 layer→28 layers, graph vs non-graph) and `_s600_fd_prefill`.

## 6.55 isa2 device KV write initial integration (a5f2325, opt-in)

- FD `FdKvWrite` can use `s600_own_kv_write_f16` (dlsym, 16-head expanded layout
  currently compatible); enabled by env `FLAGOS_S600_OWN_KV=1` (default 0 keeps host memcpy
  fallback, to avoid current performance regression).
- Measurements (a5f2325, 4 cores async=0, 32 steps): token 389 aligned; but synchronous calls
  73µs/layer×28 → kv total **130.7ms/32 steps=4.08ms/step** (host memcpy is
  0.19ms/step), FD total 104.0ms vs 98.6ms; so off by default for now, awaiting runtime
  graph/async or 8-head compact + batch submission before switching default.
- isa device embedding (`s600_own_embedding_lookup`, host still reads token id
  scalar to compute row address), causal mask (`s600own_mask.h`) pending; argmax awaits isa
  fix. 8-head compact KV layout (`stride=max_seq*128` elements) needs FD to separately change
  KV allocation, FdKvWrite, TaeAttnF16 stride and test tokens.

## 6.56 w8 per-weight scaled compact kernel (tae route A done)

- `s600_tae_mm_w8_weight_prepare_f16_scaled(K,N,b_f16,b_nk,&w)`: f16 weights
  → per-channel int8 slab + auto per-weight compact kernel (one each for M=1/M=16,
  K=N=1024 image=36864B, lm_head ~2.6MB), `w_scale[n]` written into quantInfo q[1];
  output `out[m,n] = (A_i8 @ B_i8)[m,n] * w_scale[n] * a_scale[m]` (c_f32 already multiplied by
  w_scale); synthetic-weight on-board test relL2=5.794e-3.
- Graph: `s600_tae_mm_w8_graph_add/_ex` auto-select the scaled kernel; can also use
  `weight_kernel(w,M)`+`weight_dev(w)` with manual add_node_ex; bufs still
  {w_dev,a_dev,c_dev}, c_f32 already includes w_scale. 196 weight node images ~10–15MB
  (<64MB budget).
- Full device only lacks **A's f16→int8 per-row quantization VPU** (isa working on it; tae doing
  quantize probe/hybrid single projection); FD needs `weight_prepare_f16_scaled` (or wait for
  `weight_bind_scaled`). For M=1/lm_head, the a_scale scalar can be omitted or folded into the successor.

## 6.57 isa device embedding integrated into FD (a5f2325)

- `FdPlan` calls `s600_own_embed_create` at creation; decode calls per step
  `s600_own_embedding_lookup(e, embed_w, token_ids_dev, ids_from_device=1,
  ids_i64, 1, state_h, 1024, 151936, &us)` to write state_h directly (no copy);
  env `FLAGOS_S600_OWN_EMBED=0` falls back to ATen embedding; FdDestroy calls
  `s600_own_embed_destroy`.
- Measurements (a5f2325, 4 cores async=0, 32 steps incl. warmup): token 389 aligned, no errors;
  stats embed total 10.89ms (**0.34ms/step**, incl. initial rmsnorm; comparable to ATen path,
  current lookup host overhead cancels the gain); total 104.53ms (on-board concurrency noise,
  same-period default path 98.6ms).
- Next: fully zero-host-read embedding needs ACU/hybrid indirect; 8-head KV layout,
  KV async/head-major, prefill C++ skeleton, FD partial graph pending.

## 6.58 w8 two-node scheme (quantize + w8)

- tae added `s600_tae_mm_w8_weight_prepare_f16_scaled_ascale(K,N,b_f16,
  b_nk,a_scale,&w)`: bakes both `w_scale[n]*a_scale` into the per-weight compact
  kernel q[1]; A is quantized with a fixed a_scale (`clamp(round(A/a_scale),-127,127)`),
  output is already the true value with no post-processing (for M=1 that row's amax/127 is optimal; for M>1 precision
  depends on the fixed scale). On-board maxdiff vs per-row+postscale = 6.6e-5.
- Two schemes:
  * fixed scale: `_ascale` version, FD graph has only quantize node + w8 node, no
    a_scale post-processing;
  * per-row dynamic: `weight_prepare_f16_scaled`, output then multiplied by a_scale[m]
    (for M=1 the scalar can be folded into the following norm/residual; lm_head argmax can ignore it).
  Nodes uniformly use `weight_kernel(w,M)`+`weight_dev(w)`+`add_node_ex`, bufs
  `{w_dev,a_dev,c_dev}` (a_i8 [M,K], c_f32 [M,N]).
- Pending isa's device quantize interface/layout to choose and wire into FD; single hybrid
  task (VPU quantize within the same TAE task) as a later optimization.

## 6.59 device-only audit baseline (decode_fd / prefill_exec L16)

- decode_fd (pre-edeea88 library 6,286,128B): host wall **embed 0.73ms +
  kv_write 0.20ms + argmax 1.78ms = 2.71ms/step**; ATen host data volume
  1.22MB/step: `_to_copy` 607,752B (logits.float 151936 f32 + 8B D2H),
  `argmax` host scan 607,752B, embedding 2KB, copy_ 2×2KB.
  → Priorities: isa device argmax (saves ~1.8ms; prefetch logits f32/f16→device
  argmax), split initial rmsnorm stats out of embed + device-side id/row address (or accept
  8B H2D), remove `_to_copy`/`copy_` ATen remnants.
- prefill_exec L16: host **23.28MB/step** (`_to_copy` 13.46MB + `clone`
  9.18MB + mask where/full/zeros_like/le/arange + argmax 0.6MB +
  embedding 32KB), host KV chunk 28 times, `aten.add.Tensor` int64 host
  loop 31 calls/step. → `_s600_fd_prefill` must use static buffers, device
  mask (s600own_mask), device KV (head-major/8-head), own
  embedding/argmax, and forbid host clone/cast/where.
- Audit script: `bench/full_device/audit_device_only.py` (`--path fd` for comparison),
  baseline `audit_baseline/baseline_final.json`.

## 6.60 runtime WIP 23:44 (session fingerprint/retarget)

- session hit checks kernel content fingerprint (metadata/tables + full image ≤256KiB;
  sampling for large images); same VA with new content no longer reuses the old session; large images >256KiB
  need stable storage during caching, or call `s600_kernel_invalidate` per ctx before freeing.
- New exports `s600_kernel_invalidate`, `s600_arena_alloc_kv_layer` (8-head
  per-layer KV), macro `S600_SESSION_HASH_MAX=256KiB`; ABI purely additive.
- Incremental retarget +16.1µs/node (56 nodes/step +7.5%), hybrid plus2 single node
  verified. Torch-FL FD weights/KV/tables are persistent, no dynamic free/reload kernel, so no extra
  invalidate calls for now; if w8 per-weight compact kernels use temporary images, keep
  storage or call invalidate.

## 6.61 `_s600_fd_prefill` C++ skeleton (L16 correctness)

- New `FdPrefill(handle, ids16)` / binding `_s600_fd_prefill` / Python
  `ex.step_fd_prefill(ids16)`: a single 16-token chunk inside C++ (consecutive chunks:
  position increments by 16):
  * embedding (currently ATen placeholder) → initial norm (`OwnAddRmsnormOut`
    rows=16, zero residual) → per layer: TAE M=16 QKV → per token `QkNormRopeExt`
    rows=16/8 + `FdKvWrite` (currently host memcpy fallback) + `TaeAttnF16`
    (causal L=pos+t+1, 16-head expanded stride) → TAE O proj → `OwnAddRmsnormOut`
    rows=16 → TAE gate/up M=16 → `SiluMulOwn` → TAE down M=16 →
    `OwnAddRmsnormOut` rows=16 (next layer input norm / final norm) →
    last-token lm_head (M=1) → host argmax.
- Measurements (HEAD 18eb971, 4 cores async=0, max_seq=64): L16 prompt output
  **token 13 = eager/py expected 13**; first call 1538.7ms (incl. kernel compilation, and
  per-token qknorm/kv/attn loops are slow).
- Still a skeleton: per-token qknorm/kv/attn loops (later switch to qknorm_big + whole-block
  attention/mask + device KV/cast); attention uses 16-head expansion + f16
  decode path; embedding/argmax placeholders; no mask (per-token causal
  L=pos+t+1 implicit). Next optimize per audit breakdown (remove per-token loops, device
  mask/KV/argmax, large-M attention).

## 6.62 FD prefill chunk-level rewrite (L16 token 13 correct)

- `FdPrefill` changed from per-token loops to chunk level:
  * embedding: isa `s600_own_embedding_lookup` for 16 rows at once (ATen fallback);
  * qknorm: per layer, device-copy 16 per-pos tables into static chunk tables
    (qtab 32768 f16 / ktab 16384 f16), then **QkNormBigOut rows=256/128**
    once each per layer (56 times/layer group → was 896 per-token);
  * KV write: `KvWriteChunk` once/layer (head-major; host memcpy fallback);
  * attention: chunk-level f32 QK `at::matmul` (B=16, M=16, K=128, N=kv_len)
    + device mask (0/-1e30) + `at::softmax` + f32 PV, `pv.to(f16)` back to
    token-major; fixed K needing transpose(2,3), V directly `[1,16,kv,D]` layout;
  * O/gateup/down all M=16 TAE batch; add_rmsnorm rows=16 (still host
    pack/unpack); lm_head last-token M=1; argmax host.
- Measurements (HEAD c2a86d4, 4 cores async=0, max_seq=64, under lock):
  * L16 token **13 = expected 13** (second call same result);
  * first call 990.3ms (incl. kernel compilation), **steady state 222.3ms** (was per-token
    1538.7ms first call; Python prefill L16 289ms).
- Still to optimize: qknorm chunk tables 32 `copy_`/layer (later isa contiguous tables/device
  build), attention `to(f32)`/transpose/contiguous and mask device
  ops (later `s600_tae_bmm_f32_gqa` + own mask), KV head-major host
  memcpy, add_rmsnorm rows=16 zero-copy, argmax host; target ≤100ms.

## 6.63 FD prefill chunk table one-shot build + per-kind stats

- Per chunk, before the layer loop, `at::cat` all 28 layers' 16-token q/k tables into contiguous
  chunk tables once (56 cats, replacing 896 copy_ inside layers); inside layers directly
  `QkNormBigOut(..., chunk_q[lay]/chunk_k[lay], 256/128)`.
- New `FLAGOS_S600_FD_STATS` prefill breakdown:
  `ex.fd_prefill_stats() -> (chunks,total_ns,qkbuild_ns,qknorm_ns,kv_ns,
  attn_ns,norm_ns,tae_ns)`.
- Measurements (c2a86d4, 4 cores async=0, max_seq=64, two L16 runs incl. first-call compilation):
  token 13 ✓✓; first call 986.9ms, **second 217.9ms** (was 222.3);
  cumulative stats (2 chunks): total 1204.6ms, qkbuild 5.88ms, qknorm 28.8ms,
  kv 10.9ms, attn 172.0ms, norm 73.5ms, tae 713.7ms (incl. first-call compilation,
  remaining ~200ms is embedding/argmax/other).
- Next: add_rmsnorm rows=16 zero-copy, attention `_gqa_tm`/mask+softmax
  device, KV token-major isa2, then push steady state ≤100ms (separating first-call compilation).

## 6.64 FD prefill cold/hot stats + token-major KV write attempt (afe9b99)

- Cold/hot separation (second L16, warm, total 219.55ms):
  `qkbuild 2.79 / qknorm 15.42 / kv 4.99 / attn 82.05 / norm 33.78 /
  tae 74.79 ms`; remaining ~4.8ms is embedding/argmax/other. Token 13 ✓.
  Optimization priority: attn 82 > tae 74.8 > norm 33.8 > qknorm 15.4 > kv 5.0.
- `s600_own_kv_write_f16_tm` initial integration (opt-in `FLAGOS_S600_OWN_KV=1`):
  tokens become 50130/68908 (wrong); current KV is 16-head expanded layout, calling
  `tm(kv_k,kv_v,pf_kn,pf_v,layer,pos,T,S,max_seq,nkv=8,D=128)` does not match semantics
  (may need nkv=16/expanded k, or the API writes only 8-head compact layout); off by default,
  keep KvWriteChunk fallback (token 13 ✓). Confirm tm's arguments/layout for GQA expansion with isa2 before
  switching default.

## 6.65 isa2 token-major KV write layout confirmation (8-head compact)

- `s600_own_kv_write_f16_tm(kv_k,kv_v,k,v,layer,pos,t,S,nkv,D)`: no
  n_rep/H; cache is `[L,S,nkv,D]` token-major compact (`[28,max_seq,8,128]`),
  layer stride=S*nkv*D elements, token stride=nkv*D; k/v are `[t,nkv,D]` contiguous
  token-major (raw qknorm/v_proj). Qwen3 call:
  `(kv_k,kv_v,k_tok,v_tok,lay,past,T,max_seq,8,128)`.
- 16-head expanded token-major not supported; old `s600_own_kv_write_f16` is head-major
  `[L,H,S,D]`. Switching FD to token-major needs Python build_full_device to allocate
  `[28,max_seq,8,128]`, FdKvWrite to use `_tm`, TaeAttnF16/decode bmm and
  prefill GQA adapted to token-major 8-head (tae `_qk_tm/_pv_tm` pending);
  FD currently still uses 16-head head-major + `KvWriteChunk` fallback (token 13 ✓).

## 6.66 runtime copy fast path (WIP 00:14)

- `s600_copy*`/`s600_gather_rows*`/`s600_copy_segs_async` default to CPU fast
  path + contiguous segment merging + quiescent inlining (`S600_COPY_CPU_FAST=0` falls back);
  ordering semantics unchanged. On-board token-major KV write decode 8-head 73.9→12.2µs/layer,
  prefill head-major 402.6→50.3µs/layer.
- FD's KV is a persistent device layout and can benefit; on anomalies set env=0 to compare. cacheable
  src host writes need CLEAN (current FD slots are mostly device-written / initialized by copy, no extra
  CLEAN needed).

## 6.67 isa2 KV interface confirmation

- `s600_own_kv_write_f16_tm` is synchronous: internally `s600_copy_segs_async` (2 segments) +
  `s600_stream_sync`, returns 0/-1; async version `_tm_async(st,...)` is synchronized by the caller.
- prefill T=16 passes `pf_kn`/`pf_v` directly (f16 `[16,8,128]` token-major compact),
  call `tm(kv_k,kv_v,pf_kn,pf_v,lay,past,16,max_seq,8,128)`; q's `pf_q`
  stays `[16,16,128]` token-major.
- cache allocated as `[28,max_seq,8,128]` (layer stride=max_seq*8*128 elements);
  16-head head-major fallback retained for now until tae `_qk_tm/_pv_tm`/`_gqa_tm` land, then switch.

## 6.68 partial graph feasibility review (3cb4dd5)

- HEAD 3cb4dd5 already includes runtime copy_segs speedups (8-head KV decode 3.88µs/layer,
  prefill t16 42.04µs/layer, equal to/faster than host memcpy); FD switching to 8-head still awaits
  tae `_qk_tm/_pv_tm`/`_gqa_tm`.
- partial graph (own nodes only + qknorm set_node_arg) review: in FD decode, own
  nodes interleave with TAE calls **layer by layer** (qknorm → TAE kv/attn/o → add_rmsnorm →
  TAE gate/up → silu → TAE down → add_rmsnorm), and high-level TAE cannot enter the graph yet;
  single-node graph launch+sync (~11–14µs/node + retarget +16µs) offers limited or even negative gain vs
  current direct ext_ex calls; to benefit from graphs, TAE/attention must also become nodes (or
  hybrid super-tasks), then the whole layer/step enters the graph. Current priorities: 8-head KV (awaiting tae `_tm`),
  rows16 separate-pointer add_rmsnorm (awaiting isa), argmax (awaiting argmax2),
  w8 hybrid (awaiting tae).

## 6.69 tae token-major bmm/GQA interfaces (8-head KV switch ready)

- decode: `s600_tae_bmm_f16_qk_tm(ctx,L,q_f16,k_tm,8,scale,scores_f32)` /
  `_pv_tm(ctx,L,probs_f32,v_tm,8,out_f16)`; k/v `[L,8,128]`, q `[16,128]`,
  scores `[16,L]` f32, out `[16,128]` f16; on-board L=16/128/256/300 vs
  head-major maxdiff=0.
- prefill: `s600_tae_bmm_qk_gqa_tm_pad(ctx,M,L,Lpad,q_dev_tm,k_dev_tm,
  q_f16,kv_f16,scale,scores_f32,scores_token_major)` and
  `_pv_gqa_tm_pad(... probs ..., v_dev_tm, ..., out_f32,out_f16,
  out_token_major)`; Lpad=next_pow2(kv_len); recommend the Lpad version (non-Lpad L>64
  reference error 1.5–2.6e-3); multi-core `_multi/_multi_pad` available.
- Limits: q/k/v device pointers are currently read by host quantizer (host does cast+transpose
  then quantization+3-term combine); probs/scores still host buffers; not host-zero-copy;
  full device (own quantize + device scores/softmax) is next stage.
- w8 N=4096/6144 M=1/16 registered+scaled maxdiff=0 (img 114–172KB).
- FD 8-head plan: Python allocates `[28,max_seq,8,128]` → FdKvWrite `_tm`
  → decode attn uses qk_tm/pv_tm + sofmt/softmax (note scores/probs host buffers
  ) → prefill attn uses `_gqa_tm_pad` + Lpad mask/softmax; keep
  16-head head-major fallback env.

## 6.70 FD prefill norm sep + 8-head token-major KV/attention (2026-12-26, uncommitted)

Code (host working tree, synced to board `~/Torch-FL` and `cmake --build build -j8 &&
cmake --install build`; uncommitted):
- `csrc/aten/backends/bpu/s600_full_device.{h,cc}`:
  * **prefill norm sep**: `FdCreate` creates `s600_own_add_rmsnorm_sep_create(ctx,16)`
    and `w_rep16[2L+1]` (per-layer input_norm/post_norm + final, each [16,1024] f16
    repeated 16 times); `FdPrefill`'s three norm sites use `s600_own_add_rmsnorm_sep_run`
    (57 calls/chunk, zero-copy sep pointers); `FdDestroy` destroys the state.
    `FLAGOS_S600_OWN_ADDRMS=0` falls back to `OwnAddRmsnormOut` (packing).
  * **8-head compact token-major KV**: FD KV `[28,max_seq,8,128]`
    (`FLAGOS_S600_KV_LAYOUT=16` falls back to old 16-head head-major). Python
    `build_full_device` allocates `fd_kv_k/fd_kv_v` separately for FD, leaving the Python plan
    executor's 16-head KV untouched. `FdKvWrite` defaults to `s600_own_kv_write_f16_tm`
    (decode t=1 / prefill t=16, k/v directly token-major `pf_kn/pf_v`);
    `FLAGOS_S600_OWN_KV=0` falls back to host memcpy.
  * **decode attention**: `s600_tae_bmm_f16_qk_tm(L,qn,k_tm,8,scale,
    scores[16,L])` → `at::_softmax_out` → `s600_tae_bmm_f16_pv_tm(...,v_tm,
    8,p->attn)`; L=pos+1, scores/probs are `[16*max_seq]` static f32.
  * **prefill attention**: `qk_gqa_tm_pad(M=16,L=kv_len,Lpad=kv_len,
    q=pf_qn,k_tm=kv_k[lay],q_f16=1,kv_f16=1,scale,scores,scores_tm=0)` →
    causal mask `[1,T,kv_len]` added to packed scores `[16,T,kv_len]` +
    `at::_softmax_out` (grouped by head, each group ≤32768 elements: avoids f32
    binary bucket 65536 overflow at L256) → `pv_gqa_tm_pad(probs_tm=0,v_tm,out_f16=
    pf_attn,out_tm=1)` writes token-major `[T,2048]` directly.
  * **own softmax**: `FdOwnSoftmaxLpad/Run` wired to
    `s600_own_softmax_lpad/_run`; `FLAGOS_S600_OWN_SOFTMAX=1` enables per-head
    masked softmax (T=16, Lpad=next_pow2(max(256,kv_len)), scores zero-initialized),
    off by default (per-head ~193µs/call, 16 heads×28 layers = 86.6ms, slower than packed
    `at::softmax` ~16ms; replace after isa2 head-batched interfaces).
  * `FLAGOS_S600_FD_SPLIT=1` prints per-chunk qk/sm/pv breakdown to stderr.
- `torch_fl/accelerator/bpu/s600_exec.py`: only `build_full_device` adds fd KV.

On-board tests (`libs600ops.so` before 02:17 was 7,842,000B/`ea86576`; during my process):
- prefill L16 warm: token **13 ✓**; wall **173.4ms** (sep norm only 203.8,
  baseline 219.55); breakdown `total 173.27 / qkbuild 2.87 / qknorm 14.32 /
  kv 1.30 / attn 54.81 / norm 20.97 / tae 73.84 ms`.
  attn split: `qk 19.44 / mask+softmax 16.27 / pv 19.04` (baseline 82.05).
  norm 33.84→20.93 (sep, 57 calls≈367µs/call incl. sync/lock overhead).
- multi-length tokens (CPU fp32 reference): L16 13 ✓ / L32 3283 ✓ / L64 19846 ✓ /
  L128 13876 ✓ / L256 34208 ✓; wall L16 171 / L32 340 / L64 725 /
  L128 1719 / L256 4635 ms.
- decode 24 steps (starting tok 576): FD and Python plan executor sequences identical,
  last token **389 ✓**; FD **100.6ms/step** vs py 110.4ms.
- prefill L16 → 24-step FD decode: first token 13, sequence normal, dec ~108.7ms/step.
- TODO: after board `libs600ops.so` changes at 02:17 to 7,912,592B (`495f710`/`c72b308`),
  the FD process hangs >5min in `s600_own_add_rmsnorm_sep_run → hb_bpu_task_wait`
  (confirmed by gdb stack); must distinguish new lib regression vs earlier hang wedging the BPU queue;
  also `/tmp/bpu.lock` after 02:43 is suspected stale, multiple agents stuck on the lock.
  After recovery, retest kv8+sep on the new lib and the `FLAGOS_S600_KV_LAYOUT=16` fallback.
- Next: superlayer single task/layer (4 TAE mm + qknorm/attn/silu/norm segments);
  current prefill biggest items tae 73.84ms, attn 54.81ms (qk 19.4/sm 16.3/pv 19.0),
  norm 21.0, qknorm 14.3.

### 6.70.1 rows=16 add_rmsnorm hang after 02:34 (A/B conclusion: board state, not lib/FD)

- Symptom: from 02:34 FD prefill hangs in `OwnAddRmsnormOut`/`sep_run`; gdb stack
  `s600_run_ext(_ex) → hb_bpu_task_wait(timeout=-1)`.
- A/B: `S600OPS_LIB` pointed respectively to old snapshot `~/tae10-v/libs600ops.so` (7,842,000B,
  01:39) and new `~/s600-ops/libs600ops.so` (7,912,592B); FD L16 timed out with both (including
  `FLAGOS_S600_OWN_ADDRMS=0` fallback).
- Minimal standalone test (without Torch-FL, static-linking `libs600ops.a`, built separately for old/new libs):
  `rmsnorm_kernel rows=1/2/4/8 OK`, **rows=16 hangs** (timeout rc=124) —
  even the COPY path `s600_run` hangs, earlier than sep/`s600_run_ext`.
- In the same period `test_own_argmax` and `test_softmax_batch_probe` all hit timeout; while
  FD decode (rows=1 `OwnAddRmsnormRaw`) works on the old lib: kv8 101.5ms /
  old16 99.7ms, both `tok_match True`.
- Conclusion: board VPU/driver state got wedged by some killed BPU task between 02:20–02:34
  (rows=16 kernel family), needs reboot; not a `495f710`/`c72b308` new lib or FD
  code issue. After recovery rerun: kv8 L16 + `KV_LAYOUT=16` fallback + L16..L256 + dec24.

### 6.70.2 Retest after reboot (2026-12-26 03:36 up, `s600-ops` `4e304f5`, lib 7,919,624B)

After board reboot, rows=16 add_rmsnorm recovered (lead board test sep 323.16µs/call), full FD retest:
- **kv8 L16 (default sep+8-head)**: token **13 ✓**; warm **171.4ms** (run0
  976.7ms incl. compilation). Breakdown: `total 171.26 / qkbuild 2.88 / qknorm 15.33 /
  kv 1.31 / attn 49.85 / norm 21.24 / tae 75.49 ms`.
  (vs baseline 219.55ms: **-48.2ms**; attn 82.05→49.85, kv 5.0→1.31,
  norm 33.8→21.2.)
- **`FLAGOS_S600_KV_LAYOUT=16` fallback**: L16 token **13 ✓**, warm 210.6ms;
  breakdown `kv 5.2 / attn 84.18 / norm 21.95 / tae 75.92`; L16/L32/L64/L128
  tokens all correct (13/3283/19846/13876; old16 L256 exceeded 240s, slow old path);
  decode 24 steps `tok_match True` (FD 99.7ms/step).
- **kv8 multi-length (CPU fp32 reference)**: L16 13 ✓ / L32 3283 ✓ / L64 19846 ✓ /
  L128 13876 ✓ / L256 34208 ✓; wall L16 167.6 / L32 327.4 / L64 685.2 /
  L128 1563.3 / L256 4013.8 ms.
- **decode 24 steps**: FD vs Python plan executor sequences identical, last token **389 ✓**;
  FD **100.97ms/step** vs py 111.71ms (kv8).
- **prefill L16 → 24-step FD decode**: first token 13, dec 107.38ms/step, sequence normal.
- Next (per lead): wire superlayer single task/layer (super-task 28 layers ≈13.2ms already
  board-tested) into FD; replace packed `at::softmax` once head-batched own softmax lands
  (satisfies host-zero-copy audit); current prefill biggest items tae 75.49, attn 49.85
  (qk ~19 / sm ~16 / pv ~19), norm 21.24, qknorm 15.33.

## 6.71 FD device argmax (`s600-ops` `877822a` merged; 2026-12-26 04:00)

- Code: `s600_full_device.{h,cc}` adds `argmax_state` (`FdCreate` calls
  `s600_own_argmax_create(ctx, vocab)`, `FLAGOS_S600_OWN_ARGMAX=0` falls back to
  host argmax; `FdDestroy` calls `s600_own_argmax_destroy`); `FdOwnArgmax`
  (`dlopen` `s600_own_argmax_f16(st, logits_dev, vocab, NULL, &tok32, &us)`,
  host reads only 4B token). Decode's `p->logits` and prefill's `p->pf_logits`
  are both **f16** (TAE `TaeMmBatchInto` outputs f16), so **no f32→f16 cast is needed**;
  the previous `logits.to(kFloat)` + `.argmax()` (f32 607KB D2H + host scan) is replaced.
  `FdPrefillStats`'s `pf_argmax_ns` accumulates into the `argmax=%.2f` print when `FD_PF_SPLIT=1`;
  decode `fd_stats()[4]` is cumulative argmax ns.
- On-board tests (`877822a`, lib 8,137,264B; A/B default `FLAGOS_S600_OWN_ARGMAX` vs 0):
  * decode 24 steps: own argmax **tok 389 ✓**, `ms 100.31`, `argmax/step
    1.147ms` (`stats total/step 99.81ms`, argmax total 36.7ms/32 steps);
    host argmax fallback: tok 389 ✓, `ms 98.43`, argmax/step 0.993ms.
    → device argmax is **the same order as the previous host argmax (~1.0–1.1ms/step)**; the gain is not
    latency but **eliminating 607KB D2H + host scan (host-zero-copy audit)**.
  * prefill: L16 13 ✓ / L32 3283 ✓ / L64 19846 ✓ / L128 13876 ✓ /
    L256 34208 ✓ (both own and host fallback correct); own argmax ~1.1ms per chunk
    (host fallback also ~1.1ms, since f32 cast + argmax VPU + D2H is also ~1ms);
    L16 wall 166.6ms (own) vs 165.9ms (host).
    L16..L256 wall (own): 166.6 / 333.0 / 707.0 / 1614.9 / 3992.7 ms.
  * Also fixed `lpad` in `FD_PF_SPLIT` (previously printed p->pf_lpad=512, the budgeted capacity;
    actual packed-path lpads are unused).
- Note: lm_head output is already f16, no `s600_own_cast_f32_f16` needed (that cast is for
  other f32→f16 paths); decode time is still dominated by 28-layer TAE mm (superlayer single-task
  target).

## 6.72 prefill/decode breakdown, TAE M=16 diagnosis, head-batched softmax A/B (2026-12-26 04:50)

Environment: board `s600-ops` `c40478a`, lib 8,689,040B; `~/Torch-FL` code matches host;
`sdk_loader.py` synced to host version (v0.2.0 release URL / sha256 `73737915…`).
Uncommitted.

### 6.72.1 New switches and breakdown
- prefill `FLAGOS_S600_FD_SPLIT=1`'s `FD_PF_SPLIT` line adds `silu=` and the
  actual `lpad` for this run (fixes the earlier mistake of printing `pf_lpad` capacity 256/512).
- decode `FLAGOS_S600_FD_SPLIT=1` prints per step:
  `FD_DEC_SPLIT mm= qk= sm= pv= rms= qkn= silu= lm= kv= embed= argmax= total=`.
- prefill default softmax remains **packed** (mask add + `at::softmax`);
  `FLAGOS_S600_OWN_SOFTMAX_HEADS=1` enables head-batched own softmax
  (Lpad≤1024; Lpad=2048 auto-falls back to packed).

### 6.72.2 Why TAE breakdown is 75.5ms (mm 59.8 + silu 15.4)
- The earlier `PF_WARM_STATS tae=75.49` included `SiluMulOwn` (inside the gate/up timing block):
  timed separately, **silu 13.5–15.4ms/chunk** (≈0.5ms/layer), `tae(mm)` = **59.8–61.0ms**.
- M=16 microbenchmark (`~/torchfl_work/test_tae_m16_bench.py`, random f16 weights):
  * FD's **4 batches/layer** (QKV 3 jobs, O 1, gate/up 2, down 1):
    QKV 0.615 + gateup 0.520 + o 0.352 + down 0.357 = **1.825ms/layer**
    (×28=51.1ms; ncores=1/2/4 all 1.83ms, these 7 jobs do not speed up on 4 cores).
  * merging 7 jobs into **1 batch** (assuming no dependencies): 1.318ms/layer (×28=37.0ms).
  * **cannot merge across dependencies in FD**: QKV input=pre-attn norm; O input=attention
    (depends on QKV+attn); gate/up input=post-attn norm (depends on O+add_rmsnorm);
    down input=silu (depends on gate/up). Four serial dependency groups; merging would be wrong; cutting call count
    can only come from fewer jobs in the same dependency group (QKV/gateup already merged) or whole-layer super-tasks (superlayer
    layer2 0.502ms/layer)/cross-token-chunk pipelining.
  * `S600_TAE_MM_TERMS`: default 5(rowstack), M=16 actually runs **2 terms**
    (Ahi@Bhi + Ahi@Blo, 0.616ms QKV); `TERMS=1` single int8 term 1.351ms/layer
    (×28=38.2ms), but **decode 24-step tokens wrong (8996≠389)**, cannot be used globally
    (only prefill could temporarily `set_terms(1)` to save ~13ms; not enabled, left opt-in);
    `TERMS=3` same as default (1.849ms/layer).
  * `S600_TAE_THREADS=18` is slower (2.32ms/layer vs default 8 threads 1.83ms).
  * BPROF (`S600_TAE_BATCH_PROF=1` typical): 3-job call ~560–670µs
    (launch 540, upload 45–52, combine 75–93, streams 1.4, setup 1.8);
    1 job ~430µs (launch 310, upload 76–87, combine 36); 2 jobs ~565µs.
    → fixed per-call overhead (launch ~0.1ms + host upload/combine ~0.1ms)
    112 calls/layer-set ≈ 15ms; no repeated weight copies (ext weights resident).
  * Note: the 1.076ms/layer cited by lead is tae docs' M=1 rowstack 4-core number (7 launches),
    not M=16; tae's own 4 calls for M=16 are 1.825ms/layer, consistent with FD's 59.8ms
    (28×1.825+lm_head≈54ms, plus a little jitter/first call).
- Remaining savings: prefill `SiluMulOwn` uses copy path + `.copy_()` (0.5ms/layer),
  decode's `OwnSiluRaw` (ext) only 0.18ms/layer; if prefill also switches to padded
  `OwnSiluRaw` ([16,4096]), expected ~10ms saved (not changed this round, to avoid risk at wrap-up).

### 6.72.3 head-batched softmax A/B (default stays packed)
- Integration: `s600_own_softmax_heads_run(ctx,scores,probs,param,T=16,H=16,kv_len,past)`,
  layout `[H,T,Lpad]`, Lpad=next_pow2(max(256,kv_len)), consistent with TAE `_qk_gqa_tm_pad`
  (`scores_tm=0`) / `_pv_gqa_tm_pad` (`probs_tm=0`); supports Lpad≤1024,
  2048 falls back to packed.
- Token verification: L16 13✓ / L32 3283✓ / L64 19846✓ / L128 13876✓ / L256 34208✓,
  L320 continues [.., 9856, 18739, 279, 10948], DEC24 tok 389✓ — fully consistent with packed.
- Timings (same-machine A/B, `fd_step3.log`, `/tmp/sm_heads.log`):
  * L16: heads `attn=57.5ms` (qk 17.15 / **sm 28.9** / pv 14.5) vs
    packed `attn=48.2ms` (qk ~16 / mask+sm ~16.7 / pv ~16.8) → L16 heads ~9ms slower.
  * L256: heads `attn=1889.5ms` vs packed `2185.9ms` → **heads 296ms faster**.
  * Direct ctypes `s600_own_softmax_heads_f32` board tests for kv=16/128/256 all
    **1.04–1.11ms/layer** (×28≈29–31ms/chunk), consistent with FD's measured sm 28.9ms;
    isa's `test_attention_tm.c` `us_sm=541µs` is the kernel body,
    `us_sm_total=1340µs` includes manual cache INVALIDATE+CLEAN 2×262KB; also
    `heads_run` rebuilds param via `own_sm_fill_rows` every layer; filling once per chunk could save more.
- Conclusion: default reverts to **packed** (L16 faster); `FLAGOS_S600_OWN_SOFTMAX_HEADS=1`
  optional (gain on long prompts); if param is prefilled once/removes copy-path flush later,
  Lpad=256 could reach ~0.55ms/layer (vs packed 0.58ms/layer, more from host-zero-copy gains).

### 6.72.4 decode ~100ms/step breakdown (default packed+sep+own argmax)
`FD_DEC_SPLIT` (3 steady-state step range):
`mm 35.0–35.6 / qk 11.7–12.0 / sm 2.6–6.1 / pv 10.7–12.8 / rms 17.3–18.3 /
qkn 12.5–13.3 / silu 5.0–5.2 / lm 3.1 / kv 0.22 / embed 0.22–0.33 /
argmax 1.1`, measured DEC24 **99.42ms/step, tok 389✓**.
- attention total **~26–31ms**: for L≤64 `qk_tm`/`pv_tm` single launch ~0.43ms×28;
  decode host quantization upload is a known tae item (`test_attention_tm` L2048 qk 11.4/pv 11.3
  same host quantization issue).
- norm total **~30–31ms**: rms 17.3–18.3 (2×28 `OwnAddRmsnormRaw rows=1`
  ≈0.32ms/call) + qkn 12.5–13.3 (2×28 `QkNormRopeExt` ≈0.23ms/call).
- mm 35 (28 layers×4 calls, 1-job~3-job batches) + lm 3.1; silu 5.
- Next high-gain items: superlayer whole-layer task can absorb mm+silu+rms/qkn+attention
  at once; or switch decode rms to `s600_own_add_rmsnorm_sep_create(ctx,1)` (test whether rows=1 sep
  is faster than raw 0.32ms).

### 6.72.5 Final default config retest (04:49, lib 8,689,040B / `c40478a`)
- Defaults: sep inc norm, kv8 token-major KV/attention, packed softmax,
  own argmax, M=16 2-term TAE, packed silu.
- L16–L256 tokens all correct (13/3283/19846/13876/34208, CPU fp32 reference);
  wall L16 165.1 / L32 324.3 / L64 682.0 / L128 1545.9 / L256 3953.8 /
  L320 5605.5 ms.
- L16 warm breakdown (`FD_PF_SPLIT`, single-chunk steady state): qk 15.87 / sm 16.73 /
  pv 16.81 / silu 13.55 / argmax 1.11 ms; PF_WARM_STATS total 168.56 =
  tae 61.02 + attn 49.46 + norm 22.1 + qknorm 13.06 + qkbuild 2.9 +
  kv 1.31 + silu ~13.5 + argmax ~1.1.
- DEC24: tok **389 ✓**, **99.42ms/step**; prefill L16→24-step FD decode normal.
- Fallback switches: `FLAGOS_S600_OWN_ADDRMS=0` (prefill norm),
  `FLAGOS_S600_KV_LAYOUT=16` (old 16-head KV/attn), `FLAGOS_S600_OWN_KV=0`,
  `FLAGOS_S600_OWN_ARGMAX=0` (host argmax),
  `FLAGOS_S600_OWN_SOFTMAX_HEADS=1` (optional heads softmax),
  `FLAGOS_S600_FD_SPLIT=1` (breakdown printing), `FLAGOS_S600_FD_STATS=1` (cumulative stats).

### 6.72.6 Default policy finalized (`s600-ops` `5ef25ec`, lib 8,689,808B)
- **prefill default stays packed softmax** (mask add + `at::softmax`);
  `FLAGOS_S600_OWN_SOFTMAX_HEADS=1` is the optional heads path (T=16, Lpad≤1024).
  Reason: `s600_own_softmax_heads_run/_f32` internally rebuilds param via
  `own_sm_fill_rows` **in every task/every call** and uses the `s600_run` copy path (+cache flush),
  so the public API cannot "prefill param once per chunk and reuse"; measured L16 heads 57.5ms >
  packed 48.2ms (~9ms slower), L256 heads 1889.5ms < packed 2185.9ms (296ms faster).
  Hence default packed (faster and stable for short prompts), long prompts can opt into heads;
  evaluate default switch after isa exposes a param-reuse interface.
- **decode keeps packed `at::softmax`**: `5ef25ec`'s T=1 `heads_lpad` supports
  kv≤1024 in 1 task 160–219µs, but FD decode's `s600_tae_bmm_f16_qk_tm` outputs
  scores as packed `[16,L]` (no Lpad row-stride parameter); feeding T=1 heads needs
  `[16,1,Lpad]` row stride and extra rearrangement, so not switched this round (packed is already 2.6–6.1ms/step,
  same order as 28×~0.18ms). If `qk_tm` adds Lpad output or superlayer
  takes over attention later, switch to T=1 heads then.
- `FLAGOS_S600_FD_SPLIT`'s prefill `lpad` now prints the real value for this run (packed path is
  `kv_len`, heads path `next_pow2(max(256,kv_len))`); `PF_WARM_STATS`'s
  `tae` field excludes silu (`silu` printed separately).
- Host `torch_fl/accelerator/bpu/sdk_loader.py` synced to v0.2.0
  (final URL/SHA `f7b1e3b3…`, 342 symbols; see 6.73) and matches board `~/Torch-FL`.

### 6.72.7 5ef25ec final default retest (04:57, lib 8,689,808B)
Default config (packed softmax + sep norm + kv8 + own argmax + M=16 2-term + packed silu)
rerun on `s600-ops` `5ef25ec` (`fd_final2.log`):
- L16–L256 tokens all correct (13/3283/19846/13876/34208), L320 continues
  [9856, 18739, 279, 10948]; wall L16 **169.2** / L32 329.8 / L64 689.8 /
  L128 1575.4 / L256 **4025.7** / L320 5564.9 ms.
- L16 breakdown (steady-state chunk): `qk 16.11 / sm 16.46 / pv 16.94 / silu 13.55 /
  argmax 1.10 ms`; `PF_WARM_STATS total 168.52 = tae(mm) 60.47 + attn 49.56 +
  norm 21.64 + qknorm 13.95 + qkbuild 2.89 + kv 1.30 + silu 13.55 + argmax 1.10`.
- DEC24: **tok 389 ✓, 98.82ms/step**; breakdown `mm 35.0–35.1 / qk 11.7–12.1 /
  sm 3.0–5.2 / pv 12.5–13.6 / rms 16.9–17.8 / qkn 12.6–13.5 / silu 4.9–5.2 /
  lm 3.1 / kv 0.21 / embed 0.22 / argmax 1.1`.
- heads opt-in (`FLAGOS_S600_OWN_SOFTMAX_HEADS=1`) L16 still 13 ✓ (173.9ms).
- Consistent with 04:49 `c40478a` results (±2% jitter); default config stable.

### 6.73 Final Phase 2 release status (s600-ops d0f9215 / fb9e826)

- **SDK v0.2.0 (final, rebuilt on d0f9215)**: 342 ABI symbols (284 T + 58 D;
  `gen_symmap.py` vs `nm -D` bidirectional MATCH for both normal and
  obfuscated builds), 15 public headers.  Tarballs:
  normal `s600ops-sdk-0.2.0-aarch64.tar.gz` 1,116,180 B, sha256
  `f7b1e3b3d2509080648b7fb945688f410cb2ee0f67e38969166891cbcd2c384f`;
  obfuscated `...-obf.tar.gz` 8,099,742 B, sha256
  `979f7df42005a5f4dc66592829016f51fbeb18629aa364e0e7ddeacd38bdc7c4`.
  GitHub release `v0.2.0` assets were replaced with this build;
  `sdk_loader.py` pins the normal SHA above.  Board smoke (342/342 dlsym,
  open/close) and tests `test_own_softmax_heads`, `test_own_quant`,
  `test_own_quant_mr`, `test_own_argmax`, `test_tae_bmm_tm`,
  `test_tae_w8_proj_quant` all PASS on both normal and obf builds.
- **Final FD defaults** (04:57 / 05:20 runs on `5ef25ec`/`e0bd5ad`, same
  code path as final): L16-L320 tokens all correct, wall L16 167.4 ms /
  L32 326.4 / L64 683.8 / L128 1568.3 / L256 4016.8 / L320 5514.0 ms;
  DEC24 token 389 at 100.83 ms/step (98.82-100.8 ms jitter).
- **Final device-only audit** (`bench/full_device/audit_final/README.md`):
  decode host aten ops/calls/bytes = 0/0/0 B, H2D 8 B, D2H 0 B, D2D 8 B;
  FD internal embed/kv/argmax = 0.26/0.23/1.14 ms (now device kernels);
  prefill L16 host aten 7 ops / 90 calls / 5.51 MB (was 23.28 MB, -76%),
  D2D 2.75 MB (was 22.63 MB).  Remaining hidden host points: packed
  `at::_softmax.out` internally host-stages rows; TAE f16 mm/attention
  still host-quantises/uploads inputs (LD_PRELOAD: decode cpu->bpu
  14.91 MB, bpu->cpu 8.23 MB per step; prefill chunk 23.15/20.58 MB).
- **New device building blocks not yet wired into FD**:
  `s600_own_quant_f16_mr` (multi-row disjoint fixed-scale quant: M=16
  K=128 488 us cold (~170-180 warm), K=256 184 us, K=512 176 us,
  K=1024 179 us, K=2048 311 us; 15-16x faster than per-row; M%16==0);
  decode device-buffer QK/PV with Lpad (`s600_tae_bmm_f16_{qk,pv}_tm_dev`:
  L=16 QK 401 us / SM 176 us / PV 312 us, relL2 4.2e-5; L=2048 QK/PV
  ~11 ms each because of host quantisation/3-slot upload);
  T=1 head-batched softmax (`s600_own_softmax_heads_lpad`: kv<=512 1 task
  160 us, kv=1024 219 us); single-task super-task layers (layer 0.471 ms,
  layer2 0.502 ms => 14.1 ms/28 layers extrapolated, needs real weights,
  attention and scale integration).
- **Remaining gap to targets**: decode 98.8 ms vs 19 ms target; prefill
  L=256 4.02 s vs 58 ms TTFT target.  Required next steps: single-task
  hybrid layer in FD with real w8/quant scales, device-int8 or 1-term
  bmm for attention (high-precision bmm engine still needs an in-house
  single-term device kernel), and 4-core token-parallel prefill with
  3 super-tasks/layer.  Components and measurements for all of these are
  in place; the integration is the remaining work.

## 6.74 FD decode T=1 device attention chain + prefill padded silu (2026-12-26 09:25)

Environment: `s600-ops` `d407a38`, lib 10,213,008B; `~/Torch-FL` matches host; uncommitted.

### 6.74.1 decode device attention chain
- Implementation (`s600_full_device.cc` `FdDecode` kv8 branch):
  `s600_tae_bmm_f16_qk_tm_dev(ctx, dec_L, Lpad, qn_dev, k_tm, n_kv, scale,
  scores)` → `s600_own_softmax_heads_run(ctx, scores, probs, pf_sm_param,
  T=1, H=16, kv_len=dec_L, past=dec_L-1, NULL)` →
  `s600_tae_bmm_f16_pv_tm_dev(ctx, dec_L, Lpad, probs, v_tm, n_kv, dec_attn)`
  (f16 [16,128] used directly as O's A, with no host intermediate copy); `Lpad =
  s600_own_softmax_heads_lpad(1,16,dec_L)` (≤256→256, ≤512→512, ≤1024→1024,
  2048→2048); `dec_scores/probs` capacity is allocated as `16*next_pow2(max(256,max_seq))`;
  `pf_sm_param` 32768 f32=128KB ≥ heads_slice_bufsize 98304. `heads_run`
  fills param from the current `kv_len/past` on each call (library implementation), so no extra prefill per step.
- Fallback: `FLAGOS_S600_DEC_ATTN_DEV=0` returns to the old `_qk_tm` → `at::_softmax_out` →
  `_pv_tm` path (the old path remains, token 389 ✓).
- On-board measurements (`fd_task_attn.log`, `fd_ab_curve.log`):
  * tokens: L16–L256 prefill all correct (13/3283/19846/13876/34208), DEC24
    **tok 389 ✓** (both dev and fallback correct).
  * DEC24 A/B (same lib, same machine, 2 rounds): dev 102.26/101.65ms vs old 101.07/102.73ms
    → **total duration essentially unchanged (~102ms, noise ±1.5ms)**; breakdown (`FD_DEC_SPLIT`):
    dev `qk ~12.2–12.3 / sm 5.73–5.75 / pv 9.8–10.0` vs old
    `qk 11.9–12.1 / sm 3.0–5.7 / pv 11.9–14.0` → **pv saves ~2.5–4ms, sm adds
    ~0–1.5ms (T=1 heads includes copy-path/param overhead ~205µs/layer), qk unchanged**;
    the main benefit is removing `at::softmax` (host-zero-copy softmax) and paving the way
    for superlayer's device attention chain.
  * long-L curve (dev chain, `FD_DEC_SPLIT`): L=32 qk 12.5/sm 5.8/pv 10.3;
    L=64 qk 15.5/sm 5.7/pv 13.7; L=128 qk 22.9/sm 5.7/pv 20.4;
    L=256 qk ~41/sm 5.8/pv ~39; L=257 (Lpad jumps to 512) qk 50.7/sm 7.0/pv 48.2 ms.
    Lpad=heads_lpad stays at 256 for L≤256 with no extra slowdown; from L=257 Lpad=512 grows naturally.

### 6.74.2 prefill padded `OwnSiluRaw`
- Implementation: `FdCreate` allocates `pf_gate_pad/up_pad/mlp_pad` (size
  `SiluPadElems(16*inter)`; for inter=3072, 16*3072=49152 is already the largest silu bucket
  → pad=49152=n16); `pf_gate/up/mlp` are views of their first n16 elements for TAE;
  prefill now calls `OwnSiluRaw(pf_gate_pad, pf_up_pad, pf_mlp_pad, 16*inter)`
  (ext zero-copy, one task). Fallback `FLAGOS_S600_PF_SILU_RAW=0` returns to `SiluMulOwn`
  + `.copy_()`.
- On-board measurements: `silu` breakdown **13.55 → 5.13ms/chunk** (first chunk 5.64); L16 warm
  `total 168.52→155.94ms`, `tae(mm) 60.47→58.71`, silu 13.55→5.13;
  L16–L256 prefill wall: **157.5 / 307.5 / 648.6 / 1501.4 / 3861.0 ms**
  (previously 169.2 / 329.8 / 689.8 / 1575.4 / 4025.7 → L16 −11.7ms, L256 −164.7ms);
  tokens all correct (13/3283/19846/13876/34208); with fallback `PF_SILU_RAW=0`,
  silu=13.35ms/chunk and tokens are correct.
- Note: `OwnSiluRaw` supports only n≤49152; this model's 16*3072=49152 is exactly the limit;
  other inter values still work because pad16>n16 (extra tail computation), but if n16>49152 it
  automatically falls back to `SiluMulOwn`.

## 6.75 prefill qknorm row-count check (2026-12-26 10:25, no code change)

Conclusion: **FD prefill's `QkNormBigOut(...,256)` / `(...,128)` does not waste rows**;
rows is the number of **128-element head-vector rows**, not tokens; the current value is already
the minimum legal value for T=16, so rows=16 cannot be used to speed it up.

- Kernel contract (`s600-ops/include/s600own_qknorm_big.h`):
  * `rows` takes `{32,64,128,256}`, each buffer `rows*256` bytes, each row 128 f16;
  * the table shares the same cos/sin per 4-row block ("4 heads of one token sharing the
    same rotary position");
  * header wording: "For prefill 16 tokens: q (16 heads x 16 tokens = 256 rows)
    is ONE task (rows=256), k (128 rows) is one rows=128 task."
  * C++ `QkNormBigOut` asserts `x.numel()==rows*128`.
- FD facts: `FdPrefill` fixes `T=16` (`TORCH_CHECK(ids16.numel()==16)`),
  `pf_q` = `[16, 16*128]` = 32768 = **256 rows**×128; `pf_k` = `[16, 8*128]`
  = 16384 = **128 rows**×128; `chunk_q` (qtab for 16 tokens × 16 heads) and
  `chunk_k` likewise, with token-major row order (16/8 consecutive heads per token), consistent with
  the 4-row block cos/sin semantics. rows can only be, and actually is, 256/128.
- Microbenchmarks (`~/torchfl_work/qkn_rows.log`, `_s600_qknorm_big_own_out`):
  * Q rows=256: **241.8µs/call** (×28 = 7.44ms)
  * K rows=128: **212.3µs/call** (×28 = 5.86ms)
  * total **13.36ms/chunk** ≈ FD measured qknorm 12.9–13.9ms/chunk → no extra overhead.
  * fixed overhead per call ~180µs (256 rows vs 128 rows differ by only 30µs); even with
    rows=16 support, 16 rows cannot cover 16 heads' 256 rows; splitting into multiple rows=32/64 calls
    would be slower instead.
  * `rows=16/8` exists only in decode's `s600_own_qknorm_compact`
    (q rows=16 / k rows=8, single token) and does not apply to 16-token prefill.
- Other prefill own ops checked: `pf_sep16` rows=16 (=T exactly);
  `OwnSiluRaw` n=16*3072=49152 (exactly the largest silu bucket, no padding);
  `FdKvWrite` t=16; `FdOwnArgmax` vocab exact; packed softmax uses `kv_len`
  without padding (only optional heads softmax pads to 256, off by default). **No other waste
  from fixed 256/128 rows was found.**
- To reduce qknorm time further later: the real paths are (a) fusing Q+K into a single call (needs a new
  kernel; 384 rows is not supported) or folding into a superlayer single task; (b) `qknorm_compact`
  sharing cos/sin tables (prefill rows=256/128, table 64KB→16KB, but fixed overhead dominates,
  expected gain <1ms, requires changing Python table layout, not done this round).

## 6.76 FD prefill multi-core attention (2026-12-26 10:35, `s600-ops` multi_pad)

- Status: `s600_tae_bmm_{qk,pv}_gqa_tm_multi_pad` is **key-parallel** (splits
  N/K into 64-key chunks across cores; M=16 has only 1 mblock, so `group_key=
  (mblocks>=ncores)` is false); QK/PV A and B quantization happens on host in parallel per chunk
  (`mc_qk_quant`/`mc_pv_quant`), so **kv_len≤64 has only 1 chunk and gains nothing**;
  L=128→2 cores, L=192→3 cores, L≥256→4 cores.
- Implementation:
  * `s600_mm.cc`: extracted the TAE batch's 4 core-bound ctxs into
    `EnsureBatchCtxState`; added export `TaeBatchContexts(void** out,int want)`
    reusing the same ctxs (no duplicate `s600_open_multi`; lifetime held by the batch singleton).
  * `s600_full_device.{h,cc}`: `FdPlan` adds `pf_attn_ctxs[4]/pf_attn_ncores`;
    `FdCreate` reads `FLAGOS_S600_PF_ATTN_CORES` (default **4**, 1=old single-core) and
    obtains ctxs via `TaeBatchContexts`; `FdPrefill` computes per chunk
    `attn_nc = min(pf_attn_ncores, ceil(kv_len/64))`; when `attn_nc>1`, QK/PV
    call `_multi_pad` instead (other parameters/`Lpad=kv_len` unchanged), otherwise the original single-core
    `_gqa_tm_pad` (RuntimeContext). Fallback: `FLAGOS_S600_PF_ATTN_CORES=1`.
  * Dependencies: enabled only if `s600_tae_bmm_{qk,pv}_gqa_tm_multi_pad` symbols exist (otherwise automatic
    single-core); serialized with other FD single-core calls via `g_fd_mu`; each multi stream syncs
    before returning.
- Microbenchmarks (`~/torchfl_work/bench_multi_pad.log`, M=16, pure QK+PV):
  * L=16: nc1 1027µs vs nc4 1132µs (no gain, so not enabled)
  * L=128: nc1 2747 vs nc2 **2269** (-17%), nc4 2363
  * L=256: nc1 5252 vs nc4 **3845** (-27%, -1.4ms/layer)
- FD on-board measurements (`fd_multicore.log`):
  * tokens: L16 13 / L32 3283 / L64 19846 / L128 13876 / L256 34208 /
    L320 [.., 9856, 18739, 279, 10948] all correct; DEC24 **tok 389 ✓**
    (102.5ms).
  * `test_fd_softmax.py` L16–L320 wall (default 4 cores):
    **157.5 / 306.4 / 645.3 / 1447.3 / 3520.4 / 4874.8 ms**
    (before multi-core 157.5 / 307.5 / 648.6 / 1501.4 / 3861.0 / 5564.9 →
    L128 **-54ms**, L256 **-341ms(-8.8%)**, L320 **-690ms(-12.4%)**;
    L16 unchanged).
  * attn breakdown: L16 48.82 (unchanged), L128 669.2→624.8, L256
    2209.5→1865.5 (**-344ms**), L320 3280.6→2806.7 (-474ms).
  * same-process A/B (`pf_attn_ab.py`): L128 cores=4 2258.4 vs cores=1 2299.5
    (attn 627.4 vs 669.2); L256 cores=4 **3490.3** vs cores=2 3806.6 vs
    cores=1 **3837.7** (attn 1866.3 / 1976.0 / 2182.6) → default 4 cores.
  * Fully consistent with single-core numerics (tokens and reference sequence identical token by token).
- Note: L≤64 remains single-core (chunk count=1); L16 gains nothing, but the default path automatically stays single-core.

## 6.77 FD supertask load/call framework (preparation stage, 2026-12-26 11:10, not wired into FdDecode)

Background: superlayer uses `build_super_model.py` to compile the whole-layer chain into one supertask
(image+blob+meta.txt; `tests/test_tae_real_layer.c` runs it standalone at 0.585–0.65ms);
this step first builds the generic loader on the FD side, not depending on Task2 kernels landing.

### 6.77.1 Loader API (`s600_super.h`, implementation appended to `s600_runtime.cc`)
- `SuperKernel* SuperLoad(dir, &err)`: parses `meta.txt` (name/M/K/N,
  image_len/blob_len, buf table idx/size/usage, patch table, reloc table) +
  `image.bin`/`blob.bin` (length check) + optional `bufnames.json` (buf names);
  assembles `KernelDesc` (same ABI as s600ops `s600_kernel_t`, reusing the runtime's existing
  `BufDesc/PatchDesc/RelocDesc/KernelDesc`, no dependency on s600-ops headers).
- `SuperRun(k, devs, &us)`: `s600_run_ext_ex(RuntimeContext(), &kern, devs,
  slots, all_mask, all_mask, &us)` (devs ordered by meta buffer idx, slots =
  max idx+1; all buffers CLEAN/INVALIDATE, consistent with the standalone test).
- Queries: `SuperNumBufs/SuperBufIndex/SuperBufSize/SuperBufUsage/SuperBufName/
  SuperFindBuf/SuperSlotCount/SuperName/SuperDescribe`.
- Directory convention: `SuperLayerDir(root, layer)` supports `root/meta.txt` (single layer) or
  `root/layer_<l>`/`root/layer<l>`/`root/layer_%02d`/`root/L<l>`/`root/<l>`
  (for the future `FLAGOS_S600_SUPER_DIR` 28-layer directory; pending finalization with superlayer).
- Standalone verification: `SuperSelfTest(dir, iters, &ms, &info)` allocates BUFS with
  `at::empty(..., kPrivateUse1)`, reads `in_<idx>.bin`, runs iters times (refilling
  inputs before each iteration), and compares byte-for-byte/relL2 against the `out_<idx>.bin` listed in
  `outs.txt`; Python bindings `torch_fl._C._s600_super_probe(dir)` /
  `_s600_super_selftest(dir, iters)` (`csrc/bindings/module.cc`).

### 6.77.2 Standalone verification (`~/super3/data`, `~/torchfl_work/super_loader2.log`)
- probe: `name=super_layer_real nbufs=19 slots=19 npatches=145 nrelocs=30`;
  bufnames resolves 19 names (x_h/x_attn/x_h2/A_act/A_h/A_attn/Q..U/
  W_q..W_down).
- selftest (5 iters): `avg_ms=0.659` (standalone `test_tae_real_layer` on the same machine,
  5 iters, `avg=0.647ms`; the earlier 0.585ms was under different iterations/load; consistent);
  **all 10 outputs (Q/K/V/O/G/U, A_h/A_attn/A_h2) are byte-identical
  (neq=0, maxabs=0) → RESULT PASS**.
  Note: the first run showed O/A_attn mismatches because the `out_*.bin` oracle was stale
  (overwritten by other experiments); after rerunning `test_tae_real_layer` to refresh the oracle, everything matched.
- Logs: `~/torchfl_work/super_loader.log`, `super_loader2.log`;
  scripts `test_super_loader.py`, `super_loader.sh`.

### 6.77.3 FD decode integration point assessment (wire after Task2 lands; main path unchanged for now)
- Task2 replaces the per-layer section of `FdDecode`:
  `TaeMmBatchInto({attn_out},{L.o},{state_n})` → `OwnAddRmsnormRaw(state,
  post_norm, scratch,1)` → gate/up → `OwnSiluRaw` → down →
  `OwnAddRmsnormRaw(scratch, nw, state, 1)` — this span (roughly O/gate/up/down ~20ms/step
  out of mm 35 + rms 17 + qkn 13 + silu 5, plus two rms ~17ms/step).
- FD-side preparation needed (FdCreate):
  * Load a `SuperKernel` per layer (`FLAGOS_S600_SUPER_DIR` root + `SuperLayerDir`),
    allocate a persistent `at::empty({size}, u8, PrivateUse1)` tensor for each meta buf;
    `SuperRun`'s `devs[slot]` points to the corresponding tensor.
  * Static inputs (weights W_*, plus rodata/scale outside A_*) are copied once from the
    superlayer-generated `in_<idx>.bin`/weight package (about 10MB/layer int8 weights + shared 479KB
    image; 28 layers ~30MB level), read-only persistent.
  * Dynamic inputs filled per step: `x_attn` ← FD attention output (f16 [2048]; if buffer layout
    matches, the `dec_attn` pointer can be reused directly); `x_h` ← residual `state_h` (f16 [1024]).
  * Output writeback: Task2's new residual (`state_h`) and post-norm (next step's QKV
    `state_n`) are copied back from the super output buffers respectively (2KB/4KB memcpy).
  * Fallback: if `FLAGOS_S600_SUPER_DIR` is unset/invalid or `FLAGOS_S600_SUPER=0`, use the old path;
    start with decode only, and single-layer test directories for debugging (e.g.
    `FLAGOS_S600_SUPER_DIR=~/super3/data`).
- Interface assumptions to confirm with superlayer:
  1. Task2 directory/file layout (one directory per layer? `layer_<i>` naming; does `in_*.bin`
     directly provide that layer's int8 weights and rodata, or must FD quantize f16 weights on the fly?).
  2. Task2 buffer table: dtype/size/layout of inputs `x_h`, `x_attn` (f16 [1024] /
     f16 [2048] or already quantized int8+scale); buffer names and dtype of the output residual and post-norm;
     whether x_h is updated in place.
  3. Activation quantization scale: whether `o_proj`'s `A_attn`, `gate/up`'s `A_h2`, `down`'s
     `A_act` have amax computed dynamically inside the superkernel (no scale needed from FD), or whether FD
     must compute a fixed/per-row `a_scale` each step (if so, 2000-element amax/scale needs device
     or a small host readback, affecting the host-transfer audit).
  4. Precision acceptance criteria: are int8 Task2 tokens fully identical to the current f16 path? Suggest accepting
     with fixed-prompt token agreement rate/perplexity + per-layer relL2 (superlayer's current
     real-layer research data); if token identity is not guaranteed, lead must decide whether to enable by default.
  5. Whether a graph/async version is provided (28 `SuperRun` calls per step, currently synchronous ext calls;
     batch multi-token or graph support could reduce launch overhead further).

## 6.78 FD-side Task2 supertask integration framework (P0 interface, 2026-12-26 11:30, not on the default path)

Implemented per the superlayer v2 P0 interface agreement (Task1 loader accepted on `ff52f8e4`):
- state layout: **6144B `[x f16[1024] | h_norm f16[1024] | pad 2048B]`**. When
  `FLAGOS_S600_SUPER_DIR` is enabled, FD allocates `super_state_alloc = zeros(3*hidden)`
  (f16), `state` is a contiguous view of the first `2*hidden` (the old path only reads/writes the first 4096B,
  pad stays 0); `state_h/state_n` are still the first/last 1024 within it. Task2 writes back
  `[x2 | h_next]` in place, so FD is zero-copy with no copy-back. Smoke/fallback regression verified that the old path
  still gives DEC24 tok 389 under the 6144B allocation.
- buffer names: `attn` (4096B f16[2048], confirmed by the P0 erratum), `state` (6144),
  `scratch` (4096, not read), `post_ln_w`/`next_in_ln_w` (2048), `Wo` (2MB),
  `Wg/Wu/Wd` (3MB each), `ro_o/ro_d` (16KB), `ro_g/ro_u` (48KB), the rest internal
  allocated per meta. Lookup is by name + aliases (`x_attn`/`x_h` etc.); on unknown names/size mismatch,
  automatically fall back to the old path and print the missing items. `post_ln_w`/`next_in_ln_w` take FD device pointers directly
  (`L.post_norm` / next layer's `input_norm` or `final_norm_w`); `attn`
  passes the `attn_out` (f16[2048]) pointer each step.
- directories/files (`FdInitSuper`):
  * single-layer directory (`root/meta.txt`, `~/super3/data` smoke or `n_layers==1`):
    one shared `SuperKernel`; static files preloaded from `in_<idx>.bin` / `<name>.bin`.
  * multi-layer: `layer_<l>/` (`SuperLayerDir` probes `layer_%d/layer%d/layer_%02d/
    L%d/%d`, whichever of `meta.txt`/`image.bin`/`Wo.bin` exists); shared
    `image.bin/blob.bin/meta.txt/bufnames.json` may live at root or in any layer directory
    (layers lacking meta load the kernel from the shared directory; weights still come from their own directory).
  * per layer per buf: dynamic names (attn/state/scratch/post_ln_w/next_in_ln_w) are not allocated
    or bound zero-copy; the rest are preloaded in order `layer_dir/<name>.bin` → `layer_dir/in_<idx>.bin`
    → `shared_dir/<name>.bin` → `shared_dir/in_<idx>.bin`.
  * `FLAGOS_S600_SUPER_LAYERS=n` loads only the first n layers (the rest use the old path; mixable);
    `FLAGOS_S600_SUPER_ALL_LAYERS=1` shares one directory across all layers (debugging).
  * persistent memory estimate: ~11.3MB per layer (Wo 2 + Wg/Wu/Wd 9 + ro 0.13 + internal),
    28 layers ~320MB.
- env/switches: `FLAGOS_S600_SUPER_DIR` unset or `FLAGOS_S600_SUPER=0` → old path;
  `FLAGOS_S600_SUPER_SMOKE=1` → call `SuperRun` once on lay0 only and print
  `FD_SUPER_SMOKE ... rc= dev_ms= wall_ms= slots=`, without touching state/tokens;
  `FLAGOS_S600_FD_SPLIT=1` adds `sup=%.2f` to stats. Off by default (no env).
- FdDecode integration: for Task2-ready layers, after attention skip
  `O mm → post add_rmsnorm → gate/up → silu → down → next add_rmsnorm` and instead
  fill `attn/post_ln/next_ln` pointers → `SuperRun`; non-ready layers fall back to the old path layer by layer.
  (The old dec_attn path and Task2 can be mixed: both end with `state=[x|h_next]`.)
- Verification (`~/torchfl_work/super_fd_smoke*.log`, board `libtorch_fl.so` 11:27):
  * no env: `DEC24 tok 389 ok True ms 102.37`
  * smoke `FLAGOS_S600_SUPER_DIR=~/super3/data FLAGOS_S600_SUPER_SMOKE=1`:
    `FD_SUPER_SMOKE lay=0 rc=0 dev_ms=0.482 wall_ms=0.953 slots=19`;
    `DEC24 tok 389 ok True ms 104.29` (old path/state 6144B has no effect)
  * dir set without smoke (Task1 directory, not Task2): prints
    `not Task2-ready ... missing names`, falls back to old path, `DEC24 tok 389 ok True`
  * synthetic per-layer directory (root shared meta + `layer_0/1/Wo.bin`) +
    `FLAGOS_S600_SUPER_LAYERS=2`: correctly loads layer 0/1 respectively and reports missing names,
    `DEC24 tok 389 ok True`.
- To do once Task2's actual directory arrives: check against real bufnames/sizes (if names/sizes differ, only
  change the `FdInitSuper` lookup table), wire all layers, run DEC24 token comparison (old f16 path
  389) and per-layer relL2; the default switch still awaits lead acceptance. Uncommitted.

## 6.79 FD final Task2 buffer mapping (`s600-ops` `585603d`, 2026-12-26 11:58)

Updated the FD side per the lead's final contract (`task2_meta.txt` /
`task2_bufnames.json`):
- **Buffer table** (22 buffers): FD-visible 13 = `0 attn(4096) 1 x(2048)
  2 h(2048) 3 post_ln_w(2048) 4 next_in_ln_w(2048) 5 Wo(2MB) 6 Wg(3MB)
  7 Wu(3MB) 8 Wd(3MB) 9 ro_o(16K) 10 ro_g(48K) 11 ro_u(48K) 12 ro_d(16K)`;
  internal 9 = `13 Aq(12288) 14 O_f32(4096) 15 O16(4096) 16 X1(2048)
  17 G(12288) 18 U(12288) 19 G16(12288) 20 U16(12288) 21 ACT16(8192)`
  (allocated resident per meta, zeroed, nothing preloaded).
- **State back to 4096B**: no 6144B/pad needed; super Task2 takes two
  pointers `x`/`h`: `x <- p->state.data_ptr()`, `h <- p->state.data_ptr()
  + hidden*2` (i.e. `state_h`/`state_n`), updated in place; state
  allocation and the old path are unchanged (`super_state_alloc` removed).
  `attn <- attn_out.data_ptr()` (dec_attn or p->attn, 4096B);
  `post_ln_w <- L.post_norm`; `next_in_ln_w <-` next layer `input_norm` /
  last layer `final_norm_w`.
- **Loading**: `SuperParseBufNames` accepts both bufnames.json forms: old
  flat `{"0":"x_h"}` and new nested `{"buffers":{"0":{"name":"attn",
  "size":...}}}`.  `FdInitSuper` supports a shared `image.bin/blob.bin/
  meta.txt/bufnames.json` (at root or in any `layer_<i>/`) plus per-layer
  `Wo.bin Wg.bin Wu.bin Wd.bin ro_o.bin ro_g.bin ro_u.bin ro_d.bin`
  (`in_<idx>.bin` also accepted; layer dir searched before shared dir).
  `SuperLayerDir` probes `layer_%d` variants using
  `meta.txt`/`image.bin`/`Wo.bin`.
- **Task2-ready check**: all 22 buffer names present (13 visible + 9
  internal) and `nbufs==22`, sizes `attn=4096, x=h=post=next=2048`;
  otherwise report missing items and **fall back to the old path**.  The
  placeholder build (`super5/data`: `nbufs=23` + `D16_ph`, different
  internal sizes) is therefore rejected automatically.
- **Execution gate**: even when ready, Task2 only runs in `FdDecode` with
  `FLAGOS_S600_SUPER_RUN=1` (default only probes/loads and prints
  `Task2 ready; set FLAGOS_S600_SUPER_RUN=1 to execute (currently old
  path)`); `FLAGOS_S600_SUPER=0` or unset `FLAGOS_S600_SUPER_DIR` -> old
  path; `FLAGOS_S600_SUPER_LAYERS=n` loads only the first n layers, rest
  old path.
- **Verification** (`~/torchfl_work/task2_probe.log`, board
  `libtorch_fl.so` 11:55):
  * `_s600_super_probe(fake_task2_full)`: `name=super_task2 nbufs=22
    npatches=135 nrelocs=36 missing=[]`; 13 visible and 9 internal
    names/sizes match the contract; placeholder `super5/data` shows
    `nbufs=23`, `D16_ph`, different internal sizes.
  * `FLAGOS_S600_SUPER_DIR=~/super5/data` (placeholder): reports
    `not Task2-ready ... nbufs=23/22`, falls back, `DEC24 tok 389 ok True
    ms 101.81`.
  * Synthetic full-meta dirs (root shared meta, `layer_0/1` with the 8
    weight files) + `SUPER_LAYERS=2`: `layer 0/1 Task2 ready (... nbufs=22
    attn=4096B x=2048B h=2048B)`, no run without RUN, `DEC24 tok 389`.
  * Same dir with `FLAGOS_S600_SUPER_RUN=1` (dummy image): clean error
    `RuntimeError: fd decode: super Task2 failed (rc=-1) layer=0` (no
    crash/hang).
  * `~/super3/data` smoke regression: `FD_SUPER_SMOKE lay=0 rc=0
    dev_ms=0.493`, `DEC24 tok 389`.
- Pending the real Task2 `image.bin` (with cast template): point FD at the
  real dir, set `FLAGOS_S600_SUPER_RUN=1`, run all layers and verify
  `DEC24 tok==389` + single-layer relL2.

## 6.80 FD Task2 supertask integration and determinism/out-of-bounds read investigation (2026-12-26 13:00, uncommitted)

### FD Task2 supertask integration and determinism/out-of-bounds read investigation report (2026-12-26, uncommitted)

## (a) Integration and env
- Code (uncommitted changes on top of host HEAD `d2f0a6c0`; host↔board md5 identical):
  * `csrc/aten/backends/bpu/s600_full_device.{h,cc}`: `FdSuperLayer`/`FdInitSuper`;
    in `FdDecode`, after attention and before O mm, if the layer's `task2` is ready and execution enabled,
    skip `O mm → post add_rmsnorm → gate/up → silu → down → next add_rmsnorm`
    and instead fill `attn/x/h` pointers → `SuperRun`; non-ready layers fall back to the old path layer by layer.
  * `csrc/aten/backends/bpu/s600_runtime.cc` + `s600_super.h`: generic supertask
    loader (`SuperLoad/SuperRun/...`, `SuperParseBufNames` compatible with old and new
    bufnames.json; `SuperLayerDir` probes `layer_%d` etc.); also adds `s600_super_*_c`
    C shims for ctypes diagnostics (not used by FD).
  * Directory layout: `FLAGOS_S600_SUPER_DIR` = shared `image.bin/blob.bin/meta.txt/
    bufnames.json` + `layer_<i>/{Wo,Wg,Wu,Wd,ro_o,ro_g,ro_u,ro_d}.bin`
    (also compatible with `in_<idx>.bin` and shared-directory fallback).
  * Final 22-buffer mapping: `0 attn`, `1 x`, `2 h`, `3 post_ln_w`, `4 next_in_ln_w`,
    `5..8 Wo/Wg/Wu/Wd`, `9..12 ro_o/g/u/d`, `13..21 internal Aq/O_f32/O16/X1/
    G/U/G16/U16/ACT16`. `x ← p->state.data_ptr()`, `h ← +hidden*2` (FD `state`
    4096B = `[x|h_norm]`, Task2 writes back `[x2|h_next]` in place); `attn ← attn_out`
    (`dec_attn`/`p->attn`, 4096B f16[2048]); `post_ln_w/next_in_ln_w` are copied at
    FdCreate into their own private zero-padded buffers (see below); `x/h/attn` pass FD pointers directly.
- env (all off by default; old path matches HEAD behavior):
  * `FLAGOS_S600_SUPER_DIR=<root>`: load; `FLAGOS_S600_SUPER=0` explicitly falls back.
  * `FLAGOS_S600_SUPER_RUN=1`: actually execute Task2 in FdDecode (by default only load/probe).
  * `FLAGOS_S600_SUPER_LAYERS=n`: install only the first n layers (the rest use old path; mixable).
  * `FLAGOS_S600_SUPER_ALL_LAYERS=1`: share one directory across all layers (debugging).
  * `FLAGOS_S600_SUPER_SMOKE=1`: call `SuperRun` once on lay0 only and print
    `FD_SUPER_SMOKE ... rc= dev_ms= wall_ms= slots=`, without touching state/tokens.
  * `FLAGOS_S600_SUPER_PAD=<bytes>`: zero-pad the tail of super's own buffers (default 2048,
    0 disables; see (c) out-of-bounds read). `FLAGOS_S600_SUPER_DUMP=<dir>` (with `_POS`, default 8)
    writes `lay0_attn/state_in/state_out_{old,super}`, `layNN_state`, `logits`;
    `FLAGOS_S600_SUPER_DEBUG=1` prints each buffer pointer/alignment.

## (b) Performance numbers (`super6/task2_28`, board `libtorch_fl.so` 12:55)
- Correct/incorrect: old path `DEC24 tok 389 ok True`; with super at any layer count, tokens ≠389.
- `L=28` (all layers replaced) wall: **old ~102–104ms → super 76.5–80.1ms (about −25ms/step,
  −25%)**. `FD_DEC_SPLIT` (last step, ms):
  | Item | old (28 layers) | super L=28 |
  |---|---|---|
  | mm | 36.2 | 9.2 |
  | rms | 18.0 | 0.0 |
  | silu | 5.1 | 0.0 |
  | qk / sm / pv | 12.2 / 5.7 / 10.0 | 12.7 / 5.6 / 10.4 |
  | qkn | 13.4 | 13.4 |
  | lm | 3.1 | 3.1 |
  | sup | 0 | 22.2–24.2 (≈0.79–0.86ms/layer) |
  | total(log basis) | ~131–135 | 87.6–88.0 |
- `L=1`: wall 101–104ms (only 1/28 layers replaced, no gain; sup≈0.8ms/step), the rest of the split
  matches old. `L=2/4/8/16` wall ~103/100/95/88ms respectively (linear decrease with replaced layers).
- First FdCreate loading 28 layers (312MB of weights/rodata copied into BPU memory) takes several seconds; persistent
  memory ~320MB (plus zero-padding ~1.3–10MB, see OOM note).

## (c) Precision, determinism and out-of-bounds read findings
1. **Per-layer precision** (pos8, L=1): old vs super `x2` relL2 **4.538e-2**, `h_next`
   **4.926e-2**; FD super and standalone `test_tae_real_layer` are **byte-identical on the same input
   (0.0)**; super vs Python int8 reference on FD inputs 2.09e-2/2.34e-2 (the kernel's
   `sa3/sa4` differ from the reference by 0.09%/0.44%, amplified by quantization; on superlayer's own input,
   kernel vs ref is 2.7e-3/3.0e-3, vs fp32 4.26e-2/4.83e-2).
2. **Non-determinism (critical bug)**: same input, same binary, **without going through FD**, outputs differ across processes:
   `test_tae_real_layer ~/torchfl_work/task2_fd_pos8 1` 4 runs →
   3 runs `out_1=fc28fe3c…, out_2=85a3b5bb…`, 1 run `out_1=a97caa87…,
   out_2=cf677952…` (`bin_det.log`). Repeated calls on the same buffer within a process are stable.
   FD trace L=1 has a different first token every run (271/16555/38297/15846/…), while the old path
   is fully identical across two processes (trace24.py).
3. **Out-of-bounds read (tail_scan)**: with fixed allocation, changing only the bytes after a single buffer's
   declared size to 0x11 changes the output buffer and the minimum sensitive tail length:
   | buf | Name | Declared size | first_diff_tail_len |
   |---|---|---|---|
   | 3 | post_ln_w | 2048 | 48 |
   | 4 | next_in_ln_w | 2048 | 32 |
   | 9 | ro_o | 16384 | 32 |
   | 10 | ro_g | 49152 | 16 |
   | 11 | ro_u | 49152 | 128 |
   | 12 | ro_d | 16384 | 96 |
   | 13 | Aq | 12288 | 32 |
   | 21 | ACT16 | 8192 | 1024 |
   (tails of `x/h/attn/Wo..Wd/O_f32/O16/X1/G/U/G16/U16` not triggered; write-out-of-bounds canaries
   with 256B sentinels before/after **OK**, no write-overrun.)
4. **FD-side zero-padding workaround and residual issue**: FdInitSuper allocates `sz+pad` (default 2048)
   for all its own buffers and zeroes them, and copies `post_ln_w/next_in_ln_w` into private zero-padded buffers.
   Result: L=1 pos8 `lay0_state_out_super` often hits canonical `bdc1b054…`
   (`padfix.log`), but **still non-deterministic**: another process gives `477762b4…` (trace a) /
   `179f97…` (ptr b); i.e. zero-padding eliminated these 8 tail reads, but there is at least one more uninitialized/
   out-of-bounds read (prefix, internal image scratch/BSS, or parameter area), since the standalone test binary also varies.
   PAD=16384 caused OOM at 28 layers (`failed to allocate 2113536 bytes`), reduced default to 2048;
   L=28 was not rerun under final pad=2048 (expected to fit).

## (d) Root-cause hypothesis (needs superlayer/isa2 fix)
- The Task2 template reads memory **beyond declared buffer sizes** in several segments and the results feed computation:
  at least tails of `post_ln_w`/`next_in_ln_w` (rmsnorm w), `ro_o/g/u/d` (TAU rodata),
  `Aq`/`ACT16` (quant K=3072 etc.); plus an uninitialized/out-of-bounds read independent of these tails
  (random across processes). A valid fix is one of: (1) the template does masked tail loads according to declared sizes and does not read
  out of bounds; (2) formally define a pad contract (meta explicitly requires a zero-tail size for each buffer,
  fixed zero-padding by the producer/loader) and provide 10× cross-process md5 stability verification.
- Secondary issue: the kernel's `sa3/sa4` deviate from the Python int8 reference by 0.09%/0.44%, causing error
  amplification to ~2% on non-reference inputs; even with determinism fixed, int8 per-layer 4.5e-2 may
  flip greedy tokens (requires separate A2/precision evaluation).

## (e) Open items/next steps
1. superlayer/isa2 fixes the out-of-bounds and uninitialized reads (first reproduce with the 4× independent-process run above + segment bisection);
   require cross-process output md5 stability independent of neighboring memory.
2. After the fix: FD reruns `SUPER_LAYERS=1/2/28` for token/ms/relL2; then evaluate the default switch and
   precision (token 389 consistency).
3. FD-side cleanup pending: diagnostics `FLAGOS_S600_SUPER_DUMP/DEBUG/PAD` and C shims can be kept
   as debugging items; before formal integration decide whether to freeze pad as a contract or remove it.

## Files/logs (board `~/torchfl_work/`)
- `test_fd_super_real.sh`, `cmp_super_dump.py`, `cmp_sweep.py`, `trace24.py`,
  `test_super_canary.py`, `test_tail_scan.py`, `test_tail_len.py`,
  `test_prefix_len.py`, `test_oob_read.py`, `run_*.sh`, `val_l0.sh`,
  `ref_l0_fd.py`, `diag2.py`, `SUPER_FD_REPORT.md`.
- Logs: `super_fd_real1.log`, `super_sweep*.log`, `super_det.log`,
  `super_trace.log`, `trace_dump*.log`, `bin_det.log`, `tail_scan.log`,
  `tail_len.log`, `prefix_len.log`, `oob_read.log`, `padfix.log`, `ptr.log`,
  `canary*.log`, `val_l0.log`, `run_fd_inputs.log`, `run_fd_internals.log`;
  dumps: `sweep*_dump_*`, `padfix_dump_*`, `ptr_*`, `tracedump_*`,
  `task2_fd_pos8/` (standalone-test reproduction input directory).
