# Native S600 VPU eager kernels (`libs600ops`)

This is the eager operator layer for the D-Robotics RDK BPU. Aten ops on
`device="flagos"` are C++ kernels registered directly on `PrivateUse1` under
`csrc/aten/backends/bpu/`. Elementwise ops submit VPU programs from
[`s600-ops`](https://github.com/lvyufeng/s600-ops) through `s600_run_ext`;
matmul/bmm (TAE matrix unit) and reduce/softmax (VPU compositions) call the library's
high-level helpers; the remaining enum/index/copy/scalar/bitwise/reduction
helpers read and write the flagos tensors' host-mapped device memory directly
in C++. There is no Python dispatcher, no NumPy reference implementation, no
hbdk/hbm artifact, and no automatic CPU fallback on this path.

This replaces the earlier Python `EagerDispatcher` + prebuilt `.hbm` operator
library (PR #1168's first revision, `FLAGOS_BPU_OPLIB` / `FLAGOS_BPU_BACKEND`),
which has been removed.

## Releases

| version | ABI | symbols | notes |
|---|---|---|---|
| v0.3.0 | `0x000300` | 368 | async stream/event API (`s600_stream_*`, `s600_run_ext_async`, `s600_event_*`); A3 QK4 decode supertasks. Release: `https://github.com/lvyufeng/s600-ops/releases/tag/v0.3.0` |
| v0.2.0 | `0x000200` | 342 | previous baseline |

The A3 decode pipeline (`P'`/`A1`/host QK4 writer/`A2`/`T1`–`T3`, Qwen3-0.6B,
~50.9 ms/token) and its model package
(`https://github.com/lvyufeng/s600-ops/releases/download/v0.3.0/s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz`, default cache
`~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0`) are documented in
[S600 A3 decode](s600_a3_decode.md). The SDK pin (`DEFAULT_SDK_VERSION`,
`DEFAULT_SDK_ABI`, `DEFAULT_SDK_URL`, `DEFAULT_SDK_SHA256`) lives in
`torch_fl/accelerator/bpu/sdk_loader.py`.

## Files

| path | role |
|---|---|
| `csrc/aten/backends/bpu/s600_runtime.{h,cc}` | dlopen `libs600ops.so`, cache kernels + images, broadcasting/scratch materialisation, `s600_run_ext` submission, strict `TORCH_CHECK` errors |
| `csrc/aten/backends/bpu/s600_native.h` | declarations of the reusable native helpers behind the generated per-op kernels |
| `csrc/aten/backends/bpu/s600_elem.h` | shared dtype read/write + broadcast-stride helpers over host-mapped device memory |
| `csrc/aten/backends/bpu/s600_small_ops.cc` | shared gather, fill, arange, comparison, any/all, bitwise and maximum-selection primitives over mapped storage |
| `csrc/aten/backends/bpu/s600_mm.cc` | TAE fp16 `mm` (`s600_tae_mm_f16*`), weight cache + LRU |
| `csrc/aten/backends/bpu/s600_reduce.cc` | `mean.dim`, `_safe_softmax`/`_softmax` over `s600_vpu_reduce_f32` / `s600_vpu_row_softmax_f32`; `bmm` requires `s600_tae_bmm_f32` (VPU debugging is opt-in for unsupported shapes) |
| `csrc/aten/backends/bpu/bpu_copy.h` | `StridedCopy` for `clone`/`contiguous`: direct mapped-memory copy of dense runs for expanded views (GQA `repeat_kv`), one cache invalidation/clean per allocation |
| `csrc/aten/backends/bpu/generated/bpu_kernels.{cc,h}` | generated per-op definitions and declarations; `bpu_register.inc` is included in `TORCH_LIBRARY_IMPL(aten, PrivateUse1)` |
| `scripts/codegen/codegen_bpu.py` | typed registry and category templates; `--check` verifies all three generated files |
| `scripts/codegen/templates/bpu/*.cc.in` | bodies for concatenation, masks, scans, reductions, extrema and the ATen side of hardware launches; `max`, `max.dim` and `argmax` share one template |
| `torch_fl/configs/backends_drobotics.conf` | generated from `bpu_register.inc`; only ops with a native kernel are routed to `drobotics` |
| `csrc/runtime/accelerator/bpu/memory.cc` | device allocator switched to `hb_bpu_mem_alloc` for zero-copy S600 buffers |

Deleted with the old design: `torch_fl/accelerator/bpu/eager.py`,
`_hostmem.py`, `param_impls.py`, `param_ops.py`, `csrc/aten/backends/bpu/bpu_oplib.*`,
`scripts/vendor/build_bpu_oplib.py`. The graph compiler modules
(`backend.py`, `compiler.py`, `infer.py`, `runtime.py`, `partition.py`,
`decompose.py`, `calibrate.py`, `qdq.py`) are left untouched as legacy; they
are no longer involved in eager dispatch.

## Building and running

```sh
# on the board (editable install already present)
cd ~/Torch-FL
TORCH_DEVICE_BACKEND_AUTOLOAD=0 FLAGOS_ACCELERATOR=bpu \
  python setup.py build_ext --inplace

# libs600ops.so is loaded lazily by the first BPU op:
export S600OPS_LIB=$HOME/s600-ops/libs600ops.so    # or S600OPS_ROOT=$HOME/s600-ops
# if unset, dlopen("libs600ops.so") is tried
```

`FLAGOS_DISABLE_CUDA_SHIM=1` is still needed when importing `torch` on the
board with the flagos autoload hook. A missing library or missing symbol makes
the first native op raise a `c10::Error` that names `S600OPS_LIB`/`S600OPS_ROOT`;
it never falls back to the CPU.

## Memory: why the allocator changed

The previous BPU device allocator was `hbUCPMallocCached`. UCP memory is
host-mapped, but it cannot be used as an S600 VPU buffer:

1. **`hb_bpu_mem_register` on a UCP physical address does not work.** Board
   probe (`probe_reg.c`, 2 × 4 KB UCP blocks): `hb_bpu_mem_register(phy, size)`
   returns a handle and `hb_bpu_mem_device_iova`/`host_iova` return addresses,
   but libbpu logs

   ```
   [ERROR] ... ION_ALLOCATOR <mem_map_mem_with_paddr:2689>
   Fail to mmap physical address 0x4140000000(Invalid argument).
   [ERROR] ... MEM_SHARE ... Fail to import memory(Invalid parameters).
   ```

   and `s600_run_ext` on those buffers returns `rc=0` with the output zeroed
   (mismatch 1024/1024). `rc=0` makes this a silent-wrong-answer trap, not a
   clean unsupported error.
2. **`hb_bpu_mem_alloc` does work zero-copy.** The same probe allocates input
   and output with `hb_bpu_mem_alloc(size, 0)`, fills them through the returned
   host pointer, and calls `s600_run_ext` with the raw handles. relu output is
   bit-exact (0 mismatches), 166 µs warm for 1024 f32 elements vs 177 µs for
   the `s600_run` copy path; the first call was 469 µs (task build).
   `hb_bpu_mem_device_iova(handle + offset)` and `hb_bpu_mem_cache_flush` also
   resolve interior offsets, which is required because torch_fl's caching
   allocator splits one allocation into many tensor blocks.

`csrc/runtime/accelerator/bpu/memory.cc` therefore allocates with
`hb_bpu_mem_alloc(size, 0)` (the same flag `s600` uses for data buffers; the
kernel image uses 513, handled inside libs600ops), frees with
`hb_bpu_mem_free`, and performs cache maintenance with
`hb_bpu_mem_cache_flush(base, block_size, flag)`. `flag` values are unchanged
(`HB_SYS_MEM_CACHE_INVALIDATE=1` / `CLEAN=2`, matching `BPU_MEM_*`):

- `Memcpy` D2H / D2D: invalidate source, `memcpy`, then clean destination
  (D2D); H2D: `memcpy`, then clean destination.
- `Memset`: `memset`, then clean.
- `flush(ptr, flag)`: whole owning block, conservative for sub-tensors.
- `Borrow`/legacy compile path blocks keep `hbUCP*` flush/free (marked
  `bpu_mem=false`); only `hb_bpu_mem_alloc` blocks use the BPU API.
- `FlagosBPUPhysicalAddress` is now defined with `FLAGOS_EXPORT` (it was a
  local hidden symbol), so legacy callers can still resolve it.

Consequence for the old compile path: it was not re-tested under the new
allocator in this change; it is treated as retired alongside the oplib/eager
path. The UCP/borrowed fallback remains in `memory.cc` so a caller that borrows
UCP memory still flushes it correctly.

### Zero-copy and bucket padding

For each call the runtime computes the broadcast result shape `out_shape`, the
element count `n`, the VPU bucket (`s600_vpu_bucket_n(kind, n)`) and the
per-buffer byte size (`s600_vpu_buffer_size(kind, n)`).

- **Inputs** are passed straight through when the tensor is on the same device,
  contiguous, has exactly `out_shape`, and its storage covers the full bucket
  (`n == bucket` and `n * itemsize == nbytes`). Otherwise it is materialised
  into a bucket-sized `at::empty` scratch (host-mapped BPU memory): the
  broadcast/stride gather runs in C++ on the host, padding lanes stay zero.
- **Output** is always allocated at bucket width and submitted directly; the
  returned tensor is a `view`/`narrow` of it, so there is no copy-out.
- Buffer pointers are assigned to the kernel's `usage=IN`/`OUT` descriptors by
  `idx`, `nbufs = max(idx)+1`; libs600ops performs the output cache invalidate.
- `s600_run_ext` also cleans every buffer before submit.

## Kernel cache

`Runtime` holds one `s600_ctx` and a map keyed by
`kind|op|unys|bucket[|slope-bits]`. Each entry owns its `s600_kernel_t`, its
own `S600_VPU_IMAGE_LEN` (0x28000) image vector, and is never moved; the
`bufs`/`patches` pointers returned by the builder refer to static tables inside
`libs600ops` and stay valid. Entries are never shared between slots. The
`leaky_relu` slope is part of the key; other ops encode fixed parameters in
the kind/op.

## Coverage

`codegen_bpu.py` emits **84 ATen overloads**. Each registry entry generates a
typed declaration, a kernel body and a registration, including scalar overloads,
factories, comparisons, reductions and matrix operations. There is no separate
registration-only list. `gen_vendor_confs.py` derives the `drobotics` routes
from `bpu_register.inc`; unsupported operators such as `fmod` are not advertised.

The templates select argument order, modes, synchronization and the native
primitive. They do not infer S600 memory strides, DMA lifetimes, TAE weight
packing or hardware launch sequences from ATen schemas. Those algorithms remain
in C++ helpers. New ATen bindings must go through the registry and templates;
this division is not a blanket exemption for handwritten kernels.

| op | f32 kind/op | f16 kind/op | notes |
|---|---|---|---|
| `relu`, `neg` | `unary528` / `relu`, `neg` | derived from `f16.binary` (`max`/`sub`) | f16 has no unary528 family |
| `exp`, `sin`, `cos`, `sqrt`, `reciprocal` | `unary560` / `exp`, `sin`, `cos`, `sqrt`, `rec` | `f16.unary560` / same | f16 exp/sin/cos are the lower-accuracy hardware kernels (see *Precision*) |
| `log`, `sigmoid`, `rsqrt`, `abs`, `tanh`, `silu`, `erf`, `sinh`, `cosh`, `sign`, `ceil`, `floor`, `round`, `tan` | elementwise program op (kind = op) | `silu` → `f16.unary560`/`silu` | f32 `silu` maps to `swish`; f16 `silu` is the fused `f16.unary560` silu program (buckets 3072/16384/49152 in s600-ops f86d681) |
| `leaky_relu` | `s600_vpu_leaky_relu_make_n_slope` | — | runtime `negative_slope`, cached per slope |
| `elu` | `elu` | — | alpha=1, scale=1, input_scale=1; other values raise |
| `gelu` | `gelu` | — | `approximate="none"` only; `"tanh"` raises |
| `softplus` | `softplus` | — | beta=1, threshold=20 only; other values raise |
| `add.Tensor`, `sub.Tensor` | `binary` / `add`, `sub` | `f16.binary` / `add`, `sub` | `alpha` is folded into the materialised operand (works with broadcast/scalar) |
| `add.out` | `binary` / `add` | `f16.binary` / `add` | Reuses the generated functional add, promotes half masks to float for SDPA, and copies the result into the supplied output after reading both inputs. |
| `mul.Tensor`, `maximum`, `minimum` | `binary` / `mul`, `max`, `min` | `f16.binary` / same | |
| `div.Tensor` | `736` / `mul` + `rec` | — | f16 div is not mapped and raises |
| `pow.Tensor_Tensor` | `pow` | — | log/exp kernel; negative base caveat below |
| `pow.Tensor_Scalar` | small-integer chain via `mul`/`rec` | same | 1/2/3/-1/-2/-3 and 0; other exponents use the `pow` kernel |
| `remainder.Tensor` | `mod` (floor-mod) | — | `fmod` is a separate function and is not registered |

### Additional native ops

| group | aten names | implementation |
|---|---|---|
| matmul | `mm` | TAE fp16 hi/lo int8 `s600_tae_mm_f16` supports M=1 and M=16 for the Qwen3-0.6B K/N set. Larger inputs use 16-row blocks; tails use M=1 or zero padding. `A` is contiguous f16; `B` is contiguous K×N or the transpose of a contiguous N×K weight. Unsupported dtypes, dimensions, K/N or weight strides raise. |
| embedding / gather | `embedding`, `index_select` | row copy from the f16/f32 table into `at::empty` on the device; i64/i32 indices; `index_select` dim=0 only; `embedding` ignores padding/grad flags (forward semantics). |
| concat | `cat` | f16/f32/i64/bool, any dim; non-contiguous inputs are made contiguous via the native device copy; a legacy 1-D empty `(0,)` is skipped like torch does (Qwen3 prefill KV-cache update). |
| constants | `arange` (+ `.start`, `.start_step`), `ones`, `zeros`, `full`, `scalar_tensor`, `lift_fresh`, `fill_.Scalar`, `zero_` | write host-mapped device memory directly; `arange` supports int64/int32/int16/floating, exact integer length; dtype/device defaults follow torch. |
| mask / select | `tril`, `where.self`, `masked_fill.Scalar`, `isneginf` | element loops over the device buffers (broadcast via effective strides); bool/float/int as appropriate. |
| compare / bool | `le`/`lt`/`eq`/`ne` Tensor & Scalar, `any`, `any.dim`, `all`, `all.dim` | f16/f32/int64/int32/bool; broadcast; bool output; keepdim handled. |
| set / bitwise / scan | `isin.Tensor_Tensor`, `bitwise_or.Tensor`, `bitwise_and.Tensor`, `bitwise_not`, `cumsum` | i64/f16/f32 for isin; bool/byte/int bitwise; cumsum supports i64/int32/f16/f32 with optional dtype. |
| sampling reductions | `argmax`, `max`, `max.dim`, `sum`, `sum.dim_IntList` | linear scan in C++ over host-mapped device memory; `argmax`/`max`/`sum` handle the small Qwen3 sampling tensors (including `[1, 151936]` float32 argmax, ~1 ms); this is documented as a host-side native op, not a VPU kernel. |
| integer/bool elementwise | `add.Tensor`, `sub.Tensor`, `mul.Tensor`, `div.Tensor`, `maximum`, `minimum`, `remainder.Tensor` on integer/bool dtypes | C++ loops over mapped storage. True division uses floating-point promotion, not truncation. Pure floating-point division retains its VPU path. |

`mm` and batched projection calls share a 256-entry LRU. A hit requires the
same address, dimensions, layout and tensor version. Mutating the weight (or a
view sharing its version counter) forces repacking. Inference tensors without a
version counter bypass the LRU. Recorded tasks retain the packed handle and
reject stale weights on replay; capture requires a version counter.

For both tensor and scalar divisors, integer true division uses the PyTorch
default floating dtype when both operands are integral. `sum` and `cumsum`
default to `int64` on integral and boolean inputs. Boolean reductions test
floating inputs for nonzero values without truncating fractions.

These ops deliberately do not dispatch another torch op and never copy to a
CPU tensor; they operate on the `flagos` storage directly (which is
host-mapped BPU memory). They are recorded here as a documented boundary:
compute-heavy work (`mm`, `mean.dim`, `_safe_softmax`, `_softmax`, `bmm`,
elementwise f16/f32) goes through VPU/TAE kernels.

### reduce / softmax / bmm

`s600_reduce.cc` wraps the high-level `libs600ops` helpers:

- `mean.dim`: f32, single reduced dim, must be the last dim; passes `(rows, cols)` to `s600_vpu_reduce_f32(ctx, "mean", ...)`; supports keepdim and the Qwen3 RMSNorm shapes (`cols` 64/128/1024 and rows 1/8/16/128/256). f16 is rejected with a clear error (Qwen3 casts to f32 first).
- `_safe_softmax` / `_softmax`: f32, last dim, `1 <= cols <= 2048`; `_safe_softmax` uses `safe=1`, `_softmax` uses `safe=0`. The VPU composes multiple dispatches above 64 columns.
- `bmm`: f32, 3-D contiguous after native make-contiguous. Qwen3 attention uses the **TAE matrix unit** (`s600_tae_bmm_f32`, B=16, hi/lo 3-term int8). Missing symbols and runtime errors raise. Unsupported shapes (`rc=-1`, e.g. B=1) also raise by default. Only `FLAGOS_S600_ALLOW_VPU_BMM=1` permits `s600_vpu_bmm_f32` for such shapes, for debugging. Replay enforces the same restriction. The TAE test checks relative L2 error below 1e-4.

The helpers are resolved lazily by `dlsym` so a `libs600ops` build with some
helpers still runs the ops whose symbol it has; a missing symbol names the
helper and the op that needed it. They all run under `RuntimeMutex()` and the
shared `s600_ctx`.

### Parameters and composite overloads

`add.Scalar`, `sub.Scalar`, `mul.Scalar`, `div.Scalar` and `rsub.Scalar` have
generated scalar kernels. Tensor overloads also handle wrapped scalar operands.
`leaky_relu`,
`elu`, `gelu`, `softplus`, `pow.Tensor_Scalar`, `silu`, `remainder.Tensor`
have their own registered kernels.

## Broadcasting and non-contiguous inputs

Broadcasting is implemented in C++ (`RunElementwise`), not by falling back:

- operand shapes are right-aligned with `sizes` and broadcast with torch rules;
  a 0-dim tensor, a CPU scalar, and a Python scalar all broadcast; mismatched
  shapes raise a `c10::Error` before any kernel runs;
- a non-contiguous operand is read through its strides while filling the
  scratch (the output is always contiguous);
- for `add`/`sub`, `alpha` is applied while materialising the second operand;
- the output shape is the broadcast shape, including 0-dim results.

The previous Python path's three Qwen3 bugs are therefore gone at the native
level: `(1,16,1)*(64,)` returns `(1,16,64)`, transposed q/k and `-x2` keep
their shape, and `x.pow(2)` on a negative `x` is `mul(x,x)` on the VPU.

## Precision

The contract is `torch.testing.assert_close(rtol=1e-3, atol=1e-3)` against the
same-dtype CPU result on finite in-domain inputs. Measured on the board with
s600-ops `main` (see *Tests* for exact commands):

| op | f32 max abs | op | f32 max abs |
|---|---:|---|---:|
| abs / sign / ceil / floor / round / leaky_relu / remainder | 0 | log | 7.3e-5 |
| sigmoid | 1.2e-7 | softplus | 1.7e-4 |
| rsqrt | 4.8e-7 | pow | 6.1e-2 at 699 (rel 8.7e-5) |
| tanh | 1.8e-7 | tan | 2.2e-6 |
| silu | 2.4e-7 | gelu | 4.8e-7 |
| elu | 6.0e-8 | erf | 3.3e-7 |
| sinh / cosh | 9.5e-7 | | |

f16 binary (`add`, `sub`, `mul`, `maximum`, `minimum`) is bit-exact against
CPU f16; f16 `sqrt`/`reciprocal` are within one f16 ulp. f16 `exp`/`sin`/`cos`
use the same f16 unary 560 hardware kernels the earlier integration exposed as
opt-in; they are a few 1e-3 away from CPU f16 (`sin`/`cos` up to ~3.5e-3,
`exp` 2 ulp near 42). They are included because Qwen3's f16 RoPE needs
`cos`/`sin` and a `TORCH_CHECK` there would stop the model; the tolerance for
these three in the test suite is correspondingly 5e-3/1e-2.

### Non-finite and out-of-domain inputs

The VPU kernels are fast-math programs and do not follow IEEE for NaN/±Inf or
invalid domains. This is not masked or checked (that would require scanning
every tensor):

- `ceil`/`floor`/`round` saturate non-finite inputs to ±2147483648 instead of
  ±Inf/NaN; `sign(NaN)` returns 1 (torch returns 0).
- `log`/`sqrt`/`rsqrt` on negative inputs, `pow` with a negative base, and
  `div`/`mod`/`reciprocal` with a zero/NaN divisor produce saturating or
  non-IEEE values instead of NaN/Inf. `x.pow(2)`/`x.pow(3)`/negative small
  integer exponents are computed with `mul`/`reciprocal` and are exact on
  finite inputs; `pow.Tensor_Tensor` and non-integer scalar exponents still use
  the log/exp kernel and keep this caveat.
- `sin`/`cos`/`tan` of `-Inf` give `Inf` instead of NaN; NaN is not propagated
  by the unary program ops; signed zero is not preserved by several kernels.

### Bucket limit

The s600-ops `f86d681` tables support buckets up to 49152 elements (f32
elementwise, f16 binary, and the 3072/16384/49152 f16 silu buckets). A tensor
past the largest bucket of its family raises:

```
s600ops: op relu shape [131072] has 131072 elements, exceeds the largest 'unary528' bucket (dtype float)
```

The exception is a contiguous `f16.binary` input with a scalar right operand:
the runtime submits synchronous 49,152-element VPU tiles. It stages unaligned
views and partial tails in a reusable buffer. This covers the full
`[1,16,151936]` logits plus a constant.
Tiled scalar operations do not support replay capture. The prefill copy path
handles half ↔ float and int64/bool → float on host-mapped BPU buffers;
those conversions are host work, not device-only kernels or CPU tensor copies.

There is no arithmetic fallback to the host for oversized tensors. Bucket sizes live in the library, so a
future `libs600ops.so` with more buckets is picked up with no code change in
`torch_fl`.

## Errors instead of fallbacks

Every failure mode raises `c10::Error` with the op, shape and dtype:

- unsupported dtype (`float64`, or `int64` on a float-only op such as `relu`):
  `s600ops: op relu does not support dtype float64 ...`
- f16 op without an f16 mapping (e.g. `f16 log`, `f16 div`, `f16 elu`):
  `s600ops: op log does not support dtype float16 ...`
- integer/bool op outside the mapped set: `s600ops: op add does not support dtype ...`
- shape over the largest bucket: message above;
- parameter mismatch: `s600ops: gelu only implements approximate='none', got 'tanh'`;
- missing/invalid `libs600ops.so`: `s600ops: cannot load ... (set S600OPS_LIB ...)`;
- kernel build or `s600_run_ext` failure: names the op and `rc`.

Ops that have no native kernel (for example `mish`, `fmod`, `topk`, `sort`,
`multinomial`, `lp_pool2d`, ...) are not claimed by this layer; they hit
torch_fl's existing boxed `cpu_fallback`. The Qwen3 prefill/decode set is
covered by the 83 registered names above; use the audit script to see whether
a new model emits something outside it.

## Qwen3-0.6B fp16 audit

The audit script is `~/s600native_work/native_gap_probe.py`. `--strict`
stops at the first unregistered op or native `TORCH_CHECK` (no audit
fallback), and the run is also checked with `FLAGOS_LOG=fallback` so any
boxed `cpu_fallback` would be printed. The model is `Qwen3-0.6B` (fp16),
prefill 16 tokens + one decode step, greedy.

Board result with `s600-ops f8bc2cf` (large buckets to 49152, f16 silu, TAE
fp16 mm, runtime shared-image fix, VPU reduce/softmax/bmm helpers):

- **Strict prefill + decode + greedy generate(4) passes with zero CPU
  fallback (default configuration, tiny-tensor host path disabled):**
  `error: None`, `FLAGOS_LOG=fallback` printed 0 `[flagos cpu_fallback]`
  lines, 147 native rows, 0 composite/unregistered/raises.
  `prefill_top1=13`, `decode_top1=576`, matching the CPU fp16 reference;
  generate produced `[13, 576, 11652, 374]`. The generate loop exercised the
  native `argmax`/`max`/`isin`/comparisons/bitwise/`any`/`all`/`cumsum`/
  `masked_fill`/`rsub.Scalar`/int64-bool promotion paths as well.
- **Opt-in tiny-tensor host path** (`FLAGOS_S600_HOST_MAX_ELEMS=4096`):
  the same strict probe also passes (elapsed 11.7 s vs 12.6 s; 0 fallback),
  with the same token outputs. It is **not** the default; see the compliance
  note below.
- Every Qwen3-0.6B prefill/decode op is native:
  `embedding`, `arange`, `cat`, `cos`/`sin`, `pow.Tensor_Scalar`,
  `mean.dim`, `rsqrt`, `mul`/`add`/`neg`, `mm`, `silu` (f16),
  `bmm`, `_safe_softmax`, plus the view/copy metadata ops.
- **First-call cost:** with `s600-ops f8ab819`+ the TAE fast
  `weight_prepare` (168 s → 0.63 s) and the runtime capacity fix
  (`3fe1f56`), first prefill dropped from 171 s to **1.70–1.72 s** on
  `5a9fde5` (the VPU bmm/softmax/reduce optimizations also cut warm prefill
  and decode; see the performance section). The LRU-256
  cache keeps a full model's weights, so subsequent prefill/decode steps
  reuse them.
- **Prompt length > 16:** `mm` now chunks any M into 16-row blocks
  (M=1/M=16 direct, 2..15 zero-padded, tail row uses M=1 when remainder is
  1), covered by `test_mm_chunks_m_greater_than_16` for M=2/17/32/33.

Before this layer (only the 34 elementwise ops), the strict path stopped at
`embedding` (boxed fallback), then `arange`, int64 `add`, and the old
1024/2048 bucket limits. Those are all covered now; f16 `silu` uses the fused
`f16.unary560` silu program (buckets 3072/16384/49152).

## Tests

Board result with `s600-ops 8eae9a2` (TAE bmm; tests were already green on
`5a9fde5`):

```
pytest tests/unit/bpu/test_s600_native.py -q
250 passed, 14 warnings in 5.47s

pytest tests/unit/bpu/ -q        # clean HOME/PYTHONPATH (see note)
338 passed, 15 skipped, 32 warnings in 13.18s
```

`test_shape_past_the_largest_bucket_raises` uses 1<<20 elements because
`s600-ops 5a9fde5` added a 131072 bucket for some kernels.
`test_s600_native.py` includes the 228 elementwise tests, all small ops
(embedding/index_select, cat, factories, mask/where/compare, any/all,
isin/bitwise/cumsum, sampling reductions, int64 and bool binary, mixed
int/bool promotion), TAE `mm` (contiguous and transposed weights, cache hit,
M=1/16/2/17/32/33 chunking, failure shapes), expanded/transposed `clone`
(`test_clone_expanded_view_matches_cpu`), f16 `silu` at 3072/16384/49152,
large f32 buckets (16384/32768), `mean.dim`, `_safe_softmax`/`_softmax`,
`bmm` (TAE, unsupported-shape rejection, opt-in VPU and relL2), and the Qwen3
broadcast/non-contiguous shapes.
`tests/unit/bpu/test_x86_env.py` assumes no `~/box64-src/x64lib` and no
pre-set `PYTHONPATH`; the 2 environment-sensitive cases pass with a clean
`HOME`/`PYTHONPATH`.

Host pure-Python tests (`test_conf_registration_consistency`,
`test_gen_vendor_confs`, `test_setup_build`, ...) pass with 83 routes
(`drobotics` 83 / `none` 1962).

## Performance (Qwen3-0.6B, board)

All numbers below are unprofiled `time.perf_counter` around a Qwen3-0.6B
fp16 prefill(16 tokens) / decode step on the board with `s600-ops 8eae9a2`
(runtime 3fe1f56 bindings/tasks; TAE matrix-unit bmm; faster VPU softmax and
cacheable reduce) and the default settings
(`FLAGOS_S600_HOST_MAX_ELEMS=0`, copy threshold 16 KB). The per-op table is
a `TorchDispatchMode` profile; its total is ~20% higher than unprofiled wall
time because it measures every top-level op in Python.

| phase | before elementwise work | `3fe1f56` | `5a9fde5` (VPU bmm) | `8eae9a2` (TAE bmm) |
|---|---|---|---|---|
| first prefill (TAE weight prepare) | 171.3 s | 1.92 s | 1.70–1.72 s | **1.64 s** |
| warm prefill (16 tokens) | 4.02 s | 1.19–1.33 s | 0.94–1.05 s | **1.00 s** |
| decode step | 1.54–1.70 s | 0.63–0.65 s | 0.566–0.587 s | **0.556–0.558 s** (first step ~0.65 s) |
| `argmax` [1,151936] f32 | 12.8 ms | 0.57 ms isolated | 0.57 ms isolated | 0.57 ms isolated |

The `s600-ops f8ab819` TAE `weight_prepare` cut the first-call cost
168 s → 0.63 s; `3fe1f56` fixed the 4-binding limit; `5a9fde5` made the VPU
fused softmax / cacheable reduce much faster; `8eae9a2` switched bmm to the
TAE matrix unit (`s600_tae_bmm_f32`):
`bmm` prefill **84 → 38.7 ms** (0.69 ms/call), decode **35 → 35.4 ms**
(0.63 ms/call; TAE per-call packing/image switch/thread-pool overhead makes
it break even with the VPU bmm in decode, while unprofiled decode improved
~10 ms: 566–587 → 556–558 ms). `_safe_softmax` prefill 48 → 9 ms, decode
34 → 7.7 ms; `mean.dim` 42 → 34 ms prefill / 31 → 27 ms decode. OP-level
decode `mm` remains ~180 ms (197 calls, ~0.9 ms/call).

### Copy path threshold (`5a9fde5`; unchanged by the bmm switch)

| `FLAGOS_S600_COPY_MAX_BYTES` | warm prefill | decode |
|---|---:|---:|
| `0` (all ext) | 1.06 s | 0.67–0.72 s |
| `16384` (16 KB, default) | **0.94 s** | **0.566–0.587 s** |
| `32768` (32 KB) | 0.964 s | 0.569–0.592 s |

16 KB remains optimal: small decode buckets use the copy path (fixed session
buffers, no per-call cache maintenance/rebind) while 32 KB+ tensors stay on
the zero-copy ext path. `0` (all ext) is consistently 0.10–0.15 s slower on
decode. `64 KB`/`256 KB` were 0.04–0.28 s slower on prefill.

### `8eae9a2` decode profile (`TorchDispatchMode`, 706 ms; unprofiled 558 ms)

| op | n | total | avg |
|---|---:|---:|---:|
| `mm` | 197 | 183.6 ms | 932 µs |
| `mul.Tensor` | 369 | 103.4 ms | 280 µs |
| `add.Tensor` | 226 | 59.8 ms | 265 µs |
| `bmm` (TAE matrix unit) | 56 | **35.4 ms** | 633 µs |
| `pow.Tensor_Scalar` | 113 | 30.2 ms | 267 µs |
| `mul.Scalar` | 56 | 29.8 ms | 532 µs |
| `_to_copy` (native cast) | 369 | 27.1 ms | 74 µs |
| `mean.dim` | 113 | 26.7 ms | 237 µs |
| `rsqrt` | 113 | 26.5 ms | 235 µs |
| `neg` | 56 | 16.6 ms | 296 µs |
| views (`view`/`_unsafe_view`/`expand`/`t`) | 1123 | ~22 ms | ~20 µs |
| `silu` (f16) | 28 | 7.8 ms | 279 µs |
| `_safe_softmax` (fused) | 28 | 7.7 ms | 275 µs |
| `cat` | 113 | 7.6 ms | 67 µs |
| `clone` (native copy) | 56 | 7.4 ms | 132 µs |

Warm prefill profile (1045 ms): `mm` 282 ms, `mul.Tensor` 256 ms,
`add` 78 ms, `_to_copy` 43 ms, `bmm` **38.7 ms**, `mean` 34 ms,
`pow` 31 ms, `mul.Scalar` 30 ms, `neg` 29 ms, `rsqrt` 27 ms, `cat` 13 ms,
`clone` 9.4 ms, `_safe_softmax` 9.3 ms, `silu` 8.4 ms, `view` 9.4 ms.

`mm` (~180 ms) is the single largest decode item, followed by
`mul.Tensor` (103 ms) and `add` (60 ms); `bmm` is ~35 ms, softmax ~8 ms,
mean ~27 ms. Remaining candidates are `_to_copy` (~27 ms, D2H+CPU cast+H2D),
`mul.Scalar`'s transposed key materialisation (~30 ms, FillScratch over
uncached flag0), and the elementwise VPU floor.

**Clone fast path.** `clone` was 28.4 ms/decode (56 × 507 µs) because Qwen3
GQA produces `[1,8,1,17,128].expand(1,8,2,17,128)` (stride 0 on dim 2): the
non-contiguous clone path did a full host round-trip (`copy_strided_via_host`:
D2H the 139 KB storage, CPU gather, H2D result). `bpu_copy.h::StridedCopy`
now merges the dense trailing dims into one contiguous run and copies the
runs directly on the mapped memory, with one source invalidate and one
destination clean per allocation (calling `::Memcpy` per run made the prefill
variant slower because it flushed the whole allocation each time). Expanded
clone dropped 742 µs → **107 µs** in isolation (contiguous clone is 100 µs);
profile `clone` is 7.3 ms/decode and 9.6 ms warm prefill.

**`_to_copy` investigation.** `_to_copy` on BPU is not a scalar loop over
flag0 memory: it is `self.contiguous()` (no-op for these contiguous inputs)
→ `BlockingMemcpy` D2H → CPU `to(dtype)` → `BlockingMemcpy` H2D. Per-call
floor is ~35 µs (two allocations + two blocking copies + CPU cast), and the
one large shape `(1,8,17,128)` f16→f32 is 73 µs because its 105 KB round
trip is at the 1.5 GB/s memcpy rate. A direct scalar loop would be slower
(~50 ns/elem); a vectorised in-place cast would save at most ~5–8 ms, so it
was left as is. `mul.Scalar`'s 30 ms is dominated by the transposed key
`(1,16,128,17)` f32 (n=34816 > copy threshold, already on ext): FillScratch
reads it strided from uncached flag0 memory (~0.5 ms of the 0.74 ms call);
cache-staged transpose would save ~8–10 ms, left as future work.

With the opt-in tiny-tensor host path the decode profile total was 659 ms
(before the clone/bmm/softmax fixes; `clone` is now ~7 ms): `mm` 195 ms,
`bmm` 73 ms, `mul.Tensor` 55 ms, `_safe_softmax` 35 ms, `mean` 33 ms,
`_to_copy` 29 ms, `mul.Scalar` 26 ms, `add` 13 ms, `pow` 12 ms, views
24 ms, `silu` 9 ms, `cat` 7 ms, `neg` 4 ms, `rsqrt` 3 ms (the last three
drop because n≤4096 runs in C++).

What changed on the elementwise/small-op side:

- **Tiny-tensor host fast path — OFF by default (compliance boundary).**
  The user contract is that every strict/default op is a real VPU
  submission, so `FLAGOS_S600_HOST_MAX_ELEMS` defaults to **0**: the strict
  numbers above are measured with it disabled. Setting it to e.g. `4096`
  opts into evaluating binary `add/sub/mul/max/min/div/remainder` and cheap
  unary `relu/neg/rsqrt/abs/sqrt/rec` (and `silu/sigmoid/exp/log/tanh` up to
  1024 elements) in a C++ loop over the same flag0-mapped flagos memory when
  `n <= limit`. It dispatches no torch CPU op and creates no CPU tensor, but
  it is compute-in-C++ rather than a VPU kernel, hence not the default; the
  opt-in numbers are listed separately above.
- **Copy path for elementwise buckets.** `s600_run` keeps fixed device
  buffers per session so its binding never rebinds when output pointers
  rotate; ext keeps its 640-binding cache for large buckets. Default
  `FLAGOS_S600_COPY_MAX_BYTES=16 KB`; see the threshold table above. This
  plus the runtime fix and the expanded-clone fast path took decode from
  ~1.55 s (old TAE/runtime) to the 0.57 s range on `5a9fde5`.
- **Native scalar overloads.** `mul.Scalar`, `add.Scalar`, `sub.Scalar`,
  `div.Scalar`, `rsub.Scalar` are registered on `PrivateUse1`; they no
  longer go composite `scalar_tensor -> broadcast -> mul.Tensor`. The scalar
  value is materialised once into a cached bucket buffer (keyed by dtype,
  kernel, bucket, value bits) and `rsub`/`alpha` handling is done in C++.
- **Faster broadcast/scalar materialisation.** `FillScratch` walks an
  odometer instead of doing `/` and `%` per element on the uncached BPU
  mapping (~50 ns/element before); scratch does not zero padding (only
  pointwise element `i` is observable; `neg`'s implicit zero operand is
  still zeroed); a contiguous input whose storage is bucket-padded is
  passed directly to the kernel even when `n < bucket`.
- **Argmax staging.** Reading a 608 KB flag-0 buffer element by element cost
  ~85 ns/element. `argmax`/`max`/`max.dim` now `memcpy` large inputs into a
  cacheable staging buffer before the scan (12.8 ms → 0.57 ms for the
  `[1,151936]` logits row).
- `pow.Tensor_Scalar(x, 2)` is the existing single binary `mul` kernel
  (`{self, self}`), not an extra dispatch.

Host-side allocation is already handled by `CachingDeviceAllocator`
(`at::empty` measured ~6 µs in steady state), so no separate device-buffer
pool was added.

## Previous integration (historical)

PR #1168 first shipped a Python `S600OpsDispatcher` with ctypes, a NumPy
`_REFERENCE` fallback, and an hbdk4 `.hbm` oplib path. Those were removed in
favour of the native C++ layer described above; `git log` on the
`s600ops-native` branch has the earlier design if needed.
