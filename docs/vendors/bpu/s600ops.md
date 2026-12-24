# Native S600 VPU eager kernels (`libs600ops`)

This is the eager operator layer for the D-Robotics RDK BPU. Elementwise aten
ops on `device="flagos"` are C++ kernels registered directly on
`PrivateUse1` under `csrc/aten/backends/bpu/`; they submit VPU programs from
[`s600-ops`](https://github.com/lvyufeng/s600-ops) through `s600_run_ext`. There
is no Python dispatcher, no NumPy reference implementation, no hbdk/hbm
artifact, and no automatic CPU fallback on this path.

This replaces the earlier Python `EagerDispatcher` + prebuilt `.hbm` operator
library (PR #1168's first revision, `FLAGOS_BPU_OPLIB` / `FLAGOS_BPU_BACKEND`),
which has been removed.

## Files

| path | role |
|---|---|
| `csrc/aten/backends/bpu/s600_runtime.{h,cc}` | dlopen `libs600ops.so`, cache kernels + images, broadcasting/scratch materialisation, `s600_run_ext` submission, strict `TORCH_CHECK` errors |
| `csrc/aten/backends/bpu/s600_special.cc` | hand-written kernels for parameterised ops (`leaky_relu`, `elu`, `gelu`, `softplus`, `pow.Tensor_Scalar`) |
| `csrc/aten/backends/bpu/generated/bpu_kernels.{cc,h}` | generated per-op wrappers; `bpu_register.inc` is included in `TORCH_LIBRARY_IMPL(aten, PrivateUse1)` |
| `scripts/codegen/codegen_bpu.py` | op table + generator for the three generated files (`--check` in CI) |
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

`codegen_bpu.py` currently emits **34 registered aten names** (21 generic
unary, 8 generic binary, 5 special). The f32 set is 33 elementwise ops; the
34th name is `pow.Tensor_Scalar` alongside `pow.Tensor_Tensor`.

| op | f32 kind/op | f16 kind/op | notes |
|---|---|---|---|
| `relu`, `neg` | `unary528` / `relu`, `neg` | derived from `f16.binary` (`max`/`sub`) | f16 has no unary528 family |
| `exp`, `sin`, `cos`, `sqrt`, `reciprocal` | `unary560` / `exp`, `sin`, `cos`, `sqrt`, `rec` | `f16.unary560` / same | f16 exp/sin/cos are the lower-accuracy hardware kernels (see *Precision*) |
| `log`, `sigmoid`, `rsqrt`, `abs`, `tanh`, `silu`, `erf`, `sinh`, `cosh`, `sign`, `ceil`, `floor`, `round`, `tan` | elementwise program op (kind = op) | — | `silu` maps to the `swish` program |
| `leaky_relu` | `s600_vpu_leaky_relu_make_n_slope` | — | runtime `negative_slope`, cached per slope |
| `elu` | `elu` | — | alpha=1, scale=1, input_scale=1; other values raise |
| `gelu` | `gelu` | — | `approximate="none"` only; `"tanh"` raises |
| `softplus` | `softplus` | — | beta=1, threshold=20 only; other values raise |
| `add.Tensor`, `sub.Tensor` | `binary` / `add`, `sub` | `f16.binary` / `add`, `sub` | `alpha` is folded into the materialised operand (works with broadcast/scalar) |
| `mul.Tensor`, `maximum`, `minimum` | `binary` / `mul`, `max`, `min` | `f16.binary` / same | |
| `div.Tensor` | `736` / `mul` + `rec` | — | f16 div is not mapped and raises |
| `pow.Tensor_Tensor` | `pow` | — | log/exp kernel; negative base caveat below |
| `pow.Tensor_Scalar` | small-integer chain via `mul`/`rec` | same | 1/2/3/-1/-2/-3 and 0; other exponents use the `pow` kernel |
| `remainder.Tensor` | `mod` (floor-mod) | — | `fmod` is a separate function and is not registered |

Everything else stays on the boxed `cpu_fallback`; it is not listed as
`drobotics` in `backends_drobotics.conf`, so `torch.mish`, `fmod`, `mm`, `bmm`,
`cat`, `softmax`, `embedding`, ... are visible as unregistered ops rather than
pretending to be supported. `gen_vendor_confs.py` regenerates the conf from
`bpu_register.inc`; `test_conf_registration_consistency.py` asserts the two
match.

### Parameters and composite overloads

`add.Scalar`, `sub.Scalar`, `mul.Scalar`, `div.Scalar` and `rsub.Scalar` are
`CompositeExplicitAutograd` in torch and reach the registered `*.Tensor`
kernels through `wrapped_scalar_tensor`; the runtime accepts a CPU scalar
operand (`numel() <= 1`) and broadcasts it into the scratch. `leaky_relu`,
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

The current s600-ops library supports buckets up to 1024 f32 elements (2048
f16 elements for the binary family) for these ops. A larger tensor raises:

```
s600ops: op relu shape [2048] has 2048 elements, exceeds the largest 'unary528' bucket (dtype float)
```

There is no fallback to the host. Large buckets (up to 49152) are being added
in s600-ops; when they land in `libs600ops.so`, the runtime picks them up with
no code change (the bucket lookup is performed by the library).

## Errors instead of fallbacks

Every failure mode raises `c10::Error` with the op, shape and dtype:

- unsupported dtype (`float64`, `int64`): `s600ops: op relu does not support dtype float64 ...`
- f16 op without an f16 mapping (e.g. `f16 silu`, `f16 log`, `f16 div`):
  `s600ops: op silu does not support dtype float16 ...`
- shape over the largest bucket: message above;
- parameter mismatch: `s600ops: gelu only implements approximate='none', got 'tanh'`;
- missing/invalid `libs600ops.so`: `s600ops: cannot load ... (set S600OPS_LIB ...)`;
- kernel build or `s600_run_ext` failure: names the op and `rc`.

Unregistered ops (`mm`, `bmm`, `cat`, `mean`, `softmax`, `embedding`, `tril`,
...) are not claimed by this layer; they hit torch_fl's existing boxed
`cpu_fallback`. Use the `qwen3_work` audit to see the current list.

## Tests

On the board, with a fresh build:

```sh
cd ~/Torch-FL
TORCH_DEVICE_BACKEND_AUTOLOAD=0 FLAGOS_DISABLE_CUDA_SHIM=1 \
S600OPS_LIB=$HOME/s600-ops/libs600ops.so \
  ~/torchfl-venv/bin/python -m pytest tests/unit/bpu/test_s600_native.py -q
```

Host-side (no torch/board needed):

```sh
python3 -m pytest tests/unit/test_conf_registration_consistency.py \
                tests/unit/test_gen_vendor_confs.py
python3 scripts/codegen/codegen_bpu.py --check
```

`test_s600_native.py` covers all mapped f32 ops across shapes from 1 to 1024,
all f16-mapped ops, the Qwen3 broadcast shapes `(1,16,1)*(64,)`,
`(1,4,32)*(1,4,1)`, `(1,2,2,8)*(1,1,2,8)`, mask add `(4,4)`, non-contiguous
device transposes, scalar/alpha, pow negative bases, parameter errors,
bucket/dtype errors and the device allocator round-trip.

Board result against s600-ops `4eb071c`:
`228 passed, 14 warnings in 4.92s` (the 14 warnings are torch's
`torch.jit.script_method` deprecation in the venv).

## Qwen3-0.6B fp16 audit

`s600-ops` on the board is `4eb071c` (no large buckets and no f16 `silu` yet).
Qwen3-0.6B fp16 (prefill 16 tokens + one decode step) was walked with a
`TorchDispatchMode` audit (`~/s600native_work/native_gap_probe.py`, output
`native_gap.json`). For a registered op that raised, the audit recorded the
exception and recomputed *that op* on the CPU only to let the forward pass
finish and expose the remaining gaps; the backend itself never does that.

Observed results:

- **Real native hits:** 794 top-level calls — `mul` 313, `add` 225, `rsqrt`
  113, `pow.Tensor_Scalar` 85, `neg` 56, `cos` 1, `sin` 1 (native calls
  nested inside composite ops are not counted). Prefill forward took 2.48 s
  including the audit fallbacks.
- **Unregistered ops** (they reach torch_fl's boxed `cpu_fallback`, and are
  absent from `backends_drobotics.conf`): `mm` (197), `cat` (113),
  `mean.dim` (113), `bmm` (56), `_safe_softmax` (28), `embedding` (1),
  `arange` (1). `mul.Scalar` (56) is a composite that reaches `mul.Tensor`;
  it fails only because of the bucket limit below, not because it is a
  separate op. `transpose`/`slice`/`view`/`_to_copy` are native torch_fl
  view/copy ops, not gaps.
- **Registered op but native raises:**
  - `add.Tensor` with `int64` (position ids, one call) — integer dtypes are
    not mapped; this is the first native `TORCH_CHECK` a plain run hits
    (after `embedding` and `arange` have already gone through the boxed
    fallback).
  - `silu` on f16 `(1,1,3072)` (28 calls) — no f16 `silu` kernel yet.
  - bucket limits (max f32 1024 / f16 binary 2048): f32 `pow.Tensor_Scalar`
    and `mul.Tensor` at 2048 and the prefill 16384/32768 RMSNorm shapes;
    f32 `sin`/`cos` at `(1,16,128)`; f16 `mul` at `(1,1,3072)` and the
    prefill 8192/16384/32768 `neg`/`mul`/`add` shapes.

When large buckets and f16 `silu` land in `libs600ops.so`, the runtime picks
them up with no source change; the next Qwen3 run should then reduce the
remaining list to the unregistered ops (`mm`, `bmm`, `cat`, `mean`, softmax,
embedding, ...) plus integer `add`.

## Previous integration (historical)

PR #1168 first shipped a Python `S600OpsDispatcher` with ctypes, a NumPy
`_REFERENCE` fallback, and an hbdk4 `.hbm` oplib path. Those were removed in
favour of the native C++ layer described above; `git log` on the
`s600ops-native` branch has the earlier design if needed.
