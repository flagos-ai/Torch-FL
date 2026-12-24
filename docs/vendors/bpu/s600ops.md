# s600ops eager backend (no hbdk)

`FLAGOS_BPU_BACKEND=s600ops` replaces the hbdk4 artifact library described in
[integration.md](integration.md) with the
[`s600-ops`](https://github.com/lvyufeng/s600-ops) VPU kernel library. It shares
the eager dispatch table in `torch_fl/accelerator/bpu/eager.py` but has no
dependency on `hbdk`, `hbm` or `hbrt4` at build time or at run time:
`libs600ops.so` is an aarch64-native library that builds VPU images and task
blobs from its own tables and submits them to `libbpu` directly.

The compile backend (`torch.compile(backend="bpu")`) and the parameterised
`conv`/`batch_norm`/pool impls still belong to the hbdk4 path. With the
s600ops backend selected they are not installed, so those modules keep their
existing `cpu_fallback` behaviour.

## Enabling it

Build `libs600ops.so` on the board (no cross toolchain, no hbdk):

```sh
git clone https://github.com/lvyufeng/s600-ops
cd s600-ops
make                     # -> libs600ops.so, libs600ops.a (links -lbpu)
```

Then point Torch-FL at it and select the backend **before** importing
`torch_fl` (the backend is installed by `torch_fl.accelerator.bpu.register()`
at import time):

```sh
export FLAGOS_BPU_BACKEND=s600ops
export S600OPS_LIB=/path/to/s600-ops/libs600ops.so   # or S600OPS_ROOT=/path/to/s600-ops
FLAGOS_DISABLE_CUDA_SHIM=1 python your_model.py
```

| Variable | Meaning |
|---|---|
| `FLAGOS_BPU_BACKEND` | `s600ops` selects this backend; `oplib` selects the hbdk4 artifact library. Unset keeps the old rule: `FLAGOS_BPU_OPLIB` set means `oplib`, otherwise eager dispatch stays off. |
| `S600OPS_LIB` | Path to `libs600ops.so`, or to the directory holding it. An explicitly named file that does not exist is an error. |
| `S600OPS_ROOT` | Path to the s600-ops checkout. `libs600ops.so` is looked for at its root, `build/` and `lib/`. |
| `FLAGOS_S600OPS_F16_APPROX` | `1` lets f16 `exp`/`sin`/`cos` use the hardware unary kernel (see *Precision*). Off by default. |

Without either `FLAGOS_BPU_BACKEND` or `FLAGOS_BPU_OPLIB`, nothing is
registered and every op keeps reaching `cpu_fallback`, exactly as before. The
oplib path is untouched: it still loads its manifest, uses `hbm_runtime` or the
C++ oplib, and installs the parameterised impls.

## Op coverage

The dispatcher claims the same aten names as the oplib backend (unary,
binary, inplace unary and inplace binary) and decides per call whether a
s600-ops kernel exists. Anything not below falls back to the NumPy reference
and is counted as a miss.

| dtype | family (s600-ops) | elementwise ops on device | notes |
|---|---|---|---|
| f32 | unary 528 | `relu`, `neg` | bit-exact |
| f32 | unary 560 | `exp`, `sin`, `cos`, `sqrt`, `reciprocal` | ≤ 1.1e-5 absolute |
| f32 | binary 672 | `add`, `sub`, `mul`, `maximum`, `minimum` | bit-exact |
| f32 | 736 mixed | `div` | ≤ 3.8e-6 absolute |
| f32 | elementwise program | `log`, `sigmoid`, `rsqrt`, `abs`, `tanh`, `swish`/`silu`, `leaky_relu`, `elu`, `gelu`, `softplus`, `erf`, `sinh`, `cosh`, `sign`, `ceil`, `floor`, `round`, `tan`, `pow`, `mod` | ≤ 1e-3 against CPU f32 (see *Precision*) |
| f16 | binary 672 | `add`, `sub`, `mul`, `maximum`, `minimum` | bit-exact |
| f16 | binary (derived) | `relu` = `max(x, 0)`, `neg` = `sub(0, x)` | bit-exact; f16 has no unary 528 family |
| f16 | unary 560 | `sqrt`, `reciprocal` | passes the 1e-3 contract |
| f16 | unary 560 (opt-in) | `exp`, `sin`, `cos` | only with `FLAGOS_S600OPS_F16_APPROX=1` |

That is **33 f32 ops** (13 from the legacy slot families + 20 elementwise
program families) and the f16 subset above. Everything else — `asin`, `acos`,
`atan`, `asinh`, `acosh`, `atanh`, `mish`, `fmod`, the f32-only program ops
for f16 (including f16 `div`), and any shape past the largest bucket — runs on
the reference and is reported in `S600OpsDispatcher.summary()`:

```
bpu s600ops: 56/56 on device (miss_shape=0 miss_op=0 miss_dtype=0 miss_param=0 disabled=0)
```

`miss_op` is an op with no s600 kernel, `miss_dtype` an op that has a kernel
only for another dtype, `miss_shape` a request wider than the largest bucket,
and `miss_param` a parameterised op called with a value its kernel cannot
express (see below).

The aten names in place include the inplace spellings `relu_`, `neg_`,
`sigmoid_`, `tanh_`, `abs_` and `add_`, `sub_`, `mul_`, `div_`; the inplace
impl computes the functional result and stores it back into the first operand.
A Python scalar in a binary op (`t * 2.0`, `t.add_(1.5)`) is materialised at
the tensor's shape only after the bucket lookup succeeds, so a shape miss
does not allocate a tensor-sized array.

### Parameterised ops

The eager launcher extracts each op's scalar parameter and hands it to the
dispatcher; a variant the s600 kernel does not implement is counted as
`miss_param` and runs on the reference, which implements it correctly.

| aten op | parameter | s600-ops kernel | non-default behaviour |
|---|---|---|---|
| `aten.leaky_relu` / `leaky_relu_` | `negative_slope` (default 0.01) | `s600_vpu_leaky_relu_make_n_slope` | runtime slope, any value on device |
| `aten.elu` | `alpha` (default 1.0) | `elu`, fixed alpha=1.0 | `miss_param` → reference |
| `aten.gelu` | `approximate` (default `"none"`) | `gelu`, fixed erf form | `"tanh"` → `miss_param` → reference |
| `aten.softplus` | `beta` (default 1.0), `threshold` (default 20.0) | `softplus`, fixed beta=1/threshold=20 | `miss_param` → reference |

`aten.pow.Tensor_Tensor` and `aten.pow.Tensor_Scalar` both map to the `pow`
kernel (a scalar exponent is materialised at the tensor's shape, like any
other scalar operand). `aten.remainder.Tensor` maps to `mod`, which is
**floor-mod** (the sign of the result follows the divisor, matching
`torch.remainder`). `torch.fmod` is a different function (truncating towards
zero), so `aten.fmod.Tensor` has its own reference entry and stays off the
device.

## Shapes are bucketed

The s600-ops VPU kernels are static-width: `s600_vpu_kernel_make_n()` picks the
smallest bucket at or above the request and builds the image for it. The
dispatcher does the same rounding `KernelLibrary` does — the request is
zero-padded to the bucket, the kernel runs over the full bucket, and the
result is cropped back to the requested shape. Every kernel is elementwise, so
padding lanes cannot affect the requested ones.

| family | buckets (elements) | source |
|---|---|---|
| f32 binary / unary 560 / unary 528 / 736 | 8 16 32 64 128 256 512 1024 | `s600_vpu_bucket_n()` |
| f32 elementwise program (20 ops) | 8 16 32 64 128 256 512 1024 | `s600_vpu_bucket_n()` |
| f16 binary | 16 32 64 128 256 512 1024 2048 | `s600_vpu_bucket_n()` |
| f16 unary 560 | 8 16 32 64 128 256 512 1024 | `s600_vpu_bucket_n()` |

A request wider than the largest bucket is a `miss_shape` and runs on the
reference. A request of zero elements also takes the reference (there is no
bucket below 8).

## Precision

The contract tested on the board is `torch.testing.assert_close` with
`rtol=1e-3, atol=1e-3` against a **CPU reference of the same dtype**, on
finite in-domain inputs.

* **f32**: every mapped op passes. Legacy families: binary/relu/neg are
  bit-exact and the rest are ≤ 1.1e-5 absolute. The 20 elementwise program
  ops measured against CPU f32 (1024 elements, `torch.randn`, domains noted):

  | op | max abs | op | max abs |
  |---|---:|---|---:|
  | log (|x|+0.05) | 7.3e-5 | gelu | 4.8e-7 |
  | sigmoid | 1.2e-7 | softplus | 1.7e-4 |
  | rsqrt (|x|+0.05) | 4.8e-7 | erf | 3.3e-7 |
  | abs | 0 | sinh (clamp ±3) | 9.5e-7 |
  | tanh | 1.8e-7 | cosh (clamp ±3) | 9.5e-7 |
  | silu/swish | 2.4e-7 | sign | 0 |
  | leaky_relu (slope 0.2) | 0 | ceil / floor / round | 0 |
  | elu | 6.0e-8 | tan (clamp ±1.2) | 2.2e-6 |
  | pow (|x|+0.05, |y|+0.5) | 6.1e-2 (rel 8.7e-5 at 699) | mod (remainder) | 0 |

* **f16 binary, derived relu/neg, sqrt, reciprocal**: pass the contract
  (binary and derived ops are bit-exact against CPU f16; `sqrt`/`reciprocal`
  round to within one f16 ulp).
* **f16 `exp`/`sin`/`cos`**: the f16 unary 560 kernel is accurate to a few
  1e-3 absolute, not to one f16 ulp. On random inputs it misses the 1e-3
  contract (measured: `sin`/`cos` wrong by up to ~3.5e-3 absolute, `exp` off
  by 2 ulp near 42). They are therefore **off by default** and run on the
  reference. `FLAGOS_S600OPS_F16_APPROX=1` opts in for throughput experiments,
  accepting the looser accuracy.

### Non-finite and out-of-domain inputs

The VPU kernels are fast-math implementations and do **not** follow IEEE for
NaN, ±Inf, or invalid domains; the backend does not guard against them (it
would need a scan of every tensor). Measured deviations from torch on the
board, so they are documented rather than silent:

* `ceil`/`floor`/`round` return `±2147483648` for `±Inf`/NaN instead of
  `±Inf`/NaN. On finite values they match torch bit-for-bit (half-to-even for
  `round`).
* `sign(NaN)` returns `1`; torch returns `0`.
* `log`/`sqrt`/`rsqrt` on negative inputs, `pow` with a negative base, and
  `div`/`mod`/`reciprocal` on a zero or NaN divisor produce saturating or
  otherwise non-IEEE values instead of NaN/Inf (e.g. `pow(-2, 2)` gives
  `Inf`). `sin`/`cos`/`tan` of `-Inf` give `Inf` instead of NaN.
* `NaN` input is not propagated by the unary program ops (`sigmoid`, `tanh`,
  `erf`, `sinh`, `cosh`, `exp`, ...): they return a finite value.
* Signed zero is not preserved by several kernels (`neg(-0.0)`, `sinh(-0.0)`
  and `round(-0.0)` return `+0.0`); numeric comparisons treat it as equal.

If a model depends on NaN/Inf propagation or invalid-domain semantics for a
particular op, that op should not be dispatched through s600ops (currently
there is no per-op disable switch; the whole backend is the switch).

## Data path: why `s600_run` and not `s600_run_ext`

`s600_run_ext` lets the caller supply BPU-accessible buffers, which would
avoid the input/output copies. It did not work with flagos device memory:

* flagos device tensors are `hbUCPMallocCached` allocations from the UCP
  allocator (`csrc/runtime/accelerator/bpu/memory.cc`).
* `s600_run_ext` resolves each buffer with `hb_bpu_mem_device_iova()` /
  `hb_bpu_mem_host_iova()`, which only know regions from `hb_bpu_mem_alloc`
  or `hb_bpu_mem_register`. Handing it a flagos tensor pointer on the board
  (1x128 `mul` f32, three tensors) returned `rc=0` with **garbage/NaN**
  output; libbpu printed `Can't get record bpu map` for every buffer, i.e.
  the patched device addresses were zero.
* Registering UCP memory through `hb_bpu_mem_register(phy, size)` would need
  the physical address, which the Torch-FL Python surface does not expose,
  and puts a second allocator registry in play; that is not a safe thing to
  add for a copy of a few kilobytes.

So each call uses the copy path: the request is packed (zero-padded) into a
bucket-sized host buffer, `s600_run` copies it into its cached BPU buffers,
and the result is copied back. The Python side still reads the input tensor
through the zero-copy `as_array()` view, and the output is written into a
freshly allocated flagos tensor by the dispatch wrapper, so ownership and
freeing stay with PyTorch. Inputs do not need to be padded at the tensor
level; only the internal bucket buffer is, which also avoids reading past the
end of a short tensor.

## Session cache and kernel lifetime

`s600_ctx` caches one open BPU core and the last prepared task/image. The C
cache is keyed on kernel *pointers*, so a kernel whose image buffer was freed
and whose address was reused would look like a cache hit and run the wrong
image. `S600OpsRuntime` keeps every kernel it builds alive for the lifetime of
the context, and the dispatcher caches by `(kind, op, bucket[, slope])` so
repeated calls of the same op/bucket reuse the prepared task. Alternating
different ops therefore rebuilds the task, which is the main performance
limitation of this first integration. Note that the 20 elementwise program
families use a larger image (`S600_VPU_IMAGE_LEN = 0x28000`, 160 KB) than the
legacy slot families (48 KB), so the keep-alive memory is ~160 KB per built
kernel (one per op/bucket actually used, plus one per distinct leaky_relu
slope).

## Measured on the board

Quiet S600, `FLAGOS_BPU_BACKEND=s600ops`, wall time per eager op including the
`torch` dispatch layer, the bucket copies and allocating the output flagos
tensor (200 iterations after 5 warm-ups, 1024 elements, `torch.randn` input):

| op | f32 us | f32 max abs | f16 us | f16 max abs |
|---|---:|---:|---:|---:|
| relu | 344.6 | 0 | 379.6 | 0 |
| neg | 346.3 | 0 | 363.5 | 0 |
| exp | 349.6 | 1.1e-5 | 95.1 (ref) | 0 |
| sin | 348.6 | 4.1e-7 | 102.9 (ref) | 0 |
| cos | 348.9 | 4.2e-7 | 104.9 (ref) | 0 |
| sqrt | 351.4 | 1.2e-7 | 341.0 | 9.8e-4 |
| reciprocal | 349.4 | 9.5e-7 | 342.2 | 9.8e-4 |
| add/sub/mul/max/min | 372–378 | 0 | 361–369 | 0 |
| div | 387.7 | 3.8e-6 | 107.6 (ref) | 0 |
| mul by scalar 2.0 | 372.0 | 0 | 365.9 | 0 |

`(ref)` marks the deliberate reference fallbacks (f16 exp/sin/cos/div); they
are cheaper than a device submission at this size. For comparison a CPU
`torch.sin` on the same 1024 elements takes ~8.7 us: at these small widths the
s600ops path is dominated by the fixed BPU submission (~0.16 ms kernel plus
copies/allocation), so this backend is about running without hbdk4 and keeping
f32/f16 on the VPU, not about throughput at 1 K elements.

The 20 elementwise program ops were measured the same way (f32, 1024 elements,
100 iterations after 3 warm-ups; `fmod` is the reference-only control):

| op | us | max abs | op | us | max abs |
|---|---:|---:|---|---:|---:|
| log | 449.8 | 7.3e-5 | sinh | 346.5 | 9.5e-7 |
| sigmoid | 373.2 | 1.2e-7 | cosh | 345.1 | 9.5e-7 |
| rsqrt | 373.9 | 4.8e-7 | sign | 375.1 | 0 |
| abs | 377.5 | 0 | reciprocal | 343.9 | 1.9e-6 |
| tanh | 385.2 | 1.8e-7 | ceil | 357.5 | 0 |
| silu | 386.5 | 2.4e-7 | floor | 358.1 | 0 |
| leaky_relu (0.2) | 393.9 | 0 | round | 346.2 | 0 |
| elu | 408.9 | 6.0e-8 | tan | 345.2 | 2.2e-6 |
| gelu | 480.0 | 4.8e-7 | pow | 444.7 | 6.1e-2 |
| softplus | 458.6 | 1.7e-4 | remainder | 389.0 | 0 |
| erf | 437.7 | 3.3e-7 | fmod (ref) | 107.4 | 0 |

A 7-op elementwise chain over 1024 elements (add, mul, relu, neg, exp, add,
div) takes 7.58 ms/forward and matches the CPU chain to 6e-8 max abs. Each op
is a different kernel, so every step also rebuilds the s600-ops task;
repeated calls of one op are ~0.34 ms. A small f32 MLP
(4x64 -> 128 -> 128 -> 16) takes 2.19 ms/forward and is bit-identical to the
CPU result. The test suite (`test_s600ops_dispatch.py`,
`test_s600ops_device.py`, `test_s600ops_register.py`) passed 150/150 on the
board.

## Testing

Unit tests with a fake runtime (no board needed, though the directory is
gated to BPU builds):

```sh
pytest tests/unit/bpu/test_s600ops_dispatch.py
```

On the board, with `libs600ops.so` built:

```sh
pytest tests/unit/bpu/test_s600ops_device.py \
       tests/unit/bpu/test_s600ops_register.py
```

`test_s600ops_device.py` drives the dispatcher on NumPy views for every mapped
op (33 f32 ops, including the 20 program families), both dtypes,
small/non-power-of-two/full-bucket shapes, over-bucket fallback, scalars,
parameterised ops (`leaky_relu` slopes, non-default `elu`/`gelu`/`softplus`
fallbacks), `remainder` vs `fmod`, non-contiguous inputs and 0-dim tensors.
`test_s600ops_register.py` runs the public `FLAGOS_BPU_BACKEND=s600ops` path
in a subprocess, checks device tensors for all 21 program ops, the f16 subset,
inplace and chained ops plus a small MLP, asserts no `hbdk`/`hbm` module was
imported, and checks that the default configuration (nothing set) still
installs no eager backend. When a CPU is shared with another BPU user, wrap
the board commands in whatever lock the bench uses, e.g. `/tmp/bpu_lock.sh
<cmd>`.

Latest board run (s600-ops `7bfd8e6`, S600): `33 + 226 + 2 = 261` tests
passed.
