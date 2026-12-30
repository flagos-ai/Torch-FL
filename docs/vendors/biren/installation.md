# Biren SUPA

The Biren backend runs with stock CPU PyTorch. The OpenI validation environment
used Linux x86_64, Python 3.10, PyTorch `2.10.0+cpu`, driver 1.10.0 and the
`1.9.0.0.rc1` SDK with `libsupa-runtime.so.1.9.0` and `libsublas.so.1.5.0`.
Use an environment where `torch_br` and other plugins leave PrivateUse1 free.

## Build and install

Install the [source build prerequisites](../../getting-started/installation.md)
and the Biren SDK. The default `SUPA_HOME` contains `include/supa_runtime.h`
and `lib/libsupa-runtime.so`. With vendor kernels enabled
(`FLAGOS_BUILD_VENDOR=ON`, the default), the SDK must also provide the sibling
`sublas`, `sudnn-eager` and `sulib` directories with their headers and
libraries, plus the sibling `brcc/bin` device compiler and
`brcc/lib/libBirenAs.so.1`. Set `SUBLAS_HOME`, `SUDNN_EAGER_HOME` and
`SULIB_HOME` if those components are installed elsewhere.
A `FLAGOS_BUILD_VENDOR=OFF` build needs only the SUPA runtime.

Run these commands from the repository root on the build machine. Set
`FLAGOS_SDK_VERSION` only after checking the installed SDK. The example checks
the versioned directory used by the OpenI image.

```bash
export FLAGOS_ACCELERATOR=biren
export SUPA_HOME="${SUPA_HOME:-/usr/local/birensupa/sdk/latest/supa}"
sdk=$(basename "$(dirname "$(readlink -f "$SUPA_HOME")")")
test "$sdk" = 1.9.0.0.rc1 || exit 1
wheel_dir=$(mktemp -d)
FLAGOS_SDK_VERSION="$sdk" python -m pip wheel . --no-deps --no-build-isolation -w "$wheel_dir"
python scripts/tools/torch-fl-preflight --wheel "$wheel_dir"/torch_fl-*.whl \
  --platform biren --sdk-version "$sdk" --check-build-env
python -m pip install --no-deps "$wheel_dir"/torch_fl-*.whl
```

## Verify the installed wheel

Start Python outside the source checkout. Set `FLAGOS_LOG=dispatch,fallback`
before starting Python to inspect operator selection. The probes enable strict
routes before the first check and disable them after the last.

```python
import torch
import torch.nn.functional
import torch_fl

torch.ops.flagos.strict_host_routes(True)
x = torch.tensor([[1., -2.], [3., 4.]], dtype=torch.float16)
a = x.to("flagos:0")
torch.testing.assert_close(a.cpu(), x)
torch.testing.assert_close(a.neg().cpu(), x.neg())
torch.testing.assert_close(torch.mm(a, a).cpu(), torch.mm(x, x))
torch.testing.assert_close(torch.bmm(a[None], a[None]).cpu(), torch.bmm(x[None], x[None]))
torch.testing.assert_close(torch.addmm(a, a, a).cpu(), torch.addmm(x, x, x))
torch.testing.assert_close(torch.add(a, a).cpu(), torch.add(x, x))
torch.testing.assert_close(torch.mul(a, a).cpu(), torch.mul(x, x))
y = torch.tensor([[1., -2., 0.5], [3., 4., -1.]], dtype=torch.float32)
b = y.to("flagos:0")
torch.testing.assert_close(
    torch.softmax(b, dim=-1).cpu(), torch.softmax(y, dim=-1),
    rtol=3e-5, atol=3e-5)
torch.testing.assert_close(
    torch.nn.functional.gelu(b).cpu(), torch.nn.functional.gelu(y),
    rtol=3e-5, atol=3e-5)
torch.testing.assert_close(
    torch.layer_norm(b, (3,)).cpu(), torch.layer_norm(y, (3,)),
    rtol=3e-5, atol=3e-5)
for dtype, tol in (
    (torch.float32, 3e-5), (torch.bfloat16, 2e-2), (torch.float16, 2e-3)
):
    ref = y.to(dtype).detach().requires_grad_()
    dev = ref.detach().to("flagos:0").requires_grad_()
    grad = torch.ones_like(ref)
    for op in (torch.sigmoid, torch.tanh, torch.nn.functional.silu):
        actual, expected = op(dev), op(ref)
        torch.testing.assert_close(actual.cpu(), expected, rtol=tol, atol=tol)
        (dx,) = torch.autograd.grad(actual, dev, grad.to(dev.device))
        (dx_ref,) = torch.autograd.grad(expected, ref, grad)
        torch.testing.assert_close(
            dx.cpu(), dx_ref, rtol=tol, atol=tol)
torch.ops.flagos.strict_host_routes(False)
```

These checks use the functional overloads.

## Streams

`torch.flagos.Stream()` borrows a SUPA queue from a pool of up to 32 queues
per device and supported priority. The pool creates queues on demand and
reuses them in rotation. The default stream is separate. Streams created
directly with the C API remain caller-owned and require `StreamDestroy`.

## Operator paths

The generator provides fifteen functional (out-of-place) routes. The first
nine are `neg`, `mm`, `bmm`, `addmm`, `add.Tensor`, `mul.Tensor`, `_softmax`,
`gelu` and `native_layer_norm`. It maps `neg` to `sublasSscal`, `mm` to
`sublasSgemm` and `bmm` to `sublasSgemmStridedBatched`. The suBLAS wrappers
allocate fresh output tensors and bind the suBLAS handle to the current SUPA
stream. The matrix routines swap row-major operands and use transpose flags for
dense transposed inputs. suBLAS receives FP32 pointers and needs no
caller-managed workspace. The `_softmax`, `gelu` and `native_layer_norm` routes
use generated SUPA kernels on the current SUPA stream. They back the functional
`torch.softmax`, `torch.nn.functional.gelu` and `torch.layer_norm` calls. The
remaining six routes use suDNN Eager for `sigmoid`, `tanh`, `silu`,
`sigmoid_backward`, `tanh_backward` and `silu_backward`.

All fifteen routes support Half, BFloat16 and Float inputs.
FP16 and BF16 inputs are converted to FP32 on the device and the result is
converted back to the input dtype on the same stream. These kernels compute in
FP32, with no implication about hardware limits. Float inputs compute in FP32.
For `addmm`, alpha is applied to the product and beta to the broadcast bias in
FP32 before conversion to the input dtype. These operations use extra device
memory for the FP32 tensors.

suDNN Eager 1.8 rejects direct Half activation calls. Its BFloat16 forward
rounding can affect SiLU values and the gradients computed from saved sigmoid
and tanh outputs. The device casts round the FP32 results to nearest even.
The wrappers clear the output buffer before each call because the library
can read it even when beta is zero.

The backward routes take an upstream gradient and a saved tensor of the
same dtype. Sigmoid and tanh use the forward output. SiLU uses the original
input. Mixed dtypes can fall back to the CPU.

The generated routes cover only functional out-of-place calls. Direct
`out=` forms, in-place variants, other backward kernels, ReLU and
`native_batch_norm` have no generated Biren route.
These cases can fall back to the CPU, as can other dtypes and unregistered
numerical operations. These routes are experimental. The Biren build has no
FlagGems, Native Host, or distributed backend.

After changing the templates, run `python scripts/codegen/codegen_biren.py`
followed by `python scripts/codegen/gen_vendor_confs.py`. Run both again
with `--check` to verify the generated files.
