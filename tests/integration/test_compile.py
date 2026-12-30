# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Integration tests for torch.compile on flagos device.

Tests basic compilation, fusion gains, and FlagTree detection.
"""

import importlib.util
import os
import sys

import pytest
import torch_fl
import torch

from torch_fl import _platform
from torch_fl._build_config import ACCELERATOR


# Compiled-vs-eager tolerance for this device. TsingMicro's FlagGems matmul
# accumulates at reduced precision (TF32-like): a compiled `nn.Linear`
# schedules `mm` + a bias add, while eager hits `addmm`, which is exact here.
# Comparing the two at CUDA's 1e-4 reports that ~1e-3 relative difference as a
# failure on the one platform that runs this file natively. The measurement is
# recorded in the TsingMicro section below; use the same device tolerance for
# the shared tests rather than narrowing what they assert.
COMPILE_RTOL = 1e-3 if ACCELERATOR == "tsingmicro" else 1e-4
COMPILE_ATOL = 1e-2 if ACCELERATOR == "tsingmicro" else 1e-4


# Skip all tests if torch.compile not available (torch < 2.0)
try:
    import torch._dynamo

    HAS_COMPILE = True
except ImportError:
    HAS_COMPILE = False

# Inductor needs a Triton to generate kernels with. The GCU CI image ships
# neither stock Triton nor Enflame's triton_gcu, so the compile tests have to
# skip there rather than fail with TritonMissing.
HAS_TRITON = importlib.util.find_spec("triton") is not None

pytestmark = pytest.mark.skipif(
    not HAS_COMPILE, reason="torch.compile not available (torch < 2.0)"
)

# flagos tensors report either name depending on how the device was spelled.
FLAGOS_DEVICE_TYPES = ("privateuseone", "flagos")


def assert_on_flagos(tensor, what="output"):
    """The graph is compiled *on* flagos, so results must come back on flagos.

    A cuda round trip would both cost a copy per call and produce stream-less
    autograd nodes (see torch_fl/compile/inductor_backend.py), so this is a
    load-bearing assertion, not a smoke check. Native MUSA kernels are
    asynchronous, so drain the shared default stream before comparing results.
    """
    assert tensor.device.type in FLAGOS_DEVICE_TYPES, (
        f"{what} landed on {tensor.device}, expected flagos"
    )
    if tensor.device.type in FLAGOS_DEVICE_TYPES and torch_fl.flagos.is_available():
        torch_fl.flagos.synchronize()


@pytest.fixture
def device():
    """Flagos device for testing."""
    if torch_fl.flagos.device_count() == 0:
        pytest.skip("No flagos devices available")
    return "flagos:0"


class SimpleModel(torch.nn.Module):
    """Simple model with fusible ops."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(128, 128)

    def forward(self, x):
        x = self.linear(x)
        x = torch.relu(x)
        x = x * 2.0
        x = x + 1.0
        return x


class MatMulModel(torch.nn.Module):
    """Model with matrix multiplications."""

    def __init__(self):
        super().__init__()

    def forward(self, a, b):
        c = torch.mm(a, b)
        d = torch.mm(c, b.t())
        return d + 1.0


def test_compile_backend_registered():
    """Test that 'flagos' backend is registered with dynamo."""
    import torch._dynamo

    # Check backend is in registry
    backends = torch._dynamo.list_backends()
    assert "flagos" in backends, (
        f"'flagos' backend not registered. Available: {backends}"
    )


def test_basic_compile(device):
    """Test basic torch.compile with flagos backend."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device)

    # Compile with flagos backend
    compiled_model = torch.compile(model, backend="flagos")

    # Run compiled model
    output = compiled_model(x)

    # Verify output shape and device. The graph is compiled *on* flagos (no
    # cuda round trip), so the result must come back on flagos.
    assert output.shape == (32, 128)
    assert_on_flagos(output)

    # Compare with eager mode
    eager_output = model(x)
    torch.testing.assert_close(
        output, eager_output, rtol=COMPILE_RTOL, atol=COMPILE_ATOL
    )


def test_compile_vs_eager_correctness(device):
    """Test numerical correctness of compiled vs eager execution."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = MatMulModel().to(device)
    a = torch.randn(64, 64, device=device)
    b = torch.randn(64, 64, device=device)

    # Eager mode
    eager_output = model(a, b)

    # Compiled mode
    compiled_model = torch.compile(model, backend="flagos")
    compiled_output = compiled_model(a, b)

    assert_on_flagos(compiled_output)

    # Should be numerically identical (or very close)
    torch.testing.assert_close(compiled_output, eager_output, rtol=1e-4, atol=1e-4)


def test_compile_with_max_autotune(device):
    """Test torch.compile with max-autotune mode."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device)

    # Compile with max-autotune (aggressive fusion)
    compiled_model = torch.compile(model, backend="flagos", mode="max-autotune")

    output = compiled_model(x)
    eager_output = model(x)

    assert_on_flagos(output)
    torch.testing.assert_close(
        output, eager_output, rtol=COMPILE_RTOL, atol=COMPILE_ATOL
    )


@pytest.mark.skipif(
    torch_fl._build_accelerator() != "metax",
    reason="MetaX compatibility event regression",
)
@pytest.mark.parametrize("explicit_stream", [False, True], ids=["implicit", "explicit"])
def test_metax_inductor_event_uses_real_stream(device, explicit_stream):
    """Inductor timing events must not record on the raw-stream-only shim."""
    assert torch.cuda.Event is torch.flagos.Event

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    if hasattr(torch_fl._C, "_get_native_current_raw_stream"):
        side = torch.Stream(device=device)
    else:
        side = torch.cuda.Stream()
    with torch.flagos.stream(side):
        stream = side if explicit_stream else None
        start.record(stream)
        output = torch.ones(4096, device=device) + 1
        end.record(stream)
    torch.flagos.current_stream().wait_event(end)
    end.synchronize()

    assert_on_flagos(output)
    assert start.elapsed_time(end) >= 0


metax_only = pytest.mark.skipif(
    torch_fl._build_accelerator() != "metax",
    reason="MetaX build required",
)


@metax_only
def test_metax_compiled_bf16_intermediate_rounding(device):
    def residual(x):
        return (x + 0.002) - x

    x = torch.ones(256, device=device, dtype=torch.bfloat16)
    compiled = torch.compile(residual, backend="flagos", fullgraph=True)
    actual = compiled(x)
    assert_on_flagos(actual)
    torch.testing.assert_close(actual.cpu(), residual(x.cpu()), rtol=0, atol=0)


@metax_only
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "strided"])
def test_metax_compiled_sdpa_transpose(device, shared):
    """Reuse compiled attention across sequence lengths without losing layout."""

    def attention(q, k, v):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).contiguous()

    compiled = torch.compile(attention, backend="flagos", fullgraph=True)
    generator = torch.Generator().manual_seed(662)
    for length in (280, 246, 280):
        if shared:
            q = torch.randn(
                1, 16, length, 64, generator=generator, dtype=torch.bfloat16
            )
            inputs = (q.to(device),) * 3
            host = (q,) * 3
        else:
            packed = torch.randn(
                1, length, 3, 16, 64, generator=generator, dtype=torch.bfloat16
            )
            inputs = packed.to(device).transpose(1, 3).unbind(2)
            host = packed.transpose(1, 3).unbind(2)
            assert all(not t.is_contiguous() for t in inputs)

        expected = attention(*(t.float() for t in host))
        eager = attention(*inputs)
        actual = compiled(*inputs)
        assert_on_flagos(actual)
        assert actual.device == inputs[0].device
        assert actual.dtype == torch.bfloat16
        assert actual.is_contiguous()
        result = actual.cpu()
        torch.testing.assert_close(result.float(), expected, rtol=0.01, atol=0.003)
        torch.testing.assert_close(result, eager.cpu(), rtol=0.02, atol=0.016)


@metax_only
def test_metax_compiled_bf16_rotary_parts(device):
    from tests.integration.common._rotary import check_rotary_parts, rotary_parts

    compiled = torch.compile(rotary_parts, backend="flagos", fullgraph=True)
    for length in (237, 242, 237):
        check_rotary_parts(compiled, length, device)


@metax_only
def test_metax_rotary_cat_scope(device):
    from torch.fx.experimental.proxy_tensor import make_fx

    from torch_fl.compile.metax_lowering import MetaXPrecisionPass, _rotary_cat

    # A 32-wide tile can hide the bad broadcast. Check the chosen lowering
    # independently of the tile selected by the autotuner.
    def uses_rotary_cat(fn, x):
        graph = make_fx(fn)(x, x.clone()).graph
        MetaXPrecisionPass()(graph)
        return any(node.target is _rotary_cat for node in graph.nodes)

    def rotate(x, other):
        return torch.cat((-x[..., 32:], x[..., :32]), dim=-1)

    x = torch.ones(1, 2, 1, 64, device=device, dtype=torch.bfloat16)
    assert uses_rotary_cat(rotate, x)
    assert not uses_rotary_cat(rotate, x.float())
    assert not uses_rotary_cat(rotate, x.cpu())
    for excluded in (
        lambda x, y: torch.cat((-x[..., 32:], y[..., :32]), dim=-1),
        lambda x, y: torch.cat((-x[..., 32:], x[..., :31]), dim=-1),
        lambda x, y: torch.cat((-x[..., 32:], x[..., :32]), dim=0),
        lambda x, y: torch.cat((x[..., 32:], x[..., :32]), dim=-1),
    ):
        assert not uses_rotary_cat(excluded, x)


@metax_only
def test_metax_compiled_patch_projection_bias(device):
    from tests.integration.common._patch_projection import bf16_patch_projection

    def project(x, w, b):
        return torch.nn.functional.conv3d(x, w, b, stride=(2, 16, 16))

    compiled = torch.compile(project, backend="flagos", fullgraph=True)
    for count in (2, 5):
        args, expected = bf16_patch_projection(count, device)
        result = compiled(*args)
        assert_on_flagos(result)
        assert result.device == args[0].device
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(result.cpu(), project(*args).cpu(), rtol=0, atol=0)


@metax_only
def test_metax_dynamic_tiling_options(monkeypatch):
    from torch._inductor import config
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch_fl.compile.inductor_backend import flagos_compile_backend

    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    key = "triton.coalesce_tiling_analysis"
    original = config.triton.coalesce_tiling_analysis
    captured = []

    def capture(graph, inputs, *, config_patches):
        captured.append(config_patches)
        return graph.forward

    monkeypatch.setattr("torch._inductor.compile_fx.compile_fx", capture)
    symbol = ShapeEnv().create_unbacked_symint()
    flagos_compile_backend(gm, [torch.ones(1)])
    flagos_compile_backend(gm, [symbol])
    flagos_compile_backend(gm, [symbol], options={key: True})
    flagos_compile_backend(gm, [torch.ones(1)], dynamic=True)
    default = None if _platform.build_info().native_hosts else False
    assert [patch.get(key) for patch in captured] == [None, default, True, default]
    assert config.triton.coalesce_tiling_analysis is original


@metax_only
def test_metax_patch_projection_preserves_compiler_options():
    from torch._inductor import config

    from torch_fl.compile.metax_lowering import configure_metax_precision

    graph = torch.fx.Graph()
    args = [graph.placeholder(name) for name in ("x", "w", "b")]
    graph.output(graph.call_function(torch.conv3d, tuple(args)))
    gm = torch.fx.GraphModule({}, graph)

    disabled = {"emulate_precision_casts": False}
    configure_metax_precision(gm, disabled)
    assert "post_grad_custom_post_pass" not in disabled
    custom = {"emulate_precision_casts": True, "post_grad_custom_post_pass": None}
    configure_metax_precision(gm, custom)
    assert custom["post_grad_custom_post_pass"] is None

    defaults = {"emulate_precision_casts": True}
    with config.patch(post_grad_custom_post_pass=lambda graph: None):
        configure_metax_precision(gm, defaults)
        assert "post_grad_custom_post_pass" not in defaults
    configure_metax_precision(gm, defaults)
    assert defaults["post_grad_custom_post_pass"].uuid()


@metax_only
def test_metax_compiled_vision_segment_lengths(device):
    def lengths(grid):
        areas = grid[:, 1] * grid[:, 2]
        return torch.repeat_interleave(areas, grid[:, 0]).cumsum(0)

    compiled = torch.compile(lengths, backend="flagos")
    for grid in ([[1, 12, 28], [1, 12, 26]], [[2, 4, 6], [1, 8, 8]]):
        host = torch.tensor(grid)
        output = compiled(host.to(device))
        assert_on_flagos(output)
        torch.testing.assert_close(output.cpu(), lengths(host))


@metax_only
def test_metax_stream_shim_supports_event_ordering(device):
    """The stream shim must carry the event API, not just a raw handle.

    Inductor's cudagraph manager runs
    ``torch.cuda.Stream().wait_stream(torch.cuda.current_stream())``, and
    ``wait_stream`` is ``self.wait_event(stream.record_event())`` -- so a shim
    without ``record_event`` made torch.compile die with AttributeError before it
    could run a single kernel (issue #157).
    """
    current = torch.cuda.current_stream()

    # The launcher contract the shim exists for in the first place.
    from torch_fl.flagos._streams import get_raw_stream

    assert current.cuda_stream == get_raw_stream()
    assert current.device == torch.device("cuda", torch_fl.flagos.current_device())

    # The exact call from the traceback.
    torch.cuda.Stream().wait_stream(current)

    event = current.record_event()
    assert isinstance(event, torch.cuda.Event)
    event.synchronize()
    assert event.query()

    # An explicitly supplied event must be the one returned, as on a real Stream.
    provided = torch.cuda.Event()
    assert current.record_event(provided) is provided

    current.wait_event(event)
    assert isinstance(current.query(), bool)
    current.synchronize()

    output = torch.ones(1024, device=device) + 1
    assert_on_flagos(output)


@metax_only
def test_metax_cuda_stream_context_restores_current_stream():
    previous = torch.cuda.current_stream().cuda_stream
    side = torch.cuda.Stream()
    assert side.cuda_stream != previous
    with torch.cuda.stream(side):
        assert torch.cuda.current_stream().cuda_stream == side.cuda_stream
    assert torch.cuda.current_stream().cuda_stream == previous


@metax_only
@pytest.mark.multi_device
def test_metax_cuda_stream_context_on_second_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two MetaX devices")
    previous = torch.cuda.current_device()
    with torch.cuda.device(1):
        assert torch.cuda.current_stream().device.index == 1
        assert torch.cuda.default_stream().device.index == 1
        assert torch.cuda.current_stream(0).device.index == 0
        saved = torch.cuda.current_stream().cuda_stream
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            assert torch.cuda.current_stream().cuda_stream == side.cuda_stream
        assert torch.cuda.current_stream().cuda_stream == saved
        assert torch.cuda.current_device() == 1
    assert torch.cuda.current_device() == previous


@metax_only
def test_metax_stream_context_selects_capture_stream(device):
    """Launch stream queries follow the selected stream and restore the default."""
    index = torch_fl.flagos.current_device()
    default_raw = torch._C._cuda_getCurrentRawStream(index)
    if hasattr(torch_fl._C, "_get_native_current_raw_stream"):
        side = torch.Stream(device=device)
        scope = torch_fl.flagos.stream(side)
        expected = side.stream_id
        assert expected != default_raw
    else:
        side = torch.cuda.Stream()
        scope = torch.cuda.stream(side)
        expected = side.cuda_stream

    with scope:
        assert torch.cuda.current_stream().cuda_stream == expected
        assert torch._C._cuda_getCurrentRawStream(side.device_index) == expected
        output = torch.ones(1024, device=device) + 1

    assert torch._C._cuda_getCurrentRawStream(index) == default_raw
    assert_on_flagos(output)


@metax_only
def test_metax_inductor_launches_on_the_selected_native_stream(device, monkeypatch):
    """A fused Inductor kernel consumes eager work on a non-default stream."""
    from torch._inductor.utils import run_and_get_code

    from torch_fl import _build_config
    from torch_fl.compile.device_interface import FlagOSDeviceInterface
    from torch_fl.flagos import _streams

    if getattr(_build_config, "NATIVE_HOSTS", False):
        pytest.skip("Requires the standard MetaX wheel")

    cpu = torch.linspace(-1.0, 1.0, 2048)
    value = cpu.to(device)
    side = torch.Stream(device=device)
    get_raw_stream = _streams.get_raw_stream
    default = get_raw_stream(device)
    assert side.stream_id != default

    def fused(x):
        return x.square() * 1.25 + 0.5

    launches = []

    def record_stream(index):
        handle = get_raw_stream(index)
        launches.append(handle)
        return handle

    # Exercise one launch configuration and capture the generated wrapper.
    compiled = torch.compile(
        fused,
        backend="flagos",
        fullgraph=True,
        options={
            "triton.autotune_pointwise": False,
            "max_autotune": False,
            "max_autotune_pointwise": False,
            "fx_graph_cache": False,
        },
    )
    with torch_fl.flagos.stream(side), torch.no_grad():
        assert torch_fl.flagos.current_stream(device).cuda_stream == side.stream_id
        assert FlagOSDeviceInterface.get_raw_stream(side.device_index) == side.stream_id
        eager = value + 0.25
        with monkeypatch.context() as patch:
            patch.setattr(_streams, "get_raw_stream", record_stream)
            result, code = run_and_get_code(compiled, eager)
        actual = torch.cos(result)

    assert get_raw_stream(device) == default
    assert launches and set(launches) == {side.stream_id}
    assert any("get_raw_stream(" in source for source in code)
    side.synchronize()
    torch.testing.assert_close(actual.cpu(), torch.cos(fused(cpu + 0.25)))


def test_inductor_benchmark_accepts_triton_backend_name():
    """The Triton backend name must not reach torch.device() as a device type.

    DeviceProperties reports the *Triton* backend name (``maca`` on MetaX) so
    triton picks the right backend, but inductor forwards that same string to its
    benchmarker as a torch device. ``maca`` is not one, so autotuning died with
    "Expected one of cpu, cuda, ... device string: maca". The vendor MetaX torch
    patches this in-tree; the official CPU wheel we ship against does not, so
    torch_fl maps it back to cuda (same physical GPU).
    """
    from torch._inductor.runtime import benchmarking

    from torch_fl.compile.device_interface import (
        _triton_backend,
        register_flagos_device_interface,
    )

    register_flagos_device_interface()
    device_type, _ = _triton_backend()

    if device_type == "cuda":
        pytest.skip("triton backend name is already a valid torch device type")

    # The name inductor would hand over is normally not a torch device at all
    # (``maca``). Two builds are exceptions. On native MUSA it parses because
    # torch_fl's FLAGOS_ALIAS_CUDA mode deliberately aliases the ``musa``
    # spelling onto flagos. On Hygon DCU it parses as a genuine, distinct device
    # type: DAS PyTorch is a HIP build, so ``hip`` is a device type of its own
    # (measured: ``torch.device("hip").type == "hip"``, while privateuse1 is
    # ``flagos``). Either way the name is not the device the tensors live on, so
    # what matters is that benchmark() translates it -- asserted below.
    try:
        aliased_to = torch.device(device_type)
    except RuntimeError as exc:
        assert "device type at start of device string" in str(exc)
    else:
        assert aliased_to.type in (
            torch._C._get_privateuse1_backend_name(),
            device_type,
        )

    # Either way, benchmark() must translate the name rather than pass it through.
    assert benchmarking.Benchmarker.benchmark._flagos_patched

    recorded = {}

    def fake_gpu_benchmark(self, _callable, **kwargs):
        recorded["ran"] = True
        return 0.0

    original = benchmarking.Benchmarker.benchmark_gpu
    benchmarking.Benchmarker.benchmark_gpu = fake_gpu_benchmark
    try:
        benchmarking.Benchmarker().benchmark(lambda: None, device=device_type)
    finally:
        benchmarking.Benchmarker.benchmark_gpu = original

    assert recorded.get("ran"), "benchmark() did not reach the GPU implementation"


def test_compile_multiple_inputs(device):
    """Test compilation with multiple input tensors."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = MatMulModel().to(device)
    a = torch.randn(32, 32, device=device)
    b = torch.randn(32, 32, device=device)

    compiled_model = torch.compile(model, backend="flagos")

    output = compiled_model(a, b)
    eager_output = model(a, b)

    assert_on_flagos(output)
    torch.testing.assert_close(output, eager_output, rtol=1e-4, atol=1e-4)


def test_compile_backward(device):
    """Test that compiled model supports backward pass."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)

    compiled_model = torch.compile(model, backend="flagos")

    # Forward + backward
    output = compiled_model(x)
    loss = output.sum()
    loss.backward()

    # Check gradients exist. The gradient staying on flagos is what proves the
    # backward graph was never rewritten to cuda -- that rewrite produced
    # stream-less autograd nodes and tripped engine.cpp's stream assertion.
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert_on_flagos(x.grad, "gradient")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_compile_dtypes(device, dtype):
    """Test compilation with different dtypes."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = SimpleModel().to(device).to(dtype)
    x = torch.randn(32, 128, device=device, dtype=dtype)

    compiled_model = torch.compile(model, backend="flagos")
    output = compiled_model(x)

    assert output.dtype == dtype
    assert_on_flagos(output)

    eager_output = model(x)
    # Float16 has lower precision
    if dtype == torch.float16:
        rtol = atol = 1e-2
    else:
        rtol, atol = COMPILE_RTOL, COMPILE_ATOL
    torch.testing.assert_close(output, eager_output, rtol=rtol, atol=atol)


def test_compile_recompile(device):
    """Test that recompiling doesn't break."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device)

    # First compilation
    compiled_model = torch.compile(model, backend="flagos")
    output1 = compiled_model(x)

    # Reset dynamo cache and recompile
    torch._dynamo.reset()
    compiled_model2 = torch.compile(model, backend="flagos")
    output2 = compiled_model2(x)

    torch.testing.assert_close(output1, output2, rtol=1e-6, atol=1e-6)


def test_fake_tensor_detach(device):
    """detach must not re-dispatch to itself under FakeTensorMode.

    The generated CUDA kernel used to call ``at::detach(self)``, which is
    registered on PrivateUse1 too and so dispatched straight back into itself.
    In eager, ``DeviceBoxingGuard``'s device rewrite masked the recursion; under
    FakeTensorMode it cannot, because the Python dispatch key sits above the
    backend key -- rewriting metadata does not change where dispatch goes. The
    kernel now calls ``at::native::detach``. Dynamo traces every ``nn.Linear``
    through detach, so a regression here is a stack-overflow crash, not a
    failure.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.randn(32, 128, device=device)
        d = x.detach()
        assert d.shape == x.shape
        assert d.device.type == x.device.type
        assert not d.requires_grad


def test_fake_tensor_linear(device):
    """F.linear under FakeTensorMode -- the shape dynamo actually traces.

    nn.Linear goes through detach internally; this is the end-to-end form of
    test_fake_tensor_detach and the exact call that used to segfault at trace
    time. Parameters are built inside the mode rather than by moving a module
    into it (nn.Module._apply cannot swap real params for fake ones).
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        weight = torch.nn.Parameter(torch.randn(64, 128, device=device))
        bias = torch.nn.Parameter(torch.randn(64, device=device))
        x = torch.randn(32, 128, device=device)
        out = torch.nn.functional.linear(x, weight, bias)
        assert out.shape == (32, 64)
        assert out.device.type == x.device.type


class NormalizedModel(torch.nn.Module):
    """Matmul + normalization, the reduction shape a transformer block hits.

    Exercises a different codegen path from SimpleModel: layer_norm lowers to a
    Triton reduction kernel, where `dynamic_scale_rblock` and the autotuner's
    per-config benchmarking come into play.
    """

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(64)

    def forward(self, a, b):
        return self.norm(torch.mm(a, b))


# --- TsingMicro ------------------------------------------------------------
#
# TsingMicro is FlagGems-primary on a wheel that pairs with a CPU-only torch, so
# there is no CUDA runtime behind torch.flagos: device properties, raw streams
# and generated device snippets all have to come from the TX runtime. Its
# FlagTree backend names the target "txda" and registers the package under
# "tsingmicro". These tests assert the TX profile is what a flagos compile
# actually uses, rather than the CUDA one silently answering, and are marked so
# a box without TX hardware does not report them as passing.


tsingmicro_only = pytest.mark.skipif(
    ACCELERATOR != "tsingmicro",
    reason="TsingMicro build required",
)

# TsingMicro's matmul is not bit-accurate against a float32 CPU reference: a
# single 1x128 . 128x1 dot differs by ~1.6e-3, which is the TF32-signature
# reduced-precision accumulation its FlagGems `mm` kernel does. Eager nn.Linear
# happens to hit `addmm` (exact here) while inductor schedules `mm` + a bias add,
# so a compiled Linear inherits the reduced precision the eager path avoided.
# Measured at ~7e-4 relative on |out| ~ 2, and ~1e-3 across shapes. Elementwise
# fusion is bit-exact. This tolerance is the device's, not the compile path's.
TSM_ATOL = 1e-2
TSM_RTOL = 1e-3


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_profile_selected():
    """A flagos build on TsingMicro must not present itself as CUDA-like."""
    from torch_fl.compile.platform_profile import platform_profile

    profile = platform_profile()
    assert not profile.is_cuda_like
    assert profile.triton_device_type == "txda"
    assert profile.triton_backend_key == "tsingmicro"


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_triton_backend_present():
    """The toolchain probe must find the vendor backend, not fail silently."""
    import triton.backends

    assert "tsingmicro" in triton.backends.backends


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_raw_stream_is_the_eager_stream():
    """Compiled kernels must launch on the queue the eager kernels use.

    There is one default queue per device (handle 0). If the generated code
    resolved a different stream, a compiled kernel and the FlagGems op producing
    its input would not be ordered against each other -- a wrong answer rather
    than an error.
    """
    from torch_fl import flagos
    from torch_fl.compile.flagtree_shim import get_tsingmicro_current_raw_stream

    assert get_tsingmicro_current_raw_stream() == flagos.current_stream().txda_stream


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_device_properties_use_the_vendor_warp_size():
    """Inductor's GPUTarget must carry the driver's warp size, not CUDA's 32.

    ``triton_heuristics`` builds it from ``cc_warp_size(cc)``, which hard-codes
    32 for every non-HIP build. On a TX8 the driver reports 16, and a kernel
    compiled for the wrong warp size is wrong-but-running.
    """
    from torch._inductor.runtime.triton_heuristics import DeviceProperties
    from triton.runtime import driver

    props = DeviceProperties.create(torch.device("flagos", 0))
    assert props.warp_size == driver.active.get_current_target().warp_size


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_compile_fused_elementwise(device):
    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device)
    out = torch.compile(model, backend="flagos")(x)
    assert_on_flagos(out)
    torch.testing.assert_close(out, model(x), rtol=TSM_RTOL, atol=TSM_ATOL)


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_compile_matmul(device):
    model = MatMulModel().to(device)
    a = torch.randn(32, 64, device=device)
    b = torch.randn(64, 64, device=device)
    out = torch.compile(model, backend="flagos")(a, b)
    assert_on_flagos(out)
    torch.testing.assert_close(out, model(a, b), rtol=TSM_RTOL, atol=TSM_ATOL)


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_compile_reduction(device):
    """The layer_norm path: a Triton reduction, not a pointwise kernel."""
    model = NormalizedModel().to(device)
    a = torch.randn(32, 64, device=device)
    b = torch.randn(64, 64, device=device)
    out = torch.compile(model, backend="flagos")(a, b)
    assert_on_flagos(out)
    torch.testing.assert_close(out, model(a, b), rtol=TSM_RTOL, atol=TSM_ATOL)


@pytest.mark.tsingmicro
@tsingmicro_only
def test_tsingmicro_compile_backward_stays_on_flagos(device):
    """The backward graph must stay on flagos, not round-trip through CUDA."""
    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)
    out = torch.compile(model, backend="flagos")(x)
    out.sum().backward()
    assert_on_flagos(x.grad, "gradient")


@pytest.mark.tsingmicro
@tsingmicro_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_tsingmicro_compile_dtypes(device, dtype):
    model = SimpleModel().to(device).to(dtype)
    x = torch.randn(32, 128, device=device, dtype=dtype)
    out = torch.compile(model, backend="flagos")(x)
    assert_on_flagos(out)
    assert out.dtype == dtype
    torch.testing.assert_close(out, model(x), rtol=TSM_RTOL, atol=TSM_ATOL)


# --- Ascend ----------------------------------------------------------------
#
# Ascend is the one platform here that is not a CUDA-shaped GPU behind a shim:
# it has no CUDA runtime, so its device properties, raw streams and generated
# device snippets all come from the ACL runtime (see
# torch_fl/compile/platform_profile.py). These tests assert that the *Ascend*
# profile is what a flagos compile actually uses, rather than the CUDA one
# silently answering, and are marked so a CUDA box does not report them as
# passing.


ascend_only = pytest.mark.skipif(
    ACCELERATOR != "ascend",
    reason="Ascend build required",
)


@pytest.mark.ascend
@ascend_only
def test_ascend_profile_selected():
    """A flagos build on Ascend must not present itself as CUDA-like."""
    from torch_fl.compile.platform_profile import platform_profile

    profile = platform_profile()
    assert not profile.is_cuda_like
    assert profile.triton_device_type == "npu"
    assert profile.triton_backend_key == "ascend"


@pytest.mark.ascend
@ascend_only
def test_ascend_triton_backend_present():
    """The Ascend toolchain has to be installed for any of this to compile.

    Fails rather than skips: the alternative is a green suite that proves only
    that the compile path was never taken. See docs/vendors/ascend/installation.md
    for the triton-ascend + scripts/vendor/patch_triton_ascend.py setup.
    """
    import triton.backends

    from torch_fl.compile.platform_profile import platform_profile

    assert platform_profile().triton_backend_key in triton.backends.backends


@pytest.mark.ascend
@ascend_only
def test_ascend_reports_soc_arch_to_triton():
    """`cc` reaches Triton as GPUTarget.arch, and Ascend wants a SoC name there.

    A number (the CUDA compute-capability shape) makes the Ascend backend reject
    the target, so this pins the string form -- e.g. "Ascend910_9382".
    """
    from torch_fl.compile.device_interface import FlagOSDeviceInterface

    arch = FlagOSDeviceInterface.get_compute_capability()
    assert isinstance(arch, str)
    assert arch.lower().startswith("ascend")


@pytest.mark.ascend
@ascend_only
def test_ascend_raw_stream_matches_torch_fl_stream():
    """The launch stream must be the one torch_fl's aclnn ops run on.

    rt stream 0 is not ordered against the ops producing a kernel's inputs, which
    corrupts results silently instead of failing (the nan-loss regression in
    scripts/vendor/patch_triton_ascend.py). Equality with torch_fl's registry is the
    whole property.
    """
    from torch_fl.accelerator.ascend.acl_stream import current_acl_raw_stream
    from torch_fl.compile.device_interface import FlagOSDeviceInterface

    idx = torch_fl.flagos.current_device()
    raw = FlagOSDeviceInterface.get_raw_stream(idx)

    assert raw != 0
    assert raw == current_acl_raw_stream(idx)


@pytest.mark.ascend
@ascend_only
def test_ascend_registration_uses_ascend_codegen():
    """Ascend uses the Python wrapper and flagos stream queries."""
    from torch._inductor.codegen.common import (
        device_op_overrides_dict,
        get_scheduling_for_device,
    )
    from torch._inductor.codegen.triton import TritonScheduling

    from torch_fl.compile.device_interface import register_flagos_device_interface
    from torch_fl.compile.inductor_codegen import (
        DEVICE_TYPE,
        FlagOSPythonDeviceOpOverrides,
        register_flagos_codegen,
    )

    register_flagos_device_interface()
    register_flagos_codegen()

    assert get_scheduling_for_device(DEVICE_TYPE) is TritonScheduling
    overrides = device_op_overrides_dict[DEVICE_TYPE]
    assert isinstance(overrides, FlagOSPythonDeviceOpOverrides)
    assert overrides.device_guard(0) == "torch.flagos.device(0)"
    assert overrides.import_get_raw_stream_as("stream") == (
        "from torch_fl.flagos._streams import get_raw_stream as stream"
    )


@pytest.mark.ascend
@ascend_only
def test_ascend_compile_fused_elementwise(device):
    """One Triton kernel for the whole pointwise chain, matching eager."""
    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device)

    eager_output = model(x)
    compiled_model = torch.compile(model, backend="flagos")
    output = compiled_model(x)

    assert_on_flagos(output)
    torch.testing.assert_close(output, eager_output, rtol=1e-3, atol=1e-3)


@pytest.mark.ascend
@ascend_only
def test_ascend_compile_matmul_and_normalization(device):
    """Reduction codegen: matmul feeding a LayerNorm."""
    model = NormalizedModel().to(device)
    a = torch.randn(64, 64, device=device)
    b = torch.randn(64, 64, device=device)

    eager_output = model(a, b)
    compiled_model = torch.compile(model, backend="flagos")
    output = compiled_model(a, b)

    assert_on_flagos(output)
    torch.testing.assert_close(output, eager_output, rtol=1e-3, atol=1e-3)


@pytest.mark.ascend
@ascend_only
def test_ascend_compile_backward_stays_on_flagos(device):
    """AOT autograd's backward must stay on flagos, gradients included.

    A cuda-rewritten graph yields stream-less autograd nodes and trips
    engine.cpp's stream assertion (see torch_fl/compile/inductor_backend.py), so
    the gradient's device is the load-bearing assertion here.
    """
    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)

    compiled_model = torch.compile(model, backend="flagos")
    compiled_model(x).sum().backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert_on_flagos(x.grad, "gradient")

    reference = SimpleModel().to(device)
    reference.load_state_dict(model.state_dict())
    y = x.detach().clone().requires_grad_(True)
    reference(y).sum().backward()

    torch.testing.assert_close(x.grad, y.grad, rtol=1e-3, atol=1e-3)


def test_flagtree_requires_flagtree_install():
    """FLAGOS_USE_FLAGTREE=1 must not silently no-op on a stock-Triton env.

    FlagTree replaces triton at install time, so the flag can only assert; it
    cannot switch anything on. Whichever Triton this env has, exactly one of the
    two branches below is the correct behaviour.
    """
    from torch_fl.compile.flagtree_shim import is_flagtree_active, require_flagtree

    if is_flagtree_active():
        require_flagtree()  # must not raise
    else:
        with pytest.raises(RuntimeError, match="not FlagTree"):
            require_flagtree()


def test_torch_backends_entry_point_is_registered():
    """A bare `import torch` must be able to initialize flagos.

    Inductor's parallel compile workers are fresh interpreters that import torch
    and triton but never torch_fl, so without this entry point they see the stock
    `torch.cuda.is_available()` and Triton's driver probe finds no active GPU
    backend -- every cold compile then dies in set_driver_to_gpu(). Asserting on
    the installed metadata rather than on import side effects, because this test
    process has already imported torch_fl the normal way.
    """
    from importlib.metadata import entry_points

    registered = {ep.name: ep.value for ep in entry_points(group="torch.backends")}
    assert registered.get("torch_fl") == "torch_fl._autoload:init", (
        "torch_fl must register a torch.backends entry point; "
        f"found {registered}. Reinstall the package if this is a stale env."
    )


def test_torch_backends_entry_point_init_is_idempotent():
    """Calling the hook in a process that already has torch_fl is a no-op."""
    from torch_fl._autoload import init

    init()
    init()
    assert torch.flagos.is_available()


def _set_compile_platform(monkeypatch, platform):
    build = _platform.BuildInfo(platform=platform)
    monkeypatch.setattr(_platform, "build_info", lambda: build)


def test_ppu_flagtree_defaults_to_serial_compile(monkeypatch):
    """PPU FlagTree must avoid CUDA initialization in forked compile workers."""
    from torch_fl.compile import inductor_backend

    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    _set_compile_platform(monkeypatch, "ppu")
    monkeypatch.setattr(
        "torch_fl.compile.flagtree_shim.flagtree_backend", lambda: "ppu"
    )

    patches = {}
    inductor_backend._patch_ppu_flagtree_compile_workers(patches)

    assert patches["compile_threads"] == 1


def test_ppu_flagtree_preserves_explicit_compile_threads(monkeypatch):
    """An explicit per-compile or environment setting remains authoritative."""
    from torch_fl.compile import inductor_backend

    _set_compile_platform(monkeypatch, "ppu")
    monkeypatch.setattr(
        "torch_fl.compile.flagtree_shim.flagtree_backend", lambda: "ppu"
    )

    patches = {"compile_threads": 4}
    inductor_backend._patch_ppu_flagtree_compile_workers(patches)
    assert patches["compile_threads"] == 4

    monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "8")
    patches = {}
    inductor_backend._patch_ppu_flagtree_compile_workers(patches)
    assert "compile_threads" not in patches


def test_non_ppu_flagtree_keeps_default_compile_threads(monkeypatch):
    """Other FlagTree backends keep Inductor's asynchronous compilation."""
    from torch_fl.compile import inductor_backend

    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    monkeypatch.setattr(
        "torch_fl.compile.flagtree_shim.flagtree_backend", lambda: "hcu"
    )
    # The serialization decision is per accelerator as well as per FlagTree
    # backend, so pin it: on a GCU build the vendor driver serializes regardless
    # of the FlagTree backend name, which is a different rule than the one under
    # test here.
    _set_compile_platform(monkeypatch, "cuda")

    patches = {}
    inductor_backend._patch_ppu_flagtree_compile_workers(patches)

    assert "compile_threads" not in patches


def test_musa_flagtree_defaults_to_serial_compile(monkeypatch):
    """MThreads FlagTree must not initialize MUSA in a forked worker."""
    from torch_fl.compile import inductor_backend

    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    monkeypatch.setattr(
        "torch_fl.compile.flagtree_shim.flagtree_backend", lambda: "mthreads"
    )
    _set_compile_platform(monkeypatch, "musa")

    patches = {}
    inductor_backend._patch_vendor_flagtree_compile_workers(patches)

    assert patches["compile_threads"] == 1


def test_musa_flagtree_preserves_explicit_compile_threads(monkeypatch):
    """MUSA callers can override vendor serialization when they need to."""
    from torch_fl.compile import inductor_backend

    monkeypatch.setattr(
        "torch_fl.compile.flagtree_shim.flagtree_backend", lambda: "mthreads"
    )
    _set_compile_platform(monkeypatch, "musa")

    patches = {"compile_threads": 4}
    inductor_backend._patch_vendor_flagtree_compile_workers(patches)
    assert patches["compile_threads"] == 4


def test_flagtree_compiler_is_reached_through_triton():
    """Guard the packaging trap: the compiler is imported as `triton`.

    FlagTree is distributed under the name `flagtree` but installs its *compiler*
    as `triton`, uninstalling the official Triton to take its place. That is why
    inductor's own `import triton` already resolves to FlagTree and why nothing
    here patches `sys.modules`. A contributor reaching for `import flagtree` to
    reach the compiler is the mistake this test pins down.

    The trap used to be loud: the wheel shipped no `flagtree` package, so the
    import raised. From 0.6.2a2 it ships one -- the FlagPrism debugger/profiler
    host -- and the import now *succeeds*, returning something that is not the
    compiler. Assert on what `flagtree` is, not on whether it imports: it is a
    satellite of `triton`, not a second copy of it.
    """
    if not HAS_TRITON:
        pytest.skip("no Triton in this environment, so there is no trap to guard")

    if importlib.util.find_spec("flagtree") is None:
        # Pre-0.6.2 wheels ship no `flagtree` package at all.
        return

    import flagtree
    import triton

    # The compiler entry points are `triton`'s, and `flagtree` does not shadow
    # them. `flagtree.language` borrows from `triton.language.core` rather than
    # providing a frontend of its own.
    assert flagtree is not triton
    for entry_point in ("jit", "compile"):
        assert not hasattr(flagtree, entry_point), (
            f"flagtree now exposes '{entry_point}'; the compiler module is still "
            f"triton, so this guard needs revisiting rather than relaxing"
        )


@pytest.mark.skipif(
    os.environ.get("FLAGOS_USE_FLAGTREE", "0") != "1",
    reason="FlagTree compilation not requested (set FLAGOS_USE_FLAGTREE=1)",
)
def test_flagtree_compiles_correct_results(device):
    """Compile the basic model through the active vendor FlagTree runtime."""
    from torch_fl.compile.flagtree_shim import is_flagtree_active

    if not is_flagtree_active():
        pytest.skip("active triton is stock Triton, not FlagTree")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device)

    eager_output = model(x)
    compiled_model = torch.compile(model, backend="flagos")
    output = compiled_model(x)

    assert_on_flagos(output)
    torch.testing.assert_close(output, eager_output, rtol=1e-4, atol=1e-4)


@pytest.mark.musa
def test_musa_flagtree_binds_to_torch_fl_runtime():
    """FlagTree must reach MUSA through torch_fl, never through torch_musa.

    The torch_musa plugin cannot coexist with torch_fl: its ``__init__`` claims
    the process-global PrivateUse1 hooks torch_fl must own. The vendor MThreads
    driver nevertheless reads its device/stream/capability from ``torch_musa``,
    so torch_fl rebinds those lookups onto its own runtime. This asserts the
    binding rather than the absence of a crash -- a driver reading from some
    other runtime would still compile, just not against the device that owns the
    tensors.
    """
    from torch_fl._build_config import ACCELERATOR
    from torch_fl.compile import flagtree_shim

    if ACCELERATOR != "mthreads":
        pytest.skip("MUSA build required")
    if (
        not flagtree_shim.is_flagtree_active()
        or flagtree_shim.flagtree_backend() != "mthreads"
    ):
        pytest.skip("MThreads FlagTree runtime required")

    assert flagtree_shim.bind_flagtree_musa_driver()

    # The driver's own target resolution now runs entirely through torch_fl.
    target = flagtree_shim.flagtree_musa_driver_target()
    assert target is not None
    backend, capability, warp_size = target
    major, minor = flagtree_shim.get_musa_device_capability()
    # The driver reports the device type, while FlagTree selects the vendor above.
    assert backend == "musa"
    assert capability == major * 10 + minor
    assert warp_size == (32 if major > 2 else 128)

    # The compiled kernels launch on the same stream the mudnn kernels use, so
    # this handle must be torch_fl's, and it must be a real stream.
    raw_stream = flagtree_shim.get_musa_current_raw_stream()
    assert raw_stream == torch_fl.flagos.current_stream().musa_stream
    assert raw_stream != 0

    # Every lookup the driver now performs resolves inside torch_fl. Asserted on
    # the module of the bound callables rather than on ``torch_musa`` being
    # absent from sys.modules: FlagGems discovery legitimately publishes a small
    # compatibility surface under that name (_install_musa_flaggems_compat), and
    # this test must hold whether or not FlagGems is enabled.
    from triton.backends import backends as triton_backends

    driver_cls = triton_backends["mthreads"].driver
    for attr in (
        "is_active",
        "_get_device_capability",
        "_get_current_stream",
        "_get_current_device",
        "_set_current_device",
    ):
        func = getattr(driver_cls, attr)
        assert func.__module__.startswith("torch_fl"), (attr, func)


@pytest.mark.musa
def test_musa_flagtree_compiles_forward_backward(device):
    """The MThreads FlagTree path must preserve native MUSA autograd."""
    from torch_fl._build_config import ACCELERATOR
    from torch_fl.compile.flagtree_shim import flagtree_backend, is_flagtree_active

    if ACCELERATOR != "mthreads":
        pytest.skip("MUSA build required")
    if not is_flagtree_active() or flagtree_backend() != "mthreads":
        pytest.skip("MThreads FlagTree runtime required")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)
    eager = model(x)
    compiled = torch.compile(model, backend="flagos")(x)
    assert_on_flagos(compiled)
    torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)
    compiled.sum().backward()
    assert x.grad is not None
    assert_on_flagos(x.grad, "gradient")
    # A full compile+launch cycle must not have imported the real plugin. Only
    # torch_fl's own shim may hold this name (see the binding test above).
    plugin = sys.modules.get("torch_musa")
    assert plugin is None or plugin.__spec__.origin == "torch_fl_shim"


def _skip_unless_gcu(*, needs_triton: bool = True):
    """Gate the GCU tests on the build and, by default, on triton_gcu.

    Compiling anything on GCU needs a vendor Triton backend for the GCU, which
    the CI image installs as FlagTree (see the FlagTree/FlagGems block in
    set_env_enflame.sh). Checking the accelerator alone would turn a missing vendor
    Triton stack into a test failure rather than a skip, which matters for a
    build that has no FlagTree -- the native topsaten backend does not need one.
    ``needs_triton=False`` is for the checks that only read torch_fl's own
    state.
    """
    from torch_fl._build_config import ACCELERATOR

    if ACCELERATOR != "enflame":
        pytest.skip("GCU build required")
    if needs_triton:
        from torch_fl.accelerator.enflame._gcu_compat import is_gcu_triton_available

        if not is_gcu_triton_available():
            pytest.skip("vendor Triton backend required (not installed)")


@pytest.mark.gcu
def test_gcu_raw_stream_is_the_eager_stream():
    """Compiled GCU kernels must launch on the stream eager work already uses."""
    _skip_unless_gcu()
    from torch_fl.compile.flagtree_shim import get_gcu_current_raw_stream

    raw_stream = get_gcu_current_raw_stream()
    assert raw_stream == torch_fl.flagos.current_stream().gcu_stream
    assert raw_stream != 0


@pytest.mark.gcu
def test_gcu_device_properties_use_vendor_warp_size():
    """Inductor must size kernels by the GCU warp, not CUDA's 32.

    ``_DeviceProperties`` carries no ``warp_size`` on GCU, and Inductor's default
    is CUDA's. The authority is the Triton driver, since it compiles the kernel.

    The ``type`` asserted here is the driver's **triton** device name, ``gcu`` --
    not the vendor name ``enflame``. ``platform_profile`` keeps the two apart
    (``triton_device_type`` vs ``vendor``) because ``props.type`` is also the key
    ``triton_heuristics`` feeds to ``get_interface_for_device``; asserting the
    vendor spelling here would have required the profile to report a device type
    no Triton backend answers to.
    """
    _skip_unless_gcu()
    from torch._inductor.runtime.hints import DeviceProperties
    from triton.runtime import driver

    props = DeviceProperties.create(torch.device("flagos", 0))
    assert props.type == "gcu"
    assert props.warp_size == driver.active.get_current_target().warp_size


@pytest.mark.gcu
def test_gcu_cache_key_survives_pickling():
    """Inductor's FX graph cache must not be bypassed on GCU.

    Two things break this key. ``CacheBase.get_system`` reads the CUDA device
    getter torch_fl aliases onto flagos and, with ``torch.version.cuda`` unset,
    takes the HIP branch into ``gcnArchName``. And ``torch.device`` is replaced
    by a function-local class that pickle cannot resolve by name, which
    downgrades every compile to BypassFxGraphCache.

    Both are torch_fl-side, so this holds without the vendor Triton stack.
    """
    _skip_unless_gcu(needs_triton=False)
    import pickle

    from torch._inductor.codecache import CacheBase

    system = CacheBase.get_system()
    assert system["device"]["name"]
    assert "hash" in system

    assert pickle.loads(pickle.dumps(torch.device)) is torch.device
    assert isinstance(torch.device("flagos:0"), torch.device)


@pytest.mark.gcu
def test_gcu_compiles_dim0_reduction(device):
    """A reduction over the non-contiguous axis must match eager.

    triton_gcu miscompiles a persistent reduction at XBLOCK=1 -- silently, with
    wrong values rather than a failure. It is Inductor's first config for every
    persistent reduction, and dim-0 reductions are mostly a backward-pass shape,
    so unguarded this surfaces only as bad gradients.
    """
    _skip_unless_gcu()

    def fn(a, b):
        return (a * b).sum(dim=0)

    x = torch.randn(16, 32, device=device)
    y = torch.randn(16, 32, device=device)
    compiled = torch.compile(fn, backend="flagos")(x, y)
    assert_on_flagos(compiled)
    torch.testing.assert_close(compiled, fn(x, y), rtol=1e-4, atol=1e-4)


@pytest.mark.gcu
def test_gcu_compiles_transposed_load(device):
    """A transposed load must compile despite the vendor's tt.trans bug.

    2D tiling makes Inductor emit a transposed load, which Triton lowers to
    ``tt.trans``; triton_gcu's layout inference rejects its own inferred type
    there. One tile per kernel keeps the indexing linear.
    """
    _skip_unless_gcu()

    def fn(a, b):
        return a.t().contiguous() + b

    x = torch.randn(128, 128, device=device)
    y = torch.randn(128, 128, device=device)
    compiled = torch.compile(fn, backend="flagos")(x, y)
    assert_on_flagos(compiled)
    torch.testing.assert_close(compiled, fn(x, y), rtol=1e-4, atol=1e-4)


@pytest.mark.gcu
def test_gcu_compiles_forward_backward(device):
    """The GCU path must preserve native autograd, gradients included."""
    _skip_unless_gcu()

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)
    eager = model(x)
    eager.sum().backward()
    eager_grads = [p.grad.clone() for p in model.parameters()]
    for param in model.parameters():
        param.grad = None

    compiled = torch.compile(model, backend="flagos")(x)
    assert_on_flagos(compiled)
    torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)

    compiled.sum().backward()
    assert x.grad is not None
    assert_on_flagos(x.grad, "gradient")
    for expected, param in zip(eager_grads, model.parameters()):
        torch.testing.assert_close(param.grad, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.gcu
def test_gcu_refuses_a_64bit_kernel_with_a_diagnosis(device):
    """An int64 kernel must be named and refused, not fail inside the pipeline.

    The GCU300 target has no 64-bit support. Without the guard the compiler
    produces ``Pipeline run failed: PassManager execution failed`` with no
    indication of which operand asked for 64 bits, and for the promoted-index
    form it segfaults instead of failing at all (see the test below).
    """
    _skip_unless_gcu()
    from torch._inductor.exc import InductorError

    def fn(x):
        return x + 1

    x = torch.ones(4, dtype=torch.int64, device=device)
    with pytest.raises(InductorError, match="no 64-bit support") as excinfo:
        torch.compile(fn, backend="flagos")(x)

    assert "triton_poi_fused_add" in str(excinfo.value)


@pytest.mark.gcu
def test_gcu_block_mask_raises_instead_of_dumping_core(device):
    """Reproduction A of issue #400: an int32 block mask killed the interpreter.

    Nothing in Python can catch the failure this replaces. The vendor pass
    manager aborts inside ``triton.compile`` -- legalizing the ``arith.extsi``
    that a promoted int64 index needs -- which is *below* the try/except
    Inductor wraps around that call, so the process dies with SIGSEGV. Without
    the guard this test does not fail, it takes the pytest process down (exit
    code 139). A refusal naming the kernel is the contract.

    The input is int32 on purpose: no tensor is 64-bit here, Inductor promotes
    the index dtype on its own.
    """
    _skip_unless_gcu()
    flex_attention = pytest.importorskip("torch.nn.attention.flex_attention")
    from torch._inductor.exc import InductorError

    block_mask = torch.ones(13, 7, dtype=torch.int32, device=device)
    with pytest.raises(InductorError, match="no 64-bit support") as excinfo:
        flex_attention.create_block_mask(
            lambda b, h, q, kv: (kv <= q) & (block_mask[b, kv] != 0),
            B=13,
            H=None,
            Q_LEN=7,
            KV_LEN=7,
            device=device,
            _compile=True,
        )

    # The message has to say which kernel and which lines, or the caller has
    # nothing to act on.
    assert "tl.int64" in str(excinfo.value)


@pytest.mark.gcu
def test_gcu_block_mask_builds_eagerly(device):
    """``_compile=False`` is the way to get a BlockMask on GCU, and it works.

    Flex attention's mask factory is usable on this target as long as the
    generated reduction never reaches the vendor compiler, so the refusal above
    costs a compile rather than the feature.
    """
    _skip_unless_gcu()
    flex_attention = pytest.importorskip("torch.nn.attention.flex_attention")

    block_mask = torch.ones(13, 7, dtype=torch.int32, device=device)
    mask = flex_attention.create_block_mask(
        lambda b, h, q, kv: (kv <= q) & (block_mask[b, kv] != 0),
        B=13,
        H=None,
        Q_LEN=7,
        KV_LEN=7,
        device=device,
        _compile=False,
    )

    assert isinstance(mask, flex_attention.BlockMask)
    # 13 batch rows, one query block each (Q_LEN=7 fits in one), one live kv
    # block -- the mask is dense over the single block, so every row uses one.
    assert mask.kv_num_blocks.shape == (13, 1, 1)
    assert int(mask.kv_num_blocks.sum()) == 13


@pytest.mark.gcu
def test_gcu_guard_leaves_32bit_kernels_alone(device):
    """The negative control: a 32-bit kernel must still compile and match eager.

    The guard reads the generated source, so this is the check that it does not
    refuse the kernels the GCU path exists to produce.
    """
    _skip_unless_gcu()

    def fn(x, y):
        return (x * 2 + y).relu()

    x = torch.randn(64, 64, device=device)
    y = torch.randn(64, 64, device=device)
    compiled = torch.compile(fn, backend="flagos")(x, y)
    assert_on_flagos(compiled)
    torch.testing.assert_close(compiled, fn(x, y), rtol=1e-4, atol=1e-4)


def test_gcu_defaults_to_serial_compile(monkeypatch):
    """A tops pointer only resolves against the current device, so no forking.

    This is a configuration check on torch_fl's side; triton_gcu need not be
    installed for the rule to hold.
    """
    from torch_fl.compile import inductor_backend

    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    _set_compile_platform(monkeypatch, "gcu")

    patches = {}
    inductor_backend._patch_vendor_flagtree_compile_workers(patches)
    assert patches["compile_threads"] == 1

    # An explicit request still wins.
    patches = {"compile_threads": 4}
    inductor_backend._patch_vendor_flagtree_compile_workers(patches)
    assert patches["compile_threads"] == 4


# The generic FlagTree test above also covers the MThreads runtime when the
# vendor environment is active; the MUSA-specific test adds backward coverage.


# End-to-end fallback remains useful on CPU-only hosts.


# Keep the fallback test below independent of vendor availability.
@pytest.mark.ascend
@ascend_only
def test_ascend_masked_byte_load_matches_reference(device):
    """Reduction of the miscompile behind wrong `relu` gradients on Ascend.

    Older compilers repeated the first two elements of each row. Check the
    option used by Inductor on every supported version. Newer compilers can
    also read the row correctly with their default settings.

    Pass the option explicitly when available: a bare `@triton.jit` launch compiles
    through `JITFunction.compile`, bound from `triton.compiler.compile` when the
    binder is built, so it does not see the patch on the `triton.compile` alias
    that inductor calls. End-to-end coverage of the patched path is
    test_ascend_compile_backward_stays_on_flagos, whose relu backward is what
    surfaced this in the first place.
    """
    pytest.importorskip("triton")
    from triton.backends.ascend.compiler import NPUOptions

    from compile_support import masked_byte_row_load

    # Distinct values per element, so a repeated-element read cannot pass by luck.
    expected = (torch.arange(32 * 128) % 100).to(torch.int8).view(32, 128)
    source = expected.to(device)

    out = torch.zeros(32, 128, device=device)
    # The JIT rejects unknown options even when parse_options ignores them.
    options = {}
    if "enable_linearize" in NPUOptions.__dataclass_fields__:
        options["enable_linearize"] = True
    masked_byte_row_load[(4,)](source, out, 128, XBLOCK=32, R0_BLOCK=32, **options)
    torch.testing.assert_close(out.cpu(), expected.to(torch.float32), atol=0, rtol=0)


@pytest.mark.ascend
@ascend_only
def test_ascend_bool_tensors_declared_as_byte_pointers():
    """Bool tensor args must reach Triton as ``*i8``, not ``*i1``.

    ``enable_linearize`` does not fix the ``*i1`` pointer type, so the signature
    rewrite is the half of the workaround that makes boolean masks -- and therefore
    `relu` backward -- read correct data.
    """
    pytest.importorskip("triton")
    from torch._inductor.codegen import triton_utils
    from torch._inductor.codegen.common import TensorArg
    from torch._inductor.virtualized import V

    from torch_fl.compile.triton_byte_loads import patch_triton_byte_load_workarounds

    patch_triton_byte_load_workarounds()

    class _Graph:
        """`signature_of` asks the graph whether an arg was an unspec scalar."""

        def is_unspec_arg(self, name):
            return False

    with V.set_graph_handler(_Graph()):
        bool_arg = TensorArg(name="in_ptr0", buffer="buf0", dtype=torch.bool)
        assert triton_utils.signature_of(bool_arg, size_dtype=None) == "*i8"

        # Only bool changes; every other dtype keeps its own pointer type.
        float_arg = TensorArg(name="in_ptr1", buffer="buf1", dtype=torch.float32)
        assert triton_utils.signature_of(float_arg, size_dtype=None) == "*fp32"


@pytest.mark.ascend
@ascend_only
def test_ascend_oversized_config_does_not_fail_compile(device):
    """A tile that overflows UB must cost one autotune config, not the compile.

    Inductor precompiles several block sizes and expects the large ones to be
    rejected, but triton-ascend reports "ub overflow" as a generic
    MLIRCompilationError, which upstream does not treat as a resource limit. The
    model below is the one that first hit this: its `relu` backward is a persistent
    reduction whose XBLOCK=128 and 64 candidates both exceed the 192 KB budget.
    """
    pytest.importorskip("triton")

    model = SimpleModel().to(device)
    x = torch.randn(32, 128, device=device, requires_grad=True)

    reference = SimpleModel().to(device)
    reference.load_state_dict(model.state_dict())
    y = x.detach().clone().requires_grad_(True)

    torch.compile(model, backend="flagos")(x).sum().backward()
    reference(y).sum().backward()

    assert x.grad is not None
    assert_on_flagos(x.grad, "gradient")
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.ascend
@ascend_only
def test_ascend_defaults_to_serial_compile():
    """Ascend compiles in the parent process unless told otherwise.

    A kernel built in a compile worker segfaults when the parent launches it, so
    the default has to be serial; an explicit setting must still win.
    """
    from torch_fl.compile.inductor_backend import _patch_ascend_compile_workers
    from torch_fl.compile.platform_profile import platform_profile

    if platform_profile().is_cuda_like:
        pytest.skip("serial compile default applies to non-CUDA-like builds")

    saved = os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
    try:
        patches = {}
        _patch_ascend_compile_workers(patches)
        assert patches["compile_threads"] == 1

        explicit = {"compile_threads": 8}
        _patch_ascend_compile_workers(explicit)
        assert explicit["compile_threads"] == 8

        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
        from_env = {}
        _patch_ascend_compile_workers(from_env)
        assert "compile_threads" not in from_env
    finally:
        os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
        if saved is not None:
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = saved


def test_cuda_wheel_without_cuda_kernels_defaults_to_serial_compile(monkeypatch):
    """The default FlagGems-primary CUDA wheel compiles in the parent process.

    Its compile worker is a fresh interpreter with no torch_fl, so
    `torch.cuda.is_available()` is False there, Triton's NVIDIA driver reports
    itself inactive, and `triton_helpers.set_driver_to_gpu` raises "Could not
    find an active GPU backend" while precompiling. Serial compilation moves that
    work into the parent, where torch_fl's torch.cuda shim answers.
    """
    from torch_fl.compile import inductor_backend
    from torch_fl.compile import platform_profile as pp

    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    monkeypatch.setattr(
        "torch_fl.compile.platform_profile.platform_profile", lambda: pp._CUDA_PROFILE
    )
    monkeypatch.setattr(
        "torch_fl.compile.device_interface._torch_has_cuda_kernels", lambda: False
    )

    patches = {}
    inductor_backend._patch_cuda_compile_workers(patches)
    assert patches["compile_threads"] == 1

    # An explicit request still wins, as it does for the other vendors.
    explicit = {"compile_threads": 4}
    inductor_backend._patch_cuda_compile_workers(explicit)
    assert explicit["compile_threads"] == 4

    monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "4")
    from_env = {}
    inductor_backend._patch_cuda_compile_workers(from_env)
    assert "compile_threads" not in from_env


def test_cuda_torch_keeps_default_compile_threads(monkeypatch):
    """A CUDA-*enabled* torch needs no worker workaround: its driver is active."""
    from torch_fl.compile import inductor_backend
    from torch_fl.compile import platform_profile as pp

    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    monkeypatch.setattr(
        "torch_fl.compile.platform_profile.platform_profile", lambda: pp._CUDA_PROFILE
    )
    monkeypatch.setattr(
        "torch_fl.compile.device_interface._torch_has_cuda_kernels", lambda: True
    )

    patches = {}
    inductor_backend._patch_cuda_compile_workers(patches)
    assert "compile_threads" not in patches


def test_compile_fallback_eager():
    """Test fallback to eager mode when compilation fails."""
    # Set fallback env var
    os.environ["FLAGOS_COMPILE_FALLBACK_EAGER"] = "1"

    try:

        class ProblematicModel(torch.nn.Module):
            def forward(self, x):
                return x

        model = ProblematicModel()
        x = torch.randn(10, 10)
        compiled_model = torch.compile(model, backend="flagos")
        output = compiled_model(x)
        assert output.shape == (10, 10)
    finally:
        os.environ.pop("FLAGOS_COMPILE_FALLBACK_EAGER", None)


def test_compile_flaggems_cuda_device_context_fullgraph(device):
    """``with torch.cuda.device(x.device):`` compiles fullgraph on flagos (#661).

    FlagGems binds ``torch_device_fn = torch.cuda`` and enters
    ``with torch_device_fn.device(tensor.device):`` inside operators such as
    ``addmm``. TorchDynamo lowers ``torch.cuda.device`` through
    ``CUDADeviceVariable.create`` -> ``torch.cuda._get_device_index``, which
    must accept ``flagos`` devices without graph breaks or CUDA device errors.
    """
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")

    def scoped_pointwise(t):
        with torch.cuda.device(t.device):
            return (t * 1.5 + 0.25).tanh()

    pt_in = torch.randn(4, 32, device=device)
    explanation = torch._dynamo.explain(scoped_pointwise)(pt_in)
    assert explanation.graph_break_count == 0
    compiled_pt = torch.compile(scoped_pointwise, backend="flagos", fullgraph=True)
    pt_out = compiled_pt(pt_in)
    assert_on_flagos(pt_out, "scoped pointwise output")
    torch.testing.assert_close(
        pt_out.cpu(),
        (pt_in.cpu() * 1.5 + 0.25).tanh(),
        rtol=COMPILE_RTOL,
        atol=COMPILE_ATOL,
    )

    class DeviceScopedMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(32, 16)
            self.act = torch.nn.ReLU()
            self.fc2 = torch.nn.Linear(16, 4)

        def forward(self, x):
            if x.device.type == "cpu":
                return self.fc2(self.act(self.fc1(x)))
            with torch.cuda.device(x.device):
                h = self.act(self.fc1(x))
            with torch.cuda.device(h.device):
                return self.fc2(h)

    torch.manual_seed(2026)
    cpu_model = DeviceScopedMLP()
    cpu_x = torch.randn(4, 32, requires_grad=True)
    cpu_out = cpu_model(cpu_x)
    cpu_out.sum().backward()

    model = DeviceScopedMLP().to(device)
    with torch.no_grad():
        for (_, p_dev), (_, p_cpu) in zip(
            model.named_parameters(), cpu_model.named_parameters()
        ):
            p_dev.copy_(p_cpu.to(device))

    x = cpu_x.detach().to(device).requires_grad_(True)
    compiled = torch.compile(model, backend="flagos")
    out = compiled(x)
    out.sum().backward()

    assert_on_flagos(out, "compiled output")
    assert x.grad is not None
    assert_on_flagos(x.grad, "input gradient")
    torch.testing.assert_close(
        out.detach().cpu(), cpu_out.detach(), rtol=COMPILE_RTOL, atol=COMPILE_ATOL
    )
    torch.testing.assert_close(
        x.grad.detach().cpu(), cpu_x.grad.detach(), rtol=COMPILE_RTOL, atol=COMPILE_ATOL
    )
    for (name, p_dev), (_, p_cpu) in zip(
        model.named_parameters(), cpu_model.named_parameters()
    ):
        assert p_dev.grad is not None, f"missing gradient for {name}"
        assert_on_flagos(p_dev.grad, f"{name}.grad")
        torch.testing.assert_close(
            p_dev.grad.detach().cpu(),
            p_cpu.grad.detach(),
            rtol=COMPILE_RTOL,
            atol=COMPILE_ATOL,
        )


def test_compile_flaggems_addmm_direct(device):
    """Direct ``torch.compile`` over ``flag_gems.addmm`` and ``addmm.out`` (#661)."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")
    flag_gems = pytest.importorskip("flag_gems")

    for rows in (2, 6):
        torch.manual_seed(661 + rows)
        bias_cpu = torch.randn(4)
        mat1_cpu = torch.randn(rows, 32)
        mat2_cpu = torch.randn(32, 4)
        ref_out = torch.addmm(bias_cpu, mat1_cpu, mat2_cpu)

        bias = bias_cpu.to(device)
        mat1 = mat1_cpu.to(device)
        mat2 = mat2_cpu.to(device)

        # Inductor lowers un-fused Linear layers to extern_kernels.addmm(..., out=buf);
        # verify aten::addmm.out preserves bias, beta, and alpha on ordinary dtypes.
        ref_scaled = torch.addmm(bias_cpu, mat1_cpu, mat2_cpu, beta=1.5, alpha=0.75)
        out_buf = torch.empty((rows, 4), device=device, dtype=mat1.dtype)
        torch.addmm(bias, mat1, mat2, beta=1.5, alpha=0.75, out=out_buf)
        assert_on_flagos(out_buf, f"addmm.out output rows={rows}")
        torch.testing.assert_close(
            out_buf.cpu(), ref_scaled, rtol=COMPILE_RTOL, atol=COMPILE_ATOL
        )

        for backend in ("inductor", "flagos"):
            compiled_addmm = torch.compile(flag_gems.addmm, backend=backend)
            out = compiled_addmm(bias, mat1, mat2)
            assert_on_flagos(out, f"addmm output rows={rows} backend={backend}")
            torch.testing.assert_close(
                out.cpu(), ref_out, rtol=COMPILE_RTOL, atol=COMPILE_ATOL
            )


def test_compile_fsdp_two_rank_forward_backward_parity(tmp_path):
    """2-rank unadorned ``FSDP + torch.compile`` matches eager and CPU (#661)."""
    if not HAS_TRITON:
        pytest.skip("Triton required for compilation")
    dev_count = torch_fl.flagos.device_count()
    if dev_count < 2:
        pytest.skip("2 flagos devices required for 2-rank FSDP compile test")

    import gc as _gc
    import subprocess
    import textwrap

    _gc.collect()
    torch_fl.flagos.synchronize()
    torch_fl.flagos.empty_cache()
    # Earlier tests in this pytest session already hold an active vendor runtime
    # context on device 0 (e.g. MetaX MACA). Use devices 1 and 2 whenever >=3
    # accelerators are present so neither spawned rank shares device 0 with the
    # parent pytest process.
    dev_offset = 1 if dev_count >= 3 else 0

    worker = tmp_path / "fsdp_compile_worker.py"
    worker.write_text(
        textwrap.dedent(
            f"""
            import faulthandler
            import gc
            import multiprocessing as mp
            import os
            import signal
            import socket
            import sys
            from datetime import timedelta

            RTOL = {COMPILE_RTOL!r}
            ATOL = {COMPILE_ATOL!r}
            ACCEL = {ACCELERATOR!r}


            def _run_worker(local: int, master_port: int, cache_base: str, dev_offset: int) -> None:
                faulthandler.enable(all_threads=True)
                if hasattr(signal, "SIGTERM"):
                    faulthandler.register(signal.SIGTERM, all_threads=True, chain=False)

                os.environ["MASTER_ADDR"] = "127.0.0.1"
                os.environ["MASTER_PORT"] = str(master_port)
                os.environ["RANK"] = str(local)
                os.environ["WORLD_SIZE"] = "2"
                os.environ["LOCAL_RANK"] = str(local)
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
                    cache_base, f"inductor_rank{{local}}"
                )
                os.environ["TRITON_CACHE_DIR"] = os.path.join(
                    cache_base, f"triton_rank{{local}}"
                )
                os.environ["FLAGGEMS_CACHE_DIR"] = os.path.join(
                    cache_base, f"flaggems_rank{{local}}"
                )
                os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
                os.environ["FLAGOS_DIST_STAGED_GLOO"] = "1"
                os.environ["FLAGOS_DIST_REDIRECT_GLOO"] = "0"

                import torch_fl  # noqa: F401
                import torch
                import torch.distributed as dist
                import torch.nn as nn
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
                from torch.distributed.fsdp.wrap import always_wrap_policy
                from torch_fl.comm.process_group import ProcessGroupFlagOS

                class HostGroup(ProcessGroupFlagOS):
                    def _get_backend_name(self):
                        return "gloo"

                    def _build_inner(self, store, rank, world_size, timeout):
                        if not self._try_build_staged_gloo(store, rank, world_size, timeout):
                            raise RuntimeError(self._staged_skip_reason)
                        return None

                class MLP(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.fc1 = nn.Linear(32, 16)
                        self.act = nn.ReLU()
                        self.fc2 = nn.Linear(16, 4)

                    def forward(self, x):
                        return self.fc2(self.act(self.fc1(x)))

                dev_idx = local + dev_offset
                torch.flagos.set_device(dev_idx)
                if ACCEL in ("metax", "nvidia", "thead") and torch.cuda.is_available():
                    torch.cuda.set_device(dev_idx)

                dist.Backend.register_backend("test_fsdp_host", HostGroup, devices=["flagos"])
                dist.init_process_group(
                    "test_fsdp_host",
                    rank=local,
                    world_size=2,
                    timeout=timedelta(seconds=120),
                )
                rank = dist.get_rank()
                device = torch.device("flagos", dev_idx)

                try:
                    torch.manual_seed(123)
                    cpu_ref = MLP()
                    ref_out = None
                    ref_inp_grad = None
                    for r in range(2):
                        torch.manual_seed(500 + r)
                        rx = torch.randn(4, 32, requires_grad=True)
                        ro = cpu_ref(rx)
                        ro.sum().backward()
                        if r == rank:
                            ref_out = ro.detach().clone()
                            ref_inp_grad = rx.grad.detach().clone()
                    cpu_grads = {{
                        n: (p.grad.detach().clone() / 2.0)
                        for n, p in cpu_ref.named_parameters()
                    }}

                    results = {{}}
                    for mode_name, use_compile in (("eager", False), ("compile", True)):
                        torch.manual_seed(123)
                        fsdp_mod = FSDP(
                            MLP().to(device),
                            auto_wrap_policy=always_wrap_policy,
                            use_orig_params=True,
                            device_id=device,
                        )
                        runner = torch.compile(fsdp_mod) if use_compile else fsdp_mod
                        torch.manual_seed(500 + rank)
                        inp = torch.randn(4, 32).to(device).requires_grad_(True)
                        out = runner(inp)
                        out.sum().backward()

                        assert torch.flagos.current_device() == dev_idx
                        out_cpu = out.detach().cpu()
                        in_grad_cpu = inp.grad.detach().cpu()
                        torch.testing.assert_close(out_cpu, ref_out, rtol=RTOL, atol=ATOL)
                        torch.testing.assert_close(
                            in_grad_cpu, ref_inp_grad, rtol=RTOL, atol=ATOL
                        )
                        full_grads = {{}}
                        with FSDP.summon_full_params(fsdp_mod, with_grads=True):
                            for n, p in fsdp_mod.named_parameters():
                                clean = n.replace("_fsdp_wrapped_module.", "")
                                g = p.grad.detach().cpu().clone()
                                torch.testing.assert_close(
                                    g, cpu_grads[clean], rtol=RTOL, atol=ATOL
                                )
                                full_grads[clean] = g
                        results[mode_name] = (out_cpu, in_grad_cpu, full_grads)
                        del out, inp, runner, fsdp_mod
                        gc.collect()
                        torch.flagos.synchronize()
                        dist.barrier()

                    torch.testing.assert_close(
                        results["compile"][0], results["eager"][0], rtol=RTOL, atol=ATOL
                    )
                    torch.testing.assert_close(
                        results["compile"][1], results["eager"][1], rtol=RTOL, atol=ATOL
                    )
                    for k in results["eager"][2]:
                        torch.testing.assert_close(
                            results["compile"][2][k],
                            results["eager"][2][k],
                            rtol=RTOL,
                            atol=ATOL,
                        )
                finally:
                    dist.destroy_process_group()
                    gc.collect()
                    torch.flagos.empty_cache()


            def _main() -> int:
                cache_base = os.environ["FLAGOS_FSDP_TEST_CACHE_ROOT"]
                dev_offset = int(os.environ.get("FLAGOS_FSDP_DEVICE_OFFSET", "0"))
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.bind(("127.0.0.1", 0))
                    master_port = sock.getsockname()[1]

                ctx = mp.get_context("spawn")
                procs = [
                    ctx.Process(
                        target=_run_worker,
                        args=(local, master_port, cache_base, dev_offset),
                    )
                    for local in range(2)
                ]
                for p in procs:
                    p.start()
                deadline_s = 240.0
                import time

                start = time.monotonic()
                while any(p.is_alive() for p in procs):
                    if any(p.exitcode not in (None, 0) for p in procs):
                        break
                    if time.monotonic() - start > deadline_s:
                        break
                    time.sleep(0.2)

                rc = 0
                for p in procs:
                    if p.is_alive():
                        rc = 1
                        p.terminate()
                for p in procs:
                    p.join(timeout=15)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=5)
                    if p.exitcode != 0:
                        rc = p.exitcode or 1
                return rc


            if __name__ == "__main__":
                sys.exit(_main())
            """
        ),
        encoding="utf-8",
    )

    cache_root = tmp_path / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "FLAGOS_FSDP_TEST_CACHE_ROOT": str(cache_root),
        "FLAGOS_FSDP_DEVICE_OFFSET": str(dev_offset),
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    }
    proc = subprocess.run(
        [sys.executable, str(worker)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
