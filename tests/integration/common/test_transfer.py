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

"""Copy flagos tensors and compare them with the same CPU inputs."""

from functools import partial

import pytest
import torch

import torch_fl  # noqa: F401 -- importing claims the flagos device
from torch_fl._platform import build_info
from torch_fl.compat import cuda

DEVICE = "flagos:0"


def _cpu_tensor(seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(8, 8)


@pytest.mark.anyplatform
def test_host_to_device_round_trip():
    cpu = _cpu_tensor(0)
    device = cpu.to(DEVICE)
    assert device.device.type == "flagos"
    torch.testing.assert_close(device.cpu(), cpu)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "source,shape",
    [
        (torch.tensor(3), (2, 3)),
        (torch.arange(3), (2, 3)),
        (torch.arange(6.0)[::2], (2, 3)),
        (torch.arange(3.0).view(1, 3), (0, 3)),
        (torch.tensor(1.5), ()),
    ],
)
def test_host_copy_broadcasts_before_transfer(source, shape):
    expected = torch.full((torch.Size(shape).numel() + 2,), -7.0)
    storage = expected.to(DEVICE)
    target = storage[1:-1].view(shape)
    expected[1:-1].view(shape).copy_(source)
    assert target.copy_(source) is target
    assert target.device == torch.device(DEVICE)
    assert target.dtype == expected.dtype
    assert target.shape == shape
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("shape", [(3, 2), (3, 3), (1, 2, 3), (2,)])
def test_host_copy_rejects_incompatible_shapes_before_write(shape):
    source = torch.ones(shape)
    expected = torch.full((12,), -7.0)
    storage = expected.to(DEVICE)
    with pytest.raises(RuntimeError):
        expected[1:7].view(2, 3).copy_(source)
    with pytest.raises(RuntimeError):
        storage[1:7].view(2, 3).copy_(source)
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_blocking_round_trip_across_devices():
    previous_device = torch_fl.flagos.current_device()
    device_count = torch_fl.flagos.device_count()
    assert device_count > 0
    try:
        base = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        for index in range(device_count):
            torch_fl.flagos.set_device(index)
            # Initialize each default stream before checking blocking copies.
            torch.neg(base.to(f"flagos:{index}"))

        for index in range(device_count):
            expected = base + index + 1
            device = torch.device("flagos", index)
            torch_fl.flagos.set_device(index)
            device_tensor = expected.to(device)
            assert device_tensor.device == device
            assert torch_fl.flagos.current_device() == index
            host_tensor = device_tensor.cpu()
            assert torch_fl.flagos.current_device() == index
            torch.testing.assert_close(host_tensor, expected, rtol=0, atol=0)
    finally:
        torch_fl.flagos.set_device(previous_device)


@pytest.mark.anyplatform
def test_non_blocking_pinned_round_trip_keeps_copy_buffers():
    wheel = build_info()
    native_nvidia = wheel.platform == "cuda" and wheel.native_hosts
    if wheel.platform != "ascend" and not native_nvidia:
        return
    expected = torch.arange(257, dtype=torch.int64)
    host_src = torch.empty_like(expected, pin_memory=True).copy_(expected)
    host_dst = torch.empty_like(expected, pin_memory=True)
    device = torch.empty_like(expected, device=DEVICE)
    side = torch.Stream(device=device.device)
    side.wait_stream(torch.accelerator.current_stream(device.device))
    refs = [tensor.untyped_storage()._weak_ref() for tensor in (host_src, device)]

    try:
        with side:
            device.copy_(host_src, non_blocking=True)
            del host_src
            assert not torch.UntypedStorage._expired(refs[0])
            host_dst.copy_(device, non_blocking=True)
            del device
            assert not torch.UntypedStorage._expired(refs[1])
        side.synchronize()
        torch.testing.assert_close(host_dst, expected, rtol=0, atol=0)
        torch.flagos.empty_cache()
        assert all(torch.UntypedStorage._expired(ref) for ref in refs)
    finally:
        for ref in refs:
            torch.UntypedStorage._free_weak_ref(ref)


@pytest.mark.anyplatform
def test_tensor_cuda_round_trip():
    cpu = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
    device = cpu.cuda(memory_format=torch.channels_last)
    expected = "flagos" if cuda.tensor_transfers_are_aliased() else "cuda"
    assert device.device.type == expected
    assert device.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(device.cpu(), cpu, rtol=0, atol=0)
    module = torch.nn.Linear(3, 2)
    weight = module.weight.detach().clone()
    assert module.cuda().weight.device.type == expected
    torch.testing.assert_close(module.weight.cpu(), weight, rtol=0, atol=0)
    if cuda.is_active():
        assert cpu.to("cuda").device.type == "flagos"
    elif cuda.has_native_cuda_tensor_transfers():
        assert cpu.to("cuda").device.type == "cuda"


@pytest.mark.anyplatform
def test_device_to_device_copy():
    current_device = torch.flagos.current_device()
    cpu = _cpu_tensor(1)
    device = cpu.to(DEVICE)
    copied = device.clone()
    assert copied.device.type == "flagos"
    torch.testing.assert_close(copied.cpu(), cpu)
    assert torch.flagos.current_device() == current_device


@pytest.mark.anyplatform
def test_non_contiguous_source_round_trip():
    cpu = _cpu_tensor(2)
    transposed_cpu = cpu.t()
    assert not transposed_cpu.is_contiguous()
    device = transposed_cpu.to(DEVICE)
    torch.testing.assert_close(device.cpu(), transposed_cpu)


@pytest.mark.anyplatform
@pytest.mark.parametrize("step", [1, 2])
def test_to_copy_bool_preserves_nonzero_fractions(step):
    # The rank-one input from #778 exercises a different copy specialization
    # from the transposed matrices below. Give gaps the opposite truth value.
    host = torch.tensor([-0.5, -0.125, 0.0, 0.125, 0.5, 1.0], dtype=torch.float32)
    storage = torch.empty(host.numel() * step, dtype=host.dtype)
    storage[::step] = host
    if step == 2:
        storage[1::2] = host == 0
    source = storage.to(DEVICE)[::step]
    assert source.device == torch.device(DEVICE)
    assert source.stride() == (step,)
    result = torch.ops.aten._to_copy.default(source, dtype=torch.bool)
    assert result.device == source.device
    assert result.dtype == torch.bool
    assert result.shape == host.shape
    torch.testing.assert_close(result.cpu().view(torch.uint8), (host != 0).byte())


def _check_to_bool_copy(cpu):
    storage = torch.cat((torch.zeros_like(cpu[:1]), cpu), dim=0)
    cpu_view = storage[1:].t()
    value = storage.to(DEVICE)[1:].t()
    assert value.storage_offset() == cpu_view.storage_offset()
    converted = value.to(torch.bool)
    expected = cpu_view.to(torch.bool)
    assert converted.device == value.device
    assert converted.data_ptr() != value.data_ptr()
    assert converted.stride() == expected.stride()
    copied = converted.cpu()
    torch.testing.assert_close(copied, expected)
    torch.testing.assert_close(copied.view(torch.uint8), expected.view(torch.uint8))

    reference_storage = torch.ones((4, 13), dtype=torch.bool)
    device_storage = reference_storage.to(DEVICE)
    reference = reference_storage[1:-1, 1::2].t()
    destination = device_storage[1:-1, 1::2].t()
    for source, source_cpu in ((value, cpu_view), (value[:, :1], cpu_view[:, :1])):
        assert destination.copy_(source) is destination
        reference.copy_(source_cpu)
        copied = device_storage.cpu()
        torch.testing.assert_close(copied, reference_storage)
        torch.testing.assert_close(
            copied.view(torch.uint8), reference_storage.view(torch.uint8)
        )
    torch.testing.assert_close(value.cpu(), cpu_view, equal_nan=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_floating_to_bool_copy_is_nonzero(dtype):
    cpu = torch.tensor(
        [
            [-0.5, -0.0, 0.125, 0.0, float("nan"), float("inf")],
            [-0.125, 0.0, 0.5, -1.0, float("-inf"), -0.0],
        ],
        dtype=dtype,
    )
    _check_to_bool_copy(cpu)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "dtype,values",
    [
        (torch.uint8, [2, 0, 128, 255, 1, 0]),
        (torch.int32, [-256, 0, 256, -1, 1 << 24, 0]),
        (torch.int64, [-256, 0, 256, -1, 1 << 60, 0]),
    ],
)
def test_integral_to_bool_copy_is_nonzero(dtype, values):
    cpu = torch.tensor([values, values[::-1]], dtype=dtype)
    _check_to_bool_copy(cpu)


@pytest.mark.anyplatform
def test_pitched_copy_between_token_banks():
    host_src = torch.arange(8 * 96).reshape(8, 96).bfloat16()
    expected = torch.full((8, 128), -1, dtype=host_src.dtype)
    expected[:, 32:64].copy_(host_src[:, 16:48])
    source = host_src.to(DEVICE)
    target = torch.full_like(expected, -1, device=DEVICE)
    side = torch.Stream(device=target.device)
    side.wait_stream(torch.accelerator.current_stream(target.device))

    with side:
        exported = torch.empty((8, 32), device=source.device, dtype=source.dtype)
        exported.copy_(source[:, 16:48])
        target[:, 32:64].copy_(exported)
        del exported, source
    side.synchronize()

    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)


@pytest.fixture(params=("ordinary", "native"))
def run_on_wheel(request, pytestconfig):
    if request.param == "native":
        from ._native_host import run_native_host_case

        return partial(run_native_host_case, pytestconfig=pytestconfig)
    return lambda case: case()


def _check_strided_transfer():
    views = {
        "transpose": lambda x: x.transpose(0, 2),
        "dense_offset": lambda x: x[1:],
        "offset_slice": lambda x: x[..., 1::2].transpose(0, 2),
        "strided_axes": lambda x: x[::2, ::2, 1::2],
        "expand": lambda x: x[:, :1, :].expand_as(x),
        "scalar": lambda x: x[1, 1, 1],
        "strided_vector": lambda x: x[1, 1, 1::2],
        "empty": lambda x: x[:, :0, :].transpose(0, 2),
    }
    dtypes = (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int8,
        torch.uint8,
        torch.int64,
        torch.bool,
    )
    values = torch.arange(-30, 30).reshape(3, 4, 5)
    with torch.no_grad():
        for dtype in dtypes:
            cpu = (values % 2 == 0) if dtype == torch.bool else values.to(dtype)
            device = cpu.to(DEVICE)
            for layout, view in views.items():
                source, reference = view(device), view(cpu)
                case = f"{layout}, {dtype}"
                assert source.stride() == reference.stride(), case
                assert source.storage_offset() == reference.storage_offset(), case
                compare = partial(
                    torch.testing.assert_close,
                    atol=0,
                    rtol=0,
                    msg=lambda message: f"{case}: {message}",
                )

                packed, expected_packed = source.contiguous(), reference.contiguous()
                assert packed.device == source.device, case
                assert packed.stride() == expected_packed.stride(), case
                compare(packed.cpu(), expected_packed)
                for memory_format in (torch.preserve_format, torch.contiguous_format):
                    cloned = (
                        source.clone()
                        if memory_format == torch.preserve_format
                        else source.clone(memory_format=memory_format)
                    )
                    expected = reference.clone(memory_format=memory_format)
                    assert cloned.device == source.device, case
                    assert cloned.stride() == expected.stride(), case
                    if source.numel():
                        assert cloned.data_ptr() != source.data_ptr(), case
                    compare(cloned.cpu(), expected)
                    compare(
                        source.cpu(memory_format=memory_format),
                        reference.to("cpu", copy=True, memory_format=memory_format),
                        check_stride=True,
                    )

                dense_storage = torch.zeros(source.numel() + 2, dtype=dtype)
                dense_device_storage = dense_storage.to(DEVICE)
                dense = dense_device_storage[1:-1].view(source.shape)
                assert dense.copy_(source) is dense, case
                dense_storage[1:-1].copy_(reference.reshape(-1))
                compare(dense_device_storage.cpu(), dense_storage)

                # Use separate storage for each copy so missed writes and
                # writes outside a non-overlapping destination view are visible.
                for copy_source, expected_source in (
                    (source, reference),
                    (packed, expected_packed),
                ):
                    target = torch.zeros_like(cpu)
                    target_device = target.to(DEVICE)
                    target_view = (
                        target_device if layout == "expand" else view(target_device)
                    )
                    reference_view = target if layout == "expand" else view(target)
                    assert target_view.copy_(copy_source) is target_view, case
                    reference_view.copy_(expected_source)
                    assert target_view.stride() == reference_view.stride(), case
                    compare(target_device.cpu(), target)


def _check_copy_stream_order():
    # Use the measured large-copy shape to exercise the asynchronous transfer.
    host = torch.linspace(-1, 1, 200 * 40999 * 3).reshape(200, 40999, 3)
    values = (host, -host)
    inputs = [(value.to(DEVICE), value) for value in values]
    device = inputs[0][0].device
    side = torch.Stream(device=device)
    side.wait_stream(torch.accelerator.current_stream(device))
    with side, torch.no_grad():
        target = torch.empty_like(inputs[0][0])
        for name, copy in (("clone", torch.clone), ("copy_", target.copy_)):
            for source, expected in inputs * 2:
                # Two sign changes give an exact reference. Alternating inputs
                # exposes a copy that reads an intermediate from a prior call.
                result = torch.neg(copy(torch.neg(source)))
                torch.testing.assert_close(
                    result.cpu(),
                    expected,
                    atol=0,
                    rtol=0,
                    msg=lambda message: f"{name}: {message}",
                )


@pytest.mark.anyplatform
def test_strided_transfer(run_on_wheel):
    run_on_wheel(_check_strided_transfer)


@pytest.mark.anyplatform
def test_copy_stream_order(run_on_wheel):
    run_on_wheel(_check_copy_stream_order)


@pytest.mark.anyplatform
@pytest.mark.parametrize("source_conj", [False, True])
@pytest.mark.parametrize("destination_conj", [False, True])
def test_copy_preserves_complex_storage(source_conj, destination_conj):
    host = torch.tensor([5 + 6j, 1 - 2j], dtype=torch.complex64)

    def copy(source):
        base = torch.empty_like(source)
        target = base.conj() if destination_conj else base
        result = target.copy_(source.conj() if source_conj else source)
        assert result is target
        assert result.device == source.device
        return base.cpu()

    torch.testing.assert_close(copy(host.to("flagos:0")), copy(host), atol=0, rtol=0)


@pytest.mark.anyplatform
def test_zero_strided_real_components():
    host = torch.arange(64, dtype=torch.float32).reshape(4, 8, 2)
    device = host.to("flagos:0")
    for base in (host, device):
        view = base[:, 1::2, :]
        assert view.zero_() is view
        assert view.device == base.device
    torch.testing.assert_close(device.cpu(), host, atol=0, rtol=0)
