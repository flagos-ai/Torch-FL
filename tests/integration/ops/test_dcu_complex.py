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

"""Hygon complex-dtype routing and device-residency regressions."""

import os
import subprocess
import sys

import pytest
import torch
import torch_fl

from tests.integration.ops.backend_conf import routed_backend


pytestmark = pytest.mark.main_ops


def _require_dcu() -> None:
    if not torch_fl.backend_config_path().endswith("backends_hygon.conf"):
        pytest.skip("requires the Hygon runtime")
    if torch_fl.flagos.device_count() < 1:
        pytest.skip("DCU device is unavailable")


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_zeros_keeps_complex_dtype(dtype):
    """The reported defect: an explicit complex dtype used to become float32."""
    _require_dcu()
    tensor = torch.zeros(4, dtype=dtype, device="flagos:0")
    assert tensor.dtype == dtype
    assert tensor.device.type == "flagos"
    torch.testing.assert_close(tensor.cpu(), torch.zeros(4, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_complex_factory_components_and_mutation(dtype):
    _require_dcu()
    device = torch.device("flagos:0")
    host = torch.ones((4, 8), dtype=dtype)
    actual = torch.ones((4, 8), dtype=dtype, device=device)
    for base in (host, actual):
        assert base[:, ::2].fill_(3 + 4j).device == base.device
        base[:, 1::2].zero_()
    torch.testing.assert_close(actual.cpu(), host, rtol=0, atol=0)
    rand = torch.rand((4, 8), dtype=dtype, device=device)
    assert rand.device == device and rand.dtype == dtype
    parts = torch.view_as_real(rand.cpu())
    assert ((parts >= 0) & (parts < 1)).all()
    torch.testing.assert_close(
        torch.zeros((4, 8), dtype=dtype, device=device).cpu(), torch.zeros_like(host)
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_complex_normal_like_preserves_layout_and_variance(dtype):
    _require_dcu()
    source = torch.empty((128, 256), dtype=dtype, device="flagos:0").t()
    result = torch.randn_like(source)
    assert result.dtype == source.dtype and result.device == source.device
    assert result.stride() == source.stride()
    parts = torch.view_as_real(result.cpu()).reshape(-1, 2).float()
    assert (parts.mean(0).abs() < 0.025).all()
    torch.testing.assert_close(parts.var(0), torch.full((2,), 0.5), atol=0.025, rtol=0)


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_randn_keeps_complex_dtype(dtype):
    """Not named in the issue, but the same converter path."""
    _require_dcu()
    tensor = torch.randn(4, dtype=dtype, device="flagos:0")
    assert tensor.dtype == dtype
    assert tensor.device.type == "flagos"


@pytest.mark.parametrize(
    "dtype,real_dtype",
    ((torch.complex64, torch.float32), (torch.complex128, torch.float64)),
)
def test_abs_of_complex_is_real_and_correct(dtype, real_dtype):
    """abs() of a complex tensor is the matching-precision real dtype."""
    _require_dcu()
    host = torch.tensor([3 + 4j, -1 - 1j, 0 + 2j], dtype=dtype)
    result = torch.abs(host.to("flagos:0"))
    assert result.dtype == real_dtype
    assert result.device.type == "flagos"
    torch.testing.assert_close(result.cpu(), torch.abs(host))


@pytest.mark.parametrize(
    "dtype,exponent,rtol",
    [(torch.complex64, 80, 2e-6), (torch.complex128, 600, 2e-12)],
)
@pytest.mark.parametrize("layout", ["transposed", "stepped-offset", "empty"])
def test_complex_abs_preserves_special_values_and_layout(dtype, exponent, rtol, layout):
    _require_dcu()
    large, small = 2.0**exponent, 2.0**-exponent
    inf, nan = float("inf"), float("nan")
    host = torch.tensor(
        [
            [
                3 + 4j,
                complex(-0.0, -0.0),
                complex(large, -large),
                complex(small, small),
            ],
            [
                complex(inf, -inf),
                complex(inf, nan),
                complex(nan, -inf),
                complex(-inf, 4),
            ],
            [complex(nan, 0), complex(0, nan), complex(nan, nan), 1 - 1j],
        ],
        dtype=dtype,
    )
    if layout == "stepped-offset":
        host = torch.stack((torch.zeros_like(host), host), dim=-1).flatten(1)
    device = host.to("flagos:0")

    def view(tensor):
        if layout == "transposed":
            return tensor.as_strided((4, 3), (1, 4))
        if layout == "stepped-offset":
            return tensor.as_strided((3, 4), (8, 2), 1)
        return tensor.as_strided((4, 0), (1, 4))

    expected = view(host).abs()
    result = view(device).abs()
    assert result.device == device.device
    assert result.stride() == expected.stride()
    actual = result.cpu()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=0, equal_nan=True)
    assert not torch.signbit(actual[expected == 0]).any()


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_ones_and_fill_keep_complex_dtype(dtype):
    """`ones` composes through `fill_`; both divert through the same escape."""
    _require_dcu()
    tensor = torch.ones(4, dtype=dtype, device="flagos:0")
    assert tensor.dtype == dtype
    assert tensor.device.type == "flagos"
    torch.testing.assert_close(tensor.cpu(), torch.ones(4, dtype=dtype))

    filled = torch.empty(3, dtype=dtype, device="flagos:0").fill_(1 + 2j)
    assert filled.dtype == dtype
    torch.testing.assert_close(filled.cpu(), torch.full((3,), 1 + 2j, dtype=dtype))


def test_complex_abs_keeps_the_configured_route():
    _require_dcu()
    code = """
import torch_fl
import torch

torch.ops.flagos.strict_host_routes(True)
torch.abs(torch.tensor([-3., 4.]).to("flagos:0"))
for dtype in (torch.complex64, torch.complex128):
    host = torch.tensor([3 + 4j, 1 - 1j], dtype=dtype)
    torch.testing.assert_close(torch.abs(host.to("flagos:0")).cpu(), host.abs())
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "FLAGOS_LOG": "dispatch,fallback"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "[flagos cpu_fallback]" not in result.stderr, result.stderr
    routes = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("[flagos dispatch] abs -> ")
    ]
    expected = [
        f"[flagos dispatch] abs -> {routed_backend('abs', dtype=dtype)}"
        for dtype in ("Float", "ComplexFloat", "ComplexDouble")
    ]
    assert routes == expected, result.stderr
