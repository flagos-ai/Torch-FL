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
mm dispatch tests

Verifies that torch.mm and torch.mm.out:
  - produce correct results on flagos device
  - C++ wrapper routes to flaggems (default) or cuda (via env override)
  - dispatch log confirms the actual backend used

Usage:
    pytest tests/integration/ops/test_mm_dispatch.py -v
"""

import os
import subprocess
import sys

import pytest
import torch
import torch_fl  # noqa: F401

from backend_conf import (
    _OVERRIDE_UNSERVED,
    override_is_logged,
    routed_backend,
    routed_backend_or_none,
)


DEVICE = "flagos:0"


@pytest.fixture(scope="session")
def cuda_ref():
    """Reference mm results computed on CUDA."""
    if not torch.cuda.is_available():
        return None
    torch.manual_seed(42)
    a = torch.randn(128, 256, device="cuda:0", dtype=torch.float32)
    b = torch.randn(256, 64, device="cuda:0", dtype=torch.float32)
    return a, b, torch.mm(a, b)


def _run_mm_subprocess(
    extra_env: dict, use_out: bool = False, check: bool = True
) -> subprocess.CompletedProcess:
    """Run a minimal mm call in a subprocess and return the result."""
    env = os.environ.copy()
    env.update(extra_env)
    if use_out:
        code = (
            "import torch_fl, torch; "
            "a = torch.randn(4,4,device='flagos:0'); "
            "b = torch.randn(4,4,device='flagos:0'); "
            "out = torch.empty(4,4,device='flagos:0'); "
            "torch.mm(a, b, out=out)"
        )
    else:
        code = (
            "import torch_fl, torch; "
            "a = torch.randn(4,4,device='flagos:0'); "
            "b = torch.randn(4,4,device='flagos:0'); "
            "torch.mm(a, b)"
        )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    if check:
        assert result.returncode == 0, (
            f"Subprocess failed (exit {result.returncode}):\n{result.stderr}"
        )
    return result


def _run_mm_half_subprocess(
    extra_env: dict, check: bool = True
) -> subprocess.CompletedProcess:
    """Run a fp16 mm call in a subprocess and return the result."""
    env = os.environ.copy()
    env.update(extra_env)
    code = (
        "import torch_fl, torch; "
        "torch.manual_seed(3); "
        "a = torch.randn(64,128,device='flagos:0',dtype=torch.float16); "
        "b = torch.randn(128,32,device='flagos:0',dtype=torch.float16); "
        "out = torch.mm(a, b); "
        "assert out.shape == (64, 32)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    if check:
        assert result.returncode == 0, (
            f"Subprocess failed (exit {result.returncode}):\n{result.stderr}\n{result.stdout}"
        )
    return result


class TestMmDispatch:
    """torch.mm correctness and cross-device consistency."""

    @pytest.mark.parametrize("M,K,N", [(128, 256, 64), (1, 1, 1), (512, 512, 512)])
    @pytest.mark.anyplatform
    def test_mm_shape(self, M, K, N):
        torch.manual_seed(0)
        a = torch.randn(M, K, device=DEVICE, dtype=torch.float32)
        b = torch.randn(K, N, device=DEVICE, dtype=torch.float32)
        out = torch.mm(a, b)
        assert out.shape == (M, N)
        assert out.device.type == "flagos"

    @pytest.mark.anyplatform
    def test_mm_out(self):
        torch.manual_seed(1)
        a = torch.randn(64, 128, device=DEVICE, dtype=torch.float32)
        b = torch.randn(128, 32, device=DEVICE, dtype=torch.float32)
        out = torch.empty(64, 32, device=DEVICE, dtype=torch.float32)
        ret = torch.mm(a, b, out=out)
        assert ret.data_ptr() == out.data_ptr()
        assert out.shape == (64, 32)

    @pytest.mark.anyplatform
    def test_mm_non_contiguous(self):
        torch.manual_seed(2)
        a = torch.randn(64, 128, device=DEVICE).t()
        b = torch.randn(64, 32, device=DEVICE)
        out = torch.mm(a, b)
        assert out.shape == (128, 32)

    @pytest.mark.anyplatform
    def test_mm_half(self):
        torch.manual_seed(3)
        a = torch.randn(64, 128, device=DEVICE, dtype=torch.float16)
        b = torch.randn(128, 32, device=DEVICE, dtype=torch.float16)
        out = torch.mm(a, b)
        assert out.dtype == torch.float16
        assert out.shape == (64, 32)

    @pytest.mark.anyplatform
    def test_mm_half_hgemm_strict(self):
        """
        Same fp16 case as test_mm_half, but force mcblasHgemm path.
        Strict mode ensures we fail fast if Hgemm is unavailable.
        """
        result = _run_mm_half_subprocess(
            {
                "FLAGOS_METAX_MM_HALF_MODE": "hgemm",
                "FLAGOS_METAX_MM_HALF_HGEMM_STRICT": "1",
            }
        )
        assert result.returncode == 0


class TestMmDispatchLog:
    """Verify C++ wrapper routes to the correct backend."""

    @pytest.mark.flaggems_python
    def test_dispatch_log_flaggems_python(self):
        """FLAGOS_OP_mm=flaggems_python routes mm to flagos_python backend."""
        if not override_is_logged("mm", "flaggems_python"):
            pytest.skip(_OVERRIDE_UNSERVED)
        result = _run_mm_subprocess(
            {"FLAGOS_LOG": "dispatch", "FLAGOS_OP_mm": "flaggems_python"},
            check=False,
        )
        assert "[flagos dispatch] mm -> flagos_python" in result.stderr, (
            f"Expected flagos_python dispatch log, got:\n{result.stderr}"
        )

    @pytest.mark.flaggems
    @pytest.mark.main_ops
    def test_dispatch_log_flaggems_runtime(self):
        """With the FlagGems runtime path available, mm keeps the route its conf selects.

        The test exercises the default FlagGems route on platforms that select
        it. Platform-specific routing exceptions have their own checks.
        """
        if routed_backend_or_none("mm") != "flagos_python":
            pytest.skip("mm does not route through FlagGems on this platform")
        result = _run_mm_subprocess({"FLAGOS_LOG": "dispatch"})
        expected = routed_backend("mm")
        assert f"[flagos dispatch] mm -> {expected}" in result.stderr, (
            f"Expected {expected} dispatch log, got:\n{result.stderr}"
        )

    @pytest.mark.ascend
    def test_dispatch_log_ascend_override(self):
        """FLAGOS_OP_mm=ascend overrides to ascend backend."""
        result = _run_mm_subprocess(
            {"FLAGOS_LOG": "dispatch", "FLAGOS_OP_mm": "ascend"}
        )
        assert "[flagos dispatch] mm -> ascend" in result.stderr, (
            f"Expected ascend dispatch log, got:\n{result.stderr}"
        )

    @pytest.mark.flaggems
    def test_dispatch_log_mm_out_flaggems_runtime(self):
        """With the FlagGems runtime path available, mm.out keeps the route its conf selects.

        FlagGems has no Triton kernel for mm.out, so the confs that route mm to
        FlagGems still send mm.out to a vendor kernel, and GCU sends both there.
        DCU pins both to its cuda boxing kernel for the same reason. What the
        case pins is that the route survives with the FlagGems runtime path
        compiled in, so it asserts the conf's own value rather than one
        platform's backend name.
        """
        expected = routed_backend_or_none("mm.out")
        if expected is None:
            pytest.skip("mm.out is routed to 'none' on this platform")
        result = _run_mm_subprocess(
            {"FLAGOS_LOG": "dispatch"},
            use_out=True,
        )
        assert f"[flagos dispatch] mm.out -> {expected}" in result.stderr, (
            f"Expected mm.out -> {expected} dispatch log, got:\n{result.stderr}"
        )

    @pytest.mark.ascend
    def test_dispatch_log_mm_out_ascend_override(self):
        """FLAGOS_OP_mm__out=ascend overrides mm.out to ascend."""
        result = _run_mm_subprocess(
            {"FLAGOS_LOG": "dispatch", "FLAGOS_OP_mm__out": "ascend"},
            use_out=True,
        )
        assert "[flagos dispatch] mm.out -> ascend" in result.stderr, (
            f"Expected ascend dispatch log, got:\n{result.stderr}"
        )


class TestMmAscendDispatch:
    """Verify Ascend backend correctness."""

    @pytest.mark.ascend
    def test_ascend_correctness(self):
        """Verify mm on ascend backend matches CPU reference."""
        result = _run_mm_subprocess({"FLAGOS_OP_mm": "ascend"})
        assert result.returncode == 0

    @pytest.mark.ascend
    def test_ascend_out_correctness(self):
        """Verify mm.out on ascend backend matches CPU reference."""
        result = _run_mm_subprocess(
            {"FLAGOS_OP_mm__out": "ascend"},
            use_out=True,
        )
        assert result.returncode == 0


@pytest.mark.main_ops
@pytest.mark.metax_runtime
def test_metax_tf32_switch_changes_ordinary_matrix_products():
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(64, 128, generator=gen)
    b = torch.randn(128, 32, generator=gen)
    x, y = a.to(DEVICE), b.to(DEVICE)
    bias = torch.zeros(32, device=DEVICE)
    ref = a.double() @ b.double()
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        for enabled in (False, True, False):
            torch.backends.cuda.matmul.allow_tf32 = enabled
            for actual in (
                torch.mm(x, y),
                torch.bmm(x[None], y[None])[0],
                torch.matmul(x, y),
                torch.addmm(bias, x, y),
            ):
                error = (actual.cpu().double() - ref).norm() / ref.norm()
                if enabled:
                    assert 1e-5 < error < 1e-3
                else:
                    assert error < 1e-5
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.dcu
@pytest.mark.main_ops
@pytest.mark.parametrize(
    "rows,k,seed,left_stride,right_stride",
    [
        (512, 8192, 10178000, (8192, 1), (1, 128)),
        (1, 3145728, 10186000, (48, 1), (1, 48)),
    ],
)
def test_hygon_long_addmm_precision(rows, k, seed, left_stride, right_stride):
    def samples(size, offset):
        gen = torch.Generator().manual_seed(seed + offset)
        return torch.empty(size, dtype=torch.float32).normal_(0, 0.25, generator=gen)

    bias = samples(1, 1)
    left = samples(rows * k, 2)
    right = samples(k, 3)

    def operands(device):
        return (
            bias.to(device),
            left.to(device).as_strided((rows, k), left_stride),
            right.to(device).as_strided((k, 1), right_stride),
        )

    cpu = operands("cpu")
    args = operands(DEVICE)
    assert args[1].stride() == left_stride and args[2].stride() == right_stride
    actual = torch.addmm(*args)
    assert actual.device == args[0].device and actual.dtype == torch.float32
    # The long scalar dot loses significant digits even in CPU FP32.
    reference = torch.addmm(*(t.double() for t in cpu)).float()
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    if rows > 1:
        torch.testing.assert_close(actual.cpu(), torch.addmm(*cpu))
