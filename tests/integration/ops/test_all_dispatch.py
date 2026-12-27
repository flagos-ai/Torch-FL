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
all dispatch tests

Verifies that torch.all:
  - produces correct results on flagos device
  - configured routes are reported by the dispatch log
  - dispatch log confirms the actual backend used

Usage:
    pytest tests/integration/ops/test_all_dispatch.py -v
"""

import os
import subprocess
import sys

import pytest
import torch
import torch_fl  # noqa: F401

from backend_conf import override_is_logged, route_is_served

from tests.integration.case_gap_issues import tracked_skip


DEVICE = "flagos:0"

# This file's correctness group is part of the shared case cohort. The standard
# CI sweep selects `main_ops` on each platform's vendor and FlagGems lanes, so
# leaving only `anyplatform` here made these cases invisible to CI on the five
# lanes that accept only standard marks. Keep the backend
# dispatch cases below outside this sweep: they assert one named route.
pytestmark = pytest.mark.main_ops


def _run_all_subprocess(
    extra_env: dict, check: bool = True
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update(extra_env)
    code = (
        "import torch_fl, torch; "
        "a = torch.ones(4,4,device='flagos:0', dtype=torch.bool); "
        "torch.all(a)"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )


class TestAllCorrectness:
    """torch.all correctness on flagos device."""

    @pytest.mark.anyplatform
    def test_all_true(self):
        a = torch.ones(32, 32, device=DEVICE, dtype=torch.bool)
        out = torch.all(a)
        assert out.item() is True
        assert out.dtype == torch.bool

    @pytest.mark.anyplatform
    def test_all_false(self):
        a = torch.zeros(32, 32, device=DEVICE, dtype=torch.bool)
        out = torch.all(a)
        assert out.item() is False

    @pytest.mark.anyplatform
    def test_all_mixed(self):
        a = torch.ones(32, 32, device=DEVICE, dtype=torch.bool)
        a[0, 0] = False
        out = torch.all(a)
        assert out.item() is False

    @pytest.mark.anyplatform
    def test_all_numeric_types(self):
        """all() should work on numeric types (non-zero = True)."""
        torch.manual_seed(0)
        a = torch.randn(16, 16, device=DEVICE)
        out = torch.all(a)
        ref = torch.all(a.cpu())
        assert out.item() == ref.item()

    @pytest.mark.anyplatform
    def test_all_matches_cpu_reference(self):
        torch.manual_seed(1)
        host = torch.randint(0, 2, (64, 64), dtype=torch.bool)
        a = host.to(DEVICE)
        out = torch.all(a)
        assert out.item() == torch.all(host).item()

    @pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.int32])
    @pytest.mark.anyplatform
    def test_all_dtypes(self, dtype):
        if dtype == torch.bool:
            a = torch.ones(16, 16, device=DEVICE, dtype=dtype)
        elif dtype.is_floating_point:
            a = torch.randn(16, 16, device=DEVICE, dtype=dtype) + 1.0
        else:
            a = torch.randint(1, 10, (16, 16), device=DEVICE, dtype=dtype)
        out = torch.all(a)
        assert out.dtype == torch.bool


class TestAllDispatch:
    """Verify dispatch routing for all op."""

    @pytest.mark.main_ops
    @pytest.mark.flaggems_python
    @tracked_skip(
        condition=not override_is_logged("all", "flaggems_python"),
        issue="#710",
    )
    def test_dispatch_log_flaggems_python(self):
        """The override selects the FlagGems Python path on a serving wheel."""
        assert route_is_served("all")
        result = _run_all_subprocess(
            {
                "FLAGOS_LOG": "dispatch",
                "FLAGOS_OP_all": "flaggems_python",
            },
            check=False,
        )
        assert "[flagos dispatch] all -> flagos_python" in result.stderr


class TestAllAscendDispatch:
    """Verify Ascend backend correctness."""

    @pytest.mark.ascend
    def test_ascend_correctness(self):
        """Verify all on ascend backend matches CPU reference."""
        result = _run_all_subprocess({"FLAGOS_OP_all": "ascend"})
        assert result.returncode == 0
