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

"""Shared capabilities for the cross-backend AMP contract.

Loaded as a pytest plugin, so torch must not be imported at module scope: the
integration conftest imports torch_fl after plugin loading and importing torch
first breaks the device asset preload order.
"""

from dataclasses import dataclass

import pytest

from platform_support import detect_platform


#: Device used by every AMP contract test.
AMP_DEVICE = "flagos:0"

#: Backends whose device AMP kernels are their own: the autocast policy lists
#: dispatch straight to vendor operator libraries (aclnn, topsaten, mudnn).
AMP_NATIVE_DEVICE_PLATFORMS = frozenset({"ascend", "gcu", "musa"})


@dataclass(frozen=True)
class AmpCapabilities:
    """Observable AMP features expected from the active backend."""

    platform: str
    device: bool
    convolution: bool
    grad_scaler: bool


def capabilities_for_platform(
    platform: str, *, cpu_fallback_allowed: bool = False
) -> AmpCapabilities:
    """Describe the AMP features each backend actually provides.

    The autocast policy lists are shared by every backend, so what differs is
    which device routes exist behind them. Convolution and GradScaler are
    tracked separately because a backend can provide one without the other:
    GCU needed `convolution_overrideable` added before the lower-precision
    convolution policy could run at all, while MUSA reaches the unscale and
    scale-update ops through the fallback rather than native routes.

    The ordinary MetaX wheel passes this contract with CPU fallback enabled.
    Policy-state tests also run on platforms outside the measured device cohort.
    """
    device = platform in AMP_NATIVE_DEVICE_PLATFORMS or (
        platform == "metax" and cpu_fallback_allowed
    )
    return AmpCapabilities(
        platform=platform,
        device=device,
        convolution=device,
        grad_scaler=device,
    )


@pytest.fixture(scope="session")
def amp_capabilities():
    """AMP capabilities for the active hardware/backend."""
    platform = detect_platform()
    if platform == "metax":
        import torch

        return capabilities_for_platform(
            platform, cpu_fallback_allowed=torch.ops.flagos.cpu_fallback_allowed()
        )
    return capabilities_for_platform(platform)


@pytest.fixture(scope="session")
def amp_device():
    """Device string shared by the AMP contract."""
    return AMP_DEVICE


def require(capabilities: AmpCapabilities, feature: str) -> None:
    """Skip the calling test when the backend does not provide `feature`."""
    if not getattr(capabilities, feature):
        if capabilities.platform == "metax":
            pytest.skip(
                f"MetaX's measured AMP {feature} contract requires CPU fallback"
            )
        pytest.skip(f"{capabilities.platform} has no AMP {feature} routes")
