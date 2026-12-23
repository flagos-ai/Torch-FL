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

import pytest
import torch

import torch_fl


def _is_nvidia_native() -> bool:
    return (
        torch_fl._platform.build_info().vendor == "nvidia"
        and torch_fl.flagos.is_available()
    )


@pytest.mark.anyplatform
def test_separate_streams_and_default_stream_event_mapping():
    if not _is_nvidia_native():
        pytest.skip("NVIDIA FlagOS native runtime required")

    default = torch.flagos.current_stream(0)
    side = torch.flagos.Stream(device=0)
    assert side.stream_id != default.stream_id

    # Entering a CUDA stream context on the default stream must not raise
    # `invalid StreamId1` when libflagos uses cudaStreamLegacy (0x1).
    cuda_default = torch.cuda.current_stream(0)
    assert cuda_default.stream_id == 0

    with torch.flagos.stream(side):
        assert torch.flagos.current_stream(0).stream_id == side.stream_id
        mirrored = torch.cuda.current_stream(0)
        assert mirrored.cuda_stream == side.cuda_stream

    assert torch.flagos.current_stream(0).stream_id == default.stream_id


@pytest.mark.anyplatform
def test_per_stream_record_stream_and_expandable_segment_empty_cache():
    if not _is_nvidia_native():
        pytest.skip("NVIDIA FlagOS native runtime required")

    device = torch.device("flagos:0")
    s1 = torch.flagos.Stream(device=0)
    s2 = torch.flagos.Stream(device=0)

    # Large allocations (> 1 MiB) exercise expandable segments when enabled.
    with torch.flagos.stream(s1):
        buf = torch.ones((4096, 2048), device=device, dtype=torch.float32)  # 32 MiB
        buf.mul_(2.0)
        buf.record_stream(s2)

    with torch.flagos.stream(s2):
        res = buf.sum()

    del buf
    torch.flagos.synchronize()
    assert float(res.cpu()) == pytest.approx(4096 * 2048 * 2.0, rel=1e-5)

    # Releasing cached blocks should unmap expandable chunks cleanly and allow
    # immediate re-allocation without error.
    torch.flagos.empty_cache()
    reused = torch.zeros((4096, 2048), device=device, dtype=torch.float32)
    reused.add_(3.0)
    torch.flagos.synchronize()
    assert float(reused[0, 0].cpu()) == pytest.approx(3.0)


@pytest.mark.anyplatform
def test_rng_state_roundtrip_and_fork_rng_on_nvidia():
    if not _is_nvidia_native():
        pytest.skip("NVIDIA FlagOS native runtime required")

    device = torch.device("flagos:0")
    torch.flagos.manual_seed(1234)
    saved = torch.flagos.get_rng_state(device)
    first = torch.randn(4096, device=device).cpu()
    second = torch.randn(4096, device=device).cpu()
    assert not torch.equal(first, second)

    torch.flagos.set_rng_state(saved, device)
    replay_first = torch.randn(4096, device=device).cpu()
    replay_second = torch.randn(4096, device=device).cpu()
    torch.testing.assert_close(replay_first, first, rtol=0, atol=0)
    torch.testing.assert_close(replay_second, second, rtol=0, atol=0)
