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

"""The `cuda` alias must install on a build whose CUDA probe torch_fl rewrote.

`cuda.install_alias` returns early when a real CUDA device is present, because
on the CUDA and boxing backends `cuda` already names genuine hardware. The
question it has to answer is therefore "does *torch* report a CUDA device", and
that is not what `torch.cuda.is_available()` answers once torch_fl is imported:
`torch_fl.compile.inductor_backend._patch_native_cuda_probe` repoints that
attribute at the flagos device count so Inductor's CUDA-shaped FakeTensor probe
finds the accelerator on a build without a CUDA runtime.

Reading that redirect made the guard answer "yes, there is CUDA" on MUSA, the
alias never installed, and every hardcoded `"cuda"` in the ecosystem kept dying
in `torch.cuda._lazy_init` -- including the `torch.cuda.current_device()` call
dynamo's `cuda_extra_check` makes while building compilation metrics, so
`torch.compile(model, fullgraph=True)` could not compile at all.

The guard now reads `_real_cuda_is_available`, which answers from the probe
captured in `_phase_ecosystem` immediately before the alias runs. That point is
load-bearing in both directions: late enough for the CUDA-ABI compat layers to
have installed their constant-True probe (a CPU torch wheel paired with an
external `libtorch_cuda.so` really does have CUDA), and early enough that
torch_fl has not yet replaced the attribute with a probe that answers True on
every build with a flagos device. The first two tests pin that structure; the
rest pin the behaviour, each in a fresh interpreter because the alias is decided
once, at import.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

torch_fl = pytest.importorskip("torch_fl")
cuda = pytest.importorskip("torch_fl.compat.cuda")


def test_the_guard_asks_the_helper_not_the_probe_it_wrote():
    """Structural: the guard must not read the attribute it is deciding about."""
    function = ast.parse(inspect.getsource(cuda.install_alias)).body[0]
    guard_tests = [
        ast.unparse(statement.test)
        for statement in function.body
        if isinstance(statement, ast.If)
    ]
    assert "has_real_cuda()" in guard_tests, guard_tests
    assert "torch.cuda.is_available()" not in guard_tests, guard_tests


def test_the_helper_answers_from_the_captured_probe(monkeypatch):
    """The helper answers from the probe captured before the alias runs.

    After the alias, both the live attribute and the
    ``_flagos_original_is_available`` stash carry a torch_fl lambda -- the stash
    is written from the *already redirected* attribute, so it is torch_fl's
    value too. The helper must ignore both and report the captured answer.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "_flagos_original_is_available", lambda: True, raising=False
    )
    monkeypatch.setattr(cuda, "_cuda_probe", lambda: False)
    assert cuda.has_real_cuda() is False

    # ... and the other way, so this is not passing by accident of one value.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cuda, "_cuda_probe", lambda: True)
    assert cuda.has_real_cuda() is True


@pytest.mark.parametrize(
    ("cuda_allocator", "cuda_alias", "transfer_alias", "expect_alias"),
    [
        (False, "1", "0", True),
        (True, "1", "0", False),
        (True, "1", "1", True),
        (True, "0", "1", False),
    ],
)
def test_tensor_cuda_transfer_alias(
    monkeypatch, cuda_allocator, cuda_alias, transfer_alias, expect_alias
):
    original = torch.Tensor.cuda
    original_device = torch.device
    original_stream = torch.cuda.current_stream

    def driver_probe():
        return True

    monkeypatch.setattr(torch.cuda, "is_available", driver_probe)
    monkeypatch.setattr(torch.Tensor, "cuda", original)
    monkeypatch.setattr(cuda, "_cuda_probe", cuda._cuda_probe)
    monkeypatch.setattr(cuda, "_tensor_cuda_alias", None)
    monkeypatch.setattr(cuda, "_native_cuda_tensor_transfers", None)
    monkeypatch.setenv("FLAGOS_ALIAS_CUDA", cuda_alias)
    monkeypatch.setenv("FLAGOS_ALIAS_CUDA_TRANSFERS", transfer_alias)

    def dispatch_has_kernel(operator, key):
        assert (operator, key) == ("aten::empty.memory_format", "CUDA")
        return cuda_allocator

    monkeypatch.setattr(
        torch._C, "_dispatch_has_kernel_for_dispatch_key", dispatch_has_kernel
    )
    cuda.install_alias(torch.flagos)

    assert torch.cuda.is_available is driver_probe
    assert torch.cuda.current_stream is original_stream
    assert torch.device is original_device
    assert cuda.tensor_transfers_are_aliased() is expect_alias
    assert cuda.has_native_cuda_tensor_transfers() is cuda_allocator
    if not cuda_allocator:
        monkeypatch.setattr(
            torch._C, "_dispatch_has_kernel_for_dispatch_key", lambda *args: True
        )
        assert not cuda.has_native_cuda_tensor_transfers()
    if not expect_alias:
        assert torch.Tensor.cuda is original
        return

    class TensorTransfer:
        def to(self, device, *, non_blocking, memory_format):
            return str(device), non_blocking, memory_format

    transfer = TensorTransfer()
    assert torch.Tensor.cuda(transfer) == ("flagos", False, torch.preserve_format)
    assert torch.Tensor.cuda(transfer, 2, True, memory_format=torch.channels_last) == (
        "flagos:2",
        True,
        torch.channels_last,
    )
    with pytest.raises(RuntimeError, match="Expected a CUDA device"):
        torch.Tensor.cuda(transfer, "cpu")


def test_the_probe_is_captured_after_vendor_compat_and_before_the_alias():
    """The capture point is what makes the answer mean "CUDA is reachable".

    Captured at ``_phase_claim`` it sees the pristine CPU wheel's ``False``, even
    on the CUDA boxing lane where the vendor compat layer has paired that wheel
    with an external ``libtorch_cuda.so`` and CUDA genuinely works; the alias
    then installs and the nvidia Triton backend is stood down, so every
    ``torch.compile`` dies with "Could not find an active GPU backend".
    Captured after the alias, it sees torch_fl's own lambda, which is True on
    every build with a flagos device.
    """
    ecosystem = inspect.getsource(torch_fl._phase_ecosystem)
    assert ecosystem.index("device.prepare_cuda(") < ecosystem.index(
        "cuda.install_alias("
    )
    install = inspect.getsource(cuda.install_alias)
    assert install.index("_cuda_probe = torch.cuda.is_available") < install.index(
        "if has_real_cuda()"
    )
    assert install.index("if has_real_cuda()") < install.index(
        "torch.cuda.is_available ="
    )


def test_vendor_device_aliases_cover_every_native_vendor():
    """A vendor's own device name must map to flagos on that vendor's build.

    torch_fl never imports the vendor package (torch_musa / torch_txda), so the
    privateuse1 backend is registered as "flagos" and the vendor's name is not a
    valid device type here. That is not cosmetic: FlagTree's TsingMicro Triton
    driver resolves its active device as `torch.device("txda", ...)` while
    Triton's hint manager is imported, and FlagGems' tsingmicro descriptor names
    the device "txda" too, so an unmapped name makes `import flag_gems` raise.
    """
    # Keyed by what the build record holds, which is the vendor; the platform
    # ids (musa, ...) are what setup.py normalises into these keys.
    assert cuda._VENDOR_DEVICE_ALIASES["mthreads"] == ("cuda", "musa")
    assert cuda._VENDOR_DEVICE_ALIASES["tsingmicro"] == ("cuda", "txda")
    # Cambricon is the one row without "cuda": MLU has no CUDA runtime, and a
    # flagos tensor there is cnrt memory, so reinterpreting a device string as
    # CUDA would be a correctness break rather than a convenience. Its row exists
    # for Triton's mlu driver, which builds autotune scratch as
    # torch.empty(..., device='mlu') -- the name torch_mlu would have registered.
    assert cuda._VENDOR_DEVICE_ALIASES["cambricon"] == ("mlu",)
    # Every accelerator with a vendor-private device name is listed; the rest
    # (nvidia/ascend/...) only ever see "cuda" or a name torch already knows.
    # A row that does not start with "cuda" is a platform with no CUDA runtime
    # at all, and must be named here rather than appear by accident.
    no_cuda_runtime = {"cambricon"}
    for accelerator, aliases in cuda._VENDOR_DEVICE_ALIASES.items():
        if accelerator in no_cuda_runtime:
            assert "cuda" not in aliases, accelerator
            continue
        assert aliases[0] == "cuda", accelerator


_CHILD = textwrap.dedent(
    """
    import json
    import os

    import torch
    import torch_fl
    from torch_fl.compat import cuda

    def device_type(dev):
        try:
            return torch.device(dev).type
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    def probe(fn):
        try:
            return fn().device.type
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    state = {
        "autoload": os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"),
        "alias_env": os.environ.get("FLAGOS_ALIAS_CUDA"),
        # Whether this build rewrote torch's CUDA probe at all.
        "redirected": hasattr(torch.cuda, "_flagos_original_is_available"),
        "cuda_is_available": bool(torch.cuda.is_available()),
        "real_cuda": cuda.has_real_cuda(),
        "alias_active": cuda.is_active(),
        "legacy_alias_active": torch_fl._cuda_alias_active,
        "device_is_wrapped": torch.device is not torch._C.device,
        "synchronize_is_flagos": torch.cuda.synchronize is torch.flagos.synchronize,
        "current_device_is_flagos": (
            torch.cuda.current_device is torch.flagos.current_device
        ),
        "device_cuda": device_type("cuda"),
        "device_cuda_1": device_type("cuda:1"),
        # The vendor's own name for the row this build takes, spelled out here
        # rather than read from _VENDOR_DEVICE_ALIASES: the test has to state
        # what "txda" *should* resolve to, not ask the code under test.
        "vendor_device": device_type(
            {"mthreads": "musa", "tsingmicro": "txda", "cambricon": "mlu"}.get(
                torch_fl._build_accelerator(), "cuda"
            )
        ),
        "randn_cuda": probe(lambda: torch.randn(2, device="cuda")),
        "zeros_cuda": probe(lambda: torch.zeros(2).cuda()),
    }
    print(json.dumps(state))
    """
)


def _child_state(alias_env: str) -> dict:
    """Import torch and torch_fl in a fresh interpreter, and report the result.

    `TORCH_DEVICE_BACKEND_AUTOLOAD` is cleared for the same reason
    `tests/manual/transformers_hf_tests.py` clears it for its children: torch_fl
    then runs from an explicit `import torch_fl` rather than from inside
    `import torch`, which is the order the ecosystem reaches it in -- a
    transformers script imports torch_fl last, and MUSA never autoloads at all.
    """
    env = {
        **os.environ,
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "FLAGOS_ALIAS_CUDA": alias_env,
    }
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    state = json.loads(proc.stdout.strip().splitlines()[-1])
    assert state["legacy_alias_active"] == state["alias_active"]
    return state


@pytest.mark.parametrize("alias_env", ["1", ""])
def test_the_alias_installs_when_the_probe_was_redirected(alias_env):
    """The regression: on MUSA this reached `return` and nothing past it ran."""
    state = _child_state(alias_env)
    if not state["redirected"]:
        pytest.skip("build leaves torch.cuda.is_available alone; nothing to confuse")

    if state["real_cuda"]:
        # Genuine CUDA, so the alias must keep out of the way. Reachable only on
        # a host that both has CUDA and runs a native-accelerator build.
        assert state["alias_active"] is False
        return

    assert state["alias_active"] is True
    assert state["device_is_wrapped"] is True
    # The ecosystem probe still finds the accelerator ...
    assert state["cuda_is_available"] is True
    # ... and the calls it makes on the strength of that answer are flagos's.
    assert state["synchronize_is_flagos"] is True, state
    assert state["current_device_is_flagos"] is True, state
    assert state["device_cuda"] == "flagos", state
    assert state["device_cuda_1"] == "flagos", state
    assert state["randn_cuda"] == "flagos", state
    assert state["zeros_cuda"] == "flagos", state


def test_the_alias_stays_off_when_it_is_opted_out_of():
    state = _child_state("0")
    if not state["redirected"]:
        pytest.skip("build leaves torch.cuda.is_available alone; nothing to confuse")
    assert state["alias_active"] is False, state
    assert state["device_is_wrapped"] is False, state
    assert state["device_cuda"] == "cuda", state


@pytest.mark.parametrize("alias_env", ["1", ""])
def test_the_vendor_device_name_is_aliased_on_a_native_vendor_build(alias_env):
    """A vendor's own device name resolves to flagos, without needing the
    CUDA-probe redirect the test above gates on.

    Asserted from the alias table rather than from a fixed name because this
    suite runs on every platform: a build with no vendor-private device name has
    nothing to check and passes trivially.
    """
    state = _child_state(alias_env)
    aliases = cuda._VENDOR_DEVICE_ALIASES.get(torch_fl._build_accelerator(), ())
    no_cuda_runtime = bool(aliases) and "cuda" not in aliases
    if not state["alias_active"] and not no_cuda_runtime:
        # Genuine CUDA, or the alias is opted out: nothing is remapped, so the
        # vendor name is either real or invalid and not this test's business.
        # `alias_active` and not the post-import `real_cuda`: the guard decides
        # during import, and torch_fl repoints `torch.cuda.is_available` at the
        # flagos device count later in the same import, so reading it here
        # answers a question the guard never asked.
        pytest.skip("alias not installed on this host")
    if no_cuda_runtime:
        # Cambricon: the row carries the vendor's own name only. "cuda" is
        # deliberately left unremapped -- a flagos tensor there is cnrt memory,
        # so answering "cuda" for it would be wrong rather than convenient --
        # and the alias that has to work is the vendor's name below.
        assert state["device_cuda"] != "flagos", state
    else:
        assert state["device_cuda"] == "flagos", state
    if state["vendor_device"] == "cuda":
        pytest.skip("build has no vendor-private device name to alias")
    assert state["vendor_device"] == "flagos", state
