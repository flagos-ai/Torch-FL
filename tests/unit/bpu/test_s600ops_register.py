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

"""End-to-end checks for installing the s600ops eager backend.

Registration happens at `import torch_fl`, so each case runs in its own
subprocess with `FLAGOS_BPU_BACKEND` already set. Keeping these out of
`test_s600ops_device.py` also keeps the parent process from holding an open
BPU core while the child opens its own; the two would contend for the device.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

torch_fl = pytest.importorskip("torch_fl")

from torch_fl.accelerator.bpu import s600ops as S  # noqa: E402

pytestmark = pytest.mark.skipif(
    torch_fl._build_accelerator() not in ("bpu", "drobotics"),
    reason="requires a build with FLAGOS_ACCELERATOR=bpu",
)


def _library() -> str:
    try:
        return str(S.find_library())
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


# ---------------------------------------------------------------------------
# public path: FLAGOS_BPU_BACKEND=s600ops, and the default stays off
# ---------------------------------------------------------------------------

_DEVICE_SCRIPT = """
import os, sys
os.environ["FLAGOS_DISABLE_CUDA_SHIM"] = "1"
import torch, torch_fl
from torch_fl.accelerator.bpu import eager

d = eager.active()
assert d is not None, "eager backend was not installed"
assert d.backend == "s600ops", d.backend
assert os.environ.get("FLAGOS_BPU_OPLIB") in (None, ""), "OPLIB leaked in"

dev = "flagos"
torch.manual_seed(0)
for dtype in (torch.float32, torch.float16):
    a = torch.randn(100, dtype=dtype)
    b = torch.randn(100, dtype=dtype)
    da, db = a.to(dev), b.to(dev)
    torch.testing.assert_close((da + db).cpu(), a + b, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close((da * db).cpu(), a * b, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(da.relu().cpu(), a.relu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close((-da).cpu(), -a, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close((da * 2.0).cpu(), a * 2.0, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(torch.sin(da).cpu(), torch.sin(a), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(torch.exp(da).cpu(), torch.exp(a), rtol=1e-3, atol=1e-3)
    inp = a.clone().to(dev)
    inp.relu_()
    want = a.clone()
    want.relu_()
    torch.testing.assert_close(inp.cpu(), want, rtol=1e-3, atol=1e-3)
    acc = a.clone().to(dev)
    acc.add_(b.to(dev))
    torch.testing.assert_close(acc.cpu(), a + b, rtol=1e-3, atol=1e-3)

# The 21 elementwise program ops (f32 only). Pairs are (device, cpu) and must
# match within the same 1e-3 contract.
import torch.nn.functional as F

p = torch.randn(100)
dp = p.to(dev)
sp = p.abs() + 0.05
dsp = sp.to(dev)
q = p.clamp(-3, 3)
dq = q.to(dev)
t = p.clamp(-1.2, 1.2)
dt = t.to(dev)
pair_checks = [
    ("log", torch.log(dsp), torch.log(sp)),
    ("sigmoid", torch.sigmoid(dp), torch.sigmoid(p)),
    ("rsqrt", torch.rsqrt(dsp), torch.rsqrt(sp)),
    ("abs", torch.abs(dp), torch.abs(p)),
    ("tanh", torch.tanh(dp), torch.tanh(p)),
    ("silu", F.silu(dp), F.silu(p)),
    ("leaky_relu", F.leaky_relu(dp, 0.2), F.leaky_relu(p, 0.2)),
    ("elu", F.elu(dp), F.elu(p)),
    ("gelu", F.gelu(dp), F.gelu(p)),
    ("softplus", F.softplus(dp), F.softplus(p)),
    ("erf", torch.erf(dp), torch.erf(p)),
    ("sinh", torch.sinh(dq), torch.sinh(q)),
    ("cosh", torch.cosh(dq), torch.cosh(q)),
    ("sign", torch.sign(dp), torch.sign(p)),
    ("ceil", torch.ceil(dp), torch.ceil(p)),
    ("floor", torch.floor(dp), torch.floor(p)),
    ("round", torch.round(dp), torch.round(p)),
    ("tan", torch.tan(dt), torch.tan(t)),
    ("pow", torch.pow(dsp, 1.5), torch.pow(sp, 1.5)),
    ("pow_scalar", dsp ** 2.5, sp ** 2.5),
    (
        "remainder",
        torch.remainder(dp, torch.full((100,), 1.5).to(dev)),
        torch.remainder(p, torch.full((100,), 1.5)),
    ),
]
for name, got, want in pair_checks:
    torch.testing.assert_close(got.cpu(), want, rtol=1e-3, atol=1e-3, msg=name)

# A short chain, so several kernels and the UCP->s600ops output path run
# back to back rather than one isolated call.
a = torch.randn(64)
b = torch.randn(64)
da, db = a.to(dev), b.to(dev)
x = da + db
x = x * 2.0
x = x.relu()
x = torch.exp(-x)
x = x / (x + 0.5)
r = a + b
r = r * 2.0
r = r.relu()
r = torch.exp(-r)
r = r / (r + 0.5)
torch.testing.assert_close(x.cpu(), r, rtol=1e-3, atol=1e-3)

model = torch.nn.Sequential(
    torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4)
).eval()
inp = torch.randn(3, 8)
with torch.no_grad():
    want = model(inp)
    got = model.to(dev)(inp.to(dev))
torch.testing.assert_close(got.cpu(), want, rtol=1e-3, atol=1e-3)

assert d.stats["hit"] > 30, d.stats
assert d.stats["miss_shape"] == 0, d.stats
assert d.stats["miss_op"] == 0, d.stats
assert d.stats["miss_param"] == 0, d.stats
# f16 sin and f16 exp are the two deliberate reference fallbacks: the s600
# f16 unary kernel is a few 1e-3 off and misses the 1e-3 contract. Everything
# above is f32, so all 21 program ops land on the device.
assert d.stats["miss_dtype"] == 2, d.stats
hbdk = [m for m in sys.modules if "hbdk" in m or "hbm" in m or m == "hbm_runtime"]
assert not hbdk, hbdk
print(d.summary())
"""

_DEFAULT_SCRIPT = """
import os
os.environ["FLAGOS_DISABLE_CUDA_SHIM"] = "1"
import torch, torch_fl
from torch_fl.accelerator.bpu import eager

assert eager.eager_backend() is None, eager.eager_backend()
assert eager.active() is None, eager.active()
a = torch.randn(100)
b = torch.randn(100)
da, db = a.to("flagos"), b.to("flagos")
torch.testing.assert_close((da + db).cpu(), a + b, rtol=1e-3, atol=1e-3)
torch.testing.assert_close(da.relu().cpu(), a.relu(), rtol=1e-3, atol=1e-3)
print("default ok")
"""


def _run_script(script: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    for key in ("FLAGOS_BPU_BACKEND", "FLAGOS_BPU_OPLIB", "FLAGOS_BPU_CORES"):
        env.pop(key, None)
    env["FLAGOS_DISABLE_CUDA_SHIM"] = "1"
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_s600ops_backend_end_to_end_on_device():
    proc = _run_script(
        _DEVICE_SCRIPT,
        {"FLAGOS_BPU_BACKEND": "s600ops", "S600OPS_LIB": _library()},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "bpu s600ops:" in proc.stdout


def test_default_configuration_installs_no_eager_backend():
    proc = _run_script(_DEFAULT_SCRIPT, {})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "default ok" in proc.stdout
