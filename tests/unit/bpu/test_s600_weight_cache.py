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

"""TAE fm16 weight-cache invalidation on the flagos device.

Both ``aten::mm`` and the batched ``TaeMmBatch`` path cache the prepared TAE
weight keyed by (data_ptr, K, N, layout). That key does not change when the
weight is updated in place, so ``W.zero_()`` used to leave the stale prepared
copy behind and return a plausible but wrong result. The cache must compare
the tensor version counter captured at preparation time and reprepare on a
mismatch. Inference tensors (created inside ``torch.inference_mode()``) have
no version counter at all; they must still produce the current values after
an in-place update.

The tests run against the real libs600ops TAE kernels, so they are skipped
when the installed library does not export the mm/batch entry points.

Run on a D-Robotics S600 board (from the repository root)::

    pytest tests/unit/bpu/test_s600_weight_cache.py -v
"""

from __future__ import annotations

import ctypes
import os

import pytest
import torch

torch_fl = pytest.importorskip("torch_fl")

DEV = "flagos"
K = 1024
N = 1024
RTOL = 2e-2
ATOL = 2e-2


def _libs600ops():
    path = os.environ.get("S600OPS_LIB")
    if path and os.path.isdir(path):
        path = os.path.join(path, "libs600ops.so")
    if not path:
        root = os.environ.get("S600OPS_ROOT")
        path = os.path.join(root, "libs600ops.so") if root else "libs600ops.so"
    try:
        return ctypes.CDLL(path)
    except OSError:
        return None


def _lib_has(name: str) -> bool:
    lib = _libs600ops()
    return lib is not None and hasattr(lib, name)


def _mm_supported(k: int = K, n: int = N) -> bool:
    lib = _libs600ops()
    if lib is None or not hasattr(lib, "s600_tae_mm_f16_supported"):
        return False
    try:
        return bool(lib.s600_tae_mm_f16_supported(1, k, n))
    except Exception:
        return False


def _has_mm_symbols() -> bool:
    return all(
        _lib_has(name)
        for name in (
            "s600_tae_mm_f16_supported",
            "s600_tae_mm_f16_weight_prepare",
            "s600_tae_mm_f16_weight_free",
            "s600_tae_mm_f16",
        )
    )


def _has_batch_symbols() -> bool:
    return all(
        _lib_has(name)
        for name in (
            "s600_tae_mm_f16_supported",
            "s600_tae_mm_f16_weight_prepare",
            "s600_tae_mm_f16_weight_free",
            "s600_tae_mm_f16_batch",
            "s600_open_multi",
        )
    )


requires_mm = pytest.mark.skipif(
    not (_has_mm_symbols() and _mm_supported()),
    reason="libs600ops has no usable s600_tae_mm_f16 symbols",
)
requires_batch = pytest.mark.skipif(
    not (_has_batch_symbols() and _mm_supported()),
    reason="libs600ops has no usable s600_tae_mm_f16_batch symbols",
)


def _close(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.device.type in ("privateuseone", "flagos"), got.device
    torch.testing.assert_close(got.cpu(), want.cpu(), rtol=RTOL, atol=ATOL)


def _zeroed(got: torch.Tensor) -> None:
    assert got.device.type in ("privateuseone", "flagos"), got.device
    torch.testing.assert_close(
        got.cpu(), torch.zeros_like(got.cpu()), rtol=0.0, atol=ATOL
    )


def _inference_weight(value: torch.Tensor) -> torch.Tensor:
    """Move ``value`` onto the device as an unversioned inference tensor."""
    with torch.inference_mode():
        weight = torch.empty(value.shape, dtype=value.dtype, device=DEV)
        weight.copy_(value)
    assert weight.is_inference()
    return weight


@requires_mm
@pytest.mark.parametrize("layout", ["contiguous_kn", "transposed_nk"])
def test_mm_reprepares_after_inplace_zero(layout):
    """A @ W twice with W.zero_() in between: the second result is zero."""
    torch.manual_seed(0)
    a = torch.randn(1, K, dtype=torch.float16)
    da = a.to(DEV)
    if layout == "contiguous_kn":
        w = torch.randn(K, N, dtype=torch.float16)
        dw = w.to(DEV)
        mm = lambda: torch.mm(da, dw)  # noqa: E731
    else:
        w = torch.randn(N, K, dtype=torch.float16)
        dw = w.to(DEV)
        mm = lambda: torch.mm(da, dw.t())  # noqa: E731

    first = mm()
    second = mm()  # version unchanged: cache hit
    reference = torch.mm(a, w if layout == "contiguous_kn" else w.t())
    _close(first, reference)
    assert torch.equal(first.cpu(), second.cpu())

    dw.zero_()
    after_zero = mm()
    _zeroed(after_zero)

    new_w = torch.randn_like(w)
    dw.copy_(new_w.to(DEV))
    refreshed = mm()
    _close(
        refreshed,
        torch.mm(a, new_w if layout == "contiguous_kn" else new_w.t()),
    )


@requires_batch
def test_batch_reprepares_after_inplace_zero():
    """The batched TAE path must invalidate its prepared copy the same way."""
    torch.manual_seed(1)
    a = torch.randn(1, K, dtype=torch.float16)
    w = torch.randn(N, K, dtype=torch.float16)  # nn.Linear layout
    da = a.to(DEV)
    dw = w.to(DEV)
    dx = da.view(1, 1, K)

    def run(out=None):
        if out is None:
            return torch_fl._C._s600_tae_mm_batch([dx], [dw], 1)[0]
        torch_fl._C._s600_tae_mm_batch_out([dx], [dw], [out], 1)
        return out

    first = run()
    second = run()
    _close(first, torch.mm(a, w.t()))
    assert torch.equal(first.cpu(), second.cpu())

    dw.zero_()
    after_zero = run()
    _zeroed(after_zero)

    new_w = torch.randn_like(w)
    dw.copy_(new_w.to(DEV))
    out = torch.empty((1, N), dtype=torch.float16, device=DEV)
    refreshed = run(out)
    _close(refreshed, torch.mm(a, new_w.t()))


@requires_batch
def test_batch_duplicate_weight_shares_one_prepared_copy():
    """Two jobs with the same weight in one batch still see an update."""
    torch.manual_seed(2)
    a = torch.randn(1, K, dtype=torch.float16)
    b = torch.randn(1, K, dtype=torch.float16)
    w = torch.randn(N, K, dtype=torch.float16)
    da, db, dw = a.to(DEV), b.to(DEV), w.to(DEV)
    da = da.view(1, 1, K)
    db = db.view(1, 1, K)

    outs = torch_fl._C._s600_tae_mm_batch([da, db], [dw, dw], 1)
    _close(outs[0], torch.mm(a, w.t()))
    _close(outs[1], torch.mm(b, w.t()))

    dw.zero_()
    outs = torch_fl._C._s600_tae_mm_batch([da, db], [dw, dw], 1)
    _zeroed(outs[0])
    _zeroed(outs[1])


@requires_mm
def test_mm_inference_weight_recomputes_after_inplace_zero():
    """Unversioned inference weights are never served from a stale cache."""
    torch.manual_seed(3)
    a = torch.randn(1, K, dtype=torch.float16)
    w = torch.randn(K, N, dtype=torch.float16)
    da = a.to(DEV)
    dw = _inference_weight(w)

    first = torch.mm(da, dw)  # A @ W
    _close(first, torch.mm(a, w))

    with torch.inference_mode():
        dw.zero_()
    _zeroed(torch.mm(da, dw))

    new_w = torch.randn_like(w)
    with torch.inference_mode():
        dw.copy_(new_w.to(DEV))
    _close(torch.mm(da, dw), torch.mm(a, new_w))


@requires_batch
def test_batch_inference_weight_recomputes_after_inplace_zero():
    """The batched path must also bypass caching for inference weights."""
    torch.manual_seed(4)
    a = torch.randn(1, K, dtype=torch.float16)
    w = torch.randn(N, K, dtype=torch.float16)
    da = a.to(DEV).view(1, 1, K)
    dw = _inference_weight(w)

    first = torch_fl._C._s600_tae_mm_batch([da], [dw], 1)[0]
    _close(first, torch.mm(a, w.t()))

    with torch.inference_mode():
        dw.zero_()
    _zeroed(torch_fl._C._s600_tae_mm_batch([da], [dw], 1)[0])

    new_w = torch.randn_like(w)
    with torch.inference_mode():
        dw.copy_(new_w.to(DEV))
    _close(
        torch_fl._C._s600_tae_mm_batch([da], [dw], 1)[0],
        torch.mm(a, new_w.t()),
    )
