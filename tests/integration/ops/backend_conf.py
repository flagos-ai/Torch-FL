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

"""Resolve an operator's configured backend into its dispatch-log name.

Every platform ships exactly one full-coverage conf (``backends_<platform>.conf``)
and that file -- not an environment switch -- is what decides routing, so the
backend named in ``[flagos dispatch] <op> -> <backend>`` has to be the one the
conf lists. A test that asserts a dispatch log should therefore ask this module
for the route instead of hard-coding ``cuda`` or ``flagos_python``: a hard-coded
name describes the platform the test was written on and silently becomes wrong on
every other one. Use the loaded config to resolve the expected route.

The two sides do not share one vocabulary. The conf names the FlagGems Python
path ``flaggems`` while the log prints ``flagos_python``, and the C++ path is
``flaggems_cpp`` in the conf against ``flagos`` in the log -- both log names are
retained deliberately for test compatibility
(``csrc/aten/dispatcher.h``, ``LogDispatch``), as do the vendor-spelled rows
(``apple`` against ``mps``). This module owns that mapping so
the test files do not each restate it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch_fl  # noqa: F401  -- importing resolves the conf torch_fl routes by
from tests.integration.flaggems.flaggems_caps import route_for_dtype


# conf value -> the name LogDispatch prints for the same Backend enum value.
_LOG_NAME = {
    "flaggems": "flagos_python",
    "flaggems_python": "flagos_python",
    "flagos_python": "flagos_python",
    "flaggems_cpp": "flagos",
    # Rows in the vendor spelling, against the name the log prints: the conf
    # names Apple's kernels and the other vendors' by vendor; the log keeps
    # `mps`/`musa`/`gcu`.
    "apple": "mps",
    "mthreads": "musa",
    "enflame": "gcu",
    "nvidia": "nvidia",
}


def _conf_path() -> str:
    """The conf the routing table is read from, as torch_fl resolved it.

    Asked of torch_fl rather than read from the environment, because torch_fl no
    longer writes FLAGOS_BACKEND_CONFIG: the variable now holds only what a user
    set, and the wheel's own selection lives in torch_fl.backend_config_path().
    """
    return torch_fl.backend_config_path()


def _conf_route(op: str, dtype: str | None = None) -> str:
    """Conf backend for ``op`` and the requested ATen input dtype.

    An op missing from the conf is a generation gap rather than a routing
    decision, so it raises here for both public accessors instead of being
    folded into one of them.
    """
    conf = _conf_path()
    assert conf, "no backend conf resolved; import torch_fl before asking for a route"
    with open(conf) as f:
        for line in f:
            name, sep, value = line.split("#")[0].partition("=")
            if sep and name.strip() == op:
                return route_for_dtype(value, dtype)
    raise AssertionError(f"{op} is not listed in {conf}")


def routed_backend(op: str, *, dtype: str | None = None) -> str:
    """The dispatch-log name for the base route or the supplied input dtype.

    ``op`` is spelled the way the conf and the dispatch log spell it
    (``add.Tensor``, ``_softmax``, ``cat``). The result is what
    ``LogDispatch`` writes after ``->`` on this platform.

    Raises rather than guessing: an op the conf routes to ``none`` reaches
    ATen's cpu_fallback and never logs a dispatch at all, and an op absent from
    the conf is a generation gap -- both are failures a caller wants to see, not
    values to assert against.
    """
    backend = _effective_route(op, dtype)
    conf = _conf_path()
    assert backend != "none", (
        f"{op} is routed to 'none' in {conf}: it reaches cpu_fallback "
        "and never logs a dispatch, so there is no route to assert"
    )
    return _LOG_NAME.get(backend, backend)


def routed_backend_or_none(op: str, *, dtype: str | None = None) -> str | None:
    """Like ``routed_backend``, but ``None`` for an op the conf routes to ``none``.

    The two accessors split on what the caller does with a cpu_fallback route.
    ``routed_backend`` is for a test asserting a log line: there is nothing to
    assert, so raising is the useful answer. This one is for a test that is
    *vacuous* rather than wrong on a platform that does not route the op -- a
    per-overload routing assertion on a platform whose conf hands the op to
    cpu_fallback, say -- and wants to skip instead of fail. ``None`` here means
    "the op is deliberately unaccelerated on this platform", not "no impl was
    found"; an op absent from the conf still raises.
    """
    backend = _effective_route(op, dtype)
    return None if backend == "none" else _LOG_NAME.get(backend, backend)


def dispatched_to_mps(source: str) -> int:
    """How many times ``source`` logged ``-> mps``, run in a fresh interpreter.

    A cost test wants to know that a call was *served* rather than round-tripped,
    and the dispatch log already answers exactly that: ``LogDispatch`` writes one
    ``[flagos dispatch] <op> -> <backend>`` line per call, and the backend it
    names is this platform's conf route for the op. Counting those lines over a
    loop of calls is a census of where the work went, which no wall clock on a
    shared or paravirtualized runner can give -- there, a served call can be
    slower than a fallback is on a laptop, so a timing bound loose enough to
    pass is too loose to catch the regression it was written for.

    ``source`` runs as a whole program, not an expression, because
    ``LogEnabled`` latches its environment on first use: the log has to be
    switched on before ``torch_fl`` is first imported, so it cannot be set from
    inside the calling process. The program should ``torch_fl._C._synchronize()``
    after its warmup and again at the end, so a call the fallback answered
    asynchronously still logs before the count is taken.

    Returns the count; the caller compares it against the number of calls it
    wrote, because the useful failure is "9 of 10 reads were served", not "the
    log was empty".
    """
    env = os.environ.copy()
    env["FLAGOS_LOG"] = "dispatch"
    result = subprocess.run(
        [sys.executable, "-c", source],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    stderr = result.stderr
    # A test can redirect its own Python stderr into a temporary buffer to
    # retain a trace. The integration coverage plugin also redirects the file
    # descriptor, so that child sees an empty subprocess pipe unless the trace
    # is read back explicitly. Accept both capture modes.
    marker = "FLAGOS_DISPATCH_TRACE="
    trace_path = next(
        (
            line[len(marker) :]
            for line in stderr.splitlines()
            if line.startswith(marker)
        ),
        None,
    )
    if trace_path is not None:
        stderr = Path(trace_path).read_text(encoding="utf-8", errors="replace")
    return sum(
        1
        for line in stderr.splitlines()
        if line.startswith("[flagos dispatch] ") and line.endswith(" -> mps")
    )


#: conf backend value -> the build-record kernel set whose kernels serve it.
#: ``_LOG_NAME`` above translates a conf value into what the dispatch log prints;
#: this translates the same value into what the build record (``KERNELS`` in
#: ``torch_fl/_build_config.py``) calls the code that backs it, which is the
#: other half of "can this wheel reach the route it was handed".
_BACKEND_KERNEL_SET = {
    "flaggems": "flaggems",
    "flaggems_python": "flaggems",
    "flagos_python": "flaggems",
    "flaggems_cpp": "flaggems_cpp",
    "tileops": "tileops",
}

#: The keys a native-kernel vendor routes to. Each platform's conf names its own
#: (``ascend`` on Ascend, ``musa`` on MUSA, ``gcu`` on GCU, ``kunlunxin`` on
#: Kunlunxin, ``iluvatar`` on Iluvatar, ``tsingmicro`` on TsingMicro), and
#: setup.py compiles every one of them from the single ``vendor`` kernel set
#: rather than a per-vendor switch -- so one membership test answers "did this
#: build compile the native kernels" for all of them.
_VENDOR_BACKENDS = frozenset(
    {"ascend", "musa", "gcu", "kunlunxin", "iluvatar", "tsingmicro"}
)


#: The FlagGems conf values, whose kernels a FlagGems-primary build claims.
_FLAGGEMS_BACKENDS = frozenset({"flaggems", "flaggems_cpp", "flaggems_python"})

#: The reason a ``FLAGOS_OP_<op>=<backend>`` case skips, shared by the callers so
#: the suites state it once.
_OVERRIDE_UNSERVED = (
    "FLAGOS_OP_<op>=<backend> selects a backend this wheel did not compile or "
    "whose slot the conf never registers, so the op takes cpu_fallback and the "
    "override never reaches a dispatch"
)


def _flaggems_claim_list() -> frozenset[str] | None:
    """Ops ``csrc/aten/generated/register_flaggems_<platform>.inc`` claims.

    The list the generator emits for the CUDA-ABI platforms is in the source
    tree, so it is read from there rather than from an install the wheel does
    not ship it in. ``None`` when this checkout has no list for the platform:
    a vendor-named platform's FlagGems arm claims from its own file, and a
    source tree without the generated directory answers nothing.
    """
    vendor = torch_fl._platform.build_info().vendor
    if not vendor:
        return None
    list_dir = _claim_list_dir()
    if list_dir is None:
        return None
    path = list_dir / f"register_flaggems_{vendor}.inc"
    if not path.is_file():
        return None
    return frozenset(re.findall(r'm\.impl\("([^"]+)"', path.read_text()))


def _claim_list_dir() -> Path | None:
    """``csrc/aten/generated`` for the checkout this file is running from.

    Walked up from this file, because the suite runs both out of a checkout (the
    sibling ``csrc/``) and from a copy under ``.github/scripts`` that CI places
    in the container (one level further out).
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "csrc" / "aten" / "generated"
        if candidate.is_dir():
            return candidate
    return None


def override_is_logged(op: str, backend: str) -> bool:
    """True when ``FLAGOS_OP_<op>=<backend>`` can produce a dispatch line.

    The override needs a compiled FlagGems slot and a PrivateUse1 registration
    for the operator. Both the configured route and the generated claim list
    can leave an operator to CPU fallback.
    """
    kernels = torch_fl._env.build_kernels()
    kernel_set = _BACKEND_KERNEL_SET.get(backend)
    if kernel_set is None or kernel_set not in kernels:
        return False
    if _conf_route(op) not in _FLAGGEMS_BACKENDS:
        return False
    # `register_flaggems_<platform>.inc` is built only for the CUDA-ABI
    # platforms (codegen_flaggems_register.PLATFORMS); a vendor-named
    # platform's FlagGems arm claims from its own list, so the conf is the
    # whole answer there.
    claim_list = _flaggems_claim_list()
    return claim_list is None or op in claim_list


def _backend_is_built(backend: str) -> bool:
    kernels = torch_fl._env.build_kernels()
    if backend in _VENDOR_BACKENDS or backend == torch_fl._platform.build_info().vendor:
        return "vendor" in kernels
    kernel_set = _BACKEND_KERNEL_SET.get(backend)
    return kernel_set is not None and kernel_set in kernels


def _effective_route(op: str, dtype: str | None) -> str:
    base = _conf_route(op)
    # Dispatcher::Alternative uses the Python slot when the optional C++
    # kernel is absent. Only a missing base slot permits this substitution.
    if (
        base == "flaggems_cpp"
        and not _backend_is_built(base)
        and _backend_is_built("flaggems")
    ):
        base = "flaggems"
    if dtype is None:
        return base
    selected = _conf_route(op, dtype)
    if selected == base or not _backend_is_built(selected):
        return base
    # A dtype clause takes effect when its kernel is registered. Vendor
    # precision entries are installed from a separate cohort in native wheels.
    if not getattr(torch_fl._build_config, "NATIVE_VENDOR", False):
        import torch

        catalog = getattr(torch.ops.flagos, "native_vendor_catalog", None)
        if catalog is not None and any(
            entry["op"] == op for entry in json.loads(catalog(selected))
        ):
            return base
    return selected


def route_is_served(op: str, *, dtype: str | None = None) -> bool:
    """Return whether this wheel can serve the base or input-dtype route."""
    return _backend_is_built(_effective_route(op, dtype))


def assert_flaggems_python_override(op: str, run) -> None:
    """Check an explicit override and the native route on vendor-only Metal."""
    key = "FLAGOS_OP_" + op.replace(".", "__")
    forced = run({"FLAGOS_LOG": "dispatch", key: "flaggems_python"}, check=False)
    if torch_fl._platform.build_info().vendor == "apple" and not _backend_is_built(
        "flaggems"
    ):
        assert route_is_served(op) and routed_backend_or_none(op) == "mps"
        expected = (
            f"RuntimeError: {op}: backend not registered "
            "(the 'flaggems' kernel set was not compiled into this wheel)"
        )
        assert forced.returncode == 1, forced.stderr
        assert expected in forced.stderr.splitlines(), forced.stderr
        native = run({"FLAGOS_LOG": "dispatch"}, check=False)
        assert native.returncode == 0, native.stderr
        assert f"[flagos dispatch] {op} -> mps" in native.stderr, native.stderr
        return

    assert forced.returncode == 0, forced.stderr
    assert f"[flagos dispatch] {op} -> flagos_python" in forced.stderr, forced.stderr
