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

"""A3 decode position/failure-propagation regressions for the S600 BPU.

The pure-Python free16 checks run on any BPU build.  The C++ failure tests
need the installed Qwen3-0.6B A3 model package and weights; the position test
also needs the HF checkpoint and transformers.  Missing prerequisites skip
with the paths that were probed.
"""

from __future__ import annotations

import ctypes
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

torch_fl = pytest.importorskip("torch_fl")

from torch_fl.accelerator.bpu.s600_exec import (  # noqa: E402
    Qwen3DecodeExecutor,
    _a3_free16_enabled,
)

_ON_BPU = torch_fl._build_accelerator() in ("bpu", "drobotics")
pytestmark = pytest.mark.skipif(
    not _ON_BPU,
    reason="A3 failures require a D-Robotics S600 build (FLAGOS_ACCELERATOR=bpu)",
)

_DEFAULT_MODELS = "~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0"
_DEFAULT_WEIGHTS = "~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0"
_DEFAULT_HF = "~/models/Qwen3-0.6B"


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate a test from FLAGOS_S600_* variables left in the board shell."""
    for key in list(os.environ):
        if key.startswith("FLAGOS_S600_"):
            monkeypatch.delenv(key, raising=False)


def _path_env(name: str, default: str) -> str:
    value = os.environ.get(name, "")
    return os.path.abspath(os.path.expanduser(value if value else default))


def _a3_paths() -> dict[str, str]:
    models = _path_env("FLAGOS_S600_A3_MODELS", _DEFAULT_MODELS)
    weights = _path_env("FLAGOS_S600_A3_WEIGHTS", _DEFAULT_WEIGHTS)

    def pick(env_name: str, sub: str, legacy: str | None = None) -> str:
        explicit = os.environ.get(env_name, "")
        if explicit:
            return os.path.abspath(os.path.expanduser(explicit))
        path = os.path.join(models, sub)
        if legacy and not os.path.isfile(os.path.join(path, "meta.txt")):
            alt = os.path.join(models, legacy)
            if os.path.isfile(os.path.join(alt, "meta.txt")):
                return alt
        return path

    return {
        "models": models,
        "weights": weights,
        "pdir": pick("FLAGOS_S600_A3_P_DIR", "a3qkv8s_k", "a3qkv8s"),
        "a1dir": pick("FLAGOS_S600_A3_A1_DIR", "a1q4b", "a3_a1"),
        "a2dir": pick("FLAGOS_S600_A3_A2_DIR", "a2qk4a", "a3_a2"),
        "t1dir": pick("FLAGOS_S600_A3_T1_DIR", "a3_t1"),
        "t2dir": pick("FLAGOS_S600_A3_T2_DIR", "a3_t2"),
        "t3dir": pick("FLAGOS_S600_A3_T3_DIR", "a3_t3"),
        "qktab": _path_env("FLAGOS_S600_A3_QKTAB", f"{models}/qktab.bin"),
        "sk": _path_env("FLAGOS_S600_A3_SK", f"{models}/a3_sK.bin"),
        "sv": _path_env("FLAGOS_S600_A3_SV", f"{models}/a3_sV.bin"),
        "w2": _path_env("FLAGOS_S600_A3_W2_DIR", f"{weights}/w2"),
        "qkv": _path_env("FLAGOS_S600_A3_QKV_WEIGHTS", f"{weights}/qkv"),
        "norm": _path_env("FLAGOS_S600_A3_NORM_WEIGHTS", f"{weights}/norm"),
    }


def _require_a3_package() -> dict[str, str]:
    paths = _a3_paths()
    required = [
        f"{paths['pdir']}/meta.txt",
        f"{paths['a1dir']}/meta.txt",
        f"{paths['a2dir']}/meta.txt",
        f"{paths['t1dir']}/meta.txt",
        f"{paths['t2dir']}/meta.txt",
        f"{paths['t3dir']}/meta.txt",
        paths["qktab"],
        paths["sk"],
        paths["sv"],
        f"{paths['w2']}/lay00_o_bcat.bin",
        f"{paths['w2']}/lay00_gate_bcat.bin",
        f"{paths['w2']}/lay00_down_bcat.bin",
        f"{paths['qkv']}/lay00_q0_Whi.bin",
        f"{paths['qkv']}/lay00_v_Wlo.bin",
        f"{paths['norm']}/lay00_postnorm.bin",
        f"{paths['norm']}/final_norm.bin",
    ]
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        pytest.skip("A3 model package / weights not installed: " + ", ".join(missing))
    return paths


def _install_a3_env(
    monkeypatch: pytest.MonkeyPatch,
    paths: dict[str, str],
    **overrides: str,
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("FLAGOS_S600_A3", "1")
    monkeypatch.setenv("FLAGOS_S600_A3_FREE_F16", "1")
    monkeypatch.setenv("FLAGOS_S600_A3_ASYNC", "0")
    monkeypatch.setenv("FLAGOS_S600_OWN_ARGMAX", "0")
    monkeypatch.setenv("FLAGOS_S600_OWN_ADDRMS", "0")
    monkeypatch.setenv("FLAGOS_S600_A3_MODELS", paths["models"])
    monkeypatch.setenv("FLAGOS_S600_A3_WEIGHTS", paths["weights"])
    mapping = {
        "FLAGOS_S600_A3_P_DIR": paths["pdir"],
        "FLAGOS_S600_A3_A1_DIR": paths["a1dir"],
        "FLAGOS_S600_A3_A2_DIR": paths["a2dir"],
        "FLAGOS_S600_A3_T1_DIR": paths["t1dir"],
        "FLAGOS_S600_A3_T2_DIR": paths["t2dir"],
        "FLAGOS_S600_A3_T3_DIR": paths["t3dir"],
        "FLAGOS_S600_A3_QKTAB": paths["qktab"],
        "FLAGOS_S600_A3_SK": paths["sk"],
        "FLAGOS_S600_A3_SV": paths["sv"],
        "FLAGOS_S600_A3_W2_DIR": paths["w2"],
        "FLAGOS_S600_A3_QKV_WEIGHTS": paths["qkv"],
        "FLAGOS_S600_A3_NORM_WEIGHTS": paths["norm"],
    }
    mapping.update(overrides)
    for key, value in mapping.items():
        monkeypatch.setenv(key, value)


def _dummy_fd_tensors(n_layers: int = 2) -> list[torch.Tensor]:
    """CPU tensors sized only for FdCreate; A3 setup fails before any decode."""
    empty = torch.empty(0, dtype=torch.float16)
    norm = torch.ones(1024, dtype=torch.float16)
    flat = [empty, empty, norm]
    for _ in range(n_layers):
        flat += [
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            norm,
            norm,
            norm,
            norm,
        ]
    flat += [empty, empty]
    return flat


def _fd_create_dummy():
    return torch_fl._C._s600_fd_create(
        _dummy_fd_tensors(2),
        [],
        [],
        2,
        16,
        8,
        128,
        1024,
        3072,
        151936,
        8,
        1,
        1e-6,
        0.08838834764831845,
    )


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"FLAGOS_S600_A3": "1"}, True),
        ({"FLAGOS_S600_A3": "1", "FLAGOS_S600_A3_FREE_F16": "0"}, False),
        ({"FLAGOS_S600_A3": "1", "FLAGOS_S600_A3_FREE_F16": "1"}, True),
        ({"FLAGOS_S600_A3": "0", "FLAGOS_S600_A3_FREE_F16": "1"}, False),
    ],
)
def test_a3_free16_requires_a3_enabled(monkeypatch, env, expected):
    _clean_env(monkeypatch)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert _a3_free16_enabled() is expected


def _fake_model(n_layers: int = 1) -> SimpleNamespace:
    def f16(*shape):
        return torch.zeros(*shape, dtype=torch.float16)

    layers = []
    for _ in range(n_layers):
        layers.append(
            SimpleNamespace(
                input_layernorm=SimpleNamespace(weight=f16(4)),
                post_attention_layernorm=SimpleNamespace(weight=f16(4)),
                self_attn=SimpleNamespace(
                    q_proj=SimpleNamespace(weight=f16(4, 4)),
                    k_proj=SimpleNamespace(weight=f16(4, 4)),
                    v_proj=SimpleNamespace(weight=f16(4, 4)),
                    o_proj=SimpleNamespace(weight=f16(4, 4)),
                    q_norm=SimpleNamespace(weight=f16(2)),
                    k_norm=SimpleNamespace(weight=f16(2)),
                ),
                mlp=SimpleNamespace(
                    gate_proj=SimpleNamespace(weight=f16(4, 4)),
                    up_proj=SimpleNamespace(weight=f16(4, 4)),
                    down_proj=SimpleNamespace(weight=f16(4, 4)),
                ),
            )
        )
    return SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=f16(4, 4)),
            norm=SimpleNamespace(weight=f16(4)),
            layers=layers,
        ),
        lm_head=SimpleNamespace(weight=f16(4, 4)),
    )


def _fake_executor(n_layers: int = 1) -> Qwen3DecodeExecutor:
    ex = object.__new__(Qwen3DecodeExecutor)
    ex.model = _fake_model(n_layers)
    ex.n_layers = n_layers
    ex.max_seq = 8
    ex.n_heads = 2
    ex.n_kv = 1
    ex.head_dim = 2
    ex.hidden = 4
    ex.inter = 8
    ex.vocab = 4
    ex.batch_cores = 1
    ex.eps = 1e-6
    ex.scale = 0.5
    ex.device = torch.device("cpu")
    ex.kv_k = torch.zeros((n_layers, 2, 8, 2), dtype=torch.float16)
    ex.kv_v = torch.zeros_like(ex.kv_k)
    ex.qk_q_tables = []
    ex.qk_k_tables = []
    return ex


def test_build_full_device_ignores_free16_when_a3_off(monkeypatch):
    ex = _fake_executor(1)
    q_weight = ex.model.model.layers[0].self_attn.q_proj.weight
    captured = []

    def fake_create(*args):
        captured.append(args)
        return object()

    monkeypatch.setattr(torch_fl._C, "_s600_fd_create", fake_create)
    _clean_env(monkeypatch)
    monkeypatch.setenv("FLAGOS_S600_A3", "0")
    monkeypatch.setenv("FLAGOS_S600_A3_FREE_F16", "1")
    ex.build_full_device()
    assert len(captured) == 1
    flat = captured[0][0]
    assert flat[3].data_ptr() == q_weight.data_ptr()
    assert flat[3].numel() > 0
    assert ex.model is not None
    assert ex.kv_k is not None


def test_build_full_device_drops_f16_only_with_a3_on(monkeypatch):
    ex = _fake_executor(1)
    captured = []

    def fake_create(*args):
        captured.append(args)
        return object()

    monkeypatch.setattr(torch_fl._C, "_s600_fd_create", fake_create)
    _clean_env(monkeypatch)
    monkeypatch.setenv("FLAGOS_S600_A3", "1")
    ex.build_full_device()
    assert len(captured) == 1
    flat = captured[0][0]
    assert flat[3].numel() == 0
    assert ex.model is None
    assert ex.kv_k is None
    assert ex.plan is None


@pytest.mark.parametrize("truncated", [False, True], ids=["missing", "truncated"])
def test_late_weight_failure_stops_a3_decode(tmp_path, monkeypatch, truncated):
    paths = _require_a3_package()
    late = "lay01_o_bcat.bin"
    if not os.path.isfile(os.path.join(paths["w2"], late)):
        pytest.skip(f"weights have no second-layer file {late}")
    tmp_w2 = tmp_path / "w2"
    tmp_w2.mkdir()
    for name in os.listdir(paths["w2"]):
        if name == late:
            continue
        os.symlink(os.path.join(paths["w2"], name), tmp_w2 / name)
    if truncated:
        (tmp_w2 / late).write_bytes(b"\0" * 16)
    _install_a3_env(monkeypatch, paths, FLAGOS_S600_A3_W2_DIR=str(tmp_w2))
    plan = None
    try:
        plan = _fd_create_dummy()
        token = torch.tensor([1], dtype=torch.int64)
        with pytest.raises(RuntimeError, match=r"weight load failed.*lay01_o_bcat"):
            torch_fl._C._s600_fd_decode(plan, token)
    finally:
        del plan
        gc.collect()


def test_task_init_failure_fails_a3_decode(tmp_path, monkeypatch):
    paths = _require_a3_package()
    tmp_t2 = tmp_path / "a3_t2"
    tmp_t2.mkdir()
    for name in os.listdir(paths["t2dir"]):
        if name == "meta.txt":
            continue
        os.symlink(os.path.join(paths["t2dir"], name), tmp_t2 / name)
    (tmp_t2 / "meta.txt").write_text("", encoding="utf-8")
    _install_a3_env(monkeypatch, paths, FLAGOS_S600_A3_T2_DIR=str(tmp_t2))
    plan = None
    try:
        plan = _fd_create_dummy()
        token = torch.tensor([1], dtype=torch.int64)
        with pytest.raises(RuntimeError, match=r"T2 task load failed"):
            torch_fl._C._s600_fd_decode(plan, token)
    finally:
        del plan
        gc.collect()


def _require_hf_model():
    hf_model = _path_env("FLAGOS_S600_A3_HF_MODEL", _DEFAULT_HF)
    if not os.path.isdir(hf_model):
        pytest.skip(f"HF checkpoint not found: {hf_model}")
    pytest.importorskip("transformers")
    return hf_model


def _real_executor(hf_model):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        hf_model, dtype=torch.float16, local_files_only=True
    ).eval()
    model.to("flagos")
    executor = Qwen3DecodeExecutor(model, max_seq=320)
    del model
    gc.collect()
    executor.build_full_device()
    return executor


def test_a3_position_limit_allows_63_rejects_64(monkeypatch):
    paths = _require_a3_package()
    hf_model = _require_hf_model()
    _install_a3_env(monkeypatch, paths, FLAGOS_S600_A3_ASYNC="1")
    executor = _real_executor(hf_model)
    try:
        with pytest.raises(RuntimeError, match="A3 is decode-only"):
            executor.step_fd_prefill(torch.zeros(16, dtype=torch.long))
        assert torch_fl._C._s600_fd_position(executor._fd_plan) == 0
        for _ in range(63):
            tok = executor.step_fd_token(576)
            assert isinstance(tok, int)
        # Position 63 is the last valid A3 slot even though max_seq is 320.
        assert isinstance(executor.step_fd_token(576), int)
        assert torch_fl._C._s600_fd_position(executor._fd_plan) == 64
        with pytest.raises(RuntimeError, match=r"position 64.*out of range"):
            executor.step_fd_token(576)
        assert torch_fl._C._s600_fd_position(executor._fd_plan) == 64
    finally:
        del executor
        gc.collect()


def test_a3_failed_event_wait_stops_decode(tmp_path, monkeypatch):
    paths = _require_a3_package()
    model = _require_hf_model()
    sdk = os.environ.get("S600OPS_LIB")
    cc = shutil.which("cc")
    if not cc or not sdk or not Path(sdk).is_file():
        pytest.skip("needs the board C compiler and an explicit S600OPS_LIB")
    _install_a3_env(monkeypatch, paths, FLAGOS_S600_A3_ASYNC="1")
    adapter = tmp_path / "wait_failure.so"
    subprocess.run(
        [
            cc,
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("a3_wait_failure.c")),
            "-Wl,--no-as-needed",
            str(Path(sdk).resolve()),
            "-ldl",
            "-o",
            str(adapter),
        ],
        check=True,
    )
    # The backend resolves SDK functions once per process. Start a clean child
    # under the parent test's existing hardware lock; do not patch the SDK.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), model],
        env={**os.environ, "S600OPS_LIB": str(adapter)},
        check=True,
    )


if __name__ == "__main__":
    adapter = ctypes.CDLL(os.environ["S600OPS_LIB"])
    executor = _real_executor(sys.argv[1])
    for _ in range(2):
        with pytest.raises(
            RuntimeError, match=r"layer 0 pos 0: P' event wait failed \(rc=-125\)"
        ):
            executor.step_fd_token(576)
        assert torch_fl._C._s600_fd_position(executor._fd_plan) == 0
    assert adapter.stopped_at_first_wait() == 1
