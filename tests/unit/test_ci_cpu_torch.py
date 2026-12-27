# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the CI-only Torch cleanup without modifying any interpreter."""

import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ci_cpu_torch", ROOT / ".github/scripts/ci_cpu_torch.py"
)
ci = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ci)


def test_strip_image_torch_paths_without_vendor_python():
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'source "$1"; unset VENDOR_TORCH_ROOT; strip_vendor_paths "$2"',
            "test",
            str(ROOT / ".github/scripts/lib/set_env_common.sh"),
            "/opt/sdk:/flagos/lib/python3.12/site-packages/torch/lib:/usr/lib",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout == "/opt/sdk:/usr/lib"


def test_kunlunxin_sdk_is_staged_before_image_cleanup():
    scripts = ROOT / ".github/scripts"
    setup = (scripts / "set_env.sh").read_text()
    sdk = (scripts / "lib/kunlunxin_sdk.sh").read_text()
    stage = setup.index('source "$REPO_ROOT/.github/scripts/lib/kunlunxin_sdk.sh"')
    assert stage < setup.index('ci_cpu_torch.py" remove')
    assert "stage_kunlunxin_xdnn.sh" in sdk


def test_remove_rejects_host(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(sys, "prefix", "/usr")
    with pytest.raises(RuntimeError, match="disposable"):
        ci.remove()


def test_remove_only_image_torch(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv(
        "TORCH_FL_JOB_IMAGE",
        "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann",
    )
    monkeypatch.setattr(sys, "prefix", "/flagos")
    monkeypatch.setattr(ci, "purge_orphans", lambda site: None)
    monkeypatch.setattr(
        ci.sysconfig, "get_path", lambda key: "/flagos/lib/site-packages"
    )
    packages = {
        "torch",
        "torch-npu",
        "torch-xray",
        "torch-xmlir",
        "torchvision",
        "flagtree",
        "flagcx",
    }
    monkeypatch.setattr(ci, "installed", lambda: packages)
    monkeypatch.setattr(ci.PathFinder, "find_spec", lambda name: None)

    def uninstall(command, check):
        assert check and command[1:6] == ["-I", "-m", "pip", "uninstall", "-y"]
        packages.difference_update(command[6:])

    monkeypatch.setattr(ci.subprocess, "run", uninstall)
    ci.remove()
    assert packages == {"flagtree", "flagcx"}


@pytest.mark.parametrize("version", ["2.10.0+cpu", "2.10.0+cu130", "2.10.0+metax"])
def test_cpu_only(monkeypatch, version):
    torch = SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=None, hip=None),
        __file__=sys.prefix + "/torch/__init__.py",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(ci, "installed", lambda: set())
    if version.endswith("+cpu"):
        ci.verify("2.10.0")
    else:
        with pytest.raises(RuntimeError, match="CPU torch"):
            ci.verify("2.10.0")


def test_untracked_image_torch_rejected(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(sys, "prefix", "/flagos")
    monkeypatch.setattr(ci, "purge_orphans", lambda site: None)
    monkeypatch.setattr(
        ci.sysconfig, "get_path", lambda key: "/flagos/lib/site-packages"
    )
    monkeypatch.setattr(ci, "installed", set)
    monkeypatch.setattr(
        ci.PathFinder, "find_spec", lambda name: object() if name == "torch" else None
    )
    with pytest.raises(RuntimeError, match="remain"):
        ci.remove()


def test_cann_version_without_torch_npu(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "cann_version", ROOT / "torch_fl/_cann_version.py"
    )
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    assert api.get_cann_version() is None
    (tmp_path / "version.cfg").write_text("version=9.0.0\n")
    from unittest.mock import patch

    with patch.dict(sys.modules):
        sys.modules.pop("torch_npu", None)
        api.install_version_api(SimpleNamespace())
        from torch_npu.npu.utils import get_cann_version

        assert (
            getattr(sys.modules["torch_npu"]._C, "_npu_getCurrentRawStreamNoWait", None)
            is None
        )

        assert get_cann_version() == "9.0.0"
        assert sys.modules["torch_npu.utils"].get_cann_version(module="CANN") == "9.0.0"


@pytest.mark.parametrize("backend", ["privateuseone", "flagos"])
def test_ascend_registration_scope(backend):
    spec = importlib.util.spec_from_file_location(
        "cann_version", ROOT / "torch_fl/_cann_version.py"
    )
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)

    def register(name, **kwargs):
        return kwargs["device_types"]

    torch = SimpleNamespace(
        library=SimpleNamespace(custom_op=register),
        _C=SimpleNamespace(_get_privateuse1_backend_name=lambda: backend),
    )
    target = "flag_gems::_dyn_quant_matmul_4bit_ascend"
    with pytest.raises(ImportError):
        with api.ascend_registrations(torch):
            assert torch.library.custom_op(target, device_types="npu") == backend
            assert torch.library.custom_op(target, device_types="cpu") == "cpu"
            assert torch.library.custom_op("other::op", device_types="npu") == "npu"
            raise ImportError()
    assert torch.library.custom_op is register


def test_purge_only_torch_orphans(tmp_path):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "lib.so").touch()
    (tmp_path / "torch_npu").symlink_to(sdk, target_is_directory=True)
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch/lib.so").touch()
    (tmp_path / "torch_xray_import_hook.py").touch()
    ci.purge_orphans(tmp_path)
    assert list(tmp_path.iterdir()) == [sdk]
    assert (sdk / "lib.so").exists()


def test_reintroduced_untracked_plugin(monkeypatch):
    monkeypatch.setattr(ci, "installed", set)
    monkeypatch.setattr(
        ci.PathFinder,
        "find_spec",
        lambda name: object() if name == "torch_xmlir" else None,
    )
    with pytest.raises(RuntimeError, match="torch-xmlir"):
        ci.verify("2.10.0")


@pytest.mark.parametrize("case", ["ready", "missing", "wrong", "outside", "incomplete"])
def test_nvidia_toolkit_provisioning(tmp_path, case):
    import yaml

    image = yaml.safe_load((ROOT / ".github/configs/nvidia.yml").read_text())[
        "ci_image"
    ]
    home = tmp_path / "cuda"
    tools = home / "bin"
    tools.mkdir(parents=True)
    query = tools / "dpkg-query"
    query.write_text(
        '#!/bin/bash\n[[ "${!#}" == libcublas-13-3 ]] || exit 1\necho 13.5.1.27-1\n'
    )
    query.chmod(0o755)
    apt = tools / "apt-get"
    apt.write_text(
        '#!/bin/bash\necho "$*" >> "$CUDA_HOME/calls"\n'
        'if [[ "$*" == *install* && -e "$CUDA_HOME/compiler" ]]; then\n'
        '  mv "$CUDA_HOME/compiler" "$CUDA_HOME/bin/nvcc"\nfi\n'
    )
    apt.chmod(0o755)
    version = "12.9" if case == "wrong" else "13.3"
    compiler = home / "compiler" if case == "missing" else tools / "nvcc"
    compiler.write_text(
        "#!/bin/bash\n"
        f'if [[ "$1" == --version ]]; then echo "release {version}, V{version}.0"; exit; fi\n'
        '[[ "$3" == -c ]] && grep -q "cub/version.cuh" "$4" || exit 2\n'
        + ("exit 1\n" if case == "incomplete" else "exit 0\n")
    )
    compiler.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / ".github/scripts/prepare_nvidia_toolkit.sh")],
        env={
            "PATH": f"{tools}:/usr/bin:/bin",
            "GITHUB_ACTIONS": "false" if case == "outside" else "true",
            "TORCH_FL_CI_IMAGE": image,
            "CUDA_HOME": str(home),
            "CUDA_VERSION": "13.3.0",
        },
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == (case in ("ready", "missing")), result.stderr
    calls = home / "calls"
    if case in ("missing", "incomplete"):
        packages = calls.read_text()
        assert "cuda-nvcc-13-3" in packages
        assert "libcublas-dev-13-3=13.5.1.27-1" in packages.split()
        assert "libcurand-dev-13-3" in packages.split()
        assert "torch" not in packages and "cuda-drivers" not in packages
    else:
        assert not calls.exists()


def test_nvidia_uses_project_pin_after_setup():
    import yaml

    hook = (ROOT / ".github/scripts/hooks/set_env_nvidia.sh").read_text()
    config = yaml.safe_load((ROOT / ".github/configs/nvidia.yml").read_text())
    version = config["environment_check"]["flagtree"]["version_env"]
    assert version == "TORCH_FL_FLAGTREE_VERSION"
    exports = {
        name
        for line in hook.splitlines()
        if line.strip().startswith("export_ci_env ")
        for name in line.split()[1:]
    }
    assert version in exports
    assert "FLAGTREE_VERSION" not in exports


@pytest.mark.parametrize("status", [0, 9])
def test_nvidia_device_check_preserves_exit_code(tmp_path, status):
    import yaml

    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/integration-tests.yml").read_text()
    )
    steps = workflow["jobs"]["integration-tests"]["steps"]
    check = next(s for s in steps if s["name"] == "Check NVIDIA runner devices")
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\necho probe-ran\nexit {status}\n")
    smi.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-eo", "pipefail", "-c", check["run"]],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == status
    output = result.stdout + result.stderr
    assert "probe-ran" in output
    assert ("::error" in output) == bool(status)


@pytest.mark.parametrize("actions", ["true", "false"])
def test_setup_failure_preserves_status_and_hides_command(tmp_path, actions):
    setup = (ROOT / ".github/scripts/set_env.sh").read_text()
    hook = tmp_path / "hook.sh"
    hook.write_text("fail() { bash -c 'exit 2' private-argument; }\nfail\n")
    script = tmp_path / "setup.sh"
    script.write_text(setup.split('PLATFORM=""', 1)[0] + 'source "$1"\n')
    result = subprocess.run(
        ["bash", str(script), str(hook)],
        env={"PATH": "/usr/bin:/bin", "GITHUB_ACTIONS": actions},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "private-argument" not in result.stderr
    assert ("::error::CI setup failed at hook.sh:1 (exit 2)" in result.stderr) == (
        actions == "true"
    )


@pytest.mark.parametrize("vendor", ["ascend", "hygon", "metax", "nvidia", "thead"])
def test_native_host_masks_image_compilers(vendor):
    import yaml

    config = yaml.safe_load((ROOT / f".github/configs/{vendor}.yml").read_text())
    options = config["container_options"].split()
    mounts = {arg for flag, arg in zip(options, options[1:]) if flag == "--tmpfs"}
    for path in ("/opt/flagtree", "/opt/triton"):
        assert f"{path}:ro,size=1m" in mounts


@pytest.mark.parametrize("model", ["", "/models/qwen3"])
def test_ppu_installs_tokenizers_only_for_model_jobs(model):
    hook = (ROOT / ".github/scripts/hooks/set_env_thead.sh").read_text()
    deps = hook.split("\ninstall_cpu_torch\n", 1)[1].split("# Copy only the helper", 1)[
        0
    ]
    result = subprocess.run(
        ["bash", "-eu", "-c", 'pip_retry() { echo "$@"; }\n' + deps],
        env={
            "CI_STAGE": "integration",
            "PIP_INDEX_URL": "https://index.example/simple",
            "PIP_DEFAULT_TIMEOUT": "120",
            "MODEL_PATH": model,
        },
        text=True,
        capture_output=True,
        check=True,
    )
    packages = result.stdout.split()
    assert {
        "pytest",
        "numpy",
        "packaging>=26.0",
        "PyYAML==6.0.1",
        "sqlalchemy==2.0.48",
    } <= set(packages)
    assert all(
        line.startswith("--index-url https://index.example/simple ")
        for line in result.stdout.splitlines()
    )
    for package in ("transformers>=4.51,<5", "sentencepiece", "tiktoken", "protobuf"):
        assert (package in packages) == bool(model)


@pytest.mark.parametrize("shadow", ["", "metadata", "triton", "version"])
def test_ppu_rejects_image_flagtree(monkeypatch, shadow):
    hook = (ROOT / ".github/scripts/hooks/set_env_thead.sh").read_text()
    check = (
        hook.split('"$VENV_SITE" "$FLAGTREE_VERSION"', 1)[1]
        .split("\n", 1)[1]
        .split("\nPY\n", 1)[0]
    )
    site = Path("/venv/site-packages")
    stale = Path("/opt/flagtree")
    monkeypatch.setattr(sys, "argv", ["-", str(site), "1.2.3"])
    dist = SimpleNamespace(
        version="1.2.2" if shadow == "version" else "1.2.3",
        locate_file=lambda _: stale if shadow == "metadata" else site,
    )
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
    triton = (stale if shadow == "triton" else site) / "triton/__init__.py"
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: SimpleNamespace(origin=triton)
    )
    if shadow:
        with pytest.raises(RuntimeError, match="Unexpected FlagTree"):
            exec(check, {})
    else:
        exec(check, {})


@pytest.mark.parametrize(
    ("platform", "target"), [("iluvatar", "/test-target"), ("cuda", "/image")]
)
def test_later_bash_steps_keep_cpu_interpreter_and_target(tmp_path, platform, target):
    hook = tmp_path / "image.sh"
    hook.write_text("export PYTHONPATH=/image\n")
    python = tmp_path / "cpu env/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    env = dict(
        os.environ,
        BASH_ENV=str(ROOT / ".github/scripts/lib/ci_python_env.sh"),
        FLAGOS_ACCELERATOR=platform,
        TORCH_FL_PREVIOUS_BASH_ENV=str(hook),
        TORCH_FL_CPU_PYTHON=str(python),
        PYTHONPATH="/test-target",
        PATH="/flagos/bin:/usr/bin:/bin",
    )
    probe = ["bash", "-ec", 'command -v python; echo "$PYTHONPATH"']
    result = subprocess.run(probe, env=env, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == [str(python), target]
    python.unlink()
    missing = subprocess.run(probe, env=env, capture_output=True, text=True)
    assert missing.returncode != 0
    assert "Missing CPU Torch interpreter" in missing.stderr


@pytest.mark.parametrize(
    ("compiler", "pythonpath"),
    [
        ("flagtree", None),
        ("flagtree", ""),
        ("flagtree", "/work/target:/opt/sdk/python"),
        ("triton", "/opt/triton-utils:/work/test target"),
    ],
)
def test_image_compiler_stays_out_of_nested_bash(tmp_path, compiler, pythonpath):
    hook = tmp_path / "image.sh"
    hook.write_text(
        'if [[ -z "${SDK_READY:-}" && -n "${PYTHONPATH:-}" ]]; then\n'
        '  export PYTHONPATH="/sdk/python:$PYTHONPATH"\n'
        "fi\n"
        f'export PYTHONPATH="/opt/{compiler}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        "export SDK_READY=1\n"
    )
    env = dict(
        os.environ,
        BASH_ENV=str(ROOT / ".github/scripts/lib/ci_python_env.sh"),
        FLAGOS_ACCELERATOR="gcu",
        TORCH_FL_PREVIOUS_BASH_ENV=str(hook),
        TORCH_FL_CPU_PYTHON=sys.executable,
    )
    env.pop("SDK_READY", None)
    if pythonpath is None:
        env.pop("PYTHONPATH", None)
    else:
        env["PYTHONPATH"] = pythonpath
    probe = 'printf "%s\\n" "${PYTHONPATH-unset}" "$SDK_READY"'
    result = subprocess.run(
        ["bash", "-ec", 'bash -ec "$1"', "probe", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        f"/sdk/python:{pythonpath}"
        if pythonpath
        else ("unset" if pythonpath is None else ""),
        "1",
    ]
