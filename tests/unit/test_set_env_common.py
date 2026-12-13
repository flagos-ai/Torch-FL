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

"""The set_env_*.sh scripts share one helper library.

`pip_retry`, `flag_gems_installed`, `install_flag_gems`, `strip_vendor_paths`
and `venv_is_usable` used to be copied into every platform script -- `pip_retry`
in five slightly different spellings -- so a fix had to be applied seven times
and was easy to miss. They now live in `.github/scripts/lib/set_env_common.sh`,
which every script sources. This keeps it that way: the library defines them,
no script redefines them, and every script sources the library.

Checks the shared wiring and exercises bootstrap paths with stubbed commands.
"""

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / ".github" / "scripts"
LIB = SCRIPTS_DIR / "lib" / "set_env_common.sh"
HOOKS_DIR = SCRIPTS_DIR / "hooks"
RUNNER = SCRIPTS_DIR / "set_env.sh"

SHARED_FUNCS = [
    "pip_retry",
    "flag_gems_installed",
    "install_flag_gems",
    "strip_vendor_paths",
    "venv_is_usable",
]

#: The provisioning phases that were byte-for-byte the same modulo the pins.
SHARED_PHASES = [
    "install_cpu_torch",
    "install_flagtree",
    "install_flagcx",
    "build_flagos_inplace",
    "export_ci_env",
]

SOURCE_LINE = 'source "${REPO_ROOT}/.github/scripts/lib/set_env_common.sh"'


def _scripts() -> list[Path]:
    """The per-platform hook bodies (the old script bodies)."""
    return sorted(HOOKS_DIR.glob("set_env_*.sh"))


def test_the_library_defines_every_shared_function():
    text = LIB.read_text(encoding="utf-8")
    for fn in SHARED_FUNCS:
        assert re.search(rf"^{fn}\(\) \{{", text, re.M), fn


def test_no_script_redefines_a_shared_function():
    for script in _scripts():
        text = script.read_text(encoding="utf-8")
        for fn in SHARED_FUNCS:
            assert not re.search(rf"^{fn}\(\) \{{", text, re.M), f"{script.name}: {fn}"


def test_the_runner_sources_the_library():
    """One entrypoint sources the library; the hooks inherit it."""
    assert SOURCE_LINE in RUNNER.read_text(encoding="utf-8")


def test_the_cuda_script_still_selects_its_interpreter_per_call():
    """CUDA drives several interpreters, so it must set PIP_RETRY_PYTHON.

    The shared pip_retry defaults to $VENV_PYTHON; CUDA's bootstrap/vendor steps
    need a different one, so every call has to name it or the wrong interpreter
    is used silently.
    """
    text = (HOOKS_DIR / "set_env_nvidia.sh").read_text(encoding="utf-8")
    calls = re.findall(r"pip_retry ", text)
    prefixed = re.findall(r'PIP_RETRY_PYTHON="\$[A-Za-z_]+" pip_retry ', text)
    assert calls and len(calls) == len(prefixed), (len(calls), len(prefixed))


def test_the_library_defines_every_shared_phase():
    text = LIB.read_text(encoding="utf-8")
    for fn in SHARED_PHASES:
        assert re.search(rf"^{fn}\(\) \{{", text, re.M), fn


def test_no_script_redefines_a_shared_phase():
    for script in _scripts():
        text = script.read_text(encoding="utf-8")
        for fn in SHARED_PHASES:
            assert not re.search(rf"^{fn}\(\) \{{", text, re.M), f"{script.name}: {fn}"


def test_every_script_calls_the_common_phases():
    """Shared phases remain shared; MPS and Iluvatar have special provisioning.

    install_flagcx is defined for the platforms whose hook installs a published
    FlagCX wheel, which is not every one of them, so it is not asserted here.
    FlagTree is absent on MPS, which has no Metal Triton build. Iluvatar installs
    CPU torch when its job venv is empty and replaces the compiler cohort through
    a helper that delegates installation to the common phases.
    build_flagos_inplace runs only at the build stage, however, so only a hook
    that calls it there can avoid compiling an extension during integration.
    """
    for script in _scripts():
        text = script.read_text(encoding="utf-8")
        assert re.search(r"^[ \t]*export_ci_env\b", text, re.M), (
            f"{script.name}: export_ci_env"
        )
        if script.name == "set_env_apple.sh":
            assert not re.search(r"^[ \t]*install_flagtree\b", text, re.M)
            assert re.search(
                r'^if \[\[ "\$CI_STAGE" == "build" \]\]; then\n'
                r"  # [^\n]+\n\s+"
                r"build_flagos_inplace\nfi$",
                text,
                re.M,
            ), "set_env_apple.sh: build_flagos_inplace must be gated on build"
        elif script.name == "set_env_iluvatar.sh":
            assert re.search(
                r'^if ! "\$VENV_PYTHON" -c \'import torch\'[^\n]*; then\n'
                r"(?:  [^\n]+\n)*?  install_cpu_torch\nfi$",
                text,
                re.M,
            ), "set_env_iluvatar.sh: install CPU torch only when the venv lacks it"
            assert len(re.findall(r"^[ \t]*install_cpu_torch\b", text, re.M)) == 1
            for phase in ("install_flagtree", "build_flagos_inplace"):
                phase_text = (
                    (SCRIPTS_DIR / "lib/iluvatar_packages.sh").read_text()
                    if phase == "install_flagtree"
                    else text
                )
                assert re.search(rf"^[ \t]*{phase}\b", phase_text, re.M), (
                    f"{script.name}: {phase}"
                )
        else:
            for phase in (
                "install_cpu_torch",
                "install_flagtree",
                "build_flagos_inplace",
            ):
                assert re.search(rf"^[ \t]*{phase}\b", text, re.M), (
                    f"{script.name}: {phase}"
                )


def test_every_local_in_the_library_is_initialized():
    """Every `local` in the library names a value, not a slot.

    The scripts run under `set -u` (`.github/scripts/set_env.sh`), and bash 5 --
    what the runners use -- reports a bare `local` that has not been assigned
    yet as an unbound variable the moment it is expanded. `local a b="" c` is
    therefore safe for `b` and `c` and a landmine for `a`: the first PR to add
    `pip_index_host` declared `local arg prev="" url host` and assigned `url`
    inside a `case` branch, so the Ascend build job died with
    `line 54: url: unbound variable` (run 38491036055) while the same code
    passed on macOS, whose bash 3.2 expands an unassigned local to the empty
    string instead. A name the `for` statement assigns every iteration is the
    one shape a bare declaration may have.
    """
    text = LIB.read_text(encoding="utf-8")
    functions = re.split(r"^([a-zA-Z_][a-zA-Z0-9_]*)\(\) \{", text, flags=re.M)
    assert functions, "no functions parsed"
    for name, body in zip(functions[1::2], functions[2::2], strict=True):
        # A function body ends at the first closing brace in column 0.
        body = body.split("\n}", 1)[0]
        for declaration in re.finditer(r"^[ \t]*local ([^\n]*)$", body, re.M):
            for word in declaration.group(1).split():
                variable = word.split("=", 1)[0]
                if "=" in word or not variable.isidentifier():
                    continue
                assert re.search(rf"\bfor\s+{variable}\s+in\b", body), (
                    f"{name}: `local {variable}` has no initializer and is not a "
                    f"for-loop variable; under `set -u` bash 5 fails on it"
                )


def _library_function(name: str) -> str:
    text = LIB.read_text(encoding="utf-8")
    match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}", text, re.M | re.S)
    assert match, f"{name} is not defined in {LIB}"
    return match.group(1)


def test_the_shared_wheel_installs_probe_the_unproxied_route():
    """Both flagos-pypi installs route around a proxy that refuses the CONNECT.

    resource.flagos.net is not on every vendor pod's proxy allowlist, and the
    refused CONNECT surfaces as a tunnel 503 that pip retries for 35 minutes
    before reporting it as a missing wheel (PRs #712/#705/#708). The probe used
    to be wired only in the PPU and Iluvatar hooks, so the other seven platforms
    hit that wall; putting it in the shared installs covers every platform.
    """
    assert "prefer_direct_route" in _library_function("install_flagtree")
    assert "prefer_direct_route" in _library_function("install_flag_gems")

    # The probe has to be resolved before the library that calls it is sourced.
    # Match the `source` lines themselves: the files are also named in comments
    # above, which is not where the ordering matters.
    runner = (SCRIPTS_DIR / "set_env.sh").read_text(encoding="utf-8")
    route = re.search(r'^source .*lib/proxy_route\.sh"$', runner, re.M)
    common = re.search(r'^source .*lib/set_env_common\.sh"$', runner, re.M)
    assert route and common
    assert route.start() < common.start()


def test_a_refused_proxy_tunnel_is_not_retried(tmp_path):
    """A proxy that declines the CONNECT cannot clear inside a job.

    It is distinguishable from a recoverable index 5xx: the request never
    reached the index, so retrying asks the same closed door ten times per round
    for five rounds. Measured at 35 minutes per affected lane.
    """
    tunnel = tmp_path / "tunnel.log"
    tunnel.write_text(
        "WARNING: Retrying (Retry(total=9)) after connection broken by "
        "'OSError('Tunnel connection failed: 503 Service Unavailable')': "
        "/repository/flagos-pypi-hosted/simple/flagtree/\n"
    )
    recoverable = tmp_path / "502.log"
    recoverable.write_text(
        "ERROR: Could not find a version that satisfies the requirement x\n"
        "ERROR: No matching distribution found for x\n"
    )

    script = f"""
set -euo pipefail
source "{LIB}"
pip_error_is_permanent "$1"
"""
    assert subprocess.run(["bash", "-c", script, "_", str(tunnel)]).returncode == 0
    assert subprocess.run(["bash", "-c", script, "_", str(recoverable)]).returncode != 0

    reason = subprocess.run(
        [
            "bash",
            "-c",
            f'set -euo pipefail; source "{LIB}"; pip_permanent_error_reason "$1"',
            "_",
            str(tunnel),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Tunnel connection failed: 503" in reason
    assert "allowlist" in reason


def test_enflame_seeds_a_venv_when_ensurepip_is_missing(tmp_path):
    hook = (HOOKS_DIR / "set_env_enflame.sh").read_text(encoding="utf-8")
    start = hook.index("\nPREBUILT_VENV=")
    stop = hook.index('\nif [[ "$VENV_ROOT" != "$PREBUILT_VENV" ]]; then', start)
    prepare_venv = hook[start:stop]
    script = r"""
source "$1"
export TORCH_FL_VENV_ROOT="$2/venv"
export PYTHONPATH=/vendor/site-packages
VENDOR_PYTHON=vendor_python
PIP_INDEX_URL_ARG=https://pypi.example.test/simple

vendor_python() {
  [[ -z "$PYTHONPATH" && "$PYTHONNOUSERSITE" == 1 ]] || return 1
  case "$*" in
    "-m venv --clear $TORCH_FL_VENV_ROOT")
      return 1
      ;;
    "-m pip --python vendor_python --version")
      return 0
      ;;
    "-m venv --clear --without-pip $TORCH_FL_VENV_ROOT")
      mkdir -p "$TORCH_FL_VENV_ROOT/bin"
      cat > "$TORCH_FL_VENV_ROOT/bin/python" <<'PYTHON'
#!/usr/bin/env bash
[[ "$*" == "-m pip --version" && -f "${0%/bin/python}/pip-seeded" ]]
PYTHON
      chmod +x "$TORCH_FL_VENV_ROOT/bin/python"
      ;;
    "-m pip --python $TORCH_FL_VENV_ROOT/bin/python install --only-binary=:all: --index-url $PIP_INDEX_URL_ARG pip")
      touch "$TORCH_FL_VENV_ROOT/pip-seeded"
      ;;
    *)
      return 2
      ;;
  esac
}

apt-get() {
  echo "unexpected apt-get" >&2
  return 3
}
"""
    done = subprocess.run(
        ["bash", "-euc", script + prepare_venv, "bash", str(LIB), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "venv" / "pip-seeded").is_file()
