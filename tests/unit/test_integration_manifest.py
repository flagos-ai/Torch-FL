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

"""Hold the shared integration manifest to the shape the loader relies on.

The steps a platform runs used to be written in that platform's own config, so
"which platforms run this group" was a question you answered by reading eight
files and comparing them by hand -- and the answer drifted, because nothing
made two platforms run the same step in the same order. The manifest is one
ordered list that all eight read, and this module is the price of that: the
composer is exercised through its real entry point, and every deviation that
remains is a number in `_KNOWN_GAPS` rather than a difference nobody wrote
down.

The gaps are recorded rather than asserted away on purpose. This is the first
of three changes; the platforms still differ in coverage, and a test that
demanded uniformity today would fail until the last of them lands. What it
demands *now* is that the difference is a written decision: adding a platform
to a step's `platforms:` list has to be paired with editing `_KNOWN_GAPS`, and
that edit is where a reviewer sees how much is still per-platform.
"""

import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from manifest_composer import (
    composed_steps,
    composer,
    environment_check,
    manifest,
    platform_config,
    platform_names,
)


# The platforms this layer has to keep in step. Written out rather than taken
# from the directory: a config that quietly disappeared would otherwise take its
# platform out of every check below and leave the suite green.
# The lane names: each platform's vendor, which is also the `<lane>` of the
# flagos-pypi-<lane> it publishes to, and the basename of its config file.
_PLATFORMS = (
    "apple",
    "ascend",
    "enflame",
    "hygon",
    "iluvatar",
    "kunlunxin",
    "metax",
    "mthreads",
    "nvidia",
    "thead",
)

_BOUND_KEYS = {"at_least", "more_than", "exactly"}
_FLAGTREE_KEYS = {"version_env", "version_default", "triton_prefix"}
# `{{...}}` in a name or a command. The composer substitutes exactly one.
_TOKEN_RE = re.compile(r"\{\{[^}]*\}\}")

_REPO = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO / ".github/configs"

# The steps that do not run on every platform yet, as `platforms` -> the
# platforms missing from it. This is the ratchet: it has to match the
# composition exactly, so wiring a platform in or out is a visible edit here,
# and the check cannot quietly become a description of a pipeline nobody runs.
_KNOWN_GAPS = {
    "bw1000_fp8_ci": tuple(p for p in _PLATFORMS if p != "hygon"),
    "native_source_hosts": tuple(p for p in _PLATFORMS if p != "ascend"),
    "native_source_hosts_metax": tuple(p for p in _PLATFORMS if p != "metax"),
    "native_source_hosts_hygon": tuple(p for p in _PLATFORMS if p != "hygon"),
    "nvidia_host_programs": tuple(p for p in _PLATFORMS if p != "nvidia"),
    "nvidia_strict_tensor_composition": tuple(p for p in _PLATFORMS if p != "nvidia"),
    "nvidia_native_training": tuple(p for p in _PLATFORMS if p != "nvidia"),
    "cuda_flaggems_mul": tuple(p for p in _PLATFORMS if p != "nvidia"),
    "iluvatar_runtime": (
        "apple",
        "ascend",
        "enflame",
        "hygon",
        "kunlunxin",
        "metax",
        "mthreads",
        "nvidia",
        "thead",
    ),
    "musa_runtime": (
        "apple",
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "nvidia",
        "thead",
    ),
    "vendor_ops": ("apple",),
    "reference_ops": tuple(
        p for p in _PLATFORMS if p not in {"hygon", "metax", "nvidia", "thead"}
    ),
    "multi_device_contracts": (
        "apple",
        "ascend",
        "enflame",
        "iluvatar",
        "kunlunxin",
        "mthreads",
    ),
    "musa_flaggems_hybrid": (
        "apple",
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "nvidia",
        "thead",
    ),
    "rng": ("apple", "thead"),
    "soft_lowp_matrix": (
        "apple",
        "ascend",
        "enflame",
        "iluvatar",
        "kunlunxin",
        "mthreads",
        "nvidia",
        "thead",
    ),
    "amp_contract": ("apple", "kunlunxin", "thead"),
    "profiler_contract": ("apple", "enflame", "kunlunxin"),
    "profiler_parity": (
        "apple",
        "ascend",
        "enflame",
        "kunlunxin",
        "metax",
        "mthreads",
        "thead",
    ),
    "torch_compile": ("apple", "ascend", "hygon", "mthreads", "thead"),
    "inference": (
        "apple",
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "mthreads",
        "thead",
    ),
    "training": (
        "apple",
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "mthreads",
        "thead",
    ),
    "native_comm_bridge": (
        "apple",
        "ascend",
        "enflame",
        "iluvatar",
        "kunlunxin",
        "metax",
        "mthreads",
        "nvidia",
        "thead",
    ),
    "musa_dispatch": (
        "apple",
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "nvidia",
        "thead",
    ),
    "unit_tests_per_file": (
        "apple",
        "ascend",
        "enflame",
        "iluvatar",
        "kunlunxin",
        "metax",
        "mthreads",
        "nvidia",
        "thead",
    ),
    "backend_ops": (
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "mthreads",
        "nvidia",
        "thead",
    ),
    "mps_runtime": (
        "ascend",
        "enflame",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "mthreads",
        "nvidia",
        "thead",
    ),
}


def _entries() -> list[dict]:
    """The manifest's entries, in the order they run."""
    return manifest()["steps"]


def _assigned() -> dict[str, set[str]]:
    return composer.validate_manifest(manifest(), platform_names())[2]


def _environment_entry() -> dict:
    """The one manifest entry that reads a block out of the platform config."""
    entries = [entry for entry in _entries() if entry.get("environment_from_config")]
    assert len(entries) == 1, (
        "expected exactly one manifest entry to read a platform config block, "
        f"found {len(entries)}"
    )
    return entries[0]


def test_the_platform_list_is_the_config_directory():
    """The platform list is the directory, and every file in it is a platform.

    The composer reads the platforms from `.github/configs/*.yml` so that a
    manifest naming a platform no file defines fails instead of dropping that
    step everywhere. That reading is only sound while the directory holds
    nothing else: ci.yml's Discover platforms step and
    `.github/scripts/ci/generate_matrix.py` enumerate the same glob to decide
    which hardware pipelines to schedule, so a second kind of file in there is
    a platform to them.
    """
    assert platform_names() == list(_PLATFORMS)


def test_only_platform_configs_live_in_the_config_directory():
    """A non-platform `.yml` there is scheduled as a platform.

    This is the check the manifest's own first CI run needed and did not have:
    it lived at `.github/configs/integration-manifest.yml`, discovery read the
    directory, and a job named "Platform pipeline (integration-manifest)" was
    dispatched at hardware to load a manifest as if it were a config. The file
    moved to `.github/integration-manifest.yml`; this keeps the next artefact
    that wants to live beside the configs from repeating it.
    """
    stray = sorted(
        path.name
        for path in _CONFIG_DIR.iterdir()
        if path.suffix in {".yml", ".yaml"} and path.stem not in _PLATFORMS
    )
    assert stray == [], (
        f"{stray} would be discovered as platform name(s) and scheduled as "
        "hardware pipelines; platform configs are the only files this "
        "directory may hold"
    )


def test_the_manifest_composes_at_all():
    """A reader that found nothing would make every check below vacuous."""
    steps, seen_order, assigned = composer.validate_manifest(
        manifest(), platform_names()
    )
    assert steps and seen_order and assigned
    assert set(seen_order) == set(assigned)
    assert all(assigned.values())


def test_the_manifest_still_records_which_steps_are_not_universal():
    """The deviation is a key in one file, and there is at least one of them.

    If this ever went to zero the composer's `platforms:` handling would stop
    being exercised, and the gaps check below would pass by having nothing to
    look at.
    """
    steps = _entries()
    restricted = [entry for entry in steps if entry.get("platforms")]
    assert restricted, "no manifest entry restricts itself to a platform"
    known = set(_PLATFORMS)
    for entry in restricted:
        assert set(entry["platforms"]) < known, entry
        assert len(set(entry["platforms"])) == len(entry["platforms"]), entry
    # Variants are separate entries for the same id, so ids outnumber groups.
    assert len(_assigned()) < len(steps)


@pytest.mark.parametrize("platform", _PLATFORMS)
def test_each_platform_runs_the_manifest_in_manifest_order(platform):
    composed = composed_steps(platform)
    expected = [
        entry
        for entry in _entries()
        if platform in (entry.get("platforms") or _PLATFORMS)
    ]
    assert [group["command"] for group in composed] == [
        entry["command"] for entry in expected
    ]
    display_name = platform_config(platform)["display_name"]
    assert [group["name"] for group in composed] == [
        entry["name"].replace("{{display_name}}", display_name) for entry in expected
    ]


def test_bw1000_fp8_diagnostic_runs_after_environment():
    environment, diagnostic = composed_steps("hygon")[:2]
    assert environment["manifest_id"] == "environment"
    assert diagnostic["manifest_id"] == "bw1000_fp8_ci"
    assert diagnostic["command"].startswith(
        'python "$GITHUB_WORKSPACE/benchmarks/bw1000_fp8_ci.py"'
    )
    assert (
        '--output "$FLAGCICD_REPORT_DIR/bw1000-fp8-perf.json"' in diagnostic["command"]
    )


@pytest.mark.parametrize("platform", ("hygon", "metax", "nvidia", "thead"))
def test_portable_operator_contracts_run_on_the_ordinary_wheel(platform):
    groups = [g for g in composed_steps(platform) if g["manifest_id"] == "vendor_ops"]
    assert len(groups) == 1
    assert "main_ops" in groups[0]["command"]
    assert "not cuda" not in groups[0]["command"]


@pytest.mark.parametrize("platform", _PLATFORMS)
def test_native_host_wheel_is_ready_before_the_common_regression(platform):
    groups = composed_steps(platform)
    ids = [group["manifest_id"] for group in groups]
    assert ids.count("native_host_build") == 1
    index = ids.index("native_host_build")
    assert index < ids.index("common_regression")
    assert ids.count("eager_ops_regression") == 1
    eager_index = ids.index("eager_ops_regression")
    assert index < eager_index
    shared_step = next(
        step for step in manifest()["steps"] if step["id"] == "eager_ops_regression"
    )
    assert groups[eager_index]["command"] == shared_step["command"]
    assert "tests/integration/test_eager_ops.py" in shared_step["command"]
    command = groups[index]["command"]
    mode = "--check-installed" if platform == "apple" else "--test-install"
    assert command.endswith(f"build_native_hosts_ci.sh {mode}")


def test_native_host_evidence_upload_follows_the_plan():
    workflow = yaml.safe_load(
        (_REPO / ".github/workflows/integration-tests.yml").read_text()
    )
    steps = workflow["jobs"]["integration-tests"]["steps"]
    upload = next(
        step
        for step in steps
        if step.get("with", {}).get("name", "").startswith("native-host-")
    )
    assert (
        "contains(fromJSON(needs.configuration.outputs.integration_tests).*.group_id, 'native_host_build')"
        in upload["if"]
    )


@pytest.mark.parametrize("profile", ["pr", "nightly"])
def test_native_host_programs_run_in_the_default_nvidia_lane(profile):
    config = platform_config("nvidia")
    groups = composer.compose(
        manifest(), config, "nvidia", platform_names(), profile=profile
    )
    selected = [g for g in groups if g["manifest_id"] == "nvidia_host_programs"]
    assert len(selected) == 1
    assert selected[0]["min_passed"] == 53
    assert "test_nvidia_host_program.py" in selected[0]["command"]
    assert "test_nvidia_metadata_views.py" in selected[0]["command"]


@pytest.mark.parametrize("profile", ["pr", "nightly"])
@pytest.mark.parametrize(
    "vendor,group_id,minimum",
    [
        ("ascend", "native_source_hosts", 94),
        ("metax", "native_source_hosts_metax", 72),
        ("hygon", "native_source_hosts_hygon", 217),
    ],
)
def test_native_source_hosts_require_the_installed_nonboxing_cohort(
    profile, vendor, group_id, minimum
):
    config = platform_config(vendor)
    groups = composer.compose(
        manifest(), config, vendor, platform_names(), profile=profile
    )
    selected = [g for g in groups if g["manifest_id"] == group_id]
    assert len(selected) == 1
    assert selected[0]["min_passed"] == minimum
    filename = (
        "test_hygon_native_hosts.py"
        if vendor == "hygon"
        else f"test_native_{vendor}_hosts.py"
    )
    assert filename in selected[0]["command"]
    if vendor == "metax":
        assert "test_native_metax_qwen_routes.py" in selected[0]["command"]
    if vendor == "ascend":
        vendor_ops = next(g for g in groups if g["manifest_id"] == "vendor_ops")
        assert '"ascend and not native_source_host"' in vendor_ops["command"]


def test_ascend_keeps_flaggems_coverage_on_the_installed_wheel():
    groups = {step["manifest_id"]: step for step in composed_steps("ascend")}
    config = "${GITHUB_WORKSPACE}/torch_fl/configs/backends_ascend.conf"
    for group_id, minimum in (("flaggems_ops", 18), ("flaggems_python_override", 22)):
        assert groups[group_id]["min_passed"] == minimum
        assert groups[group_id]["environment"] == {"FLAGOS_BACKEND_CONFIG": config}
    conformance = groups["flaggems_conformance"]
    assert conformance["min_passed"] == 33
    default, flaggems = conformance["command"].split(" && ", 1)
    assert "FLAGOS_BACKEND_CONFIG" not in default
    assert 'FLAGOS_BACKEND_CONFIG="$GITHUB_WORKSPACE/torch_fl/' in flaggems
    for name in ("test_flaggems_exclusions.py", "test_flaggems_route_table.py"):
        path = f"tests/integration/flaggems/{name}"
        assert path in default
        assert f"--ignore={path}" in flaggems


def test_the_only_substitution_is_the_display_name():
    """A second token would be a variable nothing expands, or a shell accident.

    The composer substitutes `{{display_name}}` in a name and passes every
    command through untouched, because a command's `${...}` belongs to the
    shell on the hardware runner.
    """
    for entry in _entries():
        assert set(_TOKEN_RE.findall(entry["name"])) <= {"{{display_name}}"}, entry
        assert not _TOKEN_RE.findall(entry["command"]), entry


@pytest.mark.parametrize("platform", _PLATFORMS)
def test_the_environment_step_is_handed_this_platforms_expectations(platform):
    """One check per platform, and the data it asserts on is the config's.

    This is the seam that replaced eight hand-written heredocs: the platform
    states what its wheel and device must look like, the manifest step hands
    that block over as JSON, and the check asserts it. The value has to survive
    the round trip unchanged, or the platform is checked against a different
    environment than it describes.
    """
    entry = _environment_entry()
    ((config_key, variable),) = (entry["environment_from_config"]).items()
    config = platform_config(platform)
    assert config_key in config, (platform, config_key)

    steps = composed_steps(platform)
    groups = [group for group in steps if "environment" in group]
    matching = [group for group in groups if variable in group["environment"]]
    assert len(matching) == 1, [group["name"] for group in steps]
    assert steps.index(matching[0]) == 0, "the environment check is not run first"
    assert matching[0]["environment"][variable] == json.dumps(
        config[config_key], separators=(",", ":"), sort_keys=True
    )
    assert json.loads(matching[0]["environment"][variable]) == config[config_key]


@pytest.mark.parametrize("platform", _PLATFORMS)
def test_every_expectation_key_is_one_the_check_script_reads(platform):
    """A misspelled key asserts nothing, so the vocabulary is closed.

    `check_platform_environment.py` refuses a key it does not read, and this
    holds the other end: a config written against a key the script has is a
    real expectation, and the shape of a bound or a FlagTree block is the one
    the script indexes into.
    """
    block = platform_config(platform)["environment_check"]
    assert block, f"{platform} states no environment expectations"
    unknown = sorted(set(block) - environment_check.SUPPORTED_KEYS)
    assert not unknown, (
        f"{platform} states {unknown}, which check_platform_environment.py does "
        "not read; add the key to SUPPORTED_KEYS and assert it"
    )
    for key in ("flagos_devices", "cuda_devices"):
        bound = block.get(key)
        if bound is not None:
            assert set(bound) <= _BOUND_KEYS, (platform, key, bound)
            assert len(bound) == 1, (platform, key, bound)
    if block.get("flagtree"):
        assert set(block["flagtree"]) == _FLAGTREE_KEYS, (platform, block["flagtree"])
    for key in ("require_package_files", "forbid_package_files", "require_imports"):
        if key in block:
            assert isinstance(block[key], list) and block[key], (platform, key)


_COMMAND_VARIABLE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")
# Supplied by GitHub Actions, the Python environment, or the integration
# workflow's wheel-only workspace step.
_RUNNER_VARIABLES = {
    "FLAGCICD_REPORT_DIR",
    "GITHUB_WORKSPACE",
    "HOME",
    "PATH",
    "PYTHONPATH",
    "RUNNER_TEMP",
}


@pytest.mark.parametrize("platform", _PLATFORMS)
def test_every_command_variable_has_an_environment_supplier(platform):
    """A group's `$NAME` must come from the config, or it cannot have run.

    Groups execute under `set -u`, so a variable the platform's
    `integration_environment` does not define ends the group with bash's
    "unbound variable" -- a line that names neither the variable's owner nor
    the configuration. That is how thead's two Qwen3 groups have been red
    since its checkpoint mount went away: the manifest still lists them and
    the config, correctly, has no MODEL_PATH to give them. Every `$NAME` a
    command reads therefore has to be a key the runner puts in that group's
    environment: the platform's `integration_environment` (which also carries
    the caller's own environment through) plus the group's inline
    `environment` mapping.
    """
    supplied = set(platform_config(platform).get("integration_environment") or {})
    for group in composed_steps(platform):
        supplied |= set(group.get("environment") or {})
    for group in composed_steps(platform):
        wanted = set(_COMMAND_VARIABLE.findall(group["command"]))
        missing = sorted(wanted - supplied - _RUNNER_VARIABLES)
        assert not missing, (
            f"{platform} runs '{group['name']}', whose command expands "
            f"{missing}, but its integration_environment defines none of them"
        )


@pytest.mark.parametrize("platform", _PLATFORMS)
def test_no_platform_config_carries_a_step_list_of_its_own(platform):
    """The migration is complete, or the loader would refuse the config.

    `load-platform-config.yml` fails a config that still defines
    `integration_tests`, because the leftover list would read as if it were
    running while the pipeline ran the manifest instead. This is that refusal
    stated where it can run without a checkout and a runner.
    """
    assert "integration_tests" not in platform_config(platform)


def test_the_steps_that_do_not_run_everywhere_are_exactly_the_recorded_ones():
    """The remaining per-platform coverage, held to the list above.

    Read the failure as a to-do list: each entry is a step one platform runs
    and another does not, which this layer's follow-ups close one at a time.
    """
    assigned = _assigned()
    gaps = {
        step_id: tuple(p for p in _PLATFORMS if p not in platforms)
        for step_id, platforms in assigned.items()
        if len(platforms) != len(_PLATFORMS)
    }
    assert gaps == _KNOWN_GAPS


_REFUSED = [
    pytest.param([], id="not-a-mapping"),
    pytest.param({}, id="no-steps-key"),
    pytest.param({"steps": {}}, id="steps-not-a-list"),
    pytest.param({"steps": []}, id="empty-steps"),
    pytest.param({"steps": [None]}, id="step-not-a-mapping"),
    pytest.param({"steps": [{"name": "N", "command": "c"}]}, id="no-id"),
    pytest.param({"steps": [{"id": "", "name": "N", "command": "c"}]}, id="empty-id"),
    pytest.param({"steps": [{"id": "a", "command": "c"}]}, id="no-name"),
    pytest.param(
        {"steps": [{"id": "a", "name": " ", "command": "c"}]}, id="blank-name"
    ),
    pytest.param({"steps": [{"id": "a", "name": "N"}]}, id="no-command"),
    pytest.param(
        {"steps": [{"id": "a", "name": "N", "command": "c", "if": "x"}]},
        id="unknown-key",
    ),
    pytest.param(
        {"steps": [{"id": "a", "name": "N", "command": "c", "platforms": []}]},
        id="empty-platforms",
    ),
    pytest.param(
        {"steps": [{"id": "a", "name": "N", "command": "c", "platforms": "nvidia"}]},
        id="platforms-not-a-list",
    ),
    pytest.param(
        {
            "steps": [
                {"id": "a", "name": "N", "command": "c", "platforms": ["nvidia_h100"]}
            ]
        },
        id="unknown-platform",
    ),
    pytest.param(
        {
            "steps": [
                {
                    "id": "a",
                    "name": "N",
                    "command": "c",
                    "platforms": ["nvidia", "nvidia"],
                }
            ]
        },
        id="repeated-platform",
    ),
    pytest.param(
        {"steps": [{"id": "a", "name": "N", "command": "c", "environment": "X"}]},
        id="environment-not-a-mapping",
    ),
    pytest.param(
        {
            "steps": [
                {"id": "a", "name": "N", "command": "c", "environment": {"A": ["x"]}}
            ]
        },
        id="environment-value-not-scalar",
    ),
    pytest.param(
        {
            "steps": [
                {"id": "a", "name": "N", "command": "c", "environment": {"A": True}}
            ]
        },
        id="environment-value-is-a-bool",
    ),
    pytest.param(
        {
            "steps": [
                {"id": "a", "name": "N", "command": "c", "environment_from_config": {}}
            ]
        },
        id="empty-environment_from_config",
    ),
    pytest.param(
        {
            "steps": [
                {
                    "id": "a",
                    "name": "N",
                    "command": "c",
                    "environment_from_config": {"k": ""},
                }
            ]
        },
        id="blank-environment_from_config-value",
    ),
]


@pytest.mark.parametrize("document", _REFUSED)
def test_a_manifest_that_cannot_be_composed_is_refused(document):
    """Every shape the composer cannot read fails loudly, and before a runner.

    The composer runs in the loader job, on ubuntu-latest, ahead of every
    hardware job: a manifest mistake caught here costs seconds, and the same
    mistake caught on a vendor runner costs a provisioning run and a queue.
    """
    with pytest.raises(composer.ManifestError):
        composer.validate_manifest(document, platform_names())


def test_a_step_whose_variants_are_not_adjacent_is_refused():
    """Variants of one step sit together, so merging them is a local edit."""
    document = {
        "steps": [
            {"id": "a", "name": "A", "command": "x", "platforms": ["nvidia"]},
            {"id": "b", "name": "B", "command": "y"},
            {"id": "a", "name": "A", "command": "x", "platforms": ["hygon"]},
        ]
    }
    with pytest.raises(composer.ManifestError, match="not contiguous"):
        composer.validate_manifest(document, platform_names())


def test_a_step_that_claims_a_platform_twice_is_refused():
    """Two variants covering one platform would run the step twice, silently."""
    document = {
        "steps": [
            {"id": "a", "name": "A", "command": "x", "platforms": ["nvidia"]},
            {"id": "a", "name": "A", "command": "x", "platforms": ["nvidia", "hygon"]},
        ]
    }
    with pytest.raises(composer.ManifestError, match="would run it twice"):
        composer.validate_manifest(document, platform_names())


def test_an_unknown_platform_is_refused():
    with pytest.raises(composer.ManifestError, match="unknown platform"):
        composer.compose(
            manifest(),
            platform_config("nvidia"),
            "nvidia_h100",
            platform_names(),
        )


def test_a_platform_config_that_is_not_a_mapping_is_refused():
    with pytest.raises(composer.ManifestError, match="must be a mapping"):
        composer.compose(manifest(), None, "nvidia", platform_names())


def test_a_config_without_a_display_name_is_refused():
    """The display name reaches job and step names, so it cannot be blank."""
    config = platform_config("nvidia")
    del config["display_name"]
    with pytest.raises(composer.ManifestError, match="display_name"):
        composer.compose(manifest(), config, "nvidia", platform_names())


def test_a_config_that_omits_the_block_a_step_reads_is_refused():
    """A platform whose expectations never arrived must not pass the check."""
    config = platform_config("metax")
    config.pop("environment_check")
    with pytest.raises(composer.ManifestError, match="does not define it"):
        composer.compose(manifest(), config, "metax", platform_names())


def test_a_block_stated_as_a_non_mapping_is_refused():
    """The step is handed a mapping; a scalar would reach it as JSON text."""
    config = copy.deepcopy(platform_config("metax"))
    config["environment_check"] = "metax"
    with pytest.raises(composer.ManifestError, match="rather than the mapping"):
        composer.compose(manifest(), config, "metax", platform_names())


def test_a_config_whose_expectations_no_running_step_reads_is_refused():
    """The other direction: data nobody consumes is data nobody checks.

    Left alone, a platform can carry a whole block of expectations while the
    step that would assert them is restricted to some other platform.
    """
    document = manifest()
    for entry in document["steps"]:
        if entry.get("environment_from_config"):
            entry["platforms"] = ["nvidia"]
    with pytest.raises(
        composer.ManifestError, match="no step that runs on this platform"
    ):
        composer.compose(
            document,
            platform_config("metax"),
            "metax",
            platform_names(),
        )


def test_a_manifest_that_leaves_a_platform_with_no_steps_is_refused():
    """An empty pipeline is a broken manifest, not a fast platform."""
    document = {
        "steps": [{"id": "a", "name": "A", "command": "x", "platforms": ["nvidia"]}]
    }
    with pytest.raises(composer.ManifestError, match="no steps apply"):
        composer.compose(
            document,
            platform_config("hygon"),
            "hygon",
            platform_names(),
        )


def test_kunlunxin_group_timeout_preserves_group_selection():
    config = platform_config("kunlunxin")
    base = {k: v for k, v in config.items() if k != "integration_group_timeouts"}
    for profile in composer.SUPPORTED_PROFILES:
        original = composer.compose(
            manifest(), base, "kunlunxin", platform_names(), profile
        )
        changed = composer.compose(
            manifest(), config, "kunlunxin", platform_names(), profile
        )
        group = next(
            step
            for step in original
            if step["manifest_id"] == "portable_top_level_contracts"
        )
        group["environment"] = {"FLAGCICD_CASE_TIMEOUT": "300"}
        assert changed == original


@pytest.mark.parametrize(
    "group_timeouts", [{"unknown": 300}, {"portable_top_level_contracts": 0}]
)
def test_group_timeout_rejects_unknown_groups_and_invalid_deadlines(group_timeouts):
    config = platform_config("kunlunxin")
    config["integration_group_timeouts"] = group_timeouts
    with pytest.raises(composer.ManifestError):
        composer.compose(manifest(), config, "kunlunxin", platform_names())


def test_the_composer_json_cli_composes_the_same_groups(tmp_path, capsys):
    """Keep the standalone JSON inspection CLI consistent with compose()."""
    manifest_json = tmp_path / "manifest.json"
    config_json = tmp_path / "cuda.json"
    manifest_json.write_text(json.dumps(manifest()))
    config_json.write_text(json.dumps(platform_config("nvidia")))

    assert (
        composer.main(
            [
                "--profile",
                "nightly",
                "--platform",
                "nvidia",
                "--manifest",
                str(manifest_json),
                "--platform-config",
                str(config_json),
                "--config-dir",
                str(_CONFIG_DIR),
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out) == composed_steps("nvidia")
    # The loader prints how far the platforms still differ, once per platform.
    assert "nvidia:" in captured.err
    assert "do not run on every platform yet" in captured.err


def test_the_loader_refuses_a_platform_with_no_config(tmp_path, capsys):
    manifest_json = tmp_path / "manifest.json"
    manifest_json.write_text(json.dumps(manifest()))
    # The config is handed over by path, but named for a platform the directory
    # does not define, which is the case the loader must refuse.
    (tmp_path / "nvidia_h100.json").write_text(json.dumps(platform_config("nvidia")))

    assert (
        composer.main(
            [
                "--profile",
                "nightly",
                "--platform",
                "nvidia_h100",
                "--manifest",
                str(manifest_json),
                "--platform-config",
                str(tmp_path / "nvidia_h100.json"),
                "--config-dir",
                str(_CONFIG_DIR),
            ]
        )
        == 1
    )
    assert "::error::" in capsys.readouterr().err
