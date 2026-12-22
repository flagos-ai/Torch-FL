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

"""Keep matrix routing, checkout source and the required gate in agreement."""

import importlib.util
import json
from collections import Counter
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
CONFIGS = ROOT / ".github" / "configs"
PLATFORMS = sorted(
    path.stem
    for path in CONFIGS.glob("*.yml")
    if path.stem not in {"template", "image_sources", "platforms"}
)


sys.path.insert(0, str(ROOT / ".github/scripts"))
try:
    import flagcicd_plan as PLANNER
    from ci.hardware_parity import GROUP_ID, REQUIRED_COMMON_CASES, TEST_PATH
    from run_integration_tests import requires_pytest

    spec = importlib.util.spec_from_file_location(
        "routing_ci_gate", ROOT / ".github/scripts/flagcicd_report.py"
    )
    REPORTER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(REPORTER)
finally:
    sys.path.pop(0)


def gate_plan(selected=False):
    request = {
        "source_repository": "owner/fork",
        "source_sha": "a" * 40,
        "control_sha": "c" * 40,
        "base_sha": "b" * 40,
        "task_id": "",
        "parent_run_id": "",
        "run_id": "42",
        "run_attempt": "1",
    }
    contract = yaml.safe_load((ROOT / ".flagcicd/project.yaml").read_text())
    return PLANNER.build_ci_plan(
        request,
        contract,
        ROOT,
        ["README.md"],
        "workflow_dispatch" if selected else "pull_request",
        dispatch=PLATFORMS[0] if selected else "",
    )


def _shared_test_files(workflow):
    return [
        token
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("id") != "legacy-shared-unit-tests"
        for token in shlex.split(step.get("run", ""), comments=True)
        if token.startswith("tests/")
        and Path(token).name.startswith("test_")
        and token.endswith(".py")
    ]


def test_cpu_workflows_do_not_schedule_the_same_explicit_test_file_twice():
    agnostic = _shared_test_files(_workflow("agnostic-checks.yml"))
    codegen = _shared_test_files(_workflow("codegen-checks.yml"))
    assert len(agnostic) == len(set(agnostic))
    assert len(codegen) == len(set(codegen))
    assert not set(agnostic) & set(codegen)
    assert "tests/unit/test_gen_vendor_confs.py" in agnostic
    assert "tests/unit/test_host_program_admission.py" in codegen


def test_wheel_probes_only_repeat_the_libtorch_overlay_contract():
    import re

    codegen = set(_shared_test_files(_workflow("codegen-checks.yml")))
    cpu = set(_shared_test_files(_workflow("agnostic-checks.yml"))) | codegen
    steps = _workflow("integration-tests.yml")["jobs"]["integration-tests"]["steps"]
    probes = set()
    for step in steps:
        if "wheel unit tests" in step.get("name", ""):
            assert "codegen_coverage_artifact" not in step["if"]
            assert "codegen_coverage_artifact" not in step["run"]
            probes.update(re.findall(r"tests/unit/[\w/]+\.py", step["run"]))
    missing = sorted(path for path in cpu | probes if not (ROOT / path).is_file())
    assert not missing, f"Scheduled test files do not exist: {missing}"
    assert cpu & probes <= {"tests/unit/test_vendor_libtorch_overlay.py"}


def test_stdlib_vendor_conf_check_has_one_lightweight_owner():
    calls = []
    for name in ("agnostic-checks.yml", "codegen-checks.yml"):
        for job in _workflow(name)["jobs"].values():
            for step in job.get("steps", []):
                for line in step.get("run", "").replace("\\\n", " ").splitlines():
                    argv = shlex.split(line, comments=True)
                    if (
                        argv
                        and argv[0] in ("python", "python3")
                        and argv[1:]
                        == ["scripts/codegen/gen_vendor_confs.py", "--check"]
                    ):
                        calls.append(name)
    assert calls == ["agnostic-checks.yml"]


def test_both_entries_still_require_both_shared_cpu_jobs():
    ci = _workflow("ci.yml")["jobs"]
    entry = _workflow("flagcicd-entry.yml")["jobs"]
    assert {"agnostic-checks", "codegen-checks"} <= set(ci["ci-complete"]["needs"])
    assert {"agnostic", "codegen"} <= set(entry["complete"]["needs"])
    assert {"agnostic", "codegen"} <= set(entry["platforms"]["needs"])


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_ascend_installs_the_default_native_host_wheel_before_the_full_suite():
    config = yaml.safe_load((CONFIGS / "ascend.yml").read_text())
    assert config["integration_environment"]["FLAGCICD_NATIVE_HOST_DEFAULT"] == "1"
    assert config["integration_environment"]["FLAGCICD_ASCEND_PARALLEL_TESTS"] == "1"
    steps = _workflow("integration-tests.yml")["jobs"]["integration-tests"]["steps"]
    order = {step["id"]: index for index, step in enumerate(steps) if "id" in step}
    assert (
        order["receive-wheelhouse"]
        < order["setup"]
        < order["build"]
        < order["validate"]
        < order["install"]
        < order["integration-tests"]
    )
    assert "--build-default" in steps[order["build"]]["run"]
    install = steps[order["install"]]["run"]
    assert "build_native_hosts_ci.sh --install-default" in install
    helper = (WORKFLOWS.parent / "scripts/build_native_hosts_ci.sh").read_text()
    assert "--check-native-host-backend" in helper
    assert 'python "$record_wheel" --wheel "$evidence"/*.whl' in helper
    assert "torch-fl-native-host-install" in helper


def test_thead_tests_start_after_the_default_native_host_install():
    config = yaml.safe_load((CONFIGS / "thead.yml").read_text())
    assert config["integration_environment"]["FLAGCICD_NATIVE_HOST_DEFAULT"] == "1"
    steps = _workflow("integration-tests.yml")["jobs"]["integration-tests"]["steps"]
    order = {
        step.get("id", step["name"]): i
        for i, step in enumerate(steps)
        if "name" in step
    }
    assert (
        order["setup"]
        < order["Check T-Head runner devices"]
        < order["thead-native-host-seed"]
        < order["thead-native-host-download"]
        < order["build"]
        < order["validate"]
        < order["install"]
        < order["Verify T-Head runtime from the installed wheel"]
        < order["integration-tests"]
    )
    for name in (
        "Check T-Head runner devices",
        "Verify T-Head runtime from the installed wheel",
    ):
        assert steps[order[name]]["if"] == (
            "inputs.platform == 'thead' && env.FLAGCICD_NATIVE_HOST_DEFAULT == '1'"
        )
    probe = steps[order["Check T-Head runner devices"]]
    assert probe["timeout-minutes"] == 2
    assert "check_thead_runtime.sh --devices" in probe["run"]
    check = (WORKFLOWS.parent / "scripts/check_thead_runtime.sh").read_text()
    assert "--check-runner-devices" in check.split("--inplace)", 1)[0]


def test_case_gate_runs_the_trusted_controller_against_submitted_data():
    workflow = _workflow("case-gap-issues.yml")
    assert set(workflow[True]) == {
        "workflow_call",
        "workflow_dispatch",
    }
    assert workflow["permissions"] == {"contents": "read", "issues": "read"}
    steps = workflow["jobs"]["verify-gate"]["steps"]
    checkouts = [
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert [step["with"]["path"] for step in checkouts] == ["registry", "trusted"]
    registry, trusted = (step["with"] for step in checkouts)
    assert trusted["ref"] == "${{ inputs.checkout_ref || github.sha }}"
    assert trusted["repository"] == (
        "${{ inputs.checkout_repository || github.repository }}"
    )
    assert registry["ref"] == (
        "${{ inputs.registry_ref || inputs.checkout_ref || github.sha }}"
    )
    assert registry["repository"] == (
        "${{ inputs.registry_repository || inputs.checkout_repository || github.repository }}"
    )
    assert registry["fetch-depth"] == 0
    assert "fetch-depth" not in trusted
    assert (
        ".github/scripts/ci/check_case_gap_issues.py\n" in registry["sparse-checkout"]
    )
    assert trusted["sparse-checkout"] == (
        ".github/scripts/ci/check_case_gap_issues.py\n"
    )
    assert registry["sparse-checkout"] == (
        ".github/scripts/ci/check_case_gap_issues.py\n"
        "tests/integration/case_gap_issues.py\n"
        "tests/integration/skip_policy.py\n"
        "tests/integration/skip_policy_baseline.json\n"
        "tests/integration/flaggems/\n"
        "tests/integration/ops/\n"
        "tests/unit/test_integration_source_contract.py\n"
    )
    assert all(step["persist-credentials"] is False for step in (trusted, registry))
    query = next(
        step for step in steps if step.get("name", "").startswith("Require every")
    )
    assert query["working-directory"] == "trusted"
    assert "--script-root" in query["run"]
    assert "--registry" in query["run"]
    assert 'controller="$GITHUB_WORKSPACE/trusted/' in query["run"]
    assert "python \"$controller\" --help | grep -q -- '--baseline'" in query["run"]
    assert "--baseline" in query["run"]
    assert (
        "GITHUB_WORKSPACE/registry/tests/integration/case_gap_issues.py" in query["run"]
    )
    assert (
        "GITHUB_WORKSPACE/registry/tests/integration/skip_policy_baseline.json"
        in query["run"]
    )


def test_main_ci_runs_the_issue_gate_for_pull_requests():
    main = _workflow("ci.yml")
    job = main["jobs"]["case-gap-issues"]
    assert job["uses"] == "./.github/workflows/case-gap-issues.yml"
    assert set(job["secrets"]) == {"GH_TOKEN"}
    assert job["permissions"] == {"contents": "read", "issues": "read"}
    assert "case-gap-issues" in main["jobs"]["ci-complete"]["needs"]
    assert "case-gap-issues" in main["jobs"]["discover-platforms"]["needs"]
    reusable = _workflow("case-gap-issues.yml")
    inputs = reusable[True]["workflow_call"]
    assert inputs["inputs"]["checkout_repository"]["required"] is True
    assert inputs["inputs"]["checkout_ref"]["required"] is True
    assert inputs["inputs"]["registry_repository"]["required"] is True
    assert inputs["inputs"]["registry_ref"]["required"] is True
    assert {"GH_TOKEN"} <= inputs["secrets"].keys()
    assert "statuses" not in reusable["jobs"]["verify-gate"]["permissions"]
    assert job["with"] == {
        "checkout_repository": "${{ needs.resolve-checkout.outputs.base_repository }}",
        "checkout_ref": "${{ needs.resolve-checkout.outputs.base_ref }}",
        "registry_repository": "${{ needs.resolve-checkout.outputs.repository }}",
        "registry_ref": "${{ needs.resolve-checkout.outputs.ref }}",
    }
    resolve = main["jobs"]["resolve-checkout"]
    assert resolve["outputs"]["base_repository"] == (
        "${{ steps.resolve.outputs.base_repository }}"
    )
    assert resolve["outputs"]["base_ref"] == ("${{ steps.resolve.outputs.base_ref }}")


def test_main_ci_runs_the_issue_checker_from_the_main_after_this_change():
    """The base is exposed so the first-commit run can be retried after merge."""
    main = _workflow("ci.yml")
    gate = main["jobs"]["ci-complete"]
    assert gate["outputs"]["base_sha"] == (
        "${{ needs.resolve-checkout.outputs.base_ref }}"
    )


def test_required_gate_covers_matrix_pipeline():
    jobs = _workflow("ci.yml")["jobs"]
    gate = jobs["ci-complete"]
    assert set(gate["needs"]) == {
        "resolve-checkout",
        "lint",
        "agnostic-checks",
        "codegen-checks",
        "case-gap-issues",
        "discover-platforms",
        "platform-pipeline",
    }
    assert (
        jobs["platform-pipeline"]["uses"] == "./.github/workflows/integration-tests.yml"
    )
    assert jobs["platform-pipeline"]["strategy"]["matrix"]["platform"] == (
        "${{ fromJson(needs.discover-platforms.outputs.platforms) }}"
    )
    assert not list(WORKFLOWS.glob("integration-test-*.yml"))
    assert not (WORKFLOWS / "all-tests-common.yml").exists()


def test_platform_tests_and_manifest_use_the_resolved_source():
    caller = _workflow("ci.yml")["jobs"]["platform-pipeline"]
    assert "resolve-checkout" in caller["needs"]
    assert caller["with"]["checkout_repository"] == (
        "${{ needs.resolve-checkout.outputs.repository }}"
    )
    assert caller["with"]["checkout_ref"] == (
        "${{ needs.resolve-checkout.outputs.ref }}"
    )

    workflow = _workflow("integration-tests.yml")
    inputs = workflow[True]["workflow_call"]["inputs"]
    assert {"checkout_repository", "checkout_ref"} <= inputs.keys()
    config_call = workflow["jobs"]["configuration"]["with"]
    assert config_call["checkout_repository"] == "${{ inputs.checkout_repository }}"
    assert config_call["checkout_ref"] == "${{ inputs.checkout_ref }}"
    checkout = next(
        step
        for step in workflow["jobs"]["integration-tests"]["steps"]
        if step.get("name") == "Checkout resolved Torch-FL source"
    )["with"]
    assert checkout["repository"] == (
        "${{ inputs.checkout_repository || github.repository }}"
    )
    assert checkout["ref"] == "${{ inputs.checkout_ref || github.ref }}"
    assert checkout["persist-credentials"] is False

    config_workflow = _workflow("load-platform-config.yml")
    config_inputs = config_workflow[True]["workflow_call"]["inputs"]
    assert {"checkout_repository", "checkout_ref"} <= config_inputs.keys()
    config_checkout = next(
        step
        for step in config_workflow["jobs"]["configuration"]["steps"]
        if step.get("name") == "Checkout source data"
    )["with"]
    assert config_checkout["repository"] == (
        "${{ inputs.checkout_repository || github.repository }}"
    )
    assert config_checkout["ref"] == "${{ inputs.checkout_ref || github.ref }}"


@pytest.mark.parametrize("platform", PLATFORMS)
def test_dispatch_can_select_each_platform(platform):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / ".github" / "scripts" / "ci" / "generate_matrix.py"),
            "--event-name",
            "workflow_dispatch",
            "--configs-dir",
            str(CONFIGS),
            "--dispatch-platforms",
            platform,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    scheduled = [platform]
    assert json.loads(result.stdout.removeprefix("platforms=")) == scheduled


@pytest.mark.parametrize("selected", [True, False])
@pytest.mark.parametrize("result", ["success", "skipped", "failure", "cancelled"])
def test_required_gate_checks_platform_result(tmp_path, selected, result):
    gate = _workflow("ci.yml")["jobs"]["ci-complete"]
    results = {name: {"result": "success"} for name in gate["needs"]}
    results["platform-pipeline"]["result"] = result
    plan = gate_plan(selected)
    report = REPORTER.aggregate(
        plan, results, tmp_path, 1, pr_sha=None if selected else plan["source_sha"]
    )
    assert report["status"] != "passed"
    if result == "success":
        assert any("missing platform report" in e for e in report["errors"])
    else:
        assert any("platform-pipeline:" in e for e in report["errors"])


def _parity_reports(plan, directory, *, defect=""):
    """Write reports shaped like the outputs of all planned hardware jobs."""
    context = {key: plan[key] for key in REPORTER.IDENTITY}
    for lane in plan["execution_plan"]:
        platform = lane["name"]
        lane_defect = defect if platform == "metax" else ""
        if lane_defect == "missing_report":
            continue
        groups, sessions = [], []
        for group in lane["groups"]:
            requires_report = requires_pytest(group["command"])
            groups.append(
                {
                    **group,
                    "requires_pytest": requires_report,
                    "returncode": 0,
                    "status": "passed",
                }
            )
            if not requires_report:
                continue
            group_id = group["group_id"]
            size = max(2, group.get("min_passed", 0))
            cases = [f"{TEST_PATH}/test_device.py::test_case_{i}" for i in range(size)]
            if group_id == GROUP_ID and defect != "missing_reductions":
                cases = sorted(REQUIRED_COMMON_CASES) + cases
            outcomes = ["passed"] * len(cases)
            collectors = []
            if group_id == GROUP_ID:
                if lane_defect == "inventory":
                    cases[-1] = f"{TEST_PATH}/test_device.py::test_platform_only"
                elif lane_defect in {"skipped", "xfailed", "xpassed"}:
                    outcomes[-1] = lane_defect
                elif lane_defect == "collection_skip":
                    collectors = [f"{TEST_PATH}/test_skipped.py"]
            counts = dict(Counter(outcomes), total=len(cases), collected=len(cases))
            if group_id == GROUP_ID and lane_defect == "deselected":
                counts["deselected"] = 1
            sessions.append(
                {
                    "report": group_id + ".json",
                    "group_id": group_id,
                    "group": group["name"],
                    "context": context,
                    "platform": platform,
                    "run_attempt": 1,
                    "selected_nodeids": cases,
                    "observed_nodeids": cases,
                    "exitcode": 0,
                    "summary": counts,
                    "collection_failures": collectors,
                    "tests_details": [
                        {"nodeid": case, "outcome": status}
                        for case, status in zip(cases, outcomes)
                    ],
                }
            )
        execution = {
            "groups": groups,
            "expected": [group["name"] for group in groups],
            "context": context,
            "platform": platform,
            "run_attempt": 1,
            "environment": lane["environment"],
        }
        totals = Counter()
        for session in sessions:
            totals.update(session["summary"])
        report = {
            **REPORTER.identity(plan),
            "schema_version": REPORTER.SCHEMA,
            "report_type": "platform",
            "platform": {"name": platform},
            "run_attempt": 1,
            "configuration_result": "success",
            "execution_result": "success",
            "execution_attempt": "1",
            "status": "passed",
            "stages": dict.fromkeys(REPORTER.REQUIRED_STAGES, "success"),
            "evidence": {"execution": execution, "sessions": sessions},
            "groups": REPORTER.summarize_groups(execution, sessions),
            "metrics": {"tests": dict(totals)},
        }
        if lane_defect == "commit":
            report["source_sha"] = "d" * 40
        (directory / f"flagcicd-platform-{platform}-1.json").write_text(
            json.dumps(report)
        )


@pytest.mark.parametrize(
    "defect, message",
    [
        ("", ""),
        ("nine_lanes", "PR plan is missing required platforms: thead"),
        ("missing_group", "metax: expected the unfiltered common regression group"),
        ("filtered_group", "metax: expected the unfiltered common regression group"),
        ("missing_report", "missing platform report: metax"),
        ("missing_reductions", "missing required common regression cases:"),
        ("commit", "report identity does not match the plan"),
        ("inventory", "common regression inventory differs from apple"),
        ("skipped", "test_case_1 (skipped)"),
        ("xfailed", "test_case_1 (xfailed)"),
        ("xpassed", "test_case_1 (xpassed)"),
        ("collection_skip", "test_skipped.py"),
        ("deselected", "all common regression cases must be collected and pass"),
        ("old_plan", "the PR plan belongs to another source revision"),
    ],
)
def test_pr_hardware_gate_requires_identical_passing_common_cases(
    tmp_path, defect, message
):
    plan = gate_plan()
    if defect == "nine_lanes":
        plan["expected_platforms"].remove("thead")
        plan["execution_plan"] = [
            lane for lane in plan["execution_plan"] if lane["name"] != "thead"
        ]
    if defect in {"missing_group", "filtered_group"}:
        metax = next(lane for lane in plan["execution_plan"] if lane["name"] == "metax")
        common = next(
            group for group in metax["groups"] if group["group_id"] == GROUP_ID
        )
        if defect == "missing_group":
            metax["groups"].remove(common)
        else:
            common["command"] += " -k test_case_0"
    if defect in {"nine_lanes", "missing_group", "filtered_group"}:
        plan["plan_hash"] = PLANNER.plan_hash(plan)
    _parity_reports(plan, tmp_path, defect=defect)
    jobs = {
        name: {"result": "success"}
        for name in [*plan["expected_shared_checks"], "platform-pipeline"]
    }
    source = "e" * 40 if defect == "old_plan" else plan["source_sha"]
    report = REPORTER.aggregate(plan, jobs, tmp_path, 1, "ci", pr_sha=source)
    assert (report["status"] == "passed") == (not defect)
    if message:
        assert any(message in error for error in report["errors"]), report["errors"]


@pytest.mark.parametrize(
    "name",
    [
        "resolve-checkout",
        "lint",
        "agnostic-checks",
        "codegen-checks",
        "case-gap-issues",
        "discover-platforms",
    ],
)
def test_required_gate_rejects_skipped_shared_checks(tmp_path, name):
    gate = _workflow("ci.yml")["jobs"]["ci-complete"]
    results = {job: {"result": "success"} for job in gate["needs"]}
    results[name]["result"] = "skipped"
    report = REPORTER.aggregate(gate_plan(), results, tmp_path, 1)
    assert report["status"] != "passed"
    assert any(name + ":" in e and "skipped" in e for e in report["errors"])


def _container_expression(name):
    job = next(j for j in _workflow(name)["jobs"].values() if "steps" in j)
    return job["container"]


def test_nvidia_ci_builds_and_installs_one_default_native_host_wheel():
    plan = gate_plan()
    nvidia = next(lane for lane in plan["execution_plan"] if lane["name"] == "nvidia")
    assert nvidia["environment"]["FLAGCICD_NATIVE_HOST_DEFAULT"] == "1"
    assert nvidia["environment"]["TORCH_FL_CI_NATIVE_HOST_CACHE"] == "1"
    setup = next(g for g in nvidia["groups"] if g["group_id"] == "native_host_build")
    assert setup["command"].endswith("build_native_hosts_ci.sh --test-install")

    job = _workflow("integration-tests.yml")["jobs"]["integration-tests"]
    assert "integration_environment" in job["env"]["FLAGCICD_NATIVE_HOST_DEFAULT"]
    steps = {step.get("id"): step for step in job["steps"]}
    assert "build_native_hosts_ci.sh --build-default" in steps["build"]["run"]
    assert "--check-native-host-backend" in steps["validate"]["run"]
    assert "build_native_hosts_ci.sh --install-default" in steps["install"]["run"]
    install_env = job["env"] | steps["install"].get("env", {})
    assert install_env["CI_PLAN_CONTEXT"] == "${{ inputs.execution_plan_context }}"


@pytest.mark.parametrize("name", ["build-wheel-common.yml", "integration-tests.yml"])
def test_the_container_is_empty_when_the_config_names_no_image(name):
    """A platform that uses the runner's own accelerator needs no container.

    `container:` is a job field, not a step, and it cannot use `if:`. The
    expression supplies the vendor image when the config has one and `null`
    otherwise, which omits the field on a macOS runner.
    """
    expression = _container_expression(name)
    assert isinstance(expression, str), expression
    assert expression.startswith("${{")
    assert "fromJson(format(" in expression
    assert " && " in expression and " || null }}" in expression
    assert expression.count("container_volumes") == 1
    assert expression.count("container_options") == 1


def test_the_container_expression_uses_empty_config_fields_as_placeholders():
    """Every input still has a value even though its resulting object is null."""
    for config in CONFIGS.glob("*.yml"):
        if config.stem in {"template", "image_sources", "platforms"}:
            continue
        values = yaml.safe_load(config.read_text(encoding="utf-8"))
        assert isinstance(values.get("container_options"), str), config
        assert isinstance(values.get("ci_image"), str), config


def test_the_container_expression_uses_json_values_for_yaml_fields():
    """Keep the generated image and options as strings when they contain YAML syntax."""
    for name, job in (
        ("build-wheel-common.yml", "build"),
        ("integration-tests.yml", "integration-tests"),
    ):
        expression = _workflow(name)["jobs"][job]["container"]
        assert "toJson(" in expression
        assert expression.count("toJson(") == 2
        assert '"image":"{0}"' not in expression
        assert '"options":"{2}"' not in expression


def test_the_one_platform_without_a_container_is_apple():
    """An empty image is allowed only for MPS.

    A vendor config that lost its image would otherwise run outside its prepared
    container and fail on missing runtime dependencies.
    """
    empty = []
    for platform in PLATFORMS:
        config = yaml.safe_load((CONFIGS / f"{platform}.yml").read_text())
        assert "ci_image" in config, platform
        assert isinstance(config["ci_image"], str), platform
        if config["ci_image"] == "":
            empty.append(platform)
    assert empty == ["apple"]


@pytest.mark.parametrize(
    "image,accepted", [("", True), ("vendor/image", True), (None, False), (42, False)]
)
def test_the_loader_accepts_an_empty_image_but_rejects_null_or_non_strings(
    tmp_path, image, accepted
):
    import shutil

    shutil.copytree(ROOT / ".github/configs", tmp_path / ".github/configs")
    (tmp_path / ".github/scripts").mkdir()
    shutil.copyfile(
        ROOT / ".github/scripts/set_env.sh", tmp_path / ".github/scripts/set_env.sh"
    )
    shutil.copyfile(
        ROOT / ".github/integration-manifest.yml",
        tmp_path / ".github/integration-manifest.yml",
    )
    config_path = tmp_path / ".github/configs/nvidia.yml"
    config = yaml.safe_load(config_path.read_text())
    config["ci_image"] = image
    config_path.write_text(yaml.safe_dump(config))
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / ".github/scripts/platform_config.py"),
            "--source",
            str(tmp_path),
            "--lane",
            "nvidia",
            "--output",
            str(tmp_path / "outputs"),
        ],
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is accepted, result.stderr
    if not accepted:
        assert "ci_image" in result.stderr
        assert not (tmp_path / "outputs").exists()


def test_the_apple_lane_is_locked_to_the_standard_hosted_apple_silicon_runner():
    """Pin the label with an Apple Silicon host without a paid larger runner."""
    config = yaml.safe_load((CONFIGS / "apple.yml").read_text(encoding="utf-8"))
    assert config["runner_labels"] == ["macos-15"]
    assert config["ci_image"] == ""
    assert config["environment_check"]["flagos_devices"] == {"at_least": 1}


def test_gate_import_remains_isolated_when_hardware_reporting_plugin_is_loaded(
    tmp_path,
):
    env = os.environ.copy()
    for key in (
        "CI_PLAN_CONTEXT",
        "FLAGCICD_TEST_GROUP",
        "FLAGCICD_GROUP_ID",
        "FLAGCICD_COVERAGE_DIR",
        "PYTEST_ADDOPTS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    ):
        env.pop(key, None)
    env.update(
        PYTHONPATH=str(ROOT / ".github/scripts/pytest_reporting"),
        PYTEST_PLUGINS="flagcicd_report",
        FLAGCICD_REPORT_DIR=str(tmp_path / "reports"),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__)),
            "-k",
            "required_gate_rejects_skipped_shared_checks",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "6 passed" in result.stdout


def test_only_complete_coverage_is_published():
    steps = _workflow("integration-tests.yml")["jobs"]["integration-tests"]["steps"]
    upload = next(
        step
        for step in steps
        if step.get("name") == "Upload Python coverage to FlagCICD"
    )
    assert " ".join(upload["if"].split()) == (
        "${{ !cancelled() && steps.merge-coverage.outcome == 'success' && "
        "steps.flagcicd-auth.outputs.available == 'true' && "
        "steps.merge-coverage.outputs.complete == 'true' }}"
    )


def test_wheel_unit_probes_report_their_platform():
    steps = _workflow("integration-tests.yml")["jobs"]["integration-tests"]["steps"]
    names = {
        step["name"]
        for step in steps
        if step.get("name", "").startswith("Measure ")
        and "wheel unit tests" in step.get("name", "")
    }
    assert names == {
        "Measure extended NVIDIA wheel unit tests",
        "Measure selected Ascend wheel unit tests",
    }
    for step in steps:
        if step.get("name") in names:
            assert step["env"]["REPORT_PLATFORM"] == "${{ inputs.platform }}"
