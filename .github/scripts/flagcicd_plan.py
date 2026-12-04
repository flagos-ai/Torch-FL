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

"""Build an auditable test plan from the source diff and one capability contract."""

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml

from ci.generate_matrix import (
    _changed_files,
    _platforms_from_dispatch,
    _platforms_from_files,
    select_platforms,
)
from ci.hardware_parity import validate_pr_plan
from platform_config import (
    compile_platform,
    consume_plan,
    lane_configuration,
    load_platform_data,
    plan_hash,
)
from compose_integration_manifest import validate_profile


LEVELS = {"L0": 0, "L1": 1, "L2": 2}


def infer_level(changed, contract):
    policy = contract["risk_rules"]
    if changed is None:
        return policy["no_diff_level"], policy["unknown_risk"], [], "unavailable"
    level, risk, matched = "L0", "R0", []
    for path in changed:
        path = path[2:] if path.startswith("./") else path
        rules = [
            rule
            for rule in policy["rules"]
            if any(fnmatch.fnmatchcase(path, pattern) for pattern in rule["paths"])
        ]
        if not rules:
            rules = [
                {
                    "id": "unknown",
                    "minimum_level": policy["unknown_level"],
                    "risk": policy["unknown_risk"],
                }
            ]
        for rule in rules:
            level = max((level, rule["minimum_level"]), key=LEVELS.__getitem__)
            risk = max(risk, rule["risk"])
            matched.append({"path": path, "rule": rule["id"]})
    return level, risk, matched, "available"


def build_plan(request, contract, source, changed):
    requested = request["requested_level"]
    if requested not in ("auto", *LEVELS):
        raise ValueError("unsupported test level")
    configs = source / ".github/configs"
    platform_configs, raw_configs = load_platform_data(source)
    known = list(platform_configs)
    if not known:
        raise ValueError("no platform configurations found")
    selection = request["platforms"]
    if isinstance(selection, list):
        if not selection or not all(
            isinstance(p, str) and p in known for p in selection
        ):
            raise ValueError("platforms must be a non-empty array of platform names")
        selection = ",".join(selection)
    if not isinstance(selection, str) or not selection.strip():
        raise ValueError(
            "platforms must be all, a comma-separated list, or a JSON array"
        )
    profile = request.get("profile", "pr")
    validate_profile(profile)
    if profile == "nightly" and selection.strip() != "all":
        raise ValueError("nightly requires platforms=all")
    reasons = [{"kind": "dispatch", "requested": selection}]
    selected = _platforms_from_dispatch(selection, known)
    if profile == "pr" and selection.strip() == "all" and changed is not None:
        reasons = []
        selected = _platforms_from_files(
            changed, known, configs, reasons, platform_configs
        )
    elif changed is None and profile == "pr" and selection.strip() == "all":
        reasons = [{"kind": "diff_unavailable"}]
    if profile == "nightly":
        reasons = [{"kind": "nightly_full_matrix"}]
    inferred, risk, matched, diff_status = infer_level(changed, contract)
    level = max(
        (inferred, "L0" if requested == "auto" else requested), key=LEVELS.__getitem__
    )
    if profile == "nightly":
        level = "L2"
    if contract["levels"][level]["support"] != "supported":
        raise ValueError(f"test level {level} is not supported")
    # An explicit hardware request must not become an empty, passing matrix.
    if level == "L2" and not selected:
        selected = _platforms_from_dispatch("all", known)
        reasons.append({"kind": "l2_requires_hardware"})
    plan = {
        "schema_version": "flagcicd.plan/v1",
        **request,
        "entry": "flagcicd",
        "profile": profile,
        "test_level": level,
        "scope": contract["levels"][level]["scope"],
        "risk_level": risk,
        "risk_rule_version": contract["risk_rules"]["version"],
        "diff_status": diff_status,
        "changed_files": changed,
        "matched_rules": matched,
        "platforms": selected,
        "validated_platforms": selected or known,
        "expected_platforms": selected if level == "L2" else [],
        "expected_shared_checks": ["lint", "plan"]
        + ([] if level == "L0" else ["agnostic", "codegen"]),
        "selection_reasons": reasons,
    }
    return complete_plan(plan, contract, source, platform_configs, raw_configs)


def build_ci_plan(
    request,
    contract,
    source,
    changed,
    event_name,
    labels=(),
    dispatch="",
    *,
    event_ref="",
):
    """Plan automatic CI without applying the external entry's level policy."""
    profile = request.get("profile", "pr")
    validate_profile(profile)
    if profile == "nightly" and dispatch not in ("", "all"):
        raise ValueError("nightly requires platforms=all")
    platform_configs, raw_configs = load_platform_data(source)
    if event_name == "pull_request":
        selected = sorted(platform_configs)
        reasons = [{"kind": "pr_full_matrix"}]
    else:
        selected, reasons = select_platforms(
            event_name,
            source / ".github/configs",
            changed,
            labels,
            dispatch,
            platform_configs=platform_configs,
        )
    _inferred, risk, matched, diff_status = infer_level(changed, contract)
    shared_checks = [
        "lint",
        "agnostic-checks",
        "codegen-checks",
        "case-gap-issues",
        "discover-platforms",
    ]
    if event_name != "pull_request" and not (
        event_name in {"push", "schedule"} and event_ref == "refs/heads/main"
    ):
        shared_checks.insert(0, "resolve-checkout")
    plan = complete_plan(
        {
            "schema_version": "flagcicd.plan/v1",
            **request,
            "profile": profile,
            "entry": "ci",
            "event_name": event_name,
            "test_level": "L2",
            "scope": contract["levels"]["L2"]["scope"],
            "risk_level": risk,
            "risk_rule_version": contract["risk_rules"]["version"],
            "diff_status": diff_status,
            "changed_files": changed,
            "matched_rules": matched,
            "platforms": selected,
            "expected_platforms": selected,
            "validated_platforms": selected,
            "expected_shared_checks": shared_checks,
            "selection_reasons": reasons,
        },
        contract,
        source,
        platform_configs,
        raw_configs,
    )
    if event_name == "pull_request":
        validate_pr_plan(plan)
    return plan


def complete_plan(plan, contract, source, platform_configs, raw_configs):
    """Validate configuration and snapshot final executable lanes once."""
    manifest_bytes = (source / ".github/integration-manifest.yml").read_bytes()
    manifest = yaml.safe_load(manifest_bytes)
    fingerprint = hashlib.sha256(manifest_bytes)
    execution = []
    for lane in plan["validated_platforms"]:
        compiled = compile_platform(
            source, lane, plan["profile"], manifest, platform_configs
        )
        platform = compiled["platform"]
        fingerprint.update(lane.encode())
        fingerprint.update(raw_configs[platform])
        if lane in plan["expected_platforms"]:
            execution.append(compiled)
    fingerprint.update(json.dumps(contract, sort_keys=True).encode())
    fingerprint.update(plan["profile"].encode())
    plan.update(
        config_hash=fingerprint.hexdigest(),
        control_sha=plan.get("control_sha", ""),
        diff_head_sha=plan.get("diff_head_sha", plan["source_sha"]),
        execution_plan=execution,
    )
    plan["plan_hash"] = plan_hash(plan)
    return plan


def report_context(plan):
    """Keep potentially large diffs in artifacts, outside process environments."""
    fields = (
        "schema_version",
        "source_repository",
        "source_sha",
        "base_sha",
        "test_level",
        "scope",
        "profile",
        "risk_level",
        "risk_rule_version",
        "config_hash",
        "control_sha",
        "plan_hash",
        "platforms",
        "expected_platforms",
        "expected_shared_checks",
        "run_id",
        "run_attempt",
        "task_id",
        "parent_run_id",
    )
    encoded = json.dumps({key: plan[key] for key in fields}, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 16384:
        raise ValueError("report context exceeds the 16 KiB dispatch limit")
    return encoded


def dispatch_matrix(plan, context):
    """Dispatch the same lane configurations a plan consumer would load."""
    return {
        "include": [
            {
                "platform": platform,
                "lane_configuration": lane_configuration(
                    consume_plan(
                        plan, context, platform, plan["profile"], plan["source_sha"]
                    )
                ),
            }
            for platform in plan["expected_platforms"]
        ]
    }


def _pull_request_base(source, head_sha):
    parents = subprocess.check_output(
        ["git", "-C", str(source), "show", "-s", "--format=%P", "HEAD"],
        text=True,
    ).split()
    if len(parents) != 2 or parents[1] != head_sha:
        raise ValueError(
            "The tested pull request commit must merge the reported head into its base"
        )
    return parents[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--ci", action="store_true", help="Plan ordinary CI routing")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.source = args.source.resolve()
    control = Path(__file__).resolve().parents[2]
    control_sha = subprocess.check_output(
        ["git", "-C", str(control), "rev-parse", "HEAD"], text=True
    ).strip()
    contract = yaml.safe_load((control / ".flagcicd/project.yaml").read_text())
    if args.ci:
        source_sha = subprocess.check_output(
            ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True
        ).strip()
        head_sha = os.environ.get("HEAD_SHA") or source_sha
        base_sha = os.environ.get("BASE_SHA", "")
        if os.environ["EVENT_NAME"] == "pull_request":
            base_sha = _pull_request_base(args.source, head_sha)
        request = {
            "source_repository": os.environ["SOURCE_REPOSITORY"],
            "source_sha": source_sha,
            "base_sha": base_sha,
            "diff_head_sha": head_sha,
            "profile": os.environ.get("TEST_PROFILE", "pr"),
            "task_id": "",
            "parent_run_id": "",
        }
    else:
        request = json.loads(args.request.read_text())
    request["control_sha"] = control_sha
    previous = Path.cwd()
    try:
        os.chdir(args.source)
        changed = (
            _changed_files(
                os.environ.get("BASE_REF", "main"),
                request["base_sha"],
                request.get("diff_head_sha", request["source_sha"]),
            )
            if not args.ci or os.environ["EVENT_NAME"] == "pull_request"
            else None
        )
    finally:
        os.chdir(previous)
    if args.ci:
        plan = build_ci_plan(
            request,
            contract,
            args.source,
            changed,
            os.environ["EVENT_NAME"],
            json.loads(os.environ.get("PR_LABELS_JSON") or "[]") or [],
            os.environ.get("DISPATCH_PLATFORMS", ""),
            event_ref=os.environ.get("GITHUB_REF", ""),
        )
    else:
        plan = build_plan(request, contract, args.source, changed)
    plan.update(
        run_id=os.environ["GITHUB_RUN_ID"],
        run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
    )
    context = report_context(plan)
    matrix = dispatch_matrix(plan, json.loads(context))
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write("context=" + context + "\n")
        output.write(
            "dispatch_matrix=" + json.dumps(matrix, separators=(",", ":")) + "\n"
        )
        output.write(f"artifact_name=flagcicd-plan-{plan['run_attempt']}\n")
        output.write(f"test_level={plan['test_level']}\n")
        output.write(f"profile={plan['profile']}\n")
        output.write("platforms=" + json.dumps(plan["expected_platforms"]) + "\n")
        if args.ci and os.environ["EVENT_NAME"] == "pull_request":
            output.write(f"base_sha={plan['base_sha']}\n")
    print(
        f"Plan: {plan['test_level']} ({plan['risk_level']}), platforms={plan['expected_platforms']}"
    )


if __name__ == "__main__":
    main()
