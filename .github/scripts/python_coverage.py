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

"""Prepare and merge line coverage of the installed torch_fl wheel."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# These adapters belong to other devices, even when setuptools ships them in
# the scoped wheels. Common modules and mixed-platform files remain in scope.
OTHER_VENDORS = (
    "apple",
    "bpu",
    "cambricon",
    "drobotics",
    "enflame",
    "hygon",
    "iluvatar",
    "kunlunxin",
    "metax",
    "mthreads",
    "thead",
    "tsingmicro",
)
ACCELERATOR_SCOPE_LABELS = {
    "apple": "Apple MPS",
    "enflame": "Enflame GCU",
    "iluvatar": "Iluvatar",
    "kunlunxin": "Kunlunxin XPU",
    "metax": "MetaX",
    "mthreads": "Moore Threads MUSA",
}

# Modules that belong to one accelerator. Every lane keeps its own modules and
# excludes the others, so the denominator matches what that wheel can execute.
# Shared shims (nvidia/_cuda_compat.py, compile/flagtree_ascend_tle.py) are not
# listed and therefore stay in scope for every lane.
NVIDIA_ONLY_MODULES = (
    "torch_fl/accelerator/nvidia/_cudnn.py",
    "torch_fl/accelerator/nvidia/fa3.py",
    "torch_fl/native_host/backends/nvidia.py",
)
HYGON_ONLY_MODULES = ("torch_fl/compat/flaggems/hygon_rng.py",)
ASCEND_POLICY_MODULES = ("torch_fl/compile/flagtree_ascend_policy.py",)
APPLE_ONLY_MODULES = ("torch_fl/compile/metal.py",)
# csrc/CMakeLists.txt builds the software FP8 fallback for MetaX and Hygon.
SOFTWARE_FP8_VENDORS = ("hygon", "metax")
SOFTWARE_FP8_MODULES = (
    "torch_fl/quantization/_scaled_mm.py",
    "torch_fl/quantization/_scaled_mm_kernel.py",
)


def accelerator_scope(vendor, label):
    """Build one lane's scope from the vendor-ownership rules above."""
    foreign_vendors = tuple(
        name for name in (*OTHER_VENDORS, "ascend") if name != vendor
    )
    modules = []
    if vendor != "nvidia":
        modules.extend(NVIDIA_ONLY_MODULES)
    if vendor != "hygon":
        modules.extend(HYGON_ONLY_MODULES)
    # Hygon's per-file unit suite also exercises the Ascend compiler policy.
    if vendor not in ("ascend", "hygon"):
        modules.extend(ASCEND_POLICY_MODULES)
    if vendor != "apple":
        modules.extend(APPLE_ONLY_MODULES)
    if vendor not in SOFTWARE_FP8_VENDORS:
        modules.extend(SOFTWARE_FP8_MODULES)
    return label, foreign_vendors, tuple(modules)


COVERAGE_SCOPES = {
    "nvidia": accelerator_scope("nvidia", "NVIDIA"),
    "ascend": accelerator_scope("ascend", "Ascend"),
    "hygon": accelerator_scope("hygon", "Hygon"),
    "thead": accelerator_scope("thead", "T-Head PPU"),
    **{
        vendor: accelerator_scope(vendor, label)
        for vendor, label in ACCELERATOR_SCOPE_LABELS.items()
    },
}
# These lanes changed their denominator after the first scoped reports.
SCOPE_VERSIONS = {"ascend": 2, "nvidia": 2, "thead": 2}
CUDA_PLATFORM_ALIASES = {"cuda": "nvidia"}


def canonical_platform(platform):
    """Resolve the legacy CUDA spelling of the NVIDIA lane."""
    return CUDA_PLATFORM_ALIASES.get(platform, platform)


# Hygon's existing per-file unit suite explicitly exercises these modules.
# Keep the whole files in scope, including statements the tests do not reach.
SCOPE_RETAINED_MODULES = {
    "hygon": {
        "torch_fl/accelerator/ascend/_ascend_compat.py",
        "torch_fl/accelerator/enflame/_gcu_compat.py",
        "torch_fl/accelerator/mthreads/musa_stream.py",
        "torch_fl/accelerator/tsingmicro/_tsingmicro_compat.py",
    },
}
SOURCE_COVERAGE_SCHEMA = 1
SOURCE_COVERAGE_IDENTITY = ("source_repository", "source_ref", "run_id")
SOURCE_COVERAGE_INPUTS = {"codegen": "Codegen", "agnostic": "Platform-agnostic"}
WHEEL_PROBE_OUTCOME_ENV = {
    "unit_probe": "WHEEL_UNIT_PROBE_OUTCOME",
    "extended_unit_probe": "EXTENDED_WHEEL_UNIT_PROBE_OUTCOME",
}


def coverage_scope(full_report, platform):
    """Describe wheel files excluded from the platform line-coverage report."""
    label, other_vendors, modules = COVERAGE_SCOPES[platform]
    omit_directories = tuple(
        f"torch_fl/accelerator/{vendor}/" for vendor in other_vendors
    )
    omit_modules = {
        *modules,
        *(f"torch_fl/native_host/backends/{vendor}.py" for vendor in other_vendors),
    }
    retained_modules = SCOPE_RETAINED_MODULES.get(platform, ())
    excluded = {
        name: {
            "covered_lines": entry["summary"]["covered_lines"],
            "num_statements": entry["summary"]["num_statements"],
        }
        for name, entry in sorted(full_report["files"].items())
        if name not in retained_modules
        and (name.startswith(omit_directories) or name in omit_modules)
    }
    return {
        "scope": f"installed torch_fl Python files applicable to {label}",
        "scope_version": f"{platform}-v{SCOPE_VERSIONS.get(platform, 1)}",
        "excluded_files": excluded,
        "excluded_statements": sum(
            data["num_statements"] for data in excluded.values()
        ),
        "scope_conflicts": [
            name for name, data in excluded.items() if data["covered_lines"]
        ],
    }


def summarize_scope(report, metadata, source_ref, platform):
    """Recalculate the platform scope from a complete full-wheel artifact."""
    actual = canonical_platform(metadata.get("platform"))
    if (
        actual != platform
        or metadata.get("source_ref") != source_ref
        or metadata.get("complete") is not True
        or report["meta"]["branch_coverage"]
    ):
        label = COVERAGE_SCOPES[platform][0]
        raise ValueError(f"Expected complete {label} line coverage for the source ref")
    if set(metadata.get("excluded_files", ())).difference(report["files"]):
        raise ValueError("Expected full-wheel coverage, see coverage-full-wheel.json")

    scope = coverage_scope(report, platform)
    totals = report["totals"]
    statements = totals["num_statements"] - scope["excluded_statements"]
    available = statements > 0 and not scope["scope_conflicts"]
    return {
        "platform": metadata["platform"],
        "source_ref": source_ref,
        "profile": metadata.get("context", {}).get("profile"),
        "run_attempt": metadata["run_attempt"],
        "full_wheel": totals,
        "applicable": {
            "available": available,
            "covered_lines": totals["covered_lines"] if available else None,
            "num_statements": statements,
            "percent_covered": 100 * totals["covered_lines"] / statements
            if available
            else None,
        },
        **scope,
    }


def prepare(directory, env_file):
    """Resolve wheel files through metadata without importing the accelerator."""
    package = Path(
        importlib.metadata.distribution("torch_fl").locate_file("torch_fl")
    ).resolve()
    if not package.is_dir() or package == ROOT / "torch_fl":
        raise ValueError(f"Expected an installed torch_fl wheel, found {package}")
    manifest = {"package_root": str(package)}
    if (
        canonical_platform(os.environ.get("REPORT_PLATFORM")) in COVERAGE_SCOPES
        and os.environ.get("FLAGCICD_NATIVE_HOST_DEFAULT") == "1"
    ):
        from record_native_host_wheel import verify_install

        evidence = Path(os.environ["RUNNER_TEMP"]) / "torch-fl-native-host-evidence"
        verify_install(evidence)
        manifest["default_native_host"] = True
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with open(env_file, "a", encoding="utf-8") as handle:
        handle.write(f"FLAGCICD_COVERAGE_DIR={directory}\n")
    print(f"Python line coverage source: {package}")


def merge(
    directory,
    output,
    platform,
    outcome,
    source_repository,
    source_ref,
    *,
    codegen_artifact=None,
    agnostic_artifact=None,
    wheel_probe_outcomes=None,
    allow_unscoped=False,
):
    """Report the installed wheel and verified additional executions."""
    platform = canonical_platform(platform)
    directory = Path(directory).resolve()
    output = Path(output).resolve()
    run = {
        "platform": platform,
        "outcome": outcome,
        "source_repository": source_repository,
        "source_ref": source_ref,
        "context": json.loads(os.environ.get("CI_PLAN_CONTEXT") or "{}"),
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "run_attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
    }
    # Invalidate any report from an earlier merge of this directory.
    (directory / "metadata.json").write_text(
        json.dumps({**run, "complete": False}), encoding="utf-8"
    )
    if platform not in COVERAGE_SCOPES:
        if not allow_unscoped:
            raise ValueError(
                f"No Python coverage scope for {platform!r}; "
                "use --full-wheel for a diagnostic report"
            )
        merge_wheel(directory, output, run)
        return

    probes = {
        name: status
        for name, status in (wheel_probe_outcomes or {}).items()
        if name in WHEEL_PROBE_OUTCOME_ENV and status not in ("", "skipped")
    }
    if probes:
        run["wheel_probe_outcomes"] = probes
    ordinary = merge_wheel(directory, output, run, publish_complete=False)
    shutil.copyfile(output, directory / "coverage-ordinary-wheel.json")
    # Apple ships its runtime in the ordinary wheel. On Linux the verified
    # Native Host installation can be either the primary or a separate wheel.
    variants = []
    if platform != "apple" and not ordinary[1].get("wheel_variant"):
        variants.append("native_host")
    artifacts = {"codegen": codegen_artifact, "agnostic": agnostic_artifact}
    variants.extend(probes)
    variants.extend(artifacts)
    merge_coverage_inputs(directory, output, ordinary, run, variants, artifacts)


def source_hashes(files, package):
    return {
        name: hashlib.sha256((package.parent / name).read_bytes()).hexdigest()
        for name in files
    }


def pack_source_coverage(report_path, output, source_repository, source_ref):
    """Save a portable report and the actual checked-out source identities."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    package = ROOT / "torch_fl"
    if report["meta"]["branch_coverage"] or not report["totals"]["covered_lines"]:
        raise ValueError("Source coverage requires measured Python lines")
    for name in report["files"]:
        path = Path(name)
        if (
            not name.startswith("torch_fl/")
            or path.as_posix() != name
            or not (ROOT / path).resolve().is_relative_to(package)
        ):
            raise ValueError(f"Unexpected coverage source: {name}")
    payload = {
        "schema_version": SOURCE_COVERAGE_SCHEMA,
        "source_repository": source_repository,
        "source_ref": source_ref,
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "report": report,
        "source_sha256": source_hashes(report["files"], package),
    }
    output.write_text(json.dumps(payload), encoding="utf-8")


def valid_source_lines(file):
    """Validate coverage.py line data before treating it as execution evidence."""
    summary = file["summary"]
    total, covered = summary["num_statements"], summary["covered_lines"]
    if type(total) is not int or type(covered) is not int or not 0 <= covered <= total:
        return False
    for key in ("executed_lines", "missing_lines", "excluded_lines"):
        lines = file[key]
        # CPython can emit a line-zero trace for an empty __init__.py.
        minimum = 0 if key == "executed_lines" else 1
        if not isinstance(lines, list) or any(
            type(n) is not int or n < minimum for n in lines
        ):
            return False
    executed = set(file["executed_lines"]) - {0}
    missing = set(file["missing_lines"])
    return (
        len(missing) == total - covered
        and len(executed) >= covered
        and executed.isdisjoint(missing)
    )


def read_source_coverage(directory, run, variant, artifact=None):
    """Check the run identity and the attempt named by the producing job."""
    producer_attempt = run["run_attempt"]
    if artifact is not None:
        match = re.fullmatch(rf"{variant}-coverage-([1-9][0-9]*)", artifact)
        if not match or int(match[1]) > producer_attempt:
            raise ValueError(f"{variant}: invalid coverage artifact name for this run")
        producer_attempt = int(match[1])
    payload = json.loads(
        (directory / f"{variant}-coverage.json").read_text(encoding="utf-8")
    )
    label = SOURCE_COVERAGE_INPUTS[variant]
    if (
        payload["schema_version"] != SOURCE_COVERAGE_SCHEMA
        or not run["run_id"]
        or any(payload[key] != run[key] for key in SOURCE_COVERAGE_IDENTITY)
        or payload["run_attempt"] != producer_attempt
    ):
        raise ValueError(f"{label} coverage does not match this source and run attempt")
    report = payload["report"]
    hashes = payload["source_sha256"]
    files = report["files"]
    if (
        report["meta"]["branch_coverage"] is not False
        or not isinstance(files, dict)
        or not files
        or not isinstance(hashes, dict)
        or files.keys() != hashes.keys()
        or any(
            not isinstance(hashes[name], str)
            or not re.fullmatch(r"[a-f0-9]{64}", hashes[name])
            or not valid_source_lines(file)
            for name, file in files.items()
        )
    ):
        raise ValueError(f"{label} coverage requires line data and source hashes")
    return report, {"complete": True, "sessions": []}, hashes


def coverage_delta(
    base_files, extra_files, base_hashes, extra_hashes, remaining, *, package
):
    """Find executed lines that are still missing in the ordinary wheel."""
    omitted, new_lines = {}, {}
    matched = False
    for name, extra in extra_files.items():
        if name not in base_files:
            omitted[name] = "outside_ordinary_wheel"
            continue
        if base_hashes[name] != extra_hashes[name]:
            omitted[name] = "different_source"
            continue
        base = base_files[name]
        if (
            base["summary"]["num_statements"] != extra["summary"]["num_statements"]
            or base["excluded_lines"] != extra["excluded_lines"]
        ):
            omitted[name] = "different_statements"
            continue
        # Coverage.py can trace non-statements (including line zero). Only
        # the installed wheel can resolve an ambiguous statement inventory.
        statements = set(base["missing_lines"]).union(base["executed_lines"]) - {0}
        if len(statements) != base["summary"]["num_statements"]:
            import coverage

            analyzer = coverage.Coverage(config_file=False)
            statements = set(analyzer.analysis2(str(package.parent / name))[1])
        hits = statements.intersection(extra["executed_lines"])
        if len(hits) != extra["summary"]["covered_lines"] or statements - hits != set(
            extra["missing_lines"]
        ):
            return {"available": False, "reason": "invalid_report", "file": name}
        if not hits:
            continue
        # Repeated execution is valid evidence even when it adds no new lines.
        matched = True
        added = remaining[name].intersection(hits)
        if added:
            new_lines[name] = sorted(added)
    if not matched:
        return {
            "available": False,
            "reason": "no_matching_execution",
            "omitted_files": omitted,
        }
    # Commit the delta only after every matching file passed validation.
    for name, lines in new_lines.items():
        remaining[name].difference_update(lines)
    return {
        "available": True,
        "added_lines": sum(map(len, new_lines.values())),
        "new_lines_by_file": new_lines,
        "omitted_files": omitted,
    }


def read_input(evidence, run, variant, artifact):
    if variant in SOURCE_COVERAGE_INPUTS:
        return read_source_coverage(evidence, run, variant, artifact)
    outcome = run.get("wheel_probe_outcomes", {}).get(variant, run["outcome"])
    report, metadata, package = merge_wheel(
        evidence,
        evidence / f"coverage-{evidence.name}.json",
        {**run, "outcome": outcome},
        variant=variant,
    )
    return report, metadata, source_hashes(report["files"], package)


def merge_coverage_inputs(directory, output, ordinary, run, variants, artifacts):
    from coverage.exceptions import CoverageException

    report, metadata, package = ordinary
    files = report["files"]
    remaining = {name: set(data["missing_lines"]) for name, data in files.items()}
    hashes = source_hashes(files, package)
    result = {
        **run,
        "scope_version": metadata["scope_version"],
        "ordinary": {
            "complete": metadata["complete"],
            "covered_lines": report["totals"]["covered_lines"],
            "num_statements": report["totals"]["num_statements"],
        },
        "source_sha256": {"ordinary": hashes},
    }
    previous = "ordinary"
    coverage_inputs = [previous]
    platform = run["platform"]
    missing_inputs = []
    for variant in variants:
        evidence = directory / variant.replace("_", "-")
        artifact = artifacts.get(variant)
        if not evidence.is_dir():
            reason = "report_unavailable"
            if artifact:
                reason = "artifact_not_downloaded"
            elif artifact == "":
                reason = "artifact_not_produced"
            result[variant] = {"available": False, "reason": reason}
            if (
                run["context"]
                or artifact
                or variant in run.get("wheel_probe_outcomes", {})
            ):
                missing_inputs.append(variant)
            continue
        try:
            extra, extra_metadata, extra_hashes = read_input(
                evidence, run, variant, artifact
            )
        except (OSError, ValueError, KeyError, TypeError, CoverageException) as error:
            print(
                f"::warning::Cannot report {evidence.name} Python coverage: {error}",
                file=sys.stderr,
            )
            result[variant] = {"available": False, "reason": "invalid_report"}
            missing_inputs.append(variant)
            continue
        if not metadata["complete"]:
            reason = (
                "integration_failed"
                if run["outcome"] != "success"
                else "incomplete_primary"
            )
            result[variant] = {"available": False, "reason": reason}
            continue
        if extra_metadata["complete"]:
            result["source_sha256"][variant] = extra_hashes
            result[variant] = coverage_delta(
                files, extra["files"], hashes, extra_hashes, remaining, package=package
            )
        else:
            result[variant] = {"available": False, "reason": "incomplete_evidence"}
        if not result[variant]["available"]:
            missing_inputs.append(variant)
            continue
        result[variant]["relative_to"] = previous
        result[variant]["covered_lines"] = report["totals"]["num_statements"] - sum(
            map(len, remaining.values())
        )
        previous = variant
        coverage_inputs.append(variant)
    if len(coverage_inputs) > 1:
        write_merged_coverage(directory, output, package, report, metadata, remaining)
    metadata["coverage_inputs"] = coverage_inputs
    if missing_inputs:
        metadata["complete"] = False
        metadata["missing_coverage_inputs"] = missing_inputs
        detail = ", ".join(
            f"{name} ({result[name]['reason']})" for name in missing_inputs
        )
        print(
            f"::warning::{COVERAGE_SCOPES[platform][0]} coverage is partial; "
            f"unusable inputs: {detail}"
        )
    (directory / f"{platform}-experiment.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def write_merged_coverage(directory, output, package, ordinary, metadata, remaining):
    """Export canonical line data through coverage.py, including region summaries."""
    import coverage

    added = {
        str(package.parent / name): set(file["missing_lines"]) - remaining[name]
        for name, file in ordinary["files"].items()
        if len(file["missing_lines"]) != len(remaining[name])
    }
    if not added:
        return

    label = COVERAGE_SCOPES[metadata["platform"]][0]
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        report_path = Path(temp) / output.name
        data_path = Path(temp) / ".coverage"
        shutil.copyfile(directory / "combined.data", data_path)
        try:
            os.chdir(package.parent)
            combined = coverage.Coverage(
                data_file=str(data_path),
                config_file=False,
                source=[str(package)],
                branch=False,
            )
            combined.load()
            combined.get_data().add_lines(added)
            combined.json_report(
                outfile=str(report_path), omit=list(metadata["excluded_files"])
            )
        finally:
            os.chdir(previous)
        published = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            published["totals"]["num_statements"]
            != ordinary["totals"]["num_statements"]
            or published["files"].keys() != remaining.keys()
            or any(
                set(file["missing_lines"]) != remaining[name]
                for name, file in published["files"].items()
            )
        ):
            raise ValueError(
                f"Combined {label} report does not match verified line data"
            )
        report_path.replace(output)
    print(
        f"Published {label} coverage with {sum(map(len, added.values()))} additional "
        f"lines: {published['totals']['percent_covered']:.2f}%"
    )


def merge_wheel(directory, output, run, *, variant="", publish_complete=True):
    """Combine executed lines from a single installed wheel."""
    import coverage

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    package = Path(manifest["package_root"]).resolve()
    if not package.is_dir():
        raise ValueError(f"Installed package disappeared: {package}")
    data_files, sessions, incomplete = [], [], []
    for marker in sorted(directory.glob("coverage-*.pending")):
        data_file = marker.with_suffix(".data")
        session = {"data_file": data_file.name}
        try:
            group = json.loads(marker.read_text(encoding="utf-8"))["group"]
            if not isinstance(group, str):
                raise ValueError("Invalid coverage session group")
            session["group"] = group
            if not data_file.is_file():
                raise ValueError("Coverage process did not save its data")
            data = coverage.CoverageData(basename=str(data_file))
            data.read()
            if data.has_arcs():
                raise ValueError("Expected line coverage, found branch coverage")
            data_files.append(str(data_file))
            completion = json.loads(
                marker.with_suffix(".complete").read_text(encoding="utf-8")
            )
            if type(completion["exitcode"]) is not int:
                raise ValueError("Invalid coverage session exit status")
            session["exitcode"] = completion["exitcode"]
        except (
            KeyError,
            OSError,
            ValueError,
            TypeError,
            coverage.exceptions.CoverageException,
        ) as error:
            session["error"] = str(error)
            incomplete.append(data_file.name)
        sessions.append(session)
    if not data_files:
        raise ValueError("No pytest coverage data was saved; no report to upload")

    # Report from site-packages for portable torch_fl/... paths. Starting with
    # the whole wheel also finds in-scope modules no test imported.
    platform = canonical_platform(run["platform"])
    has_scope = platform in COVERAGE_SCOPES
    prefix = variant.replace("_", "-") + "-" if variant else ""
    full_output = (
        directory / f"coverage-{prefix}full-wheel.json" if has_scope else output
    )
    scope = {}
    previous = Path.cwd()
    try:
        os.chdir(package.parent)
        combined = coverage.Coverage(
            data_file=str(directory / "combined.data"),
            config_file=False,
            source=[str(package)],
            branch=False,
        )
        combined.erase()
        combined.combine(data_paths=data_files, strict=True, keep=True)
        combined.save()
        data = combined.get_data()
        if not any(data.lines(filename) for filename in data.measured_files()):
            raise ValueError("No installed torch_fl Python files were measured")
        combined.json_report(outfile=str(full_output))
        if has_scope:
            # A retained module that left the wheel cannot be scoped at all.
            for module in SCOPE_RETAINED_MODULES.get(platform, ()):
                if not (package.parent / module).is_file():
                    raise ValueError(
                        f"{platform} scope retains a missing module: {module}"
                    )
            scope = coverage_scope(
                json.loads(full_output.read_text(encoding="utf-8")), platform
            )
            combined.json_report(
                outfile=str(output), omit=list(scope["excluded_files"])
            )
    finally:
        os.chdir(previous)
    report = json.loads(output.read_text(encoding="utf-8"))
    metadata = {
        **run,
        "scope": "installed torch_fl Python files; line coverage",
        "complete": run["outcome"] == "success"
        and not incomplete
        and (not variant or all(session.get("exitcode") == 0 for session in sessions))
        and not scope.get("scope_conflicts"),
        "sessions": sessions,
        "incomplete_sessions": incomplete,
        **scope,
    }
    if variant == "native_host" or manifest.get("default_native_host"):
        warning_file = directory / "collection-warnings.txt"
        warnings = (
            warning_file.read_text(encoding="utf-8").splitlines()
            if warning_file.is_file()
            else []
        )
        metadata["wheel_variant"] = "native-host"
        if variant == "native_host":
            metadata["wheel_sha256"] = manifest["wheel_sha256"]
        metadata["collection_warnings"] = warnings
        metadata["complete"] = metadata["complete"] and not warnings
    metadata_file = directory / f"{prefix}metadata.json"
    # Keep ordinary-wheel diagnostics available while the final report is pending.
    published = metadata if publish_complete else {**metadata, "complete": False}
    metadata_file.write_text(json.dumps(published), encoding="utf-8")
    if scope.get("scope_conflicts"):
        paths = ", ".join(scope["scope_conflicts"])
        label = COVERAGE_SCOPES[platform][0]
        raise ValueError(f"{label} coverage executed excluded files: {paths}")
    print(
        f"Merged {len(data_files)} coverage sessions into {output}: "
        f"{report['totals']['percent_covered']:.2f}% Python line coverage"
    )
    if not metadata["complete"]:
        print(f"::warning::Python coverage is partial; see {metadata_file.name}.")
    return report, metadata, package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    setup = subcommands.add_parser("prepare")
    setup.add_argument("--report-dir", required=True)
    setup.add_argument("--env-file", required=True)
    combine = subcommands.add_parser("merge")
    combine.add_argument("--report-dir", required=True)
    combine.add_argument("--output", required=True)
    combine.add_argument("--platform", required=True)
    combine.add_argument("--outcome", choices=["success", "failure"], required=True)
    combine.add_argument("--source-repository", required=True)
    combine.add_argument("--source-ref", required=True)
    combine.add_argument(
        "--full-wheel",
        action="store_true",
        help="Allow a full-wheel diagnostic for a platform without a coverage scope",
    )
    pack = subcommands.add_parser("pack-source-coverage", aliases=["pack-codegen"])
    pack.add_argument("--report", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--source-repository", required=True)
    pack.add_argument("--source-ref", required=True)
    for platform in COVERAGE_SCOPES:
        summarize = subcommands.add_parser(f"summarize-{platform}")
        summarize.add_argument("--report", type=Path, required=True)
        summarize.add_argument("--metadata", type=Path, required=True)
        summarize.add_argument("--source-ref", required=True)
        summarize.set_defaults(scope_platform=platform)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.report_dir, args.env_file)
    elif args.command in {"pack-source-coverage", "pack-codegen"}:
        pack_source_coverage(
            args.report, args.output, args.source_repository, args.source_ref
        )
    elif hasattr(args, "scope_platform"):
        try:
            summary = summarize_scope(
                json.loads(args.report.read_text(encoding="utf-8")),
                json.loads(args.metadata.read_text(encoding="utf-8")),
                args.source_ref,
                args.scope_platform,
            )
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(str(error)) from error
        print(json.dumps(summary, indent=2))
    else:
        merge(
            args.report_dir,
            args.output,
            args.platform,
            args.outcome,
            args.source_repository,
            args.source_ref,
            codegen_artifact=os.environ.get("CODEGEN_COVERAGE_ARTIFACT"),
            agnostic_artifact=os.environ.get("AGNOSTIC_COVERAGE_ARTIFACT"),
            wheel_probe_outcomes={
                probe: os.environ[env_name]
                for probe, env_name in WHEEL_PROBE_OUTCOME_ENV.items()
                if env_name in os.environ
            },
            allow_unscoped=args.full_wheel,
        )


if __name__ == "__main__":
    main()
