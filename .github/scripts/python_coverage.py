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
# the NVIDIA wheel. Common modules and mixed-platform files remain in scope.
NVIDIA_EXCLUDED_VENDORS = (
    "apple",
    "ascend",
    "bpu",
    "cambricon",
    "enflame",
    "hygon",
    "iluvatar",
    "kunlunxin",
    "metax",
    "mthreads",
    "thead",
    "tsingmicro",
)
NVIDIA_OMIT_DIRECTORIES = tuple(
    f"torch_fl/accelerator/{vendor}/" for vendor in NVIDIA_EXCLUDED_VENDORS
)
NVIDIA_OMIT_MODULES = {
    *(
        f"torch_fl/native_host/backends/{vendor}.py"
        for vendor in NVIDIA_EXCLUDED_VENDORS
    ),
    "torch_fl/compile/flagtree_ascend_policy.py",
    "torch_fl/compile/metal.py",
    "torch_fl/quantization/_scaled_mm.py",
    "torch_fl/quantization/_scaled_mm_kernel.py",
}
NVIDIA_SCOPE_VERSION = "nvidia-v1"
NVIDIA_WHEEL_INPUTS = ("native_host", "unit_probe", "extended_unit_probe")
NVIDIA_EXTRA_INPUTS = (*NVIDIA_WHEEL_INPUTS, "codegen")
CODEGEN_COVERAGE_SCHEMA = 1
CODEGEN_IDENTITY = ("source_repository", "source_ref", "run_id")


def nvidia_scope(full_report):
    """Describe wheel files excluded from the NVIDIA line-coverage report."""
    excluded = {
        name: {
            "covered_lines": entry["summary"]["covered_lines"],
            "num_statements": entry["summary"]["num_statements"],
        }
        for name, entry in sorted(full_report["files"].items())
        if name.startswith(NVIDIA_OMIT_DIRECTORIES) or name in NVIDIA_OMIT_MODULES
    }
    return {
        "scope": "installed torch_fl Python files applicable to NVIDIA",
        "scope_version": NVIDIA_SCOPE_VERSION,
        "excluded_files": excluded,
        "excluded_statements": sum(
            data["num_statements"] for data in excluded.values()
        ),
        "scope_conflicts": [
            name for name, data in excluded.items() if data["covered_lines"]
        ],
    }


def summarize_nvidia(report, metadata, source_ref):
    """Recalculate the NVIDIA scope from a complete full-wheel artifact."""
    if (
        metadata.get("platform") not in {"nvidia", "cuda"}
        or metadata.get("source_ref") != source_ref
        or metadata.get("complete") is not True
        or report["meta"]["branch_coverage"]
    ):
        raise ValueError("Expected complete NVIDIA line coverage for the source ref")
    if set(metadata.get("excluded_files", ())).difference(report["files"]):
        raise ValueError("Expected full-wheel coverage, see coverage-full-wheel.json")

    scope = nvidia_scope(report)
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
        os.environ.get("REPORT_PLATFORM") == "nvidia"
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
):
    """Report the installed wheel and verified extra NVIDIA executions."""
    from coverage.exceptions import CoverageException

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
    inputs = {}
    required_inputs = ()
    if platform == "nvidia":
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        variants = NVIDIA_EXTRA_INPUTS
        if manifest.get("default_native_host"):
            variants = tuple(name for name in variants if name != "native_host")
        if codegen_artifact is not None:
            # The reusable workflow always runs wheel probes. An execution
            # plan also implies a Codegen producer, even if its upload failed.
            required_inputs = variants
            if not codegen_artifact and not run["context"]:
                required_inputs = tuple(name for name in variants if name != "codegen")
        for variant in variants:
            label = variant.replace("_", "-")
            evidence = directory / label
            if not evidence.is_dir():
                continue
            inputs[variant] = None
            try:
                if variant == "codegen":
                    inputs[variant] = read_codegen_coverage(
                        evidence, run, codegen_artifact
                    )
                else:
                    report, metadata, package = merge_wheel(
                        evidence,
                        evidence / f"coverage-{label}.json",
                        run,
                        variant=variant,
                    )
                    inputs[variant] = (
                        report,
                        metadata,
                        source_hashes(report["files"], package),
                    )
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                CoverageException,
            ) as error:
                print(
                    f"::warning::Cannot report {label} Python coverage: {error}",
                    file=sys.stderr,
                )
    ordinary = merge_wheel(directory, output, run)
    if inputs or required_inputs:
        shutil.copyfile(output, directory / "coverage-ordinary-wheel.json")
        nvidia_experiment(directory, output, ordinary, run, inputs, required_inputs)


def source_hashes(files, package):
    return {
        name: hashlib.sha256((package.parent / name).read_bytes()).hexdigest()
        for name in files
    }


def pack_codegen(report_path, output, source_repository, source_ref):
    """Save a portable report and the actual checked-out source identities."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    package = ROOT / "torch_fl"
    if report["meta"]["branch_coverage"] or not report["totals"]["covered_lines"]:
        raise ValueError("Codegen coverage requires measured Python lines")
    for name in report["files"]:
        path = Path(name)
        if (
            not name.startswith("torch_fl/")
            or path.as_posix() != name
            or not (ROOT / path).resolve().is_relative_to(package)
        ):
            raise ValueError(f"Unexpected Codegen coverage source: {name}")
    payload = {
        "schema_version": CODEGEN_COVERAGE_SCHEMA,
        "source_repository": source_repository,
        "source_ref": source_ref,
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "report": report,
        "source_sha256": source_hashes(report["files"], package),
    }
    output.write_text(json.dumps(payload), encoding="utf-8")


def read_codegen_coverage(directory, run, artifact=None):
    """Check the run identity and the attempt named by the Codegen job."""
    producer_attempt = run["run_attempt"]
    if artifact is not None:
        match = re.fullmatch(r"codegen-coverage-([1-9][0-9]*)", artifact)
        if not match or int(match[1]) > producer_attempt:
            raise ValueError("Invalid Codegen coverage artifact name for this run")
        producer_attempt = int(match[1])
    payload = json.loads(
        (directory / "codegen-coverage.json").read_text(encoding="utf-8")
    )
    if (
        payload["schema_version"] != CODEGEN_COVERAGE_SCHEMA
        or not run["run_id"]
        or any(payload[key] != run[key] for key in CODEGEN_IDENTITY)
        or payload["run_attempt"] != producer_attempt
    ):
        raise ValueError("Codegen coverage does not match this source and run attempt")
    report = payload["report"]
    hashes = payload["source_sha256"]
    files = report["files"]
    if (
        report["meta"]["branch_coverage"] is not False
        or not isinstance(files, dict)
        or not isinstance(hashes, dict)
        or files.keys() != hashes.keys()
        or any(
            type(file["summary"]["num_statements"]) is not int
            or not isinstance(file["executed_lines"], list)
            or not isinstance(file["excluded_lines"], list)
            or any(type(line) is not int for line in file["executed_lines"])
            for file in files.values()
        )
    ):
        raise ValueError("Codegen coverage requires line data and source hashes")
    return report, {"complete": True, "sessions": []}, hashes


def coverage_delta(base_files, extra_files, base_hashes, extra_hashes, remaining):
    """Find executed lines that are still missing in the ordinary wheel."""
    omitted, new_lines = {}, {}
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
        # Traced lines can include non-statements. Missing lines are drawn from
        # coverage.py's executable statement set.
        added = remaining[name].intersection(extra["executed_lines"])
        if added:
            new_lines[name] = sorted(added)
            remaining[name].difference_update(added)
    return {
        "available": True,
        "added_lines": sum(map(len, new_lines.values())),
        "new_lines_by_file": new_lines,
        "omitted_files": omitted,
    }


def nvidia_experiment(directory, output, ordinary, run, inputs, required_inputs):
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
    for variant in NVIDIA_EXTRA_INPUTS:
        if inputs.get(variant) is None:
            result[variant] = {"available": False, "reason": "report_unavailable"}
            continue
        extra, extra_metadata, extra_hashes = inputs[variant]
        if (
            not metadata["complete"]
            or not extra_metadata["complete"]
            or any(
                session.get("exitcode") != 0 for session in extra_metadata["sessions"]
            )
        ):
            result[variant] = {"available": False, "reason": "incomplete_evidence"}
            continue
        extra_files = extra["files"]
        result["source_sha256"][variant] = extra_hashes
        result[variant] = {
            "relative_to": previous,
            **coverage_delta(files, extra_files, hashes, extra_hashes, remaining),
            "covered_lines": report["totals"]["num_statements"]
            - sum(map(len, remaining.values())),
        }
        previous = variant
        coverage_inputs.append(variant)
    if len(coverage_inputs) > 1:
        write_nvidia_coverage(directory, output, package, report, metadata, remaining)
    metadata["coverage_inputs"] = coverage_inputs
    missing_inputs = [
        variant for variant in required_inputs if variant not in coverage_inputs
    ]
    if missing_inputs:
        metadata["complete"] = False
        metadata["missing_coverage_inputs"] = missing_inputs
        print(
            f"::warning::NVIDIA coverage is partial; missing inputs: {', '.join(missing_inputs)}"
        )
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "nvidia-experiment.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


def write_nvidia_coverage(directory, output, package, ordinary, metadata, remaining):
    """Export canonical line data through coverage.py, including region summaries."""
    import coverage

    added = {
        str(package.parent / name): set(file["missing_lines"]) - remaining[name]
        for name, file in ordinary["files"].items()
        if len(file["missing_lines"]) != len(remaining[name])
    }
    if not added:
        return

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
            raise ValueError("Combined NVIDIA report does not match verified line data")
        report_path.replace(output)
    print(
        f"Published NVIDIA coverage with {sum(map(len, added.values()))} additional "
        f"lines: {published['totals']['percent_covered']:.2f}%"
    )


def merge_wheel(directory, output, run, *, variant=""):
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
            session.update(json.loads(marker.read_text(encoding="utf-8")))
            if not data_file.is_file():
                raise ValueError("Coverage process did not save its data")
            data = coverage.CoverageData(basename=str(data_file))
            data.read()
            if data.has_arcs():
                raise ValueError("Expected line coverage, found branch coverage")
            data_files.append(str(data_file))
            session.update(
                json.loads(marker.with_suffix(".complete").read_text(encoding="utf-8"))
            )
        except (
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
    is_nvidia = run["platform"] in {"nvidia", "cuda"}
    prefix = variant.replace("_", "-") + "-" if variant else ""
    full_output = (
        directory / f"coverage-{prefix}full-wheel.json" if is_nvidia else output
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
        if is_nvidia:
            scope = nvidia_scope(json.loads(full_output.read_text(encoding="utf-8")))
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
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    if scope.get("scope_conflicts"):
        paths = ", ".join(scope["scope_conflicts"])
        raise ValueError(f"NVIDIA coverage executed excluded files: {paths}")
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
    pack = subcommands.add_parser("pack-codegen")
    pack.add_argument("--report", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--source-repository", required=True)
    pack.add_argument("--source-ref", required=True)
    summarize = subcommands.add_parser("summarize-nvidia")
    summarize.add_argument("--report", type=Path, required=True)
    summarize.add_argument("--metadata", type=Path, required=True)
    summarize.add_argument("--source-ref", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.report_dir, args.env_file)
    elif args.command == "pack-codegen":
        pack_codegen(args.report, args.output, args.source_repository, args.source_ref)
    elif args.command == "summarize-nvidia":
        try:
            summary = summarize_nvidia(
                json.loads(args.report.read_text(encoding="utf-8")),
                json.loads(args.metadata.read_text(encoding="utf-8")),
                args.source_ref,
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
        )


if __name__ == "__main__":
    main()
