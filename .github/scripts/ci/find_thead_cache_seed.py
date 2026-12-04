# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select trusted compiler and profiler snapshots for hardware CI."""

import argparse
import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen


ARTIFACT = "thead-profiler-main-cache-v2"
CPU_ARTIFACT = "thead-profiler-cpu-cache-v1"
NATIVE_HOST_ARTIFACT = "thead-native-host-cpu-cache-v3"
METAX_NATIVE_HOST_ARTIFACT = "metax-native-host-cache-v1"


def trusted_main_runs(get, repository):
    runs = get("actions/workflows/ci.yml/runs?event=push&branch=main&per_page=40")
    return {
        run["id"]: run["head_sha"]
        for run in runs["workflow_runs"]
        if run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == ".github/workflows/ci.yml"
        and (run.get("repository") or {}).get("id") == repository
        and (run.get("head_repository") or {}).get("id") == repository
    }


def latest_seed(get, trusted, repository, current_run, name, *, allow_current=False):
    artifacts = get(f"actions/artifacts?name={name}&per_page=40")
    matching = []
    for artifact in artifacts["artifacts"]:
        run = artifact.get("workflow_run") or {}
        if (
            artifact.get("name") == name
            and artifact.get("expired") is False
            and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
            and run.get("id") in trusted
            and (allow_current or run["id"] != current_run)
            and run.get("head_sha") == trusted[run["id"]]
            and run.get("repository_id") == repository
            and run.get("head_repository_id") == repository
        ):
            matching.append(artifact)
    if not matching:
        return None
    latest = max(
        matching,
        key=lambda artifact: (
            artifact["workflow_run"]["id"] == current_run,
            artifact["created_at"],
            artifact["id"],
        ),
    )
    return latest["workflow_run"]["id"]


def current_pr_compiler(get, repository, run_id, cpu_artifact, merge_sha, head_sha):
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (merge_sha, head_sha)):
        return None
    name = f"{cpu_artifact}-{merge_sha}"
    result = get(f"actions/runs/{run_id}/artifacts?name={name}&per_page=20")
    for artifact in result["artifacts"]:
        run = artifact.get("workflow_run") or {}
        if (
            artifact.get("name") == name
            and artifact.get("expired") is False
            and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
            and run.get("id") == run_id
            and run.get("repository_id") == repository
            # The artifact name contains the tested merge commit. The REST
            # run record contains the contributor's head commit.
            and run.get("head_sha") == head_sha
        ):
            return name
    return None


def repo_api(path):
    repo = os.environ["GITHUB_REPOSITORY"]
    base = os.environ["GITHUB_API_URL"].rstrip("/")
    request = Request(
        f"{base}/repos/{repo}/{path}",
        headers={"Accept": "application/vnd.github+json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler-only", action="store_true")
    parser.add_argument("--native-host", action="store_true")
    parser.add_argument("--platform", choices=("thead", "metax"), default="thead")
    args = parser.parse_args()
    if args.platform == "metax" and not args.native_host:
        parser.error("MetaX only publishes a Native Host compiler snapshot")
    try:
        repository = int(os.environ["GITHUB_REPOSITORY_ID"])
        current_run = int(os.environ["GITHUB_RUN_ID"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"::warning::Could not look up a {args.platform} cache ({error}).")
        return
    cpu_artifact = NATIVE_HOST_ARTIFACT if args.native_host else CPU_ARTIFACT
    if args.platform == "metax":
        cpu_artifact = METAX_NATIVE_HOST_ARTIFACT
    names = [("compiler", cpu_artifact)]
    if (
        not (args.native_host or args.compiler_only)
        and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
    ):
        names.append(("restore", ARTIFACT))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        if args.platform == "thead" and not args.compiler_only:
            try:
                candidate = current_pr_compiler(
                    repo_api,
                    repository,
                    current_run,
                    cpu_artifact,
                    os.environ.get("PR_MERGE_SHA", ""),
                    os.environ.get("PR_HEAD_SHA", ""),
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"::warning::Could not look up the PR compiler cache ({error}).")
            else:
                if candidate is not None:
                    output.write(
                        f"compiler_run={current_run}\ncompiler_name={candidate}\n"
                    )
                    output.flush()
                    names.remove(("compiler", cpu_artifact))
        if not names:
            return
        try:
            trusted = trusted_main_runs(repo_api, repository)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(
                f"::warning::Could not look up {args.platform} caches from main ({error})."
            )
            return
        if not trusted:
            return
        for prefix, name in names:
            allow_current = (
                prefix == "compiler"
                and args.platform == "thead"
                and not args.compiler_only
                and os.environ.get("MAIN_PRODUCER") == "true"
            )
            try:
                run = latest_seed(
                    repo_api,
                    trusted,
                    repository,
                    current_run,
                    name,
                    allow_current=allow_current,
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"::warning::Could not look up {name} ({error}).")
                continue
            if run is not None:
                output.write(f"{prefix}_run={run}\n{prefix}_name={name}\n")


if __name__ == "__main__":
    main()
