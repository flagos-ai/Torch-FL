# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Find a published Ascend Native Host cache without waiting for a producer."""

import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen


CPU_CACHE = "ascend-native-host-cpu-cache-v2"
PR_CACHE_PREFIX = "ascend-native-host-pr-cpu-cache-v2-"
HARDWARE_CACHE = "ascend-native-host-hardware-cache-v2"
CI_PATH = ".github/workflows/ci.yml"


def valid_artifact(artifact, name, repository_id):
    run = artifact.get("workflow_run") or {}
    return (
        artifact["name"] == name
        and type(artifact.get("id")) is int
        and artifact["id"] > 0
        and artifact["expired"] is False
        and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
        and isinstance(run.get("id"), int)
        and run["id"] > 0
        and run.get("repository_id") == repository_id
    )


def ready_run_cache(repo_api, repository_id, run_id, name, head_sha):
    if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        return None
    artifacts = repo_api(f"actions/runs/{run_id}/artifacts?name={name}&per_page=30")[
        "artifacts"
    ]
    return max(
        (
            artifact
            for artifact in artifacts
            if valid_artifact(artifact, name, repository_id)
            and artifact["workflow_run"]["id"] == run_id
            and artifact["workflow_run"].get("head_sha") == head_sha
        ),
        key=lambda artifact: artifact["id"],
        default=None,
    )


def ready_main_cache(repo_api, repository_id, current_run, *, allow_current):
    artifacts = repo_api(f"actions/artifacts?name={CPU_CACHE}&per_page=30")["artifacts"]
    candidates = [
        artifact
        for artifact in artifacts
        if valid_artifact(artifact, CPU_CACHE, repository_id)
        and artifact["workflow_run"].get("head_repository_id") == repository_id
        and artifact["workflow_run"].get("head_branch") == "main"
        and (allow_current or artifact["workflow_run"]["id"] != current_run)
    ]
    if not candidates:
        return None

    runs = repo_api("actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50")[
        "workflow_runs"
    ]
    trusted = {
        run["id"]: run["head_sha"]
        for run in runs
        if run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == CI_PATH
        and (run.get("repository") or {}).get("id") == repository_id
        and (run.get("head_repository") or {}).get("id") == repository_id
    }
    matches = [
        artifact
        for artifact in candidates
        if artifact["workflow_run"]["id"] in trusted
        and artifact["workflow_run"].get("head_sha")
        == trusted[artifact["workflow_run"]["id"]]
    ]
    if not matches:
        return None

    return max(
        matches,
        key=lambda artifact: (
            artifact["workflow_run"]["id"] == current_run,
            artifact["created_at"],
            artifact["id"],
        ),
    )


def find_cache(
    repo_api, repository_id, run_id, *, head_sha, pr_sha, retry, allow_current
):
    if retry and (
        artifact := ready_run_cache(
            repo_api, repository_id, run_id, HARDWARE_CACHE, head_sha
        )
    ):
        return artifact, "attempt"
    if re.fullmatch(r"[0-9a-f]{40}", pr_sha):
        name = PR_CACHE_PREFIX + pr_sha
        # The artifact name binds the synthetic merge commit. The API reports
        # the PR head SHA as the run's source.
        if artifact := ready_run_cache(repo_api, repository_id, run_id, name, head_sha):
            return artifact, "pr-cpu"
    if artifact := ready_main_cache(
        repo_api, repository_id, run_id, allow_current=allow_current
    ):
        return artifact, "main-cpu"
    return None


def runner_repo_api(path):
    # The Ascend CI image includes Python and has no GitHub CLI.
    root = os.environ["GITHUB_API_URL"].rstrip("/")
    repository = os.environ["GITHUB_REPOSITORY"]
    request = Request(
        f"{root}/repos/{repository}/{path}",
        headers={"Accept": "application/vnd.github+json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def main():
    try:
        cache = find_cache(
            runner_repo_api,
            int(os.environ["GITHUB_REPOSITORY_ID"]),
            int(os.environ["GITHUB_RUN_ID"]),
            head_sha=os.environ.get("CURRENT_HEAD_SHA", ""),
            pr_sha=os.environ.get("CURRENT_PR_SOURCE_SHA", ""),
            retry=os.environ.get("CURRENT_HARDWARE_RETRY") == "true",
            allow_current=os.environ.get("CURRENT_MAIN_PRODUCER") == "true",
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up the Ascend Native Host cache ({error}).")
        return
    if cache is None:
        return
    artifact, source = cache
    run = artifact["workflow_run"]["id"]
    name = artifact["name"]
    digest = artifact["digest"].removeprefix("sha256:")
    print(f"Using Ascend Native Host cache {name} from run {run}.")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(
            f"run={run}\nname={name}\nsource={source}\n"
            f"artifact_id={artifact['id']}\ndigest={digest}\n"
        )


if __name__ == "__main__":
    main()
