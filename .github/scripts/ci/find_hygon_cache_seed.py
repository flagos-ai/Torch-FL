# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select a published Hygon compiler cache from a push to main."""

import os
from pathlib import Path
import sys

from github_api import GitHub, GitHubError


ARTIFACT_NAME = "hygon-native-host-main-cache-v2"


def find_seed(github, repository_id, current_run):
    artifacts = github.repo_api(f"actions/artifacts?name={ARTIFACT_NAME}&per_page=30")[
        "artifacts"
    ]
    candidates = []
    for artifact in artifacts:
        run = artifact.get("workflow_run") or {}
        if (
            artifact["name"] == ARTIFACT_NAME
            and artifact["expired"] is False
            and isinstance(run.get("id"), int)
            and run["id"] > 0
            and run["id"] != current_run
            and run.get("head_branch") == "main"
            and run.get("repository_id") == repository_id
            and run.get("head_repository_id") == repository_id
        ):
            candidates.append(artifact)
    if not candidates:
        return None

    runs = github.repo_api(
        "actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50"
    )["workflow_runs"]
    main_shas = {
        run["id"]: run["head_sha"]
        for run in runs
        if run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == ".github/workflows/ci.yml"
        and (run.get("repository") or {}).get("id") == repository_id
        and (run.get("head_repository") or {}).get("id") == repository_id
    }
    # The Hygon build may publish before the rest of the matrix has finished.
    usable = [
        artifact
        for artifact in candidates
        if artifact["workflow_run"]["id"] in main_shas
        and artifact["workflow_run"]["head_sha"]
        == main_shas[artifact["workflow_run"]["id"]]
    ]
    if not usable:
        return None
    latest = max(usable, key=lambda artifact: (artifact["created_at"], artifact["id"]))
    return latest["workflow_run"]["id"]


def main():
    try:
        run = find_seed(
            GitHub(os.environ["GITHUB_REPOSITORY"]),
            int(os.environ["GITHUB_REPOSITORY_ID"]),
            int(os.environ["GITHUB_RUN_ID"]),
        )
    except (GitHubError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up a main Hygon cache ({error}).")
        return 0
    if run is None:
        print("No published Hygon compiler cache from main is available.")
    else:
        print(f"Using Hygon compiler cache from main run {run}.")
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            output.write(f"run_id={run}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
