# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select a T-Head profiler snapshot published by the repository's main CI."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


ARTIFACT = "thead-profiler-main-cache-v1"


def latest_seed(get, repository, current_run):
    runs = get("actions/workflows/ci.yml/runs?event=push&branch=main&per_page=40")
    trusted = {
        run["id"]: run["head_sha"]
        for run in runs["workflow_runs"]
        if run["id"] != current_run
        and run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == ".github/workflows/ci.yml"
        and (run.get("repository") or {}).get("id") == repository
        and (run.get("head_repository") or {}).get("id") == repository
    }
    if not trusted:
        return None

    artifacts = get(f"actions/artifacts?name={ARTIFACT}&per_page=40")
    matching = []
    for artifact in artifacts["artifacts"]:
        run = artifact.get("workflow_run") or {}
        if (
            artifact.get("name") == ARTIFACT
            and artifact.get("expired") is False
            and run.get("id") in trusted
            and run.get("head_sha") == trusted[run["id"]]
            and run.get("repository_id") == repository
            and run.get("head_repository_id") == repository
        ):
            matching.append(artifact)
    if not matching:
        return None
    latest = max(
        matching, key=lambda artifact: (artifact["created_at"], artifact["id"])
    )
    return latest["workflow_run"]["id"]


def repo_api(path):
    repo = os.environ["GITHUB_REPOSITORY"]
    request = Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{repo}/{path}",
        headers={"Accept": "application/vnd.github+json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def main():
    try:
        run = latest_seed(
            repo_api,
            int(os.environ["GITHUB_REPOSITORY_ID"]),
            int(os.environ["GITHUB_RUN_ID"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"::warning::Could not look up the T-Head profiler cache ({error}).")
        return
    if run is not None:
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            output.write(f"restore_run={run}\nrestore_name={ARTIFACT}\n")


if __name__ == "__main__":
    main()
