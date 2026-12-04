# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Find a finalized Iluvatar compiler cache from this PR run or main CI."""

import json
import os
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen


CACHE_NAME = "iluvatar-native-host-cpu-cache-v1"


def matching_artifacts(result, name, repository_id):
    for artifact in result["artifacts"]:
        run = artifact.get("workflow_run") or {}
        if (
            artifact.get("name") == name
            and artifact.get("expired") is False
            and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.get("digest") or "")
            and isinstance(artifact.get("id"), int)
            and artifact["id"] > 0
            and isinstance(run.get("id"), int)
            and run["id"] > 0
            and run.get("repository_id") == repository_id
        ):
            yield artifact, run


def find_snapshot(repo_api, repository_id, run_id, *, merge_sha="", head_sha=""):
    if all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (merge_sha, head_sha)):
        name = f"{CACHE_NAME}-{merge_sha}"
        query = urlencode({"name": name, "per_page": 20})
        result = repo_api(f"actions/runs/{run_id}/artifacts?{query}")
        for artifact, run in matching_artifacts(result, name, repository_id):
            # The artifact name binds the tested merge commit. The REST run
            # metadata records the contributor's head instead.
            if run["id"] == run_id and run.get("head_sha") == head_sha:
                return artifact["id"], run_id, "pr-cpu"

    query = urlencode({"name": CACHE_NAME, "per_page": 30})
    result = repo_api(f"actions/artifacts?{query}")
    candidates = [
        (artifact, run)
        for artifact, run in matching_artifacts(result, CACHE_NAME, repository_id)
        if run.get("head_branch") == "main"
        and run.get("head_repository_id") == repository_id
    ]
    if not candidates:
        return None

    trusted = {
        run["id"]: run["head_sha"]
        for run in repo_api(
            "actions/workflows/ci.yml/runs?event=push&branch=main&per_page=50"
        )["workflow_runs"]
        if run.get("event") == "push"
        and run.get("head_branch") == "main"
        and run.get("path") == ".github/workflows/ci.yml"
        and (run.get("repository") or {}).get("id") == repository_id
        and (run.get("head_repository") or {}).get("id") == repository_id
    }
    candidates = [
        (artifact, run)
        for artifact, run in candidates
        if run["id"] in trusted and run.get("head_sha") == trusted[run["id"]]
    ]
    if not candidates:
        return None
    artifact, run = max(candidates, key=lambda match: match[0]["id"])
    return artifact["id"], run["id"], "main-cpu"


def runner_repo_api(path):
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
        match = find_snapshot(
            runner_repo_api,
            int(os.environ["GITHUB_REPOSITORY_ID"]),
            int(os.environ["GITHUB_RUN_ID"]),
            merge_sha=os.environ.get("PR_MERGE_SHA", ""),
            head_sha=os.environ.get("PR_HEAD_SHA", ""),
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"::warning::Could not look up the Iluvatar compiler cache ({error}).")
        return
    if match is None:
        return
    artifact, run, source = match
    print(f"Found Iluvatar Native Host compiler cache {artifact} in run {run}.")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"artifact={artifact}\nrun={run}\nsource={source}\n")


if __name__ == "__main__":
    main()
