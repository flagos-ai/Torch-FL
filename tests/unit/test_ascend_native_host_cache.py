# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy
import shutil

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github/scripts"
FINDER = runpy.run_path(str(SCRIPTS / "ci/find_ascend_native_host_cache.py"))
CONTROLLER = runpy.run_path(str(SCRIPTS / "ascend_native_host_ci_cache.py"))
CPU_CACHE = FINDER["CPU_CACHE"]
HARDWARE_CACHE = FINDER["HARDWARE_CACHE"]
HEAD_SHA = "1" * 40
MERGE_SHA = "2" * 40
PR_CACHE = FINDER["PR_CACHE_PREFIX"] + MERGE_SHA


def artifact(name, run_id=71, *, head=HEAD_SHA, repository_id=17, digest=True):
    return {
        "id": run_id + 100,
        "name": name,
        "expired": False,
        "digest": "sha256:" + "f" * 64 if digest else None,
        "created_at": "2026-01-02T03:04:05Z",
        "workflow_run": {
            "id": run_id,
            "head_branch": "main",
            "head_sha": head,
            "repository_id": repository_id,
            "head_repository_id": repository_id,
        },
    }


@pytest.mark.parametrize(
    ("retry", "published", "expected"),
    [
        (False, (PR_CACHE,), (71, PR_CACHE, "pr-cpu")),
        (False, (PR_CACHE, HARDWARE_CACHE), (71, PR_CACHE, "pr-cpu")),
        (True, (PR_CACHE, HARDWARE_CACHE), (71, HARDWARE_CACHE, "attempt")),
        (True, (PR_CACHE,), (71, PR_CACHE, "pr-cpu")),
        (False, (), None),
    ],
)
def test_ready_snapshot_of_the_current_merge_and_attempt(retry, published, expected):
    def api(path):
        if path.startswith("actions/artifacts?"):
            return {"artifacts": []}
        assert path.startswith("actions/runs/71/artifacts?")
        candidates = [
            artifact(PR_CACHE, head=MERGE_SHA),
            artifact(PR_CACHE, repository_id=99),
            artifact(PR_CACHE, run_id=72),
            artifact(HARDWARE_CACHE, digest=False),
        ]
        return {"artifacts": candidates + [artifact(name) for name in published]}

    cache = FINDER["find_cache"](
        api,
        17,
        71,
        head_sha=HEAD_SHA,
        pr_sha=MERGE_SHA,
        retry=retry,
        allow_current=False,
    )
    assert cache == (
        (artifact(expected[1], run_id=expected[0]), expected[2]) if expected else None
    )


def test_main_snapshot_must_come_from_the_canonical_push_workflow():
    def main_run(run_id, **kwargs):
        return {
            "id": run_id,
            "event": "push",
            "head_branch": "main",
            "head_sha": HEAD_SHA,
            "path": ".github/workflows/ci.yml",
            "repository": {"id": 17},
            "head_repository": {"id": 17},
            **kwargs,
        }

    def api(path):
        if path.startswith("actions/artifacts?"):
            return {
                "artifacts": [
                    artifact(CPU_CACHE, 65),
                    artifact(CPU_CACHE, 66, head=MERGE_SHA),
                    artifact(CPU_CACHE, 67, digest=False),
                    artifact(CPU_CACHE, 68),
                    artifact(CPU_CACHE, 69),
                    artifact(CPU_CACHE, 71),
                ]
            }
        assert path.startswith("actions/workflows/ci.yml/runs?")
        return {
            "workflow_runs": [
                main_run(65),
                main_run(66),
                main_run(67),
                main_run(68, path=".github/workflows/other.yml"),
                main_run(69, event="pull_request"),
                main_run(71),
            ]
        }

    find = FINDER["ready_main_cache"]
    assert find(api, 17, 71, allow_current=False) == artifact(CPU_CACHE, 65)
    assert find(api, 17, 71, allow_current=True) == artifact(CPU_CACHE, 71)


def test_snapshot_survives_private_transfer_and_rejects_bad_contents(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_REPOSITORY", "flagos-ai/Torch-FL")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "pinned-image")
    source = tmp_path / "source"
    (source / ".github").mkdir(parents=True)
    (source / ".github/version-pins.env").write_text("PIN=1\n")
    cache = tmp_path / "cache"
    entry = cache / "cython/compiler/module.c"
    entry.parent.mkdir(parents=True)
    entry.write_text("verified Cython cache entry\n")
    CONTROLLER["seal_snapshot"](cache, source)

    restored = tmp_path / "private"
    shutil.copytree(cache, restored)
    CONTROLLER["verify_snapshot"](restored, source)
    restored_entry = restored / entry.relative_to(cache)
    restored_entry.write_text("changed entry\n")
    with pytest.raises(ValueError, match="contents differ"):
        CONTROLLER["verify_snapshot"](restored, source)
    assert entry.read_text() == "verified Cython cache entry\n"
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "another-image")
    with pytest.raises(ValueError, match="cohort differs"):
        CONTROLLER["verify_snapshot"](cache, source)


def test_cache_workflow_keeps_compiler_prebuild_off_the_hardware_dependency_path():
    workflow_root = ROOT / ".github/workflows"
    jobs = yaml.safe_load((workflow_root / "ci.yml").read_text())["jobs"]
    producer = jobs["ascend-cpu-prebuild"]
    assert producer["needs"] == "resolve-checkout"
    assert "github.event.pull_request.draft == false" in producer["if"]
    assert "github.ref == 'refs/heads/main'" in producer["if"]
    for job in ("discover-platforms", "platform-pipeline", "ci-complete"):
        assert "ascend-cpu-prebuild" not in jobs[job]["needs"]

    integration = yaml.safe_load((workflow_root / "integration-tests.yml").read_text())
    steps = integration["jobs"]["integration-tests"]["steps"]
    by_id = {step["id"]: step for step in steps if "id" in step}
    for step in ("ascend-cache-restore", "ascend-cache-verify", "ascend-cache-seal"):
        assert by_id[step]["continue-on-error"]
        assert by_id[step]["timeout-minutes"] <= 3
    download = by_id["ascend-cache-restore"]
    source_checkout = next(
        step
        for step in steps
        if step.get("name") == "Checkout resolved Torch-FL source"
    )
    assert steps.index(download) < steps.index(source_checkout)
    assert "wheelhouse-control/.github/scripts/receive_cpu_torch.py" in download["run"]
    assert "--compiler-cache" in download["run"]
    for key in ("ARTIFACT_ID", "ARTIFACT_DIGEST"):
        assert "steps.ascend-cpu-seed.outputs." in download["env"][key]
    assert (
        "steps.ascend-cache-restore.outcome == 'success'"
        == by_id["ascend-cache-verify"]["if"]
    )
    assert steps.index(by_id["setup"]) < steps.index(by_id["ascend-cache-verify"])
    restore = by_id["build"]["env"]["TORCH_FL_ASCEND_NATIVE_HOST_CACHE_DIR"]
    assert (
        "steps.ascend-cache-verify.outcome == 'success' && 'restored' || 'fresh'"
        in restore
    )
    assert "steps.install.outcome == 'success'" in by_id["ascend-cache-seal"]["if"]
    assert steps.index(by_id["ascend-cache-seal"]) > steps.index(
        by_id["integration-tests"]
    )
