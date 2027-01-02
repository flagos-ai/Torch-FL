"""Check the trusted caller contract without credentials or network access."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2] / ".github"
WORKFLOWS = ROOT / "workflows"
FLOW = yaml.load(
    (WORKFLOWS / "octopus-reviewer.yml").read_text(), Loader=yaml.BaseLoader
)
POLICY = yaml.safe_load((ROOT / "octopus.yml").read_text())


def test_trusted_caller():
    assert not (WORKFLOWS / "ai-review.yml").exists()
    assert set(FLOW["on"]) == {
        "schedule",
        "workflow_dispatch",
        "issue_comment",
        "workflow_run",
    }
    assert FLOW["permissions"] == {"contents": "read"}
    assert POLICY["repository"] == "flagos-ai/Torch-FL"
    assert POLICY["repositoryId"] == 1203568478
    assert POLICY["ownerId"] == 12846585
    assert POLICY["branch"] == "main"
    for name, job in FLOW["jobs"].items():
        if name in ("plan", "verify"):
            assert "github.repository == 'flagos-ai/Torch-FL'" in job["if"]
            assert "github.ref == 'refs/heads/main'" in job["if"]
        if name != "plan":
            assert job["environment"] == "octopus-reviewer"
        (step,) = job["steps"]
        assert (
            step["uses"]
            == "lvyufeng/octopus-reviewer@ea623a6561f9930792be8485b12adc653405f979"
        )
        assert step["with"]["policy-file"] == "true"
        assert ("app-private-key" in step["with"]) == (name in ("review", "merge"))
        assert ("api-key" in step["with"]) == (name in ("verify", "review"))


def test_ci_and_authorization():
    ci = yaml.load((WORKFLOWS / "ci.yml").read_text(), Loader=yaml.BaseLoader)
    assert FLOW["on"]["workflow_run"]["workflows"] == [ci["name"]]
    assert POLICY["workflowId"] == 277204586
    assert POLICY["check"] == "PR hardware parity"
    assert POLICY["check"] in ci["jobs"]["ci-complete"]["name"]
    assert POLICY["model"] == "deepseek-v4.1-flash"
    assert POLICY["autoMerge"] is True
    assert {".github/", "scripts/", "setup.py"} <= set(POLICY["manualPaths"])
    plan = FLOW["jobs"]["plan"]["if"]
    assert "vars.OCTOPUS_ENABLED_SINCE != ''" in plan
    assert f"comment.user.id == {POLICY['ownerId']}" in plan
