---
name: pre-pr-checks
description: >
  Run the checks CI enforces before opening or updating a pull request on
  torch_fl. Use this whenever you are about to `gh pr create`, push to a PR
  branch, or amend a commit that is already on a PR — and when a PR's `lint /
  Lint` job has gone red. Covers base selection, generated artifacts, wheel
  preflight, shared regressions and final hardware evidence.
---

# Pre-PR checks (torch_fl)

## Order of operations

1. Inspect `git remote -v`, the actual PR base and contributor branch. Fetch
   the upstream target. Check whether any commits already landed through
   squash merges before updating the branch. Preserve other authors' work.
2. Resolve generated conflicts in the owning generator and regenerate with
   the pinned environment. Check `codegen_ops.py` for shared ATen sources,
   the selected platform generator for vendor claims and
   `gen_vendor_confs.py` for generated vendor configurations. Compare the
   bytes from two runs, including new files. Check sparse input confs separately.
3. Run Ruff and the relevant unit and integration suites. Record the actual
   commands and results. Verify wheel compatibility before installation
   with `python scripts/tools/torch-fl-preflight --wheel "$WHEEL" --check-build-env`.
   Run from outside the checkout with the installed package. For accelerator
   changes use [the hardware workflow](../accelerator-bringup/SKILL.md).

### Do not clobber upstream changes to files you also touched

`git checkout <your-commit> -- <file>` on a hand-written file silently discards
whatever upstream did to it. Apply your side as a patch so a real conflict is
surfaced instead of swallowed:

```bash
git diff <base> <your-commit> -- path/to/file.py > /tmp/change.patch
git apply --3way /tmp/change.patch     # conflicts to resolve, not to lose
```

When resolving, keep **both** sides unless they genuinely contradict.

## Why the lint step exists

`.github/workflows/ci.yml` runs `lint` **first** and every other job declares
`needs: lint`. A formatting slip therefore does not just fail one check — it
skips the build and integration jobs entirely, so a red lint tells you nothing
about whether the actual change works. Lint is cheap (seconds) and it gates
everything, so run it before you push, not after CI complains.

## The gate

`.github/workflows/lint.yml` is the whole contract. Two commands, one pinned
tool version:

```bash
pip install ruff==0.15.12       # a different version refuses to run: pyproject
                                # sets `required-version`, so the pin is enforced
                                # rather than a convention you have to remember
ruff check .                    # lint rules
ruff format --check .           # formatting
```

If ruff exits with `Required version ... does not match the running version ...`
before printing anything else, your `ruff` is not the gate's — install the
version it names. That error is the guard, not a broken install. The formatter
is where versions disagree: 0.17.0 formats code fences inside Markdown, so on a
tree the gate calls clean it names 18 Markdown files as unformatted, and
`ruff format .` under it rewrites all 18.

Both must pass. Run them from the repo root — the config lives in
`pyproject.toml` and the paths are relative.

To fix rather than just report:

```bash
ruff check --fix .
ruff format .
```

Then re-run the two `--check` forms to confirm, and re-run any tests covering
files that were reformatted. Formatting should be semantically inert, but
confirming costs one command.

## Interpreter caveat on vendor boxes

On machines where the vendor torch lives in the **system** interpreter rather
than whatever `python` resolves to (Hygon DCU/DTK is one — bare `python` there
is a conda install with no torch), spell the interpreter out or you will
install ruff into the wrong environment and get "No module named ruff":

```bash
/usr/bin/python3 -m pip install ruff==0.15.12
/usr/bin/python3 -m ruff check .
/usr/bin/python3 -m ruff format --check .
```

## Reading a red lint job

`ruff format --check` reports only a count ("1 file would be reformatted") —
it does not name the file in the CI summary. Get the specifics locally:

```bash
ruff format --check .                        # names the files
ruff format --diff path/to/file.py           # shows the exact required change
```

Or pull the CI log directly:

```bash
gh run view <run-id> --repo <owner>/<repo> --log-failed
gh pr checks <pr-number> --repo <owner>/<repo>
```

## Submit and verify

- Inspect `git diff --stat <base>...HEAD` and
  `git diff --name-status <base>...HEAD` against the intended upstream target.
  Include every generated artifact. Check untracked files as well.
- Follow the two AI guides in `.github/`, the AI PR template, English text,
  human review and attribution requirements. Paste actual lint, formatting
  and test output. Run `python scripts/tools/validate_ai_pr.py --pr-body pr.md`.
- Push only to the contributor fork. If rewriting a private development
  branch is necessary, verify the expected remote commit and use an explicit
  lease. Never force-update upstream. Compare the PR file list through the
  paginated GitHub API with the local diff. Read back the rendered body.
- Link the complete final-revision run and its **PR hardware parity** result.
  Require matching common test inventories across all ten lanes in AGENTS.md.
  Missing, skipped, cancelled and xfailed common cases block acceptance.
  Record extra accelerator runs separately. A source-only change or a
  successful local run cannot establish hardware parity.
