# Automated AI review

[Octopus Reviewer v2.2.3](https://github.com/lvyufeng/octopus-reviewer/tree/ea623a6561f9930792be8485b12adc653405f979)
runs in GitHub Actions after PR CI, on owner commands and twice an hour.
The workflow reads [.github/octopus.yml](../../.github/octopus.yml) from the
trusted main revision. It never checks out PR code or consumes CI artifacts.
Patches and limited source context go to the configured Octopus endpoint
for review by `deepseek-v4.1-flash`.

## Activation

1. Register a dedicated GitHub App with webhooks disabled. Install only on
   flagos-ai/Torch-FL. Grant Contents and Pull requests write, plus Actions,
   Checks and Commit statuses read. Grant no branch bypass.
2. Restrict the `octopus-reviewer` environment to main. Set variables
   `OCTOPUS_APP_ID` and `OCTOPUS_URL`. Store the dedicated App PEM in
   `OCTOPUS_APP_PRIVATE_KEY`, a dedicated model key in `OCTOPUS_API_KEY`
   and an independent random 32-byte hex string in `OCTOPUS_STATE_KEY`
   as environment secrets. Keep all three out of the Action repository.
3. After human merge, run **Octopus Reviewer** manually with the default
   offline test, then with **test_model**. Use **replay_pr** for a read-only
   trial on a public PR. Check the CI workflow ID and manual paths before
   enabling automatic squash.
4. Set repository variable `OCTOPUS_ENABLED_SINCE` to the current UTC
   timestamp in ISO 8601 format ending in Z. Earlier PRs stay out unless
   enrolled with `/review`. To stop, delete the variable and cancel active runs.

## Merge policy

Only unedited standalone comments from lvyufeng count. Keep the comments
in place. Use `/review` to enroll or recheck, `/hold` to pause and clear
authorization, and `/resume` to resume. For other authors, lvyufeng must
comment `/automerge` after a successful review of the current commit.
Repeat after a new review or head change.

Squash requires a passing App review, CI including **PR hardware parity**,
and GitHub branch protections including the two-approval rule. The App
submits a COMMENT review, so both approvals must come from other reviewers. Sensitive
paths require manual merge. The merge job has no model key. Updating the
Action requires reviewing a release and replacing every pinned SHA together.
