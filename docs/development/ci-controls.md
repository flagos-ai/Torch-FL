# CI selection and maintainer controls

CI schedules configured hardware platforms through the shared integration
workflow. Runner labels, images and device access come from each platform config;
test groups come from the shared integration manifest.

## Automatic platform selection

| Event | Hardware selection |
| --- | --- |
| Pull request, including documentation-only changes | Every configured platform |
| Push or daily schedule | Every configured platform |
| Manual dispatch | `platforms=all` or a comma-separated platform list |

The automatic pull request plan requires the ten hardware lanes `apple`,
`ascend`, `enflame`, `hygon`, `iluvatar`, `kunlunxin`, `metax`, `mthreads`,
`nvidia` and `thead`. It retains the changed files for audit. The workflow
starts on PR creation, updates, reopening and marking a draft ready for review.

FlagCICD Entry uses `paths_watch` in the platform configs for diff-based
diagnostic selection. Selection there retains both paths when a file moves.
Shared or unknown paths and unavailable diffs select the full matrix.

## Functional profiles

The default `pr` profile preserves the platform selection above. The daily
`nightly` profile runs every configured platform and all applicable existing
functional groups, including the dedicated CUDA transfer regressions. Manual
nightly requests require `platforms=all`. `weekly` is reserved and rejected
before hardware dispatch. Both CI and FlagCICD Entry expose these profile names.
See [Functional CI profiles](ci-test-tiers.md) for execution and evidence rules.

## Required pull request check

**PR hardware parity** succeeds after the shared checks, all required hardware
lanes and all common regression cases pass on the same PR merge revision.
Each lane builds its ordinary wheel, runs preflight and tests the installed
wheel. The aggregate check validates the plan and compares the collected
common pytest node IDs and outcomes across lanes. A missing lane, stale report,
different inventory, incomplete execution, skipped case or expected failure
blocks acceptance.

Every fix and feature must work on all ten platforms. Keep the shared cases
in `tests/integration/common/`. Each case exercises the same behavior with
the same inputs, reference and assertions. Add a case when the existing suite
does not cover the change. The [repository acceptance rules](../../AGENTS.md#cross-platform-pr-acceptance)
describe the contract.

Protect `main` with the required GitHub Actions check **PR hardware parity**
and an up-to-date merge revision. Push, nightly and diagnostic runs report
**CI complete**.

Automatic CI on a draft runs the hosted checks and produces the execution plan.
Marking the PR ready for review starts the complete hardware matrix on the
current merge revision. The **PR hardware parity** check belongs to that
full run. Use `/ci run <platform>` for early hardware diagnostics on a draft.

## `/ci` comments

Repository writers, maintainers and administrators can post a command on the
first line of a PR comment:

```text
/ci run
/ci run all
/ci run ascend
/ci run ascend cuda
/ci run ascend,cuda
```

The command validates platform names, keeps unrelated labels, replaces routing
labels and dispatches `ci.yml` on the base repository's default branch. That
trusted workflow resolves the open PR's current head repository and immutable
commit; every shared check, hardware checkout and manifest loader receives the
same source. This supports fork PRs without loading workflow definitions from
the fork. Authoring a PR alone does not authorize this privileged hardware
dispatch route.

A valid command is acknowledged only after dispatch succeeds. Invalid commands
from authorized users receive a usage response. Closed PRs and deleted fork
heads cannot dispatch. Separate concurrency groups keep a requested PR run from
cancelling main, nightly CI or another PR's requested run.

Requested runs provide diagnostics for the PR head. Their check run belongs to
the dispatch ref. The PR's required check comes from its automatic full-matrix run.

## Bounded network retry

`flaky-retry.yml` listens for completed, failed runs of `ci.yml`. It checks the
actual run and all failed root jobs using the GitHub API. It excludes the
dependent summary checks from root-cause classification.

A platform outcome job succeeds when it successfully describes an upstream
hardware failure; that failure remains in the report and blocks the shared gate.
Report validation, generation or upload failures still fail the outcome job and
remain subject to the same root-failure policy. This keeps a dependent report
from blocking an otherwise eligible network retry without ignoring real report
faults by job name.

Only recognized network failures are retried: for example pip read timeouts,
DNS failures, connection resets, selected curl transport failures and HTTP
502/503/504 responses. Every failed root job must qualify. Assertion, import,
compiler, missing-package and OOM failures take precedence over network noise.
Unknown failures, driver faults, collective hangs, plain timeouts, unavailable
logs and cancellations remain failed for investigation.

The policy requests `gh run rerun --failed` at most once, including dependent
jobs so the aggregate gate is recalculated. It checks the current attempt again
immediately before requesting a rerun; a duplicate event or manual rerun must
not consume another retry. GitHub CLI calls have a 120-second limit and the
supplemental workflow has a five-minute limit. Retry does not turn a failed CI
result into a pass: the rerun must succeed. No AI service credentials are needed.

Privileged control workflows checkout scripts from their own trusted event
commit and never execute a failed PR's scripts or downloaded artifacts. Both
[`issue_comment`](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#issue_comment)
and
[`workflow_run`](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run)
require their workflow definitions to exist on the default branch.

## Iluvatar Native Host compiler cache

On a main push or ready PR, the Iluvatar CPython host precompile starts on a
GitHub-hosted CPU runner once CI resolves the source revision. It uses pinned
layers from the hardware image and the published package cohort. The hardware
job checks once just before building its default Native Host wheel. It first
looks for the current PR run's exact merge commit, then for a cache from a
verified main CI push. The optional lookup has an eight-second limit and the
download has a two-minute limit. A pending, missing, or invalid cache leaves the
same local Native Host build available immediately.

The cache carries generated Cython sources and ccache entries. The hardware
builder still stages the Native Host wheel, runs wheel and installation
preflight, and executes the full integration plan. The wheel build log records
the cache source and ccache counters when a snapshot is received. The GitHub
job steps report transfer and wheel-build duration separately from runner wait.

## Validation and rollout

### Implementation discipline

The existing integration PR tracks upstream main and its CI results. Planning
changes are developed on a dependent branch and reviewed in stages. When the
integration branch advances, update the dependent branch and recheck its own
delta; after the integration PR merges, align the planning branch with main.

For each stage, audit existing CI capabilities before adding code. Reuse the
router, composer, configuration and reporting facilities wherever they fit.
Existing facilities may be corrected or simplified when evidence shows a defect
or an unreasonable design; explain the impact and add relevant regression checks.
Keep one authoritative implementation for each responsibility. Observation beside
the existing execution path is transitional: when plan consumption and shared
gating take over, remove the superseded decision paths rather than retaining
parallel routing, composition or verdict implementations. New abstractions must
solve a demonstrated need. Each stage must include behavior checks and cleanup;
test exclusions or weaker gates must not hide defects.

### Executable plans

Ordinary CI generates its matrix and final execution plan together in
`discover-platforms`. FlagCICD Entry generates and validates the same plan shape
in `plan`. Both retain `flagcicd-plan-<producer-attempt>` and forward its exact
artifact name and compact identity to `integration-tests.yml`. Plan creation and
upload must succeed before hardware can start. The transitional observation job
and the external entry's repeated preflight matrix have been removed; full
configuration validation now happens in the plan job, including L0/L1 requests.

`platform_config.py` is the shared platform parser. It validates scheduling and
build fields, invokes the existing manifest composer once per validated lane,
and snapshots the final runner/image/mount/timeout/setup outputs, shared test
environment and ordered groups. Standalone single-platform integration and wheel
builds compile with this same parser. There is no second group catalog or
executor, and no YAML parser is required in vendor images. `group_id` reuses the
composer's `manifest_id`; commands, group environments and `min_passed` are
preserved. Shell variables remain unexpanded and secrets are not copied.

For a planned lane, the CPU configuration job downloads that artifact and only
consumes its snapshot. It does not read platform YAML or recompose tests. It
checks the plan hash, source SHA, trusted control SHA, profile, current run and
requested lane against the producer's compact context. Missing, modified or
mismatched plans fail before hardware scheduling; they never trigger an implicit
standalone compilation. Trusted control scripts are checked out at
`github.workflow_sha` before source data is checked out. CPU planning and
configuration jobs use sibling `control/` and `source/` directories; a path or
symlink submitted inside the source tree cannot redirect the trusted checkout.
Configuration outputs remain relative to the hardware job's source checkout.

One planning call reads each platform file once. Routing, manifest composition
and configuration fingerprinting share the parsed data and the original bytes.
Each platform has one lane and its own environment expectations. Runner labels
must be nonempty after whitespace is stripped.

A failed-job rerun may reuse the original producer's artifact in the same run;
the consumer still checks its exact context and hash, and rejects a future
producer attempt. A rerun that regenerates the plan passes the new artifact name
to its consumers. No cross-run artifact lookup is used.

The router's selection policy is unchanged. Documentation PRs keep an empty
hardware matrix and all ordinary shared checks. External requests retain their
L0/L1/L2 policy and explicit L2 empty-selection fallback. Regression tests run
conditionally when present in the tested source checkout.

`plan_hash` binds source repository/commit, comparison base and diff head,
control-code commit, profile, configuration identity, `changed_files`,
`matched_rules`, selection reasons and final execution content. Modifying either
audit field invalidates the artifact's hash. The potentially large audit arrays
stay in the artifact; compact contexts carry the hash instead of duplicating
them. `source_sha` is the checked-out commit; `diff_head_sha` may be
the PR head when testing a merge commit. Run, attempt, task and parent IDs are
excluded from the deterministic hash and run identity is checked separately.
Large commands and explanations stay in the artifact, outside compact contexts.

### Planned evidence and one gate

Both entries pass one `execution_plan_context` to the shared integration
workflow. The executor records stable group IDs, configured shared/group
environments, commands, outcomes and the producer's context in `groups.json`.
The pytest plugin records the same group, lane and context for each session;
it removes these reporting settings from the pytest process environment so
nested fixtures cannot pollute the parent lane's evidence.

The existing merger retains selected and observed node inventories. Its shared
`validate_execution` validator checks exact group IDs and order, commands,
environments, pytest requirements, command outcomes, session identities and
counts. The CPU platform reporter supplies the independently generated planned
group list to that same validator. A self-consistent execution inventory cannot
hide a group omitted from the plan's required execution.

`flagcicd_report.py` handles the PR, ordinary CI and FlagCICD summary checks.
Each gate downloads the exact full plan and platform outcomes, validates the
artifact against its compact context/current run/trusted control commit, then
checks the plan's `expected_shared_checks` and expected lanes. Report identities
include `plan_hash`, `control_sha`, source SHA, run, profile and configuration
hash. The summary rechecks each passing child's group/session evidence instead
of trusting its `passed` label. Missing, duplicate or extra lanes/groups,
modified commands/environments, missing sessions, zero collection, contradictory
counts and wrong identities cannot pass. Failed and unstarted groups remain in
the layered outcome alongside their raw execution evidence.

A report-only rerun may reference an earlier successful hardware attempt. The
execution attempt must equal the hardware job's recorded output, while the
report attempt can be newer. A rerun of the hardware job cannot borrow old
execution evidence. The summary retains the latest matching report per lane,
allowing unaffected lanes from earlier attempts of the same plan to remain
valid. Stale reports from another plan never supply missing current lanes.

### Functional evidence and conditional skips

Successful wrappers cannot hide failed pytest sessions or failed/error counts.
The existing manifest `min_passed` is enforced per group. The executor's early
minimum check and final gate read the same native pytest sessions and share the
inventory/count and minimum validators; console verbosity cannot change the
result. A minimum without structured session evidence fails closed. Groups without a
positive minimum retain their existing test-level capability/route skip rules:
a nonempty, fully accounted-for skipped session can be valid when another group
passed functional tests. Missing sessions and zero collection are not skips;
an entirely skipped lane cannot pass. No blanket per-group minimum, new skip
exemptions or workload exclusions are introduced. Existing explicit vendor
teardown tolerance still requires clean pytest evidence and a permitted fatal
signal; assertion failures cannot use it.

Coverage remains optional, per platform, and bound to the same plan context.
Incomplete or mismatched coverage is unavailable with a warning. Backend upload
failures do not replace the functional result; missing functional proof does.
The ordinary entry retains bounded paginated job diagnostics in the shared
reporter; failure to fetch optional diagnostics cannot change the gate verdict.

When an upstream shared check prevents ordinary CI from generating a plan, the
summary retains that check's failure/cancellation category. A missing plan is
still an error, but does not imply that successful upstream checks should have
been skipped. Successful platform reports reuse the shared validator's group
summary; diagnostic summaries are generated only for unsuccessful evidence.

Standalone integration dispatches without a plan keep their existing local
functional evidence check. Planned runs use the shared CPU reporter and gate;
the superseded ordinary inline verdict and duplicate context input are removed.
Older execution artifacts without stable IDs and plan identity cannot be treated
as passing evidence by the new gate. Real-runner rollout must test a source
commit containing this reporting protocol; no compatibility success is inferred.
Local simulations do not replace real-runner acceptance.

### Shared CPU check ownership

`agnostic-checks.yml` owns the stdlib-only vendor-conf generator's `--check` and
`test_gen_vendor_confs.py`. `codegen-checks.yml` owns the remaining platform code
generators and registration consistency checks that share its CPU-torch setup.
Both ordinary CI and the external entry retain their required shared-job gates.
A standalone codegen dispatch has this narrower scope; use full CI for both.

Explicit test files and generator checks must not be listed in both CPU
workflows. The routing contract tests check unique ownership and preserve the
required dependencies. Device and installed-wheel checks still run in the
platform pipelines.

Platform-agnostic CI runs regression tests for selection, routing, required gate
results, checkout resolution, comment dispatch, network classification and retry
budgets. GitHub operations in these tests are simulated; tests do not post real
comments or start hardware runs.

Before considering rollout verified, run hardware CI, configure the required
check, then exercise comment dispatch for an actual fork PR and observe a real
network-failure retry. The local tests and Actionlint checks cannot verify runner
availability, repository write permissions or GitHub's event delivery.
