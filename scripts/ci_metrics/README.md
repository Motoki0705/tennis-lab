# CPU CI measurements

[日本語](README.ja.md) · [简体中文](README.zh-CN.md)

[CI](../../.github/workflows/ci.yml) runs `spin test --unit-ci` through the measurement runner.
The [test policy](../../tests/README.md#ci-とローカル実行) defines the scope.
[Spin](../../.spin/cmds.py) supplies the paths and marker expression.
On every worker, [unit_plugin.py](unit_plugin.py) checks file discovery and compares the original eligible node IDs
with the selection. The runner verifies the worker inventories, executed phases and JUnit results.
The `Python` check requires both `Lint` and `CPU Unit` to succeed.

Collection rules must match `pyproject.toml`. The [runtime checks](unit_boundaries.py) reject process launches,
socket connections and listeners, and Lightning training and evaluation loops.
The artifact includes `preparation.md` with runner details and step outcomes even when setup fails before pytest starts.

[#4762 Test moves, fault injection and measured budget overruns (Japanese)](4762/evidence.md)

## Lane registry and planning

[Pre-push checks](prepush.py) read file groups from [lanes.json](lanes.json).
The [shard tools](sharding.md) can inspect historical measurements.
`cpu-file-times.json` contains only the two file times used by the storage recovery collection test.
Supply the original profile explicitly for comparisons. CI uses neither file.

## Pre-push convention tests

After committing, run the convention tests for your changes from the worktree root.

```bash
.venv/bin/python -m scripts.ci_metrics.prepush
.venv/bin/python -m scripts.ci_metrics.prepush --list src/tennis_scene/installation.py docs/installation/README.ja.md
```

The default input is the committed `origin/main...HEAD` diff. Use `--base REF` for
another comparison base, or pass repository-relative paths directly. Renames are
checked at both paths. The selector uses registered convention test dependencies
and [local rules](prepush.py) for architecture, configuration, setup documentation,
and reproduction checks. It prints the HEAD, comparison base or input paths,
the reason for each suite's selection, and the pytest exit code and duration.
Use `--list` to preview the selection. Pytest uses the
[shared local job resource budget](../../.agents/ops/lib/README.md#ローカルジョブ).

If a convention test omitted from the selection fails in PR CI, record it as a
selection rule defect in the PR. Include the failed node ID, CI run and attempt
URL, and selection output for that HEAD.

## Optional test runtimes

For local publication loss tests, initialize pinned `third_party/DINO` and run
`.venv/bin/python -m scripts.ci_metrics.prepare_dino_cpu --output .ci-dino-cpu`.
Set `TENNIS_LAB_DINO_EXTENSION` to the absolute path of `.ci-dino-cpu/MultiScaleDeformableAttention.so`.
The build permits real matcher and loss imports on CPU. Attention forward and backward still raise.
For browser tests, run `npm ci --prefix scripts/ci_metrics` and
`scripts/ci_metrics/node_modules/.bin/playwright install chromium --only-shell`.
From the repository root, run

```bash
PLAYWRIGHT_MODULE="$PWD/scripts/ci_metrics/node_modules/playwright" \
  bash .agents/ops/pytest_locked.sh -n 0 tests/e2e/development/test_javascript.py::test_detection_refresh_race_in_chromium
```

For GPU and local assets, see the [local runner instructions](../github_actions/README.md#使い方).

## Pinned system runtimes

[`system-deps.json`](system-deps.json) is the only version/URL/SHA-256 registry.
The installer always uses its pins, even when the host has another version:

- ffmpeg: the [FFmpeg-Builds monthly GPL static Linux x86-64 release](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/autobuild-2026-10-31-12-59), n8.1.3, including libx264. This is the project formerly under BtbN, now redirected to FFmpeg-Builds. Monthly assets are retained for two years; refresh before October 2028.
- rclone: [official v1.76.0](https://downloads.rclone.org/v1.76.0/), with the signed SHA256SUMS and release public key stored alongside the manifest. Each preparation verifies that signature in an isolated GPG keyring against the pinned fingerprint, then matches the archive pin against the signed entry. No keyserver or runtime checksum discovery is used; see [upstream signing](https://rclone.org/release_signing/).

Each download has a 15-second connection limit, a 180-second total curl limit and
no retry. SHA-256 is checked before extracting or executing a binary, including
archives already present in `.ci-system-deps-cache`. Bad cached bytes fail rather than
triggering a different download. Only the named `ffmpeg` and `ffprobe` regular-file members are extracted from the same SHA-256-verified FFmpeg archive, together with the named `rclone` member. Both FFmpeg tool versions and the libx264 encoder are checked before publishing `bin` to `GITHUB_PATH`.
There is no sudo/apt, alternate supplier or host-binary fallback.

Owner: `Motoki0705`. Updating pins requires checking the upstream release/digest,
verifying the rclone signature/fingerprint, replacing its signed sums if needed,
and rerunning all real-binary cases plus installer fault tests.
Do not update a checksum automatically after a mismatch. For local preparation:

```bash
bash scripts/ci_metrics/install_system_deps.sh
export PATH="$PWD/.ci-system-deps/bin:$PATH"
```

## Test growth and cost warnings

Historical shard aggregates include `growth.json` and `growth-summary.json`.
For current runs, compare `inventory-details.json`, `results.json` and fixture measurements in `summary.json`
against the [test budgets](../../tests/README.md#ケース数と実行時間).

## Pause and restore automatic CI

For an approved pause, add this `run-name` after `name: CI` in `ci.yml` and replace the `on` block as shown. Keep the jobs and the Python gate intact. Record the reason, owner and recovery criteria in the pause PR.

```yaml
run-name: Manual CI (automatic runs paused)
on:
  workflow_dispatch:
```

1. Run the checks below after committing each change. They reject a manual-only workflow without the pause label, partial automatic triggers and path filters. Stop and consult the administrator if required checks prevent the change.
2. Once the paused version is on main, manually dispatch CI in Actions on the branch with the fix. Verify the SHA, successful Lint, CPU Unit and Python jobs, a positive selection and zero collection errors, skips or audit issues. If the trial fails, continue repairs while paused.
3. Revert only the pause in a recovery PR and repeat the checks. Verify automatic runs and successful aggregation on the new PR SHA and main push. Update branches created during the pause that still carry the paused workflow.

```bash
actionlint .github/workflows/ci.yml
.venv/bin/python -m scripts.ci_metrics.prepush --base origin/main
```

## Run and recover

Measure CPU Unit with the four workers used in CI. Adjust `--workers` to respect local limits.

```bash
.venv/bin/python -m scripts.ci_metrics run --output /absolute/new/output --workers 4 -- --unit-ci
```

Omitting the trailing `-- --unit-ci` measures the broader CPU suite including Integration and E2E. That mode does not enforce the Unit inventory or reject all skips.

The destination must be empty. Runs do not acquire a host-wide pytest lock,
matching the repository’s parallel pytest policy. `PYTEST_LOCK` is ignored.
For an explicitly coordinated performance comparison, `--lock /absolute/path`
serializes only measurements that opt into that path. It does not exclude ordinary
pytest processes: record competing host load and compare under matching conditions.

Keep the source unchanged from launch, including lock wait. If it changes while
queued, start a fresh process so already imported measurement code cannot be stale.

An optional subset goes after `--`, for example `-- tests/unit/utils/geometry/test_angles.py`.
Any extra arguments make `full_cpu_target` false. A subset cannot establish the
full CPU baseline. Do not add worker, marker, JUnit, output, or plugin overrides.

The runner strips real agent session/Herdr identity from its test subprocess only,
and clears inherited pytest worker identity/options before starting nested pytest.
The caller's environment is unchanged. Setup failures and setup skips normally
have no call report; those remain failed/skipped tests, distinct from missing
phases. Signals produce cancelled observations and are forwarded to the entire
pytest process group. A kill or runner loss can prevent finalization. Recover a
partial directory without rerunning tests:

```bash
.venv/bin/python -m scripts.ci_metrics report --output /absolute/partial/output
```

`run` preserves pytest's nonzero exit status; an otherwise successful run with
incomplete measurements exits 2. `report` exits 2 unless it can establish a
successful test observation. It never repairs missing evidence with another run.
If cancellation or a launcher failure prevents the test command from starting,
`run.json` keeps its test exit status null; the CLI's signal/error status is separate.

## Artifacts and time definitions

| Artifact | Meaning |
|---|---|
| `environment.json` | Source revision and local changes, command, package versions, OS/image, CPU/affinity, RAM, worker/thread counts, run/attempt, cache condition, starting host load |
| `run.json` | Requested/start/finish times, separate lock wait, exit/signal, source consistency |
| `events-*.jsonl` | Flushed per-process observations: selected/deselected nodeids, collection failures/skips, worker collection, fixture setup, test phases, process finish |
| `inventory.json` | Selected nodeids; compared in exact order across every worker |
| `inventory-details.json` | Schema 1 collection metadata, including originalname/callspec, or explicit detail issues; contains U for lane runs |
| `lane-plan.json`, `shard-*.json`, `cpu_universe` events | Fixed request, U/R/D partition and independent collection evidence before lane selection; see [sharding](sharding.md#evidence-and-failure-semantics) |
| `results.json` | Per-node passed/skipped/failed/xfail/xpass/incomplete status and phase times |
| `junit.xml`, `pytest.log` | Independent JUnit totals/identities and standard durations output |
| `summary.json`, `summary.md` | Completeness checks, process startup/collection times, costs by file/fixture, outcome counts |
| Aggregate `coverage.json`, `artifacts.json` | Coverage verdict, plan/shard/aggregate attempts, and checked REST artifact IDs/names/creation times/sizes or inventory errors; see [sharding](sharding.md#evidence-and-failure-semantics) |
| Aggregate `growth.json`, `growth-summary.json`, `growth-summary.md` | Audited requested observations and informational growth/cost comparison; see [warnings](#test-growth-and-cost-warnings) |

`full_cpu_baseline` requires the complete default selection and a successful test
observation. Missing runner/session/JUnit evidence, worker inventory disagreement,
missing or duplicate phases, inconsistent JUnit totals/identities, or source
changes invalidate it. Failure and cancellation remain observations, never success.
Collection-time module skips/errors remain separate events because they do not
necessarily correspond to a selected test nodeid.

UTC timestamps support correlation with Actions. Command, lock-wait, startup,
collection and post-test intervals use `time.perf_counter` on the measured host,
so host clock corrections cannot change elapsed costs. Post-test time starts at
the final worker phase report. The wall-clock difference from monotonic command
time is recorded separately. Missing monotonic observations leave elapsed values
unavailable and prevent a successful baseline; UTC subtraction is not a fallback.

Phase totals are **summed elapsed time across workers**, not CPU time or job wall
time. Startup includes Python/spin/pytest before plugin import; worker collection
is session start to collection completion; timestamps and the controller's final
worker-collection notification expose scheduling/startup differences. Post-test
time is the last worker phase report to command exit. Fixture setup counts cover actual
executions after dependency resolution, including errors; they exclude fixture
finalizers, which remain in test teardown. Fixture setup is contained in test
setup and must not be added to it. Shared fixture setup is attributed to its
scope node, not duplicated over every consumer.

RSS is the largest **individual pytest controller/worker** high-water RSS in Linux
KiB. It excludes test subprocesses and is not a simultaneous process-tree peak or
an estimate of aggregate memory needs. Event serialization/flush time and report
generation time are recorded separately; event write time is only a lower bound
on instrumentation overhead. Assess total overhead with matched, alternating
instrumented/uninstrumented small-suite runs under the same lock and environment;
retain all commands, samples, and unsuccessful attempts. Do not infer full-suite
overhead from a startup-dominated sample.

## Actions attempts

Each attempt uploads `cpu-unit-<run>-<attempt>` and publishes `summary.md` even after a test failure.
For complete runner and post-job times, fetch the measurements after the workflow finishes.

```bash
.venv/bin/python -m scripts.ci_metrics fetch-actions --repo Motoki0705/tennis-lab \
  --run-id 39767861734 --output /absolute/new/actions
.venv/bin/python -m scripts.ci_metrics actions --input /absolute/new/actions/actions-raw.json \
  --output /absolute/new/actions
```

`fetch-actions` uses read-only `gh api` requests, fetching every attempt and every
page of that attempt's jobs. `--attempt` requests one provisional snapshot.
Retrieval can succeed while timestamps remain incomplete; inspect the summary's
`complete_measurement` and `successful_observed_checks`. `actions` exits 2 for
missing/incomplete data. Its input is an array of `{run, jobs}` records containing
unmodified attempt-specific REST fields; optional `requested_at`, `cache_condition`,
and provenance may be retained. Duplicate attempts are rejected. A missing earlier
attempt is listed and prevents a cumulative all-attempt runner total.

Queue accounting separates attempt dispatch to first job and job creation to job
start. For attempt 1, the origin is `created_at`; for retries, exact request time
is usually unavailable, so `run_started_at` is explicitly labelled a proxy.
Provide `requested_at` only when independently observed. Check completion is from
that origin to completion of all named observed checks (`--check Python`, repeat
for several). It is reported separately from the **sum of every job's runner
time**, including failed/cancelled attempts and other concurrent jobs.

Step categories distinguish checkout, uv/cache/install, apt, lint, pytest, post,
and other setup/measurement work. Raw step timestamps and conclusions are kept.
Missing timestamps yield unavailable totals with explicit issues; they are not
zero-duration successes. Skipped steps retain the skipped conclusion.

Median and p95 use successful complete attempts only, with `n` and the nearest-rank
formula `sorted[ceil(0.95*n)-1]`. For `n < 20`, p95 is labelled reference only.
Outcome counts and runner totals still include failures/cancellations. Mixed
revisions, runners, cache states or inventories are descriptive observations,
never before/after evidence. No retry is silently substituted for an earlier run.

## Comparison contract

For scheduling comparisons, hold source, collected inventory, runner image/CPU/RAM,
dependencies, worker/thread counts, cache state, and load conditions fixed. For
test consolidation, inventories intentionally differ: retain an explicit mapping
from removed cases to the surviving defect/boundary contracts, plus initialization,
fixture/CLI counts and setup/call/teardown time. Costs may overlap and do not by
themselves estimate job-wall savings. Keep the complete CPU execution path above.

The measured candidate decisions and baseline evidence are in
[baseline.md](baseline.md). They are historical observations, not selection rules.

The implementation uses [pytest hooks](https://docs.pytest.org/en/stable/reference/reference.html#hooks),
[Actions attempt APIs](https://docs.github.com/en/rest/actions/workflow-runs#get-a-workflow-run-attempt),
and [`setup-uv` cache outputs](https://github.com/astral-sh/setup-uv#outputs).
