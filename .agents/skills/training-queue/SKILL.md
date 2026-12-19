---
name: training-queue
description: Use this skill to enqueue training or experiment commands in a file-backed FIFO queue with logical half/all GPU reservations shared across workers and CUDA CI.
---

# Training Queue

Local D:/E: placement, hydration and retention follow [storage-tier](../../ops/storage_tier/README.md).

## When to use

Use this when training runs (or other long GPU commands) must share one GPU.
Jobs declare `half` (one of two logical slots) or `all` (the complete logical
capacity). Up to two `half` jobs can overlap. `all` jobs remain exclusive.

## Script

`scripts/training_queue.sh` — the bash entry point. Its stdlib-only
`scripts/queue_history.py` helper shares identity/history readers with
`src/utils/training_queue.py` and runs with `python3 -B`. Keep these files together
in a checkout. For the standalone Actions runner, the installer uses
`scripts/github_actions/install_queue_bundle.sh` to copy the complete runtime,
including the same shared module, into its bin directory. No repository checkout,
venv, third-party Python packages or writes to the installed runtime are required
for history maintenance. State lives
under `$TRAINING_QUEUE_DIR` (default `.training_queue/` in the current
directory): `jobs/` (pending), `running/`, `done/`, `failed/`, `cancelled/`,
`logs/`, `worker.pid`, `worker.log`.

Always run it from the repository root so queued commands inherit the right CWD
(the enqueue CWD is recorded in each job and restored at run time).

## Reserving a place in the queue

Once the command and budget are agreed, append the job to the shared FIFO even
when the GPU is busy. Follow the shared handoff in `lead guide --workers`.
The Codex worker prepares the run specification, budget and idempotency key.
The lead verifies these, the current service status, existing jobs and
the approved checkout. For a shared queue outside the worker's write scope,
the lead performs the single authorized `add`, records the returned job ID,
checks the result and returns the evidence to the worker for analysis.
Never start a separate queue in the checkout. Only the lead or service
operator manages `start` and `serve`. The agent runner reaps a worker's
descendants at the end of its turn, which would also stop a queue and training
launched by that worker.

Give delegated production training and full measurement jobs an
`--estimate-seconds` value. Short smoke runs, existing automated callers, and
manual submissions may omit it. For a delegated job, use a stable idempotency
key and return the `.job` ID from `queued:` with the [worker report](../../../AGENTS.md#学習の実行).

Publication is atomic with unique nanosecond+PID job ids, so multiple agents can
add concurrently; a single worker consumes them in registration order. History
maintenance uses a short queue-wide lock. Keyed registration also uses a per-key
lock; unrelated keys remain independent after maintenance.

## Subcommands

```bash
Q=.agents/skills/training-queue/scripts/training_queue.sh

# 1. Enqueue jobs (strict FIFO within each queue; safe for concurrent callers).
#    AI callers MUST declare --provider and --session (so the run is
#    attributable in the knowledge graph). --issue is recommended. Humans
#    launching by hand may omit them.
bash "$Q" add "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.tasks.plcs.scripts.train data=... model=... loss=..." \
    --name exp_a --provider claude --session "$CLAUDE_CODE_SESSION_ID" --issue 525 \
    --resource half --estimate-seconds 3600 --prune-ckpt
bash "$Q" add "python -m src.tasks.plcs.scripts.train ..." --name exp_b

# 2. Start the worker. --after-pid makes it wait for a native first run to
#    finish before draining the queue. --idle-timeout S (default 30) is how long
#    it polls for late additions once the queue is empty before exiting.
bash "$Q" start --after-pid 12345
bash "$Q" start                       # start immediately

# Supervisors such as systemd use the foreground entry point instead.
bash "$Q" serve --idle-timeout 2147483647

# 3. Observe / control.
bash "$Q" status      # worker state + queued/running/done/failed counts
bash "$Q" list        # all jobs with resource/slot/PID/state/wait fields
bash "$Q" status --schedule  # counts and estimated start/end times
bash "$Q" list --schedule    # estimated start/end times for active jobs
bash "$Q" set-estimate <job-file> 5400  # revised total run time in seconds
bash "$Q" list --include-expired  # also show expired/retained diagnostic records
bash "$Q" cancel <job-file>  # cancel queued/waiting or request running teardown
bash "$Q" stop        # exit after currently active jobs finish
bash "$Q" clear       # drop pending (not-yet-started) jobs
```

`--resource` accepts exactly `half` or `all`; an unknown value or missing value
is an error. Omission defaults to `all`, as do legacy job files without a
resource header. A blocked FIFO head is never bypassed by later local jobs.

After GPU admission, the worker checks [physical D: capacity](../../ops/d_capacity/README.md)
before starting the command. A refusal leaves the FIFO head in `jobs/`, shows
`wait=d-capacity` in `list` and records the reason in the worker log. The worker
rechecks capacity without holding the GPU locks for that job. The CI queue uses
the watchdog's published verdict.

## Estimating and observing the schedule

`--estimate-seconds N` takes a positive integer for the total time from launch
through execution and teardown. Queue wait is measured separately. To revise
that total while the job is queued or running, use `set-estimate <job-file> N`.
The job keeps its FIFO position. Every update records its value and timestamp.

`list --schedule` and `status --schedule` show an observation time (`as_of`),
the Issue, FIFO position, resource, elapsed wait and the current estimate for
queued and running jobs. Times use UTC. The start of a running job is measured
at launch. Future starts and releases are estimates for the current local FIFO.
Pending jobs retain their place while waiting. The output gives `unknown` and a
reason when a time depends on missing estimates or start times, a duration
overrun, teardown, D: capacity, a stopped or delayed worker, or shared GPU locks
unaccounted for by the local queue. The worker publishes its resolved GPU lock
path in `control/worker.admission` and passes it to every wrapper it starts.
The observer verifies the live worker's declaration and checks that its own
namespace resolves to the same path. Missing or different paths give an
`unknown` start. The schedule checks existing locks one at a time without
waiting. Other queues and CUDA CI can change the schedule between observations.

## Resumable registration

Automated campaigns should pass `add --idempotency-key KEY`. Use a stable key
for one logical attempt, for example `campaign/task/clip/attempt-1`. A key is
1–256 ASCII identifier characters (`A-Z`, `a-z`, `0-9`, `.`, `_`, `:`, `/`, `+`,
`-`) and starts with a letter or digit. It is hashed before use as a filename.

The same key and request return the original `queued: <job>.job` response,
including when that job is running, done, failed, or cancelled. Command, CWD,
name, provider, session, issue, resource, initial estimate and execution flags
must all match. Use the initial request for a retry after `set-estimate`.
Inspect `list` for the current status of a repeated registration. To deliberately
retry a failed job, use a new attempt key. Omitting the option retains independent
registration on every call.

A private registration record is written before publishing the complete job.
After an interrupted `add`, retry the same request: it either publishes the
original staged job or returns its existing identity. Missing or corrupt
history fails explicitly instead of re-enqueuing. Keep `control/registrations`
and `control/completions` for as long as campaign retries are possible; terminal
job files can expire under the policy below. `clear` moves pending keyed or
estimated jobs to `cancelled/`, preserving this history. Keyless jobs without an
estimate are removed. These recovery guarantees apply to process interruption.

## Filenames and automatic history retention

New jobs use the immutable stem
`0-<19-digit reversed epoch-nanoseconds>_<YYYY-MM-DDTHH-MM-SS-nnnnnnnnnZ>_<PID>_<name>`.
The reversed value is `9999999999999999999 - registration_epoch_ns`; the UTC
date and sanitized job name remain readable. Name-ascending explorers therefore
put newer registrations first without changing VS Code settings. Nanoseconds and
PID distinguish simultaneous registrations. This stem is the job/run identity
used unchanged by `.job`, `.log`, state, acknowledgement and repro paths, even
after lifecycle moves. FIFO admission and the pending CLI list explicitly sort
by the recovered registration timestamp, including legacy numeric prefixes;
they do not use the display order. Equal timestamps use the filename as a
stable tie break.

Deploy the standalone runtime with the bundle installer, which replaces files
atomically and publishes the shared reader before the helper and the bash
entry point. Let an existing worker finish before starting the updated worker.
A live worker needs `PID reverse-name-v1` in `control/worker.protocol` for
`add`. For `add --estimate-seconds` and `set-estimate`, it also needs a
`control/worker.admission` record that identifies the current process and
advertises timing record version 1. A caller can add ordinary jobs while an
older worker that supports `reverse-name-v1` drains.

During a mixed helper and shared-reader upgrade, the helper can publish the
verified terminal state and time using the original completion format. It
defers collection until the timing reader is available. Collection then copies
any timing data from the terminal job header and sidecar into the completion
record before deleting them. This also covers completion records written by
older callers. An initial estimate whose original job header has already
expired stays unknown.

On entry to `add`, `set-estimate`, `start`, `serve`, `status`, `list`, `cancel`, `stop` and `clear`,
the queue automatically collects history **strictly more than 7 × 24 hours after
completion**. A worker also checks once per minute while it is in use (a blocked
admission is checked on the next loop). There is no timer while the queue is
unused. A terminal publication after verified process/external teardown records
the epoch nanosecond end time in `control/completions/<stem>.json`. Registration
time, job mtime, log mtime and repro capture time never determine retention.

Each sweep scans the relevant directories once and checks entry types. Already
collected completion records do not cause probes of absent per-job paths or
repeated deletion attempts. Their contents are still validated; any matching
file that reappears is inspected again under the same retention and protection
rules.

Collection removes the matching `logs/<stem>.log`, terminal `.job` in `done/`,
`failed/` or `cancelled/`, `state/<stem>.state` / `.owner` / `.timing`, cancellation request
and external acknowledgement. Queued, waiting, running, terminating, ambiguous
or still-owned jobs are protected, including their logs. Per-job inconsistencies
retain that job's files and records unchanged: conflicting terminal state,
directory/completion disagreement, malformed state/owner/completion records,
missing terminal history without an expiry marker (even before its deadline),
and duplicate terminal directories. A one-line stderr diagnostic gives the count
and inspection command; other jobs' maintenance and the requested command continue.
Logs without terminal evidence are also retained and reported. To inspect both,
run `bash "$Q" list --include-expired` and find `history=inconsistent` or
`history=orphaned`: these extra rows include the job ID, terminal directories and
reason, including jobs with no remaining terminal file. Correct the underlying
records only after establishing the actual lifecycle; automatic maintenance does
not repair them or authorize a rerun. Unsafe filesystem structure, such as a
symlinked control directory or any non-regular history/deletion path, still fails
the command explicitly, even if that job also has corrupt records. `worker.log`,
`repro/`, checkpoints and UI request/result files are
outside this collection policy.

**Existing data:** files are not renamed, so saved job IDs, embedded environment
variables and consumer paths remain valid. Legacy terminal entries without an
end time get a `time_source=legacy-observed` record with `finished_at_ns=null`
and a full seven-day grace period starting at their first safe observation.
Repeated uses preserve that start time. New filenames sort before ordinary
legacy epoch-prefixed filenames; legacy entries keep their existing display
order until collected. A nonterminal state or live wrapper prevents even this
migration. Unknown end times are never backdated from file metadata.

The small completion record keeps `job`, original terminal `state`,
`finished_at_ns`, `retention_started_at_ns`, `time_source` and, once collection
is authorized, `expired_at_ns` (`version=1`). When timing data exists, its
`timing` object keeps `started_at_ns`, `initial_estimate_seconds`,
`estimate_at_start_seconds`, and an ordered list of `updates` containing
`updated_at_ns` and `estimate_seconds`. For a successful run with both
timestamps, divide `finished_at_ns - started_at_ns` by 10⁹ to get elapsed
seconds and compare it with either estimate. Count cancellations, prelaunch
failures, and failed executions separately. Missing timing and estimate fields
represent unknown values in older records.

The expiry marker is atomically
published before deleting large history files; interrupted deletion resumes
on the next use. These records and registration receipts/locks are retained.
The same key/request still returns the original `queued:` reply after expiry;
a changed request is rejected. `list` normally lists retained jobs, while
`list --include-expired` adds `history=expired wait=history-expired` records with
the original terminal state. `cancel` on an expired job returns that state.
Consumers use the shared read-only reader to distinguish intentional expiry
from missing/unknown history. Annotation still requires its own stage receipt
before reporting success; inference can recover a retained result; a log-only
knowledge import reports expiry and directs the caller to the retained repro
bundle. Knowledge references to queue logs have the same seven-day lifetime;
the repro bundle and metric summaries promoted to knowledge remain available, and
prediction arrays remain in the retained `repro/` bundle.

## Reproducibility bundle (auto-saved, issue #533)

When a queued job starts, the worker captures the git/repro state **in the job's
own CWD** (worktree-aware) into `$TRAINING_QUEUE_DIR/repro/<jobid>/`:

- `run.json` — name, command, provider, session, issue, resource, logical slot,
  commit, branch, remote, and cwd.
- `uncommitted.patch` — `git diff HEAD` (apply-able), plus `git_status.txt`.
- `repro.sh` — one-shot reproduction: cd repo → checkout commit → apply patch → run command.

The job also gets `TENNIS_RUN_ID` and `TENNIS_REPRO_DIR` in its environment. The
training **lightning module** writes test-split inference results to
`$TENNIS_REPRO_DIR/predictions/{pred_test.npz, metrics.json}` (so checkpoints can
be deleted and metrics still recomputed). This replaces keeping `*.ckpt` around.

`add --prune-ckpt` opts a job into post-run checkpoint deletion. After a
successful job, the runner-written `$TENNIS_REPRO_DIR/output_dir.txt` identifies
that run's checkpoint directory. The worker deletes only its `*.ckpt` files and
only when the same repro bundle contains a verified
`predictions/pred_test.npz`. Failed jobs, jobs without the flag, missing/invalid
prediction bundles, and missing pointers keep their checkpoints. Pruning is
non-fatal and never removes the prediction bundle.

After a run finishes, register it into the git-tracked knowledge graph with the
**knowledge-control** skill, which copies the repro bundle and small metric
summaries into `knowledge/runs/<run-id>/`. Prediction arrays are never copied;
they stay in `$TRAINING_QUEUE_DIR/repro/<jobid>/predictions/`:

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_register.py <job-name> \
    --task plcs --issue 525 --provider claude
```

### Declaring your provider + session id

`--provider`/`--session` make the run attributable. To find your own session id,
read the per-provider workflow under [`reference/`](./reference/):
`reference/claude.md`, `reference/codex.md`, `reference/gemini.md`.

## Notes

- Exactly one worker runs per queue directory (`start` refuses if one is already
  alive). Workers using the same lock namespace share capacity.
- `serve` holds the same singleton lock as `start` and is the supported
  foreground entry point for systemd or another process supervisor.
- The main capacity lock is resolved in this order: an explicit non-empty
  `TRAINING_QUEUE_LOCK_FILE`; the fully provisioned production namespace at
  `/var/lib/tennis-lab-actions/gpu.lock`; a lock under the Git common root's
  `.training_queue/` (shared by linked worktrees); or, outside Git, the queue's
  own `gpu.lock`. A partial, symlinked, non-regular, or unwritable production
  namespace is a configuration error and is never repaired or bypassed.
  `half` takes the main lock shared plus one exclusive derived slot; `all` and
  raw CUDA CI take it exclusive. Cooperating queues also use `.gate`, `.slot-0`,
  and `.slot-1` beside the main lock. Production installers provision all four
  as narrowly writable regular files.
- `status` and `list` show declaration, allocation slot, leader PID, owned PGID,
  lifecycle state, and any wait reason. The capacity marker says `logical-only`.
- Every admitted workload runs in a queue-created private session/process group.
  Its wrapper is the sole allocation and process owner. On worker TERM or a
  running cancellation it publishes nonterminal `state=terminating`, sends TERM
  to the verified PGID, waits exactly 15 seconds, escalates with KILL, proves no
  non-zombie member remains, reaps its direct leader, and then proves the kernel
  PGID absent before publishing a terminal state or releasing capacity.
  `wait=process-group-teardown` identifies this hold.
  `start`, foreground `serve`, MCP-started workers, and systemd all use this
  lifecycle; the worker PID/lock remains live until every wrapper finishes.
- `half` is only a scheduling declaration. The queue never changes
  `CUDA_VISIBLE_DEVICES`, never configures MIG, and does not enforce a VRAM hard
  cap. The caller must ensure that two overlapping jobs fit on the shared GPU.
- A job's exit code is appended to its log; non-zero moves it to `failed/`.
- `cancel` publishes cancellation intent atomically. A queued or capacity-waiting
  job moves to `cancelled/` without launching its command. A running job remains
  `terminating` and capacity-consuming until verified teardown, then moves to
  `cancelled/`.
- MCP queue jobs opt into a queue-derived acknowledgement below the private
  queue control directory. Their deterministic container must be stopped,
  escalated if needed, and observed non-running before an atomic regular-file
  acknowledgement is published. Missing or invalid acknowledgement is exposed
  as `wait=external-teardown` and retains capacity.
- The supported ordinary-workload boundary is descendants that remain in the
  queue-created PGID. Self-daemonizing processes, `setsid`/double-fork escapees,
  and work launched through arbitrary host daemons are unsupported. If an
  in-group uninterruptible task cannot be removed, the wrapper intentionally
  remains safely stuck in `terminating` with its locks held; it never reports a
  false terminal state or silently releases capacity.
- Put per-run env vars (e.g. `PYTORCH_CUDA_ALLOC_CONF=...`) inside the command string.
- This is a developer workflow tool under `.agents/skills/`; it is not a
  `src/**/scripts` script and intentionally does not use Hydra.
