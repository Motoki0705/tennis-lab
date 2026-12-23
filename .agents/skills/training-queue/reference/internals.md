# Training queue internals

For changing the queue or reading its files. Daily use: [SKILL.md](../SKILL.md).

## Files

| File | Role |
|---|---|
| `scripts/training_queue.sh` | entry point, worker, and one wrapper process per job |
| `scripts/queue_history.py` | names, order, completion records, retention |
| `scripts/queue_view.py` | `status`, `list`, the schedule and `wait` |
| `scripts/queue_repro.py` | the record of a run, `repro.sh` and `prune-repro` |
| `scripts/prune_ckpts.py` | `--prune-ckpt` |
| `src/utils/training_queue.py` | identities, job observation and forecasts; also for other modules |
| [`d_capacity.py`](../../../ops/lib/d_capacity.py) | the check of physical D:, shared with the operations tools |

The Python files use only the standard library and run with `python3 -B`. A copy
therefore works without a checkout, a venv or write access to its directory.

Below the queue directory:

| Path | Content |
|---|---|
| `jobs/`, `running/`, `done/`, `failed/`, `cancelled/` | one `.job` file per job; its directory is its phase |
| `logs/<id>.log` | output of the job. If it did not succeed, the queue adds an optional line `[queue] <reason>` and `exit_code=N` |
| `state/<id>.state`, `.owner`, `.timing` | slot, PIDs and wait reason; the wrapper process; start and estimates |
| `repro/<id>/` | the record and outputs of a run |
| `cancel-requests/`, `control/external-acks/`, `stop` | requests to a wrapper or to the worker |
| `control/completions/<id>.json` | how the job ended |
| `control/registrations/` | receipts and locks of idempotency keys |
| `control/history.lock`, `control/history.notice` | serializes maintenance; what it last reported |
| `worker.pid`, `worker.lock`, `control/worker.protocol`, `control/worker.admission` | the running worker |

## Names and order

A job ID is the immutable stem
`0-<19-digit reversed epoch-nanoseconds>_<YYYY-MM-DDTHH-MM-SS-nnnnnnnnnZ>_<PID>_<name>`,
used for all files of the job. The reversed value is
`9999999999999999999 - registration_epoch_ns`, so explorers that sort by name
show the latest job first. Nanoseconds and PID distinguish simultaneous
registrations.

The FIFO sorts by the recovered registration time, and by the filename when two
are equal. Older jobs begin with the epoch time itself and keep their names.
With `--after`, a new job is never named earlier than its prerequisites, even if
the clock was set back.

## Registration

The syntax check, the prerequisites and the preflight come first. Then the
complete job file is written beside the queue and renamed into `jobs/`, so that
several agents can add jobs at the same time.

With an idempotency key, a receipt with the hashes of the key and the request is
written before that rename. A repeated request publishes the staged file or
returns the existing job. Missing or corrupt history is an error, never a reason
to add the job again. `clear` moves pending jobs with a key or an estimate to
`cancelled/` and deletes the others.

`add` looks for a worker only after publishing its job. An idle worker withdraws
its PID before it looks at `jobs/` for the last time. One of them always notices
the other, and no job stays behind without a warning.

## Starting a job

The worker starts a wrapper for the first job of the FIFO, and considers the
next job only when the first has left `jobs/`; the jobs behind it show
`wait=fifo`. Before the command runs, the wrapper goes through these steps:

| Step | `wait=` meanwhile | If it cannot continue |
|---|---|---|
| read the resource | | failed, `invalid-resource` |
| enter the job's directory | | failed, `missing-directory` |
| open the GPU locks | | failed, `lock-namespace` |
| wait for the jobs of `--after` | `dependency` | cancelled, `prerequisite` |
| take a GPU slot | `admission-gate`, `slot-capacity`, `main-shared-lock`, `main-exclusive-lock` | waits |
| check D: capacity | `d-capacity` | releases the GPU; another attempt every 3 seconds |
| record the start and the run | | failed, exit code 97 |

The job file contains the `cd` and the recording as well, each with an exit on
failure. The conditions therefore also hold with a worker of another version.

A waiting loop looks again after 50 ms and then ever later, up to one second. A
worker that waits uses about 0.01 of a CPU core.

## GPU locks

The main lock is resolved in this order:

1. `TRAINING_QUEUE_LOCK_FILE`;
2. the production namespace `/var/lib/tennis-lab-actions/gpu.lock`, if all four
   files are provisioned. A partial, symlinked or unwritable namespace is an
   error and is neither repaired nor bypassed;
3. `.training_queue/gpu.lock` of the main checkout;
4. outside Git, `gpu.lock` in the queue directory.

`.gate`, `.slot-0` and `.slot-1` lie beside it. `half` takes the main lock
shared and one slot exclusively. `all` and raw CUDA CI take the main lock
exclusively. Queues with the same namespace share the capacity. The worker
resolves the namespace once, passes it to every wrapper and publishes it in
`control/worker.admission`.

## Process ownership

Every command runs in a session of its own. Its wrapper is the only owner of the
session and of the GPU locks, for `start`, `serve` and systemd alike. A session
can have several process groups: `timeout` and job control give their commands
new ones.

- On cancellation, or when the worker is terminated, the wrapper publishes
  `state=terminating`, sends TERM to every group of the session, waits 15 seconds
  and sends KILL. The same happens to background processes that are left when the
  command ends. It publishes the end and releases the GPU only when no process of
  the session is left. Until then the state shows `wait=process-group-teardown`.
- A process that cannot be killed keeps the job in `terminating` and the GPU
  reserved. This is intended.
- Processes that leave the session, such as daemons and `setsid` children, are
  not supported.
- A job added with `--require-external-teardown-ack` also waits, with
  `wait=external-teardown`, for the caller to confirm in
  `$TRAINING_QUEUE_EXTERNAL_TEARDOWN_ACK` that its container has stopped.

## Observing a job

The completion record is the only proof that a job has ended. `observe_job` in
`src/utils/training_queue.py` reads one job, and `follow_job` follows it until
that record exists; `wait` and the Python callers share them. They report a
problem when it has lasted 10 seconds, because a restart of the worker or the
publication of a record looks the same for a moment:

- no worker is going to start the queued job;
- the running job has lost its owner. It counts as ended without a record only
  if its processes are proven gone: the command had not been released, the host
  has restarted since, or its session has no live member.

## Completion records

`control/completions/<id>.json`, version 1:

| Field | Content |
|---|---|
| `job`, `state` | the ID and `done`, `failed` or `cancelled` |
| `finished_at_ns`, `time_source` | end time; `null` with `legacy-observed` when it is unknown |
| `retention_started_at_ns`, `expired_at_ns` | start of the retention period; present once the history has been collected |
| `outcome` | `exit_code`, `reason` and `log_tail`: the last 20 lines, at most 4 KiB, of a failed job |
| `timing` | `started_at_ns`, `initial_estimate_seconds`, `estimate_at_start_seconds` and `updates` |
| `resolved` | the contradictory records, if a person settled the job |

Missing fields are unknown values of older records. Elapsed seconds are
`(finished_at_ns - started_at_ns) / 10⁹`.

## Retention

Seven days after the end of a job, the queue deletes its `.job` file, log and
state files, and keeps the completion record, the registration and `repro/`.
`add`, `status`, `list` and the other commands do this first, except `wait` and
`prune-repro`. A worker does it once a minute. The end time comes from the
completion record, never from file times. Jobs from before these records are
kept for seven days from their first observation.

`expired_at_ns` is written before anything is deleted, so an interrupted
collection continues with the next command. A repeated registration and `cancel`
still answer for an expired job, and `list --include-expired` shows it. Callers
use `read_completion` to tell intended expiry from missing history.

Queued, running and still owned jobs are never collected. A symlink or special
file in place of a history file stops the command.

### Inconsistent records

Records of one job that contradict each other are kept unchanged, and other jobs
are not affected. The same applies to logs without any other trace of a job.
Maintenance reports them when their set changes; `status` counts them and
`list --include-expired` gives the reasons.

`resolve <job-file> done|failed|cancelled` settles a job after a person has
found out what happened. The state must be the directory that holds the `.job`
file. The contradictory records move into the completion record and the
retention period starts. A job that is still active is refused.

## Updating

git-sync updates the main checkout, and
[`install_queue_bundle.sh`](../../../../scripts/github_actions/install_queue_bundle.sh)
the copy for the CI queue. `install_queue_bundle.sh --check <directory>` tells
whether that copy matches the checkout.

- A running worker keeps the program it started with, but runs the installed
  wrapper and helpers for each job. Both combinations of versions work, and so
  do job files of earlier versions. New worker behavior needs a restart: `stop`,
  then `start`.
- Files are replaced one by one. While the shared module and a helper differ,
  jobs still start and publish their end; everything else stops with
  `queue runtime version mismatch`.
- `add` refuses a worker without `<PID> reverse-name-v1` in
  `control/worker.protocol`. Estimates also need its declaration in
  `control/worker.admission`.

## Schedule

The forecast places pending jobs in FIFO order on the slots released by running
jobs, and behind their prerequisites. A time is `unknown`, with a reason, when
it depends on a missing estimate or start, an overrun, teardown, D: capacity, a
worker that is stopped or waits for `--after-pid`, or a GPU lock held outside
this queue. The observer tests the locks without waiting. It trusts them only
when the worker declares the same namespace.
