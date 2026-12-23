---
name: training-queue
description: Use this skill to enqueue training or experiment commands in a file-backed FIFO queue with logical half/all GPU reservations shared across workers and CUDA CI.
---

# Training Queue

Local D:/E: placement, hydration and retention follow
[storage-tier](../../ops/storage_tier/README.md). Records, locks, process
ownership and history retention: [internals](reference/internals.md).

## When to use

Use this when training runs (or other long GPU commands) must share one GPU.
Jobs declare `half` (one of two logical slots) or `all` (the complete logical
capacity). Up to two `half` jobs can overlap. `all` jobs remain exclusive.

`half` is only a scheduling declaration. The queue never changes
`CUDA_VISIBLE_DEVICES`, configures no MIG and sets no VRAM limit. The caller
must ensure that two overlapping jobs fit on the shared GPU.

## What a job runs

`scripts/training_queue.sh` is the entry point. From every worktree it uses the
one queue of the main checkout, `.training_queue/`. Anywhere else it needs
`TRAINING_QUEUE_DIR`; without it the command fails and creates nothing.

A job runs in the directory where `add` was called, so call it from the root of
the worktree with the intended code. Code and configuration are read when the
job starts, not when it is added: leave that worktree unchanged until the job
has ended. If the directory is gone by then, the job fails without running.

A job does not get the environment of the shell that added it. Put variables
such as `PYTORCH_CUDA_ALLOC_CONF=...` inside the command string.

## Reserving a place in the queue

Once the command and budget are agreed, append the job to the shared FIFO even
when the GPU is busy. Before the single `add`, check the run specification,
budget, idempotency key, current service status, existing jobs and the approved
checkout. Record the returned job ID and check the result.
A subagent prepares the specification and returns it; the conversation that
owns the work performs the `add`. Never start a separate queue in the checkout.
Only that conversation or the service operator manages `start` and `serve`:
processes started by a subagent or an agent runner can be stopped with it,
together with the queue and training they launched.

Give delegated production training and full measurement jobs an
`--estimate-seconds` value. Short smoke runs, existing automated callers, and
manual submissions may omit it. For a delegated job, use a stable idempotency
key and return the `.job` ID from `queued:` with the [worker report](../../../AGENTS.md#学習の実行).

## Subcommands

```bash
Q=.agents/skills/training-queue/scripts/training_queue.sh

# Enqueue. AI callers MUST declare --provider and --session (so the run is
# attributable in the knowledge graph). --issue is recommended. Humans
# launching by hand may omit them.
bash "$Q" add "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m src.tasks.plcs.scripts.train data=... model=... loss=..." \
    --name exp_a --provider claude --session "$CLAUDE_CODE_SESSION_ID" --issue 525 \
    --resource half --estimate-seconds 3600 --prune-ckpt

# Observe.
bash "$Q" wait <job-file>            # until it ends; the exit code tells the result
bash "$Q" status                     # worker, counts, active and latest jobs
bash "$Q" list                       # every job that is still retained
bash "$Q" list --include-expired     # also expired and inconsistent records
bash "$Q" status --schedule          # with estimated start and end times

# Change.
bash "$Q" set-estimate <job-file> 5400   # revised total run time in seconds
bash "$Q" cancel <job-file>              # queued, waiting or running
bash "$Q" clear                          # drop pending (not-yet-started) jobs

# Worker.
bash "$Q" start --idle-timeout 86400
bash "$Q" stop                       # exit after currently active jobs finish

# Clean up.
bash "$Q" prune-repro                # list large outputs of old jobs
bash "$Q" resolve <job-file> <state> # settle an inconsistent record
```

Options of `add`:

- `--resource half|all`: `all` is the default. Another value is an error. A
  blocked FIFO head is never bypassed by later jobs.
- `--preflight "<command>"`: run this check first, in the same directory and
  without a GPU. If it fails, or takes more than 120 seconds
  (`TRAINING_QUEUE_PREFLIGHT_SECONDS`), nothing is queued. For a Hydra entry
  point, repeat the command with `--cfg all --resolve`: this finds a misspelled
  option or a refused output path before the job waits for its turn. `--cfg job`
  does not resolve the output path. Bash syntax errors are always rejected.
- `--after <job-file>`: start only after that job is done; repeatable. If it
  fails or is cancelled, this job is cancelled too. It keeps its place in the
  FIFO, so later jobs also wait until it starts.
- `--estimate-seconds N`: see
  [the schedule](#estimating-and-observing-the-schedule).
- `--idempotency-key KEY`: see
  [resumable registration](#resumable-registration).
- `--prune-ckpt`: see [checkpoints](#checkpoints-and-predictions).

After GPU admission, the worker checks
[physical D: capacity](../../ops/d_capacity/README.md) before starting the
command. A refusal leaves the job at the head of the queue with
`wait=d-capacity` until there is space.

## Waiting for a result

`wait <job-file> [--timeout SECONDS]` follows one job and prints its state, exit
code, reason and, after a failure, the end of its log. Run it in the background
instead of polling `status`.

| Exit code | Meaning |
|---|---|
| 0 | the job is done |
| 3 | it failed |
| 4 | it was cancelled |
| 5 | it had not ended after `--timeout` |
| 6 | it cannot progress: the worker is stopped or paused, or the job lost its processes |
| 1, 2 | `wait` itself failed, for example because the job is unknown |

A job that fails before its command runs has exit code 97 and a reason that
begins with `not started:`, for example because its directory is missing or its
code could not be recorded. `wait` and `list --include-expired` still show the
exit code and the reason after the log has expired. Python callers use
`follow_job` in `src/utils/training_queue.py`.

## Running the worker

One worker runs per queue. `add`, `status` and `wait` warn when pending jobs
have none, and print the command that starts one.

- `start` runs it in the background. It exits after the queue has been empty for
  `--idle-timeout` seconds, 30 by default. `--after-pid PID` first waits for a
  run outside the queue.
- `serve` is the same worker in the foreground, for systemd and other
  supervisors.
- `stop` lets active jobs finish and leaves pending jobs for the next worker.

### Resident service

A person can keep a worker running across restarts of WSL with
[`tl ops`](../../ops/ops_control/README.md):

```bash
tl ops install training-queue
tl ops on training-queue
tl ops logs training-queue --follow
```

While a worker from `start` is running, the service retries every 30 seconds.
Its jobs do not see variables from `~/.bashrc`. `tl ops off training-queue`
ends running jobs as failed: to let them finish, use `stop` first and wait until
`status` shows a stopped worker. The service then stays stopped until
`tl ops on training-queue` or the next restart of WSL.

## Estimating and observing the schedule

`--estimate-seconds N` takes a positive integer for the total time from launch
through execution and teardown. Queue wait is measured separately. To revise
that total while the job is queued or running, use `set-estimate <job-file> N`.
The job keeps its FIFO position.

`list --schedule` and `status --schedule` show, for queued and running jobs, the
Issue, FIFO position, elapsed wait, estimate, start and end in UTC. Only the
start of a running job is measured. Where a time cannot be known, the output
says `unknown` and gives the reason, such as a missing estimate or a stopped
worker. Other queues and CUDA CI can change the schedule between observations.

## Resumable registration

Automated campaigns should pass `add --idempotency-key KEY`. Use a stable key
for one logical attempt, for example `campaign/task/clip/attempt-1`: 1–256 ASCII
characters (`A-Z`, `a-z`, `0-9`, `.`, `_`, `:`, `/`, `+`, `-`), the first one a
letter or digit.

The same key and request return the original `queued: <job>.job` response, also
when that job is running, has ended or has expired. After an interrupted `add`,
repeat the same request. A changed request with the same key is an error; every
option except `--preflight` belongs to the request, with the initial estimate.
To retry a failed job deliberately, use a new key. Without the option, every
call adds a job.

## Reproducibility bundle

Before the command starts, the queue records the job's code and command in
`.training_queue/repro/<jobid>/`. A job that cannot be recorded fails without
running.

- `run.json`: command, directory, provider, session, issue, resource, commit,
  branch.
- `uncommitted.patch`: all changes to tracked files, including binary ones.
- `untracked.tar.gz`: untracked files up to 2 MiB each and 10 MiB together.
  `untracked.json` lists them, and those left out: larger files, names that look
  like credentials, nested repositories. Ignored files such as `data/` and
  `outputs/` are not listed.
- `repro.sh`: restores the run.

A directory outside Git is allowed; then only the command is recorded.

### Restoring a run

```bash
bash .training_queue/repro/<jobid>/repro.sh
```

This creates a worktree `.claude/worktrees/repro-<name>-<id>` with exactly the
recorded code and leaves every other checkout alone.
[Initialize its shared inputs](../../ops/storage_tier/README.md#worktrees-and-service),
then queue the command at the end of `repro.sh` from there. `--run` runs it
directly, outside the queue. Remove the worktree afterwards with
`git worktree remove --force <path>`: the restored changes count as unsaved
work, which the automatic expiration keeps.

Older records, without `untracked.json`, have a `repro.sh` that switches the
checkout it was made in to another commit. Do not run it. Create a worktree at
the `commit` of `run.json` and apply `uncommitted.patch` there.

### Checkpoints and predictions

The job gets `TENNIS_RUN_ID` and `TENNIS_REPRO_DIR` in its environment. The
training Lightning module writes test-split results to
`$TENNIS_REPRO_DIR/predictions/{pred_test.npz, metrics.json}`, with the tested
weights named in `test_weights.json` beside them, so metrics can be
recomputed after the checkpoints are gone.

`--prune-ckpt` deletes the `*.ckpt` files of a successful run, in the directory
that the runner wrote to `$TENNIS_REPRO_DIR/output_dir.txt`. It does so only
when the same bundle holds a verified `predictions/pred_test.npz`. In every
other case it keeps the checkpoints. It never changes the result of the job.

### Registering the result

Register a finished run with the **knowledge-control** skill. It copies the
record and small metric summaries into `knowledge/runs/<run-id>/`. Predictions
and untracked files stay in the bundle, because `knowledge/` is public.

```bash
.venv/bin/python .agents/skills/knowledge-control/scripts/kg_register.py <job-name> \
    --task plcs --issue 525 --provider claude
```

`--provider` and `--session` make the run attributable. How to find your own
session id: [Claude Code](reference/claude.md), [Codex](reference/codex.md),
[Gemini](reference/gemini.md).

### Removing large outputs

Bundles are kept without a time limit. `prune-repro` lists files over 1 MiB in
bundles that hold at least 50 MiB of them (`--min-size`) and are older than 30
days (`--older-than`). `--delete` deletes them, and first records their paths,
sizes and SHA-256 in `pruned.json`. The files that restore a run always stay.
The list keeps, with the reason:

- active jobs, and runs named in `knowledge/` of any worktree;
- runs whose checkpoints are gone or cannot be located, because the predictions
  may be the last copy. After checking such a run, select it with
  `--job <jobid>`.
