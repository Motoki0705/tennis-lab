#!/usr/bin/env bash
# training_queue.sh — logical two-slot GPU queue for training runs
#
# A file-backed FIFO queue. Jobs declare either half (one logical slot) or all
# (the complete logical GPU). Two half jobs may overlap; all jobs and raw CI
# users of the main lock are exclusive. This is coordination only: it neither
# changes CUDA visibility nor configures MIG or a VRAM hard cap.
#
# Subcommands:
#   add "<command>" [--name NAME] [--resource half|all] [--prune-ckpt]
#                  [--idempotency-key KEY] [--estimate-seconds N]
#                  [--after JOB-FILE]... [--preflight "<command>"]
#                                   Enqueue a command (runs in the current CWD).
#                                   --after: start only once JOB-FILE is done; if
#                                   it does not succeed, cancel this job.
#                                   --preflight: first run this check here,
#                                   without a GPU; if it fails, add nothing.
#                                   --prune-ckpt: after the run succeeds, delete
#                                   its checkpoints iff the test-split
#                                   predictions were saved (issue #533).
#   wait <job-file> [--timeout S]   Wait until a job ends and show its result.
#                                   Exit code: 0 done, 3 failed, 4 cancelled,
#                                   5 timeout, 6 cannot progress (for example
#                                   the worker is stopped). 1 and 2 are errors
#                                   of this command, not results of the job.
#   start [--after-pid PID] [--idle-timeout S]
#                                   Launch the background worker (nohup-style).
#   serve [--after-pid PID] [--idle-timeout S]
#                                   Run the worker in the foreground (systemd).
#   status [--schedule]             Show worker state + queued/running/done jobs.
#   list [--include-expired] [--schedule]
#                                   List jobs with optional FIFO timing estimates.
#   set-estimate <job-file> N       Update the total estimated run time in seconds.
#   cancel <job-file>               Cancel one queued/waiting job idempotently.
#   resolve <job-file> <state>      Settle a job listed as history=inconsistent
#                                   as done, failed or cancelled.
#   prune-repro [--older-than DAYS] [--min-size MIB] [--job RUN]... [--delete]
#                                   List, or delete, large outputs of old jobs.
#   stop                            Stop after currently active jobs finish.
#   clear                           Remove all pending (not-yet-started) jobs.
#
# State dir: $TRAINING_QUEUE_DIR, or else .training_queue of the main checkout,
# from any of its worktrees.
# GPU locks: $TRAINING_QUEUE_LOCK_FILE plus derived .gate/.slot-0/.slot-1 files.
# Preflight limit: $TRAINING_QUEUE_PREFLIGHT_SECONDS (default: 120).
#
# Examples:
#   training_queue.sh add "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
#       python -m src.tasks.plcs.scripts.train ..." --name exp_a
#   training_queue.sh start --after-pid 12345   # wait for native run 12345 first
#   training_queue.sh status

set -uo pipefail

# Tests redirect only the production-namespace probe through this seam; normal
# callers either use the fixed system namespace or TRAINING_QUEUE_LOCK_FILE.
SYSTEM_GPU_LOCK_FILE="${TRAINING_QUEUE_SYSTEM_LOCK_FILE:-/var/lib/tennis-lab-actions/gpu.lock}"
GPU_LOCK_FILE=""
GPU_GATE_FILE=""
GPU_SLOT_0_FILE=""
GPU_SLOT_1_FILE=""
GPU_LOCK_NAMESPACE_KIND=""

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "$0")"
TERM_GRACE_SECONDS=15
CAPACITY_WAIT_STATUS=75
# Pause before starting the head of the queue again after it could not start.
RETRY_SECONDS=3
# Exit code of a job whose command was not run. The log then ends with a line
# `[queue] not started: <reason>`, which the completion record keeps.
NOT_STARTED_STATUS=97

_use_queue_dir() {
  QUEUE_DIR="$1"
  JOBS_DIR="$QUEUE_DIR/jobs"
  LOGS_DIR="$QUEUE_DIR/logs"
  DONE_DIR="$QUEUE_DIR/done"
  FAILED_DIR="$QUEUE_DIR/failed"
  RUNNING_DIR="$QUEUE_DIR/running"
  CANCELLED_DIR="$QUEUE_DIR/cancelled"
  REPRO_DIR="$QUEUE_DIR/repro"
  STATE_DIR="$QUEUE_DIR/state"
  CANCEL_REQUEST_DIR="$QUEUE_DIR/cancel-requests"
  CONTROL_DIR="$QUEUE_DIR/control"
  EXTERNAL_ACK_DIR="$CONTROL_DIR/external-acks"
  REGISTRATION_DIR="$CONTROL_DIR/registrations"
  COMPLETION_DIR="$CONTROL_DIR/completions"
  WORKER_PID_FILE="$QUEUE_DIR/worker.pid"
  WORKER_LOCK_FILE="$QUEUE_DIR/worker.lock"
  WORKER_PROTOCOL_FILE="$CONTROL_DIR/worker.protocol"
  WORKER_ADMISSION_FILE="$CONTROL_DIR/worker.admission"
  WORKER_LOG="$QUEUE_DIR/worker.log"
  STOP_FILE="$QUEUE_DIR/stop"
}

_main_checkout() {
  local common
  common="$(git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" || return 1
  printf '%s' "${common%/*}"
}

# All worktrees share the queue of their main checkout. Anywhere else a queue
# has to be named: a wrong guess would leave jobs where no worker looks.
_resolve_queue_dir() {
  local directory="${TRAINING_QUEUE_DIR:-}" script_checkout caller_checkout=""
  if [ -z "$directory" ]; then
    if ! script_checkout="$(_main_checkout "$SCRIPT_DIR")"; then
      echo "error: set TRAINING_QUEUE_DIR: $SCRIPT_PATH is outside a Git checkout" >&2
      return 2
    fi
    caller_checkout="$(_main_checkout "$PWD")" || true
    if [ "$caller_checkout" != "$script_checkout" ]; then
      echo "error: $PWD is not in a worktree of $script_checkout; change to one or set TRAINING_QUEUE_DIR" >&2
      return 2
    fi
    directory="$script_checkout/.training_queue"
  elif [[ "$directory" != /* ]]; then
    directory="$PWD/$directory"
  fi
  _use_queue_dir "$directory"
}

# Waiting loops look again after 50 ms, then ever later up to a limit of one
# second or $1 milliseconds. A quick change is noticed quickly, and a long wait
# costs next to nothing. Reset PAUSE_MS where a new wait begins.
PAUSE_MS=50
_pause() {
  local limit_ms="${1:-1000}" seconds
  printf -v seconds '%d.%03d' "$((PAUSE_MS / 1000))" "$((PAUSE_MS % 1000))"
  sleep "$seconds"
  PAUSE_MS=$((PAUSE_MS * 2 < limit_ms ? PAUSE_MS * 2 : limit_ms))
}

_ensure_dirs() {
  if [ -L "$CONTROL_DIR" ] || [ -L "$EXTERNAL_ACK_DIR" ] || [ -L "$REGISTRATION_DIR" ] || [ -L "$COMPLETION_DIR" ]; then
    echo "error: queue control directory must not be a symlink" >&2
    return 1
  fi
  mkdir -p \
    "$JOBS_DIR" "$LOGS_DIR" "$DONE_DIR" "$FAILED_DIR" "$RUNNING_DIR" \
    "$CANCELLED_DIR" "$REPRO_DIR" "$STATE_DIR" "$CANCEL_REQUEST_DIR" \
    "$EXTERNAL_ACK_DIR" "$REGISTRATION_DIR" "$COMPLETION_DIR" || return 1
  if [ ! -d "$CONTROL_DIR" ] || [ ! -d "$EXTERNAL_ACK_DIR" ] || [ ! -d "$REGISTRATION_DIR" ] \
    || ! chmod 0700 "$CONTROL_DIR" "$EXTERNAL_ACK_DIR" "$REGISTRATION_DIR" "$COMPLETION_DIR"; then
    echo "error: queue control directory must be private and owner-writable" >&2
    return 1
  fi
}

_validate_term_grace() {
  TERM_GRACE_SECONDS="${TRAINING_QUEUE_TEST_TERM_GRACE_SECONDS:-15}"
  if ! [[ "$TERM_GRACE_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: training queue TERM grace must be a positive integer (default: 15)" >&2
    return 1
  fi
}

_set_gpu_lock_namespace() {
  GPU_LOCK_FILE="$1"
  if [[ "$GPU_LOCK_FILE" != /* ]]; then
    GPU_LOCK_FILE="$PWD/$GPU_LOCK_FILE"
  fi
  GPU_GATE_FILE="$GPU_LOCK_FILE.gate"
  GPU_SLOT_0_FILE="$GPU_LOCK_FILE.slot-0"
  GPU_SLOT_1_FILE="$GPU_LOCK_FILE.slot-1"
  GPU_LOCK_NAMESPACE_KIND="$2"
}

_resolve_gpu_lock_namespace() {
  [ -n "$GPU_LOCK_FILE" ] && return 0

  if [ -n "${TRAINING_QUEUE_LOCK_FILE:-}" ]; then
    if [ "$TRAINING_QUEUE_LOCK_FILE" = "$SYSTEM_GPU_LOCK_FILE" ]; then
      _set_gpu_lock_namespace "$TRAINING_QUEUE_LOCK_FILE" system
    else
      _set_gpu_lock_namespace "$TRAINING_QUEUE_LOCK_FILE" explicit
    fi
    return 0
  fi

  local system_gate="${SYSTEM_GPU_LOCK_FILE}.gate"
  local system_slot_0="${SYSTEM_GPU_LOCK_FILE}.slot-0"
  local system_slot_1="${SYSTEM_GPU_LOCK_FILE}.slot-1"
  local system_parent path present=0 valid=0
  system_parent="$(dirname "$SYSTEM_GPU_LOCK_FILE")"
  if [ -L "$system_parent" ] || { [ -e "$system_parent" ] && { [ ! -d "$system_parent" ] || [ ! -x "$system_parent" ]; }; }; then
    echo "error: system GPU lock namespace directory is unsafe or unusable: $system_parent" >&2
    return 1
  fi
  for path in "$SYSTEM_GPU_LOCK_FILE" "$system_gate" "$system_slot_0" "$system_slot_1"; do
    if [ -e "$path" ] || [ -L "$path" ]; then
      present=$((present + 1))
    fi
    if [ -f "$path" ] && [ ! -L "$path" ] && [ -w "$path" ]; then
      valid=$((valid + 1))
    fi
  done
  if [ "$present" -gt 0 ]; then
    if [ "$present" -ne 4 ] || [ "$valid" -ne 4 ]; then
      echo "error: system GPU lock namespace is partial, unsafe, or unusable: $SYSTEM_GPU_LOCK_FILE" >&2
      return 1
    fi
    _set_gpu_lock_namespace "$SYSTEM_GPU_LOCK_FILE" system
    return 0
  fi

  local git_common="" git_root=""
  git_common="$(git -C "$PWD" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
  if [ -n "$git_common" ]; then
    git_root="$(cd "$(dirname "$git_common")" 2>/dev/null && pwd)" || {
      echo "error: cannot resolve Git common root from $git_common" >&2
      return 1
    }
    _set_gpu_lock_namespace "$git_root/.training_queue/gpu.lock" git-common
    return 0
  fi

  _set_gpu_lock_namespace "$QUEUE_DIR/gpu.lock" queue-local
}

_ensure_gpu_lock_namespace() {
  local path probe_fd system_parent
  _resolve_gpu_lock_namespace || return 1
  if [ "$GPU_LOCK_NAMESPACE_KIND" = "system" ]; then
    system_parent="$(dirname "$GPU_LOCK_FILE")"
    if [ -L "$system_parent" ] || [ ! -d "$system_parent" ] || [ ! -x "$system_parent" ]; then
      echo "error: system GPU lock namespace directory is unsafe or unusable: $system_parent" >&2
      return 1
    fi
  fi
  if [ "$GPU_LOCK_NAMESPACE_KIND" != "system" ]; then
    mkdir -p "$(dirname "$GPU_LOCK_FILE")" || return 1
  fi
  for path in "$GPU_LOCK_FILE" "$GPU_GATE_FILE" "$GPU_SLOT_0_FILE" "$GPU_SLOT_1_FILE"; do
    if [ -L "$path" ] || { [ -e "$path" ] && [ ! -f "$path" ]; }; then
      echo "error: GPU lock path must be a regular file: $path" >&2
      return 1
    fi
    if [ "$GPU_LOCK_NAMESPACE_KIND" = "system" ]; then
      if [ ! -f "$path" ] || [ ! -w "$path" ]; then
        echo "error: system GPU lock path is unavailable: $path" >&2
        return 1
      fi
      if ! exec {probe_fd}>> "$path"; then
        echo "error: system GPU lock path cannot be opened: $path" >&2
        return 1
      fi
      exec {probe_fd}>&-
      continue
    fi
    if [ ! -e "$path" ]; then
      (umask 0117; : > "$path") || {
        echo "error: cannot create GPU lock file $path; provision the shared lock namespace" >&2
        return 1
      }
    fi
    if [ ! -w "$path" ] || ! exec {probe_fd}>> "$path"; then
      echo "error: GPU lock path is not writable: $path" >&2
      return 1
    fi
    exec {probe_fd}>&-
  done
}

_job_resource() {
  local jobfile="$1" metadata count resource
  # Parse only the leading comment header. A multiline user command must not be
  # able to masquerade as or duplicate queue metadata later in the script.
  metadata="$(awk '
    NR == 1 && /^#!/ { next }
    /^# resource: / { count += 1; value = substr($0, 13); next }
    /^#/ { next }
    { exit }
    END { printf "%d\n%s", count, value }
  ' "$jobfile" 2>/dev/null)" || return 2
  count="${metadata%%$'\n'*}"
  resource="${metadata#*$'\n'}"
  if [ "$count" -eq 0 ]; then
    printf 'all'
    return 0
  fi
  if [ "$count" -ne 1 ]; then
    return 2
  fi
  case "$resource" in
    half|all) printf '%s' "$resource" ;;
    *) return 2 ;;
  esac
}

_job_external_teardown_required() {
  local jobfile="$1" metadata count required
  metadata="$(awk '
    NR == 1 && /^#!/ { next }
    /^# external_teardown_ack: / {
      count += 1; value = substr($0, 26); next
    }
    /^#/ { next }
    { exit }
    END { printf "%d\n%s", count, value }
  ' "$jobfile" 2>/dev/null)" || return 2
  count="${metadata%%$'\n'*}"
  required="${metadata#*$'\n'}"
  if [ "$count" -eq 0 ]; then
    printf '0'
    return 0
  fi
  if [ "$count" -ne 1 ]; then
    return 2
  fi
  case "$required" in
    0|1) printf '%s' "$required" ;;
    *) return 2 ;;
  esac
}

_state_file() {
  printf '%s/%s.state' "$STATE_DIR" "${1%.job}"
}

_cancel_request_file() {
  printf '%s/%s.cancel' "$CANCEL_REQUEST_DIR" "${1%.job}"
}

_owner_file() {
  printf '%s/%s.owner' "$STATE_DIR" "${1%.job}"
}

_external_ack_file() {
  printf '%s/%s.ack' "$EXTERNAL_ACK_DIR" "${1%.job}"
}

_write_owner_record() {
  local job="$1" start_time tmp owner
  owner="$(_owner_file "$job")"
  start_time="$(awk '{print $22}' "/proc/$$/stat" 2>/dev/null)"
  if ! [[ "$start_time" =~ ^[0-9]+$ ]]; then
    echo "error: cannot verify wrapper start time for $job" >&2
    return 1
  fi
  tmp="$STATE_DIR/.tmp.${job%.job}.owner.$$.$RANDOM"
  {
    printf 'pid=%s\n' "$$"
    printf 'start_time=%s\n' "$start_time"
    printf 'job=%s\n' "$job"
    # Processes of an earlier boot are gone, whatever has their numbers now.
    printf 'boot_id=%s\n' "$(cat /proc/sys/kernel/random/boot_id)"
  } > "$tmp"
  mv -f "$tmp" "$owner"
}

# The directory that `add` wrote as the first command of a job. A job file made
# by hand can begin with anything else; its directory stays unknown.
_job_directory() {
  local line directory=""
  local word='/(\\.|[^][[:space:]"'"'"'`$&|;<>(){}*?!^\])*'
  local control_word='\$'"'"'(\\.|[^'"'"'\])*'"'"
  line="$(grep -m 1 -v -e '^#' -e '^$' "$1" 2>/dev/null)"
  # Both patterns match exactly one word quoted by printf %q.
  if [[ "$line" =~ ^cd\ ($word|$control_word)(\ \|\|\ .*)?$ ]]; then
    eval "directory=${BASH_REMATCH[1]}"
  fi
  printf '%s' "$directory"
}

_job_prerequisites() {
  awk '
    NR == 1 && /^#!/ { next }
    /^# after: / { print substr($0, 10); exit }
    /^#/ { next }
    { exit }
  ' "$1" 2>/dev/null
}

_verified_owner_pid() {
  local job="$1" owner pid expected actual recorded_job
  owner="$(_owner_file "$job")"
  [ -f "$owner" ] && [ ! -L "$owner" ] || return 1
  pid="$(sed -n 's/^pid=//p' "$owner" | head -1)"
  expected="$(sed -n 's/^start_time=//p' "$owner" | head -1)"
  recorded_job="$(sed -n 's/^job=//p' "$owner" | head -1)"
  [[ "$pid" =~ ^[1-9][0-9]*$ ]] && [[ "$expected" =~ ^[0-9]+$ ]] || return 1
  [ "$recorded_job" = "$job" ] || return 1
  actual="$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null)"
  [ "$actual" = "$expected" ] || return 1
  printf '%s' "$pid"
}

_external_ack_valid() {
  local job="$1" ack value
  ack="$(_external_ack_file "$job")"
  [ -f "$ack" ] && [ ! -L "$ack" ] || return 1
  value="$(sed -n '1p' "$ack" 2>/dev/null)"
  [ "$value" = "$job" ]
}

_waiting_cancel_requested() {
  local job="$1"
  [ -f "$(_cancel_request_file "$job")" ] || [ ! -f "$JOBS_DIR/$job" ]
}

_finish_waiting_cancellation() {
  local job="$1"
  if [ -f "$JOBS_DIR/$job" ]; then
    mv "$JOBS_DIR/$job" "$CANCELLED_DIR/$job" 2>/dev/null || true
  elif [ -f "$RUNNING_DIR/$job" ]; then
    mv "$RUNNING_DIR/$job" "$CANCELLED_DIR/$job" 2>/dev/null || true
  fi
  rm -f "$(_state_file "$job")" "$(_cancel_request_file "$job")" \
    "$(_owner_file "$job")" "$(_external_ack_file "$job")"
  if [ -f "$CANCELLED_DIR/$job" ]; then
    _complete_job "$job" cancelled || return 1
    _record_test_teardown_event "$job" terminal-cancelled
  fi
}

_publish_cancel_request() {
  local job="$1" marker tmp
  marker="$(_cancel_request_file "$job")"
  tmp="$CANCEL_REQUEST_DIR/.tmp.${job%.job}.$$.$RANDOM"
  : > "$tmp"
  mv -f "$tmp" "$marker"
}

_write_job_state() {
  local job="$1" state="$2" resource="$3" slot="$4" pid="$5" wait_reason="$6"
  local pgid="${7:--}" state_file tmp
  state_file="$(_state_file "$job")"
  tmp="$STATE_DIR/.tmp.${job%.job}.$$.$RANDOM"
  {
    printf 'state=%s\n' "$state"
    printf 'resource=%s\n' "$resource"
    printf 'slot=%s\n' "$slot"
    printf 'pid=%s\n' "$pid"
    printf 'pgid=%s\n' "$pgid"
    printf 'wait=%s\n' "$wait_reason"
  } > "$tmp"
  mv -f "$tmp" "$state_file"
}

# Deterministic transition barrier used only by the queue E2E suite. The ready
# file is an event containing the wrapper/child PIDs; the named pipe is the
# release barrier. Production callers do not set either variable.
_test_transition_barrier() {
  local ready_file="$1" barrier_fifo="$2" payload="$3" release
  if [ -z "$ready_file" ] && [ -z "$barrier_fifo" ]; then
    return 0
  fi
  if [ -z "$ready_file" ] || [ -z "$barrier_fifo" ]; then
    echo "error: transition test barrier requires both ready file and FIFO" >&2
    return 1
  fi
  # A worker can supervise several wrappers; one ready file claims exactly one
  # transition so successors are not paused by the same fixture seam.
  [ -e "$ready_file" ] && return 0
  printf '%s\n' "$payload" > "$ready_file" || return 1
  IFS= read -r release < "$barrier_fifo" || true
}

# Optional append-only lifecycle oracle for isolated E2E tests. Production
# callers leave the seam unset. A failed oracle write is loud but must not
# alter teardown safety or release capacity early.
_record_test_teardown_event() {
  local job="$1" event="$2" event_file
  event_file="${TRAINING_QUEUE_TEST_TEARDOWN_EVENT_FILE:-}"
  [ -n "$event_file" ] || return 0
  if ! printf '%s %s\n' "$job" "$event" >> "$event_file"; then
    echo "error: could not record teardown test event: $event" >&2
  fi
}

_state_value() {
  local job="$1" key="$2"
  sed -n "s/^${key}=//p" "$(_state_file "$job")" 2>/dev/null | head -1
}

_worker_pid() {
  [ -f "$WORKER_PID_FILE" ] && _history worker-pid "$QUEUE_DIR"
}

_require_compatible_worker() {
  local pid
  pid="$(_worker_pid)" || return 0
  if [ ! -f "$WORKER_PROTOCOL_FILE" ] || [ -L "$WORKER_PROTOCOL_FILE" ] \
    || [ "$(cat "$WORKER_PROTOCOL_FILE" 2>/dev/null)" != "$pid reverse-name-v1" ]; then
    echo "error: incompatible legacy queue worker; let it finish and start the new worker before adding jobs" >&2
    return 1
  fi
}

# A worker outlives linked worktrees, so prefer the script of the checkout that
# contains the queue.
_start_command() {
  local script="${QUEUE_DIR%/*}/.agents/skills/training-queue/scripts/training_queue.sh"
  [ -f "$script" ] || script="$SCRIPT_PATH"
  [ -z "${TRAINING_QUEUE_DIR:-}" ] || printf 'TRAINING_QUEUE_DIR=%q ' "$QUEUE_DIR"
  printf 'bash %q start --idle-timeout 86400' "$script"
}

# Jobs wait silently when no worker is going to start them.
_warn_if_unattended() {
  local problem
  problem="$(_history admission-problem "$QUEUE_DIR")" || return 0
  case "$problem" in
    "") ;;
    *stopped*) echo "warning: $problem; pending jobs in $QUEUE_DIR do not start. Start one with: $(_start_command)" >&2 ;;
    *) echo "warning: $problem ($QUEUE_DIR)" >&2 ;;
  esac
}

# Run one of the scripts that are deployed beside this one.
_run_helper() {
  local helper="$SCRIPT_DIR/$1"
  shift
  if [ ! -f "$helper" ]; then
    echo "error: required training queue helper is missing: $helper; deploy the complete runtime with scripts/github_actions/install_queue_bundle.sh" >&2
    return 1
  fi
  python3 -B "$helper" "$@"
}

_history() {
  _run_helper queue_history.py "$@"
}

_check_d_capacity() {
  local helper="$SCRIPT_DIR/d_capacity.py"
  local checkout_suffix="/.agents/skills/training-queue/scripts"
  if [[ "$SCRIPT_DIR" == *"$checkout_suffix" ]]; then
    helper="${SCRIPT_DIR%"$checkout_suffix"}/.agents/ops/lib/d_capacity.py"
  fi
  if [ ! -f "$helper" ]; then
    echo "error: D: capacity helper is missing: $helper; deploy the complete runtime with scripts/github_actions/install_queue_bundle.sh" >&2
    return 1
  fi
  if [ "${TRAINING_QUEUE_CAPACITY_STATUS_FILE+x}" = x ]; then
    python3 -B "$helper" --state-file "$TRAINING_QUEUE_CAPACITY_STATUS_FILE"
  else
    python3 -B "$helper"
  fi
}

_maintain_history() {
  _ensure_dirs && _history maintain "$QUEUE_DIR"
}

_complete_job() {
  _history complete "$QUEUE_DIR" "$1" "$2"
}

# Opt-in post-run hook: when a job was added with --prune-ckpt and succeeded,
# delete its checkpoints iff its repro bundle has a verified pred_test.npz.
# Non-fatal: a prune failure never changes the job's done/failed status.
_maybe_prune_ckpt() {
  local job="$1"
  grep -q '^# prune_ckpt: 1$' "$DONE_DIR/$job" 2>/dev/null || return 0
  echo "[worker] $(date -Iseconds) prune-ckpt: $job"
  _run_helper prune_ckpts.py --repro-dir "$REPRO_DIR/${job%.job}" --delete \
    || echo "[worker] prune-ckpt non-fatal error for $job (rc=$?)"
}

# Registration records precede publication. A retry either publishes the same
# complete staging file, or finds that exact job in the lifecycle directories.
# Missing history is an error, never permission to run a second job.
_recover_registration() {
  local record="$1" request="$2" registered_request job extra directory tmp
  if [ -L "$record" ] || [ ! -f "$record" ] \
    || ! read -r registered_request job extra < "$record" \
    || [ -n "$extra" ] || ! [[ "$registered_request" =~ ^[a-f0-9]{64}$ ]] \
    || { ! [[ "$job" =~ ^[0-9]+_[0-9]+_[A-Za-z0-9._-]+\.job$ ]] \
      && ! [[ "$job" =~ ^0-[0-9]{19}_[0-9TZ-]+_[0-9]+_[A-Za-z0-9._-]+\.job$ ]]; }; then
    echo "error: invalid queue registration record: $record" >&2
    return 1
  fi
  if [ "$registered_request" != "$request" ]; then
    echo "error: idempotency key already registered with a different request" >&2
    return 2
  fi
  tmp="$JOBS_DIR/.tmp.$job"
  if [ -L "$tmp" ]; then
    echo "error: registration staging file must not be a symlink" >&2
    return 1
  fi
  if [ -f "$tmp" ]; then
    # Only the atomic rename below consumes this staging file. Its presence
    # proves this registration has not been published yet.
    mv "$tmp" "$JOBS_DIR/$job" || return 1
  fi
  for directory in "$JOBS_DIR" "$RUNNING_DIR" "$DONE_DIR" "$FAILED_DIR" "$CANCELLED_DIR"; do
    if [ -f "$directory/$job" ] && [ ! -L "$directory/$job" ]; then
      printf 'queued: %s\n' "$job"
      [ "$directory" != "$JOBS_DIR" ] || _warn_if_unattended
      return 0
    fi
  done
  if _history expired "$QUEUE_DIR" "$job" >/dev/null; then
    printf 'queued: %s\n' "$job"
    return 0
  fi
  echo "error: registered job history missing or transitioning; retry or inspect $job (no job added)" >&2
  return 1
}

# A prerequisite that has ended badly, or never existed, can never be met.
_check_prerequisite() {
  local job="$1" result _
  if ! [[ "$job" =~ ^[0-9][A-Za-z0-9._-]*\.job$ ]]; then
    echo "error: --after requires a published job filename (got: $job)" >&2
    return 2
  fi
  for _ in 1 2 3 4 5; do
    result="$(_history prerequisite "$QUEUE_DIR" "$job")" || return 1
    case "$result" in
      ""|done) return 0 ;;
      failed|cancelled) break ;;
    esac
    # It may just be moving from one directory to the next.
    sleep 0.3
  done
  echo "error: --after requires a queued, running or done job; $job: $result" >&2
  return 2
}

# Run a caller's own check before queuing. It gets no GPU: only queued jobs do.
_run_preflight() {
  local limit="${TRAINING_QUEUE_PREFLIGHT_SECONDS:-120}" output rc=0
  output="$(mktemp)" || return 1
  (
    # A process that the check leaves behind must not keep the registration.
    [ -z "${registration_lock_fd:-}" ] || exec {registration_lock_fd}>&-
    CUDA_VISIBLE_DEVICES="" exec timeout --kill-after=5 "$limit" bash -c "$1"
  ) > "$output" 2>&1 < /dev/null || rc=$?
  if [ "$rc" -ne 0 ]; then
    tail -n 30 "$output" >&2
    echo "error: preflight failed (exit code $rc, limit ${limit}s); nothing was queued" >&2
  fi
  rm -f "$output"
  return "$rc"
}

cmd_add() {
  local name="" command="" provider="" session="" issue="" resource="all"
  local prune_ckpt=0 external_teardown_ack=0 idempotency_key="" estimate_seconds=""
  local preflight=""
  local -a after=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --name|--provider|--session|--issue|--resource|--idempotency-key|--estimate-seconds|--after|--preflight)
        if [ $# -lt 2 ] || [[ "$2" == --* ]]; then
          echo "error: $1 requires a value" >&2
          exit 2
        fi
        case "$1" in
          --name) name="$2" ;;
          --provider) provider="$2" ;;
          --session) session="$2" ;;
          --issue) issue="$2" ;;
          --resource) resource="$2" ;;
          --after) after+=("$2") ;;
          --preflight) preflight="$2" ;;
          --estimate-seconds) estimate_seconds="$(_history estimate "$2")" || return 2 ;;
          --idempotency-key)
            if ! [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,255}$ ]]; then
              echo "error: --idempotency-key requires 1-256 identifier characters" >&2
              return 2
            fi
            idempotency_key="$2"
            ;;
        esac
        shift 2
        ;;
      --prune-ckpt) prune_ckpt=1; shift ;;
      --require-external-teardown-ack)
        external_teardown_ack=1
        shift
        ;;
      --*) echo "error: unknown add option: $1" >&2; exit 2 ;;
      *)
        if [ -n "$command" ]; then
          echo "error: add accepts exactly one command string" >&2
          exit 2
        fi
        command="$1"
        shift
        ;;
    esac
  done
  if [ -z "$command" ]; then
    echo "error: add requires a command string" >&2
    exit 2
  fi
  case "$resource" in
    half|all) ;;
    *) echo "error: --resource must be half or all (got: $resource)" >&2; exit 2 ;;
  esac
  if [[ "$provider$session$issue" == *$'\n'* ]]; then
    echo "error: --provider, --session and --issue must be single lines" >&2
    return 2
  fi
  local syntax
  # extglob only widens what is accepted; the command may enable it itself.
  if ! syntax="$(bash -O extglob -n -c -- "$command" 2>&1)"; then
    printf '%s\nerror: the command has a syntax error; nothing was queued\n' "$syntax" >&2
    return 2
  fi
  _ensure_dirs || return 1
  _require_compatible_worker || return 1
  if [ -n "$estimate_seconds" ]; then
    _history require-estimates "$QUEUE_DIR" || return 1
  fi
  name="${name:-job}"
  # Sanitize name for use in a filename.
  name="$(printf '%s' "$name" | tr -c 'A-Za-z0-9._-' '_')"
  local key_digest="" request_digest="" registration="" registration_lock_fd
  if [ -n "$idempotency_key" ]; then
    key_digest="$(printf '%s' "$idempotency_key" | sha256sum | cut -d ' ' -f 1)" || return 1
    # Keep the original hash byte for byte when the later options are not used.
    local -a optional_fields=()
    if [ -n "$estimate_seconds" ]; then
      optional_fields+=(estimate_seconds "$estimate_seconds")
    fi
    if [ "${#after[@]}" -gt 0 ]; then
      optional_fields+=(after "${after[*]}")
    fi
    request_digest="$(printf '%s\0' queue.add.v1 "$command" "$PWD" "$name" \
      "$provider" "$session" "$issue" "$resource" "$prune_ckpt" \
      "$external_teardown_ack" "${optional_fields[@]}" | sha256sum | cut -d ' ' -f 1)" || return 1
    registration="$REGISTRATION_DIR/$key_digest.receipt"
    if [ -L "$REGISTRATION_DIR/$key_digest.lock" ]; then
      echo "error: registration lock must not be a symlink" >&2
      return 1
    fi
    exec {registration_lock_fd}> "$REGISTRATION_DIR/$key_digest.lock" || return 1
    flock -x "$registration_lock_fd" || return 1
    if [ -e "$registration" ] || [ -L "$registration" ]; then
      _recover_registration "$registration" "$request_digest"
      return $?
    fi
  fi
  local prerequisite
  for prerequisite in "${after[@]}"; do
    _check_prerequisite "$prerequisite" || return $?
  done
  if [ -n "$preflight" ]; then
    _run_preflight "$preflight" || return 1
  fi
  # Display newest first in name-ascending file explorers. The immutable stem
  # is also the run id; admission recovers chronological order separately.
  local jobid
  jobid="$(_history name "$$" "$name" "${after[@]}")" || return 1
  local tmp="$JOBS_DIR/.tmp.${jobid}.job"
  local final="$JOBS_DIR/${jobid}.job"
  # Absolute paths so the injected preamble still resolves after the job cd's
  # into its own (possibly worktree) CWD at run time.
  local queue_abs repro_job_abs external_ack_abs
  queue_abs="$(cd "$QUEUE_DIR" && pwd)"
  repro_job_abs="$queue_abs/repro/$jobid"
  external_ack_abs="$queue_abs/control/external-acks/$jobid.ack"
  local after_arguments=""
  [ "${#after[@]}" -eq 0 ] || printf -v after_arguments ' --after %q' "${after[@]}"
  {
    echo "#!/usr/bin/env bash"
    echo "# name: ${name}"
    echo "# added: $(date -Iseconds)"
    echo "# provider: ${provider}"
    echo "# session: ${session}"
    echo "# issue: ${issue}"
    echo "# resource: ${resource}"
    if [ -n "$estimate_seconds" ]; then
      echo "# estimate_seconds: $estimate_seconds"
    fi
    if [ "${#after[@]}" -gt 0 ]; then
      echo "# after: ${after[*]}"
    fi
    echo "# external_teardown_ack: ${external_teardown_ack}"
    echo "# prune_ckpt: ${prune_ckpt}"
    if [ -n "$key_digest" ]; then
      echo "# idempotency_key_sha256: $key_digest"
      echo "# request_sha256: $request_digest"
    fi
    # The worker checks the directory and the prerequisites too. These lines
    # also hold for a worker of another version.
    printf 'cd %q || { echo "[queue] not started: its directory is missing"; exit %s; }\n' \
      "$PWD" "$NOT_STARTED_STATUS"
    echo "export TENNIS_RUN_ID=$(printf '%q' "$jobid")"
    echo "export TENNIS_REPRO_DIR=$(printf '%q' "$repro_job_abs")"
    echo "export TENNIS_GPU_RESOURCE=$(printf '%q' "$resource")"
    if [ "$external_teardown_ack" -eq 1 ]; then
      echo "export TRAINING_QUEUE_EXTERNAL_TEARDOWN_ACK=$(printf '%q' "$external_ack_abs")"
    fi
    # Capture git/repro state at *run* time, in this job's CWD (worktree-aware),
    # so commit/branch/patch reflect exactly what is executed.
    printf 'bash %q __capture-repro --dir %q --name %q --provider %q --session %q --issue %q --cmd %q%s || exit %s\n' \
      "$SCRIPT_PATH" "$repro_job_abs" "$name" "$provider" "$session" "$issue" "$command" \
      "$after_arguments" "$NOT_STARTED_STATUS"
    echo "$command"
  } > "$tmp" || return 1
  if [ -n "$registration" ]; then
    printf '%s %s.job\n' "$request_digest" "$jobid" > "$registration.tmp.$$" || return 1
    mv "$registration.tmp.$$" "$registration" || return 1
    _test_transition_barrier "${TRAINING_QUEUE_TEST_PRE_PUBLISH_READY_FILE:-}" \
      "${TRAINING_QUEUE_TEST_PRE_PUBLISH_BARRIER_FIFO:-}" "$jobid.job" || return 1
  fi
  mv "$tmp" "$final" || return 1   # atomic publish
  _test_transition_barrier "${TRAINING_QUEUE_TEST_POST_PUBLISH_READY_FILE:-}" \
    "${TRAINING_QUEUE_TEST_POST_PUBLISH_BARRIER_FIFO:-}" "$jobid.job" || return 1
  echo "queued: ${jobid}.job"
  # Only after publishing: a worker that goes idle now looks for jobs once more.
  _warn_if_unattended
}

cmd_set_estimate() {
  if [ "$#" -ne 2 ]; then
    echo "error: usage: set-estimate <job-file> <estimate-seconds>" >&2
    return 2
  fi
  _history set-estimate "$QUEUE_DIR" "$1" "$2" || return 1
  printf 'estimate updated: %s\n' "$1"
}

# Internal: acquire one logical allocation, execute the job, and retain the
# lock descriptors for the complete child lifecycle. One wrapper is created per
# admitted FIFO head so two half jobs can overlap without queue-local counters.
cmd_run_job() {
  local job="${1:-}" jobfile="$JOBS_DIR/${1:-}" log resource="invalid" slot="all"
  local external_required=0 gate_fd="" slot_fd="" main_fd=""
  local job_pid="" job_pgid="" last_pid="-" last_pgid="-" rc=0
  local leader_rc=0 leader_rc_known=0 wrapper_signal=0 finalized=0 user_released=0
  local decided=0
  local launch_gate="" transition_rc=0 group_probe_failed_logged=0
  local directory="" noted_wait=""
  if [ -z "$job" ] || [ ! -f "$jobfile" ]; then
    return 0
  fi
  if [ -n "${2:-}" ]; then
    _set_gpu_lock_namespace "$2" "$3"
  fi
  _validate_term_grace || return 2
  log="$LOGS_DIR/${job%.job}.log"

  _job_wrapper_signal() {
    wrapper_signal=143
  }

  # The launcher made the leader a session leader. `timeout` and job control
  # move their commands to other process groups of that session, so the session
  # and not the leader's group is what the job owns. Prints the groups that
  # still have a live member; fails when the processes cannot be listed.
  _live_owned_groups() {
    local process_table member_sid member_pgid member_state seen=" "
    process_table="$(ps -e -o sid=,pgid=,stat= 2>/dev/null)" || return 1
    while read -r member_sid member_pgid member_state; do
      [ "$member_sid" = "$job_pgid" ] || continue
      case "$member_state" in
        Z*|X*) continue ;;
      esac
      case "$seen" in
        *" $member_pgid "*) ;;
        *) seen+="$member_pgid "; printf '%s\n' "$member_pgid" ;;
      esac
    done <<< "$process_table"
  }

  _owned_group_has_live_members() {
    local groups
    [ -n "$job_pgid" ] || return 1
    if ! groups="$(_live_owned_groups)"; then
      if [ "$group_probe_failed_logged" -ne 1 ]; then
        echo "error: cannot inspect owned process-group members; retaining capacity" >> "$log"
        group_probe_failed_logged=1
      fi
      return 0
    fi
    [ -n "$groups" ]
  }

  _owned_group_exists() {
    [ -n "$job_pgid" ] || return 1
    kill -0 -- "-$job_pgid" 2>/dev/null || _owned_group_has_live_members
  }

  _signal_owned_groups() {
    local signal="$1" group
    kill "-$signal" -- "-$job_pgid" 2>/dev/null || true
    while read -r group; do
      if [ -n "$group" ] && [ "$group" != "$job_pgid" ]; then
        kill "-$signal" -- "-$group" 2>/dev/null || true
      fi
    done <<< "$(_live_owned_groups)"
  }

  _reap_direct_leader() {
    local wait_rc=0
    [ -n "$job_pid" ] || return 0
    _record_test_teardown_event "$job" leader-reap-called
    while true; do
      wait "$job_pid"
      wait_rc=$?
      if ! kill -0 "$job_pid" 2>/dev/null; then
        break
      fi
      # A trapped TERM can interrupt wait(1) without reaping the child.
      sleep 0.02
    done
    leader_rc="$wait_rc"
    leader_rc_known=1
    job_pid=""
  }

  _publish_terminating() {
    local wait_reason="$1"
    _write_job_state \
      "$job" terminating "$resource" "$slot" "$last_pid" "$wait_reason" \
      "$last_pgid"
  }

  _teardown_owned_group() {
    local started_ns deadline_ns now_ns
    [ -n "$job_pgid" ] || return 0
    _publish_terminating process-group-teardown
    _signal_owned_groups TERM
    _record_test_teardown_event "$job" term-sent
    started_ns="$(date +%s%N 2>/dev/null)"
    if ! [[ "$started_ns" =~ ^[0-9]+$ ]]; then
      echo "error: cannot read the teardown grace clock; retaining capacity" >> "$log"
      while _owned_group_has_live_members; do
        _pause
      done
    else
      deadline_ns=$((started_ns + TERM_GRACE_SECONDS * 1000000000))
      while _owned_group_has_live_members; do
        now_ns="$(date +%s%N 2>/dev/null)"
        if ! [[ "$now_ns" =~ ^[0-9]+$ ]]; then
          echo "error: teardown grace clock failed; retaining capacity" >> "$log"
          while _owned_group_has_live_members; do
            _pause
          done
          break
        fi
        [ "$now_ns" -ge "$deadline_ns" ] && break
        sleep 0.05
      done
      if _owned_group_has_live_members; then
        _signal_owned_groups KILL
        _record_test_teardown_event "$job" kill-sent
      fi
      # A supported descendant in D state can survive SIGKILL. Keep the
      # wrapper, allocation FDs, and nonterminal state forever rather than
      # oversubscribe. Z/X members are exited and may remain until their parent
      # is reaped, so they do not block this first phase. Repeat the signal for a
      # group that was made after the previous look.
      PAUSE_MS=50
      while _owned_group_has_live_members; do
        _pause
        _signal_owned_groups KILL
      done
    fi

    _record_test_teardown_event "$job" live-members-absent
    _reap_direct_leader
    _record_test_teardown_event "$job" leader-reaped
    # Reaping the direct zombie leader permits the kernel PGID itself to
    # disappear. Retain capacity until that final identity proof succeeds.
    PAUSE_MS=50
    while _owned_group_exists; do
      _pause
    done
    _record_test_teardown_event "$job" pgid-absent
    job_pgid=""
  }

  _wait_for_external_ack() {
    [ "$external_required" -eq 1 ] && [ "$user_released" -eq 1 ] || return 0
    PAUSE_MS=50
    until _external_ack_valid "$job"; do
      _publish_terminating external-teardown
      _pause
    done
  }

  _finalize_terminal() {
    local terminal_state="$1" wait_reason="$2" terminal_dir
    case "$terminal_state" in
      done) terminal_dir="$DONE_DIR" ;;
      failed) terminal_dir="$FAILED_DIR" ;;
      cancelled) terminal_dir="$CANCELLED_DIR" ;;
      *) return 2 ;;
    esac
    # Nothing may interrupt the publication: systemd signals every process of
    # the service, and so also the helper that records the result.
    trap '' TERM INT HUP
    if [ -f "$RUNNING_DIR/$job" ]; then
      mv "$RUNNING_DIR/$job" "$terminal_dir/$job" || return 1
    elif [ -f "$JOBS_DIR/$job" ] && [ "$terminal_state" = "cancelled" ]; then
      mv "$JOBS_DIR/$job" "$terminal_dir/$job" || return 1
    fi
    decided=1
    _write_job_state \
      "$job" "$terminal_state" "$resource" "$slot" "$last_pid" "$wait_reason" \
      "$last_pgid"
    _test_transition_barrier "${TRAINING_QUEUE_TEST_PRE_COMPLETE_READY_FILE:-}" \
      "${TRAINING_QUEUE_TEST_PRE_COMPLETE_BARRIER_FIFO:-}" "$$" || return 1
    _complete_job "$job" "$terminal_state" || return 1
    _record_test_teardown_event "$job" "terminal-$terminal_state"
    rm -f "$(_cancel_request_file "$job")" "$(_owner_file "$job")" \
      "$(_external_ack_file "$job")"
    finalized=1
    trap _job_wrapper_signal TERM INT HUP
  }

  # End the log with what the completion record keeps of it.
  _close_log() {
    local exit_code="$1" reason="${2:-}"
    # The command can leave its last line unfinished.
    { [ -z "$(tail -c 1 "$log")" ] || echo >> "$log"; } 2>/dev/null
    [ -z "$reason" ] || printf '[queue] %s\n' "$reason" >> "$log"
    printf 'exit_code=%s\n' "$exit_code" >> "$log"
  }

  _interruption() {
    [ "$user_released" -eq 1 ] || printf 'not started: '
    if [ "$wrapper_signal" -ne 0 ]; then
      printf 'stopped together with the queue worker'
    else
      printf 'the queue wrapper failed'
    fi
  }

  _finalize_after_teardown() {
    local terminal_rc="$1"
    _teardown_owned_group
    _wait_for_external_ack
    if [ -f "$(_cancel_request_file "$job")" ]; then
      _close_log "$terminal_rc" "cancelled while running"
      _finalize_terminal cancelled none || exit 1
      echo "[worker] $(date -Iseconds) cancelled: $job resource=$resource slot=$slot"
    else
      _close_log "$terminal_rc" "$(_interruption)"
      _finalize_terminal failed signal || exit 1
      echo "[worker] $(date -Iseconds) FAILED (signal): $job resource=$resource slot=$slot"
    fi
  }

  _job_wrapper_cleanup() {
    local exit_rc=$?
    trap - EXIT
    trap _job_wrapper_signal TERM INT HUP
    [ -n "$launch_gate" ] && rm -f "$launch_gate"
    # A result that could not be recorded stays as it is: maintenance records it.
    if [ "$finalized" -ne 1 ] && [ "$decided" -ne 1 ]; then
      if [ -n "$job_pgid" ]; then
        if [ "$wrapper_signal" -ne 0 ]; then
          _finalize_after_teardown "$wrapper_signal"
        else
          _finalize_after_teardown "$exit_rc"
        fi
      elif [ -n "$job_pid" ]; then
        # User code is still behind the launch gate and no private group was
        # verified. Signal only the known direct child; never an inherited PGID.
        kill -TERM "$job_pid" 2>/dev/null || true
        _reap_direct_leader
      fi
      if [ "$finalized" -ne 1 ]; then
        if [ -f "$(_cancel_request_file "$job")" ]; then
          _finish_waiting_cancellation "$job"
        elif [ -f "$RUNNING_DIR/$job" ]; then
          _close_log "$exit_rc" "$(_interruption)"
          _finalize_terminal failed signal || exit 1
        elif [ -f "$JOBS_DIR/$job" ]; then
          rm -f "$(_state_file "$job")" "$(_owner_file "$job")"
        fi
      fi
    fi
    rm -f "$(_owner_file "$job")"
    exit "$exit_rc"
  }

  _terminate_prelaunch_child() {
    if [ -n "$job_pid" ]; then
      if [ -n "$job_pgid" ]; then
        _teardown_owned_group
      else
        # The private PGID was not verified, so preserve the existing bounded
        # direct-child fallback and never signal an inherited group.
        kill -TERM "$job_pid" 2>/dev/null || true
        _reap_direct_leader
      fi
    fi
    [ -n "$launch_gate" ] && rm -f "$launch_gate"
    launch_gate=""
  }
  _prelaunch_checkpoint() {
    if [ "$wrapper_signal" -ne 0 ]; then
      return 143
    fi
    if [ -f "$(_cancel_request_file "$job")" ]; then
      _terminate_prelaunch_child
      if [ "$wrapper_signal" -ne 0 ]; then
        return 143
      fi
      _finish_waiting_cancellation "$job"
      finalized=1
      return 125
    fi
    if [ -f "$STOP_FILE" ]; then
      _terminate_prelaunch_child
      if [ "$wrapper_signal" -ne 0 ]; then
        return 143
      fi
      if [ -f "$(_cancel_request_file "$job")" ]; then
        _finish_waiting_cancellation "$job"
        finalized=1
        return 125
      fi
      if ! mv "$RUNNING_DIR/$job" "$JOBS_DIR/$job"; then
        return 1
      fi
      rm -f "$(_state_file "$job")" "$(_owner_file "$job")" \
        "$(_external_ack_file "$job")"
      finalized=1
      return 75
    fi
    return 0
  }
  _handle_prelaunch_checkpoint() {
    transition_rc=0
    _prelaunch_checkpoint || transition_rc=$?
    case "$transition_rc" in
      0) return 0 ;;
      75|125)
        trap - EXIT TERM INT HUP
        return "$transition_rc"
        ;;
      143) exit 143 ;;
      *) exit "$transition_rc" ;;
    esac
  }
  # Leave the queue without running the command.
  _leave_cancelled() {
    _finish_waiting_cancellation "$job"
    finalized=1
    trap - EXIT TERM INT HUP
  }

  _end_not_started() {
    local terminal_state="$1" wait_reason="$2" detail="$3"
    slot="-"
    # From here on a signal must not interrupt the publication.
    trap '' TERM INT HUP
    if ! mv "$jobfile" "$QUEUE_DIR/$terminal_state/$job" 2>/dev/null; then
      # Cancellation took the job first.
      _leave_cancelled
      return
    fi
    printf '[queue] not started: %s\n' "$detail" > "$log"
    if [ "$terminal_state" = "failed" ]; then
      printf 'exit_code=%s\n' "$NOT_STARTED_STATUS" >> "$log"
    fi
    _finalize_terminal "$terminal_state" "$wait_reason" || exit 1
    echo "[worker] $(date -Iseconds) $terminal_state, not started: $job ($detail)"
    trap - EXIT TERM INT HUP
  }

  _note_wait() {
    [ "$noted_wait" != "$*" ] || return 0
    noted_wait="$*"
    _write_job_state "$job" waiting "$resource" "$1" "$$" "$2"
  }

  # Take a lock while the job stays cancellable. flock wakes up as soon as the
  # lock is free; its limit bounds the reaction to a cancellation or signal.
  _acquire() {
    local fd="$1" mode="$2" wait_slot="$3" wait_reason="$4" flock_rc=0
    flock -n "$mode" "$fd" && return 0
    while true; do
      if _waiting_cancel_requested "$job"; then
        return 125
      fi
      [ "$wrapper_signal" -eq 0 ] || return 143
      _note_wait "$wait_slot" "$wait_reason"
      flock_rc=0
      flock -w 0.5 "$mode" "$fd" || flock_rc=$?
      case "$flock_rc" in
        0) return 0 ;;
        1) ;;
        *) echo "[worker] cannot lock the GPU for $job (flock exit code $flock_rc)" >&2; return 1 ;;
      esac
    done
  }

  _stop_waiting() {
    [ "$1" -eq 125 ] || exit "$1"
    _leave_cancelled
  }

  # Prerequisites precede this job in the queue, so each has been started.
  _await_prerequisites() {
    local prerequisite result previous next_look
    local -a prerequisites=()
    read -ra prerequisites <<< "$(_job_prerequisites "$jobfile")"
    for prerequisite in "${prerequisites[@]}"; do
      PAUSE_MS=50
      result=""
      next_look=$SECONDS
      while true; do
        if _waiting_cancel_requested "$job"; then
          return 125
        fi
        [ "$wrapper_signal" -eq 0 ] || return 143
        # Its record appears when it ends. Look at its owner only now and then,
        # and believe that one is lost only when it still is the next time.
        if [ -f "$COMPLETION_DIR/${prerequisite%.job}.json" ] || [ "$SECONDS" -ge "$next_look" ]; then
          previous="$result"
          result="$(_history prerequisite "$QUEUE_DIR" "$prerequisite")" || return 1
          case "$result" in
            "") ;;
            done) break ;;
            failed|cancelled|"$previous")
              _end_not_started cancelled prerequisite "prerequisite $prerequisite: $result"
              return 0
              ;;
          esac
          next_look=$((SECONDS + 5))
        fi
        _note_wait - dependency
        _pause
      done
    done
  }

  trap _job_wrapper_signal TERM INT HUP
  trap _job_wrapper_cleanup EXIT

  if ! resource="$(_job_resource "$jobfile")" \
    || ! external_required="$(_job_external_teardown_required "$jobfile")"; then
    resource="invalid"
    _end_not_started failed invalid-resource "invalid or duplicate resource or teardown metadata"
    return 0
  fi
  if _waiting_cancel_requested "$job"; then
    _leave_cancelled
    return 0
  fi
  directory="$(_job_directory "$jobfile")"
  if [ -n "$directory" ] && ! (cd "$directory") 2>/dev/null; then
    _end_not_started failed missing-directory "its directory is missing: $(printf '%q' "$directory")"
    return 0
  fi
  if ! _ensure_gpu_lock_namespace; then
    _end_not_started failed lock-namespace "the GPU lock namespace is unavailable"
    return 0
  fi
  _await_prerequisites || { _stop_waiting $?; return 0; }
  [ "$finalized" -eq 0 ] || return 0

  if [ "$resource" = "half" ]; then
    slot="-"
    PAUSE_MS=50
    while true; do
      exec {gate_fd}> "$GPU_GATE_FILE" || exit 1
      _acquire "$gate_fd" -s - admission-gate || { _stop_waiting $?; return 0; }
      exec {slot_fd}> "$GPU_SLOT_0_FILE" || exit 1
      if flock -n "$slot_fd"; then
        slot="0"
      else
        exec {slot_fd}>&-
        exec {slot_fd}> "$GPU_SLOT_1_FILE" || exit 1
        if flock -n "$slot_fd"; then
          slot="1"
        else
          exec {slot_fd}>&-
          flock -u "$gate_fd" || true
          exec {gate_fd}>&-
          if _waiting_cancel_requested "$job"; then
            _leave_cancelled
            return 0
          fi
          [ "$wrapper_signal" -eq 0 ] || exit 143
          _note_wait - slot-capacity
          _pause 500
          continue
        fi
      fi

      exec {main_fd}> "$GPU_LOCK_FILE" || exit 1
      _acquire "$main_fd" -s "$slot" main-shared-lock || { _stop_waiting $?; return 0; }
      flock -u "$gate_fd" || true
      exec {gate_fd}>&-
      break
    done
  else
    exec {gate_fd}> "$GPU_GATE_FILE" || exit 1
    _acquire "$gate_fd" -x all admission-gate || { _stop_waiting $?; return 0; }
    exec {main_fd}> "$GPU_LOCK_FILE" || exit 1
    _acquire "$main_fd" -x all main-exclusive-lock || { _stop_waiting $?; return 0; }
    flock -u "$gate_fd" || true
    exec {gate_fd}>&-
  fi

  # Check after the GPU wait, while the FIFO head is still in jobs/. A refusal
  # releases the wrapper's locks and leaves the original job for the worker.
  local capacity_detail capacity_rc=0
  capacity_detail="$(_check_d_capacity 2>&1)" || capacity_rc=$?
  if [ "$capacity_rc" -ne 0 ]; then
    _write_job_state "$job" waiting "$resource" - - d-capacity || exit 1
  fi
  if [ "$wrapper_signal" -ne 0 ]; then
    exit 143
  fi
  # Queued cancellation may have moved the file while the wrapper waited. A
  # cooperative stop also forbids a waiting head from becoming newly active.
  if _waiting_cancel_requested "$job"; then
    _leave_cancelled
    return 0
  fi
  if [ -f "$STOP_FILE" ]; then
    rm -f "$(_state_file "$job")" "$(_cancel_request_file "$job")"
    finalized=1
    trap - EXIT TERM INT HUP
    return 0
  fi
  if [ "$capacity_rc" -ne 0 ]; then
    echo "[worker] $(date -Iseconds) $job waiting for D: capacity. $capacity_detail" >&2
    finalized=1
    trap - EXIT TERM INT HUP
    return "$CAPACITY_WAIT_STATUS"
  fi
  if ! mv "$jobfile" "$RUNNING_DIR/$job"; then
    rm -f "$(_state_file "$job")"
    finalized=1
    trap - EXIT TERM INT HUP
    return 0
  fi
  _write_owner_record "$job" || exit 1
  rm -f "$(_external_ack_file "$job")"

  _test_transition_barrier \
    "${TRAINING_QUEUE_TEST_POST_MOVE_READY_FILE:-}" \
    "${TRAINING_QUEUE_TEST_POST_MOVE_BARRIER_FIFO:-}" "$$" || exit 1
  # Reinspect the complete transition state immediately after jobs/ -> running/.
  # TERM is checked before cancellation and STOP because worker TERM publishes
  # STOP as part of its own teardown.
  _handle_prelaunch_checkpoint
  transition_rc=$?
  [ "$transition_rc" -eq 0 ] || return 0

  # Reinspect once more immediately before creating the child. The child starts
  # behind a private launch gate, so a TERM in the fork/$! assignment gap cannot
  # execute the user job before the wrapper captures and reaps its PID.
  _handle_prelaunch_checkpoint
  transition_rc=$?
  [ "$transition_rc" -eq 0 ] || return 0
  launch_gate="$STATE_DIR/.launch.${job%.job}.$$.$RANDOM"
  (umask 0177; mkfifo "$launch_gate") || exit 1

  if ! command -v setsid >/dev/null 2>&1; then
    echo "error: setsid is required for private queue workload ownership" > "$log"
    exit 1
  fi
  echo "[worker] $(date -Iseconds) running: $job resource=$resource slot=$slot (log: $log)"
  setsid bash -c '
    main_fd="$1"
    slot_fd="$2"
    launch_gate="$3"
    jobfile="$4"
    resource="$5"
    slot="$6"
    directory="${10}"
    not_started="${11}"
    exec {main_fd}>&-
    if [ -n "$slot_fd" ]; then exec {slot_fd}>&-; fi
    if [ "${TRAINING_QUEUE_TEST_PRELAUNCH_IGNORE_TERM:-}" = "1" ]; then
      trap "" TERM
      if [ -n "${TRAINING_QUEUE_TEST_PRELAUNCH_READY_FILE:-}" ]; then
        printf "%s\n" "$$" > "$TRAINING_QUEUE_TEST_PRELAUNCH_READY_FILE"
      fi
    fi
    release=""
    IFS= read -r release < "$launch_gate" || exit 143
    [ "$release" = "launch" ] || exit 143
    if ! python3 -B "$7" record-start "$8" "$9"; then
      echo "[queue] not started: its start could not be recorded"
      exit "$not_started"
    fi
    # Job files of earlier versions run on in the current directory when their
    # own cd fails. Enter it here, so that they cannot run the code found there.
    if [ -n "$directory" ] && ! cd "$directory"; then
      printf "[queue] not started: its directory is missing: %q\n" "$directory"
      exit "$not_started"
    fi
    TENNIS_GPU_RESOURCE="$resource" TENNIS_GPU_SLOT="$slot" exec bash "$jobfile"
  ' queue-job-launcher \
    "$main_fd" "$slot_fd" "$launch_gate" "$RUNNING_DIR/$job" \
    "$resource" "$slot" "$SCRIPT_DIR/queue_history.py" "$QUEUE_DIR" "$job" \
    "$directory" "$NOT_STARTED_STATUS" > "$log" 2>&1 &
  job_pid=$!
  last_pid="$job_pid"
  _test_transition_barrier \
    "${TRAINING_QUEUE_TEST_PRE_PID_READY_FILE:-}" \
    "${TRAINING_QUEUE_TEST_PRE_PID_BARRIER_FIFO:-}" "$$ $job_pid" || exit 1

  local identity="" verified_group=0
  for _ in $(seq 1 100); do
    identity="$(ps -o pgid=,sid= -p "$job_pid" 2>/dev/null | xargs)"
    if [ "$identity" = "$job_pid $job_pid" ]; then
      verified_group=1
      break
    fi
    kill -0 "$job_pid" 2>/dev/null || break
    sleep 0.01
  done
  if [ "$verified_group" -ne 1 ]; then
    echo "error: workload private session/PGID could not be verified" >> "$log"
    kill -TERM "$job_pid" 2>/dev/null || true
    _reap_direct_leader
    exit 1
  fi
  job_pgid="$job_pid"
  last_pgid="$job_pgid"

  # A trapped signal may have run after fork while job_pid was still empty.
  # Capture first, then immediately re-read every prelaunch transition before
  # allowing the gated child to execute.
  _handle_prelaunch_checkpoint
  transition_rc=$?
  [ "$transition_rc" -eq 0 ] || return 0
  _handle_prelaunch_checkpoint
  transition_rc=$?
  [ "$transition_rc" -eq 0 ] || return 0
  _write_job_state "$job" running "$resource" "$slot" "$job_pid" none "$job_pgid"
  user_released=1
  printf 'launch\n' > "$launch_gate" || exit 1
  rm -f "$launch_gate"
  launch_gate=""
  if [ "$wrapper_signal" -ne 0 ]; then
    exit 143
  fi
  while [ -n "$job_pid" ]; do
    wait "$job_pid"
    rc=$?
    if [ "$wrapper_signal" -ne 0 ] || [ -f "$(_cancel_request_file "$job")" ]; then
      rc=143
      _finalize_after_teardown "$rc"
      break
    fi
    if ! kill -0 "$job_pid" 2>/dev/null; then
      leader_rc="$rc"
      leader_rc_known=1
      job_pid=""
      break
    fi
  done

  if [ "$finalized" -eq 1 ]; then
    trap - EXIT TERM INT HUP
    return 0
  fi

  # A shell leader may return while a background descendant of its session
  # remains. Treat that as teardown work and keep capacity until it is gone.
  if _owned_group_exists; then
    _teardown_owned_group
  fi
  _wait_for_external_ack

  if [ "$rc" -eq 0 ]; then
    _finalize_terminal done none || exit 1
    echo "[worker] $(date -Iseconds) done: $job resource=$resource slot=$slot"
    _maybe_prune_ckpt "$job"
  else
    _close_log "$rc"
    _finalize_terminal failed none || exit 1
    echo "[worker] $(date -Iseconds) FAILED (rc=$rc): $job resource=$resource slot=$slot"
  fi
  trap - EXIT TERM INT HUP
}

_running_worker_children() {
  jobs -pr
}

_signal_wrapper() {
  local wrapper_pid="$1"
  kill -TERM "$wrapper_pid" 2>/dev/null || true
}

_terminate_worker_children() {
  local pid
  while read -r pid; do
    [ -n "$pid" ] && _signal_wrapper "$pid"
  done < <(_running_worker_children)
  wait 2>/dev/null || true
}

_wait_worker_children() {
  wait 2>/dev/null || true
}

_write_worker_admission() {
  _history worker-admission "$QUEUE_DIR" "$$" "$1" "$GPU_LOCK_FILE"
}

_has_pending_jobs() {
  local job
  for job in "$JOBS_DIR"/*.job; do
    [ ! -f "$job" ] || return 0
  done
  return 1
}

# Internal: supervise wrappers. Only the current FIFO head may wait for
# admission; the next local job is considered only after that head starts.
# While nothing changes, the loop costs one file name lookup per second.
cmd_worker() {
  local after_pid="" idle_timeout=30 worker_signal=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --after-pid) after_pid="$2"; shift 2 ;;
      --idle-timeout) idle_timeout="$2"; shift 2 ;;
      *) echo "error: unknown worker option: $1" >&2; return 2 ;;
    esac
  done
  _ensure_dirs || return 1
  _validate_term_grace || return 2
  # Wrappers and queue commands inside jobs must use this very queue.
  export TRAINING_QUEUE_DIR="$QUEUE_DIR"
  rm -f "$STOP_FILE"

  _worker_signal_handler() {
    worker_signal=1
    # Further service TERM requests must not kill the worker while its wrappers
    # still own allocation FDs and are proving process/container absence.
    trap '' TERM INT HUP
    # Close admission before signalling wrappers. A wrapper that was already
    # waiting may acquire capacity during teardown and must leave its job queued
    # for the replacement worker, which clears this marker on startup.
    touch "$STOP_FILE"
    echo "[worker] termination requested; stopping supervised jobs."
    _terminate_worker_children
  }
  trap _worker_signal_handler TERM INT HUP

  if [ -n "$after_pid" ]; then
    _write_worker_admission after-pid || return 1
    echo "[worker] waiting for PID $after_pid to finish..."
    tail --pid="$after_pid" -f /dev/null 2>/dev/null || true
    echo "[worker] PID $after_pid finished; starting queue."
  fi
  _write_worker_admission ready || return 1

  local idle_since=$SECONDS history_checked_at=$SECONDS
  local job active_pid admission_pid admission_rc blocked_job="" failed_job=""
  while [ "$worker_signal" -eq 0 ]; do
    # A foreground worker may remain in use for weeks. Sweep at most once a
    # minute, in addition to public command entry, without a separate timer.
    if [ "$((SECONDS - history_checked_at))" -ge 60 ]; then
      if ! _maintain_history; then
        touch "$STOP_FILE"
        _wait_worker_children
        return 1
      fi
      history_checked_at=$SECONDS
    fi
    if [ -f "$STOP_FILE" ]; then
      echo "[worker] stop requested; waiting for active jobs."
      _wait_worker_children
      break
    fi

    if ! _has_pending_jobs; then
      # Keep jobs(1) in a process substitution that inherits this shell's job
      # table. A command-substitution pipeline reports zero and can let an
      # idle-timeout=0 worker exit before its moved-to-running wrapper finishes.
      active_pid=""
      read -r active_pid < <(_running_worker_children) || true
      if [ -n "$active_pid" ]; then
        idle_since=$SECONDS
        _pause
        continue
      fi
      wait 2>/dev/null || true
      if [ "$((SECONDS - idle_since))" -lt "$idle_timeout" ]; then
        _pause
        continue
      fi
      _test_transition_barrier "${TRAINING_QUEUE_TEST_IDLE_EXIT_READY_FILE:-}" \
        "${TRAINING_QUEUE_TEST_IDLE_EXIT_BARRIER_FIFO:-}" "$$" || return 1
      # `add` publishes its job before it looks for a worker. Withdraw before
      # the last look at the jobs, so that one side always notices the other.
      rm -f "$WORKER_PID_FILE"
      if _has_pending_jobs; then
        echo "$$" > "$WORKER_PID_FILE"
        continue
      fi
      echo "[worker] queue empty for ${idle_timeout}s; exiting."
      break
    fi
    idle_since=$SECONDS
    PAUSE_MS=50
    if [ -n "$blocked_job" ] && [ -f "$JOBS_DIR/$blocked_job" ]; then
      # It keeps its place at the head while the disk is full.
      if ! _check_d_capacity >/dev/null 2>&1; then
        sleep "$RETRY_SECONDS"
        continue
      fi
    else
      job="$(_history order "$JOBS_DIR" first)" || {
        _wait_worker_children
        return 1
      }
      [ -n "$job" ] || continue
    fi
    blocked_job=""

    # worker.lock belongs only to serve; wrappers must not keep it alive after
    # a supervised worker termination.
    bash "$SCRIPT_PATH" __run-job "$job" "$GPU_LOCK_FILE" "$GPU_LOCK_NAMESPACE_KIND" 9>&- &
    admission_pid=$!
    # Preserve strict FIFO: do not inspect the next job until this head has
    # actually moved to running (or failed/cancelled before execution).
    while [ -f "$JOBS_DIR/$job" ] && kill -0 "$admission_pid" 2>/dev/null; do
      if [ -f "$STOP_FILE" ] || [ "$worker_signal" -ne 0 ]; then
        _signal_wrapper "$admission_pid"
        wait "$admission_pid" 2>/dev/null || true
        break
      fi
      _pause
    done
    PAUSE_MS=50
    [ -f "$JOBS_DIR/$job" ] || continue
    admission_rc=0
    wait "$admission_pid" || admission_rc=$?
    if [ "$admission_rc" -eq "$CAPACITY_WAIT_STATUS" ]; then
      blocked_job="$job"
    elif [ "$admission_rc" -ne 0 ] && [ ! -f "$STOP_FILE" ] && [ "$worker_signal" -eq 0 ]; then
      if [ ! -f "$SCRIPT_PATH" ]; then
        echo "[worker] error: this worker's script is gone: $SCRIPT_PATH; exiting" >&2
        touch "$STOP_FILE"
        _wait_worker_children
        return 1
      fi
      [ "$failed_job" = "$job" ] \
        || echo "[worker] error: could not start $job (wrapper exit code $admission_rc); retrying" >&2
      failed_job="$job"
      sleep "$RETRY_SECONDS"
    fi
  done
  if [ "$worker_signal" -ne 0 ]; then
    return 143
  fi
  # STOP may arrive after the empty-queue read while the final wrapper requeues
  # and exits. Consume it on every normal exit, including idle-timeout=0.
  # Signal teardown keeps its marker until a replacement worker starts.
  rm -f "$STOP_FILE"
  echo "[worker] $(date -Iseconds) worker exited."
}

# Foreground worker entry point for supervisors such as systemd. The lock is
# held for the process lifetime, so start/serve cannot create duplicate workers.
cmd_serve() {
  _ensure_dirs || return 1
  _validate_term_grace || exit 2
  exec 9> "$WORKER_LOCK_FILE"
  # A worker that is exiting has withdrawn its PID, but holds the lock a moment
  # longer.
  if ! flock -w 2 9; then
    echo "worker already running (lock: $WORKER_LOCK_FILE)." >&2
    exit 1
  fi

  local marker
  for marker in "$WORKER_PROTOCOL_FILE" "$WORKER_ADMISSION_FILE"; do
    if [ -L "$marker" ] || { [ -e "$marker" ] && [ ! -f "$marker" ]; }; then
      echo "error: worker marker path must be a regular file: $marker" >&2
      return 1
    fi
  done
  # Pin the successful resolution for every wrapper, even if the preferred
  # system namespace is provisioned later. An unset path is unverifiable.
  _resolve_gpu_lock_namespace || echo "[worker] GPU lock namespace could not be resolved" >&2
  _write_worker_admission starting || return 1
  printf '%s reverse-name-v1\n' "$$" > "$CONTROL_DIR/.worker.protocol.$$" || return 1
  mv -f "$CONTROL_DIR/.worker.protocol.$$" "$WORKER_PROTOCOL_FILE" || return 1
  echo "$$" > "$WORKER_PID_FILE"
  if [ -n "${TRAINING_QUEUE_START_READY_FILE:-}" ]; then
    printf '%s\n' "$$" > "$TRAINING_QUEUE_START_READY_FILE"
  fi
  _cleanup_serve() {
    # worker.lock is still held, so these files are this worker's own.
    rm -f "$WORKER_PID_FILE" "$WORKER_PROTOCOL_FILE" "$WORKER_ADMISSION_FILE"
  }
  trap _cleanup_serve EXIT
  cmd_worker "$@"
}

cmd_start() {
  _ensure_dirs || return 1
  _validate_term_grace || exit 2
  local running_pid
  if running_pid="$(_worker_pid)"; then
    echo "worker already running (PID $running_pid)." >&2
    exit 1
  fi
  # Detached background worker. Prefer a new session so agent/CI launchers that
  # tear down their own process group do not kill long-running training jobs.
  local ready_file="$QUEUE_DIR/.worker-ready.$$.$RANDOM"
  local -a worker_cmd=(
    env "TRAINING_QUEUE_START_READY_FILE=$ready_file"
    bash "$SCRIPT_PATH" serve "$@"
  )
  if command -v setsid >/dev/null 2>&1; then
    worker_cmd=(setsid "${worker_cmd[@]}")
  fi
  nohup "${worker_cmd[@]}" >> "$WORKER_LOG" 2>&1 < /dev/null &
  local pid=$!
  local ready=0
  for _ in $(seq 1 500); do
    if [ "$(cat "$ready_file" 2>/dev/null)" = "$pid" ]; then
      ready=1
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.02
  done
  rm -f "$ready_file"
  if [ "$ready" -ne 1 ]; then
    echo "worker failed to start; inspect $WORKER_LOG" >&2
    return 1
  fi
  echo "worker started (PID $pid). log: $WORKER_LOG"
}

# The observer's own resolution; the schedule compares it with the worker's.
_schedule_options() {
  _resolve_gpu_lock_namespace
  VIEW_OPTIONS+=(--schedule --lock-file "$GPU_LOCK_FILE")
}

cmd_status() {
  local -a VIEW_OPTIONS=()
  if [ "$#" -eq 1 ] && [ "$1" = "--schedule" ]; then
    _schedule_options
  elif [ "$#" -ne 0 ]; then
    echo "error: status accepts only --schedule" >&2
    return 2
  fi
  _run_helper queue_view.py status "$QUEUE_DIR" "${VIEW_OPTIONS[@]}" || return 1
  ! _has_pending_jobs || _warn_if_unattended
}

cmd_list() {
  local option
  local -a VIEW_OPTIONS=()
  for option in "$@"; do
    case "$option" in
      --include-expired) VIEW_OPTIONS+=(--include-expired) ;;
      --schedule) _schedule_options ;;
      *) echo "error: list accepts only --include-expired and --schedule" >&2; return 2 ;;
    esac
  done
  _run_helper queue_view.py list "$QUEUE_DIR" "${VIEW_OPTIONS[@]}"
}

cmd_wait() {
  local job="${1:-}" rc=0
  local -a timeout=()
  if [ "$#" -eq 3 ] && [ "$2" = "--timeout" ] && [[ "$3" =~ ^[0-9]+$ ]]; then
    timeout=(--timeout "$3")
  elif [ "$#" -ne 1 ]; then
    echo "error: usage: wait <job-file> [--timeout SECONDS]" >&2
    return 2
  fi
  _run_helper queue_view.py wait "$QUEUE_DIR" "$job" "${timeout[@]}" || rc=$?
  [ "$rc" -ne 6 ] || _warn_if_unattended
  return "$rc"
}

cmd_resolve() {
  if [ "$#" -ne 2 ]; then
    echo "error: usage: resolve <job-file> done|failed|cancelled" >&2
    return 2
  fi
  _ensure_dirs || return 1
  _history resolve "$QUEUE_DIR" "$1" "$2" || return 1
  echo "resolved: $1 $2"
  _maintain_history
}

cmd_cancel() {
  local job="${1:-}" marker state attempt owner_pid
  if [ -z "$job" ] || [ "$job" != "${job##*/}" ] || [[ "$job" != *.job ]] || [[ "$job" == .tmp.* ]]; then
    echo "error: cancel requires one published job filename" >&2
    return 2
  fi
  if [ $# -ne 1 ]; then
    echo "error: cancel accepts exactly one job filename" >&2
    return 2
  fi
  _ensure_dirs || return 1
  marker="$(_cancel_request_file "$job")"

  local expired_state
  if expired_state="$(_history expired "$QUEUE_DIR" "$job")"; then
    printf '%s\n' "$expired_state"
    return 0
  fi

  if [ -f "$CANCELLED_DIR/$job" ]; then
    rm -f "$marker" "$(_owner_file "$job")" "$(_external_ack_file "$job")"
    echo cancelled
    return 0
  fi
  if [ -f "$DONE_DIR/$job" ]; then
    rm -f "$marker"
    echo done
    return 0
  fi
  if [ -f "$FAILED_DIR/$job" ]; then
    rm -f "$marker"
    echo failed
    return 0
  fi

  _publish_cancel_request "$job"
  for attempt in $(seq 1 100); do
    if [ -f "$JOBS_DIR/$job" ]; then
      if mv "$JOBS_DIR/$job" "$CANCELLED_DIR/$job" 2>/dev/null; then
        # A waiting wrapper observes the missing source path on its next bounded
        # poll. Removing the marker is safe because file absence is also a
        # cancellation intent until that wrapper exits.
        rm -f "$(_state_file "$job")" "$marker" "$(_owner_file "$job")" \
          "$(_external_ack_file "$job")"
        _complete_job "$job" cancelled || return 1
        echo cancelled
        return 0
      fi
      continue
    fi
    if [ -f "$CANCELLED_DIR/$job" ]; then
      rm -f "$(_state_file "$job")" "$marker" "$(_owner_file "$job")" \
        "$(_external_ack_file "$job")"
      _complete_job "$job" cancelled || return 1
      echo cancelled
      return 0
    fi
    if [ -f "$RUNNING_DIR/$job" ]; then
      state="$(_state_value "$job" state)"
      if [ "$state" = "running" ] || [ "$state" = "terminating" ]; then
        if owner_pid="$(_verified_owner_pid "$job")"; then
          kill -TERM "$owner_pid" 2>/dev/null || true
          echo terminating
          return 0
        fi
        # The file/state/owner publication is atomic per file, but these three
        # publications can briefly be observed between transitions.
        if [ "$state" = "terminating" ]; then
          echo terminating
          return 0
        fi
        sleep 0.02
        continue
      fi
      if [ "$state" = "cancelled" ]; then
        rm -f "$marker"
        echo cancelled
        return 0
      fi
      # The wrapper has moved the file but has not launched the command yet.
      # Keep the marker durable until its post-move re-read transitions the job.
      sleep 0.02
      continue
    fi
    if [ -f "$DONE_DIR/$job" ]; then
      rm -f "$marker"
      echo done
      return 0
    fi
    if [ -f "$FAILED_DIR/$job" ]; then
      rm -f "$marker"
      echo failed
      return 0
    fi
    sleep 0.02
  done

  # A running cancellation marker is an ownership request and must remain
  # durable until the wrapper has verified supported teardown.
  if [ -f "$RUNNING_DIR/$job" ]; then
    echo terminating
    return 0
  fi
  rm -f "$marker"
  echo "error: job state did not stabilize during cancellation: $job" >&2
  return 1
}

cmd_stop() {
  _ensure_dirs || return 1
  touch "$STOP_FILE"
  echo "stop requested; worker will exit after currently active jobs finish."
}

cmd_clear() {
  _history clear "$QUEUE_DIR" || return 1
  echo "pending queue cleared."
}

main() {
  local sub="${1:-}"
  [ $# -gt 0 ] && shift || true
  case "$sub" in
    ""|-h|--help|help|__capture-repro) ;;
    __run-job)
      # A worker started by the version before absolute queue directories does
      # not export its default, which was relative to its own directory.
      TRAINING_QUEUE_DIR="${TRAINING_QUEUE_DIR:-.training_queue}" _resolve_queue_dir || return $? ;;
    *) _resolve_queue_dir || return $? ;;
  esac
  case "$sub" in
    add|set-estimate|start|serve|status|list|cancel|stop|clear)
      _maintain_history || return 1 ;;
  esac
  case "$sub" in
    add)              cmd_add "$@" ;;
    set-estimate)     cmd_set_estimate "$@" ;;
    start)            cmd_start "$@" ;;
    serve)            cmd_serve "$@" ;;
    __run-job)        cmd_run_job "$@" ;;
    __capture-repro)  _run_helper queue_repro.py capture "$@" ;;
    status)           cmd_status "$@" ;;
    list)             cmd_list "$@" ;;
    wait)             cmd_wait "$@" ;;
    cancel)           cmd_cancel "$@" ;;
    resolve)          cmd_resolve "$@" ;;
    prune-repro)      _run_helper queue_repro.py prune "$QUEUE_DIR" "$@" ;;
    stop)             cmd_stop "$@" ;;
    clear)            cmd_clear "$@" ;;
    -h|--help|help|"")
      sed '1d; /^$/q; s/^# \{0,1\}//' "$SCRIPT_PATH" ;;
    *)
      echo "unknown subcommand: $sub (try --help)" >&2; exit 2 ;;
  esac
}

main "$@"
