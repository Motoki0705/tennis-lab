#!/usr/bin/env bash
# Link the repo's systemd --user units (.agents/ops/*/systemd/*.{service,timer}) into
# ~/.config/systemd/user and reload. Never enable or start units here.
#
# User entry: spin ops install [target] [--dry-run]; spin ops on <target>
# Internal usage: install_units.sh [--repo MAIN_CHECKOUT] [--dry-run] [--unit NAME ...]
#
# Unit files stay in the main checkout so they keep working after worktrees are removed.
# Their ExecStart runs %h/.local/bin/tl <entry>, which executes the active runtime
# generation; see .agents/ops/native/README.md.
set -euo pipefail

main() {
  local dry_run=0 repo=''
  local -a requested=()
  while (($#)); do
    case "$1" in
      --enable)
        echo 'install_units: --enable was removed; use spin ops install, then spin ops on <target>' >&2
        exit 2 ;;
      --dry-run) dry_run=1; shift ;;
      --repo)
        if (($# < 2)) || [[ "$2" != /* ]]; then
          echo 'install_units: --repo requires an absolute main checkout path' >&2
          exit 2
        fi
        repo="$2"; shift 2 ;;
      --unit)
        if (($# < 2)) || [[ "$2" == */* || "$2" == -* ]]; then
          echo 'install_units: --unit requires a unit filename' >&2
          exit 2
        fi
        requested+=("$2"); shift 2 ;;
      *) echo "install_units: unknown argument: $1" >&2; exit 2 ;;
    esac
  done

  local ops_dir unit_dir git_dir common_dir
  if [[ -n "$repo" ]]; then
    ops_dir="$repo/.agents/ops"
  else
    ops_dir="$(cd "$(dirname "$0")" && pwd)"
  fi
  git_dir="$(git -C "$ops_dir" rev-parse --path-format=absolute --git-dir)"
  common_dir="$(git -C "$ops_dir" rev-parse --path-format=absolute --git-common-dir)"
  if [[ "$git_dir" != "$common_dir" ]]; then
    echo "install_units: refusing linked worktree source; use the installer in the main checkout" >&2
    exit 2
  fi
  unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

  # Retired units must be removed explicitly on the host, including dangling links
  # and wants/ aliases. Refuse before installing or reloading anything.
  # Keep the destination and source checks on the same retirement list.
  local -A retired_units=(
    [tennis-lab-cross-review.service]=.agents/ops/ops_control/README.md
    [tennis-lab-cross-review.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-weekly-report.service]=.agents/ops/ops_control/README.md
    [tennis-lab-weekly-report.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-ops-report.service]=.agents/ops/ops_control/README.md
    [tennis-lab-ops-report.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-ops-triage.service]=.agents/ops/ops_control/README.md
    [tennis-lab-ops-triage.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-memory-autodream.service]=.agents/ops/ops_control/README.md
    [tennis-lab-memory-autodream.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-ci-watch.service]=.agents/ops/ops_control/README.md
    [tennis-lab-ci-watch.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-dispatch-judgement.service]=.agents/ops/ops_control/README.md
    [tennis-lab-dispatch-judgement.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-dispatch-supervisor.service]=.agents/ops/ops_control/README.md
    [tennis-lab-board-web.service]=.agents/ops/ops_control/README.md
    [tennis-lab-improvement-expire.service]=.agents/ops/ops_control/README.md
    [tennis-lab-improvement-expire.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-parent-publications.service]=.agents/ops/ops_control/README.md
    [tennis-lab-parent-publications.timer]=.agents/ops/ops_control/README.md
    [tennis-lab-parent-feedback.service]=.agents/ops/ops_control/README.md
    [tennis-lab-parent-feedback.timer]=.agents/ops/ops_control/README.md
  )
  local retired found f
  for retired in "${!retired_units[@]}"; do
    if [[ -d "$unit_dir" ]]; then
      found="$(find "$unit_dir" -name "$retired" -print -quit)"
      if [[ -n "$found" ]]; then
        echo "install_units: retired unit remains: $found" >&2
        echo "Stop/disable/unlink it and daemon-reload as documented in ${retired_units[$retired]}, then rerun." >&2
        exit 2
      fi
    fi
  done

  # Enumerate into a file first so a find/sort failure aborts here (pipefail) instead of
  # being lost inside a process substitution and installing a partial set.
  UNIT_LIST="$(mktemp)"
  trap 'rm -f "$UNIT_LIST"' EXIT
  find "$ops_dir" -path '*/systemd/*' \( -name '*.service' -o -name '*.timer' \) -print0 | sort -z >"$UNIT_LIST"
  local -a units=()
  mapfile -d '' -t units <"$UNIT_LIST"
  ((${#units[@]})) || { echo "install_units: no units found under $ops_dir" >&2; exit 1; }

  for f in "${units[@]}"; do
    retired="$(basename "$f")"
    if [[ -n "${retired_units[$retired]:-}" ]]; then
      echo "install_units: refusing retired source unit: $f" >&2
      echo "Remove the retired source; see ${retired_units[$retired]}." >&2
      exit 2
    fi
  done

  if ((${#requested[@]})); then
    local name match
    local -a selected=()
    for name in "${requested[@]}"; do
      match=''
      for f in "${units[@]}"; do
        if [[ "$(basename "$f")" == "$name" ]]; then
          if [[ -n "$match" ]]; then
            echo "install_units: duplicate source unit: $name" >&2
            exit 2
          fi
          match="$f"
        fi
      done
      if [[ -z "$match" ]]; then
        echo "install_units: unknown unit: $name" >&2
        exit 2
      fi
      selected+=("$match")
    done
    units=("${selected[@]}")
  fi

  ((dry_run)) || mkdir -p "$unit_dir"
  for f in "${units[@]}"; do
    echo "link $(basename "$f") -> $f"
    ((dry_run)) || ln -sfn "$f" "$unit_dir/$(basename "$f")"
  done
  ((dry_run)) && return 0

  systemctl --user daemon-reload || {
    local result=$?
    echo 'install_units: user manager reload failed; check the user bus and loginctl enable-linger <user>' >&2
    return "$result"
  }
}

main "$@"
