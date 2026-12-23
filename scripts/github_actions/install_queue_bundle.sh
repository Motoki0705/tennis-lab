#!/usr/bin/env bash
# Copy the standalone queue runtime, or check that a copy is up to date. Also
# used by the deployment regression test.
#
#   install_queue_bundle.sh DESTINATION_BIN           install or update
#   install_queue_bundle.sh --check DESTINATION_BIN   compare without changing

set -euo pipefail

CHECK=0
if [ "${1:-}" = "--check" ]; then
  CHECK=1
  shift
fi
if [ "$#" -ne 1 ] || [ -z "$1" ] || [[ "$1" == -* ]]; then
  echo "usage: $0 [--check] DESTINATION_BIN" >&2
  exit 2
fi

REPOSITORY_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
QUEUE_SCRIPTS=.agents/skills/training-queue/scripts
DESTINATION_BIN="$1"
# Installed name, mode, source. The order matters while a queue is running: a
# reader comes before the scripts that need it, and the entry point comes last.
FILES=(
  "src/__init__.py 0644 src/__init__.py"
  "src/utils/__init__.py 0644 src/utils/__init__.py"
  "src/utils/training_queue.py 0644 src/utils/training_queue.py"
  "d_capacity.py 0644 .agents/ops/lib/d_capacity.py"
  "prune_ckpts.py 0755 $QUEUE_SCRIPTS/prune_ckpts.py"
  "queue_history.py 0755 $QUEUE_SCRIPTS/queue_history.py"
  "queue_view.py 0755 $QUEUE_SCRIPTS/queue_view.py"
  "queue_repro.py 0755 $QUEUE_SCRIPTS/queue_repro.py"
  "training_queue.sh 0755 $QUEUE_SCRIPTS/training_queue.sh"
)

if [ "$CHECK" -eq 1 ]; then
  outdated=0
  for entry in "${FILES[@]}"; do
    read -r file _ source <<< "$entry"
    if [ ! -f "$DESTINATION_BIN/$file" ]; then
      echo "missing    $file"
    elif ! cmp -s -- "$REPOSITORY_ROOT/$source" "$DESTINATION_BIN/$file"; then
      echo "different  $file"
    else
      continue
    fi
    outdated=$((outdated + 1))
  done
  if [ "$outdated" -gt 0 ]; then
    echo "$DESTINATION_BIN is out of date with this checkout ($outdated of ${#FILES[@]} files)"
    exit 1
  fi
  echo "$DESTINATION_BIN matches this checkout (${#FILES[@]} files)"
  exit 0
fi

install -d -m 0755 "$DESTINATION_BIN" "$DESTINATION_BIN/src/utils"
staging="$(mktemp -d "$DESTINATION_BIN/.queue-install.XXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
for entry in "${FILES[@]}"; do
  read -r file mode source <<< "$entry"
  install -D -m "$mode" "$REPOSITORY_ROOT/$source" "$staging/$file"
done
# Each rename keeps open file descriptors on their original inode.
for entry in "${FILES[@]}"; do
  read -r file _ <<< "$entry"
  mv -fT -- "$staging/$file" "$DESTINATION_BIN/$file"
done
