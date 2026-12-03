#!/usr/bin/env bash
# Copy the standalone queue runtime. Also used by the deployment regression test.

set -euo pipefail

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
  echo "usage: $0 DESTINATION_BIN" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPOSITORY_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
QUEUE_SCRIPTS="$REPOSITORY_ROOT/.agents/skills/training-queue/scripts"
DESTINATION_BIN="$1"

install -d -m 0755 "$DESTINATION_BIN" "$DESTINATION_BIN/src/utils"
staging="$(mktemp -d "$DESTINATION_BIN/.queue-install.XXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
install -d -m 0755 "$staging/src/utils"
install -m 0755 \
  "$QUEUE_SCRIPTS/training_queue.sh" \
  "$QUEUE_SCRIPTS/queue_history.py" \
  "$QUEUE_SCRIPTS/prune_ckpts.py" \
  "$staging/"
install -m 0644 "$REPOSITORY_ROOT/.agents/ops/lib/d_capacity.py" "$staging/"
install -m 0644 "$REPOSITORY_ROOT/src/__init__.py" "$staging/src/"
install -m 0644 \
  "$REPOSITORY_ROOT/src/utils/__init__.py" \
  "$REPOSITORY_ROOT/src/utils/training_queue.py" \
  "$staging/src/utils/"

# Publish the backwards-compatible reader before its helper and launcher.
# Each rename keeps open file descriptors on their original inode.
for file in src/__init__.py src/utils/__init__.py src/utils/training_queue.py \
  d_capacity.py prune_ckpts.py queue_history.py training_queue.sh; do
  mv -fT -- "$staging/$file" "$DESTINATION_BIN/$file"
done
