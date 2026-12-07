#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
PYTHON="$REPO/.venv/bin/python"

V3_ROOT="${MEIJI_V3_ROOT:-$REPO/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v3}"
V4_ROOT="${MEIJI_V4_ROOT:-$REPO/outputs/meiji-event-labels-v4/benchmark}"
V1_DIR="${MEIJI_V1_DIR:-$REPO/data/tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clip_000-068_ball_events}"
V2_DIR="${MEIJI_V2_DIR:-$REPO/data/tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clip_000-068_ball_events_v2}"
OUTPUT_JSON="$(realpath -m -- "${1:-$REPO/outputs/meiji-event-labels-v4/verification.json}")"

V3_ROOT="$(realpath -m -- "$V3_ROOT")"
V4_ROOT="$(realpath -m -- "$V4_ROOT")"
V1_DIR="$(realpath -m -- "$V1_DIR")"
V2_DIR="$(realpath -m -- "$V2_DIR")"

# Use the builder commit recorded in inputs.json for both build and verification.
mkdir -p "$REPO/.claude/worktrees"
historical_checkout=$(mktemp -d "$REPO/.claude/worktrees/.meiji-event-labels-v4.XXXXXXXX")
git -C "$REPO" worktree add --detach "$historical_checkout" 744504dbafe6296f99bfea26cb569454fa72f7d5
verifier="$historical_checkout/knowledge/runs/run-i2733-meiji-event-labels-v4/verify_multiview_v4.py"
trap 'rm -f -- "$verifier"; git -C "$REPO" worktree remove "$historical_checkout"' EXIT
mkdir -p "$(dirname "$verifier")"
cp -- "$SCRIPT_DIR/verify_multiview_v4.py" "$verifier"

cd "$historical_checkout"
"$PYTHON" -m src.tennis_scene.scripts.build_meiji_event_benchmark \
  --version v4 \
  --base "$V3_ROOT" \
  --annotations "$V2_DIR" \
  --output "$V4_ROOT"

"$PYTHON" "$verifier" \
  --v3-root "$V3_ROOT" \
  --v4-root "$V4_ROOT" \
  --v1-dir "$V1_DIR" \
  --v2-dir "$V2_DIR" \
  --output "$OUTPUT_JSON"
