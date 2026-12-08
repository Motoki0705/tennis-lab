#!/usr/bin/env bash
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$bundle" rev-parse --show-toplevel)
main_repo=$(dirname -- "$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)")
references=${SCORING_REFERENCES:-"$main_repo/.worktree-outputs/parent-1722-issue-2600-primary/ball_refiner_3d/post_training/references"}
match=${SCORING_MATCH:-"$repo/data/tennis_multiview/matches/match_001"}
benchmark=${SCORING_BENCHMARK:-"$repo/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v2"}
cd -- "$repo"
export PYTHONPATH="$PWD"
exec "$repo/.venv/bin/python" -B "$bundle/migrate_independent_labels.py" \
    --match "$match" --benchmark "$benchmark" --references "$references" \
    --pins "$repo/knowledge/runs/run-i2542-meiji-ball-events/inputs.json" "$@"
