#!/usr/bin/env bash
set -euo pipefail
work=outputs/scene-store-preflight
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
benchmark=data/tennis_multiview/processed/meiji_4cam/benchmarks
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
tracking_inputs=../../../.worktree-outputs/parent-2278-issue-2363-primary/i2363
candidate_inputs=../../../.worktree-outputs/parent-1739-issue-2444-primary/i2444
exec .venv/bin/python "$script_dir/migrate_scene.py" \
  --match data/tennis_multiview/matches/match_001 --release "$benchmark/multiview-v6" \
  --manifest-sha256 "$manifest" --observations "$tracking_inputs/i2363-all-v1/inputs/dataset/videos" \
  --candidates "$candidate_inputs" --automatic-links "$benchmark/multiview-v6-identity/$manifest/match_default" \
  --court "$tracking_inputs/court" --court-drift "$tracking_inputs/court-drift" \
  --court-digest 4ac8e386763687fcb6c81f46abf0774e38fc118af4f79b31cdb6e3c2283e3f75 \
  --drift-digest 7a4be8bf20397552a7b287131c3cb0e5fa57ba0dedc16e4a05fa23287c81a7f6 \
  --links-sha256 1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10 \
  --scores "$work/identity-scores.json" --source-inventory "$work/found.json" --evidence "$work/migration-result.json" "$@"
