#!/usr/bin/env bash
set -euo pipefail

meiji=data/tennis_multiview/processed/meiji_4cam
output=$(realpath --canonicalize-missing -- "${1:?Specify a new output directory}")
case "$output/" in
  "$(realpath -- "$meiji")/"*|"$(realpath -- "$meiji/benchmarks")/"*)
    echo "Use an output directory outside the Meiji data" >&2
    exit 1
    ;;
esac
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
benchmark=$meiji/benchmarks/multiview-v6
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
binding=d61bd7538591d4904108aec00341568b654673d3206b2bd2b1d7091d934f72bd
settings=knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json
labels=knowledge/runs/run-i2759-v4-hitter-rule-eval/visual_ground_truth.csv
generator=(.venv/bin/python -m src.tennis_scene.analytics.player_observations
  --benchmark "$benchmark" --manifest-sha256 "$manifest" generate --opening-a-end 1)

"${generator[@]}" --identity gt_id > "$output/gt-id.json"
"${generator[@]}" --identity match_default --auto-binding-sha256 "$binding" > "$output/match-default.json"

.venv/bin/python -m src.tennis_scene.analytics.player_observations \
  --benchmark "$benchmark" --manifest-sha256 "$manifest" audit --auto-binding-sha256 "$binding" \
  --gt-id "$output/gt-id.json" --match-default "$output/match-default.json" \
  --projects "$meiji/projects.json" --projects-sha256 950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0 \
  --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" \
  --visual-labels "$labels" --visual-labels-sha256 036e3bd6b57b852a09d87a0631b7591d5978553d3cae9ee1f5de558df5e4af1f \
  --match-settings "$settings" --match-settings-sha256 278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79 \
  > "$output/metrics.json"

(
  cd "$output"
  sha256sum --check <<'SUMS'
f624c730f559099b712fc5a06e25df08b5bf3834f4a2ba44a57d927b771f102c  gt-id.json
1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4  match-default.json
a1be905397ae5a2ab7ca3cf372130dfc3fee0933f190db26e3f73bc7ff0f4018  metrics.json
SUMS
)
