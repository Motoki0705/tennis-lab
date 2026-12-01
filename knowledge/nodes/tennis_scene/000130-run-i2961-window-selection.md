---
id: run-i2961-window-selection
type: run
title: 明治4カメラ未分割映像のAuto窓選択
issue: 2961
provider: codex
date: '2026-11-30'
status: done
config:
  dataset: meiji_4cam/video_000
  range_seconds: [150, 450]
  ball_selector: wasb
  ball_candidates: 8
  anchor_speed_mps: 12
metrics:
  grid_candidates: 2560
  qualified_candidates: 295
  windows: 9
  window_seconds: 231.247067
  window_fraction: 0.77082356
  development_covered: 56
  development_total: 58
  test_covered: 11
  test_total: 11
  pilot_covered: 12
  pilot_total: 12
  valid_3d_frames: 4592
  pilot_frames: 17980
summary_impact: none
repro:
  commit: 76febf44e33300b00e360118100b84fbe26e7da9
  command: bash knowledge/runs/run-i2961-window-selection/repro-review.sh
artifacts:
  run_dir: knowledge/runs/run-i2961-window-selection
  report: knowledge/runs/run-i2961-window-selection/README.md
  selection: knowledge/runs/run-i2961-window-selection/selection.json
  grid: knowledge/runs/run-i2961-window-selection/grid.csv
  test: knowledge/runs/run-i2961-window-selection/test-coverage.json
  review_selection: knowledge/runs/run-i2961-window-selection/review-selection.json
parents:
- run-i2741-meiji-ball-evidence
relations: []
tags:
- meiji_4cam
- ball_detection
- auto_windows
task: tennis_scene
papers: []
sequence: 130
recorded_at: '2026-11-30'
---

## 考察 / Findings

固定 test の区間と前後3秒を順位付けから外しても、WASB top-8 と12 m/sの飛行基準が選ばれた。
固定後の評価では、試験区間の
正解12本を覆い、窓の割合を C3 の79.6%から77.08%へ減らした。留保 test の
孤立クリップは11/11。3D有効率は27.76%から25.54%に下がった。試験区間の
12本中11本は開発標本であり、この窓を使う推薦は試験実行に限る。
[実験条件と留保 test](../../runs/run-i2961-window-selection/README.md)
