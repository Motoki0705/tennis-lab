---
id: run-i2961-window-auto-input-diagnosis
type: run
task: tennis_scene
sequence: 132
recorded_at: '2026-11-30'
title: 未分割Auto試験のフレーム整合とボール3Dの寄与
issue: 2961
provider: codex
date: '2026-11-30'
status: done
config:
  dataset: meiji_4cam/video_000
  range_seconds: [150, 450]
  rule: analytics.point_rule.v3
  device: cpu
metrics:
  paired_frames: 8146
  max_global_frame_time_difference_ms: 8.009667
  best_ball_lag_frames: 0
  ball_median_difference_m: 0.211175
  player_median_difference_m: 0.013748
  window_with_v5_ball_matched_points: 12
  window_with_v5_ball_matching_serve_attempts: 14
  window_with_v5_ball_terminal_causes_correct: 7
  window_with_v5_ball_winning_teams_correct: 8
  v5_on_detector_valid_terminal_causes_correct: 0
  refiner_coordinate_only_matching_serve_attempts: 4
  refiner_coordinate_only_winning_teams_correct: 0
  gpu_job_wall_seconds: 0
summary_impact: none
repro:
  commit: 76febf44e33300b00e360118100b84fbe26e7da9
  command: bash knowledge/runs/run-i2961-window-auto-input-diagnosis/repro.sh
artifacts:
  run_dir: knowledge/runs/run-i2961-window-auto-input-diagnosis
  report: knowledge/runs/run-i2961-window-auto-input-diagnosis/README.md
  clock_audit: knowledge/runs/run-i2961-window-auto-input-diagnosis/clock-audit.json
  evaluation: knowledge/runs/run-i2961-window-auto-input-diagnosis/paired-evaluation.json
  refiner_receipt: knowledge/runs/run-i2961-window-auto-input-diagnosis/refiner-receipt.json
parents:
- run-i2961-unsegmented-auto-pilot
relations: []
papers: []
tags:
- meiji_4cam
- auto_windows
- ball_3d
- analytics
---

## 考察 / Findings

試験区間の元映像フレーム・復元配列と窓リリースを照合した。対応時刻の差は最大8.010 ms、ボール位置残差が最小になるずれは0フレームだった。
窓の選手3DとS3を固定してv5のボールを移すと、対応点12/12、サーブ試行14/15、終了原因7/10、得点チーム8/12まで回復した。
v5のボール座標に検出器の有効マスクを課すだけで終了原因・勝者は判定0になった。
全5件の `contact_side_unknown` では選手4人の位置と両手首が有効で、接触の判定は `too_far` だった。
3D Refinerの座標補正は元の有効マスクを保つと試行一致0→4件。欠測を一律に埋めた条件は試行一致0件。両条件とも終了原因・勝者は保留だった。
試験は原因の切り分けであり、ラベルなし候補の採用と全長の実行には追加の評価が要る。
[窓ごとの保留理由と再現](../../runs/run-i2961-window-auto-input-diagnosis/README.md)
