---
id: run-i3033-auto-ball-degradation
type: run
task: tennis_scene
sequence: 163
recorded_at: '2026-12-01'
title: 短い欠測と位置誤差に対する Auto の感度
issue: 3033
provider: codex
date: '2026-12-01'
status: done
summary_impact: updated
parents:
- run-i2992-auto-ball-coverage
- run-i3021-ball3d-stage-diagnosis
- run-i3029-ball-acceptance-multiview
config:
  train_clips: 47
  val_clips: 11
  conditions: 116
  point_rule: analytics.point_rule.v3
  seeds: [3033, 3034, 3035]
metrics:
  annotation_terminal_correct: 26
  annotation_winner_correct: 27
  detector_mask_conditions_with_zero_decisions: 3
  score_020_recovery_radius_frames: 32
  score_020_recovery_terminal_correct: 9
  score_020_recovery_winner_correct: 10
  score_020_recovery_tracking_gap_holds: 23
  score_020_recovery_serve_restart_tracking_gap_holds: 7
  decision_retention_conditions_train_val: 13
  decision_retention_conditions_val: 14
  gpu_seconds: 0
repro:
  commit: 67255fc64d57c91f9b53caa1a09aaf9ad7f36c82
  command: bash knowledge/runs/run-i3033-auto-ball-degradation/repro.sh --workers 4
artifacts:
  run_dir: knowledge/runs/run-i3033-auto-ball-degradation
  execution: knowledge/runs/run-i3033-auto-ball-degradation/execution.json
  scores: knowledge/runs/run-i3033-auto-ball-degradation/condition-results.csv
---

## 結果

v5 の固定 train 47本・val 11本で、注釈のボール3Dを劣化させ、同じ Auto の規則で116条件を再生した。
検出器3条件の実観測マスクを残し、座標を注釈値にそろえたとき、終了原因・得点チームの判定はすべて0件だった。
score-020 のマスクで5種のイベント ±32フレームを補うと、終了原因9件・得点チーム10件正解で、誤確定0件。
この条件では着地まで66/70・返球まで55/59が連続したが、得点チームの `tracking_gap` と `serve_restart_tracking_gap` は計30件残った。
[条件・split 別の集計、保留理由と再現](../../runs/run-i3033-auto-ball-degradation/README.md)

位置誤差のみを加えたとき、合算はガウス誤差 p90 約7.5 cmで3 seed とも基準を通過した。p90 約15 cmではすべて正解0件。
val で全 seed が通過した最大値は約3.8 cmだった。10 mの外れ値は34/38,698点で全 seed が通過し、196/38,698点で全 seed が不通過だった。
一様な欠測では最小の1%で全 seed が基準に届かなかった。

検出器の追加学習では、連続した二視点の近傍検出と位置誤差の裾を、返球・終端を決めた打球・終端事象の前後で測る。
規則変更の候補は、区間内の全フレーム観測を要求する判定と、サーブ再試行の欠測保留。
両候補を固定 split の正解と誤確定で比較する根拠を[結果と次の検証](../../runs/run-i3033-auto-ball-degradation/README.md#次の検証の候補)に示した。
