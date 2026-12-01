---
id: run-i3029-ball-acceptance-multiview
type: run
task: tennis_scene
sequence: 162
recorded_at: '2026-12-01'
title: ボール2D受理の欠落はトップ1とスコア閾値に集中する
issue: 3029
provider: codex
date: '2026-12-01'
status: done
summary_impact: updated
parents:
- run-i3021-ball3d-stage-diagnosis
- run-i2992-auto-ball-coverage
- run-meiji-ball-selector-comparison
config:
  train_clips: 47
  val_clips: 11
  fixed_camera_candidate_conditions: 5
  near_radius_fhd_px: 20
metrics:
  acceptance_loss_frames: 1992
  acceptance_loss_views: 4200
  top_score_loss_frames: 911
  score_threshold_loss_frames: 1001
  linear_gate_loss_frames: 9
  consensus_loss_frames: 62
  loess_loss_frames: 9
  baseline_observed_3d_recall: 0.4099695074680862
  pair_020_temporal_observed_3d_recall: 0.5844488087239651
  pair_020_temporal_new_observed_p90_m: 16.847180192708194
  best_candidate_terminal_cause_correct: 0
  best_candidate_winner_team_correct: 0
  adopted_conditions: 0
  gpu_seconds: 0
repro:
  commit: 3acd71577239ea272525f0980337ed3fffe0d812
  command: bash knowledge/runs/run-i3029-ball-acceptance-multiview/repro.sh --workers 4
artifacts:
  run_dir: knowledge/runs/run-i3029-ball-acceptance-multiview
  report: knowledge/runs/run-i3029-ball-acceptance-multiview/train-val-summary.json
---

## 結果

v5 の train 47本・val 11本における C9 の2D受理欠落1,992フレームのうち、
最高スコアの点の選択または score 閾値で二視点未満になったのは1,912（96.0%）。
対応する視点は4,039/4,200（96.2%）。線形ゲート・consensus・LOESS で初めて二視点未満になったのは80フレーム。
[事前登録](../../runs/run-i3029-ball-acceptance-multiview/evaluation-plan.md) · [処理別の集計](../../runs/run-i3029-ball-acceptance-multiview/README.md#最初の欠落工程)

固定校正の候補選択で最高の実観測再現率は58.4%（現行41.0%）。その条件の新規実観測の位置誤差は p90 16.847 m。
全5条件とも着地・返球まで連続実観測の区間は0、Auto の終了原因・得点チームの判定は0件。
C7 の採否条件から採用はなし。GPU使用0秒。
次は #2748 の新しい子で、検出器の首位・score と二視点の観測の連続性を改善できるかを検証する候補を親に返した。
[比較結果・再現・次の検証](../../runs/run-i3029-ball-acceptance-multiview/README.md)
