---
id: run-i3021-ball3d-stage-diagnosis
type: run
task: tennis_scene
sequence: 161
recorded_at: '2026-12-01'
title: 判定区間のボール3D欠落は2D受理が最多
issue: 3021
provider: codex
status: done
summary_impact: updated
parents: [run-i2992-auto-ball-coverage, run-scene-x3d-dpt-20261116]
config:
  train_clips: 47
  val_clips: 11
  match_radius_fhd_px: 20
  contact_radius_frames: 3
metrics:
  comparable_frames: 6361
  candidate_pair_frames: 5886
  accepted_pair_frames: 3658
  observed_3d_frames: 3546
  lost_candidate_2d: 429
  lost_acceptance_2d: 1992
  lost_reconstruction_3d: 394
  median_position_error_m: 0.36299915183977716
  p90_position_error_m: 1.1497446348635172
  gpu_seconds: 0
repro:
  commit: 9c9afdc810be21c355d3b7ddee3869791a912467
  command: bash knowledge/runs/run-i3021-ball3d-stage-diagnosis/repro.sh
artifacts:
  run_dir: knowledge/runs/run-i3021-ball3d-stage-diagnosis
  report: knowledge/runs/run-i3021-ball3d-stage-diagnosis/train-val-stage-summary.json
---

## 結果

v5 の train 47本・val 11本で、C7 と同じサーブから着地・返球までの区間と終端接触の前後を測った。
近傍候補が2視点以上に揃うのは5,886/6,361フレーム（92.5%）、現行の受理点が2視点以上に揃うのは
3,658/6,361（57.5%）。実観測3Dが欠けた2,815フレームのうち、近傍候補が2視点以上に揃い、
受理後は2視点未満だったのは1,992（70.8%）。
[事前登録](../../runs/run-i3021-ball3d-stage-diagnosis/evaluation-plan.md) · [集計と再現方法](../../runs/run-i3021-ball3d-stage-diagnosis/README.md)

事前登録の単独最多規則で2D受理が主因となり、T32 比較は開始条件の対象外となった。GPU使用は0秒。
次の優先課題を、判定区間で2D候補が落ちる受理処理の切り分けに更新した。
[次に確かめること](../../runs/run-i3021-ball3d-stage-diagnosis/README.md#次に確かめること)
