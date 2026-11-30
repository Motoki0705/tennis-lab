---
id: run-i2992-auto-ball-coverage
type: run
task: tennis_scene
sequence: 160
recorded_at: '2026-11-30'
title: 未分割映像の検出器ボール3Dと Auto の判定
issue: 2992
provider: codex
status: done
summary_impact: updated
metrics:
  train_clips: 47
  val_clips: 11
  detector_candidates: 10
  baseline_observed_recalled_frames: 15865
  score_020_observed_recalled_frames: 23886
  reference_ball_frames: 38698
  best_detector_terminal_correct: 0
  best_detector_winner_correct: 0
repro:
  commit: 96d286ef7230a5bdc1fb55fabb0d1ae6c1ffbdd8
  command: bash knowledge/runs/run-i2992-auto-ball-coverage/sweep-repro.sh
parents: [run-i2937-auto-point-rule-stream]
artifacts:
  run_dir: knowledge/runs/run-i2992-auto-ball-coverage
---

C6 で得たボール欠測の診断を起点に、固定の train/val で検出器の閾値とゲート、
三角測量、短欠測への対処、固定 Refiner を比較した。
[候補、採点方法、開始条件](../../runs/run-i2992-auto-ball-coverage/evaluation-plan.md)

既存の C6 試験区間で train/val の11本を再生し、参照サーブ後の検出器ボールの欠測と、
状態機械が終了原因・得点チームを保留することを再現した。
[CPU 再生と検出証拠の確認](../../runs/run-i2992-auto-ball-coverage/README.md)

C6 の同期軸修正を含む実装で、4台の共通区間全体の33チャンクに対しボール検出を完了した。
score 0.20 で再現率は41.0%から61.7%に上がった。新たに有効になった3D点の誤差 p90 は15.65 mで、
全10候補で終了原因・得点チームの正解が0件だった。採用は見送り、次の試験を複数視点の2D検出と
接触までの連続性の検証に絞った。
[全長チャンクの証拠](../../runs/run-i2992-auto-ball-coverage/full-chunk-evidence.json) ·
[候補の実測と判断](../../runs/run-i2992-auto-ball-coverage/README.md#trainval-の比較と採否)
