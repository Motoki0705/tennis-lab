---
id: run-i2992-auto-ball-coverage
type: run
task: tennis_scene
sequence: 160
recorded_at: '2026-11-30'
title: 未分割映像の検出器ボール3Dと Auto の判定
issue: 2992
provider: codex
status: running
summary_impact: none
metrics: {}
parents: [run-i2937-auto-point-rule-stream]
artifacts:
  run_dir: knowledge/runs/run-i2992-auto-ball-coverage
---

C6 で得たボール欠測の診断を起点に、固定の train/val で検出器の閾値とゲート、
三角測量、短欠測への対処、固定 Refiner を比較する。既存の検出・選択方式の採否は維持し、
候補比較の後に標準 pipeline への採用を判断するため、現在の summary の判断は同じである。
[候補、採点方法、開始条件](../../runs/run-i2992-auto-ball-coverage/evaluation-plan.md)

既存の C6 試験区間で train/val の11本を再生し、参照サーブ後の検出器ボールの欠測と、
状態機械が終了原因・得点チームを保留することを再現した。
[CPU 再生と検出証拠の確認](../../runs/run-i2992-auto-ball-coverage/README.md)

C6 の同期軸修正を含む実装で、4台の共通区間全体の33チャンクに対しボール検出を完了した。
候補ごとの判定と採否は、固定 split の CPU 比較後に記録する。
[全長チャンクの入力・検出の証拠](../../runs/run-i2992-auto-ball-coverage/full-chunk-evidence.json)
