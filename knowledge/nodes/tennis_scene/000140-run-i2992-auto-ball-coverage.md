---
id: run-i2992-auto-ball-coverage
type: run
task: tennis_scene
sequence: 140
recorded_at: '2026-11-30'
title: 未分割映像の検出器ボール3Dと Auto の判定
issue: 2992
provider: codex
status: planned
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
