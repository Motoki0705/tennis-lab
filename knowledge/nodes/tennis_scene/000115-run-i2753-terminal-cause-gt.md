---
id: run-i2753-terminal-cause-gt
type: run
task: tennis_scene
sequence: 115
recorded_at: '2026-11-29'
title: 明治4カメラ V4 のポイント終了原因GTを固定
issue: 2753
provider: codex
date: '2026-11-29'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v4
  protocol_version: 1
metrics:
  points: 69
  high_confidence: 58
  human_corrected: 1
  points_with_terminal_time: 56
  winner_conflicts: 0
repro:
  command: PYTHONPATH=. .venv/bin/python -B knowledge/runs/run-i2753-terminal-cause-gt/finalize_gt.py
artifacts:
  run_dir: knowledge/runs/run-i2753-terminal-cause-gt
  ground_truth: data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json
parents:
- run-i2733-meiji-event-labels-v4
---

明治4カメラV4の固定split全69点に終了原因の参照を用意した。所有者はclip_008の最後のボレーをロングと確認した。暗いベースライン際でAIが接地をインと判断したため、下書きでは手動の得点側と逆になっていた。他の68点の来歴はAI下書きで、11点は低確信として残る。

この記録はポイント終了推定を比較するための評価参照を固定する。モデルの精度・採否に関する既存の判断は維持する。 [規約と確定版の記録](../../runs/run-i2753-terminal-cause-gt/README.md#確定版-v1)
