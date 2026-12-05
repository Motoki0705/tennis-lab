---
id: run-i3494-terminal-cause-gt-v2
type: run
task: tennis_scene
sequence: 198
recorded_at: '2026-12-05'
title: 明治4カメラのポイント終了原因参照 v2 を固定
issue: 3494
provider: codex
date: '2026-12-05'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v4
  protocol_version: 2
  c1_source_commit: 39353aec192b49430e4a88a6f1f92f7d2808bb1f
  reference_sha256: 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654
metrics:
  validated_points: 69
  reviewed_points: 37
  accepted_cause_corrections: 8
  conflicts_pending_human_review: 1
  m3_reference_points: 68
repro:
  command: >-
    "$project_root/.venv/bin/python" -B "$ref_scripts/build_reference.py"
    --data-root "$data_root" --targets "$ref_scripts/review_targets.json"
    --review "$data_root/tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v2/terminal_cause_gt.review.v2.json"
artifacts:
  run_dir: knowledge/runs/run-i3494-terminal-cause-gt-v2
  ground_truth: data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json
parents:
- run-i2753-terminal-cause-gt
---

人間が37点を見直した結果、28点で初版と同意し、8点の原因を訂正した。clip_006 は確認値の得点側と台帳が食い違い、見直し待ちとした。固定 V4 と得点台帳で69点を照合し、確認後の参照で原因を採点できるのは68点だった。 [変更点と再生成の手順](../../runs/run-i3494-terminal-cause-gt-v2/README.md)

#3491 の全試合 DP の M3 に使う参照を固定した。従来の C1 記録には v1 が対応し、標準の再構成や手法の採否は既存の評価に基づく。 [train・val の baseline](../../research/match-sequence-confirmation/baseline.md)
