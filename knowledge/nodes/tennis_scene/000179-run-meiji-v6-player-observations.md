---
id: run-meiji-v6-player-observations
type: run
task: tennis_scene
sequence: 179
recorded_at: '2026-12-03'
title: 明治 V6 のサーブ・返球・コートエンド観測監査
issue: 3282
provider: codex
date: '2026-12-03'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v6
  identity_conditions: [gt_id, match_default]
  opening_a_end: 1
  split_clips: {train: 47, val: 11, test: 11}
metrics:
  points_per_condition: 69
  attempts_per_condition: 94
  gt_unassigned_body_placements: 1970
  auto_body_placements_disagreeing_with_gt: 288
  correct_end_changes_per_condition: 7
  games_with_compatible_service_order_per_condition: 9
repro:
  commit: a71ed2d8c93e5be5dc375ba71d5dd18ad2044537
  command: bash knowledge/runs/run-meiji-v6-player-observations/repro.sh outputs/meiji-v6-player-observations
artifacts:
  run_dir: knowledge/runs/run-meiji-v6-player-observations
  metrics: knowledge/runs/run-meiji-v6-player-observations/metrics.json
parents:
- run-meiji-v5-identity-attribution-audit
- run-i2759-v4-hitter-rule-eval
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v6
- analytics
---

公開 V6 の両 ID 条件で69点・94試行を監査した。参照と比較できた確定値には、個人・チーム・エンド・左右の取り違えがなかった。個人の映像参照はサーバー34試行・レシーバー20試行。GT は1,970配置行の ID を保留した。自動連結は clip_062 の局所的なトラック交代で、GT のある288配置行と食い違った。試行時点の評価だけではこの食い違いが表れない。

詳細注釈と既知の開始エンドが使える単一試合での候補監査であり、現行の打者・イベント・コート再構成の採否は従来の判断を維持する。 [参照・精度表・再現手順](../../runs/run-meiji-v6-player-observations/README.md)
