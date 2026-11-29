---
id: run-meiji-v5-identity-attribution-audit
type: run
task: tennis_scene
sequence: 119
recorded_at: '2026-11-29'
title: 明治V5のペア・サーブ試行・打球帰属監査
issue: 2913
provider: codex
date: '2026-11-29'
status: done
summary_impact: updated
config:
  benchmark: meiji_4cam/multiview-v5
  net_deadband_m: 0.35
  min_stable_seconds: 0.25
  split_clips: {train: 47, val: 11, test: 11}
metrics:
  paired_clips: 69
  paired_frames: 42340
  held_frames: 3888
  correct_pair_side_intervals: 238
  wrong_pair_side_intervals: 0
  matching_scoring_anchors: 86
  independent_visual_serve_agreements: 34
  correct_side_changes: 7
  attempts: 94
  attempts_with_unknown_number: 81
  attempts_with_unknown_result: 24
  shots_with_individual: 321
  shots_with_scoring_team: 302
repro:
  commit: 0b30024dbc0af292e70eb897ccf2dd757a899988
  command: >-
    .venv/bin/python knowledge/runs/run-meiji-v5-identity-attribution-audit/audit.py
    --v5-root data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5
    --projects data/tennis_multiview/processed/meiji_4cam/projects.json
    --report outputs/s3-audit-report.json --export outputs/s3-audit-export.json
artifacts:
  run_dir: knowledge/runs/run-meiji-v5-identity-attribution-audit
  metrics: knowledge/runs/run-meiji-v5-identity-attribution-audit/metrics.json
parents:
- run-i2746-cross-clip-player-id-ablation
- run-i2759-v4-hitter-rule-eval
relations: []
papers: []
tags: [meiji_4cam, multiview_v5, analytics]
---

連続0.25秒以上かつネット面から0.35 m以上の有効rootを使うペア判定を、固定train/valでの比較から選んだ。全69クリップでペア確定区間があり、コート側を含む独立4視点GTと238区間すべてで一致した。3,888フレームは人数または安定時間の不足で保留した。アンカー86件が確認済みスコアと独立ペア側に一致し、コートチェンジ7か所でペアキーと得点チームを維持した。

サーブ試行94件のうち番号保留81件、結果保留24件。高い保留率が分母へ与える影響を、明示された試行と分けて扱う。明治4カメラのV5統計に最初のペア幾何・帰属基準が得られた。 [閾値比較・根拠・再現手順](../../runs/run-meiji-v5-identity-attribution-audit/README.md)
