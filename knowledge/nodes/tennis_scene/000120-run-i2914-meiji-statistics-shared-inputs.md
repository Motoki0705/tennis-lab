---
id: run-i2914-meiji-statistics-shared-inputs
type: run
task: tennis_scene
sequence: 120
recorded_at: '2026-11-29'
title: 明治V5の69クリップのポイント統計と根拠のPostgreSQL監査
issue: 2914
provider: codex
date: '2026-11-29'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v5
  scene_schema_version: 5
  scoring_source: projects.json
  postgres: 17.12
  splits: {train: 47, val: 11, test: 11}
metrics:
  clip_count: 69
  confirmed_points: 69
  terminal_contacts_bound: 17
  shot_contacts: 330
  individual_attributions: 321
  pair_attributions: 302
  serve_attempts: 94
  attempts_with_known_number: 7
  contact_height_measurements: 324
  contact_height_bins: 163
  first_landings: 226
  snapshot_count: 1358
  replay_equal: true
  source_frames_verified: 340
repro:
  commit: 4a2b61c360be6891a2a9fe71d2e482df3bdd84a0
  command: >-
    PYTHONPATH=. .venv/bin/python knowledge/runs/run-i2914-meiji-statistics-shared-inputs/audit.py
    --output outputs/point-statistics-audit
artifacts:
  run_dir: knowledge/runs/run-i2914-meiji-statistics-shared-inputs
  report: knowledge/runs/run-i2914-meiji-statistics-shared-inputs/coverage.json
  metrics_coverage: knowledge/runs/run-i2914-meiji-statistics-shared-inputs/metrics-coverage.json
parents:
- run-i2733-meiji-event-labels-v4
- run-meiji-v5-identity-attribution-audit
relations: []
papers: []
tags: [meiji_4cam, multiview_v5, point_statistics, postgres]
---

multiview-v5 から確認済み69点と330打球を取り込み、31指標1,358セルを同じ計数・保留理由・IDで2回再生成した。個人321打球、ペア・A/B各302打球の帰属を取得した。試行間の未分類接触で番号を保留するS3の判定を取り込むと、94件のうち番号確定は先行統合の13件から7件になり、チームBの第1サーブ成功率の分母は6点から3点になった。個人・ペア・チームの3セルから辿った元映像フレームを延べ340件照合した。 [監査結果と再現](../../runs/run-i2914-meiji-statistics-shared-inputs/README.md)

本実行は、既存のシーンと帰属を同じ試合で結合できる範囲を記録する。標準パイプラインとS3閾値の採用判断には、それぞれの独立評価を用いる。
