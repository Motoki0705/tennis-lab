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
  confirmed_landing_decisions: 145
  return_in_play_observable_points: 41
  shot_contacts: 330
  individual_attributions: 321
  pair_attributions: 302
  serve_attempts: 94
  attempts_with_known_number: 7
  first_serve_candidates_excluded_for_own_result: 3
  contact_height_measurements: 324
  contact_height_bins: 163
  first_landings: 226
  snapshot_count: 1358
  snapshot_complete: 52
  snapshot_partial: 775
  snapshot_unavailable: 531
  replay_equal: true
  source_frames_verified: 340
repro:
  commit: c9d76f7a4ffc1b4451e0dfe587b3bd5b5c530d4a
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

multiview-v5 から確認済み69点と330打球を取り込み、31指標1,358セルを再生成した。同じ入力で計数・保留理由・根拠ID・保存IDが一致し、個人・ペア・チームの3セルから元映像フレームを延べ340件照合した。Bの第1サーブ成功率は結果依存で番号が確定した3点を除外し、分母3から0になった。初回着地226打球のうち145打球で確認済み判定を得た。未観測の条件該当を保留に含めた結果、打点高などの条件付き得点率の11セルが complete から partial になった。 [前回との比較、全指標と再現手順](../../runs/run-i2914-meiji-statistics-shared-inputs/README.md)

本実行は、既存のシーンと帰属を同じ試合で結合できる範囲を記録する。標準パイプラインとS3閾値の採用判断には、それぞれの独立評価を用いる。
