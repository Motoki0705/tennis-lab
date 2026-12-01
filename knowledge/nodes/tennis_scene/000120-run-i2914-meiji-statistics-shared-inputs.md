---
id: run-i2914-meiji-statistics-shared-inputs
type: run
task: tennis_scene
sequence: 120
recorded_at: '2026-11-29'
title: 明治V5の69クリップのポイント統計と根拠のPostgreSQL監査
issue: 2914
provider: codex
date: '2026-11-30'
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
  continuation_supported_landing_calls: 145
  independently_confirmed_landing_calls: 0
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
  snapshot_complete: 43
  snapshot_partial: 313
  snapshot_unavailable: 1002
  replay_equal: true
  source_frames_verified: 340
  right_lane_b_excluded_landings_traced: 21
repro:
  commit: 4eb475fb28f874668ec46cdf03038ea28bcd9ed8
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

multiview-v5 の69点・330打球で31指標1,358セルを再生成した。結果に依存する確定経路を分子・分母から外すと、unavailable は531から1,002セルになった。観測着地は226打球、継続や返球でインの裏づけが得られたのは145打球で、独立したライン判定を採用できた打球は0だった。Bの右レーン着地アウト率で除外された21打球は、経路・除外理由と元映像フレームから確認できた。第2サーブ時得点率は、直前のfaultで番号を確定できたBの3点から2/3を得た。2回の生成で計数・保留／除外理由・根拠ID・保存IDが一致し、個人・ペア・チームの3セルから元映像フレームを延べ340件照合した。 [前回との比較、全指標と再現手順](../../runs/run-i2914-meiji-statistics-shared-inputs/README.md)

本実行は、既存のシーンと帰属を同じ試合で結合できる範囲を記録する。標準パイプラインとS3閾値の採用判断には、それぞれの独立評価を用いる。
