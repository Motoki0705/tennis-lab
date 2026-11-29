---
id: run-i2914-meiji-statistics-shared-inputs
type: run
task: tennis_scene
sequence: 119
recorded_at: '2026-11-29'
title: 明治69クリップの確認済みスコアと共有幾何のPostgreSQL監査
issue: 2914
provider: codex
date: '2026-11-29'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v5 shared V4 inputs
  scoring_source: projects.json
  postgres: 17.12
  splits: {train: 47, val: 11, test: 11}
metrics:
  clip_count: 69
  confirmed_points: 69
  terminal_contacts_bound: 17
  shot_contacts: 330
  contact_height_measurements: 324
  contact_height_bins: 163
  first_landings: 226
  snapshot_count: 460
  replay_equal: true
  source_frames_verified: 64
repro:
  commit: bf8058f3ce871914c5bb22db3adc3c9cfcfd852a
  command: >-
    PYTHONPATH=. .venv/bin/python knowledge/runs/run-i2914-meiji-statistics-shared-inputs/audit.py
    --output outputs/point-statistics-audit
artifacts:
  run_dir: knowledge/runs/run-i2914-meiji-statistics-shared-inputs
  report: knowledge/runs/run-i2914-meiji-statistics-shared-inputs/coverage.json
parents:
- run-i2733-meiji-event-labels-v4
relations: []
papers: []
tags:
- meiji_4cam
- point_statistics
- postgres
---

確認済みスコアとV4共有幾何をPostgreSQLに取り込み、460セルで同じ分子・分母・根拠ID・除外理由を再生成した。69点で勝敗を取得し、17件でネット失点と最終打球を結合した。打点高が得られた324打球のうち、時間不確実性などを反映したビンを確定できたのは163打球だった。 [監査結果と再現](../../runs/run-i2914-meiji-statistics-shared-inputs/README.md)

共有入力の抽出可用性の記録であり、標準パイプラインや既存ビンの採否は従来のまま。S3帰属を含む監査は後続の入力で比較する。
