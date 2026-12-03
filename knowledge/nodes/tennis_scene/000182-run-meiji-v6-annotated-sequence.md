---
id: run-meiji-v6-annotated-sequence
type: run
task: tennis_scene
sequence: 182
recorded_at: '2026-12-03'
title: 明治 V6 の詳細イベント注釈によるポイントとスコアのベースライン
issue: 3279
provider: codex
date: '2026-12-03'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam
  split_counts: {train: 47, val: 11, test: 11}
  condition: detailed_annotations
  competition_rules: jsta-2021.v1
  observation_policy: service
  device: cpu
metrics:
  observed_unknown:
    local_winner_end: {correct: 36, decided: 36, reference: 69}
    terminal_cause: {correct: 35, decided: 35, reference: 62}
    serve_matched: {matched: 85, predicted: 85, reference: 94}
    score_after: {unique_correct: 1, unique: 1, includes_reference: 11, reference: 69}
    game_ends: {correct: 1, detected: 1, reference: 9}
    stop: clip_011
    score_steps: 74
    score_chain_interrupted: 62
    resumed: 0
    later_constraints: {affected: 68, serving_team: 17, court_end: 7, game_boundary_reference: 18}
  observed_c2:
    score_after: {unique_correct: 6, unique: 6, includes_reference: 11, reference: 69}
  oracle_clip_c2:
    score_after: {unique_correct: 35, unique: 35, includes_reference: 69, reference: 69}
    whole_score_path_included: true
artifacts:
  run_dir: knowledge/runs/run-meiji-v6-annotated-sequence
  report: knowledge/runs/run-meiji-v6-annotated-sequence/README.md
  metrics: knowledge/runs/run-meiji-v6-annotated-sequence/metrics.json
  by_clip: knowledge/runs/run-meiji-v6-annotated-sequence/points.csv
repro:
  commit: 726fe7520e99386c1712ec7d6516d3a28d677f0f
  command: .venv/bin/python -m src.tennis_scene.analytics.point_outcome.sequence --boundaries observed --opening unknown
parents:
  - run-i2937-auto-point-rule-stream
  - run-i2938-auto-score-ledger
relations: []
papers: []
tags: [meiji_4cam, analytics, score]
---

## 考察 / Findings

観測境界の74候補のうち38件で点結果を保留した。レビュー修正前と比べ、各 observed 条件でサービス結果10試行、勝者・終了原因9点候補が確定から保留に変わった。C4 は11点のスコア遷移を得てから `clip_011` のサーブ再開を解けずに停止した。境界を与える診断では69点を進め、全得点列が候補に残った。次のサーブチームの観測と参照状態を組み合わせると、影響を受けた68点中17点で先行点の勝者を絞れた。後続観測の利用には、停止や余分な点境界を保持したまま前後の観測を照合できる方式が必要になる。 [設定、参照監査、比較と失敗の分類](../../runs/run-meiji-v6-annotated-sequence/README.md)
