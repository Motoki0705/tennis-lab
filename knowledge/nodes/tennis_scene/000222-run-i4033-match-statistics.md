---
id: run-i4033-match-statistics
type: run
task: tennis_scene
sequence: 222
recorded_at: '2026-12-10'
title: 動画から試合統計までの入口と実データの検証
issue: 4033
provider: codex
date: '2026-12-10'
status: done
summary_impact: none
config:
  database: PostgreSQL 17
  legacy_comparison_mode: reviewed_sequence
  generated_match_mode: annotated_sequence
  generated_match_policy: strict
metrics:
  legacy_comparison_clips: 69
  matching_table_counts: 32
  tables_with_differing_counts: 0
  rows_per_database: 10198
  matching_statistic_cells: 3412
  differing_statistic_cells: 0
  generated_clips: 3
  generated_projected_points: 3
  generated_points_with_confirmed_winner: 1
  generated_complete_cells: 183
  generated_partial_cells: 138
  generated_unavailable_cells: 2771
  generated_statistics_reuse_seconds: 5.631
repro:
  commit: 42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56
  command: >-
    .venv/bin/python "$BUNDLE/compare_reviewed.py" "$RUN/parity" &&
    .venv/bin/python "$BUNDLE/check_generated.py" "$GENERATED_MATCH" "$RUN/generated"
artifacts:
  run_dir: knowledge/runs/run-i4033-match-statistics
  table_counts: knowledge/runs/run-i4033-match-statistics/evidence/table-counts.json
  parity: knowledge/runs/run-i4033-match-statistics/evidence/reviewed-parity.json
  generated: knowledge/runs/run-i4033-match-statistics/evidence/generated.json
  cells: knowledge/runs/run-i4033-match-statistics/evidence/cells.json
  sequence: knowledge/runs/run-i4033-match-statistics/evidence/sequence.json
  execution: knowledge/runs/run-i4033-match-statistics/evidence/execution.json
parents:
- run-i3992-annotation-wording
relations: []
papers: []
tags: []
---

69クリップの `match_001` を同じ分析コードと同じ監査済み方針で比較し、旧Web手順と新しい入口で32表の行数と3,412統計セルが一致した。

#3786 が生成した3クリップでは、人手スコアの連鎖が `clip_033` の手前で途切れ、既定のレビュー済みモードは終了原因を保存する前に停止した。明示したAIモードでは3点が抽出され、3,092セルの統計が生成された。`clip_033` の勝者は末尾のライン際の着地を解決できず、観測されたイベントの最小コスト経路でAとBの両候補が残った。

入口をつないだときの動作と数値の一致を確認した。標準pipelineのモデル選定と推定精度の判断は、引き続き研究サマリーに記載した評価に従う。対象版、実行コマンド、段ごとの受領記録、再開と専用DBの削除を [検証記録](../../runs/run-i4033-match-statistics/README.md) に残した。
