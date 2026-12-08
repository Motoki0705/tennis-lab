---
id: run-i3992-annotation-wording
type: run
task: tennis_scene
sequence: 221
recorded_at: '2026-12-08'
title: 注釈の文言と参照の付け替え
issue: 3992
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config:
  match_id: match_001
  device: cpu
metrics:
  clips: 69
  wording_replacements: 326
  remaining_version_terms: 0
  rebound_review_inputs: 38
  equivalent_final_outcomes: 69
  original_array_and_video_paths_verified: 32975
  equivalent_db_tables: 40
  matching_db_row_id_sets: 26
  equivalent_statistic_cells: 3412
  equivalent_preparation_arrays: 420
  verified_dry_run_paths: 2694
  new_text_bytes: 47827806
repro:
  commit: 259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4
  command: >-
    PYTHONPATH=. .venv/bin/python "$BUNDLE/rebind.py" stage --source "$MATCH" --output "$STAGE"
artifacts:
  run_dir: knowledge/runs/run-i3992-annotation-wording
  staging: knowledge/runs/run-i3992-annotation-wording/evidence/staging.json
  web_comparison: knowledge/runs/run-i3992-annotation-wording/evidence/web-comparison.json
  preparation: knowledge/runs/run-i3992-annotation-wording/evidence/preparation.json
  apply_dry_run: knowledge/runs/run-i3992-annotation-wording/evidence/apply-dry-run.json
parents:
- run-i3784-match-scene-store
- run-i3927-match-learning-inputs
relations: []
papers: []
tags: []
---

注釈69本の承認された4欄を326か所置き換え、その他のバイトを照合した。確定済みの人のレビューは入力SHA-256を38件付け替え、合成した69ポイントの終了原因が一致した。別の試合ツリーでアクティブなシーン参照を更新し、`clip_027` のイベント成分記述子が標準のCPU再実行とバイト一致することを確かめた。

変換前と同じコミットで分析DBとWebを構築し、40表の行数、主要な行ID、統計3,412セルを照合した。学習準備も保存済みの69アーカイブ・420配列と一致した。参照と自由記述の更新を検証した結果を記録し、標準pipelineの採用モデルと研究サマリーの判断を引き継ぐ。 [比較結果・適用と復旧の手順](../../runs/run-i3992-annotation-wording/README.md)
