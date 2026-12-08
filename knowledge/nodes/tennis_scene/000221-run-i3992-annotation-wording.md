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
  candidate_inventory_files: 36605
  retired_paths: 2484
  retired_array_paths_reused_by_inode: 2277
  runtime_locks_in_candidate: 0
  equivalent_db_tables: 40
  matching_db_row_id_sets: 26
  equivalent_statistic_cells: 3412
  equivalent_preparation_arrays: 420
  verified_dry_run_paths: 5178
  new_text_bytes: 47827806
  rebuilt_inventory_bytes: 7146220
repro:
  commit: 259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4
  command: >-
    PYTHONPATH=. .venv/bin/python "$BUNDLE/rebind.py" stage --source "$MATCH" --output "$INTERMEDIATE" &&
    PYTHONPATH=. .venv/bin/python "$BUNDLE/prune_stage.py" --match "$MATCH" --previous "$INTERMEDIATE" --output "$STAGE"
artifacts:
  run_dir: knowledge/runs/run-i3992-annotation-wording
  staging: knowledge/runs/run-i3992-annotation-wording/evidence/staging.json
  retirement_summary: knowledge/runs/run-i3992-annotation-wording/evidence/retirement-summary.json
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

注釈69本の承認された4欄を326か所置き換え、その他のバイトを照合した。確定済みの人のレビューは入力SHA-256を38件付け替え、合成した69ポイントの終了原因が一致した。別の試合ツリーでシーン参照を更新し、`clip_027` のイベント成分記述子が標準のCPU再実行とバイト一致することを確かめた。

標準の依存鎖をたどり、今回参照が外れた2,484パスを候補から外した。目録を再生成して変換前と同じ36,605項目の検証を通し、69クリップを標準APIで読んだ。旧パスの配列2,277件は候補の新しいパスがハードリンクで再利用する。置換・取り除きの対象2,694パスは元の試合でSHA-256を照合した。

変換前と同じコミットで分析DBとWebを構築し、40表の行数、主要な行ID、統計3,412セルを照合した。学習準備も保存済みの69アーカイブ・420配列と一致した。参照と自由記述の更新を検証した結果を記録し、標準pipelineの採用モデルと研究サマリーの判断を引き継ぐ。

親が候補を独自に照合し、2026-12-08に `match_001` に適用した。作業ディスクと保管ディスクの目録検証に合格し、両方の `SHA256SUMS` が一致した。人のレビューを合成した69ポイントと分析用の69クリップは適用後に読み込めた。退避した2,694ファイルと受領記録が揃っている間は作業ディスクの試合を復旧できる。 [親による照合・適用の結果と復旧手順](../../runs/run-i3992-annotation-wording/README.md#親による適用と復旧)
