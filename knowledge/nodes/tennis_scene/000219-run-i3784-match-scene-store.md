---
id: run-i3784-match-scene-store
type: run
task: tennis_scene
sequence: 219
recorded_at: '2026-12-08'
title: 試合内の再構成ストア移行とWeb統計の照合
issue: 3784
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config:
  match_id: match_001
  device: cpu
metrics:
  loaded_clips: 69
  match_manifest_files: 36599
  identical_non_identity_arrays: 2484
  automatic_identity_rows: 276
  preserved_annotation_and_evaluation_files: 145
  matching_web_statistics_cells: 3412
  matching_web_table_row_id_sets: 14
repro:
  commit: 37a95d577e7652db01e98c88579e83bb662b190c
  command: .venv/bin/python -m src.tennis_scene.match_manifest verify data/tennis_multiview/matches/match_001
artifacts:
  run_dir: knowledge/runs/run-i3784-match-scene-store
parents:
- run-match-input-migration
- run-i3783-match-annotation-migration
---

採用済みの再構成を `match_001` 内の1系統のストアに移し、69クリップの読み込みと元シーンまでの依存鎖を確認した。選手ID以外の2,484配列は採用元とバイト一致し、選手IDの276行は自動連結のサイドカーと一致した。目録の36,599ファイルを照合し、注釈と評価の145ファイルのバイト列を保った。

試合ディレクトリから構築したWeb用DBを同じ集計版の旧配置対照と比較し、3,412セルの値・区間・件数・状態・確認根拠、主要14表の行数・行IDがすべて一致した。固定v18基準との差727セルは、同じ旧配置を使ったv19の対照でも再現した。 [移行・比較の記録と再現手順](../../runs/run-i3784-match-scene-store/README.md)

マージ済みmainで目録の検証と標準APIの69件を再確認した。試合目録がWeb実測時と一致し、実測版とマージ済みmainの構築・集計コードに差分が0件だったため、Webの比較結果を引き継いだ。 [マージ後の照合](../../runs/run-i3784-match-scene-store/evidence/post-merge-main.json)

保存場所と来歴を切り替え、同じ再構成配列と集計版の結果を照合したため、標準pipelineの採用モデルと研究サマリーの評価判断を引き継ぐ。
