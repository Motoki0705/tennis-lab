---
id: run-match-input-migration
type: run
task: tennis_scene
sequence: 207
recorded_at: '2026-12-08'
date: '2026-12-07'
title: 試合単位の入力移行と移行前のWeb基準
issue: 3782
provider: codex
status: done
summary_impact: none
metrics:
  synchronized_cameras: 4
  confirmed_scores: 69
  same_inode_media: 282
  preserved_source_files: 353
  baseline_metric_snapshots: 3412
artifacts:
  run_dir: knowledge/runs/run-match-input-migration
---

明治4カメラの1試合を `match_001` に変換した。全69区間と確定カウント、4台の時差、試合設定の不一致は0件だった。元動画4本、付属音声2本、クリップ映像276本は変換前後で同じデバイスとinodeを参照する。移行前のWeb用DBから69点と3,412件の統計セルを含むエクスポートを保存した。モデルや統計の採用判断はこの移行で変更していないため、研究要約の更新は不要と判断した。 [実行記録](../../runs/run-match-input-migration/README.md)
