---
id: run-i3786-match-entry-court-seeds
type: run
task: tennis_scene
sequence: 222
recorded_at: '2026-12-08'
title: 3クリップのコート候補収集と参照パスの停止
issue: 3786
provider: codex
date: '2026-12-08'
status: failed
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
  cameras: 4
  fps: 59.94005994005994
metrics:
  exit_code: 1
  media_exports: 3
  court_candidate_crops: 144
  court_candidate_homographies: 74
  standalone_gate_acceptances: 16
  court_source_frame_hash_pairs: 12
  court_seeds_seconds: 260.049
  codex_turns: 0
repro:
  commit: 33522df18fed688e51cae4e6dd20cf3abc92b1ad
  command: .venv/bin/python -m src.tennis_scene.match_pipeline data/tennis_multiview/matches/match_001 --output outputs/issue-3786/fixed/match_001 --players-per-side 2 --export-fps 59.94005994005994 --external-assets "$assets_root" --clip clip_000 --clip clip_001 --clip clip_033
artifacts:
  run_dir: knowledge/runs/run-i3786-match-entry-court-seeds
parents:
- run-i3786-match-entry-first-attempt
---

共有training queueで試合入口を3クリップに実行した。別の出力先への元資料の複製、12視点クリップの書き出し、コート候補の収集を完了した。144候補のうち74件に行列があり、16件が単独検出の採用条件を満たした。候補ファイル4件のチェックサムと、カメラ・クリップの組ごとの元媒体とRGBフレームのハッシュ12組を照合した。[コマンドと段ごとの観測](../../runs/run-i3786-match-entry-court-seeds/README.md)

共有コート準備が最初の候補参照を解決するとき、参照の先頭要素が出力ルートの予約名と衝突し、終了値1で停止した。共有コートの当てはめとCodex呼び出しは0回だった。この実行は候補生成と照合の根拠となる。既存のコート決定方式と研究サマリーの判断を引き継ぐ。学習とTensorBoard計測は対象外とした。
