---
id: run-i3786-match-entry-before-ball-registration
type: run
task: tennis_scene
sequence: 226
recorded_at: '2026-12-09'
title: 元動画からの再構成とボール2D登録時の停止
issue: 3786
provider: codex
date: '2026-12-09'
status: failed
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
  cameras: 4
  fps: 59.94005994005994
metrics:
  exit_code: 1
  camera_clip_pairs_accepted: 12
  drift_ok: 6
  drift_warnings: 6
  reconstructed_upstream_clips: 3
  observations_seconds: 1933.073
  upstream_scenes_seconds: 288.003
  codex_turns: 0
repro:
  commit: 906d7cd1b83a6313aeee9d83005fb5b1a23a8f96
  command: .venv/bin/python -m src.tennis_scene.match_pipeline data/tennis_multiview/matches/match_001 --output outputs/issue-3786/complete/match_001 --players-per-side 2 --export-fps 59.94005994005994 --external-assets "$assets_root" --clip clip_000 --clip clip_001 --clip clip_033
artifacts:
  run_dir: knowledge/runs/run-i3786-match-entry-before-ball-registration
parents:
- run-i3786-three-clip-court-acceptance
---

共有training queueで、3クリップを元動画と人の作業から生成した。共有コートと独立ドリフトを完了し、全12組が使用可能だった。人物観測、コート向き、追跡、身体を含む元シーンまでは全3クリップで完了した。最初のボール2D登録で、Pythonのリストを厳密なタプル入力へ渡したため `VideoAnnotationInput` の検証が拒否した。終了値は1で、Codex呼び出しは0回だった。[コマンドと各段の記録](../../runs/run-i3786-match-entry-before-ball-registration/README.md)

停止箇所はボール2Dワーカーへの入力構築だった。共有コートの採用条件と研究サマリーの判断を引き継ぐ。学習とTensorBoard計測は対象外だった。
