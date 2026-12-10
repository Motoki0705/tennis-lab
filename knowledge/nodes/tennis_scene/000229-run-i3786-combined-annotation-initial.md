---
id: run-i3786-combined-annotation-initial
type: run
task: tennis_scene
sequence: 229
recorded_at: '2026-12-09'
title: 統合Codex注釈の初回3クリップ比較
issue: 3786
provider: codex
date: '2026-12-09'
status: done
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_033]
  model: gpt-6.1-sol
  effort: max
  parallel: 3
metrics:
  exit_code: 0
  upstream_files_verified: 1471
  codex_attempts: 3
  ball_unknown_camera_frames: 0
  positions_difference_over_10px: 120
  joint_usable_positions: 4792
  reference_triangulated_frames: 1332
  generated_triangulated_frames: 1204
  event_kind_matches: 26
  event_subtype_matches: 24
  terminal_cause_matches: 3
  winner_team_matches: 3
  first_serve_number_matches: 0
  codex_logged_commands: 144
  protected_annotation_accesses: 0
  codex_input_tokens: 30277732
  codex_cached_input_tokens: 29254528
  codex_output_tokens: 182975
repro:
  commit: 08a6575dc132f266d098ce438ff1d0a4f117adfe
  command: timeout --kill-after=15s 12000s .venv/bin/python -u outputs/issue-3786/run_combined_stage.py 08a6575dc132f266d098ce438ff1d0a4f117adfe
artifacts:
  run_dir: knowledge/runs/run-i3786-combined-annotation-initial
parents:
- run-i3786-ball-registration-acceptance
---

既存の再構成から3クリップの統合AI注釈と三角測量を実行した。各クリップは1回のCodex実行で完了し、両出力とフレーム軸が検証を通った。既存注釈との比較では、ボール座標差のカメラ別中央値は0.10〜0.57画素、イベントの種類は26件中26件、細分類は24件一致した。終了原因と人のスコアから求めた勝者は各3件一致した。 [カメラ別の内訳、所要、利用量と来歴](../../runs/run-i3786-combined-annotation-initial/README.md)

全ログで既存注釈へのアクセスは0件だった。第1サーブ番号が3クリップで空欄になり、作業ディレクトリ外の `/tmp` に途中ファイルが残った。採用構成と研究サマリーの判断はこの試行では更新せず、修正後に元動画からの通し実行で出力と作業範囲を確認する。
