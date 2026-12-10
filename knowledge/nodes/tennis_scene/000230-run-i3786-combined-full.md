---
id: run-i3786-combined-full
type: run
task: tennis_scene
sequence: 230
recorded_at: '2026-12-10'
title: 元動画からの3クリップの統合注釈と試合目録の検証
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
  elapsed_seconds: 8197.972
  completed_stages: 23
  physical_files: 2258
  runtime_locks: 0
  unreferenced_files: 0
  completed_annotation_workdirs_remaining: 0
  codex_attempts: 3
  codex_logged_commands: 182
  protected_annotation_accesses: 0
  ball_unknown_camera_frames: 0
  positions_difference_over_10px: 107
  joint_usable_positions: 4704
  reference_triangulated_frames: 1332
  generated_triangulated_frames: 1182
  event_kind_matches: 26
  event_subtype_matches: 21
  terminal_cause_matches: 3
  winner_team_matches: 3
  first_serve_number_matches: 3
  codex_input_tokens: 41626518
  codex_cached_input_tokens: 40717568
  codex_output_tokens: 192566
  format_extra_path_patterns: 198
  format_missing_path_patterns: 2
  format_changed_contracts: 282
repro:
  commit: f312ea206473d4c8aaac9c60bd28cdd54940d5ae
  command: bash outputs/issue-3786/run_combined_full.sh f312ea206473d4c8aaac9c60bd28cdd54940d5ae
artifacts:
  run_dir: knowledge/runs/run-i3786-combined-full
parents:
- run-i3786-combined-annotation-initial
---

同じ3クリップを、元動画と人の入力から切り出し、全23段を通して試合目録を作った。目録とチェックサム、既存の試合読込と選手ID読込が通り、公開シーンの配列名・dtype・shapeが既存と一致した。完成試合は2,258ファイルで、実行ロックと参照外ファイルは0件だった。 [実行、カメラ別の内訳と監査](../../runs/run-i3786-combined-full/README.md)

サーブ試行と終了原因・勝者は各3件すべて一致した。初回に空欄だったサーブ番号とリプレイ番号は、3件とも1と0を記録した。形式の機械比較は、独立した評価ラベル、索引が参照する部品、人数や候補数で変わる途中配列、生成と移行で異なる来歴キーに差を記録した。採用範囲を確定する前の実測として、研究サマリーの判断に添える。 [ファイル名の型と形式差](../../runs/run-i3786-combined-full/format-differences.json)
