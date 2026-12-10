---
id: run-i4181-match-ball-sol62-isolated
type: run
task: tennis_scene
sequence: 240
recorded_at: '2026-12-11'
title: GPT-6.2 Solの隔離版ボール注釈と試合構築の実測
issue: 4181
provider: codex
date: '2026-12-10'
status: done
config:
  match_id: match_001
  clips:
  - clip_000
  - clip_001
  - clip_002
  model: gpt-6.2-sol
  effort: max
  parallel: 3
  players_per_side: 2
  statistics_mode: reviewed_sequence
  fact_policy: strict
  input_isolation: linux_landlock
metrics:
  exit_code: 3
  queue_wall_seconds: 7834.119
  annotation_wall_seconds: 2001.266
  observation_seconds: 2990.891
  codex_attempts: 3
  ball_3d_valid_frames:
  - 263
  - 541
  - 973
  physical_files: 1145
  codex_cache_write_input_tokens: 0
  codex_cached_input_tokens: 34884224
  codex_input_tokens: 35685450
  codex_output_tokens: 211456
  codex_reasoning_output_tokens: 106975
  permission_denied_commands: 10
  permission_denied_messages: 11
artifacts:
  run_dir: knowledge/runs/run-i4181-match-ball-sol62-isolated
  evidence: knowledge/runs/run-i4181-match-ball-sol62-isolated/evidence.json
  log: .training_queue/logs/0-8203108342129232618_2026-12-10T08-34-17-870767381Z_3017077_i4181-gpt-6-2-sol-isolated.log
  output_dir: .claude/worktrees/parent-3780-issue-4181-primary/outputs/issue-4181/isolation-retry-gpt-6.2-sol
parents:
- run-i4181-match-ball-sol62
- run-i4033-continuous-match
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: b8d05e8c25114e532d07da8b95a01f746e10f91d
  command: TENNIS_MATCH_STAGE_TIMEOUT_SECONDS=14400 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=1 .venv/bin/python -m src.tennis_scene.match_pipeline data/tennis_multiview/matches/match_001
    --output "$RUN/reconstruction/match_001" --players-per-side 2 --annotation-parallel
    3 --annotation-model gpt-6.2-sol --codex-binary "$CODEX_BINARY" --export-fps 59.94005994005994
    --external-assets "$ASSETS_ROOT" --clip clip_000 --clip clip_001 --clip clip_002
    --statistics-output "$RUN/statistics" --statistics-database cleanup --strict
---

`gpt-6.2-sol` / `max` の隔離版を新規出力先で1回起動し、3クリップを処理した。再構成28段と公開目録が完成し、入口は終了値3で人の終了原因レビュー待ちに入った。各クリップのCodex試行は1回。球3D有効フレーム数は `clip_000` から順に 263, 541, 973。公開された球座標のSHA-256は、同じ注釈を使ったコート向きと公開3Dの来歴に一致した。 [段・イベント・来歴の実測値](../../runs/run-i4181-match-ball-sol62-isolated/evidence.json)

完了段の記録と照合した3ログの221コマンドを監査した。外部取得0件、検出器の読み込み・推論0件。検出器名が現れた `clip_002` の17行目は、`find_spec` によるライブラリの有無の確認だった。権限拒否は10コマンドで計11メッセージ。

比較CLIで既存注釈・基準のGPT-6.1 Sol・この実行の3入力を実動画3クリップ×4視点に照合した。この結果は固定3クリップの試合入口の検証に用いる。試合入口での既定モデルの採否はグループの人の判断に記録した。 [比較と再現手順](000239-group-i4181-match-ball-annotation.md)
