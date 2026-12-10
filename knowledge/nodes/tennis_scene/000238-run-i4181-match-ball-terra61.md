---
id: run-i4181-match-ball-terra61
type: run
task: tennis_scene
sequence: 238
recorded_at: '2026-12-10'
title: GPT-6.1 Terraのボール注釈で試合を再構成する3クリップ検証
issue: 4181
provider: codex
date: '2026-12-10'
status: failed
config:
  match_id: match_001
  clips:
  - clip_000
  - clip_001
  - clip_002
  model: gpt-6.1-terra
  effort: max
  parallel: 3
  players_per_side: 2
  statistics_mode: reviewed_sequence
  fact_policy: strict
metrics:
  exit_code: 3
  queue_wall_seconds: 7939.754
  annotation_wall_seconds: 2251.22
  observation_seconds: 3003.24
  codex_attempts: 3
  ball_3d_valid_frames:
  - 263
  - 540
  - 976
  physical_files: 1145
  codex_cache_write_input_tokens: 0
  codex_cached_input_tokens: 59336960
  codex_input_tokens: 60767892
  codex_output_tokens: 169094
  codex_reasoning_output_tokens: 90996
artifacts:
  run_dir: knowledge/runs/run-i4181-match-ball-terra61
  evidence: knowledge/runs/run-i4181-match-ball-terra61/evidence.json
  log: .training_queue/logs/0-8203126774009691495_2026-12-10T03-27-05-990308504Z_333246_i4181-gpt-6-1-terra.log
  output_dir: .claude/worktrees/parent-3780-issue-4181-primary/outputs/issue-4181/new-route-gpt-6.1-terra
parents:
- run-i4033-continuous-match
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: d38c8d3bc2e541b26cdc3517943e9e64953108bb
  command: TENNIS_MATCH_STAGE_TIMEOUT_SECONDS=14400 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=1 .venv/bin/python -m src.tennis_scene.match_pipeline data/tennis_multiview/matches/match_001
    --output "$RUN/reconstruction/match_001" --players-per-side 2 --annotation-parallel
    3 --annotation-model gpt-6.1-terra --codex-binary "$CODEX_BINARY" --export-fps
    59.94005994005994 --external-assets "$ASSETS_ROOT" --clip clip_000 --clip clip_001
    --clip clip_002 --statistics-output "$RUN/statistics" --statistics-database cleanup
    --strict
---

既存の球座標とイベントを読み取ったため、モデル比較の入力として失効した。`clip_000.attempt-1.log.jsonl` の58・64行目で重みを読み、159行目で既存のシーンを読み、186行目で既存の球座標から注釈を生成した。座標がある1,052点はすべて既存座標と小数第2位まで一致した。以下の所要とファイルは初回実行の診断用に保持する。

`gpt-6.1-terra` の `max` で、連続する3クリップを元動画から1回で処理した。公開目録と終了原因の保存が完了し、入口は終了値3でレビュー待ちに入った。Codex は各クリップで初回の試行に成功した。ボール3Dの有効フレーム数はクリップ順に 263, 540, 976。公開したボール位置の SHA-256 はコート向きと3Dシーンの来歴の両方に一致した。 [段・イベント・来歴の実測値](../../runs/run-i4181-match-ball-terra61/evidence.json)

2026-12-11 の人の判断で GPT-6.1 Terra は今回は不採用となった。既存座標の写しを含む初回の所要と出力は、読み取り境界の不備を調べる診断記録として残す。 [Terraの隔離再実行と外部検出器の記録](000241-run-i4181-match-ball-terra61-isolated.md)
