---
id: run-i4181-match-ball-sol62
type: run
task: tennis_scene
sequence: 237
recorded_at: '2026-12-10'
title: GPT-6.2 Solのボール注釈で試合を再構成する3クリップ検証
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
  model: gpt-6.2-sol
  effort: max
  parallel: 3
  players_per_side: 2
  statistics_mode: reviewed_sequence
  fact_policy: strict
metrics:
  exit_code: 3
  queue_wall_seconds: 8213.765
  annotation_wall_seconds: 2132.07
  observation_seconds: 3122.748
  codex_attempts: 3
  ball_3d_valid_frames:
  - 263
  - 540
  - 972
  physical_files: 1145
  codex_cache_write_input_tokens: 0
  codex_cached_input_tokens: 37749888
  codex_input_tokens: 38570921
  codex_output_tokens: 218103
  codex_reasoning_output_tokens: 111703
artifacts:
  run_dir: knowledge/runs/run-i4181-match-ball-sol62
  evidence: knowledge/runs/run-i4181-match-ball-sol62/evidence.json
  log: .training_queue/logs/0-8203128220081745130_2026-12-10T03-02-59-918254869Z_143668_i4181-gpt-6-2-sol.log
  output_dir: .claude/worktrees/parent-3780-issue-4181-primary/outputs/issue-4181/new-route-gpt-6.2-sol
parents:
- run-i4033-continuous-match
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: 937a6f9f7daf230b6776e17a11cdf010455c5683
  command: TENNIS_MATCH_STAGE_TIMEOUT_SECONDS=14400 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=1 .venv/bin/python -m src.tennis_scene.match_pipeline data/tennis_multiview/matches/match_001
    --output "$RUN/reconstruction/match_001" --players-per-side 2 --annotation-parallel
    3 --annotation-model gpt-6.2-sol --codex-binary "$CODEX_BINARY" --export-fps 59.94005994005994
    --external-assets "$ASSETS_ROOT" --clip clip_000 --clip clip_001 --clip clip_002
    --statistics-output "$RUN/statistics" --statistics-database cleanup --strict
---

実行時の読み取り境界に不備があり、モデル比較の入力として失効した。受領記録の `clip_002.attempt-1.log.jsonl` の32行目では、Codex が作業ディレクトリの外にあるボール検出重みの一覧と試合入口のソースを読み取った。この証拠はソース・重みの置き場へのアクセスを示す。以下の所要とファイルは初回実行の診断用に保持する。

`gpt-6.2-sol` の `max` で、連続する3クリップを元動画から1回で処理した。公開目録と終了原因の保存が完了し、入口は終了値3でレビュー待ちに入った。Codex は各クリップで初回の試行に成功した。ボール3Dの有効フレーム数はクリップ順に 263, 540, 972。公開したボール位置の SHA-256 はコート向きと3Dシーンの来歴の両方に一致した。 [段・イベント・来歴の実測値](../../runs/run-i4181-match-ball-sol62/evidence.json)

初回の所要と出力は、読み取り境界の不備を調べる診断記録として残す。モデル比較には再実行の注釈を使う。 [Solの隔離版](000240-run-i4181-match-ball-sol62-isolated.md)
