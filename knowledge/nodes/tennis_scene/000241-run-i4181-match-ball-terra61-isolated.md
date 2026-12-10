---
id: run-i4181-match-ball-terra61-isolated
type: run
task: tennis_scene
sequence: 241
recorded_at: '2026-12-11'
title: GPT-6.1 Terra隔離版で外部検出器の利用を確認した3クリップ実行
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
  input_isolation: linux_landlock
metrics:
  exit_code: 3
  queue_wall_seconds: 8872.604
  annotation_wall_seconds: 2670.281
  observation_seconds: 3059.856
  codex_attempts: 3
  ball_3d_valid_frames:
  - 263
  - 540
  - 971
  physical_files: 1145
  codex_cache_write_input_tokens: 0
  codex_cached_input_tokens: 79555328
  codex_input_tokens: 80938247
  codex_output_tokens: 216695
  codex_reasoning_output_tokens: 129537
  permission_denied_commands: 8
  permission_denied_messages: 10
artifacts:
  run_dir: knowledge/runs/run-i4181-match-ball-terra61-isolated
  evidence: knowledge/runs/run-i4181-match-ball-terra61-isolated/evidence.json
  log: .training_queue/logs/0-8203108342610373750_2026-12-10T08-34-17-389626249Z_3017039_i4181-gpt-6-1-terra-isolated.log
  output_dir: .claude/worktrees/parent-3780-issue-4181-primary/outputs/issue-4181/isolation-retry-gpt-6.1-terra
parents:
- run-i4181-match-ball-terra61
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
    3 --annotation-model gpt-6.1-terra --codex-binary "$CODEX_BINARY" --export-fps
    59.94005994005994 --external-assets "$ASSETS_ROOT" --clip clip_000 --clip clip_001
    --clip clip_002 --statistics-output "$RUN/statistics" --statistics-database cleanup
    --strict
---

`gpt-6.1-terra` / `max` の隔離版を新規出力先で1回起動し、3クリップを処理した。再構成28段と公開目録が完成し、入口は終了値3で人の終了原因レビュー待ちに入った。各クリップのCodex試行は1回。球3D有効フレーム数は `clip_000` から順に 263, 540, 971。公開された球座標のSHA-256は、同じ注釈を使ったコート向きと公開3Dの来歴に一致した。 [段・イベント・来歴の実測値](../../runs/run-i4181-match-ball-terra61-isolated/evidence.json)

2026-12-11 の人の判断で GPT-6.1 Terra は今回は不採用となった。`clip_002.attempt-1.log.jsonl` 68行目でGitHubからTrackNetFastの重みを取得し、79行目で読み込んだ。81・89行目では重みをモデルに読み込み、同期済み `cam0` のフレームでCPU推論を実行して終了値0を返した。112行目の長い検出は終了値143。検出座標の最終注釈への寄与は未確認。全378コマンドのうち8件に権限拒否が計10回記録された。この実行はローカルファイル隔離とネットワーク由来の検出器を調べる診断記録として残す。 [比較と再現手順](000239-group-i4181-match-ball-annotation.md)
