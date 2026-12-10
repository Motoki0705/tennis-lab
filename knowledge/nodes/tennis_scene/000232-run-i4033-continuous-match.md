---
id: run-i4033-continuous-match
type: run
task: tennis_scene
sequence: 232
recorded_at: '2026-12-10'
title: 先頭3クリップの動画から統計までの通し検証
issue: 4033
provider: codex
date: '2026-12-10'
status: failed
summary_impact: none
config:
  match_id: match_001
  clips: [clip_000, clip_001, clip_002]
  mode: reviewed_sequence
  fact_policy: strict
  stage_timeout_seconds: 14400
metrics:
  wall_seconds: 5108.537
  completed_stages: 11
  failing_stage_seconds: 92.595
  clip_002_frames: 1516
  runner_up_presence_frames: 990
  player_presence_frames: 1514
  codex_attempts: 0
  verified_partial_artifact_digests: 166
repro:
  commit: 42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56
  command: >-
    TENNIS_MATCH_STAGE_TIMEOUT_SECONDS=14400 .venv/bin/python -m src.tennis_scene.match_pipeline
    data/tennis_multiview/matches/match_001 --output "$RUN/reconstruction/match_001"
    --players-per-side 2 --annotation-parallel 3 --export-fps 59.94005994005994
    --external-assets "$ASSETS_ROOT" --clip clip_000 --clip clip_001 --clip clip_002
    --statistics-output "$RUN/statistics" --statistics-database cleanup --strict
artifacts:
  run_dir: knowledge/runs/run-i4033-continuous-match
  evidence: knowledge/runs/run-i4033-continuous-match/evidence.json
parents:
- run-i4033-match-statistics
relations: []
papers: []
tags: []
---

先頭から連続する3クリップの人手スコアを照合し、元動画から共有コート・人物と球の観測・3D候補と追跡まで進んだ。1516フレームの `clip_002` のカメラ間選手対応で、同じコート半面の採用境界にいた候補の1,514フレームに対して次点が990フレームあり、次点の出現比率65.39%が上限50%を超えた。入口は終了値1で停止した。

保存された11段の受領記録にある940ファイルの所在を照合し、うち166ファイルのSHA-256が一致した。Codexの試行は0回で、目録の公開と分析は後続に残った。実行コマンド、所要、保管範囲を [通し検証の記録](../../runs/run-i4033-continuous-match/README.md) に記載した。

この停止は指定した3クリップにおける入口の動作を示す。採用中の選手対応設定と標準pipelineの評価は引き続き研究サマリーの根拠に従う。

親が採用した固定校正と多視点追跡の経路で同じ3クリップを1回実行し、目録を公開した。既定は人の終了原因レビュー待ちで終了値3。明示したAIモードは3,132セルを保存した。 [再実行とレビューの手順](../../runs/run-i4033-continuous-match/direct-run.md)

人が3件の終了原因レビューを保存した後、同じコマンドで目録を再利用して終了値0で完了した。レビュー済み統計は3,240セル。公開試合ではレビューのチェックサム1行を反映した。 [再開時の実行証拠](../../runs/run-i4033-continuous-match/reviewed-resume.json)
