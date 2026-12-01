---
id: run-i2961-unsegmented-auto-pilot
type: run
task: tennis_scene
sequence: 131
recorded_at: '2026-11-30'
title: 明治4カメラ未分割映像150〜450秒のAuto統計
issue: 2961
provider: codex
date: '2026-11-30'
status: done
config:
  dataset: meiji_4cam/video_000
  range_seconds: [150, 450]
  boundaries: observed
  statistics_version: analytics_statistics.v10
metrics:
  window_seconds: 231.247067
  oracle_clips_covered: 12
  oracle_points: 12
  saved_points: 9
  matched_points: 8
  extra_points: 1
  missed_points: 4
  opening_serves_matched: 0
  serve_attempts_matched: 0
  terminal_causes_correct: 0
  winning_teams_correct: 0
  score_cells_unavailable: 24
  gpu_job_wall_seconds: 14644.0
summary_impact: none
repro:
  commit: 76febf44e33300b00e360118100b84fbe26e7da9
  command: bash knowledge/runs/run-i2961-unsegmented-auto-pilot/repro.sh
artifacts:
  run_dir: knowledge/runs/run-i2961-unsegmented-auto-pilot
  report: knowledge/runs/run-i2961-unsegmented-auto-pilot/README.md
  evidence: knowledge/runs/run-i2961-unsegmented-auto-pilot/evidence.json
  evaluation: knowledge/runs/run-i2961-unsegmented-auto-pilot/evaluation.json
  extrapolation: knowledge/runs/run-i2961-unsegmented-auto-pilot/extrapolation.json
  chunk_grid_audit: knowledge/runs/run-i2961-unsegmented-auto-pilot/chunk-grid-audit.json
parents:
- run-i2961-window-selection
- run-i2937-auto-point-rule-stream
relations: []
papers: []
tags:
- meiji_4cam
- auto_windows
- analytics
---

## 考察 / Findings

同期映像150〜450秒の9窓からボール・選手の3Dとauto_linkを生成し、observed境界のAuto ingestと統計v10まで完了した。
窓は正解12本の必須区間をすべて覆った。保存された9点はすべて窓全体で、時刻の重なりで対応した点は8/12、余分1、欠け4。
開始サーブは0/12、試行の時刻一致は0/15。終了原因は根拠のある参照10点、勝者チームは12点に対して決定0だった。
同じ12本にC3のoracleとobservedを適用した保存結果は、いずれも点12/12、開始サーブ11/12、試行13/15、終了原因6/10、勝者チーム7/12。
試験区間はtrain 10・val 1・test 1で、主に開発標本の結果である。
旧チャンクでは6元フレームが欠け、窓に重なる3フレームは2段目の窓メディアに含まれていた。
修正後の軸の境界を監査し、新しいデータでの計測は #2992 に引き継いだ。

GPUジョブの壁時計実測は4時間04分04秒。全長の外挿は26.40〜27.06 GPUジョブ時間、CPU工程7.40〜7.50時間、178〜182 GiB。
試験の判断材料を残す。全長の実行可否と既定構成への採用は、この後の評価に委ねる。
[比較・実測・再現手順](../../runs/run-i2961-unsegmented-auto-pilot/README.md)
