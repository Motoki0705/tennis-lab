---
id: run-i2775-player-identity-cache-regression
type: run
task: tennis_scene
sequence: 114
recorded_at: '2026-11-29'
title: 選手ID連結の本番コアを明治4カメラ固定キャッシュで検証
issue: 2775
provider: codex
status: done
summary_impact: none
config:
  dataset: meiji_4cam
  video: video_000
  clips: 69
  warmup_clip: clip_002
  dev_clips: 34
  test_clips: 34
  cache_source: run-i2746-cross-clip-player-id-ablation
  device: cpu
metrics:
  match_default_test_pair_f1: 1.0
  match_default_test_fmr: 0.0
  match_default_dev_wrong_updates: 0
  match_default_test_wrong_updates: 0
  match_default_all_69_aggregate_and_solver_cpu_ms: 45.308
  open_set_safe_dev_false_accepts: 0
  open_set_safe_dev_unregistered: 136
  open_set_safe_test_false_accepts: 0
  open_set_safe_test_unregistered: 135
  match_high_occlusion_test_pair_f1: 0.969711
  match_high_occlusion_test_fmr: 0.0
  window_clustering_dev_pair_f1: 0.932191
  window_clustering_test_pair_f1: 0.854701
  window_clustering_test_fmr: 0.0
artifacts:
  run_dir: knowledge/runs/run-i2775-player-identity-cache-regression
  report: knowledge/runs/run-i2775-player-identity-cache-regression/README.md
  metrics: knowledge/runs/run-i2775-player-identity-cache-regression/metrics.json
repro:
  commit: 417ebdf34467933aebb71dcdad8616b2495a7554
  branch: codex/parent-2775-issue-2775-primary
  command: bash knowledge/runs/run-i2775-player-identity-cache-regression/repro.sh "$CACHE_DIR" outputs/i2775_round1_cache_review
parents:
- run-i2746-cross-clip-player-id-ablation
relations: []
papers: []
tags:
- meiji_4cam
- cross_clip_reid
- cache_regression
---

## 考察 / Findings

固定キャッシュを本番の記述子集約と連結コアに通した。#2746 の分割、登録クリップ、純粋トラックの
GT を固定し、全69クリップの出力を既存ローダーで検証した。test Pair F1 は既定で 1.000、
KPR で 0.969711、両者の FMR は0だった。既定の高確信更新は dev と test で各28件、誤更新は0件だった。
厳格開集合の leave-one-out 未登録誤受入は dev 0/136、test 0/135 だった。
窓クラスタリングは #2746 の G_greedy と同じ dev 0.932191、test 0.854701 で、両分割の FMR は0だった。

この移植回帰は #2746 の判断を支持するため、ナレッジ要約の採用候補に変更はない。
保存済み検出箱特徴と実動画の KPR 推論の精度・計時は別の検証範囲になる。
再現手順と CPU 計測の境界は [実行記録](../../runs/run-i2775-player-identity-cache-regression/README.md) に記した。
