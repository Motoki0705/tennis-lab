---
id: run-i3390-match-sequence-ablation
type: run
task: tennis_scene
sequence: 192
recorded_at: '2026-12-03'
title: 明治 V6 全試合 DP の入力・制約アブレーション
issue: 3390
provider: codex
date: '2026-12-03'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/multiview-v6
  competition_rules: jsta-2021.v1
  boundaries: observed
  opening: unknown
  split_clips: {train: 47, val: 11, test: 11}
  conditions: 9
  player_weight: 0.5
  repair_weight: 2.0
  device: cpu
metrics:
  winner_end_correct: {ball: 38, roots_auto: 40, wrists_auto: 46, without_service_order: 37, without_end_changes: 45, without_game_boundary: 36, coarse_events: 32}
  game_ends_correct: {ball: 4, roots_auto: 8, wrists_auto: 8, without_service_order: 5, without_end_changes: 7, without_game_boundary: 7, coarse_events: 8}
  roots_recovered: {train: 6, val: 0, test: 0}
  wrists_recovered: {train: 5, val: 0, test: 1}
  lost_correct_clips: {without_service_order: 33, without_end_changes: 3, without_game_boundary: 15}
  score_after_included_per_condition: 69
  misconfirmations_per_condition: 0
  stops_per_condition: 0
  test_evaluations: 1
artifacts:
  run_dir: knowledge/runs/run-i3390-match-sequence-ablation
  report: knowledge/runs/run-i3390-match-sequence-ablation/README.md
  by_fact: knowledge/runs/run-i3390-match-sequence-ablation/evidence/facts.csv
  execution: knowledge/runs/run-i3390-match-sequence-ablation/evidence/final.json
repro:
  commit: d8f9f501f3af9dac9bb77b4b22c4763277e44422
  command: env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -B -m knowledge.runs.run-i3390-match-sequence-ablation.ablate final outputs/meiji-sequence-ablation-development-2 outputs/meiji-sequence-ablation-final
parents:
- run-i3353-match-sequence
- run-meiji-v6-player-observations
relations: []
papers: []
tags:
- meiji_4cam
- multiview_v6
- analytics
- score
---

## 考察 / Findings

固定した明治 V6 の1試合で、ID・root と COCO17 手首の追加により正しく確定した勝者エンドが38→40→46点に増えた。両段階とも val の回復が0点で、手首追加はサーブ結果の正解候補も5試行で失った。事前基準による必須化は見送り。root 追加は test で候補数比の中央値0.545を示し、正解を含む候補の絞り込みに寄与した。詳細 SMPL は V6 の詳細注釈で動く下流推論に固有の観測を定義できず見送った。

サービス順、チェンジサイド、ゲーム内点数の連続性は、解除すると正しい確定が失われたため維持する。3クラス縮約で勝者エンドは46→32点、終了原因は35→21点に減った。GT ID 診断と自動 ID の採点結果は各段階で一致した。全条件で誤確定・停止は0件。C18 の対照出力は計時などを除いて修正後の記録と一致した。 [比較表・実行証拠](../../runs/run-i3390-match-sequence-ablation/README.md)
