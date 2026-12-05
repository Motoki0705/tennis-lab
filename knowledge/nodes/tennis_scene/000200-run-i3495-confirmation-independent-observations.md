---
id: run-i3495-confirmation-independent-observations
type: run
task: tennis_scene
sequence: 200
recorded_at: '2026-12-05'
title: 全試合 DP での独立した観測の照合（E013）
issue: 3495
provider: codex
date: '2026-12-05'
status: done
summary_impact: none
config:
  experiment: E013
  split: train
metrics:
  train_unconstrained_m2_correct: 34
  train_match_complete_m2_correct: 34
  c20_unconstrained_wrong_point_fields: 167
  c20_match_complete_wrong_point_fields: 182
repro:
  commit: 4e68cb1593786ea1ca7ace26127711b33f871512
artifacts:
  run_dir: knowledge/runs/run-i3495-confirmation-independent-observations
  comparison: knowledge/runs/run-i3495-confirmation-independent-observations/compare.json
  diagnosis: knowledge/runs/run-i3495-confirmation-independent-observations/diagnosis-summary.json
  evaluation: knowledge/runs/run-i3495-confirmation-independent-observations/evaluation-summary.json
parents:
- run-i3495-confirmation-robust-radius
relations:
- to: run-i3391-match-sequence-robustness
  rel: evaluates
papers: []
tags: []
---

## 条件

E013（H011）は、同じ点について、一方の観測グループが確定値を一意に支え、もう一方の最小費用の経路がすべて別の具体値を出すとき、その項目を保留した。固定 baseline `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676` を対照に、V6 の train 47点を両モードの主評価28条件と C20 の36条件で採点した。C20 は勝者観測の反転・C16 の A/B 反転・サーブ試行欠落の弱・強、各3 seed。 [固定 baseline](../../research/match-sequence-confirmation/baseline.md) · [実験記録](../../research/match-sequence-confirmation/experiments/E013.md)

## 観測

| 終端条件 | 無介入の M1・M2・M3（baseline と同じ） | C20 で誤確定した点項目の合計（baseline → E013） |
|---|---:|---:|
| なし | 28/47・34/47・25/46 | 167 → 167 |
| あり | 30/47・34/47・25/46 | 182 → 182 |

無介入で複数の観測グループがそれぞれ値を決められた項目は、終端条件なしの141件・ありの144件ともに一致した。C20 の誤確定では、誤った観測がその事実の唯一の源で、違う値を出す観測グループの組は0件だった。E4 で保留に回した8項目はすべて誤確定だったが、包含と経路を欠く5条件は残り、固定 `compare` は `adopt: false` だった。 [観測の一致・矛盾](../../runs/run-i3495-confirmation-independent-observations/diagnosis-summary.json) · [評価集計](../../runs/run-i3495-confirmation-independent-observations/evaluation-summary.json) · [採否の比較](../../runs/run-i3495-confirmation-independent-observations/compare.json) · [実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7430685420)

## 判定

C20 の誤観測を独立した観測の照合で検出する仮説は棄却した。C20 の誤確定への対策には、同じ事実を裏づける独立の観測を増やす必要があり、DP の確定方式に関する判断は維持する。
