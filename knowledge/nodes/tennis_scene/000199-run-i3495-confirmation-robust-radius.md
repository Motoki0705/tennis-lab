---
id: run-i3495-confirmation-robust-radius
type: run
task: tennis_scene
sequence: 199
recorded_at: '2026-12-05'
title: 全試合 DP の頑健半径による保留（E010）
issue: 3495
provider: codex
date: '2026-12-05'
status: done
summary_impact: none
config:
  experiment: E010
  split: train
  max_additional_rejected_groups: 1
metrics:
  train_unconstrained_m2_correct: 8
  train_match_complete_m2_correct: 8
  c20_unconstrained_wrong_point_fields: 11
  c20_match_complete_wrong_point_fields: 11
repro:
  commit: abda0e3b1efb6575ebbc18a7e90877e8b504baf2
artifacts:
  run_dir: knowledge/runs/run-i3495-confirmation-robust-radius
  comparison: knowledge/runs/run-i3495-confirmation-robust-radius/compare.json
  radius_distributions: knowledge/runs/run-i3495-confirmation-robust-radius/radius-distributions.json
parents:
- run-i3391-match-sequence-robustness
- run-i3449-sequence-error-propagation
relations: []
papers: []
tags: []
---

## 条件

E010（H005）は、観測グループの最小棄却で得た確定を対象にした。異なる具体値を出す合法な全試合経路が、追加の棄却1グループ以内で成り立つ場合に、その項目を保留した。規則は初回の計測前に実行コミットで固定した。

baseline は `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676`。V6 の全試合を推定し、train 47点を `unconstrained`・`match_complete` の両方で採点した。主評価は B5 の 0.1%・0.25% 欠測、E4 の ±1・±2 フレーム、各 seed 42・43・44 を含む28条件。C20 の勝者観測の反転・C16 の A/B 反転・サーブ試行欠落も、弱・強を各3 seed で測った。 [固定 baseline](../../research/match-sequence-confirmation/baseline.md) · [実験記録](../../research/match-sequence-confirmation/experiments/E010.md)

## 観測

| 終端条件 | 無介入 M1 得点後スコア | 無介入 M2 勝者 A/B | 無介入 M3 終了原因 | C20 で誤確定した点項目の合計 |
|---|---:|---:|---:|---:|
| なし | 28 → 13/47 | 34 → 8/47 | 25 → 25/46 | 167 → 11 |
| あり | 30 → 13/47 | 34 → 8/47 | 25 → 25/46 | 182 → 11 |

無介入で保留に移った各項目には、棄却費用を0にすると別の値が同じ費用で成り立つ観測グループが1つあった。勝者観測の反転による誤確定は全件保留になった。無介入の M1・M2 と B5 の保持が下がり、固定 `compare` は `adopt: false` だった。 [条件別の比較](../../runs/run-i3495-confirmation-robust-radius/compare.json) · [半径の分布](../../runs/run-i3495-confirmation-robust-radius/radius-distributions.json) · [実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7430101258)

## 判定

追加の棄却1グループを境に保留する規則は、主評価で非劣性を満たさず棄却した。現行の確定方式を維持する判断を補強する結果であり、半径は確定を支える観測の厚さを示す候補として残る。
