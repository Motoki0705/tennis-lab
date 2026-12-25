---
id: run-court-weak-views-deployed
type: run
task: court_detection
sequence: 86
recorded_at: '2026-12-26'
title: 現行モデルに実際に使う視点の合成画像を足した追加学習（E005、不採用）
provider: claude
date: '2026-12-26'
status: done
summary_impact: updated
config:
  init: b863df1f01f0 (deployed, ViT-B)
  images: 4000
  updates: 3000
  learning_rate: 5.0e-05
  seeds: [42, 43]
metrics:
  pipeline_ok_of_96_deployed: 54
  pipeline_ok_of_96_s42: 61
  pipeline_ok_of_96_s43: 52
  pipeline_wrong_of_96_deployed: 0
  pipeline_wrong_of_96_s42: 3
  pipeline_wrong_of_96_s43: 5
  meiji_miss5_deployed: 0.497
  meiji_miss5_s42: 0.490
  meiji_miss5_s43: 0.467
  broadcast_val_median_px_deployed: 1.013
  broadcast_val_median_px_s42: 1.119
  broadcast_val_median_px_s43: 1.096
  gpu_hours: 4.94
repro:
  commit: 119e25cd5d4219a82ba5b040f56798da94f32f2b
  command: 'PYTHONPATH=.:knowledge/runs/run-court-weak-views .venv/bin/python knowledge/runs/run-court-weak-views/train.py --help'
parents: [run-court-weak-views]
relations: []
papers: []
tags: [court, meiji, viewpoint, synthetic, fine-tuning]
---

## 結論

不採用。現行モデルを、[4条件の比較](000085-run-court-weak-views.md)で効いた `far` の4,000枚で追加学習しても、始める前に決めた条件を2つの乱数とも満たさなかった。採用モデルは変えていない。

- シーン再構成と同じ手順でコートが見つかり、位置も合った画像は、Meiji の96枚中54枚から、61枚（乱数42）と52枚（乱数43）。間違った位置での採用は0枚から3枚と5枚に増えた。
- 3モデルとも正しく見つけた39枚で、位置の誤差の中央値が 2.80 px から 3.20 px と 3.46 px に増えた。合成画像の正解のずれが原因の候補だが、確かめていない。
- cam3 は本当のコートの角が画面の外にあり、14点すべてが画面の中にあることを求める標準の採用条件では、正しい答えが必ず弾かれる。

Meiji は1会場・4視点で、乱数は2つだけ。条件、区間、内訳は [E005](../../research/court-weak-views/experiments/E005.md)、次の案は[最終報告](../../research/court-weak-views/report.md#残課題と再開の条件)にある。
