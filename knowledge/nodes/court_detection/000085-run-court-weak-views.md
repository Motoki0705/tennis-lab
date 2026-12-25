---
id: run-court-weak-views
type: run
task: court_detection
sequence: 85
recorded_at: '2026-12-25'
title: Meijiの視点に合わせて学習画像の視点を選ぶ・描き足す比較（E001〜E004）
provider: claude
date: '2026-12-25'
status: done
summary_impact: updated
config:
  init: scene-4 (B00-B03), DINOv3 ViT-S, update 33160
  images: 4000
  updates: 3000
  learning_rate: 5.0e-05
  seeds: [42, 43]
  new_views: 2432
metrics:
  meiji_miss5_base: 0.767
  meiji_miss5_even_s42: 0.766
  meiji_miss5_even_s43: 0.792
  meiji_miss5_weak_s42: 0.792
  meiji_miss5_weak_s43: 0.794
  meiji_miss5_near_s42: 0.711
  meiji_miss5_near_s43: 0.755
  meiji_miss5_far_s42: 0.652
  meiji_miss5_far_s43: 0.637
  meiji_miss5_deployed: 0.497
  pipeline_found_of_48_deployed: 28
  pipeline_found_of_48_near_s42: 0
  pipeline_found_of_48_far_s42: 2
  gpu_hours: 13.21
repro:
  commit: 8068be323b910aff74dcda796c2770a03bbd49f5
  command: 'PYTHONPATH=.:knowledge/runs/run-court-weak-views .venv/bin/python knowledge/runs/run-court-weak-views/train.py --help'
artifacts:
  run_dir: knowledge/runs/run-court-weak-views
parents: [run-court-scene-diversity-colab-scene-4-s42]
relations: []
papers: []
tags: [court, meiji, viewpoint, synthetic, sampling]
---

## 結論

Meiji の4台・276枚で 5 px（長辺512 px 換算）を超えて外れた点の割合（`meiji_miss5_*`、4台の平均）は、実際に使うカメラに近い視点を学習画像の半分に入れると減った。手元の画像から選ぶ（`near`）より、新しく描いて足す（`far`）方が効いた。合成画像で外れの多い視点を増やす（`weak`）と減らなかった。

再構成と同じ手順では、`far` でも48枚中2枚でしかコートが見つからず、いま使っているモデルの28枚に届かない。再構成のモデルは差し替えていない。

条件、区間、言えないこと、次の案は[最終報告](../../research/court-weak-views/report.md)、実験ごとの記録は[実験一覧](../../research/court-weak-views/ledger.md)にある。
