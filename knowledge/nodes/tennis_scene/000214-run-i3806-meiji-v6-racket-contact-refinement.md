---
id: run-i3806-meiji-v6-racket-contact-refinement
type: run
task: tennis_scene
sequence: 214
recorded_at: '2026-12-08'
title: 明治 V6 のラケット接触の重複統合とバウンドの確度付け
issue: 3806
provider: codex
date: '2026-12-08'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  evaluated_commit: 67976d1cfff85437883c4cbb6b86004830ce4016
  implementation_head: 8992a696b11d5741ac005a5f1cbef082c671b6b3
  scored_splits: [train, val]
  split_counts: {train: 47, val: 11, test: 11}
  producer: analytics.rule_contact_refinement.v2
metrics:
  clip_winners: {pre_i3798: 30, baseline: 31, combined: 32, preserved: 31, total: 58}
  new_winners_match: {correct: 1, total: 1}
  physical_bounce_certain: {train_correct: 66, train_total: 66, val_correct: 15, val_total: 15}
  physical_racket_duplicates: {baseline: 9, combined: 8}
  whole_clip_terminal_gt_v2: {baseline_matched: 9, combined_matched: 10, eligible: 21}
artifacts:
  run_dir: knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement
  report: knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/README.md
  point_outcomes: knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/measured/points.csv
  contact_metrics: knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/measured/contacts.csv
  merged_contacts: knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/measured/merged-rackets.csv
repro:
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3806-meiji-v6-contact-refinement
- run-i3798-meiji-v6-whole-clip-outcomes
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- geometry
---

## 考察 / Findings

現行列の後段でラケット接触だけを統合し、既決31点の勝者と終了原因を保った。train の `clip_016` が新たに勝者 A・終了原因 `out_wide` と決まり、台帳と終了原因 GT v2 に一致した。物理接触とプレー役割の種類別再現率は train・val の全種類で維持した。物理バウンドの `certain` は81/81が人手の接触と一致した。

ラケット接触への限定は前版の val の結果を見た後に決めた。固定した構成で train と val を再計測し、test は11点の件数だけを確認した。V6 の球3D は人手の2D座標を含む。自動2D検出からの性能は未計測。 [固定版の比較と制約](../../runs/run-i3806-meiji-v6-racket-contact-refinement/README.md)
