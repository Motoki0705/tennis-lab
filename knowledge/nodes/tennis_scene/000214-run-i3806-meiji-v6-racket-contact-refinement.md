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
  evaluated_commit: b22a8f9a6043c3ebf531b90f1772773a632f9533
  scored_splits: [train, val]
  split_counts: {train: 47, val: 11, test: 11}
  producer: analytics.rule_contact_refinement.v2
metrics:
  clip_winners: {pre_i3798: 30, baseline: 31, pre_review: 32, combined: 31, preserved: 31, total: 58}
  new_winners: 0
  physical_bounce_certain: {train_correct: 66, train_total: 66, val_correct: 15, val_total: 15}
  physical_racket_duplicates: {train_baseline: 8, train_combined: 8, val_baseline: 1, val_combined: 1}
  val_physical_racket_false_positives: {baseline: 17, combined: 16}
  whole_clip_terminal_gt_v2: {baseline_matched: 9, combined_matched: 9, eligible: 21}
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

直接観測を条件に加えた最終版は、既決31点の勝者と終了原因を維持した。物理接触とプレー役割の種類別再現率は train・val で維持し、val の物理打球の誤検出は17→16件、物理バウンドの `certain` は81/81件が人手と一致した。

レビュー前に追加確定した `clip_016` は、統合に推定座標を使っていたため保留に戻した。新規確定0点で物理打球の重複も train 8件・val 1件が残った。直接観測の条件を優先する親判断により、重複の全解消と勝者の増分は採用条件から外れた。先行評価で同じ val を複数回閲覧した。V6 の球3Dは人手の2D座標と推定・補間座標を含む。test は11点の件数を確認した。 [固定版の比較と残る課題](../../runs/run-i3806-meiji-v6-racket-contact-refinement/README.md)
