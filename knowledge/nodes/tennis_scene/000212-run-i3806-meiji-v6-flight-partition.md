---
id: run-i3806-meiji-v6-flight-partition
type: run
task: tennis_scene
sequence: 212
recorded_at: '2026-12-08'
title: 明治 V6 の飛行区間による Auto 接触列の置き換え評価
issue: 3806
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  evaluated_commit: 56ed83f94abc96552df7d6267e79c0fde1ecf05e
  producer: ball_events.observed_flight_partition.v1
  scored_splits: [train, val]
  split_counts: {train: 47, val: 11, test: 11}
  adoption: rejected
metrics:
  auto_decided_winners: {before_3798: 30, baseline: 31, candidate: 14, total: 58}
  baseline_winners_held_by_candidate: {train: 13, val: 6}
  newly_decided_winners_match: {correct: 2, total: 2}
  certain_bounces_match: {train_correct: 66, train_total: 66, val_correct: 18, val_total: 18}
  val_physical_duplicates: {baseline: 2, candidate: 4}
artifacts:
  run_dir: knowledge/runs/run-i3806-meiji-v6-flight-partition
  report: knowledge/runs/run-i3806-meiji-v6-flight-partition/README.md
  contact_metrics: knowledge/runs/run-i3806-meiji-v6-flight-partition/measured/contact-metrics.csv
  held_points: knowledge/runs/run-i3806-meiji-v6-flight-partition/measured/previously-decided-points-held.csv
  receipt: knowledge/runs/run-i3806-meiji-v6-flight-partition/measured/receipt.json
repro:
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
- run-i3754-meiji-v6-ledger-qa
- run-i3798-meiji-v6-whole-clip-outcomes
- run-i3802-meiji-v6-trajectory-localization
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- geometry
---

## 考察 / Findings

飛行の区間分けによる置き換えは val の物理打球・バウンドの適合率を改善し、再現率を下げた。新たに取りこぼした物理接触17件の全件で保存3Dが有効だった。うち9件は短窓で支持された接触が最終列に残らなかった。既決31点のうち19点が保留に戻り、勝者の確定数は14点になった。物理バウンドの `certain` は84件すべて種類が一致した。

この置き換えは採用を見送り、標準の Auto が現行規則列を使うという summary の判断を維持する。次の検証では、同じ接触の統合や確度付けに軌道の局所当てはめを利用する。 [出典・種類別集計・点別の理由と再集計手順](../../runs/run-i3806-meiji-v6-flight-partition/README.md)
