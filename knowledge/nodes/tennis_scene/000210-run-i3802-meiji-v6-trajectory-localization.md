---
id: run-i3802-meiji-v6-trajectory-localization
type: run
task: tennis_scene
sequence: 210
recorded_at: '2026-12-08'
title: 明治 V6 の打点と着弾点の軌道推定
issue: 3802
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  modes: [reviewed_sequence, annotated_sequence, auto]
  scored_splits: [train, val]
  split_counts: {train: 47, val: 11, test: 11}
metrics:
  reviewed_contact_zone_held: {before: 164, after: 48, total: 330}
  reviewed_landing_depth_held: {before: 61, after: 18, total: 226}
  reviewed_lines_decided: {train_before: 130, train_after: 129, val_before: 32, val_after: 32}
  reviewed_lines_wrong: {train: 0, val: 0}
  auto_contact_zone_decided: {before: 425, after: 336}
artifacts:
  run_dir: knowledge/runs/run-i3802-meiji-v6-trajectory-localization
  report: knowledge/runs/run-i3802-meiji-v6-trajectory-localization/README.md
  counts: knowledge/runs/run-i3802-meiji-v6-trajectory-localization/line-review/report.json
  line_references: knowledge/runs/run-i3802-meiji-v6-trajectory-localization/line-review/line-references.csv
  receipts: knowledge/runs/run-i3802-meiji-v6-trajectory-localization/line-review/receipts.json
repro:
  commit: 4d30b328039fc3f31f74e4f1abf8829abb21c63a
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
- run-i3754-meiji-v6-ledger-qa
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- geometry
---

## 考察 / Findings

前後の飛行から打点と着弾を推定した。レビュー済み系列の打点ゾーン保留は49.7%から14.5%、旧版で着弾位置がある行の深さ保留は27.0%から8.0%。train・valのライン照合は誤り0で、確定162件から161件になった。前後の軌道で接地点の区間を絞る案は合成で誤確定が増え、従前の幅に戻した。valは開発データで、独立した実データでの確認は親の1回限りのtest採点に残した。Auto では打点ゾーンが確定した数が425件から336件になり、両版で確定したうち3件のゾーンが変わった。1試合の計測であり、採用判断は親のレビューで行う。 [集計と再現手順](../../runs/run-i3802-meiji-v6-trajectory-localization/README.md)
