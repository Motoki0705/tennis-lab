---
id: run-i3806-meiji-v6-contact-refinement
type: run
task: tennis_scene
sequence: 213
recorded_at: '2026-12-08'
title: 明治 V6 の現行 Auto 接触列を短窓で補正する評価
issue: 3806
provider: codex
date: '2026-12-08'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  evaluated_commit: 9f7efac333fc45e7cda5b68335116210fc6cc9e6
  calibration_splits: [train]
  scored_splits: [train, val]
  split_counts: {train: 47, val: 11, test: 11}
  adoption: rejected
metrics:
  baseline_and_corrected_winners: {baseline: 31, candidate: 32, preserved: 31, total: 58}
  new_winners_match: {correct: 1, total: 1}
  val_physical_bounce_recall: {baseline: 64, candidate: 63, total: 82}
  certain_bounces_match: {train_correct: 66, train_total: 66, val_correct: 15, val_total: 15}
artifacts:
  run_dir: knowledge/runs/run-i3806-meiji-v6-contact-refinement
  report: knowledge/runs/run-i3806-meiji-v6-contact-refinement/README.md
  contact_metrics: knowledge/runs/run-i3806-meiji-v6-contact-refinement/measured/contacts.csv
  merged_contacts: knowledge/runs/run-i3806-meiji-v6-contact-refinement/measured/merged-audit.csv
  minimum_train_edits: knowledge/runs/run-i3806-meiji-v6-contact-refinement/measured/point-edit-summary.csv
repro:
  command: 'bash "$RUN_DIR/repro.sh"'
parents:
- run-i3806-meiji-v6-flight-partition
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

現行の Auto 列を短窓の飛行で補正する候補は、既決31点の勝者・終了原因を維持し、train の新規1点も得点台帳と一致した。物理バウンドの `certain` は81/81一致した。val の `clip_047` で別々の2バウンドを統合し、物理バウンドの再現率が64/82から63/82に低下したため、候補版は採用しなかった。確度付けだけの比較では勝者、適合率、重複が現行と同じだった。

標準の Auto に現行の規則列を使うという summary の判断を維持する。val は先行する全置き換え評価で閲覧済み。今回の補正条件は train だけで決め、val の照合は固定版で1回実行した。 [点別の原因と再現手順](../../runs/run-i3806-meiji-v6-contact-refinement/README.md)
