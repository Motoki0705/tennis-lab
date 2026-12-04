---
id: run-meiji-v6-error-propagation-pilot
type: run
task: tennis_scene
sequence: 184
recorded_at: '2026-12-03'
title: 明治 V6 のボール・イベント誤差伝播の予備測定
issue: 3283
provider: codex
date: '2026-12-03'
status: done
summary_impact: updated
config:
  dataset: meiji_4cam/video_000
  scene_release: multiview-v6
  manifest_sha256: 24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
  control_split_counts: {train: 47, val: 11, test: 11}
  pilot_split_counts: {train: 47, val: 11}
  plan_commit: e7bfdf0850b6a638ba409aecb0efd7050091ce6c
  plan_sha256: 052d635d7c2469f906aea9650faa404089e4daa375e3340858da97516eaed872
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6505500e1c81b958
  python: '3.11.15'
  numpy: '2.3.5'
  scipy: '1.17.1'
  postgres: '17.12'
  gpu_seconds: 0
metrics:
  control_npy_hash_matches: 345
  control_rule_stream_matches: 69
  control_c14_hash_matches: 3
  pilot_conditions: 34
  pilot_match_contexts: 68
  persisted_metric_snapshots: 110868
  decision_table_metrics: 32
  b_cases_verified_unchanged: 19
  e_cases_replayed: 15
  e_control_selected_contacts: 521
  e_control_supported_contacts: 321
  e_control_contact_f1: 0.76247
  e_cases_with_confirmed_winner: 0
  control_seconds: 826.50
  pilot_seconds: 1602.58
  review_job_seconds: 2538.492
artifacts:
  run_dir: knowledge/runs/run-meiji-v6-error-propagation-pilot
  report: knowledge/runs/run-meiji-v6-error-propagation-pilot/README.md
  plan: knowledge/runs/run-meiji-v6-error-propagation-pilot/conditions.json
  condition_results: knowledge/runs/run-meiji-v6-error-propagation-pilot/condition-results.csv
  decision_material: knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.csv
  decision_material_markdown: knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.md
  control_point_audit: knowledge/runs/run-meiji-v6-error-propagation-pilot/control-point-audit.csv
  misconfirmation: knowledge/runs/run-meiji-v6-error-propagation-pilot/misconfirmation.csv
  b_invariance: knowledge/runs/run-meiji-v6-error-propagation-pilot/b-invariance.json
repro:
  commit: 2f4ebc7ba6f829b06392058b065868f6069b0443
  command: '.venv/bin/python -B "$RUN_DIR/pilot.py"'
  control_command: 'bash "$RUN_DIR/verify.sh"'
parents:
- run-i3276-meiji-v6-analytics
- run-meiji-v6-annotated-sequence
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- postgres
---

## 考察 / Findings

無介入では球 NPY 345件、ルールイベント列69本、C14 の全比較 JSON・打者参照・入力監査が一致した。修正前後で B 系列19条件の観測・ルール列のハッシュと統計が一致した。観測境界で独立な3D欠測を1%加えると、V6 注釈との接触 F1 は対照0.769から0.762〜0.763、勝者チームを確定した点は31件から1〜3件になった。

種類の観測支持を確かめるよう修正したところ、E 対照の521接触中321件を採用し、F1 は0.999から0.762へ変わった。両境界の E 全15条件で勝者・終了原因の確定は0点だった。B 対照の接触列を E の入口に渡すと、B のみが勝者を確定した全点（観測31点・既知30点）で同じルール出力を得た。B の後続バウンドだけを加える診断で同じ勝者側と終了原因を回復したのは両境界とも0/14件。粗分類再生では採用済み接触の範囲と、指定時刻での観測支持を併せて見る必要がある。 [再実行と点別照合](../../runs/run-meiji-v6-error-propagation-pilot/README.md#b-対照と-e-対照の勝者確定差)

対照の seed 間では、比較できる値・上下限・分母の差は0だった。確認表では上下限だけのセルを含めて版間の算出可能率を比較し、Auto の第2サービス時ポイント勝率は6/8から8/8へ増加（+25 pp）。summary のボール観測に B5 の感度と E の確定の限界を反映し、許容値は人間との合意を待つ。 [確認表](../../runs/run-meiji-v6-error-propagation-pilot/decision-material.md)
