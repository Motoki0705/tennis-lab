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
summary_impact: none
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
  persisted_metric_snapshots: 112522
  decision_table_metrics: 32
  control_job_seconds: 441.579
  pilot_job_seconds: 1792.804
artifacts:
  run_dir: knowledge/runs/run-meiji-v6-error-propagation-pilot
  report: knowledge/runs/run-meiji-v6-error-propagation-pilot/README.md
  plan: knowledge/runs/run-meiji-v6-error-propagation-pilot/conditions.json
  condition_results: knowledge/runs/run-meiji-v6-error-propagation-pilot/condition-results.csv
  decision_material: knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.csv
  decision_material_markdown: knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.md
  control_point_audit: knowledge/runs/run-meiji-v6-error-propagation-pilot/control-point-audit.csv
  misconfirmation: knowledge/runs/run-meiji-v6-error-propagation-pilot/misconfirmation.csv
repro:
  commit: e900b940038902ee334917ef5aabd82d3595933b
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

無介入では球 NPY 345件、ルールイベント列69本、C14 の全比較 JSON・打者参照・入力監査が一致した。予備測定は train・val の58本で34条件を回し、既知境界と観測境界の両方で統計を保存した。観測境界で独立な3D欠測を1%加えると、V6 注釈との接触 F1 は対照0.769から0.762〜0.763、勝者チームを確定した点は31件から1〜3件になった。粗分類イベントを±1フレーム移した条件では、2フレーム窓の照合 F1 が同じでも、勝者の確定件数が一方の seed で変わった。

同じ2D・3D・イベントを保持する対照では、比較可能な値・上下限・分母の seed 間差は0。介入時は同じ強度でも seed 差がある。未確定の率は上下限と算出可能率を併記した。許容値は保留し、標準パイプラインと現行の品質判断は既存根拠に従う。 [結果・比較表・再現手順](../../runs/run-meiji-v6-error-propagation-pilot/README.md)

事後の点別照合では、B のみが勝者を確定した観測境界19点・既知境界18点のうち、両境界とも14点で E の入力にネット接触後のバウンドがなかった。B の接触時刻・種別を E の入口で再生すると、B のみ確定した全点で同じルール出力を得た。事前登録の後で追加した採点では、観測境界の E 対照の勝者は18点中1点が誤確定、B 対照は31点中0点だった。 [点別照合・追加採点](../../runs/run-meiji-v6-error-propagation-pilot/README.md#b-対照と-e-対照の勝者確定差)
