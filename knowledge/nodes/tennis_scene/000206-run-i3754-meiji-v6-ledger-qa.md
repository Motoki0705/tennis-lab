---
id: run-i3754-meiji-v6-ledger-qa
type: run
task: tennis_scene
sequence: 206
recorded_at: '2026-12-07'
title: 明治 V6 事実台帳からの動画 QA
issue: 3754
provider: codex
status: done
config:
  dataset: meiji_4cam/video_000
  input_mode: reviewed_sequence
  scope:
    owner_team_id: 1
    ingest_run_id: 1
    match_context_id: 1
  scored_splits:
  - train
  - val
  release: meiji-v6-db-qa-ledger-v3
  policy_sha256: 23e9979941f0a7320b00a43457067a3d1d160ca8df5003805e6cc8af5019ffe8
metrics:
  questions:
    new:
      test: 0
      train: 1492
      val: 400
    old:
      test: 0
      train: 1574
      val: 419
  added: 7
  removed: 108
  retained_answers_changed: 0
  reference:
    train:
      compared: 183
      correct: 183
      reference_same_source: 698
      reference_missing: 578
      reference_unresolved: 33
    val:
      compared: 66
      correct: 66
      reference_same_source: 195
      reference_missing: 135
      reference_unresolved: 4
  policy_relax_questions: 0
  terminal_qa_3694_recovered: 8
artifacts:
  run_dir: knowledge/runs/run-i3754-meiji-v6-ledger-qa
  report: knowledge/runs/run-i3754-meiji-v6-ledger-qa/README.md
  comparison: knowledge/runs/run-i3754-meiji-v6-ledger-qa/comparison.json
  question_diff: knowledge/runs/run-i3754-meiji-v6-ledger-qa/changed-questions.csv
  reference_agreement: knowledge/runs/run-i3754-meiji-v6-ledger-qa/agreement.csv
  checksums: knowledge/runs/run-i3754-meiji-v6-ledger-qa/SHA256SUMS.txt
parents:
- run-i3718-meiji-v6-fact-hold-audit
- run-i3737-meiji-v6-fact-hold-policy
relations: []
papers: []
tags:
- meiji_4cam
- analytics
- fact-ledger
- event-vlm
date: '2026-12-07'
summary_impact: none
repro:
  commit: b918ad83f9ea15982e5fbee2064cc522c0df17cd
  command: bash "$RUN_DIR/repro.sh"
---

## 考察 / Findings

明治 V6 の専用 DB を教師読み出しに接続すると、設問は train 1,574 → 1,492、val 419 → 400 になった。同一選手・ペア比較と区間打数が、接触の保留をまたぐ場面で減った。独立参照に照合できた train 183問・val 66問は全問一致した。残る設問には同一出典、参照なし、参照未確定がある。

既存の標準 pipeline と VLM 学習への採用判断は維持する。得点台帳と人手判断が食い違う `clip_006` は、勝者側の教師を得点台帳から生成しており、独立参照が未確定。 [設問別の結果と再現](../../runs/run-i3754-meiji-v6-ledger-qa/README.md)
