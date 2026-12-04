---
id: run-i3449-sequence-error-propagation
type: run
task: tennis_scene
sequence: 197
recorded_at: '2026-12-04'
title: 明治V6の局所状態機械と全試合DPの誤差伝播比較
issue: 3449
provider: codex
date: '2026-12-04'
status: done
summary_impact: updated
config:
  release: multiview-v6
  observed_clips: 69
  development_splits: {train: 47, val: 11}
  confirmation_splits: {test: 11}
  methods: [annotation_point_rules_score_prefix.v2, connected_dp]
  identity: match_default
  dp_candidate_mode: wrists-auto
  seeds: [42, 43, 44]
  freeze_commit: 715a0d41412711af3369e7b9aad23e525115b579
  freeze_sha256: 9c003a21515afa4f943cb08ddcca962b62202b40e6d2a1f27cb9b03220ee2b6c
metrics:
  development_conditions: 78
  development_scopes: 156
  stored_statistic_cells: 252208
  test_conditions: 48
  test_scopes: 96
  test_reference_batches: 1
  test_replays: 0
  test_b_control_winner_end: {dp: 8, c15: 7, eligible: 11}
  test_e_control_winner_end: {dp: 6, c15: 4, eligible: 11}
  test_winner_end_wrong_confirmations: 0
  test_score_after_wrong_confirmations: 0
  cumulative_wall_seconds: 6574.073
  dedicated_database_bytes: 1906321458
  gpu_seconds: 0
repro:
  commit: 715a0d41412711af3369e7b9aad23e525115b579
  command: .venv/bin/python -B knowledge/runs/run-i3449-sequence-error-propagation/confirm_sequence.py confirm --development outputs/c23/development-assessment --replay-root outputs/c23 --reference-archive "$C23_REFERENCE" --output outputs/c23/test-assessment --freeze-commit 715a0d41412711af3369e7b9aad23e525115b579 --prior-wall-seconds 6375
artifacts:
  run_dir: knowledge/runs/run-i3449-sequence-error-propagation
  report: knowledge/runs/run-i3449-sequence-error-propagation/results.md
  freeze: knowledge/runs/run-i3449-sequence-error-propagation/freeze.json
  comparison: knowledge/runs/run-i3449-sequence-error-propagation/method-comparison.csv
  figure: knowledge/runs/run-i3449-sequence-error-propagation/method-comparison.png
  test_results: knowledge/runs/run-i3449-sequence-error-propagation/test-condition-results.csv
  test_receipt: knowledge/runs/run-i3449-sequence-error-propagation/test-confirmation.json
  ledger: knowledge/runs/run-i3449-sequence-error-propagation/replay-ledger.csv
parents:
- run-i3392-match-sequence-analytics
- run-meiji-v6-error-propagation
relations: []
papers: []
tags:
- meiji_4cam
- score
- analytics
---

## 考察 / Findings

全69本の同じ詳細接触・球3D・選手観測から、C15と全試合DPの78条件を再生し、C21の統計で比較した。開発では全試合DPがB1の2D位置誤差とB2の2D欠測で通過範囲を広げた。test 11本では両方式とも確認したB1・B2・B4が通過し、B5・E1・E4は最弱の確認水準から未達だった。E2は偽の接触に詳細subtypeを与えられず適用不能。 [判定と限界](../../runs/run-i3449-sequence-error-propagation/results.md)

test参照を凍結後に1バッチで読み、保存済みの96スコープを採点した。対照Bの勝者エンドはDPが8/11件、C15が7/11件を確定し、両方式で確定値は全件正しかった。誤確定0件は確認した条件と確定した値の範囲に限る。 [testの受領記録](../../runs/run-i3449-sequence-error-propagation/test-confirmation.json)
