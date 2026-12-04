---
id: run-meiji-v6-error-propagation
type: run
task: tennis_scene
sequence: 193
recorded_at: '2026-12-03'
title: 明治V6の球と接触列から統計までの誤差伝播
issue: 3402
provider: codex
status: done
date: '2026-12-03'
summary_impact: updated
config:
  release: multiview-v6
  dataset: meiji_4cam/video_000
  development_splits: {train: 47, val: 11}
  confirmation_splits: {train: 47, val: 11, test: 11}
  seeds: [42, 43, 44]
  freeze_commit: 8fb982627032dc1f5856938b9ca01eed2e1a3df2
  freeze_sha256: 1ce0057a00b34e6512d144d06dec2f8051c874feb0c86b32a9c9ced1b1a5255f
  postgres_version: '17.12'
  migration: '0008'
metrics:
  c14_npy_hash_matches: 345
  c14_v3_stream_matches: 69
  c14_reference_hash_matches: 3
  c17_b_archived_conditions: 19
  c17_b_matching_replays: 11
  development_conditions: 90
  development_boundary_scopes: 180
  confirmation_conditions: 48
  confirmation_boundary_scopes: 96
  independent_test_clips: 11
  test_score_runs: 1
  e_control_development_hypotheses: 521
  e_control_development_same_frame: 321
  e_control_development_shifted: 168
  e_control_development_held: 32
  cumulative_wall_seconds: 5589.840
  dedicated_database_bytes: 2159502361
  gpu_seconds: 0
repro:
  commit: da937cc20b75e78908aa860cb223ce66c49b1230
  command: bash "$SCRIPT_DIR/repro.sh" confirmation
  test_scoring_command: bash "$SCRIPT_DIR/repro.sh" score-confirmation
artifacts:
  run_dir: knowledge/runs/run-meiji-v6-error-propagation
  report: knowledge/runs/run-meiji-v6-error-propagation/README.md
  freeze: knowledge/runs/run-meiji-v6-error-propagation/freeze.json
  condition_results: knowledge/runs/run-meiji-v6-error-propagation/condition-results.csv
  level_results: knowledge/runs/run-meiji-v6-error-propagation/level-results.csv
  precision_ranges: knowledge/runs/run-meiji-v6-error-propagation/precision-ranges.csv
  point_scores: knowledge/runs/run-meiji-v6-error-propagation/point-scores.csv
  ledger: knowledge/runs/run-meiji-v6-error-propagation/replay-ledger.csv
  evidence: knowledge/runs/run-meiji-v6-error-propagation/execution-evidence.json
parents:
- run-i3105-error-propagation-prereg
- run-meiji-v6-error-propagation-pilot
- run-i3276-meiji-v6-analytics
tags: [meiji_4cam, analytics, postgres]
---

## 考察 / Findings

開発58本の観測境界では、2D誤差・2D欠測・3D誤差・3D欠測・接触削除・時刻ずれがポイント結果の許容値を最弱水準から超えた。ショット・着地では限界が異なり、B1の画素p90では実測2.000 pxまで通過し、5.001 pxで未達だった。E2の偽接触追加は全水準を通過し、追加に観測支持が付いた例はなかった。 [開発の判定と感度曲線](../../runs/run-meiji-v6-error-propagation/README.md#開発の結果)

凍結した48条件を全69本で各1回再生し、test 11本を1回採点した。両境界でB4とE2は確認した2水準を通過し、ほか5軸は両水準で未達だった。B4は開発とtestで判定が分かれた。観測境界で採点できた勝者は各条件0〜6点、得点後スコアは0〜1点だった。標本のこの範囲で誤確定0件を観測し、分母0の条件を判定不能とした。 [test採点表](../../runs/run-meiji-v6-error-propagation/test-criteria.csv)
