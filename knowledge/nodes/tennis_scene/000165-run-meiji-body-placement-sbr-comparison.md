---
id: run-meiji-body-placement-sbr-comparison
type: run
task: tennis_scene
sequence: 165
recorded_at: '2026-11-30'
title: 明治4カメラの固定入力で身体配置ソルバと向きの時間項を比較
issue: 2859
provider: codex
date: '2026-11-30'
status: done
summary_impact: none
config:
  benchmark: meiji_4cam/multiview-v5
  manifest_sha256: 50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
  validation_clips: [clip_002, clip_012, clip_022, clip_023]
  test_clips: [clip_028, clip_040, clip_048, clip_056]
  selection_clips: 65
  solver_candidate: S1
  orientation_candidate: B0
metrics:
  solver_comparison_clips: 69
  same_budget_controls: 138
  s1_recovered_root_player_frames: 1006
  s1_recovered_mesh_player_frames: 986
  s1_new_missing_mesh_player_frames: 0
  validation_heading_common_rows: 14557
  validation_s1_b0_heading_p95_deg: 16.974418031162944
  test_heading_common_rows: 10095
  test_b0_all_players_mesh_valid_times: 3061
  test_times: 3341
  test_conditions: 8
  test_worker_cpu_seconds: 1084.602989637
  recovery_adjacent_so3_max_deg: 23.660337732289104
  recovery_root_speed_max_mps: 5.94543827163477
repro:
  commit: fada8e3adb0c2497bcdd9edeb55ce382c1b768ec
  command: bash knowledge/runs/run-meiji-body-placement-sbr-comparison/repro.sh verify-final data/tennis_multiview/processed/meiji_4cam/benchmarks ckpt/body_models outputs/body-placement-sbr-comparison
artifacts:
  run_dir: knowledge/runs/run-meiji-body-placement-sbr-comparison
parents:
- run-meiji-body-placement-diagnosis
---

固定入力69本のソルバ比較と同予算対照により、S1がclip_016のrootを1,006行、meshを986行回復しました。固定test外65本では新規欠測と新規12 m/s棄却が0で、S3と同じcoverageをより少ない残差評価で得ました。固定validationの非劣化基準を通過したため、S1を配備前の採用候補とします。標準構成の切替は、回復区間の4視点動画を人間が確認した後に別のPRで判断します。

向きの時間項はB0を維持します。R1×S1はvalidation基準を通過しましたが、固定test外65本で新規mesh欠測690行と1区間の非収束があり、事後に厳しくした必須条件を外れました。R2×S1も必須条件を外れました。固定testではB0のS0とS1のcoverage・参照heading・残差評価数が一致しました。向きは観測から作った固定maskとの一致で評価し、実映像の向きの正解ラベルは作成していません。

[比較表・判定・再現手順](../../runs/run-meiji-body-placement-sbr-comparison/README.md) に全条件の設定、証拠、4視点動画、F/O/I/Kの判断材料を記録しました。
