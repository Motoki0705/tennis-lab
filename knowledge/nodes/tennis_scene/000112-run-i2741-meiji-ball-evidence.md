---
id: run-i2741-meiji-ball-evidence
type: run
task: tennis_scene
sequence: 112
recorded_at: '2026-11-29'
title: Meiji-4camのボール検出証拠・参照来歴・AI目視監査
issue: 2832
provider: codex
date: '2026-11-29'
status: done
summary_impact: none
config:
  dataset: meiji_4cam/video_000
  checkpoint: ball_detection/i935-mixed-ft-s42-epoch09.ckpt
  split_seed: 42
  split_clip_counts: [47, 11, 11]
  candidate_score_threshold: 0.5
  source_match_radius_px: 4
  gross_error_fhd_px: 20
metrics:
  camera_frames: 184912
  component_artifacts: 552
  nms_argmax_cell_mismatches: 1
  val_observed_camera_frames: 22747
  val_observed_recall_at_1_before_threshold: 0.1852
  val_observed_recall_at_8_before_threshold: 0.2320
  val_observed_recall_at_1_after_threshold: 0.1548
  val_observed_recall_at_8_after_threshold: 0.1555
  val_observed_no_match_after_threshold: 19209
  val_observed_false_rejections: 43
  val_observed_loess_displacement_p95_px: 9.85
  visual_audit_val_visible: 177
  visual_audit_test_visible: 166
  gpu_replay_wall_seconds: 2840.66
  gpu_replay_peak_rss_gib: 3.079
  gpu_replay_peak_cuda_reserved_gib: 1.982
repro:
  commit: eacae821aa1e6c0ea85b1ea2884fb7cf46d88e6e
  command: >-
    PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u
    knowledge/runs/run-i2741-meiji-ball-evidence/replay_evidence.py
    --dataset /home/kamimura/projects/tennis-lab/data/tennis_multiview/processed/meiji_4cam/dataset
    --checkpoint-root /home/kamimura/projects/tennis-lab/ckpt
    --output /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2741-issue-2832-primary/tennis_scene/precompute/meiji-ball-evidence/i2832-resource-replay
artifacts:
  run_dir: knowledge/runs/run-i2741-meiji-ball-evidence
  report: knowledge/runs/run-i2741-meiji-ball-evidence/README.md
  inputs: knowledge/runs/run-i2741-meiji-ball-evidence/input-manifest.json
  lineage: knowledge/runs/run-i2741-meiji-ball-evidence/training-annotation-lineage.json
  detection_settings: knowledge/runs/run-i2741-meiji-ball-evidence/replay-inputs.json
  resources: knowledge/runs/run-i2741-meiji-ball-evidence/gpu-resource-summary.json
  candidate_diagnostics: knowledge/runs/run-i2741-meiji-ball-evidence/val-candidate-diagnostics.json
  reference_offsets: knowledge/runs/run-i2741-meiji-ball-evidence/val-reference-offsets.json
  visual_audit: knowledge/runs/run-i2741-meiji-ball-evidence/audit-reference/audit-reference-manifest.json
parents:
- run-i2733-meiji-event-labels-v4
- run-i935-mixed-ft-val-recall-s42-r16-20260929
relations: []
papers: []
tags:
- meiji_4cam
- ball_detection
- visual_audit
---

## 考察 / Findings

同一収録の69クリップ×4視点に既定のConvNeXt T8を適用し、gate前と現行採否・平滑化後の2D証拠を固定した。初回の計測JSONの保存に失敗した後、別storeで全552件のartifact参照を再現した。外部参照と媒体の対応、分割と時間区間、検出器の学習・checkpoint選定に使った収録を照合した。 [入力・学習来歴と再生記録](../../runs/run-i2741-meiji-ball-evidence/README.md)

valの外部参照 `observed` 22,747件で、閾値後のrecall@1/@8は4 px幅で15.48% / 15.55%、20 px幅で50.63% / 51.13%だった。前後の観測がそろう11,290点では、参照と検出の距離は同時刻で中央値6.03 pxとなり、±0.5または±1 frameの移動で増えた。4 pxでの候補再選択の余地は小さく、下流の指標への効果は後段の比較で確かめる。 [候補診断](../../runs/run-i2741-meiji-ball-evidence/val-candidate-diagnostics.json) · [位置差と一致幅](../../runs/run-i2741-meiji-ball-evidence/val-reference-offsets.json)

AI目視のval/test各300件のうち、位置を確認できた177件と166件を下流の2D採点に使える。印を選んだ302件は、その印の位置をラベルに使った。 [目視監査ラベル](../../runs/run-i2741-meiji-ball-evidence/audit-reference/audit-reference-manifest.json)

既定i935での同一収録内の診断を追加した。標準pipelineの構成と後処理の採否判断に対応する比較は親 #2741 の範囲となるため、summaryの判定は `none` とした。
