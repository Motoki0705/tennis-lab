---
id: run-meiji-temporal-detr-detection
type: run
task: player_detection
sequence: 13
recorded_at: '2026-12-02'
title: Meiji 4camの時系列人物検出・追跡 PT16 比較
issue: 2707
provider: codex
date: '2026-12-02'
status: done
summary_impact: updated
config:
  evaluation_id: meiji_4cam/multiview-player-evaluation-v1
  evaluation_manifest_sha256: 3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580
  source_manifest_sha256: b9a33f87ac980c55ebc285c9a5a6f5edd657687be920aea2e14857c1ee845a45
  speed_manifest_sha256: b5de3c75e59b62db8f222efab05b2ea94a789a894d6d357b24378a422144b4b2
  gpu: NVIDIA GeForce RTX 5060 Ti
  temporal_backend: pt16
  image_batch: 1
  lookahead_source_frames: 0
  scoring_track_origin: current_decoder
  common_score_cutoff: 0.50
  bootstrap_clusters: [clip_id, camera_id, player_id]
  bootstrap_draws: 10000
  bootstrap_seed: 2707
metrics:
  evaluation_images: 6844
  eligible_player_boxes: 26276
  input_series: 24
  stride1_frames: 13656
  stride2_frames: 6844
  temporal_accuracy_conditions: 7
  single_frame_accuracy_controls: 10
  same_job_speed_conditions: 12
  same_job_pareto_eligible_conditions: 0
  common_score_raw_recall:
    codino_vit_l_pt16: {recall_50: 0.977051, recall_75: 0.487175, small_recall_50: 0.964891}
    taq_pt16_stride1: {recall_50: 0.759552, recall_75: 0.174608, small_recall_50: 0.856639}
    memotr_pt16_stride1: {recall_50: 0.210801, recall_75: 0.075925, small_recall_50: 0.195049}
repro:
  commit: e8ed73318e3850ca9ac7e7d8d76ab8d77ef1d493
  gpu_execution_commit: 6227a0b9a5e9028a3792fa9acfd458b8aa106893
  command: >-
    env PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    .venv/bin/python -B -u knowledge/runs/run-meiji-temporal-detr-detection/compare_pt16.py
    --cohort "$bench/multiview-player-evaluation-v1"
    --source "$bench/multiview-v1" --artifacts "$artifacts" --codino "$out/codino-stage1"
    --baselines "$out/codino-comparison-v1/baselines.json" --production "$production"
    --queue "$queue" --jobs "$analysis/jobs.json" --output "$analysis/comparison"
artifacts:
  run_dir: knowledge/runs/run-meiji-temporal-detr-detection
  evidence: knowledge/runs/run-meiji-temporal-detr-detection/pt16/pt16-evidence.json
  comparison: knowledge/runs/run-meiji-temporal-detr-detection/pt16/comparison.csv
  timing: knowledge/runs/run-meiji-temporal-detr-detection/pt16/pareto.json
  record: knowledge/runs/run-meiji-temporal-detr-detection/pt16/record.json
parents:
- run-meiji-multiview-player-evaluation
- run-meiji-player-model-comparison
- run-meiji-codetr-dinov3-detection
relations: []
papers: []
tags:
- meiji-4cam
- player-detection
- temporal-detr
- fp16
---

## 考察

固定Meiji 4camの6 clipで、TAQ-MOTR MixとMeMOTRのPT16全7条件が、公式出力と共通 score ≥0.50 の全体 Recall@0.50・@0.75で最良の単フレーム対照に劣後した。共通閾値の標準 decoder R50はTAQ 75.96%、MeMOTR 21.08%、Co-DINO ViT-L 97.71%。TAQのQPN −1は同じ重みの標準設定に対し共通閾値で +8.63 ppだった。遮蔽候補ではTAQの一部を保留とした。配置済みSMPLからの部分参照に対する一致度で、学習データやbackbone等の違いも含む。 [全体・難例・設定感度](../../runs/run-meiji-temporal-detr-detection/RESULTS.md)

交差時の独立boxは共通閾値の標準native trackでTAQ 220/521、MeMOTR 24/521、Co-DINO ViT-Lの単フレーム出力は333/521。trackのID診断は対応済み観測と遷移に限った。代表2区間の6面動画はハッシュ付きで保存した。 [時間診断とID](../../runs/run-meiji-temporal-detr-detection/RESULTS.md#欠測交差id) · [代表区間の記録](../../runs/run-meiji-temporal-detr-detection/pt16/record.json)

速度計測は同一の排他GPU jobで全12条件を完走した。再計測後も外部CPU負荷が続き、Paretoの適格点は0件。本比較のPT16結果から、TAQ・MeMOTRを優先の検出器置換候補には加えない。時系列TRT16の全件、下流の3D再構成、CPU負荷を抑えた速度比較は未確認。 [速度・残件](../../runs/run-meiji-temporal-detr-detection/RESULTS.md#同一-queue-job-の速度とvram) · [既存候補と現状判断](../../summary.md#人物player_detectionperson_trackingplayer_association)
