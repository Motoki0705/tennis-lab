---
id: run-meiji-temporal-detr-detection
type: run
task: player_detection
sequence: 13
recorded_at: '2026-12-02'
title: Meiji 4camの時系列人物検出・追跡比較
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
  temporal_backends: [pt16, trt16]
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
  temporal_accuracy_conditions: 8
  single_frame_accuracy_controls: 10
  same_job_speed_conditions: 13
  same_job_pareto_eligible_conditions: 12
  same_job_cuda_event_conditions: 13
  common_score_raw_recall:
    codino_vit_l_pt16: {recall_50: 0.977051, recall_75: 0.487175, small_recall_50: 0.964891}
    taq_pt16_stride1: {recall_50: 0.759552, recall_75: 0.174608, small_recall_50: 0.856639}
    memotr_pt16_stride1: {recall_50: 0.210801, recall_75: 0.075925, small_recall_50: 0.195049}
    memotr_trt16_stride1: {recall_50: 0.211067, recall_75: 0.075392, small_recall_50: 0.195124}
repro:
  commit: e8ed73318e3850ca9ac7e7d8d76ab8d77ef1d493
  gpu_execution_commit: 6227a0b9a5e9028a3792fa9acfd458b8aa106893
  followup_gpu_execution_commit: bc1ca04bbf7678d91fee76ef695f2eb3ed1d2da7
  followup_cpu_analysis_commit: 086d35c62ae5e09fcd4a0bfdd0b758fb8c1e9ca6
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
  pt16_evidence: knowledge/runs/run-meiji-temporal-detr-detection/pt16/pt16-evidence.json
  evidence: knowledge/runs/run-meiji-temporal-detr-detection/followup/evidence.json
  comparison: knowledge/runs/run-meiji-temporal-detr-detection/RESULTS.md
  timing: knowledge/runs/run-meiji-temporal-detr-detection/followup/pareto.json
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

固定Meiji 4camの6 clipで、TAQ-MOTR MixとMeMOTRのPT16全7条件とMeMOTR TRT16は、公式出力と共通 score ≥0.50 の全体 Recall@0.50・@0.75で最良の単フレーム対照に劣後した。共通閾値の標準 decoder R50はTAQ PT16 75.96%、MeMOTR TRT16 21.11%、Co-DINO ViT-L PT16 97.71%。MeMOTRのTRT16化ではR50が同等、R75が0.053 pp劣後した。TAQのQPN −1は標準に対して共通R50が +8.63 pp、遮蔽候補の一部は単フレーム対照に対して保留。配置済みSMPLの部分参照に対する一致度で、学習データ・backboneなどの違いを含む。 [全体・難例・設定感度](../../runs/run-meiji-temporal-detr-detection/RESULTS.md)

交差時の独立boxは共通閾値の標準native trackでTAQ PT16 220/521、MeMOTR TRT16 25/521、Co-DINO ViT-Lの単フレーム出力は333/521。保存済みDINO TRT16＋標準追跡のID付き対応点は共通閾値で25,017点、ID一貫性90.32%。TAQは19,855点で99.25%だった。ID診断は対応済み観測と遷移に限った。代表2区間の8面動画はハッシュ付きで保存した。 [時間診断とID](../../runs/run-meiji-temporal-detr-detection/RESULTS.md#欠測交差id) · [標準経路との比較](../../runs/run-meiji-temporal-detr-detection/followup/standard-track-identity.json) · [代表区間の記録](../../runs/run-meiji-temporal-detr-detection/followup/evidence.json)

速度再計測は排他GPU jobの13条件中12条件が外部CPU負荷の新基準に適格だった。MeMOTR TRT16は適格wall P50 68.69 ms、TAQ PT16は87.38 ms。stage wallとCUDA eventの両Paretoで単フレーム対照に劣後し、TAQ・MeMOTRを優先の置換候補に加える根拠は得られなかった。TAQ TRT16はparity不合格、Co-DINO ViT-Lのwallは共有負荷下の参考値。 [速度・残件](../../runs/run-meiji-temporal-detr-detection/RESULTS.md#同一-queue-job-の速度とvram) · [既存候補と現状判断](../../summary.md#人物player_detectionperson_trackingplayer_association)

028/cam3と004/cam3では、TAQの保存済み decoder BBox と native ID の両方が既存の選手選別と COCO17 観測出力まで通った。選別グループ数は標準に比べ028で4→2、004で5→1。交差の2人に独立boxが対応した点は028で3/13→8/13、004で2/13→0/13。4視点から3Dまでの置換効果は未検証。 [1視点の結果と reproducer](../../runs/run-meiji-temporal-detr-detection/TENNIS_SCENE.md#代表1視点の接続結果) · [接続のハッシュ付き証拠](../../runs/run-meiji-temporal-detr-detection/followup/scene-connection.json)
