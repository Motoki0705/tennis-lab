---
id: run-meiji-codetr-dinov3-detection
type: run
task: player_detection
sequence: 12
recorded_at: '2026-12-02'
title: Meiji 4cam Co-DINO・DINOv3 人物検出比較
issue: 2702
provider: codex
date: '2026-12-02'
status: done
summary_impact: updated
config:
  evaluation_id: meiji_4cam/multiview-player-evaluation-v1
  evaluation_manifest_sha256: 3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580
  speed_id: meiji_4cam/person-model-speed-v1
  speed_manifest_sha256: 64c74d75e5f1afe869911f1620b9c8e8a793fc4c4e4ac830f4abd97b21fb1a62
  timing_protocol_sha256: 39e362cb87c7c373f8c1ad25e5e28025aab89b1467be21ca3139c2fb456136a2
  gpu: NVIDIA GeForce RTX 5060 Ti
  measured_backends: [pt16, trt16]
  image_batch: 1
  torch_threads: 4
  opencv_threads: 1
  warmup: 30
  timed_repetitions: 300
  tta: false
  common_score_cutoff: 0.50
  trt_workspace_gib: 4
metrics:
  evaluation_images: 6844
  eligible_player_boxes: 26276
  fixed_timing_images: 96
  codino_swin_l_pt16:
    recall_50: 0.990371
    recall_75: 0.490029
    small_recall_50: 0.987847
    recall_50_score_ge_0_5: 0.975072
    recall_75_score_ge_0_5: 0.478041
    stage_p50_ms: 618.92
    stage_p95_ms: 653.38
    nvml_peak_delta_mib: 4670
  codino_swin_l_trt16_diagnostic:
    recall_50: 0.990676
    recall_75: 0.487707
    small_recall_50: 0.988522
    recall_50_score_ge_0_5: 0.974654
    recall_75_score_ge_0_5: 0.475225
    stage_p50_ms: 910.62
    stage_p95_ms: 993.84
    nvml_peak_delta_mib: 3270
    parity_iou_p05_all: 0.77117
    parity_iou_p05_score_ge_0_5: 0.94160
  codino_vit_l_pt16:
    recall_50: 0.991437
    recall_75: 0.499277
    small_recall_50: 0.989572
    recall_50_score_ge_0_5: 0.977051
    recall_75_score_ge_0_5: 0.487175
    stage_p50_ms: 1200.13
    stage_p95_ms: 1254.66
    nvml_peak_delta_mib: 10288
  codino_vit_l_trt16_diagnostic:
    recall_50: 0.991703
    recall_75: 0.496841
    small_recall_50: 0.989872
    recall_50_score_ge_0_5: 0.977432
    recall_75_score_ge_0_5: 0.484168
    stage_p50_ms: 1013.35
    stage_p95_ms: 1120.41
    nvml_peak_delta_mib: 3509.58
    parity_iou_p05_all: 0.70471
    parity_iou_p05_score_ge_0_5: 0.94665
repro:
  commit: 26ce556ada5a006bc868172f0e5609a1446298a3
  cpu_aggregation_commit: b14791bb530ee8c7bb65f3cb89d82da8845f104c
  cpu_aggregation_job: 20261202T044254Z_b8ecf3520f4b_codino-trt16-full-cohort-compare
  pt16_execution_commit: 829cda0d08fde4b5347a26e28a565d8f7c31266a
  trt16_diagnostic_execution_commit: 6dcc5406bbd611567545b7079d2951f98f3a938e
  command: >-
    env PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
    .venv/bin/python -B knowledge/runs/run-meiji-codetr-dinov3-detection/compare.py
    --cohort data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-player-evaluation-v1
    --media data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v1
    --baseline-artifacts "$BASELINE_ARTIFACTS"
    --codino-artifacts outputs/tennis_scene/evaluate/co-detr-dinov3/full-v1
    --queue-artifacts "$QUEUE_ARTIFACTS"
    --output "$OUT"
artifacts:
  run_dir: knowledge/runs/run-meiji-codetr-dinov3-detection
  comparison: knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/conditions.csv
  evidence: knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/comparison-evidence.json
  parity_evidence: knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/trt16-full-cohort-evidence.json
  diagnostics: knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/diagnostics.csv
  detection_plot: knowledge/runs/run-meiji-codetr-dinov3-detection/comparison/pareto-detection.png
parents:
- run-meiji-multiview-player-evaluation
- run-person-model-speed-baseline
relations:
- to: run-meiji-player-model-comparison
  rel: compares
  note: 同一の疑似BBoxと速度計測契約で検出器4条件を追加した。
- to: run-meiji-stopped-clip-observations
  rel: related
  note: 停止事例のフレームで疑似選手BBoxへの検出対応を比較した。
papers: []
tags:
- meiji-4cam
- player-detection
- fp16
- tensorrt
---

## 要約

明治4カメラの固定6 clip・6,844画像・26,276疑似選手BBoxを使い、Co-DINOの公式Swin-L・ViT-LをPT16とTRT16で計測した。速度はB=1で固定96画像を同じ順に使い、前処理から元画像座標のBBoxをCPUに返すまでの同期込み stage wall を ms/画像で集計した。Recallは0〜1の比率で、小人物は疑似BBoxの高さ80 px未満。疑似BBoxは既存の人物検出・姿勢観測を用いたGVHMR配置から得ており、clipの選定にも偏りがある。未注釈人物を含むためPrecisionとAPは算出していない。 [比較表と計測条件](../../runs/run-meiji-codetr-dinov3-detection/COMPARISON.md#accuracy-and-latency)

## 既存比較との比較

公式後処理でのRecall@0.50/0.75はSwin-L PT16が99.04%/49.00%、ViT-L PT16が99.14%/49.93%。Recall@0.50はECDet-L O365 PT16の98.19%、Recall@0.75はDINO Swin-L PT16の46.99%を上回った。Swin-Lのstage wall P50は618.92 ms/画像でECDet-Lの11.70倍、ViT-Lはさらに約1.94倍だった。小人物・近接・遮蔽・画像端別の結果と、連続フレームの欠測・共有box・重複の診断を残した。ECDet-Lとの横並びでは、Co-DINOが疑似選手を拾った例と欠測した例が各2件ある。 [既存比較](000011-run-meiji-player-model-comparison.md) · [診断と代表画像](../../runs/run-meiji-codetr-dinov3-detection/COMPARISON.md#scene-and-temporal-diagnostics)

## TRT16とDINOv3 7Bの扱い

Co-DINOの両TRT16 planはworkspace 4 GiBで作成できた。6,844画像のPT16照合で、IoU P05は全人物行でSwin-L 0.77117・ViT-L 0.70471、共通score ≥0.50で0.94160・0.94665だった。scoreで絞ると欠測・余剰は各1%未満になり、高scoreでも位置ずれが残ってIoU P05の基準0.98を下回った。両TRT16をparity不合格の診断点として速度図に表示し、frontierの算出から除外した。Swin-LのTRT16はP50 910.62 ms/画像でPT16より長く、ViT-Lは1,013.35 ms/画像でPT16より短かった。位置ずれを生じた演算は未特定。 [全件照合](../../runs/run-meiji-codetr-dinov3-detection/CODINO.md#full-cohort-measurement-after-failed-parity) · [Pareto図](../../runs/run-meiji-codetr-dinov3-detection/comparison/pareto-detection.png)

DINOv3 ViT-7B/16＋Plain-DETRのPT16・TRT16は、人間の判断（2026-12-02、選択肢 B）に従い欠測。公式構成のPT16 B=1のテンソル容量下限17.30 GiBがRTX 5060 Tiの実容量16,311 MiBを超える。公式重みは未取得で完全SHA-256は未確認。TRT16のplan作成と別機材の実測も未実施。 [公式資産・容量見積もり](../../runs/run-meiji-codetr-dinov3-detection/DINOV3.md)

## 次に有効な実験

Swin-L PT16を高Recallのオフライン候補に加える。#2636の停止区間と検出欠測が悪化した例を対象に、候補の実BBoxをViTPose-Hへ入力し、追跡・対応・再構成の設定を固定して、独立に確認した選手ID、停止理由、3Dの有効範囲と精度を比較する。RF-DETR-L PT16とECDet-L/X O365 PT16を速度と精度の対照に使う。追跡・3Dの実測と利用条件の確認は採用判断に残る。 [下流の検証方針](../../runs/run-meiji-codetr-dinov3-detection/COMPARISON.md#relation-to-stopped-clips-and-downstream-selection) · [現状判断](../../summary.md#人物player_detectionperson_trackingplayer_association)

## 再現手順

公開した `conditions.csv` と `pareto-detection.png` を再生成するには、`repro.commit` の生成コードで `repro.command` を実行し、出力を証拠索引のSHA-256と照合する。 `BASELINE_ARTIFACTS` と `QUEUE_ARTIFACTS` はメインcheckoutの `.worktree-outputs` と `.training_queue` を指し、`OUT` は新規の出力先を指定する。元のCPU集計ジョブとその実行版は `repro.cpu_aggregation_job` と `repro.cpu_aggregation_commit` に記録した。推論評価のためTensorBoard曲線は対象外。 [生成コマンドとハッシュ照合](../../runs/run-meiji-codetr-dinov3-detection/COMPARISON.md#cpu-reproduction) · [実行記録](../../runs/run-meiji-codetr-dinov3-detection/CODINO.md#full-cohort-commands)
