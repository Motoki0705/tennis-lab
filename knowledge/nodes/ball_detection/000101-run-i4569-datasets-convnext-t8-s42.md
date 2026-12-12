---
id: run-i4569-datasets-convnext-t8-s42
type: run
task: ball_detection
sequence: 101
recorded_at: '2026-12-13'
title: 独立 dataset からの ConvNeXt heatmap 学習と評価（T8・8 更新）
issue: 4569
provider: codex
session: 01a26bbb-42e9-70f1-ad84-aecf8cee365b
date: '2026-12-13'
status: done
summary_impact: none
config:
  model: conv_next_unet
  frames: 8
  teacher: observed_only
  train_clips: 4
  val_clips: 4
  seed: 42
  updates: 8
metrics:
  queue_seconds: 61.176
  train_loss_first: 0.18754877150058746
  train_loss_last: 0.002374413190409541
  val_loss: 0.0019235009094700217
  val_f1: 0.0
  val_candidate_recall_at_8_20px: 0.0776699036359787
repro:
  commit: c60a417fbce9f47a25467c7021d5fb122b34c767
  branch: codex/parent-4437-issue-4569-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: set -euo pipefail; test "$(git rev-parse HEAD)" = c60a417fbce9f47a25467c7021d5fb122b34c767;
    test -z "$(git status --porcelain)"; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HYDRA_FULL_ERROR=1 PYTORCH_ALLOC_CONF=expandable_segments:True;
    .venv/bin/python -m src.tasks.ball_detection.scripts.train --stage convnext_heatmap
    paths.data_root=/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/data run.output_dir=ball_detection/train/i4569-convnext-c60a417fb-a1
    run.gpus=1 run.test_after_fit=false run.seed=42 'data.datasets=[{name:"tracknet",root:"ball_detection/tracknet",clip_ids:["tracknet/game7/Clip1","tracknet/game9/Clip5"]},{name:"meiji",root:"ball_detection/meiji",recording_kinds:["3cam","4cam"],clip_ids:["meiji/video_002/clip_011/cam2","meiji/video_000/clip_010/cam2","meiji/match_001/clip_057/cam0","meiji/match_001/clip_063/cam0"]},{name:"web",root:"ball_detection/web",clip_ids:["chat_annotation/0VVX8hTKWB4__5c3d2ba4fddf9aa7__f000021699-000022009","chat_annotation/3mL3oF9bF_s__7714b0859f5cbaa1__f000000775-000001100"]}]'
    data.batch_size=2 data.num_workers=0 data.train_sampling.windows_per_epoch=16
    data.train_sampling.seed=1234 training.trainer.max_epochs=1 training.trainer.log_every_n_steps=1
    training.trainer.enable_progress_bar=false training.trainer.enable_model_summary=false
    training.qualitative_logging.enabled=false training.compile.enabled=false training.warmup_steps=0
    training.steps_per_epoch=8
artifacts:
  run_dir: knowledge/runs/run-i4569-datasets-convnext-t8-s42
  log: .training_queue/logs/0-8202881823864519543_2026-12-12T23-29-36-135480456Z_1568880_i4569-convnext-c60a417fb-a1.log
  output_dir: outputs/ball_detection/train/i4569-convnext-c60a417fb-a1/logs/version_0
  metrics: knowledge/runs/run-i4569-datasets-convnext-t8-s42/metrics.json
  experiment: knowledge/runs/run-i4569-datasets-convnext-t8-s42/experiment.json
parents: []
relations:
- to: run-i4569-datasets-dpt-t32-s42
  rel: related
  note: 同じ 8 clip を使って長系列の学習と評価も確認した
papers: []
tags:
- dataset
- smoke-test
---

## 学習と評価

Web・TrackNet・Meiji 3cam・4cam から train と val に各 1 clip を選んだ。
train は既定の等比配分を使い、seed 1234 で 3 dataset から計 16 窓を抽選した。
既定の増強を有効にし、2 窓ずつ 8 更新した。損失は 0.187549 から 0.002374 になり、評価を含む実行時間は 61.176 秒だった。

val 1,278 枚中の単一観測 1,030 枚で、上位 8 候補のいずれかが 20 px 以内に入った例は 80 枚（7.77%）だった。
val loss は 0.001924、F1 は 0 だった。TensorBoard に記録した候補 recall は保存時の監視指標と一致し、
最終 checkpoint の BallDataModule に保存された実験情報は data.json と一致した。

[長系列の動作確認](000100-run-i4569-datasets-dpt-t32-s42.md) と同じ clip と split を使った。
評価対象の選び方と指標が異なるため、両モデル間の優劣は判断できない。
8 更新の結果から検出器の採用判断は変えない。採用候補を評価する際は実 clip での欠損と誤検出も検査する。

## 再現情報

[実験設定](../../runs/run-i4569-datasets-convnext-t8-s42/experiment.json)に各 dataset の digest、選択、教師、窓、混合比、seed と Git commit を残した。
学習の data.json をそのまま保存した。
[計測結果](../../runs/run-i4569-datasets-convnext-t8-s42/metrics.json)に queue の job ID、clip と split、更新ごとの損失、検証指標、checkpoint の SHA-256 を記録した。
[再現コマンド](../../runs/run-i4569-datasets-convnext-t8-s42/repro.sh)の実行には記録時のデータを読み取れる環境と新しい出力先が必要になる。
