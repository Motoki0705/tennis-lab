---
id: run-i4569-datasets-dpt-t32-s42
type: run
task: ball_detection
sequence: 100
recorded_at: '2026-12-13'
title: 独立 dataset からの長系列 DPT 学習と評価（T32・8 更新）
issue: 4569
provider: codex
session: 01a26bbb-42e9-70f1-ad84-aecf8cee365b
date: '2026-12-13'
status: done
summary_impact: none
config:
  model: mdd_dpt_heatmap
  frames: 32
  teacher: observed_only
  train_clips: 4
  val_clips: 4
  seed: 42
  updates: 8
metrics:
  queue_seconds: 130.478
  train_loss_first: 0.13018063926696777
  train_loss_last: 0.0033926432213139913
  val_mean_error_px: 887.3647634153575
  val_median_error_px: 911.2570495605469
  val_p95_error_px: 1190.4732971191406
  val_within_distance_rate: 0.0
  val_negative_fpr: 0.06818181818181818
  val_observed_fnr: 0.6242544731610338
repro:
  commit: c60a417fbce9f47a25467c7021d5fb122b34c767
  branch: codex/parent-4437-issue-4569-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: 'set -euo pipefail; test "$(git rev-parse HEAD)" = c60a417fbce9f47a25467c7021d5fb122b34c767;
    test -z "$(git status --porcelain)"; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
    OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HYDRA_FULL_ERROR=1 PYTORCH_ALLOC_CONF=expandable_segments:True;
    work="$(realpath outputs)/ball_detection/train/i4569-dpt-c60a417fb-a1"; mkdir
    -p "$work"; printf "%s" ''{"datasets":[{"name":"tracknet","root":"ball_detection/tracknet","clip_ids":["tracknet/game7/Clip1","tracknet/game9/Clip5"]},{"name":"meiji","root":"ball_detection/meiji","recording_kinds":["3cam","4cam"],"clip_ids":["meiji/video_002/clip_011/cam2","meiji/video_000/clip_010/cam2","meiji/match_001/clip_057/cam0","meiji/match_001/clip_063/cam0"]},{"name":"web","root":"ball_detection/web","clip_ids":["chat_annotation/0VVX8hTKWB4__5c3d2ba4fddf9aa7__f000021699-000022009","chat_annotation/3mL3oF9bF_s__7714b0859f5cbaa1__f000000775-000001100"]}],"teacher":"observed_only","source_weights":{"tracknet":1.0,"meiji":1.0,"web":1.0}}''
    >"$work/selection.json"; sed -e "s/^activation_checkpointing: false/activation_checkpointing:
    true/" -e "s/^frame_chunk_size: null/frame_chunk_size: 4/" src/tasks/ball_detection/configs/model/mdd_dpt_heatmap.yaml
    > "$work/model.cfg"; .venv/bin/python -m src.tasks.ball_detection.scripts.prepare_data
    --data-root /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/data --config
    "$work/selection.json" --output "$work/windows" --window-lengths 32; .venv/bin/python
    -m src.tasks.ball_detection.scripts.train --stage temporal --architecture dpt
    --phase pretrain --manifest "$work/windows/train_T32.json" --evaluation-manifest
    "$work/windows/evaluation_T32.json" --model-config "$work/model.cfg" --output
    "$work/training" --updates 8 --input-frames 128 --microbatch-windows 1 --learning-rate
    0.0001 --warmup-updates 1 --minimum-lr-ratio 0.1 --weight-decay 0.01 --gradient-clip
    1.0 --evaluation-interval 8 --checkpoint-interval 8 --seed 42 --sigma-ratio 0.012
    --gamma 2.0 --schedule-updates 8 --schedule-offset 0 --initial-learning-rate 1e-05
    --freeze-updates 0 --encoder-lr-ratio 1.0 --optimizer-transfer fresh --distance-px
    20 --augmentation none --device cuda --precision bf16 --jpeg-decoder opencv --compile-mode
    off --input-verification lazy --num-workers 0 --cpu-threads 2'
artifacts:
  run_dir: knowledge/runs/run-i4569-datasets-dpt-t32-s42
  log: .training_queue/logs/0-8202881824326709796_2026-12-12T23-29-35-673290203Z_1568838_i4569-dpt-c60a417fb-a1.log
  metrics: knowledge/runs/run-i4569-datasets-dpt-t32-s42/metrics.json
  experiment: knowledge/runs/run-i4569-datasets-dpt-t32-s42/experiment.json
  output_dir: outputs/ball_detection/train/i4569-dpt-c60a417fb-a1/training
parents:
- run-ball-all-frame-protocol-20261022
relations: []
papers: []
tags:
- dataset
- smoke-test
---

## 学習と評価

Web・TrackNet・Meiji 3cam・4cam から train と val に各 1 clip を選んだ。
train は dataset 3 種を等確率で選び、128 枚の pack を T32 の 4 窓に分けて 1 更新した。増強は無効にした。
8 更新で 4 clip すべてが出現し、入力は延べ 1,024 枚、損失は 0.130181 から 0.003393 になった。
窓の準備と評価を含む実行時間は 130.478 秒だった。

評価窓の所有範囲に含まれる 1,228 枚のうち観測 1,006 枚、不在 44 枚を採点し、178 枚を除外した。
観測点の平均誤差は 887.36 px で、20 px 以内に入った例はなかった。
同じ val で決めた閾値 0.412057 での偽陽性は 3/44、偽陰性は 628/1,006 だった。
保存した checkpoint の recipe とコード情報が学習記録に一致し、評価用重みと推論結果の SHA-256 も一致した。

[全フレーム教師の方針](000063-run-ball-all-frame-protocol-20261022.md) で学習から評価まで実行できた。
小規模な動作確認であり、長系列の比較基準と採用判断を維持する。
精度比較には従来の評価集合と更新予算を揃える必要がある。

## 再現情報

[実験設定](../../runs/run-i4569-datasets-dpt-t32-s42/experiment.json)に各 dataset の digest、選択、教師、窓、混合比、seed と Git commit を残した。
学習の run.json から Git commit と解決済み recipe を抽出した。
[計測結果](../../runs/run-i4569-datasets-dpt-t32-s42/metrics.json)に queue の job ID、clip と split、更新ごとの損失、検証指標、checkpoint の SHA-256 を記録した。
[再現コマンド](../../runs/run-i4569-datasets-dpt-t32-s42/repro.sh)の実行には記録時のデータを読み取れる環境と新しい出力先が必要になる。
