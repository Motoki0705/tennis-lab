---
id: run-court-weather-sun-a0-fit-20261205
type: run
task: court_detection
sequence: 86
recorded_at: '2026-12-05'
title: B00のA0本番1,200更新とvalidationの中断
issue: 2710
provider: codex
session: 01a2327b-2f58-7301-878d-f3b6d0d74428
date: '2026-12-05'
status: failed
summary_impact: none
config:
  preset: train_data_scaling
  condition: A0
  training_seed: 42
  training_samples: 2048
  batch_synthetic: 8
  batch_real: 0
  long_side_px: 512
  precision: bf16-mixed
  compile: false
  warmup_updates: 120
  dataloader_workers: 4
  gpu: NVIDIA GeForce RTX 5060 Ti
metrics:
  optimizer_updates_verified: 1200
  training_seconds_through_update_1200: 1340.503
  mean_seconds_per_update: 1.117086
  fit_queue_seconds: 1868.684
  dependent_val_queue_seconds: 12.725
  training_peak_cuda_allocated_gib: 10.537
  training_peak_cuda_reserved_gib: 11.172
  fit_peak_sampled_gpu_used_gib: 11.654
  fit_peak_sampled_scope_anon_plus_mapped_gib: 8.161
  fit_peak_sampled_process_high_water_rss_gib: 6.923
  fit_scope_peak_including_cache_gib: 10.000
repro:
  commit: fa5a0805775286588d27cb7e4751b75d1d6cd35d
  branch: codex/parent-2710-issue-2710-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: 'timeout --foreground --signal=TERM --kill-after=20s 59m systemd-run --user
    --quiet --scope -p MemoryMax=10G -p MemorySwapMax=0 -- env TRAINING_QUEUE_DIR=/home/kamimura/projects/tennis-lab/.training_queue
    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    .venv/bin/python -B -u knowledge/runs/run-court-weather-sun-foundation/resource_guard.py
    --report /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1/telemetry/A0-s42-fit-r2.json
    -- .venv/bin/python -B -u knowledge/runs/run-court-weather-sun-foundation/production.py
    fit --campaign /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1
    --condition A0 --checkpoint-root /home/kamimura/projects/tennis-lab/ckpt --external-asset-root
    /home/kamimura/projects/tennis-lab/third_party --queue /home/kamimura/projects/tennis-lab/.training_queue '
artifacts:
  run_dir: knowledge/runs/run-court-weather-sun-a0-fit-20261205
  log: .training_queue/logs/0-8203601471407023358_2026-12-04T15-35-28-592976641Z_733214_i2710-court-weather-sun-a0-fit-r2.log
  output_dir: /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1/runs/A0-s42/logs/version_0
  interruption_receipt: knowledge/runs/run-court-weather-sun-a0-fit-20261205/interrupted-fit.json
  resolved_config: knowledge/runs/run-court-weather-sun-a0-fit-20261205/resolved-config.yaml
parents:
- run-court-weather-sun-a0-speed-20261202
relations: []
papers: []
tags:
- a0
- synthetic-court
- resource-limit
---

B00の凍結済みA0 2,048件を使い、本番のseed 42、1,200更新、warmup 120、BF16、batch 8で実行した。初回のfitとvalはqueueサービスから `nvidia-smi` を解決できず、学習と評価の起動前に終了した。WSLのドライバー探索を修正した再投入では最終更新まで進んだ。 [凍結入力と投入手順](../../runs/run-court-weather-sun-foundation/README.md)

保存された `update-00001200.ckpt` をCPUで読み込み、 `global_step` と246件のoptimizer stateの `step` がすべて1,200で一致することを確認した。SHA-256は `7b98a5ce21a12fc337efbb953f6062ef50bf4d684b64b67767f79c9ba24e41df`、サイズは1,317,291,829 byte。保存設定は凍結したtrain subsetと `real-video-v1` registryに対応する。10更新ごとの120ブロックの合計は1,340.50秒で、平均は1.117秒/更新。 [両段階の終端記録とcheckpoint検証](../../runs/run-court-weather-sun-a0-fit-20261205/interrupted-fit.json) · [解決済み設定](../../runs/run-court-weather-sun-a0-fit-20261205/resolved-config.yaml)

最終validation中にjob全体の匿名メモリとマップ済みページの合計が8.161 GiBに達し、8 GiBの運用上限で資源監視がfitを終了した。個別プロセスの最大RSSは6.923 GiB、キャッシュを含むcgroupピークは10.000 GiB、GPU全体のサンプルピークは11.654 GiB。fitのqueue占有は1,868.68秒だった。後続のvalはfitの失敗を検出し、採点前に終了した。後続jobの占有は12.73秒だった。

最終validation後に書く初期weightのハッシュ、9,600 drawの順序ハッシュ、成功receiptは欠測。実val・実testのスコアも欠測。復旧候補は既存checkpointを読み込む独立したvalと、実測ハッシュを保存できる形でのfit再実行。今回の記録は本番設定で学習が1,200更新に達した証拠と、中断箇所の特定に用いる。
