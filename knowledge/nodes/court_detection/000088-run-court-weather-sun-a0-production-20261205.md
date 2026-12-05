---
id: run-court-weather-sun-a0-production-20261205
type: run
task: court_detection
sequence: 88
recorded_at: '2026-12-05'
title: B00のA0本番1,200更新と実画像val
issue: 2710
provider: codex
session: 01a2327b-2f58-7301-878d-f3b6d0d74428
date: '2026-12-05'
status: done
summary_impact: none
config:
  preset: train_data_scaling
  condition: A0
  training_seed: 42
  training_samples: 2048
  training_draws: 9600
  optimizer_updates: 1200
  warmup_updates: 120
  batch_synthetic: 8
  batch_real: 0
  long_side_px: 512
  precision: bf16-mixed
  compile: false
  train_workers: 4
  fit_validation_workers: 0
  checkpoint_writer: atomic_local_file
  gpu: NVIDIA GeForce RTX 5060 Ti
  eval_registry: real-video-v1
  eval_split: val
  eval_batch_size: 8
metrics:
  real_val_images: 4468
  real_val_kp_mean_distance_px: 104.38447570800781
  real_val_kp_median_distance_px: 65.30926513671875
  real_val_line_dice: 0.36995425820350647
  real_val_seg_miou: 0.24474366009235382
  real_val_semantic_line_miou: 0.17410516738891602
  fit_train_start_to_validation_seconds: 1341.020
  fit_validation_seconds: 924.756
  fit_queue_seconds: 2604.277
  real_val_queue_seconds: 614.530
  total_queue_seconds: 3218.807
  fit_peak_gpu_used_sampled_gib: 11.655
  fit_peak_host_scope_anon_plus_mapped_gib: 7.250
  fit_peak_process_high_water_rss_gib: 7.571
  real_val_peak_gpu_used_sampled_gib: 2.985
  real_val_peak_host_scope_anon_plus_mapped_gib: 6.773
  real_val_peak_process_high_water_rss_gib: 5.787
repro:
  commit: 83e0991e1825d00fbee672e4ced51b2fa4ee5924
  branch: codex/parent-2710-issue-2710-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: /usr/bin/timeout --foreground --signal=TERM --kill-after=20s 59m /usr/bin/systemd-run
    --user --quiet --scope -p MemoryMax=10G -p MemorySwapMax=0 -- /usr/bin/env TRAINING_QUEUE_DIR=/home/kamimura/projects/tennis-lab/.training_queue
    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    /home/kamimura/projects/tennis-lab/.claude/worktrees/parent-2710-issue-2710-primary/.venv/bin/python
    -B -u knowledge/runs/run-court-weather-sun-foundation/resource_guard.py --report
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1/telemetry/A0-s42-r6-fit.json
    -- /home/kamimura/projects/tennis-lab/.claude/worktrees/parent-2710-issue-2710-primary/.venv/bin/python
    -B -u knowledge/runs/run-court-weather-sun-foundation/production.py fit --condition
    A0 --campaign /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1
    --checkpoint-root /home/kamimura/projects/tennis-lab/ckpt --external-asset-root
    /home/kamimura/projects/tennis-lab/third_party --queue /home/kamimura/projects/tennis-lab/.training_queue
    --after-probes 0-8203591754476586173_2026-12-04T18-17-25-523413826Z_4059915_i2710-court-weather-sun-a0-validation-control-r5.job
    0-8203594009113236961_2026-12-04T17-39-50-886763038Z_3232215_i2710-a0-validation-memory-r4-serial.job
artifacts:
  run_dir: knowledge/runs/run-court-weather-sun-a0-production-20261205
  log: .training_queue/logs/0-8203571550707391329_2026-12-04T23-54-09-292608670Z_217981_i2710-court-weather-sun-a0-fit-r6.log
  output_dir: outputs/court_detection/campaign/weather-sun-ablation-v1/runs/A0-s42-r6
  val_output_dir: outputs/court_detection/campaign/weather-sun-ablation-v1/evaluation/A0-s42-r6/val
  result_receipt: knowledge/runs/run-court-weather-sun-a0-production-20261205/production-results.json
  resolved_config: knowledge/runs/run-court-weather-sun-a0-production-20261205/resolved-config.yaml
  val_reproduction: knowledge/runs/run-court-weather-sun-a0-production-20261205/val/repro.sh
parents:
- run-court-weather-sun-a0-fit-20261205
- run-court-weather-sun-a0-validation-memory-20261205
relations: []
papers: []
tags: [a0, synthetic-court, weather-sun]
---

凍結済みのB00のA0合成画像2,048枚を使い、seed 42・batch 8・長辺512・BF16で1,200更新した。fitと独立した実valの両方が終了値0。学習開始時の初期重みと実際の9,600 drawを記録し、2,048 IDすべてが凍結した学習集合と一致した。最終checkpointは1,317,291,829 bytes。CPUで `global_step` と246件のoptimizer stateの `step` がすべて1,200で一致することを確認した。fitの実行HEADは `83e0991e1825d00fbee672e4ced51b2fa4ee5924`、実valは `30ffaecdcccb1c32563bd1540f6d16b0fa585625`。この間の差分は計測記録とREADMEだった。 [学習・評価・資源・ハッシュの記録](../../runs/run-court-weather-sun-a0-production-20261205/production-results.json)

fit内のvalidationは最終checkpoint保存後に共通合成val 16枚と実val 4,468枚を採点した。独立した実valでは、凍結済みの `real-video-v1` val 4,468枚を登録順に採点し、件数・順序ハッシュ・checkpointのSHA-256を照合した。

| 評価 | KP平均 | KP中央値 | LINE Dice | SEG mIoU | semantic LINE mIoU |
|---|---:|---:|---:|---:|---:|
| 実val 4,468枚 | 104.384 px | 65.309 px | 0.36995 | 0.24474 | 0.17411 |

KP距離は学習時と同じリサイズ後の画像座標。主比較に必要な原画像座標のKP14、後処理後のH成立率、実画像の条件別集計、実testは未評価。

| 段階 | queue占有 | GPU全体のサンプルピーク | ホストの匿名＋マップ済みのサンプルピーク | 最大プロセスRSS | PyTorchのピーク割当／予約 |
|---|---:|---:|---:|---:|---:|
| fit | 2,604.28秒 | 11.655 GiB | 7.250 GiB | 7.571 GiB | 10.537／11.170 GiB |
| 実val | 614.53秒 | 2.985 GiB | 6.773 GiB | 5.787 GiB | 2.120／2.541 GiB |

学習開始からfit内validationまで1,341.02秒で、checkpoint保存9.73秒を含む。fit内validationは924.76秒。実valの計測区間は593.91秒で、旧・新checkpointの照合を含む。fitと実valの合計queue占有は3,218.81秒（0.894時間）。キャッシュを含むcgroupピークはfitで10.000 GiB、実valで9.420 GiBだった。

旧・新checkpointをCPUで照合した。ファイルSHA-256は旧 `7b98a5ce21a12fc337efbb953f6062ef50bf4d684b64b67767f79c9ba24e41df`、新 `a54f59ab82442aafa355992d3dbe55be42ccf12364d0eea182c4730ee0fd7aea`。凍結backboneの重みハッシュは一致し、学習した後段の重みハッシュには差があった。重みの差の要因は特定していない。新checkpointの学習開始時の重みと9,600 drawを、外観を変えた4条件のfitで照合する。

このrunは5条件比較のA0基準。Court Detectionの採用判断には、4条件の生成・QAと、同じ評価手順による実test全体・条件別の比較が残る。 [共通の入力と手順](../../runs/run-court-weather-sun-foundation/README.md)
