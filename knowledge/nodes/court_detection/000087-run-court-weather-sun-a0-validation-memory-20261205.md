---
id: run-court-weather-sun-a0-validation-memory-20261205
type: run
task: court_detection
sequence: 87
recorded_at: '2026-12-05'
title: B00のA0短縮計測におけるcheckpoint保存時のホストメモリ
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
  optimizer_updates: 10
  validation_worker_counts: [4, 0]
  planned_validation_batches: 10
  fit_host_limit_gib: 8
  physical_gpu_limit_gib: 13
metrics:
  control_completed_validation_batches: 0
  serial_completed_validation_batches: 10
  control_queue_seconds: 347.474
  serial_queue_seconds: 354.399
  production_admission_queue_seconds: 17.751
  control_peak_scope_anon_plus_mapped_gib: 8.025
  control_save_anon_delta_gib: 1.240
  serial_peak_scope_anon_plus_mapped_gib: 7.704
  serial_validation_snapshot_peak_scope_anon_plus_mapped_gib: 6.956
  physical_gpu_sampled_peak_gib: 11.650
  cpu_fixture_lightning_save_rss_delta_mib: 132.238
  cpu_fixture_direct_file_save_rss_delta_mib: 3.238
repro:
  commit: 0f15b9810f27b89696bbb1830cbfdbbe55ebe2e8
  branch: codex/parent-2710-issue-2710-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: /usr/bin/timeout --foreground --signal=TERM --kill-after=20s 19m /usr/bin/systemd-run
    --user --quiet --scope -p MemoryMax=10G -p MemorySwapMax=0 -- /usr/bin/env TRAINING_QUEUE_DIR=/home/kamimura/projects/tennis-lab/.training_queue
    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    /home/kamimura/projects/tennis-lab/.claude/worktrees/parent-2710-issue-2710-primary/.venv/bin/python
    -B -u knowledge/runs/run-court-weather-sun-foundation/resource_guard.py --report
    /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1/telemetry/a0-validation-memory-control.json
    -- /home/kamimura/projects/tennis-lab/.claude/worktrees/parent-2710-issue-2710-primary/.venv/bin/python
    -B -u knowledge/runs/run-court-weather-sun-foundation/val_memory_probe.py control
    --campaign /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1
    --checkpoint-root /home/kamimura/projects/tennis-lab/ckpt --external-asset-root
    /home/kamimura/projects/tennis-lab/third_party --queue /home/kamimura/projects/tennis-lab/.training_queue
artifacts:
  run_dir: knowledge/runs/run-court-weather-sun-a0-validation-memory-20261205
  log: .training_queue/logs/0-8203597316206187976_2026-12-04T16-44-43-793812023Z_2028330_i2710-a0-validation-memory-control.log
  output_dir: /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1/diagnostics/a0-validation-memory-control/fit/logs/version_0
  paired_probe_receipts: knowledge/runs/run-court-weather-sun-a0-validation-memory-20261205/validation-memory.json
  cpu_checkpoint_probe: knowledge/runs/run-court-weather-sun-a0-validation-memory-20261205/checkpoint_writer_probe.py
parents:
- run-court-weather-sun-a0-fit-20261205
relations: []
papers: []
tags:
- a0
- resource-limit
---

本番A0のvalidationを4 workerから0 workerに変更する効果を確認するため、同じ凍結入力で学習10更新とvalidation 10 batchを2件投入した。両計測の初期重みと80 drawの順序は実測ハッシュが一致した。4 worker側は10更新後、validation開始前のLightningのcheckpoint保存中にホスト上限を超えた。匿名メモリが4.931から6.171 GiBに1.240 GiB増え、マップ済みは約1.854 GiBで推移した。合計8.025 GiBで監視が停止させた時点のスタックは `_atomic_save` の `BytesIO` を書き出す箇所だった。 [終端記録とメモリ内訳](../../runs/run-court-weather-sun-a0-validation-memory-20261205/validation-memory.json)

0 worker側は保存とvalidation 10 batchを完走した。job全体のサンプルピークは7.704 GiB、validation期間に採取した時点の最大は6.956 GiBで、validation中も学習用の4 workerは稼働していた。GPU全体のサンプルピークは両計測とも11.650 GiB。対照のvalidationが0件のため、validation入力・指標の一致とworker数によるメモリ差は未確認。本番fitと後続実valは入口の依存確認で終了した。4 jobのqueue占有は合計719.62秒だった。

CPUの合成128 MiBテンソルで、Lightning標準保存時のRSS高水位の増加は132.24 MiB、一時ファイルへの直接保存と原子的な置き換えでは3.24 MiBだった。両方のcheckpointをCPUで読み込み、テンソル値とstepの一致を確認した。GPU計測の観測と合わせると、全checkpointをメモリに作る保存処理が今回の停止に寄与したと考えられる。 [CPU再現スクリプト](../../runs/run-court-weather-sun-a0-validation-memory-20261205/checkpoint_writer_probe.py)

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B knowledge/runs/run-court-weather-sun-a0-validation-memory-20261205/checkpoint_writer_probe.py
```

再試行の候補は保存を同一ディレクトリ内の一時ファイルへの直接書込に変え、診断時は同じ固定重みを使って4 workerと0 workerのvalidationを比較すること。両計測でCUDA attentionのbackwardが非決定的だという警告が出たため、独立したfitの比較ではvalidation workerの影響を分離しにくい。今回の計測はメモリ障害の特定に用いる。実画像の本番精度は欠測。
