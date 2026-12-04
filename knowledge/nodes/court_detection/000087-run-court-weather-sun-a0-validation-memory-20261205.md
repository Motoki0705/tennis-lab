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
  direct_checkpoint_probe_receipts: knowledge/runs/run-court-weather-sun-a0-validation-memory-20261205/direct-validation-memory.json
  validation_parity_and_restart: knowledge/runs/run-court-weather-sun-a0-validation-memory-20261205/validation-parity-and-restart.json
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

両計測でCUDA attentionのbackwardが非決定的だという警告が出たため、直接保存を試した再計測では、診断時に同じ保存済み重みを使用した。

## 直接保存での再計測

両jobとも同じ10更新checkpointを読み、モデル・optimizer・乱数状態を含む全payloadを一時ファイルへ直接保存して原子的に置き換えた。保存後のファイルはどちらも1,317,276,341 bytesで、ファイルSHA-256と読み込んだモデルのbackbone・後段のSHA-256が一致した。追加のoptimizer更新は0。両jobで学習用worker 4を稼働させながらvalidationを計測した。4 worker側の実行時HEADは `7805bd79e61dc0da1b49e3f741148ea5f10fd289`。実行時の未コミット差分はrun READMEだけで、0 worker側と後続2件のHEAD `0d510ac6c9d23bf8a134f9ebe90694088a66ed4f` までのコミット差分も同じREADMEだけだった。 [ログ・実行コマンド・ハッシュ・計測票](../../runs/run-court-weather-sun-a0-validation-memory-20261205/direct-validation-memory.json)

| validation worker | validation処理 | ホストの匿名＋マップ済みのサンプルピーク | 最大プロセスRSS | GPU全体のサンプルピーク | queue占有 |
|---:|---|---:|---:|---:|---:|
| 4 | 0/10 batch、上限で停止 | 8.776 GiB | 6.798 GiB | 1.568 GiB | 398.01秒 |
| 0 | 10/10 batch、validation 43.81秒 | 6.161 GiB | 6.128 GiB | 2.983 GiB | 371.52秒 |

4 worker側は保存直後のホスト使用量が3.844 GiBだった。validation開始時に学習4・validation 4のworkerが存在し、最初のbatchの記録前に匿名4.869 GiBとマップ済み3.907 GiBの合計が8 GiBの上限に達して停止した。0 worker側はvalidation採取時点の最大6.072 GiBで10 batchの入力ハッシュと指標を記録した。4 worker側の入力ハッシュと指標は欠測のため、2条件の測定結果は照合できなかった。

本番fitは対照の計測票が未完了であることを確認して更新前に終了し、実valはfitの失敗を確認して採点前に終了した。4件のqueue占有は合計788.74秒（0.219時間）。A0本番の実val指標と学習時のハッシュは欠測。旧1,200更新checkpointはファイルSHA-256が以前の値と一致した。新checkpointは未生成のため、旧・新の重み比較は未実施。 [旧checkpointの検証](000086-run-court-weather-sun-a0-fit-20261205.md)

## 入力と指標の一致および本番fitの再投入

5回目は4 workerの短縮比較をホスト10 GiB・GPU 13 GiBの上限で実行し、4回目の0 worker側の計測票をSHA-256で照合して再利用した。同じ固定checkpointから読み込んだbackboneと後段の重みのSHA-256、validationの10 batchすべての入力SHA-256、全50指標が完全に一致した。4 worker側はvalidation 29.32秒、ホストの匿名＋マップ済みサンプルピーク8.991 GiB、validation中のスナップショットのピーク9.026 GiB、最大プロセスRSS 7.390 GiB、GPU全体のサンプルピーク2.983 GiB。0 worker側はvalidation 43.81秒、ホストのサンプルピーク6.161 GiB、最大プロセスRSS 6.128 GiB、GPU全体のサンプルピーク2.983 GiB。 [両計測のコマンド・ハッシュ・全指標](../../runs/run-court-weather-sun-a0-validation-memory-20261205/validation-parity-and-restart.json)

本番fit-r5はこの比較を通過して起動し、2026-12-05 03:29 JSTにマシン再起動に伴う `Terminated`（終了値143）で中断した。queue占有は201.61秒。途中出力は `config.yaml` と空の資源計測ファイルで、再開できるcheckpointや実行時の学習ハッシュはなかった。実val-r5はGPU枠の取得前に取消。4 workerの比較とfit-r5の新規queue占有は計576.75秒。学習の更新数とピークメモリの実測値は欠測。

途中出力を `interrupted/A0-s42-r5-reboot-20261205/` に移し、一致を確認済みの比較2件を参照してfit-r6と依存する実val-r6を登録した。fitは更新0から開始し、seed 42、1,200更新、warmup 120、学習用worker 4、fitのvalidation 0 worker、直接保存で実行する。両jobにはホスト8 GiB・GPU 13 GiBの上限を適用した。実画像の本番精度はfitと実valの完了後に記録する。
