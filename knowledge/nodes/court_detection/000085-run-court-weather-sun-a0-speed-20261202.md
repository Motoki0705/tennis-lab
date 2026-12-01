---
id: run-court-weather-sun-a0-speed-20261202
type: run
task: court_detection
sequence: 85
recorded_at: '2026-12-02'
title: B00天候・太陽光比較に向けたA0の100更新速度確認
issue: 2710
provider: codex
session: 01a2327b-2f58-7301-878d-f3b6d0d74428
date: '2026-12-02'
status: done
summary_impact: none
config:
  preset: train_data_scaling
  condition: A0
  training_seed: 42
  training_samples: 2048
  batch_synthetic: 8
  batch_real: 0
  long_side_px: 512
  backbone: dinov3_vitb16_frozen
  transformer_width: 768
  transformer_layers: 8
  decoder_channels: 512
  precision: bf16-mixed
  compile: false
  warmup_updates: 10
  gpu: NVIDIA GeForce RTX 5060 Ti
metrics:
  optimizer_updates: 100
  steady_seconds_per_update: 1.101549
  slowest_steady_block_seconds_per_update: 1.357066
  peak_cuda_allocated_gib: 10.537
  peak_cuda_reserved_gib: 11.17
  startup_seconds: 386.543
  fit_wall_seconds: 553.751
  checkpoint_write_seconds: 5.171
  checkpoint_cpu_read_seconds: 3.631
  val_real_images_timed: 256
  validation_probe_wall_seconds: 32.543
  estimated_val_pass_seconds: 433.385
  estimated_test_pass_seconds: 424.257
  estimated_five_runs_hours_u1200_mean: 5.278
  estimated_five_runs_hours_u1200_slow_block: 5.704
repro:
  commit: 5fa265e3d80ea31b4f5a3056d2728feb66850d2c
  branch: codex/parent-2710-issue-2710-primary
  remote: git@github.com:Motoki0705/tennis-lab.git
  command: timeout --foreground --signal=TERM --kill-after=20s 19m env PYTHONPATH=.
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -u knowledge/runs/run-court-weather-sun-foundation/speed.py
    --campaign outputs/court_detection/campaign/weather-sun-ablation-v1 --checkpoint-root
    /home/kamimura/projects/tennis-lab/ckpt --external-asset-root /home/kamimura/projects/tennis-lab/third_party
artifacts:
  run_dir: knowledge/runs/run-court-weather-sun-a0-speed-20261202
  log: .training_queue/logs/0-8203853087972468752_2026-12-01T17-41-52-027531247Z_1585784_i2710-court-weather-sun-a0-speed-r2.log
  output_dir: /mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2710-issue-2710-primary/court_detection/campaign/weather-sun-ablation-v1/runs/speed-a0-s42/logs/version_0
  speed_receipt: knowledge/runs/run-court-weather-sun-a0-speed-20261202/speed.json
  resolved_config: knowledge/runs/run-court-weather-sun-a0-speed-20261202/resolved-config.yaml
  curves: knowledge/runs/run-court-weather-sun-a0-speed-20261202/curves.png
parents:
- run-court-scene-diversity-6000-v1
relations: []
papers: []
tags:
- a0
- timing-probe
- synthetic-court
---

共通基盤の検証として、B00のA0合成2,048枚からbatch 8・seed 42で100更新を完了した。実行HEADとqueue終端 `done`、 `update-00000100.ckpt` のSHA-256と `global_step=100`、保存設定、固定registryを照合した。samplerで800学習drawを再計算し、固定val冒頭256枚の順序と併せて実行時のハッシュに一致した。初期backbone・後段のハッシュも採取した。 [計測票](../../runs/run-court-weather-sun-a0-speed-20261202/speed.json) · [解決済み設定](../../runs/run-court-weather-sun-a0-speed-20261202/resolved-config.yaml)

更新11〜100の平均は1.102秒/更新、定常10更新ブロックの最遅は1.357秒/更新。CUDAピークはallocated 10.54 GiB、reserved 11.17 GiB。queueの半枠相当を超えるため、同構成には `all` を使う。fitは入力検証と起動386.54秒を含め553.75秒で、queueの占有は約9分35秒だった。1.227 GiBのcheckpointは書込5.17秒、CPU読込3.63秒。

最終validationは共通合成16枚と実val 256枚を32.54秒で処理した。定常0.761秒/batchから実val 4,468枚は433.38秒、test 4,372枚は424.26秒と見積もった。別プロセスでの全件評価は、checkpoint読込と入力再検証・モデル起動の余裕として、同じ起動時間を足すと約824秒／814秒になる。全件の評価時間と、H後処理や定性出力の所要は未計測。testの採点は本番へ保留した。

5条件の各runで、fit起動・初回の追加時間・checkpoint・fit時の全valと、後から別々に実行する実val/testの起動・読込・全件処理を合わせて固定費2,478.14秒と見積もる。5条件の総時間は `5 × (2478.14 + U × 更新秒) / 3600` 時間。U=1,200なら平均で5.28時間、最遅ブロックの速度を全更新に当てた場合5.70時間。6時間からの残りは後者で約18分。1条件のfitだけでも約36〜41分の連続枠を見込む。候補はU=1,200、warmup 120、validationとexact checkpointは1,200更新ごと、全条件compile無効。親が本番Uを確定する。 [本番コマンド案](../../runs/run-court-weather-sun-foundation/README.md#本番の学習・評価コマンド案)

初回試行はregistryのパス契約違反で学習前に終了した。role-relative指定を修正して同じ条件で再登録した。速度確認のcheckpointは本比較の学習初期値にも精度結果にも使わない。速度のみを測ったため、現行のCourt Detection採用判断・精度比較の結論は従来の根拠に従う。
