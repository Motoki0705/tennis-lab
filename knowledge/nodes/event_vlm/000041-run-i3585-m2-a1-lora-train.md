---
id: run-i3585-m2-a1-lora-train
type: run
task: event_vlm
sequence: 41
recorded_at: '2026-12-06'
title: M2 A1 LoRA 学習（train 3,349件 × 3 epoch）
issue: 3585
provider: codex
date: '2026-12-05'
status: done
config:
  model: Qwen/Qwen3.5-4B
  revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  model_files_sha256: 8a380278d0e2dd4ed030869add6de07df161a4b77275a533b29ac488fc878f45
  dataset: event-vlm-sft-v1
  split: train
  train_examples: 3349
  train_manifest_sha256: ae2169b18666453fc0c76302764f22f1b6039092bac640641fe9a31b28cc6db3
  config_file: src/tasks/event_vlm/sft/training/m2-a1.json
  method: lora
  vision_encoder_frozen: true
  lora_target_linear_projections: 248
  trainable_parameters: 32464896
  dtype: bfloat16
  attention_implementation: flash_attention_2
  gradient_checkpointing: none
  micro_batch_size: 2
  effective_batch_size: 16
  epochs: 3
  total_updates: 630
  seed: 0
  lsf_job_id: 3587
  cpu_slots: 1
metrics:
  examples_processed: 10047
  total_input_tokens: 29487627
  total_visual_tokens: 23459700
  total_supervised_tokens: 516987
  epoch_01_mean_loss: 0.031296
  epoch_02_mean_loss: 0.02038
  epoch_03_mean_loss: 0.011998
  update_seconds: 6789.956477607368
  tokens_per_second: 4342.8300457075675
  attempt_seconds: 8107.186662893975
  attempt_checkpoint_seconds: 1215.724459346966
  lsf_gpu_seconds: 8200
  peak_vram_mib: 80829
  peak_reserved_bytes: 84135641088
  peak_allocated_bytes: 76436662784
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3585/20261205T170133Z-a3d1
  drive_outputs:
  - outputs/event_vlm/sft/m2-a1/production/20261205T170133Z-a3d1/training
  sha256:
    training/SHA256SUMS: 4d42d1d1930837782488141bcc833b6adbe9359a5d9ffa44c3ced4b66b70066e
    training/run.json: 539c66a8f2d32ea3ea4b14fa09117ef52c991433e2af738ccb20272625da9c0f
    training/summary.json: ab246df47e3fd9845454e05c13bf6013d2106e995c29be23697bf315e10ee4f0
    training/updates.jsonl: fb48afb9167666d046036860fcb9c37fcbdff95d2c75289f5e5d506195a15a4e
    checkpoints/epoch-01/checkpoint.json: 9a543b04434e4cd320e6b3dd9cf69080c0f160251ade9cc93d11280ce9a94777
    checkpoints/epoch-02/checkpoint.json: 7e3bc05d75b7bf2a31f922c958318fe2e948f682ad911bace7d04dfc81d6fb14
    checkpoints/epoch-03/checkpoint.json: ff05953fbedb23e84ca5175d4a3fd0e296d44fb691f50ff1759d690804af3e68
    status.json: 3f79614b3b8a646180d69b710a95ab9b62697f902afacc63603de8ed35da245c
  merged_bf16_model_files_sha256:
    epoch-01: 32abc38026cde3791fdf9cb7b5cf760e3620776055154e1679602eeaf8aa06a2
    epoch-02: 1ee3e7995be7ebdd48494744f9965abde651f33ef4ebf011e8634879a080f62a
    epoch-03: 14571772bb204c49edf87986a19ddafbdf4b530bec1dc9e7db9a7ea83cc2dcf7
parents:
- run-i3144-event-vlm-sft-v1
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: d6e29b4fedbaf10382e643aa48f4827f0dfdde28
  branch: refs/heads/wsl/codex/parent-2750-issue-3585-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: SFT_MODEL=M2 TENNIS_MEIJI_IA_ROOT=/hpc_share/$USER/eval-3585 bash src/tasks/event_vlm/sft/training/meiji.sh submit d6e29b4fedbaf10382e643aa48f4827f0dfdde28 --micro-batch 2 --attention flash_attention_2 --checkpointing none
---

meiji-ia の A100 80 GB を排他確保し、固定 `event-vlm-sft-v1` の train 3,349 件（tool call 形式 A1）で M2（`Qwen/Qwen3.5-4B`）を LoRA 学習した。視覚エンコーダと出力ヘッドを凍結し、言語部の 248 個の線形射影（32,464,896 パラメータ）を学習対象とした。

1. **前処理と速度計測**: CPU LSF 3583 で train 3,349 件の入力（9,829,209 token、うち視覚 7,819,900・監督 172,329 token、最長 4,169 token）を準備した。LSF 3585（1,557 GPU 秒）で 10 構成を比較し、最速の BF16・FlashAttention 2・micro-batch 2・勾配チェックポイント無効（11.73 秒/更新、4,337.91 token/秒、ピーク予約 78,690 MiB）を採用した（micro-batch 4 は CUDA OOM）。
2. **再開検証（LSF 3586）**: 更新 1 の checkpoint から更新 2〜5 を再開し、連続実行と loss・学習率・入力/監督 token 数が完全一致し、更新 5 の LoRA 重みおよび `state.pt` がバイト一致することを確認した（A100 確保 443 秒）。
3. **本番学習（LSF 3587）**: 検証済みの更新 5 から残り 625 更新を実行し、計 630 更新（3 epoch、累計入力 29,487,627 token、監督 516,987 token）を完走した。epoch 平均 loss は `0.031296` → `0.020380` → `0.011998` に低下した。本番区間の A100 確保は 8,200 秒、ピーク VRAM は 80,829 MiB だった。
4. **Drive 照合と BF16 統合（CPU LSF 3588）**: 学習成果物 40 ファイルを Drive と再照合して差分 0 件を確認し、epoch-01/02/03 末の LoRA adapter を固定 M2 に BF16 統合して評価重みの SHA-256 を確定した。

各 epoch 末 checkpoint の val 848 件評価は [M2 A1 の val 評価](000042-run-i3585-m2-a1-nonthinking-tool-val848.md) に記録した。
