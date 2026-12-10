---
id: run-i3696-m2-mixed-lora-train
type: run
task: event_vlm
sequence: 44
recorded_at: '2026-12-08'
title: M2 Mixed SFT LoRA 学習（A1 3,349件 + DB QA 1,698件 × 3 epoch）
issue: 3696
provider: gemini
date: '2026-12-07'
status: done
config:
  model: Qwen/Qwen3.5-4B
  revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  dataset: event-vlm-sft-v1 + db_qa.v2 (train_balanced)
  split: train
  a1_train_examples: 3349
  db_qa_train_raw_examples: 1574
  db_qa_train_balanced_examples: 1698
  examples_per_epoch: 5047
  a1_train_manifest_sha256: ae2169b18666453fc0c76302764f22f1b6039092bac640641fe9a31b28cc6db3
  db_qa_train_balanced_sha256: 01ba83d5ffb9adf65bc0b3f73fb3069a0e408bef618cf2880c13d725420b0158
  db_qa_snapshot_sha256: 8d590c0ecf2abd14e04657180a4098531f5de3bcdd3ff6a16547ded5b500cdda
  prepared_manifest_sha256: ec7bc09fc75d7ee96f03f268b5e561e8e111ca40895f5093214e23c25c72a20b
  variant: mixed_a1_db_qa
  method: lora
  vision_encoder_frozen: true
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05
  lora_target_linear_projections: 248
  trainable_parameters: 32464896
  dtype: bfloat16
  attention_implementation: flash_attention_2
  flash_attention_deterministic: true
  gradient_checkpointing: alternate
  micro_batch_size: 2
  effective_batch_size: 16
  learning_rate: 0.0001
  warmup_ratio: 0.03
  max_length: 8192
  epochs: 3
  total_updates: 948
  seed: 0
  lsf_job_id: 4170
  cpu_slots: 1
metrics:
  examples_processed: 15141
  min_input_tokens: 610
  max_input_tokens: 5602
  overflow_8192_count: 0
  prepared_layout_counts:
    separate: 3333
    horizontal_3: 886
    grid_2x2: 828
  prepared_camera_counts:
    1cam: 2446
    2cam: 887
    3cam: 886
    4cam: 828
  prepared_source_counts:
    web_a1: 2446
    meiji_a1_multicam: 903
    db_qa: 1698
  prepared_token_counts:
    total: {min: 610, max: 5602, sum: 14943003}
    video: {min: 504, max: 5376, sum: 12590894}
    text: {min: 85, max: 596, sum: 2162410}
    output: {min: 2, max: 53, sum: 189699}
  total_input_tokens: 44829009
  total_visual_tokens: 37772682
  total_supervised_tokens: 569097
  epoch_01_mean_loss: 0.044263
  epoch_02_mean_loss: 0.026366
  epoch_03_mean_loss: 0.014495
  final_step_loss: 0.013621
  epoch_03_last20_mean_loss: 0.012435
  update_seconds: 12517.11621943186
  tokens_per_second: 3581.4166948778834
  examples_per_second: 1.209623665273217
  attempt_seconds: 14658.321377202985
  attempt_checkpoint_seconds: 1977.6238518590108
  lsf_gpu_seconds: 14713
  peak_reserved_bytes: 55861837824
  peak_allocated_bytes: 54496561152
artifacts:
  drive_outputs:
  - outputs/event_vlm/sft/m2-mixed-3696/20261207T053359Z-3696/training
  sha256:
    training/run.json: 920dc7d8004c05605b601df614429c74ce116af7889a9208ccf69ae9181ba16b
    training/summary.json: 92b113f7c6cc83d7ad52ab6029c1b4964b2c004aa4328aa473aab45e49f7a8ea
    training/updates.jsonl: 5c5eac1da7fb722d54f54c177cc58a026e92d681265003b377f3d5efbeb417de
  merged_bf16_model_files_sha256:
    epoch-01: 4aa7d1ace631b8c09560e5f4c3ee0efc4ceedb5710967c7de1ec71c7b47ee913
    epoch-02: 68c8cba2640b0b9563977b51d00c6351cca55a336f14b746f88d292492ab149b
    epoch-03: e6c6b957b118e1bbc28baccb12fc4be150b3b896ac2b4917a38cd5f6026da2a7
parents:
- run-i3585-m2-a1-lora-train
- run-i3144-event-vlm-sft-v1
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: c75b9ec691dea587cd8aac2ab95538a0e3c35844
  branch: refs/heads/feat/issue-3696-m2-mixed-sft
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: TENNIS_MEIJI_IA_ROOT=/hpc_share/$USER/eval-3585 bsub -q gpu -n 1 -gpu "num=1:mode=exclusive_process" bash /hpc_share/$USER/eval-3585/preparation/mixed-3696/lsf-train-mixed-3696.sh
---

## 要約

meiji-ia の A100 80 GB を排他確保し、既存の A1 接触分類データ（`event-vlm-sft-v1` train 3,349 件）に、分析 DB から決定論的に生成した 2〜4 カメラ同期マルチビュー QA（`db_qa.v2` `train_balanced` 1,698 件、元 train 1,574 件・12 質問タイプ・`test` 分割は生成段階で完全除外）を混合した計 5,047 件/epoch × 3 epoch（計 948 更新）で M2（`Qwen/Qwen3.5-4B`）を LoRA 学習した（LSF 4170）。

## 保存済み混合キャッシュの実トークン数

親 #2750 が `tool_call/manifest.json`（SHA-256 `ec7bc09fc75d7ee96f03f268b5e561e8e111ca40895f5093214e23c25c72a20b`）の全 5,047 件を集計した。内訳は `web_a1` 2,446 件、`meiji_a1_multicam` 903 件、`db_qa` 1,698 件。レイアウトは `separate` 3,333 件（1cam 2,446 件、2cam 887 件）、`horizontal_3` 886 件（3cam）、`grid_2x2` 828 件（4cam）。`tokens.total` が 8,192 を超える例は 0 件だった。

| 保存フィールド | 最小 | 最大 | 1 epoch 合計 |
| --- | ---: | ---: | ---: |
| `tokens.total` | 610 | 5,602 | 14,943,003 |
| `tokens.video` | 504 | 5,376 | 12,590,894 |
| `tokens.text` | 85 | 596 | 2,162,410 |
| `tokens.output` | 2 | 53 | 189,699 |

## 学習条件と観測結果

- **モデル・LoRA 構成**: 基準 [#3585](000041-run-i3585-m2-a1-lora-train.md) と同一の視覚エンコーダ凍結・言語部 248 線形射影 LoRA（`r=16`, `alpha=32`, `dropout=0.05`, 32,464,896 学習パラメータ、BF16、FlashAttention 2 deterministic、`lr=1e-4`、`warmup_ratio=0.03`、`effective_batch_size=16`、seed 0）。マルチビュー長系列を含むため勾配チェックポイントは `alternate` を使用し、ピーク予約 VRAM は 55.86 GiB（55,861,837,824 B）に収まった。
- **処理量と損失推移**: 3 epoch 合計 15,141 例、入力 44,829,009 token（視覚 37,772,682 token、監督 569,097 token）を完走（更新時間 12,517.12 秒、スループット 3,581.42 token/s、LSF 実行 14,713 秒）。epoch 平均 loss は `0.044263`（epoch-01, 316 steps）→ `0.026366`（epoch-02, 316 steps）→ `0.014495`（epoch-03, 316 steps、最終 20 step 平均 `0.012435`、最終 step `0.013621`）と安定して低下した。
- **重み統合と成果物**: epoch-01/02/03 の LoRA adapter を固定 M2 ベース重みに BF16 統合し、`merged_checkpoint.json` 付きで SHA-256 を確定、学習成果物を Drive へ同期した。TensorBoard ログは出力せず、`updates.jsonl` に全 948 更新の loss と token 数を記録した。

## 比較と限界

- 基準 [#3585](000041-run-i3585-m2-a1-lora-train.md)（630 更新・入力 29.49M token）と比べ、DB QA 1,698 件の追加により総更新数は 1.50 倍（948 更新）、総入力 token は 1.52 倍となった。単一 seed（seed 0）での実行であり、混合比や更新数単独の分離は未実施。
- 下流の各種評価は [greedy A1 val 848](000045-run-i3696-m2-mixed-nonthinking-tool-val848.md)、[pass@16 評価](000046-run-i3696-m2-mixed-vs-baseline-pass16-val848.md)、[DB QA val 419 評価](000047-run-i3696-m2-mixed-vs-baseline-dbqa-val419.md)、および統合比較 [group-i3696-m2-mixed-sft-vs-baseline](000048-group-i3696-m2-mixed-sft-vs-baseline.md) に記録した。本ノード単体では summary.md の判断は更新せず、比較群ノードでまとめて反映する。
