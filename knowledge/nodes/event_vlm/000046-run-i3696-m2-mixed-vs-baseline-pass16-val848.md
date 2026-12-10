---
id: run-i3696-m2-mixed-vs-baseline-pass16-val848
type: run
task: event_vlm
sequence: 46
recorded_at: '2026-12-08'
title: M2 Mixed SFT vs Baseline Pass@16 評価（val全848件・6 checkpoint）
issue: 3696
provider: gemini
date: '2026-12-08'
status: done
config:
  model: Qwen/Qwen3.5-4B
  base_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  split: val
  dataset: event-vlm-sft-v1
  dataset_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  engine: vllm
  question: A1
  tool: submit_contact
  checkpoints_evaluated:
  - baseline/epoch-01
  - baseline/epoch-02
  - baseline/epoch-03
  - mixed/epoch-01
  - mixed/epoch-02
  - mixed/epoch-03
  sampling:
    n_samples: 16
    temperature: 0.7
    top_p: 0.8
    top_k: 20
    seed: 0
    max_length: 8192
    max_new_tokens: 128
  batch_size: 16
  max_num_batched_tokens: 32768
  lsf_job_id: 4231
  cpu_slots: 1
metrics:
  rows: 848
  strict_rescore:
    checkpoints: 6
    samples_per_checkpoint: 13568
    samples_total: 81408
    parse_err: 0
    invalid_labels: 0
  resolved_reference_rows: 816
  lsf_gpu_seconds: 19204
  baseline_epoch_01_exact_pass1: 0.426445
  baseline_epoch_01_exact_pass16: 0.704009
  baseline_epoch_01_subtype_pass1: 0.443091
  baseline_epoch_01_subtype_pass16: 0.730392
  baseline_epoch_01_avg_unique: 2.1427
  baseline_epoch_02_exact_pass1: 0.598098
  baseline_epoch_02_exact_pass16: 0.830189
  baseline_epoch_02_subtype_pass1: 0.615885
  baseline_epoch_02_subtype_pass16: 0.85049
  baseline_epoch_02_avg_unique: 1.855
  baseline_epoch_03_exact_pass1: 0.639372
  baseline_epoch_03_exact_pass16: 0.787736
  baseline_epoch_03_subtype_pass1: 0.645374
  baseline_epoch_03_subtype_pass16: 0.795343
  baseline_epoch_03_subtype_majority: 0.66299
  baseline_epoch_03_avg_unique: 1.5425
  mixed_epoch_01_exact_pass1: 0.49462
  mixed_epoch_01_exact_pass16: 0.829009
  mixed_epoch_01_subtype_pass1: 0.514017
  mixed_epoch_01_subtype_pass16: 0.86152
  mixed_epoch_01_kind_pass16: 0.953431
  mixed_epoch_01_avg_unique: 2.3561
  mixed_epoch_02_exact_pass1: 0.580705
  mixed_epoch_02_exact_pass16: 0.760613
  mixed_epoch_02_subtype_pass1: 0.595205
  mixed_epoch_02_subtype_pass16: 0.764706
  mixed_epoch_02_avg_unique: 1.6085
  mixed_epoch_03_exact_pass1: 0.66222
  mixed_epoch_03_exact_pass16: 0.786557
  mixed_epoch_03_subtype_pass1: 0.67019
  mixed_epoch_03_subtype_pass16: 0.789216
  mixed_epoch_03_subtype_majority: 0.669118
  mixed_epoch_03_avg_unique: 1.4233
artifacts:
  drive_outputs:
  - outputs/event_vlm/eval/m2-mixed-3696/20261207T122656Z-3696-pass16
  sha256:
    baseline/epoch-01/summary.json: 9a11799b9a9251dadc6e05eada90b4c8a103550c29eec569580801506be2edbd
    baseline/epoch-02/summary.json: f82e303f00b3ea5f81731b6bde4d143505da17d2123c581b225a5ec8cc1a9f18
    baseline/epoch-03/summary.json: 88d812b0122fdca06c6c4eef25bef2b9ec5cb82f4b091d0d41a8ab5dfeb04a20
    mixed/epoch-01/summary.json: 09a096ab6a3e3040dda710d2e049c790b7fc830f33d8b0dec5fc6f875732c5a5
    mixed/epoch-02/summary.json: ee6ef6b6ee1d864afdd272fbc6dc2f4594121ad6e3b70e660540c6f12a6cf7d3
    mixed/epoch-03/summary.json: e013bb52c97242b61b62c690770572ae7cf0e33a908f38b3345587c354c2fa2a
parents:
- run-i3585-m2-a1-lora-train
- run-i3696-m2-mixed-lora-train
relations:
- to: run-i3585-m2-a1-nonthinking-tool-val848
  rel: compares
  note: 同一 val 848 件における RL 前提の多様性・到達上限（pass@k）を評価
- to: run-i3696-m2-mixed-nonthinking-tool-val848
  rel: compares
  note: greedy 評価と pass@16 の対応関係（過学習によるエントロピー収縮）を検証
papers: []
tags: []
summary_impact: none
repro:
  commit: cacbb20e13798cc16068a2d60a4cb5e2024a1c7f
  branch: refs/heads/feat/issue-3696-m2-mixed-sft
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: TENNIS_MEIJI_IA_ROOT=/hpc_share/$USER/eval-3585 bsub -q gpu -n 1 -gpu "num=1:mode=exclusive_process" bash /hpc_share/$USER/eval-3585/preparation/mixed-3696/lsf-pass16-3696.sh
---

## 要約

後段の RLVR/GRPO 初期方策の選定と「単一回答精度（pass@1）vs 探索上限（pass@16）」のトレードオフを測るため、Baseline（[#3585](000041-run-i3585-m2-a1-lora-train.md)）と Mixed SFT（[#3696](000044-run-i3696-m2-mixed-lora-train.md)）の全 6 checkpoint（各 `epoch-01`〜`epoch-03`）に対し、同一 `event-vlm-sft-v1` val 848 件で `n=16` サンプリング（`T=0.7, top_p=0.8, top_k=20, seed=0`）を実行し、Chen et al. の不偏推定量による `pass@k` と多数決精度を計測した（LSF 4231、全 6 checkpoint 完走・19,204 GPU 秒、全条件で `parse_error_rate=0.0`）。

## 全体結果（val 848 件、解決済み分母 816 件）

| 系統 | Epoch | Exact pass@1 | Exact pass@4 | Exact pass@16 | Exact Maj | Subtype pass@1 | Subtype pass@16 | Subtype Maj | Kind pass@1 | Kind pass@16 | 平均ユニーク出力数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (#3585) | `epoch-01` | 42.64% | 61.72% | 70.40% | 44.69% | 44.31% | 73.04% | 46.45% | 67.73% | 81.62% | 2.143 |
| Baseline (#3585) | `epoch-02` | 59.81% | 76.50% | **83.02%** | 61.56% | 61.59% | 85.05% | 63.60% | 79.92% | 91.42% | 1.855 |
| Baseline (#3585) | `epoch-03` | 63.94% | 75.17% | 78.77% | 65.68% | 64.54% | 79.53% | 66.30% | 81.56% | 88.97% | 1.543 |
| Mixed (#3696) | `epoch-01` | 49.46% | 73.62% | 82.90% | 54.60% | 51.40% | **86.15%** | 56.74% | 69.42% | **95.34%** | **2.356** |
| Mixed (#3696) | `epoch-02` | 58.07% | 70.89% | 76.06% | 58.49% | 59.52% | 76.47% | 60.42% | 77.93% | 88.73% | 1.609 |
| Mixed (#3696) | `epoch-03` | **66.22%** | 75.55% | 78.66% | **66.51%** | **67.02%** | 78.92% | **66.91%** | **83.42%** | 88.97% | 1.423 |

## 観測と解釈

親 #2750 は全 6 checkpoint の保存済みサンプルを `parse_contact_tool` と `ContactLabel.model_validate` で照合した。1 checkpoint あたり 13,568 サンプル、合計 81,408 サンプルで、各 checkpoint の `parse_err=0`、`invalid_labels=0` を確認した。全サンプルが厳格検査を通るため、検査の追加による正答数の変化はない。

1. **単一試行精度（pass@1）と多数決は `mixed epoch-03` が最良**: `mixed epoch-03` は `baseline epoch-03` に対し、Exact pass@1 で **+2.28 pt**（63.94% → 66.22%）、Subtype pass@1 で **+2.48 pt**（64.54% → 67.02%）、Kind pass@1 で **+1.86 pt**（81.56% → 83.42%）と明確に上回った。`web_annotation` (608 件) でも Subtype pass@1 が 65.42% → 68.65%（+3.23 pt）と大きく改善した。
2. **探索上限（pass@16）は早期 epoch でピークを打ち、後半で収縮する**: Mixed は `epoch-01`（316 更新）時点で **Subtype pass@16 86.15%・Kind pass@16 95.34%**（全 6 checkpoint 中最高、平均ユニーク出力 2.356）に達し、Baseline も `epoch-02`（420 更新）で **Exact pass@16 83.02%・Subtype pass@16 85.05%**（平均ユニーク出力 1.855）でピークとなった。両系統とも `epoch-03` では平均ユニーク出力数が 1.42〜1.54 に低下し、Subtype pass@16 は約 79% へ後退した。
3. **仮説（RL 初期方策への示唆）**: 3 epoch の SFT で出力分布がシャープになり単発精度（pass@1 / greedy）は最大化する一方、探索の多様性（pass@16）は 300〜420 更新付近で最も高い。したがって、単体推論には `mixed epoch-03`、後段 GRPO/RLVR の初期 checkpoint には `mixed epoch-01`（あるいは `baseline epoch-02`）を比較対象に含める価値が高い。

本ノード単体では `summary_impact: none` とし、総合判断は [group-i3696-m2-mixed-sft-vs-baseline](000048-group-i3696-m2-mixed-sft-vs-baseline.md) にまとめる。

副次評価の DB QA は、#3668 / PR #3695 で確定した `db_qa.v2` の `val.jsonl` 419 問を #3696 の受入対象とする。 [受入対象の合意記録](https://github.com/Motoki0705/tennis-lab/issues/3696#issuecomment-7592447332)
