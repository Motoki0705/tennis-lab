---
id: run-i4018-m2-thinking-grpo-runa-ep01
type: run
task: event_vlm
sequence: 49
recorded_at: '2026-12-11'
title: M2 混合SFT ep01 起点・思考ありGRPO Epoch 1（Run A）と val 評価
issue: 4018
provider: gemini
date: '2026-12-10'
status: done
config:
  model: Qwen/Qwen3.5-4B
  init_checkpoint: mixed-3696/merged/epoch-01
  init_description: 混合SFT (#3696) epoch-01 BF16 統合重み（pass@16 多様性最大 uniq=2.36）
  algorithm: chunked_sync_vllm_grpo
  dataset: m2-mixed-3696-prepared
  train_rows: 5047
  train_breakdown:
    web_a1: 2446
    meiji_a1_multicam: 903
    db_qa: 1698
  eval_splits:
  - event-vlm-sft-v1:val (848 rows, resolved support 816)
  - db_qa:val (419 rows, 12 types, 3 tiers)
  test_split_used: false
  generation:
    enable_thinking: true
    max_prompt_tokens: 6800
    max_new_tokens: 1024
    max_length: 8192
    temperature: 0.7
    top_p: 0.8
    top_k: 20
    repetition_penalty: 1.0
    presence_penalty: 0.0
  grpo:
    group_size: 8
    prompts_per_round: 256
    prompts_per_step: 16
    ppo_epochs: 2
    rounds_completed: 20
    optimizer_steps: 632
    schedule_total_steps: 1264
    lr: 2.0e-05
    lr_schedule: cosine
    warmup_ratio: 0.05
    kl_beta: 0.02
    kl_estimator: schulman_k3
    clip_low: 0.2
    clip_high: 0.28
    token_normalization: dr_grpo
    lora_r: 16
    lora_alpha: 32
    lora_dropout: 0.0
    checkpointing: full
    ref_mini_batch_size: 8
    log_mini_batch_size: 4
    seed: 0
  lsf_jobs:
    pilot:
    - 4245
    - 4246
    train:
    - 4247
    - 4248
    eval:
    - 4252
    - 4262
    - 4287
  runtime:
    host: meiji-ia
    gpu: A100-80GB-exclusive
    dtype: bfloat16
    vllm: 0.34.0
    transformers: 5.22.0
    torch: 2.14.0
metrics:
  pilot_4246_rounds: 2
  pilot_4246_updates: 12
  pilot_4246_peak_vram_gib: 16.65
  pilot_4246_reward_mean: 0.184
  pilot_4246_think_closed_rate: 0.272
  train_round01_reward: 0.194
  train_round01_exact: 0.148
  train_round14_reward_peak: 0.713
  train_round14_exact_peak: 0.585
  train_round20_reward: 0.695
  train_round20_exact: 0.583
  train_round20_a1_exact: 0.669
  train_round20_dbqa_exact: 0.424
  train_round20_think_closed_rate: 0.99
  train_round20_avg_tokens: 437
  train_round20_kl_mean: 3.73
  train_peak_vram_gib_max: 24.8
  a1_val848_thinking_greedy_kind_acc: 0.7267
  a1_val848_thinking_greedy_sub_acc: 0.5453
  a1_val848_thinking_greedy_web_kind_acc: 0.7533
  a1_val848_thinking_greedy_web_sub_acc: 0.551
  a1_val848_thinking_greedy_og_sub_acc: 0.5045
  a1_val848_thinking_greedy_up_sub_acc: 0.5567
  a1_val848_thinking_greedy_think_closed: 0.934
  a1_val848_thinking_greedy_parse_error: 0.068
  a1_val848_thinking_t07_pass1_kind_acc: 0.7511
  a1_val848_thinking_t07_maj8_kind_acc: 0.7733
  a1_val848_thinking_t07_pass8_kind_acc: 0.8799
  a1_val848_thinking_t07_pass1_sub_acc: 0.5651
  a1_val848_thinking_t07_maj8_sub_acc: 0.5944
  a1_val848_thinking_t07_pass8_sub_acc: 0.7292
  a1_val848_thinking_t07_avg_unique: 1.69
  a1_val848_thinking_t07_think_closed: 0.987
  a1_val848_thinking_t07_parse_error: 0.017
  a1_val848_thinking_t07_n16_pass1_kind_acc: 0.752298
  a1_val848_thinking_t07_n16_maj16_kind_acc: 0.779412
  a1_val848_thinking_t07_n16_pass16_kind_acc: 0.904412
  a1_val848_thinking_t07_n16_pass1_sub_acc: 0.566866
  a1_val848_thinking_t07_n16_maj16_sub_acc: 0.599265
  a1_val848_thinking_t07_n16_pass16_sub_acc: 0.765931
  a1_val848_thinking_t07_n16_web_sub_pass16: 0.758224
  a1_val848_thinking_t07_n16_og_sub_pass16: 0.738739
  a1_val848_thinking_t07_n16_up_sub_pass16: 0.845361
  a1_val848_thinking_t07_n16_avg_unique: 1.9575
  a1_val848_thinking_t07_n16_think_closed: 0.988429
  a1_val848_thinking_t07_n16_parse_error: 0.015183
  a1_val848_nonthinking_greedy_kind_acc: 0.7574
  a1_val848_nonthinking_greedy_kind_f1: 0.504
  a1_val848_nonthinking_greedy_sub_acc: 0.5723
  a1_val848_nonthinking_greedy_sub_f1: 0.2657
  a1_val848_nonthinking_greedy_parse_error: 0.0
  dbqa_val419_thinking_greedy_acc: 0.4773
  dbqa_val419_thinking_greedy_tier1_acc: 0.3465
  dbqa_val419_thinking_greedy_tier2_acc: 0.5526
  dbqa_val419_thinking_greedy_tier3_acc: 0.3462
  dbqa_val419_thinking_greedy_mae: 0.384
  dbqa_val419_thinking_greedy_parse_errors: 30
artifacts:
  drive_outputs:
  - outputs/event_vlm/rl/m2-thinking-grpo-4018/runA_sft_ep01/checkpoints
  - outputs/event_vlm/eval/m2-thinking-grpo-4018/eval-ep01
  - outputs/event_vlm/eval/m2-thinking-grpo-4018/eval-ep01-v2
  sha256:
    a1_val_thinking_greedy/runA_ep01/summary.json: 524fe0be9b5ed343eb022852d3a5d79273c93cb19828d12c212baa7ade30f6fd
    a1_val_thinking_pass8/runA_ep01/summary.json: d56aeee5e75c7d481bbd32d25c886b17210b0b239f0f0ea3ff44c8767c11372b
    a1_val_thinking_pass16/runA_ep01/summary.json: 5e218343da7beef42d37c3bcda945279609e1142960f19754f55e2545a56c679
    a1_val_thinking_pass16/runA_ep01/samples.jsonl: 5a872dc4dcd659df19bf9de8bb2ec5eb4ccd54cd48a6e62a97bdc6ef21b2166c
    db_qa_val_thinking/runA_ep01/summary.json: a8b39563595113a395f0128d8ac371e8e630f18da8dd3e0c3239c0a9c7943aed
    db_qa_val_thinking/runA_ep01/predictions.jsonl: 22425b88512407a890ed8de2fe6159ea328e9d0e94cb48475d345d2094c369f3
  remote_root: /hpc_share/$USER/eval-3585/runs/m2-thinking-grpo-4018/runA_sft_ep01
parents:
- run-i3696-m2-mixed-lora-train
- run-i3696-m2-mixed-vs-baseline-pass16-val848
relations: []
papers: []
tags:
- grpo
- rl
- thinking
- event_vlm
- m2
summary_impact: none
repro:
  commit: d6f499be73a11b7e839e976877b223fabe5e7caf
  eval_commit: 8c20ee3afc8ef3b152ea1cf3dc41a1bc8abd3175
  branch: refs/heads/feat/issue-4018-m2-thinking-grpo
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: "See src/tasks/event_vlm/rl/README.md (chunked vLLM round loop: plan-round -> rollout-vllm --allow-repacked-v2-bundle -> train-round --base-checkpoint .../mixed-3696/merged/epoch-01 --checkpointing full -> merge-adapter)"
---

## 要約

混合 SFT（#3696）の `epoch-01` BF16 統合重み（`val` 848 `pass@16` で多様性 `uniq=2.36`・上限精度 `kind 95.34% / sub 86.15%` が最大）を初期値とし、混合 train 5,047 件（`web_a1` 2,446 + `meiji_a1_multicam` 903 + `db_qa` 1,698）上で思考あり GRPO（`enable_thinking=True`）を 1 epoch（20 ラウンド・632 optimizer steps）学習した（`meiji-ia` A100 80GB 排他、LSF 4247 + 4248、OOM 0 回、ピーク割当 VRAM 19.4〜24.8 GiB）。本学習に先立ち 2 ラウンドの統制パイロット（LSF 4245 → 4246、48 混合プロンプト × 2 ラウンド = 12 更新、ピーク VRAM `16.65 GiB`、平均報酬 `0.184`、`think_closed 27.2%`）を実施し、`max_new_tokens=1024`・`lr=2e-5`・`checkpointing=full`・`ppo_epochs=2` を確定した（合意記録: `#4018` コメント `7594884004`）。

## 学習推移（ロールアウト時 `T=0.7`、PPO Epoch 1 平均）

| Round | Reward | Exact | A1 Exact | DB QA Exact | Think / Reason / Fmt | Truncated | Avg Tokens | Zero-Var |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0.194 | 14.8% | 19.5% | 4.9% | 29% / 29% / 29% | 70.9% | 897 | 34% |
| R06 | 0.643 | 50.5% | 55.2% | 41.5% | 94% / 94% / 94% | 6.0% | 393 | 35% |
| R10 | 0.662 | 51.7% | 59.1% | 37.5% | 98% / 98% / 98% | 1.0% | 328 | 50% |
| R14 | 0.713 | 58.5% | 64.9% | 46.9% | 100% / 100% / 100% | 0.0% | 368 | 57% |
| R16 | 0.710 | 57.4% | 60.2% | 53.1% | 99% / 99% / 99% | 1.0% | 392 | 57% |
| R20 | 0.695 | 58.3% | 66.9% | 42.4% | 99% / 99% / 99% | 1.0% | 437 | 48% |

R01→R10 で打ち切りを伴う冗長思考を `897 → 328` token へ圧縮した後、R11→R20 では `328 → 437` token へ自然再伸長しながら A1 正答率が `59.1% → 66.9%` へ上昇した。空思考ショートカットへの崩壊はなく、R20 まで `has_reasoning_rate = 99%`・`avg_unique_per_group = 8.00` を維持した。TensorBoard ログは使用せず、ラウンドごとの JSONL メトリクスを保存した。

## 評価結果（`val` のみ・`test` 未使用、LSF 4252 / 4262）

- **A1 `val` 848（Thinking Greedy, `T=0.0, presence_penalty=0.0, max_new_tokens=1024`）**:
  - 全体 kind **72.67%** / sub **54.53%**（`web` `75.33% / 55.10%`, `oracle_gt` sub `50.45%`, `upstream_pred` sub `55.67%`、think closed `93.4%`, parse error `6.8%`）。
  - RL 前 `mixed ep01` Thinking Greedy（kind `25.00%` / sub `19.49%`, parse error `64.0%`）から **+47.67 pt kind / +35.04 pt sub** 改善。
- **A1 `val` 848（Thinking `T=0.7, n=16` Pass@16、LSF 4287、`presence_penalty=0.0, max_new_tokens=1024`）**:
  - `pass@1`: kind **75.23%** / sub **56.69%** / exact **54.55%**（think closed `98.84%`, parse error `1.52%`, `uniq=1.96`）
  - `maj@16`: kind **77.94%** / sub **59.93%** / exact **57.67%**
  - `pass@16`: kind **90.44%** / sub **76.59%** / exact **73.70%**（由来別 sub `pass@16`: `web` `75.82%`, `oracle_gt` `73.87%`, `upstream_pred` `84.54%`）
- **A1 `val` 848（Thinking `T=0.7, n=8`, LSF 4262）**:
  - `pass@1`: kind **75.11%** / sub **56.51%**（think closed `98.7%`, parse error `1.7%`, `uniq=1.69`）
  - `maj@8`: kind **77.33%** / sub **59.44%**
  - `pass@8`: kind **87.99%** / sub **72.92%**（`oracle_gt` `75.68%`, `upstream_pred` `79.38%`）
- **A1 `val` 848（参考：非思考 Greedy `M2-tool_call`）**:
  - 全体 kind **75.74%**（F1 `50.40%`）/ sub **57.23%**（F1 `26.57%`）、parse error `0.0%`。思考 GRPO のみの学習で非思考性能も初期値 `mixed ep01`（`74.14% / 57.11%`, sub F1 `23.68%`）から劣化せず微増した。
- **DB QA `val` 419（Thinking Greedy, `T=0.0, max_new_tokens=1024`）**:
  - 全体 **47.73%**（Tier 1 `34.65%`, Tier 2 `55.26%`, Tier 3 `34.62%`, MAE `0.384`, parse error `30/419`）。保存済み `predictions.jsonl` 全 419 件について重複 `<think>` / 複数 `</think>` は `0` 件であり、厳格思考形式規則でも結果は完全不変。RL 前 `mixed ep01` Thinking Greedy（`5.97%`, PE `376/419`）から **+41.76 pt** 改善し、非思考の従来 SFT `epoch-03`（`32.22%`）も **+15.51 pt** 上回った。

## 考察

- 予測分布は `bounce` 38.1% / `groundstroke_forehand` 36.8% / `serve_overhead` 9.4% / `groundstroke_backhand` 4.8% / `volley_forehand` 2.8% / `smash` 0.8% / `serve_underhand` 0.2% と全主要クラスを維持した。
- 非思考 SFT の思考モードが 5,573 token の長考で誤答していた定性事例 A（`video_000/clip_002/oracle_gt/e015`, GT=`shot/serve_overhead`）を、Run A は思考モードで簡潔な視覚根拠付きで正答した。
- ただし 1 epoch 時点では、非思考 3 epoch の `mixed SFT epoch-03`（A1 `83.58% / 67.03%`, DB QA `62.53%`）には未達であり、R01–R06 を形式・打ち切り解消に消費した点と空思考 SFT アンカーに対する高 KL（`kl_mean ≈ 3.7–4.3`）がボトルネックになっている。対照比較の詳細は [思考あり GRPO 対照実験グループ](000051-group-i4018-m2-thinking-grpo-controlled.md) を参照。
