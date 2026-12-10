---
id: run-i4018-m2-thinking-grpo-runb-ep01
type: run
task: event_vlm
sequence: 50
recorded_at: '2026-12-11'
title: M2 未学習起点・Zero-SFT 思考ありGRPO Epoch 1（Run B）と val 評価
issue: 4018
provider: gemini
date: '2026-12-10'
status: done
config:
  model: Qwen/Qwen3.5-4B
  init_checkpoint: Qwen/Qwen3.5-4B (untrained base)
  init_description: 未学習 M2（Zero-SFT 対照条件）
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
    - 4249
    - 4250
    eval:
    - 4252
    - 4262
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
  pilot_4246_reward_mean: 0.004
  pilot_4246_think_closed_rate: 0.107
  train_round01_reward: 0.001
  train_round01_exact: 0.0
  train_round08_reward: 0.168
  train_round08_think_closed_rate: 0.95
  train_round13_format_valid_rate: 0.97
  train_round13_label_valid_rate: 0.9
  train_round20_reward: 0.488
  train_round20_exact: 0.303
  train_round20_a1_exact: 0.265
  train_round20_dbqa_exact: 0.35
  train_round20_think_closed_rate: 0.96
  train_round20_format_valid_rate: 0.95
  train_round20_label_valid_rate: 0.91
  train_round20_avg_tokens: 488
  train_peak_vram_gib_max: 24.8
  a1_val848_thinking_greedy_kind_acc: 0.5233
  a1_val848_thinking_greedy_sub_acc: 0.2525
  a1_val848_thinking_greedy_web_kind_acc: 0.5214
  a1_val848_thinking_greedy_web_sub_acc: 0.2319
  a1_val848_thinking_greedy_og_sub_acc: 0.2973
  a1_val848_thinking_greedy_up_sub_acc: 0.3299
  a1_val848_thinking_greedy_think_closed: 0.987
  a1_val848_thinking_greedy_parse_error: 0.013
  a1_val848_thinking_t07_pass1_kind_acc: 0.525
  a1_val848_thinking_t07_maj8_kind_acc: 0.5294
  a1_val848_thinking_t07_pass8_kind_acc: 0.5294
  a1_val848_thinking_t07_pass1_sub_acc: 0.2425
  a1_val848_thinking_t07_maj8_sub_acc: 0.25
  a1_val848_thinking_t07_pass8_sub_acc: 0.2757
  a1_val848_thinking_t07_avg_unique: 1.34
  a1_val848_thinking_t07_think_closed: 0.995
  a1_val848_thinking_t07_parse_error: 0.009
  a1_val848_nonthinking_greedy_kind_acc: 0.5294
  a1_val848_nonthinking_greedy_kind_f1: 0.2308
  a1_val848_nonthinking_greedy_sub_acc: 0.2574
  a1_val848_nonthinking_greedy_sub_f1: 0.1051
  a1_val848_nonthinking_greedy_parse_error: 0.0
  dbqa_val419_thinking_greedy_acc: 0.3079
  dbqa_val419_thinking_greedy_tier1_acc: 0.0236
  dbqa_val419_thinking_greedy_tier2_acc: 0.4511
  dbqa_val419_thinking_greedy_tier3_acc: 0.2308
  dbqa_val419_thinking_greedy_mae: 0.594
  dbqa_val419_thinking_greedy_parse_errors: 80
artifacts:
  drive_outputs:
  - outputs/event_vlm/rl/m2-thinking-grpo-4018/runB_untrained/checkpoints
  - outputs/event_vlm/eval/m2-thinking-grpo-4018/eval-ep01-v2
  sha256:
    a1_val_thinking_greedy/runB_ep01/summary.json: d8a6f1eead16268a4ce8b43412983435b3340595b21749a50a004deb4efdd917
    a1_val_thinking_pass8/runB_ep01/summary.json: 892e05f7dbc7153f5c6ebc4dd89fcbe123f16f0c6dac75c9bd1fcd1c6614eee6
    db_qa_val_thinking/runB_ep01/summary.json: 8da28b8c95f92e6b9202614a250ba2edb8388d39591a1fbed21e13c263c742fb
    db_qa_val_thinking/runB_ep01/predictions.jsonl: be62f653f107592157716a3e6f68e8e91de0efd36d3463ed3d456f937cfca94f
  remote_root: /hpc_share/$USER/eval-3585/runs/m2-thinking-grpo-4018/runB_untrained
parents:
- run-i3585-m2-a0-thinking-tool-val848
relations: []
papers: []
tags:
- grpo
- rl
- thinking
- zero-sft
- event_vlm
- m2
summary_impact: none
repro:
  commit: d6f499be73a11b7e839e976877b223fabe5e7caf
  eval_commit: 8c20ee3afc8ef3b152ea1cf3dc41a1bc8abd3175
  branch: refs/heads/feat/issue-4018-m2-thinking-grpo
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: "See src/tasks/event_vlm/rl/README.md (chunked vLLM round loop: plan-round -> rollout-vllm --allow-repacked-v2-bundle -> train-round --checkpointing full -> merge-adapter)"
---

## 要約

未学習の M2（`Qwen/Qwen3.5-4B`）を初期値とし、[Run A](000049-run-i4018-m2-thinking-grpo-runa-ep01.md) と完全同一の混合 train 5,047 件・報酬関数・ハイパーパラメータ・seed `0` で Zero-SFT 思考あり GRPO を 1 epoch（20 ラウンド・632 optimizer steps）学習した（`meiji-ia` A100 80GB 排他、LSF 4249 + 4250、OOM 0 回、ピーク割当 VRAM 21.0〜24.8 GiB）。本学習に先立ち 2 ラウンドの統制パイロット（LSF 4245 → 4246、48 混合プロンプト × 2 ラウンド = 12 更新、ピーク VRAM `16.65 GiB`、平均報酬 `0.004`、`think_closed 10.7%`）で両 arm の安定性と `lr=2e-5`・`max_new_tokens=1024` 構成を確認した（合意記録: `#4018` コメント `7594884004`）。

## 学習推移（3 段階相転移、ロールアウト時 `T=0.7`）

| Round | Reward | Exact | A1 Exact | DB QA Exact | Think / Reason | Format Valid | Label Valid | Truncated | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0.001 | 0.0% | 0.0% | 0.0% | 5% / 5% | 0% | 0% | 95% | 1011 |
| R08 | 0.168 | 11.2% | 0.0% | 27.6% | 95% / 95% | 43% | 28% | 5% | 425 |
| R10 | 0.180 | 9.2% | 0.6% | 23.9% | 97% / 97% | 88% | 31% | 3% | 432 |
| R13 | 0.414 | 19.8% | 12.7% | 32.7% | 98% / 98% | 97% | 90% | 2% | 453 |
| R17 | 0.472 | 25.5% | 21.1% | 37.5% | 98% / 98% | 98% | 94% | 1% | 466 |
| R20 | 0.488 | 30.3% | 26.5% | 35.0% | 96% / 96% | 95% | 91% | 3% | 488 |

SFT なしから 3 段階の相転移が発生した（Stage 1 R01–R08: `</think>` 閉鎖と DB QA 習得 → Stage 2 R09–R13: `<tool_call>` XML と `ContactLabel` スキーマの創発的獲得 → Stage 3 R12–R20: A1 接触分類の立ち上がり）。TensorBoard ログは使用せず、ラウンドごとの JSONL メトリクスを保存した。

## 評価結果（`val` のみ・`test` 未使用、LSF 4262）

- **A1 `val` 848（Thinking Greedy, `T=0.0, presence_penalty=0.0, max_new_tokens=1024`）**:
  - 全体 kind **52.33%** / sub **25.25%**（`web` `52.14% / 23.19%`, `oracle_gt` sub `29.73%`, `upstream_pred` sub `32.99%`、think closed `98.7%`, parse error `1.3%`）。
  - 4B モデル・Zero-SFT でありながら未学習 35B モデル M5 A0 思考（`46.94% / 23.90%`）を上回った。
- **A1 `val` 848（Thinking `T=0.7, n=8`）**:
  - `pass@1 / maj@8 / pass@8`: kind `52.50% / 52.94% / 52.94%`、sub `24.25% / 25.00% / 27.57%`（`uniq=1.34`, think closed `99.5%`, parse error `0.9%`）。
- **A1 `val` 848（参考：非思考 Greedy `M2-tool_call`）**:
  - 全体 kind `52.94%`（F1 `23.08%`）/ sub `25.74%`（F1 `10.51%`）、parse error `0.0%`。
- **DB QA `val` 419（Thinking Greedy, `T=0.0, max_new_tokens=1024`）**:
  - 全体 **30.79%**（Tier 1 `2.36%`, Tier 2 `45.11%`, Tier 3 `23.08%`, MAE `0.594`, parse error `80/419`）。保存済み `predictions.jsonl` 419 件を厳格 `<think>` 規則で再検査した結果、`dup_open=0`・`multi_close=1`（該当 1 件 `net_split_time_comparison:7568c8799ffc59e2` は元から誤答／パースエラー）であり全体精度・MAE・parse error 件数は完全不変。特に `landing_line_call 81.8%`, `serve_result 66.7%`, `shot_course 55.3%` まで自力到達した一方、`contact_classification` は `0.0%` にとどまった。

## 考察（多数クラス崩壊）

- `val` 848 の予測分布を精査すると、Run B は **`groundstroke_forehand` 86.2%（731/848）・`serve_overhead` 12.0%（102/848）・`volley_forehand` 0.5%（4/848）・`bounce` 0.0%（0/848）** と最頻ショットクラスへ強く崩壊していた。
- ゼロから XML 形式と `ContactLabel` スキーマを習得する過程（R01–R13）で、最初に正報酬を得やすい `shot/groundstroke_forehand` の局所解へ収束してしまい、`bounce` や希少サブタイプへの探索多様性が失われた（`uniq=1.34`、`pass@8` でも sub `27.57%` までしか伸びない）。これが Run A との決定的な差（A1 sub `-29.28 pt`、DB QA `-16.94 pt`）を生んだ。
