---
id: run-i4453-m2-rl-ep01-readiness-pilot-5120
type: run
task: event_vlm
sequence: 71
recorded_at: '2026-12-19'
title: 思考あり GRPO 1 epoch 後の固定 RL readiness pilot v2（5120 tok）
issue: 4453
provider: claude
date: '2026-12-19'
status: done
summary_impact: none
config:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  model: M2
  model_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  checkpoint: rl-4451/merged/epoch-01
  model_files_sha256: 655009bb34a92c471f3685d5232a062925270d59620385506d3bb785112cb38c
  directory_files_sha256: 6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
  split: val
  test_split_used: false
  max_length: 11920
  max_new_tokens: 5120
  enable_thinking: true
  host: meiji-ia
  gpu: NVIDIA A100 80GB PCIe
  vllm: 0.34.0
  transformers: 5.22.0
  entropy_transformers: 5.24.1
  entropy_torch: 2.15.0+cu132
  lsf_job_id: 4616
  run_id: 20261219T091111Z-1718
  started_at: '2026-12-19T10:40:24Z'
  ended_at: '2026-12-19T11:13:36Z'
  prompt_budget_lsf_job_id: 4600
  prompt_budget_sha256: a74adc1050ca87245ddca6cb84ecac36c10d26f362d274c4ac5020b03bbc0bde
  evaluation_spec: event_vlm.rl_readiness.v1
  generation_profile: event_vlm.rl_readiness.generation.v2
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: 28ff995d5c7d28951ff79121b3f00c2e706e1d2cdff90d5b55554e47bf4fc6b4
  subset: pilot
  a1_questions: 64
  db_qa_questions: 48
  samples_per_question: 64
  seed: 0
  question_batch_size: 2
  temperature: 0.7
  top_p: 0.8
  top_k: 20
  presence_penalty: 0.0
  operational_deviation: 投入時の git worktree add だけ checkout.workers=16 で並列展開（内容は同一 commit）
metrics:
  questions: 112
  completions: 7168
  truncated_completions: 10
  truncation_rate: 0.0013950892857142857
  generated_tokens: 2147641
  mean_generated_tokens: 299.61509486607144
  output_tokens_max: 5120
  output_tokens_min: 5
  output_tokens_p50: 279.0
  output_tokens_p90: 394.0
  output_tokens_p95: 458.0
  context_limited_questions: 0
  workload_wall_seconds: 1992
  gpu_peak_memory_mib: 80605
  answer_entropy_nats: 0.4424156654165938
  answer_entropy_valid_nats: 0.4033741666896917
  cover@0.05: 0.8571428571428571
  cover@0.10: 0.7767857142857143
  cover@0.25: 0.7053571428571429
  cover@0.50: 0.5714285714285714
  cover@0.75: 0.5
  cover@0.90: 0.4017857142857143
  pass@1: 0.59375
  pass@64: 0.875
  token_entropy_answer_nats: 0.18348325424313572
  token_entropy_nats: 1.4036642210677641
  token_entropy_reasoning_nats: 1.5382205961712556
  valid_answer_rate: 0.9888392857142857
  binary_zero_variance_rate: 0.6049107142857143
  syntax_failure_rate: 0.011021205357142858
  think_closed_rate: 0.9892578125
  zero_variance_rate: 0.5200892857142857
  reward_group_counts:
    all_correct: 341
    all_incorrect: 0
    constant_partial: 125
    nonzero_variance: 430
  completions_over_3_nats_mean_token_entropy: 886
  entropy_wall_seconds: 753.3615736879874
  generation_wall_seconds: 1158.755586217856
  scoring_wall_seconds: 12.594095837092027
artifacts:
  run_dir: knowledge/runs/run-i4453-m2-rl-ep01-readiness-pilot-5120
  summary: knowledge/runs/run-i4453-m2-rl-ep01-readiness-pilot-5120/summary.json
  drive_record: operations/meiji-ia/rl-post-4453/20261219T091111Z-1718
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-rl-post-4453-v2/20261219T091111Z-1718
  drive_summary_sha256: 73f212f40a8761e762854cd4c3b65dbaf119b7c8669f808b3c70e54a4b30bdaa
  raw_sha256: efdf66560afeb57aa9d38f98b92711fccc184551a8c05968876b12b5cd41647d
  entropy_sha256: 31de549dcc133fbb4b7db0484897cfec792086c4f46cc92bc59661142863224f
  scored_completions_sha256: df210ddfa0668047404305285f71f91a2cd4e5749e9bf2f99b8cd50dbe1242d0
parents:
- run-i4451-m2-thinking-grpo-5120-ep01
- run-i4452-m2-ep03-readiness-pilot-5120
relations:
- to: run-i4452-m2-ep03-readiness-pilot-5120
  rel: compares
  note: 重みだけを変えた RL 前の同条件 pilot。質問・プロンプト・seed・生成と entropy の実行環境が一致
papers: []
tags:
- rl-readiness
- pilot
repro:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/rl_readiness/meiji_ia.sh
    --subset pilot --seed 0 --question-batch-size 2 --generation-profile event_vlm.rl_readiness.generation.v2
    --checkpoint /hpc_share/$USER/eval-3585/preparation/rl-4451/merged/epoch-01 --expected-model-files-sha256
    6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
---

## 観測

meiji-ia の排他 LSF 4616 で、#4451 の思考あり GRPO 1 epoch の統合重みを固定 pilot で評価した。A1 64問・DB QA 48問、各64件。生成・token entropy・採点が全7,168件で完了した。

A1 完全一致と DB QA 正誤の合算では pass@1 59.38%、pass@64 87.50%、Cover@0.25 70.54%。回答 entropy 0.442 nats、token entropy 1.404 nats。階層報酬の zero-variance rate は 52.01%。896群のうち、全報酬1が341群、全報酬0が0群、部分報酬が同値の群が125群だった。

打ち切りは10/7,168件（0.14%）、生成長の中央値は279 tok。所要は生成1,158.76秒、entropy 753.36秒、採点12.59秒。

## 条件の照合

RL 前の LSF 4311 と重みだけが異なる。

- 生成要求は `model_files_sha256` だけが異なった（`e6c6b957…`→`655009bb…`）。
- entropy の実行環境は生成要求の SHA-256 を除いて一致した（torch 2.15.0+cu132、transformers 5.24.1、BF16、chunk 32／32,768）。
- 112問の展開済みプロンプトの署名が RL 前と一致した。

保存済みの採点・entropy から問ごとの指標を再構成すると、採点要約の全体・出典別・問種別・kind 別の値と一致した。

## token entropy の内訳

token entropy は全語彙で測った各生成の平均を、生成ごとに等しく平均した値。RL 後は生成ごとの値の分布が裾に伸びた。打ち切りでない生成の中央値は A1 0.424、DB QA 0.998 nats（RL 前 0.421／0.403）、P90 は A1 2.49、DB QA 5.69 nats（RL 前 0.50／0.51）。

平均が3 natsを超えた生成は RL 前0件、RL 後886件（A1 354件、DB QA 532件）。それぞれ64問中41問、48問中44問に現れた。これらの完全一致率は A1 29.9%、DB QA 42.9% で、残りの生成（61.1%／64.3%）より低い。無作為に見た3件の本文は読める文で、最終回答の形式も守っていた。打ち切り10件は平均10.4 natsで、同じ語の反復や記号列で終わった。原因は未特定。

DB QA では思考部が3 token以下の生成が62件あり、完全一致率は90.3% だった。この内訳は保存済みの `completions.jsonl`・`entropy.jsonl`・`scored_completions.jsonl` から集計した。

[採点要約](../../runs/run-i4453-m2-rl-ep01-readiness-pilot-5120/summary.json) · [RL 前後の比較](000072-group-i4453-m2-ep03-rl-post-5120.md)
