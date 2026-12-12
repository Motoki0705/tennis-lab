---
id: run-i4452-m2-ep03-readiness-pilot-5120
type: run
task: event_vlm
sequence: 64
recorded_at: '2026-12-13'
title: 混合 SFT epoch-03 の固定 RL readiness pilot v2（5120 tok）
issue: 4452
provider: codex
date: '2026-12-13'
status: done
config:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  model: M2
  model_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  checkpoint: mixed-3696/merged/epoch-03
  model_files_sha256: e6c6b957b118e1bbc28baccb12fc4be150b3b896ac2b4917a38cd5f6026da2a7
  directory_files_sha256: 32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
  split: val
  test_split_used: false
  max_length: 11920
  max_new_tokens: 5120
  enable_thinking: true
  host: meiji-ia
  gpu: NVIDIA A100 80GB PCIe
  vllm: 0.34.0
  transformers: 5.22.0
  lsf_job_id: 4311
  run_id: 20261212T120803Z-e326
  started_at: '2026-12-12T15:27:16Z'
  ended_at: '2026-12-12T17:32:34Z'
  prompt_budget_lsf_job_id: 4305
  prompt_budget_sha256: 4603c2b3f2e1faf691162592329123ad8cdea810916e4292c7de7b333eebcdd0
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
metrics:
  questions: 112
  completions: 7168
  truncated_completions: 1678
  truncation_rate: 0.23409598214285715
  generated_tokens: 15607325
  mean_generated_tokens: 2177.3611886160716
  output_tokens_max: 5120
  output_tokens_min: 144
  output_tokens_p50: 1332.0
  output_tokens_p90: 5120.0
  output_tokens_p95: 5120.0
  context_limited_questions: 0
  workload_wall_seconds: 7518
  gpu_peak_memory_mib: 80051
  answer_entropy_nats: 0.9799183547524752
  answer_entropy_valid_nats: 0.744469001686376
  cover@0.05: 0.7946428571428571
  cover@0.10: 0.7232142857142857
  cover@0.25: 0.5535714285714286
  cover@0.50: 0.36607142857142855
  cover@0.75: 0.21428571428571427
  cover@0.90: 0.09821428571428571
  pass@1: 0.38671875
  pass@64: 0.9196428571428571
  token_entropy_answer_nats: 0.010855596488018149
  token_entropy_nats: 0.36852844089668585
  token_entropy_reasoning_nats: 0.39210773529536025
  valid_answer_rate: 0.7566964285714286
  binary_zero_variance_rate: 0.3705357142857143
  syntax_failure_rate: 0.23409598214285715
  think_closed_rate: 0.7661830357142857
  zero_variance_rate: 0.13727678571428573
  reward_group_counts:
    all_correct: 93
    all_incorrect: 4
    constant_partial: 26
    nonzero_variance: 773
  entropy_wall_seconds: 2303.0124678420834
  generation_wall_seconds: 5145.279688979033
  scoring_wall_seconds: 12.474791313987225
artifacts:
  run_dir: knowledge/runs/run-i4452-m2-ep03-readiness-pilot-5120
  summary: knowledge/runs/run-i4452-m2-ep03-readiness-pilot-5120/summary.json
  drive_record: operations/meiji-ia/rl-pre-4452/20261212T120803Z-e326
  drive_outputs:
  - outputs/event_vlm/rl-readiness/pilot-rl-pre-4452-v2/20261212T120803Z-e326
  drive_summary_sha256: c7f12cbc05c40f9cb7d6fa7594c6c155826b58aec054cdc8f5c0ab521e150a8f
  raw_sha256: 6efbf0cd1b4af6532d2b9f93455dbacf9d469a0bc349149036d4954b4cc49b43
  entropy_sha256: 8a2d4e6114d9fde81f140772d57729acd1a85070fac14fc5a92cb461f77ffcf2
  scored_completions_sha256: 99db583d1e6c53e16133b93e12f0d94b6e8919e32da3096d0a2ef3bdf2717571
parents:
- run-i3696-m2-mixed-lora-train
- run-i4370-mixed-sft-epoch-03-readiness-pilot
relations: []
papers: []
tags:
- rl-readiness
- pilot
summary_impact: none
repro:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/rl_readiness/meiji_ia.sh
    --subset pilot --seed 0 --question-batch-size 2 --generation-profile event_vlm.rl_readiness.generation.v2
    --checkpoint /hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-03 --expected-model-files-sha256
    32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
---

## 観測

meiji-ia の排他 LSF 4311 で、混合 SFT #3696 epoch-03 の固定 pilot を A1 64問・DB QA 48問、各64件で評価した。生成・token entropy・採点が全7,168件で完了した。全112問の展開済みプロンプトは、CPU 検査と #4370 の 1024 tok 実行に token 数と token 列の SHA-256 が一致した。

A1 完全一致と DB QA 正誤の合算では pass@1 が 38.67%、pass@64 が 91.96%、Cover@0.25 が 55.36%。回答 entropy は 0.980 nats、token entropy は 0.369 nats、階層報酬の zero-variance rate は 13.73%。打ち切りは1,678/7,168件（23.41%）、生成長の中央値は1,332 tokだった。6指標の出典別・問種別の値、クラスタ bootstrap 区間、出力長の全度数を保存した。 [採点要約と出力長ヒストグラム](../../runs/run-i4452-m2-ep03-readiness-pilot-5120/summary.json)

1024 tok 条件との解釈は集約に記録した。 [RL 前評価の集約](000065-group-i4452-m2-ep03-rl-pre-5120.md)
