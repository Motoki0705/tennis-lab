---
id: run-i4452-m2-ep03-val-dbqa-greedy-5120
type: run
task: event_vlm
sequence: 61
recorded_at: '2026-12-13'
title: 混合 SFT epoch-03 の思考あり DB QA 全件 val Greedy（5120 tok）
issue: 4452
provider: codex
date: '2026-12-12'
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
  lsf_job_id: 4308
  run_id: 20261212T120032Z-bd48
  started_at: '2026-12-12T12:48:48Z'
  ended_at: '2026-12-12T13:07:49Z'
  prompt_budget_lsf_job_id: 4305
  prompt_budget_sha256: 4603c2b3f2e1faf691162592329123ad8cdea810916e4292c7de7b333eebcdd0
  db_qa_val_jsonl_sha256: 65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543
  db_qa_bundle_sha256: 37ded341706cb01cc00e0696ac8c30099d9f7a6a88e3460661f7fc202c1bea5c
  sampling:
    max_new_tokens: 5120
    n: 1
    presence_penalty: 0.0
    seed: null
    temperature: 0.0
    top_k: null
    top_p: null
  batch_size: 24
metrics:
  questions: 419
  completions: 419
  truncated_completions: 169
  truncation_rate: 0.4033412887828162
  generated_tokens: 1218939
  mean_generated_tokens: 2909.1622911694512
  output_tokens_max: 5120
  output_tokens_min: 160
  output_tokens_p50: 2334.0
  output_tokens_p90: 5120.0
  output_tokens_p95: 5120.0
  context_limited_questions: 0
  workload_wall_seconds: 1141
  gpu_peak_memory_mib: 80315
  accuracy: 0.291169
  mae: 0.4992
  parse_errors: 169
artifacts:
  run_dir: knowledge/runs/run-i4452-m2-ep03-val-dbqa-greedy-5120
  summary: knowledge/runs/run-i4452-m2-ep03-val-dbqa-greedy-5120/summary.json
  drive_record: operations/meiji-ia/rl-pre-4452/20261212T120032Z-bd48
  drive_outputs:
  - outputs/event_vlm/eval/rl-pre-4452/db-qa-greedy/20261212T120032Z-bd48
  drive_summary_sha256: 358d5e8893a59de3e5d4ee8e4140b26e5ac9bb091bd0acb9a8adb2d28092963e
  raw_sha256: ac305a00f7def7264648ae7037829af837f75f00b6e7ed42ceee4fcb0da87153
parents:
- run-i3696-m2-mixed-lora-train
relations: []
papers: []
tags:
- rl-evaluation
- val
- db-qa
summary_impact: none
repro:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/evaluation/meiji_ia_rl_val.sh
    db-qa greedy /hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-03 32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
---

## 観測

meiji-ia の排他 LSF 4308 で、混合 SFT #3696 epoch-03 の DB QA val 全419問を思考ありの Greedy で評価した。型付き採点で正答率 29.12%。全419問を分母とした。

打ち切りは169/419件（40.33%）、生成長中央値は2,334.0 tok。全問の展開済みプロンプト長を CPU 検査と照合した。 [採点要約と出力長ヒストグラム](../../runs/run-i4452-m2-ep03-val-dbqa-greedy-5120/summary.json)

この測定を RL 後の同条件評価の基準に使う。 [RL 前評価の集約](000065-group-i4452-m2-ep03-rl-pre-5120.md)
