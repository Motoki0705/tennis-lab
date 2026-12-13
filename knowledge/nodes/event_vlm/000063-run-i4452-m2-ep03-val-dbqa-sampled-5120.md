---
id: run-i4452-m2-ep03-val-dbqa-sampled-5120
type: run
task: event_vlm
sequence: 63
recorded_at: '2026-12-13'
title: 混合 SFT epoch-03 の思考あり DB QA 全件 val n=8（5120 tok）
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
  lsf_job_id: 4310
  run_id: 20261212T120530Z-0cd2
  started_at: '2026-12-12T14:34:02Z'
  ended_at: '2026-12-12T15:26:45Z'
  prompt_budget_lsf_job_id: 4305
  prompt_budget_sha256: 4603c2b3f2e1faf691162592329123ad8cdea810916e4292c7de7b333eebcdd0
  db_qa_val_jsonl_sha256: 65cfd621c4f3edc68f4cf8343a2fc2e108cc7ef612982be5092cb24f29c41543
  db_qa_bundle_sha256: 37ded341706cb01cc00e0696ac8c30099d9f7a6a88e3460661f7fc202c1bea5c
  sampling:
    max_new_tokens: 5120
    n: 8
    presence_penalty: 0.0
    seed: 0
    temperature: 0.7
    top_k: 20
    top_p: 0.8
  batch_size: 16
metrics:
  questions: 419
  completions: 3352
  truncated_completions: 1265
  truncation_rate: 0.37738663484486873
  generated_tokens: 10066033
  mean_generated_tokens: 3002.993138424821
  output_tokens_max: 5120
  output_tokens_min: 132
  output_tokens_p50: 2703.0
  output_tokens_p90: 5120.0
  output_tokens_p95: 5120.0
  context_limited_questions: 0
  workload_wall_seconds: 3163
  gpu_peak_memory_mib: 76325
  pass@1: 0.287291
  majority_vote: 0.443914
  pass@8: 0.696897
artifacts:
  run_dir: knowledge/runs/run-i4452-m2-ep03-val-dbqa-sampled-5120
  summary: knowledge/runs/run-i4452-m2-ep03-val-dbqa-sampled-5120/summary.json
  drive_record: operations/meiji-ia/rl-pre-4452/20261212T120530Z-0cd2
  drive_outputs:
  - outputs/event_vlm/eval/rl-pre-4452/db-qa-sampled/20261212T120530Z-0cd2
  drive_summary_sha256: cd7856bdc86bafd0f5bcef480d8252cf10751373441a17e395b659b8ee270e61
  raw_sha256: bd54e796479444abd592b2526ddd83707c8afba09a88622903ab6c827793b8b0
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
    db-qa sampled /hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-03 32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
---

## 観測

meiji-ia の排他 LSF 4310 で、混合 SFT #3696 epoch-03 の DB QA val 全419問を思考ありの T=0.7・n=8 で評価した。型付き採点で pass@1 28.73%、maj@8 44.39%、pass@8 69.69%。全419問を分母とした。

打ち切りは1,265/3,352件（37.74%）、生成長中央値は2,703.0 tok。全問の展開済みプロンプト長を CPU 検査と照合した。 [採点要約と出力長ヒストグラム](../../runs/run-i4452-m2-ep03-val-dbqa-sampled-5120/summary.json)

この測定を RL 後の同条件評価の基準に使う。 [RL 前評価の集約](000065-group-i4452-m2-ep03-rl-pre-5120.md)
