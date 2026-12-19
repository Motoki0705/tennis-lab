---
id: run-i4453-m2-rl-ep01-val-dbqa-sampled-5120
type: run
task: event_vlm
sequence: 70
recorded_at: '2026-12-19'
title: 思考あり GRPO 1 epoch 後の DB QA 全件 val n=8（5120 tok）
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
  lsf_job_id: 4615
  run_id: 20261219T091001Z-a008
  started_at: '2026-12-19T10:26:40Z'
  ended_at: '2026-12-19T10:39:56Z'
  prompt_budget_lsf_job_id: 4600
  prompt_budget_sha256: a74adc1050ca87245ddca6cb84ecac36c10d26f362d274c4ac5020b03bbc0bde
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
  operational_deviation: 投入時の git worktree add だけ checkout.workers=16 で並列展開（内容は同一 commit）
metrics:
  questions: 419
  completions: 3352
  truncated_completions: 7
  truncation_rate: 0.002088305489260143
  generated_tokens: 988873
  mean_generated_tokens: 295.00984486873506
  output_tokens_max: 5120
  output_tokens_min: 5
  output_tokens_p50: 273.0
  output_tokens_p90: 400.0
  output_tokens_p95: 461.45
  context_limited_questions: 0
  workload_wall_seconds: 796
  gpu_peak_memory_mib: 76325
  pass@1: 0.564737
  majority_vote: 0.575179
  pass@8: 0.813842
  tier1_direct_pass@1: 0.497047
  tier2_derived_pass@1: 0.599624
  tier3_uncertain_pass@1: 0.538462
artifacts:
  run_dir: knowledge/runs/run-i4453-m2-rl-ep01-val-dbqa-sampled-5120
  summary: knowledge/runs/run-i4453-m2-rl-ep01-val-dbqa-sampled-5120/summary.json
  drive_record: operations/meiji-ia/rl-post-4453/20261219T091001Z-a008
  drive_outputs:
  - outputs/event_vlm/eval/rl-post-4453/db-qa-sampled/20261219T091001Z-a008
  drive_summary_sha256: b82ac4194304cd89905e64886adcb745c817abe3b06093cbd31f44c7b21a5221
  raw_sha256: d8de3f723762ddd2bfd402ec3cc8b1178a8dfd2981a15c48f34f56ae1c74e9e5
parents:
- run-i4451-m2-thinking-grpo-5120-ep01
relations:
- to: run-i4452-m2-ep03-val-dbqa-sampled-5120
  rel: compares
  note: 重みだけを変えた RL 前の同条件評価
papers: []
tags:
- rl-evaluation
- val
- db-qa
repro:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/evaluation/meiji_ia_rl_val.sh
    db-qa sampled /hpc_share/$USER/eval-3585/preparation/rl-4451/merged/epoch-01 6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
---

## 観測

meiji-ia の排他 LSF 4615 で、#4451 の思考あり GRPO 1 epoch の統合重みを DB QA val 全419問で評価した。思考ありの T=0.7・n=8 で、型付き採点の pass@1 は 56.47%、maj@8 は 57.52%、pass@8 は 81.38%。全419問を分母とした。tier 別の pass@1 は `tier1_direct` 49.70%、`tier2_derived` 59.96%、`tier3_uncertain` 53.85%。

打ち切りは7/3,352件（0.21%）、生成長の中央値は273 tok。

条件の照合は [DB QA Greedy の run](000068-run-i4453-m2-rl-ep01-val-dbqa-greedy-5120.md) と同じ。RL 前の LSF 4310 と、重み以外の入力・decoding・採点が一致した。tier 別の値は保存済み候補から再採点して求め、全体の値が採点要約と一致することを確かめた。

[採点要約](../../runs/run-i4453-m2-rl-ep01-val-dbqa-sampled-5120/summary.json) · [RL 前後の比較](000072-group-i4453-m2-ep03-rl-post-5120.md)
