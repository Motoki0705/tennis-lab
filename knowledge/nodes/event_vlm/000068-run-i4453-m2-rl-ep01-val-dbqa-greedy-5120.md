---
id: run-i4453-m2-rl-ep01-val-dbqa-greedy-5120
type: run
task: event_vlm
sequence: 68
recorded_at: '2026-12-19'
title: 思考あり GRPO 1 epoch 後の DB QA 全件 val Greedy（5120 tok）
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
  lsf_job_id: 4613
  run_id: 20261219T090458Z-9577
  started_at: '2026-12-19T09:42:25Z'
  ended_at: '2026-12-19T09:52:09Z'
  prompt_budget_lsf_job_id: 4600
  prompt_budget_sha256: a74adc1050ca87245ddca6cb84ecac36c10d26f362d274c4ac5020b03bbc0bde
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
  operational_deviation: 投入時の git worktree add だけ checkout.workers=16 で並列展開（内容は同一 commit）
metrics:
  questions: 419
  completions: 419
  truncated_completions: 7
  truncation_rate: 0.016706443914081145
  generated_tokens: 158038
  mean_generated_tokens: 377.17899761336514
  output_tokens_max: 5120
  output_tokens_min: 5
  output_tokens_p50: 275.0
  output_tokens_p90: 395.4
  output_tokens_p95: 482.5
  context_limited_questions: 0
  workload_wall_seconds: 584
  gpu_peak_memory_mib: 79709
  accuracy: 0.529833
  mae: 0.33251
  parse_errors: 7
  tier1_direct_accuracy: 0.511811
  tier2_derived_accuracy: 0.552632
  tier3_uncertain_accuracy: 0.384615
artifacts:
  run_dir: knowledge/runs/run-i4453-m2-rl-ep01-val-dbqa-greedy-5120
  summary: knowledge/runs/run-i4453-m2-rl-ep01-val-dbqa-greedy-5120/summary.json
  drive_record: operations/meiji-ia/rl-post-4453/20261219T090458Z-9577
  drive_outputs:
  - outputs/event_vlm/eval/rl-post-4453/db-qa-greedy/20261219T090458Z-9577
  drive_summary_sha256: 19983e8c308390999fcd984410b7ccd4943e0ff7b3dfac473fdb7ed16a7a467c
  raw_sha256: a2de785aa812caf7429ce1b7be3c68376829d13cc729cabc680064d2bbabebe8
parents:
- run-i4451-m2-thinking-grpo-5120-ep01
relations:
- to: run-i4452-m2-ep03-val-dbqa-greedy-5120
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
    db-qa greedy /hpc_share/$USER/eval-3585/preparation/rl-4451/merged/epoch-01 6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
---

## 観測

meiji-ia の排他 LSF 4613 で、#4451 の思考あり GRPO 1 epoch の統合重みを DB QA val 全419問で評価した。思考ありの Greedy で、型付き採点の正答率は 52.98%（全419問）、数値 MAE 0.333。tier 別は `tier1_direct` 51.18%（127問）、`tier2_derived` 55.26%（266問）、`tier3_uncertain` 38.46%（26問）。

打ち切りは7/419件（1.67%）、parse error は7問。生成長の中央値は275 tok。最短の出力は5 tok だった。

## 条件の照合

RL 前の LSF 4308 と同じ commit・入力・採点で、重みだけを替えた。

- `val_jsonl_sha256`、`bundle_sha256`、`enable_thinking`、`sampling`、バッチとコンテキストの上限が RL 前の要約と一致した。
- 採点要約の `model_files_sha256` は統合重みのディレクトリ digest `6e966005…`。
- 運用上の差分は [A1 Greedy の run](000067-run-i4453-m2-rl-ep01-val-a1-greedy-5120.md) と同じ。

公開用の要約では個人パスを `$USER` に置換した。Drive の原本の SHA-256 は frontmatter に記録した。問種別の内訳は集約に記録した。

[採点要約](../../runs/run-i4453-m2-rl-ep01-val-dbqa-greedy-5120/summary.json) · [RL 前後の比較](000072-group-i4453-m2-ep03-rl-post-5120.md)
