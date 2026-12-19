---
id: run-i4453-m2-rl-ep01-val-a1-sampled-5120
type: run
task: event_vlm
sequence: 69
recorded_at: '2026-12-19'
title: 思考あり GRPO 1 epoch 後の A1 全件 val n=8（5120 tok）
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
  lsf_job_id: 4614
  run_id: 20261219T090842Z-9606
  started_at: '2026-12-19T09:52:40Z'
  ended_at: '2026-12-19T10:26:09Z'
  prompt_budget_lsf_job_id: 4600
  prompt_budget_sha256: a74adc1050ca87245ddca6cb84ecac36c10d26f362d274c4ac5020b03bbc0bde
  a1_manifest_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  visual_inputs:
    after_s: 1.0
    before_s: 1.0
    fps:
    - 8
    - 1
    show_upstream_kind: false
    size:
    - 640
    - 360
    soft_tennis_views:
    - cam0
    - cam3
    tennis_views:
    - cam0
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
  questions: 848
  completions: 6784
  truncated_completions: 12
  truncation_rate: 0.001768867924528302
  generated_tokens: 2022370
  mean_generated_tokens: 298.1087853773585
  output_tokens_max: 5120
  output_tokens_min: 98
  output_tokens_p50: 278.0
  output_tokens_p90: 354.0
  output_tokens_p95: 403.0
  context_limited_questions: 0
  workload_wall_seconds: 2009
  gpu_peak_memory_mib: 75467
  kind_pass@1: 0.815564
  kind_majority_vote: 0.822304
  kind_pass@8: 0.881127
  subtype_pass@1: 0.66008
  subtype_majority_vote: 0.669118
  subtype_pass@8: 0.772059
  exact_pass@1: 0.635908
  exact_majority_vote: 0.643868
  exact_pass@8: 0.748821
  resolved_support: 816
  avg_unique_predictions: 1.4163
  parse_error_rate: 0.009287
  invalid_labels: 3
  think_closed_rate: 0.990713
artifacts:
  run_dir: knowledge/runs/run-i4453-m2-rl-ep01-val-a1-sampled-5120
  summary: knowledge/runs/run-i4453-m2-rl-ep01-val-a1-sampled-5120/summary.json
  drive_record: operations/meiji-ia/rl-post-4453/20261219T090842Z-9606
  drive_outputs:
  - outputs/event_vlm/eval/rl-post-4453/a1-sampled/20261219T090842Z-9606
  drive_summary_sha256: 510d20c75c0507d0e77d912443a69ce6135e7ec811bc13423fd6d0b96252e442
  raw_sha256: 34fd2a358b1b558c06382d9ffcb599d7b1397aef25698d12409fe25444e82cd7
parents:
- run-i4451-m2-thinking-grpo-5120-ep01
relations:
- to: run-i4452-m2-ep03-val-a1-sampled-5120
  rel: compares
  note: 重みだけを変えた RL 前の同条件評価
papers: []
tags:
- rl-evaluation
- val
- a1
repro:
  commit: 6138841b0954b2be9387035153ed1c15ce28776d
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/evaluation/meiji_ia_rl_val.sh
    a1 sampled /hpc_share/$USER/eval-3585/preparation/rl-4451/merged/epoch-01 6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
---

## 観測

meiji-ia の排他 LSF 4614 で、#4451 の思考あり GRPO 1 epoch の統合重みを A1 val 全848問で評価した。思考ありの T=0.7・n=8 で、pass@1 / maj@8 / pass@8 は次のとおり。

- kind: 81.56% / 82.23% / 88.11%
- subtype: 66.01% / 66.91% / 77.21%
- 完全一致: 63.59% / 64.39% / 74.88%

kind と subtype は resolved 816件、完全一致は全848件を分母とした。1問あたりの異なる予測は平均1.42種類（RL 前2.21）。pass@1 と maj@8 の差は1ポイント未満で、8候補はほぼ同じ答えに集まった。

打ち切りは12/6,784件（0.18%）、生成長の中央値は278 tok。構文失敗は0.93%、ラベル違反は3件。

条件の照合は [A1 Greedy の run](000067-run-i4453-m2-rl-ep01-val-a1-greedy-5120.md) と同じ。RL 前の LSF 4309 と、重み以外の入力・decoding・採点が一致した。

[採点要約](../../runs/run-i4453-m2-rl-ep01-val-a1-sampled-5120/summary.json) · [RL 前後の比較](000072-group-i4453-m2-ep03-rl-post-5120.md)
