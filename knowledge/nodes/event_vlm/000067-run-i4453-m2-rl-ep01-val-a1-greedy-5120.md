---
id: run-i4453-m2-rl-ep01-val-a1-greedy-5120
type: run
task: event_vlm
sequence: 67
recorded_at: '2026-12-19'
title: 思考あり GRPO 1 epoch 後の A1 全件 val Greedy（5120 tok）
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
  lsf_job_id: 4612
  run_id: 20261219T090046Z-8e8a
  started_at: '2026-12-19T09:05:38Z'
  ended_at: '2026-12-19T09:41:55Z'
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
    n: 1
    presence_penalty: 0.0
    seed: null
    temperature: 0.0
    top_k: null
    top_p: null
  batch_size: 32
  operational_deviation: 投入時の git worktree add だけ checkout.workers=16 で並列展開（内容は同一 commit）
metrics:
  questions: 848
  completions: 848
  truncated_completions: 10
  truncation_rate: 0.01179245283018868
  generated_tokens: 295183
  mean_generated_tokens: 348.0931603773585
  output_tokens_max: 5120
  output_tokens_min: 162
  output_tokens_p50: 277.0
  output_tokens_p90: 349.3
  output_tokens_p95: 417.65
  context_limited_questions: 0
  workload_wall_seconds: 2177
  gpu_peak_memory_mib: 80017
  kind_pass@1: 0.803922
  subtype_pass@1: 0.655637
  exact_pass@1: 0.630896
  resolved_support: 816
  kind_macro_f1: 0.635601
  subtype_macro_f1: 0.375256
  parse_error_rate: 0.011792
  invalid_labels: 0
  think_closed_rate: 0.988208
artifacts:
  run_dir: knowledge/runs/run-i4453-m2-rl-ep01-val-a1-greedy-5120
  summary: knowledge/runs/run-i4453-m2-rl-ep01-val-a1-greedy-5120/summary.json
  drive_record: operations/meiji-ia/rl-post-4453/20261219T090046Z-8e8a
  drive_outputs:
  - outputs/event_vlm/eval/rl-post-4453/a1-greedy/20261219T090046Z-8e8a
  drive_summary_sha256: 42e0e266daf305f345c66719303152803f501231caacf5f9c8916d903e4af9d5
  raw_sha256: 2b2059c336cec1f2ad1aa216e0ecbf943feba8bc360f663118421cbac075de1e
parents:
- run-i4451-m2-thinking-grpo-5120-ep01
relations:
- to: run-i4452-m2-ep03-val-a1-greedy-5120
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
    a1 greedy /hpc_share/$USER/eval-3585/preparation/rl-4451/merged/epoch-01 6e966005ac2b0b879eabef69cb8157bb98e8fe21e22c71bce1417db82a3da09f
---

## 観測

meiji-ia の排他 LSF 4612 で、#4451 の思考あり GRPO 1 epoch の統合重みを A1 val 全848問で評価した。思考ありの Greedy で、正答率は kind 80.39%、subtype 65.56%、完全一致 63.09%。kind と subtype は resolved 816件、完全一致は全848件を分母とした。Greedy の kind macro-F1 は 63.56%、subtype macro-F1 は 37.53%。

打ち切りは10/848件（1.18%）、生成長の中央値は277 tok。構文失敗は1.18%、ラベル違反は0件。

## 条件の照合

RL 前の LSF 4307 と同じ commit・入力・decoding・採点で、重みだけを替えた。

- `dataset_sha256`、`inputs`、`sampling`、`batch_size`、`engine` が RL 前の採点要約と一致した。
- 統合重みのディレクトリ digest `6e966005…` を、学習 run の複製と評価用の配置先の両方でバイト単位に照合した（CPU LSF 4600）。
- 同じジョブで全件 val と固定 pilot の展開済みプロンプト1,379問を CPU で検査した。トークン数とトークン列の SHA-256 が RL 前の LSF 4305 と全問一致した。

運用上の差分は投入時の作業ツリーの作成だけ。サーバーの負荷で `git worktree add` が投入スクリプトの240秒制限を超えたため、`checkout.workers=16` の並列展開で同じ commit を取り出した。

[採点要約](../../runs/run-i4453-m2-rl-ep01-val-a1-greedy-5120/summary.json) · [RL 前後の比較](000072-group-i4453-m2-ep03-rl-post-5120.md)
