---
id: run-i4854-m2-readiness-quarter
type: run
task: event_vlm
sequence: 73
recorded_at: '2026-12-21'
title: 固定 val 317問の RL readiness（m2、1024 token）
issue: 4854
provider: codex
status: done
config:
  commit: 71ad951fc06f76a3f0fb45652c91e6a6c3093956
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  evaluation_spec: event_vlm.rl_readiness.v1
  generation_profile_version: event_vlm.rl_readiness.generation.v1
  split: val
  subset: quarter
  model_files_sha256: 8a380278d0e2dd4ed030869add6de07df161a4b77275a533b29ac488fc878f45
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: d8d8c3df984efdfa105ce713c03725907eac549d88417d5be9faac3f7e84292b
  samples_per_question: 64
  group_size: 8
  seed: 0
  question_batch_size: 2
  run_id: 20261220T084404Z-3b70
  lsf_job_id: 4651
  preflight_at: '2026-12-20T11:07:14Z'
  running_at: '2026-12-20T11:07:45Z'
  ended_at: '2026-12-20T13:23:40Z'
metrics:
  questions: 317
  completions: 20288
  fixed_groups: 2536
  generated_tokens: 20444033
  sampled_peak_mib: 80581
  status_elapsed_seconds: 8186
  lsf_run_seconds: 8196
  entropy_seconds: 3260.73230993608
  generation_seconds: 4788.02374068019
  scoring_seconds: 13.149831723887473
  pass_at_1: 0.0016265772870662461
  pass_at_64: 0.056782334384858045
  cover_at_050: 0.0
  answer_entropy_nats: 0.15648553265682677
  binary_zero_variance_rate: 0.988564668769716
  mean_generated_tokens: 1007.6909010252366
  syntax_failure_rate: 0.9943316246056783
  think_closed_rate: 0.04983241324921136
  token_entropy_answer_nats: 0.03073302465103596
  token_entropy_nats: 0.3860663645449879
  token_entropy_reasoning_nats: 0.3877689373983753
  truncation_rate: 0.9535686119873817
  zero_variance_rate: 0.7373817034700315
artifacts:
  run_dir: knowledge/runs/run-i4854-m2-readiness-quarter
  summary: knowledge/runs/run-i4854-m2-readiness-quarter/summary.json
  common: knowledge/runs/run-i4854-m2-readiness-quarter/common.json
  drive_record: operations/meiji-ia/rl-readiness-4854/20261220T084404Z-3b70
  drive_outputs:
  - outputs/event_vlm/rl-readiness/quarter-4854-m2/20261220T084404Z-3b70
parents:
- run-i4370-m2-readiness-pilot-batch2
relations: []
papers: []
tags:
- rl-readiness
- quarter
summary_impact: none
date: '2026-12-20'
repro:
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/rl_readiness/meiji_ia.sh
    --subset quarter --seed 0 --question-batch-size 2 --generation-profile event_vlm.rl_readiness.generation.v1
---

## 観測

固定 val の quarter 317問、seed 0。LSF 4651 は gpu キューで DONE、RUN は8,196秒。Drive の記録でも completed、終了値0。生成・HF teacher forcing・採点の各20,288件を照合し、2,536群に重複・欠測はなかった。打ち切り 19,346 件（95.36%）。階層報酬が一定だった群の内訳は報酬1が0群、0が1870群、部分報酬が0群。

| 対象 | pass@1 % [95%区間] | pass@64 % [95%区間] |
| --- | --- | --- |
| A1 大分類 204問 | 0.02 [0.00, 0.05] | 1.47 [0.00, 3.03] |
| A1 詳細 204問 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| A1 完全一致 211問 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| DB QA 106問 | 0.49 [0.28, 0.75] | 16.98 [11.24, 22.22] |

A1 完全一致は全211問で一度もなく、全体の正答は DB QA に限られた。報酬一定の群はすべて報酬0だった。長い思考が出力枠を使い切るため、正答率だけから知識の有無を判断できない。

[採点要約](../../runs/run-i4854-m2-readiness-quarter/summary.json)・[共通112問](../../runs/run-i4854-m2-readiness-quarter/common.json)・[内訳と95%区間](../../runs/group-i4854-readiness-quarter/m2.csv)。実行条件、工程別の検証結果、LSF 会計の照合方法は[4モデル比較](000077-group-i4854-readiness-quarter.md)にまとめた。この部分集合の単独結果で現行の採用判断は変更しない。
