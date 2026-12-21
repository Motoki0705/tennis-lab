---
id: run-i4854-epoch-02-readiness-quarter
type: run
task: event_vlm
sequence: 75
recorded_at: '2026-12-21'
title: 固定 val 317問の RL readiness（epoch-02、1024 token）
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
  model_files_sha256: 68c8cba2640b0b9563977b51d00c6351cca55a336f14b746f88d292492ab149b
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: d8d8c3df984efdfa105ce713c03725907eac549d88417d5be9faac3f7e84292b
  samples_per_question: 64
  group_size: 8
  seed: 0
  question_batch_size: 2
  run_id: 20261220T121414Z-10cc
  lsf_job_id: 4653
  preflight_at: '2026-12-20T15:32:18Z'
  running_at: '2026-12-20T15:32:37Z'
  ended_at: '2026-12-20T17:30:55Z'
  directory_files_sha256: 5f34044b9dca180041e1b8c0ffd89e4e44acd3646cd93e046a9ed1bae5296d74
metrics:
  questions: 317
  completions: 20288
  fixed_groups: 2536
  generated_tokens: 16609635
  sampled_peak_mib: 80619
  status_elapsed_seconds: 7117
  lsf_run_seconds: 7127
  entropy_seconds: 2818.8710134669673
  generation_seconds: 4203.015684546903
  scoring_seconds: 12.875161587959155
  pass_at_1: 0.2590694006309148
  pass_at_64: 0.7476340694006309
  cover_at_050: 0.23659305993690852
  answer_entropy_nats: 0.6792220404017348
  binary_zero_variance_rate: 0.526813880126183
  mean_generated_tokens: 818.6925768927445
  syntax_failure_rate: 0.5628450315457413
  think_closed_rate: 0.44819597791798105
  token_entropy_answer_nats: 0.006012997973042341
  token_entropy_nats: 0.44049147087404733
  token_entropy_reasoning_nats: 0.4628520454276091
  truncation_rate: 0.5629929022082019
  zero_variance_rate: 0.23817034700315456
artifacts:
  run_dir: knowledge/runs/run-i4854-epoch-02-readiness-quarter
  summary: knowledge/runs/run-i4854-epoch-02-readiness-quarter/summary.json
  common: knowledge/runs/run-i4854-epoch-02-readiness-quarter/common.json
  drive_record: operations/meiji-ia/rl-readiness-4854/20261220T121414Z-10cc
  drive_outputs:
  - outputs/event_vlm/rl-readiness/quarter-4854-epoch-02/20261220T121414Z-10cc
parents:
- run-i4370-mixed-sft-epoch-02-readiness-pilot
relations: []
papers: []
tags:
- rl-readiness
- quarter
summary_impact: none
date: '2026-12-20'
repro:
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh bash src/tasks/event_vlm/rl_readiness/meiji_ia.sh
    --subset quarter --seed 0 --question-batch-size 2 --generation-profile event_vlm.rl_readiness.generation.v1 --checkpoint
    "/hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-02" --expected-model-files-sha256 5f34044b9dca180041e1b8c0ffd89e4e44acd3646cd93e046a9ed1bae5296d74
---

## 観測

固定 val の quarter 317問、seed 0。LSF 4653 は gpu キューで DONE、RUN は7,127秒。Drive の記録でも completed、終了値0。生成・HF teacher forcing・採点の各20,288件を照合し、2,536群に重複・欠測はなかった。打ち切り 11,422 件（56.30%）。階層報酬が一定だった群の内訳は報酬1が173群、0が409群、部分報酬が22群。

| 対象 | pass@1 % [95%区間] | pass@64 % [95%区間] |
| --- | --- | --- |
| A1 大分類 204問 | 41.94 [37.04, 47.07] | 91.18 [87.62, 94.82] |
| A1 詳細 204問 | 34.34 [29.55, 39.17] | 86.27 [81.25, 91.46] |
| A1 完全一致 211問 | 33.20 [28.25, 38.14] | 83.41 [77.78, 89.36] |
| DB QA 106問 | 11.39 [8.39, 15.84] | 57.55 [47.96, 66.99] |

A1 の報酬一定率は4モデル中で最低。全体の正答率では epoch-03 が上回るため、更新できる群の多さだけでは順位が決まらない。

[採点要約](../../runs/run-i4854-epoch-02-readiness-quarter/summary.json)・[共通112問](../../runs/run-i4854-epoch-02-readiness-quarter/common.json)・[内訳と95%区間](../../runs/group-i4854-readiness-quarter/epoch-02.csv)。実行条件、工程別の検証結果、LSF 会計の照合方法は[4モデル比較](000077-group-i4854-readiness-quarter.md)にまとめた。この部分集合の単独結果で現行の採用判断は変更しない。
