---
id: run-i4854-epoch-03-readiness-quarter
type: run
task: event_vlm
sequence: 76
recorded_at: '2026-12-21'
title: 固定 val 317問の RL readiness（epoch-03、1024 token）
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
  model_files_sha256: e6c6b957b118e1bbc28baccb12fc4be150b3b896ac2b4917a38cd5f6026da2a7
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: d8d8c3df984efdfa105ce713c03725907eac549d88417d5be9faac3f7e84292b
  samples_per_question: 64
  group_size: 8
  seed: 0
  question_batch_size: 2
  run_id: 20261220T121524Z-ea82
  lsf_job_id: 4654
  preflight_at: '2026-12-20T17:31:05Z'
  running_at: '2026-12-20T17:31:25Z'
  ended_at: '2026-12-20T19:25:53Z'
  directory_files_sha256: 32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
metrics:
  questions: 317
  completions: 20288
  fixed_groups: 2536
  generated_tokens: 15715908
  sampled_peak_mib: 80553
  status_elapsed_seconds: 6888
  lsf_run_seconds: 6897
  entropy_seconds: 2753.4345139970537
  generation_seconds: 4043.568973343121
  scoring_seconds: 13.358217542991042
  pass_at_1: 0.2946076498422713
  pass_at_64: 0.8201892744479495
  cover_at_050: 0.2555205047318612
  answer_entropy_nats: 0.6998390710503847
  binary_zero_variance_rate: 0.4909305993690852
  mean_generated_tokens: 774.6405757097792
  syntax_failure_rate: 0.5027602523659306
  think_closed_rate: 0.5069992113564669
  token_entropy_answer_nats: 0.007081490619551
  token_entropy_nats: 0.42748527338790915
  token_entropy_reasoning_nats: 0.45360571069509803
  truncation_rate: 0.5029574132492114
  zero_variance_rate: 0.2196372239747634
artifacts:
  run_dir: knowledge/runs/run-i4854-epoch-03-readiness-quarter
  summary: knowledge/runs/run-i4854-epoch-03-readiness-quarter/summary.json
  common: knowledge/runs/run-i4854-epoch-03-readiness-quarter/common.json
  drive_record: operations/meiji-ia/rl-readiness-4854/20261220T121524Z-ea82
  drive_outputs:
  - outputs/event_vlm/rl-readiness/quarter-4854-epoch-03/20261220T121524Z-ea82
parents:
- run-i4370-mixed-sft-epoch-03-readiness-pilot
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
    "/hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-03" --expected-model-files-sha256 32d9bd6a09db81c1d0dd90f81ad4aaba57d4b501ffc27b971955780fbbe832f5
---

## 観測

固定 val の quarter 317問、seed 0。LSF 4654 は gpu キューで DONE、RUN は6,897秒。Drive の記録でも completed、終了値0。生成・HF teacher forcing・採点の各20,288件を照合し、2,536群に重複・欠測はなかった。打ち切り 10,204 件（50.30%）。階層報酬が一定だった群の内訳は報酬1が230群、0が298群、部分報酬が29群。

| 対象 | pass@1 % [95%区間] | pass@64 % [95%区間] |
| --- | --- | --- |
| A1 大分類 204問 | 48.05 [42.67, 53.73] | 95.10 [92.15, 97.97] |
| A1 詳細 204問 | 39.35 [34.25, 44.39] | 88.73 [83.88, 93.12] |
| A1 完全一致 211問 | 38.04 [32.83, 43.19] | 85.78 [79.91, 91.47] |
| DB QA 106問 | 12.38 [9.53, 16.26] | 74.53 [67.12, 84.70] |

全体の pass@1 と pass@64 が最高。DB QA では一度でも正答した問が74.53%あるが、半数以上正答した問は6.60%にとどまる。到達できても安定していない。

[採点要約](../../runs/run-i4854-epoch-03-readiness-quarter/summary.json)・[共通112問](../../runs/run-i4854-epoch-03-readiness-quarter/common.json)・[内訳と95%区間](../../runs/group-i4854-readiness-quarter/epoch-03.csv)。実行条件、工程別の検証結果、LSF 会計の照合方法は[4モデル比較](000077-group-i4854-readiness-quarter.md)にまとめた。この部分集合の単独結果で現行の採用判断は変更しない。
