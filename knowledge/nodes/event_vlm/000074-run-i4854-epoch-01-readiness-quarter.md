---
id: run-i4854-epoch-01-readiness-quarter
type: run
task: event_vlm
sequence: 74
recorded_at: '2026-12-21'
title: 固定 val 317問の RL readiness（epoch-01、1024 token）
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
  model_files_sha256: 4aa7d1ace631b8c09560e5f4c3ee0efc4ceedb5710967c7de1ec71c7b47ee913
  manifest_sha256: 3afa4d5f679a308a9ccf939654a2a5ec553c057c22eb6854e04837a208401c36
  question_ids_sha256: d8d8c3df984efdfa105ce713c03725907eac549d88417d5be9faac3f7e84292b
  samples_per_question: 64
  group_size: 8
  seed: 0
  question_batch_size: 2
  run_id: 20261220T121305Z-c4be
  lsf_job_id: 4652
  preflight_at: '2026-12-20T13:23:52Z'
  running_at: '2026-12-20T13:24:19Z'
  ended_at: '2026-12-20T15:32:08Z'
  directory_files_sha256: 99ff91fcb34d673f172b66da7762e23d9376147b9334e847573ca68257a7d43e
metrics:
  questions: 317
  completions: 20288
  fixed_groups: 2536
  generated_tokens: 18210130
  sampled_peak_mib: 80617
  status_elapsed_seconds: 7696
  lsf_run_seconds: 7706
  entropy_seconds: 3173.569825052982
  generation_seconds: 4418.609445482958
  scoring_seconds: 13.631282815011218
  pass_at_1: 0.15043375394321767
  pass_at_64: 0.7003154574132492
  cover_at_050: 0.10410094637223975
  answer_entropy_nats: 0.5945256523802696
  binary_zero_variance_rate: 0.625
  mean_generated_tokens: 897.5813288643533
  syntax_failure_rate: 0.7090398264984227
  think_closed_rate: 0.30333201892744477
  token_entropy_answer_nats: 0.008354011684117384
  token_entropy_nats: 0.4434109728788782
  token_entropy_reasoning_nats: 0.4582395481135756
  truncation_rate: 0.7091876971608833
  zero_variance_rate: 0.32452681388012616
artifacts:
  run_dir: knowledge/runs/run-i4854-epoch-01-readiness-quarter
  summary: knowledge/runs/run-i4854-epoch-01-readiness-quarter/summary.json
  common: knowledge/runs/run-i4854-epoch-01-readiness-quarter/common.json
  drive_record: operations/meiji-ia/rl-readiness-4854/20261220T121305Z-c4be
  drive_outputs:
  - outputs/event_vlm/rl-readiness/quarter-4854-epoch-01/20261220T121305Z-c4be
parents:
- run-i4370-mixed-sft-epoch-01-readiness-pilot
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
    "/hpc_share/$USER/eval-3585/preparation/mixed-3696/merged/epoch-01" --expected-model-files-sha256 99ff91fcb34d673f172b66da7762e23d9376147b9334e847573ca68257a7d43e
---

## 観測

固定 val の quarter 317問、seed 0。LSF 4652 は gpu キューで DONE、RUN は7,706秒。Drive の記録でも completed、終了値0。生成・HF teacher forcing・採点の各20,288件を照合し、2,536群に重複・欠測はなかった。打ち切り 14,388 件（70.92%）。階層報酬が一定だった群の内訳は報酬1が75群、0が746群、部分報酬が2群。

| 対象 | pass@1 % [95%区間] | pass@64 % [95%区間] |
| --- | --- | --- |
| A1 大分類 204問 | 28.22 [24.05, 32.94] | 88.73 [81.86, 95.02] |
| A1 詳細 204問 | 21.32 [17.85, 24.97] | 82.84 [74.29, 90.52] |
| A1 完全一致 211問 | 20.61 [17.16, 24.38] | 80.09 [70.63, 89.06] |
| DB QA 106問 | 3.97 [2.90, 5.80] | 50.00 [42.98, 59.72] |

Run A の初期値。A1 の詳細分類は正答が一度でも出た問が多い一方、DB QA で半数以上正答した問はない。タスクごとに学習信号を分けて見る必要がある。

[採点要約](../../runs/run-i4854-epoch-01-readiness-quarter/summary.json)・[共通112問](../../runs/run-i4854-epoch-01-readiness-quarter/common.json)・[内訳と95%区間](../../runs/group-i4854-readiness-quarter/epoch-01.csv)。実行条件、工程別の検証結果、LSF 会計の照合方法は[4モデル比較](000077-group-i4854-readiness-quarter.md)にまとめた。この部分集合の単独結果で現行の採用判断は変更しない。
