---
id: run-i3474-m4-clarified-val64
type: run
task: event_vlm
sequence: 24
recorded_at: '2026-12-04'
title: M4 質問明確化・val 64件
issue: 3474
provider: codex
date: '2026-12-04'
status: done
summary_impact: none
config:
  dataset: event-vlm-sft-v1
  split: val
  limit: 64
  lsf_job_id: 3515
  model: Qwen/Qwen3.8-27B
  revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  backend: vllm
  batch_size: 8
  max_num_batched_tokens: 16384
  mtp_tokens: null
  generation:
    answer_format: clarified
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 1024
    sampling: null
    seed: null
  vllm: 0.34.0
  transformers: 5.22.0
  eos_token_ids:
  - 248044
  - 248046
metrics:
  rows: 64
  format_completion_rate: 0.328125
  kind_accuracy: 0.03225806451612903
  kind_macro_f1: 0.034188034188034185
  subtype_accuracy: 0.03225806451612903
  subtype_macro_f1: 0.08333333333333333
  parse_error: 43
  parse_error_reasons:
    invalid_json: 43
  invalid_label: 0
  rejected: 10
  token_limit_hits: 0
  generated_tokens: 2049
  wall_seconds: 127.87755225796718
  model_load_seconds: 70.22136397496797
  peak_vram_mib: 77957
  samples_per_wall_second: 0.5004787694942182
repro:
  commit: 35fe95529db7c31462418cdcbab268bacdcda430
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  resume_of: 20261204T053127Z-d437
artifacts:
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-submit-contact-m4-clarified-64/20261204T054511Z-c844/M4-clarified
  sha256:
    metrics.json: 48f793dbec5abe5c0adb8d48763992622f56b9a0253b59e7eaebae7f0bab70c5
    raw.jsonl: 9ac9f4a2f022e583e9b7d08a818b15db391bbd4b57a208389e04bf6ace790df0
    run.json: e5468cd8af4307eabf5936134cd7b1f100ec5f30d05e6cf57d67a4f4f283ef9f
    run_request.json: 630e23a14f22233eabbf6993de2813b35d467bb2bb784e2fd2468cdb3963a49d
  drive_record: operations/meiji-ia/event-vlm-3474/20261204T054511Z-c844
parents:
- run-i3144-event-vlm-sft-v1
- run-i3474-m4-free-val64
papers: []
tags:
- val64
---

meiji-ia の排他 A100、LSF 3515 で固定した val 64件を評価しました。

厳格採点では書式完了 21/64、ラベル違反 0件、棄却 10件、生成上限到達 0件でした。大分類 accuracy / macro-F1 は 3.23% / 3.42%、詳細分類は 3.23% / 8.33% でした。

クラス別の誤りと由来別の指標は Drive の `outputs/event_vlm/evaluate/a0-submit-contact-m4-clarified-64/20261204T054511Z-c844/M4-clarified/metrics.json` に保存しました。

この条件の指標を64件比較の群に反映します。val 全件の方式判断は群に記録します。
