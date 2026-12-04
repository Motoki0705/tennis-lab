---
id: run-i3474-m2-clarified-val64
type: run
task: event_vlm
sequence: 19
recorded_at: '2026-12-04'
title: M2 質問明確化・val 64件
issue: 3474
provider: codex
date: '2026-12-04'
status: done
summary_impact: none
config:
  dataset: event-vlm-sft-v1
  split: val
  limit: 64
  lsf_job_id: 3520
  model: Qwen/Qwen3.5-4B
  revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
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
  format_completion_rate: 0.0
  kind_accuracy: 0.0
  kind_macro_f1: 0.0
  subtype_accuracy: 0.0
  subtype_macro_f1: 0.0
  parse_error: 64
  parse_error_reasons:
    invalid_json: 64
  invalid_label: 0
  rejected: 0
  token_limit_hits: 0
  generated_tokens: 2109
  wall_seconds: 141.0061191309942
  model_load_seconds: 122.68942923599388
  peak_vram_mib: 79317
  samples_per_wall_second: 0.4538810116498861
repro:
  commit: 35fe95529db7c31462418cdcbab268bacdcda430
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
artifacts:
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-submit-contact-m2-clarified-64/20261204T075547Z-ff71/M2-clarified
  sha256:
    metrics.json: c4540ee0007f598920765ec5486568f1d929ad5aee8b4e70f1861c2278bea595
    raw.jsonl: e25022db248875ff24bde9c694be1144aefd78f861519cea0f1ddc30a05e60df
    run.json: ce7bcf22cc1ce4d5627605e351e8f350ede95fd4b5110ccbfce4dad8dcc948bd
    run_request.json: 962be75da2d6370c5a6f284c13da1555e18228cbcf4a5507d18ec82fca89985a
  drive_record: operations/meiji-ia/event-vlm-3474/20261204T075547Z-ff71
parents:
- run-i3144-event-vlm-sft-v1
- run-i3474-m2-free-val64
papers: []
tags:
- val64
---

meiji-ia の排他 A100、LSF 3520 で固定した val 64件を評価しました。

厳格採点では書式完了 0/64、ラベル違反 0件、棄却 0件、生成上限到達 0件でした。大分類 accuracy / macro-F1 は 0.00% / 0.00%、詳細分類は 0.00% / 0.00% でした。

クラス別の誤りと由来別の指標は Drive の `outputs/event_vlm/evaluate/a0-submit-contact-m2-clarified-64/20261204T075547Z-ff71/M2-clarified/metrics.json` に保存しました。

この条件の指標を64件比較の群に反映します。val 全件の方式判断は群に記録します。
