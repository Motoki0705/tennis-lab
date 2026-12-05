---
id: run-i3478-m5-nonthinking-tool-val64
type: run
task: event_vlm
sequence: 34
recorded_at: '2026-12-05'
title: M5 非思考・tool call・val 64件
issue: 3478
provider: codex
date: '2026-12-04'
status: done
config:
  model: Qwen/Qwen4-35B-A3B
  revision: c06f0c19d9411aba77f8d5948f69ae825c7161cb
  model_files_sha256: 2d0393a6fc9e3bedbbdcb7c7dc7c14759045bf836f56c21b765a5cd7b23d80b0
  dataset: event-vlm-sft-v1
  split: val
  limit: 64
  dataset_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  candidate_order_sha256: f17b0a5a5e89739035cfed11bd2520f738090f0509f2da425dbde02d2bea07ad
  engine: vllm
  vllm: 0.1.dev26393+gf247de72b
  container_digest: sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
  cuda: 13.2.1
  dtype: bfloat16
  kv_cache_dtype: bfloat16
  engram_cpu_offload: true
  tokenizer_mode: qwen4
  lsf_job_id: 3536
  chat_template_kwargs:
    enable_thinking: false
  eos_token_ids:
  - 248044
  - 248046
  batch_size: 8
  generation:
    answer_format: tool_call
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 1024
    sampling: null
    seed: null
  max_num_batched_tokens: 16384
  mtp_tokens: null
metrics:
  rows: 64
  format_completion_rate: 1.0
  kind_accuracy: 0.016129032258064516
  kind_macro_f1: 0.022988505747126436
  subtype_accuracy: 0.0
  subtype_macro_f1: 0.0
  status_counts:
    invalid_label: 43
    no_event: 20
    parse_error: 0
    resolved: 1
    unresolved: 0
  parse_error_reasons: {}
  parse_error_output_shapes: {}
  truncated: 0
  generated_token_limit_hits: 0
  stop_token_id_counts:
    '248046': 64
  prompt_tokens:
    max: 4012
    median: 2410.0
    min: 1726
    over_4096: 0
  generated_tokens: 3349
  wall_seconds: 1078.9352763789939
  model_load_seconds: 230.24948677502107
  generated_tokens_per_wall_second: 3.1039860066857323
  peak_vram_mib: 79509
  lsf_gpu_seconds: 1167
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3478/20261204T111848Z-3b31
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-qwen4-64/20261204T111848Z-3b31/M5-tool_call-off-b8-t16384-mtp0
  sha256:
    metrics.json: 1393f338f799642bb6bbe2fee089043489b5964bf12a149a5a81a00455ffb3d7
    raw.jsonl: 5c3263d3bee7b40d0e483fe73680281e0fabf9a4522f8943237141bb74da5516
    run.json: 4d97510ebc4e03cb22d645353864097f772d947fc9197c48b0926006ed62416f
    run_request.json: 30b2908701b3f549e40a49b4f731555d4173b76875792c0d7531873b78ee3696
parents:
- run-i3144-event-vlm-sft-v1
relations: []
papers: []
tags:
- val64
summary_impact: none
repro:
  commit: 7d5892f6dc30ad50e3e32a10fe5286a7e573c0e4
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
---

meiji-ia の A100 排他、LSF 3536 で #3474 と同じ val 64件を評価した。Drive の生出力、指標、実行設定の SHA-256 を照合し、厳格再採点と入力の一致を確認した。

書式完了は64/64件、大分類 ACC / macro-F1 は1.61% / 2.30%、詳細分類は0.00% / 0.00%だった。 形式エラーは0件、ラベル違反は43件だった。

64件の条件比較を記録した。由来別の指標と M4 の対照は [PR #3479 の比較](https://github.com/Motoki0705/tennis-lab/pull/3479#64件の照合結果と比較) にある。
