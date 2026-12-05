---
id: run-i3478-m5-thinking-tool-val64
type: run
task: event_vlm
sequence: 36
recorded_at: '2026-12-05'
title: M5 思考・tool call・val 64件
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
  lsf_job_id: 3558
  chat_template_kwargs:
    enable_thinking: true
    reasoning_effort: xhigh
  eos_token_ids:
  - 248044
  - 248046
  batch_size: 3
  generation:
    answer_format: tool_call
    do_sample: true
    enable_thinking: true
    max_length: 69632
    max_new_tokens: 65536
    sampling:
      temperature: 1.0
      top_k: 20
      top_p: 0.95
    seed: 0
  max_num_batched_tokens: 4096
  mtp_tokens: 1
  thinking_end_token_id: 248069
metrics:
  rows: 64
  format_completion_rate: 1.0
  kind_accuracy: 0.3709677419354839
  kind_macro_f1: 0.19658119658119658
  subtype_accuracy: 0.1774193548387097
  subtype_macro_f1: 0.16177944862155388
  status_counts:
    invalid_label: 10
    no_event: 2
    parse_error: 0
    resolved: 52
    truncated: 0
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
  generated_tokens: 485946
  wall_seconds: 2496.4166487199254
  model_load_seconds: 225.16833866399247
  generated_tokens_per_wall_second: 194.65741035222464
  peak_vram_mib: 80345
  lsf_gpu_seconds: 2620
  thinking_tokens:
    max_tokens: 14175
    mean_tokens: 7539.25
    median_tokens: 7727.5
    p95_tokens: 12181
    seconds_per_sample: 21.567534806255907
    token_limit_count: 0
    token_limit_rate: 0.0
    truncated_rate: 0.0
  gpu_kv_capacity_tokens: 234685
  scheduler_max_running: 3
  scheduler_preemptions: 0
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3478/20261204T172551Z-cdf9
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-qwen4-64/20261204T172551Z-cdf9/M5-tool_call-xhigh-b3-t4096-mtp1
  sha256:
    metrics.json: f61009ca0fc15426e8d165ea5a75d1441e4d89cb329a1ffee91d4ef32afbfaee
    raw.jsonl: 6b869fb17735fdfce08ba6a29c87a6d69492a88473986ff51f586300dc961a68
    run.json: d9a9a9c09d2e3b9e371de7c25bb322d382eac9f07f2d4d3be782731b4d24cc8b
    run_request.json: 5921915f14b65a661d16dacd99f633af0f7a0d68d9595c26b0eaf02ef7c07bd1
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
  resume_of: 20261204T132758Z-1d06
---

meiji-ia の A100 排他、LSF 3558 で #3474 と同じ val 64件を評価した。Drive の生出力、指標、実行設定の SHA-256 を照合し、厳格再採点と入力の一致を確認した。

書式完了は64/64件、大分類 ACC / macro-F1 は37.10% / 19.66%、詳細分類は17.74% / 16.18%だった。 形式エラーは0件、ラベル違反は10件だった。 同時4件の先行試行は KV が不足し、同時3件で全候補の生成枠を確保した。

64件の条件比較を記録した。由来別の指標と M4 の対照は [PR #3479 の比較](https://github.com/Motoki0705/tennis-lab/pull/3479#64件の照合結果と比較) にある。
