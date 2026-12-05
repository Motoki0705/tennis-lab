---
id: run-i3478-m5-thinking-free-val64
type: run
task: event_vlm
sequence: 35
recorded_at: '2026-12-05'
title: M5 思考・自由生成・val 64件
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
  lsf_job_id: 3544
  chat_template_kwargs:
    enable_thinking: true
    reasoning_effort: xhigh
  eos_token_ids:
  - 248044
  - 248046
  batch_size: 4
  generation:
    answer_format: free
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
  format_completion_rate: 0.234375
  kind_accuracy: 0.08064516129032258
  kind_macro_f1: 0.08333333333333333
  subtype_accuracy: 0.016129032258064516
  subtype_macro_f1: 0.02
  status_counts:
    invalid_label: 1
    no_event: 0
    parse_error: 49
    resolved: 14
    truncated: 0
    unresolved: 0
  parse_error_reasons:
    invalid_json: 49
  parse_error_output_shapes:
    code_fence: 46
    code_fence_and_other_text: 3
  truncated: 0
  generated_token_limit_hits: 0
  stop_token_id_counts:
    '248046': 64
  prompt_tokens:
    max: 3821
    median: 2219.0
    min: 1535
    over_4096: 0
  generated_tokens: 496379
  wall_seconds: 1333.0179599369876
  model_load_seconds: 67.00864265102427
  generated_tokens_per_wall_second: 372.3723272441611
  peak_vram_mib: 80125
  lsf_gpu_seconds: 3252
  thinking_tokens:
    max_tokens: 16431
    mean_tokens: 7717.328125
    median_tokens: 7407.5
    p95_tokens: 12239
    seconds_per_sample: 18.056744092058597
    token_limit_count: 0
    token_limit_rate: 0.0
    truncated_rate: 0.0
  gpu_kv_capacity_tokens: 286264
  scheduler_max_running: 4
  scheduler_preemptions: 0
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3478/20261204T122656Z-b975
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-qwen4-64/20261204T122656Z-b975/M5-free-xhigh-b4-t4096-mtp1
  sha256:
    metrics.json: 09fbc0042487f167b079775b5f248d663883ef97e399992ebbd2833fca6cc09b
    raw.jsonl: 1976a6666988cba0e3c05dd5afec1883b4eaa78091282263d53f36c546f14775
    run.json: 5f1667d00f76fa52998592e42111ea4e0dcf899107d05d05459d67abca997772
    run_request.json: 4f6aecfd34f1ace6d13e2812e9d145d98877b1b60916ee197d97e06b45be885a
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

meiji-ia の A100 排他、LSF 3544 で #3474 と同じ val 64件を評価した。Drive の生出力、指標、実行設定の SHA-256 を照合し、厳格再採点と入力の一致を確認した。

書式完了は15/64件、大分類 ACC / macro-F1 は8.06% / 8.33%、詳細分類は1.61% / 2.00%だった。 形式エラー49件はいずれもコードフェンスを含む invalid_json だった。

64件の条件比較を記録した。由来別の指標と M4 の対照は [PR #3479 の比較](https://github.com/Motoki0705/tennis-lab/pull/3479#64件の照合結果と比較) にある。
