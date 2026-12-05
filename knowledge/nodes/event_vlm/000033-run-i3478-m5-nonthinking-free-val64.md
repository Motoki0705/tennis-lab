---
id: run-i3478-m5-nonthinking-free-val64
type: run
task: event_vlm
sequence: 33
recorded_at: '2026-12-05'
title: M5 非思考・自由生成・val 64件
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
  lsf_job_id: 3528
  chat_template_kwargs:
    enable_thinking: false
  eos_token_ids:
  - 248044
  - 248046
  batch_size: 8
  generation:
    answer_format: free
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
  kind_accuracy: 0.0
  kind_macro_f1: 0.0
  subtype_accuracy: 0.0
  subtype_macro_f1: 0.0
  format_completion_rate: 0.09375
  status_counts:
    invalid_label: 6
    no_event: 0
    parse_error: 58
    resolved: 0
    unresolved: 0
  parse_error_reasons:
    invalid_json: 58
  parse_error_output_shapes:
    code_fence: 58
  truncated: 0
  generated_token_limit_hits: 0
  stop_token_id_counts:
    '248046': 64
  prompt_tokens:
    max: 3821
    median: 2219.0
    min: 1535
    over_4096: 0
  generated_tokens: 2113
  wall_seconds: 1067.58239554998
  model_load_seconds: 213.22429135197308
  generated_tokens_per_wall_second: 1.9792383321490221
  peak_vram_mib: 79285
  lsf_gpu_seconds: 1151
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3478/20261204T083039Z-e660
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-qwen4-64/20261204T083039Z-e660/M5-free-off-b8-t16384-mtp0
  sha256:
    metrics.json: 440c6c8e189df0475feec40f02189bf1e389c881a4ae371260f43a29497b9adb
    raw.jsonl: 33c6670c68bc335dbe973f8dc21b8ccb0668463821bbb2f80764bb770435cdeb
    run.json: 9381f714d8b7d48889cabcd4e131add705ab4a9b406e0bc9149494032cbf59e4
    run_request.json: 3a7c006d34ec6d524b26bef17cbaa8af1da79b5322ade795c676e33f85e15ff1
parents:
- run-i3144-event-vlm-sft-v1
relations: []
papers: []
tags:
- val64
summary_impact: none
repro:
  commit: f6a6814127a1e9078929cc149a2cf580ae279c89
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
---

meiji-ia の A100 排他、LSF 3528 で #3474 と同じ val 64件を評価した。Drive の生出力、指標、実行設定の SHA-256 を照合し、厳格再採点と入力の一致を確認した。

書式完了は6/64件、大分類 ACC / macro-F1 は0.00% / 0.00%、詳細分類は0.00% / 0.00%だった。 形式エラー58件はいずれもコードフェンスを含む invalid_json だった。

64件の条件比較を記録した。由来別の指標と M4 の対照は [PR #3479 の比較](https://github.com/Motoki0705/tennis-lab/pull/3479#64件の照合結果と比較) にある。
