---
id: run-i3478-m5-thinking-tool-val848
type: run
task: event_vlm
sequence: 37
recorded_at: '2026-12-05'
title: M5 思考・submit_contact・val全848件
issue: 3478
provider: codex
date: '2026-12-05'
status: done
config:
  model: Qwen/Qwen4-35B-A3B
  revision: c06f0c19d9411aba77f8d5948f69ae825c7161cb
  model_files_sha256: 2d0393a6fc9e3bedbbdcb7c7dc7c14759045bf836f56c21b765a5cd7b23d80b0
  weight_manifest_sha256: e0de0d62eb7dd9f486b30060b37711b1f712d10daec0a37ae36265f382538647
  dataset: event-vlm-sft-v1
  split: val
  dataset_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  candidate_order_sha256: b2d2940791235d64e4c0a34e17cd78837c0a8d78514ce4fed5e3b6c9fc6874aa
  question: A1
  engine: vllm
  vllm: 0.1.dev26393+gf247de72b
  vllm_commit: f247de72ba79b767ef778ec3b8ae042f77f56c13
  container_digest: sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
  gpu: NVIDIA A100 80GB PCIe
  cuda_driver: '570.195.03'
  cuda: '13.2'
  dtype: bfloat16
  kv_cache_dtype: bfloat16
  engram_cpu_offload: true
  tokenizer_mode: qwen4
  trust_remote_code: true
  tool_parser: qwen4
  structured_outputs_backend: xgrammar
  xgrammar: '0.2.9'
  lsf_job_id: 3569
  lsf_run_limit_minutes: 720
  batch_size: 3
  max_num_batched_tokens: 4096
  mtp_tokens: 1
  generation:
    answer_format: tool_call
    enable_thinking: true
    do_sample: true
    max_length: 69632
    max_new_tokens: 65536
    seed: 0
    sampling:
      temperature: 1.0
      top_k: 20
      top_p: 0.95
  chat_template_kwargs:
    enable_thinking: true
    reasoning_effort: xhigh
  eos_token_ids:
  - 248044
  - 248046
  thinking_end_token_id: 248069
metrics:
  rows: 848
  resolved_reference_rows: 816
  kind_accuracy: 0.4693627450980392
  kind_macro_f1: 0.2637120868645299
  subtype_accuracy: 0.23897058823529413
  subtype_macro_f1: 0.13320117878290882
  format_completion_rate: 1.0
  status_counts:
    resolved: 731
    no_event: 50
    unresolved: 0
    parse_error: 0
    invalid_label: 67
    truncated: 0
  parse_error_reasons: {}
  tool_token_limit_stages: {}
  stop_token_id_counts:
    '248046': 848
  token_limit_count: 0
  prompt_tokens:
    min: 1497
    median: 2410.0
    max: 4012
    over_4096: 0
  generated_tokens: 6722464
  max_generated_tokens: 25214
  thinking_tokens: 6677202
  thinking_tokens_median: 7810.5
  thinking_tokens_p95: 13021
  thinking_tokens_max: 25160
  wall_seconds: 19973.256223495002
  model_load_seconds: 340.60515090601984
  generated_tokens_per_wall_second: 336.5732620048308
  samples_per_wall_second: 0.042456772722040084
  peak_vram_mib: 80345
  lsf_gpu_seconds: 20074
  gpu_kv_capacity_tokens: 234685
  required_kv_tokens: 208896
  scheduler_max_running: 3
  scheduler_preemptions: 0
  scheduler_running_3_seconds: 18426.47
  gpu_activity_samples: 19875
  gpu_busy_mean_pct: 93.27
  memory_io_active_mean_pct: 63.35
  mean_logical_cpu_cores_used: 1.0572
  pct_of_40_logical_cpus: 2.643
  drive_progress_rows: 847
  resumed_predictions: 0
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3478-val848/20261205T003655Z-2868
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-qwen4-val848/20261205T003655Z-2868
  run_dir: knowledge/runs/run-i3478-m5-thinking-tool-val848
  sha256:
    raw.jsonl: b6654055122437fb312e19094953393b491470d7c81d9775cfcec36f8584f8fb
    metrics.json: 66b1bb01a219e928dbe684ef6f431f08f6ca0f86103ff64b6c52546bf855d27f
    run.json: f013204f7bc30f853594fa0ddbdf8842c4461bc2bd1c5a1bcacbc020af343944
    run_request.json: 90d2ae6bfd40f270de20d67dfb68612e018cf62acd82a13549545912da8d75ce
    status.json: 6f12eeb058eca8b0d21971ddc8a3ff1a41509b1d5679e8004999e691d66369d0
    command.sh: 6d29ea6c54bd9ea81db24f49cf983313cfcb77ebfd63c7d8b2eb92a08d92ce39
    launch/val848-context-counts.json: 934c5f4f45d49b4f0d188c8f8794a88e21e18b8d22c45cd5bb8c0435ee894f89
    launch/thinking-profile/profile-SHA256SUMS: a1e9012e8478331a9d02cf045e2c34b490145fa78b29a865c6dd976d293ac668
    M5-thinking-profile/scored-kv.json: c63df3cda74855b2e9eab0c16319d936a1a26546400c5b1ff88f8dbe6799f4ad
    M5-thinking-profile/scored-scheduler.json: aaccab66a30d2b1ae4b4bcb5f8f9e308aec723dad8be6087d3545c97b5bb4752
    progress/raw.jsonl: 59e8e6c074b9bebe259ea94f89e7c931b83874c34c0926c574d2bdb7681992c4
parents:
- run-i3144-event-vlm-sft-v1
- run-i3478-m5-thinking-tool-val64
relations: []
papers: []
tags:
- val848
summary_impact: none
repro:
  commit: fde2d8f327e1274875912fa8004b0b5ea0f213f0
  branch: refs/heads/codex/parent-2750-issue-3478-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
---

人間が指定した思考・tool call の条件で、meiji-ia の A100 を排他確保した LSF 3569 が val 848件を完了した。実行 `20261205T003655Z-2868` の Drive とサーバーで生出力、指標、設定、終了記録を照合した。逐次保存の847件は最終生出力の先頭847行と一致した。LSF の実行上限は12時間で、評価完了の9秒後に `DONE` となった。

CPU の LSF 3567 は、固定イメージのネイティブ Qwen4 renderer と tokenizer で映像展開後の入力長を測った。最長4,012、中央値2,410トークンで、4,096を超えた入力は0件だった。全候補の入力長が本番の実測と一致した。コンテキスト69,632で全件に65,536トークンの生成枠を確保した。起動時の KV 容量234,685は同時3件に必要な208,896を満たし、プリエンプションは0件だった。

同じ候補を評価した M4 と入力・質問・由来・教師・視覚トークン数・候補ごとの seed が一致した。両モデルを厳格再採点し、保存指標との一致を確認した。M5 は848件とも思考終了 ID 248069 を経て、停止 ID 248046 で停止した。形式エラーと生成上限到達は0件で、棄却50件とラベル違反67件があった。大分類精度46.94%、詳細分類精度23.90%の分母は教師が解決済みの816件。

壁時計19,973.26秒のうちモデル読み込みは340.61秒、生成は6,722,464トークンで336.57 token/秒だった。ピーク VRAM は80,345 MiB、LSF の GPU 確保は20,074秒。スケジューラの記録から、約18,426秒で3件が並行していた。評価プロセス計測区間で `nvidia-smi dmon` の19,875サンプルを集計すると GPU 稼働率は平均93.27%、メモリ読み書きが行われた時間の割合は63.35%だった。CPU は平均1.057論理コア（可視40コアの2.64%）を使用。GPM 非対応のため SM と DRAM 帯域の直接計測値は得られなかった。

## ラベル違反の引数

| status | kind | subtype | 件数 |
| --- | --- | --- | ---: |
| resolved | groundstroke | forehand | 27 |
| resolved | groundstroke | backhand | 11 |
| resolved | groundstroke | groundstroke_forehand | 10 |
| resolved | groundstroke | groundstroke_backhand | 5 |
| resolved | bounce | null | 3 |
| no_event | null | "None" | 2 |
| resolved | serve_overhead | "None" | 2 |
| resolved | groundstroke_forehand | null | 1 |
| no_event | "None" | "None" | 1 |
| resolved | bounce | "None" | 1 |
| bounce | bounce | null | 1 |
| resolved | serve_overhead | null | 1 |
| resolved | serve | serve_overhead | 1 |
| resolved | volley | volley_forehand | 1 |

実際の SamplingParams と照合方法は [実行・再採点の記録](../../runs/run-i3478-m5-thinking-tool-val848/README.md)、研究サマリーへ反映する判断は [M5 と M4 の比較](000038-group-i3478-m5-event-vlm-a0.md) に記録した。
