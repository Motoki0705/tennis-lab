---
id: run-i3506-m4-nonthinking-tool-val848
type: run
task: event_vlm
sequence: 30
recorded_at: '2026-12-05'
title: M4 非思考・submit_contact・val全848件
issue: 3506
provider: codex
date: '2026-12-04'
status: done
config:
  model: Qwen/Qwen3.8-27B
  revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  model_files_sha256: bf3212a2c19525a43abcaa1d65397cb85936dd51ad19f50031e3f50b2580eb1d
  split: val
  dataset_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  candidate_order_sha256: b2d2940791235d64e4c0a34e17cd78837c0a8d78514ce4fed5e3b6c9fc6874aa
  engine: vllm
  inputs:
    after_s: 1.0
    before_s: 1.0
    fps:
    - 8
    - 1
    show_upstream_kind: false
    size:
    - 640
    - 360
    soft_tennis_views:
    - cam0
    - cam3
    tennis_views:
    - cam0
  generation:
    answer_format: tool_call
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 1024
    sampling: null
    seed: null
  batch_size: 8
  max_num_batched_tokens: 16384
  mtp_tokens: null
  dataset: event-vlm-sft-v1
  question: A1
  lsf_job_id: 3543
  cpu_slots: 1
  tool: submit_contact
  runtime:
    dtype: bfloat16
    vllm: 0.34.0
    transformers: 5.22.0
    torch: 2.14.0
    xgrammar: 0.2.8
    tool_parser: qwen3_coder
    structured_outputs_config:
      backend: xgrammar
      enable_in_reasoning: false
      reasoning_end_token_id: null
      reasoning_parser: ''
      reasoning_parser_plugin: null
    chat_template_kwargs:
      enable_thinking: false
    eos_token_ids:
    - 248044
    - 248046
metrics:
  rows: 848
  resolved_reference_rows: 816
  kind_accuracy: 0.3125
  kind_macro_f1: 0.19428571428571428
  subtype_accuracy: 0.16544117647058823
  subtype_macro_f1: 0.10612537290297504
  status_counts:
    resolved: 454
    no_event: 392
    unresolved: 0
    parse_error: 0
    invalid_label: 2
  finish_reason_counts:
    stop: 848
    length: 0
  parse_error_reasons: {}
  tool_token_limit_stages: {}
  truncated: 0
  wall_seconds: 997.7112647719914
  model_load_seconds: 72.91010796499904
  generated_tokens: 44104
  generated_tokens_per_wall_second: 44.2051739388541
  samples_per_wall_second: 0.8499452997494168
  peak_vram_mib: 79307
  lsf_gpu_seconds: 1071
  artifact_to_lsf_end_seconds: 27.370151
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3506/20261204T115706Z-dc28
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-submit-contact-val/nonthinking/20261204T115706Z-dc28/M4-tool_call
  sha256:
    raw.jsonl: 1057383a3ca84711f52d0306dd440676d51071c19f9aa90f8e1ed961d07e4296
    metrics.json: b271d66a2c8af3d86460bfecc1628e60eaef98673c2f151c8ff447995f849c10
    run.json: e8c33053414f49b649cab6e34d3ab3fecb1ee9c62bda300e45a66763d106b3fd
    run_request.json: acbb66588b4e7ba5e473d2df9d4d5e960f05d3f1acb3dfa93b5b29ae0c6dd68b
  smoke:
    lsf_job_id: 3538
    drive_record: operations/meiji-ia/event-vlm-3506/20261204T113242Z-099d
    drive_output: outputs/event_vlm/evaluate/a0-submit-contact-val/smoke-nonthinking/20261204T113242Z-099d/M4-tool_call
    raw_sha256: 350cef38fdf9c6a5e873233faa8ae05106f57eb30594fa46bc238a91747da3dc
    metrics_sha256: dd314be0a739ed8c0fc4a7957154cf354c18bebfcc51ccb32b667f1a5d3b896e
parents:
- run-i3388-m4-nonthinking
- run-i3474-m4-tool-val64
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: eef420eb313c09f2b74333edd58f40a506b0ae0a
  branch: refs/heads/wsl/codex/parent-2750-issue-3506-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/contact-3506-$1/workload.sh"
    "$@"' event-vlm eef420eb313c09f2b74333edd58f40a506b0ae0a nonthinking 848
---

meiji-ia の A100 80 GB を LSF 3543、`-n 1` で確保し、非思考の `submit_contact` で val 848件を評価した。実行 HEAD は `eef420eb313c09f2b74333edd58f40a506b0ae0a`。既存の val 専用梱包とキャッシュ済み重みを使用した。

4件の本番前検証（LSF 3538）では、4/4件で単一の呼び出し、停止 ID `248046`、特殊 token の残留と連続反復がないことを確認した。生出力は呼び出しの開始タグから始まった。

本番は全件が停止 ID 248046 で終わり、形式エラーの内訳は空、生成上限到達は0件だった。Web由来の2件は `kind=groundstroke`、`subtype=backhand` を返し、ラベル違反になった。

壁時計は997.71秒で、モデル読み込み72.91秒を含む。生成は44,104 token、壁時計で44.21 token/秒。ピーク VRAM は79,307 MiB、LSF のGPU確保は1,071秒。生出力・指標の完成から約27秒でLSFが終了した。

評価を逐次保存し、Drive と meiji-ia の最終成果物を照合した。生出力から再採点した指標は保存版と一致した。実効 `SamplingParams` と構造化出力の設定は [実行時の run.json](../../runs/run-i3506-m4-thinking-tool-val848/nonthinking-run.json) に保存した。

このノードは固定条件の実行証拠。由来別の指標と研究サマリーに反映する判断は [val全件の比較](000032-group-i3506-m4-submit-contact-val848.md) に記録した。
