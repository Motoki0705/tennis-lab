---
id: run-i3585-m2-a0-nonthinking-tool-val848
type: run
task: event_vlm
sequence: 39
recorded_at: '2026-12-06'
title: M2 A0 非思考・submit_contact・val全848件
issue: 3585
provider: codex
date: '2026-12-05'
status: done
config:
  model: Qwen/Qwen3.5-4B
  revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  model_files_sha256: 8a380278d0e2dd4ed030869add6de07df161a4b77275a533b29ac488fc878f45
  split: val
  dataset: event-vlm-sft-v1
  dataset_sha256: e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db
  candidate_order_sha256: b2d2940791235d64e4c0a34e17cd78837c0a8d78514ce4fed5e3b6c9fc6874aa
  engine: vllm
  question: A1
  tool: submit_contact
  generation:
    answer_format: tool_call
    do_sample: false
    enable_thinking: false
    max_length: 8192
    max_new_tokens: 1024
    temperature: 0.0
    seed: null
  batch_size: 24
  max_num_batched_tokens: 32768
  lsf_job_id: 3581
  cpu_slots: 1
  runtime:
    dtype: bfloat16
    vllm: 0.34.0
    transformers: 5.22.0
    torch: 2.14.0
    xgrammar: 0.2.8
    tool_parser: qwen3_coder
metrics:
  rows: 848
  resolved_reference_rows: 816
  kind_accuracy: 0.16911764705882354
  kind_macro_f1: 0.13710879284649777
  subtype_accuracy: 0.05514705882352941
  subtype_macro_f1: 0.029411764705882353
  status_counts:
    resolved: 260
    no_event: 6
    unresolved: 0
    parse_error: 0
    invalid_label: 582
  finish_reason_counts:
    stop: 848
    length: 0
  wall_seconds: 316.6854057679884
  model_load_seconds: 140.72960528510157
  generated_tokens: 45150
  peak_vram_mib: 80303
  lsf_gpu_seconds: 405
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3585/20261205T135738Z-2a21
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-m2-submit-contact-val/nonthinking/20261205T135738Z-2a21/M2-tool_call
  sha256:
    raw.jsonl: 031ba120000f4c106a14fe4b121397b64d3a437578dd2cc44ce98db1208cb859
    metrics.json: fd0da5c7bf9e7fe6ef54366adeb1c87d4b07eaffcaff3623633863bef7dfd4ca
    run.json: 37917e1d0be88b58f113c170c7f619dea740c133d9ad578cd519fd6bd79ab782
    run_request.json: d6b1412b746470956460a175c7f8e5abfe0b7992d948d3175b304df5dcab92e3
    status.json: 204fcfbcb156b23f5501bab3d9d44c9535c91d4878073a11f61dbc230cd825ec
parents: []
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: d6e29b4fedbaf10382e643aa48f4827f0dfdde28
  branch: refs/heads/wsl/codex/parent-2750-issue-3585-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh
    bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/contact-3585-$1/workload.sh"
    "$@"' event-vlm d6e29b4fedbaf10382e643aa48f4827f0dfdde28 nonthinking 848
---

meiji-ia の A100 80 GB を LSF 3581（`-n 1`）で排他確保し、未学習の M2（`Qwen/Qwen3.5-4B`）を非思考・`submit_contact` で val 848件に対して評価した。実行 HEAD は `d6e29b4fedbaf10382e643aa48f4827f0dfdde28`。

事前に 4 件スモーク（LSF 3578）と 32 件速度計測（LSF 3580）を行い、非思考の最速構成である同時 24 件・バッチ上限 32,768 を採用した。本番は全 848 件が停止 ID `248046` で終了し、形式エラー・生成上限到達は 0 件だった。

一方、848 件中 582 件が `invalid_label` となり、大分類精度 16.91%（macro-F1 13.71%）、詳細分類精度 5.51%（macro-F1 2.94%）にとどまった。特に `web_annotation`（608 件）は 504 件がラベル違反で詳細分類精度 2.30% だった。壁時計は 316.69 秒（うちモデル読み込み 140.73 秒）、LSF GPU 確保は 405 秒、ピーク VRAM は 80,303 MiB だった。

生出力・指標・終端記録は Drive とサーバーでバイト一致を確認し、厳格再採点が保存済み指標と一致した。M2 の A0 思考・A1 および M4・M5 との比較は [M2 の A0・A1 と M4・M5 の比較](000043-group-i3585-m2-a0-a1-val848.md) にまとめた。
