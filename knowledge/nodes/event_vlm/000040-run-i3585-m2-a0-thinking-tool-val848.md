---
id: run-i3585-m2-a0-thinking-tool-val848
type: run
task: event_vlm
sequence: 40
recorded_at: '2026-12-06'
title: M2 A0 思考・submit_contact・val全848件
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
    do_sample: true
    enable_thinking: true
    max_length: 73728
    max_new_tokens: 65536
    temperature: 1.0
    top_p: 0.95
    top_k: 20
    presence_penalty: 1.5
    min_p: 0.0
    repetition_penalty: 1.0
    seed: 0
  batch_size: 24
  max_num_batched_tokens: 16384
  lsf_job_id: 3582
  cpu_slots: 1
  runtime:
    dtype: bfloat16
    vllm: 0.34.0
    transformers: 5.22.0
    torch: 2.14.0
    xgrammar: 0.2.8
    tool_parser: qwen3_coder
    reasoning_end_token_id: 248069
metrics:
  rows: 848
  resolved_reference_rows: 816
  kind_accuracy: 0.125
  kind_macro_f1: 0.13187762815882018
  subtype_accuracy: 0.04044117647058824
  subtype_macro_f1: 0.04628693697094807
  status_counts:
    resolved: 203
    no_event: 89
    unresolved: 0
    parse_error: 0
    invalid_label: 556
  finish_reason_counts:
    stop: 848
    length: 0
  wall_seconds: 3784.4093453320675
  model_load_seconds: 129.0160057269968
  generated_tokens: 5745382
  thinking_tokens: 5699733
  peak_vram_mib: 79821
  lsf_gpu_seconds: 3872
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3585/20261205T141021Z-1aa6
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-m2-submit-contact-val/thinking/20261205T141021Z-1aa6/M2-tool_call
  sha256:
    raw.jsonl: 23cadf3c5a5c11be1a1a65008ddfbe37539c8c3780568120aa5d7c86796bfa8f
    metrics.json: f138b6fbefba0c1bfa4b84be9be21be7c01fdf21565e60b1626d3f842e018b17
    run.json: b3c170937438009434a60b913785de5afb1da70dd991e72e68572908fed5b833
    run_request.json: 23fb520bf3bbf6413fdd56730a3acf19bbdc91af799840feef77b4c440a3e718
    status.json: c4ff80f39d030236222787d706a81b59298894c612a32cec9e7df7c082c2a65c
parents:
- run-i3585-m2-a0-nonthinking-tool-val848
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
    "$@"' event-vlm d6e29b4fedbaf10382e643aa48f4827f0dfdde28 thinking 848
---

meiji-ia の A100 80 GB を LSF 3582（`-n 1`）で排他確保し、未学習の M2（`Qwen/Qwen3.5-4B`）を思考モード・`submit_contact` で val 848件に対して評価した。固定 revision に `generation_config.json` が無いため、モデルカードの一般タスク向け思考設定（temperature 1.0、top_p 0.95、top_k 20、presence_penalty 1.5、min_p 0.0、repetition_penalty 1.0）を明示固定した。

4 件スモーク（LSF 3579）と 32 件速度計測（LSF 3580）を経て、同時 24 件・バッチ上限 16,384 を採用した。起動時の KV 容量 2,063,833 token が必要量 1,769,472 token を満たすことを照合した。全 848 件が停止 ID `248046` で完了し、形式エラー・打ち切りは 0 件だった。

ただし、未学習 M2 では思考を入れても大分類精度 12.50%（非思考比 -4.41 ポイント）、詳細分類精度 4.04%（同 -1.47 ポイント）と改善せず、ラベル違反 556 件・棄却 89 件となった。生成は計 5,745,382 token（うち思考 5,699,733 token）、壁時計 3,784.41 秒、LSF GPU 確保 3,872 秒だった。

全 848 件の入力・候補順・教師は非思考と一致し、Drive 照合および厳格再採点も一致した。比較表は [M2 の A0・A1 と M4・M5 の比較](000043-group-i3585-m2-a0-a1-val848.md) にまとめた。
