---
id: run-i3474-m4-thinking-tool-val64
type: run
task: event_vlm
sequence: 26
recorded_at: '2026-12-04'
title: M4 思考・tool・val 64件
issue: 3474
provider: codex
date: '2026-12-04'
status: done
summary_impact: none
config:
  dataset: event-vlm-sft-v1
  split: val
  limit: 64
  lsf_job_id: 3529
  model: Qwen/Qwen3.8-27B
  revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
  backend: vllm
  batch_size: 24
  max_num_batched_tokens: 8192
  mtp_tokens: null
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
  vllm: 0.34.0
  transformers: 5.22.0
  xgrammar: 0.2.8
  tool_parser: qwen3_coder
  tool_choice:
    function:
      name: submit_contact
    type: function
  parallel_tool_calls: false
  structured_outputs_config:
    backend: xgrammar
    enable_in_reasoning: false
    reasoning_end_token_id: 248069
    reasoning_parser: qwen3
    reasoning_parser_plugin: qwen3_contact_reasoning.py
  eos_token_ids:
  - 248044
  - 248046
  model_files_sha256: bf3212a2c19525a43abcaa1d65397cb85936dd51ad19f50031e3f50b2580eb1d
metrics:
  rows: 64
  format_completion_rate: 1.0
  kind_accuracy: 0.27419354838709675
  kind_macro_f1: 0.17591036414565828
  subtype_accuracy: 0.14516129032258066
  subtype_macro_f1: 0.12721804511278195
  parse_error: 0
  parse_error_reasons: {}
  invalid_label: 8
  rejected: 11
  token_limit_hits: 0
  generated_tokens: 477738
  wall_seconds: 1410.9444573849905
  model_load_seconds: 69.929661761038
  peak_vram_mib: 80501
  samples_per_wall_second: 0.04535968773612536
  reasoning_tokens: 474328
  reasoning_tokens_median: 7689.5
repro:
  commit: 81d10af716db1dfbcdce83185a507ea939d96f89
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  resume_of: 20261204T080818Z-0225
artifacts:
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-submit-contact-m4-thinking-tool_call-64-parser-fix/20261204T084147Z-2c9f/M4-tool_call
  sha256:
    metrics.json: 8bc8e44cd86590b611374a6122584d1d31905c96f1b03c64b83cfd72a770cb04
    raw.jsonl: ee7768ce8a5b746d664a6dea1dd883a0b0307d4f3bbd7444a78c02430a5416b3
    run.json: 50a1d910e896ba4eb93023a236771d90148e18be8c3521e5c5c5dd9b05103ec2
    run_request.json: d6496c3a899a8520aab0e4f35d2adcbf4b3750b384b020f441c22d3e1a527171
  drive_record: operations/meiji-ia/event-vlm-3474/20261204T084147Z-2c9f
  run_dir: knowledge/runs/run-i3474-m4-thinking-tool-val64
parents:
- run-i3144-event-vlm-sft-v1
- run-i3388-m4-thinking-stream
papers: []
tags:
- val64
---

meiji-ia の排他 A100、LSF 3529 で固定した val 64件を評価しました。

厳格採点では書式完了 64/64、ラベル違反 8件、棄却 11件、生成上限到達 0件でした。大分類 accuracy / macro-F1 は 27.42% / 17.59%、詳細分類は 14.52% / 12.72% でした。

クラス別の誤りと由来別の指標は Drive の `outputs/event_vlm/evaluate/a0-submit-contact-m4-thinking-tool_call-64-parser-fix/20261204T084147Z-2c9f/M4-tool_call/metrics.json` に保存しました。

明示的な思考終了 ID 248069 と、回答の停止 ID 248046 を64件すべてで確認しました。自由生成3501とは同時件数とバッチ上限が異なります。

## 文法の訂正

LSF 3529 の文法は、思考終了の直後に `<tool_call>`（ID 248058）を必須とし、全64件がこの形で生成されました。固定 M4 テンプレートの教師は先に改行2つ（ID 271）を置きます。本番用の文法ではこのトークンを必須にしました。上記の指標は LSF 3529 の実測で、修正後の文法による GPU 評価は M4 の val 全件で行います。[正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3477#issuecomment-7407808452)

全件で単一の `submit_contact` を確認しました。停止 ID は 248046（64件） です。保存した回答の一例です。

```xml
<tool_call>
<function=submit_contact>
<parameter=status>
resolved
</parameter>
<parameter=kind>
shot
</parameter>
<parameter=subtype>
serve_overhand
</parameter>
</function>
</tool_call>
```

この条件の指標を64件比較の群に反映します。val 全件の方式判断は群に記録します。
