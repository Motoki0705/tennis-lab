---
id: run-i3506-m4-thinking-tool-val848
type: run
task: event_vlm
sequence: 31
recorded_at: '2026-12-05'
title: M4 思考・submit_contact・val全848件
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
    do_sample: true
    enable_thinking: true
    max_length: 73728
    max_new_tokens: 65536
    sampling:
      temperature: 1.0
      top_k: 20
      top_p: 0.95
    seed: 0
  batch_size: 32
  max_num_batched_tokens: 8192
  mtp_tokens: null
  dataset: event-vlm-sft-v1
  question: A1
  lsf_job_id: 3546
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
      reasoning_end_token_id: 248069
      reasoning_parser: qwen3
      reasoning_parser_plugin: qwen3_contact_reasoning.py
    chat_template_kwargs:
      enable_thinking: true
      reasoning_effort: xhigh
    eos_token_ids:
    - 248044
    - 248046
metrics:
  rows: 848
  resolved_reference_rows: 816
  kind_accuracy: 0.40318627450980393
  kind_macro_f1: 0.23871946692019816
  subtype_accuracy: 0.1801470588235294
  subtype_macro_f1: 0.1146406761314804
  status_counts:
    resolved: 618
    no_event: 147
    unresolved: 0
    parse_error: 0
    invalid_label: 83
    truncated: 0
  finish_reason_counts:
    stop: 848
    length: 0
  parse_error_reasons: {}
  tool_token_limit_stages: {}
  truncated: 0
  wall_seconds: 12471.065731839975
  model_load_seconds: 70.57029380905442
  generated_tokens: 6312849
  generated_tokens_per_wall_second: 506.1996412930946
  samples_per_wall_second: 0.06799739639211143
  peak_vram_mib: 80497
  lsf_gpu_seconds: 12547
  artifact_to_lsf_end_seconds: 28.753264
  thinking_tokens: 6266849
  thinking_tokens_median: 7164.5
  thinking_tokens_max: 19508
  max_prompt_tokens: 4151
  max_generated_tokens: 19560
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3506/20261204T123158Z-1c20
  drive_outputs:
  - outputs/event_vlm/evaluate/a0-submit-contact-val/thinking/20261204T123158Z-1c20/M4-tool_call
  sha256:
    raw.jsonl: dd813dd2001cc19bc08887a1d4abd93fecb0374cde4766b6a9eb388b9c02bac5
    metrics.json: 608d46b89996a4ec6efb690355b4b8352647bceab461e784f8b604dc1aa4f7af
    run.json: 21e0d183daf8b16fe03f206d0de5df5eccd6fe9b2315b276d0e6c90491d82aea
    run_request.json: 9f0e2b22f3476c1e2da7a8950e1b91dc19ac5ad2d8e2d48c900ab211bbde4458
  smoke:
    lsf_job_id: 3540
    drive_record: operations/meiji-ia/event-vlm-3506/20261204T113450Z-5353
    drive_output: outputs/event_vlm/evaluate/a0-submit-contact-val/smoke-thinking/20261204T113450Z-5353/M4-tool_call
    raw_sha256: 4fa00e753d4a9cc9cbef25a15f3e9bb426d86cbf46cfc0bceefdd7660e078f52
    metrics_sha256: cc705f7c3ebb9c1f74fdb42efdd2570ad948ac68b498b72405b6c6ee64365e0a
  run_dir: knowledge/runs/run-i3506-m4-thinking-tool-val848
parents:
- run-i3474-m4-thinking-tool-val64
- run-i3506-m4-nonthinking-tool-val848
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: eef420eb313c09f2b74333edd58f40a506b0ae0a
  branch: refs/heads/wsl/codex/parent-2750-issue-3506-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/contact-3506-$1/workload.sh"
    "$@"' event-vlm eef420eb313c09f2b74333edd58f40a506b0ae0a thinking 848
---

meiji-ia の A100 80 GB を LSF 3546、`-n 1` で確保し、思考の `submit_contact` で val 848件を評価した。実行 HEAD は `eef420eb313c09f2b74333edd58f40a506b0ae0a`。既存の val 専用梱包とキャッシュ済み重みを使用した。

4件の本番前検証（LSF 3540）では、4/4件で単一の呼び出し、停止 ID `248046`、特殊 token の残留と連続反復がないことを確認した。思考終了 ID `248069` の後はテンプレートと同じ改行2つだった。1件で同じ時刻列が12回現れた箇所は、前後の文脈からカメラ間のフレーム割り当てを検討する際の再掲と判断した。

本番は全件が停止 ID 248046 で終わり、形式エラーの内訳は空、生成上限到達は0件だった。全件で思考終了 ID 248069 と直後の改行2つが一致した。最長の入力は4,151 tokenで、73,728のコンテキストで全件に65,536 tokenの生成枠を確保した。

壁時計は12,471.07秒で、モデル読み込み70.57秒を含む。生成は6,312,849 token、壁時計で506.20 token/秒。ピーク VRAM は80,497 MiB、LSF のGPU確保は12,547秒。生出力・指標の完成から約29秒でLSFが終了した。

評価を逐次保存し、Drive と meiji-ia の最終成果物を照合した。生出力から再採点した指標は保存版と一致した。実効 `SamplingParams` と構造化出力の設定は [実行時の run.json](../../runs/run-i3506-m4-thinking-tool-val848/thinking-run.json) に保存した。

VPN切断で投入を監視していたSSHが終了した。復旧後に同じLSFジョブの監視へ戻り、逐次保存された生出力と実行要求がDriveにあることを照合した。推論は1回の実行で完了し、`resumed_predictions=0` だった。 [監視再開の記録](https://github.com/Motoki0705/tennis-lab/issues/3506#issuecomment-7414952688)

## ラベル違反の引数

| status | kind | subtype | 件数 |
| --- | --- | --- | ---: |
| resolved | groundstroke | forehand | 46 |
| resolved | groundstroke | backhand | 18 |
| resolved | shot | serve_overhand | 10 |
| resolved | serve | serve_overhead | 4 |
| resolved | serve | overhead | 2 |
| resolved | groundstroke | groundstroke_forehand | 1 |
| resolved | groundstroke | groundstroke_backhand | 1 |
| resolved | volley | volley_forehand | 1 |

このノードは固定条件の実行証拠。由来別の指標と研究サマリーに反映する判断は [val全件の比較](000032-group-i3506-m4-submit-contact-val848.md) に記録した。
