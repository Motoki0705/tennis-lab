---
id: run-i3585-m2-a1-nonthinking-tool-val848
type: run
task: event_vlm
sequence: 42
recorded_at: '2026-12-06'
title: M2 A1 非思考・submit_contact・val全848件（epoch-01〜03）
issue: 3585
provider: codex
date: '2026-12-05'
status: done
config:
  model: Qwen/Qwen3.5-4B
  base_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
  selected_checkpoint: epoch-03
  selected_model_files_sha256: 14571772bb204c49edf87986a19ddafbdf4b530bec1dc9e7db9a7ea83cc2dcf7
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
  lsf_job_id: 3589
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
  selected_checkpoint: epoch-03
  kind_accuracy: 0.8259803921568627
  kind_macro_f1: 0.6714122246095823
  subtype_accuracy: 0.6678921568627451
  subtype_macro_f1: 0.3694279082541426
  status_counts:
    resolved: 827
    no_event: 21
    unresolved: 0
    parse_error: 0
    invalid_label: 0
  finish_reason_counts:
    stop: 848
    length: 0
  epoch_01_kind_accuracy: 0.6911764705882353
  epoch_01_subtype_accuracy: 0.4534313725490196
  epoch_02_kind_accuracy: 0.8014705882352942
  epoch_02_subtype_accuracy: 0.6360294117647058
  epoch_03_wall_seconds: 304.0736775039695
  epoch_03_model_load_seconds: 47.511990859988146
  epoch_03_generated_tokens: 43713
  peak_vram_mib: 80303
  lsf_gpu_seconds: 1073
artifacts:
  drive_record: operations/meiji-ia/event-vlm-3585/20261205T194141Z-46e1
  drive_outputs:
  - outputs/event_vlm/evaluate/a1-m2-submit-contact-val/20261205T194141Z-46e1
  sha256:
    M2-tool_call/epoch-artifacts.sha256: c1972506300db25716e128a31de30801bbab02da138128333bac8723ff36f1a2
    M2-tool_call/SHA256SUMS: b41bd26db9b519881133793567e7fbdf40f664498a99fccebaf439fe3a607a7f
    epoch-01/raw.jsonl: b21305472278b453f90d1eda1a74eb2dc3c8c855697382eb9d95d7303c6c2ab7
    epoch-01/metrics.json: 2bc2f6f7774210aad074646b40eabc7c73a01654b20603bd4a540db05ba4caf5
    epoch-01/run.json: 28c6a596b9449f2bee2f86094c878f5c535577f4943a49a00e2ca9411d4ea459
    epoch-01/run_request.json: a2f2eb86a1a01f730cd32dd54f0f61f762eb35a6e55390297d973a5979f9a4ac
    epoch-02/raw.jsonl: c90b0bde0f02a8812221ed9461ce1a5483e8d14f480b2cf3805a511bc67f327e
    epoch-02/metrics.json: 4f9426ca48c5a9add1d557dc323392d5f0d98dc3143b946c385d23f019db40d7
    epoch-02/run.json: fe12e3f21ab8f7638fef16b1809a8aea6ba178b751d817e281016ac54795933e
    epoch-02/run_request.json: 2c07503b9ad2121d29ca260e712de952eff620d463e3e10de968e865ec90ef8f
    epoch-03/raw.jsonl: a87edc680c6383000ab3098874e4f40a38c6b0f9aa55992629d83676e69db735
    epoch-03/metrics.json: 7c083aeb24d02c5c82f5c3231c50b9bca32d9c5c635b4cd433937bdd46b1dc61
    epoch-03/run.json: 5e6b3dcf06e50a903b9a9d6b29fe1c745abec218006aababaaa11a28518e8d2b
    epoch-03/run_request.json: 6e8b983697ddb19c7768fcf104cd24da0c51951c7587fa724cf46b823580f3df
    status.json: 71bee11ee2fa0026813e4c33a27ac677eab3d977a53af4c8902c98bc877f03bb
parents:
- run-i3585-m2-a0-nonthinking-tool-val848
- run-i3585-m2-a1-lora-train
relations: []
papers: []
tags: []
summary_impact: none
repro:
  commit: d6e29b4fedbaf10382e643aa48f4827f0dfdde28
  branch: refs/heads/wsl/codex/parent-2750-issue-3585-primary
  uv_lock_sha256: e42947a25bd9530fdadd60f9e5146f6506e3aca8e75bd5441085500e1c81b958
  command: bash .agents/skills/tennis-meiji-ia/scripts/remote/run_with_outputs.sh
    bash -c 'exec bash "$TENNIS_MEIJI_IA_ROOT/preparation/contact-3585-$1/run-a1-val.sh"
    "$1"' event-vlm d6e29b4fedbaf10382e643aa48f4827f0dfdde28
---

[A1 LoRA 学習](000041-run-i3585-m2-a1-lora-train.md)で得た epoch-01・epoch-02・epoch-03 末の BF16 統合重みを、A0 非思考と同一の条件（vLLM 0.34.0、非思考、`submit_contact`、temperature 0、同時 24 件、バッチ上限 32,768、文脈 8,192、生成上限 1,024）で val 848 件に対して順に評価した（LSF 3589、preflight〜完了 1,073 秒、ピーク VRAM 80,303 MiB）。

3 epoch すべてで、Drive の 17 ファイルおよび `record/status.json` がサーバーとチェックサム一致（差分 0 件）することを確認した。全 3×848 件が A0 非思考と同一の候補 ID・`sample_index`・入力・質問 SHA-256・教師ラベル・視覚 token 数で評価され、`finish_reason=stop`・停止 ID `248046`・`tool_parser_mismatch=false` で完了した。形式エラー・ラベル違反・生成上限到達はすべて 0 件で、厳格再採点が保存済み `metrics.json` と完全一致した。

詳細分類精度は epoch-01 が 45.34%、epoch-02 が 63.60%、epoch-03 が 66.79% と単調に向上したため、`epoch-03` を最良 checkpoint として選定した。ただし、希少サブタイプ（`net_in`, `service_let`, `volley_forehand`, `volley_backhand`, `smash` 等）は詳細分類 macro-F1（36.94%）が精度より低く、少数クラスの改善が今後の課題として残る。由来別比較と M4・M5 A0 との比較は [M2 の A0・A1 と M4・M5 の比較](000043-group-i3585-m2-a0-a1-val848.md) にまとめた。
